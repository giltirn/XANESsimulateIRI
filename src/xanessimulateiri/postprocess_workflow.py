"""In-process, restartable collection and numerical processing of XANES results."""

import json
import os
from pathlib import Path
import tempfile
from typing import Annotated

from lightshow.postprocess.broaden import SiteSpectrum
import numpy as np
from pydantic import ConfigDict, Field, StrictStr
from pydantic.dataclasses import dataclass

from amscjobmanager.api_actions import APIActionStageBase, registerAPIOperation
from amscjobmanager.logging import wfapiLog

from .iri_utils import downloadAndUntar
from .VASP_setup import getAbsorbingAtomsWeights


DEFAULT_DELTA_REF_BY_ABSORBING_ATOM = {
    "Ti": 5108.59 + 5.5,
}

DEFAULT_E_ONSET_BY_ABSORBING_ATOM = {
    "Co": 7709.282,
    "Cr": 5989.168,
    "Cu": 8983.173,
    "Fe": 7111.23,
    "Mn": 6537.886,
    "Ni": 8332.181,
    "Ti": 4964.504,
    "V": 5464.097,
}
DEFAULT_E_RANGE = 35.0


def _absorberSetting(workflow_meta, field, defaults):
    if field in workflow_meta:
        return workflow_meta[field]
    absorbing_atom = workflow_meta["absorbing_atom"]
    try:
        return defaults[absorbing_atom]
    except KeyError as exc:
        raise ValueError(
            f"No default {field} for {absorbing_atom!r}. Set {field} in workflow metadata."
        ) from exc


@registerAPIOperation
class PostprocessSpectrum(APIActionStageBase):
    """Download and combine spectra using only persisted operation inputs.

    Paths refer to the manager host or machine, and must survive a restart.
    site_weights maps core-hole directory basenames to normalized multiplicities.
    delta_ref is the alignment reference and gamma is the Lorentzian width.
    The grid has grid_points samples from E_onset through E_onset + E_range.
    All energies and widths are in eV.
    output_path receives an atomic NumPy file of shape (grid_points, 2), with
    energy (eV) and weighted intensity columns. Replays replace the same file.
    """

    machine: StrictStr
    neutral_sim_local_dir: StrictStr
    neutral_sim_remote_dir: StrictStr
    corehole_sim_local_dirs: list[StrictStr]
    corehole_sim_remote_dirs: list[StrictStr]
    site_weights: list[tuple[StrictStr, Annotated[float, Field(gt=0, allow_inf_nan=False)]]]
    output_path: StrictStr
    delta_ref: Annotated[float, Field(allow_inf_nan=False)]
    gamma: Annotated[float, Field(gt=0, allow_inf_nan=False)] = 0.89
    grid_points: Annotated[int, Field(strict=True, ge=2)] = 1000
    E_onset: Annotated[float, Field(allow_inf_nan=False)] | None = None
    E_range: Annotated[float, Field(gt=0, allow_inf_nan=False)] = DEFAULT_E_RANGE

    @classmethod
    def fromWorkflowMetadata(cls, workflow_meta: dict):
        """Snapshot paths, weights and numerical settings from workflow_meta.

        workflow_meta is submission metadata. Missing weights are read once
        from material_root_dir/absorbing_atom; subsequent execution never reads
        that setup state. Omitted delta_ref and E_onset values are looked up
        by absorbing_atom.
        Return a pickleable PostprocessSpectrum operation.
        """
        delta_ref = _absorberSetting(workflow_meta, "delta_ref", DEFAULT_DELTA_REF_BY_ABSORBING_ATOM)
        E_onset = _absorberSetting(workflow_meta, "E_onset", DEFAULT_E_ONSET_BY_ABSORBING_ATOM)
        if E_onset is None:
            raise ValueError("E_onset must be a finite energy in eV")

        weights = workflow_meta.get("site_weights")
        if weights is None:
            weights = getAbsorbingAtomsWeights(
                workflow_meta["material_root_dir"], workflow_meta["absorbing_atom"]
            )
        return cls(
            machine=workflow_meta["machine"],
            neutral_sim_local_dir=str(Path(workflow_meta["neutral_sim_local_dir"]).resolve()),
            neutral_sim_remote_dir=workflow_meta["neutral_sim_remote_dir"],
            corehole_sim_local_dirs=[str(Path(p).resolve()) for p in workflow_meta["corehole_sim_local_dirs"]],
            corehole_sim_remote_dirs=list(workflow_meta["corehole_sim_remote_dirs"]),
            site_weights=list(weights),
            output_path=str(Path(workflow_meta.get(
                "spectrum_path", str(Path(workflow_meta["material_root_dir"]) / "spectrum.npy")
            )).resolve()),
            delta_ref=delta_ref,
            gamma=workflow_meta.get("gamma", 0.89),
            grid_points=workflow_meta.get("grid_points", 1000),
            E_onset=E_onset,
            E_range=workflow_meta.get("E_range", DEFAULT_E_RANGE),
        )

    def calculateSpectrum(self) -> np.ndarray:
        """Collect results and return (grid_points, 2) energy/intensity array.

        Re-download and extract archives on replay. Validate the site mapping
        before collecting files; missing/invalid simulation results raise errors.
        """
        names = [Path(p).name for p in self.corehole_sim_local_dirs]
        if (not names or len(names) != len(set(names))
                or len(names) != len(self.corehole_sim_remote_dirs)):
            raise ValueError("Core-hole local/remote directories must describe distinct sites")
        if (len(self.site_weights) != len(names)
                or {name for name, _ in self.site_weights} != set(names)
                or not np.isclose(sum(weight for _, weight in self.site_weights), 1.0)):
            raise ValueError("Site weights must cover all core-hole sites and sum to one")

        results = {}
        simulations = [("SCF", self.neutral_sim_local_dir, self.neutral_sim_remote_dir)]
        simulations.extend(zip(names, self.corehole_sim_local_dirs, self.corehole_sim_remote_dirs))
        for name, local_dir, remote_dir in simulations:
            Path(local_dir).mkdir(parents=True, exist_ok=True)
            downloadAndUntar(self.machine, local_dir, f"{remote_dir}/xanes_results.tar.gz")
            with open(Path(local_dir) / "xanes_results.json") as stream:
                results[name] = json.load(stream)

        # Align each site to the neutral calculation before building a common grid.
        for name in names:
            site = results[name]
            shift = (-(site["ecbm"] - site["ecore"])
                     + site["total_energy"] - results["SCF"]["total_energy"] + self.delta_ref)
            wfapiLog(f"Aligning {name} with shift {shift}")
            site["spectrum_energies"] = np.asarray(site["spectrum_energies"]) + shift

        start = getattr(self, "E_onset", None)
        if start is None:
            # Previously queued operations stored neither an onset nor an absorber.
            start = min(results[name]["spectrum_energies"][0] for name in names)
            stop = max(results[name]["spectrum_energies"][-1] for name in names)
        else:
            stop = start + self.E_range
        grid = np.linspace(start, stop, self.grid_points)
        for name in names:
            wfapiLog(f"Lorentzian broadening {name} with width {self.gamma}")
            site = results[name]
            spectrum = SiteSpectrum(np.column_stack((site["spectrum_energies"], site["spectrum_values"])))
            site["broadened_spectrum"] = spectrum.broaden(grid, method="Lorentzian", gamma=self.gamma)
        weighted = sum(results[name]["broadened_spectrum"] * weight for name, weight in self.site_weights)
        return np.column_stack((grid, weighted))

    def execute(self, workflow_id: int) -> None:
        """Process workflow database ID workflow_id and atomically save its spectrum.

        Inputs are instance fields, not the originating process's globals.
        Completion is checkpointed by the API action manager after this returns.
        """
        spectrum = self.calculateSpectrum()
        output = Path(self.output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".npy", delete=False) as stream:
                temporary_path = Path(stream.name)
                np.save(stream, spectrum)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_path, output)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
        wfapiLog(f"Saved XANES spectrum for postprocessing workflow {workflow_id} to {output}")


def postProcessWorkflow(workflow_meta: dict) -> np.ndarray:
    """Download and process workflow_meta manually; return an energy/intensity array.

    Preserve the original manual interface. Queued workflows instead execute
    PostprocessSpectrum and expose their saved array through spectrum_path.
    """
    return PostprocessSpectrum.fromWorkflowMetadata(workflow_meta).calculateSpectrum()
