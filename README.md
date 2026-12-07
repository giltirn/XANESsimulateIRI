# XANESsimulateIRI

`submitWorkflow` submits the neutral and core-hole calculations in parallel, then
queues an in-process `PostprocessSpectrum` operation inside an AmSCjobManager
`APIAction`. Each calculation publishes a distinct campaign-specific dependency
key. Postprocessing waits for all calculations, including their result-generating
post-launch scripts, to finish successfully.

Use a current AmSCjobManager checkout supporting `WorkflowManager`,
`WorkflowData`, and application-defined Python operations derived from
`APIActionStageBase`. The test command below uses
`../AmSCjobManager_frozen/AmSCjobManager`.

## Load a structure, then generate inputs

Structure loading returns a Lightshow `Database` without writing VASP inputs:

```python
from xanessimulateiri.VASP_setup import (
    getStructureFromFile,
    getStructureFromMaterialsProject,
    generateVASPInputs,
)

# Choose a local file or a Materials Project download.
database = getStructureFromFile("/path/to/POSCAR", name="TiFoil")
database = getStructureFromMaterialsProject("mp-72")

# Generate inputs explicitly, or let submitWorkflow generate them.
neutral, coreholes, material = generateVASPInputs(
    database=database, base_outdir="/path/to/inputs",
    pseudopotentials_path="/path/to/PBE", absorbing_atom="Ti",
)
```

`getStructureFromFile` loads the primitive structure and uses the supplied name
as the database key; omitting name uses the filename stem. The Materials Project
helper fetches one material using
`Database.from_materials_project(material_ids=[material_id])` and keeps its ID
as the key. Supply `api_key=` explicitly or configure `MP_API_KEY` as supported
by Lightshow.

`generateVASPInputs` and `submitWorkflow` require exactly one material in the
database. Its key determines the material directory name, so neither takes a
separate structure name. Empty or multi-material databases are rejected during
input generation. The return tuple contains the neutral directory, core-hole
directories, and material root, including multiplicity metadata.

## Submit and inspect a workflow

```python
import numpy as np
from amscjobmanager.action_manager import ActionStatus
from xanessimulateiri.query_workflow import waitForWorkflowCompletion

# workflow_meta = submitWorkflow(..., database=database, man=manager)
status = waitForWorkflowCompletion(manager, workflow_meta)
if status != ActionStatus.COMPLETED:
    raise RuntimeError(f"XANES workflow ended with {status.name}")
spectrum = np.load(workflow_meta["spectrum_path"])
```

The spectrum has 1000 rows and two columns: aligned energy in eV and weighted
intensity. Existing `job_ids`/`job_descr` fields still describe the calculations;
`postprocess_job_id` identifies the separate postprocessing workflow. Aggregate
status includes that workflow, so completion means the saved spectrum is ready.
A failed calculation is reported even though its dependent consumer stays pending.
Canceled calculations also terminate the waiting loop.

## Restart and replay

The queued operation stores absolute local paths, remote result paths, normalized
site weights, alignment reference, broadening width, grid size and output path.
Weights are captured from the generated setup at submission; execution does not
need to rediscover multiplicities or read submission-time globals.

Restart with the same persistent manager database, importable XANESsimulateIRI
and Lightshow packages, and the normal manager configuration/authentication.
Restore sandbox roots in that configuration, including local and remote base
directories registered during submission. Keep remote result archives and local
storage available. The submitting process and its in-memory metadata are not
required for automatic recovery.

An interrupted postprocessing operation downloads and processes its inputs again.
It writes `spectrum.npy` through a temporary file and atomic replacement, so a
crash before the manager commits completion can safely replay it. The operation
runs in the manager's interpreter; it does not launch a separate Python process.

`postProcessWorkflow(workflow_meta)` remains available for manual processing and
returns the spectrum array directly, without saving it. New submissions already
queue postprocessing automatically, so callers should load `spectrum_path`.

## Focused tests

From the workspace root, with the Lightshow environment active:

```bash
PYTHONPATH="$PWD/AmSCjobManager_frozen/AmSCjobManager/src:$PWD/XANESsimulateIRI/src" \
    python -m unittest discover -s XANESsimulateIRI/test -p test_postprocessing.py
```

These tests use local archives, verify the numerical calculation and dependency
wiring, and kill/restart a manager process after output creation but before its
operation checkpoint commits. No remote compute allocation is required.

Run `test_output_parsers.py` with the same command's `-p` option to test the
generated remote Python parsers. Checked-in excerpts from mp-72/000_Ti cover
valid energies and spectra, missing files, and malformed or absent fields.
Parsers raise `FileNotFoundError` for missing files and `ValueError` for invalid
required data. The post-launch scripts stop on Python errors before packaging
results, so stale JSON cannot hide a parsing failure.

Run `test_vasp_setup.py` with the same command's `-p` option to generate real
inputs from the local `Lightshow/notebooks/local_test_dir/mp-72/POSCAR` fixture.
It requires the local VASP POTCAR library. The mp-72 Materials Project test
replaces only the remote fetch with a database built from that fixture, so it
needs no API credentials or network connection.

The live mp-390 regression downloads its Database from Materials Project,
generates Ti VASP inputs, and checks that two multiplicity entries with one
generated Ti directory produce a single weight of 1. Set `MP_API_KEY` to enable
it and `VASP_POTCAR_DIRECTORY` to select the POTCAR library (the workspace's
Lightshow PBE library is the default):

```bash
PYTHONPATH="$PWD/AmSCjobManager_frozen/AmSCjobManager/src:$PWD/XANESsimulateIRI/src" \
    python -m unittest discover -s XANESsimulateIRI/test -p test_vasp_setup.py -v
```

Without credentials the live test is skipped. A separate local regression always
checks that multiplicity entries without generated Ti inputs do not affect the
normalization.

`test/local_test.py` downloads `mp-72` through the Materials Project helper before
submission. It requires Materials Project credentials and still uses local
POTCAR files and simulation-output fixtures for its local compute test.
