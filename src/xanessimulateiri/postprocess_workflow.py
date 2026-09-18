from lightshow.postprocess.broaden import SiteSpectrum
import json
import pathlib
import numpy as np

from .iri_utils import downloadAndUntar
from .VASP_setup import getAbsorbingAtomsWeights

def postProcessWorkflow(workflow_meta: dict)->np.ndarray:
    """Download workflow results, perform alignment, broadening and weighted average over multiplicities. Returns the final spectrum prediction"""

    machine = workflow_meta["machine"]    

    results = {}

    downloadAndUntar(machine, workflow_meta["neutral_sim_local_dir"], f"{workflow_meta["neutral_sim_remote_dir"]}/xanes_results.tar.gz")
    with open(f"{workflow_meta["neutral_sim_local_dir"]}/xanes_results.json", 'r') as file:
        results["SCF"] = json.load(file)

    corehole_sim_names = []

    for i in range(len(workflow_meta["corehole_sim_local_dirs"])):
        remote_dir = workflow_meta["corehole_sim_remote_dirs"][i]
        local_dir = workflow_meta["corehole_sim_local_dirs"][i]
        name = pathlib.Path(local_dir).name
        corehole_sim_names.append(name)

        downloadAndUntar(machine, local_dir, f"{remote_dir}/xanes_results.tar.gz")
        with open(f"{local_dir}/xanes_results.json", 'r') as file:
            results[name] = json.load(file)

    #Align the spectra
    delta_ref = 5108.59 +5.5 #cf https://arxiv.org/abs/2409.19552

    def alignment(corehole_result, neutral_result, delta_ref):
        E1 = corehole_result["ecbm"] - corehole_result["ecore"]   
        E1_true = corehole_result["total_energy"] - neutral_result["total_energy"]    
        return -E1 + E1_true + delta_ref

    for n in corehole_sim_names:    
        shift = alignment(results[n], results["SCF"], delta_ref)
        print(f"Aligning {n} with shift {shift}")

        results[n]["spectrum_energies"] = np.array(results[n]["spectrum_energies"]) + shift

    #Broaden and place on the same energy grid
    #Choose a common grid and Lorentzian broaden with FWHM=0.89
    emin = 10000000000
    emax = -10000000000
    for n in corehole_sim_names:
        emin = min(emin, results[n]["spectrum_energies"][0])
        emax = max(emax, results[n]["spectrum_energies"][-1])

    grid = np.linspace(emin, emax, 1000)
    for n in corehole_sim_names:
        print(f"Lorentzian broadening {n} with FWHM 0.89")
        spect = SiteSpectrum(np.column_stack((results[n]["spectrum_energies"], results[n]["spectrum_values"] )))
        spect_broad = spect.broaden(grid, method="Lorentzian", gamma=0.89)
        results[n]["broadened_spectrum"] = spect_broad
        

    #Weighted average
    weights = getAbsorbingAtomsWeights(workflow_meta["material_root_dir"], workflow_meta["absorbing_atom"])    

    print("Performing weighted average with weights: ", weights)
    wavg_spect = sum(results[weights[i][0]]["broadened_spectrum"] * weights[i][1] for i in range(len(weights)))

    return np.column_stack( (grid, wavg_spect) )
