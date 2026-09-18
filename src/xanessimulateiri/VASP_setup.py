import glob
import re
import json
import pathlib
import os
from pymatgen.core.structure import Structure
from lightshow import FEFFParameters, VASPParameters, OCEANParameters, EXCITINGParameters, XSpectraParameters, Database
import lightshow
from lightshow.defaults import VASP_INCAR_DEFAULT_COREHOLE_POTENTIAL, VASP_INCAR_DEFAULT_NEUTRAL_POTENTIAL

def getAbsorbingAtomsSites(directory, absorbing_atom):
    sdirs = glob.glob(f"{directory}/*_{absorbing_atom}")
    out = []
    for s in sdirs:
        m = re.search(r'(\d+)_' + absorbing_atom, s)
        assert m
        out.append( (int(m.group(1)), s) )
    return out

def parseMultiplicities(filename):
    with open(filename, 'r') as file:
        return json.load(file)

def getAbsorbingAtomsWeights(directory, absorbing_atom):
    mult = parseMultiplicities(directory + "/multiplicity.json")
    sites = getAbsorbingAtomsSites(directory + "/VASP", absorbing_atom)
    msum = 0.0
    out = []
    for s in sites:
        key = str(s[0])
        assert key in mult
        mval = float(mult[key])
        print(key,mval)
        msum += mval
        
        out.append( (s[1], mval) )
    for i in range(len(out)):
        out[i] = ( pathlib.Path(out[i][0]).name, out[i][1]/msum )
    return out   

def generateVASPinputs(structure_path, name, base_outdir, pseudopotentials_path, absorbing_atom="Ti"):
    """
    base_outdir: Base output dir for local VASP inputs and results. Files will be placed in {base_outdir}/{name}/
    """
    #Create the database
    structure_data = {}
    metadata = {}
    
    key = name
    path = structure_path
    s = Structure.from_file(path)
    structure_data[key] = s.get_primitive_structure()
    metadata[key] = {"origin": str(path)}
    database = Database(structures=structure_data, metadata=metadata, supercells=dict())

    vasp_params_corehole = VASPParameters(
        incar=VASP_INCAR_DEFAULT_COREHOLE_POTENTIAL, 
        potcar_directory=pseudopotentials_path,
        force_spin_unpolarized=True,
        kpoints=lightshow.common.kpoints.GenericEstimatorKpoints(cutoff=43),
        nbands=lightshow.common.nbands.UnitCellVolumeEstimate(e_range=40)
    )

    #Also need unexcited system total energy for alignment calculation
    vasp_params_unexc = VASPParameters(
        incar=VASP_INCAR_DEFAULT_NEUTRAL_POTENTIAL,
        potcar_directory=pseudopotentials_path,
        force_spin_unpolarized=True,
        kpoints=lightshow.common.kpoints.GenericEstimatorKpoints(cutoff=43),    
    )

    database.write(base_outdir, options=[vasp_params_corehole, vasp_params_unexc], absorbing_atoms=[absorbing_atom])

    material_root_dir = f"{base_outdir}/{name}"
    output_dir=f"{material_root_dir}/VASP"
    neutral_sim = f"{output_dir}/SCF"
    if not os.path.isdir(neutral_sim):
        raise Exception("Inputs for unexcited simulation not created!")

    
    absites = getAbsorbingAtomsSites(output_dir, absorbing_atom)
    if len(absites) == 0:
        raise Exception("No core-hole excited simulations were created")
    corehole_sim_dirs = [ a[1] for a in absites ]
    return neutral_sim, corehole_sim_dirs, material_root_dir
