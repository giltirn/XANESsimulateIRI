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
    """Return (site basename, weight) pairs for generated absorbing-atom inputs.

    directory is the material root containing multiplicity.json and VASP/;
    absorbing_atom is an element symbol. Normalize over matching VASP site
    directories only: multiplicities for sites without inputs do not contribute.
    """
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

def getStructureFromFile(structure_path, name=None) -> Database:
    """Return a single-material Database from a pymatgen-readable file.

    structure_path is a local structure filename. name is its database key and
    output directory name; None uses the filename stem. Store the primitive
    structure and source path metadata without generating any VASP inputs.
    """
    if name is None:
        name = pathlib.Path(structure_path).stem
    structure = Structure.from_file(structure_path).get_primitive_structure()
    return Database(
        structures={name: structure}, metadata={name: {"origin": str(structure_path)}},
        supercells={},
    )


def getStructureFromMaterialsProject(material_id, *, api_key=None) -> Database:
    """Return a single-material Database downloaded for material_id (e.g. mp-72).

    api_key is passed to Lightshow; None uses its environment-based credentials.
    The material ID is the database key. No VASP inputs are generated.
    """
    return Database.from_materials_project(material_ids=[material_id], api_key=api_key)


def generateVASPInputs(database: Database, base_outdir, pseudopotentials_path,
                       absorbing_atom="Ti"):
    """Write VASP inputs from a single-material Lightshow Database.

    The sole database key supplies the material/output directory name.
    base_outdir is the output root; pseudopotentials_path holds the VASP POTCAR
    library; absorbing_atom selects the excited element (default Ti).
    Return (neutral directory str, core-hole directory list[str], material root
    str), beneath base_outdir/key, including multiplicity metadata. Reject empty
    or multi-material databases before writing files.
    """
    if len(database.structures) != 1:
        raise ValueError("VASP input generation requires a database containing exactly one material")
    name = next(iter(database.structures))

    # Lightshow includes the POTCAR directory in JSON writer metadata.
    if pseudopotentials_path is not None:
        pseudopotentials_path = os.fspath(pseudopotentials_path)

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
