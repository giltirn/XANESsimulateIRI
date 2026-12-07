def outputParseScripts():
    """Return standalone Python parsers for remote VASP output files.

    Missing files raise FileNotFoundError; absent or malformed required data
    raises ValueError naming the file and field. Spectrum rows are validated
    before appending so damaged output cannot silently yield partial results.
    """

    return r'''
import json
import math
import re


def _parseFloat(value, path, field):
    """Return a finite float from value, identifying path/field on failure."""
    try:
        result = float(value)
    except ValueError as exc:
        raise ValueError(f"{path}: invalid {field}: {value!r}") from exc
    if not math.isfinite(result):
        raise ValueError(f"{path}: non-finite {field}: {value!r}")
    return result


def getEcore(VASP_output_dir):
    """Read the 1s core energy (eV); raise FileNotFoundError or ValueError."""
    path = f"{VASP_output_dir}/POTCAR"
    with open(path, 'r') as stream:
        recording = False
        for line in stream:
            if "Atomic configuration" in line:
                recording = True
            elif recording and re.match(r'^\s*1\s+0\s+0\.50(?:\s|$)', line):
                parts = line.split()
                if len(parts) < 4:
                    raise ValueError(f"{path}: missing core energy in 1s atomic configuration row")
                value = _parseFloat(parts[3], path, "core energy")
                print("Ecore", value)
                return value
    raise ValueError(f"{path}: no 1s core energy found in Atomic configuration")


def getEcbm(VASP_output_dir):
    """Read Fermi energy (eV); raise FileNotFoundError or ValueError."""
    path = f"{VASP_output_dir}/OUTCAR"
    with open(path, 'r') as stream:
        for line in stream:
            if "Fermi energy" in line:
                match = re.search(r'Fermi energy:\s*(\S+)', line)
                if match is None:
                    raise ValueError(f"{path}: missing Fermi energy value")
                value = _parseFloat(match.group(1), path, "Fermi energy")
                print("Fermi energy", value)
                return value
    raise ValueError(f"{path}: no Fermi energy found")


def getTotalEnergy(VASP_output_dir):
    """Read the first ionic E0 energy (eV); raise FileNotFoundError or ValueError."""
    path = f"{VASP_output_dir}/OSZICAR"
    with open(path, 'r') as stream:
        for line in stream:
            if "E0=" in line:
                match = re.search(r'F=\s*\S+\s+E0=\s*(\S+)', line)
                if match is None:
                    raise ValueError(f"{path}: missing total energy in F=/E0= summary")
                value = _parseFloat(match.group(1), path, "total energy E0")
                print("Total energy", value)
                return value
    raise ValueError(f"{path}: no total energy F=/E0= summary found")


def getXASraw(VASP_corehole_output_dir):
    """Return energy (eV)/mean imaginary tensor lists, or raise on missing/bad data.

    Read the first imaginary dielectric table, skipping its column header and
    separator. Malformed rows raise ValueError instead of yielding partial or
    unequal-length lists. Missing OUTCAR raises FileNotFoundError.
    """
    path = f"{VASP_corehole_output_dir}/OUTCAR"
    energy_eV = []
    imag_dielectric = []
    recording = False
    with open(path, 'r') as stream:
        for line_number, line in enumerate(stream, 1):
            if not recording:
                if 'frequency dependent IMAGINARY DIELECTRIC FUNCTION' in line:
                    recording = True
                continue
            text = line.strip()
            if not text:
                if energy_eV:
                    break
                continue
            if not energy_eV and (text.startswith('E(ev)') or set(text) == {'-'}):
                continue
            parts = text.split()
            if len(parts) < 7:
                raise ValueError(f"{path}:{line_number}: incomplete imaginary dielectric row")
            values = [_parseFloat(part, path, f"imaginary dielectric row {line_number}")
                      for part in parts[:7]]
            # Append only after the entire row has been validated.
            energy_eV.append(values[0])
            imag_dielectric.append((values[1] + values[2] + values[3]) / 3.0)
    if not recording:
        raise ValueError(f"{path}: no imaginary dielectric function table found")
    if not energy_eV:
        raise ValueError(f"{path}: imaginary dielectric function table contains no data")
    return energy_eV, imag_dielectric

'''



def neutralSimScriptGenerateOutputs():
    """Postprocessing of the neutral VASP simulation outputs, performed on the remote machine as part of the batch job"""

    return r'''python3 << 'EOF' || exit $?
''' + outputParseScripts() + r'''
out = {}
out["total_energy"] = getTotalEnergy(".")

with open("xanes_results.json", "w") as f:
    json.dump(out, f)
EOF
tar -cvzf xanes_results.tar.gz xanes_results.json
'''

def coreholeSimScriptGenerateOutput():
    """Postprocessing of the core-hole VASP simulation outputs, performed on the remote machine as part of the batch job"""

    return r'''python3 << 'EOF' || exit $?
''' + outputParseScripts() + r'''
out = {}
out["total_energy"] = getTotalEnergy(".")
out["ecbm"] = getEcbm(".")
out["ecore"] = getEcore(".")
out["spectrum_energies"], out["spectrum_values"] = getXASraw(".")

with open("xanes_results.json", "w") as f:
    json.dump(out, f)
EOF
tar -cvzf xanes_results.tar.gz xanes_results.json
'''


def neutralSimScriptBodyLocalTest(local_results_dir):
    """
    A script body for testing using a locally-saved precomputed simulation of the neutral simulation
    """
    return f"""
cp {local_results_dir}/OSZICAR .
{neutralSimScriptGenerateOutputs()}
"""

def coreSimScriptBodyLocalTest(local_results_dir):
    """
    A script body for testing using a locally-saved precomputed simulation of the core-hole simulation
    """
    return f"""
cp {local_results_dir}/OSZICAR .
cp {local_results_dir}/POTCAR .
cp {local_results_dir}/OUTCAR .

{coreholeSimScriptGenerateOutput()}
""" 




def neutralSimLocalTestPrelaunch(local_results_dir):
    """
    Pre-launch actions for the local test
    """
    return f"""
cp {local_results_dir}/OSZICAR .
"""

def coreSimLocalTestPrelaunch(local_results_dir):
    """
    Pre-launch actions for the local test
    """
    return f"""
cp {local_results_dir}/OSZICAR .
cp {local_results_dir}/POTCAR .
cp {local_results_dir}/OUTCAR .
""" 

machine_setup = {
    "perlmutter": 
        {
            "prelaunch": """
module load vasp/6.6.1-gpu

# One can use up to 16 OpenMP threads-per-MPI-rank when using
#  4 GPUs-per-node.
export OMP_NUM_THREADS=16
export OMP_PLACES=threads
export OMP_PROC_BIND=spread

cat <<EOF > wrap.sh
#!/bin/bash
export CUDA_VISIBLE_DEVICES=\\$((3 - SLURM_LOCALID))
echo "Rank \\${SLURM_PROCID}, local rank \\${SLURM_LOCALID} : visible devices \\${CUDA_VISIBLE_DEVICES}"
exec "\\$@"
EOF
chmod u+x wrap.sh
""",
            "executable": "./wrap.sh vasp_std",
            "batch_system" : "slurm",
            "extra_launcher_opts" : "-c 32 --cpu-bind=cores --gpu-bind=none"
        }
}

def getMachineSetup(machine):
    try:
        return machine_setup[machine]
    except KeyError:
        raise NotImplementedError(f"No configuration for machine {machine}")
