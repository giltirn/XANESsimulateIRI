def outputParseScripts():
    """Functionality for postprocessing performed on remote machine"""

    return r'''
import json
import re

def getEcore(VASP_output_dir):
    with open(f"{VASP_output_dir}/POTCAR",'r') as f:
        lines = f.readlines()
        recording = True
        for line in lines:
            if "Atomic configuration" in line:
                recording = True
            elif recording and "1  0  0.50" in line:
                parts = line.split()
                print("Ecore",parts[3])
                return float(parts[3])

def getEcbm(VASP_output_dir):
    with open(f"{VASP_output_dir}/OUTCAR",'r') as f:
        lines = f.readlines()
        
        for line in lines:
            if "Fermi energy" in line:
                parts = line.split()
                print("Fermi energy",parts[2])
                return float(parts[2])

def getTotalEnergy(VASP_output_dir):
    with open(f"{VASP_output_dir}/OSZICAR",'r') as f:
        lines = f.readlines()    

        for line in lines:
            m = re.search(r'F=\s+[\d\.E\+\-]+\sE0=\s+([\d\.E\+\-]+)', line)
            if m:
                print("Total energy", m.group(1))
                return float(m.group(1))

def getXASraw(VASP_corehole_output_dir):
   with open(f"{VASP_corehole_output_dir}/OUTCAR",'r') as f:
        lines = f.readlines()

        energy_eV = []
        imag_dielectric = []
        recording = False

        for line in lines:
            #print(line)
            if 'frequency dependent IMAGINARY DIELECTRIC FUNCTION' in line:
                recording = True
                continue
            if recording:
                if not line.strip():
                    break
                
                parts = line.split()
                
                if len(parts) >= 7:
                    try:
                        # Column 1: Energy (eV)
                        E = float(parts[0])                        
                        energy_eV.append(E)
                        
                        # Column 2-7: xx, yy, zz, xy, yz, zx
                        xx, yy, zz = float(parts[1]), float(parts[2]), float(parts[3]) 
                        
                        # Average or specific tensor component
                        avg_imag = (xx + yy + zz)/3.0 
                        imag_dielectric.append(avg_imag)

                    except ValueError:
                        continue
        return energy_eV, imag_dielectric

'''



def neutralSimScriptGenerateOutputs():
    """Postprocessing of the neutral VASP simulation outputs, performed on the remote machine as part of the batch job"""

    return r'''python3 << 'EOF'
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

    return r'''python3 << 'EOF'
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
    