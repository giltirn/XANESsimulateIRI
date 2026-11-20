
from amscjobmanager.compute_actions import ExecuteBatchScriptComputeAction, ExecuteJobComputeAction
from amscjobmanager.api_general import executeBatchJobCompat, uploadSmallFile, remoteMkdir, isDirectory, downloadFile
from amscjobmanager.manager import JobManager
from amscjobmanager.globals import addSandboxDirs
import sys
from dataclasses import dataclass
from time import time_ns
import os
import json
import glob
import re
import subprocess
import pathlib
import numpy as np

from .VASP_setup import generateVASPinputs
from .iri_utils import tarAndUpload
from .job_scripts import neutralSimScriptBodyLocalTest, coreSimScriptBodyLocalTest, neutralSimLocalTestPrelaunch, coreSimLocalTestPrelaunch, neutralSimScriptGenerateOutputs, coreholeSimScriptGenerateOutput, getMachineSetup 

def submitWorkflow(username, machine, account, queue, job_time, 
                   nodes, ranks_per_node, gpus_per_rank,
                   structure_path, structure_name, absorbing_atom,
                   vasp_pseudopotentials_path,
                   base_dir_local, base_dir_remote,
                   man: JobManager,
                   **kwargs
                   )->dict:
    if "do_local_test" in kwargs:
        assert "local_test_input_dir" in kwargs
        assert machine == "local"
    
    tns = str(time_ns())
    overall_workflow_name = f"xanes_simulate_{username}_{tns}" #dictates the local and remote base job directories

    addSandboxDirs({ "local": base_dir_local }) #do on separate lines in case machine=="local", in which case one would be ignored
    addSandboxDirs({machine: base_dir_remote })

    outdir_local = f"{base_dir_local}/{overall_workflow_name}"
    remoteMkdir("local", outdir_local)

    neutral_sim_local_dir, corehole_sim_local_dirs, material_root_dir = generateVASPinputs(structure_path=structure_path, name=structure_name, base_outdir=outdir_local, pseudopotentials_path=vasp_pseudopotentials_path, absorbing_atom=absorbing_atom)

    print("Neutral and corehole simulation output directories: ", neutral_sim_local_dir, corehole_sim_local_dirs)

    #Create a new unique directory to put the output into
    outdir_remote = f"{base_dir_remote}/{overall_workflow_name}"
    remoteMkdir(machine, outdir_remote)

    #Neutral potential simulation
    neutral_sim_remote_dir = outdir_remote + "/neutral"
    remoteMkdir(machine, neutral_sim_remote_dir)

    neutral_sim_tar = f"/tmp/neutral_sim.tar.gz"
    tarAndUpload(machine, neutral_sim_tar, neutral_sim_local_dir, neutral_sim_remote_dir)

    if "do_local_test" in kwargs:
        prelaunch = neutralSimLocalTestPrelaunch(kwargs["local_test_input_dir"] + "/SCF")
        executable = 'date'
    else:
        vasp_config = getMachineSetup(machine)
        prelaunch = f"""
{vasp_config["prelaunch"]}
tar -xvzf neutral_sim.tar.gz
        """
        executable = vasp_config["executable"]

    job_ids = []
    with man as m:        
        j = m.enqueueJob(
            ExecuteJobComputeAction(machine=machine, account=account, queue=queue, time=str(job_time), nodes=nodes,
                                    executable=executable, arguments=[], rundir=neutral_sim_remote_dir, ranks_per_node=ranks_per_node, gpus_per_rank=gpus_per_rank, 
                                    pre_launch=prelaunch, post_launch=neutralSimScriptGenerateOutputs())
        )        
        job_ids.append(j)

    #For core-hole simulations there are potentially multiple DFT calculations
    core_sim_base_dir_remote = outdir_remote + "/corehole"
    remoteMkdir(machine, core_sim_base_dir_remote)

    corehole_sim_remote_dirs = []

    for csdir in corehole_sim_local_dirs:
        name = pathlib.Path(csdir).name
        remote_dir = core_sim_base_dir_remote + "/" + name
        corehole_sim_remote_dirs.append(remote_dir)
        remoteMkdir(machine, remote_dir)

        tarAndUpload(machine, f"/tmp/corehole_sim_{name}.tar.gz", csdir, remote_dir)

        if "do_local_test" in kwargs:
            prelaunch = coreSimLocalTestPrelaunch(kwargs["local_test_input_dir"] + '/' + name)
            executable = 'date'
        else:
            vasp_config = getMachineSetup(machine)
            prelaunch = f"""
{vasp_config["prelaunch"]}
tar -xvzf corehole_sim_{name}.tar.gz
            """
            executable = vasp_config["executable"]

        with man as m:            
            j = m.enqueueJob(
                ExecuteJobComputeAction(machine=machine, account=account, queue=queue, time=str(job_time), nodes=nodes,
                                        executable=executable, arguments=[], rundir=remote_dir, ranks_per_node=ranks_per_node, gpus_per_rank=gpus_per_rank, 
                                        pre_launch=prelaunch, post_launch=coreholeSimScriptGenerateOutput())
            )            
            job_ids.append(j)

    return {
        "overall_workflow_name" : overall_workflow_name,
        "machine": machine,
        "neutral_sim_local_dir" : neutral_sim_local_dir,
        "neutral_sim_remote_dir" : neutral_sim_remote_dir,
        "corehole_sim_local_dirs" : corehole_sim_local_dirs,
        "corehole_sim_remote_dirs" : corehole_sim_remote_dirs,
        "material_root_dir" : material_root_dir,
        "job_ids" : job_ids,
        "job_descr" : [ "SCF" ] + [ pathlib.Path(corehole_sim_local_dirs[i]).name for i in range(len(corehole_sim_local_dirs))],
        "absorbing_atom" : absorbing_atom
    }
