
from amscjobmanager.compute_actions import ExecuteJobComputeAction
from amscjobmanager.api_general import remoteMkdir
from amscjobmanager.manager import WorkflowManager
from amscjobmanager.globals import addSandboxDirs
from amscjobmanager.api_actions import APIAction
from time import time_ns
import pathlib

from lightshow import Database

from .VASP_setup import generateVASPInputs
from .iri_utils import tarAndUpload
from .postprocess_workflow import PostprocessSpectrum
from .job_scripts import (neutralSimLocalTestPrelaunch, coreSimLocalTestPrelaunch,
                         neutralSimScriptGenerateOutputs, coreholeSimScriptGenerateOutput,
                         getMachineSetup)

def batchCommand(vasp_config, ranks, gpus):
    if vasp_config["batch_system"] == "slurm":
        return f"""
srun -n {ranks} -G {gpus} {vasp_config["extra_launcher_opts"]} {vasp_config["executable"]}
"""     
    else:
        raise NotImplementedError("SLURM only supported")


def submitWorkflow(username, machine, account, queue, job_time, 
                   nodes, ranks_per_node, gpus_per_rank,
                   database: Database, absorbing_atom,
                   vasp_pseudopotentials_path,
                   base_dir_local, base_dir_remote,
                   man: WorkflowManager,
                   **kwargs
                   )->dict:
    """Submit parallel calculations and a dependent, durable postprocessing job.

    Return metadata containing compute job_ids/job_descr, postprocess_job_id,
    and spectrum_path (an absolute manager-host NumPy output filename).
    database contains exactly one material; its key determines the local
    material directory name. kwargs may select local test input or override
    delta_ref, E_onset, and E_range. Keep manager configuration and result paths
    on restart.
    """
    if "do_local_test" in kwargs:
        assert "local_test_input_dir" in kwargs
        assert machine == "local"
    
    base_dir_local = str(pathlib.Path(base_dir_local).resolve())
    if machine == "local":
        base_dir_remote = str(pathlib.Path(base_dir_remote).resolve())
    tns = str(time_ns())
    overall_workflow_name = f"xanes_simulate_{username}_{tns}" #dictates the local and remote base job directories

    addSandboxDirs({ "local": base_dir_local }) #do on separate lines in case machine=="local", in which case one would be ignored
    addSandboxDirs({machine: base_dir_remote })

    outdir_local = f"{base_dir_local}/{overall_workflow_name}"
    remoteMkdir("local", outdir_local)

    neutral_sim_local_dir, corehole_sim_local_dirs, material_root_dir = generateVASPInputs(database=database, base_outdir=outdir_local, pseudopotentials_path=vasp_pseudopotentials_path, absorbing_atom=absorbing_atom)

    print("Neutral and corehole simulation output directories: ", neutral_sim_local_dir, corehole_sim_local_dirs)

    # Snapshot postprocessing inputs before any calculations are submitted.
    corehole_sim_remote_dirs = [
        f"{base_dir_remote}/{overall_workflow_name}/corehole/{pathlib.Path(p).name}"
        for p in corehole_sim_local_dirs
    ]
    workflow_meta = {
        "overall_workflow_name": overall_workflow_name,
        "machine": machine,
        "neutral_sim_local_dir": neutral_sim_local_dir,
        "neutral_sim_remote_dir": f"{base_dir_remote}/{overall_workflow_name}/neutral",
        "corehole_sim_local_dirs": corehole_sim_local_dirs,
        "corehole_sim_remote_dirs": corehole_sim_remote_dirs,
        "material_root_dir": material_root_dir,
        "job_ids": [], #technically these are workflow IDs but here our workflows are 1-action each
        "job_descr": ["SCF"] + [pathlib.Path(p).name for p in corehole_sim_local_dirs],
        "absorbing_atom": absorbing_atom,
        "spectrum_path": f"{outdir_local}/spectrum.npy",
    }
    for field in ("delta_ref", "E_onset", "E_range"):
        if field in kwargs:
            workflow_meta[field] = kwargs[field]
    postprocess = PostprocessSpectrum.fromWorkflowMetadata(workflow_meta)
    workflow_meta.update(site_weights=postprocess.site_weights, delta_ref=postprocess.delta_ref,
                         gamma=postprocess.gamma, grid_points=postprocess.grid_points,
                         E_onset=postprocess.E_onset, E_range=postprocess.E_range)

    #Create a new unique directory to put the output into
    outdir_remote = f"{base_dir_remote}/{overall_workflow_name}"
    remoteMkdir(machine, outdir_remote)

    #Neutral potential simulation
    neutral_sim_remote_dir = outdir_remote + "/neutral"
    remoteMkdir(machine, neutral_sim_remote_dir)

    neutral_sim_tar = f"/tmp/neutral_sim.tar.gz"
    tarAndUpload(machine, neutral_sim_tar, neutral_sim_local_dir, neutral_sim_remote_dir)
    
    ranks=ranks_per_node*nodes
    gpus=ranks*gpus_per_rank

    if "do_local_test" in kwargs:
        prelaunch = neutralSimLocalTestPrelaunch(kwargs["local_test_input_dir"] + "/SCF")
        executable = 'date'
    else:
        vasp_config = getMachineSetup(machine)
        prelaunch = f"""
{vasp_config["prelaunch"]}
tar -xvzf neutral_sim.tar.gz
{batchCommand(vasp_config, ranks, gpus)}
        """
        executable = "date"

    job_ids = workflow_meta["job_ids"]
    producer_keys = [f"{overall_workflow_name}/SCF"]
    with man as m:        
        j = m.enqueueWorkflow(
            ExecuteJobComputeAction(machine=machine, account=account, queue=queue, time=str(job_time), nodes=nodes,
                                    executable=executable, arguments=[], rundir=neutral_sim_remote_dir, ranks_per_node=ranks_per_node, gpus_per_rank=gpus_per_rank, 
                                    pre_launch=prelaunch, post_launch=neutralSimScriptGenerateOutputs(),
                                    producer_key=producer_keys[0])
        )        
        job_ids.append(j)

    #For core-hole simulations there are potentially multiple DFT calculations
    core_sim_base_dir_remote = outdir_remote + "/corehole"
    remoteMkdir(machine, core_sim_base_dir_remote)

    for csdir, remote_dir in zip(corehole_sim_local_dirs, corehole_sim_remote_dirs):
        name = pathlib.Path(csdir).name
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
{batchCommand(vasp_config, ranks, gpus)}
            """            
            executable = "date"   #vasp_config["executable"]
            


        producer_keys.append(f"{overall_workflow_name}/corehole/{name}")
        with man as m:
            j = m.enqueueWorkflow(
                ExecuteJobComputeAction(machine=machine, account=account, queue=queue, time=str(job_time), nodes=nodes,
                                        executable=executable, arguments=[], rundir=remote_dir, ranks_per_node=ranks_per_node, gpus_per_rank=gpus_per_rank, 
                                        pre_launch=prelaunch, post_launch=coreholeSimScriptGenerateOutput(),
                                        producer_key=producer_keys[-1])
            )            
            job_ids.append(j)

    # Every producer is registered before the all-branches consumer is queued.
    depends_on = []
    for key in producer_keys:
        if depends_on:
            depends_on.append("AND")
        depends_on.append(key)
    with man as m:
        workflow_meta["postprocess_job_id"] = m.enqueueWorkflow(
            APIAction([postprocess], depends_on=depends_on,
                      producer_key=f"{overall_workflow_name}/spectrum")
        )
    return workflow_meta
