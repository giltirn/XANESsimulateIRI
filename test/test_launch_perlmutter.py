from xanessimulateiri.submit_workflow import submitWorkflow
from xanessimulateiri.query_workflow import waitForWorkflowCompletion, ActionStatus
import numpy as np
from amscjobmanager.manager_config import readManagerConfigFile, setupManager
from amscjobmanager.local_api import setStatusManagerDatabasePath
from amscjobmanager.manager import WorkflowManager
import sys

if len(sys.argv) == 1:
    raise Exception("Must provide the manager configuration JSON")

config = readManagerConfigFile(sys.argv[1])
print(type(config))
setupManager(config)
setStatusManagerDatabasePath(None) #disable the local job database for this test

username = "ckelly"
job_db = f"./{username}_jobs.sql"
man = WorkflowManager(poll_freq=2, filename=job_db)

man.start()
workflow_meta = submitWorkflow(username="ckelly", machine="perlmutter", account="amsc013_g", queue="debug", job_time=120, nodes=1, ranks_per_node=4, gpus_per_rank=1, 
                               structure_path = "/home/ckelly/src/Lightshow/notebooks/local_test_dir/mp-72/POSCAR",
                               structure_name = "TiFoil", absorbing_atom="Ti",
                               vasp_pseudopotentials_path="/home/ckelly/src/Lightshow/notebooks/VASP_pseudopotentials/PBE",
                               base_dir_local="/home/ckelly/src/Lightshow/notebooks/local_test_dir/local",
                               base_dir_remote="/global/cfs/cdirs/mp13/ckelly/agent_safe_dir/XANESsimulateIRI",
                               man=man                               
                               )
status = waitForWorkflowCompletion(man, workflow_meta)
man.stop()

if status != ActionStatus.COMPLETED:
    raise Exception(f"XANES workflow did not complete: {status.name}")

# Completion includes automatic postprocessing; load the persisted result.
spectrum = np.load(workflow_meta["spectrum_path"])
