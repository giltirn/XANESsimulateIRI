from xanessimulateiri.submit_workflow import submitWorkflow
from xanessimulateiri.VASP_setup import getStructureFromMaterialsProject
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

database = getStructureFromMaterialsProject("mp-72")

man.start()
workflow_meta = submitWorkflow(username="ckelly", machine="local", account="", queue="", job_time=600, nodes=1, ranks_per_node=1, gpus_per_rank=0, 
                               database=database, absorbing_atom="Ti",
                               vasp_pseudopotentials_path="/home/ckelly/src/Lightshow/notebooks/VASP_pseudopotentials/PBE",
                               base_dir_local="/home/ckelly/src/Lightshow/notebooks/local_test_dir/local",
                               base_dir_remote="/home/ckelly/src/Lightshow/notebooks/local_test_dir/remote",
                               man=man,
                               do_local_test=True,
                               local_test_input_dir="/home/ckelly/src/Lightshow/notebooks/local_test_dir/mp-72/VASP"
                               )
status = waitForWorkflowCompletion(man, workflow_meta)
man.stop()

if status != ActionStatus.COMPLETED:
    raise Exception(f"XANES workflow did not complete: {status.name}")

# Completion includes automatic postprocessing; load the persisted result.
spectrum = np.load(workflow_meta["spectrum_path"])
