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

username = "ckelly"
job_db = f"./{username}_jobs.sql"
poll_freq=120
man = WorkflowManager(poll_freq=poll_freq, filename=job_db)

database = getStructureFromMaterialsProject("mp-390")

man.start()
time=10800
#time=600
queue="regular"
#queue="debug"
workflow_meta = submitWorkflow(username="ckelly", machine="perlmutter", account="amsc013_g", queue=queue, job_time=time, nodes=1, ranks_per_node=4, gpus_per_rank=1, 
                               database=database, absorbing_atom="Ti",
                               vasp_pseudopotentials_path="/home/ckelly/src/Lightshow/notebooks/VASP_pseudopotentials/PBE",
                               base_dir_local="/home/ckelly/src/Lightshow/notebooks/local_test_dir/local",
                               base_dir_remote="/global/cfs/cdirs/amsc013/ckelly/agent_safe_dir/XANESsimulateIRI",
                               man=man                               
                               )
status = waitForWorkflowCompletion(man, workflow_meta, sleep_time=poll_freq)  #no point checking more often than we poll
man.stop()

if status != ActionStatus.COMPLETED:
    raise Exception(f"XANES workflow did not complete: {status.name}")

# Completion includes automatic postprocessing; load the persisted result.
spectrum = np.load(workflow_meta["spectrum_path"])

