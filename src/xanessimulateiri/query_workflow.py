from amscjobmanager.action_manager import ActionStatus
from amscjobmanager.manager import JobManager
import time

def getWorkflowStatus(man: JobManager, workflow_meta: dict):
    complete=set()
    njob = len(workflow_meta["job_ids"])
    statuses = {}
    failed=False
    for i in range(njob):
        descr =  workflow_meta["job_descr"][i]
        jid = workflow_meta["job_ids"][i]
        with man as m:
            status = m.jobStatus(jid)
            _, head_action_api_status = m.headActionStatus(jid, return_api_status=True)
        if status == ActionStatus.COMPLETED:
            complete.add(jid)
        elif status == ActionStatus.FAILED:
            failed=True

        statuses[descr] = {"job_status": status, "head_action_api_status": head_action_api_status}

    workflow_status = ActionStatus.PENDING
    if failed:
        workflow_status = ActionStatus.FAILED
    elif len(complete) == njob:
        workflow_status = ActionStatus.COMPLETED

    return workflow_status, statuses

def waitForWorkflowCompletion(man: JobManager, workflow_meta: dict, sleep_time=5):
    while 1:
        workflow_status, statuses = getWorkflowStatus(man, workflow_meta)
        print(f"Workflow status: {workflow_status}. Job statuses: ", statuses)
        if workflow_status in (ActionStatus.COMPLETED, ActionStatus.FAILED):
            return workflow_status
        time.sleep(sleep_time)                    
