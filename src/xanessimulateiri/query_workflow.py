from amscjobmanager.action_manager import ActionStatus
from amscjobmanager.manager import WorkflowManager
import time

def getWorkflowStatus(man: WorkflowManager, workflow_meta: dict):
    """Return aggregate ActionStatus and per-job details, including postprocessing.

    man is a WorkflowManager; workflow_meta is submitWorkflow metadata. Older
    metadata without postprocess_job_id continues to describe compute jobs only.
    Failed producers take precedence over canceled or pending consumers.
    """
    complete=set()
    job_ids = list(workflow_meta["job_ids"])
    descriptions = list(workflow_meta["job_descr"])
    if "postprocess_job_id" in workflow_meta:
        job_ids.append(workflow_meta["postprocess_job_id"])
        descriptions.append("postprocess")
    njob = len(job_ids)
    statuses = {}
    failed=False
    canceled=False
    for i in range(njob):
        descr = descriptions[i]
        jid = job_ids[i]
        with man as m:
            status = m.workflowStatus(jid)
            _, head_action_api_status = m.headActionStatus(jid, return_api_status=True)
        if status == ActionStatus.COMPLETED:
            complete.add(jid)
        elif status == ActionStatus.FAILED:
            failed=True
        elif status == ActionStatus.CANCELED:
            canceled=True

        statuses[descr] = {"job_status": status, "head_action_api_status": head_action_api_status}

    workflow_status = ActionStatus.PENDING
    if failed:
        workflow_status = ActionStatus.FAILED
    elif canceled:
        workflow_status = ActionStatus.CANCELED
    elif len(complete) == njob:
        workflow_status = ActionStatus.COMPLETED

    return workflow_status, statuses

def waitForWorkflowCompletion(man: WorkflowManager, workflow_meta: dict, sleep_time=5):
    """Poll man every sleep_time seconds until workflow_meta succeeds or stops.

    Return COMPLETED, FAILED or CANCELED, including the postprocessing outcome.
    """
    while 1:
        workflow_status, statuses = getWorkflowStatus(man, workflow_meta)
        print(f"Workflow status: {workflow_status}. Job statuses: ", statuses)
        if workflow_status in (ActionStatus.COMPLETED, ActionStatus.FAILED, ActionStatus.CANCELED):
            return workflow_status
        time.sleep(sleep_time)                    
