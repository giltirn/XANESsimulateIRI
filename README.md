# XANESsimulateIRI

`submitWorkflow` submits the neutral and core-hole calculations in parallel, then
queues an in-process `PostprocessSpectrum` operation inside an AmSCjobManager
`APIAction`. Each calculation publishes a distinct campaign-specific dependency
key. Postprocessing waits for all calculations, including their result-generating
post-launch scripts, to finish successfully.

Use a current AmSCjobManager checkout supporting `WorkflowManager`,
`WorkflowData`, and application-defined Python operations derived from
`APIActionStageBase`. The test command below uses
`../AmSCjobManager_frozen/AmSCjobManager`.

```python
import numpy as np
from amscjobmanager.action_manager import ActionStatus
from xanessimulateiri.query_workflow import waitForWorkflowCompletion

# workflow_meta = submitWorkflow(..., man=manager)
status = waitForWorkflowCompletion(manager, workflow_meta)
if status != ActionStatus.COMPLETED:
    raise RuntimeError(f"XANES workflow ended with {status.name}")
spectrum = np.load(workflow_meta["spectrum_path"])
```

The spectrum has 1000 rows and two columns: aligned energy in eV and weighted
intensity. Existing `job_ids`/`job_descr` fields still describe the calculations;
`postprocess_job_id` identifies the separate postprocessing workflow. Aggregate
status includes that workflow, so completion means the saved spectrum is ready.
A failed calculation is reported even though its dependent consumer stays pending.
Canceled calculations also terminate the waiting loop.

## Restart and replay

The queued operation stores absolute local paths, remote result paths, normalized
site weights, alignment reference, broadening width, grid size and output path.
Weights are captured from the generated setup at submission; execution does not
need to rediscover multiplicities or read submission-time globals.

Restart with the same persistent manager database, importable XANESsimulateIRI
and Lightshow packages, and the normal manager configuration/authentication.
Restore sandbox roots in that configuration, including local and remote base
directories registered during submission. Keep remote result archives and local
storage available. The submitting process and its in-memory metadata are not
required for automatic recovery.

An interrupted postprocessing operation downloads and processes its inputs again.
It writes `spectrum.npy` through a temporary file and atomic replacement, so a
crash before the manager commits completion can safely replay it. The operation
runs in the manager's interpreter; it does not launch a separate Python process.

`postProcessWorkflow(workflow_meta)` remains available for manual processing and
returns the spectrum array directly, without saving it. New submissions already
queue postprocessing automatically, so callers should load `spectrum_path`.

## Focused tests

From the workspace root, with the Lightshow environment active:

```bash
PYTHONPATH="$PWD/AmSCjobManager_frozen/AmSCjobManager/src:$PWD/XANESsimulateIRI/src" \
    python -m unittest discover -s XANESsimulateIRI/test -p test_postprocessing.py
```

These tests use local archives, verify the numerical calculation and dependency
wiring, and kill/restart a manager process after output creation but before its
operation checkpoint commits. No remote compute allocation is required.
