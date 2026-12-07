"""Numerical equivalence, dependency wiring and process-death recovery for XANES."""

import io
import json
from pathlib import Path
import pickle
import subprocess
import sys
import tarfile
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from lightshow import Database
from lightshow.postprocess.broaden import SiteSpectrum
from scipy.interpolate import CubicSpline

from amscjobmanager.action_manager import ActionStatus
from amscjobmanager.api_actions import APIAction
from amscjobmanager.workflow_data import WorkflowData
from amscjobmanager.manager import WorkflowManager
from xanessimulateiri.VASP_setup import getAbsorbingAtomsSites, parseMultiplicities
from xanessimulateiri.postprocess_workflow import (
    DEFAULT_DELTA_REF_BY_ABSORBING_ATOM,
    PostprocessSpectrum,
    postProcessWorkflow,
)
from xanessimulateiri.query_workflow import getWorkflowStatus, waitForWorkflowCompletion
from xanessimulateiri.submit_workflow import submitWorkflow


class ReferencePostprocessingTests(unittest.TestCase):
    fixtures = Path(__file__).resolve().parent / 'fixtures'

    def test_anatase_postprocessing_matches_reference(self):
        self.assertSpectrumMatchesReference(
            self.fixtures / 'mp-390', 'anatase_VASP.npy', ['000_Ti'],
            site_weights=[('000_Ti', 1.0)],
        )

    def test_ti_foil_postprocessing_matches_reference(self):
        fixture = self.fixtures / 'mp-72'
        sites = sorted(getAbsorbingAtomsSites(str(fixture / 'VASP'), 'Ti'))
        multiplicities = parseMultiplicities(fixture / 'multiplicity.json')
        # The reference stores the multiplicity-weighted sum. Divide by the total
        # for the simulated sites (currently 1 + 2 = 3) to get the weighted average.
        reference_divisor = sum(float(multiplicities[str(index)]) for index, _ in sites)
        self.assertSpectrumMatchesReference(
            fixture, 'tifoil_VASP.npy', [Path(path).name for _, path in sites],
            reference_divisor=reference_divisor,
        )

    def assertSpectrumMatchesReference(self, fixture, reference_name, corehole_sites,
                                       *, site_weights=None, reference_divisor=1):
        material_id = fixture.name
        remote = fixture / 'VASP'
        reference = np.load(fixture / reference_name, allow_pickle=False)
        with tempfile.TemporaryDirectory() as directory:
            local = Path(directory)
            metadata = {
                'machine': 'local',
                'neutral_sim_local_dir': str(local / 'SCF'),
                'neutral_sim_remote_dir': str(remote / 'SCF'),
                'corehole_sim_local_dirs': [str(local / site) for site in corehole_sites],
                'corehole_sim_remote_dirs': [str(remote / site) for site in corehole_sites],
                'material_root_dir': str(fixture),
                'absorbing_atom': 'Ti',
                'spectrum_path': str(local / 'spectrum.npy'),
            }
            if site_weights is not None:
                metadata['site_weights'] = site_weights
            operation = PostprocessSpectrum.fromWorkflowMetadata(metadata)
            operation.execute(workflow_id=1)
            actual = np.load(operation.output_path, allow_pickle=False)
            for site in ('SCF', *corehole_sites):
                archive = Path(site) / 'xanes_results.tar.gz'
                self.assertEqual((local / archive).read_bytes(), (remote / archive).read_bytes())
                self.assertTrue((local / site / 'xanes_results.json').is_file())

        start = max(actual[0, 0], reference[0, 0])
        stop = min(actual[-1, 0], reference[-1, 0])
        self.assertLess(start, stop, 'The spectra must overlap in energy')
        energy = np.linspace(start, stop, 2000)
        actual_intensity = CubicSpline(actual[:, 0], actual[:, 1], extrapolate=False)(energy)
        reference_intensity = CubicSpline(
            reference[:, 0], reference[:, 1] / reference_divisor, extrapolate=False
        )(energy)
        mse = np.mean((actual_intensity - reference_intensity) ** 2)
        print(f'{material_id} postprocessing MSE over {start:.3f}–{stop:.3f} eV = {mse:.6e}')
        self.assertLess(mse, 1e-24, f'{material_id} spectrum differs from {reference_name}')


class PostprocessingTests(unittest.TestCase):
    def setUp(self):
        """Create two core-hole result archives and neutral energy on local storage."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.sites = {
            '000_Ti': {'ecbm': 2., 'ecore': -1., 'total_energy': -8.,
                       'spectrum_energies': [0., 1., 2.], 'spectrum_values': [0., 1., 0.]},
            '001_Ti': {'ecbm': 3., 'ecore': -1., 'total_energy': -7.,
                       'spectrum_energies': [0., 1., 2.], 'spectrum_values': [0., 2., 0.]},
        }
        for name, data in {'SCF': {'total_energy': -10.}, **self.sites}.items():
            directory = self.root / 'remote' / name
            directory.mkdir(parents=True)
            content = json.dumps(data).encode()
            with tarfile.open(directory / 'xanes_results.tar.gz', 'w:gz') as archive:
                info = tarfile.TarInfo('xanes_results.json')
                info.size = len(content)
                archive.addfile(info, io.BytesIO(content))
        self.meta = {
            'machine': 'local',
            'neutral_sim_local_dir': str(self.root / 'local' / 'SCF'),
            'neutral_sim_remote_dir': str(self.root / 'remote' / 'SCF'),
            'corehole_sim_local_dirs': [str(self.root / 'local' / n) for n in self.sites],
            'corehole_sim_remote_dirs': [str(self.root / 'remote' / n) for n in self.sites],
            'material_root_dir': str(self.root / 'material'), 'absorbing_atom': 'Ti',
            'site_weights': [('000_Ti', .25), ('001_Ti', .75)],
            'spectrum_path': str(self.root / 'spectrum.npy'),
        }

    def test_numerics_and_replay_use_default_energy_window(self):
        """Align, broaden and weight the spectra on the default Ti grid."""
        operation = PostprocessSpectrum.fromWorkflowMetadata(self.meta)
        # Both sites have the same alignment shift for these fixture energies.
        energies = np.array([0., 1., 2.]) - 1. + 5108.59 + 5.5
        grid = np.linspace(4964.504, 4999.504, 1000)
        expected = sum(
            SiteSpectrum(np.column_stack((energies, self.sites[name]['spectrum_values']))).broaden(
                grid, method='Lorentzian', gamma=.89) * weight
            for name, weight in self.meta['site_weights']
        )
        operation.execute(1)
        np.testing.assert_allclose(np.load(operation.output_path), np.column_stack((grid, expected)))
        Path(operation.output_path).write_bytes(b'partial')
        operation.execute(1)
        np.testing.assert_allclose(np.load(operation.output_path), postProcessWorkflow(self.meta))
        self.assertEqual(list(self.root.glob('tmp*.npy')), [])

    def test_alignment_reference_uses_absorbing_atom_unless_overridden(self):
        self.meta['absorbing_atom'] = 'Fe'
        with self.assertRaisesRegex(ValueError, "No default delta_ref for 'Fe'"):
            PostprocessSpectrum.fromWorkflowMetadata(self.meta)
        with patch.dict(DEFAULT_DELTA_REF_BY_ABSORBING_ATOM, {'Fe': 100.}):
            operation = PostprocessSpectrum.fromWorkflowMetadata(self.meta)
            self.assertEqual(operation.delta_ref, 100.)
        operation = PostprocessSpectrum.fromWorkflowMetadata(dict(self.meta, delta_ref=0.))
        self.assertEqual(operation.delta_ref, 0.)

    def test_onset_defaults_to_the_absorbing_atom(self):
        metadata = dict(self.meta, absorbing_atom='Fe', delta_ref=0.)
        operation = PostprocessSpectrum.fromWorkflowMetadata(metadata)
        self.assertEqual(operation.E_onset, 7111.23)
        self.assertEqual(operation.E_range, 35.)

    def test_previously_queued_operation_keeps_its_original_grid(self):
        operation = PostprocessSpectrum.fromWorkflowMetadata(self.meta)
        del operation.E_onset
        del operation.E_range
        restored = pickle.loads(pickle.dumps(operation))
        grid = restored.calculateSpectrum()[:, 0]
        np.testing.assert_allclose(grid, np.linspace(5113.09, 5115.09, 1000))

    def test_inputs_are_snapshotted_and_invalid_sites_fail(self):
        """Capture setup weights/settings at construction, independent of setup files."""
        self.meta.pop('site_weights')
        self.meta.update(delta_ref=20., gamma=1.2, grid_points=32, E_onset=18., E_range=4.)
        with patch('xanessimulateiri.postprocess_workflow.getAbsorbingAtomsWeights',
                   return_value=[('000_Ti', .25), ('001_Ti', .75)]) as weights:
            operation = PostprocessSpectrum.fromWorkflowMetadata(self.meta)
        weights.assert_called_once_with(self.meta['material_root_dir'], 'Ti')
        self.meta['corehole_sim_remote_dirs'].clear()
        self.meta['gamma'] = 99.
        self.meta['E_onset'] = 100.
        self.meta['E_range'] = 50.
        restored = pickle.loads(pickle.dumps(operation))
        self.assertEqual(restored.gamma, 1.2)
        spectrum = restored.calculateSpectrum()
        self.assertEqual(spectrum.shape, (32, 2))
        np.testing.assert_allclose(spectrum[:, 0], np.linspace(18., 22., 32))
        restored.site_weights = [('000_Ti', 1.)]
        with self.assertRaisesRegex(ValueError, 'weights'):
            restored.calculateSpectrum()

    def test_failed_collection_does_not_replace_completed_output(self):
        """A failed archive extraction fails the action and retains prior output."""
        operation = PostprocessSpectrum.fromWorkflowMetadata(self.meta)
        previous = np.array([[1., 2.]])
        np.save(operation.output_path, previous)
        (Path(operation.neutral_sim_remote_dir) / 'xanes_results.tar.gz').write_bytes(b'broken archive')
        database = self.root / 'failure.sqlite'
        jobs = WorkflowData(database)
        try:
            job_id = jobs.enqueueWorkflow(APIAction([operation]))
            jobs.startWorkflows([job_id])
            deadline = time.monotonic() + 5
            while jobs.workflowStatus(job_id) != ActionStatus.FAILED:
                jobs.progress()
                if time.monotonic() > deadline:
                    self.fail('failed extraction was not recorded')
                time.sleep(.01)
            np.testing.assert_array_equal(np.load(operation.output_path), previous)
        finally:
            jobs.stopWorkers()
            jobs.conn.close()

    def test_killed_manager_recovers_without_submission_state(self):
        """Kill a worker after writing output but before checkpoint, then restart Python."""
        operation = PostprocessSpectrum.fromWorkflowMetadata(self.meta)
        database = self.root / 'jobs.sqlite'
        jobs = WorkflowData(database)
        job_id = jobs.enqueueWorkflow(APIAction([operation]))
        jobs.stopWorkers()
        jobs.conn.close()
        # This process dies inside the real worker, leaving only SQLite and files.
        crash_script = '''
import os, sys, time
from amscjobmanager.action_manager import ActionStatus
from amscjobmanager.api_action_manager import APIActions
from amscjobmanager.workflow_data import WorkflowData

def crash(self, point):
    if point == 'api_operation_0_completed':
        os._exit(73)
APIActions._maybeSimulateCrash = crash
jobs = WorkflowData(sys.argv[1])
workflow_id = int(sys.argv[2])
jobs.startWorkflows([workflow_id])
deadline = time.monotonic() + 15
while time.monotonic() < deadline:
    jobs.progress()
    status = jobs.workflowStatus(workflow_id)
    if status in (ActionStatus.COMPLETED, ActionStatus.FAILED, ActionStatus.CANCELED):
        break
    time.sleep(.01)
raise RuntimeError(f'worker did not reach crash point (status: {jobs.workflowStatus(workflow_id).name})')
'''
        crashed = subprocess.run([sys.executable, '-c', crash_script, str(database), str(job_id)],
                                 capture_output=True, text=True, timeout=30)
        self.assertEqual(crashed.returncode, 73, crashed.stdout + crashed.stderr)
        expected = np.load(operation.output_path)
        Path(operation.output_path).write_bytes(b'interrupted file')
        # No original metadata, operation object, or patched weight reader in this process.
        recovery_script = '''
import sys, time
from amscjobmanager.action_manager import ActionStatus
from amscjobmanager.workflow_data import WorkflowData
jobs = WorkflowData(sys.argv[1])
try:
    deadline = time.monotonic() + 15
    while jobs.workflowStatus(int(sys.argv[2])) != ActionStatus.COMPLETED:
        jobs.progress()
        if time.monotonic() > deadline:
            raise RuntimeError('recovery did not complete')
        time.sleep(.01)
finally:
    jobs.stopWorkers()
    jobs.conn.close()
'''
        recovered = subprocess.run([sys.executable, '-c', recovery_script, str(database), str(job_id)],
                                   capture_output=True, text=True, timeout=30)
        self.assertEqual(recovered.returncode, 0, recovered.stdout + recovered.stderr)
        np.testing.assert_allclose(np.load(operation.output_path), expected)

    def test_submission_joins_distinct_campaign_keys(self):
        """Queue the persisted snapshot after every compute producer is registered."""
        manager = MagicMock(spec_set=WorkflowManager)
        jobs = MagicMock(spec_set=WorkflowData)
        manager.__enter__.return_value = jobs
        jobs.enqueueWorkflow.side_effect = [1, 2, 3, 4, 5, 6, 7, 8]
        neutral = self.meta['neutral_sim_local_dir']
        coreholes = self.meta['corehole_sim_local_dirs']
        with patch('xanessimulateiri.submit_workflow.generateVASPInputs',
                   return_value=(neutral, coreholes, self.meta['material_root_dir'])) as generate_inputs, \
             patch('xanessimulateiri.submit_workflow.remoteMkdir'), \
             patch('xanessimulateiri.submit_workflow.tarAndUpload'), \
             patch('xanessimulateiri.submit_workflow.addSandboxDirs'), \
             patch('xanessimulateiri.postprocess_workflow.getAbsorbingAtomsWeights',
                   return_value=self.meta['site_weights']):
            arguments = dict(username='test', machine='local', account='', queue='', job_time=60,
                             nodes=1, ranks_per_node=1, gpus_per_rank=0, database=Database(structures={}, metadata={}, supercells={}),
                             absorbing_atom='Ti', vasp_pseudopotentials_path='unused',
                             base_dir_local=str(self.root / 'submit'), base_dir_remote=str(self.root / 'remote'),
                             man=manager, do_local_test=True, local_test_input_dir=str(self.root / 'fixtures'))
            first = submitWorkflow(**arguments)
            second = submitWorkflow(**arguments, delta_ref=20., E_onset=18., E_range=4.)
        self.assertTrue(all(call.kwargs['database'] is arguments['database']
                            for call in generate_inputs.call_args_list))
        calls = [call.args[0] for call in jobs.enqueueWorkflow.call_args_list]
        keys = [action.producer_key for action in calls[:3]]
        self.assertEqual(len(set(keys)), 3)
        self.assertEqual(calls[3].depends_on, [keys[0], 'AND', keys[1], 'AND', keys[2]])
        self.assertIsInstance(calls[3].operations[0], PostprocessSpectrum)
        self.assertEqual((first['E_onset'], first['E_range']), (4964.504, 35.))
        self.assertEqual((second['E_onset'], second['E_range']), (18., 4.))
        operation = calls[7].operations[0]
        self.assertEqual((operation.delta_ref, operation.E_onset, operation.E_range), (20., 18., 4.))
        self.assertEqual(first['postprocess_job_id'], 4)
        self.assertEqual(first['job_ids'], [1, 2, 3])
        self.assertTrue(set(keys).isdisjoint(action.producer_key for action in calls[4:7]))
        self.assertNotEqual(first['spectrum_path'], second['spectrum_path'])

    def test_status_includes_postprocessing_and_terminal_failures(self):
        """Wait for postprocessing, but report failed/canceled producers promptly."""
        manager = MagicMock(spec_set=WorkflowManager)
        jobs = MagicMock(spec_set=WorkflowData)
        manager.__enter__.return_value = jobs
        jobs.headActionStatus.return_value = (ActionStatus.PENDING, None)
        meta = {'job_ids': [1], 'job_descr': ['SCF'], 'postprocess_job_id': 2}
        for states, expected in [
            ([ActionStatus.COMPLETED, ActionStatus.PENDING], ActionStatus.PENDING),
            ([ActionStatus.COMPLETED, ActionStatus.COMPLETED], ActionStatus.COMPLETED),
            ([ActionStatus.FAILED, ActionStatus.PENDING], ActionStatus.FAILED),
            ([ActionStatus.COMPLETED, ActionStatus.FAILED], ActionStatus.FAILED),
            ([ActionStatus.CANCELED, ActionStatus.PENDING], ActionStatus.CANCELED),
        ]:
            with self.subTest(states=states):
                jobs.workflowStatus.side_effect = states
                status, details = getWorkflowStatus(manager, meta)
                self.assertEqual(status, expected)
                self.assertIn('postprocess', details)
        jobs.workflowStatus.side_effect = [ActionStatus.CANCELED, ActionStatus.PENDING]
        self.assertEqual(waitForWorkflowCompletion(manager, meta, sleep_time=0), ActionStatus.CANCELED)

    def test_wait_exits_when_postprocessing_finishes(self):
        """Poll the renamed status method until pending postprocessing completes."""
        manager = MagicMock(spec_set=WorkflowManager)
        workflows = MagicMock(spec_set=WorkflowData)
        manager.__enter__.return_value = workflows
        workflows.headActionStatus.return_value = (ActionStatus.PENDING, None)
        workflows.workflowStatus.side_effect = [
            ActionStatus.COMPLETED, ActionStatus.PENDING,
            ActionStatus.COMPLETED, ActionStatus.COMPLETED,
        ]
        meta = {'job_ids': [1], 'job_descr': ['SCF'], 'postprocess_job_id': 2}
        with patch('xanessimulateiri.query_workflow.time.sleep') as sleep:
            self.assertEqual(waitForWorkflowCompletion(manager, meta), ActionStatus.COMPLETED)
        sleep.assert_called_once_with(5)
        self.assertEqual(workflows.workflowStatus.call_count, 4)


if __name__ == '__main__':
    unittest.main()
