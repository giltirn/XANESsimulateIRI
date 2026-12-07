"""Exercise the actual generated parsers using small mp-72/000_Ti file excerpts."""

import json
import math
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import unittest

from xanessimulateiri.job_scripts import (
    outputParseScripts,
    neutralSimScriptGenerateOutputs,
    coreholeSimScriptGenerateOutput,
)


class OutputParserTests(unittest.TestCase):
    def setUp(self):
        """Copy checked-in excerpts and compile the generated remote Python code."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        fixture = Path(__file__).parent / 'fixtures' / 'vasp_mp-72_000_Ti'
        for filename in ('POTCAR', 'OUTCAR', 'OSZICAR'):
            shutil.copyfile(fixture / filename, self.root / filename)
        self.parsers = {}
        exec(compile(outputParseScripts(), '<outputParseScripts>', 'exec'), self.parsers)

    def test_real_excerpts_produce_expected_energies_and_spectrum(self):
        """Parse the copied energies and average the three diagonal tensor columns."""
        self.assertEqual(self.parsers['getEcore'](self.root), -4864.0371)
        self.assertEqual(self.parsers['getEcbm'](self.root), 8.4066921367)
        self.assertEqual(self.parsers['getTotalEnergy'](self.root), -627.54889)
        energies, spectrum = self.parsers['getXASraw'](self.root)
        self.assertEqual(energies, [4872.528197439263, 4872.544233964185, 4872.560270489106])
        self.assertEqual(len(spectrum), 3)
        for actual, expected in zip(spectrum, [2e-12 / 3., 4e-12, 1.4e-11]):
            self.assertTrue(math.isclose(actual, expected, rel_tol=1e-12))

    def test_missing_files_raise_file_not_found_with_filename(self):
        """All public parsers propagate FileNotFoundError identifying the input."""
        for parser, filename in [('getEcore', 'POTCAR'), ('getEcbm', 'OUTCAR'),
                                 ('getTotalEnergy', 'OSZICAR'), ('getXASraw', 'OUTCAR')]:
            with self.subTest(parser=parser):
                path = self.root / filename
                content = path.read_bytes()
                path.unlink()
                with self.assertRaises(FileNotFoundError) as caught:
                    self.parsers[parser](self.root)
                self.assertEqual(caught.exception.filename, str(path))
                path.write_bytes(content)

    def test_missing_scalar_sections_raise_value_error(self):
        """Existing empty/unrelated files must not silently yield None."""
        for parser, filename, field in [('getEcore', 'POTCAR', 'core energy'),
                                        ('getEcbm', 'OUTCAR', 'Fermi energy'),
                                        ('getTotalEnergy', 'OSZICAR', 'total energy')]:
            for content in ('', 'unrelated output\n'):
                with self.subTest(parser=parser, content=content):
                    (self.root / filename).write_text(content)
                    with self.assertRaisesRegex(ValueError, filename + '.*' + field):
                        self.parsers[parser](self.root)

    def test_missing_or_invalid_scalar_values_raise_value_error(self):
        """Truncated fields, bad numbers and non-finite values give useful errors."""
        cases = [
            ('getEcore', 'POTCAR', 'core energy', 'Atomic configuration\n1 0 0.50 {value}\n'),
            ('getEcbm', 'OUTCAR', 'Fermi energy', 'Fermi energy: {value}\n'),
            ('getTotalEnergy', 'OSZICAR', 'total energy', '1 F= -.62758256E+03 E0= {value}\n'),
        ]
        for parser, filename, field, template in cases:
            for value in ('', 'not-a-number', 'NaN', 'inf', '1.2.3'):
                with self.subTest(parser=parser, value=value):
                    (self.root / filename).write_text(template.format(value=value))
                    with self.assertRaisesRegex(ValueError, filename + '.*' + field):
                        self.parsers[parser](self.root)

    def test_spectrum_requires_a_table_with_numeric_rows(self):
        """Missing/empty sections and malformed rows cannot produce partial spectra."""
        outcar = (self.root / 'OUTCAR').read_text()
        header = outcar[:outcar.index('   4872.')]
        cases = [
            '', 'unrelated output\n', header,
            header + '1.0 2.0 3.0\n',
            header + '1.0 broken 3.0 4.0 0 0 0\n',
            header + 'NaN 2 3 4 0 0 0\n',
            header + '1 2 3 4 0 inf 0\n',
            # A corrupt later row must also fail instead of skipping bad data.
            outcar.rstrip() + '\n4873.0 bad 1 1 0 0 0\n',
            outcar.rstrip() + '\n4873.0 1 1\n',
        ]
        for index, content in enumerate(cases):
            with self.subTest(case=index):
                (self.root / 'OUTCAR').write_text(content)
                with self.assertRaisesRegex(ValueError, 'OUTCAR.*imaginary dielectric'):
                    self.parsers['getXASraw'](self.root)

    def test_generated_shell_scripts_package_valid_results(self):
        """Execute both complete remote snippets and inspect JSON and tar output."""
        for factory in (neutralSimScriptGenerateOutputs, coreholeSimScriptGenerateOutput):
            with self.subTest(script=factory.__name__):
                result = subprocess.run(['bash', '-c', factory()], cwd=self.root,
                                        capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)
                output = json.loads((self.root / 'xanes_results.json').read_text())
                self.assertEqual(output['total_energy'], -627.54889)
                if factory is coreholeSimScriptGenerateOutput:
                    self.assertEqual(output['ecore'], -4864.0371)
                    self.assertEqual(len(output['spectrum_values']), 3)
                with tarfile.open(self.root / 'xanes_results.tar.gz') as archive:
                    self.assertEqual(json.load(archive.extractfile('xanes_results.json')), output)

    def test_python_failure_stops_shell_before_packaging_stale_results(self):
        """A stale JSON file cannot hide a parsing exception behind successful tar."""
        (self.root / 'OSZICAR').write_text('incomplete run\n')
        (self.root / 'xanes_results.json').write_text('{"stale": true}')
        archive = self.root / 'xanes_results.tar.gz'
        for factory in (neutralSimScriptGenerateOutputs, coreholeSimScriptGenerateOutput):
            with self.subTest(script=factory.__name__):
                result = subprocess.run(['bash', '-c', factory()], cwd=self.root,
                                        capture_output=True, text=True, timeout=10)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn('ValueError', result.stderr)
                self.assertIn('OSZICAR', result.stderr)
                self.assertFalse(archive.exists())
                self.assertEqual(json.loads((self.root / 'xanes_results.json').read_text()), {'stale': True})


if __name__ == '__main__':
    unittest.main()
