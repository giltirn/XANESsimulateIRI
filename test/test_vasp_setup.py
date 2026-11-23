"""Generate real VASP inputs from the local mp-72 structure and a downloaded database."""

from pathlib import Path
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from lightshow import Database
from pymatgen.core.structure import Structure
from pymatgen.io.vasp.inputs import Incar, Poscar

from xanessimulateiri.VASP_setup import (
    generateVASPInputs,
    getStructureFromMaterialsProject,
    getStructureFromFile,
    getAbsorbingAtomsWeights,
)


class VASPSetupTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Locate the workspace's mp-72 structure and licensed POTCAR library."""
        lightshow = Path(__file__).resolve().parents[2] / 'Lightshow'
        cls.structure_path = lightshow / 'notebooks/local_test_dir/mp-72/POSCAR'
        cls.potentials = lightshow / 'notebooks/VASP_pseudopotentials/PBE'
        if not cls.structure_path.is_file() or not (cls.potentials / 'Ti' / 'POTCAR').is_file():
            raise unittest.SkipTest('Requires the local mp-72 structure and VASP POTCAR library')

    def test_structure_file_mp72_writes_neutral_and_corehole_inputs(self):
        """Use mp-72's POSCAR to create usable VASP inputs and multiplicities."""
        with tempfile.TemporaryDirectory() as root:
            database = getStructureFromFile(self.structure_path, name='mp-72')
            self.assertEqual(set(database.structures), {'mp-72'})
            self.assertEqual(list(Path(root).iterdir()), [])
            neutral, coreholes, material = generateVASPInputs(
                database=database, base_outdir=root,
                pseudopotentials_path=self.potentials, absorbing_atom='Ti',
            )
            self.assertEqual(Path(material), Path(root) / 'mp-72')
            self.assertEqual(Path(neutral), Path(material) / 'VASP' / 'SCF')
            self.assertTrue(coreholes)
            for directory in [neutral, *coreholes]:
                for filename in ('INCAR', 'POSCAR', 'POTCAR', 'KPOINTS'):
                    self.assertTrue((Path(directory) / filename).is_file(), (directory, filename))
                structure = Poscar.from_file(Path(directory) / 'POSCAR').structure
                self.assertEqual({str(element) for element in structure.composition.elements}, {'Ti'})
                self.assertTrue(Incar.from_file(Path(directory) / 'INCAR'))
            weights = getAbsorbingAtomsWeights(material, 'Ti')
            self.assertEqual({name for name, _ in weights}, {Path(p).name for p in coreholes})
            self.assertAlmostEqual(sum(weight for _, weight in weights), 1.)

    def test_materials_project_database_writes_under_material_id(self):
        """Mock only the remote fetch; generate VASP inputs using the returned Database."""
        database = Database(
            structures={'mp-72': Structure.from_file(self.structure_path)},
            metadata={'mp-72': {'origin': 'Materials Project'}}, supercells={},
        )
        with tempfile.TemporaryDirectory() as root, patch(
            'xanessimulateiri.VASP_setup.Database.from_materials_project', return_value=database
        ) as fetch:
            downloaded = getStructureFromMaterialsProject('mp-72', api_key='test-key')
            fetch.assert_called_once_with(material_ids=['mp-72'], api_key='test-key')
            self.assertIs(downloaded, database)
            self.assertEqual(list(Path(root).iterdir()), [])
            neutral, coreholes, material = generateVASPInputs(
                database=downloaded, base_outdir=root, pseudopotentials_path=self.potentials,
                absorbing_atom='Ti',
            )
            self.assertEqual(Path(material), Path(root) / 'mp-72')
            self.assertTrue((Path(neutral) / 'POTCAR').is_file())
            self.assertTrue(coreholes)
            self.assertTrue(all((Path(p) / 'POTCAR').is_file() for p in coreholes))


class DatabaseSelectionTests(unittest.TestCase):
    def test_reject_empty_and_multi_material_databases_before_writing(self):
        """Require one material so submission never silently selects a structure."""
        for structures in ({}, {'first': None, 'second': None}):
            with self.subTest(keys=list(structures)), tempfile.TemporaryDirectory() as root:
                database = Database(structures=structures, metadata={}, supercells={})
                with self.assertRaisesRegex(ValueError, 'exactly one material'):
                    generateVASPInputs(database, root, 'unused')
                self.assertEqual(list(Path(root).iterdir()), [])


class AbsorbingAtomsWeightsTests(unittest.TestCase):
    def test_extra_multiplicity_entry_does_not_reduce_generated_site_weight(self):
        """Normalize over generated Ti directories, ignoring ungenerated sites."""
        with tempfile.TemporaryDirectory() as root:
            material = Path(root)
            (material / 'VASP' / '000_Ti').mkdir(parents=True)
            (material / 'multiplicity.json').write_text(json.dumps({'0': 4, '1': 8}))
            self.assertEqual(getAbsorbingAtomsWeights(root, 'Ti'), [('000_Ti', 1.0)])


class MaterialsProjectMultiplicityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Require live MP credentials and locate the licensed POTCAR library."""
        if not os.environ.get('MP_API_KEY'):
            raise unittest.SkipTest('Live mp-390 regression requires MP_API_KEY')
        default = Path(__file__).resolve().parents[2] / 'Lightshow/notebooks/VASP_pseudopotentials/PBE'
        cls.potentials = Path(os.environ.get('VASP_POTCAR_DIRECTORY', default))
        if not cls.potentials.is_dir():
            raise unittest.SkipTest('Live mp-390 regression requires VASP_POTCAR_DIRECTORY')

    def test_downloaded_mp390_normalizes_only_generated_ti_site(self):
        """Download mp-390 and reproduce two multiplicity entries but one Ti input."""
        database = getStructureFromMaterialsProject('mp-390')
        self.assertEqual(set(database.structures), {'mp-390'})
        with tempfile.TemporaryDirectory() as root:
            _, coreholes, material = generateVASPInputs(
                database=database, base_outdir=root,
                pseudopotentials_path=self.potentials, absorbing_atom='Ti',
            )
            with open(Path(material) / 'multiplicity.json') as stream:
                multiplicities = json.load(stream)
            self.assertEqual(len(multiplicities), 2, multiplicities)
            self.assertEqual(len(coreholes), 1, coreholes)
            generated_site = Path(coreholes[0]).name
            self.assertTrue((Path(coreholes[0]) / 'INCAR').is_file())
            self.assertTrue((Path(coreholes[0]) / 'POSCAR').is_file())
            self.assertEqual(getAbsorbingAtomsWeights(material, 'Ti'), [(generated_site, 1.0)])


if __name__ == '__main__':
    unittest.main()
