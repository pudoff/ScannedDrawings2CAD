"""Build documents remain available after customer-facing documentation cleanup."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

SPEC = importlib.util.spec_from_file_location(
    'source_builder', Path(__file__).resolve().parents[1]/'infra/scripts/build/prepare_source_release_v1.py')
builder = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(builder)


class SourceInputsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.name = 'docs/old-guide.md'
        self.archive = self.root/'infra/docker/source-inputs-v36'
        builder.write(self.archive/self.name, b'original guide\n')
        self.record = builder.row(self.archive, self.archive/self.name)
        builder.write(self.archive/'manifest.json', dict(files=[self.record]))

    def test_removed_guide_is_available_to_build(self):
        path = builder.source_input(self.root, self.name)
        self.assertEqual(path.read_bytes(), b'original guide\n')
        self.assertEqual(builder.exact_bytes(path, self.record), b'original guide\n')

    def test_current_guide_overrides_archive_for_current_package(self):
        builder.write(self.root/self.name, b'current guide\n')
        self.assertEqual(builder.source_input(self.root, self.name), self.root/self.name)
        self.assertEqual(builder.source_input(self.root, self.name, historical=True),
                         self.archive/self.name)

    def test_changed_archive_is_rejected(self):
        builder.write(self.archive/self.name, b'altered\n')
        with self.assertRaisesRegex(ValueError, 'Archived build input differs'):
            builder.source_input(self.root, self.name)

    def test_missing_archive_is_rejected(self):
        (self.archive/self.name).unlink()
        with self.assertRaisesRegex(ValueError, 'Archived build input differs'):
            builder.source_input(self.root, self.name)

    def test_escaping_path_is_rejected(self):
        with self.assertRaises(ValueError):
            builder.source_input(self.root, '../outside.md')


if __name__ == '__main__':
    unittest.main()
