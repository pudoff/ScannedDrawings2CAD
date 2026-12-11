"""Keep the source-build fallback bound to the selected historical release."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('prepare_runtime', ROOT / 'infra/scripts/build/prepare_runtime.py')
PREPARE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PREPARE)


class LegacySourceTests(unittest.TestCase):
    def test_committed_snapshots_match_selected_release(self):
        index = json.loads((ROOT / 'runtime/compact/index.json').read_text('utf-8'))
        expected = {row['path']: row['sha256'] for row in index['files']}
        snapshots = ROOT / 'infra/docker/legacy-source'
        paths = sorted(snapshots.rglob('*.py'))
        self.assertEqual(len(paths), 2)
        for path in paths:
            name = path.relative_to(snapshots).as_posix()
            with self.subTest(path=name):
                data, frozen = PREPARE.pinned_source_bytes(path.with_name('absent-source'),
                                                          expected[name], path)
                self.assertTrue(frozen)
                self.assertEqual(hashlib.sha256(data).hexdigest(), expected[name])

    def test_exact_frozen_source_and_tamper_rejection(self):
        expected = b'qualified source\n'
        checksum = hashlib.sha256(expected).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'source.py'
            frozen = Path(directory) / 'frozen.py'
            source.write_bytes(b'new release source\n')
            frozen.write_bytes(expected)
            self.assertEqual(PREPARE.pinned_source_bytes(source, checksum, frozen), (expected, True))
            frozen.write_bytes(b'changed frozen source\n')
            with self.assertRaisesRegex(ValueError, 'Source differs from compact index'):
                PREPARE.pinned_source_bytes(source, checksum, frozen)
            frozen.unlink()
            with self.assertRaisesRegex(ValueError, 'Source differs from compact index'):
                PREPARE.pinned_source_bytes(source, checksum, frozen)

    def test_checkout_with_converted_line_endings_needs_no_snapshot(self):
        expected = b'qualified source\n'
        checksum = hashlib.sha256(expected).hexdigest()
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / 'source.py'
            source.write_bytes(b'qualified source\r\n')
            self.assertEqual(PREPARE.pinned_source_bytes(source, checksum, Path(directory) / 'absent'),
                             (expected, False))


if __name__ == '__main__':
    unittest.main()
