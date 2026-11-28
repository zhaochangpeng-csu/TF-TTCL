import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import run_hygon_textvqa_view_control as cli


class ViewEntryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = self.root / 'data'; self.data.mkdir()
        self.model = self.root / 'model'; self.model.mkdir()
        self.inference = self.data / 'inference.jsonl'
        self.manifest = self.data / 'manifest.json'
        self.weights = self.root / 'weights.json'
        self.output = self.root / 'output'
        self.argv = ['runner', '--inference', str(self.inference),
            '--subset-manifest', str(self.manifest), '--subset-manifest-sha256', cli.EXPECTED_MANIFEST,
            '--output', str(self.output), '--model-path', str(self.model), '--weight-manifest', str(self.weights),
            '--excluded-inference', 'old1', '--excluded-inference', 'old2', '--excluded-inference', 'old3',
            '--excluded-inference', 'old4', '--count', '20', '--shard-count', '3', '--shard-index', '1',
            '--device-id', '4', '--stack-id', 'test-stack', '--check-only']

    def test_check_only_records_device_and_pillow_without_model_calls(self):
        from PIL import __version__ as version
        digest = lambda p: cli.EXPECTED_INFERENCE if Path(p) == self.inference else 'weights-hash'
        with patch.object(sys, 'argv', self.argv), patch.object(cli, 'sha256_file', side_effect=digest), \
             patch.object(cli, 'load_rule_fresh', return_value=([], {'inference_sha256': cli.EXPECTED_INFERENCE})) as loader, \
             patch.object(cli, 'verify_weights') as verifier, patch.object(cli, 'view_source_fingerprint', return_value='source'), \
             contextlib.redirect_stdout(io.StringIO()) as out:
            cli.main()
        record = json.loads(out.getvalue())
        self.assertEqual((record['status'], record['device_id'], record['pillow_version']), ('passed', 4, version))
        self.assertIs(record['labels_read'], False)
        self.assertIs(record['memory_enabled'], False)
        self.assertEqual(loader.call_args.args[-1], 20)
        verifier.assert_called_once()
        self.assertFalse(self.output.exists())

    def test_rejects_unpinned_inputs_before_loading(self):
        with patch.object(sys, 'argv', self.argv), patch.object(cli, 'sha256_file', return_value='unexpected'), \
             patch.object(cli, 'load_rule_fresh') as loader:
            with self.assertRaisesRegex(ValueError, 'frozen'):
                cli.main()
            loader.assert_not_called()


if __name__ == '__main__':
    unittest.main()
