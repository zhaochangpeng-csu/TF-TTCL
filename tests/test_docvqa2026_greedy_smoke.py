import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from dataclasses import dataclass

from scripts.run_docvqa2026_greedy_smoke import read_and_select, make_manifest, run


@dataclass
class Response:
    content: str = 'FINAL ANSWER: Unknown'
    prompt_tokens: int = 5
    completion_tokens: int = 3
    latency_seconds: float = 0.1
    finish_reason: str = 'stop'


class FakeBackend:
    model_name = 'fake'
    def __init__(self):
        self.calls = []
    def generate(self, system, user, paths, sampling):
        self.calls.append((system, user, paths, sampling))
        return Response('bad response' if 'question 3' in user else 'FINAL ANSWER: Unknown')


class SmokeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / 'images').mkdir()
        image = b'test image bytes'
        name = hashlib.sha256(image).hexdigest() + '.png'
        (self.root / 'images' / name).write_bytes(image)
        self.rows = [{'id':f'id{i:02}', 'dataset':'docvqa2026', 'question':f'question {i}',
                      'image_paths':[f'images/{name}'], 'choices':[], 'doc_id':f'doc{i}',
                      'doc_category': 'b' if i % 2 else 'a', 'page_count':1} for i in range(24)]
        self.input = self.root / 'inference.jsonl'
        self.write()
    def tearDown(self):
        self.tmp.cleanup()
    def write(self):
        self.input.write_text(''.join(json.dumps(x)+'\n' for x in self.rows))
    def test_selection_is_fixed_balanced_and_single_page(self):
        self.rows[2]['image_paths'] *= 2
        self.rows[2]['page_count'] = 2
        self.write()
        checksum, rows = read_and_select(self.input)
        self.assertEqual(checksum, hashlib.sha256(self.input.read_bytes()).hexdigest())
        self.assertEqual(len(rows), 20)
        self.assertEqual([r['doc_category'] for r, _ in rows], ['a','b'] * 10)
        self.assertNotIn('id02', [r['id'] for r, _ in rows])
        self.assertEqual(make_manifest(self.input)['selected'][0]['id'], 'id00')
    def test_unknown_fields_fail_closed(self):
        self.rows[0]['answers'] = ['secret']
        self.write()
        with self.assertRaises(ValueError): read_and_select(self.input)
    def test_hash_mismatch_and_path_escape(self):
        self.rows[0]['image_paths'] = ['../private/a.png']
        self.write()
        with self.assertRaises(ValueError): make_manifest(self.input)
    def test_failure_written_and_response_preserved(self):
        backend = FakeBackend()
        output = self.root / 'out.jsonl'
        self.assertEqual(run(self.input, output, backend), 1)
        records = [json.loads(x) for x in output.read_text().splitlines()]
        failed = [r for r in records if r['status'] == 'error']
        self.assertEqual(len(records), 20)
        self.assertEqual(failed[0]['response']['content'], 'bad response')
        self.assertEqual(failed[0]['error_type'], 'ValueError')
        self.assertTrue(all(not r['labels_read'] for r in records))
        with self.assertRaises(FileExistsError): run(self.input, output, backend)
    def test_manifest_rejects_changed_input_before_call(self):
        manifest = self.root / 'manifest.json'
        manifest.write_text(json.dumps(make_manifest(self.input)))
        self.rows[0]['question'] = 'changed question'
        self.write()
        backend = FakeBackend()
        with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
            run(self.input, self.root / 'out.jsonl', backend, manifest=manifest)
        self.assertEqual(backend.calls, [])

    def test_insufficient_count_rejected(self):
        with self.assertRaises(ValueError): read_and_select(self.input, 25)

if __name__ == '__main__': unittest.main()
