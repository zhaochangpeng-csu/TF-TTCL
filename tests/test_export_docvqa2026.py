import tempfile
import unittest
from pathlib import Path

from scripts.export_docvqa2026 import PNG_MAGIC, export, public_rows, sha256_file, target_rows


class DocVQA2026AdapterTests(unittest.TestCase):
    def test_public_rows_preserve_question_and_page_order(self):
        doc = {'doc_id': 'd', 'doc_category': 'maps', 'document': ['p1', 'p2'],
               'questions': {'question_id': ['q1', 'q2'], 'question': ['one?', 'two?']}}
        rows = public_rows(doc, lambda page: 'images/' + page)
        self.assertEqual([r['id'] for r in rows], ['q1', 'q2'])
        self.assertEqual(rows[0]['image_paths'], ['images/p1', 'images/p2'])
        self.assertEqual(rows[0]['page_count'], 2)
        self.assertFalse(any('answer' in row for row in rows))

    def test_mismatched_question_and_answer_lengths_fail(self):
        doc = {'doc_id': 'd', 'doc_category': 'maps', 'document': ['p'],
               'questions': {'question_id': ['q'], 'question': []}}
        with self.assertRaises(ValueError):
            public_rows(doc, lambda p: p)
        with self.assertRaises(ValueError):
            target_rows({'doc_id': 'd', 'answers': {'question_id': ['q'], 'answer': []}})

    def test_end_to_end_isolated_files_and_source_integrity(self):
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest('pyarrow unavailable')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'source.parquet'
            png1, png2 = PNG_MAGIC + b'page1', PNG_MAGIC + b'page2'
            data = [{'doc_id': 'd', 'doc_category': 'maps',
                     'document': [{'bytes': png1, 'path': None}, {'bytes': png2, 'path': None}],
                     'questions': {'question_id': ['q1'], 'question': ['which?']},
                     'answers': {'question_id': ['q1'], 'answer': ['secret']}}]
            pq.write_table(pa.Table.from_pylist(data), source)
            with self.assertRaises(ValueError):
                export(source, root / 'wrong', '0' * 64)
            self.assertFalse((root / 'wrong').exists())
            result = export(source, root / 'out', sha256_file(source))
            public = (root / 'out/public/inference.jsonl').read_text()
            self.assertNotIn('secret', public)
            self.assertIn('secret', (root / 'out/private/targets.jsonl').read_text())
            self.assertEqual((result['documents'], result['questions'], result['pages']), (1, 1, 2))
            with self.assertRaises(FileExistsError):
                export(source, root / 'out', sha256_file(source))


if __name__ == '__main__':
    unittest.main()
