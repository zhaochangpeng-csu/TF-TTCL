import io,json,tempfile,unittest
from pathlib import Path
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
from scripts.prepare_mathvista_freeform_smoke import prepare,sha,COLUMNS
from scripts.run_mm_direct import reject_labels

class PrepareMathVistaTests(unittest.TestCase):
    def test_excludes_targets_and_keeps_question_and_original_image(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);out=io.BytesIO();Image.new('RGB',(3,3),'white').save(out,format='PNG');img=out.getvalue()
            rows=[{'pid':str(i),'question':f'Question {i}?','decoded_image':{'bytes':img,'path':None},'choices':[],
                   'question_type':'free_form','answer_type':'integer','unit':None,'precision':None,'answer':'SECRET'} for i in range(2)]
            source=p/'fixture.parquet';pq.write_table(pa.Table.from_pylist(rows),source)
            m=prepare(source,p/'input',count=2,expected_sha=sha(source))
            self.assertFalse(m['labels_read']);self.assertNotIn('answer',COLUMNS)
            lines=(p/'input/inference.jsonl').read_text();self.assertNotIn('SECRET',lines)
            for row in map(json.loads,lines.splitlines()):
                reject_labels(row);self.assertEqual((p/'input/images'/row['image']).read_bytes(),img)
            self.assertEqual([r['question'] for r in map(json.loads,lines.splitlines())],['Question 0?','Question 1?'])
            with self.assertRaises(FileExistsError):prepare(source,p/'input',count=2,expected_sha=sha(source))
