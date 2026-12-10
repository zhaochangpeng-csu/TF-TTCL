import io,json,tempfile,unittest
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from scripts.prepare_mathvista_freeform_smoke import prepare as smoke,sha
from scripts.prepare_mathvista_freeform_dev50 import prepare

class MathVistaDevelopmentPreparationTest(unittest.TestCase):
    def test_disjoint_ids_and_image_hashes_without_targets(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);rows=[]
            for i in range(6):
                image=io.BytesIO();Image.new('RGB',(3,3),(i*30,0,0)).save(image,format='PNG')
                rows.append({'pid':str(i),'question':f'How many {i}?','decoded_image':{'bytes':image.getvalue(),'path':None},'choices':[],
                             'question_type':'free_form','answer_type':'integer','unit':None,'precision':None,'answer':'PRIVATE'})
            source=p/'fixture.parquet';pq.write_table(pa.Table.from_pylist(rows),source);digest=sha(source)
            a=smoke(source,p/'smoke',count=2,expected_sha=digest);b=prepare(source,p/'smoke',p/'dev',count=3,expected_sha=digest)
            self.assertFalse(set(a['ordered_ids'])&set(b['ordered_ids']));self.assertFalse(set(a['image_sha256'])&set(b['image_sha256']))
            self.assertFalse(b['labels_read']);self.assertNotIn('PRIVATE',(p/'dev/inference.jsonl').read_text())
            self.assertEqual(b['ordered_ids'],['2','3','4'])
