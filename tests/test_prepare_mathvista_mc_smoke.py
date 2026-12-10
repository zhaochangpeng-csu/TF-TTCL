import io,tempfile,unittest
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from scripts.prepare_mathvista_freeform_smoke import prepare as open_smoke,sha
from scripts.prepare_mathvista_mc_smoke import prepare
class PrepareMathVistaMC(unittest.TestCase):
    def test_preserves_options_and_separates_images_and_labels(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);rows=[]
            for i in range(5):
                image=io.BytesIO();Image.new('RGB',(3,3),(i*40,0,0)).save(image,format='PNG')
                rows.append({'pid':str(i),'question':f'Question {i}?','decoded_image':{'bytes':image.getvalue(),'path':None},'choices':[] if i==0 else ['yes','no'],
                             'question_type':'free_form' if i==0 else 'multi_choice','answer_type':'integer' if i==0 else 'text','unit':None,'precision':None,'answer':'PRIVATE'})
            source=p/'source.parquet';pq.write_table(pa.Table.from_pylist(rows),source);digest=sha(source)
            smoke=open_smoke(source,p/'open',count=1,expected_sha=digest);out=prepare(source,[p/'open'],p/'closed',count=2,expected_sha=digest)
            text=(p/'closed/inference.jsonl').read_text();self.assertNotIn('PRIVATE',text);self.assertIn('yes',text)
            self.assertFalse(out['labels_read']);self.assertFalse(set(smoke['image_sha256'])&set(out['image_sha256']))
