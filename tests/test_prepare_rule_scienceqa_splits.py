import hashlib,json,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from scripts.prepare_rule_scienceqa_splits import main

class PrepareScienceQATests(unittest.TestCase):
    def test_projection_and_disjoint_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);images=root/'images';images.mkdir();rows=[]
            for i in range(6):
                Image.new('RGB',(2,2),(i*30,0,0)).save(images/f'{i}.png')
                rows.append({'id':str(i),'question':f'Q{i}?','image':f'{i}.png','choices':['x','y'],
                             'question_type':'multi_choice','answer':1})
            source=root/'source.jsonl';source.write_text(''.join(json.dumps(r)+'\n' for r in rows))
            old=root/'old.jsonl';old.write_text(json.dumps({'id':'0','question':'old','image':'0.png','choices':['x']})+'\n')
            class Table:
                def to_pylist(self):return [{k:v for k,v in row.items() if k!='answer'} for row in rows]
            def parse_options(*,explicit_schema,unexpected_field_behavior):
                self.assertEqual(unexpected_field_behavior,'ignore');self.assertNotIn('answer',[x[0] for x in explicit_schema]);return 'options'
            mod=types.ModuleType('pyarrow');mod.string=lambda:'str';mod.list_=lambda x:('list',x);mod.schema=lambda x:x
            sub=types.ModuleType('pyarrow.json');sub.ParseOptions=parse_options;sub.read_json=lambda *args,**kwargs:Table();mod.json=sub
            argv=['program','--source',str(source),'--images',str(images),'--expected-source-sha256',hashlib.sha256(source.read_bytes()).hexdigest(),
                  '--exclude-inference',str(old),'--output',str(root/'out'),'--per-split','2']
            with patch.dict(sys.modules,{'pyarrow':mod,'pyarrow.json':sub}),patch.object(sys,'argv',argv):main()
            m=json.loads((root/'out/manifest.json').read_text());self.assertFalse(m['answer_values_extracted'])
            a=m['splits']['calibration'];b=m['splits']['evaluation'];self.assertFalse(set(a['ids'])&set(b['ids']))
            self.assertFalse(set(a['image_sha256'])&set(b['image_sha256']));self.assertNotIn('0',a['ids']+b['ids'])
            for name in ('calibration','evaluation'):
                rows2=[json.loads(x) for x in (root/'out'/name/'inference.jsonl').read_text().splitlines()]
                self.assertTrue(all('answer' not in x for x in rows2))

if __name__=='__main__':unittest.main()
