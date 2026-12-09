import io,json,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
from scripts.prepare_rule_textvqa_splits import main

class PrepareTextVQATests(unittest.TestCase):
    def test_column_projection_excludes_targets_and_splits_by_image(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'source.parquet';source.write_bytes(b'dummy')
            verify=root/'verification';verify.mkdir();(verify/'exit-code').write_text('0');(verify/'expected-sha256.txt').write_text('a'*64);(verify/'download.log').write_text(str(source)+': OK\n')
            old=root/'old.jsonl';old.write_text(json.dumps({'id':'0','image':'img0.jpg','question':'old?'})+'\n')
            rows=[]
            for i in range(6):
                b=io.BytesIO();Image.new('RGB',(2,2),(i*25,0,0)).save(b,format='PNG')
                rows.append({'question_id':i,'image_id':f'img{i}','question':f'question {i}?',
                    'set_name':'train','image':{'bytes':b.getvalue(),'path':None},'answers':['secret']})
            requested=[]
            class Table:
                def __init__(self,columns):self.columns=columns
                def to_pylist(self):return [{k:row[k] for k in self.columns} for row in rows]
            class Parquet:
                num_row_groups=1
                schema_arrow=types.SimpleNamespace(names=list(rows[0]))
                def __init__(self,path):pass
                def read(self,columns):requested.extend(columns);return Table(columns)
                def read_row_group(self,index,columns):requested.extend(columns);return Table(columns)
            mod=types.ModuleType('pyarrow');sub=types.ModuleType('pyarrow.parquet');sub.ParquetFile=Parquet;mod.parquet=sub
            prior_ids=root/'prior-ids.json';prior_ids.write_text(json.dumps({'source':'old','source_sha256':'b'*64,'question_ids':['5'],'image_ids':['img5'],'target_values_extracted':False}))
            argv=['program','--exclude-id-manifest',str(prior_ids),'--parquet',str(source),'--expected-source-sha256','a'*64,'--source-verification-dir',str(verify),
                  '--exclude-inference',str(old),'--output',str(root/'split'),'--per-split','2']
            with patch.dict(sys.modules,{'pyarrow':mod,'pyarrow.parquet':sub}),patch.object(sys,'argv',argv):main()
            self.assertNotIn('answers',requested)
            manifest=json.loads((root/'split/manifest.json').read_text());self.assertFalse(manifest['labels_read'])
            a=manifest['splits']['calibration'];b=manifest['splits']['evaluation']
            self.assertNotIn('5',a['ids']+b['ids']);self.assertFalse(set(a['ids'])&set(b['ids']));self.assertFalse(set(a['image_sha256'])&set(b['image_sha256']))
            for name in ('calibration','evaluation'):
                data=(root/'split'/name/'inference.jsonl').read_text();self.assertNotIn('secret',data)
                self.assertTrue(all(x['image'].endswith('.png') for x in map(json.loads,data.splitlines())))
            prior=root/'prior-images';prior.mkdir();(prior/'different-name.png').write_bytes(rows[1]['image']['bytes'])
            argv2=argv.copy();argv2[argv2.index('--output')+1]=str(root/'rejected');argv2.extend(['--exclude-image-root',str(prior)])
            with patch.dict(sys.modules,{'pyarrow':mod,'pyarrow.parquet':sub}),patch.object(sys,'argv',argv2):
                with self.assertRaisesRegex(ValueError,'image bytes overlap'):main()
            self.assertFalse((root/'rejected').exists())

if __name__=='__main__':unittest.main()
