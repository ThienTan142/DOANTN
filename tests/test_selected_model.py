import io,hashlib,json,tempfile,unittest,zipfile,shutil
from pathlib import Path
from unittest.mock import patch
from collections import Counter,defaultdict
import numpy as np
from fastapi.testclient import TestClient
from app import live_server as live
from m4 import selected as sel,model_eval as ev
from m4.data import sha,load_raw
from scripts import model_test as tool

class DirectTest(unittest.TestCase):
    def test_ids(self):
        self.assertEqual(sel.decode([2,1,1],['mùa mưa','tôi']),['tôi','mùa mưa','mùa mưa'])
        for bad in [-1,0,3,1.5,True]:
            with self.assertRaises(ValueError):sel.decode([bad],['a','b'])

    def test_wer(self):
        self.assertEqual(ev.edits(['a','a'],['a']),(1,0,1,0))
        self.assertEqual(ev.edits(['năm','mùa mưa'],['năm','mùa','mưa']),(2,1,0,1))
        self.assertEqual(ev.edits(['a'],[]),(1,0,1,0))
        self.assertEqual(ev.edits(['a'],['a','a']),(1,0,0,1))

    def test_locks_before_any_io(self):
        with self.assertRaisesRegex(ValueError,'locked'):tool.package_final()
        with self.assertRaisesRegex(ValueError,'locked'):ev.rows_for_final(None,None)
        with self.assertRaisesRegex(ValueError,'locked'):ev.evaluate(None,None,None,None)
        with self.assertRaisesRegex(ValueError,'locked'):ev.evaluate(None,None,None,None,authorized=True)
        with self.assertRaisesRegex(ValueError,'exclusion'):ev.evaluate(None,None,None,None,authorized=True,passed=sel.FILES['model.pt'])

    def test_fabricated_only(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t);sh=p/'shards';sh.mkdir()
            np.save(sh/'test_0000.npy',np.ones((3,137,4),dtype='f'))
            r=dict(key='fake',sid='f',component='s',sha=hashlib.sha256(np.ones((3,137,4),dtype='f')).hexdigest(),tokens=['lạ'],frames=3,offset=0,
                   fps=30,file='test_0000.npy',split='test')
            idx=p/'test.jsonl'
            idx.write_text(json.dumps(r)+'\n')
            lock=p/'HOLDOUT_MANIFEST.json'
            lock.write_text(json.dumps(dict(development=ev.PARENT,split=ev.SPLIT,count=1,index=sha(idx),
                                             shards={r['file']:sha(sh/r['file'])})))
            with patch.object(ev,'COUNT',1),patch.object(ev,'HOLD',sha(lock)):
                ex=[{'other'} for _ in range(5)]
                self.assertEqual(ev.rows_for_final(p,ex,authorized=True),[r])
                with patch.object(ev,'infer',return_value=([],0.1,None,0.002)):
                    from types import SimpleNamespace
                    result=ev.evaluate(SimpleNamespace(omega=SimpleNamespace(device='fake')),['a'],p,p/'out',
                                       authorized=True,passed=sel.FILES['model.pt'],excluded=ex)
                    self.assertEqual(result['stream']['all']['wer'],1)
                    self.assertEqual(result['stream']['oov']['D'],1)
                    self.assertEqual(json.loads((p/'out/predictions.jsonl').read_bytes())['end_ms'],2)
                ex[2].add(ev.signature(r)[2])
                with self.assertRaisesRegex(ValueError,'overlap'):ev.rows_for_final(p,ex,authorized=True)
                idx.write_text('tamper')
                with self.assertRaisesRegex(ValueError,'Invalid'):ev.rows_for_final(p,ex,authorized=True)

    @unittest.skipUnless(sel.MODEL.is_dir(),'private assets required')
    def test_verify_and_reject_reordered(self):
        v,_,w=sel.verify()
        self.assertEqual(len(v),9365)
        self.assertEqual(w,10185/14004)
        with tempfile.TemporaryDirectory() as t:
            dest=Path(t)
            for name in sel.FILES:shutil.copyfile(sel.MODEL/name,dest/name)
            (dest/'vocab.json').write_text(json.dumps(v[::-1]))
            with self.assertRaisesRegex(ValueError,'vocab.json'):sel.verify(dest)

    @unittest.skipUnless(tool.PRED.is_file(),'private validation predictions required')
    def test_rescore(self):
        vocab=set(sel.verify()[0])
        groups=defaultdict(Counter)
        with tool.PRED.open(encoding='utf8') as f:
            for line in f:
                row=json.loads(line)
                self.assertTrue(set(row['hyp'])<=vocab)
                ev.add(groups,row['ref'],row['hyp'],vocab)
        totals=ev.metrics(groups)
        self.assertEqual([totals['all'][x] for x in ('clips','N','S','D','I','correct','empty','oov_tokens')],
                         [2722,14004,4421,5493,271,87,30,1572])
        self.assertEqual(totals['oov']['clips'],1087)
        self.assertEqual(totals['all']['wer'],10185/14004)

    @unittest.skipUnless((sel.MODEL/'sentences.json').is_file(),'private lookup required')
    def test_sentence_scope(self):
        lookup=live.sentences()
        self.assertEqual(len(lookup),9222)
        self.assertEqual(live.match(['tôi','mùa','mưa','thích','nhất'])['choices'],['Tôi thích mùa mưa nhất.'])
        self.assertEqual(sum(x[0]=='ambiguous' for x in lookup.values()),29)

    @unittest.skipUnless((tool.TARGET/tool.PACK).is_file(),'private replay required')
    def test_notebook(self):
        root=tool.TARGET
        nb=json.loads((root/'model_E22_TEST_LOCKED.ipynb').read_bytes())
        ns={}
        with tempfile.TemporaryDirectory() as tmp:
            for c in nb['cells']:
                if c['cell_type']!='code':continue
                src=''.join(c['source'])
                compile(src,'notebook','exec')
                if 'SRC=' in src:
                    code=src.replace("Path('/kaggle/input')",f'Path({tmp!r})').replace("tmp=Path(tempfile.mkdtemp(prefix='model_e22_'))","tmp=BASE/'runtime'\ntmp.mkdir()")
                    shutil.copyfile(root/tool.PACK,Path(tmp)/tool.PACK)
                    exec(code,ns)
                    rows=json.loads((ns['model_path']/'probe.json').read_bytes())
                    self.assertEqual(len(rows),12)
                    for r in rows:load_raw(r,ns['model_path'])
                    self.assertEqual(ns['sel'].verify(ns['model_path']),sel.verify())
                elif 'RUN_OFFICIAL_TEST' in src:
                    exec(src,ns)
                    self.assertIs(ns['RUN_OFFICIAL_TEST'],False)

    def test_upload_blocks_on_low_memory(self):
        with patch('m4.data.ram',return_value=767), TestClient(live.api,base_url='http://127.0.0.1:8874') as c:
            response=c.post('/file?name=fake.npy',content=b'not-loaded')
            self.assertEqual(response.status_code,422)
            self.assertIn('need 768',response.json()['error'])

    @patch('m4.data.ram',return_value=2048)
    def test_websocket_ids(self, _available_ram):
        class Stream:
            def __init__(self,net,chunk):self.chunk=chunk
            def push(self,x):return [1]
            def finish(self):return [1,2]
        from types import SimpleNamespace
        with patch.dict('sys.modules',{'m4.model':SimpleNamespace(Stream=Stream)}),patch.object(live,'load',return_value=(None,['tôi','mùa mưa'])),patch.object(live,'match',return_value={'status':'unmatched','choices':[]}):
            with TestClient(live.api,base_url='http://127.0.0.1:8874') as c:
                self.assertIn('DirectGloss E22',c.get('/').text)
                raw=io.BytesIO()
                np.save(raw,np.ones((3,137,4),dtype='<f4'))
                response=c.post('/file?name=validation.npy',content=raw.getvalue())
                self.assertEqual(response.status_code,200)
                self.assertEqual(float(response.headers['X-FPS']),30)
                self.assertEqual(len(response.content),3*2192)
                with c.websocket_connect('ws://127.0.0.1:8874/stream',headers={'Origin':'http://127.0.0.1:8874'}) as ws:
                    state=ws.receive_json()
                    self.assertEqual((state['model'],state['epoch'],state['target']),('model',22,'direct_gloss'))
                    ws.send_bytes(np.ones((3,137,4),dtype='<f4').tobytes())
                    self.assertEqual(ws.receive_json()['words'],['tôi'])
                    ws.send_text('end')
                    self.assertEqual(ws.receive_json()['words'],['tôi','tôi','mùa mưa'])
