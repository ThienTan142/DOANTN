"""Small API fixtures only. No real model weights, dataset samples or GPU."""
import asyncio
import hashlib
import io
import json
import sys
import threading
import numpy as np
import pytest
from fastapi.testclient import TestClient
from app.settings import Settings
from app.server import create_app


class FixtureRunner:
    calls=0
    async def predict(self,*args):
        self.calls+=1
        return dict(tokens=['NGÀY MAI','TÔI','ĐI HỌC'],inferenceMs=12.5,checkpointSha256='fixture',device='cpu')


@pytest.fixture
def setup(tmp_path):
    (tmp_path/'configs').mkdir();(tmp_path/'data/splits').mkdir(parents=True)
    (tmp_path/'configs/base.yaml').write_text('feature_contract: TRIVIS_137_V1\ndataset_revision: fixture\n')
    (tmp_path/'data/vocabulary.json').write_text(json.dumps(dict(blank_id=0,gloss_to_id={'A':1})))
    (tmp_path/'data/splits/split_report.json').write_text(json.dumps(dict(split_rows={'train':5,'validation':2,'test':1})))
    folder=tmp_path/'checkpoints/model1';folder.mkdir(parents=True)
    value=b'fixture checkpoint, not torch weights';(folder/'best.pt').write_bytes(value)
    (folder/'best.pt.sha256').write_text(hashlib.sha256(value).hexdigest())
    settings=Settings(root=tmp_path);runner=FixtureRunner()
    return settings,runner


def sample():
    x=np.zeros((5,137,7),np.float32);x[:,:,3]=1
    f=io.BytesIO();np.save(f,x,allow_pickle=False);return f.getvalue()


def client(settings,runner,memory=lambda:4*2**30):
    return TestClient(create_app(settings,runner,memory),base_url='http://127.0.0.1:8766')


def test_frontend_health_and_models_without_loading_torch(setup):
    settings,runner=setup
    with client(settings,runner) as c:
        r=c.get('/');assert r.status_code==200 and 'chuỗi ký hiệu' in r.text
        assert "script-src 'self'" in r.headers['content-security-policy']
        system=c.get('/api/v1/system').json();assert system['testLocked'] and not system['liveKaggle']
        assert 'test' not in system['splitRows']
        assert c.get('/api/v1/models').json()['items'][1]['available'] is False
        assert c.get('/static/app.js').status_code==200
        speech=c.get('/static/speech.mjs')
        assert speech.status_code==200 and 'javascript' in speech.headers['content-type']
        sentence=c.get('/static/sentence.mjs')
        assert sentence.status_code==200 and 'javascript' in sentence.headers['content-type']
        assert 'id="sentenceGloss"' in r.text and 'id="sentenceUse"' in r.text
        assert 'id="speechText"' in r.text and 'id="speechRead"' in r.text
        schema=c.get('/openapi.json').json()
        assert schema['paths']['/api/v1/predictions']['post']['responses']['200']['content']['application/json']['schema']['$ref'].endswith('/Prediction')
        assert c.get('/checkpoints/model1/best.pt').status_code==404
    assert runner.calls==0


def test_inspect_predict_history_and_delete_are_wired(setup):
    settings,runner=setup
    with client(settings,runner) as c:
        r=c.post('/api/v1/samples/inspect?filename=motion.npy',content=sample())
        assert r.status_code==200 and r.json()['sample']['frames']==5
        r=c.post('/api/v1/predictions?filename=motion.npy',content=sample())
        assert r.status_code==200 and r.json()['glossText']=='NGÀY MAI | TÔI | ĐI HỌC'
        assert r.json()['researchCheckpoint'] and 'confidence' not in r.json()
        assert c.get('/api/v1/history').json()['pagination']['totalItems']==1
        c.delete('/api/v1/history')
        assert c.get('/api/v1/history').json()['pagination']['totalItems']==0
    assert runner.calls==1
    assert (settings.model_dir/'model1/best.pt').read_bytes()==b'fixture checkpoint, not torch weights'


def test_test_lock_missing_model_bad_hash_and_low_ram_fail_closed(setup):
    settings,runner=setup
    with client(settings,runner) as c:
        assert c.post('/api/v1/predictions?filename=x.npy&sourceSplit=test',content=sample()).status_code==403
        assert c.post('/api/v1/predictions?filename=x.npy&modelId=model2',content=sample()).status_code==409
        (settings.model_dir/'model1/best.pt').write_bytes(b'corrupt')
        assert c.post('/api/v1/predictions?filename=x.npy',content=sample()).json()['error']['code']=='CHECKPOINT_HASH'
    with client(settings,runner,lambda:400*2**20) as c:
        assert c.post('/api/v1/predictions?filename=x.npy',content=sample()).json()['error']['code']=='RESOURCE_RAM'
    assert runner.calls==0


def test_metrics_import_real_numbers_csv_bom_and_test_column_rejected(setup):
    settings,runner=setup
    header='epoch,train_loss,train_wer,val_wer,val_ctc_loss_valid_only,lr,seconds,peak_gpu_mib\n'
    content=header+'1,4.1,1.2,1.3,4.2,0.0003,60,500\n2,3.2,0.9,0.95,3.7,0.0002,55,510\n'
    with client(settings,runner) as c:
        r=c.post('/api/v1/training/model2/imports',content=content.encode())
        assert r.status_code==200 and r.json()['rows'][0]['val_wer']==1.3
        r=c.get('/api/v1/training/model2/metrics.csv')
        assert r.content.startswith(b'\xef\xbb\xbf') and b'1.3' in r.content
        assert c.post('/api/v1/training/model1/imports',content=b'epoch,test_wer\n1,.3').status_code==422
        assert c.get('/api/v1/training').json()['models'][1]['source']=='imported'
    assert not (settings.model_dir/'model2/history.csv').exists()


def test_external_origin_upload_caps_and_pagination(setup):
    settings,runner=setup
    with client(settings,runner) as c:
        r=c.post('/api/v1/history',headers={'Origin':'https://evil.invalid'})
        assert r.status_code==403
        assert c.post('/api/v1/history',headers={'Origin':'http://['}).status_code==403
        r=c.post('/api/v1/samples/inspect?filename=huge.npy',content=b'x',headers={'Content-Length':str(100*1024**2)})
        assert r.status_code==413
        assert c.get('/api/v1/history?pageSize=1000').status_code==422
        assert c.get('/api/v1/system',headers={'Host':'evil.invalid'}).json()['error']['code']=='HOST'
        empty=np.zeros((5,137,7),np.float32);f=io.BytesIO();np.save(f,empty)
        assert c.post('/api/v1/predictions?filename=empty.npy',content=f.getvalue()).json()['error']['code']=='NO_VALID_POINTS'


def test_only_one_prediction_worker_can_run(setup):
    settings,_=setup;entered=threading.Event()
    class Slow(FixtureRunner):
        async def predict(self,*args):
            entered.set();await asyncio.sleep(.15);return await super().predict(*args)
    runner=Slow()
    with client(settings,runner) as c:
        results=[]
        thread=threading.Thread(target=lambda:results.append(c.post('/api/v1/predictions?filename=a.npy',content=sample())))
        thread.start();assert entered.wait(2)
        second=c.post('/api/v1/predictions?filename=b.npy',content=sample())
        thread.join(3)
        assert second.status_code==409 and results[0].status_code==200 and runner.calls==1
