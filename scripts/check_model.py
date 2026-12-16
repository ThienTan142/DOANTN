"""Local CPU replay of fixed validation records through the app, never the test split."""
import json, tempfile, zipfile, time, sys
from pathlib import Path
from m4.data import guard,sha,check,load_raw,ram
from m4.selected import load_selected,FILES
from m4.model_eval import infer

def run():
    from scripts.model_test import TARGET,PACK,development
    development()
    net,vocab=load_selected()
    from fastapi.testclient import TestClient
    from app import live_server as app
    app.cached=net,vocab
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)
        with zipfile.ZipFile(TARGET/PACK) as z:
            for name in ['probe.json']+[f'probe_{i:02d}.npy' for i in range(12)]:
                (path/name).write_bytes(z.read(name))
        probes=json.loads((path/'probe.json').read_bytes())
        check(len(probes)==12,'probe count')
        results=[]
        with TestClient(app.api,base_url='http://127.0.0.1:8874') as c:
            for i,r in enumerate(probes):
                x=load_raw(r,path)
                hyp,*_=infer(net,vocab,x)
                response=c.post('/file?name=validation.npy',content=(path/r['file']).read_bytes())
                check(response.status_code==200 and float(response.headers['X-FPS'])==30,'file endpoint '+str(response.status_code))
                with c.websocket_connect('ws://127.0.0.1:8874/stream',headers={'Origin':'http://127.0.0.1:8874'}) as ws:
                    s=ws.receive_json()
                    check(s['epoch']==22 and s['classes']==9366 and s['model']=='model','server identity')
                    for k in range(0,len(response.content),15*2192):
                        ws.send_bytes(response.content[k:k+15*2192])
                        check('words' in ws.receive_json(),'stream error')
                    ws.send_text('end')
                    result=ws.receive_json()
                    check(result['final'] and result['frames']==len(x),'tail not flushed')
                results.append(dict(index=i,frames=len(x),matches_saved=hyp==r['expected'],web_matches=result['words']==hyp))
                print(results[-1],flush=True)
        report=dict(epoch=22,model_sha=FILES['model.pt'],device='cpu',test_used=False,probes=results,
                    passed=all(r['matches_saved'] and r['web_matches'] for r in results))
        (TARGET/'app_replay.json').write_text(json.dumps(report,indent=2))
        check(report['passed'],'CPU vs validation mismatch')
        print('APP_REPLAY_PASS',len(results),flush=True)

if __name__=='__main__':
    end=time.monotonic()+int(sys.argv[1] if len(sys.argv)>1 else 0)
    while ram()<1510 and time.monotonic()<end:time.sleep(3)
    guard(1500)
    run()
