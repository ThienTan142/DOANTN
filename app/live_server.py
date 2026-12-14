"""ModelV1 local streaming server. No RGB uploads or training endpoints."""
import asyncio
import hashlib
import io
import json
import os
import zipfile
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.errors import AppError
from app.inputs import parse_sample, read_array, RAW_KEYS
from app.settings import ROOT, Settings
from m4.data import guard, sha
from m4v2.codec import GlossStream
from src.data.compact import select_raw137
from src.data.keypoints import load_mapping

WEB = ROOT/'app'/'live'
ASSETS = ROOT/'.state'/'camera_assets'
VISION = ASSETS/'node_modules'/'@mediapipe'/'tasks-vision'
ARCHIVE = Path(os.environ.get('VSL_E20', ROOT/'.state'/'live_E20.zip'))
DIGEST = 'a86e3dd361f971ea022f82fbc12cf8a2beaa687e9cd96d43db79d6406c712e6e'
MODEL_HASH = 'e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8'
MAX = 1200
api = FastAPI(docs_url=None,redoc_url=None,openapi_url=None)
api.add_middleware(TrustedHostMiddleware,allowed_hosts=['localhost','127.0.0.1'])
lock = asyncio.Lock()
cached = None

from functools import lru_cache

@lru_cache(maxsize=1)
def sentences():
    path=ROOT/'.state'/'live_sentences.json'
    if not path.is_file() or sha(path)!='b4b555f12163481769b1a0f3210f0403d388b774930a6ddae1e37e79ea80eeb1':
        return None
    return {tuple(tokens):(status,choices) for tokens,status,choices in json.loads(path.read_bytes())['entries']}

def match(words):
    index=sentences()
    if index is None:return dict(status='unavailable',choices=[])
    status,choices=index.get(tuple(words),('unmatched',[]))
    return dict(status=status,choices=choices)

def load():
    global cached
    if cached is None:
        guard(1500)
        if not ARCHIVE.is_file() or sha(ARCHIVE)!=DIGEST:
            raise ValueError('Sai checkpoint E20 hoặc chưa cài đặt.')
        import torch
        from m4.model import M4
        torch.set_num_threads(2)
        with zipfile.ZipFile(ARCHIVE) as z:
            b=z.read('best.pt')
            if hashlib.sha256(b).hexdigest()!=z.read('best.sha256').decode().strip():
                raise ValueError('Sai mã băm trọng số.')
            vocab=json.loads(z.read('vocab.json'))
            p=torch.load(io.BytesIO(b),map_location='cpu',weights_only=True)
            if p['epoch']!=20 or len(vocab)!=2020:
                raise ValueError('Sai phiên bản mô hình.')
        net=M4(2021)
        net.load_state_dict(p['weights'],strict=True)
        guard()
        cached=(net.eval(),vocab)
    guard()
    return cached

def prepare(raw):
    x=np.ascontiguousarray(raw,dtype=np.float32)
    if x.ndim!=3 or x.shape[1:]!=(137,4) or not 1<=len(x)<=MAX:
        raise ValueError('Cần XYZ và độ tin cậy gốc dạng [T,137,4].')
    if not np.isfinite(x).all() or np.abs(x).max()>1e4 or np.any((x[:,:,3]<0)|(x[:,:,3]>1)):
        raise ValueError('Tọa độ hoặc độ tin cậy không hợp lệ.')
    x[x[:,:,3]==0]=0
    return x

def parse_raw(body,name):
    settings=Settings()
    # Reuse the project's ZIP safety checks, size limits, split lock and mapping.
    sample=parse_sample(body,name,'demo',settings)
    if sample.summary['format']=='features137':
        raise ValueError('Tệp đã chuẩn hóa 7 kênh. Hãy dùng tọa độ gốc 4 kênh hoặc bộ 553 điểm.')
    if name.lower().endswith('.npz'):
        with np.load(io.BytesIO(body),allow_pickle=False) as z:
            x=z['compact'] if 'compact' in z else select_raw137({k:z[k] for k in RAW_KEYS})
    else:
        x=read_array(io.BytesIO(body),settings)
    return prepare(x),sample.summary['fps']

class Utterance:
    def __init__(self,net,vocab):
        from m4.model import Stream
        self.stream=Stream(net,15)
        self.decoder=GlossStream(vocab)
        self.count=0
        self.words=[]
        self.hands=False

    def feed(self,x=None):
        guard()
        final=x is None
        if final:
            ids=self.stream.finish()
        else:
            if self.count+len(x)>MAX: raise ValueError('Đã vượt 1.200 khung hình.')
            self.count+=len(x)
            self.hands |= bool((x[:,:42,3]>0).any())
            ids=self.stream.push(x)
        self.words.extend(self.decoder.push(ids,final))
        return dict(words=self.words.copy() if self.hands else [],frames=self.count,final=final,hands=self.hands)

@api.middleware('http')
async def protect(request,call_next):
    o=request.headers.get('origin')
    if o and o!=f'{request.url.scheme}://{request.url.netloc}':
        return JSONResponse({'error':'Sai nguồn.'},403)
    response=await call_next(request)
    response.headers.update({'Cache-Control':'no-store','Permissions-Policy':'camera=(self), microphone=()',
        'Content-Security-Policy':"default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self' blob:; connect-src 'self' ws://127.0.0.1:* ws://localhost:*; media-src 'self' blob:; object-src 'none'; frame-ancestors 'none'"})
    return response

@api.get('/')
def home():
    return FileResponse(WEB/'index.html')

@api.get('/mapping')
def mapping():
    return load_mapping()

@api.post('/file')
async def file(request:Request,name:str):
    body=bytearray()
    async for block in request.stream():
        if len(body)+len(block)>24*1024**2: return JSONResponse({'error':'Tệp vượt 24 MiB.'},413)
        body.extend(block)
    try:
        guard(768)
        x,fps=await asyncio.to_thread(parse_raw,bytes(body),name)
        from fastapi import Response
        return Response(x.astype('<f4',copy=False).tobytes(),media_type='application/octet-stream',
                        headers={'X-FPS':str(fps or 25)})
    except AppError as e:
        return JSONResponse({'error':'Tệp bị từ chối. Chỉ nhận tệp keypoint demo, train hoặc validation hợp lệ.'},e.status)
    except (ValueError,RuntimeError) as e:
        return JSONResponse({'error':str(e)},422)

@api.websocket('/stream')
async def stream(ws:WebSocket):
    if ws.headers.get('origin')!='http://'+ws.url.netloc:
        await ws.close(code=1008)
        return
    await ws.accept()
    try:
        if lock.locked():
            await ws.send_json({'error':'Đang có một lượt nhận diện khác.'})
            return
        async with lock:
            model=await asyncio.to_thread(load)
            u=Utterance(*model)
            await ws.send_json({'ready':True,'epoch':20})
            while True:
                msg=await asyncio.wait_for(ws.receive(),timeout=90)
                if msg['type']=='websocket.disconnect':return
                if msg.get('text')=='end':
                    result=await asyncio.to_thread(u.feed)
                    result['sentence']=await asyncio.to_thread(match,result['words'])
                    await ws.send_json(result)
                    return
                b=msg.get('bytes') or b''
                if len(b)%2192 or not 0<len(b)<=15*2192:
                    raise ValueError('Mỗi gói cần 1–15 khung hình.')
                x=prepare(np.frombuffer(b,dtype='<f4').reshape(-1,137,4).copy())
                await ws.send_json(await asyncio.to_thread(u.feed,x))
    except (WebSocketDisconnect,asyncio.TimeoutError):
        return
    except (ValueError,RuntimeError,OSError) as ex:
        if ws.client_state.name=='CONNECTED':
            await ws.send_json({'error':str(ex) if isinstance(ex,ValueError) or 'MiB' in str(ex) else 'Chưa thể chạy mô hình. Kiểm tra tài nguyên.'})
    finally:
        if ws.client_state.name=='CONNECTED' and ws.application_state.name=='CONNECTED':
            await ws.close()

@api.get('/asset/holistic.task')
def holistic():
    f=ASSETS/'holistic.task'
    if not f.is_file() or sha(f)!=MODEL_HASH:return JSONResponse({'error':'Thiếu bộ trích điểm.'},503)
    return FileResponse(f)

api.mount('/vision',StaticFiles(directory=VISION,check_dir=False))
api.mount('/ui',StaticFiles(directory=WEB))
