import asyncio
import csv
import io
import time
from urllib.parse import urlsplit
import uuid
import psutil
from fastapi import FastAPI,Request,Query
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse,JSONResponse,Response
from fastapi.staticfiles import StaticFiles
from starlette.exceptions import HTTPException

from app.errors import AppError
from app.settings import Settings,ROOT
from app.store import Store,COLS,now
from app.inputs import parse_sample
from app.catalog import models,project_info,training,validate_model,require_checkpoint
from app.runner import Runner
from app import contracts


def create_app(settings=None,runner=None,memory=None):
    settings=settings or Settings();runner=runner or Runner()
    memory=memory or (lambda:psutil.virtual_memory().available)
    store=Store(settings.data_dir/'app.sqlite');lock=asyncio.Lock()
    api=FastAPI(title='DOANTN Keypoint CSLR',version='1.0',docs_url=None,redoc_url=None,
        responses={status:dict(model=contracts.Failure) for status in (400,403,409,413,415,422,499,500,503,504)})

    @api.middleware('http')
    async def headers(request,call_next):
        if request.url.hostname not in ('localhost','127.0.0.1','::1'):
            return JSONResponse(AppError(400,'HOST','Chỉ chấp nhận truy cập local.').body(),status_code=400)
        origin=request.headers.get('origin')
        if request.method not in ('GET','HEAD','OPTIONS') and origin:
            try:o=urlsplit(origin)
            except ValueError:return JSONResponse(AppError(403,'ORIGIN','Origin không hợp lệ.').body(),status_code=403)
            if o.scheme!=request.url.scheme or o.netloc!=request.url.netloc:
                return JSONResponse(AppError(403,'ORIGIN','Yêu cầu khác origin bị từ chối.').body(),status_code=403)
        response=await call_next(request)
        response.headers.update({'X-Content-Type-Options':'nosniff','Referrer-Policy':'no-referrer',
            'Content-Security-Policy':"default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'"})
        if request.url.path.startswith('/api/'):response.headers['Cache-Control']='no-store'
        return response

    @api.exception_handler(AppError)
    async def handled(request,error):return JSONResponse(error.body(),status_code=error.status)
    @api.exception_handler(RequestValidationError)
    async def invalid(request,error):return JSONResponse(AppError(422,'VALIDATION','Tham số yêu cầu không hợp lệ.').body(),status_code=422)
    @api.exception_handler(HTTPException)
    async def http_error(request,error):return JSONResponse(AppError(error.status_code,'HTTP_ERROR','Không tìm thấy tài nguyên hoặc yêu cầu không hợp lệ.').body(),status_code=error.status_code)
    @api.exception_handler(Exception)
    async def unexpected(request,error):
        import logging
        logging.getLogger('doantn.web').exception('Unexpected web application error')
        return JSONResponse(AppError(500,'INTERNAL','Có lỗi nội bộ khi xử lý yêu cầu. Kiểm tra log backend local.').body(),status_code=500)

    def require_ram(minimum=768):
        available=memory()/2**20
        if available<minimum:raise AppError(503,'RESOURCE_RAM',f'Cần ít nhất {minimum:,} MiB RAM trống để xử lý.',dict(availableMb=round(available),requiredMb=minimum))

    async def body(request,limit):
        declared=request.headers.get('content-length')
        if declared and (not declared.isdigit() or int(declared)>limit):raise AppError(413,'FILE_SIZE','Tệp vượt giới hạn cho phép.')
        data=bytearray()
        async for chunk in request.stream():
            data.extend(chunk)
            if len(data)>limit:raise AppError(413,'FILE_SIZE','Tệp vượt giới hạn cho phép.')
        return bytes(data)

    @api.get('/api/v1/system',response_model=contracts.System)
    def system():
        return dict(**project_info(settings),availableRamMb=round(memory()/2**20),inferenceBusy=lock.locked(),
                    limits=dict(uploadMb=settings.max_upload//1024**2,maxFrames=settings.max_frames),scope='keypoints_to_gloss',appVersion='1.0')

    @api.get('/api/v1/models',response_model=contracts.Models)
    def model_list():return dict(items=models(settings))

    @api.post('/api/v1/samples/inspect',response_model=contracts.Inspection)
    async def inspect(request:Request,filename:str=Query(max_length=200),sourceSplit:str='demo'):
        require_ram();sample=parse_sample(await body(request,settings.max_upload),filename,sourceSplit,settings)
        return dict(sample=sample.summary,preview=sample.preview)

    @api.post('/api/v1/predictions',response_model=contracts.Prediction)
    async def predict(request:Request,filename:str=Query(max_length=200),modelId:str='model1',
                      checkpointKind:str='best',decoder:str='greedy',sourceSplit:str='demo'):
        validate_model(modelId)
        if decoder not in ('greedy','beam'):raise AppError(422,'DECODER','Chọn greedy hoặc beam.')
        if sourceSplit=='test':raise AppError(403,'TEST_LOCKED','Tập test đang khóa.')
        if lock.locked():raise AppError(409,'INFERENCE_BUSY','Một yêu cầu nhận dạng đang chạy. Vui lòng chờ.')
        async with lock:
            require_ram(1500);started=time.monotonic()
            sample=parse_sample(await body(request,settings.max_upload),filename,sourceSplit,settings)
            if sample.summary['validRatio']==0:raise AppError(422,'NO_VALID_POINTS','Không có landmark hợp lệ để nhận dạng.')
            checkpoint,_=require_checkpoint(settings,modelId,checkpointKind)
            result=await runner.predict(settings,sample,checkpoint,modelId,checkpointKind,decoder,request)
            value=dict(id=uuid.uuid4().hex,createdAt=now(),modelId=modelId,checkpointKind=checkpointKind,
                decoder=decoder,filename=sample.summary['filename'],sampleSha256=sample.summary['sha256'],
                frames=sample.summary['frames'],**result)
            value.update(glossText=' | '.join(value['tokens']),emptyPrediction=not value['tokens'],
                         totalMs=round((time.monotonic()-started)*1000,2),researchCheckpoint=True)
            store.add(value);return value

    @api.get('/api/v1/history',response_model=contracts.History)
    def history(page:int=Query(1,ge=1),pageSize:int=Query(10,ge=1,le=50)):return store.history(page,pageSize)
    @api.delete('/api/v1/history',response_model=contracts.Deleted)
    def clear_history():store.clear();return dict(deleted=True)
    @api.get('/api/v1/training',response_model=contracts.Training)
    def training_metrics():return training(settings,store)
    @api.post('/api/v1/training/{modelId}/imports',response_model=contracts.MetricSnapshot)
    async def import_metrics(modelId:str,request:Request):
        validate_model(modelId);return store.import_metrics(modelId,await body(request,1024**2))
    @api.get('/api/v1/training/{modelId}/metrics.csv')
    def export_metrics(modelId:str):
        validate_model(modelId);snapshot=next(m for m in training(settings,store)['models'] if m['modelId']==modelId)
        if not snapshot['rows']:raise AppError(404,'METRICS_EMPTY','Chưa có metrics để xuất.')
        f=io.StringIO(newline='');writer=csv.DictWriter(f,fieldnames=COLS);writer.writeheader();writer.writerows(snapshot['rows'])
        return Response(('\ufeff'+f.getvalue()).encode('utf-8'),media_type='text/csv',headers={'Content-Disposition':f'attachment; filename="{modelId}_history.csv"'})

    static=ROOT/'app/static'
    api.mount('/static',StaticFiles(directory=static,check_dir=False),name='static')
    @api.get('/')
    def index():return FileResponse(static/'index.html')
    api.state.settings=settings;api.state.store=store
    return api
