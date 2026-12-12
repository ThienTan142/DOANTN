"""One bounded disposable CPU worker, no training imports in the HTTP process."""
import asyncio
import json
import os
from pathlib import Path
import tempfile
import time
import numpy as np
import psutil
from pydantic import ValidationError
from app.errors import AppError
from app.contracts import WorkerResult


class Runner:
    async def predict(self,settings,sample,checkpoint,model,kind,decoder,request):
        with tempfile.TemporaryDirectory(prefix='doantn-inference-') as tmp:
            path=Path(tmp)/'features.npy';np.save(path,sample.features,allow_pickle=False)
            process=await asyncio.create_subprocess_exec(settings.python,'-m','app.worker',
                '--root',str(settings.root),'--checkpoint',str(checkpoint),'--model',model,'--decoder',decoder,
                '--features',str(path),cwd=settings.root,
                env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',
                         OPENBLAS_NUM_THREADS='1',PYTHONIOENCODING='utf-8'),
                stdout=asyncio.subprocess.PIPE,stderr=asyncio.subprocess.PIPE)
            task=asyncio.create_task(process.communicate());started=time.monotonic()
            try:
                while not task.done():
                    if psutil.virtual_memory().available<512*2**20:raise AppError(503,'RESOURCE_RAM','Worker đã dừng an toàn vì RAM trống dưới 512 MiB.')
                    if time.monotonic()-started>settings.timeout:raise AppError(504,'INFERENCE_TIMEOUT','Inference vượt thời gian chờ. Hãy thử chuỗi ngắn hơn.')
                    if await request.is_disconnected():raise AppError(499,'REQUEST_CANCELLED','Yêu cầu đã được hủy.')
                    await asyncio.sleep(.1)
                stdout,_=await task
                try:result=json.loads(stdout.decode('utf-8'))
                except (ValueError,UnicodeError):raise AppError(503,'WORKER_FAILED','Không khởi động được inference worker. Kiểm tra môi trường Python local.')
                if process.returncode!=0:
                    error=result.get('error',{})
                    raise AppError(503,error.get('code','WORKER_FAILED'),error.get('message','Inference worker chưa sẵn sàng.'))
                try:return WorkerResult.model_validate(result).model_dump()
                except ValidationError:raise AppError(503,'WORKER_FAILED','Inference worker trả về dữ liệu không hợp lệ.')
            finally:
                if process.returncode is None:
                    process.terminate()
                    try:await asyncio.wait_for(task,timeout=5)
                    except asyncio.TimeoutError:process.kill();await task
