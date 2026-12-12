"""Launch local-only application; never starts training or imports torch."""
import argparse
import psutil


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8766);a=p.parse_args()
    available=psutil.virtual_memory().available/2**20
    if available<768:raise SystemExit(f'RAM guard: còn {available:.0f} MiB; cần 768 MiB để mở web. Không có model nào được nạp.')
    import uvicorn
    uvicorn.run('app.server:create_app',factory=True,host='127.0.0.1',port=a.port,workers=1)
