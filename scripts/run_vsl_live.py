"""Start a loopback-only model demo. Load DirectGloss E22 once, before opening the camera."""
import uvicorn
from app.live_server import load,api
if __name__=='__main__':
    load()
    print('model DirectGloss E22 ready http://127.0.0.1:8874',flush=True)
    uvicorn.run(api,host='127.0.0.1',port=8874,ws='websockets',ws_max_size=35000,access_log=False)
