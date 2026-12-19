import io,unittest
import numpy as np
from fastapi.testclient import TestClient
from app.live_server import api,prepare,parse_raw
from app.errors import AppError
from m4.selected import decode

class Live(unittest.TestCase):
    def test_format(self):
        for shape in [(2,137,7),(5,138,4),(0,137,4)]:
            with self.assertRaises(ValueError):prepare(np.zeros(shape))
        x=np.ones((3,137,4),np.float32)
        x[1,3,3]=0
        self.assertEqual(prepare(x)[1,3].sum(),0)
        for bad in [-1,2,np.inf,np.nan]:
            x[0,0,3]=bad
            with self.assertRaises(ValueError):prepare(x)
    def test_split_guard_on_fabricated_metadata(self):
        b=io.BytesIO()
        np.savez(b,compact=np.zeros((1,137,4)),split='test')
        with self.assertRaises(AppError) as exc:parse_raw(b.getvalue(),'fake.npz')
        self.assertEqual(exc.exception.status,403)
    def test_multipart_gloss_and_repeat(self):
        self.assertEqual(decode([1,1,2],['lớp trưởng','ai']),['lớp trưởng','lớp trưởng','ai'])
    def test_web(self):
        with TestClient(api,base_url='http://127.0.0.1:8874') as c:
            self.assertEqual(c.get('/').status_code,200)
            self.assertEqual(sum(len(x) for x in c.get('/mapping').json().values()),137)
            self.assertEqual(c.post('/file?name=x.npy',headers={'Origin':'https://invalid.example'}).status_code,403)
            with self.assertRaises(Exception) as err:
                with c.websocket_connect('ws://127.0.0.1:8874/stream',headers={'Origin':'https://invalid.example'}):pass
            self.assertEqual(err.exception.code,1008)
    def test_raw(self):
        x=np.ones((4,137,4),np.float32)
        b=io.BytesIO();np.savez(b,compact=x,split='train',fps=30)
        y,fps=parse_raw(b.getvalue(),'fake.npz')
        np.testing.assert_array_equal(x,y)
        self.assertEqual(fps,30)
        b=io.BytesIO()
        np.savez(b,features=np.zeros((1,137,7),np.float32))
        with self.assertRaises(ValueError):parse_raw(b.getvalue(),'normalized.npz')
if __name__=='__main__':unittest.main()
