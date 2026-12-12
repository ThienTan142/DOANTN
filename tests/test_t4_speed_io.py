import hashlib
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

from src.utils.t4_speed_io import GroupPrefetch, commit_file, cpu_plan


class SpeedIOTests(unittest.TestCase):
    def setUp(self):
        # Tiny integer/I/O fixtures only; test guard behavior separately below.
        self.memory=patch('src.utils.t4_speed_io.psutil.virtual_memory',
                          return_value=SimpleNamespace(available=4*2**30))
        self.memory.start();self.addCleanup(self.memory.stop)

    def test_low_ram_stops_before_reading(self):
        class Data:
            def __getitem__(self,i):raise AssertionError('must not read below the guard')
        with patch('src.utils.t4_speed_io.psutil.virtual_memory',return_value=SimpleNamespace(available=500*2**20)):
            with self.assertRaises(MemoryError):
                with GroupPrefetch(Data(),[[0]],enabled=True) as p:p.take(0)

    def test_cpu_threads_leave_room_for_two_prefetchers(self):
        self.assertEqual(cpu_plan(4)['threads_per_model'],1)
        self.assertEqual(cpu_plan(8)['threads_per_model'],3)
        self.assertEqual(cpu_plan(32)['threads_per_model'],4)

    def test_prefetch_keeps_order_and_reads_only_once(self):
        seen=[]
        class Data:
            def __getitem__(self,i): seen.append((i,threading.current_thread().name));return i*10
        with GroupPrefetch(Data(),[[0,1],[2,3],[4]],enabled=True) as p:
            self.assertEqual(p.take(0),{0:0,1:10})
            self.assertEqual(p.take(0),{0:0,1:10})  # Same group after an OOM retry.
            self.assertEqual(p.take(1),{2:20,3:30})
            self.assertEqual(p.take(2),{4:40})
        self.assertEqual([i for i,_ in seen],[0,1,2,3,4])

    def test_prefetch_error_propagates_and_thread_closes(self):
        class Data:
            def __getitem__(self,i): raise IOError('fixture checksum failed')
        with self.assertRaisesRegex(IOError,'checksum'):
            with GroupPrefetch(Data(),[[0]],enabled=True) as p:p.take(0)

    def test_atomic_write_retains_verified_previous_without_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'last.pt'
            commit_file(path,lambda f:f.write(b'old'))
            commit_file(path,lambda f:f.write(b'new'))
            self.assertEqual(path.read_bytes(),b'new')
            prior=path.with_name('last.pt.previous')
            self.assertEqual(prior.read_bytes(),b'old')
            self.assertEqual(prior.with_name(prior.name+'.sha256').read_text().strip(),hashlib.sha256(b'old').hexdigest())

    def test_partial_commit_is_always_recoverable(self):
        from src.utils import t4_speed_io as m
        for failure in (1,2,3,4):
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)/'last.pt'
                commit_file(path,lambda f:f.write(b'epoch1'))
                commit_file(path,lambda f:f.write(b'epoch2'))
                actual=m.os.replace;calls=[0]
                def fail(a,b):
                    calls[0]+=1
                    if calls[0]==failure: raise OSError('interrupted')
                    return actual(a,b)
                with patch.object(m.os,'replace',fail):
                    with self.assertRaises(OSError):commit_file(path,lambda f:f.write(b'epoch3'))
                valid=[]
                for p in (path,path.with_name('last.pt.previous')):
                    h=p.with_name(p.name+'.sha256')
                    if p.is_file() and h.is_file() and hashlib.sha256(p.read_bytes()).hexdigest()==h.read_text().strip():valid.append(p)
                self.assertTrue(valid)


if __name__=='__main__':unittest.main()
