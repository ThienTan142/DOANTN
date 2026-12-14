"""Run from DOANTN with python -m unittest discover -s tests -p test_m4v21_diag_e20.py."""
import ast
import itertools
import json
import math
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from scripts import m4v21_diag_e20 as d
from m4v2.codec import decode, INVALID

ROOT=Path(__file__).resolve().parents[1]
# Isolate the existing pure functions without loading Torch on a low-memory laptop.
def pure(file,fn):
    a=ast.parse((ROOT/file).read_text(encoding='utf8'))
    a.body=[x for x in a.body if isinstance(x,ast.FunctionDef) and x.name==fn]
    scope={}
    exec(compile(a,file,'exec'),scope)
    return scope[fn]

emit=pure('m4/model.py','emit')
edits=pure('m4v2/engine.py','edits')

class E20Checks(unittest.TestCase):
    def test_exhaustive_ctc(self):
        rng=random.Random(90)
        for n in range(1,7):
            for _ in range(10):
                scores=[[rng.random() for k in range(3)] for t in range(n)]
                mass=Counter()
                for path in itertools.product(range(3),repeat=n):
                    ids=[]
                    emit(path,0,ids)
                    mass[tuple(ids)]+=math.prod(s[i] for s,i in zip(scores,path))
                frames=[(x,[(1,y),(2,z)]) for x,y,z in scores]
                self.assertEqual(tuple(d._dbeam(frames,10000)),max(mass,key=mass.get))
    def test_repeats_blank_and_alternatives(self):
        blank=(1,[(1,0)])
        sign=(0,[(1,1)])
        self.assertEqual(d._dbeam([blank]*500),[])
        self.assertEqual(d._dbeam([sign,sign]),[1])
        self.assertEqual(d._dbeam([sign,blank,sign]),[1,1])
        self.assertEqual(d._dbeam([(.55,[(1,.45)])]*2),[1])
        # Independent distribution of the number of nonblank runs, no beam pruning.
        off,on=[1.]+[0.]*589,[0.]*590
        for _ in range(589):
            off,on=([.99*(a+b) for a,b in zip(off,on)],
                    [.01*(a+b) for a,b in zip([0.]+off[:-1],on)])
        most_likely=max(range(590),key=lambda i:off[i]+on[i])
        self.assertEqual(most_likely,5)
        self.assertEqual(d._dbeam([(.99,[(1,.01)])]*589),[1]*most_likely)
        self.assertEqual(d._dbeam([(.9999,[(1,.0001)])]*589),[])
    def test_distance(self):
        seq=[list(v) for n in range(5) for v in itertools.product('ab',repeat=n)]
        for ref,hyp in itertools.product(seq,repeat=2):
            score,ops=d._dalign(ref,hyp)
            self.assertEqual(score,edits(ref,hyp))
            self.assertEqual(sum(op=='D' for _,op in ops),score[2])
            self.assertEqual([i for i,_ in ops],list(range(len(ref))))
    def test_bpe(self):
        v=['▁a','▁','b','␠c','␠','▁a␠b']
        self.assertTrue(d._dspell('a b',set(v)))
        self.assertFalse(d._dspell('a d',set(v)))
        self.assertEqual(decode([1,1,2,3,4],v),['a','a','b c'])
        for n in range(5):
            for ids in itertools.product(range(1,len(v)+1),repeat=n):
                self.assertEqual(sum(d._dfragment(ids,v).values()),decode(ids,v).count(INVALID))
    def test_report(self):
        rows=[]
        for i in range(6):
            r=dict(key=str(i),component=str(i//2),frames=3,blank_frames=2,high_blank=1,blank_sum=2.7,
                   retained=2.95,tokens=['a','a','b'])
            row=dict(r,ref=r['tokens'])
            row.update(d._ddecode(r,dict(greedy=[1],beam8=[1,1,2],greedy_blank_minus1=[1,2]),['▁a','▁b'],{'a'},decode,INVALID,edits))
            rows.append(row)
        base=d._dsummarize(rows,'greedy')
        self.assertEqual(base['D'],12)
        hist=[dict(epoch=i,train_online=dict(loss=1.,wer=.8),validation=dict(base,wer=.9 if i<16 else base['wer'])) for i in range(1,21)]
        with tempfile.TemporaryDirectory() as tmp:
            rep=d._dreport(rows,Counter(a=5),['▁a','▁b'],hist,Path(tmp),dict(best_epoch=16))
            self.assertEqual(rep['trend']['recommendation'],'CONTINUE_21_25_REVIEW')
            self.assertEqual(rep['paired_vs_greedy']['beam8']['components'],3)
            self.assertAlmostEqual(rep['paired_vs_greedy']['beam8']['delta_wer_pp'],-200/3)
            self.assertEqual(rep['all_metrics']['beam8']['novel_correct'],6)
            self.assertEqual(d._ddecision(hist,False)['recommendation'],'CHECK_GREEDY_REPLAY')
            self.assertEqual(d._ddecision(hist[::-1],True)['recommendation'],'REVIEW_BEFORE_21')
    def test_no_mutator(self):
        tree=ast.parse((ROOT/'scripts/m4v21_diag_e20.py').read_bytes())
        for node in ast.walk(tree):
            if isinstance(node,ast.Call):
                self.assertNotIn(getattr(node.func,'attr',''),{'fit','update_weights','train','step','backward','resume','save','evaluate','zero_grad'})
