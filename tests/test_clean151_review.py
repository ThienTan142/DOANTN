import csv,json,unittest,zipfile
from collections import Counter
import numpy as np
from scripts.clean151_spelling_release import FINAL,ZIP,RULES,SID,DEV,lines,sha
from scripts.clean151_motion_review import DEST,distances,descriptors,N


class Motion(unittest.TestCase):
    def test_identical_and_different(self):
        rng=np.random.default_rng(42)
        x=rng.random((N,137,4),dtype=np.float32)
        x[:,:,3]=1.
        x[:,43,:2]=(.7,.4)
        x[:,44,:2]=(.3,.4)
        a=descriptors(x)[None]
        x[:,:42,:2]+=.25
        b=descriptors(x)[None]
        self.assertLess(distances(a,a)[0],.002)
        self.assertGreater(distances(a,b)[0],.5)
        self.assertAlmostEqual(distances(a,b)[0],distances(b,a)[0],places=4)

    def test_missing(self):
        x=np.zeros((1,N,2,43),dtype=np.float32)
        self.assertTrue(np.isnan(distances(x,x)[0]))


@unittest.skipUnless((FINAL/'READY.json').exists(),'private review required')
class Release(unittest.TestCase):
    def test_patch_and_oov(self):
        root=FINAL/'development'
        for f in ['units.json','train.jsonl']:
            self.assertEqual(sha(root/f),sha(DEV/f))
        vocab={g for r in lines(root/'train.jsonl') for g in r['tokens']}
        counts=Counter()
        oov=Counter()
        affected=total=0
        for a,b in zip(lines(DEV/'validation.jsonl'),lines(root/'validation.jsonl'),strict=True):
            old,new=a.pop('tokens'),b.pop('tokens')
            self.assertEqual(a,b)
            for g,t in zip(old,new,strict=True):
                if g!=t:
                    self.assertEqual((t,b['sid']),(RULES[g],SID[g]))
                    counts[g]+=1
            missing=[g for g in new if g not in vocab]
            oov.update(missing)
            affected+=bool(missing)
            total+=len(new)
        self.assertEqual((len(counts),counts.total()),(11,23))
        self.assertEqual((len(vocab),len(oov),oov.total(),affected,total),(9365,714,1572,1087,14004))

    def test_package(self):
        with zipfile.ZipFile(FINAL/ZIP) as z:
            self.assertIsNone(z.testzip())
            self.assertEqual(set(z.namelist()),{'units.json','train.jsonl','validation.jsonl','DIRECT_MANIFEST.json'})
            self.assertFalse(json.loads(z.read('DIRECT_MANIFEST.json'))['test_included'])

    def test_review_scope(self):
        with (DEST/'review.csv').open(encoding='utf-8-sig') as f:
            items=list(csv.DictReader(f))
        boundary=[r for r in items if r['group']=='boundary']
        self.assertEqual((len(boundary),len({r['A'] for r in boundary})),(62,60))
        self.assertTrue(all(int(r['usable'])>0 and int(r['equal_context'])==0 for r in boundary))
        with (DEST/'numeric_control.csv').open(encoding='utf-8-sig') as f:
            self.assertEqual({r['OOV'] for r in csv.DictReader(f)},{'một tháng','mười giờ','2 tuần','2 năm','7 giờ'})
        with (DEST/'windows.csv').open(encoding='utf-8-sig') as f:
            self.assertEqual({r['split'] for r in csv.DictReader(f)},{'train','validation'})
