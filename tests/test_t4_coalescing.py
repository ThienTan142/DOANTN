import unittest

from src.training.t4_batch_policy import chunks, choose_batch, resume_identity, resume_batch


class BatchPolicyTests(unittest.TestCase):
    def test_same_optimizer_group_and_order(self):
        group = [[i, i+1] for i in range(0, 16, 2)]
        for size in (1, 2, 4, 8, 16):
            result = chunks(group, size, [10]*16, 'model1')
            self.assertEqual([i for c in result for i in c], list(range(16)))
            self.assertTrue(all(len(c) <= size for c in result))
        self.assertEqual(len(chunks(group, 8, [10]*16, 'model1')), 2)
        self.assertEqual(chunks(group, 16, [10]*16, 'model1'), [list(range(16))])

    def test_partial_group_and_conformer_padding_preserved(self):
        group = [[0, 1], [2, 3], [4, 5], [6]]
        lengths = [3, 7, 4, 7, 9, 12, 5]
        self.assertEqual(chunks(group, 8, lengths, 'model3'), [[0,1,2,3], [4,5], [6]])
        self.assertEqual(chunks(group, 4, lengths, 'model2'), [[0,1,2,3], [4,5,6]])

    def test_fallback_and_speed_gate(self):
        rows = [{'batch': 2, 'passed': True, 'seconds': 10, 'peak_mib': 500},
                {'batch': 4, 'passed': True, 'seconds': 8, 'peak_mib': 1000},
                {'batch': 8, 'passed': False, 'seconds': 3, 'peak_mib': 1200}]
        self.assertEqual(choose_batch(rows, 15000), 4)
        rows[1]['seconds'] = 9.8
        self.assertEqual(choose_batch(rows, 15000), 2)
        rows[1].update(seconds=8, peak_mib=14900)
        self.assertEqual(choose_batch(rows, 15000), 2)

    def test_resume_identity_never_accepts_other_changes(self):
        base = {'variant': 'model1', 'data': 'abc', 'engine': 'locked'}
        policy = {'name': 'T4_GROUP_COALESCE_V1', 'sha256': 'aaa'}
        enhanced = dict(base, execution_policy=policy)
        self.assertEqual(resume_identity(base, base, policy), base)
        self.assertEqual(resume_identity(enhanced, base, policy), enhanced)
        for bad in (dict(base, data='wrong'), dict(enhanced, execution_policy={}),
                    dict(enhanced, extra='unknown')):
            with self.assertRaises(ValueError):
                resume_identity(bad, base, policy)

    def test_batch16_requires_improvement_over_best_smaller_batch(self):
        rows = [{'batch':b,'passed':True,'seconds':s,'peak_mib':b*200}
                for b,s in ((2,1.),(4,.65),(8,.44),(16,.43))]
        self.assertEqual(choose_batch(rows,15000),8)
        rows[-1]['seconds']=.4
        self.assertEqual(choose_batch(rows,15000),16)
        rows[-1]['peak_mib']=14500
        self.assertEqual(choose_batch(rows,15000),8)
        rows[-1].update(peak_mib=3000,passed=False)
        self.assertEqual(choose_batch(rows,15000),8)

    def test_v1_identity_migration_is_exact_and_whitelisted(self):
        base={'data':'locked','engine':'locked'}
        old={'name':'V1','sources':{'one':'exact'}}
        new={'name':'V2','sources':{'one':'new'}}
        stored=dict(base,execution_policy=old)
        self.assertEqual(resume_identity(stored,base,new,[old]),stored)
        for bad in (dict(stored,data='changed'),
                    dict(base,execution_policy={'name':'V1','sources':{'one':'bad'}})):
            with self.assertRaises(ValueError): resume_identity(bad,base,new,[old])

    def test_batch16_migration_does_not_forget_oom_reduction(self):
        self.assertEqual(resume_batch(16,{'micro_batch':8,'oom_reductions':0},True),16)
        self.assertEqual(resume_batch(16,{'micro_batch':4,'oom_reductions':1},True),4)
        self.assertEqual(resume_batch(16,{'micro_batch':8,'oom_reductions':0},False),8)
        self.assertEqual(resume_batch(16,{},True),16)

    def test_invalid_batch_rejected(self):
        for n in (0, 3, 32):
            with self.assertRaises(ValueError):
                chunks([[0,1]], n, [2,2], 'model1')


if __name__ == '__main__':
    unittest.main()
