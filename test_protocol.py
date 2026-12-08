"""CPU data correctness checks; no model training or inference."""
import unittest
import numpy as np
import torch
from harness import TEXT, SPLITS, TASKS, make_batch


class DataProtocolTests(unittest.TestCase):
    def test_text_partition_boundaries(self):
        a, b = int(.8*len(TEXT)), int(.9*len(TEXT))
        self.assertEqual(SPLITS['train'], TEXT[:a])
        self.assertEqual(SPLITS['val'], TEXT[a:b])
        self.assertEqual(SPLITS['test'], TEXT[b:])
        self.assertEqual(b''.join(SPLITS[k] for k in ('train','val','test')), TEXT)
        for split in SPLITS:
            for seq in (64,128):
                seed = 12345
                x,y=make_batch('lm',split,seed,batch=19,seq=seq)
                raw=np.frombuffer(SPLITS[split],dtype=np.uint8)
                starts=np.random.default_rng(seed).integers(0,len(raw)-seq-1,size=19)
                for j,start in enumerate(starts):
                    np.testing.assert_array_equal(x[j].numpy(),raw[start:start+seq])
                    np.testing.assert_array_equal(y[j].numpy(),raw[start+1:start+seq+1])
                    self.assertLess(start+seq,len(raw))
                self.assertTrue(torch.equal(x[:,1:],y[:,:-1]))

    def test_multi_query_recall_targets(self):
        x,y=make_batch('recall','test',90001000,batch=128,seq=64)
        for row,target in zip(x.tolist(),y.tolist()):
            keys=[v-32 for v in row[:48:2]]
            vals=row[1:48:2]
            self.assertEqual(len(set(keys)),24)
            self.assertTrue(all(0<=k<32 for k in keys))
            self.assertTrue(all(80<=v<96 for v in vals))
            mapping=dict(zip(keys,vals))
            for pos in range(48,56):
                self.assertTrue(128<=row[pos]<160)
                self.assertEqual(target[pos],mapping[row[pos]-128])
            self.assertEqual(sum(v!=-100 for v in target),8)
            self.assertTrue(all(v==-100 for v in target[:48]+target[56:]))
            self.assertEqual(row[56:],[2]*8)

    def test_selective_copy_targets_and_teacher_forcing(self):
        for seq in (64,128):
            x,y=make_batch('copy','test',90002000,batch=128,seq=seq)
            for row,target in zip(x.tolist(),y.tolist()):
                marked=[v-32 for v in row[:32] if 112<=v<128]
                self.assertEqual(len(marked),8)
                self.assertTrue(all(80<=v<96 or 112<=v<128 for v in row[:32]))
                self.assertEqual(row[32],3)
                self.assertEqual(target[32:40],marked)
                # The input at later output positions is the preceding answer.
                self.assertEqual(row[33:40],marked[:-1])
                self.assertEqual(row[40:],[2]*(seq-40))
                self.assertEqual(sum(v!=-100 for v in target),8)

    def test_count_targets(self):
        for seq in (64,128):
            x,y=make_batch('count','test',90003000,batch=128,seq=seq)
            self.assertTrue(((x==4)|(x==5)).all())
            expected=torch.cumsum(x-4,dim=1)%16+80
            self.assertTrue(torch.equal(y,expected))
            self.assertTrue(((y>=80)&(y<96)).all())

    def test_reproducibility_and_separate_streams(self):
        # The caller assigns disjoint seed ranges; synthetic split names alone
        # are not RNG domains in this implementation.
        for task in TASKS:
            x1,y1=make_batch(task,'test',90000000,batch=8)
            x2,y2=make_batch(task,'test',90000000,batch=8)
            self.assertTrue(torch.equal(x1,x2) and torch.equal(y1,y2))
            xv,yv=make_batch(task,'val',80000000,batch=8)
            xt,yt=make_batch(task,'train',1000000,batch=8)
            self.assertFalse(torch.equal(x1,xv))
            self.assertFalse(torch.equal(x1,xt))
            self.assertFalse(torch.equal(xv,xt))


if __name__=='__main__':
    unittest.main(verbosity=2)
