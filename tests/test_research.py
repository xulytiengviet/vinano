import pathlib
import tempfile
import unittest
import torch
from vinano.model import Nano
from vinano.tokenizer import Tokenizer
from vinano.bundle import export,load
from vinano.mtp import Draft,rollout,speculative,prefix,heal,load_draft
from vinano.vcorpus import windows

class ResearchTests(unittest.TestCase):
    def setUp(self): torch.set_num_threads(1)
    def test_windows(self):
        t=Tokenizer([],[]); s="Việt Nam "*30
        seq=list(windows(s,t,16))
        self.assertEqual(sum(len(x)-1 for x in seq),len(t.encode(s))+1)
        self.assertTrue(all(len(x)<=17 for x in seq))
    def test_mtp(self):
        torch.manual_seed(42)
        t=Tokenizer(["xin"],["xin"]); m=Nano(t,"smoke",32).eval()
        with tempfile.TemporaryDirectory() as d:
            path=pathlib.Path(d)/"m.vnn"; draft=pathlib.Path(d)/"d.npz"
            export(m,t,path)
            r=heal(path,["xin"],draft,steps=3,horizon=3,max_new=6)
            self.assertGreater(r["future_targets"],0)
            for backend in ("reference","native"):
                m,t=load(path,backend=backend); h=load_draft(draft,path,m)
                ids=prefix(t,m,"xin")
                self.assertEqual(rollout(m,ids,8),speculative(m,h,ids,8)[0])

    def test_ud_parser(self):
        from vinano.science import ud_texts
        self.assertEqual(list(ud_texts('# sent_id = a\n# text =Tiếng Việt\n\n# sent_id = b\n# text = Có dấu\n'.encode())),['Tiếng Việt','Có dấu'])

    def test_cached_decode(self):
        from vinano.decode import cached_decode,cached_greedy
        torch.manual_seed(123)
        t=Tokenizer(["xin"],["xin"])
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/"m.vnn"; export(Nano(t,"smoke",32),t,p)
            for backend in ("reference","native"):
                m,t=load(p,backend=backend)
                for n in (1,4,17,30,32):
                    ids=[1]+[260]*(n-1)
                    with torch.no_grad():
                        h,c=m.cached_hidden(torch.tensor([ids[:1]]))
                        if n>1: h,c=m.cached_hidden(torch.tensor([ids[1:]]),c)
                        torch.testing.assert_close(h[0,-1],m.hidden(torch.tensor([ids]))[0,-1],rtol=2e-4,atol=2e-5)
                    expected=rollout(m,ids,8)
                    self.assertEqual(expected,cached_greedy(m,ids,8))
                    self.assertEqual(expected,cached_decode(m,ids,8,Draft(32,3))[0])
    def test_shard_batch_exposures(self):
        from vinano.fulltrain import shard_batches
        t=Tokenizer([],[])
        rows=[{"text":"Việt Nam "*i} for i in range(1,20)]
        batches=list(shard_batches(rows,t,16,4,42))
        self.assertEqual(sum(len(s)-1 for b in batches for s,_ in b),sum(len(t.encode(r["text"]))+1 for r in rows))
