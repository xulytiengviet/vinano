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
