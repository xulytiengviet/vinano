import tempfile
import pathlib
import unittest
import numpy as np
import torch
from vinano.tokenizer import Tokenizer
from vinano.trit import pack,unpack
from vinano.model import Nano
from vinano.bundle import export,load
from vinano.train import fit,split
from vinano.cli import generate
from vinano.teacher import collect

class SDKTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
    def test_tokenizer(self):
        text="Tiếng Việt, yêu / yên! 👋 e\u0301\n\t漢字"
        t=Tokenizer.build([text])
        self.assertEqual(t.decode(t.encode(text)),text)
        self.assertEqual(t.decode(t.encode("chưa gặp: 🤖")), "chưa gặp: 🤖")
        self.assertTrue(any(t.groups))
    def test_trit(self):
        rng=np.random.default_rng(42)
        for n in range(100):
            x=rng.integers(-1,2,n,dtype=np.int8)
            self.assertTrue(np.array_equal(x,unpack(pack(x),n)))
        with self.assertRaises(ValueError): unpack(np.array([243],dtype=np.uint8),5)
    def test_bundle_parity(self):
        t=Tokenizer.build(["tiếng Việt"])
        m=Nano(t,"smoke",32).eval()
        ids=torch.tensor([[1]+t.encode("tiếng Việt")])
        with tempfile.TemporaryDirectory() as d:
            path=pathlib.Path(d)/"model.vnn"
            export(m,t,path)
            other,t2=load(path)
            torch.testing.assert_close(m(ids),other(ids),rtol=1e-5,atol=1e-6)
            self.assertEqual(t.to_dict(),t2.to_dict())
    def test_fit_offline(self):
        with tempfile.TemporaryDirectory() as d:
            data=pathlib.Path(d)/"data.jsonl"; out=pathlib.Path(d)/"model.vnn"
            data.write_text('{"prompt":"Một","answer":"một"}\n{"prompt":"Hai","answer":"hai"}\n{"prompt":"Ba","answer":"ba"}\n',encoding="utf-8")
            r=fit(data,out,"smoke",3,32,2)
            self.assertEqual(r["steps"],3)
            self.assertAlmostEqual(r["holdout_nll"],r["export_nll"],places=4)
            m,t=load(out)
            self.assertIsInstance(generate(m,t,"Một",2),str)
    def test_holdout(self):
        train,val=split([{"prompt":x} for x in ["a","a","b","c"]])
        self.assertFalse({r["prompt"] for r in train}&{r["prompt"] for r in val})
    def test_teacher_consent(self):
        with self.assertRaises(ValueError): collect({}, "none", "none")
if __name__=="__main__":
    unittest.main()
