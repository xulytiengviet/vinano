import json
import pathlib
import tempfile
import unittest
import zipfile
import numpy as np
import torch
from vinano.tokenizer import Tokenizer
from vinano.model import Nano
from vinano.bundle import export,load
from vinano.trit import pack,unpack
from vinano.train import split,batch
from vinano.resources import estimate

class CoreTests(unittest.TestCase):
    def test_all_trit_bytes(self):
        for b in range(243):
            x=np.array([b],dtype=np.uint8)
            np.testing.assert_array_equal(pack(unpack(x,5)),x)
        for b in range(243,256):
            with self.assertRaises(ValueError): unpack(np.array([b],dtype=np.uint8),5)
        with self.assertRaises(ValueError): unpack(np.array([0],dtype=np.uint8),1)
        with self.assertRaises(ValueError): unpack(np.array([],dtype=np.uint8),-1)
        self.assertEqual(int(pack([-1,0,1,-1,1])[0]),183)
    def test_unicode_bounds(self):
        t=Tokenizer([],[])
        for s in ["👋e\u0301", "Tiếng Việt", "漢字", "  \n"]:
            self.assertEqual(t.decode(t.encode(s),errors="strict"),s)
            for n in range(8):
                for suffix in [False,True]:
                    ids=t.bounded(s,n,suffix)
                    self.assertLessEqual(len(ids),n)
                    t.decode(ids,errors="strict")
    def test_group_split(self):
        rows=[{"prompt":p} for p in ["  TIẾNG Việt ","tiếng việt","tie\u0302\u0301ng việt","Khác"]]
        a,b=split(rows)
        self.assertTrue(len(a)==1 or len(b)==1)
    def test_mask(self):
        t=Tokenizer(["a","b"],["a","b"])
        x,y=batch([{"prompt":"a","answer":"b"}],t,16,"cpu")
        self.assertEqual(y[0,:4].tolist(),[-100,-100,261,2])
    def test_budget(self):
        t=Tokenizer(["a"],["a"]); m=Nano(t,"smoke",32)
        e=estimate("smoke",len(t),32)
        self.assertEqual(e["parameters"],sum(p.numel() for p in m.parameters()))
        self.assertEqual(estimate("nano50",4096,256,8192,1024)["status"],"infeasible_reference_runtime")
    def test_bundle_tamper(self):
        t=Tokenizer(["a"],["a"]); m=Nano(t,"smoke",32)
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d)/"ok.vnn"; bad=pathlib.Path(d)/"bad.vnn"
            export(m,t,p); loaded,_=load(p)
            with self.assertRaises(ValueError): export(loaded,t,bad)
            with np.load(p,allow_pickle=False) as z: arrays={k:z[k].copy() for k in z.files}
            arrays["tok.weight"][0,0]+=1
            with bad.open("wb") as file: np.savez(file,**arrays)
            with self.assertRaisesRegex(ValueError,"checksum"): load(bad)
            with zipfile.ZipFile(bad,"w") as z: z.writestr("../meta.npy",b"x")
            with self.assertRaises(ValueError): load(bad)
