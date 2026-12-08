import tempfile
import pathlib
import unittest
import numpy as np
import torch
from vinano.native import PackedLinear,require_native
from vinano.model import Nano,BitLinear
from vinano.trit import pack
from vinano.bundle import export,load
from vinano.tokenizer import Tokenizer
from vinano.cli import generate
from vinano.resources import estimate,benchmark

class NativeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_kernel_random_and_row_boundaries(self):
        rng=np.random.default_rng(42)
        for m in (1,2,7,13,32,37):
            for k in (1,2,3,4,5,6,11,32,33,127):
                q=rng.integers(-1,2,(m,k),dtype=np.int8)
                scale=rng.uniform(.01,2,(m,1)).astype(np.float32)
                a=torch.from_numpy(rng.normal(size=(3,3,k)).astype(np.float32))
                layer=PackedLinear(pack(q),scale,m,k)
                torch.testing.assert_close(layer(a),a@torch.from_numpy((q*scale).T),rtol=2e-5,atol=2e-5)

    def test_invalid_abi_inputs(self):
        native=require_native()
        a=np.ones((1,5),np.float32); p=np.array([121],np.uint8); s=np.ones(1,np.float32); y=np.zeros(1,np.float32)
        native.matmul(a,p,s,y,1,1,5)
        self.assertEqual(y[0],0)
        for bad in range(243,256):
            with self.assertRaises(ValueError): native.matmul(a,np.array([bad],np.uint8),s,y,1,1,5)
        for scale in (0,-1,np.nan,np.inf):
            with self.assertRaises(ValueError): native.matmul(a,p,np.array([scale],np.float32),y,1,1,5)
        with self.assertRaises(ValueError): native.matmul(a,p,s,y,1,1,6)
        with self.assertRaises(ValueError): native.matmul(a,p,s,a.reshape(-1)[:1],1,1,5)
        with self.assertRaises(ValueError): native.matmul(a.astype(np.float64),p,s,y,1,1,5)
        with self.assertRaises(ValueError): native.matmul(a[:,:1],np.array([0],np.uint8),s,y,1,1,1)

    def test_all_valid_bytes(self):
        native=require_native()
        a=np.array([1,3,9,27,81],np.float32); s=np.ones(1,np.float32); y=np.zeros(1,np.float32)
        for b in range(243):
            native.matmul(a,np.array([b],np.uint8),s,y,1,1,5)
            self.assertEqual(y[0],b-121)

    def test_full_model_parity(self):
        torch.manual_seed(42)
        tok=Tokenizer(["xin","chào"],["xin","caol"])
        m=Nano(tok,"smoke",32).eval()
        with tempfile.TemporaryDirectory() as d:
            path=pathlib.Path(d)/"model.vnn"; export(m,tok,path)
            ref,_=load(path); nat,t=load(path,backend="native")
            self.assertFalse(any(isinstance(x,BitLinear) for x in nat.modules()))
            self.assertEqual(sum(isinstance(x,PackedLinear) for x in nat.modules()),4)
            self.assertTrue(all(p.device.type=="cpu" for p in nat.parameters()))
            for n in (1,5,16,32):
                ids=torch.randint(len(tok),(2,n))
                with torch.inference_mode():
                    torch.testing.assert_close(ref(ids),nat(ids),rtol=2e-4,atol=2e-5)
            self.assertEqual(generate(ref,t,"xin chào",5),generate(nat,t,"xin chào",5))
            self.assertLess(sum(p.numel()*p.element_size() for p in nat.parameters())+sum(p.numel()*p.element_size() for p in nat.buffers()),
                sum(p.numel()*p.element_size() for p in ref.parameters())+sum(p.numel()*p.element_size() for p in ref.buffers()))
            with self.assertRaises(ValueError): export(nat,t,path)
            report=benchmark(path,"xin",2,2,1,generate,"native")
            self.assertEqual(report["backend"],"native")
            self.assertGreater(report["latency_ms_p50"],0)
    def test_native_estimate(self):
        e=estimate("nano50",4096,256,32768,32768,"native")
        self.assertEqual(e["status"],"unverified")
        self.assertEqual(e["resident_weight_bytes_lower_bound"],e["packed_payload_bytes_lower_bound"])
