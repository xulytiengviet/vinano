import importlib.util,unittest
HAS_COM=importlib.util.find_spec("com") is not None
@unittest.skipUnless(HAS_COM,"optional pinned Cơm SDK not installed")
class ComBridge(unittest.TestCase):
    def test_contract(self):
        from vinano.com_bridge import verify,encode
        from vinano.tokenizer import Tokenizer
        tok=Tokenizer(["Hòa"],["hoa"])
        r,ids=encode("Hòa AI 👋\ne\u0301",tok)
        self.assertEqual(verify()["formal_surface_count"],23361)
        self.assertEqual(tok.decode(ids,errors="strict"),r["raw"])
    def test_candidate_gradient(self):
        import torch
        from com.interop import sha,teacher_record
        from vinano.com_bridge import candidate_loss
        from vinano.tokenizer import Tokenizer
        from vinano.model import Nano
        torch.manual_seed(27)
        tok=Tokenizer(["tôi","tối","toi"],["toi","toij","toi"])
        model=Nano(tok,"smoke",32)
        source=dict(text="tôi",doc_id="demo",source="demo",url="https://example.org",license="CC0-1.0",attribution="demo",split="train");source["id"]=sha(source["text"])
        record=teacher_record(source,"toi",["tôi","tối"],[2.,0.],"a"*64,"b"*64)
        loss=candidate_loss(model,tok,record,source)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(any(p.grad is not None and bool(p.grad.abs().sum()>0) for p in model.parameters()))
        with self.assertRaises(ValueError):candidate_loss(model,tok,record,source|{"split":"test"})
