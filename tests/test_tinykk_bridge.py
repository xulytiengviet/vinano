import unittest
from vinano.tinykk_bridge import verify,encode,vocab,validate_interchange
from vinano.tokenizer import Tokenizer

class TinyKkBridgeTests(unittest.TestCase):
    def test_frozen_core(self):
        c=verify()
        self.assertEqual(c["formal_surface_count"],23361)
        self.assertEqual(c["feature_abi"]["sizes"],[26,174,8,23363])
        self.assertEqual(c["mapping_sha256"],"db5f17e4733d1bdd7ad8fe1adb061c6fb31090cd3a101487a392e5f6fde53503")
    def test_interchange(self):
        tok=Tokenizer(["Hòa","hòa","AI","tiếng"],["hoa","hoa","ai","tieg"])
        s="Hòa hòa AI OpenAI tiếng TIẾNG 👋\ne\u0301"
        data=encode(s,tok); self.assertTrue(validate_interchange(data,tok))
        self.assertEqual(data["spans"][0]["ids"],data["spans"][2]["ids"])
        self.assertEqual(data["spans"][4]["ids"],[0]*4)
        self.assertEqual(tok.decode(data["vinano_token_ids"],errors="strict"),s)
        data["spans"][0]["ids"][0]=0
        with self.assertRaises(ValueError): validate_interchange(data,tok)
    def test_vocabulary(self):
        tok=Tokenizer(["hòa","AI"],["hoa","ai"])
        v=vocab(tok); self.assertEqual(len(v["rows"]),len(tok))
        self.assertEqual(v["rows"][1]["ids"],[1]*4)
        self.assertEqual(v["rows"][261]["ids"],[0]*4)
