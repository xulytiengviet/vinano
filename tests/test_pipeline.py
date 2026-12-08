import json
import pathlib
import tempfile
import unittest
import torch
from vinano.pipeline import run,load_stage,instruction
from vinano.alignment import group_advantage,joint_advantage,verify,policy_step
from vinano.tokenizer import Tokenizer
from vinano.model import Nano

class PipelineTests(unittest.TestCase):
    def setUp(self): torch.set_num_threads(1)
    def test_advantages(self):
        a=group_advantage(torch.tensor([1.,0.,0.,0.]))
        self.assertAlmostEqual(float(a[0]),3**.5,places=5)
        torch.testing.assert_close(group_advantage(torch.ones(4)),torch.zeros(4))
        old=torch.tensor([-2.,-1.]); teacher=torch.tensor([-1.,-3.])
        torch.testing.assert_close(joint_advantage(torch.tensor(1.),old,teacher),torch.tensor([1.8,-1.2]))
        self.assertTrue(bool((joint_advantage(torch.tensor(1.),old,teacher,False)<=-1.5).all()))
    def test_verifiers(self):
        self.assertEqual(verify({"answer":"42"},"42"),(1.,True))
        self.assertEqual(verify({"answer":"{}","verifier":"json"},"bad"),(0.,False))
        self.assertEqual(verify({"answer":"{\"x\":1}","verifier":"json"},"{\"x\":1}"),(1.,True))
    def test_policy_update(self):
        torch.manual_seed(7)
        tok=Tokenizer(["a"],["a"]); m=Nano(tok,"smoke",16)
        teacher=Nano(tok,"smoke",16).eval().requires_grad_(False)
        opt=torch.optim.AdamW(m.parameters(),lr=1e-4)
        before=m.tok.weight.detach().clone()
        result=policy_step(m,tok,{"prompt":"a","answer":"a"},opt,"cpu",group=2,max_new=2,teacher=teacher)
        self.assertTrue(result["active"])
        self.assertFalse(torch.equal(before,m.tok.weight))
    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as d:
            root=pathlib.Path(d)
            datasets={"vi":[{"text":"tiếng Việt học máy"}],"replay":[{"text":"hello world"}],
                "eval_vi":[{"text":"Việt Nam"}],"eval_replay":[{"text":"new world"}],
                "sft":[{"prompt":"xin","answer":"chào"}],
                "long":[{"prompt":"xin "*12,"answer":"chào"}],
                "eval_tasks":[{"prompt":"khác","answer":"đáp"}],
                "rlvr":[{"prompt":"a","answer":"b"}]}
            c={"preset":"smoke","short_context":16,"context":40,"batch_size":1,"out_dir":str(root/"out"),
                "steps":{"pretrain":1,"sft_short":1,"sft_long":1,"rlvr":1},"rollout_tokens":2,"group":2}
            for k,rows in datasets.items():
                p=root/(k+".jsonl"); p.write_text("\n".join(json.dumps(r,ensure_ascii=False) for r in rows),encoding="utf-8"); c[k]=str(p)
            r=run(c); self.assertEqual(len(r["stages"]),4)
            self.assertEqual(r["release_status"],"experimental_candidate")
            self.assertTrue((root/"out/candidate.vnn").exists())
            m,t=load_stage(root/"out/pretrain.pt")
            self.assertEqual(m.context,40)
            c["out_dir"]=str(root/"leak"); c["eval_vi"]=c["vi"]
            with self.assertRaisesRegex(ValueError,"leakage"): run(c)
