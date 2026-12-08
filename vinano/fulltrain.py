"""Resumable complete Vcorplus epoch, atomic per-shard checkpoints and audited counters."""
import itertools
import json
import pathlib
import random
import tempfile
import time
import torch
from torch.nn import functional as F
from .vcorpus import entries,rows,windows,COMMIT,MANIFEST_SHA
from .model import Nano
from .pipeline import collate,sha,save_stage
from .tokenizer import Tokenizer
from .bundle import export

def atomic_save(obj,path):
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as file: tmp=pathlib.Path(file.name)
    try:
        torch.save(obj,tmp); tmp.replace(path)
    finally: tmp.unlink(missing_ok=True)

def atomic_json(obj,path):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2),encoding="utf-8"); tmp.replace(path)

def shard_batches(records,tok,context,batch_size,seed):
    rng=random.Random(seed)
    for i in range(0,len(records),256):
        seqs=[(s,0) for r in records[i:i+256] for s in windows(r["text"],tok,context)]
        seqs.sort(key=lambda x:len(x[0]))
        batches=[seqs[j:j+batch_size] for j in range(0,len(seqs),batch_size)]
        rng.shuffle(batches)
        yield from batches

def full_epoch(root,out,*,fetch=False,preset="nano10",context=128,batch_size=32,device="cpu",threads=4,seed=42,max_minutes=0,max_shards_this_run=0):
    if not 16<=context<=1024 or not 1<=batch_size<=64 or not 1<=threads<=64 or max_minutes<0 or max_shards_this_run<0: raise ValueError("Invalid budget")
    out=pathlib.Path(out); out.mkdir(parents=True,exist_ok=True)
    ck=out/"resume.pt"; start=time.monotonic()
    torch.set_num_threads(threads); torch.manual_seed(seed)
    all_entries=entries(root,"train",fetch)
    cfg={"dataset":COMMIT,"manifest":MANIFEST_SHA,"preset":preset,"context":context,"batch_size":batch_size,"seed":seed,"shards":[e["sha256"] for e in all_entries]}
    if len(all_entries)!=77 or sum(e["words"] for e in all_entries)!=19196879 or sum(e["rows"] for e in all_entries)!=365222: raise ValueError("Unexpected full train split")
    # Verify original shard independently rather than reopening all earlier shards.
    from .vcorpus import shard_rows
    if ck.exists():
        saved=torch.load(ck,map_location="cpu",weights_only=True)
        if saved["config"]!=cfg: raise ValueError("Resume config mismatch")
        tok=Tokenizer(**saved["tokenizer"]); model=Nano(tok,preset,context).to(device); model.load_state_dict(saved["model"])
        opt=torch.optim.AdamW(model.parameters(),lr=3e-4,betas=(.9,.95)); opt.load_state_dict(saved["optimizer"])
        report=saved["report"]
        n=report["shards_completed"]
        if not 0<=n<=len(all_entries) or report["source_words"]!=sum(e["words"] for e in all_entries[:n]) or report["records"]!=sum(e["rows"] for e in all_entries[:n]): raise ValueError("Resume counter mismatch")
    else:
        if any(out.iterdir()): raise ValueError("Nonempty run directory without resume checkpoint")
        # Distributed sampling across train shards only, no test leakage.
        tok=Tokenizer.build(r["text"] for e in all_entries[::4] for r in itertools.islice(shard_rows(root,e,"train",fetch),1024))
        model=Nano(tok,preset,context).to(device); opt=torch.optim.AdamW(model.parameters(),lr=3e-4,betas=(.9,.95))
        report={"schema":"vinano.full_epoch.v1","dataset_commit":COMMIT,"manifest_sha256":MANIFEST_SHA,"preset":preset,"params":sum(p.numel() for p in model.parameters()),"vocab":len(tok),"shards_completed":0,"records":0,"source_words":0,"student_token_exposures":0,"steps":0,"full_train_split_pass":False,"quality_certified":False,"shards":[]}
    began=report["shards_completed"]
    for index in range(began,len(all_entries)):
        if index>began and ((max_minutes and time.monotonic()-start>=max_minutes*60) or (max_shards_this_run and index-began>=max_shards_this_run)): break
        e=all_entries[index]; records=list(shard_rows(root,e,"train",fetch))
        model.train(); tokens=steps=0; summed=0.
        for batch in shard_batches(records,tok,context,batch_size,seed+index):
            x,y=collate(batch,device); opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(model(x).flatten(0,1),y.flatten(),ignore_index=-100)
            if not torch.isfinite(loss): raise ValueError("Nonfinite loss")
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True); opt.step()
            n=int((y!=-100).sum()); tokens+=n; steps+=1; summed+=float(loss.detach())*n
        expected=sum(len(tok.encode(r["text"]))+1 for r in records)
        if tokens!=expected or len(records)!=e["rows"] or sum(r["words"] for r in records)!=e["words"]: raise RuntimeError("Exposure count mismatch")
        report["shards_completed"]+=1; report["records"]+=len(records); report["source_words"]+=e["words"]
        report["student_token_exposures"]+=tokens; report["steps"]+=steps
        report["shards"].append({"path":e["path"],"sha256":e["sha256"],"words":e["words"],"tokens":tokens,"steps":steps,"mean_nll":summed/tokens})
        report["full_train_split_pass"]=report["shards_completed"]==77 and report["source_words"]==19196879 and report["records"]==365222
        atomic_save({"format":"VNRESUME1","config":cfg,"tokenizer":tok.to_dict(),"model":model.state_dict(),"optimizer":opt.state_dict(),"report":report},ck)
        atomic_json(report,out/"coverage.json")
        print(json.dumps({k:report[k] for k in ("shards_completed","source_words","student_token_exposures","steps","full_train_split_pass")}),flush=True)
    if report["full_train_split_pass"]:
        if not (out/"master.pt").exists(): save_stage(model,tok,out/"master.pt","vcorplus_full_epoch")
        export(model,tok,out/"model.vnn")
        report["model_sha256"]=sha(out/"model.vnn")
    atomic_json(report,out/"coverage.json")
    return report
