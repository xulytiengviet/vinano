"""Pinned Vcorplus 20M shards, verified streaming and bounded CPU/GPU training."""
import gzip
import hashlib
import itertools
import json
import pathlib
import re
import tempfile
import urllib.request
import torch
from torch.nn import functional as F
from .pipeline import sha,save_stage,collate
from .tokenizer import Tokenizer,BOS,EOS
from .model import Nano
from .bundle import export

COMMIT="3396ce719fcc26e56eb238523d07c8bd0659d2ce"
MANIFEST_SHA="50a66f01521b5384aae5275b1fb32f87d9b7ea3fd5278d2df4f0a38a2d9a0bf5"
BASE="https://raw.githubusercontent.com/xulytiengviet/Vcorplus/"+COMMIT+"/data/v1/"
SPLITS=("train","validation","test")

def download(root,relative,expected,size=None):
    root=pathlib.Path(root); path=root/relative
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if sha(path)!=expected: raise ValueError("Hash mismatch: "+relative)
        return path
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as file:
            tmp=pathlib.Path(file.name)
            with urllib.request.urlopen(BASE+relative,timeout=90) as response:
                limit=size if size is not None else 1024*1024
                total=0
                for b in iter(lambda:response.read(65536),b""):
                    total+=len(b)
                    if total>limit: raise ValueError("Download too large")
                    file.write(b)
        if sha(tmp)!=expected or (size is not None and tmp.stat().st_size!=size): raise ValueError("Download hash/size mismatch")
        tmp.replace(path)
    finally:
        if tmp is not None: tmp.unlink(missing_ok=True)
    return path

def manifest(root,fetch=False):
    root=pathlib.Path(root)
    p=download(root,"manifest.json",MANIFEST_SHA) if fetch else root/"manifest.json"
    if sha(p)!=MANIFEST_SHA: raise ValueError("Unsupported Vcorplus manifest")
    return json.loads(p.read_text(encoding="utf-8"))

def entries(root,split,fetch=False,max_shards=0):
    if split not in SPLITS or max_shards<0: raise ValueError("Invalid split/shard budget")
    items=[e for e in manifest(root,fetch)["files"] if e["path"].startswith(split+"/")]
    return items[:max_shards] if max_shards else items

def rows(root,split,fetch=False,max_shards=0):
    for e in entries(root,split,fetch,max_shards):
        yield from shard_rows(root,e,split,fetch)

def shard_rows(root,e,split,fetch=False):
    rel=e["path"]
    if not re.fullmatch(r"(train|validation|test)/part-\d{5}\.jsonl\.gz",rel): raise ValueError("Invalid shard path")
    p=download(root,rel,e["sha256"],e["bytes"]) if fetch else pathlib.Path(root)/rel
    if p.stat().st_size!=e["bytes"] or sha(p)!=e["sha256"]: raise ValueError("Corrupt shard")
    # Verify entire uncompressed stream before exposing records.
    h=hashlib.sha256()
    with gzip.open(p,"rb") as file:
        for line in file: h.update(line)
    if h.hexdigest()!=e["jsonl_sha256"]: raise ValueError("Corrupt JSONL")
    count=words=0
    with gzip.open(p,"rt",encoding="utf-8") as file:
        for line in file:
            r=json.loads(line)
            if r["split"]!=split or hashlib.sha256(r["text"].encode()).hexdigest()!=r["id"] or not all(r.get(k) for k in ("source","license","url","attribution","doc_id")):
                raise ValueError("Invalid corpus record")
            count+=1; words+=r["words"]; yield r
    if count!=e["rows"] or words!=e["words"]: raise ValueError("Shard count mismatch")

def windows(text,tok,context):
    ids=[BOS]+tok.encode(text)+[EOS]
    for i in range(0,len(ids)-1,context):
        yield ids[i:i+context+1]

def train(root,out,*,preset="nano10",context=128,batch_size=4,epochs=1,max_steps=0,max_shards=0,vocab_rows=20000,device="cpu",threads=2,seed=42,fetch=False):
    if not 16<=context<=1024 or not 1<=batch_size<=64 or not 1<=epochs<=100 or max_steps<0 or not 1<=vocab_rows<=100000 or not 1<=threads<=64: raise ValueError("Invalid training budget")
    out=pathlib.Path(out); out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(threads); torch.manual_seed(seed)
    tok=Tokenizer.build(r["text"] for r in itertools.islice(rows(root,"train",fetch,max_shards),vocab_rows))
    model=Nano(tok,preset,context).to(device); opt=torch.optim.AdamW(model.parameters(),lr=3e-4,betas=(.9,.95))
    steps=tokens=records=words=0; first=last=None; completed=0; pending=[]
    def update():
        nonlocal steps,tokens,first,last
        x,y=collate(pending,device); opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(model(x).flatten(0,1),y.flatten(),ignore_index=-100)
        if not torch.isfinite(loss): raise ValueError("Nonfinite training loss")
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True); opt.step()
        steps+=1; tokens+=int((y!=-100).sum()); last=float(loss.detach())
        if first is None: first=last
        pending.clear()
    stopped=False
    for epoch in range(epochs):
        for r in rows(root,"train",fetch,max_shards):
            finished_record=True
            for seq in windows(r["text"],tok,context):
                pending.append((seq,0))
                if len(pending)==batch_size: update()
                if max_steps and steps>=max_steps:
                    stopped=True; finished_record=False; break
            if finished_record: records+=1; words+=r["words"]
            if stopped: break
        if stopped: break
        if pending: update()
        completed+=1
        if max_steps and steps>=max_steps: break
    save_stage(model,tok,out/"master.pt","vcorplus_pretrain")
    export(model,tok,out/"model.vnn")
    report={"schema":"vinano.vcorpus.v1","dataset_commit":COMMIT,"manifest_sha256":MANIFEST_SHA,
            "preset":preset,"params":sum(p.numel() for p in model.parameters()),"vocab":len(tok),"seed":seed,"context":context,
            "steps":steps,"student_token_exposures":tokens,"fully_consumed_records":records,"fully_consumed_source_words":words,
            "epochs_completed":completed,"requested_epochs":epochs,"train_shards_selected":len(entries(root,"train",fetch,max_shards)),
            "full_train_split_pass":completed>=1 and max_shards==0,"first_batch_nll":first,"last_batch_nll":last,
            "model_sha256":sha(out/"model.vnn"),"master_sha256":sha(out/"master.pt"),"quality_certified":False}
    (out/"train-report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report
