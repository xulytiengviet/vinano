"""Held-out corpus benchmark, per-source NLL and paired backend parity."""
import collections
import json
import math
import pathlib
import platform
import time
import torch
from torch.nn import functional as F
from .bundle import load
from .pipeline import sha,collate
from .vcorpus import rows,windows,COMMIT,MANIFEST_SHA

@torch.no_grad()
def evaluate(root,model_path,*,split="test",max_records=0,max_shards=0,fetch=False,threads=2,backend="reference"):
    if split not in ("validation","test") or max_records<0 or max_shards<0 or not 1<=threads<=64: raise ValueError("Invalid evaluation budget")
    torch.set_num_threads(threads)
    model,tok=load(model_path,backend=backend)
    groups=collections.defaultdict(lambda:[0.,0,0])
    start=time.perf_counter(); count=0
    import itertools
    stream=rows(root,split,fetch,max_shards)
    if max_records: stream=itertools.islice(stream,max_records)
    for r in stream:
        for seq in windows(r["text"],tok,model.context):
            x,y=collate([(seq,0)],"cpu")
            loss=float(F.cross_entropy(model(x).flatten(0,1),y.flatten(),reduction="sum"))
            if not math.isfinite(loss): raise ValueError("Nonfinite NLL")
            for k in (r["source"],"all"):
                groups[k][0]+=loss; groups[k][1]+=len(seq)-1
        for k in (r["source"],"all"): groups[k][2]+=1
        count+=1
    if not count: raise ValueError("Empty evaluation")
    result={k:{"nll":v[0]/v[1],"perplexity":math.exp(v[0]/v[1]),"target_tokens":v[1],"records":v[2]} for k,v in groups.items()}
    return {"schema":"vinano.science.v1","dataset_commit":COMMIT,"manifest_sha256":MANIFEST_SHA,"model_sha256":sha(model_path),
            "split":split,"records":count,"subset":bool(max_records or max_shards),"backend":backend,"threads":threads,
            "platform":platform.platform(),"torch":str(torch.__version__),"seconds":time.perf_counter()-start,"scores":result,
            "external_independent_review":False,"quality_certified":False}


UD_REV="fa7130860b65db9db342542c51dc57badd30fa9e"
UD_HASH="abc1b0ea98661bbb494a8c0da123ba2fe1a3ef71322c380fe66468884d9b4285"
UD_URL="https://raw.githubusercontent.com/UniversalDependencies/UD_Vietnamese-VTB/"+UD_REV+"/vi_vtb-ud-test.conllu"

def ud_texts(data):
    for line in data.decode("utf-8").splitlines():
        if line.startswith("# text ="):
            t=line[len("# text ="):].lstrip(" ")
            if t.strip(): yield t

@torch.no_grad()
def external_ud(model_path,cache,fetch=False,max_records=0,threads=2,backend="reference"):
    import hashlib
    import itertools
    import urllib.request
    if max_records<0 or not 1<=threads<=64: raise ValueError("Invalid evaluation budget")
    cache=pathlib.Path(cache); cache.mkdir(parents=True,exist_ok=True)
    path=cache/"vi_vtb-ud-test.conllu"
    if path.exists(): raw=path.read_bytes()
    elif fetch:
        with urllib.request.urlopen(UD_URL,timeout=90) as response: raw=response.read(538634)
    else: raise FileNotFoundError(path)
    if len(raw)!=538633 or hashlib.sha256(raw).hexdigest()!=UD_HASH: raise ValueError("UD test digest mismatch")
    if not path.exists(): path.write_bytes(raw)
    torch.set_num_threads(threads)
    model,tok=load(model_path,backend=backend)
    texts=list(ud_texts(raw))
    if len(texts)!=800: raise ValueError("Unexpected UD test sentence count")
    if max_records: texts=texts[:max_records]
    total=tokens=byte_count=0; start=time.perf_counter()
    for t in texts:
        byte_count+=len(t.encode("utf-8"))
        for seq in windows(t,tok,model.context):
            x,y=collate([(seq,0)],"cpu")
            # NLL includes document EOS; byte count is descriptive, not bits-per-byte.
            logits=model(x)
            loss=F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction="none")
            if not torch.isfinite(loss).all(): raise ValueError("Nonfinite external loss")
            total+=float(loss.sum()); tokens+=len(seq)-1
    return {"schema":"vinano.external_ud.v1","dataset":"UD Vietnamese VTB test","revision":UD_REV,"dataset_sha256":UD_HASH,
            "model_sha256":sha(model_path),"backend":backend,"sentences":len(texts),"full_test":len(texts)==800,
            "target_tokens_including_eos":tokens,"utf8_bytes":byte_count,"nll":total/tokens,"perplexity":math.exp(total/tokens),
            "uniform_token_baseline_nll":math.log(len(tok)),"vocab":len(tok),
            "seconds":time.perf_counter()-start,"threads":threads,"platform":platform.platform(),
            "contamination_note":"Vcorplus upstream excludes normalized UD dev/test sentences; other training sources or near matches are not certified.",
            "independent_dataset":True,"external_independent_review":False,"quality_certified":False}
