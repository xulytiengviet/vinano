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
