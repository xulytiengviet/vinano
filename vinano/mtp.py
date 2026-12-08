"""Frozen-backbone multi-offset draft head and verified greedy speculative decoding."""
import json
import pathlib
import time
import statistics
from .decode import cached_decode,cached_greedy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .bundle import load,preflight
from .pipeline import sha
from .tokenizer import BOS,SEP,EOS,PAD
from .alignment import logits_policy

class Draft(nn.Module):
    def __init__(self,d,horizon=3):
        super().__init__()
        if not 2<=horizon<=5: raise ValueError("Invalid draft horizon")
        self.horizon=horizon
        self.offsets=nn.ModuleList(nn.Linear(d,d,bias=False) for _ in range(horizon-1))
        for layer in self.offsets: nn.init.eye_(layer.weight)
    def forward(self,h,embedding):
        return [F.linear(layer(h),embedding) for layer in self.offsets]

def choose(logits):
    return logits_policy(logits).argmax(dim=-1)

def prefix(tok,model,prompt):
    return [BOS]+tok.bounded(prompt,model.context//2,suffix=True)+[SEP]

@torch.no_grad()
def rollout(model,ids,count,sample=False):
    out=[]
    for _ in range(min(count,model.context-len(ids)+1)):
        logp=logits_policy(model(torch.tensor([ids+out]))[0,-1])
        t=int(torch.multinomial(logp.exp(),1)) if sample else int(logp.argmax())
        out.append(t)
        if t==EOS: break
    return out

def heal(model_path,prompts,out,steps=20,horizon=3,max_new=16,seed=42):
    if not 1<=steps<=100000 or not horizon<=max_new<=256 or not prompts: raise ValueError("Invalid healing budget")
    torch.manual_seed(seed)
    model,tok=load(model_path); model.eval().requires_grad_(False)
    head=Draft(model.tok.embedding_dim,horizon)
    opt=torch.optim.AdamW(head.parameters(),lr=1e-3)
    trained=targets=0; losses=[]
    for i in range(steps):
        ids=prefix(tok,model,prompts[i%len(prompts)])
        out_ids=rollout(model,ids,max_new,sample=(i%4==3))
        with torch.no_grad():
            hidden=model.hidden(torch.tensor([ids+out_ids[:-1]]))[0]
        terms=[]
        for k,layer in enumerate(head.offsets,2):
            n=len(out_ids)-k+1
            if n<=0: continue
            start=len(ids)-1
            h=hidden[start:start+n]
            y=torch.tensor(out_ids[k-1:])
            terms.append(F.cross_entropy(F.linear(layer(h),model.tok.weight),y,reduction="sum"))
            targets+=n
        if not terms: continue
        n=sum(max(0,len(out_ids)-k+1) for k in range(2,horizon+1))
        loss=sum(terms)/n
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        losses.append(float(loss.detach())); trained+=1
    if not trained: raise ValueError("No usable future-token targets")
    meta={"format":"VNMTP1","model_sha256":sha(model_path),"horizon":horizon,"dim":model.tok.embedding_dim}
    arrays={k:v.detach().numpy().astype("<f4") for k,v in head.state_dict().items()}
    arrays["meta"]=np.frombuffer(json.dumps(meta).encode(),np.uint8)
    with open(out,"xb") as f: np.savez(f,**arrays)
    report={**meta,"steps_requested":steps,"steps_trained":trained,"future_targets":targets,"first_loss":losses[0],"last_loss":losses[-1],"backbone_frozen":True,"rollout_policy":"75% greedy / 25% sampled","draft_sha256":sha(out)}
    pathlib.Path(str(out)+".json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report

def load_draft(path,model_path,model):
    preflight(path)
    with np.load(path,allow_pickle=False) as z:
        meta=json.loads(z["meta"].tobytes())
        if meta["format"]!="VNMTP1" or meta["model_sha256"]!=sha(model_path) or meta["dim"]!=model.tok.embedding_dim: raise ValueError("Draft/model mismatch")
        head=Draft(meta["dim"],meta["horizon"])
        if set(z.files)!=set(head.state_dict())|{"meta"}: raise ValueError("Draft inventory mismatch")
        state={}
        for k,v in head.state_dict().items():
            a=z[k]
            if a.shape!=tuple(v.shape) or a.dtype!=np.float32 or not np.isfinite(a).all(): raise ValueError("Invalid draft tensor")
            state[k]=torch.from_numpy(a.copy())
        head.load_state_dict(state)
    return head.eval()

@torch.no_grad()
def speculative(model,head,ids,max_new):
    result=[]; accepted=proposed=verify_calls=target_calls=0
    budget=min(max_new,model.context-len(ids)+1)
    while len(result)<budget:
        current=ids+result; remaining=budget-len(result)
        h=model.hidden(torch.tensor([current]))[0,-1]; target_calls+=1
        first=int(choose(F.linear(h,model.tok.weight)))
        draft=[first]
        for logit in head(h,model.tok.weight):
            if len(draft)>=remaining or draft[-1]==EOS: break
            draft.append(int(choose(logit)))
        if len(draft)==1:
            result.append(first)
            if first==EOS: break
            continue
        proposed+=len(draft)-1
        # One target forward verifies all proposed continuations; causal mask protects prefix.
        logits=model(torch.tensor([current+draft[:-1]]))[0,len(current)-1:]
        verify_calls+=1; target_calls+=1
        truth=choose(logits).tolist()
        for i,t in enumerate(draft):
            actual=truth[i]; result.append(actual)
            if i>0 and actual==t: accepted+=1
            if actual==EOS or actual!=t or len(result)>=budget: break
        if result[-1]==EOS: break
    return result,{"accepted_draft":accepted,"proposed_draft":proposed,"verification_calls":verify_calls,"target_calls":target_calls}

def compare(model_path,draft_path,prompts,max_new=16,backend="native",repeats=5):
    if not prompts or not 3<=repeats<=30: raise ValueError("At least 3 paired repeats required")
    model,tok=load(model_path,backend=backend); head=load_draft(draft_path,model_path,model)
    pairs=[]; stats=[]; generated=0
    for p in prompts:
        ids=prefix(tok,model,p)
        baseline=rollout(model,ids,max_new)
        cached=cached_greedy(model,ids,max_new)
        actual,s=cached_decode(model,ids,max_new,head)
        if baseline!=cached or baseline!=actual: raise RuntimeError("Greedy parity failed; disable draft")
        generated+=len(actual); stats.append(s)
    # Warmup above; alternate paired order across repetitions, identical prompts and tokens.
    for r in range(repeats):
        times={}
        for use_head in ([False,True] if r%2==0 else [True,False]):
            start=time.perf_counter()
            for p in prompts:
                cached_decode(model,prefix(tok,model,p),max_new,head if use_head else None)
            times[use_head]=time.perf_counter()-start
        pairs.append({"greedy_seconds":times[False],"speculative_seconds":times[True],"speedup":times[False]/times[True]})
    speeds=[p["speedup"] for p in pairs]
    accepted=sum(s["accepted_draft"] for s in stats); proposed=sum(s["proposed_draft"] for s in stats)
    median=statistics.median(speeds)
    return {"backend":backend,"prompts":len(prompts),"generated_tokens":generated,"greedy_parity":True,
        "accepted_draft":accepted,"proposed_draft":proposed,"acceptance_rate":accepted/proposed if proposed else 0.,
        "target_calls":sum(s["target_calls"] for s in stats),"repeats":repeats,"paired_samples":pairs,
        "measured_speedup":median,"speed_gate_pass":bool(generated>=100 and accepted>0 and median>=1.1 and min(speeds)>1.0),
        "gate":"at least 100 generated tokens; nonzero acceptance; paired median >=1.10x and all paired repeats >1.0x",
        "baseline":"cached greedy, same backend and prompts","model_sha256":sha(model_path),"draft_sha256":sha(draft_path)}
