"""VAI-inspired staged Nano training, fixed tokenizer, explicit replay and release gates."""
import hashlib
import json
import math
import pathlib
import random
import tempfile
import torch
from torch.nn import functional as F
from .model import Nano, PRESETS
from .tokenizer import Tokenizer,BOS,EOS,SEP,PAD
from .train import prompt_key,read_data
from .bundle import export,load
from .alignment import policy_step,verify

def sha(path):
    with open(path,"rb") as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
        return h.hexdigest()

def corpus(path):
    seen=set()
    with open(path,encoding="utf-8") as f:
        for line in f:
            if not line.strip(): continue
            r=json.loads(line); t=r.get("text")
            if not isinstance(t,str) or not t.strip(): raise ValueError("Corpus requires text")
            if len(t)>200000: raise ValueError("Split corpus documents into <=200000 characters")
            k=prompt_key(t)
            if k not in seen: seen.add(k); yield t

def batches_docs(texts,tok,ctx):
    # No cross-document attention: separate sequences with BOS, EOS only at actual end.
    for text in texts:
        ids=tok.encode(text)
        for i in range(0,len(ids),ctx-1):
            piece=ids[i:i+ctx-1]
            yield [BOS]+piece+([EOS] if i+len(piece)==len(ids) else [])

def instruction(r,tok,ctx):
    p=tok.encode(r["prompt"]); a=tok.encode(r["answer"])
    if len(p)+len(a)+2>ctx: return None
    seq=[BOS]+p+[SEP]+a+[EOS]
    return seq,len(p)+1

def collate(examples,device):
    n=max(len(s)-1 for s,_ in examples)
    x=[]; y=[]
    for s,mask in examples:
        labels=s[1:]; labels[:mask]=[-100]*mask
        x.append(s[:-1]+[PAD]*(n-len(labels)))
        y.append(labels+[-100]*(n-len(labels)))
    return torch.tensor(x,device=device),torch.tensor(y,device=device)

def nll(model,examples,device):
    x,y=collate(examples,device)
    return F.cross_entropy(model(x).flatten(0,1),y.flatten(),ignore_index=-100,reduction="mean")

@torch.no_grad()
def score(model,examples,device,batch_size):
    model.eval()
    total=count=0
    for i in range(0,len(examples),batch_size):
        x,y=collate(examples[i:i+batch_size],device)
        loss=F.cross_entropy(model(x).flatten(0,1),y.flatten(),ignore_index=-100,reduction="sum")
        total+=float(loss); count+=int((y!=-100).sum())
    result=total/count
    if not math.isfinite(result): raise ValueError("Nonfinite evaluation")
    return result

def mixed_step(model,opt,rng,a,b,alpha,bs,device):
    model.train(); opt.zero_grad(set_to_none=True)
    # Mixture of per-token mean losses, not example-count weighting.
    la=nll(model,rng.choices(a,k=bs),device)
    lb=nll(model,rng.choices(b,k=bs),device)
    loss=alpha*la+(1-alpha)*lb
    if not torch.isfinite(loss): raise ValueError("Nonfinite loss")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
    opt.step()
    return float(loss.detach())

def save_stage(model,tok,path,stage):
    # Local training checkpoint, not VNN1 deployment file.
    # Restricted torch.load(weights_only=True) on load; only trusted local files.
    if path.exists(): raise FileExistsError(path)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:
        tmp=pathlib.Path(f.name)
    try:
        torch.save({"format":"VNMASTER1","stage":stage,"preset":model.preset,"context":model.context,
                    "tokenizer":tok.to_dict(),"state":{k:v.detach().cpu() for k,v in model.state_dict().items()}},tmp)
        tmp.replace(path)
    finally: tmp.unlink(missing_ok=True)

def load_stage(path,device="cpu"):
    d=torch.load(path,map_location="cpu",weights_only=True)
    if d["format"]!="VNMASTER1": raise ValueError("Invalid training checkpoint")
    tok=Tokenizer(**d["tokenizer"]); model=Nano(tok,d["preset"],d["context"])
    if any(not torch.isfinite(v).all() for v in d["state"].values()): raise ValueError("Nonfinite checkpoint")
    model.load_state_dict(d["state"],strict=True)
    return model.to(device),tok

def run(config):
    required=("vi","replay","sft","long","eval_vi","eval_replay","eval_tasks","out_dir")
    if any(k not in config for k in required): raise ValueError("Missing pipeline inputs")
    preset=config.get("preset","nano10"); short=int(config.get("short_context",128)); long=int(config.get("context",512))
    if preset not in PRESETS or not 16<=short<=long<=1024: raise ValueError("Invalid context")
    bs=int(config.get("batch_size",4)); seed=int(config.get("seed",42)); device=config.get("device","cpu")
    if not 1<=bs<=64: raise ValueError("Invalid batch size")
    steps=config.get("steps",{"pretrain":100,"sft_short":100,"sft_long":100,"rlvr":0})
    if any(type(steps.get(k,0)) is not int or not 0<=steps.get(k,0)<=1000000 for k in ("pretrain","sft_short","sft_long","rlvr","opd")): raise ValueError("Invalid steps")
    if any(steps.get(k,0)<1 for k in ("pretrain","sft_short","sft_long")): raise ValueError("All supervised stages require steps")
    alpha=float(config.get("vi_weight",.6)); replay=float(config.get("sft_replay_weight",.85))
    if not 0<alpha<1 or not 0<replay<1: raise ValueError("Invalid replay weights")
    rng=random.Random(seed); torch.manual_seed(seed)
    vi=list(corpus(config["vi"])); rp=list(corpus(config["replay"]))
    ev=list(corpus(config["eval_vi"])); er=list(corpus(config["eval_replay"]))
    sft=read_data(config["sft"]); extended=read_data(config["long"]); et=read_data(config["eval_tasks"])
    rl=read_data(config["rlvr"]) if steps.get("rlvr",0) or steps.get("opd",0) else []
    if not all((vi,rp,ev,er,sft,extended,et)): raise ValueError("Empty required dataset")
    if {prompt_key(t) for t in vi+rp}&{prompt_key(t) for t in ev+er}: raise ValueError("Corpus evaluation leakage")
    if {prompt_key(r["prompt"]) for r in sft+extended+rl}&{prompt_key(r["prompt"]) for r in et}: raise ValueError("Task evaluation leakage")
    if {prompt_key(t) for t in vi+rp}&{prompt_key(r["prompt"]) for r in et}: raise ValueError("Task prompt in corpus")
    if config.get("base_checkpoint"):
        model,tok=load_stage(config["base_checkpoint"],device)
        if (model.preset,model.context)!=(preset,long): raise ValueError("Base architecture mismatch")
        origin="continual_pretraining"
    else:
        tok=Tokenizer.build(iter(vi+rp+[r[k] for r in sft+extended for k in ("prompt","answer")]))
        model=Nano(tok,preset,long).to(device); origin="pretraining_from_scratch"
    vi_train=[(s,0) for s in batches_docs(vi,tok,short)]; rp_train=[(s,0) for s in batches_docs(rp,tok,short)]
    vtest=[(s,0) for s in batches_docs(ev,tok,short)]; rtest=[(s,0) for s in batches_docs(er,tok,short)]
    def inst(rows,ctx):
        result=[instruction(r,tok,ctx) for r in rows]
        if not all(result): raise ValueError("Instruction exceeds stage context; curate input rather than silently truncate")
        return result
    st=inst(sft,short); lt=inst(extended,long); tt=inst(et,long)
    if not any(len(s)-1>short for s,_ in lt): raise ValueError("Long SFT needs at least one example beyond short context")
    out=pathlib.Path(config["out_dir"]); out.mkdir(parents=True,exist_ok=False)
    report={"schema":"vinano.pipeline.v1","paper":"arXiv:2612.05507v1","origin":origin,"seed":seed,"preset":preset,"context":long,
            "short_context":short,"vi_loss_weight":alpha,"sft_replay_loss_weight":replay,"inputs":{k:sha(config[k]) for k in required if k!="out_dir"},
            "stages":[],"quality_certified":False}
    if config.get("base_checkpoint"): report["inputs"]["base_checkpoint"]=sha(config["base_checkpoint"])
    if rl: report["inputs"]["rlvr"]=sha(config["rlvr"])
    def metrics(m,dev):
        return {"vi_nll":score(m,vtest,dev,bs),"replay_nll":score(m,rtest,dev,bs),"task_nll":score(m,tt,dev,bs)}
    baseline=metrics(model,device); report["baseline"]=baseline
    prev=baseline
    def finish(name,count,extra=None):
        nonlocal prev
        m=metrics(model,device)
        m["replay_delta_previous"]=m["replay_nll"]-prev["replay_nll"]
        m["replay_delta_baseline"]=m["replay_nll"]-baseline["replay_nll"]
        p=out/(name+".pt"); save_stage(model,tok,p,name)
        report["stages"].append({"stage":name,"steps":count,"metrics":m,"checkpoint_sha256":sha(p),**(extra or {})})
        prev=m
        (out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    for name,a,b,w in (("pretrain",vi_train,rp_train,alpha),("sft_short",st,st,1.0),("sft_long",st,lt,replay)):
        opt=torch.optim.AdamW(model.parameters(),lr=float(config.get("lr",3e-4)),betas=(.9,.95),weight_decay=.05)
        for i in range(steps[name]):
            # Small warmup-stable-decay schedule; scaled to Nano steps.
            n=steps[name]; warm=max(1,n//20); decay=max(1,n//10)
            factor=min(1,(i+1)/warm,max(.1,(n-i)/decay))
            for g in opt.param_groups: g["lr"]=float(config.get("lr",3e-4))*factor
            mixed_step(model,opt,rng,a,b,w,bs,device)
        finish(name,steps[name])
    for name in ("rlvr","opd"):
        n=steps.get(name,0)
        if not n: continue
        if not rl: raise ValueError("RL tasks required")
        teacher=None
        if name=="opd":
            if config.get("teacher_authorized") is not True or not config.get("teacher_checkpoint"): raise ValueError("OPD requires authorized same-tokenizer teacher checkpoint; text-only API is not OPD")
            teacher,teacher_tok=load_stage(config["teacher_checkpoint"],device)
            if teacher_tok.to_dict()!=tok.to_dict() or teacher.context<long: raise ValueError("Teacher tokenizer/context mismatch")
            teacher.eval().requires_grad_(False)
            report["inputs"]["teacher_checkpoint"]=sha(config["teacher_checkpoint"])
        opt=torch.optim.AdamW(model.parameters(),lr=float(config.get("rl_lr",1e-5)))
        stats=[]
        for _ in range(n):
            stats.append(policy_step(model,tok,rng.choice(rl),opt,device,group=int(config.get("group",4)),max_new=int(config.get("rollout_tokens",32)),teacher=teacher))
        finish(name,n,{"mean_reward":sum(s["reward"] for s in stats)/n,"nonzero_advantage_steps":sum(s["active"] for s in stats)})
    candidate=out/"candidate.vnn"; export(model,tok,candidate)
    ref,_=load(candidate); native,_=load(candidate,backend="native")
    ref_m=metrics(ref,"cpu"); native_m=metrics(native,"cpu")
    current=metrics(model,device)
    report["export"]={"sha256":sha(candidate),"reference":ref_m,"native":native_m,
        "max_native_nll_delta":max(abs(native_m[k]-ref_m[k]) for k in ref_m),
        "max_export_nll_delta":max(abs(current[k]-ref_m[k]) for k in ref_m)}
    # User-defined absolute NLL budgets plus relative replay regression, no universal quality claim.
    gates=config.get("gates",{})
    fail=[]
    for k in ("vi_nll","replay_nll","task_nll"):
        if k in gates and ref_m[k]>float(gates[k]): fail.append(k)
    if "max_replay_delta" in gates and ref_m["replay_nll"]-baseline["replay_nll"]>float(gates["max_replay_delta"]): fail.append("replay_delta")
    if report["export"]["max_native_nll_delta"]>1e-3 or report["export"]["max_export_nll_delta"]>1e-3: fail.append("backend_parity")
    required_gates={"vi_nll","replay_nll","task_nll","max_replay_delta"}
    report["release_status"]="rejected" if fail else ("nll_gates_passed" if required_gates<=set(gates) else "experimental_candidate")
    report["failed_gates"]=fail
    if report["release_status"]=="nll_gates_passed": candidate.rename(out/"model.vnn")
    (out/"report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report
