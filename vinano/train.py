"""Response-only SFT on teacher sequences. Holdout split by unique prompt."""
import hashlib
import json
import random
import unicodedata
import math
import pathlib
import torch
from torch.nn import functional as F
from .tokenizer import Tokenizer,PAD,BOS,EOS,SEP
from .model import Nano
from .bundle import export,load

def read_data(path):
    records=[]
    seen=set()
    for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        r=json.loads(line)
        if not all(isinstance(r.get(k),str) and r[k].strip() for k in ("prompt","answer")):
            raise ValueError("Expected nonempty prompt and answer")
        if any(len(r[k])>16000 for k in ("prompt","answer")):
            raise ValueError("Record too long")
        key=(r["prompt"],r["answer"])
        if key not in seen:
            records.append(r); seen.add(key)
    return records

def prompt_key(p):
    return " ".join(unicodedata.normalize("NFC",p).casefold().split())

def split(records):
    prompts=sorted({prompt_key(r["prompt"]) for r in records},key=lambda p:hashlib.sha256(p.encode()).digest())
    if len(prompts)<2:
        raise ValueError("At least two distinct prompts required")
    hold=set(prompts[:max(1,len(prompts)//10)])
    return [r for r in records if prompt_key(r["prompt"]) not in hold],[r for r in records if prompt_key(r["prompt"]) in hold]

def batch(rows,tok,context,device):
    xs,ys=[],[]
    for r in rows:
        p=tok.bounded(r["prompt"],context//2,suffix=True)
        cap=context-len(p)-1
        full=tok.encode(r["answer"])
        a=tok.bounded(r["answer"],cap)
        seq=[BOS]+p+[SEP]+(a+[EOS] if len(full)<cap else a)
        if not a: raise ValueError("Answer has no complete token")
        x,y=seq[:-1],seq[1:]
        y[:len(p)+1]=[-100]*(len(p)+1)
        x += [PAD]*(context-len(x))
        y += [-100]*(context-len(y))
        xs.append(x); ys.append(y)
    return torch.tensor(xs,device=device),torch.tensor(ys,device=device)

def loss(model,rows,tok,device):
    x,y=batch(rows,tok,model.context,device)
    logits=model(x)
    return F.cross_entropy(logits.flatten(0,1),y.flatten(),reduction="sum"),int((y!=-100).sum())

def evaluate(model,rows,tok,device,batch_size):
    model.eval()
    total=n=0
    with torch.no_grad():
        for i in range(0,len(rows),batch_size):
            val,count=loss(model,rows[i:i+batch_size],tok,device)
            total+=float(val); n+=count
    return total/n

def fit(data,out,preset="nano10",steps=1000,context=256,batch_size=4,device="cpu",seed=42):
    if not 1<=steps<=10000000 or not 1<=batch_size<=128: raise ValueError("Invalid training settings")
    if pathlib.Path(data).resolve()==pathlib.Path(out).resolve() or pathlib.Path(data).resolve()==pathlib.Path(str(out)+".report.json").resolve():
        raise ValueError("Output would overwrite dataset")
    torch.manual_seed(seed)
    rng=random.Random(seed)
    train,val=split(read_data(data))
    tok=Tokenizer.build(r[k] for r in train for k in ("prompt","answer"))
    model=Nano(tok,preset,context).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=3e-4)
    model.train()
    for i in range(steps):
        rows=rng.choices(train,k=batch_size)
        opt.zero_grad(set_to_none=True)
        l,n=loss(model,rows,tok,device)
        (l/n).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        opt.step()
        if i==0 or (i+1)%100==0: print(f"step {i+1}: loss={float(l.detach())/n:.4f}")
    before=evaluate(model,val,tok,device,batch_size)
    if not math.isfinite(before): raise ValueError("Nonfinite validation loss")
    export(model,tok,out)
    restored,rtok=load(out)
    after=evaluate(restored,val,rtok,"cpu",batch_size)
    if not math.isfinite(after): raise ValueError("Nonfinite exported loss")
    report={"schema":"vinano.training.v1","dataset_sha256":hashlib.sha256(pathlib.Path(data).read_bytes()).hexdigest(),
        "seed":seed,"preset":preset,"context":context,"batch_size":batch_size,"device":str(device),"torch_version":str(torch.__version__),
        "truncated_examples":sum(len(tok.encode(r["prompt"]))>context//2 or len(tok.encode(r["answer"]))>=context-len(tok.bounded(r["prompt"],context//2,suffix=True))-1 for r in train+val),
        "bundle_sha256":hashlib.sha256(pathlib.Path(out).read_bytes()).hexdigest(),"params":sum(p.numel() for p in model.parameters()),"vocab":len(tok),"steps":steps,
        "train_examples":len(train),"holdout_examples":len(val),"holdout_nll":before,"export_nll":after,
        "bundle_bytes":pathlib.Path(out).stat().st_size,"quality_certified":False}
    pathlib.Path(str(out)+".report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report
