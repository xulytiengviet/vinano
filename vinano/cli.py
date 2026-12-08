import argparse
import json
import pathlib
import torch
from .teacher import collect
from .train import fit
from .bundle import load
from .tokenizer import BOS,SEP,EOS,PAD
from .resources import estimate, benchmark

@torch.inference_mode()
def generate(model,tok,prompt,max_new=64):
    if not 1<=max_new<=2048: raise ValueError("Invalid generation budget")
    ids=[BOS]+tok.bounded(prompt,model.context//2,suffix=True)+[SEP]
    result=[]
    for _ in range(min(max_new,model.context-len(ids)+1)):
        logits=model(torch.tensor([ids[-model.context:]]))[0,-1].clone()
        logits[[BOS,SEP,PAD]]=float("-inf")
        n=int(logits.argmax())
        if n==EOS: break
        ids.append(n); result.append(n)
    return tok.decode(result)

def main():
    p=argparse.ArgumentParser(prog="vinano")
    s=p.add_subparsers(dest="cmd",required=True)
    init=s.add_parser("init"); init.add_argument("--config",default="teacher.json")
    for cmd in ("collect","distill"):
        a=s.add_parser(cmd); a.add_argument("--config",required=True); a.add_argument("--prompts",required=True); a.add_argument("--data",required=True)
        if cmd=="distill":
            a.add_argument("--out",required=True)
            training_args(a)
    a=s.add_parser("train"); a.add_argument("--data",required=True); a.add_argument("--out",required=True); training_args(a)
    a=s.add_parser("chat"); a.add_argument("--model",required=True); a.add_argument("--prompt",required=True); a.add_argument("--max-new",type=int,default=64); a.add_argument("--backend",choices=["reference","native"],default="native")
    a=s.add_parser("estimate"); a.add_argument("--preset",choices=["nano10","nano30","nano50","smoke"],default="nano10"); a.add_argument("--vocab",type=int,default=4096); a.add_argument("--context",type=int,default=256); a.add_argument("--flash-kib",type=int); a.add_argument("--ram-kib",type=int); a.add_argument("--backend",choices=["reference","native"],default="reference")
    a=s.add_parser("benchmark"); a.add_argument("--model",required=True); a.add_argument("--prompt",required=True); a.add_argument("--repeats",type=int,default=5); a.add_argument("--max-new",type=int,default=16); a.add_argument("--threads",type=int,default=1); a.add_argument("--backend",choices=["reference","native"],default="native")
    a=s.add_parser("pipeline"); a.add_argument("--config",required=True)
    a=s.add_parser("vcor-train"); a.add_argument("--root",required=True); a.add_argument("--out",required=True); a.add_argument("--fetch",action="store_true"); a.add_argument("--preset",choices=["nano10","nano30","nano50","smoke"],default="nano10"); a.add_argument("--context",type=int,default=128); a.add_argument("--batch-size",type=int,default=4); a.add_argument("--epochs",type=int,default=1); a.add_argument("--max-steps",type=int,default=0); a.add_argument("--max-shards",type=int,default=0); a.add_argument("--vocab-rows",type=int,default=20000); a.add_argument("--device",default="cpu"); a.add_argument("--threads",type=int,default=2)
    a=s.add_parser("mtp-heal"); a.add_argument("--model",required=True); a.add_argument("--prompts",required=True); a.add_argument("--out",required=True); a.add_argument("--steps",type=int,default=20); a.add_argument("--horizon",type=int,default=3); a.add_argument("--max-new",type=int,default=16)
    a=s.add_parser("mtp-bench"); a.add_argument("--model",required=True); a.add_argument("--draft",required=True); a.add_argument("--prompts",required=True); a.add_argument("--backend",choices=["reference","native"],default="native"); a.add_argument("--max-new",type=int,default=16)
    a=s.add_parser("science"); a.add_argument("--root",required=True); a.add_argument("--model",required=True); a.add_argument("--fetch",action="store_true"); a.add_argument("--split",choices=["test","validation"],default="test"); a.add_argument("--max-records",type=int,default=0); a.add_argument("--max-shards",type=int,default=0); a.add_argument("--threads",type=int,default=2); a.add_argument("--backend",choices=["reference","native"],default="reference")
    a=s.add_parser("science-ud"); a.add_argument("--model",required=True); a.add_argument("--cache",required=True); a.add_argument("--fetch",action="store_true"); a.add_argument("--max-records",type=int,default=0); a.add_argument("--threads",type=int,default=2); a.add_argument("--backend",choices=["reference","native"],default="reference")
    a=s.add_parser("full-epoch"); a.add_argument("--root",required=True); a.add_argument("--out",required=True); a.add_argument("--fetch",action="store_true"); a.add_argument("--preset",choices=["nano10","nano30","nano50"],default="nano10"); a.add_argument("--context",type=int,default=128); a.add_argument("--batch-size",type=int,default=32); a.add_argument("--device",default="cpu"); a.add_argument("--threads",type=int,default=4); a.add_argument("--max-minutes",type=int,default=0); a.add_argument("--max-shards-this-run",type=int,default=0)
    a=s.add_parser("tinykk-contract"); a.add_argument("--model"); a.add_argument("--text")
    args=p.parse_args()
    if args.cmd=="tinykk-contract":
        from .tinykk_bridge import verify,encode,vocab
        tok=load(args.model)[1] if args.model else None
        if args.text is not None:
            verify(); result=encode(args.text,tok)
        else: result=vocab(tok) if tok is not None else verify()
        print(json.dumps(result,ensure_ascii=True,indent=2))
    elif args.cmd=="full-epoch":
        from .fulltrain import full_epoch
        print(json.dumps(full_epoch(args.root,args.out,fetch=args.fetch,preset=args.preset,context=args.context,batch_size=args.batch_size,device=args.device,threads=args.threads,max_minutes=args.max_minutes,max_shards_this_run=args.max_shards_this_run),indent=2))
    elif args.cmd=="science-ud":
        from .science import external_ud
        print(json.dumps(external_ud(args.model,args.cache,args.fetch,args.max_records,args.threads,args.backend),indent=2))
    elif args.cmd=="vcor-train":
        from .vcorpus import train
        print(json.dumps(train(args.root,args.out,preset=args.preset,context=args.context,batch_size=args.batch_size,epochs=args.epochs,max_steps=args.max_steps,max_shards=args.max_shards,vocab_rows=args.vocab_rows,device=args.device,threads=args.threads,fetch=args.fetch),indent=2))
    elif args.cmd in ("mtp-heal","mtp-bench"):
        from .mtp import heal,compare
        prompts=[json.loads(l)["prompt"] for l in pathlib.Path(args.prompts).read_text(encoding="utf-8").splitlines() if l.strip()]
        torch.set_num_threads(2)
        result=heal(args.model,prompts,args.out,args.steps,args.horizon,args.max_new) if args.cmd=="mtp-heal" else compare(args.model,args.draft,prompts,args.max_new,args.backend)
        print(json.dumps(result,indent=2))
    elif args.cmd=="science":
        from .science import evaluate
        print(json.dumps(evaluate(args.root,args.model,split=args.split,max_records=args.max_records,max_shards=args.max_shards,fetch=args.fetch,threads=args.threads,backend=args.backend),indent=2))
    elif args.cmd=="pipeline":
        from .pipeline import run
        report=run(json.loads(pathlib.Path(args.config).read_text(encoding="utf-8")))
        print(json.dumps(report,indent=2))
        if report["release_status"]=="rejected": raise SystemExit(2)
    elif args.cmd=="estimate":
        print(json.dumps(estimate(args.preset,args.vocab,args.context,args.flash_kib,args.ram_kib,args.backend),indent=2))
    elif args.cmd=="benchmark":
        print(json.dumps(benchmark(args.model,args.prompt,args.repeats,args.max_new,args.threads,generate,args.backend),indent=2))
    elif args.cmd=="init":
        with pathlib.Path(args.config).open("x",encoding="utf-8") as f:
            json.dump({"base_url":"https://YOUR-AUTHORIZED-TEACHER/v1","model":"YOUR-MODEL","api_key_env":"VINANO_API_KEY","distillation_authorized":False,"max_calls":100,"max_tokens":256},f,indent=2)
    elif args.cmd=="chat":
        if not 1<=args.max_new<=2048: p.error("max-new must be 1..2048")
        model,tok=load(args.model,backend=args.backend); print(generate(model,tok,args.prompt,args.max_new))
    else:
        if args.cmd in ("collect","distill"):
            config=json.loads(pathlib.Path(args.config).read_text(encoding="utf-8"))
            print("Teacher requests:",collect(config,args.prompts,args.data))
        if args.cmd in ("train","distill"):
            print(json.dumps(fit(args.data,args.out,args.preset,args.steps,args.context,args.batch_size,args.device,args.seed),indent=2))

def training_args(a):
    a.add_argument("--preset",choices=["nano10","nano30","nano50","smoke"],default="nano10")
    a.add_argument("--steps",type=int,default=1000)
    a.add_argument("--context",type=int,default=256)
    a.add_argument("--batch-size",type=int,default=4)
    a.add_argument("--device",default="cpu")
    a.add_argument("--seed",type=int,default=42)

if __name__=="__main__":
    main()
