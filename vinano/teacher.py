"""Explicitly authorized sequence-level API collection; no credentials on disk."""
import hashlib
import json
import os
import pathlib
import urllib.request
import urllib.parse
import urllib.error

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        return None

def collect(config,prompts,output):
    """Single writer; max_calls is a per-invocation budget."""
    if config.get("distillation_authorized") is not True: raise ValueError("Teacher authorization required")
    output=pathlib.Path(output)
    if pathlib.Path(prompts).resolve()==output.resolve(): raise ValueError("Output would overwrite prompts")
    output.parent.mkdir(parents=True,exist_ok=True)
    lock=output.with_name(output.name+".lock")
    with lock.open("x"):
        pass
    try:
        return _collect(config,prompts,output)
    finally:
        lock.unlink(missing_ok=True)

def _collect(config,prompts,output):
    if config.get("distillation_authorized") is not True:
        raise ValueError("Confirm teacher license/terms permit distillation in config")
    key=os.environ.get(config.get("api_key_env","VINANO_API_KEY"))
    if not key:
        raise ValueError("Set the configured API key environment variable")
    base=config["base_url"].rstrip("/")
    url=urllib.parse.urlsplit(base)
    if url.username or url.password or url.query or url.fragment or not (
        url.scheme=="https" and url.hostname or url.scheme=="http" and url.hostname in ("localhost","127.0.0.1","::1")):
        raise ValueError("Teacher endpoint must use HTTPS or local loopback HTTP")
    limit=int(config.get("max_calls",100))
    tokens=int(config.get("max_tokens",256))
    if not 1<=limit<=100000 or not 1<=tokens<=4096:
        raise ValueError("Invalid API budget")
    output=pathlib.Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    seen=set()
    if output.exists():
        for line in output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r=json.loads(line)
                if r.get("source")!=base or r.get("requested_model",r.get("teacher"))!=config["model"]:
                    raise ValueError("Existing dataset belongs to another Teacher; use a new output file")
                seen.add(r["prompt"])
    opener=urllib.request.build_opener(NoRedirect())
    calls=0
    with output.open("a",encoding="utf-8") as f:
        for line in pathlib.Path(prompts).read_text(encoding="utf-8").splitlines():
            if not line.strip(): continue
            p=json.loads(line)["prompt"]
            if not isinstance(p,str) or not p.strip() or len(p)>16000:
                raise ValueError("Invalid prompt")
            if p in seen: continue
            if calls>=limit: break
            payload={"model":config["model"],"messages":[{"role":"user","content":p}],"max_tokens":tokens,"temperature":0.3,"stream":False}
            req=urllib.request.Request(base+"/chat/completions",data=json.dumps(payload).encode(),
                headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"},method="POST")
            calls+=1
            try:
                with opener.open(req,timeout=90) as res:
                    raw=res.read(4_000_001)
                if len(raw)>4_000_000: raise ValueError("Teacher response too large")
                r=json.loads(raw)
            except urllib.error.HTTPError as e:
                raise RuntimeError(f"Teacher HTTP {e.code}; resume after correction") from None
            choice=r["choices"][0]
            a=choice["message"].get("content")
            if choice.get("finish_reason")!="stop" or not isinstance(a,str) or not a.strip():
                raise ValueError("Teacher returned incomplete/empty answer")
            f.write(json.dumps({"prompt":p,"answer":a,"teacher":r.get("model",config["model"]),
                "source":base,"requested_model":config["model"],"id":hashlib.sha256(p.encode()).hexdigest()},ensure_ascii=False)+"\n")
            f.flush()
            os.fsync(f.fileno())
            seen.add(p)
    return calls
