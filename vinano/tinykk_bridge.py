"""Portable CQN feature interchange. Never cast TinyKk token IDs to VNN1 IDs."""
import hashlib
import json
import re
from pathlib import Path
from .linguistic_core.core_contract import verify_core,core_manifest
from .linguistic_core.linguistic import analyze
from .tokenizer import Tokenizer,PIECES,OFFSET,BOS

UPSTREAM="64ebf8232de76f4a71bdf519ad256ccec90ea700"

def verify():
    c=verify_core()
    converter=Path(__file__).with_name("cvnss.cjs").read_bytes()
    if hashlib.sha256(converter).hexdigest()!=c["feature_abi"]["converter_sha256"]:
        raise ValueError("ViNano converter differs from TinyKk frozen oracle")
    return c

def surface(s):
    a=analyze(s)
    return {"text":s,"ids":list(a.ids),"status":a.status,"cvn":a.cvn,"cvss":a.cvss,"provenance":a.provenance}

def encode(text,tok=None):
    if not isinstance(text,str) or len(text)>100000: raise ValueError("Invalid text budget")
    text.encode("utf-8","strict")
    spans=[]
    for m in PIECES.finditer(text):
        raw=m.group()
        # Core limits a surface to 8192 chars; long literal spans remain literal.
        a=surface(raw) if len(raw)<=8192 else {"text":raw,"ids":[0]*4,"status":"literal","cvn":"","cvss":"","provenance":""}
        a.update({"start":m.start(),"end":m.end()})
        if tok is not None: a["vinano_ids"]=tok.encode(raw)
        spans.append(a)
    if "".join(s["text"] for s in spans)!=text: raise ValueError("Span coverage mismatch")
    result={"schema":"vinano.tinykk.cqn/1","tinykk_commit":UPSTREAM,"core":core_manifest(),"raw":text,"spans":spans}
    if tok is not None:
        ids=[i for s in spans for i in s["vinano_ids"]]
        if ids!=tok.encode(text) or tok.decode(ids,errors="strict")!=text: raise ValueError("Token roundtrip mismatch")
        result["vinano_token_ids"]=ids
    return result

def vocab(tok):
    contract=verify()
    # Byte/special tokens remain distinct from formal Vietnamese surfaces.
    rows=[{"token_id":i,"ids":[1]*4 if i==BOS else [0]*4,"status":"special" if i<4 else "byte"} for i in range(OFFSET)]
    for i,w in enumerate(tok.words,OFFSET):
        rows.append({"token_id":i,**surface(w)})
    raw=json.dumps(tok.to_dict(),ensure_ascii=False,separators=(",",":"),sort_keys=True).encode()
    return {"schema":"vinano.tinykk.vocab/1","tinykk_commit":UPSTREAM,"core":contract,"tokenizer_sha256":hashlib.sha256(raw).hexdigest(),"rows":rows,
            "legacy_hash_embedding_retained":True,"checkpoint_weight_compatible":False}

def validate_interchange(obj,tok=None):
    if not isinstance(obj,dict) or obj.get("schema")!="vinano.tinykk.cqn/1" or obj.get("core")!=core_manifest() or obj.get("tinykk_commit")!=UPSTREAM:
        raise ValueError("Linguistic ABI mismatch")
    if obj!=encode(obj.get("raw"),tok): raise ValueError("Noncanonical interchange")
    return True
