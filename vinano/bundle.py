"""VNN1: no pickle; packed linear weights, FP32 scales and other tensors."""
import json
import pathlib
import numpy as np
import torch
from .model import Nano,BitLinear,quantize
from .tokenizer import Tokenizer
from .trit import pack,unpack

def export(model,tok,path):
    path=pathlib.Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    quant={n+".weight" for n,m in model.named_modules() if isinstance(m,BitLinear)}
    meta={"format":"VNN1","preset":model.preset,"context":model.context,"tokenizer":tok.to_dict(),"quant":sorted(quant)}
    arrays={"meta":np.frombuffer(json.dumps(meta,ensure_ascii=False).encode(),dtype=np.uint8)}
    for name,w in model.state_dict().items():
        w=w.detach().cpu().float()
        if name in quant:
            q,s=quantize(w)
            arrays[name+".trit"]=pack(q.numpy())
            arrays[name+".scale"]=s.numpy()
        else:
            arrays[name]=w.numpy()
    tmp=path.with_name(path.name+".tmp")
    with tmp.open("wb") as f:
        np.savez(f,**arrays)
    tmp.replace(path)

def load(path):
    with np.load(path,allow_pickle=False) as z:
        meta=json.loads(z["meta"].tobytes().decode("utf-8"))
        if meta["format"]!="VNN1":
            raise ValueError("Unsupported bundle")
        tok=Tokenizer(**meta["tokenizer"])
        model=Nano(tok,meta["preset"],meta["context"])
        quant={n+".weight" for n,m in model.named_modules() if isinstance(m,BitLinear)}
        if set(meta["quant"])!=quant:
            raise ValueError("Quantization metadata mismatch")
        state={}
        for name,w in model.state_dict().items():
            if name in quant:
                scale=z[name+".scale"]
                if scale.shape!=(w.shape[0],1) or scale.dtype!=np.float32 or not np.isfinite(scale).all() or np.any(scale<=0):
                    raise ValueError("Invalid scale")
                arr=unpack(z[name+".trit"],w.numel()).reshape(tuple(w.shape)).astype(np.float32)*scale
            else:
                arr=z[name]
            if arr.shape!=tuple(w.shape) or arr.dtype!=np.float32 or not np.isfinite(arr).all():
                raise ValueError("Invalid weight")
            state[name]=torch.from_numpy(arr.copy())
        model.load_state_dict(state,strict=True)
    for m in model.modules():
        if isinstance(m,BitLinear):
            m.quant=False # already dequantized; do not quantize twice
    return model.eval(),tok
