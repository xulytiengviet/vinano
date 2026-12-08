"""VNN1 revision 1: bounded, non-pickle, checksummed, atomic model bundles."""
import hashlib
import hmac
import json
import pathlib
import tempfile
import zipfile
import numpy as np
import torch
from .model import Nano,BitLinear,quantize
from .tokenizer import Tokenizer
from .trit import pack,unpack

MAX_ARCHIVE=256*1024*1024
MAX_META=8*1024*1024

def digest(array):
    a=np.ascontiguousarray(array)
    return hashlib.sha256(a.tobytes()).hexdigest()

def export(model,tok,path):
    path=pathlib.Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if getattr(model,"backend","reference")=="native": raise ValueError("Native inference model cannot be exported")
    if any(not m.quant for m in model.modules() if isinstance(m,BitLinear)):
        raise ValueError("Export requires master training weights; loaded bundles cannot be requantized")
    if len(tok)!=model.tok.num_embeddings or tok.groups!=model.groups.tolist():
        raise ValueError("Tokenizer/model mismatch")
    quant={n+".weight" for n,m in model.named_modules() if isinstance(m,BitLinear)}
    meta={"format":"VNN1","revision":1,"preset":model.preset,"context":model.context,"tokenizer":tok.to_dict(),"quant":sorted(quant)}
    arrays={}
    for name,w in model.state_dict().items():
        w=w.detach().cpu().float()
        if not torch.isfinite(w).all(): raise ValueError("Nonfinite weight")
        if name in quant:
            q,s=quantize(w)
            arrays[name+".trit"]=pack(q.numpy())
            arrays[name+".scale"]=s.numpy().astype("<f4")
        else:
            arrays[name]=w.numpy().astype("<f4")
    meta["sha256"]={k:digest(v) for k,v in arrays.items()}
    arrays["meta"]=np.frombuffer(json.dumps(meta,ensure_ascii=False,sort_keys=True).encode(),dtype=np.uint8)
    tmp=None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent,prefix=".vnn-",delete=False) as file:
            tmp=pathlib.Path(file.name)
            np.savez(file,**arrays)
        tmp.replace(path)
    finally:
        if tmp is not None: tmp.unlink(missing_ok=True)

def preflight(path):
    if pathlib.Path(path).stat().st_size>MAX_ARCHIVE: raise ValueError("Archive too large")
    with zipfile.ZipFile(path) as z:
        infos=z.infolist()
        names=[i.filename for i in infos]
        if len(names)>256 or len(set(names))!=len(names) or "meta.npy" not in names:
            raise ValueError("Invalid archive entries")
        if any("/" in n or "\\" in n or not n.endswith(".npy") for n in names):
            raise ValueError("Invalid member path")
        if sum(i.file_size for i in infos)>MAX_ARCHIVE or z.getinfo("meta.npy").file_size>MAX_META:
            raise ValueError("Archive expansion exceeds limit")
        if any(i.compress_type!=zipfile.ZIP_STORED or i.flag_bits&1 for i in infos):
            raise ValueError("VNN1 requires uncompressed, unencrypted entries")
        # Validate NPY headers before np.load allocates arrays.
        for i in infos:
            with z.open(i) as file:
                version=np.lib.format.read_magic(file)
                if version==(1,0): shape,order,dt=np.lib.format.read_array_header_1_0(file,max_header_size=10000)
                elif version==(2,0): shape,order,dt=np.lib.format.read_array_header_2_0(file,max_header_size=10000)
                else: raise ValueError("Unsupported NPY header")
                import math
                if dt not in (np.dtype("uint8"),np.dtype("<f4")) or order or len(shape)>2 or any(d<0 for d in shape):
                    raise ValueError("Invalid tensor header")
                if math.prod(shape)*dt.itemsize!=i.file_size-file.tell():
                    raise ValueError("Tensor header size mismatch")

def load(path,allow_legacy=False,backend="reference"):
    if backend not in ("reference","native"): raise ValueError("Unknown backend")
    if backend=="native":
        from .native import PackedLinear, require_native
        require_native()
    preflight(path)
    with np.load(path,allow_pickle=False,max_header_size=10000) as z:
        meta=json.loads(z["meta"].tobytes().decode("utf-8"))
        if meta["format"]!="VNN1" or (meta.get("revision")!=1 and not (allow_legacy and "revision" not in meta)):
            raise ValueError("Unsupported VNN1 revision; legacy requires explicit opt-in")
        tok=Tokenizer(**meta["tokenizer"])
        if backend=="native":
            with torch.device("meta"):
                model=Nano(tok,meta["preset"],meta["context"])
        else:
            model=Nano(tok,meta["preset"],meta["context"])
        quant={n+".weight" for n,m in model.named_modules() if isinstance(m,BitLinear)}
        if set(meta["quant"])!=quant: raise ValueError("Quantization metadata mismatch")
        expected={k for name in model.state_dict() for k in ([name+".trit",name+".scale"] if name in quant else [name])}
        if set(z.files)!=expected|{"meta"}: raise ValueError("Unexpected or missing tensors")
        hashes=meta.get("sha256")
        if meta.get("revision")==1 and (not isinstance(hashes,dict) or set(hashes)!=expected):
            raise ValueError("Missing checksums")
        def get(k):
            a=z[k]
            if hashes is not None and not hmac.compare_digest(digest(a),hashes[k]):
                raise ValueError("Tensor checksum mismatch: "+k)
            return a
        state={}
        specs=list(model.state_dict().items())
        for name,w in specs:
            if name in quant:
                scale=get(name+".scale")
                if scale.shape!=(w.shape[0],1) or scale.dtype!=np.float32 or not np.isfinite(scale).all() or np.any(scale<=0):
                    raise ValueError("Invalid scale")
                packed=get(name+".trit")
                if backend=="native":
                    module_path=name.rsplit(".",1)[0]
                    parent,attr=module_path.rsplit(".",1)
                    setattr(model.get_submodule(parent),attr,PackedLinear(packed,scale,*w.shape))
                    continue
                arr=unpack(packed,w.numel()).reshape(tuple(w.shape)).astype(np.float32)*scale
            else:
                arr=get(name)
            if arr.shape!=tuple(w.shape) or arr.dtype!=np.float32 or not np.isfinite(arr).all():
                raise ValueError("Invalid weight")
            state[name]=torch.from_numpy(arr.copy())
        model.load_state_dict(state,strict=True,assign=(backend=="native"))
        if backend=="native": model.groups=torch.tensor(tok.groups,dtype=torch.long)
    model.backend=backend
    for m in model.modules():
        if isinstance(m,BitLinear): m.quant=False
    return model.eval(),tok
