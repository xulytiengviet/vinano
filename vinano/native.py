"""CPU packed-linear backend; no FP32 master linear matrices are retained."""
import numpy as np
import torch
from torch import nn

def require_native():
    try:
        from . import _trit_native
    except ImportError as exc:
        raise RuntimeError("Native extension not installed; build SDK with pip install .") from exc
    if _trit_native.ABI_VERSION!=1: raise RuntimeError("Native ABI mismatch")
    return _trit_native

def validate_packed(p,n):
    if p.dtype!=np.uint8 or p.shape!=((n+4)//5,) or np.any(p>242):
        raise ValueError("Invalid packed trits")
    if n%5:
        v=int(p[-1])//(3**(n%5))
        for _ in range(n%5,5):
            if v%3!=1: raise ValueError("Invalid trit padding")
            v//=3

class PackedLinear(nn.Module):
    def __init__(self,packed,scale,m,k):
        super().__init__()
        require_native()
        validate_packed(packed,m*k)
        if scale.shape!=(m,1) or scale.dtype!=np.float32 or not np.isfinite(scale).all() or np.any(scale<=0):
            raise ValueError("Invalid scale")
        self.in_features,self.out_features=k,m
        self.register_buffer("packed",torch.from_numpy(packed.copy()),persistent=False)
        self.register_buffer("scale",torch.from_numpy(scale.copy()),persistent=False)

    def forward(self,x):
        if x.device.type!="cpu" or x.dtype!=torch.float32 or x.shape[-1]!=self.in_features:
            raise ValueError("Native backend requires CPU float32 activation")
        if torch.is_grad_enabled() and x.requires_grad:
            raise RuntimeError("PackedLinear is inference only")
        a=x.detach().contiguous().reshape(-1,self.in_features)
        y=torch.empty((a.shape[0],self.out_features),dtype=torch.float32)
        require_native().matmul(a.numpy(),self.packed.numpy(),self.scale.numpy(),y.numpy(),
                                a.shape[0],self.out_features,self.in_features)
        return y.reshape(*x.shape[:-1],self.out_features)
