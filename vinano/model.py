"""Compact causal Transformer, weight tying, absmean ternary QAT."""
import torch
from torch import nn
from torch.nn import functional as F

PRESETS={"nano10":(384,6,6), "nano30":(512,8,8), "nano50":(640,9,8), "smoke":(32,1,4)}

def quantize(w):
    scale=w.detach().abs().mean(dim=1,keepdim=True).clamp_min(1e-8)
    q=(w.detach()/scale).round().clamp(-1,1)
    return q,scale

class BitLinear(nn.Linear):
    quant=True
    def forward(self,x):
        if not self.quant:
            return F.linear(x,self.weight,self.bias)
        q,s=quantize(self.weight)
        w=self.weight+(q*s-self.weight).detach()
        return F.linear(x,w,self.bias)

class Block(nn.Module):
    def __init__(self,d,h):
        super().__init__()
        self.h=h
        self.n1=nn.LayerNorm(d)
        self.n2=nn.LayerNorm(d)
        self.qkv=BitLinear(d,3*d,bias=False)
        self.o=BitLinear(d,d,bias=False)
        self.ff=nn.Sequential(BitLinear(d,4*d,bias=False),nn.GELU(),BitLinear(4*d,d,bias=False))
    def forward(self,x):
        b,t,d=x.shape
        q,k,v=self.qkv(self.n1(x)).reshape(b,t,3,self.h,d//self.h).permute(2,0,3,1,4).unbind(0)
        a=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x=x+self.o(a.transpose(1,2).reshape(b,t,d))
        return x+self.ff(self.n2(x))

    def cached(self,x,cache=None):
        b,t,d=x.shape
        q,k,v=self.qkv(self.n1(x)).reshape(b,t,3,self.h,d//self.h).permute(2,0,3,1,4).unbind(0)
        past=0 if cache is None else cache[0].shape[-2]
        if cache is not None:
            k=torch.cat((cache[0],k),dim=-2); v=torch.cat((cache[1],v),dim=-2)
        if not past:
            a=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        elif t==1:
            a=F.scaled_dot_product_attention(q,k,v)
        else:
            mask=torch.arange(k.shape[-2],device=x.device)[None,:]<=past+torch.arange(t,device=x.device)[:,None]
            a=F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
        x=x+self.o(a.transpose(1,2).reshape(b,t,d))
        return x+self.ff(self.n2(x)),(k,v)

class Nano(nn.Module):
    def __init__(self,tok,preset="nano10",context=256):
        super().__init__()
        if preset not in PRESETS or type(context) is not int or not 16<=context<=1024:
            raise ValueError("Invalid model configuration")
        d,l,h=PRESETS[preset]
        self.preset,self.context=preset,context
        self.tok=nn.Embedding(len(tok),d)
        self.pos=nn.Embedding(context,d)
        self.code=nn.Embedding(512,d,padding_idx=0)
        self.register_buffer("groups",torch.tensor(tok.groups),persistent=False)
        self.layers=nn.Sequential(*(Block(d,h) for _ in range(l)))
        self.norm=nn.LayerNorm(d)
        self.apply(self.init)
        with torch.no_grad():
            self.code.weight[0].zero_()
    @staticmethod
    def init(m):
        if isinstance(m,(nn.Linear,nn.Embedding)):
            nn.init.normal_(m.weight,std=0.02)
    def hidden(self,ids):
        if ids.ndim!=2 or not 1<=ids.shape[1]<=self.context or ids.dtype!=torch.long:
            raise ValueError("Invalid sequence length")
        x=self.tok(ids)+self.pos(torch.arange(ids.shape[1],device=ids.device))+self.code(self.groups[ids])
        return self.norm(self.layers(x))
    def cached_hidden(self,ids,cache=None):
        if self.training: raise ValueError('Cache is inference only')
        past=0 if cache is None else cache[0][0].shape[-2]
        if ids.ndim!=2 or ids.dtype!=torch.long or not 1<=ids.shape[1] or past+ids.shape[1]>self.context: raise ValueError('Invalid cached sequence')
        if cache is not None and len(cache)!=len(self.layers): raise ValueError('Invalid cache')
        x=self.tok(ids)+self.pos(torch.arange(past,past+ids.shape[1],device=ids.device))+self.code(self.groups[ids])
        result=[]
        for i,layer in enumerate(self.layers):
            x,kv=layer.cached(x,None if cache is None else cache[i]); result.append(kv)
        return self.norm(x),tuple(result)
    def forward(self,ids):
        return F.linear(self.hidden(ids),self.tok.weight)
