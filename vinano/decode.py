"""Exact greedy verification with per-request KV cache; no global state."""
import torch
from torch.nn import functional as F
from .tokenizer import EOS,PAD,BOS,SEP

def best(h,model):
    z=F.linear(h,model.tok.weight)
    z[..., [PAD,BOS,SEP]]=float("-inf")
    return z.argmax(-1)

def trim(cache,n):
    return tuple((k[...,:n,:],v[...,:n,:]) for k,v in cache)

@torch.no_grad()
def cached_greedy(model,ids,max_new):
    return cached_decode(model,ids,max_new,None)[0]

@torch.no_grad()
def cached_decode(model,ids,max_new,head=None):
    if not ids or not 1<=max_new<=2048 or len(ids)>model.context: raise ValueError("Invalid decoding budget")
    budget=min(max_new,model.context-len(ids)+1)
    h,cache=model.cached_hidden(torch.tensor([ids]))
    h=h[0,-1]; result=[]; proposed=accepted=0; calls=1
    while len(result)<budget:
        remaining=budget-len(result)
        first=int(best(h,model)); result.append(first)
        if first==EOS or remaining==1: break
        if head is None:
            h,cache=model.cached_hidden(torch.tensor([[first]]),cache); calls+=1; h=h[0,-1]; continue
        guesses=[]
        for logits in head(h,model.tok.weight):
            if len(guesses)>=remaining-1: break
            logits=logits.clone(); logits[[PAD,BOS,SEP]]=float("-inf")
            guesses.append(int(logits.argmax()))
            if guesses[-1]==EOS: break
        # Verify guesses from cached prefix in one target call; final guess is fed only if needed.
        proposed+=len(guesses)
        start=cache[0][0].shape[-2]
        feed=[first]+guesses if start+1+len(guesses)<=model.context else [first]+guesses[:-1]
        vh,new_cache=model.cached_hidden(torch.tensor([feed]),cache); calls+=1
        truth=best(vh[0],model).tolist()
        mismatch=False
        for j,g in enumerate(guesses):
            actual=truth[j]; result.append(actual)
            if actual==g: accepted+=1
            if actual==EOS or len(result)==budget: break
            if actual!=g:
                # The verifier has consumed first and the prior accepted guesses.
                cache=trim(new_cache,start+j+1)
                h,cache=model.cached_hidden(torch.tensor([[actual]]),cache); calls+=1; h=h[0,-1]
                mismatch=True; break
        if result[-1]==EOS or len(result)==budget: break
        if not mismatch:
            cache=new_cache
            if len(feed)==1+len(guesses): h=vh[0,-1]
            else: h,cache=model.cached_hidden(torch.tensor([[result[-1]]]),cache); calls+=1; h=h[0,-1]
    return result,{"accepted_draft":accepted,"proposed_draft":proposed,"target_calls":calls}
