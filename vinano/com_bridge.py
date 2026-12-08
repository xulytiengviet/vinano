"""Cơm feature and TinyKk teacher bridge; preserve ViNano VNN1 and tokenizer."""
from .tinykk_bridge import verify as verify_local
from .tokenizer import BOS,SEP,EOS
def verify():
    from com.interop import verify_core
    a,b=verify_local(),verify_core()
    if a!=b:raise ValueError("Cơm/ViNano linguistic ABI drift")
    return a
def encode(text,tok):
    from com.interop import encode as shared
    verify();r=shared(text)
    ids=tok.encode(text)
    if tok.decode(ids,errors="strict")!=text:raise ValueError("ViNano tokenizer roundtrip")
    return r,ids
def candidate_loss(model,tok,record,source,temperature=1.0):
    """KL on a finite set of candidate strings, not cross-tokenizer token logits.
    Source must be independently verified as part of the training export.
    Teacher energies may be different from generative sequence log likelihood.
    """
    import math,torch
    from torch.nn import functional as F
    from .alignment import logprobs
    from com.interop import validate_teacher
    validate_teacher(record,source)
    if not isinstance(temperature,(int,float)) or not math.isfinite(temperature) or not .05<=temperature<=100:raise ValueError("temperature")
    device=next(model.parameters()).device
    prefix=[BOS]+tok.encode(record["prompt"])+[SEP]
    scores=[]
    for text in record["candidates"]:
        seq=tok.encode(text)+[EOS]
        if len(prefix)+len(seq)-1>model.context:raise ValueError("candidate context budget")
        if tok.decode(seq,errors="strict")!=text:raise ValueError("candidate roundtrip")
        scores.append(logprobs(model,prefix,seq,device).mean())
    s=torch.stack(scores)/temperature
    t=torch.tensor(record["scores"],device=device,dtype=s.dtype)/temperature
    loss=F.kl_div(F.log_softmax(s,dim=0),F.softmax(t,dim=0),reduction="sum")*temperature**2
    if not torch.isfinite(loss):raise ValueError("nonfinite candidate loss")
    return loss
def distill_step(model,tok,record,source,optimizer,temperature=1.0):
    import torch
    verify();model.train();optimizer.zero_grad(set_to_none=True)
    loss=candidate_loss(model,tok,record,source,temperature);loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach())
