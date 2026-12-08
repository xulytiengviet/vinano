"""Single-turn on-policy group RL and optional identical-tokenizer teacher supervision."""
import json
import torch
from torch.nn import functional as F
from .tokenizer import BOS,EOS,SEP,PAD

def verify(task,text):
    if task.get("verifier","exact")=="exact":
        return float(text.strip()==task["answer"].strip()),True
    if task["verifier"]=="json":
        expected=json.loads(task["answer"])
        try:
            actual=json.loads(text)
            return float(type(actual)==type(expected) and actual==expected),True
        except (ValueError,TypeError): return 0.,False
    raise ValueError("Unknown verifier")

def group_advantage(rewards):
    d=rewards-rewards.mean()
    std=rewards.std(unbiased=False)
    return d/std if float(std)>1e-8 else torch.zeros_like(d)

def joint_advantage(env,old,teacher=None,valid=True):
    a=env.expand_as(old) if teacher is None else .8*env+teacher-old
    a=a.clamp(-20,20)
    if not valid: a=torch.minimum(a-1.5,torch.full_like(a,-1.5))
    return a.detach()

def logits_policy(logits):
    # Same allowed-token distribution at rollout, training and teacher scoring.
    logits=logits.clone()
    logits[..., [PAD,BOS,SEP]]=float("-inf")
    return F.log_softmax(logits,dim=-1)

@torch.no_grad()
def rollout(model,prefix,limit,device):
    ids=list(prefix); output=[]
    for _ in range(min(limit,model.context-len(prefix)+1)):
        p=logits_policy(model(torch.tensor([ids],device=device))[0,-1])
        n=int(torch.multinomial(p.exp(),1))
        ids.append(n); output.append(n)
        if n==EOS: break
    return output

def logprobs(model,prefix,tokens,device):
    ids=torch.tensor([prefix+tokens[:-1]],device=device)
    p=logits_policy(model(ids)[0,len(prefix)-1:])
    return p.gather(-1,torch.tensor(tokens,device=device).unsqueeze(-1)).squeeze(-1)

def policy_step(model,tok,task,opt,device,group=4,max_new=32,teacher=None):
    if not 2<=group<=16 or not 1<=max_new<=256: raise ValueError("Invalid rollout budget")
    prompt=tok.encode(task["prompt"])
    if len(prompt)+2>=model.context: raise ValueError("RL prompt exceeds context")
    prefix=[BOS]+prompt+[SEP]
    model.eval()
    with torch.no_grad():
        seqs=[rollout(model,prefix,max_new,device) for _ in range(group)]
        results=[verify(task,tok.decode(s)) for s in seqs]
        rewards=torch.tensor([r for r,_ in results],device=device)
        env=group_advantage(rewards)
        old=[logprobs(model,prefix,s,device) for s in seqs]
        tlog=[logprobs(teacher,prefix,s,device) for s in seqs] if teacher is not None else [None]*group
        adv=[joint_advantage(e,o,t,v) for e,o,t,(_,v) in zip(env,old,tlog,results)]
    active=any(bool((a!=0).any()) for a in adv)
    if not active: return {"reward":float(rewards.mean()),"active":False}
    model.train()
    # One update on newly sampled rollouts. Clip ratio asymmetrically; no external code execution.
    opt.zero_grad(set_to_none=True)
    for s,o,a in zip(seqs,old,adv):
        ratio=(logprobs(model,prefix,s,device)-o).clamp(-20,20).exp()
        loss=-torch.minimum(ratio*a,ratio.clamp(.8,1.28)*a).mean()/group
        loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1,error_if_nonfinite=True)
    opt.step()
    return {"reward":float(rewards.mean()),"active":True}
