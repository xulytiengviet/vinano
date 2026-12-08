"""CVNSS4.0 orthographic feature ABI 1, derived from the frozen Audit-Safe oracle.

No hash buckets; no inference of tone/P from final encoded characters.
The inventory is the formal spelling domain of the converter, not a lexicon of
attested Vietnamese words. CQN only; CVSS ambiguity belongs to the candidate graph.
"""
from dataclasses import dataclass
from functools import lru_cache
import hashlib,json,unicodedata
from pathlib import Path
from types import MappingProxyType
from copy import deepcopy

RULE_PATH=Path(__file__).with_name('cvnss_rules.v1.json')
_RAW=RULE_PATH.read_bytes()
if hashlib.sha256(_RAW).hexdigest()!='4508676a7ff5ec2334f626173c5e53e1b6b44e3d5885569b6e566cd5ce75c60b':
    raise RuntimeError('frozen CVNSS rule digest mismatch; new ABI required')
def _freeze(value):
    if isinstance(value,dict):return MappingProxyType({k:_freeze(v) for k,v in value.items()})
    if isinstance(value,list):return tuple(_freeze(v) for v in value)
    return value
RULES=_freeze(json.loads(_RAW))
if RULES['schema']!='tinykk.cvnss-rules/1' or RULES['converter_sha256']!='8137cdf0949444f5e7cec215befc9391d768701c9dafc5f93adcf3d0e58ba708':
    raise RuntimeError('CVNSS rules ABI')
if [len(RULES[k]) for k in ('BASE_ROWS','PATCH_54','PATCH_56','INITIAL_PAIRS','BASE_VOWEL_GROUPS','LEGACY_FORWARD_ALIASES','CANONICAL_PREFERRED','CRITICAL_COLLISIONS')]!=[758,324,12,26,12,1,56,5]:
    raise RuntimeError('CVNSS rule counts')
INITIAL=MappingProxyType(dict(RULES['INITIAL_PAIRS']))
PREFIXES=tuple(sorted(INITIAL,key=lambda x:-len(x))) # stable: source order on ties
BASE_VOWEL=MappingProxyType({c:g[0] for g in RULES['BASE_VOWEL_GROUPS'] for c in g})
TONES=MappingProxyType({'\u0300':3,'\u0309':4,'\u0303':5,'\u0301':6,'\u0323':7})
TONE_LABELS=('<UNK>','<BOS>','ngang','huyền','hỏi','ngã','sắc','nặng')
# IDs 0 unknown, 1 BOS; zero onset is a separate ordinary value.
def strip_tone(s):
    return unicodedata.normalize('NFC',''.join(c for c in unicodedata.normalize('NFD',s) if c not in TONES))
def tone(s):
    t=[TONES[c] for c in unicodedata.normalize('NFD',s) if c in TONES]
    return 2 if not t else t[0] if len(t)==1 else 0
FORWARD={}
def _insert(v,cvn,cvss,source):
    if v in FORWARD and FORWARD[v][:2]!=(cvn,cvss):raise RuntimeError('conflicting rules')
    FORWARD.setdefault(v,(cvn,cvss,source))
for v,cvn,cvss in RULES['BASE_ROWS']:_insert(v,cvn,cvss,'base')
for v,c in RULES['LEGACY_FORWARD_ALIASES']:_insert(v,c,c,'legacy-alias')
for name in ('PATCH_54','PATCH_56'):
    for v,c in RULES[name]:_insert(v,c,c,name.lower())
FORWARD=MappingProxyType(FORWARD)
del _insert
def _base(s):return BASE_VOWEL.get(s[0],s[0]) if s else ''
def _parts(w):
    # Port of the pinned converter splitCqnWord + normalizeCqnParts.
    on=next((p for p in PREFIXES if w.startswith(p)),'');v=w[len(on):]
    if on=='gi' and v!='a' and 'i'+v in FORWARD:v='i'+v
    if on=='qu' and _base(v)=='y':v='u'+v
    if on=='g' and _base(v)=='i':on='gi'
    if on=='g' and _base(v) in ('e','ê',''):on='gh'
    if on=='c' and _base(v) in ('i','ê','e',''):on='k'
    if on=='ng' and _base(v) in ('i','ê','e',''):on='ngh'
    return on,v
# Sorted frozen inventories: canonical code onset, untoned CQN rime, surface identity.
ONSETS=('<UNK>','<BOS>','',*sorted(set(INITIAL.values())))
RIMES=('<UNK>','<BOS>',*sorted({strip_tone(v) for v in FORWARD}))
OI=MappingProxyType({v:i for i,v in enumerate(ONSETS)})
RI=MappingProxyType({v:i for i,v in enumerate(RIMES)})
def _known(w):
    on,v=_parts(w)
    return v in FORWARD and tone(v)!=0
_SURFACES=set()
for p in ('',*PREFIXES):
    for v in FORWARD:
        w=p+v
        if _known(w):_SURFACES.add(w)
SURFACES=('<UNK>','<BOS>',*sorted(_SURFACES))
SI=MappingProxyType({v:i for i,v in enumerate(SURFACES[2:],2)})
del _SURFACES
SIZES=(len(ONSETS),len(RIMES),len(TONE_LABELS),len(SURFACES))
# Digest binds semantic row order, tone IDs, rule bytes and algorithm version.
_ABI={'schema':'tinykk.structured/2','rules_sha256':hashlib.sha256(_RAW).hexdigest(),
     'converter_sha256':RULES['converter_sha256'],'sizes':list(SIZES),
     'surface_policy':'nfc-lower-title-marked-upper-ascii-acronyms-literal-v1',
     'inventory_sha256':hashlib.sha256(json.dumps([ONSETS,RIMES,TONE_LABELS,SURFACES],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()}
if SIZES!=(26,174,8,23363) or _ABI['inventory_sha256']!='47c981762523f5e443b51de98552bfe99b23d25bd04a7f570b3bb432a6566fa8':
    raise RuntimeError('frozen inventory drift; new ABI required')
_ABI=MappingProxyType({**_ABI,'sizes':tuple(_ABI['sizes'])})
def feature_abi():
    """Fresh serializable snapshot; callers cannot mutate authoritative contract."""
    return {**_ABI,'sizes':list(_ABI['sizes'])}
ABI=feature_abi() # legacy inspection snapshot; never use as authority
@dataclass(frozen=True)
class Analysis:
    ids:tuple
    status:str
    onset:str=''
    rime:str=''
    tone:str=''
    cvn:str=''
    cvss:str=''
    provenance:str=''
@lru_cache(maxsize=8192)
def _analyze(w):
    if w=='':return Analysis((1,1,1,1),'bos')
    surface=unicodedata.normalize('NFC',w)
    n=surface.lower()
    # Preserve ASCII acronyms and mixed-case literals as non-linguistic features.
    if (len(surface)>1 and surface.isascii() and surface.isupper()) or surface not in (n,n[:1].upper()+n[1:],n.upper()):
        return Analysis((0,0,0,0),'literal')
    if n not in SI:return Analysis((0,0,0,0),'literal')
    on,v=_parts(n);code=INITIAL.get(on,on);r=strip_tone(v);t=tone(v)
    cvn,cvss,src=FORWARD[v]
    return Analysis((OI[code],RI[r],t,SI[n]),'known',code,r,TONE_LABELS[t],code+cvn,code+cvss,src)
def analyze(word):
    if not isinstance(word,str) or len(word)>8192:raise ValueError('surface budget/type')
    word.encode('utf8','strict')
    # Long literals bypass the cache to bound retained data.
    return _analyze(word) if len(word)<=64 else Analysis((0,0,0,0),'literal')
def features(word):return list(analyze(word).ids)
if __name__=='__main__':
    import sys
    if sys.argv[1:]==['--inventory']:
        print(json.dumps([[w,_analyze(w).cvn,_analyze(w).cvss] for w in SURFACES[2:]],ensure_ascii=True))
    else:print(json.dumps(feature_abi(),ensure_ascii=True))
