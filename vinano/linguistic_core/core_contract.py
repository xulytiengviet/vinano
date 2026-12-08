"""Torch-free frozen linguistic contract. No learning state or external I/O."""
import argparse,hashlib,json
from functools import lru_cache
from . import linguistic as L
_MAPPING_SHA256='db5f17e4733d1bdd7ad8fe1adb061c6fb31090cd3a101487a392e5f6fde53503'
_FIELDS=('onset','rime','tone','surface')
def _canonical(obj):
    return json.dumps(obj,ensure_ascii=False,separators=(',',':')).encode('utf8')
def core_manifest():
    # Return independent snapshots, never expose mutable authoritative state.
    return {'schema':'tinykk.linguistic-core/1','feature_abi':L.feature_abi(),
            'fields':list(_FIELDS),'mapping_sha256':_MAPPING_SHA256,
            'formal_surface_count':23361,'reserved':{'unk':0,'bos':1},
            'zero_onset_id':2,'scope':'CQN surface features; not phonemic or reverse-map uniqueness'}
def mapping_rows():
    """Stable ordered records: surface, four IDs, CVN, CVSS, rule provenance."""
    for w in L.SURFACES[2:]:
        a=L.analyze(w)
        yield [w,list(a.ids),a.cvn,a.cvss,a.provenance]
def verify_core():
    # Deliberately re-evaluate rather than rely on an externally mutable report.
    h=hashlib.sha256();h.update(b'[');count=0
    for row in mapping_rows():
        if count:h.update(b',')
        h.update(_canonical(row));count+=1
    h.update(b']')
    if count!=23361 or h.hexdigest()!=_MAPPING_SHA256:raise RuntimeError('frozen feature mapping drift; new ABI required')
    if L.features('')!=[1]*4 or L.features('AI')!=[0]*4 or L.features('OpenAI')!=[0]*4 or L.features('a')[0]!=2:raise RuntimeError('reserved/casing policy drift')
    if L.features('Hòa')!=L.features('hòa') or L.features('TIẾNG')!=L.features('tiếng'):raise RuntimeError('case policy drift')
    return core_manifest()
def check_checkpoint_contract(checkpoint):
    # ABI-2 checkpoints predating the supplementary contract are checked by
    # the existing ranker ABI guard in lattice_score. No silent ABI migration.
    if 'core_contract' in checkpoint and checkpoint['core_contract']!=core_manifest():
        raise ValueError('linguistic core contract mismatch')
def main():
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');p.add_argument('--rows',action='store_true');a=p.parse_args()
    if a.verify:verify_core()
    print(json.dumps({'contract':core_manifest(),'rows':list(mapping_rows())} if a.rows else core_manifest(),ensure_ascii=True))
if __name__=='__main__':main()
