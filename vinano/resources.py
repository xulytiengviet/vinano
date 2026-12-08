"""Analytical resource lower bounds and measured CPU latency; never invent MCU KPIs."""
import math
import pathlib
import platform
import statistics
import time
import torch
from .model import PRESETS
from .bundle import load

def estimate(preset,vocab,context,flash_kib=None,ram_kib=None,backend="reference"):
    if preset not in PRESETS or not 260<=vocab<=4096 or not 16<=context<=1024:
        raise ValueError("Invalid dimensions")
    if any(x is not None and x<=0 for x in (flash_kib,ram_kib)): raise ValueError("Invalid budget")
    if backend not in ("reference","native"): raise ValueError("Unknown backend")
    d,l,h=PRESETS[preset]
    linear=12*l*d*d
    other=d*(vocab+context+512+4*l+2)
    # QKV, O, FF up, FF down, each separately padded to five trits.
    packed=l*sum((n+4)//5 for n in (3*d*d,d*d,4*d*d,4*d*d))
    scales=9*d*l*4
    payload=packed+scales+other*4
    ram=(linear+other)*4
    fails=[]
    if flash_kib is not None and payload>flash_kib*1024: fails.append("flash_payload_exceeds_budget")
    resident=payload if backend=="native" else ram
    if ram_kib is not None and resident>ram_kib*1024: fails.append("packed_weights_exceed_ram" if backend=="native" else "fp32_weights_exceed_ram")
    return {"schema":"vinano.resources.v1","preset":preset,"parameters":linear+other,"linear_parameters":linear,
        "packed_payload_bytes_lower_bound":payload,"fp32_weight_bytes_lower_bound":ram,
        "flash_budget_kib":flash_kib,"ram_budget_kib":ram_kib,
        "backend":backend,"resident_weight_bytes_lower_bound":resident,
        "status":("infeasible_native_runtime" if backend=="native" else "infeasible_reference_runtime") if fails else "unverified",
        "failures":fails,"excludes":["archive headers","metadata","activations","runtime overhead","firmware"],
        "native_mcu_runtime":False,"hardware_certified":False}

def benchmark(path,prompt,repeats,max_new,threads,generate,backend="reference"):
    if not 1<=repeats<=100 or not 1<=max_new<=2048 or not 1<=threads<=64: raise ValueError("Invalid benchmark settings")
    torch.set_num_threads(threads)
    model,tok=load(path,backend=backend)
    generate(model,tok,prompt,max_new)
    times=[]
    for _ in range(repeats):
        start=time.perf_counter()
        generate(model,tok,prompt,max_new)
        times.append((time.perf_counter()-start)*1000)
    return {"schema":"vinano.benchmark.v1","platform":platform.platform(),"machine":platform.machine(),
        "backend":backend,"resident_tensor_bytes":sum(t.numel()*t.element_size() for t in list(model.parameters())+list(model.buffers())),
        "processor":platform.processor(),"torch":str(torch.__version__),"threads":threads,"repeats":repeats,
        "requested_max_new":max_new,"prompt_tokens":len(tok.encode(prompt)),
        "bundle_bytes":pathlib.Path(path).stat().st_size,"latency_ms_p50":statistics.median(times),
        "latency_ms_p95":sorted(times)[math.ceil(.95*len(times))-1],"samples_ms":times,
        "energy_mj":None,"peak_ram_bytes":None,"accuracy":None,"hardware_certified":False}
