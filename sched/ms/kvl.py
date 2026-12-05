"""Kernel variant library rows (hexagon-sim cycles per call, source sim; device rows from the sweep replace them)
ratio of a variant to the default kernel of the same op / shape / arch, and the best allowed variant per op."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
_P = os.path.join(HERE, '..', 'profile', 'vtable', 'kvl_sim.json')
ROWS = json.load(open(_P)) if os.path.exists(_P) else []
_T = {}
for r in ROWS:
    if r.get('exact_check_pass'): _T[(r['arch'], r['op'], r['variant'], r['shape'])] = r['cycles_per_call']
# device rows (device bench, sched/profile/vtable/<arch>.json with source device, field variant / variant_cost_key / shape / us / threads): replace the sim rows of the same arch
# and op (per-call time with 6 threads equals 1 thread: the threads = 1 rows are used). GEMV rows are per K (nearest K).
_OPOF = {'fa_pv': 'fa_pv', 'fa_qk': 'fa_qk', 'fa_pv64': 'fa_pv64', 'fa_qk64': 'fa_qk64', 'gemv.q4_0.split': 'gemv', 'fixed.norm': 'rmsnorm', 'fixed.add': 'add', 'fixed.glu': 'swiglu'}
_G = {}
def _load_device(arch):
    p = os.path.join(HERE, '..', 'profile', 'vtable', f'{arch}.json')
    if not os.path.exists(p): return
    rows = [r for r in json.load(open(p)) if isinstance(r, dict) and r.get('source') == 'device' and r.get('threads') == 1 and r.get('variant_cost_key') in _OPOF]
    if not rows: return
    for k in [k for k in _T if k[0] == arch and k[1] in {_OPOF[r['variant_cost_key']] for r in rows}]: del _T[k]
    for r in rows:
        op = _OPOF[r['variant_cost_key']]; sh = r['shape']
        if op == 'gemv':
            rr, kk = sh.split('.'); _G.setdefault((arch, r['variant'], 'r=' + rr[1:]), {})[int(kk[1:])] = r['us']
        elif sh.startswith('nh'): _T[(arch, op, r['variant'], 'nh=' + sh[2:])] = r['us']
        elif sh == 'n2048': _T[(arch, op, r['variant'], '-')] = r['us']      # RMSNorm / add / SwiGLU: the n = 2048 row (typical d_model)
_load_device('v79'); _load_device('v75')
def has_device(arch, op): return any(k[0] == arch and k[1] == op for k in _T) or (op == 'gemv' and any(k[0] == arch for k in _G))
DEFAULT = {'fa_qk': 'fa_qk.default', 'fa_pv': 'fa_pv.default', 'fa_qk64': 'fa_qk64.default', 'fa_pv64': 'fa_pv64.default', 'gemv': 'gemv.default', 'rmsnorm': 'fixed.rms.default', 'swiglu': 'fixed.swiglu.default', 'add': 'fixed.add.default'}
ARCH = 'v75'
def cyc(op, variant, shape, arch=None, K=None):
    a = arch or ARCH
    if op == 'gemv' and (a, variant, shape) in _G:
        d = _G[(a, variant, shape)]; k = min(d, key=lambda x: abs(x - (K or 2048))); return d[k]
    return _T.get((a, op, variant, shape))
def rel(op, variant, shape, arch=None, K=None):
    a = cyc(op, variant, shape, arch, K); b = cyc(op, DEFAULT[op], shape, arch, K)
    return a / b if (a and b) else None
def fa_rel(qk, pv, nh, arch=None, dk=128):
    """FA pair-block time ratio (QK + PV cycles of the chosen variants / defaults) at nh heads per call; None without rows"""
    s = f'nh={nh}'; a, b = ('fa_qk', 'fa_pv') if dk == 128 else ('fa_qk64', 'fa_pv64')
    q = cyc(a, qk or DEFAULT[a], s, arch); p = cyc(b, pv or DEFAULT[b], s, arch)
    q0 = cyc(a, DEFAULT[a], s, arch); p0 = cyc(b, DEFAULT[b], s, arch)
    return (q + p) / (q0 + p0) if (q and p and q0 and p0) else None
def variants(op, arch=None):
    a0 = arch or ARCH
    out = {v for (a, o, v, s) in _T if a == a0 and o == op and not v.endswith('.default')}
    if op == 'gemv': out |= {v for (a, v, s) in _G if a == a0 and not v.endswith('.default')}
    return sorted(out)
def best(op, shape, allowed_ids, arch=None, K=None):
    """best allowed variant (registry id without the kvl. prefix) of an op at a shape: (id, ratio) or (None, 1.0)"""
    b = (None, 1.0)
    for v in variants(op, arch):
        if 'kvl.' + v not in allowed_ids: continue
        r = rel(op, v, shape, arch, K)
        if r is not None and r < b[1]: b = (v, r)
    return b
