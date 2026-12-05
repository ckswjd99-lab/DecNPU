"""Kernel variants as plan decisions (registry: sched/variants/registry.json): which variants a device's plan space may
use (arch list, gate, needs), plan <-> variant mapping. Plan-level variants (gemv / fa / rope_sr group / threads) set Plan fields (LEGACY below); library
variants `kvl.<id>` set the kvl_* Plan fields (one per op) that the plan file lowers to kernels.kvl."""
import json, os
from dataclasses import replace
HERE = os.path.dirname(os.path.abspath(__file__))
def _load(p): return json.load(open(os.path.join(HERE, '..', p)))
REG = {v['id']: v for v in _load('variants/registry.json')['variants']}
def device(arch): return _load(f'devices/{arch}.json')
# plan-level ids -> (op group of the scheduler, Plan fields)
LEGACY = {
    'gemv.base': ('gemv', dict(gemv_kernel='base', gemv_pair=False)), 'gemv.md4': ('gemv', dict(gemv_kernel='md4', gemv_pair=False)),
    'gemv.md4p': ('gemv', dict(gemv_kernel='md4', gemv_pair=True, layout='split')),
    'fixed.unfused': ('rope_sr', dict(fuse_rope=False, fuse_sr=False, fuse_att=False)), 'fixed.fu2': ('rope_sr', dict(fuse_rope=True, fuse_sr=True, fuse_att=False)),
    'fixed.att5': ('rope_sr', dict(fuse_rope=True, fuse_sr=True, fuse_att=True)), 'fixed.att4': ('rope_sr', dict(fuse_rope=True, fuse_sr=True, fuse_att=True)),
    'threads.agentx': ('threads', dict(agentx=True, agent_tiles=False, fa_threads=5)),
    'fa.g2': ('fa', dict(fa_kernel='g2', fa_x=False)), 'fa.bo': ('fa', dict(fa_kernel='bo', fa_x=False)), 'fa.bo.x': ('fa', dict(fa_kernel='bo', fa_x=True)),
    'fa.bo2': ('fa', dict(fa_kernel='bo2', fa_x=False)), 'fa.bo2.x': ('fa', dict(fa_kernel='bo2', fa_x=True)),
}
# library ops -> (scheduler op group, Plan field)
KVL_OPS = {'fa_qk': 'kvl_fa_qk', 'fa_pv': 'kvl_fa_pv', 'fa_qk64': 'kvl_fa_qk64', 'fa_pv64': 'kvl_fa_pv64', 'gemv': 'kvl_gemv', 'rmsnorm': 'kvl_rms', 'swiglu': 'kvl_swiglu', 'add': 'kvl_add'}
def kvl_op(vid):
    """library op of a `kvl.` registry id (fa_qk / fa_pv / gemv / rmsnorm / swiglu / add)"""
    v = REG[vid]
    for k in v['plan']:
        if k.startswith('kernels.kvl.'): return k.split('.')[-1]
    return None
def group(vid):
    if vid in LEGACY: return LEGACY[vid][0]
    o = kvl_op(vid) if vid.startswith('kvl.') else None
    return 'kvl.' + o if o else None
def allowed(arch, op_threads=None, hw_threads_gt_hvx=None, head_dim=None, gqa=None, include_pending=False, ignore_failed=False):
    out = []
    d = device(arch); bad = () if ignore_failed else tuple(d.get('failed_prefix', []))
    for i, v in REG.items():
        if arch not in v['devices'] or v['gate'] == 'off': continue
        if bad and i.startswith(bad): continue   # failed the device check (exact math / correctness), excluded until the library fixes it
        if v['gate'] == 'smoke' and not include_pending: continue
        if i not in LEGACY and not i.startswith('kvl.'): continue
        n = v['needs']
        if 'op_threads' in n and op_threads is not None and n['op_threads'] != op_threads: continue
        if 'head_dim' in n and head_dim is not None and n['head_dim'] != head_dim: continue
        if 'gqa' in n and gqa is not None and n['gqa'] != gqa: continue
        out.append(i)
    return out
def apply(plan, vid):
    if vid in LEGACY: return replace(plan, **LEGACY[vid][1])
    o = kvl_op(vid); return replace(plan, **{KVL_OPS[o]: vid[len('kvl.'):]})
def variant_of(plan, op, among=None):
    """registry id of the plan's choice for a plan-level op group (None: the plan uses a combination without an entry / the default); library ops: the
    plan field is the id without the kvl. prefix"""
    if op.startswith('kvl.'):
        f = getattr(plan, KVL_OPS[op[4:]], ''); return ('kvl.' + f) if f else None
    best = None
    for i, (g, fl) in LEGACY.items():
        if g != op or (among is not None and i not in among): continue
        if all(getattr(plan, k, None) == val for k, val in fl.items() if k != 'layout'):
            if best is None or len(fl) > len(LEGACY[best][1]): best = i
    return best
