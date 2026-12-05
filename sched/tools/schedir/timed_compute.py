"""Timed IR with consumer compute (stream + compute): per-action durations from the calibrated S cost model (sched/ms/plan.py lower()), run on the generated
step schedule (gen_step.py) with the static tile-to-worker assignment (t % nw) and with ideal balancing (tile time scaled by n / (nw * ceil(n / nw))).
usage: timed_compute.py PLAN.json [layers]"""
import sys, os, json, re, collections
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from ms import graph as G, plan as P, hw as H, sched as SC, s3, cost as C
from gen_step import gen_step
from timed import run


def durations(plan_json, layers=None, ideal=False):
    d = plan_json; m = d['model']
    cfg = G.ModelCfg(m['name'], m['n_layer'], m['d_model'], m['d_ff'], m['n_head'], m['n_head_kv'], m['head_dim'], m['vocab'], 'q4_0', 'q4_0', arch=m['arch'], qk_norm=False)
    fields = set(P.Plan.__dataclass_fields__)
    plan = P.Plan(**{k: v for k, v in d['memsched']['plan'].items() if k in fields})
    SC.M7 = True; SC.OBJ = s3.obj; SC._W['fa_q8'] = None; SC.HW_KW.clear(); SC.AMAP = H.AddrMap(float('inf')); SC._W.clear()
    hw = H.HW(**SC.HW_KW); cost = C.Cost()
    prog = P.lower(cfg, d['n_kv'], plan, cost, hw, 'f16', amap=SC.AMAP)
    s, ops = gen_step(d, max_layers=layers)
    return s, ops, prog, plan


def apply(s, ops, prog, ideal, nw=5):
    gops = s.meta['gops']
    by_idx = {e.idx: e for e in prog.ops}
    gemv_ex = [by_idx[o.idx] for o in ops if o.kind in ('gemv', 'fa')]
    name2ex = {o.name: by_idx[o.idx] for o in ops}
    attf_names = {ops[j].name: g for j, g in (s.meta.get('attf') or {}).items()}
    nb = collections.Counter()
    for a in s.actions:
        if a.kind == 'op' and a.name.startswith('fa b'):
            g = int(a.name.rsplit('@', 1)[1]); nb[g] += 1
    seen = collections.Counter()
    gap = prog.op_gap
    for a in s.actions:
        if a.kind != 'op': continue
        n = a.name
        if n.startswith('quant '):
            e = name2ex[n[6:]]; a.dur = int(1000 * (e.prep + e.head + e.tail + gap))
        elif n.startswith('gemv '):
            g = int(n.rsplit('@', 1)[1]); k = int(re.search(r'#(\d+)', n).group(1))
            e = gemv_ex[g]; ct = prog.tiles[e.tile_base + k - gops[g]['first']][3]
            nt = gops[g]['n']
            f = nt / (nw * -(-nt // nw)) if ideal else 1.0
            a.dur = int(1000 * ct * f)
        elif n.startswith('fa b'):
            g = int(n.rsplit('@', 1)[1]); e = gemv_ex[g]
            th = int(a.thread[1:]); grp = e.fa['groups'].get(th)
            t = grp[0][1] if grp else 0.0
            seen[(g, th)] += 1
            if seen[(g, th)] == 1: t += e.prep
            if seen[(g, th)] == nb[g] // nw: t += e.tail
            a.dur = int(1000 * t)
        elif n.startswith('fixwait'):
            a.dur = 0
        elif n in attf_names:                        # option 3: one ATTF dispatch (workers: rope q | rope k + SET_ROWS K | SET_ROWS V), the op boundary of SET_ROWS V only
            rq, rk, sk, sv = [by_idx[i] for i in attf_names[n]]
            a.dur = int(1000 * (sv.prep + sv.tail + gap + max(rq.body, rk.body + sk.body, sv.body)))
        elif n in name2ex:
            e = name2ex[n]; a.dur = int(1000 * (e.prep + e.body + e.tail + gap))
        else:
            a.dur = 0


def sim(s, hw_hop_ns=0, trace=None):
    return run(s, wait_ns=50, sig_ns=50, c12=None, hw_hop_ns=hw_hop_ns, use_dur=True, trace=trace)


def build(pj, L, f, ap, ideal=False, assist=False):
    """generate the step IR with the agent plan `ap`, attach the durations (gemv tile time x f), return (schedule, ops, prog)"""
    d = pj; s, ops, prog, plan = durations(d, L)
    s, ops = gen_step(d, max_layers=L, agent_plan=ap)
    apply(s, ops, prog, ideal)
    for a in s.actions:
        if a.kind == 'op' and a.name.startswith('gemv '): a.dur = int(a.dur * f)
    return s, ops, prog


def derive_agent(pj, L, f, lag, bw=75e9):
    """agent tile counts per planned op in closed form from the cost model: with six consumers an op is balanced when the workers' share (n - n_a) * c / 5 equals the
    agent's n_a * c (n_a = n / 6) provided the op is compute-bound (c / 5 > the tile's stream time s = bytes / bw); the share is n - 5 * n * s / c otherwise (capped at n / 6, floored at 0).
    c = calibrated tile time x f (the plan records f in sched.tile_cost_scale)."""
    s, ops, prog = build(pj, L, f, {'agent_tiles': []})
    gops = s.meta['gops']; ct = {}
    for a in s.actions:
        if a.kind == 'op' and a.name.startswith('gemv '):
            ct[int(a.name.rsplit('@', 1)[1])] = a.dur / 1e3     # us (already x f)
    items = s.meta['items']
    new = []
    for g, gp in enumerate(gops):
        if gp['kind'] != 'gemv': new.append(0); continue
        c = ct[g]; st = items[gp['first']]['bytes'] / bw * 1e6
        new.append(int(max(0, min(gp['n'] // 6, gp['n'] * (1.0 - 5.0 * st / c)))))
    ap = {'agent_lag': lag, 'agent_tiles': new}
    s, ops, prog = build(pj, L, f, ap)
    T, bl = sim(s, hw_hop_ns=120)
    return T, ap


if __name__ == '__main__':
    pj = json.load(open(sys.argv[1])); L = int(sys.argv[2]) if len(sys.argv) > 2 else None
    f = pj.get('sched', {}).get('tile_cost_scale', 1.61)
    s, ops, prog = build(pj, L, f, {'agent_tiles': []})
    T0, bl0 = sim(s, hw_hop_ns=120)
    print('step, no agent tiles: %.3f ms' % (T0 / 1e6))
    for lag in (4, 8, 16, 32):
        T, ap = derive_agent(pj, L, f, lag)
        print('agent lag %2d: %.3f ms, agent tiles per planned op (sum %d)' % (lag, T / 1e6, sum(ap['agent_tiles'])))
