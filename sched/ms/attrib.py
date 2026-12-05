"""Stall attribution on the DRAM stream timeline of a simulated step.

The step makespan is decomposed as T = bytes / B_peak + sum(losses). A loss is DRAM time not spent moving bytes at
B_peak, binned (BIN us) and labelled by what blocked the stream in that bin:
  ring-full@<op>    agent cannot issue: VTCM ring full -> consumers late (compute critical path in <op>)
  agent-busy@<op>   agent thread is inside a job of <op> and its queue ran dry (issuer unavailable);
                    @gemv-tile: the agent is computing a GEMV tile it took while blocked
  cap@<op>          in-flight cap reached while DRAM is idle
  no-prefetch@<op>  stock schedule: no transfer outstanding while <op> runs (no cross-op stream)
  late-region       a weight descriptor from the late-allocated address region is moving (shape x region rate, hw.wtab)
  multi-chain       several chains transfer at once: aggregate below the 1-chain rate (and DMA engine sharing)
  ramp              DRAM warm-up after the host gap (fitted, hw.ramp)
  desc-size         1 chain moving below B_peak: tile descriptors (18-60 KB) at B(1) < B_peak (64 KB 1-D), and the
                    model-specific stream efficiency hw.w_eff (1.7B)
  issue-gap         stream idle although the agent could issue (descriptor latency, hook pacing)
  head / tail       before the first byte / after the last byte (batch head, lm_head compute tail, batch tail)
Separately: fifo-hol = K/V descriptors of FA waiting behind weight descriptors on the same chain (extends FA)."""
import bisect
from collections import defaultdict

BIN = 0.25


def _state_at(log):
    ts = [x[0] for x in log]; ss = [x[1] for x in log]
    def f(t):
        i = bisect.bisect_right(ts, t) - 1
        return ss[i] if i >= 0 else 'idle'
    return f


def attribute(rt, hw):
    T = rt.t_end; nb = int(T / BIN) + 1
    deliv = [0.0] * nb; nact = [0] * nb; late = [0] * nb
    for d in rt.E.descs:
        if d.t_start is None or d.t_done is None: continue
        a, z = d.t_start, d.t_done
        if z <= a: continue
        r = d.nbytes / (z - a)
        i = int(a / BIN)
        while i * BIN < z and i < nb:
            lo = max(a, i * BIN); hi = min(z, (i + 1) * BIN)
            if hi > lo:
                deliv[i] += r * (hi - lo); nact[i] += 1
                if d.region == 'w-late': late[i] += 1
            i += 1
    peak = hw.bw_peak * 1e3 * BIN                      # bytes per bin at B_peak
    ops = [(a, b, op) for op, a, b in rt.opspan]
    starts = [x[0] for x in ops]
    def op_at(t):
        i = bisect.bisect_right(starts, t) - 1
        return ops[i][2].cls if i >= 0 and t < ops[i][1] + 1e-9 else 'gap'
    st = _state_at(rt.agent_log) if rt.ag else (lambda t: 'none')
    first = min((d.t_start for d in rt.E.descs if d.t_start is not None), default=0.0)
    last = max((d.t_done for d in rt.E.descs if d.t_done is not None), default=T)
    loss = defaultdict(float)
    for i in range(nb):
        t = (i + 0.5) * BIN
        width = min(BIN, T - i * BIN)
        if width <= 0: continue
        lost = (peak * width / BIN - deliv[i]) / (hw.bw_peak * 1e3)
        if lost <= 1e-6: continue
        if t < first: loss['head'] += lost; continue
        if t > last: loss['tail'] += lost; continue
        if nact[i] == 0 or deliv[i] < 0.05 * peak:
            if not rt.ag: loss[f'no-prefetch@{op_at(t)}'] += lost; continue
            s = st(t)
            if s in ('ring-full', 'tmax'): loss[f'ring-full@{op_at(t)}'] += lost
            elif s == 'tile': loss['agent-busy@gemv-tile'] += lost
            elif s == 'job': loss[f'agent-busy@{op_at(t)}'] += lost
            elif s in ('qcap', 'cap-shared'): loss[f'cap@{op_at(t)}'] += lost
            elif s == 'all-issued': loss['tail'] += lost
            else: loss['issue-gap'] += lost
        else:
            if t < hw.ramp_t: loss['ramp'] += lost
            elif late[i]: loss['late-region'] += lost
            elif nact[i] > 1: loss['multi-chain'] += lost
            else: loss['desc-size'] += lost
    # FIFO head-of-line: K/V waiting behind weight descriptors on the same chain
    w_by_ch = defaultdict(list)
    for d in rt.E.descs:
        if d.tag == 'w' and d.t_done is not None: w_by_ch[d.ch].append((d.t_issue, d.t_done))
    per_fa = defaultdict(float)
    for op, a, b in rt.opspan:
        if op.cls != 'flash_attn_ext': continue
        ks = [d for d in rt.E.descs if d.tag == 'kv' and a <= d.t_issue <= b]
        for ch in {d.ch for d in ks}:
            w = [z for x, z in w_by_ch.get(ch, ()) if x <= a + 1e-6 and z > a]
            if w: per_fa[op.layer] = max(per_fa[op.layer], max(w) - a)
    out = dict(loss=dict(loss), T=T, bytes=sum(d.nbytes for d in rt.E.descs), fifo_hol_us=sum(per_fa.values()),
               bound=sum(d.nbytes for d in rt.E.descs) / (hw.bw_peak * 1e3))
    return out


def top(att, k=6):
    return sorted(att['loss'].items(), key=lambda kv: -kv[1])[:k]


def group(att):
    """coarse groups for reporting"""
    g = defaultdict(float)
    for k, v in att['loss'].items():
        g[k.split('@')[0] + ('@FA' if k.endswith('flash_attn_ext') else ('@GEMV' if any(x in k for x in ('qkv', 'wo', 'gate_up', 'down', 'lm_head')) else ('@other-op' if '@' in k else '')))] += v
    return dict(g)
