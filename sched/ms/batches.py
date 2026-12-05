"""DSP batch structure of a decode step (measured on the S25+ with Llama-8B): the host closes a batch when the sum of the sizes of the distinct buffers its ops touch would exceed the per-batch VA
budget (ggml_hexagon_opbatch::fit_op: measured max vmem 3,355,443,200 B); the static weight buffers are cut at 1 GiB in tensor order, so a layer may straddle two buffers.
8B on the S25+: 4 batches per step (178 / 7 / 102 / 104 ops), ~0.45 ms head phase each (ring empty, DMA idle), the 7-op batch 1.5 ms: ~2.7 ms of the excess over the bound.
This module partitions the ops by the same rule and runs the program as one simulation per batch (the stream restarts, nothing overlaps); the per-batch head extra is a constant."""
import bisect
from dataclasses import replace
from . import graph as G
BUDGET = 3355443200          # bytes of distinct non-extended buffers per batch (HTP_OP_MAX_VMEM_DEFAULT)
COMPUTE_BUF = 0.28e9         # ASSUMED: compute buffer (+ small buffers); any value in 0.19 .. 0.5 GB gives 1 batch for 4B-class and 4 for the 8B (0.185 < NW < 0.50)
BATCH_HEAD_US = 450.0        # extra head phase of every batch after the first (memdec-dect: 0.45 ms); ASSUMED equal on v75


def kv_bytes(cfg, n_kv, elt=2): return cfg.n_layer * 2 * n_kv * cfg.n_head_kv * cfg.head_dim * elt


def assign(cfg, n_kv, plan, ops):
    """batch id per op idx of the graph (list); weight buffers by plan.wbuf / plan.placement"""
    order = 'lm-last' if plan.placement == 'lm-last' else 'default'
    woff, bufs = (G.weight_buffers_layer if plan.wbuf == 'layer' else G.weight_buffers)(cfg, order)
    starts = [b[0] for b in bufs]; sizes = [b[1] for b in bufs]
    nw = COMPUTE_BUF + kv_bytes(cfg, n_kv)
    ids = []; cur = set(); b = 0; first = True
    for o in ops:
        bs = {bisect.bisect_right(starts, woff[w.name]) - 1 for w in o.weights if w.name in woff}
        new = cur | bs
        if not first and sum(sizes[i] for i in new) + nw > BUDGET:
            b += 1; cur = set(bs)
        else: cur = new
        first = False; ids.append(b)
    return ids


def split(prog, bids):
    """sub-programs per batch (ops, tiles re-based); bids = batch id per ExecOp of prog.ops"""
    from .plan import Program
    segs = []; i = 0
    while i < len(prog.ops):
        j = i
        while j < len(prog.ops) and bids[j] == bids[i]: j += 1
        ops = []; tiles = []
        for e in prog.ops[i:j]:
            nb = len(tiles)
            if e.n_tiles: tiles.extend(prog.tiles[e.tile_base:e.tile_base + e.n_tiles])
            ops.append(replace(e, tile_base=nb if e.n_tiles else 0))
        segs.append((ops, tiles)); i = j
    out = []
    for k, (ops, tiles) in enumerate(segs):
        p = Program(ops, tiles, prog.agent, prog.batch_head + (BATCH_HEAD_US if k > 0 else 0.0), prog.batch_tail, prog.op_gap, prog.vtcm, prog.host_us, prog.notes)
        p.flush_all = getattr(prog, 'flush_all', False); p.prefill = getattr(prog, 'prefill', 0) if k == 0 else 0
        out.append(p)
    return out


class Combined:
    """the timeline of consecutive batches (offsets added); only what the objective / windows read"""
    def __init__(self, rts):
        import copy, types
        from collections import defaultdict
        self.rts = rts; off = 0.0; self.opspan = []; self.t_end = 0.0; descs = []; busy = defaultdict(list); alog = []
        for rt in rts:
            self.opspan += [(op, a + off, z + off) for op, a, z in rt.opspan]
            for d in rt.E.descs:
                c = copy.copy(d)
                for f in ('t_issue', 't_elig', 't_start', 't_done'):
                    v = getattr(c, f, None)
                    if v is not None: setattr(c, f, v + off)
                descs.append(c)
            for th, L in rt.busy.items(): busy[th] += [(a + off, z + off, lab) for a, z, lab in L]
            alog += [(t + off, s) for t, s in rt.agent_log]
            off += rt.t_end
        self.t_end = off; self.busy = busy; self.agent_log = alog
        last = rts[-1]; self.E = types.SimpleNamespace(descs=descs, t=off, hw=last.E.hw, s4=last.E.s4)
        self.hw = last.hw; self.p = last.p; self.ag = last.ag; self.rec = last.rec

    def __getattr__(self, k):       # anything else: the last batch's runtime
        if k == 'rts': raise AttributeError(k)
        return getattr(self.rts[-1], k)


def run(hw, prog, S, record=True):
    bids = getattr(prog, 'batch_ids', None)
    if not bids or len(set(bids)) <= 1:
        rt = S.Runtime(hw, prog, record=record); rt.run(); return rt
    rts = []
    for k, sp in enumerate(split(prog, bids)):
        if k > 0 and getattr(prog, 'batch_cont', False):    # streaming across the boundary: no extra head, the ring holds the next batch's first tiles
            sp.batch_head -= BATCH_HEAD_US; sp.prefill = min(len(sp.tiles), 64)
        rt = S.Runtime(hw, sp, record=record); rt.run(); rts.append(rt)
    return Combined(rts)
