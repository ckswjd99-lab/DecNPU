"""Generator from the executed op list (sched/ms/graph.py build_decode_graph, validated against PROFILE=1 logs by S) of one decode step.

The op list is the authority for what runs; the plan supplies threads, ring size, transfer forms and sync grouping. Every op becomes IR actions:
  gemv: quant (main) -> one ring item per tile row of every weight + a consumer op per item (static round robin), outputs and residual as regions
  fa      : K and V blocks of 64 positions as ring items, consumer ops per block write per-consumer slots of the output region (merged in item order by the next op)
  others  : rms_norm, qk_norm, rope, set_rows, swiglu, get_rows, add, out_norm: one op on the main thread reading the outputs of its dependencies
plus the host handoff (inputs, begin, stop, reply). Activations are single-assignment regions (one per op output), K/V caches per layer.
"""
import json, math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'ms'))
from graph import ModelCfg, build_decode_graph, pad_kv
from ir import Builder, DRAM, VTCM, CELL

UNIT = 128


def cfg_from_plan(plan):
    m = plan['model']
    return ModelCfg(m['name'], m['n_layer'], m['d_model'], m['d_ff'], m['n_head'], m['n_head_kv'], m['head_dim'], m['vocab'],
                    'q4_0', 'q4_0', arch=m['arch'], qk_norm=bool(m.get('qk_norm', False)))


def gen_graph(plan, n_past=255, max_layers=None, ring_bytes=None):
    cfg = cfg_from_plan(plan)
    if max_layers:
        cfg.n_layer = max_layers
    n_kv = pad_kv(n_past + 1)
    ops = build_decode_graph(cfg, n_kv)
    nthr = plan['threads']['n']
    cons = ['c%d' % i for i in range(nthr - 1)]
    main = cons[0]
    v = plan['vtcm']
    reserve = v.get('decode_reserve') or v['ring']
    act_b = 128 * 1024 if plan['kernels']['gemv'] == 'md4' else 0
    ring_units = (ring_bytes or (reserve - 8 * 256 - act_b - (32 * 1024 if plan.get('fuse') else 0))) // UNIT
    B = Builder(cons + ['agent', 'host'], group=plan['stream'].get('sync_group', 8))
    B.host_poll = bool(plan.get('host', {}).get('oppoll', False))
    descf = plan['stream'].get('desc', {})
    D, hd, Hk = cfg.d_model, cfg.head_dim, cfg.n_head_kv
    kvrow = Hk * hd * 2
    nblk = (n_kv + 63) // 64
    B.region('ring', VTCM, ring_units * UNIT)
    B.region('act', VTCM, act_b)
    B.region('inp', DRAM, 4096); B.region('reply', DRAM, CELL)
    B.region('ctl_begin', VTCM, CELL); B.region('ctl_stop', VTCM, CELL)
    B.region('dslot', VTCM, 255 * CELL)
    B.region('W', DRAM, 1); B.external('W', 0, 1)
    for l in range(cfg.n_layer):
        for nm in ('Kc', 'Vc'):
            B.region('%s%d' % (nm, l), DRAM, (n_kv + 1) * kvrow)
            B.external('%s%d' % (nm, l), 0, n_past * kvrow)
    out_bytes = {}

    def outreg(o):
        nm = 'o%d' % o.idx
        size = max(CELL, o.act_out if o.kind != 'gemv' else sum(w.N for w in o.weights) * 4)
        if nm not in B.s.regions:
            B.region(nm, DRAM, size)
            out_bytes[nm] = size
        return nm

    state = {'head': 0, 'k': 0}

    def alloc(units):
        at = state['head']
        if at + units > ring_units:
            at = 0
        state['head'] = at + units
        return at * UNIT

    def form_of(label):
        if label.startswith('lm_head'):
            return descf.get('lm_head', '1d')
        if label.startswith('KV'):
            return '1d'
        return descf.get('fast', '2d-576')

    def item(label, src, nbytes, readers):
        k = state['k']; state['k'] += 1
        units = max(1, math.ceil(nbytes / UNIT))
        off = alloc(units)
        dslot = ('dslot', (k % 255) * CELL, CELL)
        B.dma('agent', '%s#%d|%s' % (label, k, form_of(label)), src, ('ring', off, units * UNIT), extra_writes=[dslot])
        for (th, reads, writes, nm) in readers:
            B.op(th, '%s #%d' % (nm, k), reads=[('ring', off, units * UNIT), dslot] + reads, writes=writes)

    B.op('host', 'host_prepare_inputs', writes=[('inp', 0, 4096)])
    B.op(main, 'dsp_begin', reads=[('inp', 0, 4096)], writes=[('ctl_begin', 0, CELL)])
    B.op('agent', 'agent_start', reads=[('ctl_begin', 0, CELL)])
    for th in cons[1:]:
        B.op(th, 'consumer_start', reads=[('ctl_begin', 0, CELL)])
    B.op(main, 'embed', reads=[('inp', 0, 64)], writes=[('o_embed', 0, D * 4)]) if False else None
    B.region('o_embed', DRAM, D * 4)
    B.op(main, 'embed', reads=[('inp', 0, 64)], writes=[('o_embed', 0, D * 4)])
    prev_x = 'o_embed'

    def dep_reads(o):
        rs = []
        for d in o.deps:
            nm = 'o%d' % d
            if nm in B.s.regions:
                rs.append((nm, 0, B.s.regions[nm].size))
        if not o.deps:
            rs.append((prev_x, 0, B.s.regions[prev_x].size))
        return rs

    for o in ops:
        if o.kind == 'gemv':
            nm = outreg(o)
            reads_in = dep_reads(o)
            main_reads = [r for r in reads_in]
            B.op(main, 'quant ' + o.name, reads=main_reads, writes=[('act', 0, min(o.weights[0].K * 2, act_b))])
            off_out = 0
            for w in o.weights:
                label = o.name if not o.name.endswith('lm_head') else 'lm_head'
                for c in range(w.n_ct):
                    th = cons[c % len(cons)]
                    wr = [(nm, off_out + c * 32 * 4, 32 * 4)]
                    item(label + '.' + w.name, ('W', 0, 1), w.trow_ddr, [(th, [('act', 0, min(w.K * 2, act_b))], wr, 'gemv %s[%d]' % (w.name, c))])
                off_out += w.N * 4
        elif o.kind == 'fa':
            nm = outreg(o)
            L = o.layer
            Kc, Vc = 'Kc%d' % L, 'Vc%d' % L
            q_reg = 'o%d' % o.deps[0]          # rope_q output: the only operand the K/V block consumers need
            q_reads = [(q_reg, 0, B.s.regions[q_reg].size)]
            # K/V blocks cover the positions already in the cache (external, no producer in this step): the DMA stream never waits for this step's
            # set_rows. The new position is consumed from the local set_rows outputs by one extra consumer op (last in item order).
            npos = n_past
            nb = (npos + 63) // 64
            for cache, tag in ((Kc, 'K'), (Vc, 'V')):
                for b in range(nb):
                    lo = b * 64 * kvrow; sz = min(64, npos - b * 64) * kvrow
                    item('KV%s%d.%d' % (tag, L, b), (cache, lo, sz), sz,
                         [(th, q_reads, [(nm, (i * 128) % B.s.regions[nm].size, 128)], 'fa %s%d.%d' % (tag, L, b)) for i, th in enumerate(cons)])
            B.op(main, 'fa newpos', reads=dep_reads(o), writes=[(nm, (len(cons) * 128) % B.s.regions[nm].size, 128)])
        elif o.kind == 'set_rows':
            L = o.layer
            cache = ('Kc%d' if o.name.endswith('_k') else 'Vc%d') % L
            nm = outreg(o)
            B.op(main, o.name, reads=dep_reads(o), writes=[(nm, 0, B.s.regions[nm].size), (cache, n_past * kvrow, kvrow)])
        else:
            nm = outreg(o)
            B.op(main, o.name, reads=dep_reads(o), writes=[(nm, 0, B.s.regions[nm].size)])
        last = 'o%d' % o.idx
        if o.kind in ('rms_norm', 'gemv', 'add', 'out_norm', 'swiglu'):
            prev_x = last
    # FA outputs are produced by the per-consumer slots; the op that follows reads the whole region (dep_reads), which yields the merge dependency
    runs, cur = [], None
    for c in range(ring_units):
        w = B.cell_w.get(('ring', c))
        if w is None:
            cur = None; continue
        if cur is not None and cur[2] == w:
            cur[1] += UNIT
        else:
            cur = [c * UNIT, UNIT, w]; runs.append(cur)
    B.op('agent', 'agent_stop', reads=[('ring', o_, z) for (o_, z, _) in runs], writes=[('ctl_stop', 0, CELL)])
    lastg = ops[-1]
    lg = 'o%d' % lastg.idx
    B.op(main, 'dsp_end', reads=[(lg, 0, B.s.regions[lg].size), ('ctl_stop', 0, CELL)], writes=[('reply', 0, CELL)])
    B.op('host', 'host_read_logits', reads=[('reply', 0, CELL), (lg, 0, B.s.regions[lg].size)])
    s = B.finalize()
    s.meta.update(dict(layers=cfg.n_layer, n_ops=len(ops), n_kv=n_kv, nblk=nblk, ring_units=ring_units, n_items=state['k']))
    return s, ops


if __name__ == '__main__':
    import collections
    plan = json.load(open(sys.argv[1]))
    s, ops = gen_graph(plan, max_layers=int(sys.argv[2]) if len(sys.argv) > 2 else None)
    print(dict(collections.Counter(a.kind for a in s.actions)), s.meta, collections.Counter(o.kind for o in ops))
