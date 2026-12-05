"""Generator: plan file + model dimensions -> the schedule of one Llama decode step (no speculation).

What is derived from the plan: threads (consumers = n - 1 with a dedicated agent), ring size (decode reserve minus the fixed areas),
record table size (stream.tmax), K/V as records of the agent stream (stream.kv = records). What is the model graph: Llama layers
(attn_norm, q/k/v, rope + set_rows, FA over 64-position K/V blocks, o + residual, ffn_norm, gate/up, swiglu, down + residual) and the
output head. Ring items are allocated in stream order with wrap waste, exactly as the agent does (head_unit / ring_units).
The generator only states reads and writes; every wait, signal, flush and invalidate comes from ir.Builder.finalize().
"""
import json, math
from ir import Builder, DRAM, VTCM, CELL

UNIT = 128
TILE_BYTES = 576          # Q4_0 32x32 tile in DDR


def ring_units_from_plan(plan):
    v = plan['vtcm']
    reserve = v.get('decode_reserve') or v['ring']
    act = 128 * 1024 if plan['kernels']['gemv'] == 'md4' else 0
    fuse = 32 * 1024 if plan.get('fuse') else 0
    return (reserve - 8 * 256 - act - fuse) // UNIT, act, fuse


def gen(plan, n_past=255, max_layers=None, stream_only=False, item_limit=None, ring_bytes=None):
    m = plan['model']
    L = max_layers or m['n_layer']
    nthr = plan['threads']['n']
    cons = ['c%d' % i for i in range(nthr - 1)]
    main = cons[0]
    ring_units, act_b, fuse_b = ring_units_from_plan(plan)
    if ring_bytes:
        ring_units = ring_bytes // UNIT
    tmax = plan['stream']['tmax']
    B = Builder(cons + ['agent', 'host'], group=plan['stream'].get('sync_group', 8))
    B.host_poll = bool(plan.get('host', {}).get('oppoll', False))
    d, ff, hd, nh, nkv = m['d_model'], m['d_ff'], m['head_dim'], m['n_head'], m['n_head_kv']
    kvrow = nkv * hd * 2
    n_ctx = n_past + 1
    nblk = (n_ctx + 63) // 64
    # regions
    ring = B.region('ring', VTCM, ring_units * UNIT)
    acta = B.region('act', VTCM, act_b)
    B.region('inp', DRAM, 4096)            # host-written step inputs: token id, position, mask row
    B.region('reply', DRAM, CELL)          # DSP reply flag read by the host
    B.region('ctl_begin', VTCM, CELL)      # main -> consumers/agent: the batch starts
    B.region('ctl_stop', VTCM, CELL)       # agent -> main: every issued DMA has completed, the agent is stopped
    B.region('dslot', VTCM, 255 * CELL)    # the 255 usable descriptors of the agent's DMA chain: slot n % 255 holds DMA n until every consumer observed its completion
    for nm, sz in [('x', d * 4), ('xn', d * 4), ('q', d * 4), ('k', nkv * hd * 4), ('v', nkv * hd * 4), ('qr', d * 4), ('att', d * 4),
                   ('ffg', ff * 4), ('ffu', ff * 4), ('ffh', ff * 4), ('logits', m['vocab'] * 4)]:
        B.region(nm, DRAM, sz)
        if nm not in ('x', 'xn', 'q', 'k', 'v', 'qr', 'att', 'ffg', 'ffu', 'ffh', 'logits'):
            B.external(nm, 0, sz)
    for l in range(L):
        for nm in ('Kc', 'Vc'):
            B.region('%s%d' % (nm, l), DRAM, (n_ctx + 1) * kvrow)
            B.external('%s%d' % (nm, l), 0, n_past * kvrow)      # rows written by earlier steps
        B.region('W%d' % l, DRAM, 1)                              # weights are read-only DRAM, modelled by their content only
        B.external('W%d' % l, 0, 1)
    B.region('Wout', DRAM, 1)
    B.external('Wout', 0, 1)

    state = {'head': 0, 'k': 0, 'items': []}
    tail_items = []                                               # (item index, offset, units) of items in flight, for the report only

    def alloc(units):
        at = state['head']
        if at + units > ring_units:
            at = 0
        state['head'] = at + units
        return at * UNIT

    descf = plan['stream'].get('desc', {})
    def form_of(label):
        if label.startswith('lm_head'):
            return descf.get('lm_head', '1d')
        if label[0] in 'KV' and label[1:2].isdigit():
            return '1d'                      # K/V records of the agent stream are 1-D descriptors
        return descf.get('fast', '2d-576')   # slow (4 KiB-leaf) chunks are 1-D too (SR1D); the chunk map is only known on the device

    def item(label, src, nbytes, readers):
        """one item of the agent stream: DMA src (DRAM range) into a ring slot; the schedule is static, so consumers wait on the DMA completion counter and no record table is published; read by `readers` (thread, extra reads, writes)"""
        if item_limit is not None and state['k'] >= item_limit:
            return
        k = state['k']; state['k'] += 1
        units = max(1, math.ceil(nbytes / UNIT))
        off = alloc(units)
        dslot = ('dslot', (k % 255) * CELL, CELL)
        B.dma('agent', '%s#%d|%s' % (label, k, form_of(label)), src, ('ring', off, units * UNIT), extra_writes=[dslot])
        for (th, reads, writes, nm) in readers:
            B.op(th, '%s #%d' % (nm, k), reads=[('ring', off, units * UNIT), dslot] + reads, writes=writes)
        state['items'].append((k, off, units * UNIT, src))

    def gemv(name, wreg, N, K, in_reg, in_bytes, out_reg, out_bytes):
        ct = N // 32
        rowb = (K // 32) * TILE_BYTES
        if not stream_only:
            B.op(main, 'quant ' + name, reads=[(in_reg, 0, in_bytes)], writes=[('act', 0, min(K * 2, act_b))])
        for c in range(ct):
            th = cons[c % len(cons)]
            if stream_only:
                item(name, (wreg, 0, 1), rowb, [(th, [], [], 'gemv %s[%d]' % (name, c))])
            else:
                item(name, (wreg, 0, 1), rowb, [(th, [('act', 0, min(K * 2, act_b))], [(out_reg, (c * 32 * 4) % out_bytes, 32 * 4)], 'gemv %s[%d]' % (name, c))])

    def nonring(fn, *a, **k):
        if not stream_only:
            return fn(*a, **k)
    nonring(B.op, 'host', 'host_prepare_inputs', writes=[('inp', 0, 4096)])
    nonring(B.op, main, 'dsp_begin', reads=[('inp', 0, 4096)], writes=[('ctl_begin', 0, CELL)])
    nonring(B.op, 'agent', 'agent_start', reads=[('ctl_begin', 0, CELL)])
    for th in cons[1:]:
        nonring(B.op, th, 'consumer_start', reads=[('ctl_begin', 0, CELL)])
    nonring(B.op, main, 'embed', reads=[('inp', 0, 64)], writes=[('x', 0, d * 4)])
    for l in range(L):
        W = 'W%d' % l
        nonring(B.op, main, 'attn_norm', reads=[('x', 0, d * 4)], writes=[('xn', 0, d * 4)])
        gemv('q%d' % l, W, d, d, 'xn', d * 4, 'q', d * 4)
        gemv('k%d' % l, W, nkv * hd, d, 'xn', d * 4, 'k', nkv * hd * 4)
        gemv('v%d' % l, W, nkv * hd, d, 'xn', d * 4, 'v', nkv * hd * 4)
        Kc, Vc = 'Kc%d' % l, 'Vc%d' % l
        nonring(B.op, main, 'rope+set_rows', reads=[('q', 0, d * 4), ('k', 0, nkv * hd * 4), ('v', 0, nkv * hd * 4), ('inp', 64, 1024)],
             writes=[('qr', 0, d * 4), (Kc, n_past * kvrow, kvrow), (Vc, n_past * kvrow, kvrow)])
        # K/V blocks as records of the stream; the FA threads read every block
        fa_reads = [('qr', 0, d * 4)]
        for cache, tag in ((Kc, 'K'), (Vc, 'V')):
            for b in range(nblk):
                lo = b * 64 * kvrow; sz = min(64, n_ctx - b * 64) * kvrow
                item('%s%d.%d' % (tag, l, b), (cache, lo, sz), sz,
                     [(th, [], [('att', (i * 128) % (d * 4), 128)], 'fa %s%d.%d' % (tag, l, b)) for i, th in enumerate(cons)])
        gemv('o%d' % l, W, d, d, 'att', d * 4, 'x', d * 4)
        nonring(B.op, main, 'ffn_norm', reads=[('x', 0, d * 4)], writes=[('xn', 0, d * 4)])
        gemv('gate%d' % l, W, ff, d, 'xn', d * 4, 'ffg', ff * 4)
        gemv('up%d' % l, W, ff, d, 'xn', d * 4, 'ffu', ff * 4)
        nonring(B.op, main, 'swiglu', reads=[('ffg', 0, ff * 4), ('ffu', 0, ff * 4)], writes=[('ffh', 0, ff * 4)])
        gemv('down%d' % l, W, d, ff, 'ffh', ff * 4, 'x', d * 4)
    nonring(B.op, main, 'out_norm', reads=[('x', 0, d * 4)], writes=[('xn', 0, d * 4)])
    gemv('lm_head', 'Wout', m['vocab'], d, 'xn', d * 4, 'logits', m['vocab'] * 4)
    if not stream_only:
        runs, cur = [], None                                       # ring ranges whose current content is a DMA: the agent has stopped only when all of them completed
        for c in range(ring_units):
            w = B.cell_w.get(('ring', c))
            if w is None:
                cur = None
                continue
            if cur is not None and cur[2] == w:
                cur[1] += UNIT
            else:
                cur = [c * UNIT, UNIT, w]
                runs.append(cur)
        B.op('agent', 'agent_stop', reads=[('ring', o, z) for (o, z, _) in runs], writes=[('ctl_stop', 0, CELL)])
        B.op(main, 'dsp_end', reads=[('logits', 0, m['vocab'] * 4), ('ctl_stop', 0, CELL)], writes=[('reply', 0, CELL)])
        B.op('host', 'host_read_logits', reads=[('reply', 0, CELL), ('logits', 0, m['vocab'] * 4)])
    s = B.finalize()
    s.meta.update(dict(layers=L, ring_units=ring_units, n_items=state['k'], threads=cons + ['agent'], nblk=nblk))
    return s


if __name__ == '__main__':
    import sys, collections
    plan = json.load(open(sys.argv[1]))
    s = gen(plan, max_layers=int(sys.argv[2]) if len(sys.argv) > 2 else None)
    c = collections.Counter(a.kind for a in s.actions)
    print(dict(c), s.meta)
