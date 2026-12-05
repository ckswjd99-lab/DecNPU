"""Schedule generator for one real decode step: the executed op list (sched/ms/graph.py build_decode_graph) -> IR.

Threads: host, main (the DSP op-loop thread: local ops and the fork/join of the op jobs), w0..w4 (work-queue workers that run the GEMV tile and
FA block consumers), agent (owner of the weight/KV DMA chain). Token families: 'c' = explicit software counter (agent <-> workers, begin / stop / end),
'j' = fork/join or message edge realized by work_queue_run / dspqueue (not exported).

Stream order (the generator is the authority): per layer the tile rows of the qkv GEMV, the K/V blocks of the FA, the last tile row of the qkv, then wo, gate_up and
down in op order. The window rows exist before this step, so the K/V DMAs never wait for this step's SET_ROWS; they sit directly before the last qkv tile so that the
join of the qkv GEMV (every worker consumed the last tile, and DMAs complete in order) implies their completion before SET_ROWS writes the cache (WAR, no extra wait).
Ring lifetime (derived with the timed IR): the ring is a FIFO, the K/V blocks are released only when the FA ends (after rope, SET_ROWS and the
fix-up chain), so they pin the ring head for that time and the agent can run ahead of them by one ring (about 100 us of stream). With the blocks in front of the qkv tiles (the
old order) the pin lasted from the landing of the qkv tiles to the end of the FA, longer than the run-ahead, and the chain drained twice per layer (about 21 us per layer,
0.34 ms per step); a block at the end of the qkv op that follows SET_ROWS in program order would make the agent wait for the main thread instead (RAW).
The row SET_ROWS writes in this step is not in the DMAed window yet: a fix-up copy per block (DMA on w0's chain from the cache row after SET_ROWS, flushed) patches the
slot before any consumer reads it. A fix-up is a no-op at run time for the blocks that do not hold the row.
"""
import plan_threads as PT
import json, math, os, sys
import stream_order
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'ms'))
from graph import ModelCfg, build_decode_graph, pad_kv
from ir import Builder, DRAM, VTCM, CELL
from gen_graph import cfg_from_plan

UNIT = 128


STATIC_CLASSES = ('gamma', 'rope_ff')   # norm gammas (RMS_NORM_MUL src 1), rope frequency factors (ROPE src 2, one tensor for every rope)


def static_placement(plan):
    """plan stream.static {class: stream | resident}: absent key = the legacy side reads ('side'); with the key an absent class is stream, rope_ff may be resident"""
    st = (plan.get('stream') or {}).get('static')
    if st is None:
        return {c: 'side' for c in STATIC_CLASSES}
    bad = [k for k in st if k not in STATIC_CLASSES or st[k] not in ('stream', 'resident')]
    if bad or st.get('gamma') == 'resident' or st.get('rope_ff') == 'stream':
        raise SystemExit('gen_step: stream.static %r: supported here are gamma = stream, rope_ff = resident' % (st,))
    return {'gamma': 'stream', 'rope_ff': st.get('rope_ff', 'resident')}


def n_workers(plan):
    """consumer threads of the schedule: the HVX contexts minus the dedicated agent; with threads.agentx the agent is an extra HVX-less scalar thread, so every HVX context consumes (v75: 4 contexts, 4 workers)"""
    return PT.consumers(plan)   # one rule for both families (plan_threads.py)


def gen_step(plan, max_layers=None, ring_bytes=None, agent_plan=None, nsteps=1):
    cfg = cfg_from_plan(plan)
    if max_layers:
        cfg.n_layer = max_layers
    n_kv = plan['n_kv']
    ops = build_decode_graph(cfg, n_kv)
    nw = PT.consumers(plan)
    ap = (plan.get('sched') or {}) if agent_plan is None else agent_plan
    agent_lag = ap.get('agent_lag', 8); agent_n = ap.get('agent_tiles', [])
    pending = []   # agent consume ops waiting for their lag: (item, name, reads, writes)
    W = ['w%d' % i for i in range(nw)]
    Ws = set(W)
    reserve = plan['vtcm'].get('decode_reserve') or plan['vtcm']['ring']
    # stream.act_huge (any non-qwen35 arch: MDQ35 bit 5 = md_f2 ACTHUGE): the DSP carves a 384 KiB md4 activation area and an 80 KiB fuse area (memdec.h MD_PF_ACT_HUGE / MD_PF_FUSE_HUGE)
    # instead of 128 / 32 KiB; the table's ring must shrink by the difference or the step bind refuses the batch (md_ss_check reason 5; geom_check.py repeats the DSP's computation)
    huge = bool(plan['stream'].get('act_huge')) and plan['model'].get('arch') != 'qwen35'
    act_b = (384 if huge else 128) * 1024 if plan['kernels']['gemv'] == 'md4' else 0
    fuse_b = (80 if huge else 32) * 1024 if plan.get('fuse') else 0
    # private input slots I[v mod 2] (plan step.varm): two slots in VTCM below the ring, each holding the patched inputs of the armed step (token embedding row, position
    # K/V index tensors, mask), every tensor 128-B aligned; the DSP checks the sum over the real tensor table against this size (fatal on a difference)
    islot_one = 0
    if (plan.get('step') or {}).get('varm'):
        mask_rows = 1                                   # the decode mask input is one f16 row of n_kv (device-verified: the patched inputs sum to 9088 B = 8192 + 128 + 2 x 128 + 512)
        al = lambda x: (x + 127) // 128 * 128
        islot_one = al(cfg.d_model * 4) + al(4) + 2 * al(8) + al(n_kv * mask_rows * 2)
    islot_b = 2 * islot_one
    sink_b = 4096 if plan['stream'].get('prewalk') else 0   # stream.prewalk: 4 KiB sink of the translation probes, taken from the reserve like the other areas
    arena = int(plan['vtcm'].get('arena', 0))           # arena of the step-internal intermediates, taken from the ring (memdec.c ar_area)
    if arena % 4096 or arena < 0:
        raise SystemExit('gen_step: vtcm.arena must be a multiple of 4096 bytes')
    SP = static_placement(plan)   # norm gammas in the stream placement (agent-chain items next to their consumer), rope factors resident (vtcm.static)
    static_b = int(plan['vtcm'].get('static', 0))
    if (SP['rope_ff'] == 'resident') != (static_b > 0) or static_b % 4096 or static_b < 0:
        raise SystemExit('gen_step: vtcm.static (multiple of 4096 B) is required exactly when a class is resident (stream.static rope_ff resident)')
    cur_b = 6144 if (plan.get('kernels') or {}).get('fa_cur') == 'on' else 0   # 1.1: VTCM copy of the current K / V row (2 x 2 KiB) kept by the SET_ROWS workers for the FACUR merge, taken from the ring (memdec.c cu_area)
    ring_units = (ring_bytes or (reserve - 8 * 256 - act_b - fuse_b - islot_b - sink_b - arena - cur_b - static_b)) // UNIT
    kv_rel = ap.get('kv_release', 'prog')   # MODEL ONLY (host timed IR, never exported): prog = the cells of a block come back as the FA passes it (what the program says); fa_end = all cells of a layer come back when the FA op has ended;
    assert kv_rel in ('prog', 'fa_end') or kv_rel.startswith('chunk:'), 'sched.kv_release: prog | fa_end | chunk:N'   # chunk:N = in groups of N blocks (fa_end = one group); the pessimistic brackets
    kv_S = ap.get('kv_slots', 0)      # sched.kv_slots: K/V pairs of the FA that live in a FIFO of their own (just-in-time K/V blocks); 0 = the blocks share the weight FIFO (bulk)
    fx_ = ap.get('fa_fixup') or 'batch'   # placement of w0's fix-ups of a resident layer: batch | interleave (= lookahead 0) | lookahead:K (K = 0..6)
    fa_look = None if fx_ == 'batch' else (0 if fx_ == 'interleave' else int(fx_.split(':')[1]) if fx_.startswith('lookahead:') else None)
    assert fx_ == 'batch' or fa_look is not None, 'sched.fa_fixup: batch | interleave | lookahead:K'
    assert fa_look is None or 0 <= fa_look <= 6, 'sched.fa_fixup lookahead K must be 0..6'
    kv_order = ap.get('kv_order') or ('after' if ap.get('kv_after') else 'last')   # sched.kv_order: after = kv_after, last = K/V before the last qkv tile, raw = program order (below)
    assert kv_order in ('after', 'last', 'raw'), 'sched.kv_order: after | last | raw'
    assert not (ap.get('kv_after') and kv_order != 'after'), 'sched.kv_after and sched.kv_order disagree'
    kv_raw = kv_order == 'raw'   # raw: the K/V blocks are issued at the FA op (behind rope and SET_ROWS in program order): the agent waits for SET_ROWS (RAW on the cache), the DMA reads the live cache, no fix-up
    kv_after = kv_order == 'after'   # sched.kv_after: the K/V blocks follow ALL qkv tile rows in the stream (consumer-time order); the main DMA reads the pre-step content ('Kb' alias), the fix-up repairs the new row
    kv_Q = ap.get('kv_pace', 8)       # sched.kv_pace: weight tile rows of the following op between two K/V pairs of the stream
    n_kv_ = plan['n_kv']
    nblk_ = (n_kv_ + 63) // 64
    kv_units = kv_S * 2 * (64 * cfg.n_head_kv * cfg.head_dim * 2) // UNIT if kv_S else 0
    kv_pair_units = 2 * (64 * cfg.n_head_kv * cfg.head_dim * 2) // UNIT
    ring_a = ring_units - kv_units    # cells of the weight FIFO; the K/V FIFO takes the last kv_units cells
    fa_cur = plan.get('kernels', {}).get('fa_cur') == 'on'   # plan kernels.fa_cur: the FA attends over the cached rows with the cell of the current token masked and merges that token's own K/V row last (runtime reads it from the cache row
    # written by SET_ROWS before the FA op): the K/V blocks are never repaired, the table has no FIXUP / fixwait and no worker waits for w0 (the checker accepts the stale alias / cache copy for the FA block consumers: meta fa_cur)
    assert not fa_cur or (ap.get('fa_fixup') in (None, 'batch') and not plan.get('kernels', {}).get('fa_early')), 'kernels.fa_cur: no sched.fa_fixup / kernels.fa_early (the table has no fix-up)'
    fa_early = bool(plan.get('kernels', {}).get('fa_early'))   # plan kernels.fa_early: rope_k and the two SET_ROWS of a layer run inside the FA job on the main thread (= worker w0), the workers start after rope_q
    fu_ = set(plan.get('fuse') or ())
    AT = bool(fu_ & {'att', 'attf_arena'}) and not cfg.qk_norm   # option 3: RoPE q / k and SET_ROWS K / V of a layer in one dispatch at SET_ROWS V (md_attf_decide code 4, llama arch)
    if AT and ('attf_arena' in fu_) != bool(int(plan['vtcm'].get('arena', 0))):
        raise SystemExit('gen_step: fuse attf_arena is the ATTF on the arena (needs vtcm.arena); without an arena the key is fuse att')
    if AT: assert not fa_early, 'fuse att / attf_arena and kernels.fa_early both move rope_k / SET_ROWS'
    attf = {}
    if fa_early: assert nw == 5 and plan['kernels'].get('fa') == 'bo' and not cfg.qk_norm, 'kernels.fa_early: llama-arch decode FA on 5 consumers (rope_q, rope_k, set_rows_k, set_rows_v, fa)'
    B = Builder(['main'] + W + ['agent', 'host'], group=plan['stream'].get('sync_group', 8))
    B.host_poll = bool(plan.get('host', {}).get('oppoll', False))
    B.fam = lambda p, c: 'j' if ('host' in (p, c)) or (p == 'main' and c in Ws) or (c == 'main' and p in Ws) else 'c'
    descf = plan['stream'].get('desc', {})
    D, hd, Hk = cfg.d_model, cfg.head_dim, cfg.n_head_kv
    kvrow = Hk * hd * 2
    blk_rows = 64
    nblk = (n_kv + blk_rows - 1) // blk_rows
    blkb = blk_rows * kvrow
    B.region('ring', VTCM, ring_units * UNIT)
    B.region('act', VTCM, act_b)
    B.region('inp', DRAM, 4096); B.region('reply', DRAM, CELL)
    for si_ in range(nsteps):
        B.region('ctl_begin%d' % si_, VTCM, CELL); B.region('ctl_stop%d' % si_, VTCM, CELL)
    B.region('dslot', VTCM, 4096 * CELL)
    B.region('W', DRAM, 1); B.external('W', 0, 1)
    for l in range(cfg.n_layer):
        for nm in ('Kc', 'Vc') + (('Kb', 'Vb') if kv_after else ()):
            B.region('%s%d' % (nm, l), DRAM, nblk * blkb)
            B.external('%s%d' % (nm, l), 0, nblk * blkb)
    B.region('o_embed', DRAM, D * 4)
    state = {'head': 0, 'kvhead': 0, 'k': 0, 'id': 0, 'g': 0, 'gk': 0, 'si': 0}   # k = issue index in the stream, id = item name (consecutive per planned op)
    xcont = nsteps > 1                 # plan stream.xcont: the agent issues the first P items of the next step at the tail of this one (no agent_stop: the stream continues)
    proto = []          # item sequence of step 0 in issue order: (label, src, nbytes, g)
    protoid = []        # issue index -> item id
    pref = {}           # issue index -> issued item (tuple) of the next step's prefetched head
    P = [0]
    items = {}          # item id -> dict(off, bytes, form, g); a list after step 0
    dma_aid = {}        # item id -> action id of its DMA in the current step (the writer an FA block must see in its ring cells)

    def outreg(o):
        nm = 'o%d' % o.idx
        if nm not in B.s.regions:
            size = max(CELL, sum(w.N for w in o.weights) * 4 if o.kind == 'gemv' else o.act_out)
            B.region(nm, DRAM, size)
        return nm

    def alloc(units, kv=False):
        if kv and kv_S:   # K/V pairs: kv_S - 1 pairs rotate in a FIFO in the cells after the weight FIFO, the pair of the last block (read last by the FA) has its own cells at the end
            if kv in ('lastK', 'lastV'):
                at = ring_units - (2 if kv == 'lastK' else 1) * units
                return at * UNIT
            at = state['kvhead']
            if at + units > ring_units - kv_pair_units: at = ring_a
            state['kvhead'] = at + units
            return at * UNIT
        at = state['head']
        if at + units > ring_a:
            at = 0
        state['head'] = at + units
        return at * UNIT

    def form_of(label, nbytes):
        if label.startswith('lm_head'):
            return descf.get('lm_head', '1d')
        if label.startswith('KV') or label.startswith('st.'):
            return '1d'
        return descf.get('fast', '2d-576') if nbytes % 576 == 0 else '1d'

    def raw_dma(k, ident, label, src, nbytes, g):
        units = max(1, math.ceil(nbytes / UNIT))
        off = alloc(units, (('lastK' if label.startswith('KVK') else 'lastV') if label.split('.')[-1] == str(nblk - 1) else True) if label.startswith('KV') else False)
        ds = ('dslot', (state['gk'] % 4096) * CELL, CELL); state['gk'] += 1
        form = form_of(label, nbytes)
        B.dma('agent', '%s #%d|%s' % (label, ident, form), src, ('ring', off, units * UNIT), extra_writes=[ds])
        dma_aid[ident] = len(B.s.actions) - 1
        it = dict(off=off // UNIT, bytes=nbytes, form=form, g=g, kv=label.startswith('KV'))
        if state['si'] == 0 and len(proto) == k:
            assert ident not in items
            items[ident] = it; proto.append((label, src, nbytes, g)); protoid.append(ident)
        else:
            assert protoid[k] == ident and items[ident] == it and proto[k] == (label, src, nbytes, g), 'step %d item %d differs from step 0' % (state['si'], k)
        return ident, off, units * UNIT, ds

    def dma_item(label, src, nbytes, g, ident):
        k = state['k']; state['k'] += 1
        state['last_k'] = k
        if k in pref:
            r = pref.pop(k)
            assert proto[k] == (label, src, nbytes, g) and protoid[k] == ident, 'prefetched item %d is not the first-step item' % k
            return r
        return raw_dma(k, ident, label, src, nbytes, g)

    def flush_agent(force=False):
        while pending and (force or pending[0][0] <= state['k'] - 1 - agent_lag):   # lag counted in issue indexes
            _, nm_, rd_, wr_ = pending.pop(0)
            B.op('agent', nm_, reads=rd_, writes=wr_)

    kv_due = {}         # layer -> (stream position in the tile sequence, id base): K/V groups waiting for their sorted position (stream_order.py)
    pred = stream_order.fa_pred(ops); pred_layer = {id(o): L for L, o in pred.items()}
    fa_layers = [o.layer for o in ops if o.kind == 'fa']
    kv_pos = None
    if not kv_raw and not kv_S:
        kv_pos = ap.get('kv_pos') or stream_order.derive_positions(plan, max_layers)   # consumer-time sort of the first pass (stream_order.py)
        assert len(kv_pos) == len(fa_layers), 'one sorted position per FA'
    kv_shift = 1 if kv_order == 'last' else 0   # pin: the last position whose completion the join of the op before SET_ROWS implies
    writer_regions = set(); repaired_items = set()
    def flush_kv(n):
        for L_ in [L_ for L_, (p_, _) in kv_due.items() if p_ <= n]:
            issue_kv(L_, kv_due.pop(L_)[1])

    kv_before_last = not kv_raw   # K/V blocks of FA(L) sit in the stream directly before the last tile row of the layer's qkv (see the module docstring)
    gops0 = None
    for si in range(nsteps):
        B.cur_step = si; state['si'] = si; state['k'] = 0; state['id'] = 0; state['nt'] = 0; kv_due.clear()
        if si == 0: state['head'] = 0; state['kvhead'] = ring_a
        B.op('host', 'host_prepare_inputs', writes=[('inp', 0, 4096)])
        B.op('main', 'dsp_begin', reads=[('inp', 0, 4096)], writes=[('ctl_begin%d' % si, 0, CELL)])
        B.op('agent', 'agent_start', reads=[('ctl_begin%d' % si, 0, CELL)])
        B.op('main', 'embed', reads=[('inp', 0, 64)], writes=[('o_embed', 0, D * 4)])
        prev_x = 'o_embed'
        gops = []
        kv_slots = {}       # layer -> list of (K item, V item, K slot, V slot, dsK, dsV)
        kv_gidx = {}
        pre_t = {}
        kvp = {}; kv_first = {}; kv_later = {}   # just-in-time K/V: pairs issued so far, ids, pairs still to issue (per layer)
        kv_defer = {}       # streaming K/V (the layer's K/V exceeds the ring): layer -> [pairs not issued yet, in stream order]; kv_ovl[layer][b] = last earlier pair whose ring cells pair b overwrites (-1: none)
        kv_ovl = {}

        def kv_pair(L, b, first):
            sK, sV = ('Kb%d', 'Vb%d') if kv_after else ('Kc%d', 'Vc%d')
            kk = dma_item('KVK%d.%d' % (L, b), (sK % L, b * blkb, blkb), blkb, 0, first + 2 * b)
            vk = dma_item('KVV%d.%d' % (L, b), (sV % L, b * blkb, blkb), blkb, 0, first + 2 * b + 1)
            kvp[L][b] = (kk, vk)

        def kv_probe():
            """Ring layout of one layer's K/V pairs as the sequential allocator will give it (from the current head): per pair the last EARLIER pair whose cells it overwrites. Pair b with kv_ovl >= 0 cannot be
            resident together with the pairs before it: it is issued (streamed) only after the FA has consumed pair kv_ovl[b], i.e. in the trace after that block."""
            head = state['head']; ivs = []; ovl = []
            u = max(1, math.ceil(blkb / UNIT))
            for b in range(nblk):
                pair = []
                for _ in range(2):
                    at = head
                    if at + u > ring_a: at = 0
                    head = at + u
                    pair.append((at, at + u))
                o = -1
                for c, pc in enumerate(ivs):
                    if any(lo < hi2 and lo2 < hi for (lo, hi) in pair for (lo2, hi2) in pc): o = c
                ovl.append(o); ivs.append(pair)
            return ovl

        def issue_kv(L, idbase=None):
            # the ids of the FA's blocks are consecutive (K0, V0, K1, V1, ...); idbase is reserved by the caller when the blocks are issued inside the qkv op.
            # bulk (kv_S = 0): all pairs now. just-in-time (kv_S > 0): the pair of the last block (the one that holds this step's row: its completion must be implied by the qkv join,
            # SET_ROWS writes it) and the first kv_S - 1 pairs now, the others later (kv_later), paced by the weight tiles of the next op.
            if L in kv_slots or L in kv_defer:
                return
            first = state['id'] if idbase is None else idbase
            if idbase is None: state['id'] += 2 * nblk
            kvp[L] = [None] * nblk; kv_first[L] = first
            order = list(range(nblk))
            if kv_S and kv_S < nblk:
                order = [nblk - 1] + list(range(kv_S - 1))
                kv_later[L] = list(range(kv_S - 1, nblk - 1))
            if not kv_S:
                ovl = kv_probe()
                if any(o >= 0 for o in ovl):   # the layer's K/V does not fit the ring: the first pairs are resident, the others stream behind the FA (see the module docstring)
                    assert kv_after, 'the K/V of a layer exceeds the ring (n_kv %d): only the sched.kv_after order can stream it' % n_kv
                    res = next(b for b in range(nblk) if ovl[b] >= 0)
                    assert res > 0, 'ring smaller than one K/V pair'
                    order = list(range(res)); kv_defer[L] = list(range(res, nblk)); kv_ovl[L] = ovl
            for b in order: kv_pair(L, b, first)
            kv_gidx[L] = (first, 2 * nblk)
            if not kv_later.get(L) and L not in kv_defer: finish_kv(L)

        def finish_kv(L):
            kv_slots[L] = [kvp[L][b] for b in range(nblk)]
            kv_gidx[L] = (kv_first[L], 2 * nblk)

        def dep_reads(o):
            rs = []
            for d in o.deps:
                nm = 'o%d' % d
                if nm in B.s.regions:
                    rs.append((nm, 0, B.s.regions[nm].size))
            if not o.deps:
                rs.append((prev_x, 0, B.s.regions[prev_x].size))
            return rs

        xr = {}   # consumer op index -> ring reads of the static rows it consumes (main thread)
        stat_l = []
        fold_norm = 'norm' in (plan.get('fuse') or [])
        for o in ops:
            nm = outreg(o)
            if SP['gamma'] == 'stream' and o.kind in ('rms_norm', 'out_norm'):
                # the gamma row of this norm is an agent-chain item issued here, i.e. before the first tile of the GEMV that folds it (attn / ffn norm, plan fuse norm) or before the
                # unfolded output norm; its consumer reads it in the ring (folded: the GEMV prologue = the quant action; unfolded: the norm op)
                cons = o.idx + 1 if (fold_norm and o.kind == 'rms_norm') else o.idx
                ident = state['id']; state['id'] += 1
                k_, off_, sz_, ds_ = dma_item('st.%d' % o.idx, ('W', 0, 1), cfg.d_model * 4, len(gops), ident)
                xr.setdefault(cons, []).extend([('ring', off_, sz_), ds_])
                stat_l.append((ident, o.idx, cons))
            if o.kind == 'gemv':
                g = len(gops)
                first = state['id']
                ntile_op = sum(x.n_ct for x in o.weights)
                kv_layer = pred_layer.get(id(o))
                kv_in_op = kv_before_last and kv_layer is not None and kv_layer not in kv_slots
                state['id'] += ntile_op + (2 * nblk if kv_in_op else 0)   # ids of the op: its tiles, then the K/V blocks of the layer's FA
                if kv_in_op and kv_pos is not None:
                    pos_ = kv_pos[fa_layers.index(kv_layer)] - kv_shift
                    assert state['nt'] <= pos_ <= state['nt'] + ntile_op, 'sorted position %d of the K/V group is outside the window [%d, %d] of the op before the FA' % (pos_, state['nt'], state['nt'] + ntile_op)
                    kv_due[kv_layer] = (pos_, first + ntile_op)
                elif kv_in_op and kv_S:
                    kv_due[kv_layer] = (state['nt'] + (ntile_op - 1 if not kv_after else ntile_op), first + ntile_op)
                B.op('main', 'quant ' + o.name, reads=dep_reads(o) + xr.pop(o.idx, []), writes=[('act', 0, min(o.weights[0].K * 2, act_b))])
                t = 0
                off_out = 0
                for w in o.weights:
                    label = 'lm_head' if o.name.endswith('lm_head') else o.name
                    ntile = sum(x.n_ct for x in o.weights)
                    shr = (ap.get('agent_share') or {}).get(o.cls)    # [num, den]: the agent's share of the op class (scheduler output, see derive_sched.py)
                    na = (ntile * shr[0] // shr[1]) if shr else (agent_n[g] if g < len(agent_n) else 0)
                    for c in range(w.n_ct):
                        flush_kv(state['nt'])
                        is_ag = na and ((t + 1) * na // ntile > t * na // ntile)   # even spread of the agent's tiles over the op
                        th = 'agent' if is_ag else W[(t - (t + 1) * na // ntile if na else t) % nw]; t += 1
                        if (first + t - 1) in pre_t:
                            k, off, sz, ds = pre_t.pop(first + t - 1); kq = state['k'] - 1
                        else:
                            k, off, sz, ds = dma_item(label + '.' + w.name, ('W', 0, 1), w.trow_ddr, g, first + t - 1)
                            kq = state['last_k']
                        state['nt'] += 1
                        rd = [('ring', off, sz), ds, ('act', 0, min(w.K * 2, act_b))]; wr = [(nm, off_out + c * 128, 128)]
                        if is_ag: pending.append((kq, 'gemv %s[%d] #%d @%d' % (w.name, c, k, g), rd, wr))
                        else: B.op(th, 'gemv %s[%d] #%d @%d' % (w.name, c, k, g), reads=rd, writes=wr)
                        flush_agent()
                    off_out += w.N * 4
                flush_agent(force=True)   # the tiles of the agent finish inside their op (the op's join waits for them)
                flush_kv(state['nt'])
                if kv_in_op and kv_later.get(kv_layer):
                    # just-in-time K/V: the DMAs of the next GEMV (wo) are issued now, a K/V pair after every kv_Q tile rows, so that the pairs reach the K/V FIFO
                    # in the order of the FA blocks while the weight FIFO keeps filling (the FA, which precedes wo in the op order, reads the pairs)
                    nxt = next(x for x in ops[ops.index(o) + 1:] if x.kind == 'gemv')
                    nfirst = state['id']; ng = len(gops) + 1; cnt = 0; tcount = 0
                    for w2 in nxt.weights:
                        for c2 in range(w2.n_ct):
                            if cnt % kv_Q == 0 and kv_later[kv_layer]:
                                kv_pair(kv_layer, kv_later[kv_layer].pop(0), kv_first[kv_layer])
                            tid = nfirst + tcount; tcount += 1; cnt += 1
                            pre_t[tid] = dma_item(nxt.name + '.' + w2.name, ('W', 0, 1), w2.trow_ddr, ng, tid)
                    while kv_later[kv_layer]: kv_pair(kv_layer, kv_later[kv_layer].pop(0), kv_first[kv_layer])
                    finish_kv(kv_layer)
                gops.append(dict(kind='gemv', first=first, n=ntile_op, name=o.name, K=o.weights[0].K, nws=[w.n_ct for w in o.weights]))
            elif o.kind == 'fa':
                L = o.layer
                issue_kv(L)
                g = len(gops)
                gops.append(dict(kind='fa', layer=L, first=kv_gidx[L][0], n=kv_gidx[L][1], name='fa%d' % L))
                q_reg = 'o%d' % o.deps[0]
                def fa_check(b, kvpair):
                    (kk, ko, ksz, kds), (vk, vo, vsz, vds) = kvpair
                    for item, off_, sz_ in ((kk, ko, ksz), (vk, vo, vsz)):   # the FA must read the content of its own DMA: a later K/V DMA that reuses the cells before this block has been traced would silently replace it
                        for c_ in range(off_ // CELL, (off_ + sz_ + CELL - 1) // CELL):
                            assert B.cell_w.get(('ring', c_)) == dma_aid[item], 'K/V item %d of layer %d: ring cell %d was overwritten by a later DMA before the FA block (ring too small for the stream order)' % (item, L, c_)

                rel_n = 0 if kv_rel == 'prog' else (nblk if kv_rel == 'fa_end' else int(kv_rel.split(':')[1]))
                rel_from = [0]

                def fa_block(b, kvpair):
                    (kk, ko, ksz, kds), (vk, vo, vsz, vds) = kvpair
                    for i, th in enumerate(W):
                        B.op(th, 'fa b%d #%d #%d @%d' % (b, kk, vk, g), reads=[('ring', ko, ksz), ('ring', vo, vsz), kds, vds, ('fk', 0, CELL) if fa_early else (q_reg, 0, B.s.regions[q_reg].size)] + ([('Kc%d' % L, 0, B.s.regions['Kc%d' % L].size), ('Vc%d' % L, 0, B.s.regions['Vc%d' % L].size)] if fa_cur else []),
                             writes=[(nm, (i * 128) % B.s.regions[nm].size, 128)])
                    if rel_n and ((b + 1) % rel_n == 0 or b == nblk - 1):   # model: one release point after a group of blocks (an op of w0 that reads the group's cells; the next writer of the cells waits for it)
                        rd = []
                        for c_ in range(rel_from[0], b + 1):
                            (_, ko_, ksz_, _), (_, vo_, vsz_, _) = kvp[L][c_] if L in kv_defer else kv_slots[L][c_]
                            rd += [('ring', ko_, ksz_), ('ring', vo_, vsz_)]
                        B.op('w0', 'fa_end', reads=rd, writes=[]); rel_from[0] = b + 1

                def fa_fixup(b, kvpair):
                    (kk, ko, ksz, kds), (vk, vo, vsz, vds) = kvpair
                    if fa_cur:
                        repaired_items.update((kk, vk)); return   # FACUR: no repair; the items count as safe for the step-head prefetch limit (the FA ignores the cell of the current token)
                    if kv_raw: return   # raw: the DMA already read the new row, no fix-up
                    for cache, tag, off, sz, ds, item in (('Kc%d' % L, 'K', ko, ksz, kds, kk), ('Vc%d' % L, 'V', vo, vsz, vds, vk)):
                        B.dma('w0', 'fix %s%d.%d #%d @%d' % (tag, L, b, item, g), (cache, b * blkb, blkb), ('ring', off, sz)); repaired_items.add(item)
                        B.op('w0', 'fixwait %s%d.%d' % (tag, L, b), reads=[('ring', off, sz)], writes=[('ring', off, sz)], role='retire')   # poll + pop of the fix-up descriptor (md_fa_ss_fixup, rule C7)

                if L in kv_defer:
                    # streaming K/V: pair b is fixed up and consumed in turn, and the pairs that reuse its cells are issued behind it (in the trace, hence in the agent's program order and behind
                    # the consumption of the pair they overwrite); w0's fix-up of block b needs only the landing of block b, not of the whole window
                    pend = list(kv_defer[L])
                    rel_end = (lambda c: c) if not rel_n else (lambda c: min(nblk - 1, (c // rel_n + 1) * rel_n - 1))   # model release points: a pair can be issued after the release point that covers the pair it overwrites
                    for b in range(nblk):
                        while pend and rel_end(kv_ovl[L][pend[0]]) < b:
                            kv_pair(L, pend.pop(0), kv_first[L])
                        if kvp[L][b] is None:
                            raise RuntimeError('layer %d: K/V pair %d cannot be streamed under the release model %s (the ring is full until the FA is past pair %d)' % (L, b, kv_rel, kv_ovl[L][b]))
                        fa_check(b, kvp[L][b]); fa_fixup(b, kvp[L][b]); fa_block(b, kvp[L][b])
                    assert not pend
                    finish_kv(L); del kv_defer[L]
                else:
                    sl = kv_slots[L]
                    for b, kvpair in enumerate(sl): fa_check(b, kvpair)
                    if fa_look is not None:   # w0 fixes block b + K up before it runs its own block b (K = 0: directly before it, as in the streaming layers): its own blocks start when pair K has landed, not when the whole window has, and the other workers
                        # may run up to K blocks ahead of w0 (K = 0 couples every block of every worker to w0's pace)
                        for b in range(min(fa_look, len(sl))): fa_fixup(b, sl[b])
                        for b, kvpair in enumerate(sl):
                            if b + fa_look < len(sl): fa_fixup(b + fa_look, sl[b + fa_look])
                            fa_block(b, kvpair)
                    else:                                    # default: all fix-ups of the layer first (the tables of every measured plan)
                        for b, kvpair in enumerate(sl): fa_fixup(b, kvpair)
                        for b, kvpair in enumerate(sl): fa_block(b, kvpair)
            elif AT and o.kind in ('rope', 'set_rows'):                  # option 3: the group's accesses, one main action at SET_ROWS V
                if o.kind == 'rope' and o.name.endswith('.rope_q'):
                    at_g = dict(ops=[], r=[], w=[])
                at_g['ops'].append(o.idx)
                wn = {w_[0] for w_ in at_g['w']}
                at_g['r'] += [r_ for r_ in dep_reads(o) + xr.pop(o.idx, []) if r_[0] not in wn]
                at_g['w'].append((nm, 0, B.s.regions[nm].size))
                if o.kind == 'set_rows':
                    L = o.layer
                    cache = ('Kc%d' if o.name.endswith('_k') else 'Vc%d') % L
                    at_g['w'].append((cache, (nblk - 1) * blkb, blkb) if kv_S else (cache, 0, B.s.regions[cache].size)); writer_regions.add(cache)
                    if o.name.endswith('_v'):
                        assert at_g['ops'] == list(range(o.idx - 3, o.idx + 1)), ('ATTF group', at_g['ops'])
                        attf[o.idx] = at_g['ops']
                        B.op('main', o.name, reads=at_g['r'], writes=at_g['w'])
            elif o.kind == 'set_rows':
                L = o.layer
                cache = ('Kc%d' if o.name.endswith('_k') else 'Vc%d') % L
                wr_cache = (cache, (nblk - 1) * blkb, blkb) if kv_S else (cache, 0, B.s.regions[cache].size)   # just-in-time K/V: the new row lies in the last block
                B.op('main', o.name, reads=dep_reads(o), writes=[(nm, 0, B.s.regions[nm].size), wr_cache]); writer_regions.add(cache)
            else:
                B.op('main', o.name, reads=dep_reads(o) + xr.pop(o.idx, []), writes=[(nm, 0, B.s.regions[nm].size)])
                if fa_early and o.kind == 'rope' and o.name.endswith('.rope_q'):
                    # the FA job is published here (runtime: the op loop reaches the FA op with rope_k / set_rows deferred into it); an exact signal point (ir.py: names starting with 'fork')
                    if 'fk' not in B.s.regions: B.region('fk', DRAM, CELL)
                    B.op('main', 'fork fa%d' % o.layer, reads=[(nm, 0, B.s.regions[nm].size)], writes=[('fk', 0, CELL)])
            if o.kind in ('rms_norm', 'gemv', 'add', 'out_norm', 'swiglu'):
                prev_x = 'o%d' % o.idx
        assert not xr, ('SD static rows without a consumer action', sorted(xr))
        if si == 0: stat0 = stat_l
        lg = 'o%d' % ops[-1].idx
        if xcont:
            if si == 0:   # the head of a step that fits the ring without a wrap (identical ring offsets in every step: each step allocates from cell 0)
                run = 0; runkv = ring_a; n = 0
                for kk_ in range(len(proto)):
                    it = items[protoid[kk_]]
                    u = max(1, math.ceil(it['bytes'] / UNIT))
                    if kv_S and proto[kk_][0].startswith('KV'):
                        if it['off'] != runkv or runkv + u > ring_units: break
                        runkv += u
                    else:
                        if it['off'] != run or run + u > ring_a: break
                        run += u
                    n += 1
                # step-head limit (rule C14 of check.py, generator form): an item that reads a region (or the alias of a region) written by an op of the step and that no fix-up repairs cannot be prefetched
                _base = lambda r_: r_.replace('Kb', 'Kc').replace('Vb', 'Vc')
                n = stream_order.head_limit(n, lambda k_: _base(proto[k_][1][0]) in writer_regions, lambda k_: protoid[k_] in repaired_items)
                P[0] = min(n, ap.get('xcont_items', n))
                assert P[0] > 0
            if si < nsteps - 1:
                state['head'] = 0; state['kvhead'] = ring_a
                for k in range(P[0]):
                    label, src, nbytes, g_ = proto[k]
                    pref[k] = raw_dma(k, protoid[k], label, src, nbytes, g_)
            B.op('main', 'dsp_end', reads=[(lg, 0, B.s.regions[lg].size)], writes=[('reply', 0, CELL)])
        else:
            runs, cur = [], None
            for c in range(ring_units):
                w = B.cell_w.get(('ring', c))
                if w is None:
                    cur = None; continue
                if cur is not None and cur[2] == w:
                    cur[1] += UNIT
                else:
                    cur = [c * UNIT, UNIT, w]; runs.append(cur)
            B.op('main', 'dsp_stop', writes=[('ctl_stop%d' % si, 0, CELL)])
            B.op('agent', 'agent_stop', reads=[('ring', o_, z) for (o_, z, _) in runs] + [('ctl_stop%d' % si, 0, CELL)], writes=[])
            B.op('main', 'dsp_end', reads=[(lg, 0, B.s.regions[lg].size)], writes=[('reply', 0, CELL)])
        B.op('host', 'host_read_logits', reads=[('reply', 0, CELL), (lg, 0, B.s.regions[lg].size)])
        if si == 0: gops0 = gops
        else: assert gops == gops0
    s = B.finalize()
    s.meta.update(dict(fa_early=fa_early, islot_bytes=islot_b, cur_bytes=cur_b, layers=cfg.n_layer, n_ops=len(ops), n_kv=n_kv, nblk=nblk, ring_units=ring_units, n_items=len(items), n_gops=len(gops0)))
    s.meta['items'] = [items[i] for i in range(len(items))]
    s.meta['attf'] = attf
    s.meta['static'] = SP; s.meta['stat'] = stat0; s.meta['static_bytes'] = static_b   # (item id, norm op, consumer op) of every static row item
    s.meta['issue_ids'] = list(protoid)   # item id of every stream position (issue order)
    s.meta['gops'] = gops0
    s.meta['alias'] = {('Kb%d' if kv_after else 'Kc%d') % l_: 'Kc%d' % l_ for l_ in range(cfg.n_layer)} if kv_after else {}; s.meta['alias'].update({'Vb%d' % l_: 'Vc%d' % l_ for l_ in range(cfg.n_layer)} if kv_after else {})   # region pairs: a read of the alias is a read of the cache's pre-step content (rule C14)
    s.meta['retire'] = {'agent': 'hook', 'w0': 'explicit'}   # who pops the descriptors of a chain: the agent's hook pops every completed descriptor by itself (md_ss_agent_step), w0's fix-up descriptors are popped by the FIXUP handler's poll and the end of the FA op (rule C7)
    s.meta['sync_group'] = int(plan['stream'].get('sync_group', 8)); s.meta['fa_cur'] = int(fa_cur); s.meta['fa_fixup'] = 0 if fa_look is None else fa_look + 1; s.meta['kv_after'] = int(kv_after); s.meta['kv_raw'] = int(kv_raw); s.meta['kv_slots'] = kv_S
    s.meta['nsteps'] = nsteps; s.meta['xcont_items'] = P[0]
    return s, ops


if __name__ == '__main__':
    import collections
    plan = json.load(open(sys.argv[1]))
    s, ops = gen_step(plan, max_layers=int(sys.argv[2]) if len(sys.argv) > 2 else None)
    m = {k: v for k, v in s.meta.items() if k not in ('items', 'gops')}
    print(dict(collections.Counter(a.kind for a in s.actions)), m)
    print(dict(collections.Counter(a.tok[:2] for a in s.actions if a.kind in ('wait', 'signal'))))
