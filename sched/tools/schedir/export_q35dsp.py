""" DSP port: tables of the non-speculative Qwen3.5 decode step in the form the DSP step engine (htp/md-q35.c) executes.

Input: the segment-type programs of export_q35.build_tables(plain) -- type `body_ahead`, the steady state of a continued stream (the agent issues the first P
items of the next step at the tail of the body). Output: a C header with one `struct md_qtab` (htp/md-q35tab.h) per (model, n_kv, chip).

What the DSP executes
  WAIT_HW / DMA item / DMA write-back of a state record, with the version selector of every state access (sel 0: state slot of the step the agent
          executes, 1: the next one); the tail section (prefetch of the first P items of the next step) is marked (`agent_tail`);
  workers one program per worker, cut into UNITS per planned graph op (SEGEND a = graph op index): WAIT_SW / WAIT_HW (completion ordinal of the agent chain) /
          SIGNAL / CONSUME item (GEMV tile or GDN head record) / CONV unit (the conv step of one worker: its own five DMAs, the kernel and the drain, one instruction
          that the conv handler expands exactly as the IR orders them);
  the main thread keeps the op loop (process_opbatch); the fork / join edges (WAIT_J / SIGNAL_J) are realized by the work queue (one job per planned op, so the join
  after every op is stronger than the IR's), the main-thread local ops are the existing kernels, FLUSH / INVAL of tile outputs are the existing per-op cache
  maintenance. The FA op is executed by the existing FA kernel (its mask and K/V DMAs on thread 0's chain are the DMAs of the IR); its unit keeps only the
  synchronization instructions (counters), which the FA wrapper runs before the kernel.
Ranks and ordinals in the programs are relative to the segment (as exported); the engine adds (step + 1) * per-step totals (counters ctr_t, agent chain DMAs n_dma).
usage: export_q35dsp.py PLAN OUT.h TAG [--layers N]
"""
import sys, os, re, json, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import export_q35 as E

# engine opcodes (4 x u32 per instruction: op, a, b, c)
MQ_END, MQ_WAIT_SW, MQ_WAIT_HW, MQ_SIGNAL, MQ_DMA, MQ_CONSUME, MQ_SEGEND, MQ_LOOP, MQ_CONV, MQ_WB, MQ_SKIPW, MQ_CONSUMEW, MQ_MARK = 0, 1, 2, 3, 4, 7, 8, 10, 11, 12, 13, 14, 15
MQ_GPREP, MQ_GNP, MQ_CWB, MQ_RES = 16, 17, 18, 19   # MQ_RES: a = resident static row (index into md_qtab.res): the action reads it in place in the resident area (no ring cell, no counter) # MQ_CWB: a = conv unit, b = state version offset of the destination slot: the unit's persistent window -> its conv-state slice # option 1: absorbed GDN prep (a = first static item + 1 of the prep op, 0 = its tables are read from the tensors) / gated norm (a = gamma item + 1) in the GDN unit
GOP_KINDS = {'gemv': 0, 'conv': 1, 'gdn': 2, 'fa': 3, 'stat': 4}
EXPORT_DROPPED = ('WAIT_J', 'SIGNAL_J', 'FLUSH', 'INVAL')   # realized by the runtime: fork / join by the op loop's work queue, cache maintenance by the reader op's prologue flush (timed.RUNTIME_MAINT_NS)
ITEM_W, ITEM_REC, ITEM_CK, ITEM_ST, ITEM_KV, ITEM_CS = 0, 1, 2, 3, 4, 5   # ITEM_CS (qwen35.conv_state stream): conv-state slice of worker item_pos, read in the ring by its conv unit # ITEM_KV (part 2, plan stream.kv records): K / V block of an FA (item_pos = 2 * block + 0 K / 1 V), read in the ring by every FA worker # SD: conv-kernel slice and static row items are weight-source DMAs (packed kind 0) read in the ring by their consumer
MK_OP, MK_QUANT, MK_FOLD, MK_STAT, MK_ABS, MK_ATTF = 1, 2, 4, 8, 16, 32   # MK_ATTF: the op runs the ATTF dispatch of its group (the four ops before it are MK_ABS) # main_mk bits per graph op: the op has a main-program marker, its GEMV has a quant marker, the op is folded into the next (manifest), the op reads static rows (its fold is checked at run time: it decides the consumer)
MARK_EMBED, MARK_END = 0xfffe, 0xffff
CLS = ['rms_norm', 'gqkv', 'conv', 'gdnprep', 'gdn', 'gnorm', 'sout+add', 'gate_up', 'swiglu', 'down+add', 'qkv', 'rownorm', 'rope', 'qk_norm', 'set_rows', 'fa',
       'gatemul', 'wo+add', 'wo', 'get_rows', 'add', 'out_norm', 'lm_head', 'z']
NCTR = 8
CTR_MAIN = 6      # counter of the main thread = nw + 1 (workers 0..nw-1, agent nw): set from the plan's consumer count in translate(); 6 for the five consumers of the v79 tables
CHIP_NW = {79: 5, 75: 4}      # chip -> consumers (plan_threads.consumers): v79 5 of 6 HVX contexts, v75 all 4 (the agent is a scalar thread)


def ctr_id(tok):
    if tok == 'c:main':
        return CTR_MAIN
    m = re.match(r'^c:w(\d)$', tok)
    assert m, tok
    return int(m.group(1))


def pack_dma(item, kind, it):
    kind = 1 if kind in (ITEM_REC, ITEM_CS) else 0   # conv-state slices are versioned sources too (agent: md_q.sb + item_pos * item_bytes)
    """ready-to-push descriptor fields in the c word of MQ_DMA (DMAPACK1; md-q35.c q_agent_step_impl): bits 0-15 ring offset in 128-B units, 16-27 bytes / 64, 28 item kind (1 = state record), 31 = packed marker.
    The runtime dies with step failure 24 (reason 84) for a DMA instruction without the marker: there is no unpacked fallback. An item that does not fit stops the export."""
    off, nbytes = item['off'], item['bytes']
    if off >= 1 << 16 or nbytes % 64 or nbytes >> 6 >= 1 << 12 or kind not in (0, 1):
        raise SystemExit('DMAPACK1: item %d does not fit the packed descriptor form (ring offset %d units, %d bytes, kind %r)' % (it, off, nbytes, kind))
    return off | (nbytes >> 6) << 16 | kind << 28 | 1 << 31


def sel_of(r):
    """range selector of a versioned state range -> 0 (V), 1 (V1); fixed ranges -> 0"""
    return {'FIX': 0, 'V': 0, 'V1': 1}[r[1]]


def form_runs(unit, item_kind, cap, tail, span_max):
    """table granularity: consecutive tiles of one worker in one op (instructions MQ_CONSUMEW of weight items, nothing between them) with a constant item
    stride become ONE instruction MQ_CONSUMEW a0, b = completion ordinal of the LAST tile, c = (n - 1) | stride << 8. The ring is FIFO, so the landing of the last tile
    covers the region of every tile of the run. A run has at most `cap` tiles; any other instruction (a signal = ring release) ends it; the last `tail` tiles of the last chain of the
    unit stay single instructions (the worker must not compute a backlog behind the last landing). Rules checked: ordinals strictly increasing, span of a run <= span_max
    ordinals (the agent runs P items ahead; the wait must stay inside)."""
    if cap <= 1:
        return unit
    sg = lambda v: v - (1 << 32) if v >= (1 << 31) else v
    single = lambda x: x[0] == MQ_CONSUMEW and item_kind[x[1]] == 0 and x[3] == 0
    chains, i = [], 0
    while i < len(unit):
        if single(unit[i]):
            j = i
            while j < len(unit) and single(unit[j]):
                j += 1
            chains.append((i, j)); i = j
        else:
            i += 1
    out, pos = [], 0
    for ci, (i, j) in enumerate(chains):
        out += unit[pos:i]; pos = j
        seg = unit[i:j]
        nrun = max(len(seg) - tail, 0) if ci == len(chains) - 1 else len(seg)
        k, rl = 0, []
        while k < nrun:
            L = 1
            if k + 1 < nrun:
                st = seg[k + 1][1] - seg[k][1]
                while k + L < nrun and L < cap and 0 < st < (1 << 16) and seg[k + L][1] - seg[k + L - 1][1] == st:
                    L += 1
            rl.append(seg[k:k + L]); k += L
        rl += [[x] for x in seg[nrun:]]
        for r in rl:
            if len(r) == 1:
                out.append(r[0]); continue
            bs = [sg(x[2]) for x in r]
            assert all(bs[q] < bs[q + 1] for q in range(len(bs) - 1)), ('run ordinals not increasing', bs)
            assert bs[-1] - bs[0] <= span_max, ('run span exceeds the agent lead', bs[0], bs[-1], span_max)
            out.append((MQ_CONSUMEW, r[0][1], r[-1][2], (len(r) - 1) | ((r[1][1] - r[0][1]) << 8)))
    out += unit[pos:]
    return out


def mark_claim(unit, item_kind, pct, item_claim):
    """claimable tail: the last K single weight tiles of a worker's chain in a GEMV unit are flagged (bit 31 of the instruction's c word) and listed in item_claim
    the DMA agent, which is idle while the chain is full, may compute them; the worker claims every flagged tile with a compare-and-swap before computing it and skips a tile the agent took.
    K = ceil(pct % of the worker's tiles of the unit), at least 1 for units of >= 4 tiles; the unit's other tiles stay plain (no claim cost)."""
    if pct <= 0:
        return unit
    idx = [i for i, x in enumerate(unit) if x[0] == MQ_CONSUMEW and item_kind[x[1]] == 0 and x[3] == 0]
    if len(idx) < 4:
        return unit
    K = max(1, -(-len(idx) * pct // 100))
    out = list(unit)
    for i in idx[-K:]:
        x = out[i]
        out[i] = (x[0], x[1], x[2], x[3] | 0x80000000)
        item_claim[x[1]] = 1
    return out


def sd_bits(SP):
    """table field sd: bit 0 = the SD construction is on (the main thread runs a program), bits 1.. = classes in the stream placement (gamma, conv_k, gdnp, rope_ff)"""
    if not SP or all(v == 'side' for v in SP.values()):
        return 0
    b = 1
    for i, c in enumerate(('gamma', 'conv_k', 'gdnp', 'rope_ff')):
        if SP.get(c) == 'stream':
            b |= 2 << i
    return b


def res_bits(SP, rows_cls=()):
    """: table field rcls: classes with resident rows (class default resident, or a row of the class made resident by stream.static_rows), bit positions
    sd_bits (gamma 2, conv_k 4, gdnp 8, rope_ff 16). A class may be in both sd and rcls (mixed: some rows ring items, the others resident)"""
    return sum(2 << i for i, c in enumerate(('gamma', 'conv_k', 'gdnp', 'rope_ff')) if (SP or {}).get(c) == 'resident' or c in rows_cls)


def main_program(plan, p, ops, opidx, items, gops, item_kind, cap):
    """the main thread's program (static rows consumed by main-thread actions). Kept: a marker per main action (graph op | 0 op / 1 quant << 16; embed, dsp_end),
    the agent-chain completion waits (WAIT_HW a = ordinal), the CONSUME of each static row read by the action (before its marker) and the c:main signals (ring releases).
    Dropped: fork / join edges and the worker-chain waits (realized by the op loop's work queue), cache maintenance (the existing per-op flushes). The leading dsp_begin
    and its signal are the engine's hard-wired begin. Semantics the DSP and the emulation execute: enter(m) runs everything up to marker m; leave(m) runs the signals
    after it. main_mk[op]: MK_OP / MK_QUANT = which markers op has, MK_FOLD = the manifest folds op into op + 1 (its markers run at the consumer's start)."""
    if not sd_bits(cap['s'].meta.get('static')):
        assert not cap['s'].meta.get('absorbed'), 'absorbed ops need the SD main program (main_mk)'
        return [], []
    import gen_q35 as G, arena as AR
    M = AR.Manifest(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', plan['stream']['sd_manifest']))
    mk = [MK_FOLD if (mo['flags'] & AR.MD_SKIP) else 0 for mo in M.ops]
    stat_of = {}
    for oi in (cap['s'].meta.get('absorbed') or {}):                 # the op is run by the GDN unit; the op loop skips it (the DSP checks the table against the batch)
        mk[oi] |= MK_ABS
    for j, grp in (cap['s'].meta.get('attf') or {}).items():          # option 3: ATTF group: four absorbed ops, the dispatch at j
        for oi in grp[:-1]:
            mk[oi] |= MK_ABS
        mk[j] |= MK_ATTF
    for g, gp in enumerate(gops):
        if gp['kind'] == 'stat':
            mk[opidx[gp['name']]] |= MK_STAT
            for k in range(gp['first'], gp['first'] + gp['n']):
                stat_of[k] = gp['cons']
    out = []
    res = cap['s'].meta.get('res_rows') or []
    res_used = collections.Counter()
    for (ro, rs, roff, rb) in res:                                   # a resident row's reader is decided by the fold too (the DSP checks the batch's fold of MK_STAT ops, failure 70)
        mk[ro] |= MK_STAT
    i0 = [j for j, x in enumerate(p) if x[0] == 'OP' and x[1][1] == 'dsp_begin']
    assert len(i0) == 1, 'main program: one dsp_begin'
    sig0 = [j for j, x in enumerate(p) if x[0] == 'SIGNAL']
    assert sig0 and sig0[0] > i0[0], 'main program: the begin signal follows dsp_begin'
    for j, x in enumerate(p):
        if j <= sig0[0]:
            assert x[0] != 'WAIT_HW' or not x[1] == 'hw:agent', 'agent wait before dsp_begin'
            continue
        k = x[0]
        if k == 'WAIT_HW':
            if x[1] == 'hw:agent':
                out.append((MQ_WAIT_HW, x[2] & 0xffffffff, 0, 0))
        elif k == 'WAIT_SW':
            raise AssertionError('main program waits on a counter: %r' % (x,))
        elif k == 'SIGNAL':
            assert x[1] == 'c:main', x
            out.append((MQ_SIGNAL, CTR_MAIN, 0, 0))
        elif k == 'OP':
            nm = x[1][1]
            if nm == 'embed':
                m = MARK_EMBED
            elif nm == 'dsp_end':
                m = MARK_END
            elif nm.startswith('quant '):
                oi = opidx[nm[6:]]; m = oi | 1 << 16; mk[oi] |= MK_QUANT
            else:
                oi = opidx[nm]; m = oi; mk[oi] |= MK_OP
            for r in x[1][2]:
                if r[0] != 'sres':
                    continue
                cons = m & 0xffff                                                # a resident static row: read in place (MQ_RES, before the marker, where a streamed row has its MQ_CONSUME)
                cand = [q for q, (ro, rs, roff, rb) in enumerate(res) if roff == r[2] and rb == r[3] and cons in (ro, ro + 1, ro + 3, ro + 5)]
                assert len(cand) == 1, ('resident static row of main action', nm, r, cand)
                out.append((MQ_RES, cand[0], 0, 0))
                res_used[cand[0]] += 1
            rr = [r for r in x[1][2] if r[0] == 'ring']
            if rr:
                cons = m & 0xffff
                for r in rr:
                    cand = [kk for kk, c in stat_of.items() if c == cons and items[kk]['off'] * 128 == r[2]]
                    assert len(cand) == 1, ('static row item of main action', nm, r, cand)
                    out.append((MQ_CONSUME, cand[0], 0, 0))
            out.append((MQ_MARK, m, 0, 0))
        elif k in EXPORT_DROPPED:
            pass
        else:
            raise AssertionError(x)
    out.append((MQ_END, 0, 0, 0))
    assert all(res_used[q] == 1 for q in range(len(res))), ('every resident static row is read by exactly one main action', [res_used[q] for q in range(len(res))])
    return out, mk


def z_sep_of(plan):
    """: whether the host gathers attn_gate (z) into the qkv GEMV depends on the compute-buffer layout, and a step.varm plan has another layout (MDSPEC pins the
    split-input copies): the batch then has the z GEMVs of the q35 calibration's 'spec' mode (v75 capture 13:44: 2B 311 -> 293 ops, 4B 389 -> 413). The table is
    generated for the mode of the plan; capture_build checks the op count against the plan's own manifest (stream.sd_manifest)"""
    import gen_q35 as GQ
    GQ.Q._MODEL = GQ.q35_cfg(plan, None, None).name
    return bool(GQ.Q.calib().get('z_sep', {}).get('spec' if (plan.get('step') or {}).get('varm') else 'nospec', False))


def capture_build(plan, layers=None):
    cap = {}
    orig = E.gen_q35
    zs = z_sep_of(plan)

    def wrap(*a, **k):
        k.setdefault('z_sep', zs)
        r = orig(*a, **k)
        cap.setdefault('s', r[0]); cap.setdefault('ops', r[1]); cap.setdefault('cfg', r[2])
        return r
    E.gen_q35 = wrap
    try:
        meta, types = E.build_tables(plan, layers, spec=False)
    finally:
        E.gen_q35 = orig
    mf = (plan.get('stream') or {}).get('sd_manifest')
    if mf and layers is None:   # the generated op sequence has the length of the batch the plan runs (else the DSP bind dies with reason 13 / 14 on the device)
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', mf)
        n_mf = int(open(p).readline().split(' n_ops ')[1].split()[0])
        if n_mf != len(cap['ops']):
            raise SystemExit('export_q35dsp: %d generated ops, the plan\'s manifest %s has %d (z_sep %s): the table would not bind' % (len(cap['ops']), mf, n_mf, zs))
    return meta, types, cap


def translate(plan, meta, types, cap):
    ops, cfg, s = cap['ops'], cap['cfg'], cap['s']
    ty = types['body_ahead']
    prog, T = ty['prog'], ty['T']
    P = meta['xcont_items']
    items = meta['items']
    gops = s.meta['gops']
    global CTR_MAIN
    nw = meta['nw']
    assert nw in CHIP_NW.values() and nw + 1 <= 6, nw
    CTR_MAIN = nw + 1
    opidx = {o.name: o.idx for o in ops}
    def gop_opidx(g):
        n = gops[g]['name']
        if gops[g]['kind'] == 'fa':
            n = 'blk.%s.fa' % re.match(r'fa(\d+)$', n).group(1)
        return opidx[n]
    # ------------------------------------------------------------ items: kind, gop, position, layer/head of records
    hb = meta['hb']
    item_kind = [0] * len(items); item_pos = [0] * len(items); item_gop = [it['g'] for it in items]
    item_claim = [0] * len(items)
    rec = {}                                                      # (layer, head) -> item
    ag = prog['agent']
    for x in ag:
        if x[0] == 'DMA':
            nm = x[1][1]
            m = re.match(r'^gdnr\.(\d+) #(\d+)\|1d$', nm)
            if m:
                L, k = int(m.group(1)), int(m.group(2))
                src = x[1][2]
                assert src[0] == 'S%d' % L or src[0].startswith('S'), src
                h = src[2] // hb
                assert src[2] % hb == 0 and src[3] == hb
                rec[(L, h)] = k; item_kind[k] = 1; item_pos[k] = h
    first = {}
    for g, gp in enumerate(gops):
        first[g] = gp['first']
    for k, it in enumerate(items):
        if item_kind[k] == 0:
            g = it['g']
            item_pos[k] = k - gops[g]['first']
            if gops[g]['kind'] == 'conv':
                ncs = gops[g].get('ncs', 0); nck = gops[g]['n'] - ncs
                if item_pos[k] < nck:
                    item_kind[k] = ITEM_CK                             # kernel slice of worker item_pos
                else:
                    item_kind[k] = ITEM_CS; item_pos[k] -= nck         # state slice of worker item_pos
            elif gops[g]['kind'] == 'stat':
                item_kind[k] = ITEM_ST; item_pos[k] = gops[g]['slots'][k - gops[g]['first']]   # static row of op slot item_pos
            elif gops[g]['kind'] == 'fa':
                item_kind[k] = ITEM_KV                                 # K / V record of block item_pos // 2
                assert 0 <= item_pos[k] < gops[g]['n'], (k, g, gops[g])
            else:
                assert gops[g]['kind'] == 'gemv', (k, g, gops[g])
        else:
            assert gops[it['g']]['kind'] == 'gdn'
    # ------------------------------------------------------------ gops table
    cfgops = {o.idx: o for o in ops}
    gtab = []
    for g, gp in enumerate(gops):
        oi = gop_opidx(g)
        o = cfgops[oi]
        if gp['kind'] == 'gemv':
            nws = gp['nws']
            gtab.append((0, oi, gp['first'], gp['n'], gp['K'], len(nws), nws[0], CLS.index(o.cls)))
        elif gp['kind'] == 'gdn':
            gtab.append((2, oi, gp['first'], gp['n'], gp.get('absorb', 0), 1, gp['n'], CLS.index(o.cls)))   # G[4] = absorbed ops (1 the prep before, 2 the gated norm after)
        elif gp['kind'] == 'conv':
            gtab.append((1, oi, gp['first'], gp['n'], 0, 0, 0, CLS.index(o.cls)))          # n kernel-slice items (0: the worker chains read the kernel)
        elif gp['kind'] == 'stat':
            gtab.append((4, oi, gp['first'], gp['n'], gp['cons'], sum(1 << s for s in gp['slots']), 0, CLS.index(o.cls)))   # static rows of op oi, consumer op, slot mask
        else:
            gtab.append((3, oi, gp['first'], gp['n'], 0, 0, 0, CLS.index(o.cls)))   # n > 0: K / V records (2 per block, consumed by every worker in its unit)
    gop_of_name = {}
    # ------------------------------------------------------------ agent program
    enc = []
    tail_start = None
    last_body = None
    for i, x in enumerate(ag):
        k = x[0]
        if k == 'WAIT_SW':
            enc.append((MQ_WAIT_SW, ctr_id(x[1]), x[2] & 0xffffffff, 0))
        elif k == 'WAIT_HW':
            assert x[1] == 'hw:agent', x
            enc.append((MQ_WAIT_HW, x[2] & 0xffffffff, 0, 0))
        elif k == 'DMA':
            th, nm, src, dst, extra = x[1]
            m = re.match(r'^.* #(\d+)\+(\d+)\|(1d|2d-576)$', nm)
            if m:                                                         # item merge: one descriptor for items a.. a + b (b = count - 1), consecutive in the ring
                it, n_ = int(m.group(1)), int(m.group(2))
                assert all(item_kind[it + j] == 0 and items[it + j]['off'] == items[it]['off'] + sum(-(-items[it + q]['bytes'] // 128) for q in range(j)) for j in range(n_)), ('merged items not consecutive', it, n_)
                tb = sum(items[it + j]['bytes'] for j in range(n_))
                assert dst[0] == 'ring' and dst[2] == items[it]['off'] * 128 and dst[3] >= tb and all((m.group(3) == '1d') == (items[it + j]['form'] == '1d') for j in range(n_))
                enc.append((MQ_DMA, it, n_ - 1, pack_dma(dict(off=items[it]['off'], bytes=tb), 0, it)))
                if it >= P:
                    last_body = len(enc) - 1
                continue
            m = re.match(r'^.* #(\d+)\|(1d|2d-576)$', nm)
            if m:
                it = int(m.group(1))
                assert dst[3] >= items[it]['bytes']
                assert dst[0] == 'ring' and dst[2] == items[it]['off'] * 128, (nm, dst, items[it])
                assert (m.group(2) == '1d') == (items[it]['form'] == '1d')
                sel = sel_of(src) if item_kind[it] in (ITEM_REC, ITEM_CS) else 0
                enc.append((MQ_DMA, it, sel, pack_dma(items[it], item_kind[it], it)))
                if it >= P:
                    last_body = len(enc) - 1
            elif re.match(r'^cwb \d+\.\d+$', nm):                        # conv window write-back (unit index patched after the worker pass)
                L, wi = map(int, nm[4:].split('.'))
                assert src[0] == 'cwin' and dst[0] == 'CS%d' % L and dst[1] == 'V1', (nm, src, dst)
                enc.append((MQ_CWB, ('cu', L, wi), 1, 0))
                last_body = len(enc) - 1
            else:
                m = re.match(r'^gdnwb (\d+)\.(\d+)$', nm)
                assert m, nm
                L, h = int(m.group(1)), int(m.group(2))
                it = rec[(L, h)]
                assert src[0] == 'ring' and src[2] == items[it]['off'] * 128 and src[3] == hb
                assert dst[1] == 'V1' and dst[2] == h * hb
                enc.append((MQ_WB, it, 1, 0))
                last_body = len(enc) - 1
        elif k == 'OP':
            assert x[1][1] == 'agent_start', x[1][1]
        else:
            raise AssertionError('agent instruction %r' % (x,))
    tail_start = last_body + 1
    assert sum(e[2] + 1 if item_kind[e[1]] == 0 else 1 for e in enc[tail_start:] if e[0] == MQ_DMA) == P
    assert all(e[0] not in (MQ_WB, MQ_CWB) for e in enc[tail_start:])
    enc.append((MQ_LOOP, 0, 0, 0))
    agent = enc
    item_ord = [0] * len(items)
    iss = 0
    for i, e in enumerate(enc):
        if e[0] in (MQ_DMA, MQ_WB, MQ_CWB):
            iss += 1
            if e[0] == MQ_DMA:
                for j in range((e[2] + 1) if item_kind[e[1]] == 0 else 1):    # every item of a merged descriptor completes with it
                    item_ord[e[1] + j] = iss - (T['hw:agent'] if i >= tail_start else 0)       # ordinal count after the issue; ahead items (tail) are issued by the previous segment
    # ------------------------------------------------------------ worker programs
    names = ('gemv', 'gdn', 'conv', 'fa')
    shared = {}                                                   # static row item -> number of workers that read it in place (absorbed prep / gated norm)
    wprogs = []
    conv_units = []
    gop_conv = {}
    def op_gop(nm):
        m = re.match(r'^(gemv|gdn|conv|fa|kvwait|mask|kvK|kvV) ', nm) or re.match(r'^(gemv|gdn|conv|fa|kvwait|mask|kvK|kvV)', nm)
        mm = re.search(r'@(\d+)$', nm)
        if mm:
            return int(mm.group(1))
        mm = re.match(r'^(cs_in|cx_in|ck_in|cs_out|cr_out|cs_drain) (\d+)\.(\d+)$', nm)
        if mm:
            return ('conv', int(mm.group(2)))
        raise AssertionError(nm)
    conv_gop_of_layer = {}
    for g, gp in enumerate(gops):
        if gp['kind'] == 'conv':
            conv_gop_of_layer[int(re.match(r'^blk\.(\d+)\.conv$', gp['name']).group(1))] = g
    for w in range(nw):
        p = prog['w%d' % w]
        # 1. gop of every instruction
        gid = [None] * len(p)
        for i, x in enumerate(p):
            if x[0] in ('OP', 'DMA'):
                g = op_gop(x[1][1])
                if isinstance(g, tuple):
                    g = conv_gop_of_layer[g[1]]
                gid[i] = g
        last = None
        # trailing instructions (FLUSH / SIGNAL / SIGNAL_J / INVAL right after a gop-bearing instruction) belong to it; the rest leads the next one
        nxt = [None] * len(p)
        cur = None
        for i in range(len(p) - 1, -1, -1):
            if gid[i] is not None:
                cur = gid[i]
            nxt[i] = cur
        prv = [None] * len(p)
        cur = None
        for i in range(len(p)):
            if gid[i] is not None:
                cur = gid[i]; prv[i] = cur; trailing = True
            else:
                if p[i][0] in ('FLUSH', 'SIGNAL', 'SIGNAL_J', 'INVAL') and trailing:
                    prv[i] = cur
                else:
                    trailing = False
        for i in range(len(p)):
            if gid[i] is None:
                gid[i] = prv[i] if prv[i] is not None else nxt[i]
                if gid[i] is None:
                    gid[i] = len(gops) - 1
        # monotone
        for i in range(1, len(p)):
            assert gid[i] >= gid[i - 1], ('gop order', w, i, gid[i - 1], gid[i], p[i][:2])
        # 2. units
        out = []
        nseg = 0
        by = collections.defaultdict(list)
        for i, x in enumerate(p):
            by[gid[i]].append(x)
        for g in range(len(gops)):
            xs = by.get(g, [])
            kind = gops[g]['kind']
            if kind == 'stat':                                     # static rows are consumed by main-thread actions; no worker unit
                assert not xs, ('worker instructions in a static-row gop', w, g, xs[:3])
                continue
            unit = []
            if kind == 'fa' and gops[g]['n']:                          # K / V records: the FA threads run the unit themselves (md_fa_ring_wait / md_ss_seg_end of the block-outer FA)
                hw = None
                for x in xs:
                    if x[0] == 'WAIT_SW':
                        unit.append((MQ_WAIT_SW, ctr_id(x[1]), x[2] & 0xffffffff, 0))
                    elif x[0] == 'SIGNAL':
                        unit.append((MQ_SIGNAL, ctr_id(x[1]), 0, 0))
                    elif x[0] == 'WAIT_HW' and x[1] == 'hw:agent':
                        hw = x[2] & 0xffffffff if hw is None else max(hw, x[2] & 0xffffffff)
                    elif x[0] == 'OP':
                        m = re.match(r'^fa b(\d+) #(\d+) #(\d+) @(\d+)$', x[1][1])
                        assert m and int(m.group(4)) == g, x[1][1]
                        b_, kk, vk = int(m.group(1)), int(m.group(2)), int(m.group(3))
                        assert kk == gops[g]['first'] + 2 * b_ and vk == kk + 1, ('FA block items', g, b_, kk, vk)
                        if hw is None:
                            unit += [(MQ_CONSUME, kk, 0, 0), (MQ_CONSUME, vk, 0, 0)]
                        else:                                       # the wait names the later of the two landings (V); the ring is FIFO and completions are in order
                            unit += [(MQ_CONSUMEW, kk, hw, 0), (MQ_CONSUMEW, vk, hw, 0)]
                        hw = None
                    elif x[0] in ('WAIT_J', 'SIGNAL_J', 'FLUSH', 'INVAL', 'WAIT_HW', 'DMA'):
                        if x[0] == 'WAIT_HW':
                            assert x[1].startswith('hw:w'), x       # the mask row of thread 0's prologue DMA: the kernel waits for it
                        if x[0] == 'DMA':
                            assert re.match(r'^mask ', x[1][1]), x
                    else:
                        raise AssertionError(x)
                assert hw is None, ('agent wait after the last FA block', w, g)
                nb_ = [q for q in unit if q[0] in (MQ_CONSUME, MQ_CONSUMEW)]
                assert [q[1] for q in nb_] == list(range(gops[g]['first'], gops[g]['first'] + gops[g]['n'])), ('FA unit consumes the blocks in order', w, g)
            elif kind == 'fa':
                for x in xs:
                    if x[0] == 'WAIT_SW':
                        unit.append((MQ_WAIT_SW, ctr_id(x[1]), x[2] & 0xffffffff, 0))
                    elif x[0] == 'SIGNAL':
                        unit.append((MQ_SIGNAL, ctr_id(x[1]), 0, 0))
                    elif x[0] in ('WAIT_J', 'SIGNAL_J', 'FLUSH', 'INVAL', 'DMA', 'OP', 'WAIT_HW'):
                        if x[0] == 'WAIT_HW' and not x[1].startswith('hw:w'):
                            raise AssertionError('FA unit waits for the agent chain: %r' % (x,))
                        if x[0] == 'OP':
                            assert re.match(r'^(fa|kvwait) ', x[1][1])
                        if x[0] == 'DMA':
                            assert re.match(r'^(mask|kvK|kvV)', x[1][1])
                    else:
                        raise AssertionError(x)
            elif kind == 'conv':
                st = 0                                           # canonical order check: cs_in, (waits), cx_in, ck_in, [WAIT_HW own], conv, SIGNAL, cs_out, cr_out, WAIT_HW, INVAL, INVAL, cs_drain
                seq = []
                for x in xs:
                    if x[0] == 'WAIT_SW':
                        seq.append(('WSW', ctr_id(x[1]), x[2] & 0xffffffff))
                    elif x[0] == 'SIGNAL':
                        seq.append(('SIG', ctr_id(x[1])))
                    elif x[0] == 'DMA':
                        seq.append(('DMA', re.match(r'^(\w+) ', x[1][1]).group(1)))
                    elif x[0] == 'OP':
                        seq.append(('OP', re.match(r'^(\w+) ', x[1][1]).group(1)))
                    elif x[0] == 'WAIT_HW':
                        if x[1] == 'hw:agent':
                            seq.append(('WHA', x[2] & 0xffffffff))      # the kernel-slice item of the agent chain
                        else:
                            assert x[1] == 'hw:w%d' % w, x
                            seq.append(('WHW',))
                    elif x[0] in EXPORT_DROPPED:
                        seq.append((x[0],))
                    else:
                        raise AssertionError(x)
                core = [q for q in seq if q[0] in ('DMA', 'OP')]
                ckit = None
                if gops[g]['n']:                                   # SD stream placement of the conv kernel: the slice item this worker's conv op reads in the ring
                    cop = [x for x in xs if x[0] == 'OP' and x[1][1].startswith('conv ')][0][1]
                    rr = [r for r in cop[2] if r[0] == 'ring']
                    cand = [k for k in range(gops[g]['first'], gops[g]['first'] + gops[g]['n']) if any(items[k]['off'] * 128 == r[2] for r in rr)]
                    csit = None
                    if gops[g].get('ncs'):                             # the state slice item of this worker (the second ring read of its conv op)
                        nck_ = gops[g]['n'] - gops[g]['ncs']                # the generator issues the kernel slices first, then the state slices
                        cs_c = [k for k in cand if k - gops[g]['first'] >= nck_]; cand = [k for k in cand if k - gops[g]['first'] < nck_]
                        assert len(cs_c) == 1, ('conv state item', w, g, cs_c)
                        csit = cs_c[0]
                    assert len(cand) == 1, ('conv kernel item', w, g, cand)
                    ckit = cand[0]
                cwb = bool(s.meta.get('conv_wb'))                   # option 2: no cs_out (the agent writes the window back)
                if not gops[g]['n'] or not gops[g].get('ncs'): csit = None
                want = ([] if csit is not None else [('DMA', 'cs_in')]) + [('DMA', 'cx_in')] + ([] if ckit is not None else [('DMA', 'ck_in')]) + [('OP', 'conv')] + ([] if cwb else [('DMA', 'cs_out')]) + [('DMA', 'cr_out'), ('OP', 'cs_drain')]
                got = [(q[0], q[1]) for q in core]
                assert got == want, ('conv unit shape', w, g, got)
                L = int(re.match(r'^blk\.(\d+)\.conv$', gops[g]['name']).group(1))
                # waits that precede cx_in / the conv run first; the signal follows the unit
                sigs = [q for q in seq if q[0] == 'SIG']
                for q in seq:
                    if q[0] == 'WSW':
                        unit.append((MQ_WAIT_SW, q[1], q[2], 0))
                cu = len(conv_units)
                if csit is None:
                    cs_in = [x for x in xs if x[0] == 'DMA' and x[1][1].startswith('cs_in')][0][1]
                    src = cs_in[2]
                    assert src[0] == 'CS%d' % L and src[1] == 'V', src
                conv_units.append((g, w, L))
                wha = [q for q in seq if q[0] == 'WHA']
                if cwb:                                             # the agent waits also cover the window write-backs (the previous step's slot it reads, the window slot it overwrites)
                    assert ckit is None or wha, ('conv unit agent wait', w, g, wha)
                else:
                    assert (ckit is None) == (not wha) and len(wha) <= (2 if csit is not None else 1), ('conv unit agent wait', w, g, wha)
                for q_ in wha:
                    unit.append((MQ_WAIT_HW, q_[1], 0, 0))
                unit.append((MQ_CONV, cu, 0 if ckit is None else ckit + 1, 0 if csit is None else csit + 1))   # b = kernel item + 1 (0: the worker chain reads the kernel); c = state item + 1 (0: the unit's own DMA)
                for q in sigs:
                    unit.append((MQ_SIGNAL, q[1], 0, 0))
            else:
                for x in xs:
                    k = x[0]
                    if k == 'WAIT_SW':
                        unit.append((MQ_WAIT_SW, ctr_id(x[1]), x[2] & 0xffffffff, 0))
                    elif k == 'WAIT_HW' and x[1] != 'hw:agent' and gops[g]['kind'] == 'gdn' and gops[g].get('absorb'):
                        pass                                       # an absorbed part reads the conv output that another worker's conv unit wrote by its own DMA; that unit popped the DMA (cs_drain) and the op loop joined the conv op before this fork
                    elif k == 'WAIT_HW':
                        assert x[1] == 'hw:agent', ('worker chain wait outside conv / FA', w, g, x)
                        unit.append((MQ_WAIT_HW, x[2] & 0xffffffff, 0, 0))
                    elif k == 'SIGNAL':
                        unit.append((MQ_SIGNAL, ctr_id(x[1]), 0, 0))
                    elif k in EXPORT_DROPPED:
                        pass
                    elif k == 'OP' and re.match(r'^(gprep|gnp) ', x[1][1]):       # absorbed prep / gated norm of the GDN unit; its static rows are read in the ring by every worker (no CONSUME)
                        nm = x[1][1]
                        m = re.match(r'^(gprep|gnp) (\d+)\.(\d+) @(\d+)$', nm)
                        assert m and int(m.group(4)) == g and gops[g]['kind'] == 'gdn', (nm, g)
                        if any(r[0] == 'sres' for r in x[1][2]):   # the GDN unit reads the absorbed op's tables from the ring or the tensors only (MQ_GPREP / MQ_GNP a = 0 would read DDR, not the resident copy)
                            raise SystemExit('export_q35dsp: %s reads resident static rows: stream.static resident with fuse gdnprep / gnorm is not implemented in the GDN unit' % nm)
                        rr = [r for r in x[1][2] if r[0] == 'ring']
                        own = [gg for gg, gp in enumerate(gops) if gp['kind'] == 'stat' and gp['name'] == 'blk.%s.%s' % (m.group(2), 'gdnprep' if m.group(1) == 'gprep' else 'gnorm')]
                        cand = sorted(kk for r in rr for gg in own for kk in range(gops[gg]['first'], gops[gg]['first'] + gops[gg]['n']) if items[kk]['off'] * 128 == r[2])
                        assert len(cand) == len(rr) and (not cand or cand == list(range(cand[0], cand[0] + len(cand)))), ('absorbed static rows', nm, rr, cand)
                        for kk in cand:
                            shared[kk] = shared.get(kk, 0) + 1
                        unit.append((MQ_GPREP if m.group(1) == 'gprep' else MQ_GNP, cand[0] + 1 if cand else 0, len(cand), 0))
                    elif k == 'OP':
                        nm = x[1][1]
                        m = re.match(r'^(gemv|gdn) .*#(\d+) @(\d+)$', nm)
                        assert m, nm
                        it = int(m.group(2))
                        assert int(m.group(3)) == g and items[it]['g'] == g, (nm, g)
                        if unit and unit[-1][0] == MQ_WAIT_HW:      # the wait for the tile's DMA and the tile: one instruction
                            unit[-1] = (MQ_CONSUMEW, it, unit[-1][1], 0)
                        else:
                            unit.append((MQ_CONSUME, it, 0, 0))
                    else:
                        raise AssertionError((w, g, x))
            if gops[g]['kind'] == 'fa' and not gops[g]['n']:      # FA units are counters only; the main thread drains the five units in worker order (md_q_fa_unit): a wait may only target a counter of a lower-index worker
                assert all(x[0] in (MQ_WAIT_SW, MQ_SIGNAL) for x in unit) and all(x[1] <= w or x[1] >= nw for x in unit if x[0] == MQ_WAIT_SW), ('FA unit shape', w, g, unit)
            unit = form_runs(unit, item_kind, int(plan.get('sched', {}).get('run_cap', 0)), int(plan.get('sched', {}).get('run_tail', 2)), P // 2)
            unit = mark_claim(unit, item_kind, int(plan.get('sched', {}).get('claim_pct', 0)), item_claim)
            unit.append((MQ_SEGEND, gop_opidx(g), nseg, 0))   # b = segments passed (the engine's wseg; SD static-row gops have no segment)
            nseg += 1
            out += unit
        out.append((MQ_END, 0, 0, 0))
        wprogs.append(out)
    cu_of = {(conv_units[u][2], conv_units[u][1]): u for u in range(len(conv_units))}   # (layer, worker) -> conv unit of the MQ_CWB instructions
    for i_, e in enumerate(agent):
        if e[0] == MQ_CWB:
            agent[i_] = (MQ_CWB, cu_of[(e[1][1], e[1][2])], e[2], e[3])
    main, main_mk = main_program(plan, prog['main'], ops, opidx, items, gops, item_kind, cap)
    # consumed items per worker (and the main thread's static rows): every item exactly once
    cnt = collections.Counter()
    for pr in wprogs + [main]:
        for x in pr:
            if x[0] in (MQ_CONSUME, MQ_CONSUMEW):
                for q in range((x[3] & 0xff) + 1 if x[0] == MQ_CONSUMEW else 1):
                    cnt[x[1] + q * (((x[3] & 0x7fffffff) >> 8) if x[0] == MQ_CONSUMEW else 0)] += 1
            elif x[0] == MQ_CONV:
                if x[2]: cnt[x[2] - 1] += 1
                if x[3]: cnt[x[3] - 1] += 1                       # the conv-state slice item
    for kk in shared:                                             # read by several workers in place, released by each reader's signal (the IR's WAR edges)
        cnt[kk] += 1
    for kk in range(len(items)):                                  # K / V records: every FA worker consumes every block (its own query rows)
        if item_kind[kk] == ITEM_KV:
            assert cnt[kk] == nw, ('K / V record consumed by %d workers, %d expected' % (cnt[kk], nw), kk)
            cnt[kk] = 1
    assert set(cnt) == set(range(len(items))) and all(v == 1 for v in cnt.values()), 'items consumed once'
    # signals per step
    sig = collections.Counter()
    for w, pr in enumerate(wprogs):
        for x in pr:
            if x[0] == MQ_SIGNAL:
                sig[x[1]] += 1
    for w in range(nw):
        assert sig[w] == T['c:w%d' % w], ('signals of worker', w, sig[w], T['c:w%d' % w])
    ctr_t = [0] * NCTR
    for w in range(nw):
        ctr_t[w] = T['c:w%d' % w]
    ctr_t[CTR_MAIN] = T['c:main']
    n_dma = T['hw:agent']
    assert n_dma == sum(1 for e in agent if e[0] in (MQ_DMA, MQ_WB, MQ_CWB)) and len(items) == sum((e[2] + 1) if item_kind[e[1]] == 0 else 1 for e in agent if e[0] == MQ_DMA) - P + P, (n_dma, len(items))
    res = [tuple(r) for r in (s.meta.get('res_rows') or [])]
    assert all(r[2] % 128 == 0 and r[3] % 64 == 0 for r in res) and sum(-(-r[3] // 128) * 128 for r in res) == s.meta.get('sres', 0), ('resident rows', res, s.meta.get('sres'))
    return dict(res=res, sres=int(s.meta.get('sres', 0)), rcls=res_bits(s.meta.get('static'), s.meta.get('res_cls') or ()), main=main, main_mk=main_mk, sd=sd_bits(s.meta.get('static')), opt=int(s.meta.get('opt', 0)), dv=__import__('gen_q35').desc_variant(plan), shared=shared, cwb=int(s.meta.get('conv_wb', 0)), cw=int(s.meta.get('cw', 0)), grb=int(s.meta.get('rec_buf', 0)), item_claim=item_claim, item_ord=item_ord, agent=agent, workers=wprogs, tail_start=tail_start, items=items, item_kind=item_kind, item_pos=item_pos, item_gop=item_gop, gops=gtab,
                conv_units=conv_units, ctr_t=ctr_t, n_dma=n_dma, P=P, hb=hb, op_cls=[CLS.index(o.cls) for o in ops], n_ops=len(ops), cfg=cfg,
                ring_units=meta['ring_units'], n_kv=meta['n_kv'], kvrow=meta['kvrow'], n_items=meta['n_items'], ops=ops)


def write_header(t, path, tag, chip, plan):
    cfg = t['cfg']
    assert CHIP_NW[chip] == len(t['workers']), ('chip', chip, 'consumers', len(t['workers']))
    def arr(name, ctype, vals, per=None):
        if per:
            body = ','.join('{%s}' % ','.join(map(str, v)) for v in vals)
            return 'static const %s %s[][%d] = {%s};\n' % (ctype, name, per, body)
        return 'static const %s %s[] = {%s};\n' % (ctype, name, ','.join(map(str, vals)))
    flat = lambda prog: [w for ins in prog for w in ins]
    with open(path, 'w') as f:
        f.write('// generated by sched/tools/schedir/export_q35dsp.py: do not edit\n#pragma once\n#include <stdint.h>\n#include "md-q35tab.h"\n')
        f.write('// plan %s, tables of the non-speculative Qwen3.5 decode step\n' % plan.get('name'))
        p = tag + '_'
        for i, pr in enumerate(t['workers']):
            f.write(arr(p + 'prog_%d' % i, 'uint32_t', flat(pr)))
        f.write(arr(p + 'prog_%d' % len(t['workers']), 'uint32_t', flat(t['agent'])))
        f.write(arr(p + 'item_off', 'uint32_t', [it['off'] for it in t['items']]))
        f.write(arr(p + 'item_bytes', 'uint32_t', [it['bytes'] for it in t['items']]))
        f.write(arr(p + 'item_2d', 'uint8_t', [1 if it['form'] == '2d-576' else 0 for it in t['items']]))
        f.write(arr(p + 'item_kind', 'uint8_t', t['item_kind']))
        f.write(arr(p + 'item_claim', 'uint8_t', t['item_claim']))
        f.write('static const int32_t %sitem_ord[] = {%s};\n' % (p, ','.join(map(str, t['item_ord']))))
        f.write(arr(p + 'item_pos', 'uint16_t', t['item_pos']))
        f.write(arr(p + 'item_gop', 'uint16_t', t['item_gop']))
        f.write(arr(p + 'gops', 'uint32_t', t['gops'], 8))
        f.write(arr(p + 'op_cls', 'uint8_t', t['op_cls']))
        f.write(arr(p + 'conv', 'uint32_t', t['conv_units'], 3))
        if t['sd']:
            f.write(arr(p + 'main_prog', 'uint32_t', flat(t['main'])))
            f.write(arr(p + 'main_mk', 'uint8_t', t['main_mk']))
        if t['res']:
            f.write(arr(p + 'res', 'uint32_t', t['res'], 4))   # resident static rows (graph op, src slot, offset in the resident area, bytes)
        f.write('static const uint32_t * const %sprogs[] = {%s};\n' % (p, ','.join('%sprog_%d' % (p, i) for i in range(len(t['workers']) + 1))))
        f.write(arr(p + 'prog_len', 'uint32_t', [4 * len(pr) for pr in t['workers']] + [4 * len(t['agent'])]))
        f.write('static const struct md_qtab md_qtab_%s = {\n' % tag)
        f.write(' .name = "%s", .chip = %d, .n_ops = %d, .n_kv = %d, .d_model = %d, .d_ff = %d, .vocab = %d, .n_layer = %d, .conv_ch = %d, .ssm_inner = %d, .ssm_heads = %d,\n' % (
            tag, chip, t['n_ops'], t['n_kv'], cfg.d_model, cfg.d_ff, cfg.vocab, cfg.n_layer, cfg.conv_ch, cfg.ssm_inner, cfg.ssm_heads))
        f.write(' .n_items = %d, .n_dma = %d, .ring_units = %d, .xcont_p = %d, .hb = %d, .agent_tail = %d, .n_gops = %d, .n_conv = %d,\n' % (
            t['n_items'], t['n_dma'], t['ring_units'], t['P'], t['hb'], 4 * t['tail_start'], len(t['gops']), len(t['conv_units'])))
        f.write(' .ctr_t = {%s}, .sync_group = %d,\n' % (','.join(map(str, t['ctr_t'])), int(plan['stream'].get('sync_group', 8))))
        f.write(' .progs = %sprogs, .prog_len = %sprog_len, .item_off = %sitem_off, .item_bytes = %sitem_bytes, .item_2d = %sitem_2d, .item_kind = %sitem_kind, .item_claim = %sitem_claim,\n' % (p, p, p, p, p, p, p))
        f.write(' .item_pos = %sitem_pos, .item_gop = %sitem_gop, .gops = %sgops, .op_cls = %sop_cls, .conv = %sconv, .item_ord = %sitem_ord,\n' % (p, p, p, p, p, p))
        if t['sd']:
            f.write(' .sd = %d, .main_prog = %smain_prog, .main_len = %d, .main_mk = %smain_mk,\n' % (t['sd'], p, 4 * len(t['main']), p))
        if t['opt']:
            f.write(' .opt = %d,\n' % t['opt'])
        if t['res'] or t['rcls']:
            f.write(' .rcls = %d, .n_res = %d, .sres = %d, .res = %s,\n' % (t['rcls'], len(t['res']), t['sres'], (p + 'res') if t['res'] else 'NULL'))   # resident classes, rows, area bytes (= the request's carve, plan vtcm.static)
        if t['dv']:
            f.write(' .dv = %d,\n' % t['dv'])   # descriptor variant (stream.desc.cls / sched.item_merge); bind: = the request's md_ring_rsv bits 28..31
        nd_tail = sum(1 for e in t['agent'][t['tail_start']:] if e[0] == MQ_DMA)
        if nd_tail != t['P']:
            f.write(' .xcont_d = %d,\n' % nd_tail)   # item merge: the tail's P items go by fewer descriptors
        if t.get('grb'):
            f.write(' .grb = %d,\n' % t['grb'])   # option 4: GDN record double buffer behind the ring (bytes, = the request's carve); record items sit at ring offsets >= ring_units
        if t.get('cwb'):
            f.write(' .cwb = %d, .cw = %d,\n' % (t['cwb'], t['cw']))   # option 2: persistent conv-window area (bytes, = the request's carve) and window stride #: plan options the tables were generated with (bind: = the request's md_opt)
        f.write('};\n')


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('--')]
    layers = None
    if '--layers' in sys.argv:
        layers = int(sys.argv[sys.argv.index('--layers') + 1]); args = [a for a in args if a != str(layers)]
    plan = json.load(open(args[0]))
    meta, types, cap = capture_build(plan, layers)
    t = translate(plan, meta, types, cap)
    write_header(t, args[1], args[2], int(os.environ.get('Q35_CHIP', '79')), plan)
    print(args[1], 'agent %d words, workers %s, items %d, gops %d, tail at %d, n_dma %d' % (len(t['agent']), [len(w) for w in t['workers']], len(t['items']), len(t['gops']), t['tail_start'], t['n_dma']))
