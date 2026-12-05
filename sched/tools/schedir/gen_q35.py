""" host side: schedule generator for the Qwen3.5 (hybrid GDN + full attention) decode step with versioned recurrent state.

The executed op list is sched/ms/q35.py build_decode_graph (293 ops for Qwen3.5-0.8B, checked against a PROFILE=1 log by S: 0 mismatches). That list carries no
dataflow, so the dependencies are written down here per op class (src/models/qwen35.cpp + the memdec MDGDN=503 rewrites). Everything else follows gen_step.py: GEMV
tile rows are ring items of the agent chain with one consumer op per item, the other ops run on `main`, the host handoff is part of the trace.

State that the step writes (all versioned, version = number of committed steps):
  S{l}.{s} delta state of GDN layer l, 16 heads x 64 KiB, slot s = version mod 2 (DRAM). Records: one per head into the ring (read of slot n mod 2)
             the consumer updates the record in place, an writes it back to slot (n+1) mod 2 after the consumer (plan qwen35.state_wb = agent).
  CS{l}.{s}  conv state of layer l (3 taps x 6144 channels F32), slot s = version mod 2. The conv step is split over the workers; every worker DMAs its channel
             slice in on its own chain (slot n mod 2), computes, and DMAs the new window out (slot (n+1) mod 2).
  Kc/Vc      K/V row of position p = n_past + n (written by SET_ROWS); the row lies outside the committed window, so it is a single copy.
  L{n mod 2} logits (lm_head tiles write the L area directly).
Protocol: host_token n -> arm n (DSP argmax of the committed logits into I[n mod 2]) -> body n reads I -> resolve n (V:= n + 1) ->
host_read n reads logits only after V. A miss (misses = {step: 'late' | 'early'}):
  late  : the armed body ran; `drop n` (version n + 1 discarded, nothing restored), the agent-ahead items it issued for step n + 1 are released in bulk, the rerun body
          reads the real token H and rewrites the same cells (slot (n+1) mod 2, K/V row p, L[n mod 2]).
  early : the host token arrived before the armed body started; `drop n` releases the agent-ahead items issued for it by the tail of body n - 1; the rerun starts its own stream.
Agent-ahead items (XCONT) are issued at the tail of a body for the next step; they include the delta-state records of the first GDN layer, i.e. data of the version the
body produced. They are therefore dropped and re-issued when that body is dropped (rule C13).

usage: gen_q35.py PLAN [layers] -- prints the action counts of one step.
"""
import plan_threads as PT
import json, math, os, re, sys
from dataclasses import replace
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.dont_write_bytecode = True
from ms import q35 as Q
from ir import Builder, DRAM, VTCM, CELL

UNIT = 128


def q35_models():
    """Qwen3.5 configurations (GDN dimensions included) read once from the GGUF metadata (q35_models.json: 0.8B, 2B, 4B)"""
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'q35_models.json')) as f:
        return json.load(f)


def q35_cfg(plan, max_layers=None, reduce=None):
    """model config of the plan: looked up by plan model.name in q35_models.json; every dimension the plan states must agree (an unknown model or a mismatch is an error)"""
    m = plan['model']
    tab = q35_models()
    if m.get('name') not in tab:
        raise ValueError('plan model %r: no configuration in q35_models.json (%s)' % (m.get('name'), sorted(tab)))
    c = Q.Q35Cfg(**tab[m['name']])
    for k, v in (('arch', c.arch), ('d_model', c.d_model), ('d_ff', c.d_ff), ('n_head', c.n_head), ('n_head_kv', c.n_head_kv), ('head_dim', c.head_dim),
                 ('vocab', c.vocab), ('decode_layers', c.n_layer), ('n_layer', c.n_block)):
        if m.get(k) != v:
            raise ValueError('plan model.%s = %r does not match the configuration of %s (%r)' % (k, m.get(k), m['name'], v))
    if max_layers:
        c = replace(c, n_layer=max_layers)
    if reduce:
        c = replace(c, **reduce)
    return c


STATIC_CLASSES = ('gamma', 'conv_k', 'gdnp', 'rope_ff')   # norm-like weight rows (RMS_NORM_MUL / MD_ROWNORM / MD_GNORM gamma), conv kernels, GDN prep tables (ssm_a, dt bias), rope factors
STATIC_SLOTS = {'RMS_NORM_MUL': {1: 'gamma'}, 'MD_ROWNORM': {1: 'gamma'}, 'MD_GNORM': {1: 'gamma'}, 'MD_GDNPREP': {3: 'gdnp', 4: 'gdnp'}, 'MD_CONVSTEP': {3: 'conv_k'},
                'ROPE': {2: 'rope_ff'}}
OP_OF_CLS = {'rms_norm': 'RMS_NORM_MUL', 'out_norm': 'RMS_NORM_MUL', 'qk_norm': 'RMS_NORM_MUL', 'rownorm': 'MD_ROWNORM', 'gnorm': 'MD_GNORM', 'gdnprep': 'MD_GDNPREP',
             'conv': 'MD_CONVSTEP', 'rope': 'ROPE'}


def static_placement(plan):
    """plan stream.static {class: 'stream' | 'resident'}; an absent class is 'stream' only when the key is present (SD plans), else the legacy side reads ('side')"""
    st = (plan.get('stream') or {}).get('static')
    if st is None:
        return {c: 'side' for c in STATIC_CLASSES}
    bad = [k for k in st if k not in STATIC_CLASSES or st[k] not in ('stream', 'resident')]
    if bad:
        raise ValueError('stream.static: unknown class / placement %r (classes %s, placements stream | resident)' % (bad, STATIC_CLASSES))
    out = {c: st.get(c, 'stream') for c in STATIC_CLASSES}
    if out.get('conv_k') == 'resident':
        raise SystemExit('gen_q35: stream.static conv_k resident: the conv kernels (~96 KiB per layer) do not fit VTCM next to the ring')
    return out   # 'resident' = loaded once per stream into its own VTCM region (no ring cell, no per-step DMA): vtcm.static bytes, md_qtab.res (md-q35.c MQ_RES)


def row_placement(plan, ops, stat, SP):
    """: placement of every static row (op, slot) -> 'stream' | 'resident': the class default of stream.static, overridden per row
    stream.static_rows {"<op index>.<slot>": "stream" | "resident"}. An override names a static row of the graph that is not a conv kernel (else the plan dies)"""
    ov = (plan.get('stream') or {}).get('static_rows') or {}
    if ov and (plan.get('stream') or {}).get('static') is None:
        raise SystemExit('gen_q35: stream.static_rows needs stream.static (the class defaults)')
    pl = {(oi, slot): SP[cls] for oi, sl in stat.items() for (slot, nb, cls) in sl['rows']}
    for k, v in ov.items():
        m = re.match(r'^(\d+)\.(\d+)$', str(k))
        if not m or v not in ('stream', 'resident'):
            raise SystemExit('gen_q35: stream.static_rows %r: %r (key "<op index>.<slot>", placement stream | resident)' % (k, v))
        key = (int(m.group(1)), int(m.group(2)))
        if key not in pl:
            raise SystemExit('gen_q35: stream.static_rows %s: op %d slot %d is not a static row of the graph (static rows: gamma / gdnp / rope_ff slots of %s)' % (k, key[0], key[1], sorted(OP_OF_CLS)))
        pl[key] = v
    return pl


def static_reads(plan, ops, SP):
    """per graph op: the static rows its kernel reads (non-streamed weight tensors of the batch manifest, by op slot) and whether the op is folded into the next one
    (MD_SKIP: its consumer reads them). The manifest is the plan's stream.sd_manifest (the decode batch of the same host build); its op list must be the generator's."""
    import arena as AR
    mp = (plan.get('stream') or {}).get('sd_manifest')
    if not mp:
        raise SystemExit('gen_q35: stream.static needs stream.sd_manifest (the decode-batch manifest: which op folds which norm)')
    M = AR.Manifest(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', mp))
    if len(M.ops) != len(ops):
        raise SystemExit('gen_q35: manifest %s has %d ops, the generator %d' % (mp, len(M.ops), len(ops)))
    out = {}
    for o, mo in zip(ops, M.ops):
        nm = AR.OPN.get(mo['op'], '?')[7:]
        want = OP_OF_CLS.get(o.cls)
        if want and want != nm:
            raise SystemExit('gen_q35: op %d (%s, class %s) is %s in the manifest' % (o.idx, o.name, o.cls, nm))
        rows = []
        for s, ti in enumerate(mo['src']):   # every non-streamed weight row a decode op reads is a classified static row (a new one must get a class and a consumer)
            if ti >= 0 and not nm.startswith('MUL_MAT') and (M.tens[ti]['flags'] & AR.TENSOR_WEIGHT) and not (M.tens[ti]['flags'] & 0x400) and s not in STATIC_SLOTS.get(nm, {}):   # GEMV weights are streamed tiles
                raise SystemExit('gen_q35: op %d (%s) slot %d reads the static row %s, which has no SD class (STATIC_SLOTS)' % (o.idx, nm, s, M.tens[ti]['name']))
        for s, cls in STATIC_SLOTS.get(nm, {}).items():
            if s < len(mo['src']) and mo['src'][s] >= 0:
                tt = M.tens[mo['src'][s]]
                if not (tt['flags'] & AR.TENSOR_WEIGHT) or (tt['flags'] & 0x400):
                    raise SystemExit('gen_q35: op %d slot %d is not a static weight row (%s)' % (o.idx, s, tt['name']))
                if SP[cls] in ('stream', 'resident') and cls != 'conv_k':
                    if tt['size'] % 64:
                        raise SystemExit('gen_q35: static row %s of %d B is not a multiple of 64 B (DMAPACK1)' % (tt['name'], tt['size']))
                    rows.append((s, tt['size'], cls))
        if rows:
            folded = bool(mo['flags'] & AR.MD_SKIP)
            if folded and o.cls not in ('rms_norm', 'qk_norm', 'out_norm'):
                raise SystemExit('gen_q35: op %d (%s) is folded but reads static rows' % (o.idx, o.name))
            out[o.idx] = dict(rows=rows, folded=folded)
    return out


ABSORB = ('gdnprep', 'gnorm')                              # option 1: plan fuse classes absorbed into the GDN worker unit
OPT_BITS = {'gdnprep': 1, 'gnorm': 2, 'conv_wb': 4, 'attf_arena': 8, 'gdn_rec_buf': 16}   # md_qtab.opt / request md_ring_rsv bits 6..10 (md-plan.cpp MDOPT)
GPS = 16384                                                  # per-worker VTCM scratch of the absorbed GDN prep (op area at vtcm_base: gate / beta work rows, q / k rows of the record)


def plan_opts(plan):
    """ plan options (each one a plan key that the generator, the exporter and the DSP bind check): fuse += gdnprep / gnorm (the GDN unit absorbs the op)"""
    fu = set(plan.get('fuse') or ())
    o = {k for k in ABSORB if k in fu}
    if 'attf_arena' in fu:                             # option 3: RoPE q / k (k_norm folded), SET_ROWS K / V of an attention layer in one dispatch at the SET_ROWS V op (ATTF), on the arena
        o.add('attf_arena')
    cw = (plan.get('qwen35') or {}).get('conv_wb', 'unit')
    if cw not in ('unit', 'agent'):
        raise SystemExit('gen_q35: qwen35.conv_wb %r: unit (the conv unit writes its window back by its own DMA) | agent' % cw)
    if cw == 'agent':
        o.add('conv_wb')
    if int((plan.get('vtcm') or {}).get('gdn_rec_buf', 0)):
        o.add('gdn_rec_buf')
    return o


def rec_buf_bytes(cfg, nw):
    """ option 4: per-worker double buffer of GDN state records outside the ring FIFO (2 x workers x one head record), 4 KiB rounded"""
    hb = cfg.state_bytes // cfg.ssm_heads
    return -(-2 * nw * hb // 4096) * 4096


def conv_wb_bytes(cfg, nw):
    """ option 2: VTCM of the persistent conv windows (2 parities x workers x the window slice of 12 B / channel, 128-B rows), 4 KiB rounded; taken from the ring
    (memdec.c carves it behind the arena: request md_ring_rsv bits 11..18 in 4 KiB units = plan vtcm.conv_wb)"""
    nblkc = cfg.conv_ch // 32
    bpt = (nblkc + nw - 1) // nw
    cw = (bpt * 32 * 12 + UNIT - 1) // UNIT * UNIT
    return cw, -(-2 * nw * cw // 4096) * 4096


def islot_bytes(plan, cfg):
    """: vtcm.islot of a step.varm plan = 2 private slots x the patched inputs of the decode batch, each 128-B aligned (main.c md_vs_build_run: the DSP dies with
    failure 19 when the batch needs another size): the embedding row (f32 d_model), inp_pos (M-RoPE i32 x 4), the k and v cell indices (i64 each), the kq mask row (f16 n_kv)"""
    st = plan.get('step') or {}
    v = int((plan.get('vtcm') or {}).get('islot', 0))
    if not st.get('varm'):
        if v:
            raise SystemExit('gen_q35: vtcm.islot needs step.varm')
        return 0
    a = lambda n: -(-n // 128) * 128
    need = 2 * (a(4 * cfg.d_model) + a(16) + a(8) + a(8) + a(2 * plan['n_kv']))
    if v != need:
        raise SystemExit('gen_q35: step.varm needs vtcm.islot = %d (2 x (embedding %d + pos + k idx + v idx + mask %d), 128-B aligned), plan has %r' % (need, 4 * cfg.d_model, 2 * plan['n_kv'], v))
    return need


def desc_variant(plan):
    """: descriptor variant of the tables (request md_ring_rsv bits 28..31 = md_qtab.dv; md-plan.cpp computes the same word): max sched.item_merge k (0..7) | 8 if any
    stream.desc.cls class is 1d. Two compiled tables of one batch shape must differ in it (export check in q_select's key)"""
    k = max([int(v) for v in ((plan.get('sched') or {}).get('item_merge') or {}).values()] + [0])
    if k > 7:
        raise SystemExit('gen_q35: sched.item_merge k <= 7')
    k = 0 if k <= 1 else k
    return k | (8 if '1d' in ((plan.get('stream') or {}).get('desc') or {}).get('cls', {}).values() else 0)


def opt_word(plan):
    return sum(OPT_BITS[k] for k in plan_opts(plan))


def gen_q35(plan, nsteps=1, max_layers=None, n_past=None, misses=None, spec=False, reduce=None, bug=None, wb_lag=None, fa_form='window', z_sep=None, model_nsp=None):
    """bug: test hook for the mutation tests (None | 'rerun_slot' | 'rerun_no_setrows').
    fa_form: 'cur' (default, FACUR form): the FA reads the cached rows < p = n_past + n through the K/V block DMAs (a DMA of block b transfers the rows of that block
    below p, zero rows for blocks at or above p) and merges the current row from the RoPE / projection outputs; no FA input depends on SET_ROWS of the step, the structure of the schedule does
    not depend on n_past. 'blocks' (the old form, test only): whole-block DMAs that include the row of the step, ordered after SET_ROWS only for the block that holds it."""
    cfg = q35_cfg(plan, max_layers, reduce)
    misses = dict(misses or {})
    for n, kind in misses.items():
        if n < 1 or n >= nsteps or kind not in ('late', 'early'):
            raise ValueError('miss %r: needs 1 <= step < nsteps and kind late|early' % ((n, kind),))
    n_kv = plan['n_kv']
    n_past = (n_kv - nsteps - 1) if n_past is None else n_past
    if n_past + nsteps > n_kv:
        raise ValueError('n_past %d + %d steps exceed n_kv %d' % (n_past, nsteps, n_kv))
    if z_sep is None and not cfg.ssm_heads:            # no GDN layers: the z gather question does not arise
        z_sep = False
    if z_sep is None:                                   # Q35BIG: whether the runtime gathers attn_gate (z) into the qkv GEMV is measured per model and per mode (q35 calibration z_sep: spec / nospec)
        Q._MODEL = cfg.name
        z_sep = bool(Q.calib().get('z_sep', {}).get('spec' if spec else 'nospec', False))
    # the op list comes from the decode graph (graph_io): the plan's stream.graph file, or the graph exported from the model configuration
    import graph_io as GIO
    gp = (plan.get('stream') or {}).get('graph')
    graph = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', gp))) if gp else GIO.export_graph(cfg, n_kv, z_sep=z_sep)
    gcfg, ops = GIO.load_graph(graph)
    if gcfg != cfg or graph['n_kv'] != n_kv or graph['z_sep'] != bool(z_sep):
        raise SystemExit('gen_q35: graph %s is for %s n_kv %d z_sep %s, the plan for %s n_kv %d z_sep %s' % (gp or '(exported)', gcfg.name, graph['n_kv'], graph['z_sep'], cfg.name, n_kv, bool(z_sep)))
    nw = PT.consumers(plan)
    ap = plan.get('sched') or {}                       # agent compute share as in gen_step.py: sched.agent_share {class: [num, den]} or sched.agent_tiles [tiles per planned op], sched.agent_lag
    agent_lag = ap.get('agent_lag', 8); agent_n = ap.get('agent_tiles', [])
    pend_ag = []
    W = ['w%d' % i for i in range(nw)]
    Ws = set(W)
    v = plan['vtcm']
    reserve = v.get('decode_reserve') or v['ring']
    act_huge = bool((plan.get('qwen35') or {}).get('act_huge'))
    prewalk = bool(plan['stream'].get('prewalk'))
    act_b = Q.ACT_HUGE if act_huge else Q.ACT_BIG
    # same rule as sched/ms/q35.py lower() and md_pf_batch_begin: per-thread scratch + activation area (+ fuse area, larger with act_huge) (+ the prewalk probe sink of 4 KiB)
    scr = Q.RING_SCRATCH if not (act_huge or prewalk) else 2048 + act_b + (Q.FUSE_HUGE if act_huge else 32 * 1024) + (4096 if prewalk else 0)
    arena = int(v.get('arena', 0))                     # arena of the step-internal intermediates, taken from the ring (memdec.c ar_area, behind every other area)
    if arena % 4096 or arena < 0:
        raise SystemExit('gen_q35: vtcm.arena must be a multiple of 4096 bytes')
    OPTS = plan_opts(plan)
    CSS = (plan.get('qwen35') or {}).get('conv_state', 'worker')   # conv state read: worker (the unit's own DMA) | stream (agent-chain items in the ring)
    if CSS not in ('worker', 'stream'):
        raise SystemExit('gen_q35: qwen35.conv_state %r: worker | stream' % CSS)
    CSS = CSS == 'stream'
    CWB = 0
    if 'conv_wb' in OPTS:                              # option 2: the persistent conv windows live in the reserve; the ring shrinks by them (plan vtcm.conv_wb must state the bytes)
        CW, CWB = conv_wb_bytes(cfg, PT.consumers(plan))
        if int(v.get('conv_wb', -1)) != CWB:
            raise SystemExit('gen_q35: qwen35.conv_wb agent needs vtcm.conv_wb = %d (bytes of 2 x %d workers x %d B windows, 4 KiB rounded), plan has %r' % (CWB, PT.consumers(plan), CW, v.get('conv_wb')))
        cwb_lag = int(ap.get('conv_wb_lag', 256))     # plan sched.conv_wb_lag: agent items between the end of a conv unit and the write-back of its window (the agent waits for the unit there)
    elif v.get('conv_wb'):
        raise SystemExit('gen_q35: vtcm.conv_wb without qwen35.conv_wb agent')
    RB = 0; KVB = 0
    if 'gdn_rec_buf' in OPTS:                         # option 4: the records land in a per-worker double buffer behind the ring (the ring holds weights only); the ring shrinks by it
        RB = rec_buf_bytes(cfg, PT.consumers(plan)) if cfg.ssm_heads else 0
        if plan['stream'].get('kv') == 'records':     # KVBUF: the K / V records of one FA land behind the ring as well (after the GDN part): they never hold the ring head (head-of-line)
            KVB = -(-2 * ((n_kv + 63) // 64) * 64 * cfg.n_head_kv * cfg.head_dim * 2 // 4096) * 4096
        RB += KVB
        if int(v['gdn_rec_buf']) != RB:
            raise SystemExit('gen_q35: vtcm.gdn_rec_buf must be %d bytes (GDN records 2 x %d workers x one record + K / V records of one FA %d), plan has %r' % (RB, PT.consumers(plan), KVB, v['gdn_rec_buf']))
    SP = static_placement(plan)                        # where each static class lives ('stream': an agent-chain item every step; 'resident': own VTCM region)
    if CSS and SP['conv_k'] != 'stream':
        raise SystemExit('gen_q35: qwen35.conv_state stream needs the conv kernels in the stream placement (stream.static conv_k stream): the state items follow the kernel items of the conv op')
    stat = static_reads(plan, ops, SP) if any(v in ('stream', 'resident') for v in SP.values()) else {}
    PL = row_placement(plan, ops, stat, SP)            # per-row placement (class default, stream.static_rows overrides)
    RES_OFF = {}; RES = 0                              # resident static rows (op, slot) -> offset in region 'sres'; the ring shrinks by them
    for oi, sl in sorted(stat.items()):
        for (slot, nb, cls) in sl['rows']:
            if PL[(oi, slot)] == 'resident': RES_OFF[(oi, slot)] = RES; RES += (nb + UNIT - 1) // UNIT * UNIT
    RES_ROWS = [(oi, slot, RES_OFF[(oi, slot)], nb) for oi, sl in sorted(stat.items()) for (slot, nb, cls) in sl['rows'] if PL[(oi, slot)] == 'resident']   # the table's resident list (op, slot, offset in sres, bytes)
    if RES or any(v == 'resident' for v in SP.values()) or 'static' in v:   # vtcm.static = the resident area's bytes (memdec.c carves MDC_STAT of that size from the reserve; the ring shrinks by it)
        if int(v.get('static', 0)) != RES:
            raise SystemExit('gen_q35: stream.static resident needs vtcm.static = %d (bytes of the resident static rows, 128-B aligned each), plan has %r' % (RES, v.get('static')))
    IS = islot_bytes(plan, cfg)                        # private input slots of the armed step (step.varm): memdec.c carves MDC_ISLOT from the reserve, the ring shrinks by it
    ring_units = (reserve - scr - arena - CWB - RB - IS - RES) // UNIT
    sg = plan['stream'].get('sync_group', 8)
    min_sg = int(os.environ.get('Q35_MIN_SYNC_GROUP', '1'))   # lower bound of the release guard: a ring cell is reissued only after the consumer finished sg - 1 later actions (sync_group 1 = right after the tile's own release; H-REL). Default 1 until the SG4 block (6.37) has decided; plans are checked against the bound.
    if int(v.get('arena', 0)) and sg < 2:
        raise SystemExit('gen_q35: an arena plan needs stream.sync_group >= 2 (reissue distance of a released ring cell, task 2 item 8)')
    if sg < min_sg:
        raise SystemExit('gen_q35: stream.sync_group %d is below the release-guard bound Q35_MIN_SYNC_GROUP=%d (a ring cell would be reissued right after the consumer released it, without a guard)' % (sg, min_sg))
    B = Builder(['main'] + W + ['agent', 'host'], group=sg, sync_round=plan['stream'].get('sync_round', 'group'))   # MX: plan stream.sync_round
    B.host_poll = bool(plan.get('host', {}).get('oppoll', False))
    mrel = plan['stream'].get('main_release', 'group')
    if mrel not in ('group', 'exact'):
        raise SystemExit('gen_q35: stream.main_release: group | exact (got %r)' % (mrel,))
    if mrel == 'exact':
        B.exact_rel = frozenset(['main'])   # agent waits on main's static-row releases are not rounded to main's next action
    B.visible = ('L0', 'L1', 'reply', 'V', 'Kc', 'Vc')
    B.fam = lambda p, c: 'j' if ('host' in (p, c)) or (p == 'main' and c in Ws) or (c == 'main' and p in Ws) else 'c'
    descf = plan['stream'].get('desc', {})
    D, F, hd, Hk, H = cfg.d_model, cfg.d_ff, cfg.head_dim, cfg.n_head_kv, cfg.n_head
    kvrow = Hk * hd * 2
    blkb = 64 * kvrow
    nblk = (n_kv + 63) // 64
    # part 2: plan stream.kv = records: the K / V blocks of every FA (64 rows of the full window each, K0, V0, K1, V1,...) are items of the agent stream
    # (item kind KV), issued in front of the tiles of the layer's qkv GEMV; every FA worker consumes all of them block by block (the block-outer FA, kernels.fa bo);
    # the current row is merged from the SET_ROWS rows (kernels.fa_cur on), the stale cell of the current token in the block copies is never read by the FA
    KVREC = (plan['stream'].get('kv') == 'records')
    KFA = (plan.get('kernels') or {})
    if KVREC and not (KFA.get('fa') == 'bo' and KFA.get('fa_cur') == 'on'):
        raise SystemExit('gen_q35: stream.kv records needs kernels.fa bo and kernels.fa_cur on (the block copies are issued before SET_ROWS writes the current row; only the FACUR merge reads that row)')
    if not KVREC and KFA.get('fa') in ('bo', 'bo2') and plan['stream'].get('kv') != 'fa0':   # KVOP1: kv fa0 = FA thread 0 copies the K / V into the resident (FASH) area of the op; the unit is the non-record FA form below
        raise SystemExit('gen_q35: kernels.fa %s reads its K / V blocks as agent-stream records: needs stream.kv records' % KFA.get('fa'))
    if KVREC and not KVB and 2 * nblk * blkb + 2 * UNIT > (reserve - scr - arena) * 3 // 4:
        raise SystemExit('gen_q35: stream.kv records: the K / V blocks of one FA (%d B) do not fit three quarters of the ring' % (2 * nblk * blkb))
    kv_items = {}                                      # layer -> [(K item, V item, (ring, off, size) K, ds K, (ring, off, size) V, ds V) per block]
    kv_gop = {}                                        # layer -> gop index of its FA (known after the first body; the items of the first body are patched)
    C, NH = cfg.conv_ch, cfg.ssm_heads
    hb = cfg.state_bytes // NH if NH else 0          # one delta-state head record (a graph without GDN layers has none)
    cs_bytes = (cfg.conv_kernel - 1) * C * 4
    nblkc = C // 32
    bpt = (nblkc + nw - 1) // nw                     # conv channel blocks of 32 per thread (md_convstep: blk_per_thread)
    conv_th = [(i, i * bpt, min(nblkc, (i + 1) * bpt)) for i in range(nw) if i * bpt < nblkc]
    lm_tiles = (cfg.vocab + 31) // 32
    kinds_ = {o.cls for o in ops}
    gdn_only_ = {'gdnprep', 'gnorm', 'conv_wb'} | (set() if KVB else {'gdn_rec_buf'})   # KVBUF: the record buffer also serves the K / V records of a graph without GDN
    if (OPTS & gdn_only_) and 'gdn' not in kinds_:   # a transform's precondition is a property of the graph, not of the family
        raise SystemExit('gen_q35: %s need GDN / conv layers; graph of %s has none' % (sorted(OPTS & gdn_only_), cfg.name))
    if 'attf_arena' in OPTS and 'qk_norm' not in kinds_:
        raise SystemExit('gen_q35: fuse attf_arena is the five-op group rope q / k_norm / rope k / SET_ROWS K / V; graph of %s has no k_norm (a four-op group is not implemented)' % cfg.name)
    if (OPTS & {'gdnprep', 'gnorm'}) and cfg.ssm_heads != cfg.ssm_groups:
        raise SystemExit('gen_q35: fuse gdnprep / gnorm is withdrawn for models with more v heads than k heads (Qwen3.5-4B): its v79 runs were not bit-identical and not reproducible, cause open')
    if 'gnorm' in OPTS and z_sep:
        raise SystemExit('gen_q35: fuse gnorm needs the gated norm right after the GDN op; this model / mode gathers z as its own GEMV between them (z_sep)')
    if OPTS and not int(v.get('arena', 0)):   # (conv_wb: the conv result goes to the arena by HVX store; the unit then has no output DMA but the state read)
        raise SystemExit('gen_q35: fuse %s needs vtcm.arena (the absorbed rows are read and written in VTCM only; no cache maintenance of the absorbed op runs)' % sorted(OPTS))
    absorbed = {}                                      # graph op index of an absorbed op -> graph op index of the GDN op that runs it
    attf = {}                                          # option 3: SET_ROWS V op index -> the ATTF group (rope q, k_norm, rope k, SET_ROWS K, SET_ROWS V)
    AT = 'attf_arena' in OPTS
    B.region('ring', VTCM, ring_units * UNIT + RB)              # option 4: the record buffer is the tail [ring_units, ring_units + RB / UNIT) of the same address range (ring-relative offsets)
    B.region('act', VTCM, act_b)
    if RES:   # resident static rows: one VTCM region, filled once before the first step (outside the timed steps)
        B.region('sres', VTCM, RES)
        B.op('main', 'static_preload', reads=[], writes=[('sres', 0, RES)])
    if model_nsp:
        B.region('fuse', VTCM, 65536)                            # (checker model of qwen35.norm_split): the fuse area of the folded prologue
    B.region('dslot', VTCM, 4096 * CELL)
    B.region('fakv', VTCM, 2 * nblk * blkb)
    cvt = (bpt * 32 * 12 + UNIT - 1) // UNIT * UNIT          # per-thread scratch: state slice (12 B / channel), x slice (4 B), kernel slice (16 B), result (4 B)
    cvx = (bpt * 32 * 4 + UNIT - 1) // UNIT * UNIT
    cvk = (bpt * 32 * 16 + UNIT - 1) // UNIT * UNIT
    B.region('cvs', VTCM, nw * cvt); B.region('cvo', VTCM, nw * cvt); B.region('cvx', VTCM, nw * cvx); B.region('cvk', VTCM, nw * cvk); B.region('cvr', VTCM, nw * cvx)
    B.region('kvst', VTCM, 2 * nblk * CELL)                   # completion stamp of every K/V block descriptor (also of a zero-length one): the FA wait names the last descriptor whatever n_past is
    B.region('kvflag', VTCM, CELL)                              # written by kvwait, read by every FA op: the FA depends on the completion of its K/V descriptors even when it reads no cached row (n_past = 0)
    B.region('famask', VTCM, (n_kv * 2 + UNIT - 1) // UNIT * UNIT)
    if OPTS & {'gdnprep', 'gnorm'}:
        B.region('gps', VTCM, nw * GPS)
    if CWB:
        B.region('cwin', VTCM, CWB)                             # persistent conv windows [parity][worker] #: per-worker scratch of the absorbed prep (gate / beta of all heads, q / k rows of the record)
    B.region('W', DRAM, 1); B.external('W', 0, 1)
    for k_ in (0, 1):
        B.region('H%d' % k_, DRAM, 4096)
        B.region('I%d' % k_, VTCM, 4096)
        B.region('L%d' % k_, DRAM, lm_tiles * 128)
    B.region('V', DRAM, CELL); B.region('reply', DRAM, CELL)
    B.region('o_embed', DRAM, D * 4)
    for l in range(cfg.n_layer):
        if cfg.is_fa(l):
            for nm in ('Kc', 'Vc') + (('Kb', 'Vb') if KVREC else ()):    # Kb / Vb (K / V records): read-only mirror of the cache's pre-step content (rule C14 / C15 of check.py)
                B.region('%s%d' % (nm, l), DRAM, n_kv * kvrow); B.external('%s%d' % (nm, l), 0, n_kv * kvrow)
        else:
            for s_ in (0, 1):
                B.region('S%d.%d' % (l, s_), DRAM, cfg.state_bytes); B.region('CS%d.%d' % (l, s_), DRAM, cs_bytes)
            B.external('S%d.0' % l, 0, cfg.state_bytes); B.external('CS%d.0' % l, 0, cs_bytes)
    st = {'head': 0, 'k': 0, 'gk': 0, 'uid': 0, 'par': 0}
    items, proto, pref, pend_wb = [], [], {}, []
    P = [0]
    GDN_ROT = int(ap.get('gdn_rot', 0))                # plan sched.gdn_rot: head h of a GDN op runs on worker (h + gdn_rot) % nw (0: worker 0 takes the first record of the op)
    WB_ADV = int(ap.get('wb_adv', 0))                  # plan sched.wb_adv: bytes of stream between the write-back of a state record and the reuse of its ring cells (0: just before the reuse)
    WB_LAG = wb_lag                                    # None: a record is written back at the latest point (just before the stream reuses its ring cells, or at the end of the step); n: after n further items. The write-back waits for the record's consumer, so an early one stalls the agent chain
    ahead_all = []                                     # for the meta record

    def reg(nm, size):
        if nm not in B.s.regions:
            B.region(nm, DRAM, max(CELL, size))
        return nm

    dcls = descf.get('cls') or {}                       # plan stream.desc.cls {op class: 1d | 2d-576}: descriptor form of the weight tiles of that class (same bytes; the layout is unchanged)
    bad_ = [k_ for k_, v_ in dcls.items() if v_ not in ('1d', '2d-576')]
    if bad_:
        raise SystemExit('gen_q35: stream.desc.cls %r: forms are 1d | 2d-576' % bad_)
    MERGE = {k_: int(v_) for k_, v_ in (ap.get('item_merge') or {}).items()}   # plan sched.item_merge {op class: k}: k consecutive tiles of one weight in one agent descriptor (k >= 1)
    if any(v_ < 1 for v_ in MERGE.values()):
        raise SystemExit('gen_q35: sched.item_merge: k >= 1 per class')

    def form_of(label, nbytes, cls=None):
        cls = cls or st.get('gcls')
        if cls in dcls and nbytes % 576 == 0 and not (label.startswith('gdnr') or label.startswith('st.') or label.startswith('ck.') or label.startswith('cst.')):
            return dcls[cls]
        if label.startswith('lm_head'):
            return {'split': '1d'}.get(descf.get('lm_head', '1d'), descf.get('lm_head', '1d'))   # split: the split tile-row layout, one 1-D descriptor per tile row (as 1d)
        if label.startswith('kvr '):
            return '1d'
        if label.startswith('gdnr') or label.startswith('st.') or label.startswith('ck.'):
            return '1d'
        return descf.get('fast', '2d-576') if nbytes % 576 == 0 else '1d'

    def flush_agent(force=False):
        while pend_ag and (force or pend_ag[0][0] <= st['k'] - 1 - agent_lag):
            _, nm_, rd_, wr_ = pend_ag.pop(0)
            B.op('agent', nm_, reads=rd_, writes=wr_)

    def issue_wb(e):
        pend_wb.remove(e)
        st['last_wb'] = e['dst']
        B.dma('agent', e['name'], ('ring', e['off'], e['sz']), e['dst'])

    def wb_pending(upto_k=None, lo=None, hi=None):
        for e in list(pend_wb):
            if (upto_k is not None and WB_LAG is not None and e['k'] + WB_LAG <= upto_k) or (lo is not None and e['off'] < hi and lo < e['off'] + e['sz']):
                issue_wb(e)

    pend_cwb = []

    def cwb_pending(upto_k=None):
        while pend_cwb and (upto_k is None or pend_cwb[0]['k'] + cwb_lag <= upto_k):
            e = pend_cwb.pop(0)
            B.dma('agent', e['name'], e['src'], e['dst'])

    def raw_dma(k, label, srcf, nbytes, g, par, fixed=None):
        src = srcf(par)
        if pend_cwb:
            cwb_pending(k)
        units = max(1, math.ceil(nbytes / UNIT))
        wb_pending(upto_k=k)
        if fixed is not None:                                # option 4: a record at its slot of the worker's double buffer; the record that held the slot is written back first
            wb_pending(lo=fixed, hi=fixed + units * UNIT)
            off = fixed
            ds = ('dslot', (k % 4096) * CELL, CELL)
            form = form_of(label, nbytes)
            B.dma('agent', '%s #%d|%s' % (label, k, form), src, ('ring', off, units * UNIT), extra_writes=[ds])
            it = dict(off=off // UNIT, bytes=nbytes, form=form, g=g)
            if len(items) == k:
                items.append(it); proto.append((label, srcf, nbytes, g, fixed, None))
            else:
                assert items[k] == it and proto[k][0] == label and proto[k][2:4] == (nbytes, g), 'item %d differs from the first body: %s vs %s' % (k, items[k], it)
            return k, off, units * UNIT, ds
        at = st['head']
        if at + units > ring_units:
            at = 0
        wb_pending(lo=at * UNIT, hi=(at + units) * UNIT + WB_ADV)  # a record cell is written back before the stream reuses it, WB_ADV bytes of stream earlier: the completion wait before the reuse is then satisfied while the agent keeps issuing (it would otherwise drain the chain in a stream-bound phase)
        if WB_ADV and (at + units) * UNIT + WB_ADV > ring_units * UNIT:
            wb_pending(lo=0, hi=(at + units) * UNIT + WB_ADV - ring_units * UNIT)
        st['head'] = at + units
        off = at * UNIT
        ds = ('dslot', (k % 4096) * CELL, CELL)          # completion stamp cell of item k (the same in every step: the programs do not depend on the history)
        form = items[k]['form'] if k < len(items) else form_of(label, nbytes)   # a re-issued item (prefetched head, later step) keeps the form of its first issue (stream.desc.cls)
        B.dma('agent', '%s #%d|%s' % (label, k, form), src, ('ring', off, units * UNIT), extra_writes=[ds])
        it = dict(off=off // UNIT, bytes=nbytes, form=form, g=g)
        if len(items) == k:
            items.append(it); proto.append((label, srcf, nbytes, g, None, None))
        else:
            assert items[k] == it and proto[k][0] == label and proto[k][2:4] == (nbytes, g), 'item %d differs from the first body: %s vs %s' % (k, items[k], it)
        return k, off, units * UNIT, ds

    def raw_group(k0, specs, par, cls):
        """ item merge: the items k0.. k0 + n - 1 (consecutive tiles of one weight: contiguous in DRAM , here, in the ring) land by ONE agent descriptor
        every item keeps its own ring range, completion stamp and consumer"""
        n = len(specs)
        units = [max(1, math.ceil(nb / UNIT)) for (_, _, nb, _) in specs]
        tot = sum(units)
        if pend_cwb:
            cwb_pending(k0)
        wb_pending(upto_k=k0)
        at = st['head']
        if at + tot > ring_units:
            at = 0
        wb_pending(lo=at * UNIT, hi=(at + tot) * UNIT + WB_ADV)
        if WB_ADV and (at + tot) * UNIT + WB_ADV > ring_units * UNIT:
            wb_pending(lo=0, hi=(at + tot) * UNIT + WB_ADV - ring_units * UNIT)
        st['head'] = at + tot
        label = specs[0][0]
        form = items[k0]['form'] if k0 < len(items) else form_of(label, specs[0][2], cls)
        dss = [('dslot', ((k0 + j) % 4096) * CELL, CELL) for j in range(n)]
        B.dma('agent', '%s #%d+%d|%s' % (label, k0, n, form), specs[0][1](par), ('ring', at * UNIT, tot * UNIT), extra_writes=dss)
        out = []; o_ = at
        for j, (lb, sf, nb, g) in enumerate(specs):
            k = k0 + j
            it = dict(off=o_, bytes=nb, form=form, g=g)
            if len(items) == k:
                items.append(it); proto.append((lb, sf, nb, g, None, (k0, n, cls)))
            else:
                assert items[k] == it and proto[k][0] == lb and proto[k][2:4] == (nb, g), 'item %d differs from the first body: %s vs %s' % (k, items[k], it)
            out.append((k, o_ * UNIT, units[j] * UNIT, dss[j])); o_ += units[j]
        return out

    def dma_group(specs, cls):
        k0 = st['k']; st['k'] += len(specs)
        if k0 in pref:
            assert all(k0 + j in pref for j in range(len(specs))), 'a merged item group straddles the prefetched head'
            return [pref.pop(k0 + j) for j in range(len(specs))]
        return raw_group(k0, specs, st['par'], cls)

    def dma_item(label, srcf, nbytes, g, fixed=None):
        """srcf(parity) -> source range of the item for a step of that parity (state records read slot n mod 2)"""
        k = st['k']; st['k'] += 1
        if k in pref:
            r = pref.pop(k)
            assert proto[k][0] == label and proto[k][2:4] == (nbytes, g), 'prefetched item %d is not the body item' % k
            return r
        return raw_dma(k, label, srcf, nbytes, g, st['par'], fixed)

    Hh = lambda n: ('H%d' % (n % 2), 0, 4096)
    Ii = lambda n: ('I%d' % (n % 2), 0, 4096)
    Ll = lambda n: ('L%d' % (n % 2), 0, lm_tiles * 128)
    Vv = ('V', 0, CELL)

    def body(n, role, inp, ahead_in):
        """one decode step: reads version n of the state, writes version n + 1; returns the agent-ahead items issued at its tail"""
        st['uid'] += 1
        uid = st['uid']
        r, w = n % 2, (n + 1) % 2
        rerun = role == 'final' and inp[0].startswith('H') and spec and n in misses
        if bug == 'rerun_slot' and rerun:
            r = w
        st['par'] = r
        p = n_past + n
        B.cur_ver, B.cur_role, B.cur_step = n, role, n
        if ahead_in is None:
            st['head'] = 0
            assert not pref
        else:
            assert ahead_in['ver'] == n and set(pref) == set(range(len(ahead_in['cells']))), 'agent-ahead items do not belong to step %d' % n
        st['k'] = 0; st['last_wb'] = None; st['nconv'] = 0; st['rbc'] = [0] * nw
        B.region('ctl_begin%d' % uid, VTCM, CELL)
        B.boundary()
        B.op('main', 'dsp_begin', reads=[inp], writes=[('ctl_begin%d' % uid, 0, CELL)])
        B.op('agent', 'agent_start', reads=[('ctl_begin%d' % uid, 0, CELL)])
        B.op('main', 'embed', reads=[(inp[0], 0, 64)], writes=[('o_embed', 0, D * 4)])
        x = 'o_embed'
        xn = None
        gops = []
        o_ = {}                                        # per-layer named regions

        xr = {}                                        # graph op index of the consumer -> ring reads of the static items it consumes (main thread)

        def static_items(o, own=False):
            """SD stream placement: the static rows op o's kernel reads (manifest) become agent-chain items right here, i.e. before the consumer's first weight tile;
            the consumer is op o itself, or the next op when o is folded into it (MD_SKIP: the GEMV prologue / the rope reads them).
            own: the ring reads are returned for the worker parts that read them instead of a main-thread action"""
            sl = stat.get(o.idx)
            if not sl:
                return []
            g = len(gops); first = st['k']
            cons = o.idx + 1 if sl['folded'] else o.idx
            if AT and o.cls == 'qk_norm':                       # option 3: the folded k_norm's gamma is read by the ATTF dispatch at SET_ROWS V (idx + 3); Qwen3's folded q_norm (before rope_q) by the same dispatch (idx + 5)
                cons = o.idx + (5 if o.name.endswith('q_norm') else 3)
            rr = []
            for (slot, nb, cls) in sl['rows']:
                if PL[(o.idx, slot)] == 'resident':   # read in place from the resident region (no agent item)
                    rr += [('sres', RES_OFF[(o.idx, slot)], nb)]; continue
                k, off, sz, ds = dma_item('st.%d.%d' % (o.idx, slot), lambda par: ('W', 0, 1), nb, g)
                rr += [('ring', off, sz), ds]
            if not own:
                xr.setdefault(cons, []).extend(rr)
            if st['k'] > first: gops.append(dict(kind='stat', first=first, n=st['k'] - first, name=o.name, cons=cons, slots=[r[0] for r in sl['rows'] if PL[(o.idx, r[0])] != 'resident']))
            return rr

        cjoin = []   # the conv op's join (work_queue_run returns after every worker's conv job, thread_b included): the next main-thread op reads every unit's drain token

        def M(o, name, reads, writes):
            rr_ = xr.pop(o.idx, [])
            B.op('main', name, reads=list(reads) + rr_ + cjoin, writes=writes)
            cjoin.clear()
            B.release('consumed ' + name, rr_)   # (C14): the main thread's static rows are released after their consumer action

        def wt_max(o):
            return max(wt.trow_ddr for wt in o.weights)

        def gemv(o, srcs, outn):
            g = len(gops); first = st['k']
            ksz = o.weights[0].K
            rr_ = xr.pop(o.idx, [])
            actw = [('act', 0, min(ksz // 32 * 1280, act_b))]
            nsp_ = model_nsp and (plan.get('qwen35') or {}).get('norm_split') and any(r[0] == 'ring' for r in rr_)
            if nsp_:
                # (checker model of qwen35.norm_split, C14): pass 1 on main consumes the static rows (gamma) and md_q_main_quant_done releases their cells
                # before the fork; pass 2 runs in every worker's quant task. model_nsp 'pre' = the sd3ql runtime (the tasks read the gamma in the ring),
                # 'fix' = the gamma copied into the fuse area by main before the release (the tasks read the copy)
                fz = ('fuse', 0, ksz * 4)
                B.op('main', 'quant1 ' + o.name, reads=list(srcs) + rr_, writes=[fz] if model_nsp == 'fix' else [])
                B.release('quant_done ' + o.name, rr_)
                for w_ in W:
                    B.op(w_, 'quant2 ' + o.name, reads=list(srcs) + ([fz] if model_nsp == 'fix' else [r for r in rr_ if r[0] == 'ring']), writes=actw)
            else:
                B.op('main', 'quant ' + o.name, reads=list(srcs) + rr_, writes=actw)
                B.release('quant_done ' + o.name, rr_)
            t = 0; off_out = 0
            label = 'lm_head' if o.name.endswith('lm_head') else o.name
            ntile = sum(x.n_ct for x in o.weights)
            shr = (ap.get('agent_share') or {}).get(o.cls)
            na = (ntile * shr[0] // shr[1]) if shr else (agent_n[g] if g < len(agent_n) else 0)
            st['gcls'] = o.cls
            w0s_ = (ap.get('w0_share') or {}).get(o.cls)                     # KVOP1 follow-up: skew-aware static assignment (the main thread's serial work around +add ops makes w0 the last worker)
            w0s_ = float(w0s_) if w0s_ is not None else None
            wcred_ = [0.0] * nw
            mk = MERGE.get(o.cls, 1)
            if mk > 1:
                mk = max(1, min(mk, 262080 // wt_max(o)))                 # DMAPACK1: one descriptor <= 4095 x 64 B
            for wt in o.weights:
                grp_ = []
                for c in range(wt.n_ct):
                    if mk > 1 and not grp_:                                # item merge: the next min(k, rest) tiles of this weight by one descriptor
                        nn = min(mk, wt.n_ct - c)
                        grp_ = dma_group([(label + '.' + wt.name, lambda par: ('W', 0, 1), wt.trow_ddr, g)] * nn, o.cls) if nn > 1 else []
                    is_ag = na and ((t + 1) * na // ntile > t * na // ntile)       # even spread of the agent's tiles over the op
                    if is_ag:
                        th = 'agent'
                    elif w0s_ is not None:                                     # sched.w0_share: smooth weighted round robin, worker 0 (the main thread) at weight w0s_, the others at 1
                        for i_ in range(nw): wcred_[i_] += w0s_ if i_ == 0 else 1.0
                        i_ = max(range(nw), key=lambda j_: wcred_[j_]); wcred_[i_] -= (w0s_ + nw - 1); th = W[i_]
                    else:
                        th = W[(t - (t + 1) * na // ntile if na else t) % nw]
                    t += 1
                    if grp_:
                        k, off, sz, ds = grp_.pop(0)
                    else:
                        k, off, sz, ds = dma_item(label + '.' + wt.name, lambda par: ('W', 0, 1), wt.trow_ddr, g)
                    rd = [('ring', off, sz), ds, ('act', 0, min(wt.K // 32 * 1280, act_b))]; wr = [(outn, off_out + c * 128, 128)]
                    if is_ag:
                        pend_ag.append((k, 'gemv %s[%d] #%d @%d' % (wt.name, c, k, g), rd, wr))
                    else:
                        B.op(th, 'gemv %s[%d] #%d @%d' % (wt.name, c, k, g), reads=rd, writes=wr)
                    flush_agent()
                off_out += wt.n_ct * 128
            flush_agent(True)                                              # the agent's tiles finish inside their op (the op's join waits for them)
            st['gcls'] = None
            gops.append(dict(kind='gemv', first=first, n=st['k'] - first, name=o.name, K=ksz, nws=[wt.n_ct for wt in o.weights]))

        for o in ops:
            B.cur_gop = o.idx
            nm = 'o%d' % o.idx
            L = o.layer
            c = o.cls
            ab = c in OPTS                                               # this op is absorbed by the GDN worker unit
            if c != 'conv':
                o_['st_' + c] = static_items(o, own=ab)
            if c == 'rms_norm':
                reg(nm, D * 4); M(o, o.name, reads=[(x, 0, D * 4)], writes=[(nm, 0, D * 4)]); xn = nm
            elif c == 'gqkv':
                reg(nm, sum(wt.n_ct for wt in o.weights) * 128); gemv(o, [(xn, 0, D * 4)], nm); o_['gqkv'] = nm
                o_['alpha_off'] = (C // 32) * 128; o_['z_off'] = (C // 32 + 2) * 128
            elif c == 'conv':
                reg(nm, C * 4)
                g = len(gops)
                gops.append(dict(kind='conv', first=st['k'], n=0, name=o.name))
                src, dst = 'CS%d.%d' % (L, r), 'CS%d.%d' % (L, w)
                ckr = {}
                if SP['conv_k'] == 'stream':                             # the kernel slices are agent-chain items (one per worker slice, in worker order), read in the ring
                    for (i, b0, b1) in conv_th:
                        k, off, sz_, ds = dma_item('ck.%d.%d' % (L, i), lambda par: ('W', 0, 1), (b1 - b0) * 32 * 16, g)
                        ckr[i] = [('ring', off, sz_), ds]
                    gops[g]['n'] = st['k'] - gops[g]['first']
                csr = {}
                if CSS:                                                  # (qwen35.conv_state stream): the state slices are agent-chain items behind the kernel slices (worker order), read in the
                    for (i, b0, b1) in conv_th:                          # ring: the conv unit has no state-read DMA on its own queue (measured: ~9 of its ~10.5 us are waits for those DMAs, queued
                        sl, sz = b0 * 32 * 12, (b1 - b0) * 32 * 12       # behind the agent chain on the same engine;)
                        k, off, sz_, ds = dma_item('cst.%d.%d' % (L, i), lambda par, L=L, sl=sl, sz=sz: ('CS%d.%d' % (L, par), sl, sz), sz, g)
                        csr[i] = [('ring', off, sz_), ds]
                    gops[g]['ncs'] = len(csr)
                    gops[g]['n'] = st['k'] - gops[g]['first']
                for (i, b0, b1) in conv_th:
                    th = W[i]
                    sl, sz = b0 * 32 * 12, (b1 - b0) * 32 * 12
                    qo, qs = b0 * 128, (b1 - b0) * 128
                    if i not in csr:
                        B.dma(th, 'cs_in %d.%d' % (L, i), (src, sl, sz), ('cvs', i * cvt, sz))
                    B.dma(th, 'cx_in %d.%d' % (L, i), (o_['gqkv'], qo, qs), ('cvx', i * cvx, qs))                      # x slice of the qkv GEMV output
                    if i not in ckr:
                        B.dma(th, 'ck_in %d.%d' % (L, i), ('W', 0, 1), ('cvk', i * cvk, (b1 - b0) * 32 * 16))            # F32 kernel slice (weights) on the worker's own chain
                par_ = st['nconv'] & 1; st['nconv'] += 1
                for (i, b0, b1) in conv_th:
                    th = W[i]
                    sl, sz = b0 * 32 * 12, (b1 - b0) * 32 * 12
                    qo, qs = b0 * 128, (b1 - b0) * 128
                    kr = ckr[i] if i in ckr else [('cvk', i * cvk, (b1 - b0) * 32 * 16)]
                    win = ('cwin', (par_ * nw + i) * CW, sz) if CWB else ('cvo', i * cvt, sz)
                    sr = csr[i] if i in csr else [('cvs', i * cvt, sz)]
                    B.op(th, 'conv %d.%d @%d' % (L, i, g), unit=True, reads=sr + [('cvx', i * cvx, qs)] + kr,
                         writes=[('cvr', i * cvx, qs), win])
                    if CWB:                                              # the new window stays in its persistent VTCM slot; the agent writes it back cwb_lag items later
                        pend_cwb.append(dict(k=st['k'], name='cwb %d.%d' % (L, i), src=win, dst=(dst, sl, sz)))
                    else:
                        B.dma(th, 'cs_out %d.%d' % (L, i), win, (dst, sl, sz))
                    B.dma(th, 'cr_out %d.%d' % (L, i), ('cvr', i * cvx, qs), (nm, qo, qs))
                    B.op(th, 'cs_drain %d.%d' % (L, i), reads=([] if CWB else [(dst, sl, sz)]) + [(nm, qo, qs)],          # the op returns only after its output DMAs completed (dma_queue pop)
                         writes=[('cvr', i * cvx, qs)])                    # end of the unit (the result scratch is free again): the join token of the conv op
                    cjoin.append(('cvr', i * cvx, qs))
                o_['conv'] = nm
            elif c == 'gdnprep':
                reg(nm, (cfg.ssm_inner + 2 * cfg.ssm_groups * cfg.ssm_state + 2 * NH) * 4)
                if ab:                                                    # no main-thread action; each GDN worker prepares what its records read (gprep below)
                    absorbed[o.idx] = o.idx + 1
                    o_['prep_in'] = [(o_['conv'], 0, C * 4), (o_['gqkv'], o_['alpha_off'], 256)] + o_['st_gdnprep']
                else:
                    M(o, o.name, reads=[(o_['conv'], 0, C * 4), (o_['gqkv'], o_['alpha_off'], 256)], writes=[(nm, 0, B.s.regions[nm].size)])
                o_['prep'] = nm
            elif c == 'gdn':
                reg(nm, cfg.ssm_inner * 4)
                g = len(gops); first = st['k']
                src, dst = 'S%d.%d' % (L, r), 'S%d.%d' % (L, w)
                pab = 'gdnprep' in OPTS
                if pab:                                                   # every worker computes gate / beta of all heads (elementwise, bit-identical for any subset) into its own scratch
                    for wi in sorted({h % nw for h in range(NH)}):        # and the q / k rows of each record it consumes (no cross-worker edge)
                        B.op(W[wi], 'gprep %d.%d @%d' % (L, wi, g), reads=o_['prep_in'], writes=[('gps', wi * GPS, GPS)], unit=True)
                for h in range(NH):
                    fx = None
                    if RB:                                                # option 4: slot (worker, record count parity) of the double buffer
                        fx = ring_units * UNIT + ((h % nw) * 2 + st['rbc'][h % nw] % 2) * hb; st['rbc'][h % nw] += 1
                    k, off, sz, ds = dma_item('gdnr.%d' % L, lambda par, L=L, h=h: ('S%d.%d' % (L, par), h * hb, hb), hb, g, fx)
                    pin = [('gps', (h % nw) * GPS, GPS), (o_['conv'], 0, C * 4)] if pab else [(o_['prep'], 0, B.s.regions[o_['prep']].size)]
                    B.op(W[(h + (0 if (RB or pab or 'gnorm' in OPTS) else GDN_ROT)) % nw], 'gdn %d.%d #%d @%d' % (L, h, k, g), reads=[('ring', off, sz), ds] + pin,
                         writes=[(nm, h * 512, 512), ('ring', off, sz)], unit=True)
                    pend_wb.append(dict(k=k, off=off, sz=sz, dst=(dst, h * hb, hb), name='gdnwb %d.%d' % (L, h)))
                gops.append(dict(kind='gdn', first=first, n=st['k'] - first, name=o.name, absorb=(1 if pab else 0) | (2 if 'gnorm' in OPTS else 0)))
                o_['gdn'] = nm; o_['gdn_g'] = g; o_['gdn_op'] = o.idx
            elif c == 'z':                                               # z_sep: the gate GEMV is its own planned op after the GDN op (its input is the attn_norm output)
                reg(nm, sum(wt.n_ct for wt in o.weights) * 128); gemv(o, [(xn, 0, D * 4)], nm); o_['z'] = nm
            elif c == 'gnorm' and ab:                                    # each GDN worker applies the gated norm to its own heads' rows at the end of its unit
                reg(nm, cfg.ssm_inner * 4)
                Sv = cfg.ssm_inner // NH
                assert o.idx == o_['gdn_op'] + 1, 'gnorm absorbed: the op must follow the GDN op'
                absorbed[o.idx] = o_['gdn_op']
                for wi in sorted({h % nw for h in range(NH)}):
                    hs = [h for h in range(NH) if h % nw == wi]
                    B.op(W[wi], 'gnp %d.%d @%d' % (L, wi, o_['gdn_g']), unit=True, reads=[(o_['gdn'], h * Sv * 4, Sv * 4) for h in hs] + [(o_['gqkv'], o_['z_off'] + h * Sv * 4, Sv * 4) for h in hs] + o_['st_gnorm'],
                         writes=[(nm, h * Sv * 4, Sv * 4) for h in hs])
                o_['gnorm'] = nm
            elif c == 'gnorm':
                reg(nm, cfg.ssm_inner * 4)
                M(o, o.name, reads=[(o_['gdn'], 0, cfg.ssm_inner * 4), ((o_['z'], 0, cfg.ssm_inner // 32 * 128) if z_sep else (o_['gqkv'], o_['z_off'], cfg.ssm_inner // 32 * 128))], writes=[(nm, 0, cfg.ssm_inner * 4)]); o_['gnorm'] = nm
            elif c in ('sout+add', 'down+add', 'wo+add'):
                reg(nm, sum(wt.n_ct for wt in o.weights) * 128)
                src = {'sout+add': o_.get('gnorm'), 'wo+add': o_.get('gm', o_.get('fa')), 'down+add': o_.get('h')}[c]   # wo: the gated FA output, or the FA output
                gemv(o, [(src, 0, B.s.regions[src].size), (x, 0, D * 4)], nm); x = nm
            elif c == 'gate_up':
                reg(nm, sum(wt.n_ct for wt in o.weights) * 128); gemv(o, [(xn, 0, D * 4)], nm); o_['gu'] = nm
            elif c == 'swiglu':
                reg(nm, F * 4); M(o, o.name, reads=[(o_['gu'], 0, B.s.regions[o_['gu']].size)], writes=[(nm, 0, F * 4)]); o_['h'] = nm
            elif c == 'qkv':                                             # full attention: q (with the output gate when the graph has one), v, k
                reg(nm, sum(wt.n_ct for wt in o.weights) * 128); gemv(o, [(xn, 0, D * 4)], nm); o_['qkv'] = nm
                if KVREC:                                                # K / V records of this layer's FA, right behind the qkv tiles (the FA is their consumer; the ring holds them, not the qkv)
                    kv_items[L] = []                                     # source: the alias Kb / Vb = the cache's pre-step content (the DMA may run while SET_ROWS writes row p; FACUR never reads that cell)
                    for b in range(nblk):
                        kvf_ = (lambda j_: ring_units * UNIT + (RB - KVB) + j_ * blkb) if KVB else (lambda j_: None)   # KVBUF: fixed cells of the K / V buffer behind the ring (one FA; the IR orders the reuse)
                        kr = dma_item('kvr K%d.%d' % (L, b), (lambda par, L=L, b=b: ('Kb%d' % L, b * blkb, blkb)), blkb, kv_gop.get(L), kvf_(2 * b))
                        vr = dma_item('kvr V%d.%d' % (L, b), (lambda par, L=L, b=b: ('Vb%d' % L, b * blkb, blkb)), blkb, kv_gop.get(L), kvf_(2 * b + 1))
                        kv_items[L].append((kr[0], vr[0], ('ring', kr[1], kr[2]), kr[3], ('ring', vr[1], vr[2]), vr[3]))
                for k_ in ('qn', 'kn', 'gm'): o_.pop(k_, None)              # the layer's row norms / gate are optional graph ops
                qN = o.weights[0].N                                      # rows of attn_q: 2 H hd with the gate (Qwen3.5), H hd without (Llama 3.x)
                o_['v_off'] = (qN // 32) * 128; o_['k_off'] = (qN // 32 + Hk * hd // 32) * 128
            elif c == 'qk_norm' and o.name.endswith('q_norm'):           # Qwen3: q_norm (RMS_NORM_MUL per head) on the q rows of the projection
                reg(nm, H * hd * 4)
                M(o, o.name, reads=[(o_['qkv'], 0, H * hd // 32 * 128)], writes=[(nm, 0, H * hd * 4)]); o_['qn'] = nm
            elif c == 'rownorm':
                reg(nm, H * hd * 4); M(o, o.name, reads=[(o_['qkv'], 0, 2 * H * hd // 32 * 128 // 2)], writes=[(nm, 0, H * hd * 4)]); o_['qn'] = nm
            elif AT and c in ('rope', 'qk_norm', 'set_rows') and not (c == 'qk_norm' and o.name.endswith('q_norm')):   # option 3: the ATTF group runs as one main-thread dispatch at SET_ROWS V (Qwen3's q_norm precedes the group, as Qwen3.5's q row norm)
                if c == 'rope' and o.name.endswith('rope_q'):
                    reg(nm, H * hd * 4); o_['q'] = nm
                    o_['at'] = dict(ops=[o.idx], r=[(o_['qn'], 0, H * hd * 4)], w=[(nm, 0, H * hd * 4)])
                elif c == 'qk_norm':
                    reg(nm, Hk * hd * 4); o_['kn'] = nm
                    o_['at']['ops'].append(o.idx); o_['at']['r'].append((o_['qkv'], o_['k_off'], Hk * hd // 32 * 128)); o_['at']['w'].append((nm, 0, Hk * hd * 4))
                elif c == 'rope':
                    reg(nm, Hk * hd * 4); o_['k'] = nm
                    o_['at']['ops'].append(o.idx); o_['at']['w'].append((nm, 0, Hk * hd * 4))
                else:
                    isk = o.name.endswith('_k')
                    cache = ('Kc%d' if isk else 'Vc%d') % L
                    reg(nm, kvrow)
                    o_['at']['ops'].append(o.idx)
                    if not isk:
                        o_['at']['r'].append((o_['qkv'], o_['v_off'], Hk * hd // 32 * 128))
                    o_['at']['w'] += [(nm, 0, kvrow), (cache, p * kvrow, kvrow)]
                    if not isk:
                        g_ = o_.pop('at')
                        assert len(g_['ops']) == 5 and g_['ops'] == list(range(o.idx - 4, o.idx + 1)), ('ATTF group', g_['ops'])
                        attf[o.idx] = g_['ops']
                        rd = list(g_['r'])
                        for q_ in g_['ops'][:-1]:
                            rd += xr.pop(q_, [])
                        M(o, o.name, reads=rd, writes=g_['w'])
            elif c == 'rope' and o.name.endswith('rope_q'):             # q after its row norm, or the q rows of the projection (no norm op in the graph)
                qsrc = (o_['qn'], 0, H * hd * 4) if 'qn' in o_ else (o_['qkv'], 0, H * hd // 32 * 128)
                reg(nm, H * hd * 4); M(o, o.name, reads=[qsrc], writes=[(nm, 0, H * hd * 4)]); o_['q'] = nm
            elif c == 'qk_norm':                                         # k_norm
                reg(nm, Hk * hd * 4)
                M(o, o.name, reads=[(o_['qkv'], o_['k_off'], Hk * hd // 32 * 128)], writes=[(nm, 0, Hk * hd * 4)]); o_['kn'] = nm
            elif c == 'rope':                                            # k after its norm, or the k rows of the projection
                ksrc = (o_['kn'], 0, Hk * hd * 4) if 'kn' in o_ else (o_['qkv'], o_['k_off'], Hk * hd // 32 * 128)
                reg(nm, Hk * hd * 4); M(o, o.name, reads=[ksrc], writes=[(nm, 0, Hk * hd * 4)]); o_['k'] = nm
            elif c == 'set_rows' and bug == 'rerun_no_setrows' and rerun:
                pass
            elif c == 'set_rows':
                isk = o.name.endswith('_k')
                cache = ('Kc%d' if isk else 'Vc%d') % L
                reg(nm, kvrow)
                if isk:
                    rd = [(o_['k'], 0, Hk * hd * 4)]
                else:
                    rd = [(o_['qkv'], o_['v_off'], Hk * hd // 32 * 128)]
                M(o, o.name, reads=rd, writes=[(nm, 0, kvrow), (cache, p * kvrow, kvrow)])
            elif c == 'fa' and KVREC:
                reg(nm, H * hd * 4)
                g = len(gops)
                kvl_ = kv_items[L]
                ids_ = [x for blk_ in kvl_ for x in blk_[:2]]
                assert ids_ == list(range(ids_[0], ids_[0] + 2 * nblk)), ('K / V records not consecutive', L, ids_[:4])
                if kv_gop.setdefault(L, g) != g:
                    raise AssertionError('FA of layer %d: gop %d, its records were issued for gop %d' % (L, g, kv_gop[L]))
                for k_ in ids_:                                          # the first body issued them before the FA gop existed
                    items[k_]['g'] = g; proto[k_] = proto[k_][:3] + (g,) + proto[k_][4:]
                gops.append(dict(kind='fa', layer=L, first=ids_[0], n=2 * nblk, name='fa%d' % L))
                B.dma(W[0], 'mask %d @%d' % (L, g), (inp[0], 2048, n_kv * 2), ('famask', 0, n_kv * 2))          # mask row of the step input: thread 0's prologue DMA of the FA job
                curin = [(o_['k'], 0, Hk * hd * 4), (o_['qkv'], o_['v_off'], Hk * hd // 32 * 128)]                 # the current row (K after RoPE, V projection): merged last (FACUR)
                for b, (kk, vk, kr_, kd_, vr_, vd_) in enumerate(kvl_):
                    for i, th in enumerate(W):                           # every worker reads every block (its own query rows); its release of block b follows its block b
                        B.op(th, 'fa b%d #%d #%d @%d' % (b, kk, vk, g), reads=[kr_, kd_, vr_, vd_, ('famask', 0, n_kv * 2), (o_['q'], 0, H * hd * 4)] + (curin if b == nblk - 1 else []),
                             writes=[(nm, (i * 128) % (H * hd * 4), 128)])
                o_['fa'] = nm
            elif c == 'fa':
                reg(nm, H * hd * 4)
                g = len(gops)
                gops.append(dict(kind='fa', layer=L, first=st['k'], n=0, name='fa%d' % L))
                B.dma(W[0], 'mask %d @%d' % (L, g), (inp[0], 2048, n_kv * 2), ('famask', 0, n_kv * 2))          # mask row of the step input (H or the armed slot I)
                cur = fa_form in ('cur', 'window')   # 'window' = the evaluation rule: every step reads the full K / V window (all n_kv rows, masked inside)
                win_full = fa_form == 'window'          # the current row still merges from the projection outputs as in 'cur'
                for cache, tag, base in (('Kc%d' % L, 'K', 0), ('Vc%d' % L, 'V', nblk * blkb)):
                    for b in range(nblk):                                # K/V views on thread 0's chain (plan qwen35.kv = op)
                        stamp = ('kvst', (base // blkb + b) * CELL, CELL)
                        sz = blkb if (win_full or not cur) else min(max(p - 64 * b, 0), 64) * kvrow       # FACUR: only the rows below p (class X under the full-window rule); 'window': whole blocks
                        B.dma(W[0], 'kv%s%d.%d @%d' % (tag, L, b, g), (cache, b * blkb, sz), ('fakv', base + b * blkb, sz), extra_writes=[stamp])
                kvr = [('fakv', 0, p * kvrow), ('fakv', nblk * blkb, p * kvrow)] if (cur and not win_full) else [('fakv', 0, 2 * nblk * blkb)]
                B.op(W[0], 'kvwait %d @%d' % (L, g), reads=kvr + [('famask', 0, n_kv * 2), ('kvst', 0, 2 * nblk * CELL)], writes=kvr + [('kvflag', 0, CELL)], unit=True)
                curin = [(o_['k'], 0, Hk * hd * 4), (o_['qkv'], o_['v_off'], Hk * hd // 32 * 128)] if cur else []      # the current row (K after RoPE, V projection): merged last
                for i, th in list(enumerate(W))[1:] + [(0, W[0])]:        # w0 last: a consumer's wait on w0's kvwait is rounded up to a later signal point of w0 that precedes it in the trace (sync_group), which must not be w0's own FA op
                    B.op(th, 'fa %d.%d @%d' % (L, i, g), reads=kvr + curin + [('kvflag', 0, CELL), ('famask', 0, n_kv * 2), (o_['q'], 0, H * hd * 4)], writes=[(nm, (i * 128) % (H * hd * 4), 128)], unit=True)
                o_['fa'] = nm
            elif c == 'gatemul':
                reg(nm, H * hd * 4)
                M(o, o.name, reads=[(o_['fa'], 0, H * hd * 4), (o_['qkv'], (H * hd // 32) * 128, H * hd // 32 * 128)], writes=[(nm, 0, H * hd * 4)]); o_['gm'] = nm
            elif c == 'wo':                                              # last layer: wo, get_rows on the attention output and on the residual, add
                a_ = o_.get('gm', o_.get('fa'))
                reg(nm, sum(wt.n_ct for wt in o.weights) * 128); gemv(o, [(a_, 0, B.s.regions[a_].size)], nm); o_['wo'] = nm
            elif c == 'get_rows':
                reg(nm, D * 4)
                srcn = o_['wo'] if o.name.endswith('_a') else x
                M(o, o.name, reads=[(srcn, 0, D * 4)], writes=[(nm, 0, D * 4)]); o_[o.name.rsplit('_', 1)[1]] = nm
            elif c == 'add':
                reg(nm, D * 4); M(o, o.name, reads=[(o_['a'], 0, D * 4), (o_['x'], 0, D * 4)], writes=[(nm, 0, D * 4)]); x = nm
            elif c == 'out_norm':
                reg(nm, D * 4); M(o, o.name, reads=[(x, 0, D * 4)], writes=[(nm, 0, D * 4)]); xn = nm
            elif c == 'lm_head':
                gemv(o, [(xn, 0, D * 4)], 'L%d' % r_log(n))
            else:
                raise ValueError('gen_q35: op class %r (%s) has no dataflow rule' % (c, o.name))
        B.cur_gop = -1
        assert not xr, ('static items without a consumer action (manifest fold / op class mismatch)', sorted(xr))
        cwb_pending()                                                    # the windows of the step are written back inside its body (before the record write-backs end it)
        while pend_wb:
            issue_wb(pend_wb[0])
        # commit gate: the state write-backs of the agent chain complete in order, so the completion of the last one covers all of them
        B.region('ctl_wb%d' % uid, VTCM, CELL)
        lw_ = st['last_wb']
        if spec:
            B.op('agent', 'wb_drain', reads=[lw_] if lw_ else [], writes=[('ctl_wb%d' % uid, 0, CELL)])
        out_ahead = None
        if n < nsteps - 1:                                               # XCONT: the agent issues the first P items of the next step at the tail of this one
            if not P[0]:
                run = 0; cnt = 0
                for it in items:
                    u = max(1, math.ceil(it['bytes'] / UNIT))
                    if it['off'] != run or run + u > ring_units:
                        break
                    run += u; cnt += 1
                while cnt and proto[cnt - 1][5] is not None and proto[cnt - 1][5][0] + proto[cnt - 1][5][1] > cnt:   # the head never splits a merged group
                    cnt -= 1
                P[0] = cnt
                assert P[0] > 0
            st['head'] = 0
            B.cur_ver, B.cur_role = n + 1, 'ahead'
            cells = []
            k = 0
            while k < P[0]:
                label, srcf, nbytes, g_, fx_, mg_ = proto[k]
                if mg_ is not None:                                      # a merged group is prefetched as the same one descriptor
                    assert mg_[0] == k
                    for j, r_ in enumerate(raw_group(k, [proto[k + q][:4] for q in range(mg_[1])], (n + 1) % 2, mg_[2])):
                        pref[k + j] = r_; cells.append((r_[1], r_[2]))
                    k += mg_[1]; continue
                pref[k] = raw_dma(k, label, srcf, nbytes, g_, (n + 1) % 2, fx_)
                cells.append((pref[k][1], pref[k][2]))
                k += 1
            B.cur_ver, B.cur_role = n, role
            out_ahead = dict(ver=n + 1, cells=cells)
        if True:                                       # a dropped body ends exactly like a committed one (the program of a body does not depend on its fate)
            B.op('main', 'dsp_end', reads=[Ll(n)], writes=[('reply', 0, CELL)])
        return dict(ahead=out_ahead, gate=('ctl_wb%d' % uid, 0, CELL)), gops

    def r_log(n):
        return n % 2

    def drop_release(n, target, cells, uid_tag, gate=None):
        """drop n: discard version n + 1 and release in bulk the agent-ahead items issued for step `target` (n + 1 after a late miss, n after an early one)"""
        B.cur_ver, B.cur_role = n, 'proto'
        B.boundary()
        B.region('ctl_drop%s' % uid_tag, VTCM, CELL)
        B.op('main', 'drop %d' % n, reads=[Hh(n)] + ([Ii(n)] if spec and n else []) + ([gate] if gate else []), writes=[('ctl_drop%s' % uid_tag, 0, CELL)])
        B.cur_ver, B.cur_role = target, 'release'
        B.op('agent', 'drop_release %d' % n, reads=[('ctl_drop%s' % uid_tag, 0, CELL)] + [('ring', o_, z) for (o_, z) in cells])
        for c_ in cells:
            for k in list(pref):
                if (pref[k][1], pref[k][2]) == c_:
                    pref.pop(k)

    ahead = None
    gops0 = None
    for n in range(nsteps):
        B.cur_ver, B.cur_role, B.cur_step = n, 'proto', n
        B.boundary()
        if n == 0:
            B.op('host', 'host_token 0', writes=[Hh(0)])
        else:
            B.op('host', 'host_token %d%s' % (n, '!miss' if n in misses else ''), reads=([Vv] if spec else [('reply', 0, CELL)]) + [Ll(n - 1)], writes=[Hh(n)])
        armed = spec and n > 0
        if armed:
            B.op('main', 'arm %d' % n, reads=[Ll(n - 1)], writes=[Ii(n)])
        kind = misses.get(n) if armed else None
        inp = Ii(n) if armed else Hh(n)
        if kind is None:
            res, gops = body(n, 'final', inp, ahead)
        elif kind == 'late':
            r1, _ = body(n, 'dropped', inp, ahead)
            a1 = r1['ahead']
            drop_release(n, n + 1, a1['cells'] if a1 else [], 'L%d' % n, gate=r1['gate'])
            res, gops = body(n, 'final', Hh(n), None)
        else:
            drop_release(n, n, ahead['cells'], 'E%d' % n)
            res, gops = body(n, 'final', Hh(n), None)
        ahead = res['ahead']
        if gops0 is None:
            gops0 = gops
        B.cur_ver, B.cur_role = n, 'proto'
        if spec:
            B.boundary()
            B.op('main', 'resolve %d' % n, reads=[Hh(n)] + ([Ii(n)] if armed else []) + [Ll(n), res['gate']], writes=[Vv])
        else:                                          # plain (no speculation): the host's completion signal is the reply word; no V, no resolve
            B.boundary()
        B.op('host', 'host_read %d' % n, reads=[('reply', 0, CELL)] + ([Vv] if spec else []) + [Ll(n)])
    s = B.finalize()
    s.meta.update(dict(layers=cfg.n_layer, n_ops=len(ops), n_kv=n_kv, ring_units=ring_units, n_items=len(items), nsteps=nsteps, xcont_items=P[0], n_past=n_past,
                       misses=misses, spec=spec, z_sep=z_sep, items=items, gops=gops0, hb=hb, kvrow=kvrow, cs_bytes=cs_bytes, lm_tiles=lm_tiles, static=SP, res_cls=sorted({c for oi, sl in stat.items() for (sl_, nb_, c) in sl['rows'] if PL[(oi, sl_)] == 'resident'}),
                       opts=sorted(OPTS), opt=opt_word(plan), absorbed=absorbed, attf=attf, fa_cur=int(KVREC), kv_rec=int(KVREC), alias=({'%sb%d' % (t_, l_): '%sc%d' % (t_, l_) for l_ in range(cfg.n_layer) if cfg.is_fa(l_) for t_ in 'KV'} if KVREC else {}), conv_wb=CWB, cw=CW if CWB else 0, rec_buf=RB, sres=RES, res_rows=RES_ROWS, ir='q35'))
    return s, ops, cfg


if __name__ == '__main__':
    import collections, time
    plan = json.load(open(sys.argv[1]))
    t0 = time.time()
    s, ops, cfg = gen_q35(plan, nsteps=int(sys.argv[3]) if len(sys.argv) > 3 else 1, max_layers=int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != '0' else None)
    m = {k: v for k, v in s.meta.items() if k not in ('items', 'gops')}
    print(dict(collections.Counter(a.kind for a in s.actions)), m, '%.1fs' % (time.time() - t0))
