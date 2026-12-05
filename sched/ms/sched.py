""": bandwidth-first decode scheduler ("DRAM stream as the master timeline") and search baselines.

schedule(): start from any plan (default: stock llama.cpp), simulate, decompose T - bytes/B into stream losses
(attrib.py), and for the largest losses apply the transformations that address that cause; keep the best improving
one; repeat until no transformation of any significant cause improves T. The simulator is the cost oracle; the cause
-> transformation table is the scheduling knowledge (what memdec M2-M5 found by hand).
exhaustive() / random_search(): same knob space, same oracle, for near-optimality checks."""
import itertools, random, os, math
from dataclasses import replace, asdict
from . import variants as V
from multiprocessing import Pool
from . import graph as G, plan as P, sim as S, hw as H, cost as C, attrib as A

KIB, MIB = 1024, 1024 * 1024
FA_OPTS = [('base', False, 'fa0'), ('g2', False, 'fa0'), ('g2', True, 'fa0'), ('g2', True, 'agent'),
           ('bo', True, 'fa0'), ('bo', True, 'agent')]
FA_THR = [(6, 'contig'), (5, 'contig'), (5, 'gqa')]
FUSE = ('fuse_norm', 'fuse_glu', 'fuse_rope', 'fuse_sr', 'fuse_att')

STOCK = P.Plan(name='stock', agent=False, gemv_kernel='base', fa_kernel='base', fa_resident=False, ovh='auto',
               fuse_norm=False, fuse_glu=False, fuse_rope=False, fuse_sr=False, fuse_att=False)

# ---------------------------------------------------------------- evaluation (process-local caches)
_W = {}
ALLOW_WFIRST = True # 'weights-first' placement relies on an unverified allocator effect
NEW_KNOBS = True    # allow the gap17 decisions (descriptor shape, placement, warm start, last-layer fusion)
AMAP = None         # weight-buffer address map (hw.AddrMap) for the model being scheduled
NT = 6              # HVX contexts of the target DSP (v79: 6, v75: 4); plan.fa_threads keeps its symbolic values 6 = all threads, 5 = all but the agent
HW_KW = {}          # machine-model overrides for a model (e.g. 1.7B stream efficiency, tools/v17.py)
# S3-lite (tools/s3lite.py): restrict the knob space to what the memdec build expresses with env flags (tools/plan2env.py)
# add the runtime features (MDSPEC, MDXCONT, MDT1D, FABOS2) and optimise predicted TPOT (OBJ) instead of the DSP batch time
M7 = False
OBJ = None          # f(cfg, n_kv, plan, rt) -> objective (us); None = DSP batch time
EXTRA_CAUSES = None # f(plan) -> [(cause, us)] causes outside the DSP batch (host gap)
T1D3_MAX_ROW = 65536   # bytes; see feasible()
FA_OPTS_M7 = [('bo2', True, 'fa0'), ('bo2', True, 'agent')]
# (tools/plan2file.py): knob space of the plan-file runtime = space + split layout (per-region descriptor shape from the
# startup map) + K/V records + lm_head placed last. Set together with = True. Used by tools/plan2file.py
# (plan files) and tools/s4_sched.py (re-run; env lowering tools/plan2env.py build 'm9').
M9 = False
RING = False       # knob space (dec_reserve: decode-graph weight ring)
TAIL = False       # TAIL knob space (tail_defer / dirty_hi); needs keepl2 from the Q4B space for tail_defer
LEAF = False       # knob space (prewalk: same-chain translation pre-walk of the slow chunks)
Q4B = False        # Q4B knob space (sr_all / kvs_all / keepl2 of the q4b build); off = the space unchanged
FA_OPTS_M9 = [('bo', True, 'records'), ('bo2', True, 'records')]


BATCH_OPTS_OK = False   # plan options whose runtime pieces are not built yet (L): layer-aligned weight buffers (wbuf='layer'), weight stream across DSP batch boundaries (batch_cont); True = what-if / potential plans
VTCM_CHECK = True   # exact per-op VTCM budget of the decode graph (ms/vtcm_check.py, built from the runtime's own layout code); caught the v75 md4p + reserve abort
V75_SPEC_OK = False   # v75: allow speculation / XCONT / deferred tail / HEADLAST (set by v75.install(spec=True))
V75_SAFE = False   # v75 plan-space constraint: no HEADLAST, speculation / XCONT / deferred tail (every crashing v75 config has HEADLAST + MDSPEC + XCONT; no safe one has HEADLAST)
DEV_VARIANTS = None   # set by v75.install / set_device(): allowed variant IDs of the device (ms/variants.py); None = no per-device restriction (S25+ legacy flows)
AGENTX_OK = False  # v75 only (HVX-less 5th-thread DMA agent, MDAGENTX; set by v75.install(agentx=True)): enables the agentx decision
QKN = True         # LLAMA: the model of the current search has q/k norm ops (set by the caller from cfg.qk_norm)


def canon(p):
    """: MDF_ATT only fuses the ROPE/SR-fused ops (S3-lite 3.1), so an ATT plan carries both (same simulated cost)
    LLAMA: without q/k norm (llama arch) the no-norm ATT pattern needs only the SR fusion and there is no ROPE fold"""
    if M9 and p.fuse_att and QKN and not (p.fuse_rope and p.fuse_sr): p = replace(p, fuse_rope=True, fuse_sr=True)
    if M9 and p.fuse_att and not QKN and not p.fuse_sr: p = replace(p, fuse_sr=True)
    if p.fuse_glu and not QKN and not LLAMA_GLU_FUSES: p = replace(p, fuse_glu=False)   # LLAMA (no q/k norm): MDF_GLU is a no-op on the Llama graph (measured, see LLAMA_GLU_FUSES)
    if p.agentx: p = replace(p, agent_tiles=False, fa_threads=5)   # HVX-less agent: never computes tiles; FA on all HVX threads (HTP_MD_FA5)
    if M9 and p.spec and p.host_poll: p = replace(p, host_poll=False)   # plan files of speculative plans run with host polling off (MDPOLL=0 OPPOLL=0), as the hand presets (SCHED_EVAL 1.4)
    return p


def fa_opts():
    return FA_OPTS + (FA_OPTS_M7 if M7 else []) + (FA_OPTS_M9 if M9 else [])


def _ctx(cfg_key, kv_type, kv_rot):
    k = (cfg_key, kv_type, kv_rot, _W.get('fa_q8'), tuple(sorted(HW_KW.items())), AMAP and AMAP.late_from)
    if k not in _W:
        _W[k] = dict(hw=H.HW(**HW_KW), cost=C.Cost(fa_q8=_W.get('fa_q8')), cache={})
    return _W[k]


def evaluate(cfg, n_kv, plan, kv_type='f16', kv_rot=False, want_rt=False):
    w = _ctx(cfg.name, kv_type, kv_rot)
    key = (n_kv, plan.key())
    if key in w['cache'] and not want_rt: return w['cache'][key]
    prog = P.lower(cfg, n_kv, plan, w['cost'], w['hw'], kv_type, kv_rot, amap=AMAP)
    from . import batches as BT
    rt = BT.run(replace(w['hw'], n_threads=w['hw'].n_threads + 1) if plan.agentx else w['hw'], prog, S, record=want_rt or True)
    T = OBJ(cfg, n_kv, plan, rt) if OBJ else rt.t_end
    w['cache'][key] = T
    return (T, rt, prog) if want_rt else T


def _eval_job(a):
    global AMAP
    cfg, n_kv, plan, kv_type, kv_rot, fa_q8, hwkw, amap = a
    _W['fa_q8'] = fa_q8; HW_KW.clear(); HW_KW.update(hwkw); AMAP = amap
    try: return plan, evaluate(cfg, n_kv, plan, kv_type, kv_rot)
    except Exception as e: return plan, float('inf')


def eval_many(cfg, n_kv, plans, kv_type='f16', kv_rot=False, procs=None, fa_q8=None):
    jobs = [(cfg, n_kv, p, kv_type, kv_rot, fa_q8, dict(HW_KW), AMAP) for p in plans]
    if procs == 1 or len(jobs) < 4: return [_eval_job(j) for j in jobs]
    with Pool(procs or min(60, os.cpu_count())) as pool:
        return pool.map(_eval_job, jobs, chunksize=max(1, len(jobs) // (8 * (procs or 60))))


# ---------------------------------------------------------------- feasibility (VTCM partition)
LLAMA_GLU_FUSES = False   # MDF_GLU (SWIGLU folded into ffn_down's activation quantization) does not take effect on Llama graphs: traces of kv3_ll1B show a separate 13.3-13.5 us SWIGLU per layer; True once the runtime folds it


def feasible(cfg, n_kv, p, hw=None, kv_type='f16'):
    if (p.wbuf != 'tensor' or p.batch_cont) and not BATCH_OPTS_OK: return False
    if p.kvl_fa_qk or p.kvl_fa_pv:   # library FA bodies: the exact block-outer bodies at DK 128
        if not (p.fa_x and p.fa_kernel in ('bo', 'bo2') and p.fa_resident and cfg.head_dim == 128): return False
    if p.kvl_fa_qk64 or p.kvl_fa_pv64:
        if not (p.fa_x and p.fa_kernel in ('bo', 'bo2') and p.fa_resident and cfg.head_dim == 64): return False
    if p.kvl_gemv and not (p.agent and p.gemv_kernel == 'md4' and p.layout == 'split'): return False
    if DEV_VARIANTS is not None:
        for op in V.KVL_OPS:
            f = getattr(p, V.KVL_OPS[op])
            if f and ('kvl.' + f) not in DEV_VARIANTS: return False
        for op in ('gemv', 'rope_sr', 'threads', 'fa'):
            vid = V.variant_of(p, op, DEV_VARIANTS)
            if vid is None and V.variant_of(p, op) is not None: return False   # the plan's combination only exists as variants the device does not have
    if p.gemv_pair and not (M9 and p.agent and p.gemv_kernel == 'md4' and p.layout == 'split'): return False
    if p.lm_desc == 'split' and not (M9 and p.agent and p.layout == 'split' and p.gemv_kernel == 'md4'): return False   # MDSPLIT=2: split tile-rows read by the md4 kernel
    if p.agentx and not (AGENTX_OK and p.agent and p.dedicated and p.fa_threads == 5 and not p.agent_tiles): return False
    if V75_SAFE and not V75_SPEC_OK and (p.placement == 'lm-last' or p.spec or p.xcont or p.tail_defer or p.tail_fast): return False   # V75_SPEC_OK (default): spec / XCONT / tail / HEADLAST allowed again after the teardown-flush fix (tests 1-2 passed)
    if (p.sr_all or p.kvs_all) and not Q4B: return False
    if p.keepl2 and not (Q4B or TAIL): return False
    if p.sr_all and not (p.layout == 'split' and p.wdesc == '1d-late'): return False     # SRALL refines the SR1D decision
    if p.kvs_all and p.kv_chain != 'records': return False
    if p.keepl2 and not p.spec: return False
    if (p.tail_defer or p.dirty_hi) and not TAIL: return False                  # TAIL knob space (off = the earlier spaces unchanged)
    if p.dec_reserve and not RING: return False                                 # knob space
    # the probes follow the SR1D decision of the startup maps of every weight buffer (md8_slow) and run on the dedicated agent's
    # chain; plan-file runtime only
    if p.prewalk and not (LEAF and M9 and p.agent and p.dedicated and p.layout == 'split' and p.wdesc == '1d-late' and p.sr_all): return False
    if p.tail_defer and not (p.spec and p.xcont and p.keepl2): return False     # DEFERPW hands the paused agent stream to the next step
    hw = hw or H.HW()
    if not NEW_KNOBS and (p.wdesc != '2d' or p.placement != 'default' or p.warm_start or p.last_fuse): return False
    if not p.agent and (p.wdesc != '2d' or p.warm_start): return False
    if not ALLOW_WFIRST and p.placement == 'weights-first': return False
    if M9:
        # plan-file runtime (md-plan.cpp rules): split layout carries the per-region shape; tiled = rules
        if p.layout == 'split':
            if not p.agent: return False
            if p.wdesc not in ('2d', '1d', '1d-late'): return False
            if p.lm_desc == '1d' and p.gemv_kernel != 'md4': return False
        else:
            if p.wdesc not in ('2d', '1d'): return False
            if (p.wdesc == '1d' or p.lm_desc == '1d') and not (p.agent and p.gemv_kernel == 'md4'): return False
            if p.wdesc == '1d' and p.lm_desc != '1d': return False
            if p.wdesc == '1d' and 18 * max(cfg.d_ff, cfg.d_model, cfg.n_head * cfg.head_dim) > T1D3_MAX_ROW: return False
        # LLAMA: 1-D lm_head descriptors carry one 18 * d_model-byte row per descriptor: > 64 KiB breaks on Llama-3.1-8B (d_model 4096 = 73728 B; device: MDT1D=1 gives EOG at the first token, MDT1D=0 is bit-exact)
        if p.lm_desc == '1d' and 18 * cfg.d_model > T1D3_MAX_ROW: return False
        # weights-first (MDALATE) measured without effect while the simulator models one; warm_start (ring prefill +
        # kernel warm-up) is not what MDWARM does -> both outside the space
        if p.placement not in ('default', 'lm-last', 'weights-first') or p.warm_start or p.last_fuse: return False   # weights-first = MDALATE, no modelled effect ; the hand presets carry it
        if p.agent and not p.agent_tiles and not p.agentx: return False   # LLAMA: the plan-file runtime agent always computes ready tiles (no switch); the shared agent without tiles was an probe
        if p.kv_chain == 'records' and not (p.agent and p.dedicated and p.fa_kernel in ('bo', 'bo2') and p.fa_resident): return False
        # K/V records with the agent also computing FA heads (FA 6) never won on the device (2.2: n_kv 256 equal
        # n_kv 1024 +0.5-1.0 ms) and the simulator does not see that loss (flow 0.6B n_kv 1024: predicted 6.61, measured 7.87 ms)
        if p.kv_chain == 'records' and p.fa_threads == 6: return False
        if p.xcont and p.kv_chain == 'agent': return False                # pf->cont requires !FAKV
        # additions: split / records / MDWARM need the dedicated agent; records need F16 K/V; HEADLAST is a qwen3.cpp change
        # MDWARM 2/3 measured worse -> 0/1; D2R rows are 64-B multiples (144-B rows: unmodelled 5.49 ms)
        if (p.layout == 'split' or p.kv_chain == 'records' or p.warm) and not (p.agent and p.dedicated): return False
        if p.kv_chain == 'records' and kv_type != 'f16': return False
        if p.placement == 'lm-last' and cfg.arch not in ('qwen3', 'llama'): return False   # LLAMA: llama.cpp port of LLAMA_MDHEADLAST
        # Q4B rule "no HEADLAST with > 1 weight buffer" removed: the 4B HEADLAST hang was the XCONT cont drain waiting
        # for the agent thread's DMA chain without that thread servicing it (runtime fix in memdec.c md_pf_cont_drain)
        if p.warm not in (0, 1): return False
        if p.wrow > 0 and p.wrow % 64: return False
        if p.fuse_att and not (p.fuse_rope and p.fuse_sr) and cfg.qk_norm: return False   # MDF_ATT needs MDF_ROPE + MDF_SR
        if p.fuse_att and not p.fuse_sr and not cfg.qk_norm: return False   # LLAMA: no-norm ATT pattern (md_attf_decide code 4) needs MDF_SR
        # memdec FA: the exact ILP block bodies replace the block-outer FA's per-block work (bo / bo2 on the resident / record K/V);
        # they cover DK = DV = 128 full 64-row blocks (other head dims run the default bodies: no-op)
        if p.fa_x and not (p.fa_kernel in ('bo', 'bo2') and p.fa_resident and cfg.head_dim in (128, 64)): return False   # LLAMA: DK 64 bodies
    elif p.fa_x: return False
    elif p.layout != 'tiled' or p.kv_chain == 'records' or p.warm: return False
    if M7:
        # knobs without an env flag: per-region descriptor shape, placement, layer-0 warm-up, last-layer fusion
        # agent never computing tiles; MDT1D needs MDKERN (pf->t1d requires HTP_MD_FASTK), MDT1D=3 covers lm_head too
        if not M9:
            if p.wdesc not in ('2d', '1d') or p.placement != 'default' or p.warm_start or p.last_fuse: return False
            if p.agent and p.dedicated and not p.agent_tiles: return False
            if (p.wdesc == '1d' or p.lm_desc == '1d') and not (p.agent and p.gemv_kernel == 'md4'): return False
            if p.wdesc == '1d' and p.lm_desc != '1d': return False
            # correctness (closed loop): MDT1D=3 gives wrong output on Qwen3-1.7B (down tile-row 110,592 B) and is bit-exact on
            # 0.6B (largest tile-row 55,296 B); hypothesis: one 1-D descriptor per tile-row must stay <= 64 KiB
            if p.wdesc == '1d' and 18 * max(cfg.d_ff, cfg.d_model, cfg.n_head * cfg.head_dim) > T1D3_MAX_ROW: return False
        if p.spec and not (p.agent and p.dedicated and p.host_greedy and p.host_reuse): return False
        if p.xcont and not p.spec: return False
        if p.kv_chain == 'agent' and not p.dedicated: return False        # MDFAKV needs XPREFETCH=2
        if p.fa_threads == 5 and not p.dedicated: return False            # MDFA5 / MDFA5P need XPREFETCH=2
        if p.fuse_rope and not cfg.qk_norm: return False  # the q/k norm fold needs the q/k norm ops (no effect otherwise); LLAMA: ATT has a no-norm pattern
        if p.fa_kernel == 'bo2' and not (p.fa_resident and cfg.head_dim == 128 and cfg.gqa == 2): return False
        if p.shared_cap % (16 * KIB) or p.shared_cap > 4 * MIB: return False
    elif p.lm_desc != '2d' or p.spec or p.xcont or p.fa_kernel == 'bo2': return False
    if p.fa_kernel in ('bo', 'bo2') and not p.fa_resident: return False
    if kv_type != 'f16' and p.fuse_att: return False   # memdec MDF_ATT handles F16 K/V rows only (Q8 runs: unfused)
    if p.kv_chain == 'agent' and not (p.agent and p.fa_resident): return False
    if not p.agent:
        return p.qcap == 0 and p.ring == 3 * MIB and p.dedicated and p.kv_chain == 'fa0' and p.fa_threads == 6 and p.fa_balance == 'contig'
    if p.fa_threads == 6 and p.fa_balance != 'contig': return False
    if p.fa_compact and not (p.agent and p.fa_resident and p.kv_chain != 'records' and p.fa_kernel in ('bo', 'bo2') and p.fa_balance == 'contig'):
        return False     # VTCM split: FACOMPACT only moves the resident copy of the block-outer FA (no FA5P); elsewhere it is a no-op
    kv_res = kv_need(cfg, n_kv, p, kv_type)
    op_min = 2 * MIB                                   # largest decode op layout with weights in the ring (memdec: 2 MiB)
    # VTCM split (measured, vtcm v2): 1.7B ring 6.5 MiB (op area 1.5 MiB) puts ops on the CPU (19.5 ms), ring 6.75 / 7 MiB loses the
    # offload entirely (24-89 ms); ring 6 MiB (op area 2 MiB) runs -> op_min 2 MiB confirmed for 0.6B / 1.7B
    # Q4B: ggml-hexagon supports_op sizes the stock HVX MUL_MAT layout from the op area even with the ring (htp_mm_hvx_vtcm_layout,
    # n_prefetch >= 2 tile-rows per thread): K_max = 9728 (Qwen3-4B ffn_down) needs ~6 x 2 x 194,560 B = 2.33 MB > 2 MiB -> with a
    # 6 MiB ring ffn_down runs on the CPU (q4b session s4: graph splits 74, 41 ms). Measured: 4B ring 6 fails, ring 5 runs;
    # 1.7B (K_max 6144, 1.47 MB) runs with ring 6. Form ASSUMED from the layout code, sized by trow_vtcm.
    kmax = max(cfg.d_ff, cfg.d_model, cfg.n_head * cfg.head_dim)
    op_min = max(op_min, hw.n_threads * 2 * (kmax // 32 * 640) + kmax * 34 // 32 + 64 * KIB)
    if p.ring + op_min > hw.vtcm: return False
    if p.dec_reserve:
        # decode reserve (MDPFDEC + DECKP/BIG2) on top of the session ring; the plan-file runtime only, agent streams every
        # decode GEMV (DECKP's compact layout is for planned GEMVs), 64 KiB grid, the decode op area holds dec_op_need
        if not (M9 and p.agent and p.dedicated) or p.dec_reserve <= p.ring or p.dec_reserve % RING_STEP: return False
        if p.dec_reserve > max_dec_reserve(cfg, n_kv, p, hw, kv_type): return False
    if p.fa_resident and p.kv_chain != 'records' and p.ring + max(op_min, kv_res) > hw.vtcm: return False
    if VTCM_CHECK and not _vtcm_ok(cfg, n_kv, p, hw, kv_type): return False
    return True


def knob_space(cfg, n_kv, kv_type='f16', rings=(2, 3, 4, 5, 6), qcaps=(0, 128, 256, 512)):
    out = []
    for fk, res, kvc in FA_OPTS:
        for gk in ('base', 'md4'):
            for fus in itertools.product((False, True), repeat=5):
                fd = dict(zip(FUSE, fus))
                out.append(replace(STOCK, gemv_kernel=gk, fa_kernel=fk, fa_resident=res, kv_chain=kvc, **fd))
                for ded, r, q, at, (ft, fb) in itertools.product((True, False), rings, qcaps, (True, False), FA_THR):
                    p = replace(STOCK, agent=True, dedicated=ded, ring=r * MIB, qcap=q * KIB, agent_tiles=at,
                                fa_threads=ft, fa_balance=fb, gemv_kernel=gk, fa_kernel=fk, fa_resident=res, kv_chain=kvc, **fd)
                    out.append(p)
    return [p for p in out if feasible(cfg, n_kv, p, kv_type=kv_type)]


# ---------------------------------------------------------------- transformations per cause
FUSE_FOR = {'rope': ('fuse_rope', 'fuse_att'), 'qk_norm': ('fuse_rope', 'fuse_att'), 'set_rows': ('fuse_sr', 'fuse_att'),
            'rms_norm': ('fuse_norm',), 'out_norm': ('fuse_norm',), 'swiglu': ('fuse_glu',)}
GEMV = ('qkv', 'wo+add', 'wo', 'gate_up', 'down+add', 'lm_head')


def _fa_moves(p):
    out = []
    for fk, res, kvc in fa_opts():
        if (fk, res, kvc) != (p.fa_kernel, p.fa_resident, p.kv_chain):
            out.append(('fa-variant', dict(fa_kernel=fk, fa_resident=res, kv_chain=kvc)))
    return out


def moves(cause, p, att, cfg, n_kv, hw):
    """candidate (label, field updates) for one stall cause"""
    kind, _, where = cause.partition('@')
    mv = []
    ring_up = [('ring+1MiB', dict(ring=p.ring + MIB))] if p.agent else []
    if kind in ('no-prefetch', 'multi-chain') and not p.agent:
        # stream all GEMV weights through one chain into a VTCM ring sized for the longest weight-free window
        need = ring_need(att, hw)
        mv.append(('single-stream agent', dict(agent=True, dedicated=True, agent_tiles=True, ring=need)))
        mv.append(('single-stream agent (shared thread)', dict(agent=True, dedicated=False, agent_tiles=False, ring=need)))
    if kind == 'multi-chain' and p.agent:
        # concurrent chains: give the critical stream (FA K/V) the bandwidth -> fewer chains or a shallower weight queue
        mv += [m for m in _fa_moves(p) if m[1]['fa_resident']]
        mv.append(('K/V on agent chain', dict(kv_chain='agent')))
        mv += [('qcap', dict(qcap=q * KIB)) for q in (128, 256, 512) if q * KIB != p.qcap]
        # one ordered stream needs a free issuer: K/V on the agent chain and the agent out of FA (+ shallow queue)
        for fb in ('contig', 'gqa'):
            for q in (0, 256, 512):
                mv.append(('ordered single stream (K/V on agent chain, agent out of FA)',
                           dict(kv_chain='agent', fa_resident=True, fa_kernel='bo' if p.fa_kernel != 'g2' else 'g2',
                                fa_threads=5, fa_balance=fb, qcap=q * KIB)))
    if kind == 'ring-full':
        if where == 'flash_attn_ext' or where in ('wo+add', 'wo'):
            # FA on the compute critical path (the ring fills during FA, or is still full when wo starts)
            mv += _fa_moves(p)
            mv += [('FA threads', dict(fa_threads=ft, fa_balance=fb)) for ft, fb in FA_THR if (ft, fb) != (p.fa_threads, p.fa_balance)]
            mv += [(f'fuse {f}', {f: True}) for f in ('fuse_rope', 'fuse_sr', 'fuse_att', 'fuse_norm') if not getattr(p, f)]
            mv += [('qcap', dict(qcap=q * KIB)) for q in (128, 256, 512) if q * KIB != p.qcap]   # K/V share during FA
            if M9 and not p.fa_x: mv.append(('exact ILP FA block bodies', dict(fa_x=True)))
        if where in GEMV:
            if p.gemv_kernel != 'md4': mv.append(('faster GEMV kernel', dict(gemv_kernel='md4')))
            if M9 and p.agent and not p.gemv_pair: mv.append(('two tile-rows per GEMV pass (MDKERN=2)', dict(gemv_pair=True, gemv_kernel='md4', layout='split')))
            if not p.agent_tiles: mv.append(('agent computes tiles', dict(agent_tiles=True, dedicated=True)))
            mv += [(f'fuse {f}', {f: True}) for f in ('fuse_norm', 'fuse_glu') if not getattr(p, f)]
        for f in FUSE_FOR.get(where, ()):
            if not getattr(p, f): mv.append((f'fuse {f}', {f: True}))
        if where not in GEMV and p.gemv_kernel != 'md4': mv.append(('faster GEMV kernel', dict(gemv_kernel='md4')))
        mv += ring_up
        if M9 and p.agent and p.fa_resident and p.kv_chain != 'records' and p.fa_kernel in ('bo', 'bo2'):
            # VTCM split: shrink the FA scratch next to the resident K/V and give the freed op area to the ring
            q = replace(p, fa_compact=True, fa_balance='contig'); mv.append(('VTCM split: FA compact scratch + largest ring', dict(fa_compact=True, fa_balance='contig', ring=max_ring(cfg, n_kv, q, hw))))
        if M9 and p.agent and p.kv_chain == 'records':
            mv.append(('VTCM split: largest ring next to the 2 MiB op area', dict(ring=max_ring(cfg, n_kv, p, hw))))
        if RING and M9 and p.agent and p.dedicated:
            # decode graphs get the VTCM the decode ops do not use as weight ring (the ring holds the K/V records and the next
            # GEMVs' weights during FA); kernel parameters stay those of the session op area (DECKP)
            mv.append(('decode reserve: largest decode ring (MDPFDEC + DECKP)', dict(dec_reserve=max_dec_reserve(cfg, n_kv, p, hw))))
    if kind == 'agent-busy':
        if not p.dedicated:      # shared agent: it is in every op job; take it out of all ops but FA, or of FA too
            mv += [('dedicated agent', dict(dedicated=True)), ('dedicated agent, FA 6 thr', dict(dedicated=True, fa_threads=6, fa_balance='contig'))]
        if where == 'flash_attn_ext':
            mv += [('FA without agent', dict(fa_threads=5, fa_balance=fb)) for fb in ('contig', 'gqa')]
            mv += [('qcap', dict(qcap=q * KIB)) for q in (512, 1024) if q * KIB != p.qcap]
            mv.append(('K/V on agent chain', dict(kv_chain='agent')))
        elif where == 'gemv-tile':
            mv.append(('agent never computes tiles', dict(agent_tiles=False)))
            if AGENTX_OK and p.dedicated and not p.agentx: mv.append(('HVX-less 5th-thread agent (MDAGENTX)', dict(agentx=True)))
            mv += [('qcap', dict(qcap=q * KIB)) for q in (256, 512) if q * KIB != p.qcap]
        elif not p.dedicated: mv.append(('dedicated agent', dict(dedicated=True)))
    if kind == 'cap':
        mv += [('qcap', dict(qcap=q * KIB)) for q in (0, 512, 1024) if q * KIB != p.qcap]
        mv.append(('shared cap x2', dict(shared_cap=2 * p.shared_cap)))
    if M9 and kind in ('late-region', 'desc-size', 'multi-chain') and p.agent:
        # split tile-rows; 576-B contiguous 2-D rows keep r < 256 (px2 rule 2) in 2 MiB-leaf memory, 1-D in 4 KiB-leaf chunks
        # (pg4k: lowest cold-translation cost); lm_head after the layers moves layer weights into the 2 MiB front
        mv += [('split layout, 1-D (MDSPLIT)', dict(layout='split', wdesc='1d')),
               ('split layout, 576-B rows (MDSPLIT+MDD2R)', dict(layout='split', wdesc='2d')),
               ('split, 576-B rows, 1-D in slow chunks (MDSPLIT+MDD2R+MDSR1D)', dict(layout='split', wdesc='1d-late'))]
        if cfg.arch in ('qwen3', 'llama'): mv.append(('lm_head after the layers (HEADLAST)', dict(placement='lm-last')))
    if M9 and kind in ('multi-chain', 'fifo-hol', 'ring-full', 'no-prefetch', 'cap') and p.agent and p.dedicated and p.kv_chain != 'records':
        # K/V blocks as records of the one ordered agent stream (FABO ring mode); frees the op area -> larger ring possible
        # and the only resident-style FA when the layer K/V does not fit VTCM (SmolLM2 MHA n_kv 1024: 8 MiB)
        fk = p.fa_kernel if p.fa_kernel in ('bo', 'bo2') else 'bo'
        for r in sorted({p.ring, 5 * MIB, 6 * MIB}):
            mv.append(('K/V records in the agent stream (MDKVS+MDFA5)', dict(kv_chain='records', fa_threads=5, fa_balance='contig',
                                                                            fa_resident=True, fa_kernel=fk, ring=r)))
        if RING:
            # depth-limited FA window (8B n_kv 1024: K/V 4.2 MB + weights 1.6 MB per window vs a 3.9 MB ring): the records free the op area, so the decode
            # reserve (the 256-style ring, held through the FA / SWIGLU / SET_ROWS windows) can be as large as VTCM minus the FA scratch; one decision
            q = replace(p, kv_chain='records', fa_threads=5, fa_balance='contig', fa_resident=True, fa_kernel=fk, fa_compact=False)
            mv.append(('K/V records + decode reserve (MDKVS+MDFA5+MDPFDEC)', dict(kv_chain='records', fa_threads=5, fa_balance='contig', fa_resident=True, fa_kernel=fk,
                                                                                 fa_compact=False, dec_reserve=max_dec_reserve(cfg, n_kv, q, hw))))
    if Q4B and kind in ('late-region', 'desc-size') and p.layout == 'split' and p.wdesc == '1d-late' and not p.sr_all:
        mv.append(('SR1D over all weight buffers (MDF2 SRALL)', dict(sr_all=True)))
    if Q4B and kind in ('late-region', 'desc-size') and p.agent and not (p.layout == 'split' and p.wdesc == '1d-late' and p.sr_all):
        # Q4BMEM: descriptor shape per region in one move: 576-B-row 2-D descriptors in the 2 MiB-leaf chunks and 1-D in the 4 KiB-leaf
        # chunks of EVERY weight buffer (MDD2R + MDSR1D + MDMAP + MAPALL/SRALL). Two 1-opt steps cannot reach it from split 1-D: the
        # intermediate 1d-late without SRALL puts 2-D rows on the 4 KiB pages of buffers 1..n
        mv.append(('split, 576-B rows in fast chunks, 1-D in slow chunks of all buffers (D2R+SR1D+SRALL)',
                   dict(layout='split', wdesc='1d-late', sr_all=True)))
    if LEAF and kind in ('late-region', 'desc-size') and not p.prewalk:
        # weights in 4 KiB SMMU leaves pay a cold walk per page each token; touch one row per 64 KiB ~1 MiB ahead on the agent chain
        mv.append(('translation pre-walk of the slow chunks (MDLEAF)', dict(prewalk=True)))
    if Q4B and p.kv_chain == 'records' and not p.kvs_all and cfg.n_layer > 32:
        mv.append(('K/V records for all layers (MDF2 KVSALL)', dict(kvs_all=True)))
    if Q4B and kind in ('head', 'ramp', 'first-use') and p.spec and not p.keepl2:
        mv.append(('keep L2 across armed steps (MDF2 KEEPL2)', dict(keepl2=True)))
    if M9 and kind in ('head', 'ramp', 'first-use') and p.agent and not p.warm:
        mv.append(('layer-0 code warm (MDWARM=1)', dict(warm=1)))
    if M9 and kind in ('late-region', 'desc-size') and p.agent and p.lm_desc != 'split':
        mv.append(('lm_head split tile-rows (MDSPLIT=2)', dict(lm_desc='split', layout='split', gemv_kernel='md4')))
    if (M7 or M9) and kind in ('late-region', 'desc-size') and p.agent:
        # the only descriptor-shape choices are lm_head 1-D (MDT1D=1) and all GEMVs 1-D (MDT1D=3, strided-tile kernel)
        mv += [('lm_head 1-D descriptors (MDT1D=1)', dict(lm_desc='1d', gemv_kernel='md4')),
               ('all GEMV 1-D descriptors (MDT1D=3)', dict(wdesc='1d', lm_desc='1d', gemv_kernel='md4'))]
    if (M7 or M9) and kind == 'host-gap' and p.agent:
        mv += [('DSP greedy + speculative next step (MDSPEC)', dict(spec=True, dedicated=True)),
               ('MDSPEC + stream across the batch boundary (MDXCONT)', dict(spec=True, xcont=True, dedicated=True))]
    if (M7 or M9) and kind in ('head', 'ramp', 'first-use') and p.agent and p.spec and not p.xcont and p.kv_chain != 'agent':
        mv.append(('stream across the batch boundary (MDXCONT)', dict(xcont=True)))
    if M9 and kind in ('late-region', 'desc-size') and p.agent:
        # split tile-rows; 576-B-row 2-D descriptors in fast chunks, 1-D in the slow chunks of the startup map
        mv += [('split layout, 1-D in slow chunks (MDSPLIT+D2R+SR1D)', dict(layout='split', wdesc='1d-late')),
               ('split layout, 576-B rows (MDSPLIT+D2R)', dict(layout='split', wdesc='2d')),
               ('split layout, 1-D everywhere (MDSPLIT)', dict(layout='split', wdesc='1d'))]
    if M9 and kind in ('multi-chain', 'fifo-hol', 'agent-busy') and p.agent and p.dedicated:
        # K/V as records of the one ordered agent stream (ring pass-through, no op-area residency -> ring can grow)
        for fk in ('bo', 'bo2'):
            for ft, fb in FA_THR:
                mv.append(('K/V records of the agent stream (MDKVS)', dict(kv_chain='records', fa_resident=True, fa_kernel=fk, fa_threads=ft, fa_balance=fb)))
    if kind == 'late-region' and p.agent:
        # late-allocated buffer region read with 2-D tile-row descriptors is slow: change the descriptor shape of those
        # streams, or keep the weights out of that region (allocation order), or put lm_head (one stream, no overlap) there
        mv += [('1-D descriptors in the late region', dict(wdesc='1d-late')), ('1-D descriptors everywhere', dict(wdesc='1d')),
               ('weights allocated first (fast region)', dict(placement='weights-first')), ('lm_head placed last', dict(placement='lm-last'))]
    if kind in ('head', 'ramp', 'first-use') and p.agent and not p.warm_start:
        mv.append(('warm start in the host gap', dict(warm_start=True)))
    if kind == 'tail' and not p.last_fuse:
        mv.append(('last-layer transition fused', dict(last_fuse=True)))
    if kind == 'fifo-hol':
        mv += [('qcap', dict(qcap=q * KIB)) for q in (128, 256, 512) if q * KIB != p.qcap]
        mv += [m for m in _fa_moves(p) if m[1]['fa_resident'] and m[1]['kv_chain'] == 'fa0']
    out = []; seen = set()
    for lab, upd in mv:
        q = canon(replace(p, **upd))
        if q.fa_resident and q.agent and not feasible(cfg, n_kv, q, hw):
            # VTCM repartition: give the K/V residency the space, shrink the weight ring to what is left
            r = max_ring(cfg, n_kv, q, hw)
            if r >= 2 * MIB: q = replace(q, ring=r); lab += ' + ring->%d MiB (VTCM to K/V)' % (r // MIB)
        if q.key() in seen or q.key() == p.key() or not feasible(cfg, n_kv, q, hw): continue
        seen.add(q.key()); out.append((lab, q))
    return out


def kv_need(cfg, n_kv, p, kv_type='f16'):
    """VTCM split: op-area bytes of the resident K/V copy + FA scratch for plan p (FA thread count, FACOMPACT)"""
    n_thr = (NT if p.fa_threads == 6 or p.agentx else NT - 1) if (p.agent and p.dedicated) else NT
    return G.fa_vtcm_need(cfg, n_kv, kv_type, n_thr, p.fa_compact)


RING_STEP = 64 * KIB      # VTCM split: ring granularity of the partition decision (PF_VTCM is in 4 KiB units)
DEC_OP_MIN = 1 * MIB      # decode op-area floor of the decision: 0.5 MiB measured correct (4B n_kv 256 / 1024, MDHASH identical) but reserves above 7 MiB
                          # gave no further gain (t2: 7.0 / 7.25 / 7.5 MiB = 33.508 / 33.562 / 33.526 ms) -> 1 MiB margin for untested op layouts


_VC = {}
def _vtcm_ok(cfg, n_kv, p, hw, kv_type):
    from . import vtcm_check as VC
    if cfg.arch not in ('llama', 'qwen3'): return True   # Qwen3.5 (GDN / state ops) is not mirrored: its reserve plans are device-evidenced (md4)
    key = (cfg.name, n_kv, hw.vtcm, hw.n_threads, p.ring, p.dec_reserve, p.gemv_pair, p.layout, p.lm_desc, p.agent, p.dedicated, p.spec, p.kv_chain, p.fa_threads, p.agentx, p.fa_compact, kv_type)
    r = _VC.get(key)
    if r is None:
        c = VC.check(cfg, n_kv, p, hw, kv_type=kv_type)
        # a skipped MUL_MAT + ADD fusion runs, but as a graph the simulator does not model (extra ADD op per layer): kept out of the plan space
        r = _VC[key] = c['ok'] and not any('fusion skipped' in w for w in c['warnings'])
    return r


def dec_op_need(cfg, n_kv, p, kv_type='f16'):
    """: op-area bytes the decode ops need with DECKP (sized from the runtime layouts): the block-outer FA scratch of the
    FA threads + the mask row (records; a resident K/V adds its copy), the 1-row SWIGLU (one working thread, 2 rows of src0 / src1 / dst),
    the planned GEMVs' activation rows (q8 row + f32 row of the largest K); at least DEC_OP_MIN (measured)"""
    n_thr = (NT if p.fa_threads == 6 or p.agentx else NT - 1) if (p.agent and p.dedicated) else NT
    fa = G.fa_vtcm_need(cfg, n_kv, kv_type, n_thr, p.fa_compact)
    if p.kv_chain == 'records': fa -= int(2 * n_kv * cfg.n_head_kv * cfg.head_dim * G.KV_ELT[kv_type])
    glu = 2 * 3 * ((cfg.d_ff * 4 + 127) // 128 * 128)
    kmax = max(cfg.d_ff, cfg.d_model, cfg.n_head * cfg.head_dim)
    act = (kmax * 34 // 32 + 127) // 128 * 128 + kmax * 4
    return max(DEC_OP_MIN, fa, glu, act)


def max_dec_reserve(cfg, n_kv, p, hw, kv_type='f16'):
    """: largest decode reserve (RING_STEP multiple) next to dec_op_need; the DSP accepts up to VTCM - 512 KiB (BIG2)"""
    free = min(hw.vtcm - dec_op_need(cfg, n_kv, p, kv_type), hw.vtcm - 512 * KIB)
    return int(free // RING_STEP) * RING_STEP


def max_ring(cfg, n_kv, p, hw, kv_type='f16'):
    """largest ring (RING_STEP multiple) that leaves the op area its 2 MiB and, with a resident K/V, the K/V copy + FA scratch"""
    kv_res = kv_need(cfg, n_kv, p, kv_type)
    free = hw.vtcm - max(2 * MIB, kv_res) if (p.fa_resident and p.kv_chain != 'records') else hw.vtcm - 2 * MIB
    return int(free // RING_STEP) * RING_STEP


DOMAINS_M7 = dict(spec=(False, True), xcont=(False, True), lm_desc=('2d', '1d', 'split'))
DOMAINS_M9 = dict(wbuf=('tensor', 'layer'), batch_cont=(False, True), gemv_pair=(False, True), layout=('tiled', 'split'), warm=(0, 1), fa_compact=(False, True), fa_x=(False, True))


def domains():
    return list(DOMAINS.items()) + (list(DOMAINS_M7.items()) if M7 else []) + (list(DOMAINS_M9.items()) if M9 else []) + \
        (list(DOMAINS_Q4B.items()) if Q4B else []) + (list(DOMAINS_TAIL.items()) if TAIL else []) + \
        ([('prewalk', (False, True))] if LEAF else [])
# Q4B: runtime options of the q4b build (GGML_HEXAGON_MDF2): SR1D over all weight buffers, K/V records beyond 32 layers, F KEEPL2
DOMAINS_Q4B = dict(sr_all=(False, True), kvs_all=(False, True), keepl2=(False, True))
# TAIL: step-tail handover without waiting (DEFERPW | HMXKEEP) and the bounded dirty-range scans (DIRTYHI)
DOMAINS_TAIL = dict(keepl2=(False, True), tail_defer=(False, True), dirty_hi=(False, True))
DOMAINS = dict(wdesc=('2d', '1d', '1d-late'), placement=('default', 'lm-last', 'weights-first'), warm_start=(False, True),
               last_fuse=(False, True), agent=(False, True), dedicated=(True, False), ring=tuple(r * MIB for r in (2, 3, 4, 5, 6)),
               qcap=tuple(q * KIB for q in (0, 128, 256, 512)), agent_tiles=(True, False), gemv_kernel=('base', 'md4'),
               fuse_norm=(False, True), fuse_glu=(False, True), fuse_rope=(False, True), fuse_sr=(False, True), fuse_att=(False, True))


def neighborhood(p, cfg, n_kv, hw, kv_type='f16'):
    """all single-decision changes (FA option and FA thread split count as one decision each), incl. VTCM repartition"""
    out = []
    for k, dom in domains():
        for v in dom:
            if getattr(p, k) != v: out.append((f'1-opt {k}={v}', {k: v}))
    for fk, res, kvc in fa_opts():
        out.append(('1-opt FA', dict(fa_kernel=fk, fa_resident=res, kv_chain=kvc)))
    for ft, fb in FA_THR:
        out.append(('1-opt FA threads', dict(fa_threads=ft, fa_balance=fb)))
    if AGENTX_OK and p.agent and p.dedicated:      # v75: HVX-less scalar agent thread beyond the HVX contexts (one decision: it fixes agent_tiles off, FA on all HVX threads)
        out.append(('1-opt agentx', dict(agentx=not p.agentx)))
    if M9 and p.agent:                      # VTCM split: the largest feasible ring for the current K/V placement as one decision
        out.append(('1-opt ring=max', dict(ring=max_ring(cfg, n_kv, p, hw, kv_type))))
        if p.fa_resident and p.kv_chain != 'records' and p.fa_kernel in ('bo', 'bo2') and not p.fa_compact:
            q = replace(p, fa_compact=True, fa_balance='contig')
            out.append(('1-opt FA compact + ring=max', dict(fa_compact=True, fa_balance='contig', ring=max_ring(cfg, n_kv, q, hw, kv_type))))
    if RING and M9 and p.agent and p.dedicated:   # the largest decode ring as one decision, or none
        out.append(('1-opt dec_reserve=max', dict(dec_reserve=max_dec_reserve(cfg, n_kv, p, hw, kv_type))))
        if p.dec_reserve: out.append(('1-opt dec_reserve=0', dict(dec_reserve=0)))
    if M9 and p.agent and p.dedicated:      # MDKVS as one decision (it fixes FA threads, FA kernel family and the K/V chain)
        if p.kv_chain != 'records':
            out.append(('1-opt KVS', dict(kv_chain='records', fa_threads=5, fa_balance='contig', fa_resident=True,
                                          fa_kernel=p.fa_kernel if p.fa_kernel in ('bo', 'bo2') else 'bo')))
            if RING:      # + the largest decode reserve (depth-limited FA windows at long contexts)
                q = replace(p, kv_chain='records', fa_threads=5, fa_balance='contig', fa_resident=True, fa_compact=False,
                            fa_kernel=p.fa_kernel if p.fa_kernel in ('bo', 'bo2') else 'bo')
                out.append(('1-opt KVS + decode reserve', dict(kv_chain='records', fa_threads=5, fa_balance='contig', fa_resident=True, fa_compact=False, fa_kernel=q.fa_kernel,
                                                              dec_reserve=max_dec_reserve(cfg, n_kv, q, hw, kv_type))))
    res = []; seen = set()
    for lab, upd in out:
        q = canon(replace(p, **upd))
        if q.fa_resident and q.agent and not feasible(cfg, n_kv, q, hw, kv_type):
            r = max_ring(cfg, n_kv, q, hw, kv_type)
            if r >= 2 * MIB: q = replace(q, ring=r)
        if q.key() in seen or q.key() == p.key() or not feasible(cfg, n_kv, q, hw, kv_type): continue
        seen.add(q.key()); res.append(('-', lab, q))
    return res


def ring_need(att, hw, cap=6 * MIB):
    """ring to cover the longest weight-free window at B_peak (from the losses of the stock schedule), in MiB"""
    worst = max([v for k, v in att['loss'].items() if k.startswith('no-prefetch')] + [0.0])
    per_layer = worst / 28 * 3                    # rough: a window holds several weight-free ops
    need = min(cap, max(2 * MIB, math.ceil(hw.bw_peak * 1e3 * per_layer / MIB) * MIB))
    return need


def causes(att, min_us):
    c = [(k, v) for k, v in att['loss'].items() if v >= min_us and k not in ('desc-size', 'issue-gap')]
    if att['fifo_hol_us'] >= min_us: c.append(('fifo-hol@flash_attn_ext', att['fifo_hol_us'] / 4))
    return sorted(c, key=lambda kv: -kv[1])


def schedule(cfg, n_kv, start=STOCK, kv_type='f16', kv_rot=False, eps=0.0005, min_us=5.0, max_iter=40, log=print,
             procs=None, fa_q8=None):
    global QKN
    QKN = cfg.qk_norm   # LLAMA
    hw = H.HW(**HW_KW)
    _W['fa_q8'] = fa_q8
    T, rt, prog = evaluate(cfg, n_kv, start, kv_type, kv_rot, want_rt=True)
    att = A.attribute(rt, hw)
    p = start; traj = [dict(it=0, move='start', T=T, plan=p, top=A.top(att, 5), n_eval=1)]
    n_eval = 1
    log(f'[0] start {T:.0f} us, bound {att["bound"]:.0f}; top losses ' + ', '.join(f'{k} {v:.0f}' for k, v in A.top(att, 5)))
    for it in range(1, max_iter + 1):
        cs = causes(att, min_us)
        if EXTRA_CAUSES: cs = sorted(cs + [c for c in EXTRA_CAUSES(p) if c[1] >= min_us], key=lambda kv: -kv[1])
        best = None
        for depth in (3, len(cs)):                 # moves of the 3 largest causes first, then all causes
            cand = []; seen = set()
            for cause, v in cs[:depth]:
                for lab, q in moves(cause, p, att, cfg, n_kv, hw):
                    if q.key() in seen: continue
                    seen.add(q.key()); cand.append((cause, lab, q))
            if not cand: continue
            res = eval_many(cfg, n_kv, [q for _, _, q in cand], kv_type, kv_rot, procs, fa_q8)
            n_eval += len(cand)
            for (cause, lab, q), (_, Tq) in zip(cand, res):
                if best is None or Tq < best[0]: best = (Tq, cause, lab, q)
            if best and best[0] < T * (1 - eps): break
        if not best or best[0] >= T * (1 - eps):
            # fallback: 1-opt neighbourhood over all decisions (escapes plans the cause table has no move for)
            cand = neighborhood(p, cfg, n_kv, hw, kv_type)
            res = eval_many(cfg, n_kv, [q for _, _, q in cand], kv_type, kv_rot, procs, fa_q8)
            n_eval += len(cand)
            scored = sorted(((Tq, c, lab, q) for (c, lab, q), (_, Tq) in zip(cand, res)), key=lambda x: x[0])
            nb = scored[0] if scored else None
            if not (nb and nb[0] < T * (1 - eps)):
                # 2-opt: pairs of the 12 best single changes (decisions that only pay off together, e.g. dedicated + FA threads)
                pairs = []; seen = set()
                for i in range(min(12, len(scored))):
                    for j in range(i + 1, min(12, len(scored))):
                        qi, qj = scored[i][3], scored[j][3]
                        d = {k: v for k, v in asdict(qj).items() if getattr(p, k) != v and k != 'name'}
                        q = canon(replace(qi, **d))
                        if q.key() in seen or not feasible(cfg, n_kv, q, hw, kv_type): continue
                        seen.add(q.key()); pairs.append(('-', f'2-opt {scored[i][2]} & {scored[j][2]}', q))
                res2 = eval_many(cfg, n_kv, [q for _, _, q in pairs], kv_type, kv_rot, procs, fa_q8)
                n_eval += len(pairs)
                s2 = sorted(((Tq, c, lab, q) for (c, lab, q), (_, Tq) in zip(pairs, res2)), key=lambda x: x[0])
                if s2 and (nb is None or s2[0][0] < nb[0]): nb = s2[0]
            if nb and nb[0] < T * (1 - eps) and (best is None or nb[0] < best[0]):
                best = (nb[0], 'no cause move (k-opt)', nb[2], nb[3])
            else:
                log(f'[{it}] no transformation of the remaining causes and no single-decision change improves T by > {100 * eps:.2f} % -> stop'); break
        Tq, cause, lab, q = best
        T2, rt, prog = evaluate(cfg, n_kv, q, kv_type, kv_rot, want_rt=True)
        att = A.attribute(rt, hw); p = q; T = T2
        traj.append(dict(it=it, cause=cause, move=lab, T=T, plan=p, top=A.top(att, 5), n_eval=n_eval))
        log(f'[{it}] {cause} -> {lab}: T {T:.0f} us ({100 * att["bound"] / T:.1f} % of DSP bound); top: ' +
            ', '.join(f'{k} {v:.0f}' for k, v in A.top(att, 4)))
    return p, T, att, traj, n_eval


def random_search(cfg, n_kv, n, seed=0, kv_type='f16', space=None, procs=None, fa_q8=None, kv_rot=False):
    space = space or knob_space(cfg, n_kv, kv_type)
    rnd = random.Random(seed); sample = rnd.sample(space, min(n, len(space)))
    res = eval_many(cfg, n_kv, sample, kv_type, kv_rot, procs, fa_q8)
    return min(res, key=lambda x: x[1]), res


def exhaustive(cfg, n_kv, kv_type='f16', procs=None, fa_q8=None, kv_rot=False, space=None):
    space = space or knob_space(cfg, n_kv, kv_type)
    res = eval_many(cfg, n_kv, space, kv_type, kv_rot, procs, fa_q8)
    return min(res, key=lambda x: x[1]), res


def random_plan(rnd, cfg, n_kv, kv_type='f16'):
    """uniform sample of the full knob space (incl. gap17 knobs), rejection on feasibility"""
    while True:
        fk, res, kvc = rnd.choice(fa_opts()); ft, fb = rnd.choice(FA_THR)
        d = {k: rnd.choice(v) for k, v in domains()}
        p = canon(replace(STOCK, fa_kernel=fk, fa_resident=res, kv_chain=kvc, fa_threads=ft, fa_balance=fb, **d))
        if not p.agent:
            p = replace(p, ring=3 * MIB, qcap=0, dedicated=True, kv_chain='fa0', fa_threads=6, fa_balance='contig')
        if feasible(cfg, n_kv, p, kv_type=kv_type): return p


def variant_product(cfg, n_kv, base, hw, kv_type='f16', top=3, procs=None, ops=('gemv', 'rope_sr', 'threads', 'fa')):
    """exhaustive product over the variant decisions of the device: every allowed combination applied to `base`, canon + feasible filtered
    evaluated; returns the `top` best (T, plan). Small by construction (a few hundred combinations)."""
    import itertools
    if DEV_VARIANTS is None: return []
    by = {op: [i for i in sorted(DEV_VARIANTS) if V.group(i) == op] for op in ops}
    by['threads'] = [None] + by.get('threads', [])
    cands = {}
    for combo in itertools.product(*[by[op] or [None] for op in ops]):
        p = base
        for vid in combo:
            if vid is not None: p = V.apply(p, vid)
        p = canon(with_kvl(p, cfg))
        if feasible(cfg, n_kv, p, hw, kv_type): cands[p.key()] = p
    plans = list(cands.values())
    res = eval_many(cfg, n_kv, plans, kv_type, procs=procs)
    res = sorted(((T, p) for p, T in res), key=lambda x: x[0])
    return res[:top], len(plans)


def with_kvl(p, cfg):
    """library variants of the plan: for every op the allowed variant with the lowest cycle ratio in the device table at the plan's shape (the ops are separable from
    the transfer decisions: they only change compute times), only where the plan can use it"""
    if DEV_VARIANTS is None: return p
    from . import kvl
    upd = {}
    if p.fa_x and p.fa_kernel in ('bo', 'bo2') and p.fa_resident and cfg.head_dim == 128:
        nh = 2 if p.fa_kernel == 'bo2' else 1
        q = kvl.best('fa_qk', f'nh={nh}', DEV_VARIANTS); pv = kvl.best('fa_pv', f'nh={nh}', DEV_VARIANTS)
        upd['kvl_fa_qk'] = q[0] or ''; upd['kvl_fa_pv'] = pv[0] or ''
    if p.fa_x and p.fa_kernel in ('bo', 'bo2') and p.fa_resident and cfg.head_dim == 64:
        q = kvl.best('fa_qk64', 'nh=4', DEV_VARIANTS); pv = kvl.best('fa_pv64', 'nh=4', DEV_VARIANTS)
        upd['kvl_fa_qk64'] = q[0] or ''; upd['kvl_fa_pv64'] = pv[0] or ''
    if p.agent and p.gemv_kernel == 'md4' and p.layout == 'split':
        upd['kvl_gemv'] = kvl.best('gemv', 'r=2' if p.gemv_pair else 'r=1', DEV_VARIANTS)[0] or ''
    if not p.fuse_norm: upd['kvl_rms'] = kvl.best('rmsnorm', '-', DEV_VARIANTS)[0] or ''
    if not p.fuse_glu: upd['kvl_swiglu'] = kvl.best('swiglu', '-', DEV_VARIANTS)[0] or ''
    return replace(p, **upd)
