"""Schedule plan (the decision variables) and its lowering to an executable program for the simulator.

A Plan fixes: DRAM stream mechanism (stock per-thread rings vs one DMA agent streaming all GEMV weights in op
order), VTCM partition (agent ring vs op area; FA K/V resident or streamed), in-flight caps, which thread issues the
FA K/V stream, op->thread assignment (agent dedicated / shared, FA 6 vs 5 threads, GQA-balanced), kernel variants
(GEMV dot, FA loop structure) and fusions. Per-op costs come from calib.json (cost.py)."""
import math, copy
from dataclasses import dataclass, field, asdict, replace
from . import graph as G
from .cost import Cost

KIB, MIB = 1024, 1024 * 1024


@dataclass
class Plan:
    name: str = 'plan'
    # DRAM stream
    agent: bool = True                 # one DMA agent thread streams all GEMV weights through one chain into a ring
    dedicated: bool = True             # agent thread excluded from ops other than FA (XPREFETCH=2) vs shared (=1)
    ring: int = 3 * MIB                # reserved VTCM ring (bytes)
    qcap: int = 0                      # agent in-flight cap, always (MDQCAP); 0 = none
    shared_cap: int = 80 * KIB         # in-flight cap while the agent thread is inside a shared op (PF_INFLIGHT)
    agent_tiles: bool = True           # agent computes ready tiles when it cannot issue (dedicated mode)
    agentx: bool = False               # v75 only (MDAGENTX): the DMA agent is a 5th scalar thread beyond the HVX contexts; never computes tiles (HVX-less), every HVX thread computes, FA on all of them
    kv_chain: str = 'fa0'              # FA K/V stream issued on FA thread 0's chain ('fa0'), the agent chain ('agent', MDFAKV)
                                       # or as records of the agent's ordered stream at the FA position ('records', MDKVS)
    # threads
    fa_threads: int = 6                # 6 = incl. agent thread; 5 = agent free during FA
    fa_balance: str = 'contig'         # 'contig' (ceil(H/n) heads per thread) | 'gqa' (kv-head groups balanced)
    # kernels
    kvl_fa_qk: str = ''                # kernel variant library ids (L, registry ids without 'kvl.'); '' = the default kernel of the op
    kvl_fa_pv: str = ''
    kvl_gemv: str = ''
    kvl_rms: str = ''
    kvl_swiglu: str = ''
    kvl_fa_qk64: str = ''              # DK 64 (Llama) FA bodies
    kvl_fa_pv64: str = ''
    kvl_add: str = ''
    wbuf: str = 'tensor'               # static weight-buffer cut: 'tensor' (1 GiB in tensor order, a layer may straddle two buffers) | 'layer' (layer-aligned; runtime piece by L)
    batch_cont: bool = False           # the weight stream continues across the DSP batch boundaries of a step (no ring drain, no head phase wait); runtime piece by L
    gemv_pair: bool = False            # md4 kernel with two split tile-rows per activation pass (md4_vec_dot_q4_0_2t_s2, MDKERN=2; v75 sim -20.6 % cycles / tile-row)
    gemv_kernel: str = 'md4'           # 'base' (llama.cpp tiled_vec_dot_q4_0_32x1) | 'md4'
    fa_kernel: str = 'bo'              # 'base' | 'g2' | 'bo' (FABO+QK2, needs resident K/V) | 'hmx'
    fa_resident: bool = True           # MDFASH: whole-layer K/V loaded once into VTCM (needs op area >= K/V + 0.5 MiB)
    # fusion (variants of the per-op costs)
    fuse_norm: bool = True             # RMS_NORM+MUL into next GEMV activation prep
    fuse_glu: bool = True              # SWIGLU into down activation quantization
    fuse_rope: bool = True             # q/k norm into RoPE
    fuse_sr: bool = True               # K/V SET_ROWS pair one dispatch
    fuse_att: bool = True              # q/k norm+RoPE+SET_ROWS one dispatch
    # per-op overhead variants (bookkeeping, not schedule): calibration set
    ovh: str = 'fu3'
    # weight stream shape / placement / step boundaries (gap17)
    wdesc: str = '2d'                  # agent weight descriptors: '2d' tile-row (stock memdec) | '1d' contiguous everywhere |
                                       # '1d-late' contiguous only in the late region (needs strided-tile GEMV read)
    placement: str = 'default'         # 'default' (lm_head first) | 'lm-last' | 'weights-first' (weight buffer allocated before
                                       # compute/KV buffers: assumed to keep it out of the late region)
    warm_start: bool = False           # host gap: prefetch the first ring of the next step + pre-warm layer-0 kernels
    last_fuse: bool = False            # last layer: wo+residual fused, inp_out_ids GET_ROWS skipped (n_outputs = 1)
    # memdec runtime features (S3-lite: what the build can express with env flags, tools/plan2env.py)
    lm_desc: str = '2d'                # lm_head descriptor shape: '2d' tile-row | '1d' packed 576-B tiles, one 1-D descriptor (MDT1D=1) | 'split' split tile-rows (MDSPLIT=2, needs layout split + gemv md4)
    spec: bool = False                 # MDSPEC: DSP greedy + speculative next step -> host round trip off the critical path
    xcont: bool = False                # MDXCONT (needs spec): agent streams the next step's first ring across the batch boundary
    # memdec / runtime features (: executed through the plan file, tools/plan2file.py + ggml-hexagon/md-plan.cpp
    # simulated with the measured DMA rules, lowered to env flags by tools/plan2env.py build 'm9')
    layout: str = 'tiled'              # Q4_0 tile-row byte layout: 'tiled' (n_k x 576-B tiles) | 'split' (MDSPLIT: quants then scales,
                                       # contiguous; with it wdesc '2d' = 576-B-row 2-D descriptors (MDD2R), '1d-late' = + 1-D in the
                                       # slow chunks of the startup map (MDSR1D+MDMAP), '1d' = 1-D everywhere); lm_head stays tiled
    wrow: int = 576                    # (validation of the row sweep only): row bytes of the split-layout 2-D descriptors
                                       # (MDD2R table), -1 = 2-D single row (MDD2T); the plan-file runtime implements 576 only
    fa_fallback: str = 'base'          # FA kernel when the block-outer path does not apply ('g2' = MDFAG2, as in the M4-M8 hand sets)
    warm: int = 0                      # MDWARM level (layer-0 warm job after lm_head; 1 code l2fetch, 2 page touch, 3 both)
    # host
    host_reuse: bool = True
    host_poll: bool = True
    host_greedy: bool = True
    # Q4B (models whose weights span several <= 1 GiB static buffers): runtime options of GGML_HEXAGON_MDF2
    sr_all: bool = False               # 0xc0 MAPALL+SRALL: the SR1D per-chunk 1-D decision uses the startup maps of all weight buffers
                                       # (default: only the M8-mapped buffer; tile-rows elsewhere go as 576-B rows even in 4 KiB leaves)
    kvs_all: bool = False              # 0x100 KVSALL: MDKVS record plans for every layer (default: the first 32 layers, 64 SET_ROWS)
    # VTCM split: partition of the 8 MiB VTCM = weight ring (ring) + op area; the op area must hold the largest decode op
    # layout (2 MiB, host supports_op) and, for a resident K/V (fa_resident, kv_chain fa0 / agent), one layer's K + V copy + the FA scratch
    fa_compact: bool = False           # memdec MDF2 0x10000 FACOMPACT: resident K/V copy right after the q / acc scratch of the block-outer FA
                                       # (scratch 48 KiB instead of the stock 528 KiB HVX FA layout) -> ring up to ~3.9 MiB at n_kv 1024
    fa_x: bool = False                 # memdec FA: exact ILP block bodies of the block-outer FA (MDF2 0xfe0000: QK and PV of full
                                       # 64-row blocks as explicit qf32 sequences of the default body, GQA groups of up to 4 heads share K/V
                                       # loads / V shuffles, softmax of 2 / 4 heads per body); bit-identical; DK = DV = 128 only
    keepl2: bool = False               # F2 KEEPL2 (MDF2 bit 4, needs spec): no whole-L2 flush between armed steps -> no layer-0 first-use
                                       # excess (F 2.: 1.7B layer-0 ops = layer 5) and a shorter tail (s3.D_SPEC_KEEPL2)
    # TAIL: step-boundary / per-op runtime options of GGML_HEXAGON_MDF2
    tail_defer: bool = False           # MDF2 0x18 DEFERPW | HMXKEEP (needs spec + xcont + keepl2): the step tail does not wait for the agent's
                                       # pause ack nor suspend the workers / HMX; plan file step.tail "defer" (s3.tail_delta)
    # weight ring of the decode graphs only (GGML_HEXAGON_MDPFDEC + MDRING DECKP | BIG2): decode MUL_MATs keep
    # their kernel parameters, the planned GEMVs put their activation rows at the op-area base, so the decode op area only has to
    # hold the FA scratch + mask, the 1-row SWIGLU and the activation rows (>= 512 KiB measured on 4B); prefill keeps `ring`
    dec_reserve: int = 0               # bytes reserved for decode graphs (0 = `ring` for every graph); > ring
    prewalk: bool = False              # same-chain translation pre-walk of the slow chunks (GGML_HEXAGON_MDLEAF
                                       # plan file stream.prewalk); needs the per-chunk map (split + 1d-late + sr_all); bit-identical
    # Qwen3.5; defaults off = Qwen3 plans unchanged
    gdn_rec: bool = False              # MDQ35 bit 2 GDNREC: GDN delta-state heads as records of the agent stream (else the GDN op reads them)
    rspp: bool = False                 # MDIDLE 0x10000: recurrent-state ping-pong (shadow buffers) -> MDSPEC can run on Qwen3.5
    hmx_poll: bool = False             # MDIDLE 0x80: HMX worker polls before sleeping (decode FA HMX job latency)
    l2pf: bool = False                 # MDIDLE 0x1000: l2fetch of the input rows of the HVX row ops (GDN prep, gated norm, row norm, gate mul)
    dr_compact: bool = False           # MDIDLE 0x2000: compact L2 dirty-range table (per-op prologue)
    dma_dirty: bool = False            # MDIDLE 0x40000: DMA-only recurrent-state outputs not marked dirty (end-of-step flush)
    tail_fast: bool = False            # MDTAIL 0xa: FASTACK | FILL0 (with tail_defer)
    agwb: bool = False                 # MDIDLE 0x100000 (Q35WB): GDN delta-state write-backs on the agent's chain (needs gdn_rec)
    dirty_hi: bool = False             # MDF2 0x4000000 DIRTYHI: the per-op L2 dirty-range scans stop at the highest active range; plan file
                                       # host.dirty_scan "hi"; bit-identical (s3.tail_delta)
    # Q35KV (MDIDLE bits; plan file section qwen35)
    kv_rec: bool = False               # MDIDLE 0x800000 HKVS: K/V blocks of the HMX decode FA as records of the agent stream (qwen35.kv "records")
    rs_prealloc: bool = False          # MDIDLE 0x20000000 RSPRE (host, needs rspp): RSPP mirror allocated + mapped at the warm-up graph
    save_first: bool = False           # MDIDLE 0x40000000 SAVE0 (host, with spec): first decode batch saved at once -> plan id + arm at step 0
    poll_unarmed: bool = False         # MDIDLE 0x80000000 APOLL (host, with host_poll off): poll for the response of an unarmed step
    # Q35BIG
    act_huge: bool = False             # MDQ35 bit 32 ACTHUGE: md4 activation area 384 KiB + fuse area 80 KiB (md4 consumer + SWIGLU fold
                                       # for ffn_down K <= 9824; the ring shrinks by 240 KiB vs ACTBIG); plan file qwen35.act_huge
    wb_group: int = 0                  # MDIDLE bits 24..28 (Q35WB): heads per agent write-back group (0 = all heads of the op at its end)
    dec_kp: bool = False               # decode reserve through DECKP | BIG2 (MDRING 0x400 / 0xc00, plan vtcm.decode_kparams
                                       # "deckp") instead of the reduced-budget path (MDQ35 bit 16)

    def key(self):
        d = asdict(self); d.pop('name'); return tuple(sorted(d.items()))


@dataclass
class ExecOp:
    idx: int
    label: str
    cls: str
    layer: int
    mode: str                     # fixed | gemv_agent | gemv_base | fa
    threads: list
    prep: float = 0.0
    head: float = 0.0
    body: float = 0.0
    tail: float = 0.0
    dma_on: dict = field(default_factory=dict)
    tile_base: int = 0
    n_tiles: int = 0
    slices: dict = field(default_factory=dict)
    depth: int = 16
    fa: dict = None
    shared_with_agent: bool = False
    wbytes: int = 0
    kvbytes: int = 0
    lat_n: float = 0.0
    act_bytes: int = 0


@dataclass
class Program:
    ops: list
    tiles: list
    agent: dict
    batch_head: float
    batch_tail: float
    op_gap: float
    vtcm: dict
    host_us: float
    notes: list


def rows_threads(n_rows, n_thr):
    per = math.ceil(n_rows / n_thr); return max(1, math.ceil(n_rows / per))


K_REF = {'qkv': 1024, 'wo+add': 2048, 'wo': 2048, 'gate_up': 1024, 'down+add': 3072, 'lm_head': 1024}  # 0.6B (calibrated)
ROWS = {'rms_norm': 1, 'out_norm': 1, 'set_rows': 1, 'swiglu': 1, 'get_rows': 1, 'add': 1}


def fa_groups(cfg, n_thr, kernel, balance):
    """per thread: head list -> groups [(n_heads, kv_head)]"""
    H, gq = cfg.n_head, cfg.gqa
    if balance == 'gqa':
        nkv = cfg.n_head_kv; per = [nkv // n_thr + (1 if i < nkv % n_thr else 0) for i in range(n_thr)]
        per.sort()          # memdec FA5P: 1,2,1,2,2 pattern; order does not matter for the makespan
        heads = {}; kv = 0
        for t, n in enumerate(per):
            heads[t] = [h for k in range(kv, kv + n) for h in range(k * gq, (k + 1) * gq)]; kv += n
    else:
        per = math.ceil(H / n_thr); heads = {t: list(range(t * per, min(H, (t + 1) * per))) for t in range(n_thr)}
    out = {}
    for t, hs in heads.items():
        gs = []; i = 0
        while i < len(hs):
            if kernel in ('g2', 'base', 'bo2') and i + 1 < len(hs) and hs[i] // gq == hs[i + 1] // gq:
                gs.append((2, hs[i] // gq)); i += 2
            else:
                gs.append((1, hs[i] // gq)); i += 1
        out[t] = gs
    return out, {t: len(hs) for t, hs in heads.items()}


KVS_MAX_LAYERS = 32     # memdec.c md_pf_batch_begin: kvs_sr[64] (K and V SET_ROWS per layer) unless MDF2 KVSALL (Q4B)


def lower(cfg, n_kv, plan: Plan, cost: Cost, hw, kv_type='f16', kv_rot=False, amap=None):
    ops = G.build_decode_graph(cfg, n_kv, kv_type, kv_rot, hw.n_threads)
    if plan.agentx: hw = replace(hw, n_threads=hw.n_threads + 1)   # the extra scalar agent thread is thread n (ops: n - 1 = all HVX threads)
    cost.head_dim = cfg.head_dim; cost.model = cfg.name
    if plan.last_fuse:     # decode: GET_ROWS(inp_out_ids) of 1 row is the identity -> wo + residual as in other layers
        L = cfg.n_layer - 1; keep = []
        for o in ops:
            if o.layer == L and o.cls in ('get_rows', 'add'): continue
            if o.layer == L and o.cls == 'wo': o.cls = 'wo+add'; o.name = o.name.replace('.wo', '.wo+add')
            keep.append(o)
        for i, o in enumerate(keep): o.idx = i
        ops = keep
    from . import hw as H
    amap = amap or H.AddrMap()
    notes = []
    s4 = getattr(hw, 'model', 's3') == 's4'
    kv_slow = amap.kv_slow if amap.kv_slow is not None else (amap.blocks is None and amap.late_from < float('inf'))
    if amap.mb is not None:    # Q4B: weights over several static buffers -> offsets in the concatenated buffers, per-buffer maps
        woff, bufs = G.weight_buffers(cfg, 'lm-last' if plan.placement == 'lm-last' else 'default')
        amap = amap.bind(bufs, sr_all=plan.sr_all); kv_slow = amap.kv_slow
        woff = {n.replace('.weight', ''): v for n, v in woff.items()}
        if len(bufs) > 1: notes.append(f'weights in {len(bufs)} static buffers: ' + ', '.join(f'{b[1] / MIB:.1f} MiB {b[2]}..{b[3]}' for b in bufs))
    else:
        woff, wtot = G.weight_layout(ops, 'lm-last' if plan.placement == 'lm-last' else 'default')
    T = hw.n_threads; agent_th = T - 1
    ring_d = plan.dec_reserve if (plan.agent and plan.dec_reserve > plan.ring) else plan.ring   # decode reserve
    op_area = hw.vtcm - (ring_d if plan.agent else 0)
    # threads
    if plan.agent and plan.dedicated:
        op_thr = list(range(T - 1))
    else:
        op_thr = list(range(T))
    gemv_thr = list(range(T - 1)) if plan.agent else list(range(T))
    fa_thr = list(range(T)) if (not plan.agent or plan.fa_threads >= 6 or not plan.dedicated) else list(range(T - 1))   # symbolic: 6 = all threads (T = 6 on v79, 4 on v75)
    # FA kernel feasibility (VTCM partition)
    fa = plan.fa_kernel; resident = plan.fa_resident and fa != 'hmx'
    fa_ops = [o for o in ops if o.kind == 'fa']
    # VTCM split: resident K/V copy + FA scratch (+ mask row) in the op area; FACOMPACT applies to the block-outer kernels only
    need = G.fa_vtcm_need(cfg, n_kv, kv_type, len(fa_thr), plan.fa_compact and fa in ('bo', 'bo2') and plan.fa_balance == 'contig') if fa_ops else 0
    need_full = need
    kvs = plan.kv_chain == 'records' and plan.agent and fa in ('bo', 'bo2')
    if resident and kvs:
        need = 0        # MDKVS: K/V blocks pass through the agent ring; the op area holds the mask rows only
        notes.append('K/V records (MDKVS): K/V blocks pass through the weight ring, no op-area residency' + ('' if s4 else ' (S3 model: K/V on the agent chain)'))
    elif resident and need > op_area:
        notes.append(f'K/V resident needs {need/MIB:.2f} MiB > op area {op_area/MIB:.2f} MiB: FA falls back to per-thread K/V loads')
        resident = False
        if fa == 'bo': fa = 'g2'
    if fa == 'bo2' and not resident: fa = 'g2'
    if fa == 'bo' and not resident: fa = 'g2'
    if fa == 'bo2' and not (cfg.head_dim == 128 and cfg.gqa == 2):
        notes.append('FABOS2 needs head_dim 128 and GQA pairs: bo'); fa = 'bo'
    # tiles
    tiles = []
    prog_ops = []
    n_fa = 0
    last = cfg.n_layer - 1
    occ = {}; keys = []
    for o in ops:
        k = (o.layer, o.cls); n_occ = occ.get(k, 0); occ[k] = n_occ + 1
        key = f'{o.cls}#{n_occ}' + ('@last' if o.layer >= last and o.cls in ('wo', 'get_rows', 'add', 'out_norm', 'lm_head') else '')
        e = ExecOp(o.idx, o.name, o.cls, o.layer, 'fixed', op_thr, wbytes=o.wbytes, kvbytes=o.kv_bytes,
                   act_bytes=0)   # per-op small DMAs: folded into hw.layer_small (not traced individually)
        keys.append(f'{o.cls}#{n_occ}')
        if o.kind == 'gemv':
            c = cost.gemv(o.cls, plan)
            e.prep, e.head, e.tail = c['prep'], c['head'] - c['prep'], c['tail']
            kref = K_REF.get(o.cls, 1024)
            if o.weights[0].K != kref:      # activation transfer + quantization scale with K (other models)
                e.head *= o.weights[0].K / kref; cost.assumed.add('GEMV head (act quantization) scaled with K')
            if plan.agent:
                e.mode = 'gemv_agent'; e.threads = gemv_thr; e.tile_base = len(tiles)
                for w in o.weights:
                    ct0 = cost.tile(plan.gemv_kernel, plan.ovh, w.K, w.qtype)
                    spl = plan.layout == 'split' and (o.cls != 'lm_head' or plan.lm_desc == 'split') and w.qtype == 'q4_0'      # MDSPLIT=1 excludes output.weight; lm_desc 'split' = MDSPLIT=2 includes it
                    for c in range(w.n_ct):
                        off = woff[w.name] + c * w.trow_ddr
                        if s4:
                            sf = amap.slow_frac(off, w.trow_ddr)     # weights-first (MDALATE) measured without effect: no change
                            reg = 'late' if sf > 0.5 else 'early'
                            if spl:      # split tile-row: contiguous, aligned in VTCM for any descriptor shape
                                shape = '1d' if plan.wdesc == '1d' else ('row1' if plan.wrow < 0 else plan.wrow)
                                if isinstance(shape, int) and (w.trow_ddr % shape or (plan.wdesc == '1d-late' and amap.touches_slow(off, w.trow_ddr))): shape = '1d'
                                ct = ct0 * (cost.SPLIT_TILE if plan.gemv_kernel == 'md4' else 1.0) * (cost.pair_rel(w.K) if (plan.gemv_pair and plan.gemv_kernel == 'md4') else 1.0) * cost.kvl_gemv_rel(plan, w.K)
                                u = math.ceil(w.trow_ddr / hw.ring_unit)
                            else:
                                wd = plan.wdesc if plan.layout != 'split' else '2d'     # split layout: wdesc belongs to the split tile-rows
                                shape = '1d' if wd == '1d' or (wd == '1d-late' and reg == 'late') or (o.cls == 'lm_head' and plan.lm_desc == '1d') else 's1'
                                ct = ct0 * (cost.STRIDED_TILE if shape == '1d' else 1.0)
                                u = math.ceil((w.trow_ddr if shape == '1d' else w.trow_vtcm) / hw.ring_unit)
                            q, r = H.shape_qr(shape)
                            le = 1.0 if o.cls == 'lm_head' else hw.layer_eff()
                            de = hw.desc_eff(shape, sf, prewalk=plan.prewalk and spl and o.cls != 'lm_head')   # probes cover layer weights
                            if spl and shape == '1d' and o.cls != 'lm_head': de *= sf + (1.0 - sf) * hw.s1d_fast()   # Q4BMEM
                            tiles.append((o.idx, w.trow_ddr, u, ct, de * le, 'w-late' if reg == 'late' else 'w', q, r))
                        else:
                            u = math.ceil(w.trow_vtcm / hw.ring_unit)
                            reg = 'early' if plan.placement == 'weights-first' else amap.region(off)
                            wd = plan.wdesc if plan.layout != 'split' else '2d'
                            shape = '1d' if wd == '1d' or (wd == '1d-late' and reg == 'late') else '2d'
                            if o.cls == 'lm_head' and plan.lm_desc == '1d': shape = '1d'
                            ct = ct0 * (cost.STRIDED_TILE if shape == '1d' and not spl else 1.0)   # split: aligned loads
                            tiles.append((o.idx, w.trow_ddr, u, ct, hw.w_eff(w.K, o.cls == 'lm_head', shape, reg), 'w-late' if reg == 'late' else 'w', 288.0, 192.0))
                e.n_tiles = len(tiles) - e.tile_base
            else:
                e.mode = 'gemv_base'; e.threads = list(range(T))
                sl = {t: [] for t in range(T)}
                for w in o.weights:
                    ct = cost.tile('base', plan.ovh, w.K, w.qtype)
                    nrpt = math.ceil(math.ceil(w.N / T) / 32) * 32
                    for t in range(T):
                        a = t * nrpt // 32; z = math.ceil(min((t + 1) * nrpt, w.N) / 32)
                        if z > a: sl[t].append([(w.trow_ddr, ct, 1.0)] * (z - a))   # stock 6-chain slice curve is measured in-decode
                e.slices = sl
        elif o.kind == 'fa':
            e.mode = 'fa'; e.threads = fa_thr
            _g = (fa, resident, kvs); n_fa += 1; capped = False
            if kvs and not plan.kvs_all and n_fa > KVS_MAX_LAYERS:
                # Q4B: memdec md_pf_batch_begin keeps 64 K/V SET_ROWS ops for the record plans -> FAs after layer 31 get no plan and
                # run the non-ring FASH path (resident copy if it fits the op area, else per-thread loads)
                kvs = False; capped = True; resident = plan.fa_resident and plan.fa_kernel != 'hmx' and need_full <= op_area
                if fa in ('bo', 'bo2') and not resident: fa = 'g2'
                if n_fa == KVS_MAX_LAYERS + 1:
                    notes.append(f'MDKVS: record plans for the first {KVS_MAX_LAYERS} FA layers only; layers >= {KVS_MAX_LAYERS} '
                                 f'{"resident K/V copy" if resident else "per-thread K/V loads (" + fa + ")"}')
            if fa == 'hmx':
                e.mode = 'fixed'; d = cost.fa_hmx(n_kv); e.prep, e.body, e.tail = 2.0, d - 2.5, 0.5
            else:
                f = cost.fa(fa, plan, resident)
                gr, nh = fa_groups(cfg, len(fa_thr), fa, plan.fa_balance)
                nb = math.ceil(n_kv / 64); elt = G.KV_ELT[kv_type]
                if resident:
                    gl = {t: ([(sum(g[0] for g in gs), f['per_head'] * sum(g[0] for g in gs) + f['per_block']
                                - f.get('pair_save', 0.0) * sum(1 for g in gs if g[0] == 2))] if f['order'] == 'block'
                              else [(g[0], f['pair'] if g[0] == 2 else f['single']) for g in gs]) for t, gs in gr.items()}
                else:
                    gl = {t: [(g[0], f['pair'] if g[0] == 2 else f['single'], [g[1]]) for g in gs] for t, gs in gr.items()}
                    # stock and kernels both load K/V once per (thread, kv head) with block prefetch depth 1
                    # (trace: 14 descriptors for a GQA pair, 13 for a single head; the pair is computed head by head)
                e.prep, e.tail = f['prep'], f['tail']
                kvs = kvs and resident and s4      # ring-mode FA on records; model: K/V on the agent chain
                if kvs: e.prep += cost.KVS_FA_US
                bb = int(64 * cfg.n_head_kv * cfg.head_dim * elt)
                if kvs:    # K block, V block per 64 positions as records of the agent stream, in op order (after this layer's qkv tiles)
                    e.tile_base = len(tiles)
                    ke = hw.desc_eff('1d', 1.0 if kv_slow else 0.0) * hw.layer_eff() if s4 else 1.0
                    for b in range(nb):
                        for _ in range(2): tiles.append((o.idx, bb, math.ceil(bb / hw.ring_unit), 0.0, ke, 'kvr', 512.0, 256.0))
                    e.n_tiles = len(tiles) - e.tile_base
                e.fa = dict(n_blocks=nb, kv_load='ring' if kvs else ('shared' if resident else 'per_thread'), kv_eff=(hw.desc_eff('row1', 1.0 if kv_slow else 0.0) * hw.layer_eff() if s4 else 1.0),
                            kv_chain=(agent_th if (plan.kv_chain in ('agent', 'records') and plan.agent and not capped) else 0),
                            blk_bytes=int(64 * cfg.n_head_kv * cfg.head_dim * elt),
                            head_blk_bytes=int(64 * cfg.head_dim * elt), order=f['order'] if resident else 'head',
                            groups={fa_thr[t]: g for t, g in gl.items() if g}, heads={fa_thr[t]: n for t, n in nh.items()},
                            qprep=f['qprep'], oproc=f['oproc'], kernel=fa, resident=resident)
            fa, resident, kvs = _g
        else:
            d = cost.fixed(key, o, plan)
            n_rows = ROWS.get(o.kind)
            if n_rows is None:
                n_rows = (cfg.n_head if 'q' in o.name.split('.')[-1] else cfg.n_head_kv) if o.kind in ('qk_norm', 'rope') else 1
            nthr = rows_threads(n_rows, len(op_thr))
            e.threads = op_thr[:nthr]
            e.prep = min(d['prep'], d['dur']); e.tail = min(0.5, max(0.0, d['dur'] - e.prep) / 2)
            e.body = max(0.0, d['dur'] - e.prep - e.tail)
            if plan.agent and not plan.dedicated and agent_th in e.threads:
                e.dma_on = {agent_th: max(64, o.act_in // nthr)}
        e.shared_with_agent = plan.agent and agent_th in e.threads and e.mode != 'gemv_agent'
        prog_ops.append(e)
    A = None
    if plan.agent:
        A = dict(thread=agent_th, ring=ring_d, qcap=plan.qcap, shared_cap=plan.shared_cap, tmax=hw.tmax,
                 agent_tiles=plan.agent_tiles and plan.dedicated and not plan.agentx)
    # first-layer warm-up (measured on stock llama.cpp,: layer-0 op excess over layers 2..26; not modeled)
    w0 = {id(e): cost.warmup(k, plan) for e, k in zip(prog_ops, keys) if e.layer == 0}
    tot0 = sum(w0.values())
    # MDWARM: layer-0 span -15 / -13 / -14 us, cost in the head window +13 / +320 / +313 us
    # (a3_W2 / a3_W3 head medians 2773 / 2766 vs 2453 of the f session) (=1 / 2 / 3) [measured]
    wred, wcost = {0: (0.0, 0.0), 1: (15.0, 13.0), 2: (13.0, 320.0), 3: (14.0, 313.0)}[plan.warm if plan.agent else 0]
    scale = max(0.0, 1.0 - wred / tot0) if tot0 > 0 else 1.0
    if plan.keepl2: scale = 0.0     # F KEEPL2: code / static data stay in L2 across armed steps (layer-0 first-use cost gone, F 2.)
    for e in prog_ops:
        if e.layer == 0 and not plan.warm_start: e.prep += w0.get(id(e), 0.0) * scale   # (xcont keeps the layer-0 first-use cost)
    l0x = cost.l0_extra() if not (plan.warm_start or plan.keepl2) else 0.0
    if l0x:      # measured layer-0 first-use excess of this model beyond the 0.6B-based one, on its non-GEMV ops (by duration)
        f0 = [e for e in prog_ops if e.layer == 0 and e.mode == 'fixed']
        tot = sum(e.body + e.prep for e in f0) or 1.0
        for e in f0: e.prep += l0x * (e.body + e.prep) / tot
    if wcost:
        prog_ops.append(ExecOp(len(prog_ops), 'md_warm', 'md_warm', cfg.n_layer, 'fixed', gemv_thr[:5], prep=0.5, body=wcost - 0.5))
    # px2 rule 2: latency-bound accesses of the serial inter-op work, spread over the ops of a layer
    nl = sum(1 for e in prog_ops if e.layer == 1) or 1
    for e in prog_ops: e.lat_n = hw.n_lat_layer / nl if s4 else 0.0
    bh, bt, gap = cost.batch(plan)
    vt = dict(ring=ring_d if plan.agent else 0, op_area=op_area, fa_kv_resident=need if resident else 0,
              max_op_min=max(o.vtcm_min for o in ops))
    pr = Program(prog_ops, tiles, A, bh, bt, gap, vt, cost.host(plan), notes)
    pr.flush_all = plan.ovh == 'base'
    from . import batches as BT
    _b = BT.assign(cfg, n_kv, plan, ops)       # DSP batches of the step (host rule: per-batch VA budget); >1 batch only for the 8B-class models
    # speculative plans: the batch boundary costs ~0 (L, section 4: layer-aligned buffers cut the 8B step from 4 to 2 batches with no TPOT change; the 2.7 ms were real work of tail ops), so only non-speculative plans pay the boundary
    pr.batch_ids = [_b[min(e.idx, len(_b) - 1)] for e in prog_ops] if not plan.spec else [0] * len(prog_ops); pr.batch_cont = plan.batch_cont
    # warm start: the ring is filled with the first tiles of this step during the previous host gap (needs gap >= ring / B)
    pr.prefill = 0
    if (plan.warm_start or plan.xcont) and plan.agent:
        acc = 0
        for t in tiles:
            if acc + t[1] > ring_d * 0.9: break
            acc += t[1]; pr.prefill += 1
        pr.no_ramp = bool(plan.warm_start)   # MDXCONT only pre-streams the ring; the DRAM ramp and layer-0 warm-up stay
    return pr
