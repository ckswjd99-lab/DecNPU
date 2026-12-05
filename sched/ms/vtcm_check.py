"""Exact VTCM budget check of a decode plan against the DSP runtime (the class of failure: plan feasible in the model, VTCM-TOO-SMALL on the device).

The runtime's own code is compiled for the host (vtcm_oracle.c, stubs for the Hexagon SDK headers in hostshim/): the HVX GEMV layout builder and
solver (htp/matmul-ops.h) and md_pf_plan_op (htp/memdec.c, extracted from the source at build time, so an edit of the runtime shows up here).
Mirrored decisions (ggml-hexagon.cpp host side, htp/matmul-ops.c + memdec.c DSP side), per decode GEMV class of the model:
  * session / op budgets: PF_VTCM = plan ring, MDPFDEC = decode reserve; the decode op area (DSP ctx->vtcm_size, host sess->vtcm_size) is VTCM - reserve;
    with DECKP (always set by a plan with a decode reserve) MUL_MAT / MUL_MAT_ADD kernel parameters are sized for the session op area (VTCM - ring),
    the fused NX parameters (precompute_fused_nx) for the decode op area.
  * n_prefetch: largest of 16, 8, 4, 2 whose layout fits the budget; the DSP rebuilds the layout from kparams->n_prefetch and fails with VTCM_TOO_SMALL
    when it exceeds the op area, unless md_gemv_compact applies (DECKP, 1 activation row, the op is a kind-0 plan entry, q8 row + f32 row fit).
  * kind-0 plan entry = md_pf_plan_op accepts the op (Q4_0, F32 1-row activation, no HMX, K % 32, units * 4 <= ring units, and NOT split weights
    together with the pair kernel (MDKERN=2 + MDSPLIT: `n_split && pair` returns false)).
  * decode FA scratch (+ resident K/V copy) and the 1-row SWIGLU / activation rows: sched.dec_op_need; speculation snapshot: MD_SPEC_SNAP.
Not mirrored: Qwen3.5 GDN / state ops (device-evidenced configs only); HMX kernels (1-row decode GEMVs are never HMX).
"""
import os, re, subprocess, ctypes
HERE = os.path.dirname(os.path.abspath(__file__))
RT = os.path.normpath(os.path.join(HERE, '..', '..', 'runtime', 'llama.cpp', 'ggml', 'src', 'ggml-hexagon', 'htp'))
BUILD = os.path.join(os.environ.get('MEMSCHED_BUILD', os.path.join(HERE, '..', 'build')), 'vtcm_oracle')
KIB, MIB = 1024, 1 << 20
MD_SPEC_SNAP = 128 * KIB
_lib = None
PAIR_SPLIT_PLANNED = False   # what-if: the runtime guard `n_split && pair` of md_pf_plan_op removed (md4p + split weights become plan entries); False = the runtime as it is


def _build():
    os.makedirs(BUILD, exist_ok=True)
    src = open(os.path.join(RT, 'memdec.c')).read().split('\n')
    i = next(k for k, l in enumerate(src) if l.startswith('static bool md_pf_plan_op('))
    j = next(k for k in range(i, len(src)) if src[k] == '}')
    open(os.path.join(BUILD, 'md_plan_op.inc'), 'w').write('\n'.join(src[i:j + 1]) + '\n')
    so = os.path.join(BUILD, 'vtcm_oracle.so')
    subprocess.check_call(['gcc', '-shared', '-fPIC', '-w', '-D__fp16=short', '-I' + RT, '-I' + os.path.join(RT, '..'), '-I' + os.path.join(HERE, 'hostshim'),
                           '-I' + BUILD, os.path.join(HERE, 'vtcm_oracle.c'), '-o', so])
    return so


def lib():
    global _lib
    if _lib is None:
        L = ctypes.CDLL(_build()); u = ctypes.c_uint64; i = ctypes.c_int
        L.o_layout.restype = u; L.o_layout.argtypes = [i, i, i, i, u, u, u, u, i, i]
        L.o_solve.restype = u; L.o_solve.argtypes = [i, i, i, i, u, u, u, u, i, u]
        L.o_act_row.restype = u; L.o_act_row.argtypes = [i]
        L.o_round.restype = u; L.o_round.argtypes = [u, u]
        L.o_plan_ok.restype = i; L.o_plan_ok.argtypes = [i] * 9
        _lib = L
    return _lib


# htp_op_code values (htp-ops.h): MUL_MAT 4, MUL_MAT_NX 6, MUL_MAT_ADD 8
OP_MM, OP_NX, OP_MMA = 4, 6, 8


def _units(plan, hw, flags_fastk=True):
    pf = plan.dec_reserve or plan.ring
    return (pf - 8 * 256 - (128 * KIB if flags_fastk else 0) - 32 * KIB) // 128


def check(cfg, n_kv, plan, hw, graph=None, kv_type='f16'):  # noqa
    """-> dict(ok, errors=[...], warnings=[...], classes=[...]) for the decode GEMVs of cfg (dense Q4_0 models)"""
    from . import graph as G, sched as SC
    L = lib(); kt_row, kt_blk = 0, 0
    # kernel type enums
    class _K: pass
    import ctypes as C
    L.o_kt_row.restype = C.c_int; L.o_kt_block.restype = C.c_int; L.o_qk_tiled.restype = C.c_int
    kt_row, kt_blk = L.o_kt_row(), L.o_kt_block()
    # op threads of the session (ggml-hexagon.cpp session init): a dedicated HVX agent (MDXPREFETCH=2 without MDAGENTX) takes one HVX context
    # (sess->n_threads -= 1; host kernel parameters and DSP layouts use it); the scalar agent (agentx) and the shared agent leave all HVX contexts to the ops
    thr = hw.n_threads - 1 if (plan.agent and plan.dedicated and not plan.agentx and hw.n_threads >= 3) else hw.n_threads
    res = plan.dec_reserve
    op_area = hw.vtcm - (res or plan.ring)                      # DSP ctx->vtcm_size during the decode graph
    sess_area = hw.vtcm - plan.ring                             # budget of the stock kernel parameters under DECKP
    mm_budget = sess_area if res else op_area
    nx_budget = op_area
    pair = bool(plan.gemv_pair); split_all = plan.layout == 'split'; lm_split = split_all and plan.lm_desc == 'split'
    errs, warns, classes, seen = [], [], [], set()
    ops = graph or G.build_decode_graph(cfg, n_kv, kv_type, n_threads=thr)
    qk = L.o_qk_tiled()
    for o in ops:
        if o.kind != 'gemv': continue
        ws = o.weights; K = ws[0].K; Ns = [w.N for w in ws]; nxop = len(ws) > 1; add = bool(o.meta.get('add'))
        is_lm = o.cls == 'lm_head'
        key = (nxop, add, K, tuple(Ns), is_lm)
        if key in seen: continue
        seen.add(key)
        if ws[0].qtype != 'q4_0' and ws[0].qtype != 'Q4_0':
            warns.append(f'{o.cls}: weight type {ws[0].qtype} is not Q4_0 (never a plan entry; layout not mirrored)'); continue
        split = int(split_all and (lm_split or not is_lm))
        pair_arg = int(pair and not PAIR_SPLIT_PLANNED)
        npf_nx = None
        if nxop:   # precompute_fused_nx: d = 16, 8, 4, 2 against the decode op area; DSP: same layout from kparams->n_prefetch
            src0_row = K // 32 * 18; act_tiled = L.o_act_row(K)
            for d in (16, 8, 4, 2):
                if L.o_layout(kt_row, K, 1, thr, 0, src0_row, act_tiled, 0, d, 1) <= nx_budget: npf_nx = d; break
            if npf_nx is None:
                warns.append(f'{o.cls}: fused NX layout {L.o_layout(kt_row, K, 1, thr, 0, src0_row, act_tiled, 0, 2, 1)} B (n_prefetch 2) > decode op area {nx_budget} B: the host does not fuse it (separate MUL_MATs)')
        pieces = [(OP_NX, Ns, True)] if (nxop and npf_nx) else [(OP_MMA if (add and not nxop) else OP_MM, [n], False) for n in Ns]
        for opcode, nn, fused in pieces:
            planned = bool(plan.agent) and bool(L.o_plan_ok(opcode, K, *(nn + [0, 0, 0])[:3], len(nn) if fused else 1, split, pair_arg, _units(plan, hw)))
            src0_row = K // 32 * 18; act_tiled = L.o_act_row(K)
            if fused:
                npf = npf_nx; need = L.o_layout(kt_row, K, 1, thr, 0, src0_row, act_tiled, 0, npf, 1)
            else:
                ktp = kt_blk if 1 < thr else kt_row
                bias = nn[0] * 4 if opcode == OP_MMA else 0
                npf = 2
                for d in (16, 8, 4, 2):
                    if L.o_layout(ktp, K, 1, thr, nn[0] * 4, src0_row, K * 4, bias, d, 0) <= mm_budget: npf = d; break
                if opcode == OP_MMA and not L.o_solve(ktp, K, 1, thr, nn[0] * 4, src0_row, K * 4, bias, npf, mm_budget):
                    # ggml-hexagon.cpp MUL_MAT + ADD fusion: kernel parameters of the fused op do not fit -> no fusion (separate MUL_MAT and ADD ops)
                    warns.append(f'{o.cls}: MUL_MAT_ADD fusion skipped (fused layout does not fit {mm_budget} B): separate MUL_MAT + ADD (one extra ADD op per layer, not modelled)')
                    opcode = OP_MM; bias = 0
                    planned = bool(plan.agent) and bool(L.o_plan_ok(opcode, K, *(nn + [0, 0, 0])[:3], 1, split, pair_arg, _units(plan, hw)))
                    for d in (16, 8, 4, 2):
                        if L.o_layout(ktp, K, 1, thr, nn[0] * 4, src0_row, K * 4, bias, d, 0) <= mm_budget: npf = d; break
                if not L.o_solve(ktp, K, 1, thr, nn[0] * 4, src0_row, K * 4, bias, npf, mm_budget):
                    errs.append(f'{o.cls}: no HVX kernel parameters within the budget {mm_budget} B (K {K}, {thr} threads, n_prefetch 2 needs {L.o_layout(ktp, K, 1, thr, nn[0] * 4, src0_row, K * 4, bias, 2, 0)} B): UNSUPPORTED kernel, the op leaves the NPU'); continue
                need = L.o_layout(ktp, K, 1, thr, nn[0] * 4, src0_row, act_tiled, bias, npf, 0)
            compact = (bool(res) and planned and L.o_round(act_tiled, 128) + L.o_round(K * 4, qk * 4) <= op_area)   # md_gemv_compact (DECKP is set with every reserve)
            classes.append(dict(cls=o.cls, opcode=opcode, K=K, N=nn, planned=planned, n_prefetch=npf, need=need, op_area=op_area, compact=compact))
            if not planned and plan.agent and split_all and pair and not PAIR_SPLIT_PLANNED:
                warns.append(f'{o.cls}: not a plan entry (split weights + pair kernel): no agent stream for this op, stock kernel')
            if need > op_area and not compact:
                errs.append(f'{o.cls}: VTCM-TOO-SMALL: stock layout {need} B (n_prefetch {npf}) > decode op area {op_area} B and md_gemv_compact does not apply '
                            f'({"op is not a kind-0 plan entry" if not planned else "no DECKP / rows do not fit"})')
    if plan.agent and split_all and pair and not PAIR_SPLIT_PLANNED:
        errs.append('gemv_pair (md4p) with split weights: md_pf_plan_op rejects it (`n_split && pair`), so no GEMV is a plan entry: the agent does not stream any weights (the simulator assumes it does)')
    if res:
        fa = SC.dec_op_need(cfg, n_kv, plan, kv_type)
        if fa > op_area: errs.append(f'decode FA / SWIGLU / activation scratch {fa} B > decode op area {op_area} B')
        if plan.spec and MD_SPEC_SNAP > op_area: errs.append('speculation snapshot area exceeds the decode op area')
    return dict(ok=not errs, errors=errs, warnings=warns, classes=classes)
