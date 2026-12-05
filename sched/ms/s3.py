"""S3-lite helpers: memdec hand plans as Plans, simulated MDDECT windows (dec / head), predicted TPOT, knob space.

Predicted TPOT (the S3-lite objective) uses measured per-step constants outside the DSP decoder+head window:
  MDSPEC on: TPOT = dec + head + (= TPOT - dec - head, final runs f_s_M7_* / f_L_M7_*, median)
  memdec host path without MDSPEC (REUSE+POLL+GREEDY): TPOT = dec + head + D_HOST (final runs f_s_M6_* / f_L_M6_*)
  stock llama.cpp: TPOT = T_dsp + host_model(no memdec host features)."""
import statistics as st
from dataclasses import replace
from . import graph as G, plan as P, sim as S, hw as H, cost as C, sched as SC

MIB, KIB = 1 << 20, 1 << 10
BW_USER = 74.95         # GB/s, the paper bound: reads (all weights in their current format incl. full lm_head + K/V) + K/V row writes at the median single-chain rate; 72.7 was the older value (not a model rate: the simulator's rates live in hw.py)

STOCK = replace(SC.STOCK, ovh='base', host_reuse=False, host_poll=False, host_greedy=False)   # llama.cpp c83f305, no memdec flag
# memdec env bundles of m7/env.sh as Plans (ovh='auto': per-op overheads composed from the measured variant sets)
M4B = replace(SC.STOCK, agent=True, dedicated=True, ring=5 * MIB, qcap=256 * KIB, agent_tiles=True, gemv_kernel='md4',
              fa_kernel='g2', fa_resident=True, fuse_norm=True, fuse_glu=True, fuse_rope=True, fuse_sr=True, fuse_att=False,
              fa_fallback='g2')   # M4B keeps MDFAG2=1 under FABO (M5-M8 hand sets): is the fallback when the block-outer FA does not apply
M5B = replace(M4B, fa_kernel='bo', fuse_att=True)
M6B = replace(M5B, fa_kernel='bo2')
M7B = replace(M6B, spec=True, xcont=True, lm_desc='1d')
M7B3 = replace(M7B, ring=3 * MIB)
# gap17 / v17 'SP' (1.7B measured best of the old knobs) and its host-path version
SP17 = replace(SC.STOCK, agent=True, dedicated=True, ring=5 * MIB, qcap=0, agent_tiles=True, gemv_kernel='base',
               fa_kernel='bo', fa_resident=True)
P17 = replace(SP17, spec=True, xcont=True, lm_desc='1d')
# hand bests (m8/env.sh, m9/final_cfgs.sh) as plans: M8F = split layout + 576-B rows in fast chunks + 1-D in slow
# chunks of the startup map (MDSPLIT MDD2R MDSR1D MDMAP) + weights-first allocation (MDALATE)
M8F = dict(layout='split', wdesc='1d-late', placement='weights-first')
M8B = replace(M7B, **M8F)
M8B3 = replace(M7B3, **M8F)
P17K = replace(P17, gemv_kernel='md4')
P17M8 = replace(P17K, **M8F)
P17M8_3 = replace(P17M8, ring=3 * MIB)
P17KV5 = replace(P17M8, ring=5 * MIB, fa_threads=5, fa_balance='contig', kv_chain='records')   # best 1.7B n_kv 1024

# measured outside-window constants (us): see module doc; filled by tools/s3_consts.py into out/s3_consts.json
import json, os
_CJ = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'profile', 's3_consts.json')
CONSTS = json.load(open(_CJ)) if os.path.exists(_CJ) else {'D_SPEC': 80.0, 'D_HOST': 230.0}


def simulate(cfg, n_kv, plan, amap=None, hw=None, cost=None, kv_type='f16'):
    hw = hw or H.HW(**SC.HW_KW); cost = cost or C.Cost()
    prog = P.lower(cfg, n_kv, plan, cost, hw, kv_type, amap=amap or SC.AMAP)
    from . import batches as BT
    rt = BT.run(replace(hw, n_threads=hw.n_threads + 1) if plan.agentx else hw, prog, S)
    return rt, prog, cost


def windows(cfg, rt):
    d0 = min(a for op, a, z in rt.opspan)
    d1 = max(z for op, a, z in rt.opspan if op.layer < cfg.n_layer)
    head = max(z for op, a, z in rt.opspan if op.layer >= cfg.n_layer) - d1
    return dict(T=rt.t_end, dec=d1 - d0, head=head)


if 'STRIDED_TILE' in CONSTS: C.Cost.STRIDED_TILE = CONSTS['STRIDED_TILE']   # fitted on t40 (tools/s3_consts.py)
# Q4B: TPOT - dec - head with F KEEPL2 (median of the 0.6B / 1.7B F e1 KEEPL2 runs, tools/q4b_val.py), and the models on which
# the runtime disables MDSPEC (measured: Qwen3-4B, 4 misses at the first steps -> host path every step; 1.3)
_QJ = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'profile', 'q4b_consts.json')
if os.path.exists(_QJ): CONSTS.update(json.load(open(_QJ)))
SPEC_OFF = set(CONSTS.get('SPEC_OFF', []))
# TAIL: measured TPOT changes of the step-tail handover (tail_defer) and the bounded dirty-range scans (dirty_hi), out/tail_consts.json
_TJ = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'profile', 'tail_consts.json')
if os.path.exists(_TJ): CONSTS.update({k: v for k, v in json.load(open(_TJ)).items() if not k.startswith('_')})


def tail_delta(plan, n_kv):
    d = 0.0
    if getattr(plan, 'dirty_hi', False): d += CONSTS.get('DIRTYHI_A', 0.0) + CONSTS.get('DIRTYHI_B', 0.0) * (n_kv or 0)
    if getattr(plan, 'tail_defer', False) and plan.spec and plan.keepl2: d += CONSTS.get('TAIL_DEFER', 0.0)
    return d


def _wbytes(cfg):
    return G.step_bytes(G.build_decode_graph(cfg, 256))['total'] if cfg is not None else 0


POLL_OFF_FRAC = ((0.6e9, 0.005), (1.5e9, 0.007), (1e18, 0.010))   # MAINCHK / 3: host polling off gains 0.02-0.04 ms (0.6B, 0.4-0.6 %), 0.10 ms (1.7B, 0.7 %), 0.30-0.37 ms (4B, 0.9-1.0 %)


def _cur():
    return SC.HW_KW.get('proto_bw', 1.0) != 1.0      # current measurement protocol (the sched-final terms are measured under it only)


DEV_DELTA = True      # False: machine-parameter-only predictions (leaves the end-to-end device terms out)


def dev_delta(plan, cfg, n_kv, tp):
    """measured effects of decisions the simulator does not , current protocol only; dense models, spec plans.
    host polling off with committed speculation: -frac x TPOT; MDTAIL FASTACK|FILL0 at n_kv <= 256: -13 us (TAIL 0)
    resident FA on 5 threads at n_kv <= 256: the simulator predicts +99 us, measured -43 us (TAIL 7) -> -142 us x n_layer / 28 (FITTED on 0.6B);
    K/V records at n_kv <= 256 on models below 1.5 GB: measured +81 / +90 us vs predicted +18 / -52 -> +100 us x n_layer / 28
    K/V records at n_kv 1024 on models below 0.6 GB: +35 us (TAIL 5: 6.194 / 6.184 vs 6.155 resident)"""
    d = 0.0
    if not DEV_DELTA or not _cur() or cfg is None or getattr(cfg, 'arch', '') == 'qwen35': return d
    wb = _wbytes(cfg); nl = cfg.n_layer / 28.0
    if plan.spec and not plan.host_poll:
        d -= next(f for lim, f in POLL_OFF_FRAC if wb < lim) * tp
    if plan.tail_defer and plan.spec and n_kv is not None and n_kv <= 256: d -= 13.0
    if n_kv is not None and n_kv <= 256 and plan.agent and plan.fa_threads == 5 and plan.fa_resident and plan.kv_chain != 'records': d -= 142.0 * nl
    if plan.kv_chain == 'records' and n_kv is not None:
        if n_kv <= 256 and wb < 1.5e9: d += 100.0 * nl
        elif n_kv > 256 and wb < 0.6e9: d += 35.0
    return d


def tpot_us(plan, w, cfg=None, n_kv=None):
    t = _tpot_us(plan, w, cfg) + tail_delta(plan, n_kv)
    return t + dev_delta(plan, cfg, n_kv, t)


def _tpot_us(plan, w, cfg=None):
    if cfg is not None and cfg.name in SPEC_OFF and plan.spec: return w['dec'] + w['head'] + CONSTS['D_HOST']
    if plan.spec and plan.keepl2: return w['dec'] + w['head'] + CONSTS.get('D_SPEC_KEEPL2', CONSTS['D_SPEC'])
    if plan.spec: return w['dec'] + w['head'] + CONSTS['D_SPEC']
    if plan.host_reuse and plan.host_poll and plan.host_greedy: return w['dec'] + w['head'] + CONSTS['D_HOST']
    return w['T'] + H.host_model(plan.host_reuse, plan.host_poll, plan.host_greedy).total


def obj(cfg, n_kv, plan, rt):
    """scheduler objective in S3-lite mode: predicted TPOT (us)"""
    return tpot_us(plan, windows(cfg, rt), cfg, n_kv)


def host_cause(plan):
    """host round trip outside the DSP batch, as a stall cause for the scheduler"""
    if plan.spec: return []
    return [('host-gap', CONSTS['D_HOST'] - CONSTS['D_SPEC'] if plan.host_reuse else H.host_model(False, False, False).total)]


def predict(cfg, n_kv, plan, amap=None, **kw):
    rt, prog, cost = simulate(cfg, n_kv, plan, amap=amap, **kw)
    w = windows(cfg, rt); w['tpot'] = tpot_us(plan, w, cfg, n_kv); w['notes'] = prog.notes; w['assumed'] = sorted(cost.assumed)
    return w


def bound_ms(cfg, n_kv, kv_type='f16'):
    by = G.step_bytes(G.build_decode_graph(cfg, n_kv, kv_type))
    wr = cfg.n_layer * 2 * cfg.n_head_kv * cfg.head_dim * G.KV_ELT[kv_type]   # the new K/V row of every layer
    by['write'] = int(wr); by['total'] += int(wr)
    return by['total'] / BW_USER / 1e6, by


def late_from_layer(cfg, b, plan=None):
    """address-map boundary (weight-buffer offset) at the start of layer b (llama.cpp load order); None = no late region"""
    if b is None or b >= cfg.n_layer: return float('inf')
    off, tot = G.weight_layout(G.build_decode_graph(cfg, 256), 'lm-last' if plan is not None and plan.placement == 'lm-last' else 'default')
    return off[f'blk.{b}.attn_k']
