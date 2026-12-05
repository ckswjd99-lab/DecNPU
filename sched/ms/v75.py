"""memsched machine model of the OnePlus 12 (SM8650, Hexagon v75), derived from the S25+ (v79) model of hw.py / cost.py.

install() mutates the process-local model (HW_KW, Cost class, s3 constants, address map), so every scheduler / predictor call in the
process afterwards sees the v75 phone. Every parameter carries a provenance tag in PARAMS:
  measured = a number from a v75 log
  fitted    = one free parameter fitted to ONE measured v75 run (listed; the other numbers of that run are the hold-out check)
  assumed   = copied from the S25+ model (possibly rescaled by a measured ratio); NOT measured on v75. Tomorrow's microbench session
              measures the ones marked 'tomorrow'.
"""
import os, json
from dataclasses import replace
from . import hw as H, cost as C, sched as SC, s3

MIB = 1 << 20
BOUND = 64.0                 # GB/s, single-chain UDMA median (px2 group 7, 576-B rows, MDPWR=1, charging on)
S25_B1 = 72.15               # the S25+ model's own B_agg(1) (hw.py b_agg[0]); proto_bw scales every bulk rate by BOUND / S25_B1
NT = 4                       # HVX contexts (hwinfo: hvx 4; 6 hardware threads, the 2 extra have no HVX context)
K_HVX_FIT = 1.1087           # fitted by tools/v75_calib.py: simulated T06S ctx 256 decoder window = measured 5.768 ms
# TPOT - dec - head with the SIMULATED window values of the same run: 7.66 - 5.768 - 1.495 = 0.397 ms. The measured is 0.22 ms; the other 0.18 ms is
# the simulator's head-window shortfall (measured 1.681 ms = 52 GB/s for 87.5 MB, simulated 1.495) absorbed here so the reference TPOT is reproduced exactly
# refit (tools/v75_p1fit.py; PROFILE=1 of the replanned 0.6B n_kv 256 and 1.7B n_kv 1024 plans, op times scaled by an ASSUMED profiling overhead kappa 0.93)
# per-class compute scales GEMV 1.12 / FA 1.30 / fixed ops 1.20 and window steal 0.0 GB/s (rms 5 % over 8 per-class medians); the uniform k_hvx stays as the fallback
K_G_FIT, K_F_FIT, K_X_FIT, STEAL_FIT = 1.12, 1.15, 1.20, 0.0   # refit on the unprofiled memdec-dect windows of the six final plans (tools/v75_fit3/4.py): K_F 1.30 -> 1.15, agent tile 1.6x, records FA +30 us, MDF_ATT no-op
D_SPEC_MS = 0.262            # re-anchored so that the 0.6B T06S reference reproduces TPOT 7.66 ms with the refit scales (was 0.397 with the uniform k_hvx)
_OLD_D_SPEC_MS = 0.397
# memdec host path without MDSPEC (D_HOST): v75 measured spec on vs off = no difference (8.96 vs 8.90 ms, polling-off preset), so D_HOST = - 0.06 ms
D_HOST_MS = 0.202   # measured: TPOT - dec - head of the six non-speculative final runs (140-240 us, mean 200)
D_SPEC_MS = D_HOST_MS * (94.1 / 226.85)   # ASSUMED: the S25+ ratio of the speculative to the host outside-window time (94 / 227 us); not measured on v75 (the earlier 'no gain' pair was confounded by MDPOLL=0)
# v75 startup address map (memdec-map, 3 sessions): 38 / 39 / 36 of 39 chunks slow, boundary 8 / 0 / 24 MiB -> everything is 4 KiB-leaf memory
V75_LATE_FROM = 0.0

PARAMS = {
    'bound_GBps':        (BOUND, 'measured', 'px2 group 7, 4 runs median 64.0 (62.5-64.1)'),
    'vtcm_MiB':          (8, 'measured', 'hwinfo; same as v79 (ring up to 5 MiB used by memdec)'),
    'hvx_contexts':      (NT, 'measured', 'hwinfo hvx 4 (v79: 6); op threads 3 + 1 DMA agent thread with the dedicated agent, FA 3 or 4'),
    'b_agg(1)':          (BOUND, 'measured', 'single chain, see bound'),
    'b_agg(2), b_agg(3)': ('66.0, 63.6 x 64.0/72.15', 'assumed', 'S25+ chain ratios; tomorrow: GGML_HEXAGON_DMABENCH=1 MDB8=1 MDMERGE=10 (chains 1/2/3)'),
    '6-chain curve':     ('S25+ shape x 64.0/72.15', 'assumed', 'only chains <= 4 exist on v75 (3 op + agent)'),
    'chunk map':         ('all slow (late_from 0)', 'measured', '4 KiB-leaf everywhere in 3 of 3 memdec-map startup measurements'),
    'page cost 2-D tile (s1)': ('S25+ 11.1 ns x (21.3 % / 16.3 % single-chain loss slow vs fast)', 'assumed', 'ratio of the startup bench: v75 51.6/65.6, S25+ 57.6/68.8 GB/s'),
    'page cost 576-B rows': ('0.75 ns', 'assumed', 'v75 startup bench 2-D 576/576 fast 64.7 vs slow 63.9 GB/s (1.2 %); S25+ ratio 6.9 ns / 11 % scaled'),
    'page cost 1-D':     ('1.8 ns', 'assumed', 'v75 startup bench 1-D fast 65.6 vs slow 63.6 GB/s (3.1 %); S25+ 3.05 ns / 5.3 % scaled'),
    'compute scale k_hvx': ('fitted', 'fitted', 'single multiplier on every compute time (GEMV tile / head / tail, fixed ops, FA per-block, op prep) so that the simulated '
                            'T06S ctx 256 decoder window = measured 5.76 ms (s3_mdpoll: 5.786 / 5.763 / 5.755). Hold-out: lm_head window 1.65-1.69 ms, TPOT 7.66 ms'),
    'compute split by class': ('uniform', 'assumed', 'GEMV, FA and fixed ops all scale by the same k_hvx (the v75 P1 profile s3_p1 could refine this; not done)'),
    'DMA latency, issue cost, ramp, hook cost': ('S25+ values', 'assumed', 'ramp_f0 0.65 / ramp_t 300 us, desc_lat 0.305 us etc. unchanged'),
    'D_SPEC (TPOT - dec - head)': (D_SPEC_MS, 'fitted', 'one run: measured 0.22 ms + 0.18 ms head-window shortfall of the simulator (head hold-out error -11 %); the head residual does not scale with the model (1.7B head is 2x the bytes): expect a TPOT bias up to ~0.2 ms optimistic on 1.7B'),
    'D_HOST (no MDSPEC)': (D_HOST_MS, 'assumed', 'D_SPEC - 0.06 ms from one polling-off pair (spec off 8.90 vs on 8.96 ms); not measured with polling on'),
    'DIRTYHI / TAIL_DEFER deltas': (0.0, 'assumed', 'S25+ values dropped (tail knobs unmeasured on v75; already inside D_SPEC for the T06S reference)'),
    'FA kernels, HMX FA': ('S25+ cost sets', 'assumed', 'n_kv 1024 may use the HMX FA path in stock llama.cpp (v75 untested); plans use the HVX FA (MDFADEC)'),
}


FA_OK = False   # True: the kvl FA family (failed the v75 accuracy check) is allowed in the plan space (what-if: 'with FA variants')


def set_variants(include_pending=True, op_threads=4, fa_ok=False):
    from . import variants as V
    SC.DEV_VARIANTS = set(V.allowed('v75', op_threads=op_threads, include_pending=include_pending, ignore_failed=fa_ok))
    from . import kvl; kvl.ARCH = 'v75'


def install(k_hvx=K_HVX_FIT, k_g=K_G_FIT, k_f=K_F_FIT, k_x=K_X_FIT, steal=STEAL_FIT, agentx=True, agt_scale=1.6, agt_extra=0.0, pending=True, spec=True):
    """switch the process to the v75 model (k_hvx = compute scale vs the S25+ cost sets)"""
    SC.NT = NT; SC.V75_SAFE = True; SC.V75_SPEC_OK = spec; SC.AGENTX_OK = agentx; set_variants(include_pending=pending, fa_ok=FA_OK)      # plan-space constraint after the crashes (HEADLAST + MDSPEC / XCONT)
    SC.HW_KW.clear(); SC.HW_KW.update(n_threads=NT, proto_bw=BOUND / S25_B1, agent_tile_scale=agt_scale, agent_tile_extra=agt_extra)
    mj = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'profile', 'v75', 'v75_measured.json')   # written by d2_report.py bench --json after the microbench session
    if os.path.exists(mj):
        m = json.load(open(mj))
        if 'b_agg' in m: SC.HW_KW.update(b_agg=tuple(m['b_agg']), proto_bw=1.0)   # measured chains 1 / 2 / 3 aggregate (GB/s), replaces the scaled S25+ ratios
    # page costs (ns per cold 4 KiB page): they must go through HW_KW; assigning H.HW.page_ns (as before) changes the class attribute only, while every
    # HW instance keeps the dataclass default captured at class creation (S25+ values), so the v75 costs were never applied
    SC.HW_KW['page_ns'] = (('s1', 11.1 * 21.3 / 16.3), ('c576', 0.75), ('1d', 1.8), ('c512x', 1.8), ('c640', 0.75))
    SC.HW_KW['layer_small_cur'] = H.HW.__dataclass_fields__['layer_small'].default      # window steal: S25+ legacy value (assumed; the S25+ current-protocol 0.36 is not valid here, profile item)
    s3.DEV_DELTA = False                                                                  # the S25+ device terms (polling off, tail, FA5 / records at n_kv 256) are not measured on v75
    s3.BW_USER = BOUND
    s3.CONSTS['D_SPEC'] = s3.CONSTS['D_SPEC_KEEPL2'] = D_SPEC_MS * 1000
    s3.CONSTS['D_HOST'] = D_HOST_MS * 1000
    for k in ('DIRTYHI_A', 'DIRTYHI_B', 'TAIL_DEFER'): s3.CONSTS[k] = 0.0
    from . import vtable as VT; C.Cost.VT = VT.VTable('v75'); C.Cost.KVL_ARCH = 'v75'; C.Cost.NO_ATT = True; C.Cost.PAIR_TILE = 0.794; C.Cost.KVS_FA_US = 30.0   # v75: MDF_ATT unavailable (needs 5 op workers); records-ring FA +30 us per op (fit; S25+ 6.3)
    if not getattr(C.Cost, '_v75', False):
        C.Cost._v75 = True
        C.Cost.K_HVX = 1.0
        o_gemv, o_tile, o_fixed, o_fa = C.Cost.gemv, C.Cost.tile, C.Cost._fixed, C.Cost.fa
        # per-class compute scales: K_G (GEMV tile / head / tail), K_F (FA), K_X (fixed ops); None = the uniform k_hvx
        kg = lambda s: s.K_G if getattr(s, 'K_G', None) else s.K_HVX
        kf = lambda s: s.K_F if getattr(s, 'K_F', None) else s.K_HVX
        kx = lambda s: s.K_X if getattr(s, 'K_X', None) else s.K_HVX
        C.Cost.gemv = lambda s, cls, plan: {k: v * kg(s) for k, v in o_gemv(s, cls, plan).items()}
        C.Cost.tile = lambda s, *a, **kw: o_tile(s, *a, **kw) * kg(s)
        C.Cost._fixed = lambda s, key, op, plan: {k: v * kx(s) for k, v in o_fixed(s, key, op, plan).items()}
        def fa(s, kernel, plan, resident):
            d = o_fa(s, kernel, plan, resident)
            return {k: (v * kf(s) if k in ('prep', 'single', 'pair', 'per_head', 'per_block', 'pair_save') else v) for k, v in d.items()}
        C.Cost.fa = fa
    C.Cost.K_HVX = k_hvx; C.Cost.K_G, C.Cost.K_F, C.Cost.K_X = k_g, k_f, k_x
    if steal is not None: SC.HW_KW['layer_small_cur'] = steal; SC.HW_KW['layer_small'] = steal
    SC._W.clear()


def amap():
    return H.AddrMap(V75_LATE_FROM * MIB)
