"""memdec configurations (env-flag hand schedules..) expressed as Plans, with their measured logs.

p1: PROFILE=1 log (per-op times, DSP batch) used as the validation target; tpot: measured TPOT (ms, non-profiled runs,
MEMDEC; None if not measured); host: measured host gap (us) of that milestone (HOSTTIME sums).
role: 'cal' = per-op overhead set of this plan was taken from this config's own trace (only the schedule-dependent
part is a prediction), 'hold' = no constant was taken from this config (out-of-sample)."""
from .plan import Plan, MIB, KIB

B = dict(agent=False, ovh='base', gemv_kernel='base', fa_kernel='base', fa_resident=False, fuse_norm=False,
         fuse_glu=False, fuse_rope=False, fuse_sr=False, fuse_att=False, host_reuse=False, host_poll=False, host_greedy=False)
M2 = dict(B, agent=True, dedicated=True, ring=3 * MIB, ovh='fd')
M2_ = M2
M3 = dict(M2, ovh='md', gemv_kernel='md4', host_reuse=True, host_poll=True)
M4F = dict(M3, ovh='fu', fuse_norm=True, fuse_glu=True, fuse_rope=True, fuse_sr=True)
M4 = dict(M4F, ovh='fu2', qcap=256 * KIB, fa_kernel='g2', fa_resident=True, ring=5 * MIB)
M5 = dict(M4, ovh='fu3', fa_kernel='bo', fuse_att=True, host_greedy=True)

H0, H2, H3, H4, H5 = 466.0, 466.0, 296.0, 275.0, 175.0   # host gap us: 4. (stock host path),, 4.

CASES = [
    # name, plan fields, n_kv, p1 log, measured TPOT ms, host us, role
    ('M0 stock llama.cpp', B, 256, 'm0/p1_def.err', 10.10, H0, 'cal'),
    # early builds (08:14-08:41): the agent never computes tiles (md_gemv_agent_tile added later, best 08:48)
    ('M2 shared agent 2MiB', dict(B, agent=True, dedicated=False, ring=2 * MIB, agent_tiles=False), 256, 'm2/logs/p1_x1.err', 7.93, H0, 'hold'),
    ('M2 shared agent 4MiB', dict(B, agent=True, dedicated=False, ring=4 * MIB, agent_tiles=False), 256, 'm2/logs/p1_r4.err', None, H0, 'hold'),
    ('M2 dedicated 3MiB (no FASTDIRTY)', dict(B, agent=True, dedicated=True, ring=3 * MIB, agent_tiles=False), 256, 'm2/logs/p1_d3.err', 7.55, H0, 'hold'),
    ('M2 dedicated 4MiB (no FASTDIRTY)', dict(B, agent=True, dedicated=True, ring=4 * MIB, agent_tiles=False), 256, 'm2/logs/p1_d4.err', None, H0, 'hold'),
    ('M2 dedicated 3MiB FASTDIRTY, agent no tiles', dict(M2_, agent_tiles=False), 256, 'm2/logs/p1_d3fd.err', None, H2, 'hold'),
    ('M2 best', M2, 256, 'm2/logs/p1_best.err', 7.08, H2, 'cal'),
    ('M3 +MDKERN only', dict(M2, gemv_kernel='md4'), 256, 'm3/logs/p1_k1.err', 6.51, H2, 'hold'),
    ('M3 best', M3, 256, 'm3/logs/p1_fin.err', 6.32, H3, 'cal'),
    ('M3 best, ring 5MiB', dict(M3, ring=5 * MIB), 256, 'm4/logs/p1_m35.err', 6.29, H3, 'hold'),
    ('M4 fusion only (FIFO HOL)', M4F, 256, 'm4/logs/p1_all.err', 6.31, H3, 'cal'),
    ('M4 fusion + QCAP', dict(M4F, qcap=256 * KIB), 256, 'm4/logs/p1_q256.err', 6.02, H3, 'hold'),
    ('M4 +FAG2 (per-thread K/V)', dict(M4, ring=3 * MIB, fa_resident=False), 256, 'm4/logs/p1_g2.err', 5.94, H4, 'hold'),
    ('M4 +FASH ring 3MiB', dict(M4, ring=3 * MIB), 256, 'm4/logs/p1_j3.err', 5.80, H4, 'hold'),
    ('M4 best (ring 5MiB)', M4, 256, 'm5/logs/f4_M4B_p1.err', 5.78, H4, 'cal'),
    ('M5 FABO+QK2 on M4', dict(M4, fa_kernel='bo'), 256, 'm5/logs/s10_bop1.err', 5.691, H4, 'hold'),
    ('M5 best', M5, 256, 'm5/logs/f4_M5B_p1.err', 5.56, H5, 'cal'),
    ('M5 best, FA 5 thr GQA-balanced', dict(M5, fa_threads=5, fa_balance='gqa'), 256, None, 5.673, H5, 'hold'),
    ('M5 best, K/V on agent chain', dict(M5, kv_chain='agent'), 256, None, 5.569, H5, 'hold'),
    ('M5 best, ring 6MiB', dict(M5, ring=6 * MIB), 256, None, 5.557, H5, 'hold'),
    # n_kv 1024 (861-token prompt)
    ('L M4 best (HMX FA)', dict(M4, fa_kernel='hmx'), 1024, 'm5/logs/f4_L_M4B_p1.err', 10.188, H4, 'cal'),
    ('L M4 + HVX FA, ring 5MiB (K/V not resident)', M4, 1024, 'm5/logs/s4_Lhvxp1.err', 8.12, H4, 'hold'),
    ('L M4 + HVX FA, ring 3MiB (K/V resident)', dict(M4, ring=3 * MIB), 1024, 'm5/logs/s4_Lhvx3p1.err', None, H4, 'hold'),
    ('L M5 best ring 5MiB', M5, 1024, None, 7.90, H5, 'hold'),
    ('L M5 best ring 3MiB', dict(M5, ring=3 * MIB), 1024, 'm5/logs/f4_L_M5B3_p1.err', 7.158, H5, 'hold'),
]


def plan_of(name, fields):
    return Plan(name=name, **fields)
