""" per-op compute cost model c(op, threads, variant) from calib.json.

Sets ('base', 'fd', 'md', 'fu', 'fu2', 'fu3') are the per-op overhead levels of the memdec milestones; ovh='auto'
composes variants for the scheduler: unfused ops from 'md', fused NORM/GLU/ROPE/SR from 'fu2', fused
attention prep from 'fu3'. Values that are extrapolated rather than measured are listed in Cost.assumed."""
import json, os, statistics as st
from .hw import host_model

HERE = os.path.dirname(os.path.abspath(__file__))
BYTES_PER_TILE = {'q4_0': 576, 'q8_0': 1088, 'q6_k': 840}


def _lin(pts):
    """least-squares a + b*K over (K, t) points"""
    xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - b * mx, b


class Cost:
    def __init__(self, path=None, fa_hmx_us=None, fa_q8=None):
        self.C = json.load(open(path or os.path.join(HERE, '..', 'profile', 'calib.json')))
        self.tfit = {k: _lin([(int(K), t) for K, t in v.items()]) for k, v in self.C['tile'].items()}
        self.fa_hmx_us = fa_hmx_us          # {n_kv: us} measured
        self.fa_q8 = fa_q8                  # optional per-block multiplier for Q8_0 K/V (measured ratio)
        self.assumed = set()

    # ---- sets
    def _set(self, plan, variant=None):
        if plan.ovh != 'auto': return self.C['sets'][plan.ovh]
        return self.C['sets'][variant or 'md']

    def gemv(self, cls, plan):
        c = cls if cls != 'wo' else 'wo+add'
        if c == 'lm_head': c = 'qkv'; self.assumed.add('lm_head head/prep = qkv head/prep (same K, not traced)')
        if plan.ovh == 'auto':
            fused = (c in ('qkv', 'gate_up') and plan.fuse_norm) or (c == 'down+add' and plan.fuse_glu)
            s = self.C['sets']['fu2' if fused or c == 'wo+add' else 'md']
        else: s = self.C['sets'][plan.ovh]
        g = s['gemv'][c + '#0']
        return dict(prep=g['prep'], head=g['head'], tail=g['tail'])

    # MDSPLIT (2.2, VTCM kbench case 31, 5 threads): md4 split kernel _1t_s2 141.0 GB/s vs md4 640-B slots 135.3 -> tile time x0.960
    # the base split kernel (tiled_vec_dot_q4_0s_32x1, same statements as upstream) is ASSUMED as fast as base
    SPLIT_TILE = 135.3 / 141.0
    STRIDED_TILE = 1.10   # ASSUMED: GEMV reading 576-B-stride (unaligned) tiles from a 1-D packed stream (vmemu/valign), not measured

    def tile(self, kernel, ovh, K, qtype='q4_0'):
        if kernel == 'nocomp': return 0.05            # GGML_HEXAGON_NOCOMP (diagnostic: dot skipped)
        k = 'md4' if kernel == 'md4' else ('base' if ovh == 'base' else 'base_fd')
        a, b = self.tfit[k]
        t = a + b * K
        if qtype != 'q4_0':
            t *= BYTES_PER_TILE[qtype] / 576; self.assumed.add(f'{qtype} GEMV tile time scaled by bytes from Q4_0')
        if K not in (1024, 2048, 3072): self.assumed.add(f'GEMV tile time at K={K} extrapolated linearly in K')
        return t

    def _fixed_set(self, cls, plan):
        if plan.ovh != 'auto': return self.C['sets'][plan.ovh]
        v = 'md'
        if cls in ('rms_norm', 'out_norm') and plan.fuse_norm: v = 'fu2'
        if cls == 'swiglu' and plan.fuse_glu: v = 'fu2'
        if cls in ('qk_norm', 'rope') and plan.fuse_rope: v = 'fu2'
        if cls == 'set_rows' and plan.fuse_sr: v = 'fu2'
        if (not self.NO_ATT or plan.agentx) and cls in ('qk_norm', 'rope', 'set_rows') and plan.fuse_att: v = 'fu3'   # agentx: 4 op workers run the fused dispatch (MD_ATTF_NW 4: 2 q workers) # v75: MD_ATTF_NW = 5 op workers > 4 HVX threads: MDF_ATT is a no-op (separate ROPE / SET_ROWS ops; qk_norm folded, SET_ROWS pair = fu2)
        return self.C['sets'][v]

    NO_ATT = False
    KVL_ARCH = None     # set by the device install: arch of the kvl rows (ms.kvl.ARCH)
    def kvl_gemv_rel(self, plan, K=None):
        if not plan.kvl_gemv: return 1.0
        from . import kvl
        r = kvl.rel('gemv', plan.kvl_gemv, 'r=2' if plan.gemv_pair else 'r=1', self.KVL_ARCH, K)
        if r is None: self.assumed.add(f'kvl gemv {plan.kvl_gemv}: no table row, ratio 1'); return 1.0
        self.assumed.add('kvl rows from hexagon-sim (L2-hot, single thread), not a device sweep'); return r
    VT = None           # ms.vtable.VTable of the device (set by the device install); rows of source sim / device
    def pair_rel(self, K):
        if self.KVL_ARCH:     # device rows of the library bench (default r = 2 per pass over twice the r = 1 time): v79 0.91, v75 0.97 (the v75 simulator said 0.79)
            from . import kvl
            a, b = kvl.cyc('gemv', 'gemv.default', 'r=2', self.KVL_ARCH, K), kvl.cyc('gemv', 'gemv.default', 'r=1', self.KVL_ARCH, K)
            if a and b and kvl.has_device(self.KVL_ARCH, 'gemv'):
                self.assumed.add(f'GEMV pair ratio from the {self.KVL_ARCH} device bench'); return a / (2 * b)
        r = self.VT.rel('gemv.q4_0.md4_2t_s2', K) if self.VT else None
        if r is None: self.assumed.add('2-tile-row GEMV kernel: constant ratio PAIR_TILE (no vtable row)'); return self.PAIR_TILE
        if self.VT.source('gemv.q4_0.md4_2t_s2') == 'sim': self.assumed.add('2-tile-row GEMV kernel ratio from hexagon-sim (single thread), not a device sweep')
        return r
    PAIR_TILE = 0.88    # two split tile-rows per pass (2t_s2): hexagon-sim K=1024 per tile-row v79 0.88, v75 0.794
    ATT4_SCALE = 1.15   # ASSUMED: fused attention-prep dispatch on 4 workers (q rows on 2 instead of 3 workers: 8 vs 5.3 heads per worker); measure with
    ROT_US = 9.84   # llama.cpp attention rotation MUL_MAT (quantized K/V), measured m6/logs/v4_G_p1 (1102 us / 112)

    # per-model non-GEMV op cost ratios + layer-0 first-use extra from one PROFILE=1 run of that model (tools/s4_opcal.py)
    _OJ = os.path.join(HERE, '..', 'profile', 's4_opcal.json')
    OPCAL = json.load(open(_OJ)) if os.path.exists(_OJ) else {}
    KVS_FA_US = 6.3     # MDKVS ring-mode FA: extra per FA op over the simulated one [fit]

    def opcal(self, cls):
        c = self.OPCAL.get(getattr(self, 'model', None))
        return c['ratio'].get(cls, 1.0) if c else 1.0

    def l0_extra(self):
        c = self.OPCAL.get(getattr(self, 'model', None))
        return c['l0_extra'] if c else 0.0

    def fixed(self, key, op, plan):
        r = self._fixed(key, op, plan); k = self.opcal(op.cls)
        if k != 1.0: r = dict(dur=r['dur'] * k, prep=r['prep'] * k)
        return r

    def _fixed(self, key, op, plan):
        base = key.split('@')[0]
        if op.kind == 'rot': return dict(dur=self.ROT_US, prep=1.0)
        s = self._fixed_set(base.split('#')[0], plan)
        fx = s['fixed']
        d = fx.get(key) or fx.get(base) or fx.get(base + '@last')
        if d is None:
            self.assumed.add(f'no measurement for {key}: 3 us'); return dict(dur=3.0, prep=1.0)
        p = s['fixed_p3'].get(base, {}).get('prep') or 0.0
        if base.split('#')[0] in ('rms_norm', 'out_norm') and plan.kvl_rms and not plan.fuse_norm:
            from . import kvl
            kr = kvl.rel('rmsnorm', plan.kvl_rms, '-', self.KVL_ARCH) or 1.0
        elif base.split('#')[0] == 'swiglu' and plan.kvl_swiglu and not plan.fuse_glu:
            from . import kvl
            kr = kvl.rel('swiglu', plan.kvl_swiglu, '-', self.KVL_ARCH) or 1.0
        else: kr = 1.0
        dur = kr * d['dur'] * (self.ATT4_SCALE if (plan.agentx and s is self.C['sets']['fu3'] and base.split('#')[0] in ('qk_norm', 'rope', 'set_rows')) else 1.0)
        return dict(dur=dur, prep=p)

    def fa(self, kernel, plan, resident):
        F = self.C['fa']
        if kernel == 'base':
            name = {'base': 'base', 'fd': 'base_fd'}.get(plan.ovh, 'base_md')
        elif kernel == 'g2': name = 'g2sh' if resident else 'g2'
        else: name = 'bo'      # 'bo' and 'bo2' (FABOS2: same block-outer loop, GQA pair in one body)
        f = F[name]; grp = f['groups']
        sets = {'base': 'base', 'base_fd': 'fd', 'base_md': 'md', 'g2': 'fu2', 'g2sh': 'fu2', 'bo': 'fu3'}
        kap = self.C['sets'][sets[name]]['kappa']
        singles, pairs = [], []
        for v in grp.values():                           # g2 kernels: a GQA pair costs ~1.5x a single head
            (pairs if name in ('g2', 'g2sh') and v > 2.2 else singles).append(v)
        single = st.median(singles); pair = st.median(pairs) if pairs else 2 * single
        gap = 0.07                                       # QK start of the next group (trace: SFM end -> next QK)
        per_head = min(singles) + gap if name == 'bo' else single + gap
        per_block = (max(singles) - min(singles)) if name == 'bo' else 0.0
        q8 = self.fa_q8 or 1.0
        hd = getattr(self, 'head_dim', 128)
        if hd != 128:      # per-block QK/PV work: the default body is latency bound (long dependency chains), so DK 64 does not cost half of DK 128
            sc = self.HD64_STOCK if hd == 64 else hd / 128      # SCHED-FINAL: DK 64 stock body ~ DK 128 (FITTED, see HD64_X)
            self.assumed.add(f'FA block compute at head_dim {hd}: stock body x{sc:.2f} of head_dim 128')
            single, pair, per_head, per_block = single * sc, pair * sc, per_head * sc, per_block * sc
        out = dict(prep=f['prep_end'] * kap, tail=0.5, single=(single + gap) * q8, pair=(pair + gap) * q8,
                   per_head=per_head * q8, per_block=per_block, order='block' if name == 'bo' else 'head',
                   qprep=0.3, oproc=f['oproc'], src=f['src'])
        if kernel == 'bo2': out['pair_save'] = self.BOS2_PAIR_SAVE * q8
        if getattr(plan, 'fa_x', False) and kernel in ('bo', 'bo2') and hd == 64:
            # exact bodies at DK 64 (md-qkx64): per head-block HD64_X x the DK 128 exact value [FITTED on one device pair: the 1B n_kv 1024 plan lowered
            # without the exact FA bodies measured +1.02 ms (11.79 vs 10.77 ms, 16 layers: 64 us per layer; n_kv 256: no difference, FA hidden behind the stream)]
            out['per_head'], out['per_block'] = self.FAX_PER_HEAD * self.HD64_X * q8, self.FAX_PER_BLOCK * self.HD64_X
            out.pop('pair_save', None)
            if plan.kvl_fa_qk64 or plan.kvl_fa_pv64:
                from . import kvl
                r = kvl.fa_rel(plan.kvl_fa_qk64, plan.kvl_fa_pv64, 4, self.KVL_ARCH, dk=64)
                if r is None: self.assumed.add('kvl DK64 FA variant without table row: ratio 1'); r = 1.0
                else: self.assumed.add('kvl rows from hexagon-sim (L2-hot, single thread), not a device sweep')
                out['per_head'] *= r; out['per_block'] *= r
        if getattr(plan, 'fa_x', False) and kernel in ('bo', 'bo2') and hd == 128:
            # memdec FA (MDF2 0xfe0000): per head and 64-row block / per block of a thread [FITTED: FA/layer of the final kernel set
            # fa/logs f5_P1ZS4 (Qwen3-4B n_kv 1024, KVS, 7 heads per thread) 123.8 us and f5_P106Z (0.6B n_kv 1024, 3 heads) 65.9 us]
            out['per_head'], out['per_block'] = self.FAX_PER_HEAD * q8, self.FAX_PER_BLOCK
            out.pop('pair_save', None)
            if plan.kvl_fa_qk or plan.kvl_fa_pv:     # kernel variant library: QK / PV bodies (pair block ratio of the variant over the default at nh = 2 (bo2) / 1 (bo))
                from . import kvl
                r = kvl.fa_rel(plan.kvl_fa_qk, plan.kvl_fa_pv, 2 if kernel == 'bo2' else 1, self.KVL_ARCH)
                if r is None: self.assumed.add('kvl FA variant without table row: ratio 1'); r = 1.0
                else: self.assumed.add('kvl rows from hexagon-sim (L2-hot, single thread), not a device sweep')
                out['per_head'] *= r; out['per_block'] *= r
        return out

    # memdec FA (fa_x): solved from the two FA/layer values above with the simulator's other FA terms (op prep 2.84, MDKVS 6.3
    # tail 0.5, qprep 0.3 per thread, oproc 0.13 per head): 4B: 2.84 + 6.3 + 0.5 + 0.3 + 7 x 0.13 + 16 (7 h + b) = 123.8;
    # 0.6B: 2.84 + 0.5 + 0.3 + 3 x 0.13 + 16 (3 h + b) = 65.9
    HD64_STOCK = 1.0     # DK 64 stock block-outer body relative to DK 128 (latency bound; ASSUMED equal)
    HD64_X = 0.89        # DK 64 exact body relative to DK 128 exact: fitted below by tools/hd64_fit.py (0.89)
    FAX_PER_HEAD = ((123.8 - 2.84 - 6.3 - 0.5 - 0.3 - 7 * 0.13) / 16 - (65.9 - 2.84 - 0.5 - 0.3 - 3 * 0.13) / 16) / 4
    FAX_PER_BLOCK = (65.9 - 2.84 - 0.5 - 0.3 - 3 * 0.13) / 16 - 3 * FAX_PER_HEAD

    # FABOS2: per 64-position block, a thread's GQA pair costs this much less than two single heads. FITTED as the
    # measured FA/layer difference -> at n_kv 1024 (m6/logs/f_L_M5_p1 86.78 -> f_L_M6_p1 78.06 us, 16 blocks
    # critical thread = 1 pair + 1 single); hold-out n_kv 256: 28.67 -> 26.38 us = 0.57 / block
    BOS2_PAIR_SAVE = (86.78 - 78.06) / 16

    def fa_hmx(self, n_kv):
        if self.fa_hmx_us and n_kv in self.fa_hmx_us: return self.fa_hmx_us[n_kv]
        self.assumed.add('HMX FA scaled linearly from n_kv 1024')
        return 181.8 * n_kv / 1024

    def warmup(self, key, plan):
        """layer-0 (first use in the batch) excess of op occurrence key over layers 2..26 (calib.py l0_excess)"""
        cls = key.split('#')[0]
        if cls in ('qkv', 'wo+add', 'gate_up', 'down+add', 'wo', 'lm_head'): return 0.0   # GEMV: -> DRAM ramp (hw.ramp)
        if cls == 'flash_attn_ext': s = self.C['sets'][plan.ovh if plan.ovh != 'auto' else 'fu3']
        else: s = self._fixed_set(cls, plan)
        return s.get('warmup', {}).get(key, 0.0)

    def batch(self, plan):
        s = self._set(plan, 'fu3' if plan.ovh == 'auto' else None)
        return s['batch_head'], s['batch_tail'], s['op_gap']

    def host(self, plan):
        return host_model(plan.host_reuse, plan.host_poll, plan.host_greedy).total
