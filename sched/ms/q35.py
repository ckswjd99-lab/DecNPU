"""Qwen3.5 (qwen35 arch: gated-delta-net + full-attention hybrid) for memsched: graph of the executed decode op list (memdec
/ Q35IDLE runtime), profile parser + check, calibration, lowering to a simulator program, predictor
knob space and search, lowering to env words / plan file. See sched/."""
import re, os, json, math, statistics as st
from dataclasses import dataclass, replace, asdict
from . import graph as G

KIB, MIB = 1024, 1024 * 1024
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'profile')

# ---------------------------------------------------------------- model config
@dataclass
class Q35Cfg:
    name: str = 'Qwen3.5-0.8B-Q4_0-pure'
    n_layer: int = 24            # decoder layers (GGUF block_count 25 incl. the next-token-prediction layer, not run in decode)
    n_block: int = 25            # GGUF block_count (plan-file fingerprint)
    d_model: int = 1024
    d_ff: int = 3584
    n_head: int = 8              # full-attention layers
    n_head_kv: int = 2
    head_dim: int = 256
    vocab: int = 248320
    fa_interval: int = 4         # every 4th layer (3, 7, ...) is full attention
    ssm_inner: int = 2048        # GDN value dim (16 heads x 128)
    ssm_state: int = 128         # S_v
    ssm_groups: int = 16         # q/k heads (= value heads here)
    ssm_heads: int = 16          # time_step_rank = v heads
    conv_kernel: int = 4
    wtype: str = 'q4_0'
    lm_type: str = 'q4_0'
    tied: bool = True
    q_norm: str = 'row'          # q norm op of the attention layers: 'row' (Qwen3.5 MD_ROWNORM) | 'rms' (Qwen3: per-head RMS_NORM_MUL, class qk_norm)
    arch: str = 'qwen35'         # informational (nothing branches on it); the structure is in the fields below
    qk_norm: bool = True         # q / k row norms in the attention layers (Qwen3.5: q_rownorm, k_norm)
    attn_gate: bool = True       # attn_q also projects the output gate (2 x H x hd rows; gatemul after the FA); Llama 3.x: False

    @property
    def gqa(self): return self.n_head // self.n_head_kv
    def is_fa(self, L): return (L + 1) % self.fa_interval == 0
    @property
    def conv_ch(self): return 2 * self.ssm_groups * self.ssm_state + self.ssm_inner     # q + k + v channels = 6144
    @property
    def state_bytes(self): return self.ssm_heads * self.ssm_state * self.ssm_state * 4   # delta state per layer (F32) = 1 MiB
    @property
    def conv_state_bytes(self): return (self.conv_kernel - 1) * self.conv_ch * 4         # 72 KiB


def cfg_from_gguf(path, name=None):
    import sys
    sys.dont_write_bytecode = True
    sys.path.insert(0, os.path.join(HERE, '..', '..', 'runtime', 'llama.cpp', 'gguf-py'))
    import gguf
    r = gguf.GGUFReader(path)
    arch = bytes(r.fields['general.architecture'].parts[-1]).decode()
    assert arch == 'qwen35', arch
    g = lambda k: int(r.fields[f'{arch}.{k}'].parts[-1][0])
    ts = {t.name: t for t in r.tensors}
    nb = g('block_count'); nn = g('nextn_predict_layers') if f'{arch}.nextn_predict_layers' in r.fields else 0
    return Q35Cfg(name or os.path.basename(path)[:-5], nb - nn, nb, g('embedding_length'), g('feed_forward_length'),
                  g('attention.head_count'), g('attention.head_count_kv'), g('attention.key_length'), int(ts['token_embd.weight'].shape[1]),
                  g('full_attention_interval'), g('ssm.inner_size'), g('ssm.state_size'), g('ssm.group_count'), g('ssm.time_step_rank'),
                  g('ssm.conv_kernel'), ts['blk.0.ffn_down.weight'].tensor_type.name.lower(),
                  ts['token_embd.weight'].tensor_type.name.lower(), 'output.weight' not in ts)


QWEN35_08B = Q35Cfg()


# decode op list
def build_decode_graph(cfg: Q35Cfg = QWEN35_08B, n_kv: int = 256, z_sep: bool = False):
    """one decode token as executed by the memdec runtime on HTP (llama.cpp src/models/qwen35.cpp + ggml-hexagon fusions +
    md-gdn.h rewrites with GGML_HEXAGON_MDGDN=503: conv step + SILU, in-place delta state, row-split GDN, GDN prep, gated
    norm, attention row ops, GEMV gather). Q35BIG z_sep: the gather could not move attn_gate (z) next to attn_qkv (its output buffer
    overlaps the GDN prep's tensors in that allocation: memdec-gdn "blocked by"), so z is its own GEMV after the GDN op. Op extras: meta['state'] = delta-state bytes (read + written once per step),
    meta['op_dma'] = bytes the op moves on its own DMA chains (conv state / x / kernel / output, FA K/V)."""
    ops = []
    def add(name, kind, layer, cls, ws=(), **meta):
        o = G.Op(len(ops), name, kind, layer, cls, weights=list(ws), meta=meta)
        ops.append(o); return o
    D, F, H, Hk, hd = cfg.d_model, cfg.d_ff, cfg.n_head, cfg.n_head_kv, cfg.head_dim
    W = lambda n, K, N: G.Weight(n, K, N, cfg.wtype)
    C = cfg.conv_ch
    for L in range(cfg.n_layer):
        b = f'blk.{L}.'; last = L == cfg.n_layer - 1
        add(b + 'attn_norm', 'rms_norm', L, 'rms_norm')
        if not cfg.is_fa(L):
            add(b + 'gqkv', 'gemv', L, 'gqkv', [W(b + 'attn_qkv', D, C), W(b + 'ssm_alpha', D, cfg.ssm_heads),
                                               W(b + 'ssm_beta', D, cfg.ssm_heads)] + ([] if z_sep else [W(b + 'attn_gate', D, cfg.ssm_inner)]))
            # conv step: reads the conv-state row (3 taps), x and the F32 kernel, writes the new window and the output (DMA)
            add(b + 'conv', 'conv', L, 'conv', op_dma=C * 4 * (3 + 1 + 4 + 3 + 1))
            add(b + 'gdnprep', 'gdnprep', L, 'gdnprep')
            add(b + 'gdn', 'gdn', L, 'gdn', state=cfg.state_bytes, heads=cfg.ssm_heads)
            if z_sep: add(b + 'z', 'gemv', L, 'z', [W(b + 'attn_gate', D, cfg.ssm_inner)])
            add(b + 'gnorm', 'gnorm', L, 'gnorm')
            add(b + 'sout+add', 'gemv', L, 'sout+add', [W(b + 'ssm_out', cfg.ssm_inner, D)])
        else:   # full attention (Llama 3.x: every layer, without the q / k norms and the output gate)
            qn = (2 if cfg.attn_gate else 1) * H * hd
            add(b + 'qkv', 'gemv', L, 'qkv', [W(b + 'attn_q', D, qn), W(b + 'attn_v', D, Hk * hd), W(b + 'attn_k', D, Hk * hd)])
            if cfg.qk_norm and cfg.q_norm == 'rms': add(b + 'q_norm', 'qk_norm', L, 'qk_norm')   # Qwen3: per-head RMS_NORM_MUL on q (same op class as k_norm)
            elif cfg.qk_norm: add(b + 'q_rownorm', 'rownorm', L, 'rownorm')
            add(b + 'rope_q', 'rope', L, 'rope')
            if cfg.qk_norm: add(b + 'k_norm', 'qk_norm', L, 'qk_norm')
            add(b + 'rope_k', 'rope', L, 'rope')
            add(b + 'set_rows_k', 'set_rows', L, 'set_rows')
            add(b + 'set_rows_v', 'set_rows', L, 'set_rows')
            add(b + 'fa', 'fa', L, 'fa', op_dma=2 * n_kv * Hk * hd * 2, n_kv=n_kv)   # HMX FA: K + V views (F16) on thread 0's chain
            if cfg.attn_gate: add(b + 'gatemul', 'gatemul', L, 'gatemul')
            wo = W(b + 'attn_output', H * hd, D)
            if not last:
                add(b + 'wo+add', 'gemv', L, 'wo+add', [wo])
            else:   # last layer: inp_out_ids GET_ROWS between wo and the residual add
                add(b + 'wo', 'gemv', L, 'wo', [wo])
                add(b + 'get_rows_a', 'get_rows', L, 'get_rows'); add(b + 'get_rows_x', 'get_rows', L, 'get_rows')
                add(b + 'add', 'add', L, 'add')
        add(b + 'post_norm', 'rms_norm', L, 'rms_norm')
        add(b + 'gate_up', 'gemv', L, 'gate_up', [W(b + 'ffn_gate', D, F), W(b + 'ffn_up', D, F)])
        add(b + 'swiglu', 'swiglu', L, 'swiglu')
        add(b + 'down+add', 'gemv', L, 'down+add', [W(b + 'ffn_down', F, D)])
    add('output_norm', 'out_norm', cfg.n_layer, 'out_norm')
    add('lm_head', 'gemv', cfg.n_layer, 'lm_head', [G.Weight('token_embd', D, cfg.vocab, cfg.lm_type)])
    return ops


def step_bytes(cfg=QWEN35_08B, n_kv=256):
    """bytes per decode step: weights (+ lm_head), K/V, delta state read, plus the writes the read-only bound does not count"""
    ops = build_decode_graph(cfg, n_kv)
    w = sum(o.wbytes for o in ops if o.cls != 'lm_head'); lm = sum(o.wbytes for o in ops if o.cls == 'lm_head')
    kv = sum(o.meta.get('op_dma', 0) for o in ops if o.kind == 'fa')
    st_ = sum(o.meta.get('state', 0) for o in ops)
    conv = sum(o.meta.get('op_dma', 0) for o in ops if o.kind == 'conv')
    return dict(weights=w, lm_head=lm, kv=kv, state_read=st_, state_write=st_, conv=conv, read_total=w + lm + kv + st_)


# profile parser + check
OPL = re.compile(r'profile-op (.*)\|usec (\d+) cycles (\d+) start (\d+) mhz ([\d.]+)')
TRL = re.compile(r'trace-evt (\S+): thread (\d+) info (\d+) (start|stop) (\d+)')

def classify(name, names):
    s = names
    if name.startswith('MUL_MAT'):
        for k, c in (('attn_qkv.weight', 'gqkv'), ('attn_q.weight', 'qkv'), ('ssm_out.weight', 'sout+add'), ('ffn_gate.weight', 'gate_up'),
                     ('ffn_down.weight', 'down+add'), ('token_embd.weight', 'lm_head')):
            if k in s: return c
        if 'attn_output.weight' in s: return 'wo+add' if '+ADD' in name else 'wo'
        if 'attn_gate.weight' in s: return 'z'   # Q35BIG: z GEMV not gathered
        return 'mm?'
    if name == 'RMS_NORM+MUL': return 'out_norm' if 'output_norm' in s else ('qk_norm' if 'attn_k_norm' in s else 'rms_norm')
    return {'MD_CONVSTEP+SILU': 'conv', 'MD_CONVSTEP': 'conv', 'MD_GDNPREP': 'gdnprep', 'MD_GNORM': 'gnorm', 'MD_ROWNORM': 'rownorm',
            'MD_GATEMUL': 'gatemul', 'FLASH_ATTN_EXT': 'fa', 'ROPE': 'rope', 'SET_ROWS': 'set_rows', 'SWIGLU': 'swiglu',
            'GET_ROWS': 'get_rows', 'ADD': 'add'}.get(name, 'gdn' if name.startswith('GATED_DELTA_NET') else name.lower())


def _wbytes(parts):
    names = parts[1].split(' -> ')[0].split(' x '); dims = parts[2].split(' -> ')[0].split(' x '); types = parts[3].split(' -> ')[0].split(' x ')
    wb = 0
    for n, d, t in zip(names, dims, types):
        if t == 'q4_0' and 'weight' in n:
            k, nn = (int(x) for x in d.split(':')[:2]); wb += (nn + 31) // 32 * (k // 32) * 576   # repacked: whole 32-row tile-rows
    return wb


def parse(path, trace=False, n_ops=None):
    """decode batches of a PROFILE=1/3 log: [dict(n, usec, mhz, start, ops=[dict(cls, layer, wb, us, cyc, start, name)], tr)]"""
    bat = []; cur = None
    for line in open(path, errors='replace'):
        if 'profile-op' in line:
            m = OPL.search(line)
            if not m: continue
            body, us_, cyc, start, mhz = m.groups(); parts = body.split('|')
            if parts[0] == 'OPBATCH':
                cur = dict(n=int(parts[2].split()[1]), usec=int(us_), mhz=float(mhz), start=int(start), ops=[], tr={}); bat.append(cur)
            elif cur is not None:
                mm = re.search(r'blk\.(\d+)\.', parts[1]) or re.search(r'-(\d+)\b', parts[1])
                c = classify(parts[0], parts[1])
                cur['ops'].append(dict(cls=c, layer=(1000 if c in ('lm_head', 'out_norm') else (int(mm.group(1)) if mm else -1)),
                                       wb=_wbytes(parts) if parts[0].startswith('MUL_MAT') else 0, us=int(us_), cyc=int(cyc), start=int(start),
                                       name=parts[0]))
        elif trace and 'trace-evt' in line and cur is not None:
            m = TRL.search(line)
            if m:
                ev, th, info, ss, c = m.groups(); cur['tr'].setdefault(int(th), []).append((ev, int(info), ss == 'stop', int(c)))
    dec = [b for b in bat if b['n'] == len(b['ops']) and any(o['cls'] == 'lm_head' for o in b['ops']) and b['n'] < 600]
    if not dec: return []
    mode = n_ops or st.mode([b['n'] for b in dec])
    return [b for b in dec if b['n'] == mode][1:]      # first decode batch: cold


def check_against_profile(ops, prof_ops):
    a = [(o.cls, o.wbytes) for o in ops]
    b = [(p['cls'], p['wb']) for p in prof_ops]
    mism = [(i, x, y) for i, (x, y) in enumerate(zip(a, b)) if x != y]
    return dict(n_graph=len(a), n_prof=len(b), mismatches=mism[:10], n_mismatch=len(mism) + abs(len(a) - len(b)))


# cost + lowering to a simulator program
_CAL = None
_CALM = {}
_MODEL = None     # Q35BIG: model whose calibration lower() / predict() use (cfg.name; None = Qwen3.5-0.8B)
_NKV = 256
def calib():
    """0.8B calibration (out/q35_calib.json); Q35BIG: for another model the keys of out/q35big_calib_<model>.json (its own anatomy
    stream rates, feasibility) replace the 0.8B ones, the rest (host / tail / first-step constants) is the 0.8B calibration"""
    global _CAL
    if _CAL is None: _CAL = json.load(open(os.path.join(OUT, 'q35_calib.json')))
    if _MODEL is None or _MODEL == QWEN35_08B.name: return _CAL
    if _MODEL not in _CALM:
        f = os.path.join(OUT, f'q35big_calib_{_MODEL}.json')
        C = dict(_CAL)
        if os.path.exists(f): C.update(json.load(open(f)))
        _CALM[_MODEL] = C
    return _CALM[_MODEL]

ROW_OPS = ('gdnprep', 'gnorm', 'rownorm', 'gatemul')     # HVX row ops that L2PF prefetches for
GEMV_CLS = ('gqkv', 'sout+add', 'gate_up', 'down+add', 'qkv', 'wo+add', 'wo', 'lm_head', 'z')
RING_SCRATCH = 2048 + 192 * KIB + 32 * KIB              # memdec.c: per-thread scratch + md4 act area (ACTBIG) + fuse area
ACT_BIG, ACT_HUGE, FUSE_HUGE = 192 * KIB, 384 * KIB, 80 * KIB   # memdec.h MD_PF_ACT_BIG / MD_PF_ACT_HUGE / MD_PF_FUSE_HUGE (Q35BIG)


def alloc_tensors(cfg):
    """the HTP weight tensors in llama.cpp creation order (src/models/qwen35.cpp load_tensors: output_norm, output (= the tied
    token_embd), then per layer attn_norm, post_attention_norm, the attention or GDN tensors, ffn_gate, ffn_down, ffn_up; the MTP block
    is not in the HTP buffers) with their allocation size (ggml-hexagon get_alloc_size: Q4_0 repacked with ne0 / ne1 rounded up to
    32; F32 as stored): [(name, bytes, is_q4_weight)]; names as in build_decode_graph ('token_embd' = lm_head)"""
    D, F, H, Hk, hd, S = cfg.d_model, cfg.d_ff, cfg.n_head, cfg.n_head_kv, cfg.head_dim, cfg.ssm_state
    q4 = lambda n, K, N: (n, (K + 31) // 32 * 18 * ((N + 31) // 32 * 32), True)
    f32 = lambda n, k: (n, 4 * k, False)
    out = [f32('output_norm', D), q4('token_embd', D, cfg.vocab)]
    for L in range(cfg.n_layer):
        b = f'blk.{L}.'
        out += [f32(b + 'attn_norm', D), f32(b + 'post_attention_norm', D)]
        if cfg.is_fa(L):
            out += [q4(b + 'attn_q', D, 2 * H * hd), q4(b + 'attn_k', D, Hk * hd), q4(b + 'attn_v', D, Hk * hd), q4(b + 'attn_output', H * hd, D),
                    f32(b + 'attn_q_norm', hd), f32(b + 'attn_k_norm', hd)]
        else:
            out += [q4(b + 'attn_qkv', D, cfg.conv_ch), q4(b + 'attn_gate', D, cfg.ssm_inner), f32(b + 'ssm_conv1d', cfg.conv_kernel * cfg.conv_ch),
                    f32(b + 'ssm_dt', cfg.ssm_heads), f32(b + 'ssm_a', cfg.ssm_heads), q4(b + 'ssm_beta', D, cfg.ssm_heads),
                    q4(b + 'ssm_alpha', D, cfg.ssm_heads), f32(b + 'ssm_norm', S), q4(b + 'ssm_out', cfg.ssm_inner, D)]
        out += [q4(b + 'ffn_gate', D, F), q4(b + 'ffn_down', F, D), q4(b + 'ffn_up', D, F)]
    return out


def weight_buffers(cfg, max_buf=G.MAX_STATIC_BUF):
    """static weight-buffer split (ggml_backend_hexagon_alloc_buffer_n_plan: a new <= 1 GiB buffer when the next tensor does not
    fit) -> (offset of every Q4_0 weight in the concatenated buffers, [(start, size, first, last)]); checked against memdec-bufplan"""
    off = {}; bufs = []; cur = 0; start = 0; first = None; last = None
    for n, sz, is_w in alloc_tensors(cfg):
        sz = (sz + G.BUF_ALIGN - 1) // G.BUF_ALIGN * G.BUF_ALIGN
        if cur > 0 and cur + sz > max_buf:
            bufs.append((start, cur, first, last)); start += cur; cur = 0; first = None
        if first is None: first = n
        if is_w: off[n] = start + cur
        cur += sz; last = n
    if cur: bufs.append((start, cur, first, last))
    return off, bufs

# step constants per tail mode: DSP pre / post windows (MDDECT, measured) and the rest of TPOT outside the DSP batch (FITTED as
# TPOT - (pre + dec + head + post) of the matching timing-session median), plus measured TPOT deltas of the tail options
def step_consts(plan):
    C = calib(); M = C['mddect']; T = C['tpot']
    spec = plan.spec and plan.rspp
    if not spec:
        m = M['hpd']; d = T['hpd'][0] * 1e3 - (m['pre'] + m['dec'] + m['head'] + m['post'])
        if not plan.host_poll: d += (T['nospec_po'][0] - T['nospec_po_ref'][0]) * 1e3          # t2_F vs t2_E (FITTED)
        return dict(pre=m['pre'], post=m['post'], D=d, mode='host')
    m = M['spec_dd'] if plan.dma_dirty else M['spec_nodd']
    ref = T['spec_dd'][0] if plan.dma_dirty else T['spec_nodd'][0]
    d = ref * 1e3 - (m['pre'] + m['dec'] + m['head'] + m['post'])
    if not (plan.tail_defer and plan.keepl2): d += (T['spec_nodefer'][0] - T['spec_defer_notail'][0]) * 1e3   # t5_C vs t5_D (FITTED)
    if not plan.tail_fast: d += (T['spec_defer_notail'][0] - T['spec_nodd'][0]) * 1e3 if not plan.dma_dirty else 100.0   # t5_D vs t5_E; t6_C vs t6_B
    if not plan.host_poll: d += (T['spec_dd_po'][0] - T['spec_dd_t7'][0]) * 1e3          # t7_B vs t7_A (FITTED)
    return dict(pre=m['pre'], post=m['post'], D=d, mode='spec')


FA_GEOM = {'Qwen3.5-0.8B-Q4_0-pure': (8, 2, 256), 'Qwen3.5-2B-Q4_0-pure': (8, 2, 256), 'Qwen3.5-4B-Q4_0-pure': (16, 4, 256)}   # (n_head, n_head_kv, head_dim) from the GGUFs


def fa_nkv_delta(n_kv):
    """measured FA growth T(n_kv) - T(256) (HMXPOLL anatomy) of a calibrated model with the attention geometry of the current model; None if none exists"""
    me = FA_GEOM.get(_MODEL or QWEN35_08B.name)
    for m, g in FA_GEOM.items():
        if g != me or m == (_MODEL or QWEN35_08B.name): continue
        f = os.path.join(OUT, f'q35big_calib_{m}.json')
        if not os.path.exists(f): continue
        c = json.load(open(f))
        if str(n_kv) in c.get('fa_nkv', {}) and 'hmxpoll' in c: return c['fa_nkv'][str(n_kv)]['T'] - c['hmxpoll']['fa']['T']
    return None


def op_cost(cls, plan):
    """fixed op: (prep, body, tail) us from the anatomy of the calibration configs, composed per knob"""
    C = calib()
    b = C['base'][cls]
    T, pro, tail = b['T'], b['pro'], b['tail']
    if cls == 'swiglu' and getattr(plan, 'act_huge', False) and 'acthuge' in C:   # Q35BIG: SWIGLU folded into ffn_down
        a = C['acthuge']['swiglu']; T, pro, tail = a['T'], a['pro'], a['tail']
    if cls == 'fa' and plan.hmx_poll: T = C['hmxpoll']['fa']['T']; pro = C['hmxpoll']['fa']['pro']
    if cls == 'fa' and _NKV != 256 and str(_NKV) in C.get('fa_nkv', {}):   # Q35BIG: decode FA anatomy at this n_kv (with HMXPOLL; MEASURED)
        T, pro = C['fa_nkv'][str(_NKV)]['T'], C['fa_nkv'][str(_NKV)]['pro']
        if not plan.hmx_poll: T += C['base']['fa']['T'] - C['hmxpoll']['fa']['T']   # HMXPOLL saving of n_kv 256 (ASSUMED n_kv independent)
    elif cls == 'fa' and _NKV != 256:
        # no FA anatomy of this model at this n_kv: the FA op is a function of its shape (n_head, n_head_kv, head_dim, n_kv) only, so the n_kv growth
        # measured on a model with the same attention geometry is used (0.8B = 2B: 8 / 2 / 256). Before this the 0.8B FA cost did not grow with n_kv at all.
        d = fa_nkv_delta(_NKV)
        if d is not None: T += d
    if cls == 'fa' and plan.fa_threads == 5: T = pro + (T - pro) * C.get('fa5_factor', 1.0)   # FITTED (tools/q35_calib.py --fit-fa5)
    if cls in ROW_OPS and plan.l2pf: T = C['hpd'][cls]['T'] - C['hpd'][cls]['pro'] + pro     # body from the L2PF run
    if cls == 'gdn' and plan.gdn_rec and plan.agwb and 'agwb' in C:   # Q35WB: no write-back waits in the op
        T = pro + (C['agwb']['gdn']['T'] - C['agwb']['gdn']['pro'])
    if cls == 'gdn' and not plan.gdn_rec:   # own-DMA GDN: body of the older build's trace x a factor FITTED on the GDNREC ablation
        g = C['gdn_norec']; T = pro + (g['T'] - g['pro']) * C.get('gdn_norec_factor', 1.0)
    if plan.dr_compact and cls in C['hpd']:
        np_ = C['hpd'][cls]['pro']; T += np_ - pro; pro = np_                                    # prologue of the DRCOMPACT run
    tail = min(tail, max(0.0, T - pro))
    return max(0.0, pro), max(0.0, T - pro - tail), tail


def gemv_cost(cls, plan):
    C = calib()
    if cls not in C['base']: cls = 'sout+add'   # Q35BIG: z GEMV not traced on this model -> the anatomy of the other K = d_inner GEMV (ASSUMED)
    b = C['base'][cls]
    if cls == 'down+add' and getattr(plan, 'act_huge', False) and 'acthuge' in C:   # Q35BIG: ACTHUGE ffn_down from c2 (with DRCOMPACT, MEASURED)
        b = C['acthuge']['down+add']; return b['pro'], max(0.0, b['first'] - b['pro']), b['tail']
    pro = C['hpd'][cls]['pro'] if plan.dr_compact else b['pro']
    return pro, max(0.0, b['first'] - b['pro']), b['tail']


def lower(cfg, n_kv, plan, hw, cost=None, amap=None):
    """plan -> sim.Program (the memdec agent runtime only: XPREFETCH=2, md4 GEMVs, split layout + 576-B rows, lm_head 1-D).
    Q35BIG: amap = the weight address map of a run (hw.AddrMap.multi from its memdec-map / mapx lines): tile-rows in slow (4 KiB-leaf)
    chunks the runtime's SR1D decision sees go as 1-D descriptors (else 576-B rows), with the measured page costs and the pre-walk;
    without amap every chunk is 2 MiB-backed (Qwen3.5-0.8B: memdec-map slow 0)"""
    from . import plan as P, hw as H
    from .cost import Cost
    cost = cost or Cost()
    zs = calib().get('z_sep', {}).get('spec' if (plan.spec and plan.rspp) else 'nospec', False)   # Q35BIG: measured per model
    ops = build_decode_graph(cfg, n_kv, z_sep=zs)
    T = hw.n_threads; ag = T - 1
    act_b = ACT_HUGE if plan.act_huge else ACT_BIG
    scr = RING_SCRATCH if not (plan.act_huge or plan.prewalk) else 2048 + act_b + (FUSE_HUGE if plan.act_huge else 32 * KIB) + (4096 if plan.prewalk else 0)
    ring = (plan.dec_reserve if plan.dec_reserve > plan.ring else plan.ring) - scr
    woff = None
    if amap is not None:
        offs, bufs = weight_buffers(cfg)
        amap = amap.bind(bufs, sr_all=plan.sr_all)
    op_thr = list(range(T - 1)); fa_thr = list(range(T)) if plan.fa_threads == T else list(range(T - 1))
    tiles = []; prog = []; notes = []
    q576, r576 = H.shape_qr(576); q1, r1 = H.shape_qr('1d')
    # op-chain DMAs of the GDN / conv step as one bulk stream whose round-robin weight gives the measured DRAM share of the op traffic
    # in those windows (q35tl.py f2_P3b: GDN windows agent 44.8 / write-back 24.6 GB/s, conv windows agent 53.0 / op 22.1 GB/s; MEASURED)
    SH = calib().get('op_share', {'gdn': 24.6 / (24.6 + 44.8), 'conv': 22.1 / (22.1 + 53.0)})
    qw = lambda k, qa: qa * SH[k] / (1.0 - SH[k])
    le = calib().get('layer_rate', 73.5) / (hw.b_agg[0] * hw.proto_bw) / hw.desc_eff(576, 0.0)   # MEASURED Qwen3.5 layer window rate
    for o in ops:
        e = P.ExecOp(o.idx, o.name, o.cls, o.layer, 'fixed', op_thr, wbytes=o.wbytes)
        if o.kind == 'gemv':
            e.prep, e.head, e.tail = gemv_cost(o.cls, plan)
            e.mode = 'gemv_agent'; e.threads = op_thr; e.tile_base = len(tiles)
            for w in o.weights:
                # md4 consumer (FASTK) only when the md4 activation of K fits the activation area (1280 B per 32 inputs; ACTBIG 192 KiB:
                # K <= 4896, ACTHUGE 384 KiB: K <= 9824), else the stock tile kernel (memdec matmul-ops.c md_fastk); Q35BIG
                ct = cost.tile('md4' if w.K // 32 * 1280 <= act_b else 'base', 'fu3', w.K, w.qtype)
                lm = o.cls == 'lm_head'
                for c in range(w.n_ct):
                    if amap is not None:   # Q35BIG: per tile-row offset in the concatenated weight buffers -> slow share and descriptor shape
                        off = offs[w.name] + c * w.trow_ddr; sf = amap.slow_frac(off, w.trow_ddr)
                        if lm: de = hw.desc_eff('1d', sf)
                        elif amap.touches_slow(off, w.trow_ddr):   # MDSR1D: 1-D in the map's slow chunks (+ pre-walk probes)
                            de = hw.desc_eff('1d', sf, prewalk=plan.prewalk) * (sf + (1.0 - sf) * hw.s1d_fast()) * le
                        else: de = hw.desc_eff(576, sf) * le
                    else: de = hw.desc_eff('1d', 0.0) if lm else hw.desc_eff(576, 0.0) * le
                    if lm:   # MDT1D=1: lm_head tiles packed (576 B), one 1-D descriptor per tile-row (strided-tile reads, ASSUMED x1.10)
                        tiles.append((o.idx, w.trow_ddr, math.ceil(w.trow_ddr / hw.ring_unit), ct * cost.STRIDED_TILE, de, 'w', q1, r1))
                    else:    # MDSPLIT + MDD2R: split tile-rows as 576-B-row 2-D descriptors (all chunks 2 MiB-backed on Qwen3.5: memdec-map slow 0)
                        tiles.append((o.idx, w.trow_ddr, math.ceil(w.trow_ddr / hw.ring_unit), ct * cost.SPLIT_TILE, de, 'w', q576, r576))
            e.n_tiles = len(tiles) - e.tile_base
        else:
            e.prep, e.body, e.tail = op_cost(o.cls, plan)
            bg = []
            if o.kind == 'gdn':
                st_ = o.meta['state']
                if plan.gdn_rec:   # MDQ35 GDNREC: one record per head of the source state row, after the layer's input GEMVs
                    e.rec = (len(tiles), o.meta['heads'])
                    for h in range(o.meta['heads']):
                        nb = st_ // o.meta['heads']
                        tiles.append((o.idx, nb, math.ceil(nb / hw.ring_unit), 0.0, hw.desc_eff('1d', 0.0) * le, 'gdnr', q1, r1))
                    if plan.agwb:   # Q35WB: the new state goes out on the agent's chain after the op (records released when written)
                        e.wb_agent = (len(tiles) - o.meta['heads'], o.meta['heads'], st_, calib().get('write_eff', 1.0) * le, plan.wb_group)
                    else:
                        bg = [(0, st_, qw('gdn', q576), True)]                            # write-back of the new state (a write chain)
                else:
                    bg = [(0, 2 * st_, qw('gdn', q576))]                                  # own read + write-back
            elif o.kind == 'conv':
                bg = [(0, o.meta['op_dma'], qw('conv', q576))]
            elif o.kind == 'fa':
                e.threads = fa_thr
                if plan.kv_rec:   # Q35KV HKVS: K / V blocks of 64 positions as records of the agent stream (after the QKV tiles), the
                    nb = 64 * cfg.n_head_kv * cfg.head_dim * 2   # FA waits for them before its body and releases them at its end
                    nrec = 2 * math.ceil(n_kv / 64)
                    e.rec = (len(tiles), nrec)
                    for _ in range(nrec): tiles.append((o.idx, nb, math.ceil(nb / hw.ring_unit), 0.0, hw.desc_eff('1d', 0.0) * le, 'kvr', q1, r1))
                else:
                    bg = [(0, o.meta['op_dma'])]                                          # K/V views on thread 0's chain
            e.dma_bg = bg
            e.dma_bg_wait = False   # the measured op time already contains its own DMA waits: the bytes only compete for DRAM
        e.shared_with_agent = ag in e.threads and e.mode != 'gemv_agent'
        prog.append(e)
    sc = step_consts(plan)
    A = dict(thread=ag, ring=ring, qcap=plan.qcap, shared_cap=plan.shared_cap, tmax=512, agent_tiles=True)
    gap = calib()['base'].get('gap', {}).get('T', 0.05) if False else 0.05
    pr = P.Program(prog, tiles, A, sc['pre'], sc['post'], gap, dict(ring=ring), 0.0, notes)
    pr.flush_all = False
    pr.prefill = 0
    if plan.spec and plan.rspp and plan.xcont:   # XCONT handover: the ring holds the step's first tiles at batch start
        acc = 0
        for t in tiles:
            if acc + t[1] > ring * 0.97: break
            acc += t[1]; pr.prefill += 1
    pr.no_ramp = True      # ASSUMED: no DRAM warm-up ramp under MDPWR=1 (DDR perf mode) (not measured on Qwen3.5)
    return pr, sc


def q35_hw(**kw):
    """machine model for Qwen3.5 under the current measurement standard (proto_bw 74.95 / 72.15). Two concurrent bulk chains (agent +
    the GDN write-back / conv-state op chain) keep the single-chain aggregate: the GDN / conv windows of f2_P3b move 69.4 / 75.1 GB/s
    in total (q35tl.py; MEASURED) where the px2 2-chain value (66.0 at the old protocol) would give 68.6."""
    from . import hw as H
    # Q35WB: read + write on two chains move 70.22 GB/s in total vs 74.76 for the read stream alone (px2 bench group 9, session t1,
    # median of 4 records; MEASURED) -> rw_mix; a write on the agent's own chain (AGWB) has no partner chain
    a = dict(proto_bw=74.95 / 72.15, b_agg=(72.15, 72.15, 63.6), rw_mix=round(70.22 / 74.76, 4), layer_small_cur=(72.15 - 69.8) / 2.0); a.update(kw)   # layer_small_cur: Q35 calibrations predate the dense calibration of SCHED_EVAL 1.4
    return H.HW(**a)


_AMAP = {}   # Q35BIG: model name -> hw.AddrMap of the run whose memory map the predictions use (set by tools/q35big_sched.py)


def simulate(cfg, n_kv, plan, hw=None, amap=None):
    from . import sim as S, hw as H
    global _MODEL, _NKV
    _MODEL, _NKV = cfg.name, n_kv
    hw = hw or q35_hw()
    pr, sc = lower(cfg, n_kv, plan, hw, amap=amap if amap is not None else _AMAP.get(cfg.name))
    rt = S.Runtime(hw, pr); rt.run()
    d0 = min(a for op, a, z in rt.opspan); d1 = max(z for op, a, z in rt.opspan if op.layer < cfg.n_layer)
    head = max(z for op, a, z in rt.opspan if op.layer >= cfg.n_layer) - d1
    w = dict(dsp=rt.t_end, dec=d1 - d0, head=head, pre=sc['pre'], post=sc['post'], D=sc['D'], mode=sc['mode'])
    w['tpot'] = rt.t_end + sc['D']
    return w, rt


# ---------------------------------------------------------------- plans, knob space, search
from dataclasses import fields as _fields
from . import plan as _P

# memdec core used for every Qwen3.5 plan (the agent runtime of B2N: XPREFETCH=2, md4 GEMVs, fusions NORM/SR/GLU/ROPE
# split layout + 576-B rows + 1-D in slow chunks of the startup map, lm_head 1-D, weights-first, DSP greedy, REUSE/POLL; MDGDN=503,
# MDQ35 ACTBIG | DIRTYHI | QFUSE, 512 records)
CORE = _P.Plan(name='q35-core', agent=True, dedicated=True, ring=5 * MIB, qcap=256 * KIB, gemv_kernel='md4', fa_kernel='hmx',
               fa_resident=False, layout='split', wdesc='1d-late', lm_desc='1d', placement='weights-first', host_reuse=True, host_poll=True,
               host_greedy=True, dirty_hi=True, ovh='fu3')
# knobs: name -> domain (first = 'off' value of the search start)
KNOBS = [('ring', [5 * MIB, 6 * MIB]), ('dec_reserve', [0, 6815744]), ('qcap', [256 * KIB, 512 * KIB]), ('gdn_rec', [False, True]),
         ('fa_threads', [6, 5]), ('hmx_poll', [False, True]), ('l2pf', [False, True]), ('dr_compact', [False, True]),
         ('dma_dirty', [False, True]), ('spec', [False, True]), ('tail_defer', [False, True]), ('tail_fast', [False, True]),
         ('host_poll', [True, False]), ('agwb', [False, True]),
         ('kv_rec', [False, True]), ('rs_prealloc', [False, True]), ('save_first', [False, True]), ('poll_unarmed', [False, True])]   # Q35KV


# compound moves: speculation is only worth it with the step-tail handover and the DMA-only state outputs (the deferred tail is what
# removes the host round trip; without DMADIRTY the tail flush walks ~20 MB of state lines)
BUNDLES = [('spec+tail', dict(spec=True, tail_defer=True, tail_fast=True, dma_dirty=True)),
           ('spec+tail-off', dict(spec=False, tail_defer=False, tail_fast=False)),
           ('records+agent-wb', dict(gdn_rec=True, agwb=True))]   # Q35WB: the agent write-back exists only on the record path
# Q35BIG: on the larger models the record path pays only with write groups (a whole-op write-back keeps all records until the op ends)
BUNDLES_BIG = BUNDLES + [('records+agent-wb4', dict(gdn_rec=True, agwb=True, wb_group=4))]


def canon(p):
    """the runtime's own implications: MDSPEC on Qwen3.5 needs RSPP (else the classifier refuses: host path), XCONT rides on spec,
    DEFERPW|HMXKEEP needs spec + XCONT + KEEPL2 (both set together: MDF2 0x1c), FASTACK|FILL0 needs the deferred tail"""
    q = replace(p, rspp=p.spec, xcont=p.spec, keepl2=p.spec and p.tail_defer)
    # Q35KV host options act only where their target exists: the RSPP mirror, an armable first step, a blocking host read
    q = replace(q, rs_prealloc=p.rs_prealloc and q.rspp, save_first=p.save_first and q.spec, poll_unarmed=p.poll_unarmed and q.spec and not p.host_poll)
    if not q.agwb: q = replace(q, wb_group=0)   # Q35BIG: write groups only exist on the agent write-back
    if not q.spec: q = replace(q, tail_defer=False, tail_fast=False)
    if not q.tail_defer: q = replace(q, tail_fast=False)
    return q


def feasible(p):
    """(ok, reason): constraints of the runtime (bit identity included)"""
    if p.dec_reserve and p.dec_reserve <= p.ring: return False, 'decode reserve must exceed the ring'
    if p.dec_reserve > 6815744 and 'feas' not in calib(): return False, '7 MiB decode reserve: hangs without DECKP (lm_head layout), with DECKP the warm-up hash differs'
    if p.ring + 2 * MIB > 8 * MIB: return False, 'ring + 2 MiB op area > VTCM'
    if p.fa_threads not in (5, 6): return False, 'fa threads'
    if p.agwb and not p.gdn_rec: return False, 'agent write-back needs the GDN state records'
    F = calib().get('feas')
    if F:   # Q35BIG: measured per-model limits (out/q35big_calib_<model>.json "feas"; MEASURED on the device, see the source notes)
        k = str(_NKV) if str(_NKV) in F['ring_max'] else '256'
        if p.ring > F['ring_max'][k]: return False, f'ring above {F["ring_max"][k]} B: prefill / warm-up kernels do not fit the op area'
        if p.dec_reserve > F['dec_max'][k]: return False, f'decode reserve above {F["dec_max"][k]} B (op area / bit identity at this n_kv)'
    elif p.act_huge or p.wb_group or p.dec_kp: return False, 'Q35BIG options without a model calibration'
    return True, ''


N_GEN = 127   # decode steps of a run (llama_perf "eval time / runs"; the median TPOT uses steps 33..127)


def first_steps(p):
    """one-time cost (us per run) of the first decode steps on top of the steady TPOT, from the measured mean deltas of the
    host options (calib 'first': us per run = (mean without - mean with) x 127, timing sessions , MEASURED)"""
    F = calib().get('first', {}); p = canon(p); e = 0.0
    if p.rspp and not p.rs_prealloc: e += F.get('rs_alloc', 0.0)      # the 20 MB mirror allocated + mapped inside step 0
    if p.spec and not p.save_first: e += F.get('unarmed1', 0.0)      # step 1 not speculated (no plan id at step 0)
    if p.spec and not p.host_poll and not p.poll_unarmed: e += F.get('wake', 0.0)   # blocking-read wake-up on the unarmed step(s)
    if p.rspp and p.spec and not (p.rs_prealloc or p.save_first or p.poll_unarmed): e += F.get('rest', 0.0)   # all off vs single removals
    return e


def predict(p, cfg=QWEN35_08B, n_kv=256, amap=None):
    w, _ = simulate(cfg, n_kv, canon(p), amap=amap)
    w['first'] = first_steps(p); w['mean'] = w['tpot'] + w['first'] / N_GEN   # Q35KV: predicted mean step (the search objective)
    return w


def _eval(args):
    p, cfg, n_kv = args
    return predict(p, cfg, n_kv)['mean']


def eval_many(plans, cfg=QWEN35_08B, n_kv=256, procs=48):
    from multiprocessing import Pool
    with Pool(procs) as pool: return pool.map(_eval, [(p, cfg, n_kv) for p in plans])


# Q35BIG: knob space of the larger models (the 0.8B space + the 7 MiB DECKP decode reserve, ACTHUGE, AGWB write groups, per-chunk maps of
# every weight buffer (sr_all = MDF2 MAPALL | SRALL) and the translation pre-walk); the decode reserve is lowered through DECKP | BIG2
KNOBS_BIG = [(k, [0, 6815744, 7340032] if k == 'dec_reserve' else d) for k, d in KNOBS] + \
            [('act_huge', [False, True]), ('wb_group', [0, 4]), ('sr_all', [False, True]), ('prewalk', [False, True])]


def knobs():
    return KNOBS if 'feas' not in calib() else KNOBS_BIG


def start_plan():
    p = replace(CORE, name='q35-start', **{k: d[0] for k, d in knobs()})
    return replace(p, dec_kp=True) if 'feas' in calib() else p


def greedy(cfg=QWEN35_08B, n_kv=256, start=None, log=print, procs=48):
    """S2-style search: from the start plan, evaluate every single-knob change, keep the best improving one, repeat"""
    global _MODEL, _NKV
    _MODEL, _NKV = cfg.name, n_kv
    p = canon(start or start_plan()); t = _eval((p, cfg, n_kv)); traj = [dict(it=0, move='start', tpot=t)]; n = 1; it = 0
    while True:
        it += 1; cands = []
        for k, dom in knobs():
            for v in dom:
                if getattr(p, k) == v: continue
                q = canon(replace(p, **{k: v}))
                if q.key() == p.key() or not feasible(q)[0]: continue
                cands.append((f'{k}={v}', q))
        for name, kv in (BUNDLES_BIG if 'feas' in calib() else BUNDLES):   # moves of options that only pay together (runtime knowledge)
            q = canon(replace(p, **kv))
            if q.key() == p.key() or not feasible(q)[0]: continue
            cands.append((name, q))
        res = eval_many([q for _, q in cands], cfg, n_kv, procs); n += len(cands)
        best = min(range(len(cands)), key=lambda i: res[i]) if cands else None
        if best is None or res[best] >= t - 1.0: break
        p, t = cands[best][1], res[best]; traj.append(dict(it=it, move=cands[best][0], tpot=t)); log(f'  it {it}: {cands[best][0]} -> {t:.0f} us')
    return replace(p, name='q35-sched'), t, traj, n


def exhaustive(cfg=QWEN35_08B, n_kv=256, procs=48, fixed=None):
    """every canonical plan of the knob space (Q35BIG: fixed = {knob: value} pins knobs to cut the space)"""
    import itertools
    global _MODEL, _NKV
    _MODEL, _NKV = cfg.name, n_kv
    seen = {}; plans = []
    K = [(k, [fixed[k]] if fixed and k in fixed else d) for k, d in knobs()]
    base = start_plan()
    for vals in itertools.product(*[d for _, d in K]):
        q = canon(replace(base, **dict(zip([k for k, _ in K], vals))))
        if q.key() in seen or not feasible(q)[0]: continue
        seen[q.key()] = 1; plans.append(q)
    res = eval_many(plans, cfg, n_kv, procs)
    i = min(range(len(plans)), key=lambda i: res[i])
    return plans[i], res[i], len(plans), sorted(res)


# ---------------------------------------------------------------- lowering: env words and plan file
X = 'GGML_HEXAGON_'
def mdidle(p):
    return (0x80 if p.hmx_poll else 0) | (0x1000 if p.l2pf else 0) | (0x2000 if p.dr_compact else 0) | (0x10000 if p.rspp else 0) | \
           (0x40000 if p.dma_dirty else 0) | (0x100000 if p.agwb else 0) | (0x800000 if p.kv_rec else 0) | \
           (0x20000000 if p.rs_prealloc else 0) | (0x40000000 if p.save_first else 0) | (0x80000000 if p.poll_unarmed else 0) | \
           ((p.wb_group & 31) << 24 if p.agwb else 0)   # Q35KV; Q35BIG write group


def mdq35(p):
    return 1 | 4 | 8 | (2 if p.gdn_rec else 0) | (16 if p.dec_reserve > 6 * MIB and not p.dec_kp else 0) | (32 if p.act_huge else 0)


def env_words(p):
    """runtime env of a canonical Qwen3.5 plan (same words as the md-plan.cpp loader emits for the plan file, plus MDPWR=1)"""
    p = canon(p)
    w = [f'{X}XPREFETCH=2', f'{X}PF_VTCM={p.ring}', f'{X}MDQCAP={p.qcap // KIB}', f'{X}MDTMAX=1', f'{X}FASTDIRTY=1', f'{X}MDROWDIRTY=1',
         f'{X}MDREUSE=1', f'{X}MDKERN=1', f'{X}MDF_NORM=1', f'{X}MDF_GLU=1', f'{X}MDF_ROPE=1', f'{X}MDF_SR=1', f'{X}MDOPPF=1',
         'LLAMA_MDGREEDY=1', f'{X}MDT1D=1', f'{X}MDSPLIT=1', f'{X}MDD2R=1', f'{X}MDSR1D=1', f'{X}MDMAP=1', f'{X}MDALATE=1',
         f'{X}MDGDN=503', f'{X}MDQ35={mdq35(p)}', f'{X}MDPWR=1']
    w += [f'{X}MDPOLL=1', f'{X}OPPOLL=1'] if p.host_poll else [f'{X}MDPOLL=0', f'{X}OPPOLL=0']
    if p.dec_reserve: w.append(f'{X}MDPFDEC={p.dec_reserve}')
    if p.dec_reserve and p.dec_kp: w.append(f'{X}MDRING={"0xc00" if p.dec_reserve > 6 * MIB else "0x400"}')   # Q35BIG: DECKP | BIG2
    if p.prewalk: w.append(f'{X}MDLEAF=0x160441')                                                          # Q35BIG: pre-walk
    if p.fa_threads == 5: w.append(f'{X}MDFA5=1')
    if mdidle(p): w.append(f'{X}MDIDLE={hex(mdidle(p))}')
    if p.spec: w += [f'{X}MDSPEC=1', f'{X}MDXCONT=1']
    f2 = (0x4 if p.keepl2 else 0) | (0x18 if p.tail_defer else 0) | (0xc0 if p.sr_all else 0)   # Q35BIG: MAPALL | SRALL
    if f2: w.append(f'{X}MDF2={hex(f2)}')
    if p.tail_fast: w.append(f'{X}MDTAIL=0xa')
    return w


def env_to_plan(words):
    """hand env -> canonical plan (the knobs of KNOBS; other words must be the core)"""
    e = {}
    for x in words:
        if '=' in x: k, v = x.split('=', 1); e[k] = v
    g = lambda k, d=None: e.get(X + k, d)
    iv = lambda s: int(s, 0)
    q35b = iv(g('MDQ35', '0')); idle = iv(g('MDIDLE', '0')); f2 = iv(g('MDF2', '0')) | ((q35b & 0x1f) << 24)
    p = replace(CORE, ring=iv(g('PF_VTCM', '0')), qcap=iv(g('MDQCAP', '0')) * KIB, dec_reserve=iv(g('MDPFDEC', '0')),
                gdn_rec=bool(q35b & 2), fa_threads=5 if g('MDFA5') == '1' else 6, hmx_poll=bool(idle & 0x80), l2pf=bool(idle & 0x1000),
                dr_compact=bool(idle & 0x2000), dma_dirty=bool(idle & 0x40000), spec=g('MDSPEC') == '1' and bool(idle & 0x10000),
                tail_defer=bool(f2 & 0x18) and bool(f2 & 0x4), tail_fast=iv(g('MDTAIL', '0')) & 0xa == 0xa,
                host_poll=g('MDPOLL', '1') != '0', agwb=bool(idle & 0x100000), kv_rec=bool(idle & 0x800000),
                rs_prealloc=bool(idle & 0x20000000), save_first=bool(idle & 0x40000000), poll_unarmed=bool(idle & 0x80000000),
                act_huge=bool(q35b & 32), wb_group=(idle >> 24) & 31, dec_kp=bool(iv(g('MDRING', '0')) & 0x400),
                sr_all=bool(f2 & 0xc0 == 0xc0), prewalk=bool(iv(g('MDLEAF', '0')) & 1))   # Q35BIG
    return canon(p)


def plan_file(p, cfg=QWEN35_08B, n_kv=256, pred=None):
    p = canon(p)
    f = {'mdplan': 1, 'name': p.name, 'n_kv': n_kv,
         'model': dict(name=cfg.name, arch=cfg.arch, n_layer=cfg.n_block, decode_layers=cfg.n_layer, d_model=cfg.d_model, d_ff=cfg.d_ff,
                       n_head=cfg.n_head, n_head_kv=cfg.n_head_kv, head_dim=cfg.head_dim, vocab=cfg.vocab, qk_norm=True,
                       max_trow_bytes=18 * max(cfg.d_ff, cfg.d_model, cfg.ssm_inner)),
         'threads': dict(n=6, agent='dedicated', agent_thread=5, fa=p.fa_threads, fa_balance='contig'),
         'vtcm': dict(bytes=8 * MIB, ring=p.ring, fa_scratch='stock', **({'decode_reserve': p.dec_reserve, 'decode_kparams': 'deckp' if p.dec_kp else 'reduced'} if p.dec_reserve else {})),
         'stream': dict(order='op', kv='per-thread', qcap=p.qcap, shared_cap=p.shared_cap, tmax=512, agent_tiles=True, xcont=p.xcont,
                        layout='split', desc=dict(lm_head='1d', fast='2d-576', slow='1d'), regions='map',
                        **({'prewalk': dict(stride=65536, dist=1048576, seg=786432, all=True)} if p.prewalk else {})),
         'kernels': dict(gemv='md4', fa='hmx', fa_fallback='base', fa_body='stock'),
         'fuse': ['norm', 'glu', 'rope', 'sr'],
         'step': dict(spec=p.spec, warm=0, tail='defer' if p.tail_defer else 'stock', keepl2=p.keepl2, tail_fast=p.tail_fast),
         'host': dict(reuse=True, poll=p.host_poll, greedy=True, oppoll=p.host_poll, fastdirty=True, rowdirty=True, oppf=True,
                      alloc='weights-first', head='first', dirty_scan='hi'),
         'qwen35': dict(gdn_ops=503, state='records' if p.gdn_rec else 'op-dma', act_big=True, qfuse=True, ping_pong=p.rspp,
                        hmx_poll=p.hmx_poll, l2pf=p.l2pf, dr_compact=p.dr_compact, dma_dirty=p.dma_dirty,
                        state_wb='agent' if p.agwb else 'consumers', kv='records' if p.kv_rec else 'op',
                        rs_prealloc=p.rs_prealloc, save_first=p.save_first, poll_unarmed=p.poll_unarmed,
                        **({'act_huge': True} if p.act_huge else {}), **({'wb_group': p.wb_group} if p.agwb and p.wb_group else {})),
         'extra': {'GGML_HEXAGON_MDPWR': '1', **({'GGML_HEXAGON_MDF2': '0xc0'} if p.sr_all else {})},   # Q35BIG: MAPALL | SRALL
         'memsched': dict(plan=asdict(p), **({'pred': pred} if pred else {}))}
    return f
