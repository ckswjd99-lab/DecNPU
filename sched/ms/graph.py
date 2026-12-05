""": decode-step op DAG of a dense llama-style decoder (Qwen3 path of llama.cpp) as executed by ggml-hexagon.

The op sequence is the one llama.cpp c83f305 produces for one decode token on HTP (src/models/qwen3.cpp, then
ggml_backend_hexagon_graph_optimize + op-batch fusion: RMS_NORM+MUL, MUL_MAT_NX (q/k/v, gate/up), MUL_MAT+ADD),
flash attention on. It is parametric in the GGUF metadata; check_against_profile() compares it with the op list
of a PROFILE=1 log (the executed graph).
Per op: kind, layer, weights (K, N, DDR bytes, VTCM tile-row bytes), K/V bytes read, activation bytes, deps, and
the VTCM working set of its stock llama.cpp layout and of its minimal layout."""
import os, sys, math
from dataclasses import dataclass, field

KIB, MIB = 1024, 1024 * 1024

# bytes per 32x32 tile in DDR / in VTCM (HTP repack, 128-B aligned); per-element for activations
QT = {'q4_0': (576, 640), 'q8_0': (1088, 1152), 'q6_k': (840, 896), 'f16': (2048, 2048)}
KV_ELT = {'f16': 2.0, 'q8_0': 34 / 32}


@dataclass
class ModelCfg:
    name: str
    n_layer: int
    d_model: int
    d_ff: int
    n_head: int
    n_head_kv: int
    head_dim: int
    vocab: int
    wtype: str = 'q4_0'
    lm_type: str = 'q4_0'
    tied: bool = False
    arch: str = 'qwen3'
    qk_norm: bool = True       # per-head q/k RMS norm before RoPE (Qwen3); llama-arch models have none

    @property
    def gqa(self): return self.n_head // self.n_head_kv


def cfg_from_gguf(path, name=None):
    sys.dont_write_bytecode = True
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'runtime', 'llama.cpp', 'gguf-py'))
    import gguf
    r = gguf.GGUFReader(path)
    arch = bytes(r.fields['general.architecture'].parts[-1]).decode()
    g = lambda k: int(r.fields[f'{arch}.{k}'].parts[-1][0])
    ts = {t.name: t for t in r.tensors}
    wt = ts['blk.0.ffn_down.weight'].tensor_type.name.lower()
    out = ts.get('output.weight')
    lm = (out or ts['token_embd.weight']).tensor_type.name.lower()
    nh = g('attention.head_count')
    hd = g('attention.key_length') if f'{arch}.attention.key_length' in r.fields else g('embedding_length') // nh
    return ModelCfg(name or path.split('/')[-1], g('block_count'), g('embedding_length'), g('feed_forward_length'),
                    nh, g('attention.head_count_kv'), hd, int(ts['token_embd.weight'].shape[1]), wt, lm, out is None,
                    arch=arch, qk_norm='blk.0.attn_q_norm.weight' in ts)


QWEN3_06B = ModelCfg('Qwen3-0.6B-Q4_0-pure', 28, 1024, 3072, 16, 8, 128, 151936)
QWEN3_17B = ModelCfg('Qwen3-1.7B-Q4_0-pure', 28, 2048, 6144, 16, 8, 128, 151936)


@dataclass
class Weight:
    name: str
    K: int
    N: int
    qtype: str

    @property
    def n_ct(self): return math.ceil(self.N / 32)            # ct-row = 32 output rows x all K
    @property
    def trow_ddr(self): return self.K // 32 * QT[self.qtype][0]
    @property
    def trow_vtcm(self): return self.K // 32 * QT[self.qtype][1]
    @property
    def nbytes(self): return self.n_ct * self.trow_ddr


@dataclass
class Op:
    idx: int
    name: str
    kind: str                  # rms_norm qk_norm rope set_rows fa gemv swiglu get_rows add out_norm rot
    layer: int
    cls: str                   # profile class (qkv, wo+add, gate_up, down+add, lm_head, flash_attn_ext, ...)
    weights: list = field(default_factory=list)
    kv_bytes: int = 0          # K/V bytes the op must read (FA)
    act_in: int = 0
    act_out: int = 0
    deps: list = field(default_factory=list)
    vtcm_stock: int = 0        # stock llama.cpp layout (6 threads, n_prefetch 16)
    vtcm_min: int = 0          # minimal layout (weights streamed through a shared ring)
    meta: dict = field(default_factory=dict)

    @property
    def wbytes(self): return sum(w.nbytes for w in self.weights)


FA_SCRATCH_STOCK = 540672   # stock HVX FA layout (flash-attn-ops.h hvx_fa_vtcm_layout_build, 6 threads, DK 128, f32 q, mask)


def fa_vtcm_need(cfg, n_kv, kv_type='f16', n_thr=6, compact=False):
    """VTCM split: op-area bytes the resident (FASH) decode FA needs = K + V copy of one layer + the FA scratch + the mask row.
    Stock: the copy goes after the whole stock HVX FA layout (per thread: q 8 x 512 B, K / V 2 x 64 x 256 B each, mask 128 x 128 B,
    acc 8 x 512 B) = 540672 B for 6 threads; compact (memdec MDF2 0x10000 FACOMPACT, block-outer FA only): q + acc only = 49152 B.
    (flash-attn-ops.c op_flash_attn_ext: off + kb + vb + mb <= vtcm_size.)"""
    kv = int(2 * n_kv * cfg.n_head_kv * cfg.head_dim * KV_ELT[kv_type])
    q_acc = 2 * 8 * 512 * n_thr
    scratch = q_acc if compact else q_acc + 2 * 2 * 64 * 256 * n_thr + 128 * 128 * n_thr
    return kv + scratch + ((n_kv * 2 + 128 + 127) // 128) * 128


def pad_kv(n_past, pad=256):
    return max(pad, (n_past + pad - 1) // pad * pad)


def build_decode_graph(cfg: ModelCfg, n_kv: int, kv_type='f16', kv_rot=False, n_threads=6):
    """one decode step (one token); n_kv = K/V positions FA reads (llama.cpp pads to 256)"""
    ops = []
    last = {}

    def add(name, kind, layer, cls, ins=(), out=None, **kw):
        o = Op(len(ops), name, kind, layer, cls, **kw)
        o.deps = sorted({last[t] for t in ins if t in last})
        if out: last[out] = o.idx
        ops.append(o); return o

    D, F, H, Hk, hd = cfg.d_model, cfg.d_ff, cfg.n_head, cfg.n_head_kv, cfg.head_dim
    fb = 4  # f32 activations
    kv_row = Hk * hd * KV_ELT[kv_type]          # bytes per position per layer, K (same for V)

    def gemv(name, layer, cls, ws, ins, out, add_res=False):
        stock = sum(n_threads * 16 * w.trow_vtcm for w in ws[:1]) + ws[0].K * 34 // 32
        o = add(name, 'gemv', layer, cls, ins, out, weights=ws, act_in=ws[0].K * fb, act_out=sum(w.N for w in ws) * fb,
                vtcm_stock=stock, vtcm_min=ws[0].K * 34 // 32 + 64 * KIB, meta=dict(nx=len(ws) > 1, add=add_res))
        return o

    # token embedding GET_ROWS runs on the CPU (one 576-B row), not in the HTP batch
    for L in range(cfg.n_layer):
        lastL = L == cfg.n_layer - 1
        add(f'blk.{L}.attn_norm', 'rms_norm', L, 'rms_norm', ('x',), 'xn', act_in=D * fb, act_out=D * fb, vtcm_min=32 * KIB)
        gemv(f'blk.{L}.qkv', L, 'qkv', [Weight(f'blk.{L}.attn_q', D, H * hd, cfg.wtype),
                                        Weight(f'blk.{L}.attn_v', D, Hk * hd, cfg.wtype),
                                        Weight(f'blk.{L}.attn_k', D, Hk * hd, cfg.wtype)], ('xn',), 'qkv')
        if cfg.qk_norm:   # Qwen3: q/k RMS norm before RoPE (src/models/qwen3.cpp); llama arch (src/models/llama.cpp): RoPE only
            add(f'blk.{L}.q_norm', 'qk_norm', L, 'qk_norm', ('qkv',), 'qn', act_in=H * hd * fb, act_out=H * hd * fb, vtcm_min=32 * KIB)
        add(f'blk.{L}.rope_q', 'rope', L, 'rope', ('qn' if cfg.qk_norm else 'qkv',), 'q', act_in=H * hd * fb, act_out=H * hd * fb, vtcm_min=32 * KIB)
        if cfg.qk_norm:
            add(f'blk.{L}.k_norm', 'qk_norm', L, 'qk_norm', ('qkv',), 'kn', act_in=Hk * hd * fb, act_out=Hk * hd * fb, vtcm_min=32 * KIB)
        add(f'blk.{L}.rope_k', 'rope', L, 'rope', ('kn' if cfg.qk_norm else 'qkv',), 'k', act_in=Hk * hd * fb, act_out=Hk * hd * fb, vtcm_min=32 * KIB)
        if kv_rot:   # llama.cpp attention rotation for quantized KV (Hadamard on q, k; inverse on output)
            add(f'blk.{L}.rot_q', 'rot', L, 'mul_mat', ('q',), 'q'); add(f'blk.{L}.rot_k', 'rot', L, 'mul_mat', ('k',), 'k')
        add(f'blk.{L}.set_rows_k', 'set_rows', L, 'set_rows', ('k',), 'kc', act_in=Hk * hd * fb, act_out=int(kv_row), vtcm_min=16 * KIB)
        add(f'blk.{L}.set_rows_v', 'set_rows', L, 'set_rows', ('qkv',), 'vc', act_in=Hk * hd * fb, act_out=int(kv_row), vtcm_min=16 * KIB)
        kvb = int(2 * n_kv * kv_row)
        add(f'blk.{L}.fa', 'fa', L, 'flash_attn_ext', ('q', 'kc', 'vc'), 'att', kv_bytes=kvb, act_in=H * hd * fb,
            act_out=H * hd * fb, vtcm_stock=540672, vtcm_min=540672,
            meta=dict(n_kv=n_kv, kv_type=kv_type, kv_resident=kvb + 540672))
        if kv_rot:
            add(f'blk.{L}.rot_o', 'rot', L, 'mul_mat', ('att',), 'att'); add(f'blk.{L}.rot_o2', 'rot', L, 'mul_mat', ('att',), 'att')
        wo = Weight(f'blk.{L}.attn_output', H * hd, D, cfg.wtype)
        if not lastL:
            gemv(f'blk.{L}.wo+add', L, 'wo+add', [wo], ('att', 'x'), 'x', add_res=True)
        else:   # last layer: inp_out_ids GET_ROWS between wo and the residual add (qwen3.cpp:113-116)
            gemv(f'blk.{L}.wo', L, 'wo', [wo], ('att',), 'ao')
            add(f'blk.{L}.get_rows_a', 'get_rows', L, 'get_rows', ('ao',), 'ao2', vtcm_min=8 * KIB)
            add(f'blk.{L}.get_rows_x', 'get_rows', L, 'get_rows', ('x',), 'x2', vtcm_min=8 * KIB)
            add(f'blk.{L}.add', 'add', L, 'add', ('ao2', 'x2'), 'x', vtcm_min=16 * KIB)
        add(f'blk.{L}.ffn_norm', 'rms_norm', L, 'rms_norm', ('x',), 'xn', act_in=D * fb, act_out=D * fb, vtcm_min=32 * KIB)
        gemv(f'blk.{L}.gate_up', L, 'gate_up', [Weight(f'blk.{L}.ffn_gate', D, F, cfg.wtype),
                                                Weight(f'blk.{L}.ffn_up', D, F, cfg.wtype)], ('xn',), 'gu')
        add(f'blk.{L}.swiglu', 'swiglu', L, 'swiglu', ('gu',), 'h', act_in=2 * F * fb, act_out=F * fb, vtcm_min=64 * KIB)
        gemv(f'blk.{L}.down+add', L, 'down+add', [Weight(f'blk.{L}.ffn_down', F, D, cfg.wtype)], ('h', 'x'), 'x', add_res=True)
    add('output_norm', 'out_norm', cfg.n_layer, 'out_norm', ('x',), 'xn', act_in=D * fb, act_out=D * fb, vtcm_min=32 * KIB)
    gemv('lm_head', cfg.n_layer, 'lm_head', [Weight('output', D, cfg.vocab, cfg.lm_type)], ('xn',), 'logits')
    return ops


MAX_STATIC_BUF = 1 << 30      # ggml-hexagon opt_mbuf_static: the weights are split into static buffers of <= 1 GiB (Q4B)
BUF_ALIGN = 128               # ggml_backend_hexagon_buffer_type_get_alignment


def alloc_tensors(cfg, order='default'):
    """the HTP weight tensors in llama.cpp creation (= allocation) order with their buffer sizes (F32 norm vectors included):
    output_norm, output (tied: the duplicated token_embd), then per layer attn_norm, attn_q, attn_k, attn_v, attn_output,
    attn_q_norm, attn_k_norm, ffn_norm, ffn_gate, ffn_down, ffn_up (llama-model.cpp qwen3; checked against the runtime's
    memdec-bufplan log of Qwen3-4B: buffer 0 = output_norm .. blk.15.attn_norm, buffer 1 = blk.15.attn_q .. blk.33.ffn_down).
    order 'lm-last' (LLAMA_MDHEADLAST) creates output after the layers (output_norm stays first)."""
    D, F, H, Hk, hd = cfg.d_model, cfg.d_ff, cfg.n_head, cfg.n_head_kv, cfg.head_dim
    W = lambda n, K, N, q: (n, Weight(n, K, N, q).nbytes, True)
    head = [W('output', D, cfg.vocab, cfg.lm_type)]
    out = [('output_norm', D * 4, False)] + ([] if order == 'lm-last' else head)     # qwen3.cpp: output_norm stays first
    for L in range(cfg.n_layer):
        b = f'blk.{L}.'
        out += [(b + 'attn_norm', D * 4, False), W(b + 'attn_q', D, H * hd, cfg.wtype), W(b + 'attn_k', D, Hk * hd, cfg.wtype),
                W(b + 'attn_v', D, Hk * hd, cfg.wtype), W(b + 'attn_output', H * hd, D, cfg.wtype)]
        if cfg.qk_norm: out += [(b + 'attn_q_norm', hd * 4, False), (b + 'attn_k_norm', hd * 4, False)]
        out += [(b + 'ffn_norm', D * 4, False), W(b + 'ffn_gate', D, F, cfg.wtype), W(b + 'ffn_down', F, D, cfg.wtype),
                W(b + 'ffn_up', D, F, cfg.wtype)]
    if order == 'lm-last': out += head
    return out


def weight_buffers(cfg, order='default', max_buf=MAX_STATIC_BUF):
    """static weight-buffer split of ggml_backend_hexagon_alloc_buffer_n_plan (a new buffer when the next tensor does not fit
    in max_buf) -> (offset of each weight in the concatenated buffers (buffer k starts at the sum of the sizes before it),
    [(start, size, first tensor, last tensor)] per buffer, in allocation order)"""
    off = {}; bufs = []; cur = 0; start = 0; first = None; last = None
    for n, sz, is_w in alloc_tensors(cfg, order):
        sz = (sz + BUF_ALIGN - 1) // BUF_ALIGN * BUF_ALIGN
        if cur > 0 and cur + sz > max_buf:
            bufs.append((start, cur, first, last)); start += cur; cur = 0; first = None
        if first is None: first = n
        if is_w: off[n] = start + cur
        cur += sz; last = n
    if cur: bufs.append((start, cur, first, last))
    return off, bufs


def weight_buffers_layer(cfg, order='default', max_buf=MAX_STATIC_BUF):
    """layer-aligned static weight buffers (plan option wbuf = 'layer'; L implements the runtime piece): a new buffer is started only at a layer boundary, so no layer
    straddles two buffers; tensors before the first layer (output_norm, output) belong to the first layer's group, a trailing output (lm-last) forms its own group"""
    groups = []; key = None
    for n, sz, is_w in alloc_tensors(cfg, order):
        sz = (sz + BUF_ALIGN - 1) // BUF_ALIGN * BUF_ALIGN
        g = n.split('.')[1] if n.startswith('blk.') else None
        if g is None and groups and groups[-1][0] is not None and order == 'lm-last' and n == 'output': g = 'head'
        if g is None: g = key if key is not None else 'pre'
        if not groups or groups[-1][0] != g: groups.append([g, []])
        groups[-1][1].append((n, sz, is_w)); key = g
    # leading 'pre' tensors merge with the first layer
    if len(groups) > 1 and groups[0][0] == 'pre': groups[1][1] = groups[0][1] + groups[1][1]; groups = groups[1:]
    off = {}; bufs = []; cur = 0; start = 0; first = None; last = None
    for g, ts in groups:
        gs = sum(sz for _, sz, _ in ts)
        if cur > 0 and cur + gs > max_buf:
            bufs.append((start, cur, first, last)); start += cur; cur = 0; first = None
        for n, sz, is_w in ts:
            if first is None: first = n
            if is_w: off[n] = start + cur
            cur += sz; last = n
    if cur: bufs.append((start, cur, first, last))
    return off, bufs


def step_bytes(ops):
    w = sum(o.wbytes for o in ops); kv = sum(o.kv_bytes for o in ops)
    lm = sum(o.wbytes for o in ops if o.cls == 'lm_head')
    return dict(weights=w - lm, lm_head=lm, kv=kv, total=w + kv)


def check_against_profile(ops, prof_ops):
    """compare graph ops with the op list of one decode batch of a PROFILE=1 log (no memdec fusion flags)"""
    a = [(o.cls, o.layer, o.wbytes) for o in ops]
    b = [(p['cls'], p['layer'], p['wb']) for p in prof_ops]
    mism = [(i, x, y) for i, (x, y) in enumerate(zip(a, b)) if x[0] != y[0] or x[2] != y[2]]
    return dict(n_graph=len(a), n_prof=len(b), mismatches=mism[:10], n_mismatch=len(mism) + abs(len(a) - len(b)))


def weight_layout(ops, order='default'):
    """byte offsets of the decode weights inside the HTP weight buffer, in llama.cpp load order (GGUF order: output.weight
    first, then per layer attn_k, attn_output, attn_q, attn_v, ffn_down, ffn_gate, ffn_up; F32 norm vectors ignored).
    order 'lm-last' puts lm_head after the layers (placement knob)."""
    ws = {w.name: w for o in ops for w in o.weights}
    names = sorted(ws, key=lambda n: (-1, '') if n == 'output' else (int(n.split('.')[1]), n.split('.')[2]))
    if order == 'lm-last': names = [n for n in names if n != 'output'] + ['output']
    off = {}; x = 0
    for n in names: off[n] = x; x += ws[n].nbytes
    return off, x
