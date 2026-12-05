#!/usr/bin/env python3
"""static_read_lint.py: pins the SD construction in the HTP sources. In a decode step whose table streams the static rows (stream.static), every
static row (norm gamma, GDN prep table, conv-kernel slice) arrives as an agent-chain item in the ring and is read in place; the K/V block of the decode HMX FA that holds
the current position is built from the SET_ROWS slot. The legacy side reads stay for the other plans, but each one must sit behind the SD guard of its site.

Rules (a site = a source line that pushes a DMA of a static row, or of a K/V block into the HMX FA staging buffers):
  1. every registered site exists exactly the registered number of times, and each occurrence has its guard within the registered window of lines above it
     (md_q_static_src / md_q_conv_kernel / the md_fa_kv_push helper);
  2. no other line of the decode-path op files pushes a DMA whose source is one of the static-row expressions (a new side read of a static row fails the build);
  3. the HMX FA staging buffers (vtcm_k_fp16 / vtcm_v_fp16) are filled only through md_fa_kv_push.
usage: static_read_lint.py [HTP_DIR]   exit 1 on any problem."""
import os, re, sys

# (file, site regex, guard regex, window of lines above, count, why)
SITES = [
    ('matmul-ops.c', r"else \{ dma_queue_push\(q, dma_make_data\(aux, x1->data\), row, row, row, 1\); nd(\+\+|_dst\[nd\+\+\] = aux); \}", r'gst == 1|md_(q_)?static_src\(x1->data', 3, 1, 'folded-norm gamma (md_fused_act): read in place when streamed'),
    ('unary-ops.c', r'dma_make_data\(src1_vtcm_data, data_src1\)', r'gst == 1|md_(q_)?static_src\(data_src1', 4, 1, 'unary RMS_NORM_MUL broadcast gamma'),
    ('rope-ops.c', r'dma_make_data\(gv, g->data\)', r'md_q_static_src\(g->data', 4, 1, 'rope prenorm gamma'),
    ('md-gdn-ops.c', r'dma_make_data\(\(uint8_t \*\) W, w->data', r'if \(!Wr\)', 0, 1, 'conv kernel slice (worker chain) only without the ring item'),
    ('rope-ops.c', r'dma_make_data\(vtcm_freq_factors, src2->data\)', r'md_sd_resident\(src2->data[^\n]*\n(.*\n)*.*md_sd_ff_required\(\)', 12, 1, 'rope frequency factors (Llama step path; Qwen3.5 ropes have none): resident when the plan says so; a resident table never reaches the DMA (md_sd_ff_required dies first)'),   # merged tree: both families
]
# static-row source expressions: any DMA push with one of them as the source outside SITES / EXEMPT fails (rule 2)
STATIC_SRC = [r'x1->data\)', r'data_src1\)', r'g->data\)', r'w->data \+', r'src2->data\)', r'sinks->data\)']
# decode-unreachable legacy pushes of static data (reason per site; counted)
EXEMPT = [
    ('flash-attn-ops.c', r'sinks->data\)', 2, 'FA sinks: no sinks in the decode models'),
    ('unary-ops.c', r'data_src1 \+ src1_(off|pref_off)\)', 2, 'non-broadcast weight rows: not a decode norm (the gamma is one broadcast row)'),
    ('matmul-ops.c', r'aru\) (dma_queue_push|\{ dma_queue_push)\(q, dma_make_data\(aux, x1->data\)', 2, 'PREGLU: x1 is the up row (an intermediate, arena), not a static row'),
    ('matmul-ops.c', r'else \{ dma_queue_push\(q, dma_make_data\(aux, x1->data\), row, row, row, 1\); dma_queue_pop\(q\); \}', 1, ' diag.gamma_stress (diagnostic plans only; off when the gamma is streamed: gst != 1)'),
]
FA_BUF = r'dma_queue_push\w*\(dma_q, dma_make_data\((factx\.|factx->)vtcm_[kv]_fp16\['


# Llama tree (no md-q35.c): the gammas are guarded by md_ss_static_src, the rope factors by md_sd_resident; the FA current row is already VTCM (FACUR); no conv, no rope-fold gamma
SITES_LL = [
    ('matmul-ops.c', r"else \{ dma_queue_push\(q, dma_make_data\(aux, x1->data\), row, row, row, 1\); nd_dst\[nd\+\+\] = aux; \}", r'gst == 1|md_ss_static_src\(x1->data', 4, 1, 'folded-norm gamma (md_fused_act)'),
    ('unary-ops.c', r'dma_make_data\(src1_vtcm_data, data_src1\)', r'gst == 1|md_ss_static_src\(data_src1', 5, 1, 'unary RMS_NORM_MUL broadcast gamma'),
    ('rope-ops.c', r'dma_make_data\(vtcm_freq_factors, src2->data\)', r'md_sd_resident\(src2->data[^\n]*\n(.*\n)*.*md_sd_ff_required\(\)', 12, 1, 'rope frequency factors: resident when the plan says so; a resident table never reaches the DMA (md_sd_ff_required dies first)'),
]
EXEMPT_LL = [
    ('rope-ops.c', r'dma_make_data\(gv, g->data\)', 1, 'rope-fold gamma: Llama has no qk_norm (no rope fold in its decode graphs)'),
    ('md-gdn-ops.c', r'dma_make_data\(\(uint8_t \*\) W, w->data', 1, 'conv kernel slice: no SSM layers in the Llama decode graphs (MD_CONVSTEP unreachable)'),
    ('flash-attn-ops.c', r'sinks->data\)', 2, 'FA sinks: no sinks in the decode models'),
    ('unary-ops.c', r'data_src1 \+ src1_(off|pref_off)\)', 2, 'non-broadcast weight rows: not a decode norm'),
    ('matmul-ops.c', r'aru\) (dma_queue_push|\{ dma_queue_push)\(q, dma_make_data\(aux, x1->data\)', 2, 'PREGLU: x1 is the up row (an intermediate), not a static row'),
]


def lint(htp):
    global SITES, EXEMPT
    probs = []
    src = {f: open(os.path.join(htp, f), errors='replace').read().split('\n') for f in os.listdir(htp) if f.endswith(('.c', '.h'))}
    llama = 'md-q35.c' not in src
    if llama:
        SITES, EXEMPT = SITES_LL, EXEMPT_LL
    covered = set()
    for f, rx, guard, win, cnt, why in SITES:
        L = src.get(f, [])
        hits = [i for i, l in enumerate(L) if re.search(rx, l)]
        if len(hits) != cnt:
            probs.append('%s: %d occurrences of the site "%s" (%s), registry %d' % (f, len(hits), rx, why, cnt))
        for i in hits:
            covered.add((f, i))
            ctx = '\n'.join(L[max(0, i - win):i + 1])
            if not re.search(guard, ctx):
                probs.append('%s:%d: static-row side read without its SD guard (%s): %s' % (f, i + 1, why, L[i].strip()[:120]))
    for f, rx, cnt, why in EXEMPT:
        if not cnt:
            continue
        L = src.get(f, [])
        hits = [i for i, l in enumerate(L) if re.search(rx, l)]
        if len(hits) != cnt:
            probs.append('%s: %d exempt pushes "%s" (%s), registry %d' % (f, len(hits), rx, why, cnt))
        covered.update((f, i) for i in hits)
    for f, L in src.items():
        for i, l in enumerate(L):
            if 'dma_queue_push' in l and 'dma_make_data(' in l and any(re.search(s, l) for s in STATIC_SRC) and (f, i) not in covered:
                probs.append('%s:%d: unregistered DMA of a static row (SD rule 2): %s' % (f, i + 1, l.strip()[:120]))
    if llama:
        return probs
    fa = src.get('flash-attn-ops.c', [])
    for i, l in enumerate(fa):
        if re.search(FA_BUF, l):
            probs.append('flash-attn-ops.c:%d: K/V staging block pushed outside md_fa_kv_push (SD rule 3): %s' % (i + 1, l.strip()[:120]))
    if not any('md_fa_kv_push(dma_q, factx' in l for l in fa):
        probs.append('flash-attn-ops.c: md_fa_kv_push is not used by the HMX decode FA')
    return probs


def self_test(htp):
    """: re-insert the rope-factor DMA without its guards into a copy of the tree: the lint must fail on it"""
    import tempfile, shutil
    d = tempfile.mkdtemp()
    import atexit as _ax, shutil as _sh; _ax.register(_sh.rmtree, d, True)   # the temporary directory goes with the process
    for f in os.listdir(htp):
        if f.endswith(('.c', '.h')): shutil.copy(os.path.join(htp, f), d)
    p = os.path.join(d, 'rope-ops.c'); L = open(p).read()
    L = L.replace('md_sd_resident(src2->data)', 'false').replace('md_sd_ff_required()', 'false')
    open(p, 'w').write(L)
    return bool(lint(d))


if __name__ == '__main__':
    htp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'runtime/llama.cpp/ggml/src/ggml-hexagon/htp')
    p = lint(htp)
    if not self_test(htp):
        p.append('self-test: the rope-factor side DMA without its guards is not caught')
    print('static_read_lint: %d problems' % len(p))
    for x in p:
        print('FAIL', x)
    sys.exit(1 if p else 0)
