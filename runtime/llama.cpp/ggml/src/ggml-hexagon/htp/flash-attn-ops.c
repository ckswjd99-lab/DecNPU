#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include "md-hot.h"   // MD_HOTZ
#include <assert.h>
#include <HAP_compute_res.h>
#include <HAP_farf.h>
#include <HAP_perf.h>   // qtimer of the phase diagnostic
#include <math.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "dma-queue.h"
#include "hex-fastdiv.h"
#include "hex-profile.h"
#include "hmx-queue.h"
#include "hmx-utils.h"
#include "hvx-utils.h"
#include "hvx-dump.h"
#include "hvx-copy.h"
#include "md-trace.h"   // debug trace mode (diag.trace)
#include "hvx-reduce.h"
#include "hvx-flash-attn.h"
#include "htp-vtcm.h"
#include "work-queue.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "kvl/kvl.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "hvx-quant.h"

#include "flash-attn-ops.h"
#include "hvx-fa-kernels.h"
#include "md-fasf.h"   // v79 sf-accumulate QK / PV block bodies (kernels.fa_sf)
#include "hmx-fa-kernels.h"
#include "md-trace.h"

// debug trace: FA phases (TE_FAPH2: id = graph op, arg = phase << 5 | edge << 3 | worker; edge 0 main before the job, 1 main after, 2 worker enters, 3 worker leaves)
static worker_callback_t md_fph_fn; static uint32_t md_fph_code, md_fph_op;
static void md_fph_job(unsigned int nth, unsigned int ith, void * data) {
    MD_TE(TE_FAPH2, md_fph_op, (md_fph_code << 5) | (2 << 3) | (ith & 7));
    md_fph_fn(nth, ith, data);
    MD_TE(TE_FAPH2, md_fph_op, (md_fph_code << 5) | (3 << 3) | (ith & 7));
}
// (plan qwen35.fa_heads): while a batch is open, a phase dispatch is recorded (its arguments copied) instead of run; md_fph_flush runs every recorded phase in ONE
// work-queue dispatch: worker i runs entry e's function with (n_e, i) when i < n_e, in entry order. The per-entry work split is the stock one, so the arithmetic is unchanged.
#define MD_FPH_MAX 24
#define MD_FPH_ARG 256
static struct { uint32_t open, n_e, nmax; struct { worker_callback_t fn; uint32_t n; uint8_t arg[MD_FPH_ARG] __attribute__((aligned(16))); } e[MD_FPH_MAX]; } md_fph_b;
static void md_fph_multi(unsigned int nth, unsigned int ith, void * data) {
    (void) nth; (void) data;
    for (uint32_t k = 0; k < md_fph_b.n_e; k++) if (ith < md_fph_b.e[k].n) md_fph_b.e[k].fn(md_fph_b.e[k].n, ith, md_fph_b.e[k].arg);
}
static void md_fph_open(void) { md_fph_b.open = 1; md_fph_b.n_e = 0; md_fph_b.nmax = 0; }
static void md_fph_flush(work_queue_t wq) {
    md_fph_b.open = 0;
    if (md_fph_b.n_e) work_queue_run(wq, md_fph_multi, NULL, md_fph_b.nmax);
    md_fph_b.n_e = 0;
}
static uint32_t md_fph_fail;   // a phase that did not fit the batch (too many entries / arguments): the op dies with reason 98 (no silent fallback)
static void md_fph_run_sz(work_queue_t wq, worker_callback_t fn, void * data, size_t sz, uint32_t n, uint32_t code);
#define md_fph_run(wq, fn, data, n, code) md_fph_run_sz((wq), (fn), (data), sizeof(*(data)), (n), (code))
MD_HOTZ
static void md_fph_run_sz(work_queue_t wq, worker_callback_t fn, void * data, size_t sz, uint32_t n, uint32_t code) {
    if (md_fph_b.open) {
        if (md_fph_b.n_e >= MD_FPH_MAX || sz > MD_FPH_ARG) { md_fph_fail = 1; return; }
        memcpy(md_fph_b.e[md_fph_b.n_e].arg, data, sz); md_fph_b.e[md_fph_b.n_e].fn = fn; md_fph_b.e[md_fph_b.n_e].n = n; md_fph_b.n_e++;
        if (n > md_fph_b.nmax) md_fph_b.nmax = n;
        return;
    }
    if (!MD_TRC_LIVE()) { work_queue_run(wq, fn, data, n); return; }
    MD_TE(TE_FAPH2, md_fph_op, (code << 5) | (0 << 3) | 7);
    md_fph_fn = fn; md_fph_code = code;
    work_queue_run(wq, md_fph_job, data, n);
    MD_TE(TE_FAPH2, md_fph_op, (code << 5) | (1 << 3) | 7);
}

// Must be multiple of 32
#define FLASH_ATTN_BLOCK_SIZE (32 * 2)

#define MD_FA_Q8_MAX_BLOCKS 16

struct htp_fa_context {
    const struct htp_ops_context * octx;

    struct fastdiv_values src0_div21;
    struct fastdiv_values src0_div1;

    struct fastdiv_values broadcast_rk2;
    struct fastdiv_values broadcast_rk3;
    struct fastdiv_values broadcast_rv2;
    struct fastdiv_values broadcast_rv3;

    struct fastdiv_values src3_div2;
    struct fastdiv_values src3_div3;

    float scale;
    float max_bias;
    bool  has_softcap;
    __fp16 logit_softcap;

    uint32_t n_head_log2;
    float m0;
    float m1;
    __fp16 slopes[512];

    uint32_t n_blocks;

    size_t size_q_row_padded;
    size_t size_k_row_padded;
    size_t size_v_row_padded;

    size_t size_k_block;
    size_t size_v_block;
    size_t size_m_block;

    uint32_t qrows;
    uint32_t qrows_per_thread;
    uint32_t qrow_start;

    bool is_q_fp32;

    size_t size_q_block;
    size_t size_vkq_acc;

    uint8_t * spad_q;
    uint8_t * spad_k;
    uint8_t * spad_v;
    uint8_t * spad_m;
    uint8_t * spad_a;
    float *   spad_sinks;

    const struct htp_tensor * k;
    const struct htp_tensor * v;

    // memdec (HTP_MD_FASHARED): decode with all K/V heads resident in VTCM. Thread 0 streams the K/V views
    // (one contiguous descriptor per 64-position block, all heads) and the mask row on its DMA chain; every thread
    // reads its heads from there (row stride nb1) instead of fetching 256-byte head slices per thread.
    uint8_t *    md_sk;                 // NULL = per-thread DMA (original)
    uint8_t *    md_sv;
    uint8_t *    md_sm;
    uint32_t     md_n_desc;
    volatile dma_descriptor_2d * md_desc[1 + 2 * MD_KVS_MAX_BLOCKS];   // mask, then K0, V0, K1, V1, ...
    atomic_uint  md_ready;
    atomic_uint  md_curz;               // FACUR: 1 once the ring-slot rows of the current cell are zero-filled
    bool         md_all;                // KVPF: thread 0 waited for everything before md_ready
    uint32_t     md_extra;              // descriptors of an abandoned fix-up (popped with the rest)
    struct md_kv_item * md_kv;          // KVPF: K/V views already copied by the DMA agent (NULL = none)
    // memdec (HTP_MD2_KVS): K/V blocks are records of the agent stream (K0, V0, K1,...) from global record md_rk0
    bool         md_ring;
    uint32_t     md_ring_why;   // diag: why the ring (K/V record) setup was not taken (0 taken; reported with failure 103 / reason bits 16..23)
    bool         md_kvw;                // memdec (HTP_RING_*): the blocks are side blocks md_rk0 + ib of the K/V window
    uint32_t     md_rk0;
    uint32_t     md_npart;              // threads with rows (all release every block)
    struct md_pf_plan * md_rp;
    atomic_uint  md_blk_cnt[MD_KVS_MAX_BLOCKS];
    atomic_uint  md_fixed[MD_KVS_MAX_BLOCKS];
    uint8_t      md_fix_n[MD_KVS_MAX_BLOCKS], md_fix_s[MD_KVS_MAX_BLOCKS];   // re-read rows (SET_ROWS of this batch) per block
    // FACUR (HTP_T2_FACUR): cached rows + the current token's row merged last
    bool         md_cur;
    const uint8_t * md_cur_k, * md_cur_v;   // f16 rows of the current token, all KV heads (cache cell idx); read through the cache
    uint32_t     md_cur_idx;
    float        md_cur_m;              // mask value at idx (the VTCM copy of the mask row is set to -inf there for the cached pass)
    uint8_t      md_fix_kv[32];
    uint32_t     md_fix_off[32], md_fix_b[32];
    uint64_t     md_fix_src[32];
    // memdec
    bool         md_split;              // HTP_MD2_FA5P: per-thread row ranges below (KV-head groups balanced)
    uint16_t     md_ir0[HTP_MAX_NTHREADS], md_ir1[HTP_MAX_NTHREADS];
    atomic_uint  md_kv_state;           // HTP_MD2_FAKV: 0 none, 1 posted to the agent, 2 being issued, 3 issued (md_desc), 4 refused
    // memdec (HTP_MD2_FAQ8): Q8_0 K/V. md_sk/md_sv hold the raw Q8_0 blocks (DMA as in FASH); every 64-position block
    // is dequantized once (task = one KV head, K and V rows) into a shared F16 ring of md_q8_R block slots laid out
    // exactly like the F16 FASH copy (position stride n_kv_heads * DK * 2, head stride DK * 2)
    bool         md_q8;
    uint32_t     md_q8_R;
    uint32_t     md_q8_npart;           // threads with rows (all of them must release a slot)
    uint8_t *    md_q8_k16;             // R slots x 64 positions x (n_kv_heads * DK) f16
    uint8_t *    md_q8_v16;
    uint8_t *    md_q8_gs;              // HTP_MD2_FAQ8G: per-thread 128-byte gather targets
    int16_t      md_q8_goff[64];        // gather offsets: lane 4r + b = r * nb1 + 34 b (plain array: keeps the struct alignment)
    atomic_uint  md_q8_task[MD_FA_Q8_MAX_BLOCKS];   // next KV-head task of block ib
    atomic_uint  md_q8_ready[MD_FA_Q8_MAX_BLOCKS];  // bit h: KV head h of block ib dequantized
    atomic_uint  md_q8_done[MD_FA_Q8_MAX_BLOCKS];   // threads finished with block ib (its ring slot)
    // memdec (HTP_MD_FAQ8I): the ring (md_q8_k16, md_q8_R slots) holds mdi_prep outputs, MDI_SLOT bytes per KV head
    bool         md_q8i;
    int16_t      md_q8i_goffv[64];      // V-scale gather offsets: lane 16b + r = r * nb1 + 34 b
    // memdec (HTP_MD2_FASK): split-K decode FA. Items = (KV head g, segment of seg_blocks blocks), taken dynamically
    // each writes the partial (M, S, acc) of its GQA pair into its own slot; the reduction runs in item order
    bool         md_sk_on;
    bool         md_sk_skip_agent;
    uint32_t     md_sk_seg_blocks, md_sk_n_seg, md_sk_n_items;
    atomic_uint  md_sk_next;
    float *      md_sk_part;            // n_items x 2 heads x (4 floats M, S, pad + DV floats)
    struct md_fe_state * fe;            // FAEARLY: ROPE k / SET_ROWS K / V deferred into this op, run by the job-0 thread after the prologue (memdec.c)
    // (HTP_T2_FABLK, plan threads.fa_balance "block"): ring-mode decode FA split by K/V block instead of by head. Worker t owns blocks t, t + n, t + 2n,...
    // for ALL heads (whole GQA groups, no head is cut), keeps per-head partials (M, S, unnormalized f32 accumulator) in its VTCM area md_bk_base + t * md_bk_stride,
    // releases each block alone (one consumer per record), then all workers meet at md_bk_done and worker t merges the partials of heads [md_bk_r0[t], md_bk_r0[t + 1])
    // in fixed worker order 0..n-1 (deterministic; exact math, not the bits of the sequential online softmax)
    bool         md_bk;
    uint32_t     md_bk_nt;
    uint8_t *    md_bk_base;
    size_t       md_bk_stride;
    atomic_uint  md_bk_done;
    uint16_t     md_bk_r0[HTP_MAX_NTHREADS + 1];
    bool         md_ts;                 // tail split (HTP_APOLL_FATS): the nb % n last blocks are split by KV group over all workers (HQ PV path only)
    atomic_uint  md_ts_cnt[HTP_MAX_NTHREADS];   // tail split: workers done with tail block j (the last one releases its records)
    uint32_t     md_bk_off;             // (HTP_APOLL_FABAL): worker t owns the blocks ib with (ib + md_bk_off) % nt == t (0 = the rule ib = t, t + n,...)
    // (HTP_T2_FAHMX): QK / PV of the block split as HMX tile ops (md_fah_*): per-worker tile area, HMX column scales (QK scale, identity)
    uint8_t      md_hx;                 // 1 = QK and PV on HMX (kernels.fa_hmx block), 2 = PV only (fa_hmx pv)
    uint8_t *    md_hx_base;
    size_t       md_hx_stride;
    uint8_t *    md_hx_scqk, * md_hx_scid;
    // (HTP_APOLL_FAHQ, plan kernels.fa_qk hmx): QK of every head on HMX (md_hq_*), per-worker area md_hq_base + t * md_hq_stride
    // W (nk weight tiles) | A (2 x nk activation tiles) | O (2 output tiles) | column scales (one 2 KiB slot) | scores (2 vectors per head); nk = KV heads x DK / 32
    bool         md_hq;
    uint8_t *    md_hq_base;
    size_t       md_hq_stride;
    uint32_t     md_hq_nk;
    bool         md_hq_pv;              // PV (HTP_APOLL_FAHQPV): + P tiles (2 per KV head) | PV output tiles (DV / 32) behind the scores; V tiles in the K activation area
    bool         md_hq_sfm;             // softmax in the transposed layout (HTP_APOLL_FAHQSFM; with md_hq_pv): md_hq_sfmT, no per-group softmax / PV bodies
    // (HTP_T2_FAKTS): the K / V records are tile blocks of the shadow (md_kts_delta = shadow - cache); md_kts_rb: this layer's shadow is older than the
    // batch epoch: every block owner rebuilds its block's tiles from the row-major cache (DMA in, HVX in VTCM, DMA out) instead of using the stale records
    bool         md_kts, md_kts_rb;
    bool         md_kts_v;              // (HTP_T2_FAKTSV): only V comes from the shadow (K row-major from the cache, legacy fix-up for K)
    bool         md_hpipe;              // (HTP_T2_FAHPIPE): HMX PV of group g runs while the worker does QK + softmax of the next group (double-buffered P / V / O tiles)
    bool         md_qs;                 // (HTP_T2_FAQS): the Q rows and q vectors are built once, split over the workers, in a shared area
    uint8_t *    md_qs_base;            // shared Q rows (n_rows x size_q_row_padded) then q vectors (n_rows x 16 vectors)
    atomic_uint  md_qs_done;
    int64_t      md_kts_delta;
    uint8_t *    md_kts_scr;            // per-worker 64 KiB VTCM staging (row-major block in / current rows), stride md_kts_scr_stride
    size_t       md_kts_scr_stride;
};

// (MDKVTRACE): K/V block wait of the resident FA paths, traced like 's MD_KV (start = wait begins, stop = block seen complete)
#define MD_KV_TRACE_START(fx, ith_, ib_) do { if ((fx)->octx->ctx->md_flags2 & HTP_MD2_KVTRACE) \
        htp_trace_event_start(&(fx)->octx->ctx->trace[ith_], HTP_TRACE_EVT_MD_KV, (uint16_t) (ib_)); } while (0)
#define MD_KV_TRACE_STOP(fx, ith_, ib_) do { if ((fx)->octx->ctx->md_flags2 & HTP_MD2_KVTRACE) \
        htp_trace_event_stop(&(fx)->octx->ctx->trace[ith_], HTP_TRACE_EVT_MD_KV, (uint16_t) (ib_)); } while (0)
// 3b (HTP_F2_FAYIELD): the DMA agent is one of the FA threads; at each K/V block wait it runs its issue hook (until the block's
// descriptor is done, at least once), so the weight stream keeps going during its own FA work. Timing only: no data changes.
#define MD_FA_YIELD(fx, ith_, dsc) do { struct htp_context * yc_ = (fx)->octx->ctx; \
        if ((yc_->md_f2 & HTP_F2_FAYIELD) && yc_->pf && (ith_) == yc_->pf->agent_id) { uint32_t ys_ = 0; \
            do { md_pf_agent_hook(yc_); } while (!(dsc)->done && ++ys_ < (16u << 20)); } } while (0)
#define MD_FA_MAX_BLOCKS MD_KVS_MAX_BLOCKS   // memdec.h: K/V blocks per decode FA in ring / schedule mode

static inline float md_h2f(uint16_t h) {   // exact f16 -> f32 by bit manipulation (no scalar fp16 conversion: the toolchain links a helper for it)
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
    uint32_t b;
    if (e == 0) {   // zero / subnormal: m * 2^-24
        if (m == 0) b = sign;
        else { int sh = 0; uint32_t mm = m; while (!(mm & 1024u)) { mm <<= 1; sh++; } b = sign | ((uint32_t) (113 - sh) << 23) | ((mm & 1023u) << 13); }
    } else if (e == 31) b = sign | 0x7f800000u | (m << 13);
    else b = sign | ((e + 112u) << 23) | (m << 13);
    float f; memcpy(&f, &b, 4); return f;
}

volatile uint32_t md_cur_ops = 0, md_cur_fills = 0;   // task 7a: FACUR FA ops of the batch and zero-fills of the current cell executed (equal at the end of the batch, else the step dies)
static struct htp_context * md_fa_ctx = NULL;   // set at the entry of every FA op (task 2.1: a timed-out wait is fatal with a reason, not a silent false)
static inline bool md_fa_wait(volatile dma_descriptor_2d * d) {
    uint32_t spins = 0;
    uint64_t md_wd_181 = 0;
    while (!d->done) { MD_WD(md_wd_181, 100181, 0);
        dmpoll();
        if (++spins > (64u << 20)) md_wait_fatal(100184, spins);   // task 2 item 1: a spin-count timeout dies with a reason (was a silent false, ignored by most callers)
        if ((spins & 1023u) == 0 && atomic_load_explicit(&md_ss.abort_site, memory_order_relaxed)) return false;   // a failed step: every wait returns (the step is already failed with its reason)
    }
    return true;
}

// KVPF: the agent copied the K/V views; re-read the rows this batch's SET_ROWS wrote, plus the mask row
#define MD_SR1(octx, it, j) ((octx)->md_tens + (it)->sr_i1[j])   // the SET_ROWS index tensor of the running batch, through the tensor table
static bool md_fa_kv_fixup(struct htp_fa_context * factx) {
    const struct htp_ops_context * octx = factx->octx;
    const struct htp_tensor * mask = octx->src[3];
    struct md_kv_item * it = factx->md_kv;
    unsigned int z = 0;
    if (atomic_compare_exchange_strong(&it->state, &z, 2u)) {
        return false;   // the agent never got to it: copy everything here (the agent will skip the item)
    }
    uint32_t spins = 0;
    uint64_t md_wd_200 = 0;
    while (atomic_load_explicit(&it->state, memory_order_acquire) != 1) { MD_WD(md_wd_200, 100200, 0);
        if (++spins > (64u << 20)) return false;
    }
    if (!md_fa_wait(it->kd) || !md_fa_wait(it->vd)) return false;

    // collect and validate the rows first (no DMA pushed on failure)
    struct { uint8_t * dst; uint64_t src; uint32_t bytes; } fx[32];
    uint32_t nfx = 0;
    for (uint32_t j = 0; j < it->n_sr; j++) {
        const struct htp_tensor * s0 = (octx)->md_tens + it->sr_i0[j];
        const struct htp_tensor * s1 = MD_SR1(octx, it, j);
        const struct htp_tensor * d  = (octx)->md_tens + it->sr_id[j];
        for (uint32_t i03 = 0; i03 < s0->ne[3]; i03++) {
            for (uint32_t i02 = 0; i02 < s0->ne[2]; i02++) {
                for (uint32_t i = 0; i < s0->ne[1]; i++) {
                    const uintptr_t a = (uintptr_t) (s1->data + (uint64_t) i * s1->nb[0] + (uint64_t) (i02 % s1->ne[1]) * s1->nb[1] +
                                                     (uint64_t) (i03 % s1->ne[2]) * s1->nb[2]);
                    const int64_t idx = s1->type == HTP_TYPE_I64 ? *(const int64_t *) a : (int64_t) *(const int32_t *) a;
                    if (idx < 0 || (uint64_t) idx >= d->ne[1]) continue;
                    const uint64_t row = d->data + (uint64_t) idx * d->nb[1] + (uint64_t) i02 * d->nb[2] + (uint64_t) i03 * d->nb[3];
                    const uint32_t rb  = d->nb[1];
                    uint8_t * dst = NULL;
                    if (row >= it->k_src && row + rb <= it->k_src + it->k_bytes) dst = factx->md_sk + (row - it->k_src);
                    else if (row >= it->v_src && row + rb <= it->v_src + it->v_bytes) dst = factx->md_sv + (row - it->v_src);
                    else if (row < it->k_src + it->k_bytes && it->k_src < row + rb) return false;   // partial overlap
                    else if (row < it->v_src + it->v_bytes && it->v_src < row + rb) return false;
                    if (!dst) continue;
                    if (nfx == 32) return false;
                    fx[nfx].dst = dst; fx[nfx].src = row; fx[nfx].bytes = rb; nfx++;
                }
            }
        }
    }
    dma_queue * q = octx->ctx->dma[0];
    dma_ring * r = q->ring0;
    uint32_t n = 0;
    if (mask) {
        const uint32_t mb = octx->src[1]->ne[1] * sizeof(__fp16);
        factx->md_desc[n++] = &r->desc[r->push_idx];
        dma_queue_push(q, dma_make_data(factx->md_sm, mask->data), mb, mb, mb, 1);
    }
    for (uint32_t i = 0; i < nfx && n < sizeof(factx->md_desc) / sizeof(factx->md_desc[0]); i++) {
        factx->md_desc[n++] = &r->desc[r->push_idx];
        dma_queue_push(q, dma_make_data(fx[i].dst, fx[i].src), fx[i].bytes, fx[i].bytes, fx[i].bytes, 1);
    }
    factx->md_n_desc = n;
    for (uint32_t i = 0; i < n; i++) md_fa_wait(factx->md_desc[i]);
    factx->md_all = true;
    atomic_store_explicit(&factx->md_ready, 1, memory_order_release);
    return true;
}

// Q35IDLE (HTP_IDLE_FAKVPF): take the K/V views the agent copied for this FA (KVPF item), then re-read the rows this step's
// SET_ROWS wrote into them (same validation as md_fa_kv_fixup); false = use the FA's own loads (the agent skips the item)
static bool md_hmx_kv_take(const struct htp_ops_context * octx, struct md_kv_item * it, uint8_t * sk, uint8_t * sv) {
    unsigned int z = 0;
    if (atomic_compare_exchange_strong(&it->state, &z, 2u)) return false;   // the agent never got to it
    uint32_t spins = 0;
    uint64_t md_wd_258 = 0;
    while (atomic_load_explicit(&it->state, memory_order_acquire) != 1) { MD_WD(md_wd_258, 100258, 0);
        if (++spins > (64u << 20)) return false;
    }
    if (!md_fa_wait(it->kd) || !md_fa_wait(it->vd)) return false;
    struct { uint8_t * dst; uint64_t src; uint32_t bytes; } fx[32];
    uint32_t nfx = 0;
    for (uint32_t j = 0; j < it->n_sr; j++) {
        const struct htp_tensor * s0 = (octx)->md_tens + it->sr_i0[j];
        const struct htp_tensor * s1 = MD_SR1(octx, it, j);
        const struct htp_tensor * d  = (octx)->md_tens + it->sr_id[j];
        for (uint32_t i03 = 0; i03 < s0->ne[3]; i03++) {
            for (uint32_t i02 = 0; i02 < s0->ne[2]; i02++) {
                for (uint32_t i = 0; i < s0->ne[1]; i++) {
                    const uintptr_t a = (uintptr_t) (s1->data + (uint64_t) i * s1->nb[0] + (uint64_t) (i02 % s1->ne[1]) * s1->nb[1] +
                                                     (uint64_t) (i03 % s1->ne[2]) * s1->nb[2]);
                    const int64_t idx = s1->type == HTP_TYPE_I64 ? *(const int64_t *) a : (int64_t) *(const int32_t *) a;
                    if (idx < 0 || (uint64_t) idx >= d->ne[1]) continue;
                    const uint64_t row = d->data + (uint64_t) idx * d->nb[1] + (uint64_t) i02 * d->nb[2] + (uint64_t) i03 * d->nb[3];
                    const uint32_t rb  = d->nb[1];
                    uint8_t * dst = NULL;
                    if (row >= it->k_src && row + rb <= it->k_src + it->k_bytes) dst = sk + (row - it->k_src);
                    else if (row >= it->v_src && row + rb <= it->v_src + it->v_bytes) dst = sv + (row - it->v_src);
                    else if (row < it->k_src + it->k_bytes && it->k_src < row + rb) return false;   // partial overlap
                    else if (row < it->v_src + it->v_bytes && it->v_src < row + rb) return false;
                    if (!dst) continue;
                    if (nfx == 32) return false;
                    fx[nfx].dst = dst; fx[nfx].src = row; fx[nfx].bytes = rb; nfx++;
                }
            }
        }
    }
    dma_queue * q = octx->ctx->dma[0];
    for (uint32_t i = 0; i < nfx; i++) dma_queue_push(q, dma_make_data(fx[i].dst, fx[i].src), fx[i].bytes, fx[i].bytes, fx[i].bytes, 1);
    for (uint32_t i = 0; i < nfx; i++) dma_queue_pop(q);
    return true;
}

// Q35KV (HTP_IDLE_HKVS): wait for the K and V records of every block of this FA (kind 1 plan p, records K0, V0, K1, V1, ...),
// then re-read the rows this step's SET_ROWS wrote into them (same rule as md_hmx_kv_take; the records may have been issued
// before those rows were written). false = the FA uses its own loads (md_pf_op_end drains the records).
static bool md_hmx_rec_take(const struct htp_ops_context * octx, const struct md_pf_plan * p, uint32_t nblk, uint8_t ** kb, uint8_t ** vb) {
    struct md_pf_state * pf = octx->ctx->pf;
    const struct md_kv_item * it = &pf->kvs[p->kvs];
    const uint32_t blk_bytes = 64u * p->kv_nb1;
    struct { uint8_t * dst; uint64_t src; uint32_t bytes; } fx[32];
    struct { uint32_t j, off; uint64_t src; uint32_t bytes; } fr[32];
    uint32_t nfx = 0;
    for (uint32_t j = 0; j < it->n_sr; j++) {   // validate first: no record is touched if the rows do not map
        const struct htp_tensor * s0 = (octx)->md_tens + it->sr_i0[j];
        const struct htp_tensor * s1 = MD_SR1(octx, it, j);
        const struct htp_tensor * d  = (octx)->md_tens + it->sr_id[j];
        for (uint32_t i03 = 0; i03 < s0->ne[3]; i03++) {
            for (uint32_t i02 = 0; i02 < s0->ne[2]; i02++) {
                for (uint32_t i = 0; i < s0->ne[1]; i++) {
                    const uintptr_t a = (uintptr_t) (s1->data + (uint64_t) i * s1->nb[0] + (uint64_t) (i02 % s1->ne[1]) * s1->nb[1] +
                                                     (uint64_t) (i03 % s1->ne[2]) * s1->nb[2]);
                    const int64_t idx = s1->type == HTP_TYPE_I64 ? *(const int64_t *) a : (int64_t) *(const int32_t *) a;
                    if (idx < 0 || (uint64_t) idx >= d->ne[1]) continue;
                    const uint64_t row = d->data + (uint64_t) idx * d->nb[1] + (uint64_t) i02 * d->nb[2] + (uint64_t) i03 * d->nb[3];
                    const uint32_t rb  = d->nb[1];
                    uint32_t kv = 2; uint64_t rel = 0;
                    if (row >= it->k_src && row + rb <= it->k_src + it->k_bytes) { kv = 0; rel = row - it->k_src; }
                    else if (row >= it->v_src && row + rb <= it->v_src + it->v_bytes) { kv = 1; rel = row - it->v_src; }
                    else if ((row < it->k_src + it->k_bytes && it->k_src < row + rb) || (row < it->v_src + it->v_bytes && it->v_src < row + rb)) return false;
                    if (kv == 2) continue;
                    const uint32_t blk = (uint32_t) (rel / blk_bytes), ro = (uint32_t) (rel - (uint64_t) blk * blk_bytes);
                    if (nfx == 32 || blk >= nblk || ro + rb > blk_bytes) return false;
                    fr[nfx].j = 2 * blk + kv; fr[nfx].off = ro; fr[nfx].src = row; fr[nfx].bytes = rb; nfx++;
                }
            }
        }
    }
    const uint32_t k0 = pf->tile_off + p->tile_base;
    for (uint32_t j = 0; j < 2 * nblk; j++) {
        uint8_t * r = md_pf_wait_tile(pf, k0 + j);
        if (!r) return false;   // agent error (reported)
        if (j & 1) vb[j >> 1] = r; else kb[j >> 1] = r;
    }
    for (uint32_t i = 0; i < nfx; i++) {
        fx[i].dst = ((fr[i].j & 1) ? vb[fr[i].j >> 1] : kb[fr[i].j >> 1]) + fr[i].off; fx[i].src = fr[i].src; fx[i].bytes = fr[i].bytes;
    }
    dma_queue * q = octx->ctx->dma[0];
    for (uint32_t i = 0; i < nfx; i++) dma_queue_push(q, dma_make_data(fx[i].dst, fx[i].src), fx[i].bytes, fx[i].bytes, fx[i].bytes, 1);
    for (uint32_t i = 0; i < nfx; i++) dma_queue_pop(q);
    return true;
}

MD_HOTZ
static void md_fa_issue(struct htp_fa_context * factx) {
    const struct htp_ops_context * octx = factx->octx;
    const struct htp_tensor * k = octx->src[1];
    const struct htp_tensor * v = octx->src[2];
    const struct htp_tensor * mask = octx->src[3];
    dma_queue * q = octx->ctx->dma[0];
    dma_ring * r = q->ring0;
    uint32_t n = 0;
    if (factx->md_ring) {   // memdec (KVS): the agent streams the K/V blocks; only the mask row here
        if (mask) {
            const uint32_t mb = k->ne[1] * sizeof(__fp16);
            factx->md_desc[n++] = &r->desc[r->push_idx];
            dma_queue_push(q, dma_make_data(factx->md_sm, mask->data), mb, mb, mb, 1);
        }
        factx->md_n_desc = n;
        if (factx->md_cur) {   // FACUR: the cached pass must not see the cell of the current token (its cache row is not trusted): -inf in the VTCM mask copy,
            md_fa_wait(factx->md_desc[0]);   // the original value is applied by the final one-row block. Published to the other threads by md_ready.
            __fp16 * mr = (__fp16 *) factx->md_sm;
            factx->md_cur_m = md_h2f(((const uint16_t *) mr)[factx->md_cur_idx]);
            ((uint16_t *) mr)[factx->md_cur_idx] = 0xFC00;
        }
        atomic_store_explicit(&factx->md_ready, 1, memory_order_release);
        return;
    }
    if (factx->md_kv && md_fa_kv_fixup(factx)) {
        return;   // (a failed fix-up pushes nothing: fall through and copy the views here)
    }
    if (mask) {
        const uint32_t mb = k->ne[1] * sizeof(__fp16);
        factx->md_desc[n++] = &r->desc[r->push_idx];
        dma_queue_push(q, dma_make_data(factx->md_sm, mask->data), mb, mb, mb, 1);
    }
    for (uint32_t ib = 0; ib < factx->n_blocks; ib++) {
        const uint32_t ic = ib * FLASH_ATTN_BLOCK_SIZE;
        const uint32_t rows = MIN(FLASH_ATTN_BLOCK_SIZE, k->ne[1] - ic);
        const uint32_t kb = rows * k->nb[1], vb = rows * v->nb[1];
        factx->md_desc[n++] = &r->desc[r->push_idx];
        dma_queue_push(q, dma_make_data(factx->md_sk + (size_t) ic * k->nb[1], k->data + (uint64_t) ic * k->nb[1]), kb, kb, kb, 1);
        factx->md_desc[n++] = &r->desc[r->push_idx];
        dma_queue_push(q, dma_make_data(factx->md_sv + (size_t) ic * v->nb[1], v->data + (uint64_t) ic * v->nb[1]), vb, vb, vb, 1);
    }
    factx->md_n_desc = n;
    atomic_store_explicit(&factx->md_ready, 1, memory_order_release);
}

// memdec (HTP_MD2_FAKV): issue the mask row and the K/V blocks of a FASH decode FA on the DMA agent's chain (agent
// thread only: from its idle hook, or from its own FA job). They queue behind the weight tiles already in flight and
// ahead of every weight tile issued later, i.e. in need order on one chain.
MD_HOTZ
void md_fa_agent_issue(void * fxv) {
    struct htp_fa_context * factx = (struct htp_fa_context *) fxv;
    unsigned int z = 1;
    if (!atomic_compare_exchange_strong(&factx->md_kv_state, &z, 2u)) return;
    const struct htp_ops_context * octx = factx->octx;
    struct htp_context * ctx = octx->ctx;
    struct md_pf_state * pf = ctx->pf;
    const struct htp_tensor * k = octx->src[1];
    const struct htp_tensor * v = octx->src[2];
    const struct htp_tensor * mask = octx->src[3];
    dma_ring * kr  = pf->kq->ring0;
    dma_ring * own = ctx->dma[pf->agent_id]->ring0;
    const uint32_t need = (mask ? 1 : 0) + 2 * factx->n_blocks;
    const uint32_t used = (kr->push_idx - kr->pop_idx) & kr->idx_mask;
    if (used + need >= kr->idx_mask) {
        atomic_store_explicit(&factx->md_kv_state, 4u, memory_order_release);
        return;
    }
    uint32_t n = 0;
    kr->tail = own->tail;
    if (mask) {
        const uint32_t mb = k->ne[1] * sizeof(__fp16);
        factx->md_desc[n++] = &kr->desc[kr->push_idx];
        dma_ring_push_single_2d(kr, dma_make_data(factx->md_sm, mask->data), mb, mb, mb, 1);
    }
    for (uint32_t ib = 0; ib < factx->n_blocks; ib++) {
        const uint32_t ic = ib * FLASH_ATTN_BLOCK_SIZE;
        const uint32_t rows = MIN(FLASH_ATTN_BLOCK_SIZE, k->ne[1] - ic);
        const uint32_t kb = rows * k->nb[1], vb = rows * v->nb[1];
        factx->md_desc[n++] = &kr->desc[kr->push_idx];
        dma_ring_push_single_2d(kr, dma_make_data(factx->md_sk + (size_t) ic * k->nb[1], k->data + (uint64_t) ic * k->nb[1]), kb, kb, kb, 1);
        factx->md_desc[n++] = &kr->desc[kr->push_idx];
        dma_ring_push_single_2d(kr, dma_make_data(factx->md_sv + (size_t) ic * v->nb[1], v->data + (uint64_t) ic * v->nb[1]), vb, vb, vb, 1);
    }
    own->tail = kr->tail;
    factx->md_n_desc = 0;   // nothing queued on dma[0]; the agent retires its ring
    atomic_store_explicit(&factx->md_kv_state, 3u, memory_order_release);
}

struct hmx_fa_context {
    const struct htp_ops_context * octx;
    int32_t      md_cp;     // SD item 4: current position p (its row is built from the SET_ROWS slot, rows above p are zero), -1 = stock K/V DMAs
    uint8_t *    kvr_k;     // Q35IDLE (HTP_IDLE_FAKVR): resident K / V rows in VTCM (full rows, all K/V heads), NULL = stock DMAs
    uint8_t *    kvr_v;
    uint32_t     kvr_head0; // K/V head whose pass loads the resident rows (the first pass); later passes push dummy DMAs
    bool         kvb;       // Q35KV (HTP_IDLE_HKVS): the resident rows of block b are the agent's records kvb_k[b] / kvb_v[b]
    uint8_t *    kvb_k[16];
    uint8_t *    kvb_v[16];
    uint8_t *    kvp;       // Q35IDLE (HTP_IDLE_FAPREP): HMX tiles of every (K/V head, block) prepared once per op, NULL = per block
    size_t       kvp_kt, kvp_vt;   // bytes of one K / V tile set (one block)
    const struct htp_tensor *      sinks;  // attention sinks (src[4]), NULL if absent
    const struct htp_tensor *      k;
    const struct htp_tensor *      v;
    bool         pipeline;  // true when n_kv_blocks >= FA_MIN_KV_BLOCKS && n_threads >= 2
    uint32_t     n_threads;

    // Op parameters
    __fp16       scale;
    float        max_bias;
    bool         has_softcap;
    __fp16       logit_softcap;
    uint32_t     n_head_log2;
    float        m0, m1;

    // Dimensions
    uint32_t     DK, DV;
    uint32_t     DK_pad, DV_pad;  // head_dim rounded up to 64 for HMX tiling
    uint32_t     n_kv;        // kv_len
    uint32_t     n_kv_heads;  // number of KV heads
    uint32_t     n_heads;     // number of Q heads
    uint32_t     G;           // GQA factor = n_heads / n_kv_heads
    struct fastdiv_values div_G;
    struct fastdiv_values src3_div2;
    struct fastdiv_values src3_div3;
    uint32_t     n_kv_blocks;
    uint32_t     neq1;        // Q token count

    // Types
    bool         is_q_fp32;
    bool         is_dst_fp32;

    // Dynamic block sizes
    uint32_t     Br;    // Q tokens per block (before GQA expansion)
    uint32_t     Bc;
    uint32_t     g_br;  // hex_align_up(G * Br, 32) - actual tile row dim

    // VTCM buffers (allocated by vtcm_seq_alloc)
    __fp16 *     vtcm_q_dma;           // Q DMA fetch buffer
    __fp16 *     vtcm_q_tiles;         // Q tile format [g_br, D]
    __fp16 *     vtcm_o_tiles[2];      // O ping-pong [g_br, D]
    __fp16 *     vtcm_k_fp16[2];       // K DMA double-buffer [Bc, D]
    __fp16 *     vtcm_v_fp16[2];       // V DMA double-buffer [Bc, D]
    __fp16 *     vtcm_k_tiles[2];      // K tiles (transposed, double-buffered)
    __fp16 *     vtcm_v_tiles[2];      // V tiles (column-major, double-buffered)
    __fp16 *     vtcm_s_tiles[2];      // S = QK^T [g_br, Bc] (double-buffered)
    __fp16 *     vtcm_p_tiles[2];      // P = softmax(S) [g_br, Bc]
    __fp16 *     vtcm_d_tiles[2];      // Diagonal rescale, g_br/32 packed diagonal tiles (double-buffered)
    __fp16 *     vtcm_d_inv_l;         // Diagonal rescale (1/l), same packed layout
    HVX_Vector * vtcm_m_vec;           // Row max [g_br]
    HVX_Vector * vtcm_l_vec;           // Row sum [g_br]
    HVX_Vector * vtcm_s_rowmax;        // Softmax intermediate [g_br]
    HVX_Vector * vtcm_p_rowsum;        // Softmax intermediate [g_br]
    HVX_Vector * vtcm_row_bufs;        // Per-thread softmax row scratch [n_threads][2][Bc/64]
    uint8_t *    vtcm_hmx_scales_id;   // HMX output scales (identity)
    uint8_t *    vtcm_hmx_scales_qk;   // HMX output scales (qk_scale)
    __fp16 *     vtcm_mask_buf;        // VTCM mask buffer [Br * m_line], DMA'd per KV block
    __fp16 *     vtcm_slopes;          // ALiBi slopes [g_br]
    float *      vtcm_sinks;           // Attention sinks
    size_t       row_buf_stride;       // HVX vectors per row buffer (Bc/64)
    size_t       mask_buf_row_stride;  // elements (__fp16) per row in mask buffer
    size_t       q_tile_bytes;
    size_t       o_tile_bytes;
    size_t       col_vec_bytes;
    size_t       d_tile_bytes;
    bool         mask_broadcast;       // true when mask->ne[2] == 1 (head-independent, single 2D DMA)
    dma_cache_fa m_cache;
};

// memdec (HTP_MD_FAG2): decode GQA pair. Two query heads that share one K/V head are processed in one pass over
// the K and V rows of a block: every K/V vector is loaded (and V shuffled) once for both heads and the two heads'
// independent accumulation chains are interleaved. Per head every operation, operand and accumulation order is
// exactly that of hvx_dot_f16_f16_aa_rx4/_rx32 and of the DV == 128 V loop, so the results are bit-identical.
static inline void md_dot_f16_f16_aa_rx4_g2(const void * restrict y0, const void * restrict y1,
                                            const uint8_t * restrict x, const size_t stride_x,
                                            const size_t nvec, const size_t nloe,
                                            HVX_Vector * out0, HVX_Vector * out1) {
    const HVX_Vector * restrict vx0 = (const HVX_Vector * restrict) x;
    const HVX_Vector * restrict vx1 = (const HVX_Vector * restrict) (x + stride_x);
    const HVX_Vector * restrict vx2 = (const HVX_Vector * restrict) (x + stride_x * 2);
    const HVX_Vector * restrict vx3 = (const HVX_Vector * restrict) (x + stride_x * 3);
    const HVX_Vector * restrict va  = (const HVX_Vector * restrict) y0;
    const HVX_Vector * restrict vb  = (const HVX_Vector * restrict) y1;

    HVX_VectorPair a0 = Q6_W_vcombine_VV(Q6_V_vsplat_R(0), Q6_V_vsplat_R(0)), a1 = a0, a2 = a0, a3 = a0;
    HVX_VectorPair b0 = a0, b1 = a0, b2 = a0, b3 = a0;

    uint32_t i = 0;
    for (i = 0; i < nvec; i++) {
        const HVX_Vector ya = va[i], yb = vb[i];
        const HVX_Vector x0 = vx0[i], x1 = vx1[i], x2 = vx2[i], x3 = vx3[i];
        a0 = hvx_vec_mpyacc_f32_f16(a0, x0, ya);
        b0 = hvx_vec_mpyacc_f32_f16(b0, x0, yb);
        a1 = hvx_vec_mpyacc_f32_f16(a1, x1, ya);
        b1 = hvx_vec_mpyacc_f32_f16(b1, x1, yb);
        a2 = hvx_vec_mpyacc_f32_f16(a2, x2, ya);
        b2 = hvx_vec_mpyacc_f32_f16(b2, x2, yb);
        a3 = hvx_vec_mpyacc_f32_f16(a3, x3, ya);
        b3 = hvx_vec_mpyacc_f32_f16(b3, x3, yb);
    }
    if (nloe) {
        HVX_VectorPred bmask = Q6_Q_vsetq_R(nloe * 2);
        const HVX_Vector ya = Q6_V_vand_QV(bmask, va[i]);
        const HVX_Vector yb = Q6_V_vand_QV(bmask, vb[i]);
        const HVX_Vector x0 = Q6_V_vand_QV(bmask, vx0[i]);
        const HVX_Vector x1 = Q6_V_vand_QV(bmask, vx1[i]);
        const HVX_Vector x2 = Q6_V_vand_QV(bmask, vx2[i]);
        const HVX_Vector x3 = Q6_V_vand_QV(bmask, vx3[i]);
        a0 = hvx_vec_mpyacc_f32_f16(a0, x0, ya);
        b0 = hvx_vec_mpyacc_f32_f16(b0, x0, yb);
        a1 = hvx_vec_mpyacc_f32_f16(a1, x1, ya);
        b1 = hvx_vec_mpyacc_f32_f16(b1, x1, yb);
        a2 = hvx_vec_mpyacc_f32_f16(a2, x2, ya);
        b2 = hvx_vec_mpyacc_f32_f16(b2, x2, yb);
        a3 = hvx_vec_mpyacc_f32_f16(a3, x3, ya);
        b3 = hvx_vec_mpyacc_f32_f16(b3, x3, yb);
    }
    HVX_Vector_x4 ra = { .v = { HVX_OP_ADD_F32(Q6_V_lo_W(a0), Q6_V_hi_W(a0)), HVX_OP_ADD_F32(Q6_V_lo_W(a1), Q6_V_hi_W(a1)),
                                HVX_OP_ADD_F32(Q6_V_lo_W(a2), Q6_V_hi_W(a2)), HVX_OP_ADD_F32(Q6_V_lo_W(a3), Q6_V_hi_W(a3)) } };
    HVX_Vector_x4 rb = { .v = { HVX_OP_ADD_F32(Q6_V_lo_W(b0), Q6_V_hi_W(b0)), HVX_OP_ADD_F32(Q6_V_lo_W(b1), Q6_V_hi_W(b1)),
                                HVX_OP_ADD_F32(Q6_V_lo_W(b2), Q6_V_hi_W(b2)), HVX_OP_ADD_F32(Q6_V_lo_W(b3), Q6_V_hi_W(b3)) } };
    *out0 = hvx_vec_reduce_sum_f32x4(ra);
    *out1 = hvx_vec_reduce_sum_f32x4(rb);
}

static inline void md_dot_f16_f16_aa_rx32_g2(const void * restrict y0, const void * restrict y1,
                                             const uint8_t * restrict x, const size_t stride_x, const size_t n, float s,
                                             HVX_Vector * out0, HVX_Vector * out1) {
    const size_t nvec = n / VLEN_FP16;
    const size_t nloe = n % VLEN_FP16;
    HVX_Vector sa = Q6_V_vzero(), sb = Q6_V_vzero();
    const size_t stride_x_4 = stride_x * 4;
    for (uint32_t j = 0; j < VLEN_FP32; j += 4) {
        HVX_Vector ta, tb;
        md_dot_f16_f16_aa_rx4_g2(y0, y1, x, stride_x, nvec, nloe, &ta, &tb);
        HVX_VectorPred pred = Q6_Q_vsetq_R(j * SIZEOF_FP32);
        sa = Q6_V_vmux_QVV(pred, sa, ta);
        sb = Q6_V_vmux_QVV(pred, sb, tb);
        x += stride_x_4;
    }
    const HVX_Vector vs = hvx_vec_splat_f32(s);
    *out0 = HVX_OP_MUL_F32(vs, sa);
    *out1 = HVX_OP_MUL_F32(vs, sb);
}

// ---------------------------------------------------------------------------------------------------------------
// memdec (HTP_MD2_FABO): decode FA on the shared (FASH) K/V copy with the block loop OUTSIDE the head-group loop.
// The original loop finishes all blocks of one head group before the next group starts, so a thread that owns a GQA
// pair and a single head waits for the K/V DMA during the pair and then runs the single head from VTCM afterwards.
// Here every block is consumed by all groups of the thread as soon as it arrives. Per head, every operation, operand
// and accumulation order is unchanged (the per-block bodies below are copies of the pair (FAG2) and single-head
// bodies of flash_attn_ext_f16_thread), so the results are bit-identical; only the interleaving across heads differs.
// (HTP_MD2_FAQK2): the single-head QK computes the two 32-row halves of a block in one interleaved pass
// (md_dot_f16_f16_aa_rx32x2: per row exactly the ops of hvx_dot_f16_f16_aa_rx4 / _rx32).

static inline void md_dot_f16_f16_aa_rx32x2(const void * restrict y, const uint8_t * restrict x, const size_t stride_x,
                                            const size_t n, float s, HVX_Vector * out0, HVX_Vector * out1) {
    const size_t nvec = n / VLEN_FP16;
    const size_t nloe = n % VLEN_FP16;
    HVX_Vector sa = Q6_V_vzero(), sb = Q6_V_vzero();
    const size_t stride_x_4 = stride_x * 4;
    const uint8_t * xa = x;
    const uint8_t * xb = x + 32 * stride_x;
    for (uint32_t j = 0; j < VLEN_FP32; j += 4) {
        const HVX_Vector ta = hvx_dot_f16_f16_aa_rx4(y, xa, stride_x, nvec, nloe);
        const HVX_Vector tb = hvx_dot_f16_f16_aa_rx4(y, xb, stride_x, nvec, nloe);
        HVX_VectorPred pred = Q6_Q_vsetq_R(j * SIZEOF_FP32);
        sa = Q6_V_vmux_QVV(pred, sa, ta);
        sb = Q6_V_vmux_QVV(pred, sb, tb);
        xa += stride_x_4;
        xb += stride_x_4;
    }
    const HVX_Vector vs = hvx_vec_splat_f32(s);
    *out0 = HVX_OP_MUL_F32(vs, sa);
    *out1 = HVX_OP_MUL_F32(vs, sb);
}

atomic_uint md_kvl_pv_dbg[4];   // KVL debug: [0] PV calls compared, [1] accumulator lanes that differ bitwise from the default body, [2] bits of the largest |diff|
atomic_uint md_fa_dbg[8];   // debug (HTP_MD2_FADBG): mismatches, first (ib|ith|field), values, checked blocks

struct md_fa_bo_head {
    uint8_t *  q;
    float *    vkq;
    uint32_t   head;
};

// one block for a GQA pair (copy of the md_g2 && G_local == 2 body)
static __attribute__((noinline)) void md_fa_bo_pair(const struct htp_fa_context * factx, struct htp_thread_trace * tr, uint32_t ir,
                                 const struct md_fa_bo_head * h, HVX_Vector * S_vec, HVX_Vector * M_vec, const HVX_Vector * slope_vecs,
                                 const uint8_t * k_base, const uint8_t * v_base, const __fp16 * m_base, bool mask,
                                 uint32_t current_block_size, size_t k_rs, size_t v_rs, uint32_t DK) {
    const HVX_Vector v_neg_inf = Q6_Vh_vsplat_R(0xfbff);
    const HVX_Vector vinf      = Q6_Vh_vsplat_R(0xFC00);
    const HVX_Vector vmin      = Q6_Vh_vsplat_R(0xFBFF);
    const HVX_Vector v_log2e   = hvx_vec_splat_f16(EXP_LOG2E_F);
    const uint32_t stride_v2   = v_rs * 2;

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_QK, ir);
    HVX_Vector scores_g[2] = { Q6_V_vzero(), Q6_V_vzero() };
    if (current_block_size > 0) {
        HVX_Vector s00, s10, s01 = Q6_V_vzero(), s11 = Q6_V_vzero();
        md_dot_f16_f16_aa_rx32_g2(h[0].q, h[1].q, k_base, k_rs, DK, factx->scale, &s00, &s10);
        if (current_block_size > 32) {
            md_dot_f16_f16_aa_rx32_g2(h[0].q, h[1].q, k_base + 32 * k_rs, k_rs, DK, factx->scale, &s01, &s11);
        }
        scores_g[0] = hvx_vec_f32_to_f16(s00, s01);
        scores_g[1] = hvx_vec_f32_to_f16(s10, s11);
    }
    HVX_VectorPred q_tail_keep = Q6_Q_vsetq2_R(current_block_size * sizeof(__fp16));
    HVX_Vector v_max_g[2];
    for (uint32_t g = 0; g < 2; ++g) {
        HVX_Vector scores_f16 = scores_g[g];
        if (mask) {
            HVX_Vector m_vals_f16 = *(const HVX_UVector *) m_base;
            HVX_VectorPred is_inf = Q6_Q_vcmp_eq_VhVh(m_vals_f16, vinf);
            m_vals_f16 = Q6_V_vmux_QVV(is_inf, vmin, m_vals_f16);

            HVX_Vector m_scaled = hvx_vec_mul_f16_f16(m_vals_f16, slope_vecs[g]);
            scores_f16 = Q6_V_vmux_QVV(q_tail_keep, hvx_vec_add_f16_f16(scores_f16, m_scaled), v_neg_inf);
        } else {
            scores_f16 = Q6_V_vmux_QVV(q_tail_keep, scores_f16, v_neg_inf);
        }
        scores_g[g] = scores_f16;
        HVX_Vector v_max_f16 = hvx_vec_reduce_max_f16(scores_f16);
        v_max_g[g] = Q6_V_lo_W(hvx_vec_f16_to_f32(v_max_f16));
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_QK, ir);

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_SFM, ir);
    HVX_Vector P_g[2], ms_g[2];
    for (uint32_t g = 0; g < 2; ++g) {
        const HVX_Vector scores_f16 = scores_g[g];
        HVX_Vector M_new_vec = Q6_Vsf_vmax_VsfVsf(v_max_g[g], M_vec[g]);
        HVX_Vector diff_vec  = HVX_OP_SUB_F32(M_vec[g], M_new_vec);

        HVX_Vector diff_f16   = hvx_vec_f32_to_f16(diff_vec, diff_vec);
        HVX_Vector diff_base2 = hvx_vec_mul_f16_f16(diff_f16, v_log2e);
        HVX_Vector ms_f16     = hvx_vec_exp2_f16(diff_base2);
        HVX_Vector ms_vec     = Q6_V_lo_W(hvx_vec_f16_to_f32(ms_f16));

        M_vec[g] = M_new_vec;

        HVX_Vector v_m_vec_f16 = hvx_vec_f32_to_f16(M_vec[g], M_vec[g]);
        HVX_Vector v_s_minus_m = Q6_Vqf16_vsub_VhfVhf(scores_f16, v_m_vec_f16);
        HVX_Vector v_s_minus_m_base2 = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vqf16(v_s_minus_m), v_log2e);

        HVX_Vector P = hvx_vec_exp2_f16(v_s_minus_m_base2);
        P = Q6_V_vmux_QVV(q_tail_keep, P, Q6_V_vzero());

        HVX_VectorPair P_pair = hvx_vec_f16_to_f32(P);
        HVX_Vector P0 = Q6_V_lo_W(P_pair);
        HVX_Vector P1 = Q6_V_hi_W(P_pair);
        HVX_Vector p_sum_vec = hvx_vec_reduce_sum_f32(HVX_OP_ADD_F32(P0, P1));

        S_vec[g] = HVX_OP_ADD_F32(HVX_OP_MUL_F32(S_vec[g], ms_vec), p_sum_vec);
        P_g[g]  = P;
        ms_g[g] = ms_vec;
    }
    {
        HVX_VectorPair a0 = ((const HVX_VectorPair *) h[0].vkq)[0];
        HVX_VectorPair a1 = ((const HVX_VectorPair *) h[0].vkq)[1];
        HVX_VectorPair b0 = ((const HVX_VectorPair *) h[1].vkq)[0];
        HVX_VectorPair b1 = ((const HVX_VectorPair *) h[1].vkq)[1];
        a0 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(a0), ms_g[0]), HVX_OP_MUL_F32(Q6_V_lo_W(a0), ms_g[0]));
        a1 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(a1), ms_g[0]), HVX_OP_MUL_F32(Q6_V_lo_W(a1), ms_g[0]));
        b0 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(b0), ms_g[1]), HVX_OP_MUL_F32(Q6_V_lo_W(b0), ms_g[1]));
        b1 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(b1), ms_g[1]), HVX_OP_MUL_F32(Q6_V_lo_W(b1), ms_g[1]));
        const uint8_t * v_ptr = v_base;
        const HVX_Vector PA = P_g[0], PB = P_g[1];
        for (uint32_t j = 0; j < current_block_size; j += 2) {
            const HVX_Vector SA0 = hvx_vec_repl_f16(Q6_V_vror_VR(PA, j * 2));
            const HVX_Vector SB0 = hvx_vec_repl_f16(Q6_V_vror_VR(PB, j * 2));
            const HVX_Vector * vx0 = (const HVX_Vector *) v_ptr;
            const HVX_Vector x00 = Q6_Vh_vshuff_Vh(vx0[0]);
            const HVX_Vector x01 = Q6_Vh_vshuff_Vh(vx0[1]);
            if (j + 1 == current_block_size) {
                a0 = hvx_vec_mpyacc_f32_f16(a0, x00, SA0);
                a1 = hvx_vec_mpyacc_f32_f16(a1, x01, SA0);
                b0 = hvx_vec_mpyacc_f32_f16(b0, x00, SB0);
                b1 = hvx_vec_mpyacc_f32_f16(b1, x01, SB0);
                break;
            }
            const HVX_Vector SA1 = hvx_vec_repl_f16(Q6_V_vror_VR(PA, (j + 1) * 2));
            const HVX_Vector SB1 = hvx_vec_repl_f16(Q6_V_vror_VR(PB, (j + 1) * 2));
            const HVX_Vector * vx1 = (const HVX_Vector *) (v_ptr + v_rs);
            const HVX_Vector x10 = Q6_Vh_vshuff_Vh(vx1[0]);
            const HVX_Vector x11 = Q6_Vh_vshuff_Vh(vx1[1]);
            a0 = hvx_vec_mpyacc_f32_f16(a0, x00, SA0);
            b0 = hvx_vec_mpyacc_f32_f16(b0, x00, SB0);
            a0 = hvx_vec_mpyacc_f32_f16(a0, x10, SA1);
            b0 = hvx_vec_mpyacc_f32_f16(b0, x10, SB1);
            a1 = hvx_vec_mpyacc_f32_f16(a1, x01, SA0);
            b1 = hvx_vec_mpyacc_f32_f16(b1, x01, SB0);
            a1 = hvx_vec_mpyacc_f32_f16(a1, x11, SA1);
            b1 = hvx_vec_mpyacc_f32_f16(b1, x11, SB1);
            v_ptr += stride_v2;
        }
        ((HVX_VectorPair *) h[0].vkq)[0] = a0;
        ((HVX_VectorPair *) h[0].vkq)[1] = a1;
        ((HVX_VectorPair *) h[1].vkq)[0] = b0;
        ((HVX_VectorPair *) h[1].vkq)[1] = b1;
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_SFM, ir);
}

// one block for one head (copy of the per-g body of the single-head path)
static __attribute__((noinline)) void md_fa_bo_single(const struct htp_fa_context * factx, struct htp_thread_trace * tr, uint32_t head_ir,
                                   const struct md_fa_bo_head * h, HVX_Vector * S_vec, HVX_Vector * M_vec, const HVX_Vector slope_vec,
                                   const uint8_t * k_base, const uint8_t * v_base, const __fp16 * m_base, bool mask,
                                   uint32_t current_block_size, size_t k_rs, size_t v_rs, uint32_t DK, uint32_t DV, bool qk2) {
    const HVX_Vector v_neg_inf = Q6_Vh_vsplat_R(0xfbff);
    const bool has_softcap     = factx->has_softcap;
    const HVX_Vector v_cap     = has_softcap ? hvx_vec_splat_f16(factx->logit_softcap) : Q6_V_vzero();
    const HVX_Vector vinf      = Q6_Vh_vsplat_R(0xFC00);
    const HVX_Vector vmin      = Q6_Vh_vsplat_R(0xFBFF);
    const HVX_Vector v_log2e   = hvx_vec_splat_f16(EXP_LOG2E_F);
    const uint32_t stride_v2   = v_rs * 2;
    uint8_t * q_ptr_vtcm = h->q;
    float * VKQ32 = h->vkq;

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_QK, head_ir);

    HVX_Vector scores_f16 = Q6_V_vzero();
    if (current_block_size > 0) {
        HVX_Vector scores0, scores1;
        if (qk2 && current_block_size > 32) {
            md_dot_f16_f16_aa_rx32x2(q_ptr_vtcm, k_base, k_rs, DK, factx->scale, &scores0, &scores1);
        } else {
            scores0 = hvx_dot_f16_f16_aa_rx32(q_ptr_vtcm, k_base, k_rs, DK, factx->scale);
            scores1 = (current_block_size > 32) ? hvx_dot_f16_f16_aa_rx32(q_ptr_vtcm, k_base + 32 * k_rs, k_rs, DK, factx->scale) : Q6_V_vzero();
        }
        scores_f16 = hvx_vec_f32_to_f16(scores0, scores1);
    }

    if (has_softcap) {
        scores_f16 = hvx_vec_tanh_f16(scores_f16);
        scores_f16 = hvx_vec_mul_f16_f16(scores_f16, v_cap);
    }

    HVX_VectorPred q_tail_keep = Q6_Q_vsetq2_R(current_block_size * sizeof(__fp16));

    if (mask) {
        HVX_Vector m_vals_f16 = *(const HVX_UVector *) m_base;
        HVX_VectorPred is_inf = Q6_Q_vcmp_eq_VhVh(m_vals_f16, vinf);
        m_vals_f16 = Q6_V_vmux_QVV(is_inf, vmin, m_vals_f16);

        HVX_Vector m_scaled = hvx_vec_mul_f16_f16(m_vals_f16, slope_vec);
        scores_f16 = Q6_V_vmux_QVV(q_tail_keep, hvx_vec_add_f16_f16(scores_f16, m_scaled), v_neg_inf);
    } else {
        scores_f16 = Q6_V_vmux_QVV(q_tail_keep, scores_f16, v_neg_inf);
    }

    HVX_Vector v_max_f16 = hvx_vec_reduce_max_f16(scores_f16);
    HVX_Vector v_max     = Q6_V_lo_W(hvx_vec_f16_to_f32(v_max_f16));
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_QK, head_ir);

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_SFM, head_ir);
    {
        HVX_Vector M_new_vec = Q6_Vsf_vmax_VsfVsf(v_max, *M_vec);
        HVX_Vector diff_vec  = HVX_OP_SUB_F32(*M_vec, M_new_vec);

        HVX_Vector diff_f16   = hvx_vec_f32_to_f16(diff_vec, diff_vec);
        HVX_Vector diff_base2 = hvx_vec_mul_f16_f16(diff_f16, v_log2e);
        HVX_Vector ms_f16     = hvx_vec_exp2_f16(diff_base2);
        HVX_Vector ms_vec     = Q6_V_lo_W(hvx_vec_f16_to_f32(ms_f16));

        *M_vec = M_new_vec;

        HVX_Vector v_m_vec_f16 = hvx_vec_f32_to_f16(*M_vec, *M_vec);
        HVX_Vector v_s_minus_m = Q6_Vqf16_vsub_VhfVhf(scores_f16, v_m_vec_f16);
        HVX_Vector v_s_minus_m_base2 = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vqf16(v_s_minus_m), v_log2e);

        HVX_Vector P = hvx_vec_exp2_f16(v_s_minus_m_base2);
        P = Q6_V_vmux_QVV(q_tail_keep, P, Q6_V_vzero());

        HVX_VectorPair P_pair = hvx_vec_f16_to_f32(P);
        HVX_Vector P0 = Q6_V_lo_W(P_pair);
        HVX_Vector P1 = Q6_V_hi_W(P_pair);
        HVX_Vector p_sum_vec = hvx_vec_reduce_sum_f32(HVX_OP_ADD_F32(P0, P1));

        *S_vec = HVX_OP_ADD_F32(HVX_OP_MUL_F32(*S_vec, ms_vec), p_sum_vec);

        const uint8_t * v_ptr = v_base;

        if (DV == 64) {
            HVX_VectorPair vkq0 = *((const HVX_VectorPair *) VKQ32);
            vkq0 = Q6_W_vcombine_VV(
                HVX_OP_MUL_F32(Q6_V_hi_W(vkq0), ms_vec),
                HVX_OP_MUL_F32(Q6_V_lo_W(vkq0), ms_vec)
            );

            for (uint32_t j = 0; j < current_block_size; j += 2) {
                HVX_Vector S0 = hvx_vec_repl_f16(Q6_V_vror_VR(P, j * 2));
                const HVX_Vector * vx0 = (const HVX_Vector *) v_ptr;
                if (j + 1 == current_block_size) {
                    vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx0[0]), S0);
                    break;
                }

                HVX_Vector S1 = hvx_vec_repl_f16(Q6_V_vror_VR(P, (j + 1) * 2));
                const HVX_Vector * vx1 = (const HVX_Vector *) (v_ptr + v_rs);
                vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx0[0]), S0);
                vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx1[0]), S1);
                v_ptr += stride_v2;
            }

            *((HVX_VectorPair *) VKQ32) = vkq0;
        } else if (DV == 128) {
            HVX_VectorPair vkq0 = ((const HVX_VectorPair *) VKQ32)[0];
            HVX_VectorPair vkq1 = ((const HVX_VectorPair *) VKQ32)[1];
            vkq0 = Q6_W_vcombine_VV(
                HVX_OP_MUL_F32(Q6_V_hi_W(vkq0), ms_vec),
                HVX_OP_MUL_F32(Q6_V_lo_W(vkq0), ms_vec)
            );
            vkq1 = Q6_W_vcombine_VV(
                HVX_OP_MUL_F32(Q6_V_hi_W(vkq1), ms_vec),
                HVX_OP_MUL_F32(Q6_V_lo_W(vkq1), ms_vec)
            );

            for (uint32_t j = 0; j < current_block_size; j += 2) {
                HVX_Vector S0 = hvx_vec_repl_f16(Q6_V_vror_VR(P, j * 2));
                const HVX_Vector * vx0 = (const HVX_Vector *) v_ptr;
                if (j + 1 == current_block_size) {
                    vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx0[0]), S0);
                    vkq1 = hvx_vec_mpyacc_f32_f16(vkq1, Q6_Vh_vshuff_Vh(vx0[1]), S0);
                    break;
                }

                HVX_Vector S1 = hvx_vec_repl_f16(Q6_V_vror_VR(P, (j + 1) * 2));
                const HVX_Vector * vx1 = (const HVX_Vector *) (v_ptr + v_rs);
                vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx0[0]), S0);
                vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx1[0]), S1);
                vkq1 = hvx_vec_mpyacc_f32_f16(vkq1, Q6_Vh_vshuff_Vh(vx0[1]), S0);
                vkq1 = hvx_vec_mpyacc_f32_f16(vkq1, Q6_Vh_vshuff_Vh(vx1[1]), S1);
                v_ptr += stride_v2;
            }

            ((HVX_VectorPair *) VKQ32)[0] = vkq0;
            ((HVX_VectorPair *) VKQ32)[1] = vkq1;
        } else {
            hvx_scale_vec_f32_aa((uint8_t *) VKQ32, (const uint8_t *) VKQ32, DV, ms_vec);

            for (uint32_t j = 0; j < current_block_size; j += 2) {
                if (j + 1 == current_block_size) {
                    HVX_Vector S0 = hvx_vec_repl_f16(Q6_V_vror_VR(P, j * 2));
                    hvx_mad_f32_f16_aa_vec(VKQ32, v_ptr, S0, DV);
                    break;
                }

                HVX_Vector S0 = hvx_vec_repl_f16(Q6_V_vror_VR(P, j * 2));
                HVX_Vector S1 = hvx_vec_repl_f16(Q6_V_vror_VR(P, (j + 1) * 2));

                hvx_mad_f32_f16_aa_rx2_vec(VKQ32, v_ptr, v_ptr + v_rs, S0, S1, DV);
                v_ptr += stride_v2;
            }
        }
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_SFM, head_ir);
}


// (HTP_MD2_FABOS2): one block for the two heads of a GQA pair = two copies of the md_fa_bo_single statements (per head
// the same operations on the same operands in the same order); the shared V row shuffles and K/V loads may be CSE'd.
// DV == 128, no softcap. Bit identity with md_fa_bo_single must be checked with MDHASH.
static __attribute__((noinline)) void md_fa_bo_single2(const struct htp_fa_context * factx, struct htp_thread_trace * tr, uint32_t head_ir,
                                   const struct md_fa_bo_head * ha, const struct md_fa_bo_head * hb,
                                   HVX_Vector * S_veca, HVX_Vector * M_veca, HVX_Vector * S_vecb, HVX_Vector * M_vecb,
                                   const HVX_Vector slope_veca, const HVX_Vector slope_vecb,
                                   const uint8_t * k_base, const uint8_t * v_base, const __fp16 * m_base, bool mask,
                                   uint32_t current_block_size, size_t k_rs, size_t v_rs, uint32_t DK) {
    const HVX_Vector v_neg_inf = Q6_Vh_vsplat_R(0xfbff);
    const HVX_Vector vinf      = Q6_Vh_vsplat_R(0xFC00);
    const HVX_Vector vmin      = Q6_Vh_vsplat_R(0xFBFF);
    const HVX_Vector v_log2e   = hvx_vec_splat_f16(EXP_LOG2E_F);
    const uint32_t stride_v2   = v_rs * 2;
    float * VKQ32a = ha->vkq;
    float * VKQ32b = hb->vkq;

    HVX_Vector scores_f16a = Q6_V_vzero();
    HVX_Vector scores_f16b = Q6_V_vzero();
    const uint32_t md_x = factx->octx->ctx->md_flags2;   // timing experiments (WRONG results): skip QK / PV
    if (current_block_size > 0 && !(md_x & HTP_MD2_FAXQK)) {
        HVX_Vector scores0a, scores1a, scores0b, scores1b;
        if (current_block_size > 32) {
            md_dot_f16_f16_aa_rx32x2(ha->q, k_base, k_rs, DK, factx->scale, &scores0a, &scores1a);
            md_dot_f16_f16_aa_rx32x2(hb->q, k_base, k_rs, DK, factx->scale, &scores0b, &scores1b);
        } else {
            scores0a = hvx_dot_f16_f16_aa_rx32(ha->q, k_base, k_rs, DK, factx->scale);
            scores1a = Q6_V_vzero();
            scores0b = hvx_dot_f16_f16_aa_rx32(hb->q, k_base, k_rs, DK, factx->scale);
            scores1b = Q6_V_vzero();
        }
        scores_f16a = hvx_vec_f32_to_f16(scores0a, scores1a);
        scores_f16b = hvx_vec_f32_to_f16(scores0b, scores1b);
    }

    HVX_VectorPred q_tail_keep = Q6_Q_vsetq2_R(current_block_size * sizeof(__fp16));

    if (mask) {
        HVX_Vector m_vals_f16 = *(const HVX_UVector *) m_base;
        HVX_VectorPred is_inf = Q6_Q_vcmp_eq_VhVh(m_vals_f16, vinf);
        m_vals_f16 = Q6_V_vmux_QVV(is_inf, vmin, m_vals_f16);

        HVX_Vector m_scaleda = hvx_vec_mul_f16_f16(m_vals_f16, slope_veca);
        HVX_Vector m_scaledb = hvx_vec_mul_f16_f16(m_vals_f16, slope_vecb);
        scores_f16a = Q6_V_vmux_QVV(q_tail_keep, hvx_vec_add_f16_f16(scores_f16a, m_scaleda), v_neg_inf);
        scores_f16b = Q6_V_vmux_QVV(q_tail_keep, hvx_vec_add_f16_f16(scores_f16b, m_scaledb), v_neg_inf);
    } else {
        scores_f16a = Q6_V_vmux_QVV(q_tail_keep, scores_f16a, v_neg_inf);
        scores_f16b = Q6_V_vmux_QVV(q_tail_keep, scores_f16b, v_neg_inf);
    }

    HVX_Vector v_max_f16a = hvx_vec_reduce_max_f16(scores_f16a);
    HVX_Vector v_max_f16b = hvx_vec_reduce_max_f16(scores_f16b);
    HVX_Vector v_maxa     = Q6_V_lo_W(hvx_vec_f16_to_f32(v_max_f16a));
    HVX_Vector v_maxb     = Q6_V_lo_W(hvx_vec_f16_to_f32(v_max_f16b));

    HVX_Vector M_new_veca = Q6_Vsf_vmax_VsfVsf(v_maxa, *M_veca);
    HVX_Vector M_new_vecb = Q6_Vsf_vmax_VsfVsf(v_maxb, *M_vecb);
    HVX_Vector diff_veca  = HVX_OP_SUB_F32(*M_veca, M_new_veca);
    HVX_Vector diff_vecb  = HVX_OP_SUB_F32(*M_vecb, M_new_vecb);

    HVX_Vector diff_f16a   = hvx_vec_f32_to_f16(diff_veca, diff_veca);
    HVX_Vector diff_f16b   = hvx_vec_f32_to_f16(diff_vecb, diff_vecb);
    HVX_Vector diff_base2a = hvx_vec_mul_f16_f16(diff_f16a, v_log2e);
    HVX_Vector diff_base2b = hvx_vec_mul_f16_f16(diff_f16b, v_log2e);
    HVX_Vector ms_f16a     = hvx_vec_exp2_f16(diff_base2a);
    HVX_Vector ms_f16b     = hvx_vec_exp2_f16(diff_base2b);
    HVX_Vector ms_veca     = Q6_V_lo_W(hvx_vec_f16_to_f32(ms_f16a));
    HVX_Vector ms_vecb     = Q6_V_lo_W(hvx_vec_f16_to_f32(ms_f16b));

    *M_veca = M_new_veca;
    *M_vecb = M_new_vecb;

    HVX_Vector v_m_vec_f16a = hvx_vec_f32_to_f16(*M_veca, *M_veca);
    HVX_Vector v_m_vec_f16b = hvx_vec_f32_to_f16(*M_vecb, *M_vecb);
    HVX_Vector v_s_minus_ma = Q6_Vqf16_vsub_VhfVhf(scores_f16a, v_m_vec_f16a);
    HVX_Vector v_s_minus_mb = Q6_Vqf16_vsub_VhfVhf(scores_f16b, v_m_vec_f16b);
    HVX_Vector v_s_minus_m_base2a = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vqf16(v_s_minus_ma), v_log2e);
    HVX_Vector v_s_minus_m_base2b = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vqf16(v_s_minus_mb), v_log2e);

    HVX_Vector Pa = hvx_vec_exp2_f16(v_s_minus_m_base2a);
    HVX_Vector Pb = hvx_vec_exp2_f16(v_s_minus_m_base2b);
    Pa = Q6_V_vmux_QVV(q_tail_keep, Pa, Q6_V_vzero());
    Pb = Q6_V_vmux_QVV(q_tail_keep, Pb, Q6_V_vzero());

    HVX_VectorPair P_paira = hvx_vec_f16_to_f32(Pa);
    HVX_VectorPair P_pairb = hvx_vec_f16_to_f32(Pb);
    HVX_Vector p_sum_veca = hvx_vec_reduce_sum_f32(HVX_OP_ADD_F32(Q6_V_lo_W(P_paira), Q6_V_hi_W(P_paira)));
    HVX_Vector p_sum_vecb = hvx_vec_reduce_sum_f32(HVX_OP_ADD_F32(Q6_V_lo_W(P_pairb), Q6_V_hi_W(P_pairb)));

    *S_veca = HVX_OP_ADD_F32(HVX_OP_MUL_F32(*S_veca, ms_veca), p_sum_veca);
    *S_vecb = HVX_OP_ADD_F32(HVX_OP_MUL_F32(*S_vecb, ms_vecb), p_sum_vecb);

    const uint8_t * v_ptr = v_base;
    HVX_VectorPair vkq0a = ((const HVX_VectorPair *) VKQ32a)[0];
    HVX_VectorPair vkq1a = ((const HVX_VectorPair *) VKQ32a)[1];
    HVX_VectorPair vkq0b = ((const HVX_VectorPair *) VKQ32b)[0];
    HVX_VectorPair vkq1b = ((const HVX_VectorPair *) VKQ32b)[1];
    vkq0a = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(vkq0a), ms_veca), HVX_OP_MUL_F32(Q6_V_lo_W(vkq0a), ms_veca));
    vkq1a = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(vkq1a), ms_veca), HVX_OP_MUL_F32(Q6_V_lo_W(vkq1a), ms_veca));
    vkq0b = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(vkq0b), ms_vecb), HVX_OP_MUL_F32(Q6_V_lo_W(vkq0b), ms_vecb));
    vkq1b = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(vkq1b), ms_vecb), HVX_OP_MUL_F32(Q6_V_lo_W(vkq1b), ms_vecb));

    for (uint32_t j = 0; j < ((md_x & HTP_MD2_FAXPV) ? 0 : current_block_size); j += 2) {
        HVX_Vector S0a = hvx_vec_repl_f16(Q6_V_vror_VR(Pa, j * 2));
        HVX_Vector S0b = hvx_vec_repl_f16(Q6_V_vror_VR(Pb, j * 2));
        const HVX_Vector * vx0 = (const HVX_Vector *) v_ptr;
        const HVX_Vector x00 = Q6_Vh_vshuff_Vh(vx0[0]);
        const HVX_Vector x01 = Q6_Vh_vshuff_Vh(vx0[1]);
        if (j + 1 == current_block_size) {
            vkq0a = hvx_vec_mpyacc_f32_f16(vkq0a, x00, S0a);
            vkq1a = hvx_vec_mpyacc_f32_f16(vkq1a, x01, S0a);
            vkq0b = hvx_vec_mpyacc_f32_f16(vkq0b, x00, S0b);
            vkq1b = hvx_vec_mpyacc_f32_f16(vkq1b, x01, S0b);
            break;
        }

        HVX_Vector S1a = hvx_vec_repl_f16(Q6_V_vror_VR(Pa, (j + 1) * 2));
        HVX_Vector S1b = hvx_vec_repl_f16(Q6_V_vror_VR(Pb, (j + 1) * 2));
        const HVX_Vector * vx1 = (const HVX_Vector *) (v_ptr + v_rs);
        const HVX_Vector x10 = Q6_Vh_vshuff_Vh(vx1[0]);
        const HVX_Vector x11 = Q6_Vh_vshuff_Vh(vx1[1]);
        vkq0a = hvx_vec_mpyacc_f32_f16(vkq0a, x00, S0a);
        vkq0a = hvx_vec_mpyacc_f32_f16(vkq0a, x10, S1a);
        vkq1a = hvx_vec_mpyacc_f32_f16(vkq1a, x01, S0a);
        vkq1a = hvx_vec_mpyacc_f32_f16(vkq1a, x11, S1a);
        vkq0b = hvx_vec_mpyacc_f32_f16(vkq0b, x00, S0b);
        vkq0b = hvx_vec_mpyacc_f32_f16(vkq0b, x10, S1b);
        vkq1b = hvx_vec_mpyacc_f32_f16(vkq1b, x01, S0b);
        vkq1b = hvx_vec_mpyacc_f32_f16(vkq1b, x11, S1b);
        v_ptr += stride_v2;
    }

    ((HVX_VectorPair *) VKQ32a)[0] = vkq0a;
    ((HVX_VectorPair *) VKQ32a)[1] = vkq1a;
    ((HVX_VectorPair *) VKQ32b)[0] = vkq0b;
    ((HVX_VectorPair *) VKQ32b)[1] = vkq1b;
}


// (HTP_MD2_FABOS3): GQA pair (a, b on k_base/v_base) + one more head c (own kc_base/vc_base) of the same thread in one
// function = three copies of the md_fa_bo_single statements (more independent chains per block). DV == 128, no softcap.
static __attribute__((noinline)) void md_fa_bo_single3(const struct htp_fa_context * factx, const struct md_fa_bo_head * ha,
                                   const struct md_fa_bo_head * hb, const struct md_fa_bo_head * hc,
                                   HVX_Vector * S_veca, HVX_Vector * M_veca, HVX_Vector * S_vecb, HVX_Vector * M_vecb,
                                   HVX_Vector * S_vecc, HVX_Vector * M_vecc,
                                   const HVX_Vector slope_veca, const HVX_Vector slope_vecb, const HVX_Vector slope_vecc,
                                   const uint8_t * k_base, const uint8_t * v_base, const uint8_t * kc_base, const uint8_t * vc_base,
                                   const __fp16 * m_base, bool mask, uint32_t current_block_size, size_t k_rs, size_t v_rs, uint32_t DK) {
    const HVX_Vector v_neg_inf = Q6_Vh_vsplat_R(0xfbff);
    const HVX_Vector vinf      = Q6_Vh_vsplat_R(0xFC00);
    const HVX_Vector vmin      = Q6_Vh_vsplat_R(0xFBFF);
    const HVX_Vector v_log2e   = hvx_vec_splat_f16(EXP_LOG2E_F);
    const uint32_t stride_v2   = v_rs * 2;
    float * VKQ32a = ha->vkq;
    float * VKQ32b = hb->vkq;
    float * VKQ32c = hc->vkq;

    HVX_Vector scores_f16a = Q6_V_vzero();
    HVX_Vector scores_f16b = Q6_V_vzero();
    HVX_Vector scores_f16c = Q6_V_vzero();
    if (current_block_size > 0) {
        HVX_Vector scores0a, scores1a, scores0b, scores1b, scores0c, scores1c;
        if (current_block_size > 32) {
            md_dot_f16_f16_aa_rx32x2(ha->q, k_base, k_rs, DK, factx->scale, &scores0a, &scores1a);
            md_dot_f16_f16_aa_rx32x2(hb->q, k_base, k_rs, DK, factx->scale, &scores0b, &scores1b);
            md_dot_f16_f16_aa_rx32x2(hc->q, kc_base, k_rs, DK, factx->scale, &scores0c, &scores1c);
        } else {
            scores0a = hvx_dot_f16_f16_aa_rx32(ha->q, k_base, k_rs, DK, factx->scale);
            scores1a = Q6_V_vzero();
            scores0b = hvx_dot_f16_f16_aa_rx32(hb->q, k_base, k_rs, DK, factx->scale);
            scores1b = Q6_V_vzero();
            scores0c = hvx_dot_f16_f16_aa_rx32(hc->q, kc_base, k_rs, DK, factx->scale);
            scores1c = Q6_V_vzero();
        }
        scores_f16a = hvx_vec_f32_to_f16(scores0a, scores1a);
        scores_f16b = hvx_vec_f32_to_f16(scores0b, scores1b);
        scores_f16c = hvx_vec_f32_to_f16(scores0c, scores1c);
    }

    HVX_VectorPred q_tail_keep = Q6_Q_vsetq2_R(current_block_size * sizeof(__fp16));

    if (mask) {
        HVX_Vector m_vals_f16 = *(const HVX_UVector *) m_base;
        HVX_VectorPred is_inf = Q6_Q_vcmp_eq_VhVh(m_vals_f16, vinf);
        m_vals_f16 = Q6_V_vmux_QVV(is_inf, vmin, m_vals_f16);

        HVX_Vector m_scaleda = hvx_vec_mul_f16_f16(m_vals_f16, slope_veca);
        HVX_Vector m_scaledb = hvx_vec_mul_f16_f16(m_vals_f16, slope_vecb);
        HVX_Vector m_scaledc = hvx_vec_mul_f16_f16(m_vals_f16, slope_vecc);
        scores_f16a = Q6_V_vmux_QVV(q_tail_keep, hvx_vec_add_f16_f16(scores_f16a, m_scaleda), v_neg_inf);
        scores_f16b = Q6_V_vmux_QVV(q_tail_keep, hvx_vec_add_f16_f16(scores_f16b, m_scaledb), v_neg_inf);
        scores_f16c = Q6_V_vmux_QVV(q_tail_keep, hvx_vec_add_f16_f16(scores_f16c, m_scaledc), v_neg_inf);
    } else {
        scores_f16a = Q6_V_vmux_QVV(q_tail_keep, scores_f16a, v_neg_inf);
        scores_f16b = Q6_V_vmux_QVV(q_tail_keep, scores_f16b, v_neg_inf);
        scores_f16c = Q6_V_vmux_QVV(q_tail_keep, scores_f16c, v_neg_inf);
    }

    HVX_Vector v_max_f16a = hvx_vec_reduce_max_f16(scores_f16a);
    HVX_Vector v_max_f16b = hvx_vec_reduce_max_f16(scores_f16b);
    HVX_Vector v_max_f16c = hvx_vec_reduce_max_f16(scores_f16c);
    HVX_Vector v_maxa     = Q6_V_lo_W(hvx_vec_f16_to_f32(v_max_f16a));
    HVX_Vector v_maxb     = Q6_V_lo_W(hvx_vec_f16_to_f32(v_max_f16b));
    HVX_Vector v_maxc     = Q6_V_lo_W(hvx_vec_f16_to_f32(v_max_f16c));

    HVX_Vector M_new_veca = Q6_Vsf_vmax_VsfVsf(v_maxa, *M_veca);
    HVX_Vector M_new_vecb = Q6_Vsf_vmax_VsfVsf(v_maxb, *M_vecb);
    HVX_Vector M_new_vecc = Q6_Vsf_vmax_VsfVsf(v_maxc, *M_vecc);
    HVX_Vector diff_veca  = HVX_OP_SUB_F32(*M_veca, M_new_veca);
    HVX_Vector diff_vecb  = HVX_OP_SUB_F32(*M_vecb, M_new_vecb);
    HVX_Vector diff_vecc  = HVX_OP_SUB_F32(*M_vecc, M_new_vecc);

    HVX_Vector diff_f16a   = hvx_vec_f32_to_f16(diff_veca, diff_veca);
    HVX_Vector diff_f16b   = hvx_vec_f32_to_f16(diff_vecb, diff_vecb);
    HVX_Vector diff_f16c   = hvx_vec_f32_to_f16(diff_vecc, diff_vecc);
    HVX_Vector diff_base2a = hvx_vec_mul_f16_f16(diff_f16a, v_log2e);
    HVX_Vector diff_base2b = hvx_vec_mul_f16_f16(diff_f16b, v_log2e);
    HVX_Vector diff_base2c = hvx_vec_mul_f16_f16(diff_f16c, v_log2e);
    HVX_Vector ms_f16a     = hvx_vec_exp2_f16(diff_base2a);
    HVX_Vector ms_f16b     = hvx_vec_exp2_f16(diff_base2b);
    HVX_Vector ms_f16c     = hvx_vec_exp2_f16(diff_base2c);
    HVX_Vector ms_veca     = Q6_V_lo_W(hvx_vec_f16_to_f32(ms_f16a));
    HVX_Vector ms_vecb     = Q6_V_lo_W(hvx_vec_f16_to_f32(ms_f16b));
    HVX_Vector ms_vecc     = Q6_V_lo_W(hvx_vec_f16_to_f32(ms_f16c));

    *M_veca = M_new_veca;
    *M_vecb = M_new_vecb;
    *M_vecc = M_new_vecc;

    HVX_Vector v_m_vec_f16a = hvx_vec_f32_to_f16(*M_veca, *M_veca);
    HVX_Vector v_m_vec_f16b = hvx_vec_f32_to_f16(*M_vecb, *M_vecb);
    HVX_Vector v_m_vec_f16c = hvx_vec_f32_to_f16(*M_vecc, *M_vecc);
    HVX_Vector v_s_minus_ma = Q6_Vqf16_vsub_VhfVhf(scores_f16a, v_m_vec_f16a);
    HVX_Vector v_s_minus_mb = Q6_Vqf16_vsub_VhfVhf(scores_f16b, v_m_vec_f16b);
    HVX_Vector v_s_minus_mc = Q6_Vqf16_vsub_VhfVhf(scores_f16c, v_m_vec_f16c);
    HVX_Vector v_s_minus_m_base2a = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vqf16(v_s_minus_ma), v_log2e);
    HVX_Vector v_s_minus_m_base2b = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vqf16(v_s_minus_mb), v_log2e);
    HVX_Vector v_s_minus_m_base2c = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vqf16(v_s_minus_mc), v_log2e);

    HVX_Vector Pa = hvx_vec_exp2_f16(v_s_minus_m_base2a);
    HVX_Vector Pb = hvx_vec_exp2_f16(v_s_minus_m_base2b);
    HVX_Vector Pc = hvx_vec_exp2_f16(v_s_minus_m_base2c);
    Pa = Q6_V_vmux_QVV(q_tail_keep, Pa, Q6_V_vzero());
    Pb = Q6_V_vmux_QVV(q_tail_keep, Pb, Q6_V_vzero());
    Pc = Q6_V_vmux_QVV(q_tail_keep, Pc, Q6_V_vzero());

    HVX_VectorPair P_paira = hvx_vec_f16_to_f32(Pa);
    HVX_VectorPair P_pairb = hvx_vec_f16_to_f32(Pb);
    HVX_VectorPair P_pairc = hvx_vec_f16_to_f32(Pc);
    HVX_Vector p_sum_veca = hvx_vec_reduce_sum_f32(HVX_OP_ADD_F32(Q6_V_lo_W(P_paira), Q6_V_hi_W(P_paira)));
    HVX_Vector p_sum_vecb = hvx_vec_reduce_sum_f32(HVX_OP_ADD_F32(Q6_V_lo_W(P_pairb), Q6_V_hi_W(P_pairb)));
    HVX_Vector p_sum_vecc = hvx_vec_reduce_sum_f32(HVX_OP_ADD_F32(Q6_V_lo_W(P_pairc), Q6_V_hi_W(P_pairc)));

    *S_veca = HVX_OP_ADD_F32(HVX_OP_MUL_F32(*S_veca, ms_veca), p_sum_veca);
    *S_vecb = HVX_OP_ADD_F32(HVX_OP_MUL_F32(*S_vecb, ms_vecb), p_sum_vecb);
    *S_vecc = HVX_OP_ADD_F32(HVX_OP_MUL_F32(*S_vecc, ms_vecc), p_sum_vecc);

    const uint8_t * v_ptr = v_base;
    const uint8_t * vc_ptr = vc_base;
    HVX_VectorPair vkq0a = ((const HVX_VectorPair *) VKQ32a)[0];
    HVX_VectorPair vkq1a = ((const HVX_VectorPair *) VKQ32a)[1];
    HVX_VectorPair vkq0b = ((const HVX_VectorPair *) VKQ32b)[0];
    HVX_VectorPair vkq1b = ((const HVX_VectorPair *) VKQ32b)[1];
    HVX_VectorPair vkq0c = ((const HVX_VectorPair *) VKQ32c)[0];
    HVX_VectorPair vkq1c = ((const HVX_VectorPair *) VKQ32c)[1];
    vkq0a = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(vkq0a), ms_veca), HVX_OP_MUL_F32(Q6_V_lo_W(vkq0a), ms_veca));
    vkq1a = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(vkq1a), ms_veca), HVX_OP_MUL_F32(Q6_V_lo_W(vkq1a), ms_veca));
    vkq0b = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(vkq0b), ms_vecb), HVX_OP_MUL_F32(Q6_V_lo_W(vkq0b), ms_vecb));
    vkq1b = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(vkq1b), ms_vecb), HVX_OP_MUL_F32(Q6_V_lo_W(vkq1b), ms_vecb));
    vkq0c = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(vkq0c), ms_vecc), HVX_OP_MUL_F32(Q6_V_lo_W(vkq0c), ms_vecc));
    vkq1c = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(vkq1c), ms_vecc), HVX_OP_MUL_F32(Q6_V_lo_W(vkq1c), ms_vecc));

    for (uint32_t j = 0; j < current_block_size; j += 2) {
        HVX_Vector S0a = hvx_vec_repl_f16(Q6_V_vror_VR(Pa, j * 2));
        HVX_Vector S0b = hvx_vec_repl_f16(Q6_V_vror_VR(Pb, j * 2));
        HVX_Vector S0c = hvx_vec_repl_f16(Q6_V_vror_VR(Pc, j * 2));
        const HVX_Vector * vx0 = (const HVX_Vector *) v_ptr;
        const HVX_Vector * vy0 = (const HVX_Vector *) vc_ptr;
        const HVX_Vector x00 = Q6_Vh_vshuff_Vh(vx0[0]);
        const HVX_Vector x01 = Q6_Vh_vshuff_Vh(vx0[1]);
        const HVX_Vector y00 = Q6_Vh_vshuff_Vh(vy0[0]);
        const HVX_Vector y01 = Q6_Vh_vshuff_Vh(vy0[1]);
        if (j + 1 == current_block_size) {
            vkq0a = hvx_vec_mpyacc_f32_f16(vkq0a, x00, S0a);
            vkq1a = hvx_vec_mpyacc_f32_f16(vkq1a, x01, S0a);
            vkq0b = hvx_vec_mpyacc_f32_f16(vkq0b, x00, S0b);
            vkq1b = hvx_vec_mpyacc_f32_f16(vkq1b, x01, S0b);
            vkq0c = hvx_vec_mpyacc_f32_f16(vkq0c, y00, S0c);
            vkq1c = hvx_vec_mpyacc_f32_f16(vkq1c, y01, S0c);
            break;
        }

        HVX_Vector S1a = hvx_vec_repl_f16(Q6_V_vror_VR(Pa, (j + 1) * 2));
        HVX_Vector S1b = hvx_vec_repl_f16(Q6_V_vror_VR(Pb, (j + 1) * 2));
        HVX_Vector S1c = hvx_vec_repl_f16(Q6_V_vror_VR(Pc, (j + 1) * 2));
        const HVX_Vector * vx1 = (const HVX_Vector *) (v_ptr + v_rs);
        const HVX_Vector * vy1 = (const HVX_Vector *) (vc_ptr + v_rs);
        const HVX_Vector x10 = Q6_Vh_vshuff_Vh(vx1[0]);
        const HVX_Vector x11 = Q6_Vh_vshuff_Vh(vx1[1]);
        const HVX_Vector y10 = Q6_Vh_vshuff_Vh(vy1[0]);
        const HVX_Vector y11 = Q6_Vh_vshuff_Vh(vy1[1]);
        vkq0a = hvx_vec_mpyacc_f32_f16(vkq0a, x00, S0a);
        vkq0a = hvx_vec_mpyacc_f32_f16(vkq0a, x10, S1a);
        vkq1a = hvx_vec_mpyacc_f32_f16(vkq1a, x01, S0a);
        vkq1a = hvx_vec_mpyacc_f32_f16(vkq1a, x11, S1a);
        vkq0b = hvx_vec_mpyacc_f32_f16(vkq0b, x00, S0b);
        vkq0b = hvx_vec_mpyacc_f32_f16(vkq0b, x10, S1b);
        vkq1b = hvx_vec_mpyacc_f32_f16(vkq1b, x01, S0b);
        vkq1b = hvx_vec_mpyacc_f32_f16(vkq1b, x11, S1b);
        vkq0c = hvx_vec_mpyacc_f32_f16(vkq0c, y00, S0c);
        vkq0c = hvx_vec_mpyacc_f32_f16(vkq0c, y10, S1c);
        vkq1c = hvx_vec_mpyacc_f32_f16(vkq1c, y01, S0c);
        vkq1c = hvx_vec_mpyacc_f32_f16(vkq1c, y11, S1c);
        v_ptr += stride_v2;
        vc_ptr += stride_v2;
    }

    ((HVX_VectorPair *) VKQ32a)[0] = vkq0a;
    ((HVX_VectorPair *) VKQ32a)[1] = vkq1a;
    ((HVX_VectorPair *) VKQ32b)[0] = vkq0b;
    ((HVX_VectorPair *) VKQ32b)[1] = vkq1b;
    ((HVX_VectorPair *) VKQ32c)[0] = vkq0c;
    ((HVX_VectorPair *) VKQ32c)[1] = vkq1c;
}

// (HTP_MD2_FABOG2B): SFM + PV of one head for one block, scores/max from a pair QK (copy of the single-head body)
static __attribute__((noinline)) void md_fa_bo_sfm1(struct htp_thread_trace * tr, uint32_t head_ir, const struct md_fa_bo_head * h,
                                                    HVX_Vector * S_vec, HVX_Vector * M_vec, HVX_Vector scores_f16, HVX_Vector v_max,
                                                    const uint8_t * v_base, uint32_t current_block_size, size_t v_rs, uint32_t DV) {
    const HVX_Vector v_log2e   = hvx_vec_splat_f16(EXP_LOG2E_F);
    const uint32_t stride_v2   = v_rs * 2;
    float * VKQ32 = h->vkq;
    HVX_VectorPred q_tail_keep = Q6_Q_vsetq2_R(current_block_size * sizeof(__fp16));
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_SFM, head_ir);
    {
        HVX_Vector M_new_vec = Q6_Vsf_vmax_VsfVsf(v_max, *M_vec);
        HVX_Vector diff_vec  = HVX_OP_SUB_F32(*M_vec, M_new_vec);

        HVX_Vector diff_f16   = hvx_vec_f32_to_f16(diff_vec, diff_vec);
        HVX_Vector diff_base2 = hvx_vec_mul_f16_f16(diff_f16, v_log2e);
        HVX_Vector ms_f16     = hvx_vec_exp2_f16(diff_base2);
        HVX_Vector ms_vec     = Q6_V_lo_W(hvx_vec_f16_to_f32(ms_f16));

        *M_vec = M_new_vec;

        HVX_Vector v_m_vec_f16 = hvx_vec_f32_to_f16(*M_vec, *M_vec);
        HVX_Vector v_s_minus_m = Q6_Vqf16_vsub_VhfVhf(scores_f16, v_m_vec_f16);
        HVX_Vector v_s_minus_m_base2 = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vqf16(v_s_minus_m), v_log2e);

        HVX_Vector P = hvx_vec_exp2_f16(v_s_minus_m_base2);
        P = Q6_V_vmux_QVV(q_tail_keep, P, Q6_V_vzero());

        HVX_VectorPair P_pair = hvx_vec_f16_to_f32(P);
        HVX_Vector P0 = Q6_V_lo_W(P_pair);
        HVX_Vector P1 = Q6_V_hi_W(P_pair);
        HVX_Vector p_sum_vec = hvx_vec_reduce_sum_f32(HVX_OP_ADD_F32(P0, P1));

        *S_vec = HVX_OP_ADD_F32(HVX_OP_MUL_F32(*S_vec, ms_vec), p_sum_vec);

        const uint8_t * v_ptr = v_base;

        if (DV == 64) {
            HVX_VectorPair vkq0 = *((const HVX_VectorPair *) VKQ32);
            vkq0 = Q6_W_vcombine_VV(
                HVX_OP_MUL_F32(Q6_V_hi_W(vkq0), ms_vec),
                HVX_OP_MUL_F32(Q6_V_lo_W(vkq0), ms_vec)
            );

            for (uint32_t j = 0; j < current_block_size; j += 2) {
                HVX_Vector S0 = hvx_vec_repl_f16(Q6_V_vror_VR(P, j * 2));
                const HVX_Vector * vx0 = (const HVX_Vector *) v_ptr;
                if (j + 1 == current_block_size) {
                    vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx0[0]), S0);
                    break;
                }

                HVX_Vector S1 = hvx_vec_repl_f16(Q6_V_vror_VR(P, (j + 1) * 2));
                const HVX_Vector * vx1 = (const HVX_Vector *) (v_ptr + v_rs);
                vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx0[0]), S0);
                vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx1[0]), S1);
                v_ptr += stride_v2;
            }

            *((HVX_VectorPair *) VKQ32) = vkq0;
        } else if (DV == 128) {
            HVX_VectorPair vkq0 = ((const HVX_VectorPair *) VKQ32)[0];
            HVX_VectorPair vkq1 = ((const HVX_VectorPair *) VKQ32)[1];
            vkq0 = Q6_W_vcombine_VV(
                HVX_OP_MUL_F32(Q6_V_hi_W(vkq0), ms_vec),
                HVX_OP_MUL_F32(Q6_V_lo_W(vkq0), ms_vec)
            );
            vkq1 = Q6_W_vcombine_VV(
                HVX_OP_MUL_F32(Q6_V_hi_W(vkq1), ms_vec),
                HVX_OP_MUL_F32(Q6_V_lo_W(vkq1), ms_vec)
            );

            for (uint32_t j = 0; j < current_block_size; j += 2) {
                HVX_Vector S0 = hvx_vec_repl_f16(Q6_V_vror_VR(P, j * 2));
                const HVX_Vector * vx0 = (const HVX_Vector *) v_ptr;
                if (j + 1 == current_block_size) {
                    vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx0[0]), S0);
                    vkq1 = hvx_vec_mpyacc_f32_f16(vkq1, Q6_Vh_vshuff_Vh(vx0[1]), S0);
                    break;
                }

                HVX_Vector S1 = hvx_vec_repl_f16(Q6_V_vror_VR(P, (j + 1) * 2));
                const HVX_Vector * vx1 = (const HVX_Vector *) (v_ptr + v_rs);
                vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx0[0]), S0);
                vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx1[0]), S1);
                vkq1 = hvx_vec_mpyacc_f32_f16(vkq1, Q6_Vh_vshuff_Vh(vx0[1]), S0);
                vkq1 = hvx_vec_mpyacc_f32_f16(vkq1, Q6_Vh_vshuff_Vh(vx1[1]), S1);
                v_ptr += stride_v2;
            }

            ((HVX_VectorPair *) VKQ32)[0] = vkq0;
            ((HVX_VectorPair *) VKQ32)[1] = vkq1;
        } else {
            hvx_scale_vec_f32_aa((uint8_t *) VKQ32, (const uint8_t *) VKQ32, DV, ms_vec);

            for (uint32_t j = 0; j < current_block_size; j += 2) {
                if (j + 1 == current_block_size) {
                    HVX_Vector S0 = hvx_vec_repl_f16(Q6_V_vror_VR(P, j * 2));
                    hvx_mad_f32_f16_aa_vec(VKQ32, v_ptr, S0, DV);
                    break;
                }

                HVX_Vector S0 = hvx_vec_repl_f16(Q6_V_vror_VR(P, j * 2));
                HVX_Vector S1 = hvx_vec_repl_f16(Q6_V_vror_VR(P, (j + 1) * 2));

                hvx_mad_f32_f16_aa_rx2_vec(VKQ32, v_ptr, v_ptr + v_rs, S0, S1, DV);
                v_ptr += stride_v2;
            }
        }
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_SFM, head_ir);
}

// (HTP_MD2_FABOG2B): pair QK (shared K loads, md_dot_f16_f16_aa_rx32_g2), then md_fa_bo_sfm1 per head
static __attribute__((noinline)) void md_fa_bo_pair2(const struct htp_fa_context * factx, struct htp_thread_trace * tr, uint32_t ir,
                                 const struct md_fa_bo_head * h, HVX_Vector * S_vec, HVX_Vector * M_vec, const HVX_Vector * slope_vecs,
                                 const uint8_t * k_base, const uint8_t * v_base, const __fp16 * m_base, bool mask,
                                 uint32_t current_block_size, size_t k_rs, size_t v_rs, uint32_t DK, uint32_t DV) {
    const HVX_Vector v_neg_inf = Q6_Vh_vsplat_R(0xfbff);
    const HVX_Vector vinf      = Q6_Vh_vsplat_R(0xFC00);
    const HVX_Vector vmin      = Q6_Vh_vsplat_R(0xFBFF);

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_QK, ir);
    HVX_Vector scores_g[2] = { Q6_V_vzero(), Q6_V_vzero() };
    if (current_block_size > 0) {
        HVX_Vector s00, s10, s01 = Q6_V_vzero(), s11 = Q6_V_vzero();
        md_dot_f16_f16_aa_rx32_g2(h[0].q, h[1].q, k_base, k_rs, DK, factx->scale, &s00, &s10);
        if (current_block_size > 32) {
            md_dot_f16_f16_aa_rx32_g2(h[0].q, h[1].q, k_base + 32 * k_rs, k_rs, DK, factx->scale, &s01, &s11);
        }
        scores_g[0] = hvx_vec_f32_to_f16(s00, s01);
        scores_g[1] = hvx_vec_f32_to_f16(s10, s11);
    }
    HVX_VectorPred q_tail_keep = Q6_Q_vsetq2_R(current_block_size * sizeof(__fp16));
    HVX_Vector v_max_g[2];
    for (uint32_t g = 0; g < 2; ++g) {
        HVX_Vector scores_f16 = scores_g[g];
        if (mask) {
            HVX_Vector m_vals_f16 = *(const HVX_UVector *) m_base;
            HVX_VectorPred is_inf = Q6_Q_vcmp_eq_VhVh(m_vals_f16, vinf);
            m_vals_f16 = Q6_V_vmux_QVV(is_inf, vmin, m_vals_f16);

            HVX_Vector m_scaled = hvx_vec_mul_f16_f16(m_vals_f16, slope_vecs[g]);
            scores_f16 = Q6_V_vmux_QVV(q_tail_keep, hvx_vec_add_f16_f16(scores_f16, m_scaled), v_neg_inf);
        } else {
            scores_f16 = Q6_V_vmux_QVV(q_tail_keep, scores_f16, v_neg_inf);
        }
        scores_g[g] = scores_f16;
        HVX_Vector v_max_f16 = hvx_vec_reduce_max_f16(scores_f16);
        v_max_g[g] = Q6_V_lo_W(hvx_vec_f16_to_f32(v_max_f16));
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_QK, ir);
    md_fa_bo_sfm1(tr, ir,     &h[0], &S_vec[0], &M_vec[0], scores_g[0], v_max_g[0], v_base, current_block_size, v_rs, DV);
    md_fa_bo_sfm1(tr, ir + 1, &h[1], &S_vec[1], &M_vec[1], scores_g[1], v_max_g[1], v_base, current_block_size, v_rs, DV);
}

// FA (HTP_F2_FAQKX): QK of full 64-row blocks (DK 128) in md-qkx.c, which is compiled without LTO and without -enable-xqf-gen
// (see the comment there)
void md_qkx_block(const uint8_t * q, const uint8_t * k_base, size_t k_rs, float scale, HVX_Vector * out);
void md_qkx_block2(const uint8_t * qa, const uint8_t * qb, const uint8_t * k_base, size_t k_rs, float scale, HVX_Vector * out);
void md_qkx_block2u(const uint8_t * qa, const uint8_t * qb, const uint8_t * k_base, size_t k_rs, float scale, HVX_Vector * out);
void md_qkx_block4(const uint8_t * const * q, const uint8_t * k_base, size_t k_rs, float scale, HVX_Vector * out);
void md_qkx_block_z(const uint8_t * q, const uint8_t * k_base, size_t k_rs, float scale, HVX_Vector * out);
void md_qkx_block2u_z(const uint8_t * qa, const uint8_t * qb, const uint8_t * k_base, size_t k_rs, float scale, HVX_Vector * out);
void md_qkx_block4_z(const uint8_t * const * q, const uint8_t * k_base, size_t k_rs, float scale, HVX_Vector * out);
// LLAMA: DK == DV == 64 bodies (md-qkx.c); zf = FAQKZ form
void md_qkx64_block(const uint8_t * q, const uint8_t * k_base, size_t k_rs, float scale, int zf, HVX_Vector * out);
void md_qkx64_block2(const uint8_t * qa, const uint8_t * qb, const uint8_t * k_base, size_t k_rs, float scale, int zf, HVX_Vector * out);
void md_qkx64_block4(const uint8_t * const * q, const uint8_t * k_base, size_t k_rs, float scale, int zf, HVX_Vector * out);

// FA (HTP_F2_FAQKX): softmax + PV of one head for one block from precomputed scores (copy of the md_fa_bo_single statements after
// its QK; DV == 128, no softcap)
static __attribute__((noinline)) void md_fa_bo_post1(const struct md_fa_bo_head * h, HVX_Vector * S_vec, HVX_Vector * M_vec,
                                                     const HVX_Vector slope_vec, HVX_Vector scores0, HVX_Vector scores1,
                                                     const uint8_t * v_base, const __fp16 * m_base, bool mask,
                                                     uint32_t current_block_size, size_t v_rs) {
    const HVX_Vector v_neg_inf = Q6_Vh_vsplat_R(0xfbff);
    const HVX_Vector vinf      = Q6_Vh_vsplat_R(0xFC00);
    const HVX_Vector vmin      = Q6_Vh_vsplat_R(0xFBFF);
    const HVX_Vector v_log2e   = hvx_vec_splat_f16(EXP_LOG2E_F);
    const uint32_t stride_v2   = v_rs * 2;
    float * VKQ32 = h->vkq;

    HVX_Vector scores_f16 = hvx_vec_f32_to_f16(scores0, scores1);

    HVX_VectorPred q_tail_keep = Q6_Q_vsetq2_R(current_block_size * sizeof(__fp16));

    if (mask) {
        HVX_Vector m_vals_f16 = *(const HVX_UVector *) m_base;
        HVX_VectorPred is_inf = Q6_Q_vcmp_eq_VhVh(m_vals_f16, vinf);
        m_vals_f16 = Q6_V_vmux_QVV(is_inf, vmin, m_vals_f16);

        HVX_Vector m_scaled = hvx_vec_mul_f16_f16(m_vals_f16, slope_vec);
        scores_f16 = Q6_V_vmux_QVV(q_tail_keep, hvx_vec_add_f16_f16(scores_f16, m_scaled), v_neg_inf);
    } else {
        scores_f16 = Q6_V_vmux_QVV(q_tail_keep, scores_f16, v_neg_inf);
    }

    HVX_Vector v_max_f16 = hvx_vec_reduce_max_f16(scores_f16);
    HVX_Vector v_max     = Q6_V_lo_W(hvx_vec_f16_to_f32(v_max_f16));

    {
        HVX_Vector M_new_vec = Q6_Vsf_vmax_VsfVsf(v_max, *M_vec);
        HVX_Vector diff_vec  = HVX_OP_SUB_F32(*M_vec, M_new_vec);

        HVX_Vector diff_f16   = hvx_vec_f32_to_f16(diff_vec, diff_vec);
        HVX_Vector diff_base2 = hvx_vec_mul_f16_f16(diff_f16, v_log2e);
        HVX_Vector ms_f16     = hvx_vec_exp2_f16(diff_base2);
        HVX_Vector ms_vec     = Q6_V_lo_W(hvx_vec_f16_to_f32(ms_f16));

        *M_vec = M_new_vec;

        HVX_Vector v_m_vec_f16 = hvx_vec_f32_to_f16(*M_vec, *M_vec);
        HVX_Vector v_s_minus_m = Q6_Vqf16_vsub_VhfVhf(scores_f16, v_m_vec_f16);
        HVX_Vector v_s_minus_m_base2 = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vqf16(v_s_minus_m), v_log2e);

        HVX_Vector P = hvx_vec_exp2_f16(v_s_minus_m_base2);
        P = Q6_V_vmux_QVV(q_tail_keep, P, Q6_V_vzero());

        HVX_VectorPair P_pair = hvx_vec_f16_to_f32(P);
        HVX_Vector P0 = Q6_V_lo_W(P_pair);
        HVX_Vector P1 = Q6_V_hi_W(P_pair);
        HVX_Vector p_sum_vec = hvx_vec_reduce_sum_f32(HVX_OP_ADD_F32(P0, P1));

        *S_vec = HVX_OP_ADD_F32(HVX_OP_MUL_F32(*S_vec, ms_vec), p_sum_vec);

        const uint8_t * v_ptr = v_base;

        HVX_VectorPair vkq0 = ((const HVX_VectorPair *) VKQ32)[0];
        HVX_VectorPair vkq1 = ((const HVX_VectorPair *) VKQ32)[1];
        vkq0 = Q6_W_vcombine_VV(
            HVX_OP_MUL_F32(Q6_V_hi_W(vkq0), ms_vec),
            HVX_OP_MUL_F32(Q6_V_lo_W(vkq0), ms_vec)
        );
        vkq1 = Q6_W_vcombine_VV(
            HVX_OP_MUL_F32(Q6_V_hi_W(vkq1), ms_vec),
            HVX_OP_MUL_F32(Q6_V_lo_W(vkq1), ms_vec)
        );

        for (uint32_t j = 0; j < current_block_size; j += 2) {
            HVX_Vector S0 = hvx_vec_repl_f16(Q6_V_vror_VR(P, j * 2));
            const HVX_Vector * vx0 = (const HVX_Vector *) v_ptr;
            if (j + 1 == current_block_size) {
                vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx0[0]), S0);
                vkq1 = hvx_vec_mpyacc_f32_f16(vkq1, Q6_Vh_vshuff_Vh(vx0[1]), S0);
                break;
            }

            HVX_Vector S1 = hvx_vec_repl_f16(Q6_V_vror_VR(P, (j + 1) * 2));
            const HVX_Vector * vx1 = (const HVX_Vector *) (v_ptr + v_rs);
            vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx0[0]), S0);
            vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx1[0]), S1);
            vkq1 = hvx_vec_mpyacc_f32_f16(vkq1, Q6_Vh_vshuff_Vh(vx0[1]), S0);
            vkq1 = hvx_vec_mpyacc_f32_f16(vkq1, Q6_Vh_vshuff_Vh(vx1[1]), S1);
            v_ptr += stride_v2;
        }

        ((HVX_VectorPair *) VKQ32)[0] = vkq0;
        ((HVX_VectorPair *) VKQ32)[1] = vkq1;
    }
}

// FA (HTP_F2_FAQKX + HTP_F2_FAPOST2): softmax + PV of the two heads of a K/V head from precomputed scores (copy of the
// md_fa_bo_single2 statements after its QK)
static __attribute__((noinline)) void md_fa_bo_post2(const struct md_fa_bo_head * ha, const struct md_fa_bo_head * hb,
                                                     HVX_Vector * S_veca, HVX_Vector * M_veca, HVX_Vector * S_vecb, HVX_Vector * M_vecb,
                                                     const HVX_Vector slope_veca, const HVX_Vector slope_vecb, const HVX_Vector * sc,
                                                     const uint8_t * v_base, const __fp16 * m_base, bool mask,
                                                     uint32_t current_block_size, size_t v_rs) {
    const HVX_Vector v_neg_inf = Q6_Vh_vsplat_R(0xfbff);
    const HVX_Vector vinf      = Q6_Vh_vsplat_R(0xFC00);
    const HVX_Vector vmin      = Q6_Vh_vsplat_R(0xFBFF);
    const HVX_Vector v_log2e   = hvx_vec_splat_f16(EXP_LOG2E_F);
    const uint32_t stride_v2   = v_rs * 2;
    float * VKQ32a = ha->vkq;
    float * VKQ32b = hb->vkq;

    HVX_Vector scores_f16a = hvx_vec_f32_to_f16(sc[0], sc[1]);
    HVX_Vector scores_f16b = hvx_vec_f32_to_f16(sc[2], sc[3]);

    HVX_VectorPred q_tail_keep = Q6_Q_vsetq2_R(current_block_size * sizeof(__fp16));

    if (mask) {
        HVX_Vector m_vals_f16 = *(const HVX_UVector *) m_base;
        HVX_VectorPred is_inf = Q6_Q_vcmp_eq_VhVh(m_vals_f16, vinf);
        m_vals_f16 = Q6_V_vmux_QVV(is_inf, vmin, m_vals_f16);

        HVX_Vector m_scaleda = hvx_vec_mul_f16_f16(m_vals_f16, slope_veca);
        HVX_Vector m_scaledb = hvx_vec_mul_f16_f16(m_vals_f16, slope_vecb);
        scores_f16a = Q6_V_vmux_QVV(q_tail_keep, hvx_vec_add_f16_f16(scores_f16a, m_scaleda), v_neg_inf);
        scores_f16b = Q6_V_vmux_QVV(q_tail_keep, hvx_vec_add_f16_f16(scores_f16b, m_scaledb), v_neg_inf);
    } else {
        scores_f16a = Q6_V_vmux_QVV(q_tail_keep, scores_f16a, v_neg_inf);
        scores_f16b = Q6_V_vmux_QVV(q_tail_keep, scores_f16b, v_neg_inf);
    }

    HVX_Vector v_max_f16a = hvx_vec_reduce_max_f16(scores_f16a);
    HVX_Vector v_max_f16b = hvx_vec_reduce_max_f16(scores_f16b);
    HVX_Vector v_maxa     = Q6_V_lo_W(hvx_vec_f16_to_f32(v_max_f16a));
    HVX_Vector v_maxb     = Q6_V_lo_W(hvx_vec_f16_to_f32(v_max_f16b));

    HVX_Vector M_new_veca = Q6_Vsf_vmax_VsfVsf(v_maxa, *M_veca);
    HVX_Vector M_new_vecb = Q6_Vsf_vmax_VsfVsf(v_maxb, *M_vecb);
    HVX_Vector diff_veca  = HVX_OP_SUB_F32(*M_veca, M_new_veca);
    HVX_Vector diff_vecb  = HVX_OP_SUB_F32(*M_vecb, M_new_vecb);

    HVX_Vector diff_f16a   = hvx_vec_f32_to_f16(diff_veca, diff_veca);
    HVX_Vector diff_f16b   = hvx_vec_f32_to_f16(diff_vecb, diff_vecb);
    HVX_Vector diff_base2a = hvx_vec_mul_f16_f16(diff_f16a, v_log2e);
    HVX_Vector diff_base2b = hvx_vec_mul_f16_f16(diff_f16b, v_log2e);
    HVX_Vector ms_f16a     = hvx_vec_exp2_f16(diff_base2a);
    HVX_Vector ms_f16b     = hvx_vec_exp2_f16(diff_base2b);
    HVX_Vector ms_veca     = Q6_V_lo_W(hvx_vec_f16_to_f32(ms_f16a));
    HVX_Vector ms_vecb     = Q6_V_lo_W(hvx_vec_f16_to_f32(ms_f16b));

    *M_veca = M_new_veca;
    *M_vecb = M_new_vecb;

    HVX_Vector v_m_vec_f16a = hvx_vec_f32_to_f16(*M_veca, *M_veca);
    HVX_Vector v_m_vec_f16b = hvx_vec_f32_to_f16(*M_vecb, *M_vecb);
    HVX_Vector v_s_minus_ma = Q6_Vqf16_vsub_VhfVhf(scores_f16a, v_m_vec_f16a);
    HVX_Vector v_s_minus_mb = Q6_Vqf16_vsub_VhfVhf(scores_f16b, v_m_vec_f16b);
    HVX_Vector v_s_minus_m_base2a = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vqf16(v_s_minus_ma), v_log2e);
    HVX_Vector v_s_minus_m_base2b = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vqf16(v_s_minus_mb), v_log2e);

    HVX_Vector Pa = hvx_vec_exp2_f16(v_s_minus_m_base2a);
    HVX_Vector Pb = hvx_vec_exp2_f16(v_s_minus_m_base2b);
    Pa = Q6_V_vmux_QVV(q_tail_keep, Pa, Q6_V_vzero());
    Pb = Q6_V_vmux_QVV(q_tail_keep, Pb, Q6_V_vzero());

    HVX_VectorPair P_paira = hvx_vec_f16_to_f32(Pa);
    HVX_VectorPair P_pairb = hvx_vec_f16_to_f32(Pb);
    HVX_Vector p_sum_veca = hvx_vec_reduce_sum_f32(HVX_OP_ADD_F32(Q6_V_lo_W(P_paira), Q6_V_hi_W(P_paira)));
    HVX_Vector p_sum_vecb = hvx_vec_reduce_sum_f32(HVX_OP_ADD_F32(Q6_V_lo_W(P_pairb), Q6_V_hi_W(P_pairb)));

    *S_veca = HVX_OP_ADD_F32(HVX_OP_MUL_F32(*S_veca, ms_veca), p_sum_veca);
    *S_vecb = HVX_OP_ADD_F32(HVX_OP_MUL_F32(*S_vecb, ms_vecb), p_sum_vecb);

    const uint8_t * v_ptr = v_base;
    HVX_VectorPair vkq0a = ((const HVX_VectorPair *) VKQ32a)[0];
    HVX_VectorPair vkq1a = ((const HVX_VectorPair *) VKQ32a)[1];
    HVX_VectorPair vkq0b = ((const HVX_VectorPair *) VKQ32b)[0];
    HVX_VectorPair vkq1b = ((const HVX_VectorPair *) VKQ32b)[1];
    vkq0a = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(vkq0a), ms_veca), HVX_OP_MUL_F32(Q6_V_lo_W(vkq0a), ms_veca));
    vkq1a = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(vkq1a), ms_veca), HVX_OP_MUL_F32(Q6_V_lo_W(vkq1a), ms_veca));
    vkq0b = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(vkq0b), ms_vecb), HVX_OP_MUL_F32(Q6_V_lo_W(vkq0b), ms_vecb));
    vkq1b = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(vkq1b), ms_vecb), HVX_OP_MUL_F32(Q6_V_lo_W(vkq1b), ms_vecb));

    for (uint32_t j = 0; j < current_block_size; j += 2) {
        HVX_Vector S0a = hvx_vec_repl_f16(Q6_V_vror_VR(Pa, j * 2));
        HVX_Vector S0b = hvx_vec_repl_f16(Q6_V_vror_VR(Pb, j * 2));
        const HVX_Vector * vx0 = (const HVX_Vector *) v_ptr;
        const HVX_Vector x00 = Q6_Vh_vshuff_Vh(vx0[0]);
        const HVX_Vector x01 = Q6_Vh_vshuff_Vh(vx0[1]);
        if (j + 1 == current_block_size) {
            vkq0a = hvx_vec_mpyacc_f32_f16(vkq0a, x00, S0a);
            vkq1a = hvx_vec_mpyacc_f32_f16(vkq1a, x01, S0a);
            vkq0b = hvx_vec_mpyacc_f32_f16(vkq0b, x00, S0b);
            vkq1b = hvx_vec_mpyacc_f32_f16(vkq1b, x01, S0b);
            break;
        }

        HVX_Vector S1a = hvx_vec_repl_f16(Q6_V_vror_VR(Pa, (j + 1) * 2));
        HVX_Vector S1b = hvx_vec_repl_f16(Q6_V_vror_VR(Pb, (j + 1) * 2));
        const HVX_Vector * vx1 = (const HVX_Vector *) (v_ptr + v_rs);
        const HVX_Vector x10 = Q6_Vh_vshuff_Vh(vx1[0]);
        const HVX_Vector x11 = Q6_Vh_vshuff_Vh(vx1[1]);
        vkq0a = hvx_vec_mpyacc_f32_f16(vkq0a, x00, S0a);
        vkq0a = hvx_vec_mpyacc_f32_f16(vkq0a, x10, S1a);
        vkq1a = hvx_vec_mpyacc_f32_f16(vkq1a, x01, S0a);
        vkq1a = hvx_vec_mpyacc_f32_f16(vkq1a, x11, S1a);
        vkq0b = hvx_vec_mpyacc_f32_f16(vkq0b, x00, S0b);
        vkq0b = hvx_vec_mpyacc_f32_f16(vkq0b, x10, S1b);
        vkq1b = hvx_vec_mpyacc_f32_f16(vkq1b, x01, S0b);
        vkq1b = hvx_vec_mpyacc_f32_f16(vkq1b, x11, S1b);
        v_ptr += stride_v2;
    }

    ((HVX_VectorPair *) VKQ32a)[0] = vkq0a;
    ((HVX_VectorPair *) VKQ32a)[1] = vkq1a;
    ((HVX_VectorPair *) VKQ32b)[0] = vkq0b;
    ((HVX_VectorPair *) VKQ32b)[1] = vkq1b;
}

// the softmax of one head and one full 64-position block with scores, running max, rescale
// factor and weights kept in f32. The default bodies below round the scores to f16, form s - M and (s - M) * log2(e) in f16 and evaluate
// exp2 as an f16 polynomial; the exponent error grows with |s| (about 2^-11 * |s| per weight, 1-2 percent for |s| of 20-60, host model
// ). Here only the weights P are rounded once to f16, because the PV kernels (md-qkx.c, kvl) take them as the f16
// multiplier operand; the row sum S uses the rounded P, so numerator and denominator see the same weights.
// sc0 / sc1: scores of positions 0..31 / 32..63 (f32, scale applied); mask: the 64 f16 mask values as loaded (-inf mapped to the most negative
// f16 before the multiply, as in the default bodies); slope_vec: the f16 ALiBi slope splat.
MD_HOTZ
static inline void md_fa_sfm_exact(HVX_Vector * S_vec, HVX_Vector * M_vec, HVX_Vector sc0, HVX_Vector sc1, bool mask, HVX_Vector m_vals_f16,
                                   HVX_Vector slope_vec, HVX_Vector * P_out, HVX_Vector * ms_out) {
    if (mask) {
        const HVX_Vector vinf = Q6_Vh_vsplat_R(0xFC00);
        const HVX_Vector vmin = Q6_Vh_vsplat_R(0xFBFF);
        const HVX_VectorPred is_inf = Q6_Q_vcmp_eq_VhVh(m_vals_f16, vinf);
        m_vals_f16 = Q6_V_vmux_QVV(is_inf, vmin, m_vals_f16);
        const HVX_VectorPair mp = hvx_vec_f16_to_f32(hvx_vec_mul_f16_f16(m_vals_f16, slope_vec));   // lo = positions 0..31, hi = 32..63 (inverse of hvx_vec_f32_to_f16)
        sc0 = HVX_OP_ADD_F32(sc0, Q6_V_lo_W(mp));
        sc1 = HVX_OP_ADD_F32(sc1, Q6_V_hi_W(mp));
    }
    const HVX_Vector bmax  = hvx_vec_reduce_max_f32(Q6_Vsf_vmax_VsfVsf(sc0, sc1));   // all lanes
    const HVX_Vector M_new = Q6_Vsf_vmax_VsfVsf(bmax, *M_vec);
    const HVX_Vector ms    = hvx_vec_exp_f32(HVX_OP_SUB_F32(*M_vec, M_new));        // exact 1.0 when the max did not move; 0 for the initial -10000
    const HVX_Vector p0    = hvx_vec_exp_f32(HVX_OP_SUB_F32(sc0, M_new));           // masked positions: argument below -88 -> 0
    const HVX_Vector p1    = hvx_vec_exp_f32(HVX_OP_SUB_F32(sc1, M_new));
    const HVX_Vector P     = hvx_vec_f32_to_f16(p0, p1);
    const HVX_VectorPair Pf = hvx_vec_f16_to_f32(P);
    const HVX_Vector psum  = hvx_vec_reduce_sum_f32(HVX_OP_ADD_F32(Q6_V_lo_W(Pf), Q6_V_hi_W(Pf)));
    *S_vec  = HVX_OP_ADD_F32(HVX_OP_MUL_F32(*S_vec, ms), psum);
    *M_vec  = M_new;
    *P_out  = P;
    *ms_out = ms;
}

// FA (HTP_F2_FAPVX): the softmax part of md_fa_bo_post1 (same statements up to P and ms); PV runs in md-qkx.c (md_pvx*)
MD_HOTZ
static __attribute__((noinline)) void md_fa_bo_sfm1x(const struct md_fa_bo_head * h, HVX_Vector * S_vec, HVX_Vector * M_vec,
                                                     const HVX_Vector slope_vec, HVX_Vector scores0, HVX_Vector scores1,
                                                     const uint8_t * v_base, const __fp16 * m_base, bool mask,
                                                     uint32_t current_block_size, HVX_Vector * P_out, HVX_Vector * ms_out) {
    const HVX_Vector v_neg_inf = Q6_Vh_vsplat_R(0xfbff);
    const HVX_Vector vinf      = Q6_Vh_vsplat_R(0xFC00);
    const HVX_Vector vmin      = Q6_Vh_vsplat_R(0xFBFF);
    const HVX_Vector v_log2e   = hvx_vec_splat_f16(EXP_LOG2E_F);
    float * VKQ32 = h->vkq;

    HVX_Vector scores_f16 = hvx_vec_f32_to_f16(scores0, scores1);

    HVX_VectorPred q_tail_keep = Q6_Q_vsetq2_R(current_block_size * sizeof(__fp16));

    if (mask) {
        HVX_Vector m_vals_f16 = *(const HVX_UVector *) m_base;
        HVX_VectorPred is_inf = Q6_Q_vcmp_eq_VhVh(m_vals_f16, vinf);
        m_vals_f16 = Q6_V_vmux_QVV(is_inf, vmin, m_vals_f16);

        HVX_Vector m_scaled = hvx_vec_mul_f16_f16(m_vals_f16, slope_vec);
        scores_f16 = Q6_V_vmux_QVV(q_tail_keep, hvx_vec_add_f16_f16(scores_f16, m_scaled), v_neg_inf);
    } else {
        scores_f16 = Q6_V_vmux_QVV(q_tail_keep, scores_f16, v_neg_inf);
    }

    HVX_Vector v_max_f16 = hvx_vec_reduce_max_f16(scores_f16);
    HVX_Vector v_max     = Q6_V_lo_W(hvx_vec_f16_to_f32(v_max_f16));

    {
        HVX_Vector M_new_vec = Q6_Vsf_vmax_VsfVsf(v_max, *M_vec);
        HVX_Vector diff_vec  = HVX_OP_SUB_F32(*M_vec, M_new_vec);

        HVX_Vector diff_f16   = hvx_vec_f32_to_f16(diff_vec, diff_vec);
        HVX_Vector diff_base2 = hvx_vec_mul_f16_f16(diff_f16, v_log2e);
        HVX_Vector ms_f16     = hvx_vec_exp2_f16(diff_base2);
        HVX_Vector ms_vec     = Q6_V_lo_W(hvx_vec_f16_to_f32(ms_f16));

        *M_vec = M_new_vec;

        HVX_Vector v_m_vec_f16 = hvx_vec_f32_to_f16(*M_vec, *M_vec);
        HVX_Vector v_s_minus_m = Q6_Vqf16_vsub_VhfVhf(scores_f16, v_m_vec_f16);
        HVX_Vector v_s_minus_m_base2 = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vqf16(v_s_minus_m), v_log2e);

        HVX_Vector P = hvx_vec_exp2_f16(v_s_minus_m_base2);
        P = Q6_V_vmux_QVV(q_tail_keep, P, Q6_V_vzero());

        HVX_VectorPair P_pair = hvx_vec_f16_to_f32(P);
        HVX_Vector P0 = Q6_V_lo_W(P_pair);
        HVX_Vector P1 = Q6_V_hi_W(P_pair);
        HVX_Vector p_sum_vec = hvx_vec_reduce_sum_f32(HVX_OP_ADD_F32(P0, P1));

        *S_vec = HVX_OP_ADD_F32(HVX_OP_MUL_F32(*S_vec, ms_vec), p_sum_vec);
        *P_out = P;
        *ms_out = ms_vec;
    }
}

// FA (HTP_F2_FAPVX): the softmax part of md_fa_bo_post2 (same statements up to P and ms of both heads)
MD_HOTZ
static __attribute__((noinline)) void md_fa_bo_sfm2x(const struct md_fa_bo_head * ha, const struct md_fa_bo_head * hb,
                                                     HVX_Vector * S_veca, HVX_Vector * M_veca, HVX_Vector * S_vecb, HVX_Vector * M_vecb,
                                                     const HVX_Vector slope_veca, const HVX_Vector slope_vecb, const HVX_Vector * sc,
                                                     const uint8_t * v_base, const __fp16 * m_base, bool mask,
                                                     uint32_t current_block_size, HVX_Vector * P_out, HVX_Vector * ms_out) {
    const HVX_Vector v_neg_inf = Q6_Vh_vsplat_R(0xfbff);
    const HVX_Vector vinf      = Q6_Vh_vsplat_R(0xFC00);
    const HVX_Vector vmin      = Q6_Vh_vsplat_R(0xFBFF);
    const HVX_Vector v_log2e   = hvx_vec_splat_f16(EXP_LOG2E_F);
    float * VKQ32a = ha->vkq;
    float * VKQ32b = hb->vkq;

    HVX_Vector scores_f16a = hvx_vec_f32_to_f16(sc[0], sc[1]);
    HVX_Vector scores_f16b = hvx_vec_f32_to_f16(sc[2], sc[3]);

    HVX_VectorPred q_tail_keep = Q6_Q_vsetq2_R(current_block_size * sizeof(__fp16));

    if (mask) {
        HVX_Vector m_vals_f16 = *(const HVX_UVector *) m_base;
        HVX_VectorPred is_inf = Q6_Q_vcmp_eq_VhVh(m_vals_f16, vinf);
        m_vals_f16 = Q6_V_vmux_QVV(is_inf, vmin, m_vals_f16);

        HVX_Vector m_scaleda = hvx_vec_mul_f16_f16(m_vals_f16, slope_veca);
        HVX_Vector m_scaledb = hvx_vec_mul_f16_f16(m_vals_f16, slope_vecb);
        scores_f16a = Q6_V_vmux_QVV(q_tail_keep, hvx_vec_add_f16_f16(scores_f16a, m_scaleda), v_neg_inf);
        scores_f16b = Q6_V_vmux_QVV(q_tail_keep, hvx_vec_add_f16_f16(scores_f16b, m_scaledb), v_neg_inf);
    } else {
        scores_f16a = Q6_V_vmux_QVV(q_tail_keep, scores_f16a, v_neg_inf);
        scores_f16b = Q6_V_vmux_QVV(q_tail_keep, scores_f16b, v_neg_inf);
    }

    HVX_Vector v_max_f16a = hvx_vec_reduce_max_f16(scores_f16a);
    HVX_Vector v_max_f16b = hvx_vec_reduce_max_f16(scores_f16b);
    HVX_Vector v_maxa     = Q6_V_lo_W(hvx_vec_f16_to_f32(v_max_f16a));
    HVX_Vector v_maxb     = Q6_V_lo_W(hvx_vec_f16_to_f32(v_max_f16b));

    HVX_Vector M_new_veca = Q6_Vsf_vmax_VsfVsf(v_maxa, *M_veca);
    HVX_Vector M_new_vecb = Q6_Vsf_vmax_VsfVsf(v_maxb, *M_vecb);
    HVX_Vector diff_veca  = HVX_OP_SUB_F32(*M_veca, M_new_veca);
    HVX_Vector diff_vecb  = HVX_OP_SUB_F32(*M_vecb, M_new_vecb);

    HVX_Vector diff_f16a   = hvx_vec_f32_to_f16(diff_veca, diff_veca);
    HVX_Vector diff_f16b   = hvx_vec_f32_to_f16(diff_vecb, diff_vecb);
    HVX_Vector diff_base2a = hvx_vec_mul_f16_f16(diff_f16a, v_log2e);
    HVX_Vector diff_base2b = hvx_vec_mul_f16_f16(diff_f16b, v_log2e);
    HVX_Vector ms_f16a     = hvx_vec_exp2_f16(diff_base2a);
    HVX_Vector ms_f16b     = hvx_vec_exp2_f16(diff_base2b);
    HVX_Vector ms_veca     = Q6_V_lo_W(hvx_vec_f16_to_f32(ms_f16a));
    HVX_Vector ms_vecb     = Q6_V_lo_W(hvx_vec_f16_to_f32(ms_f16b));

    *M_veca = M_new_veca;
    *M_vecb = M_new_vecb;

    HVX_Vector v_m_vec_f16a = hvx_vec_f32_to_f16(*M_veca, *M_veca);
    HVX_Vector v_m_vec_f16b = hvx_vec_f32_to_f16(*M_vecb, *M_vecb);
    HVX_Vector v_s_minus_ma = Q6_Vqf16_vsub_VhfVhf(scores_f16a, v_m_vec_f16a);
    HVX_Vector v_s_minus_mb = Q6_Vqf16_vsub_VhfVhf(scores_f16b, v_m_vec_f16b);
    HVX_Vector v_s_minus_m_base2a = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vqf16(v_s_minus_ma), v_log2e);
    HVX_Vector v_s_minus_m_base2b = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vqf16(v_s_minus_mb), v_log2e);

    HVX_Vector Pa = hvx_vec_exp2_f16(v_s_minus_m_base2a);
    HVX_Vector Pb = hvx_vec_exp2_f16(v_s_minus_m_base2b);
    Pa = Q6_V_vmux_QVV(q_tail_keep, Pa, Q6_V_vzero());
    Pb = Q6_V_vmux_QVV(q_tail_keep, Pb, Q6_V_vzero());

    HVX_VectorPair P_paira = hvx_vec_f16_to_f32(Pa);
    HVX_VectorPair P_pairb = hvx_vec_f16_to_f32(Pb);
    HVX_Vector p_sum_veca = hvx_vec_reduce_sum_f32(HVX_OP_ADD_F32(Q6_V_lo_W(P_paira), Q6_V_hi_W(P_paira)));
    HVX_Vector p_sum_vecb = hvx_vec_reduce_sum_f32(HVX_OP_ADD_F32(Q6_V_lo_W(P_pairb), Q6_V_hi_W(P_pairb)));

    *S_veca = HVX_OP_ADD_F32(HVX_OP_MUL_F32(*S_veca, ms_veca), p_sum_veca);
    *S_vecb = HVX_OP_ADD_F32(HVX_OP_MUL_F32(*S_vecb, ms_vecb), p_sum_vecb);
    P_out[0] = Pa; P_out[1] = Pb;
    ms_out[0] = ms_veca; ms_out[1] = ms_vecb;
}

// FA (HTP_F2_FASFM4): the softmax part of the four heads of a GQA-4 group in one body (md_fa_bo_sfm2x statements for heads a..d)
static __attribute__((noinline)) void md_fa_bo_sfm4x(const struct md_fa_bo_head * const * hh, HVX_Vector * S_v, HVX_Vector * M_v,
                                                     const HVX_Vector * slopes, const HVX_Vector * sc,
                                                     const uint8_t * v_base, const __fp16 * m_base, bool mask,
                                                     uint32_t current_block_size, HVX_Vector * P_out, HVX_Vector * ms_out) {
    const struct md_fa_bo_head * ha = hh[0], * hb = hh[1], * hc = hh[2], * hd = hh[3];
    HVX_Vector * S_veca = &S_v[0], * S_vecb = &S_v[1], * S_vecc = &S_v[2], * S_vecd = &S_v[3];
    HVX_Vector * M_veca = &M_v[0], * M_vecb = &M_v[1], * M_vecc = &M_v[2], * M_vecd = &M_v[3];
    const HVX_Vector slope_veca = slopes[0], slope_vecb = slopes[1], slope_vecc = slopes[2], slope_vecd = slopes[3];
    const HVX_Vector v_neg_inf = Q6_Vh_vsplat_R(0xfbff);
    const HVX_Vector vinf      = Q6_Vh_vsplat_R(0xFC00);
    const HVX_Vector vmin      = Q6_Vh_vsplat_R(0xFBFF);
    const HVX_Vector v_log2e   = hvx_vec_splat_f16(EXP_LOG2E_F);
    float * VKQ32a = ha->vkq;
    float * VKQ32b = hb->vkq;
    float * VKQ32c = hc->vkq;
    float * VKQ32d = hd->vkq;

    HVX_Vector scores_f16a = hvx_vec_f32_to_f16(sc[0], sc[1]);
    HVX_Vector scores_f16b = hvx_vec_f32_to_f16(sc[2], sc[3]);
    HVX_Vector scores_f16c = hvx_vec_f32_to_f16(sc[4], sc[5]);
    HVX_Vector scores_f16d = hvx_vec_f32_to_f16(sc[6], sc[7]);

    HVX_VectorPred q_tail_keep = Q6_Q_vsetq2_R(current_block_size * sizeof(__fp16));

    if (mask) {
        HVX_Vector m_vals_f16 = *(const HVX_UVector *) m_base;
        HVX_VectorPred is_inf = Q6_Q_vcmp_eq_VhVh(m_vals_f16, vinf);
        m_vals_f16 = Q6_V_vmux_QVV(is_inf, vmin, m_vals_f16);

        HVX_Vector m_scaleda = hvx_vec_mul_f16_f16(m_vals_f16, slope_veca);
        HVX_Vector m_scaledb = hvx_vec_mul_f16_f16(m_vals_f16, slope_vecb);
        HVX_Vector m_scaledc = hvx_vec_mul_f16_f16(m_vals_f16, slope_vecc);
        HVX_Vector m_scaledd = hvx_vec_mul_f16_f16(m_vals_f16, slope_vecd);
        scores_f16a = Q6_V_vmux_QVV(q_tail_keep, hvx_vec_add_f16_f16(scores_f16a, m_scaleda), v_neg_inf);
        scores_f16b = Q6_V_vmux_QVV(q_tail_keep, hvx_vec_add_f16_f16(scores_f16b, m_scaledb), v_neg_inf);
        scores_f16c = Q6_V_vmux_QVV(q_tail_keep, hvx_vec_add_f16_f16(scores_f16c, m_scaledc), v_neg_inf);
        scores_f16d = Q6_V_vmux_QVV(q_tail_keep, hvx_vec_add_f16_f16(scores_f16d, m_scaledd), v_neg_inf);
    } else {
        scores_f16a = Q6_V_vmux_QVV(q_tail_keep, scores_f16a, v_neg_inf);
        scores_f16b = Q6_V_vmux_QVV(q_tail_keep, scores_f16b, v_neg_inf);
        scores_f16c = Q6_V_vmux_QVV(q_tail_keep, scores_f16c, v_neg_inf);
        scores_f16d = Q6_V_vmux_QVV(q_tail_keep, scores_f16d, v_neg_inf);
    }

    HVX_Vector v_max_f16a = hvx_vec_reduce_max_f16(scores_f16a);
    HVX_Vector v_max_f16b = hvx_vec_reduce_max_f16(scores_f16b);
    HVX_Vector v_max_f16c = hvx_vec_reduce_max_f16(scores_f16c);
    HVX_Vector v_max_f16d = hvx_vec_reduce_max_f16(scores_f16d);
    HVX_Vector v_maxa     = Q6_V_lo_W(hvx_vec_f16_to_f32(v_max_f16a));
    HVX_Vector v_maxb     = Q6_V_lo_W(hvx_vec_f16_to_f32(v_max_f16b));
    HVX_Vector v_maxc     = Q6_V_lo_W(hvx_vec_f16_to_f32(v_max_f16c));
    HVX_Vector v_maxd     = Q6_V_lo_W(hvx_vec_f16_to_f32(v_max_f16d));

    HVX_Vector M_new_veca = Q6_Vsf_vmax_VsfVsf(v_maxa, *M_veca);
    HVX_Vector M_new_vecb = Q6_Vsf_vmax_VsfVsf(v_maxb, *M_vecb);
    HVX_Vector M_new_vecc = Q6_Vsf_vmax_VsfVsf(v_maxc, *M_vecc);
    HVX_Vector M_new_vecd = Q6_Vsf_vmax_VsfVsf(v_maxd, *M_vecd);
    HVX_Vector diff_veca  = HVX_OP_SUB_F32(*M_veca, M_new_veca);
    HVX_Vector diff_vecb  = HVX_OP_SUB_F32(*M_vecb, M_new_vecb);
    HVX_Vector diff_vecc  = HVX_OP_SUB_F32(*M_vecc, M_new_vecc);
    HVX_Vector diff_vecd  = HVX_OP_SUB_F32(*M_vecd, M_new_vecd);

    HVX_Vector diff_f16a   = hvx_vec_f32_to_f16(diff_veca, diff_veca);
    HVX_Vector diff_f16b   = hvx_vec_f32_to_f16(diff_vecb, diff_vecb);
    HVX_Vector diff_f16c   = hvx_vec_f32_to_f16(diff_vecc, diff_vecc);
    HVX_Vector diff_f16d   = hvx_vec_f32_to_f16(diff_vecd, diff_vecd);
    HVX_Vector diff_base2a = hvx_vec_mul_f16_f16(diff_f16a, v_log2e);
    HVX_Vector diff_base2b = hvx_vec_mul_f16_f16(diff_f16b, v_log2e);
    HVX_Vector diff_base2c = hvx_vec_mul_f16_f16(diff_f16c, v_log2e);
    HVX_Vector diff_base2d = hvx_vec_mul_f16_f16(diff_f16d, v_log2e);
    HVX_Vector ms_f16a     = hvx_vec_exp2_f16(diff_base2a);
    HVX_Vector ms_f16b     = hvx_vec_exp2_f16(diff_base2b);
    HVX_Vector ms_f16c     = hvx_vec_exp2_f16(diff_base2c);
    HVX_Vector ms_f16d     = hvx_vec_exp2_f16(diff_base2d);
    HVX_Vector ms_veca     = Q6_V_lo_W(hvx_vec_f16_to_f32(ms_f16a));
    HVX_Vector ms_vecb     = Q6_V_lo_W(hvx_vec_f16_to_f32(ms_f16b));
    HVX_Vector ms_vecc     = Q6_V_lo_W(hvx_vec_f16_to_f32(ms_f16c));
    HVX_Vector ms_vecd     = Q6_V_lo_W(hvx_vec_f16_to_f32(ms_f16d));

    *M_veca = M_new_veca;
    *M_vecb = M_new_vecb;
    *M_vecc = M_new_vecc;
    *M_vecd = M_new_vecd;

    HVX_Vector v_m_vec_f16a = hvx_vec_f32_to_f16(*M_veca, *M_veca);
    HVX_Vector v_m_vec_f16b = hvx_vec_f32_to_f16(*M_vecb, *M_vecb);
    HVX_Vector v_m_vec_f16c = hvx_vec_f32_to_f16(*M_vecc, *M_vecc);
    HVX_Vector v_m_vec_f16d = hvx_vec_f32_to_f16(*M_vecd, *M_vecd);
    HVX_Vector v_s_minus_ma = Q6_Vqf16_vsub_VhfVhf(scores_f16a, v_m_vec_f16a);
    HVX_Vector v_s_minus_mb = Q6_Vqf16_vsub_VhfVhf(scores_f16b, v_m_vec_f16b);
    HVX_Vector v_s_minus_mc = Q6_Vqf16_vsub_VhfVhf(scores_f16c, v_m_vec_f16c);
    HVX_Vector v_s_minus_md = Q6_Vqf16_vsub_VhfVhf(scores_f16d, v_m_vec_f16d);
    HVX_Vector v_s_minus_m_base2a = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vqf16(v_s_minus_ma), v_log2e);
    HVX_Vector v_s_minus_m_base2b = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vqf16(v_s_minus_mb), v_log2e);
    HVX_Vector v_s_minus_m_base2c = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vqf16(v_s_minus_mc), v_log2e);
    HVX_Vector v_s_minus_m_base2d = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vqf16(v_s_minus_md), v_log2e);

    HVX_Vector Pa = hvx_vec_exp2_f16(v_s_minus_m_base2a);
    HVX_Vector Pb = hvx_vec_exp2_f16(v_s_minus_m_base2b);
    HVX_Vector Pc = hvx_vec_exp2_f16(v_s_minus_m_base2c);
    HVX_Vector Pd = hvx_vec_exp2_f16(v_s_minus_m_base2d);
    Pa = Q6_V_vmux_QVV(q_tail_keep, Pa, Q6_V_vzero());
    Pb = Q6_V_vmux_QVV(q_tail_keep, Pb, Q6_V_vzero());
    Pc = Q6_V_vmux_QVV(q_tail_keep, Pc, Q6_V_vzero());
    Pd = Q6_V_vmux_QVV(q_tail_keep, Pd, Q6_V_vzero());

    HVX_VectorPair P_paira = hvx_vec_f16_to_f32(Pa);
    HVX_VectorPair P_pairb = hvx_vec_f16_to_f32(Pb);
    HVX_VectorPair P_pairc = hvx_vec_f16_to_f32(Pc);
    HVX_VectorPair P_paird = hvx_vec_f16_to_f32(Pd);
    HVX_Vector p_sum_veca = hvx_vec_reduce_sum_f32(HVX_OP_ADD_F32(Q6_V_lo_W(P_paira), Q6_V_hi_W(P_paira)));
    HVX_Vector p_sum_vecb = hvx_vec_reduce_sum_f32(HVX_OP_ADD_F32(Q6_V_lo_W(P_pairb), Q6_V_hi_W(P_pairb)));
    HVX_Vector p_sum_vecc = hvx_vec_reduce_sum_f32(HVX_OP_ADD_F32(Q6_V_lo_W(P_pairc), Q6_V_hi_W(P_pairc)));
    HVX_Vector p_sum_vecd = hvx_vec_reduce_sum_f32(HVX_OP_ADD_F32(Q6_V_lo_W(P_paird), Q6_V_hi_W(P_paird)));

    *S_veca = HVX_OP_ADD_F32(HVX_OP_MUL_F32(*S_veca, ms_veca), p_sum_veca);
    *S_vecb = HVX_OP_ADD_F32(HVX_OP_MUL_F32(*S_vecb, ms_vecb), p_sum_vecb);
    *S_vecc = HVX_OP_ADD_F32(HVX_OP_MUL_F32(*S_vecc, ms_vecc), p_sum_vecc);
    *S_vecd = HVX_OP_ADD_F32(HVX_OP_MUL_F32(*S_vecd, ms_vecd), p_sum_vecd);
    P_out[0] = Pa; P_out[1] = Pb; P_out[2] = Pc; P_out[3] = Pd;
    ms_out[0] = ms_veca; ms_out[1] = ms_vecb; ms_out[2] = ms_vecc; ms_out[3] = ms_vecd;
}

// (plan kernels.fa_softmax=f32): the exact-softmax variant of the body below
static __attribute__((noinline)) void md_fa_bo_sfm1x_ex(const struct md_fa_bo_head * h, HVX_Vector * S_vec, HVX_Vector * M_vec,
                                                     const HVX_Vector slope_vec, HVX_Vector scores0, HVX_Vector scores1,
                                                     const uint8_t * v_base, const __fp16 * m_base, bool mask,
                                                     uint32_t current_block_size, HVX_Vector * P_out, HVX_Vector * ms_out) {
    HVX_Vector m_vals_f16 = Q6_V_vzero();
    if (mask) m_vals_f16 = *(const HVX_UVector *) m_base;
    (void) h; (void) v_base; (void) current_block_size;   // full 64-position blocks only (the caller's xb)
    md_fa_sfm_exact(S_vec, M_vec, scores0, scores1, mask, m_vals_f16, slope_vec, P_out, ms_out);
}

// FA (HTP_F2_FAPVX): the softmax part of md_fa_bo_post2 (same statements up to P and ms of both heads)
static __attribute__((noinline)) void md_fa_bo_sfm2x_ex(const struct md_fa_bo_head * ha, const struct md_fa_bo_head * hb,
                                                     HVX_Vector * S_veca, HVX_Vector * M_veca, HVX_Vector * S_vecb, HVX_Vector * M_vecb,
                                                     const HVX_Vector slope_veca, const HVX_Vector slope_vecb, const HVX_Vector * sc,
                                                     const uint8_t * v_base, const __fp16 * m_base, bool mask,
                                                     uint32_t current_block_size, HVX_Vector * P_out, HVX_Vector * ms_out) {
    HVX_Vector m_vals_f16 = Q6_V_vzero();
    if (mask) m_vals_f16 = *(const HVX_UVector *) m_base;
    (void) ha; (void) hb; (void) v_base; (void) current_block_size;
    md_fa_sfm_exact(S_veca, M_veca, sc[0], sc[1], mask, m_vals_f16, slope_veca, &P_out[0], &ms_out[0]);
    md_fa_sfm_exact(S_vecb, M_vecb, sc[2], sc[3], mask, m_vals_f16, slope_vecb, &P_out[1], &ms_out[1]);
}

// FA (HTP_F2_FASFM4): the softmax part of the four heads of a GQA-4 group in one body (md_fa_bo_sfm2x statements for heads a..d)
static __attribute__((noinline)) void md_fa_bo_sfm4x_ex(const struct md_fa_bo_head * const * hh, HVX_Vector * S_v, HVX_Vector * M_v,
                                                     const HVX_Vector * slopes, const HVX_Vector * sc,
                                                     const uint8_t * v_base, const __fp16 * m_base, bool mask,
                                                     uint32_t current_block_size, HVX_Vector * P_out, HVX_Vector * ms_out) {
    HVX_Vector m_vals_f16 = Q6_V_vzero();
    if (mask) m_vals_f16 = *(const HVX_UVector *) m_base;
    (void) hh; (void) v_base; (void) current_block_size;
    for (uint32_t h = 0; h < 4; h++) {
        md_fa_sfm_exact(&S_v[h], &M_v[h], sc[2 * h], sc[2 * h + 1], mask, m_vals_f16, slopes[h], &P_out[h], &ms_out[h]);
    }
}

void md_pvx1(const uint8_t * v_base, size_t v_rs, const HVX_Vector * P, const HVX_Vector * ms, float * const * vkq);
void md_pvx2(const uint8_t * v_base, size_t v_rs, const HVX_Vector * P, const HVX_Vector * ms, float * const * vkq);
void md_pvx4(const uint8_t * v_base, size_t v_rs, const HVX_Vector * P, const HVX_Vector * ms, float * const * vkq);
void md_pvx64_1(const uint8_t * v_base, size_t v_rs, const HVX_Vector * P, const HVX_Vector * ms, float * const * vkq);   // LLAMA: DV 64
void md_pvx64_2(const uint8_t * v_base, size_t v_rs, const HVX_Vector * P, const HVX_Vector * ms, float * const * vkq);
void md_pvx64_4(const uint8_t * v_base, size_t v_rs, const HVX_Vector * P, const HVX_Vector * ms, float * const * vkq);

// the whole decode FA of one thread's rows [ir0, ir1) (md_sh path, K/V F16 resident in VTCM block by block)
// memdec (HTP_MD2_KVS): wait for the K and V records of block ib; thread 0 re-reads the rows this batch's SET_ROWS wrote
// into the block (after the block landed), the others wait for that; then the mask row (thread 0's prologue DMA)
MD_HOTZ
static __attribute__((noinline)) void md_fa_ring_wait(struct htp_fa_context * fx, unsigned int ith, uint32_t ib,
                                                      const uint8_t ** kb, const uint8_t ** vb) {
    struct htp_context * ctx = fx->octx->ctx;
    struct md_pf_state * pf = ctx->pf;
    const uint32_t k0 = fx->md_rk0 + 2 * ib;
    uint8_t * pk, * pv;
    if (md_ss.run) {   // schedule mode (md-step.c): the program of this worker yields the K and V items of the block (waits, fix-up of w0, releases are its instructions)
        const int32_t ik = md_ss_next(ctx, ith), iv = md_ss_next(ctx, ith);
        if (ik != (int32_t) k0 || iv != (int32_t) k0 + 1) { md_ss_fail(ctx, 10, (uint32_t) ik, k0); pk = pv = NULL; }
        else { pk = md_ss_item_ptr(k0); pv = md_ss_item_ptr(k0 + 1); }
        if (!pk || !pv) { pk = fx->md_sm; pv = fx->md_sm; }
        if (fx->octx->src[3]) md_fa_wait(fx->md_desc[0]);
        if (fx->md_cur && ib == (fx->md_cur_idx >> 6) && pk != fx->md_sm) {
            // FACUR: the current cell must not influence the cached pass at all. The agent's UDMA of this record races with the SET_ROWS UDMA of the row (benign race alias), so the
            // two ring rows of the cell are old, new or torn bytes. Zero-fill them after the record landed and before any QK: the landing is ordered by the WAIT_HW instruction that md_ss_next executed for this worker
            // before it returned the K / V items; thread 0 fills once, the others wait for md_curz (release / acquire). The rows then give score 0 (masked to -65504) and V = 0, identical in every run. (thread 0 has rows: checked at setup)
            const size_t rb = fx->octx->src[1]->nb[1]; const uint32_t r = fx->md_cur_idx & 63u;
            if (ith == 0) {
                memset(pk + (size_t) r * rb, 0, rb); memset(pv + (size_t) r * rb, 0, rb);
                __atomic_fetch_add(&md_cur_fills, 1u, __ATOMIC_RELAXED);
                asm volatile("syncht" ::: "memory");
                atomic_store_explicit(&fx->md_curz, 1, memory_order_release);
            } else {
                uint32_t spins = 0;
                while (!atomic_load_explicit(&fx->md_curz, memory_order_acquire)) {
                    if ((++spins & 1023u) == 0 && atomic_load_explicit(&md_ss.abort_site, memory_order_relaxed)) break;
                    if (spins > (64u << 20)) { md_ss_fail(ctx, 32, ib, ith); break; }
                }
            }
        }
        *kb = pk; *vb = pv;
        return;
    }
    if (fx->md_kvw) {   // memdec: side block md_rk0 + ib in window slot (md_rk0 + ib) % kvw_slots
        const uint32_t sb = fx->md_rk0 + ib, slot = sb % pf->kvw_slots;
        uint32_t spins = 0;
        pk = pv = NULL;
        uint64_t md_wd_1893 = 0;
        while (atomic_load_explicit(&pf->kvw_slot[slot].seq, memory_order_acquire) != sb) { MD_WD(md_wd_1893, 101893, 0);
            if ((++spins & 0xfffff) == 0 && (atomic_load_explicit(&pf->err, memory_order_relaxed) || spins > (64u << 20))) {
                md_pf_fail(pf, 11, sb); break;
            }
        }
        if (!atomic_load_explicit(&pf->err, memory_order_relaxed)) {
            volatile dma_descriptor_2d * kd = pf->kvw_slot[slot].kd, * vd = pf->kvw_slot[slot].vd;
            uint64_t md_wd_1900 = 0;
            while (!kd->done || !vd->done) { MD_WD(md_wd_1900, 101900, 0);
                dmpoll();
                if ((++spins & 0xfffff) == 0 && (atomic_load_explicit(&pf->err, memory_order_relaxed) || spins > (64u << 20))) {
                    md_pf_fail(pf, 12, sb); break;
                }
            }
            pk = pf->kvw_buf + (size_t) slot * HTP_RING_SLOT;
            pv = pk + (size_t) 64 * fx->md_rp->kv_nb1;
        }
        goto md_have_kv;
    }
    if (ith == pf->agent_id) {
        // FA on all threads: the DMA agent itself is a FA thread; it issues (its hook) until both records are in flight
        for (uint32_t j = 0; j < 2; j++) {
            struct md_pf_rec * r = &pf->rec[(k0 + j) & (MD_PF_TMAX - 1)];
            uint32_t spins = 0;
            uint64_t md_wd_1916 = 0;
            while (atomic_load_explicit(&r->seq, memory_order_acquire) != k0 + j || !r->desc->done) { MD_WD(md_wd_1916, 101916, 0);
                md_pf_agent_hook(ctx);   // keeps the stream going while this thread waits for its K/V
                if (++spins > (16u << 20) || atomic_load_explicit(&pf->err, memory_order_relaxed)) break;
            }
        }
    }
    pk = md_pf_wait_tile(pf, k0);
    pv = md_pf_wait_tile(pf, k0 + 1);
md_have_kv:
    if (!pk || !pv) { pk = fx->md_sm; pv = fx->md_sm; }   // agent error (reported): results are not used
    if (fx->md_fix_n[ib]) {
        if (ith == 0) {
            dma_queue * q = ctx->dma[0];
            for (uint32_t i = fx->md_fix_s[ib]; i < (uint32_t) fx->md_fix_s[ib] + fx->md_fix_n[ib]; i++) {
                volatile dma_descriptor_2d * d = &q->ring0->desc[q->ring0->push_idx];
                const uint32_t b = fx->md_fix_b[i];
                dma_queue_push(q, dma_make_data((fx->md_fix_kv[i] ? pv : pk) + fx->md_fix_off[i], fx->md_fix_src[i]), b, b, b, 1);
                fx->md_extra++;
                md_fa_wait(d);
            }
            atomic_store_explicit(&fx->md_fixed[ib], 1, memory_order_release);
        } else {
            uint32_t spins = 0;
            uint64_t md_wd_1939 = 0;
            while (!atomic_load_explicit(&fx->md_fixed[ib], memory_order_acquire)) { MD_WD(md_wd_1939, 101939, 0);
                dmpoll();
                if (++spins > (64u << 20)) { md_ss_fail(ctx, 38, ib, ith); break; }   // 2.2: no silent break
            }
        }
    }
    if (fx->octx->src[3]) md_fa_wait(fx->md_desc[0]);
    if (fx->md_cur && ib == (fx->md_cur_idx >> 6) && pk != fx->md_sm) {
        // FACUR on the stream engine (FK, as the schedule-mode branch above): the record holding the current cell raced with (or preceded) the SET_ROWS write
        // that row, so its two rows are old, new or torn bytes; thread 0 zero-fills them after the record landed and before any QK (the others wait for md_curz). The cell is
        // -inf in the VTCM mask copy (md_fa_issue), so the cached pass gets score -65504 / V = 0 there; md_fa_cur_merge adds the current row from the VTCM copy last.
        const size_t rb = fx->octx->src[1]->nb[1]; const uint32_t r = fx->md_cur_idx & 63u;
        if (ith == 0) {
            memset(pk + (size_t) r * rb, 0, rb); memset(pv + (size_t) r * rb, 0, rb);
            __atomic_fetch_add(&md_cur_fills, 1u, __ATOMIC_RELAXED);
            asm volatile("syncht" ::: "memory");
            atomic_store_explicit(&fx->md_curz, 1, memory_order_release);
        } else {
            uint32_t spins = 0;
            while (!atomic_load_explicit(&fx->md_curz, memory_order_acquire)) {
                if (++spins > (64u << 20) || ((spins & 1023u) == 0 && atomic_load_explicit(&pf->err, memory_order_relaxed))) { md_ss_fail(ctx, 32, ib, ith); break; }
            }
        }
    }
    *kb = pk; *vb = pv;
}
// schedule mode: FIXUP instruction of w0's program for the K or V item `item` of this FA (SET_ROWS ran before this op): copy the rows this step wrote into the
// block's slot, wait for the copy (the program signals the other workers after it). A block without a new row is a no-op.
static void md_fa_ss_fixup(struct htp_context * ctx, uint32_t item, void * arg) {
    struct htp_fa_context * fx = (struct htp_fa_context *) arg;
    const uint32_t j = item - fx->md_rk0, ib = j >> 1, kv = j & 1;
    if (item < fx->md_rk0 || ib >= fx->n_blocks) { md_ss_fail(ctx, 11, item, fx->md_rk0); return; }
    if (md_ss_inject_fixq(ctx, item)) return;
    uint8_t * slot = md_ss_item_ptr(item);
    dma_queue * q = ctx->dma[0];
    // all re-read DMAs of the item go out back to back; one wait for the last (one chain completes in order, 9j): one DMA latency per item instead of one per row and head
    // the fix-up chain sits on the critical path from the last qkv tile to the end of the FA (the weight stream runs ahead of it by one ring)
    volatile dma_descriptor_2d * last = NULL;
    for (uint32_t i = fx->md_fix_s[ib]; i < (uint32_t) fx->md_fix_s[ib] + fx->md_fix_n[ib]; i++) {
        if (fx->md_fix_kv[i] != kv) continue;
        last = &q->ring0->desc[q->ring0->push_idx];
        const uint32_t b = fx->md_fix_b[i];
        if (!dma_queue_push(q, dma_make_data(slot + fx->md_fix_off[i], fx->md_fix_src[i]), b, b, b, 1)) { md_ss_fail(ctx, 16, item, i); return; }   // C7 in the engine: the queue of w0 is full (descriptors were not popped): die with a reason code, never drop the copy
        fx->md_extra++;
    }
    if (last && !md_fa_wait(last)) { md_ss_fail(ctx, 16, item, 0xffffu); return; }
}
// FIXUPR: does the block of `item` hold rows of this step for its kind (K or V)? Otherwise md_fa_ss_fixup would return at once. Out-of-range items answer true so that the handler reports them (reason 11).
static bool md_fa_ss_fixup_need(struct htp_context * ctx, uint32_t item, void * arg) {
    const struct htp_fa_context * fx = (const struct htp_fa_context *) arg;
    if (item < fx->md_rk0) return true;
    const uint32_t j = item - fx->md_rk0, ib = j >> 1, kv = j & 1;
    if (ib >= fx->n_blocks) return true;
    for (uint32_t i = fx->md_fix_s[ib], e = i + fx->md_fix_n[ib]; i < e; i++) if (fx->md_fix_kv[i] == kv) return true;
    return false;
}
// all threads with rows finished block ib: its K and V records go back to the agent ring
MD_HOTZ
static __attribute__((noinline)) void md_fa_ring_done(struct htp_fa_context * fx, uint32_t ib) {
    hex_ord_rel();   // plan step.release_fence / step.ord: this thread's HVX reads of the block's K/V cells are complete before the cells may be released
    const uint32_t n = atomic_fetch_add_explicit(&fx->md_blk_cnt[ib], 1, memory_order_acq_rel) + 1;
    if (n == fx->md_npart && fx->md_kvw) {   // memdec: blocks finish in order (every thread runs them in order)
        struct md_pf_state * pf = fx->octx->ctx->pf;
        atomic_fetch_add_explicit(&fx->md_rp->consumed, 1, memory_order_acq_rel);
        atomic_fetch_add_explicit(&pf->kvw_rel, 1, memory_order_acq_rel);
    } else if (n == fx->md_npart) {
        struct md_pf_state * pf = fx->octx->ctx->pf;
        md_pf_release_tile(pf, fx->md_rk0 + 2 * ib);
        md_pf_release_tile(pf, fx->md_rk0 + 2 * ib + 1);
        atomic_fetch_add_explicit(&fx->md_rp->consumed, 2, memory_order_acq_rel);
    }
}

static __attribute__((noinline)) void md_fa_thread_bo(struct htp_fa_context * factx, unsigned int ith, uint32_t ir0, uint32_t ir1) {
    const struct htp_ops_context * octx = factx->octx;
    const struct htp_tensor * q     = octx->src[0];
    const struct htp_tensor * k     = octx->src[1];
    const struct htp_tensor * v     = octx->src[2];
    const struct htp_tensor * mask  = octx->src[3];
    const struct htp_tensor * sinks = octx->src[4];
    const struct htp_tensor * dst   = octx->dst;

    const uint32_t neq1 = q->ne[1], neq2 = q->ne[2];
    const uint32_t nek1 = k->ne[1];
    const uint32_t nbk1 = k->nb[1], nbk2 = k->nb[2];
    const uint32_t nbv1 = v->nb[1], nbv2 = v->nb[2];
    const uint32_t DK = k->ne[0], DV = v->ne[0];
    const size_t size_q_row = DK * ((q->type == HTP_TYPE_F32) ? 4 : 2);
    const size_t k_rs = k->nb[1], v_rs = v->nb[1];
    // the pair body compiled here does not reproduce the bits of the inlined FAG2 body of flash_attn_ext_f16_thread
    // (-mllvm -enable-xqf-gen: sf ops are lowered to qf32 sequences whose intermediate rounding depends on the code
    // around them), so the bit-identical default is the single-head body for every head
    const bool md_g2 = (octx->ctx->md_flags & HTP_MD_FAG2) && (octx->ctx->md_flags2 & HTP_MD2_FABOG2) &&
                       DK == 128 && DV == 128 && !factx->has_softcap;
    const bool qk2   = (octx->ctx->md_flags2 & HTP_MD2_FAQK2) != 0;
    const bool g2b   = (octx->ctx->md_flags & HTP_MD_FAG2) && (octx->ctx->md_flags2 & HTP_MD2_FABOG2B) && DK == 128 && DV == 128 &&
                       !factx->has_softcap;
    const bool kvtr  = (octx->ctx->md_flags2 & HTP_MD2_KVTRACE) != 0;

    struct htp_thread_trace * tr = &octx->ctx->trace[ith];
    uint8_t * spad_q = factx->spad_q + factx->size_q_block * ith;
    uint8_t * spad_a = factx->spad_a + factx->size_vkq_acc * ith;
    const size_t size_vkq_acc_single = hex_round_up(DV * sizeof(float), 128);

    // head groups of this thread: same grouping rule as flash_attn_ext_f16_thread (neq1 == 1, broadcast mask)
    const uint32_t n_rows = ir1 - ir0;   // <= FA_HVX_G_MAX (checked by the caller)
    struct md_fa_bo_head hd[FA_HVX_G_MAX];
    HVX_Vector S_vec[FA_HVX_G_MAX] __attribute__((aligned(128)));
    HVX_Vector M_vec[FA_HVX_G_MAX] __attribute__((aligned(128)));
    HVX_Vector slope_vecs[FA_HVX_G_MAX] __attribute__((aligned(128)));
    uint32_t grp_start[FA_HVX_G_MAX], grp_len[FA_HVX_G_MAX], grp_ik2[FA_HVX_G_MAX], grp_iv2[FA_HVX_G_MAX];
    uint32_t n_grp = 0;
    for (uint32_t ir = ir0; ir < ir1; ) {
        const uint32_t iq2 = ir;                                   // neq1 == neq3 == 1: row = head
        const uint32_t ik2 = fastdiv(iq2, &factx->broadcast_rk2);
        const uint32_t iv2 = fastdiv(iq2, &factx->broadcast_rv2);
        uint32_t G_local = 1;
        while (ir + G_local < ir1 && G_local < FA_HVX_G_MAX &&
               fastdiv(ir + G_local, &factx->broadcast_rk2) == ik2 && fastdiv(ir + G_local, &factx->broadcast_rv2) == iv2) {
            G_local++;
        }
        grp_start[n_grp] = ir - ir0; grp_len[n_grp] = G_local; grp_ik2[n_grp] = ik2; grp_iv2[n_grp] = iv2; n_grp++;
        ir += G_local;
    }
    for (uint32_t s = 0; s < n_rows; s++) {
        const uint32_t r = ir0 + s;
        hd[s].head = r;
        hd[s].q    = spad_q + s * factx->size_q_row_padded;
        hd[s].vkq  = (float *) (spad_a + s * size_vkq_acc_single);
        slope_vecs[s] = hvx_vec_splat_f16(factx->slopes[r]);
        S_vec[s] = hvx_vec_splat_f32(0.0f);
        M_vec[s] = hvx_vec_splat_f32(HTP_FA_M_INITIAL_VAL);
        hvx_splat_f32_a((uint8_t *) hd[s].vkq, 0, DV);
        const dma_addr_t q_row_ptr = q->data + r * q->nb[2];
        if (factx->is_q_fp32) {
            // DMACOH[op-flush]: Q row of the op: produced by the RoPE op (UDMA output) of the same layer; the op prologue htp_tensor_flush_all invalidates it (main.c); under step.l2all the Q DMA is an HVX copy through L2 (dma_queue_push_fresh)
            hvx_copy_f16_f32_au(hd[s].q, (const uint8_t *) (uintptr_t) q_row_ptr, DK);
        } else {
            // DMACOH[op-flush]: Q row of the op: produced by the RoPE op (UDMA output) of the same layer; the op prologue htp_tensor_flush_all invalidates it (main.c); under step.l2all the Q DMA is an HVX copy through L2 (dma_queue_push_fresh)
            memcpy(hd[s].q, (const uint8_t *) (uintptr_t) q_row_ptr, size_q_row);
        }
    }

    const bool seq = (octx->ctx->md_flags2 & HTP_MD2_FABOSEQ) != 0;   // debug: group-outer order
    for (uint32_t it = 0; it < (seq ? n_grp * factx->n_blocks : factx->n_blocks); ++it) {
        const uint32_t ib = seq ? it % factx->n_blocks : it;
        const uint32_t ic_start = ib * FLASH_ATTN_BLOCK_SIZE;
        const uint32_t current_block_size = MIN(FLASH_ATTN_BLOCK_SIZE, nek1 - ic_start);
        const uint8_t * md_kb = factx->md_sk + (size_t) ic_start * nbk1;
        const uint8_t * md_vb = factx->md_sv + (size_t) ic_start * nbv1;
        if (factx->md_ring) {   // memdec (KVS)
            if (it) md_fa_ring_done(factx, ib - 1);
            md_fa_ring_wait(factx, ith, ib, &md_kb, &md_vb);
        } else if (!factx->md_all) {
            const uint32_t d0 = mask ? 1 : 0;
            if (kvtr) htp_trace_event_start(tr, HTP_TRACE_EVT_MD_KV, ib);
            MD_FA_YIELD(factx, ith, factx->md_desc[d0 + 2 * ib + 1]);
            if (mask) md_fa_wait(factx->md_desc[0]);
            md_fa_wait(factx->md_desc[d0 + 2 * ib]);
            md_fa_wait(factx->md_desc[d0 + 2 * ib + 1]);
            if (kvtr) htp_trace_event_stop(tr, HTP_TRACE_EVT_MD_KV, ib);
        }
        const __fp16 * m_base = mask ? (const __fp16 *) factx->md_sm + ic_start : NULL;
        for (uint32_t gi = seq ? it / factx->n_blocks : 0; gi < (seq ? it / factx->n_blocks + 1 : n_grp); gi++) {
            const uint32_t s0 = grp_start[gi];
            const uint8_t * k_base = md_kb + (size_t) grp_ik2[gi] * nbk2;
            const uint8_t * v_base = md_vb + (size_t) grp_iv2[gi] * nbv2;
            if (md_g2 && grp_len[gi] == 2 && (octx->ctx->md_flags2 & HTP_MD2_FADBG)) {
                HVX_Vector sv[4] __attribute__((aligned(128)));
                HVX_Vector rq[4] __attribute__((aligned(128)));
                uint8_t acc0[2 * 512] __attribute__((aligned(128)));
                uint8_t accr[2 * 512] __attribute__((aligned(128)));
                sv[0] = S_vec[s0]; sv[1] = S_vec[s0 + 1]; sv[2] = M_vec[s0]; sv[3] = M_vec[s0 + 1];
                memcpy(acc0, hd[s0].vkq, 512); memcpy(acc0 + 512, hd[s0 + 1].vkq, 512);
                md_fa_bo_pair(factx, tr, ir0 + s0, &hd[s0], &S_vec[s0], &M_vec[s0], &slope_vecs[s0], k_base, v_base, m_base,
                              mask != NULL, current_block_size, k_rs, v_rs, DK);
                rq[0] = S_vec[s0]; rq[1] = S_vec[s0 + 1]; rq[2] = M_vec[s0]; rq[3] = M_vec[s0 + 1];
                memcpy(accr, hd[s0].vkq, 512); memcpy(accr + 512, hd[s0 + 1].vkq, 512);
                S_vec[s0] = sv[0]; S_vec[s0 + 1] = sv[1]; M_vec[s0] = sv[2]; M_vec[s0 + 1] = sv[3];
                memcpy(hd[s0].vkq, acc0, 512); memcpy(hd[s0 + 1].vkq, acc0 + 512, 512);
                for (uint32_t g = 0; g < 2; g++) {
                    md_fa_bo_single(factx, tr, ir0 + s0 + g, &hd[s0 + g], &S_vec[s0 + g], &M_vec[s0 + g], slope_vecs[s0 + g],
                                    k_base, v_base, m_base, mask != NULL, current_block_size, k_rs, v_rs, DK, DV, false);
                }
                const uint32_t * a = (const uint32_t *) rq, * b = (const uint32_t *) S_vec;
                uint32_t bad = 0, what = 0, va = 0, vb = 0;
                const float sr0 = hvx_vec_get_f32(rq[0]), sq0 = hvx_vec_get_f32(S_vec[s0]);
                const float mr0 = hvx_vec_get_f32(rq[2]), mq0 = hvx_vec_get_f32(M_vec[s0]);
                if (memcmp(&sr0, &sq0, 4)) { bad = 1; what = 1; memcpy(&va, &sr0, 4); memcpy(&vb, &sq0, 4); }
                if (!bad && memcmp(&mr0, &mq0, 4)) { bad = 1; what = 2; memcpy(&va, &mr0, 4); memcpy(&vb, &mq0, 4); }
                if (!bad) for (uint32_t w = 0; w < 256; w++) {
                    const uint32_t x = ((const uint32_t *) accr)[w];
                    const uint32_t y = (w < 128) ? ((const uint32_t *) hd[s0].vkq)[w] : ((const uint32_t *) hd[s0 + 1].vkq)[w - 128];
                    if (x != y) { bad = 1; what = 3 + (w << 4); va = x; vb = y; break; }
                }
                (void) a; (void) b;
                if (bad) {
                    if (atomic_fetch_add(&md_fa_dbg[0], 1) == 0) {
                        atomic_store(&md_fa_dbg[1], (ib << 16) | (ith << 12) | what);
                        atomic_store(&md_fa_dbg[2], va);
                        atomic_store(&md_fa_dbg[3], vb);
                    }
                }
                atomic_fetch_add(&md_fa_dbg[4], 1);
                // continue with the pair results (same as without the check)
                S_vec[s0] = rq[0]; S_vec[s0 + 1] = rq[1]; M_vec[s0] = rq[2]; M_vec[s0 + 1] = rq[3];
                memcpy(hd[s0].vkq, accr, 512); memcpy(hd[s0 + 1].vkq, accr + 512, 512);
            } else if (g2b && grp_len[gi] == 2) {
                md_fa_bo_pair2(factx, tr, ir0 + s0, &hd[s0], &S_vec[s0], &M_vec[s0], &slope_vecs[s0], k_base, v_base, m_base,
                               mask != NULL, current_block_size, k_rs, v_rs, DK, DV);
            } else if (md_g2 && grp_len[gi] == 2) {
                md_fa_bo_pair(factx, tr, ir0 + s0, &hd[s0], &S_vec[s0], &M_vec[s0], &slope_vecs[s0], k_base, v_base, m_base,
                              mask != NULL, current_block_size, k_rs, v_rs, DK);
            } else {
                for (uint32_t g = 0; g < grp_len[gi]; g++) {
                    md_fa_bo_single(factx, tr, ir0 + s0 + g, &hd[s0 + g], &S_vec[s0 + g], &M_vec[s0 + g], slope_vecs[s0 + g],
                                    k_base, v_base, m_base, mask != NULL, current_block_size, k_rs, v_rs, DK, DV, qk2);
                }
            }
        }
    }

    if (factx->md_ring && factx->n_blocks) md_fa_ring_done(factx, factx->n_blocks - 1);   // memdec (KVS)

    for (uint32_t s = 0; s < n_rows; s++) {
        const uint32_t head_ir = ir0 + s;
        const uint32_t h = hd[s].head;
        float * VKQ32 = hd[s].vkq;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, head_ir);

        float M = hvx_vec_get_f32(M_vec[s]);
        float S = hvx_vec_get_f32(S_vec[s]);

        if (sinks) {
            const float sk = factx->spad_sinks[h];

            float vs = 1.0f;

            if (sk > M) {
                HVX_Vector diff_vec = hvx_vec_splat_f32(M - sk);
                HVX_Vector ms_vec   = hvx_vec_exp_f32(diff_vec);
                hvx_scale_vec_f32_aa((uint8_t *) VKQ32, (const uint8_t *) VKQ32, DV, ms_vec);

                float ms = hvx_vec_get_f32(ms_vec);
                S = S * ms + vs;
            } else {
                HVX_Vector diff_vec = hvx_vec_splat_f32(sk - M);
                vs = hvx_vec_get_f32(hvx_vec_exp_f32(diff_vec));
                S += vs;
            }
        }

        const float S_inv = S == 0.0f ? 0.0f : 1.0f/S;
        hvx_scale_f32_aa((uint8_t *) VKQ32, (const uint8_t *) VKQ32, DV, S_inv);

        uint8_t * dst_ptr = (uint8_t *) dst->data + h * dst->nb[1];

        if (dst->type == HTP_TYPE_F32) {
            hvx_copy_f32_ua(dst_ptr, (uint8_t *) VKQ32, DV);
        } else if (dst->type == HTP_TYPE_F16) {
            hvx_copy_f16_f32_ua(dst_ptr, (uint8_t *) VKQ32, DV);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, head_ir);
    }
}

// (HTP_MD2_FABOS2): copy of md_fa_thread_bo with the two-head pair body (md_fa_thread_bo itself is left unchanged)
MD_HOTZ
static __attribute__((noinline)) void md_fa_thread_bo_s2(struct htp_fa_context * factx, unsigned int ith, uint32_t ir0, uint32_t ir1) {
    const struct htp_ops_context * octx = factx->octx;
    const struct htp_tensor * q     = octx->src[0];
    const struct htp_tensor * k     = octx->src[1];
    const struct htp_tensor * v     = octx->src[2];
    const struct htp_tensor * mask  = octx->src[3];
    const struct htp_tensor * sinks = octx->src[4];
    const struct htp_tensor * dst   = octx->dst;

    const uint32_t neq1 = q->ne[1], neq2 = q->ne[2];
    const uint32_t nek1 = k->ne[1];
    const uint32_t nbk1 = k->nb[1], nbk2 = k->nb[2];
    const uint32_t nbv1 = v->nb[1], nbv2 = v->nb[2];
    const uint32_t DK = k->ne[0], DV = v->ne[0];
    const size_t size_q_row = DK * ((q->type == HTP_TYPE_F32) ? 4 : 2);
    const size_t k_rs = k->nb[1], v_rs = v->nb[1];
    // the pair body compiled here does not reproduce the bits of the inlined FAG2 body of flash_attn_ext_f16_thread
    // (-mllvm -enable-xqf-gen: sf ops are lowered to qf32 sequences whose intermediate rounding depends on the code
    // around them), so the bit-identical default is the single-head body for every head
    const bool md_g2 = (octx->ctx->md_flags & HTP_MD_FAG2) && (octx->ctx->md_flags2 & HTP_MD2_FABOG2) &&
                       DK == 128 && DV == 128 && !factx->has_softcap;
    const bool qk2   = (octx->ctx->md_flags2 & HTP_MD2_FAQK2) != 0;
    const bool g2b   = (octx->ctx->md_flags & HTP_MD_FAG2) && (octx->ctx->md_flags2 & HTP_MD2_FABOG2B) && DK == 128 && DV == 128 &&
                       !factx->has_softcap;
    const bool kvtr  = (octx->ctx->md_flags2 & HTP_MD2_KVTRACE) != 0;
    const bool s2    = (octx->ctx->md_flags2 & HTP_MD2_FABOS2) && qk2 && DK == 128 && DV == 128 && !factx->has_softcap;
    const bool s3    = s2 && (octx->ctx->md_flags2 & HTP_MD2_FABOS3) && !(octx->ctx->md_flags2 & HTP_MD2_FABOSEQ);

    struct htp_thread_trace * tr = &octx->ctx->trace[ith];
    uint8_t * spad_q = factx->spad_q + factx->size_q_block * ith;
    uint8_t * spad_a = factx->spad_a + factx->size_vkq_acc * ith;
    const size_t size_vkq_acc_single = hex_round_up(DV * sizeof(float), 128);

    // head groups of this thread: same grouping rule as flash_attn_ext_f16_thread (neq1 == 1, broadcast mask)
    const uint32_t n_rows = ir1 - ir0;   // <= FA_HVX_G_MAX (checked by the caller)
    struct md_fa_bo_head hd[FA_HVX_G_MAX];
    HVX_Vector S_vec[FA_HVX_G_MAX] __attribute__((aligned(128)));
    HVX_Vector M_vec[FA_HVX_G_MAX] __attribute__((aligned(128)));
    HVX_Vector slope_vecs[FA_HVX_G_MAX] __attribute__((aligned(128)));
    uint32_t grp_start[FA_HVX_G_MAX], grp_len[FA_HVX_G_MAX], grp_ik2[FA_HVX_G_MAX], grp_iv2[FA_HVX_G_MAX];
    uint32_t n_grp = 0;
    for (uint32_t ir = ir0; ir < ir1; ) {
        const uint32_t iq2 = ir;                                   // neq1 == neq3 == 1: row = head
        const uint32_t ik2 = fastdiv(iq2, &factx->broadcast_rk2);
        const uint32_t iv2 = fastdiv(iq2, &factx->broadcast_rv2);
        uint32_t G_local = 1;
        while (ir + G_local < ir1 && G_local < FA_HVX_G_MAX &&
               fastdiv(ir + G_local, &factx->broadcast_rk2) == ik2 && fastdiv(ir + G_local, &factx->broadcast_rv2) == iv2) {
            G_local++;
        }
        grp_start[n_grp] = ir - ir0; grp_len[n_grp] = G_local; grp_ik2[n_grp] = ik2; grp_iv2[n_grp] = iv2; n_grp++;
        ir += G_local;
    }
    for (uint32_t s = 0; s < n_rows; s++) {
        const uint32_t r = ir0 + s;
        hd[s].head = r;
        hd[s].q    = spad_q + s * factx->size_q_row_padded;
        hd[s].vkq  = (float *) (spad_a + s * size_vkq_acc_single);
        slope_vecs[s] = hvx_vec_splat_f16(factx->slopes[r]);
        S_vec[s] = hvx_vec_splat_f32(0.0f);
        M_vec[s] = hvx_vec_splat_f32(HTP_FA_M_INITIAL_VAL);
        hvx_splat_f32_a((uint8_t *) hd[s].vkq, 0, DV);
        const dma_addr_t q_row_ptr = q->data + r * q->nb[2];
        if (factx->is_q_fp32) {
            // DMACOH[op-flush]: Q row of the op: produced by the RoPE op (UDMA output) of the same layer; the op prologue htp_tensor_flush_all invalidates it (main.c); under step.l2all the Q DMA is an HVX copy through L2 (dma_queue_push_fresh)
            hvx_copy_f16_f32_au(hd[s].q, (const uint8_t *) (uintptr_t) q_row_ptr, DK);
        } else {
            // DMACOH[op-flush]: Q row of the op: produced by the RoPE op (UDMA output) of the same layer; the op prologue htp_tensor_flush_all invalidates it (main.c); under step.l2all the Q DMA is an HVX copy through L2 (dma_queue_push_fresh)
            memcpy(hd[s].q, (const uint8_t *) (uintptr_t) q_row_ptr, size_q_row);
        }
    }

    const bool seq = (octx->ctx->md_flags2 & HTP_MD2_FABOSEQ) != 0;   // debug: group-outer order
    for (uint32_t it = 0; it < (seq ? n_grp * factx->n_blocks : factx->n_blocks); ++it) {
        const uint32_t ib = seq ? it % factx->n_blocks : it;
        const uint32_t ic_start = ib * FLASH_ATTN_BLOCK_SIZE;
        const uint32_t current_block_size = MIN(FLASH_ATTN_BLOCK_SIZE, nek1 - ic_start);
        const uint8_t * md_kb = factx->md_sk + (size_t) ic_start * nbk1;
        const uint8_t * md_vb = factx->md_sv + (size_t) ic_start * nbv1;
        if (factx->md_ring) {   // memdec (KVS)
            if (it) md_fa_ring_done(factx, ib - 1);
            md_fa_ring_wait(factx, ith, ib, &md_kb, &md_vb);
        } else if (!factx->md_all) {
            const uint32_t d0 = mask ? 1 : 0;
            if (kvtr) htp_trace_event_start(tr, HTP_TRACE_EVT_MD_KV, ib);
            MD_FA_YIELD(factx, ith, factx->md_desc[d0 + 2 * ib + 1]);
            if (mask) md_fa_wait(factx->md_desc[0]);
            md_fa_wait(factx->md_desc[d0 + 2 * ib]);
            md_fa_wait(factx->md_desc[d0 + 2 * ib + 1]);
            if (kvtr) htp_trace_event_stop(tr, HTP_TRACE_EVT_MD_KV, ib);
        }
        const __fp16 * m_base = mask ? (const __fp16 *) factx->md_sm + ic_start : NULL;
        if (s3 && n_grp == 2 && grp_len[0] + grp_len[1] == 3) {
            const uint32_t gp = grp_len[0] == 2 ? 0 : 1, gs = 1 - gp, sp = grp_start[gp], ss = grp_start[gs];
            md_fa_bo_single3(factx, &hd[sp], &hd[sp + 1], &hd[ss], &S_vec[sp], &M_vec[sp], &S_vec[sp + 1], &M_vec[sp + 1],
                             &S_vec[ss], &M_vec[ss], slope_vecs[sp], slope_vecs[sp + 1], slope_vecs[ss],
                             md_kb + (size_t) grp_ik2[gp] * nbk2,
                             md_vb + (size_t) grp_iv2[gp] * nbv2,
                             md_kb + (size_t) grp_ik2[gs] * nbk2,
                             md_vb + (size_t) grp_iv2[gs] * nbv2,
                             m_base, mask != NULL, current_block_size, k_rs, v_rs, DK);
            continue;
        }
        for (uint32_t gi = seq ? it / factx->n_blocks : 0; gi < (seq ? it / factx->n_blocks + 1 : n_grp); gi++) {
            const uint32_t s0 = grp_start[gi];
            const uint8_t * k_base = md_kb + (size_t) grp_ik2[gi] * nbk2;
            const uint8_t * v_base = md_vb + (size_t) grp_iv2[gi] * nbv2;
            if (md_g2 && grp_len[gi] == 2 && (octx->ctx->md_flags2 & HTP_MD2_FADBG)) {
                HVX_Vector sv[4] __attribute__((aligned(128)));
                HVX_Vector rq[4] __attribute__((aligned(128)));
                uint8_t acc0[2 * 512] __attribute__((aligned(128)));
                uint8_t accr[2 * 512] __attribute__((aligned(128)));
                sv[0] = S_vec[s0]; sv[1] = S_vec[s0 + 1]; sv[2] = M_vec[s0]; sv[3] = M_vec[s0 + 1];
                memcpy(acc0, hd[s0].vkq, 512); memcpy(acc0 + 512, hd[s0 + 1].vkq, 512);
                md_fa_bo_pair(factx, tr, ir0 + s0, &hd[s0], &S_vec[s0], &M_vec[s0], &slope_vecs[s0], k_base, v_base, m_base,
                              mask != NULL, current_block_size, k_rs, v_rs, DK);
                rq[0] = S_vec[s0]; rq[1] = S_vec[s0 + 1]; rq[2] = M_vec[s0]; rq[3] = M_vec[s0 + 1];
                memcpy(accr, hd[s0].vkq, 512); memcpy(accr + 512, hd[s0 + 1].vkq, 512);
                S_vec[s0] = sv[0]; S_vec[s0 + 1] = sv[1]; M_vec[s0] = sv[2]; M_vec[s0 + 1] = sv[3];
                memcpy(hd[s0].vkq, acc0, 512); memcpy(hd[s0 + 1].vkq, acc0 + 512, 512);
                for (uint32_t g = 0; g < 2; g++) {
                    md_fa_bo_single(factx, tr, ir0 + s0 + g, &hd[s0 + g], &S_vec[s0 + g], &M_vec[s0 + g], slope_vecs[s0 + g],
                                    k_base, v_base, m_base, mask != NULL, current_block_size, k_rs, v_rs, DK, DV, false);
                }
                const uint32_t * a = (const uint32_t *) rq, * b = (const uint32_t *) S_vec;
                uint32_t bad = 0, what = 0, va = 0, vb = 0;
                const float sr0 = hvx_vec_get_f32(rq[0]), sq0 = hvx_vec_get_f32(S_vec[s0]);
                const float mr0 = hvx_vec_get_f32(rq[2]), mq0 = hvx_vec_get_f32(M_vec[s0]);
                if (memcmp(&sr0, &sq0, 4)) { bad = 1; what = 1; memcpy(&va, &sr0, 4); memcpy(&vb, &sq0, 4); }
                if (!bad && memcmp(&mr0, &mq0, 4)) { bad = 1; what = 2; memcpy(&va, &mr0, 4); memcpy(&vb, &mq0, 4); }
                if (!bad) for (uint32_t w = 0; w < 256; w++) {
                    const uint32_t x = ((const uint32_t *) accr)[w];
                    const uint32_t y = (w < 128) ? ((const uint32_t *) hd[s0].vkq)[w] : ((const uint32_t *) hd[s0 + 1].vkq)[w - 128];
                    if (x != y) { bad = 1; what = 3 + (w << 4); va = x; vb = y; break; }
                }
                (void) a; (void) b;
                if (bad) {
                    if (atomic_fetch_add(&md_fa_dbg[0], 1) == 0) {
                        atomic_store(&md_fa_dbg[1], (ib << 16) | (ith << 12) | what);
                        atomic_store(&md_fa_dbg[2], va);
                        atomic_store(&md_fa_dbg[3], vb);
                    }
                }
                atomic_fetch_add(&md_fa_dbg[4], 1);
                // continue with the pair results (same as without the check)
                S_vec[s0] = rq[0]; S_vec[s0 + 1] = rq[1]; M_vec[s0] = rq[2]; M_vec[s0 + 1] = rq[3];
                memcpy(hd[s0].vkq, accr, 512); memcpy(hd[s0 + 1].vkq, accr + 512, 512);
            } else if (g2b && grp_len[gi] == 2) {
                md_fa_bo_pair2(factx, tr, ir0 + s0, &hd[s0], &S_vec[s0], &M_vec[s0], &slope_vecs[s0], k_base, v_base, m_base,
                               mask != NULL, current_block_size, k_rs, v_rs, DK, DV);
            } else if (md_g2 && grp_len[gi] == 2) {
                md_fa_bo_pair(factx, tr, ir0 + s0, &hd[s0], &S_vec[s0], &M_vec[s0], &slope_vecs[s0], k_base, v_base, m_base,
                              mask != NULL, current_block_size, k_rs, v_rs, DK);
            } else if (s2 && grp_len[gi] == 2) {
                md_fa_bo_single2(factx, tr, ir0 + s0, &hd[s0], &hd[s0 + 1], &S_vec[s0], &M_vec[s0], &S_vec[s0 + 1], &M_vec[s0 + 1],
                                 slope_vecs[s0], slope_vecs[s0 + 1], k_base, v_base, m_base, mask != NULL, current_block_size, k_rs, v_rs, DK);
            } else {
                for (uint32_t g = 0; g < grp_len[gi]; g++) {
                    md_fa_bo_single(factx, tr, ir0 + s0 + g, &hd[s0 + g], &S_vec[s0 + g], &M_vec[s0 + g], slope_vecs[s0 + g],
                                    k_base, v_base, m_base, mask != NULL, current_block_size, k_rs, v_rs, DK, DV, qk2);
                }
            }
        }
    }

    if (factx->md_ring && factx->n_blocks) md_fa_ring_done(factx, factx->n_blocks - 1);   // memdec (KVS)

    for (uint32_t s = 0; s < n_rows; s++) {
        const uint32_t head_ir = ir0 + s;
        const uint32_t h = hd[s].head;
        float * VKQ32 = hd[s].vkq;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, head_ir);

        float M = hvx_vec_get_f32(M_vec[s]);
        float S = hvx_vec_get_f32(S_vec[s]);

        if (sinks) {
            const float sk = factx->spad_sinks[h];

            float vs = 1.0f;

            if (sk > M) {
                HVX_Vector diff_vec = hvx_vec_splat_f32(M - sk);
                HVX_Vector ms_vec   = hvx_vec_exp_f32(diff_vec);
                hvx_scale_vec_f32_aa((uint8_t *) VKQ32, (const uint8_t *) VKQ32, DV, ms_vec);

                float ms = hvx_vec_get_f32(ms_vec);
                S = S * ms + vs;
            } else {
                HVX_Vector diff_vec = hvx_vec_splat_f32(sk - M);
                vs = hvx_vec_get_f32(hvx_vec_exp_f32(diff_vec));
                S += vs;
            }
        }

        const float S_inv = S == 0.0f ? 0.0f : 1.0f/S;
        hvx_scale_f32_aa((uint8_t *) VKQ32, (const uint8_t *) VKQ32, DV, S_inv);

        uint8_t * dst_ptr = (uint8_t *) dst->data + h * dst->nb[1];

        if (dst->type == HTP_TYPE_F32) {
            hvx_copy_f32_ua(dst_ptr, (uint8_t *) VKQ32, DV);
        } else if (dst->type == HTP_TYPE_F16) {
            hvx_copy_f16_f32_ua(dst_ptr, (uint8_t *) VKQ32, DV);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, head_ir);
    }
}

// FA (HTP_F2_FAQKX): copy of md_fa_thread_bo_s2 whose per-block head work is md_qkx_block / md_qkx_block2 (QK) + md_fa_bo_post1 /
// md_fa_bo_post2 (softmax + PV) for full 64-row blocks with DK == DV == 128 and no softcap; other blocks run md_fa_bo_single.
// MDFADBG: every QKX score vector is checked bit for bit against md_dot_f16_f16_aa_rx32x2 (md_fa_dbg[0] mismatches, [1] first
// (block | thread | head), [2] / [3] first differing words, [4] checked vectors; memdec-bench cases 77 / 78).

// task 1.4 (V masked by the predicate): a V row whose mask is -inf / -65504 carries probability P = 0, but 0 * NaN or 0 * inf in the PV accumulate still poisons the accumulator.
// Before the PV kernels of a full block read the VTCM V ring, the rows whose mask halfword is at or below -32768 (f16 bits above 0xF7FF: -65504, -inf, NaN) are overwritten with zero, so masked lanes
// contribute an exact +0 whatever the cell held (never written, mid-flight UDMA write, stale DRAM). Clean data: such rows already hold zero or finite values times P = 0, so the result is bit-identical.
// Only the VTCM ring is touched (md_ring): its masked rows are by construction cells that are not attended in this step; a DDR-resident V (md_all) is never written.
// md_fa_vmask_rows reads the mask of the block once (vector compare, 32-word test) and returns non-zero when a masked row exists; the row stores only run then.
MD_HOTZ
static __attribute__((noinline)) uint32_t md_fa_vmask_rows(const __fp16 * m_base, uint8_t * mrow) {
    HVX_Vector mv = *(const HVX_UVector *) m_base;
    const HVX_VectorPred q = Q6_Q_vcmp_gt_VuhVuh(mv, Q6_Vh_vsplat_R(0xF7FF));
    HVX_Vector flags = Q6_V_vand_QR(q, 0x01010101u);   // byte k is 1 where the predicate bit k is set (2 bytes per halfword lane)
    *(HVX_Vector *) mrow = flags;
    const uint32_t * w = (const uint32_t *) mrow;
    uint32_t any = 0;
    for (uint32_t i = 0; i < 32; i++) any |= w[i];
    return any;
}
static inline void md_fa_vmask_zero(const uint8_t * mrow, uint8_t * v_base, size_t v_rs, uint32_t row_bytes) {
    for (uint32_t j = 0; j < 64; j++) {
        if (!mrow[2 * j]) continue;
        HVX_Vector * r = (HVX_Vector *) (v_base + (size_t) j * v_rs);
        for (uint32_t o = 0; o < row_bytes / 128; o++) r[o] = Q6_V_vzero();
    }
}
// KVL debug (MDFADBG): compare the scores of a library QK variant with the default body on the real data of the model (per head: out[2h] = rows 0..31, out[2h+1] = rows 32..63;
// only rows < valid). md_fa_dbg[5] = lanes with |diff| > 1e-3 max(|score|, 1), [6] = float bits of the largest |diff|, [7] = (block << 16 | head << 8 | lane) of it, [4] counts blocks
static __attribute__((noinline)) void md_kvl_cmp(const HVX_Vector * v, const HVX_Vector * d, int nh, uint32_t valid, uint32_t ib) {
    const float * a = (const float *) v, * b = (const float *) d;
    for (int h = 0; h < nh; h++) for (int r = 0; r < 64 && (uint32_t) r < valid; r++) {
        const int l = (h * 2 + r / 32) * 32 + r % 32;
        const float x = a[l], y = b[l];
        const float df = x > y ? x - y : y - x;
        const float sc = (y < 0 ? -y : y) > 1.0f ? (y < 0 ? -y : y) : 1.0f;
        if (!(df <= 1e-3f * sc)) atomic_fetch_add(&md_fa_dbg[5], 1);
        union { float f; uint32_t u; } u = { .f = df };
        if (u.u > atomic_load(&md_fa_dbg[6]) || df != df) { atomic_store(&md_fa_dbg[6], df != df ? 0x7fc00000u : u.u); atomic_store(&md_fa_dbg[7], (ib << 16) | (h << 8) | r); }
    }
    atomic_fetch_add(&md_fa_dbg[4], 1);
}


typedef void (*md_pv_fn)(const uint8_t *, size_t, const HVX_Vector *, const HVX_Vector *, float * const *);
static __attribute__((noinline)) void md_kvl_pv_cmp(md_pv_fn kf, md_pv_fn df, uint32_t nh, const uint8_t * v_base, size_t v_rs, const HVX_Vector * pp, const HVX_Vector * pm, float * const * acc, uint32_t dv) {
    float tmp[4][128] __attribute__((aligned(128)));
    float * ta[4];
    for (uint32_t h = 0; h < nh; h++) { memcpy(tmp[h], acc[h], dv * sizeof(float)); ta[h] = tmp[h]; }
    kf(v_base, v_rs, pp, pm, acc);
    df(v_base, v_rs, pp, pm, ta);
    for (uint32_t h = 0; h < nh; h++) for (uint32_t d = 0; d < dv; d++) {
        const uint32_t x = ((const uint32_t *) acc[h])[d], y = ((const uint32_t *) ta[h])[d];
        if (x != y) {
            atomic_fetch_add(&md_kvl_pv_dbg[1], 1);
            const float fx = acc[h][d], fy = ta[h][d]; const float df_ = fx > fy ? fx - fy : fy - fx;
            union { float f; uint32_t u; } u = { .f = df_ };
            if (u.u > atomic_load(&md_kvl_pv_dbg[2])) atomic_store(&md_kvl_pv_dbg[2], u.u);
        }
    }
    atomic_fetch_add(&md_kvl_pv_dbg[0], 1);
}

// debug (MDFADBG with kernels.fa_qk hmx): HMX scores v vs the x body d on the real data. md_fa_dbg[4] blocks, [5] lanes with |diff| > 1e-3 max(|ref|, 1)
// [6] float bits of the largest |diff|, [7] (block << 16 | head << 8 | lane) of it, [2] bits of the largest |ref|, [3] bits of |ref| at the largest |diff|,
// [0] bits of the largest |diff| among rows within 3 of their head's block max, [1] bits of that row's ref
MD_HOTZ
static __attribute__((noinline)) void md_hq_cmp(const HVX_Vector * v, const HVX_Vector * d, int nh, uint32_t valid, uint32_t ib) {
    const float * a = (const float *) v, * b = (const float *) d;
    for (int h = 0; h < nh; h++) {   // [0] / [1]: largest |diff| among the rows within 3 of the block's max of this head (the rows that carry softmax weight) and its ref
        float bm = -3.0e38f;
        for (int r = 0; r < 64 && (uint32_t) r < valid; r++) { const float y = b[(h * 2 + r / 32) * 32 + r % 32]; if (y > bm) bm = y; }
        for (int r = 0; r < 64 && (uint32_t) r < valid; r++) {
            const int l = (h * 2 + r / 32) * 32 + r % 32;
            if (b[l] < bm - 3.0f) continue;
            union { float f; uint32_t u; } u = { .f = __builtin_fabsf(a[l] - b[l]) }, w = { .f = b[l] };
            if (u.u > atomic_load(&md_fa_dbg[0])) { atomic_store(&md_fa_dbg[0], u.u); atomic_store(&md_fa_dbg[1], w.u); }
        }
    }
    for (int h = 0; h < nh; h++) for (int r = 0; r < 64 && (uint32_t) r < valid; r++) {
        const int l = (h * 2 + r / 32) * 32 + r % 32;
        const float x = a[l], y = b[l];
        const float df = __builtin_fabsf(x - y), ay = __builtin_fabsf(y);
        if (!(df <= 1e-3f * (ay > 1.0f ? ay : 1.0f))) atomic_fetch_add(&md_fa_dbg[5], 1);
        union { float f; uint32_t u; } u = { .f = df }, w = { .f = ay };
        if (w.u > atomic_load(&md_fa_dbg[2])) atomic_store(&md_fa_dbg[2], w.u);
        if (u.u > atomic_load(&md_fa_dbg[6]) || df != df) { atomic_store(&md_fa_dbg[6], df != df ? 0x7fc00000u : u.u); atomic_store(&md_fa_dbg[7], (ib << 16) | (h << 8) | r); atomic_store(&md_fa_dbg[3], w.u); }
    }
    atomic_fetch_add(&md_fa_dbg[4], 1);
}
static __attribute__((noinline)) void md_qkx_check(const struct htp_fa_context * factx, const uint8_t * q, const uint8_t * k_base, size_t k_rs,
                                                   uint32_t DK, HVX_Vector s0, HVX_Vector s1, uint32_t ib, unsigned int ith, uint32_t head) {
    HVX_Vector r[2] __attribute__((aligned(128)));
    HVX_Vector x[2] __attribute__((aligned(128)));
    md_dot_f16_f16_aa_rx32x2(q, k_base, k_rs, DK, factx->scale, &r[0], &r[1]);
    x[0] = s0; x[1] = s1;
    const uint32_t * a = (const uint32_t *) r, * b = (const uint32_t *) x;
    for (uint32_t w = 0; w < 64; w++) {
        if (a[w] != b[w]) {
            if (atomic_fetch_add(&md_fa_dbg[0], 1) == 0) {
                atomic_store(&md_fa_dbg[1], (ib << 16) | (ith << 12) | (head << 6) | w);
                atomic_store(&md_fa_dbg[2], a[w]);
                atomic_store(&md_fa_dbg[3], b[w]);
            }
            break;
        }
    }
    atomic_fetch_add(&md_fa_dbg[4], 1);
}

// FACUR: the current token's row as a final one-row block of the online softmax, per head, after every cached block. Fixed order, one thread per head.
// HVX version (the scalar version cost 5.3-5.7 us per head): the dot of the f16 Q row with the f16 K row in f32 (products exact, summed in qf32, lane reduction), the running maximum and the two
// exponentials with hvx_vec_exp_f32 (the function of the softmax bodies), P rounded once to f16 like the block weights, the accumulator row updated as acc * ms + p * v in f32 vectors. DK and DV are multiples of 64.
// q is the f16 Q row used by the cached pass (128-byte aligned), kc / vc the f16 K / V row of the head's KV head (any alignment: DDR cache rows, read through the cache).
static __attribute__((noinline)) void md_fa_cur_merge(const struct htp_fa_context * fx, const struct md_fa_bo_head * h, HVX_Vector * S_vec, HVX_Vector * M_vec,
                                                      float slope, const uint16_t * kc, const uint16_t * vc, uint32_t DK, uint32_t DV) {
    const HVX_Vector * qv = (const HVX_Vector *) h->q;
    HVX_Vector dot = Q6_V_vzero();
    for (uint32_t i = 0; i < DK / 64; i++) {
        const HVX_VectorPair qf = hvx_vec_f16_to_f32(qv[i]), kf = hvx_vec_f16_to_f32(*(const HVX_UVector *) (kc + 64 * i));
        dot = Q6_Vqf32_vadd_Vqf32Vqf32(dot, Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(qf), Q6_V_lo_W(kf)));
        dot = Q6_Vqf32_vadd_Vqf32Vqf32(dot, Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(qf), Q6_V_hi_W(kf)));
    }
    const HVX_Vector sum = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(dot));   // the sum in every lane
    const HVX_Vector s   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(sum, hvx_vec_splat_f32(fx->scale)), hvx_vec_splat_f32(fx->md_cur_m * slope)));
    const HVX_Vector M   = hvx_vec_splat_f32(hvx_vec_get_f32(*M_vec)), S = hvx_vec_splat_f32(hvx_vec_get_f32(*S_vec));   // the state vectors are read as splats of their first lane (as the scalar version did)
    const HVX_Vector Mn  = Q6_Vsf_vmax_VsfVsf(s, M);
    const HVX_Vector ms  = hvx_vec_exp_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(M, Mn)));
    const HVX_Vector pe  = hvx_vec_exp_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(s, Mn)));
    const HVX_Vector p   = Q6_V_lo_W(hvx_vec_f16_to_f32(hvx_vec_f32_to_f16(pe, pe)));   // P rounded once to f16, same conversion as the block weights
    HVX_Vector * av = (HVX_Vector *) h->vkq;
    for (uint32_t i = 0; i < DV / 64; i++) {
        const HVX_VectorPair vf = hvx_vec_f16_to_f32(*(const HVX_UVector *) (vc + 64 * i));
        av[2 * i]     = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(av[2 * i], ms),     Q6_Vqf32_vmpy_VsfVsf(p, Q6_V_lo_W(vf))));
        av[2 * i + 1] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(av[2 * i + 1], ms), Q6_Vqf32_vmpy_VsfVsf(p, Q6_V_hi_W(vf))));
    }
    *S_vec = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(S, ms), p));
    *M_vec = Mn;
}

// (the scalar reference of the merge, kept for the record, is in git history: kvl-fa ad93c7b)
// (GGML_HEXAGON_MDFAPH, md_ebv[3] bit 18; diagnostic, default off): per-worker phase cycles of the ring-mode block-outer decode FA (head split md_fa_thread_bo_x
// and block split md_fa_thread_bo_xb), cumulative over the run, returned as records 230-233 (main.c) and printed per step by the host. Indices:
// 0 record wait (+ fix-up), 1 QK (+ V mask zeroing, group setup), 2 softmax (max / exp / sum / rescale; non-PVX bodies: softmax + PV), 3 PV, 4 release, 5 barrier (block split),
// 6 merge + output rows, 7 Q prep, 8 blocks computed, 9 pcycles of the whole call, 10 qtimer ticks of the whole call, 11 calls. Core cycles; the host derives the clock from 9 / 10.
#define MD_FAPH_NW 8
uint32_t md_faph[MD_FAPH_NW][12];
uint32_t md_kts_stat[3];   // (record 234, cumulative): rebuilt blocks, qtimer ticks of the rebuilds (sum over workers), current-row patches
#define MD_FAPH_DECL(ctx_) const bool md_ph_on = ((ctx_)->md_ebv[3] & 0x00040000u) != 0; uint32_t md_ph[9] = { 0 }; \
    uint64_t md_ph_t = md_ph_on ? hex_get_cycles() : 0; const uint64_t md_ph_c0 = md_ph_t; const uint64_t md_ph_q0 = md_ph_on ? HAP_perf_get_qtimer_count() : 0
#define MD_FAPH(k) do { if (__builtin_expect(md_ph_on, 0)) { const uint64_t n_ = hex_get_cycles(); md_ph[k] += (uint32_t) (n_ - md_ph_t); md_ph_t = n_; } } while (0)
#define MD_FAPH_BLK() do { if (__builtin_expect(md_ph_on, 0)) md_ph[8]++; } while (0)
#define MD_FAPH_END(ith_) do { if (__builtin_expect(md_ph_on, 0) && (ith_) < MD_FAPH_NW) { uint32_t * a_ = md_faph[ith_]; for (int i_ = 0; i_ < 9; i_++) a_[i_] += md_ph[i_]; \
    a_[9] += (uint32_t) (hex_get_cycles() - md_ph_c0); a_[10] += (uint32_t) (HAP_perf_get_qtimer_count() - md_ph_q0); a_[11]++; } } while (0)

MD_HOTZ
static __attribute__((noinline)) void md_fa_thread_bo_x(struct htp_fa_context * factx, unsigned int ith, uint32_t ir0, uint32_t ir1) {
    const struct htp_ops_context * octx = factx->octx;
    const struct htp_tensor * q     = octx->src[0];
    const struct htp_tensor * k     = octx->src[1];
    const struct htp_tensor * v     = octx->src[2];
    const struct htp_tensor * mask  = octx->src[3];
    const struct htp_tensor * sinks = octx->src[4];
    const struct htp_tensor * dst   = octx->dst;

    const uint32_t nek1 = k->ne[1];
    const uint32_t nbk1 = k->nb[1], nbk2 = k->nb[2];
    const uint32_t nbv1 = v->nb[1], nbv2 = v->nb[2];
    const uint32_t DK = k->ne[0], DV = v->ne[0];
    const size_t size_q_row = DK * ((q->type == HTP_TYPE_F32) ? 4 : 2);
    const size_t k_rs = k->nb[1], v_rs = v->nb[1];
    const bool qk2   = (octx->ctx->md_flags2 & HTP_MD2_FAQK2) != 0;
    const bool kvtr  = (octx->ctx->md_flags2 & HTP_MD2_KVTRACE) != 0;
    const bool pvx   = (octx->ctx->md_f2 & HTP_F2_FAPVX) != 0;
    // LLAMA: head_dim 64 (Llama-3.2-1B) runs the DK 64 bodies; they exist only with the PV kernels (FAPVX), post1 / post2 are DV 128
    const bool x64   = qk2 && DK == 64 && DV == 64 && pvx && !factx->has_softcap;
    const bool xok   = (qk2 && DK == 128 && DV == 128 && !factx->has_softcap) || x64;
    const bool post2 = (octx->ctx->md_f2 & HTP_F2_FAPOST2) != 0;
    const bool dbg   = (octx->ctx->md_flags2 & HTP_MD2_FADBG) != 0;
    const bool qkx4  = (octx->ctx->md_f2 & HTP_F2_FAQKX4) != 0;
    const bool qkxu  = (octx->ctx->md_f2 & HTP_F2_FAQKXU) != 0;
    const bool qkz   = (octx->ctx->md_f2 & HTP_F2_FAQKZ) != 0;
    const bool sfm4  = (octx->ctx->md_f2 & HTP_F2_FASFM4) != 0;
    const bool sfx   = (octx->ctx->md_tail2 & HTP_T2_FASFEXACT) != 0;   // plan kernels.fa_softmax=f32: softmax of the x bodies in f32
    const bool fasf  = (octx->ctx->md_tail2 & HTP_T2_FASF) != 0 && pvx && !factx->has_softcap && DK == DV && (DK == 64 || DK == 128);
    // kernel variant library (plan key kvl: fa_qk / fa_pv): DK = DV = 128 only, NULL = the default bodies below
    const kvl_fa_qk_fn kq1 = MDSF_SEL(fasf && DK == 128, mdsf_qk128_n1, (kvl_fa_qk_fn) kvl_sel_req(octx->ctx->md_kvl[KVL_FA_QK], 0, !(x64 || DK != 128)));
    const kvl_fa_qk_fn kq2 = MDSF_SEL(fasf && DK == 128, mdsf_qk128_n2, (kvl_fa_qk_fn) kvl_sel_req(octx->ctx->md_kvl[KVL_FA_QK], 1, !(x64 || DK != 128)));
    const kvl_fa_qk_fn kq4 = MDSF_SEL(fasf && DK == 128, mdsf_qk128_n4, (kvl_fa_qk_fn) kvl_sel_req(octx->ctx->md_kvl[KVL_FA_QK], 2, !(x64 || DK != 128)));
    const kvl_fa_pv_fn kp1 = MDSF_SEL(fasf && DK == 128, mdsf_pv128_n1, (kvl_fa_pv_fn) kvl_sel_req(octx->ctx->md_kvl[KVL_FA_PV], 0, !(x64 || DV != 128)));
    const kvl_fa_pv_fn kp2 = MDSF_SEL(fasf && DK == 128, mdsf_pv128_n2, (kvl_fa_pv_fn) kvl_sel_req(octx->ctx->md_kvl[KVL_FA_PV], 1, !(x64 || DV != 128)));
    const kvl_fa_qk_fn kq64_1 = MDSF_SEL(fasf && x64, mdsf_qk64_n1, (kvl_fa_qk_fn) kvl_sel_req(octx->ctx->md_kvl[KVL_FA_QK64], 0, x64));   // DK = DV = 64 (Llama-3.2-1B)
    const kvl_fa_qk_fn kq64_2 = MDSF_SEL(fasf && x64, mdsf_qk64_n2, (kvl_fa_qk_fn) kvl_sel_req(octx->ctx->md_kvl[KVL_FA_QK64], 1, x64));
    const kvl_fa_qk_fn kq64_4 = MDSF_SEL(fasf && x64, mdsf_qk64_n4, (kvl_fa_qk_fn) kvl_sel_req(octx->ctx->md_kvl[KVL_FA_QK64], 2, x64));
    const kvl_fa_pv_fn kp64_1 = MDSF_SEL(fasf && x64, mdsf_pv64_n1, (kvl_fa_pv_fn) kvl_sel_req(octx->ctx->md_kvl[KVL_FA_PV64], 0, x64));
    const kvl_fa_pv_fn kp64_2 = MDSF_SEL(fasf && x64, mdsf_pv64_n2, (kvl_fa_pv_fn) kvl_sel_req(octx->ctx->md_kvl[KVL_FA_PV64], 1, x64));
    const kvl_fa_pv_fn kp64_4 = MDSF_SEL(fasf && x64, mdsf_pv64_n4, (kvl_fa_pv_fn) kvl_sel_req(octx->ctx->md_kvl[KVL_FA_PV64], 2, x64));
    const kvl_fa_pv_fn kp4 = MDSF_SEL(fasf && DK == 128, mdsf_pv128_n4, (kvl_fa_pv_fn) kvl_sel_req(octx->ctx->md_kvl[KVL_FA_PV], 2, !(x64 || DV != 128)));

    struct htp_thread_trace * tr = &octx->ctx->trace[ith];
    MD_FAPH_DECL(octx->ctx);
    uint8_t * spad_q = factx->spad_q + factx->size_q_block * ith;
    uint8_t * spad_a = factx->spad_a + factx->size_vkq_acc * ith;
    const size_t size_vkq_acc_single = hex_round_up(DV * sizeof(float), 128);

    // head groups of this thread: same grouping rule as flash_attn_ext_f16_thread (neq1 == 1, broadcast mask)
    const uint32_t n_rows = ir1 - ir0;   // <= FA_HVX_G_MAX (checked by the caller)
    struct md_fa_bo_head hd[FA_HVX_G_MAX];
    HVX_Vector S_vec[FA_HVX_G_MAX] __attribute__((aligned(128)));
    HVX_Vector M_vec[FA_HVX_G_MAX] __attribute__((aligned(128)));
    HVX_Vector slope_vecs[FA_HVX_G_MAX] __attribute__((aligned(128)));
    HVX_Vector sc[4] __attribute__((aligned(128)));
    HVX_Vector sc4[8] __attribute__((aligned(128)));
    HVX_Vector pp[4] __attribute__((aligned(128)));   // FAPVX: P and ms of up to 4 heads
    HVX_Vector pm[4] __attribute__((aligned(128)));
    uint32_t grp_start[FA_HVX_G_MAX], grp_len[FA_HVX_G_MAX], grp_ik2[FA_HVX_G_MAX], grp_iv2[FA_HVX_G_MAX];
    uint32_t n_grp = 0;
    for (uint32_t ir = ir0; ir < ir1; ) {
        const uint32_t iq2 = ir;                                   // neq1 == neq3 == 1: row = head
        const uint32_t ik2 = fastdiv(iq2, &factx->broadcast_rk2);
        const uint32_t iv2 = fastdiv(iq2, &factx->broadcast_rv2);
        uint32_t G_local = 1;
        while (ir + G_local < ir1 && G_local < FA_HVX_G_MAX &&
               fastdiv(ir + G_local, &factx->broadcast_rk2) == ik2 && fastdiv(ir + G_local, &factx->broadcast_rv2) == iv2) {
            G_local++;
        }
        grp_start[n_grp] = ir - ir0; grp_len[n_grp] = G_local; grp_ik2[n_grp] = ik2; grp_iv2[n_grp] = iv2; n_grp++;
        ir += G_local;
    }
    for (uint32_t s = 0; s < n_rows; s++) {
        const uint32_t r = ir0 + s;
        hd[s].head = r;
        hd[s].q    = spad_q + s * factx->size_q_row_padded;
        hd[s].vkq  = (float *) (spad_a + s * size_vkq_acc_single);
        slope_vecs[s] = hvx_vec_splat_f16(factx->slopes[r]);
        S_vec[s] = hvx_vec_splat_f32(0.0f);
        M_vec[s] = hvx_vec_splat_f32(HTP_FA_M_INITIAL_VAL);
        hvx_splat_f32_a((uint8_t *) hd[s].vkq, 0, DV);
        const dma_addr_t q_row_ptr = q->data + r * q->nb[2];
        if (factx->is_q_fp32) {
            // DMACOH[op-flush]: Q row of the op: produced by the RoPE op (UDMA output) of the same layer; the op prologue htp_tensor_flush_all invalidates it (main.c); under step.l2all the Q DMA is an HVX copy through L2 (dma_queue_push_fresh)
            hvx_copy_f16_f32_au(hd[s].q, (const uint8_t *) (uintptr_t) q_row_ptr, DK);
        } else {
            // DMACOH[op-flush]: Q row of the op: produced by the RoPE op (UDMA output) of the same layer; the op prologue htp_tensor_flush_all invalidates it (main.c); under step.l2all the Q DMA is an HVX copy through L2 (dma_queue_push_fresh)
            memcpy(hd[s].q, (const uint8_t *) (uintptr_t) q_row_ptr, size_q_row);
        }
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_Q_PREP, ith);
    MD_FAPH(7);
    for (uint32_t ib = 0; ib < factx->n_blocks; ++ib) {
        const uint32_t ic_start = ib * FLASH_ATTN_BLOCK_SIZE;
        const uint32_t current_block_size = MIN(FLASH_ATTN_BLOCK_SIZE, nek1 - ic_start);
        const uint8_t * md_kb = factx->md_sk + (size_t) ic_start * nbk1;
        const uint8_t * md_vb = factx->md_sv + (size_t) ic_start * nbv1;
        if (factx->md_ring) {   // memdec (KVS)
            if (ib) { htp_trace_event_start(tr, HTP_TRACE_EVT_MD_FARD, ib - 1); md_fa_ring_done(factx, ib - 1); htp_trace_event_stop(tr, HTP_TRACE_EVT_MD_FARD, ib - 1); }
            MD_FAPH(4);
            htp_trace_event_start(tr, HTP_TRACE_EVT_MD_FARW, ib);
            md_fa_ring_wait(factx, ith, ib, &md_kb, &md_vb);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_MD_FARW, ib);
            MD_FAPH(0); MD_FAPH_BLK();
        } else if (!factx->md_all) {
            const uint32_t d0 = mask ? 1 : 0;
            if (kvtr) htp_trace_event_start(tr, HTP_TRACE_EVT_MD_KV, ib);
            MD_FA_YIELD(factx, ith, factx->md_desc[d0 + 2 * ib + 1]);
            if (mask) md_fa_wait(factx->md_desc[0]);
            md_fa_wait(factx->md_desc[d0 + 2 * ib]);
            md_fa_wait(factx->md_desc[d0 + 2 * ib + 1]);
            if (kvtr) htp_trace_event_stop(tr, HTP_TRACE_EVT_MD_KV, ib);
        }
        const __fp16 * m_base = mask ? (const __fp16 *) factx->md_sm + ic_start : NULL;
        const bool xb = xok && current_block_size == FLASH_ATTN_BLOCK_SIZE;
        uint8_t vm_row[128] __attribute__((aligned(128)));
        const bool vmask = xb && factx->md_ring && m_base && md_fa_vmask_rows(m_base, vm_row);
        for (uint32_t gi = 0; gi < n_grp; gi++) {
            const uint32_t s0 = grp_start[gi];
            const uint8_t * k_base = md_kb + (size_t) grp_ik2[gi] * nbk2;
            const uint8_t * v_base = md_vb + (size_t) grp_iv2[gi] * nbv2;
            if (vmask) md_fa_vmask_zero(vm_row, (uint8_t *) (uintptr_t) v_base, v_rs, DV * 2);
            if (!xb) {
                for (uint32_t g = 0; g < grp_len[gi]; g++) {
                    md_fa_bo_single(factx, tr, ir0 + s0 + g, &hd[s0 + g], &S_vec[s0 + g], &M_vec[s0 + g], slope_vecs[s0 + g],
                                    k_base, v_base, m_base, mask != NULL, current_block_size, k_rs, v_rs, DK, DV, qk2);
                }
                continue;
            }
            uint32_t g = 0;
            // QKX4: the four heads of a GQA-4 group in one QK pass (K rows loaded once), softmax + PV as two pairs
            for (; qkx4 && g + 3 < grp_len[gi]; g += 4) {
                const uint32_t a = s0 + g;
                const uint8_t * qs[4] = { hd[a].q, hd[a + 1].q, hd[a + 2].q, hd[a + 3].q };
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_QK, ir0 + a);
                if (x64 && kq64_4) kq64_4(qs, k_base, k_rs, factx->scale, sc4);   // KVL
                else if (x64) md_qkx64_block4(qs, k_base, k_rs, factx->scale, qkz, sc4);
                else if (kq4) { kq4(qs, k_base, k_rs, factx->scale, sc4); if (dbg) { HVX_Vector td[8] __attribute__((aligned(128))); md_qkx_block4_z(qs, k_base, k_rs, factx->scale, td); md_kvl_cmp(sc4, td, 4, current_block_size, ib); } }   // KVL
                else if (qkz) md_qkx_block4_z(qs, k_base, k_rs, factx->scale, sc4);
                else          md_qkx_block4(qs, k_base, k_rs, factx->scale, sc4);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_QK, ir0 + a); MD_FAPH(1);
                if (dbg) for (uint32_t h = 0; h < 4; h++) md_qkx_check(factx, hd[a + h].q, k_base, k_rs, DK, sc4[2 * h], sc4[2 * h + 1], ib, ith, ir0 + a + h);
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_SFM, ir0 + a);
                if (pvx && sfm4) {
                    const struct md_fa_bo_head * hh[4] = { &hd[a], &hd[a + 1], &hd[a + 2], &hd[a + 3] };
                    (sfx ? md_fa_bo_sfm4x_ex : md_fa_bo_sfm4x)(hh, &S_vec[a], &M_vec[a], &slope_vecs[a], sc4, v_base, m_base, mask != NULL, current_block_size, pp, pm);
                    float * const acc[4] = { hd[a].vkq, hd[a + 1].vkq, hd[a + 2].vkq, hd[a + 3].vkq };
                    MD_FAPH(2); htp_trace_event_start(tr, HTP_TRACE_EVT_MD_FAPV, ir0 + a);
                    if (x64) { if (kp64_4) kp64_4(v_base, v_rs, pp, pm, acc); else md_pvx64_4(v_base, v_rs, pp, pm, acc); } else if (kp4) { if (dbg) md_kvl_pv_cmp(kp4, md_pvx4, 4, v_base, v_rs, pp, pm, acc, 128); else kp4(v_base, v_rs, pp, pm, acc); } else md_pvx4(v_base, v_rs, pp, pm, acc);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_MD_FAPV, ir0 + a); MD_FAPH(3);
                } else if (pvx) {
                    for (uint32_t h = 0; h < 4; h += 2) {
                        (sfx ? md_fa_bo_sfm2x_ex : md_fa_bo_sfm2x)(&hd[a + h], &hd[a + h + 1], &S_vec[a + h], &M_vec[a + h], &S_vec[a + h + 1], &M_vec[a + h + 1],
                                       slope_vecs[a + h], slope_vecs[a + h + 1], &sc4[2 * h], v_base, m_base, mask != NULL, current_block_size,
                                       &pp[h], &pm[h]);
                    }
                    float * const acc[4] = { hd[a].vkq, hd[a + 1].vkq, hd[a + 2].vkq, hd[a + 3].vkq };
                    MD_FAPH(2); htp_trace_event_start(tr, HTP_TRACE_EVT_MD_FAPV, ir0 + a);
                    if (x64) { if (kp64_4) kp64_4(v_base, v_rs, pp, pm, acc); else md_pvx64_4(v_base, v_rs, pp, pm, acc); } else if (kp4) { if (dbg) md_kvl_pv_cmp(kp4, md_pvx4, 4, v_base, v_rs, pp, pm, acc, 128); else kp4(v_base, v_rs, pp, pm, acc); } else md_pvx4(v_base, v_rs, pp, pm, acc);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_MD_FAPV, ir0 + a); MD_FAPH(3);
                } else for (uint32_t h = 0; h < 4; h += 2) {
                    md_fa_bo_post2(&hd[a + h], &hd[a + h + 1], &S_vec[a + h], &M_vec[a + h], &S_vec[a + h + 1], &M_vec[a + h + 1],
                                   slope_vecs[a + h], slope_vecs[a + h + 1], &sc4[2 * h], v_base, m_base, mask != NULL, current_block_size, v_rs);
                }
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_SFM, ir0 + a); MD_FAPH(2);
            }
            for (; g + 1 < grp_len[gi]; g += 2) {
                const uint32_t a = s0 + g, b = s0 + g + 1;
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_QK, ir0 + a);
                if (x64 && kq64_2) { const uint8_t * qs2[2] = { hd[a].q, hd[b].q }; kq64_2(qs2, k_base, k_rs, factx->scale, sc); }   // KVL
                else if (x64) md_qkx64_block2(hd[a].q, hd[b].q, k_base, k_rs, factx->scale, qkz, sc);
                else if (kq2) { const uint8_t * qs2[2] = { hd[a].q, hd[b].q }; kq2(qs2, k_base, k_rs, factx->scale, sc); if (dbg) { HVX_Vector td[4] __attribute__((aligned(128))); md_qkx_block2u_z(hd[a].q, hd[b].q, k_base, k_rs, factx->scale, td); md_kvl_cmp(sc, td, 2, current_block_size, ib); } }   // KVL
                else if (qkxu && qkz) md_qkx_block2u_z(hd[a].q, hd[b].q, k_base, k_rs, factx->scale, sc);
                else if (qkxu) md_qkx_block2u(hd[a].q, hd[b].q, k_base, k_rs, factx->scale, sc);
                else      md_qkx_block2(hd[a].q, hd[b].q, k_base, k_rs, factx->scale, sc);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_QK, ir0 + a); MD_FAPH(1);
                if (dbg) {
                    md_qkx_check(factx, hd[a].q, k_base, k_rs, DK, sc[0], sc[1], ib, ith, ir0 + a);
                    md_qkx_check(factx, hd[b].q, k_base, k_rs, DK, sc[2], sc[3], ib, ith, ir0 + b);
                }
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_SFM, ir0 + a);
                if (pvx) {
                    (sfx ? md_fa_bo_sfm2x_ex : md_fa_bo_sfm2x)(&hd[a], &hd[b], &S_vec[a], &M_vec[a], &S_vec[b], &M_vec[b], slope_vecs[a], slope_vecs[b], sc,
                                   v_base, m_base, mask != NULL, current_block_size, pp, pm);
                    float * const acc[2] = { hd[a].vkq, hd[b].vkq };
                    MD_FAPH(2); htp_trace_event_start(tr, HTP_TRACE_EVT_MD_FAPV, ir0 + a);
                    if (x64) { if (kp64_2) kp64_2(v_base, v_rs, pp, pm, acc); else md_pvx64_2(v_base, v_rs, pp, pm, acc); } else if (kp2) { if (dbg) md_kvl_pv_cmp(kp2, md_pvx2, 2, v_base, v_rs, pp, pm, acc, 128); else kp2(v_base, v_rs, pp, pm, acc); } else md_pvx2(v_base, v_rs, pp, pm, acc);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_MD_FAPV, ir0 + a); MD_FAPH(3);
                } else if (post2) {
                    md_fa_bo_post2(&hd[a], &hd[b], &S_vec[a], &M_vec[a], &S_vec[b], &M_vec[b], slope_vecs[a], slope_vecs[b], sc,
                                   v_base, m_base, mask != NULL, current_block_size, v_rs);
                } else {
                    md_fa_bo_post1(&hd[a], &S_vec[a], &M_vec[a], slope_vecs[a], sc[0], sc[1], v_base, m_base, mask != NULL, current_block_size, v_rs);
                    md_fa_bo_post1(&hd[b], &S_vec[b], &M_vec[b], slope_vecs[b], sc[2], sc[3], v_base, m_base, mask != NULL, current_block_size, v_rs);
                }
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_SFM, ir0 + a); MD_FAPH(2);
            }
            if (g < grp_len[gi]) {
                const uint32_t a = s0 + g;
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_QK, ir0 + a);
                if (x64 && kq64_1) { const uint8_t * qs1[1] = { hd[a].q }; kq64_1(qs1, k_base, k_rs, factx->scale, sc); }   // KVL
                else if (x64) md_qkx64_block(hd[a].q, k_base, k_rs, factx->scale, qkz, sc);
                else if (kq1) { const uint8_t * qs1[1] = { hd[a].q }; kq1(qs1, k_base, k_rs, factx->scale, sc); if (dbg) { HVX_Vector td[2] __attribute__((aligned(128))); md_qkx_block_z(hd[a].q, k_base, k_rs, factx->scale, td); md_kvl_cmp(sc, td, 1, current_block_size, ib); } }   // KVL
                else if (qkz) md_qkx_block_z(hd[a].q, k_base, k_rs, factx->scale, sc);
                else          md_qkx_block(hd[a].q, k_base, k_rs, factx->scale, sc);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_QK, ir0 + a); MD_FAPH(1);
                if (dbg) md_qkx_check(factx, hd[a].q, k_base, k_rs, DK, sc[0], sc[1], ib, ith, ir0 + a);
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_SFM, ir0 + a);
                if (pvx) {
                    (sfx ? md_fa_bo_sfm1x_ex : md_fa_bo_sfm1x)(&hd[a], &S_vec[a], &M_vec[a], slope_vecs[a], sc[0], sc[1], v_base, m_base, mask != NULL, current_block_size,
                                   &pp[0], &pm[0]);
                    float * const acc[1] = { hd[a].vkq };
                    MD_FAPH(2); htp_trace_event_start(tr, HTP_TRACE_EVT_MD_FAPV, ir0 + a);
                    if (x64) { if (kp64_1) kp64_1(v_base, v_rs, pp, pm, acc); else md_pvx64_1(v_base, v_rs, pp, pm, acc); } else if (kp1) { if (dbg) md_kvl_pv_cmp(kp1, md_pvx1, 1, v_base, v_rs, pp, pm, acc, 128); else kp1(v_base, v_rs, pp, pm, acc); } else md_pvx1(v_base, v_rs, pp, pm, acc);
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_MD_FAPV, ir0 + a); MD_FAPH(3);
                } else {
                    md_fa_bo_post1(&hd[a], &S_vec[a], &M_vec[a], slope_vecs[a], sc[0], sc[1], v_base, m_base, mask != NULL, current_block_size, v_rs);
                }
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_SFM, ir0 + a); MD_FAPH(2);
            }
        }
    }

    if (factx->md_ring && factx->n_blocks) { htp_trace_event_start(tr, HTP_TRACE_EVT_MD_FARD, factx->n_blocks - 1); md_fa_ring_done(factx, factx->n_blocks - 1); htp_trace_event_stop(tr, HTP_TRACE_EVT_MD_FARD, factx->n_blocks - 1); }   // memdec (KVS)
    MD_FAPH(4);

    if (factx->md_cur) {   // FACUR: the current token's row, merged last (the cached blocks are all done for this thread's heads)
        for (uint32_t s = 0; s < n_rows; s++) {
            const uint32_t ik2 = fastdiv(ir0 + s, &factx->broadcast_rk2), iv2 = fastdiv(ir0 + s, &factx->broadcast_rv2);
            // DMACOH[sync]: the current K / V row is the VTCM copy kept by the SET_ROWS workers; stored by HVX in their job, ordered by the work-queue barrier (syncht + release / acquire); never read from DDR through the cache
            md_fa_cur_merge(factx, &hd[s], &S_vec[s], &M_vec[s], md_h2f(((const uint16_t *) factx->slopes)[ir0 + s]),
                            (const uint16_t *) (factx->md_cur_k + (size_t) ik2 * nbk2), (const uint16_t *) (factx->md_cur_v + (size_t) iv2 * nbv2), DK, DV);
        }
    }

    for (uint32_t s = 0; s < n_rows; s++) {
        const uint32_t head_ir = ir0 + s;
        const uint32_t h = hd[s].head;
        float * VKQ32 = hd[s].vkq;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, head_ir);

        float M = hvx_vec_get_f32(M_vec[s]);
        float S = hvx_vec_get_f32(S_vec[s]);

        if (sinks) {
            const float sk = factx->spad_sinks[h];

            float vs = 1.0f;

            if (sk > M) {
                HVX_Vector diff_vec = hvx_vec_splat_f32(M - sk);
                HVX_Vector ms_vec   = hvx_vec_exp_f32(diff_vec);
                hvx_scale_vec_f32_aa((uint8_t *) VKQ32, (const uint8_t *) VKQ32, DV, ms_vec);

                float ms = hvx_vec_get_f32(ms_vec);
                S = S * ms + vs;
            } else {
                HVX_Vector diff_vec = hvx_vec_splat_f32(sk - M);
                vs = hvx_vec_get_f32(hvx_vec_exp_f32(diff_vec));
                S += vs;
            }
        }

        const float S_inv = S == 0.0f ? 0.0f : 1.0f/S;
        hvx_scale_f32_aa((uint8_t *) VKQ32, (const uint8_t *) VKQ32, DV, S_inv);

        uint8_t * dst_ptr = (uint8_t *) dst->data + h * dst->nb[1];

        if (dst->type == HTP_TYPE_F32) {
            hvx_copy_f32_ua(dst_ptr, (uint8_t *) VKQ32, DV);
        } else if (dst->type == HTP_TYPE_F16) {
            hvx_copy_f16_f32_ua(dst_ptr, (uint8_t *) VKQ32, DV);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, head_ir);
    }
    MD_FAPH(6);
    MD_FAPH_END(ith);
}

// FASH prologue of every FA thread: K/V blocks issued (thread 0, or the DMA agent with HTP_MD2_FAKV) before compute
MD_HOTZ
static void md_fa_sh_prologue(struct htp_fa_context * fx, unsigned int ith) {
    const struct htp_ops_context * octx = fx->octx;
    if (atomic_load_explicit(&fx->md_kv_state, memory_order_acquire) != 0) {
        // memdec (HTP_MD2_FAKV): the DMA agent issues the K/V blocks on its chain; if this thread is the agent, it
        // issues them itself (it cannot run its hook while it works on this op)
        if (octx->ctx->pf && ith == octx->ctx->pf->agent_id) md_fa_agent_issue(fx);
        uint32_t st, spins = 0;
        uint64_t md_wd_2702 = 0;
        while ((st = atomic_load_explicit(&fx->md_kv_state, memory_order_acquire)) < 3) { MD_WD(md_wd_2702, 102702, 0);
            dmpoll();
            if (++spins > (64u << 20)) { st = 4; break; }
        }
        if (st == 4) {   // refused (no room in the agent ring): thread 0 copies them as before
            if (ith == 0) md_fa_issue(fx);
            else { uint64_t md_wd_2708 = 0; while (!atomic_load_explicit(&fx->md_ready, memory_order_acquire)) { MD_WD(md_wd_2708, 102708, 0);  dmpoll(); } }
        }
    } else if (ith == 0) {
        md_fa_issue(fx);
    } else {
        uint64_t md_wd_2713 = 0;
        while (!atomic_load_explicit(&fx->md_ready, memory_order_acquire)) { MD_WD(md_wd_2713, 102713, 0); dmpoll(); }
    }
}

// (HTP_MD2_FABO) work function: own job (not nested in flash_attn_ext_f16_thread, whose frame is ~11 KB of the
// 16 KB worker stack)
static worker_callback_t md_fa_tj_fn;   // debug trace: the job behind the tracing wrapper
MD_HOTZ
static void md_fa_tj(unsigned int nth, unsigned int ith, void * data) {
    struct htp_fa_context * fx = (struct htp_fa_context *) data;
    MD_TE(TE_FAPH, fx->octx->op_idx, ith);
    md_fa_tj_fn(nth, ith, data);
    MD_TE(TE_FAPH, fx->octx->op_idx, 0x10 | ith);
}
MD_HOTZ
static void md_fa_bo_job(unsigned int nth, unsigned int ith, void * data) {
    struct htp_fa_context * factx = (struct htp_fa_context *) data;
    const uint32_t dr  = factx->qrows_per_thread;
    uint32_t ir0 = factx->qrow_start + dr * ith;
    uint32_t ir1 = MIN(ir0 + dr, factx->qrow_start + factx->qrows);
    if (factx->md_split) {
        ir0 = factx->md_ir0[ith];
        ir1 = factx->md_ir1[ith];
    }
    if (ir0 >= ir1) { if ((md_ss.run && factx->md_ring)) md_ss_seg_end(factx->octx->ctx, ith); return; }   // KVOP1: a FASH (fa0) FA in a step-table batch has no record unit: the main thread drains its unit (md_q_fa_unit)
    MD_TE(TE_JOB_S, factx->octx->op_idx, ith);   // (diag.trace)
    struct htp_thread_trace * jtr = &factx->octx->ctx->trace[ith];
    htp_trace_event_start(jtr, HTP_TRACE_EVT_HVX_FA_Q_PREP, ith);   // FA phase trace: job start .. first block (prologue, Q rows)
    if ((md_ss.run && factx->md_ring) && ith < 8) md_ss_tron[ith] = 1;
    md_fa_sh_prologue(factx, ith);
    if (ith == 0 && factx->fe) {   // FAEARLY: rope_k, SET_ROWS K / V on the main thread while workers 1..4 run the blocks without a row
        // they use the main thread's own chain dma[0]; the queue flush at the end of the RoPE also retires the mask-row descriptor the prologue pushed (d0 descriptors), which the end of the op must not pop twice
        struct htp_context * fctx = factx->octx->ctx;
        const uint32_t d0 = dma_queue_depth(fctx->dma[0]);
        md_fe_run(factx->fe, nth);
        if (d0 > factx->md_n_desc || dma_queue_depth(fctx->dma[0]) != 0) { md_ss_fail(fctx, 31, d0, factx->md_n_desc); return; }
        factx->md_n_desc -= d0;
    }
    const bool fprobe = factx->fe && factx->octx->op_idx == 30 && (factx->octx->ctx->md_flags2 & HTP_MD2_DECT);   // timeline probe (layer 2): slot 27 = worker 1 starts its blocks, 28 = main starts its blocks, 29 = main has finished its blocks
    if (fprobe && ith == 1) md_ss_stamp(27);
    if (fprobe && ith == 0) md_ss_stamp(28);
    MD_TE(TE_FAPH, factx->octx->op_idx, 0x20 | ith);
    if (factx->octx->ctx->md_f2 & HTP_F2_FAQKX) md_fa_thread_bo_x(factx, ith, ir0, ir1);   // FA
    else if (factx->octx->ctx->md_flags2 & HTP_MD2_FABOS2) md_fa_thread_bo_s2(factx, ith, ir0, ir1);
    else md_fa_thread_bo(factx, ith, ir0, ir1);
    MD_TE(TE_FAPH, factx->octx->op_idx, 0x30 | ith);
    if (fprobe && ith == 0) md_ss_stamp(29);
    if ((md_ss.run && factx->md_ring)) { htp_trace_event_start(jtr, HTP_TRACE_EVT_MD_FARD, 0x7fff); md_ss_seg_end(factx->octx->ctx, ith); htp_trace_event_stop(jtr, HTP_TRACE_EVT_MD_FARD, 0x7fff); }   // schedule mode: the releases of the last block and the end of this worker's segment
    if (ith < 8) md_ss_tron[ith] = 0;
    MD_TE(TE_JOB_E, factx->octx->op_idx, ith);
}

// ---------------------------------------------------------------------------------------------------------------
// (HTP_T2_FABLK, plan threads.fa_balance "block"): ring-mode decode FA split by K/V block. Long contexts (n_kv 4096) were paced by the FA
// the head split gives the busiest worker 7 of 32 heads (Llama-1B: single + quad + pair bodies) or leaves a worker without heads (Qwen3-0.6B: 16 heads -> 4,4,4,4,0),
// and every block is held in the ring until the slowest worker has finished it. Here worker t owns blocks t, t + n, ... with all heads in whole GQA groups (the
// quad / pair bodies only), so the FA work is balanced to one block and each record is released by its single consumer as soon as that worker is done with it.
// ---------------------------------------------------------------------------------------------------------------
// (HTP_T2_FAHMX, plan kernels.fa_hmx "block"): the block-split FA (md_fa_thread_bo_xb) with QK and PV of every GQA group as HMX tile ops.
// Llama-1B shape only (head_dim 64, GQA 4, no ALiBi / softcap / sinks, full 64-row blocks). Rule zero: every operand is in VTCM (K / V = the ring
// records of the block, Q = the arena copy of the worker, tiles = the worker's tile area); the HMX thread reads and writes VTCM only.
// Per (block, group), worker side (HVX): K^T weight tiles by the 32 x 32 word transpose (mdsf_tr32: vector = d pair, lane = KV row: the [k][n] weight
// layout of hmx_interleave_rows_to_tiles without vscatter), V weight tiles by the row-pair half-word shuffle (hmx_interleave_cols_to_tiles), then
// HMX S = Q K^T (Q activation tiles built once per call: vectors 0 / 1 = heads (0,1) / (2,3), the rest zero; QK scale in the HMX column scales),
// softmax on the 4 S vectors in their tile layout (lane 2 n + (h & 1)), P written into the zero-padded activation tiles, HMX O = P V, and the f32
// accumulators updated on HVX (acc = acc * ms + O): O never stays in f16 across blocks. One HMX job per FA op runs md_fah_loop on the HMX thread:
// it polls one mailbox per worker and runs their 2 x 2-tile products in arrival order (each product depends on its own inputs only: deterministic).
// the mailbox / HMX-thread part also builds for v75 (HTP_APOLL_FAHQ, op 2 below); the HX / HX2 worker bodies stay v79+.
#if __HVX_ARCH__ >= 73
#define MDH_T 1024   // f16 elements per 32 x 32 tile (2 KiB)
struct md_fah_mb {
    atomic_uint      req, done;
    uint32_t         op;               // 1 = 2 x 2-tile product, 2 = product (md_hq_mm), 0 = worker finished
    const __fp16 *   act;              // 2 activation tiles (k tiles);: 2 x nk tiles [o][k]
    const __fp16 *   wt;               // weight tiles [o][k], o = output tile, k = 0..1;: nk tiles [k] (one output column tile)
    __fp16 *         out;              // 2 output tiles
    const uint8_t *  sc;               // HMX column scales (256 B)
    uint32_t         nk;               // k tiles per output tile
    uint32_t         pad[24];
} __attribute__((aligned(128)));
struct md_fah {
    struct md_fah_mb mb[HTP_MAX_NTHREADS];
    uint32_t         nw;
    atomic_uint      fail;
    bool             ph;   // MDFAPH: HMX busy cycles into md_faph[5]
};
static struct md_fah md_fah_st;   // control block of the HMX job (runtime state, not a tensor)

static inline void md_fah_mm2(const __fp16 * act, const __fp16 * wt, __fp16 * out, const uint8_t * sc) {
    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int) sc));
    for (uint32_t o = 0; o < 2; o++) {
        asm volatile(HMX_LOAD_MPY_F16("%1", "%2", "%0") HMX_LOAD_MPY_F16("%3", "%4", "%0")
                     :: "r"(2047), "r"(act), "r"(wt + (2 * o) * MDH_T), "r"(act + MDH_T), "r"(wt + (2 * o + 1) * MDH_T));
        asm volatile(HMX_STORE_AFTER_F16("%0", "%1") :: "r"(out + o * MDH_T), "r"(0) : "memory");
    }
}
// (HTP_APOLL_FAHQ): out tile o (o = 0, 1: K rows 0..31 / 32..63 of the block) = sum over k of act[o][k] x wt[k] (k = KV head x 32-dim chunk; the weight
// tiles are the block-diagonal Q^T of all heads, so one 32-column output tile holds every head's scores), column scale 1.0 + per-head bias (centering)
static inline void md_hq_mm(const __fp16 * act, const __fp16 * wt, __fp16 * out, const uint8_t * sc, uint32_t nk) {
    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int) sc));
    for (uint32_t o = 0; o < 2; o++) {
        const __fp16 * a = act + (size_t) o * nk * MDH_T;
        for (uint32_t k = 0; k < nk; k++) {
            asm volatile(HMX_LOAD_MPY_F16("%1", "%2", "%0") :: "r"(2047), "r"(a + (size_t) k * MDH_T), "r"(wt + (size_t) k * MDH_T));
        }
        asm volatile(HMX_STORE_AFTER_F16("%0", "%1") :: "r"(out + o * MDH_T), "r"(0) : "memory");
    }
}
// PV: out tile o (32 dims of DV) = sum over k of act[k] (P rows of all heads, block-diagonal over the KV heads) x wt[o][k] (V record rows), identity scales
static inline void md_hq_pv_mm(const __fp16 * act, const __fp16 * wt, __fp16 * out, const uint8_t * sc, uint32_t nk, uint32_t no) {
    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int) sc));
    for (uint32_t o = 0; o < no; o++) {
        const __fp16 * w = wt + (size_t) o * nk * MDH_T;
        for (uint32_t k = 0; k < nk; k++) {
            asm volatile(HMX_LOAD_MPY_F16("%1", "%2", "%0") :: "r"(2047), "r"(act + (size_t) k * MDH_T), "r"(w + (size_t) k * MDH_T));
        }
        asm volatile(HMX_STORE_AFTER_F16("%0", "%1") :: "r"(out + o * MDH_T), "r"(0) : "memory");
    }
}
// HMX thread: serve the workers' mailboxes until every worker has posted op 0
MD_HOTZ
static void md_fah_loop(void * data) {
    struct md_fah * F = (struct md_fah *) data;
    uint32_t seen[HTP_MAX_NTHREADS] = { 0 };
    uint32_t live = F->nw, idle = 0;
    // MDFAPH: HMX-thread busy cycles as phase slot 5 of md_faph (host line "FA phases w5": qk = QK products, pv = PV products, whole = the job, blocks = products)
    const bool ph = F->ph; const uint64_t c0 = ph ? hex_get_cycles() : 0, q0 = ph ? HAP_perf_get_qtimer_count() : 0; uint32_t bq = 0, bp = 0, np = 0;
    while (live) {
        bool any = false;
        for (uint32_t t = 0; t < F->nw; t++) {
            struct md_fah_mb * m = &F->mb[t];
            const uint32_t r = atomic_load_explicit(&m->req, memory_order_acquire);
            if (r == seen[t]) continue;
            seen[t] = r; any = true;
            if (m->op == 0) live--;
            else if (m->op == 2) { const uint64_t t0 = ph ? hex_get_cycles() : 0; md_hq_mm(m->act, m->wt, m->out, m->sc, m->nk); if (ph) { bq += (uint32_t) (hex_get_cycles() - t0); np++; } }
            else if (m->op == 3) { const uint64_t t0 = ph ? hex_get_cycles() : 0; md_hq_pv_mm(m->act, m->wt, m->out, m->sc, m->nk & 0xffff, m->nk >> 16); if (ph) { bp += (uint32_t) (hex_get_cycles() - t0); np++; } }
            else md_fah_mm2(m->act, m->wt, m->out, m->sc);
            hex_ord_pub_nohvx();   // the HMX tile stores are complete before the worker sees done (as hmx_queue_process)
            atomic_store_explicit(&m->done, r, memory_order_release);
        }
        if (any) idle = 0;
        else if (++idle > (256u << 20)) { atomic_store_explicit(&F->fail, 1, memory_order_release); break; }
    }
    if (ph) { uint32_t * a = md_faph[5]; a[1] += bq; a[3] += bp; a[8] += np; a[9] += (uint32_t) (hex_get_cycles() - c0); a[10] += (uint32_t) (HAP_perf_get_qtimer_count() - q0); a[11]++; }
}
// worker: one product through its mailbox, waits for it (HVX-stored operand tiles drained + syncht before the request)
static inline bool md_fah_call(struct htp_context * ctx, unsigned int ith, uint32_t * seq, const __fp16 * act, const __fp16 * wt, __fp16 * out, const uint8_t * sc, uint32_t op) {
    struct md_fah_mb * m = &md_fah_st.mb[ith];
    m->op = op & 0xffu; m->nk = op >> 8; m->act = act; m->wt = wt; m->out = out; m->sc = sc;   // op 2 | nk << 8
    op &= 0xffu;
    hex_ord_pub();
    const uint32_t s = ++*seq;
    atomic_store_explicit(&m->req, s, memory_order_release);
    if (op == 0) return true;
    uint32_t spins = 0;
    while (atomic_load_explicit(&m->done, memory_order_acquire) != s) {
        asm volatile(" pause(#2)\n");
        if (++spins > (64u << 20) || atomic_load_explicit(&md_fah_st.fail, memory_order_relaxed)) { md_ss_fail(ctx, 38, 0xd000u | ith, s); return false; }
    }
    return true;
}
#endif
#if __HVX_ARCH__ >= 79
// Q activation tiles of one group (4 f16 rows of 64): tile c = d 32 c .. 32 c + 31; vector 0 = rows 0 / 1, vector 1 = rows 2 / 3, vectors 2..15 zero
static inline void md_fah_qtiles(__fp16 * qt, const uint8_t * const * q) {
    HVX_Vector * t0 = (HVX_Vector *) qt, * t1 = (HVX_Vector *) (qt + MDH_T);
    for (int v = 0; v < 16; v++) t0[v] = t1[v] = Q6_V_vzero();
    for (int p = 0; p < 2; p++) {
        const HVX_VectorPair w = Q6_W_vshuff_VVR(*(const HVX_Vector *) q[2 * p + 1], *(const HVX_Vector *) q[2 * p], -2);
        t0[p] = Q6_V_lo_W(w); t1[p] = Q6_V_hi_W(w);
    }
}
// K^T (weight [d][row]) and V (weight [row][d]) tiles of one KV head of one 64-row block (rows of stride rs, 64 f16 each)
static __attribute__((noinline)) void md_fah_kvtiles(__fp16 * kt, __fp16 * vt, const uint8_t * k_base, const uint8_t * v_base, size_t rs) {
    for (uint32_t rh = 0; rh < 2; rh++) {
        HVX_Vector t[32];
        for (int i = 0; i < 32; i++) t[i] = *(const HVX_Vector *) (k_base + (size_t) (32 * rh + i) * rs);
        mdsf_tr32(t);   // t[p] = d pair p of rows 32 rh .. 32 rh + 31
        HVX_Vector * d0 = (HVX_Vector *) (kt + (2 * rh) * MDH_T), * d1 = (HVX_Vector *) (kt + (2 * rh + 1) * MDH_T);
        for (int v = 0; v < 16; v++) { d0[v] = t[v]; d1[v] = t[16 + v]; }
    }
    for (uint32_t j = 0; j < 64; j += 2) {
        const HVX_VectorPair w = Q6_W_vshuff_VVR(*(const HVX_Vector *) (v_base + (size_t) (j + 1) * rs), *(const HVX_Vector *) (v_base + (size_t) j * rs), -2);
        const uint32_t k = j >> 5, v = (j & 31) >> 1;
        ((HVX_Vector *) (vt + (0 * 2 + k) * MDH_T))[v] = Q6_V_lo_W(w);   // d 0..31
        ((HVX_Vector *) (vt + (1 * 2 + k) * MDH_T))[v] = Q6_V_hi_W(w);   // d 32..63
    }
}
// V weight tiles only: [d tile][row tile], row pairs half-word interleaved
static __attribute__((noinline)) void md_fah_vtiles(__fp16 * vt, const uint8_t * v_base, size_t rs) {
    for (uint32_t j = 0; j < 64; j += 2) {
        const HVX_VectorPair w = Q6_W_vshuff_VVR(*(const HVX_Vector *) (v_base + (size_t) (j + 1) * rs), *(const HVX_Vector *) (v_base + (size_t) j * rs), -2);
        const uint32_t k = j >> 5, v = (j & 31) >> 1;
        ((HVX_Vector *) (vt + (0 * 2 + k) * MDH_T))[v] = Q6_V_lo_W(w);
        ((HVX_Vector *) (vt + (1 * 2 + k) * MDH_T))[v] = Q6_V_hi_W(w);
    }
}
// lane-parity max over the vector (rotations by multiples of one word keep the parity): every even lane = max of the even lanes, odd likewise
static inline HVX_Vector md_fah_pmax(HVX_Vector x) {
    for (int s = 4; s <= 64; s <<= 1) x = Q6_Vhf_vmax_VhfVhf(x, Q6_V_vror_VR(x, s));
    return x;
}
// even / odd half-word lanes of an f16 vector as two f32 vectors (32 lanes each)
static inline HVX_VectorPair md_fah_eo(HVX_Vector x) {
    const HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(x, hvx_vec_splat_f16(1.0f));
    return Q6_W_vcombine_VV(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p)));
}
#endif
#if __HVX_ARCH__ >= 79
// helpers. One DMA on the worker's own chain, waited by descriptor polling; worker 0 leaves its descriptors for the op-end pops (md_extra)
// the other workers pop at once (their queues are empty at the op start: checked at setup). in: DDR -> VTCM (the cache / the shadow are touched by DMA only).
static inline bool md_kts_dma_in(struct htp_fa_context * fx, unsigned int ith, uint8_t * dst, uint64_t src, size_t row, size_t dst_stride, size_t src_stride, uint32_t nrows) {
    dma_queue * q = fx->octx->ctx->dma[ith];
    volatile dma_descriptor_2d * d = &q->ring0->desc[q->ring0->push_idx];
    if (!dma_queue_push(q, dma_make_data(dst, src), dst_stride, src_stride, row, nrows)) return false;
    const bool ok = md_fa_wait(d);
    if (ith == 0) fx->md_extra++; else dma_queue_pop(q);
    return ok;
}
// out: VTCM bytes this thread just stored with HVX -> the shadow (hvxsrc: drain + syncht before the descriptor)
static inline bool md_kts_dma_out(struct htp_fa_context * fx, unsigned int ith, uint64_t dst, const uint8_t * src, size_t row, size_t dst_stride, size_t src_stride, uint32_t nrows) {
    dma_queue * q = fx->octx->ctx->dma[ith];
    volatile dma_descriptor_2d * d = &q->ring0->desc[q->ring0->push_idx];
    if (!dma_queue_push_hvxsrc(q, dma_make_data((void *) (uintptr_t) dst, src), dst_stride, src_stride, row, nrows)) return false;
    const bool ok = md_fa_wait(d);
    if (ith == 0) fx->md_extra++; else dma_queue_pop(q);
    return ok;
}
// K^T weight tiles (4 x 2 KiB) of one head from 64 row-major rows (stride rs)
static __attribute__((noinline)) void md_fah_ktiles(__fp16 * kt, const uint8_t * k_base, size_t rs) {
    for (uint32_t rh = 0; rh < 2; rh++) {
        HVX_Vector t[32];
        for (int i = 0; i < 32; i++) t[i] = *(const HVX_Vector *) (k_base + (size_t) (32 * rh + i) * rs);
        mdsf_tr32(t);
        HVX_Vector * d0 = (HVX_Vector *) (kt + (2 * rh) * MDH_T), * d1 = (HVX_Vector *) (kt + (2 * rh + 1) * MDH_T);
        for (int v = 0; v < 16; v++) { d0[v] = t[v]; d1[v] = t[16 + v]; }
    }
}
// current row (local index lr in the block, f16 row of one head at src, 64 values) into the head's K^T tiles: word p (d 2p, 2p+1) -> byte p * 128 + (lr % 32) * 4
// of row tile lr / 32 (the two dim tiles are contiguous: p * 128 runs across them); HVX byte-masked stores (VTCM)
static inline void md_kts_kpatch(uint8_t * kt, const uint8_t * src, uint32_t lr) {
    uint8_t * col = kt + (size_t) (lr / 32) * 2 * HMX_FP16_TILE_SIZE;
    const uint32_t l = lr % 32;
    const HVX_VectorPred qm = Q6_Q_and_QQn(Q6_Q_vsetq2_R(l * 4 + 4), Q6_Q_vsetq_R(l * 4));
    const HVX_Vector x = *(const HVX_UVector *) src;
    for (uint32_t p = 0; p < 32; p++) Q6_vmem_QRIV(qm, (HVX_Vector *) (void *) (col + (size_t) p * 128), Q6_V_vror_VR(x, (4 * (p + 32 - l)) & 127));   // word p of the row at lane l
}
// current row into the head's V tiles ([dim tile][row tile]): line (lr % 32) / 2 of row tile lr / 32, half-word lanes 2 d + (lr & 1) of each dim tile
static inline void md_kts_vpatch(uint8_t * vt, const uint8_t * src, uint32_t lr) {
    const HVX_Vector x = *(const HVX_UVector *) src, z = Q6_V_vzero();
    const HVX_VectorPair w = (lr & 1) ? Q6_W_vshuff_VVR(x, z, -2) : Q6_W_vshuff_VVR(z, x, -2);
    const HVX_VectorPred qm = Q6_Q_vand_VR(Q6_V_vsplat_R((lr & 1) ? (int) 0xffff0000 : 0x0000ffff), 0xffffffffu);
    uint8_t * l0 = vt + (size_t) (lr / 32) * HMX_FP16_TILE_SIZE + (size_t) ((lr % 32) / 2) * 128;
    Q6_vmem_QRIV(qm, (HVX_Vector *) (void *) l0, Q6_V_lo_W(w));                              // d 0..31 (dim tile 0)
    Q6_vmem_QRIV(qm, (HVX_Vector *) (void *) (l0 + 2 * HMX_FP16_TILE_SIZE), Q6_V_hi_W(w));   // d 32..63 (dim tile 1)
}
#endif
#define MD_FABLK_ROWS 32   // query heads per worker (per-head state lives in VTCM, the 16 KB worker stack only holds the head table)
MD_HOTZ
static __attribute__((noinline)) void md_fa_blk_wait(struct htp_fa_context * fx, unsigned int ith, uint32_t ib, const uint8_t ** kb, const uint8_t ** vb) {
    struct htp_context * ctx = fx->octx->ctx;
    struct md_pf_state * pf = ctx->pf;
    const uint32_t k0 = fx->md_rk0 + 2 * ib;
    uint8_t * pk = md_pf_wait_tile(pf, k0);
    uint8_t * pv = md_pf_wait_tile(pf, k0 + 1);
    if (!pk || !pv) { pk = pv = fx->md_sm; }   // agent error (reported): results are not used
    else if (fx->md_fix_n[ib] && (!fx->md_kts || fx->md_kts_v)) {   // KTSV: the K record is row-major (legacy re-read), the V tiles are patched in md_kts_block
   {   // the tile records get the current row in md_fa_thread_bo_xb (tile lanes), not a row-major re-read
        // rows this batch's SET_ROWS wrote into the block (the record may have been issued before them): re-read by the block's only consumer after the record landed,
        // on its own DMA chain (worker 0: dma[0], popped with the op's descriptors through md_extra; workers 1..n-1: their queue is empty at the op start, checked at setup)
        dma_queue * q = ctx->dma[ith];
        for (uint32_t i = fx->md_fix_s[ib]; i < (uint32_t) fx->md_fix_s[ib] + fx->md_fix_n[ib]; i++) {
            if (fx->md_kts_v && fx->md_fix_kv[i]) continue;
            volatile dma_descriptor_2d * d = &q->ring0->desc[q->ring0->push_idx];
            const uint32_t b = fx->md_fix_b[i];
            dma_queue_push(q, dma_make_data((fx->md_fix_kv[i] ? pv : pk) + fx->md_fix_off[i], fx->md_fix_src[i]), b, b, b, 1);
            md_fa_wait(d);
            if (ith == 0) fx->md_extra++;
            else dma_queue_pop(q);
        }
    }
    }
    if (fx->octx->src[3]) md_fa_wait(fx->md_desc[0]);
    *kb = pk; *vb = pv;
}

#if __HVX_ARCH__ >= 79
// KTSV: make the tile records of block ib current: a stale layer (epoch) rebuilds the tiles from the row-major cache block (DMA , HVX in VTCM
// DMA out to the shadow); otherwise the rows this step's SET_ROWS wrote are patched into the tile lanes and only those lanes go back to the shadow.
// KTSV: only the V record is a tile record (K is row-major; its row is re-read by the legacy fix-up in md_fa_blk_wait). Rule zero: cache / shadow by DMA only.
static __attribute__((noinline)) void md_kts_block(struct htp_fa_context * factx, unsigned int ith, uint32_t ib, const uint8_t * md_kb, const uint8_t * md_vb) {
    struct htp_context * ctx = factx->octx->ctx;
    const struct htp_tensor * k = factx->octx->src[1], * v = factx->octx->src[2];
    const size_t nbk1 = k->nb[1], nbk2 = k->nb[2], nbv1 = v->nb[1], nbv2 = v->nb[2];
    const uint32_t ic_start = ib * FLASH_ATTN_BLOCK_SIZE;
    const bool vo = factx->md_kts_v;
    uint8_t * kr = (uint8_t *) (uintptr_t) md_kb, * vr = (uint8_t *) (uintptr_t) md_vb, * scr = factx->md_kts_scr + factx->md_kts_scr_stride * ith;
    const uint64_t kc = k->data + (uint64_t) ic_start * nbk1, vc = v->data + (uint64_t) ic_start * nbv1;
    const uint64_t ks = (uint64_t) ((int64_t) kc + factx->md_kts_delta), vs = (uint64_t) ((int64_t) vc + factx->md_kts_delta);
    const uint32_t nkvh = k->ne[2];
    bool ok = ((((uintptr_t) vr) | (vo ? 0u : (uintptr_t) kr)) & 2047u) == 0;   // HMX tiles straight from the records: 2 KiB aligned by the agent (memdec.c)
    const uint64_t kts_t0 = HAP_perf_get_qtimer_count();
    if (factx->md_kts_rb) {
        if (!vo) {
            ok = ok && md_kts_dma_in(factx, ith, scr, kc, nbk1, nbk1, nbk1, 64);
            for (uint32_t h = 0; ok && h < nkvh; h++) md_fah_ktiles((__fp16 *) (void *) (kr + (size_t) h * 8192), scr + (size_t) h * nbk2, nbk1);
        }
        ok = ok && md_kts_dma_in(factx, ith, scr, vc, nbv1, nbv1, nbv1, 64);
        for (uint32_t h = 0; ok && h < nkvh; h++) md_fah_vtiles((__fp16 *) (void *) (vr + (size_t) h * 8192), scr + (size_t) h * nbv2, nbv1);
        if (!vo) ok = ok && md_kts_dma_out(factx, ith, ks, kr, nbk1, nbk1, nbk1, 64);
        ok = ok && md_kts_dma_out(factx, ith, vs, vr, nbv1, nbv1, nbv1, 64);
    } else {
        for (uint32_t i = factx->md_fix_s[ib]; ok && i < (uint32_t) factx->md_fix_s[ib] + factx->md_fix_n[ib]; i++) {
            const bool isv = factx->md_fix_kv[i] != 0;
            if (vo && !isv) continue;   // KTSV: the K row went into the row-major record by the legacy fix-up
            const uint32_t lr = factx->md_fix_off[i] / (uint32_t) nbk1;
            ok = ok && md_kts_dma_in(factx, ith, scr, factx->md_fix_src[i], factx->md_fix_b[i], factx->md_fix_b[i], factx->md_fix_b[i], 1);
            uint8_t * rec = isv ? vr : kr;
            const uint64_t sh = isv ? vs : ks;
            for (uint32_t h = 0; ok && h < nkvh; h++) {
                uint8_t * th = rec + (size_t) h * 8192;
                if (!isv) {   // K: 32 word lanes at stride 128 B -> the shadow by one 2-D DMA of 4-byte rows (128 B of new data per head)
                    md_kts_kpatch(th, scr + (size_t) h * nbk2, lr);
                    const size_t o = (size_t) (lr / 32) * 2 * HMX_FP16_TILE_SIZE + (size_t) (lr % 32) * 4;
                    ok = ok && md_kts_dma_out(factx, ith, sh + (size_t) h * 8192 + o, th + o, 128, 128, 4, 32);
                } else {      // V: the two 128-B lines of the row pair (one per dim tile; the partner row's lanes as the record holds them)
                    md_kts_vpatch(th, scr + (size_t) h * nbv2, lr);
                    const size_t o = (size_t) (lr / 32) * HMX_FP16_TILE_SIZE + (size_t) ((lr % 32) / 2) * 128;
                    ok = ok && md_kts_dma_out(factx, ith, sh + (size_t) h * 8192 + o, th + o, 2 * HMX_FP16_TILE_SIZE, 2 * HMX_FP16_TILE_SIZE, 128, 2);
                }
            }
        }
    }
    if (factx->md_kts_rb) { __atomic_fetch_add(&md_kts_stat[0], 1u, __ATOMIC_RELAXED); __atomic_fetch_add(&md_kts_stat[1], (uint32_t) (HAP_perf_get_qtimer_count() - kts_t0), __ATOMIC_RELAXED); }
    else if (factx->md_fix_n[ib]) __atomic_fetch_add(&md_kts_stat[2], 1u, __ATOMIC_RELAXED);
    if (!ok) md_ss_fail(ctx, 96, 0x40u | ith, ib);   // reason 96 (kv_tiled): a shadow DMA failed
    hex_ord_pub();   // the patched / rebuilt tiles (HVX stores) complete before the HMX reads them
}
// acc[h] (f32, 2 vectors) = acc[h] * ms[h] + O[h] (the f16 O tiles: vector hq = heads (2 hq, 2 hq + 1) interleaved per d)
static inline void md_fah_oupd(const __fp16 * ot, float * const * acc, const HVX_Vector * ms) {
    for (uint32_t o = 0; o < 2; o++) for (uint32_t hq = 0; hq < 2; hq++) {
        const HVX_VectorPair e = md_fah_eo(((const HVX_Vector *) (ot + o * MDH_T))[hq]);
        for (uint32_t e2 = 0; e2 < 2; e2++) {
            HVX_Vector * av = (HVX_Vector *) acc[2 * hq + e2];
            av[o] = HVX_OP_ADD_F32(HVX_OP_MUL_F32(av[o], ms[2 * hq + e2]), e2 ? Q6_V_hi_W(e) : Q6_V_lo_W(e));
        }
    }
}
// post a product without waiting / wait for the worker's outstanding one
static inline bool md_fah_post(unsigned int ith, uint32_t * seq, const __fp16 * act, const __fp16 * wt, __fp16 * out, const uint8_t * sc) {
    struct md_fah_mb * m = &md_fah_st.mb[ith];
    m->op = 1; m->act = act; m->wt = wt; m->out = out; m->sc = sc;
    hex_ord_pub();
    atomic_store_explicit(&m->req, ++*seq, memory_order_release);
    return true;
}
static inline bool md_fah_wait(struct htp_context * ctx, unsigned int ith, uint32_t s) {
    struct md_fah_mb * m = &md_fah_st.mb[ith];
    uint32_t spins = 0;
    while (atomic_load_explicit(&m->done, memory_order_acquire) != s) {
        asm volatile(" pause(#2)\n");
        if (++spins > (64u << 20) || atomic_load_explicit(&md_fah_st.fail, memory_order_relaxed)) { md_ss_fail(ctx, 38, 0xd000u | ith, s); return false; }
    }
    return true;
}
#endif
#if __HVX_ARCH__ >= 73
// ---------------------------------------------------------------------------------------------------------------
// (HTP_APOLL_FAHQ, plan kernels.fa_qk hmx): QK of a 64-row K/V block for ALL heads as one HMX product per block.
// S^T = K Q^T: the activation tiles are the K rows of the record (row pairs half-word interleaved: one vshuff per two rows and 64 dims, no transpose),
// the weight tiles the block-diagonal Q^T of all heads (k index = (KV head, dim): W[(g, d)][h] = q_h[d] if head h reads KV head g, else 0), built once
// per call. Output tile o = K rows 32 o .. 32 o + 31 x 32 head columns: every head's 64 scores of the block in 2 tiles (the zero blocks of W add exact zeros).
// Column scale 1.0 and a per-head bias b_h = -hf(M_h / scale) (M_h = the worker's running max of head h): the f16 output holds dot - M / scale,
// which is small for the rows that matter, and the worker adds M / scale back in f32 before the scale (first block of a worker: one extra product with
// the block's own per-head max). The scores leave in the layout of the HVX QK bodies (sc[2 h] rows 0..31, sc[2 h + 1] rows 32..63, f32, scaled):
// softmax and PV are unchanged. Class E: f16 products accumulated by HMX, f16 rounding of the centered dot.
// ---------------------------------------------------------------------------------------------------------------
MD_HOTZ
static inline void md_hq_tr32(HVX_Vector * r) {   // transpose 32 x 32 words in place (r[i] lane j -> r[j] lane i)
#pragma unroll
    for (int s = 0; s < 5; s++) {
        const int w = 1 << s;
#pragma unroll
        for (int i = 0; i < 32; i++) {
            if (i & w) continue;
            const HVX_VectorPair p = Q6_W_vshuff_VVR(r[i + w], r[i], 4 << s);
            r[i] = Q6_V_lo_W(p); r[i + w] = Q6_V_hi_W(p);
        }
    }
}
static inline HVX_VectorPred md_hq_lanes(uint32_t a, uint32_t b) {   // word lanes [a, b), 0 <= a <= b <= 32
    return Q6_Q_and_QQn(Q6_Q_vsetq2_R(4 * b), Q6_Q_vsetq_R(4 * a));
}
// weight tiles: tile (g, c) (c = 32-dim chunk) vector i = dim pair (32 c + 2 i, + 1), word h = (q_h[32 c + 2 i], q_h[32 c + 2 i + 1]) for the heads of KV head g, else 0
// r = 32 vectors of VTCM scratch (the worker stack is 16 KiB)
MD_HOTZ
static __attribute__((noinline)) void md_hq_wtiles(__fp16 * wt, HVX_Vector * r, const struct md_fa_bo_head * hd, uint32_t nq, uint32_t dk,
                                                   const uint32_t * grp_start, const uint32_t * grp_len, const uint32_t * grp_ik2, uint32_t n_grp) {
    const uint32_t nc = dk / 32;
    for (uint32_t v = 0; v < dk / 64; v++) {
        for (uint32_t h = 0; h < 32; h++) r[h] = h < nq ? ((const HVX_Vector *) hd[h].q)[v] : Q6_V_vzero();
        md_hq_tr32(r);   // r[j] lane h = word 32 v + j of q_h (dims 64 v + 2 j, + 1)
        for (uint32_t gi = 0; gi < n_grp; gi++) {
            const HVX_VectorPred m = md_hq_lanes(grp_start[gi], grp_start[gi] + grp_len[gi]);
            for (uint32_t hf = 0; hf < 2; hf++) {
                HVX_Vector * t = (HVX_Vector *) (wt + (size_t) (grp_ik2[gi] * nc + 2 * v + hf) * MDH_T);
                for (uint32_t i = 0; i < 16; i++) t[i] = Q6_V_vmux_QVV(m, r[16 * hf + i], Q6_V_vzero());
            }
        }
    }
}
// activation tiles of one block: tile (o, g, c) vector j = K rows (32 o + 2 j, + 1) of KV head g, dims 32 c .. 32 c + 31, half-word interleaved
MD_HOTZ
static __attribute__((noinline)) void md_hq_ktiles(__fp16 * act, const uint8_t * kb, size_t k_rs, size_t nbk2, uint32_t nkv, uint32_t dk) {
    // per (row tile o, KV head g, 64-dim vector v): 32 row loads, 16 vshuffs, then two runs of 16 contiguous stores (tile (o, g, 2 v) and (o, g, 2 v + 1));
    // the store order of the first version (one vector per tile, 2 KiB apart) ran at ~7 cycles per vector (MDFAHQDG, 4B: 3.3 us per block)
    const uint32_t nc = dk / 32, nk = nkv * nc;
    for (uint32_t o = 0; o < 2; o++) {
        for (uint32_t g = 0; g < nkv; g++) {
            for (uint32_t v = 0; v < dk / 64; v++) {
                const uint8_t * src = kb + (size_t) (32 * o) * k_rs + (size_t) g * nbk2 + 128 * v;
                HVX_Vector * t0 = (HVX_Vector *) (act + (size_t) (o * nk + g * nc + 2 * v) * MDH_T), * t1 = t0 + 16;
#pragma unroll 4
                for (uint32_t j = 0; j < 16; j++) {
                    const HVX_VectorPair w = Q6_W_vshuff_VVR(*(const HVX_Vector *) (src + (size_t) (2 * j + 1) * k_rs), *(const HVX_Vector *) (src + (size_t) (2 * j) * k_rs), -2);
                    t0[j] = Q6_V_lo_W(w); t1[j] = Q6_V_hi_W(w);
                }
            }
        }
    }
}
// column scales of the product (word h: low half 1.0, high half the bias b_h) from the f32 lane vector mr (lane h = M_h / scale, 0 = no centering);
// returns nb (f32 lane h = -b_h exactly, the value the worker adds back)
static inline HVX_Vector md_hq_bias(uint8_t * sc, HVX_Vector mr) {
    const HVX_Vector bh = hvx_vec_f32_to_f16(Q6_V_vxor_VV(mr, Q6_V_vsplat_R(0x80000000)), Q6_V_vzero());   // hf lanes 0..31 = b_h = hf(-M_h / scale)
    const HVX_VectorPair w = Q6_W_vshuff_VVR(bh, Q6_Vh_vsplat_R(0x3c00), -2);   // word h = (1.0, b_h)
    ((HVX_Vector *) sc)[0] = Q6_V_lo_W(w);
    ((HVX_Vector *) sc)[1] = Q6_V_vzero();
    return Q6_V_vxor_VV(Q6_V_lo_W(hvx_vec_f16_to_f32(bh)), Q6_V_vsplat_R(0x80000000));
}
// scores of the block: sc[2 h] = rows 0..31, sc[2 h + 1] = rows 32..63 of head h, f32 = (O + nb_h) * scale. In VTCM, no stack arrays: e = the output
// tiles themselves (vector j is read before e[j] is written), od = sc[32..63]; the final interleave writes sc[2 h], sc[2 h + 1] only over od rows already read
MD_HOTZ
static __attribute__((noinline)) void md_hq_scores(__fp16 * out, HVX_Vector nb, float scale, uint32_t nq, HVX_Vector * sc) {
    HVX_Vector * e = (HVX_Vector *) out, * od = sc + 32;
    const HVX_Vector one = hvx_vec_splat_f16(1.0f), sv = hvx_vec_splat_f32(scale);
    for (uint32_t j = 0; j < 32; j++) {   // vector j = rows (2 j, 2 j + 1) (j = 16 o + local), word h = head h
        const HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(((const HVX_Vector *) out)[j], one);   // lo = even half-words (row 2 j), hi = odd (row 2 j + 1)
        e[j]  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(p), nb)), sv));
        od[j] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_hi_W(p), nb)), sv));
    }
    md_hq_tr32(e); md_hq_tr32(od);   // e[h] lane j = row 2 j of head h, od[h] lane j = row 2 j + 1
    for (uint32_t h = 0; h < nq; h++) {
        const HVX_VectorPair w = Q6_W_vshuff_VVR(od[h], e[h], -4);
        sc[2 * h] = Q6_V_lo_W(w); sc[2 * h + 1] = Q6_V_hi_W(w);
    }
}
// PV: V weight tiles of one block: tile (o, g, kc) (o = 32 dims of DV, kc = 32 rows) vector i = V rows (32 kc + 2 i, + 1) of KV head g, half-word interleaved
MD_HOTZ
static __attribute__((noinline)) void md_hq_vtiles(__fp16 * wt, const uint8_t * vb, size_t v_rs, size_t nbv2, uint32_t nkv, uint32_t dv) {
    // per (KV head g, 32-row chunk kc, 64-dim vector v): 32 row loads, 16 vshuffs, two runs of 16 contiguous stores (tiles (2 v, kt) and (2 v + 1, kt))
    const uint32_t nk = 2 * nkv;
    for (uint32_t g = 0; g < nkv; g++) {
        for (uint32_t kc = 0; kc < 2; kc++) {
            const uint32_t kt = 2 * g + kc;
            for (uint32_t v = 0; v < dv / 64; v++) {
                const uint8_t * src = vb + (size_t) g * nbv2 + (size_t) (32 * kc) * v_rs + 128 * v;
                HVX_Vector * t0 = (HVX_Vector *) (wt + (size_t) ((2 * v) * nk + kt) * MDH_T), * t1 = (HVX_Vector *) (wt + (size_t) ((2 * v + 1) * nk + kt) * MDH_T);
#pragma unroll 4
                for (uint32_t i = 0; i < 16; i++) {
                    const HVX_VectorPair w = Q6_W_vshuff_VVR(*(const HVX_Vector *) (src + (size_t) (2 * i + 1) * v_rs), *(const HVX_Vector *) (src + (size_t) (2 * i) * v_rs), -2);
                    t0[i] = Q6_V_lo_W(w); t1[i] = Q6_V_hi_W(w);
                }
            }
        }
    }
}
// PV: P activation tiles: tile (g, kc) vector j = heads (2 j, 2 j + 1) x keys 32 kc.. 32 kc + 31, half-word interleaved; a head's row is non-zero only
// its KV head's tiles. Every (tile, vector) a head pair touches is rewritten each block; the rest stays zero (cleared once per call).
MD_HOTZ
static __attribute__((noinline)) void md_hq_ptiles(__fp16 * at, const HVX_Vector * pp, uint32_t ps, const uint32_t * hg, uint32_t nq) {   // P of head h at pp[ps h]
    for (uint32_t j = 0; j < nq / 2; j++) {
        const uint32_t g0 = hg[2 * j], g1 = hg[2 * j + 1];
        const HVX_VectorPair w = Q6_W_vshuff_VVR(pp[ps * (2 * j + 1)], pp[ps * (2 * j)], -2);
        if (g0 == g1) {
            ((HVX_Vector *) (at + (size_t) (2 * g0) * MDH_T))[j] = Q6_V_lo_W(w);
            ((HVX_Vector *) (at + (size_t) (2 * g0 + 1) * MDH_T))[j] = Q6_V_hi_W(w);
        } else {   // the pair spans two KV heads (GQA 3): each gets its own half
            const HVX_VectorPair w0 = Q6_W_vshuff_VVR(Q6_V_vzero(), pp[ps * (2 * j)], -2), w1 = Q6_W_vshuff_VVR(pp[ps * (2 * j + 1)], Q6_V_vzero(), -2);
            ((HVX_Vector *) (at + (size_t) (2 * g0) * MDH_T))[j] = Q6_V_lo_W(w0);
            ((HVX_Vector *) (at + (size_t) (2 * g0 + 1) * MDH_T))[j] = Q6_V_hi_W(w0);
            ((HVX_Vector *) (at + (size_t) (2 * g1) * MDH_T))[j] = Q6_V_lo_W(w1);
            ((HVX_Vector *) (at + (size_t) (2 * g1 + 1) * MDH_T))[j] = Q6_V_hi_W(w1);
        }
    }
}
// PV: acc[h] (f32, DV / 32 vectors) = acc[h] * ms[h] + O[h]; O tile o vector j = heads (2 j, 2 j + 1) interleaved per dim
MD_HOTZ
static __attribute__((noinline)) void md_hq_oupd(const __fp16 * ot, const struct md_fa_bo_head * hd, const HVX_Vector * ms, uint32_t mst, uint32_t nq, uint32_t dv) {   // ms splat of head h at ms[mst h]
    const HVX_Vector one = hvx_vec_splat_f16(1.0f);
    for (uint32_t o = 0; o < dv / 32; o++) {
        for (uint32_t j = 0; j < nq / 2; j++) {
            const HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(((const HVX_Vector *) (ot + (size_t) o * MDH_T))[j], one);   // lo = even half-words (head 2 j), hi = odd
            HVX_Vector * a0 = (HVX_Vector *) hd[2 * j].vkq, * a1 = (HVX_Vector *) hd[2 * j + 1].vkq;
            a0[o] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(a0[o], ms[mst * (2 * j)]), Q6_V_lo_W(p)));
            a1[o] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(a1[o], ms[mst * (2 * j + 1)]), Q6_V_hi_W(p)));
        }
    }
}
// softmax in the transposed layout (plan kernels.fa_hq_sfm, HTP_APOLL_FAHQSFM; with fa_hq_pv): the block's scores stay in the product's layout
// (vector = two K rows, lane = head), so the max / exp / sum of every head are element-wise over 64 vectors (no per-head reductions, no per-group bodies).
// e = the output tiles (in place), od = sc[32..63]; out: sc[h] = P of head h (f16, 64 keys in order: one 32 x 32 word transpose), sc[32 + h] = splat of ms_h,
// *Mh / *Sh = running max / sum (lane = head). Mask: -inf (and below) as -65504, slope 1 (max_bias 0: setup). f32 math as kernels.fa_softmax f32.
// splat of word lane h of v (vector ops only: scalar reads of HVX-stored data stall until the stores retire)
static inline HVX_Vector md_hq_lane_splat(HVX_Vector v, uint32_t h) {
    HVX_Vector y = Q6_V_vand_VV(Q6_V_vror_VR(v, 4 * h), Q6_V_vmux_QVV(Q6_Q_vsetq_R(4), Q6_V_vsplat_R(-1), Q6_V_vzero()));
    y = Q6_V_vor_VV(y, Q6_V_vror_VR(y, 128 - 4));
    y = Q6_V_vor_VV(y, Q6_V_vror_VR(y, 128 - 8));
    y = Q6_V_vor_VV(y, Q6_V_vror_VR(y, 128 - 16));
    y = Q6_V_vor_VV(y, Q6_V_vror_VR(y, 128 - 32));
    return Q6_V_vor_VV(y, Q6_V_vror_VR(y, 128 - 64));
}
// masked = the block holds a masked row (md_fa_vmask_rows): only then the mask row is read (scalar, rare: the last blocks of the context); else every mask value is 0
MD_HOTZ
static __attribute__((noinline)) void md_hq_sfmT(__fp16 * out, HVX_Vector nb, float scale, const __fp16 * mask, bool masked, HVX_Vector * Mh, HVX_Vector * Sh, HVX_Vector * sc) {
    HVX_Vector * e = (HVX_Vector *) out, * od = sc + 32;
    const HVX_Vector one = hvx_vec_splat_f16(1.0f), sv = hvx_vec_splat_f32(scale);
    HVX_Vector bm = hvx_vec_splat_f32(-3.0e38f);
    for (uint32_t j = 0; j < 32; j++) {
        float m0 = 0.0f, m1 = 0.0f;
        if (masked) {
            m0 = (float) mask[2 * j]; m1 = (float) mask[2 * j + 1];
            if (!(m0 > -65504.0f)) m0 = -65504.0f;
            if (!(m1 > -65504.0f)) m1 = -65504.0f;
        }
        const HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(((const HVX_Vector *) out)[j], one);   // lo = row 2 j, hi = row 2 j + 1 (lane = head)
        const HVX_Vector se = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(p), nb)), sv));
        const HVX_Vector so = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_hi_W(p), nb)), sv));
        const HVX_Vector a0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(se, hvx_vec_splat_f32(m0)));
        const HVX_Vector a1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(so, hvx_vec_splat_f32(m1)));
        e[j] = a0; od[j] = a1;
        bm = Q6_Vsf_vmax_VsfVsf(bm, Q6_Vsf_vmax_VsfVsf(a0, a1));
    }
    const HVX_Vector Mo = *Mh, Mn = Q6_Vsf_vmax_VsfVsf(Mo, bm);
    const HVX_Vector ms = hvx_vec_exp_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(Mo, Mn)));
    HVX_Vector sum = Q6_V_vzero();
    for (uint32_t j = 0; j < 32; j++) {
        const HVX_Vector pe = hvx_vec_exp_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(e[j], Mn)));
        const HVX_Vector po = hvx_vec_exp_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(od[j], Mn)));
        const HVX_Vector ph = hvx_vec_f32_to_f16_shuff(pe, po);   // word h = (P of row 2 j, row 2 j + 1) of head h
        const HVX_VectorPair pr = Q6_Wqf32_vmpy_VhfVhf(ph, one);   // the row sum uses the rounded P (as md_fa_sfm_exact): numerator and denominator see the same weights
        sum = Q6_Vqf32_vadd_Vqf32Vqf32(sum, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(pr), Q6_V_hi_W(pr)));
        sc[j] = ph;
    }
    *Sh = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(*Sh, ms), sum));
    *Mh = Mn;
    md_hq_tr32(sc);   // sc[h] word j = rows (2 j, 2 j + 1) of head h: P of head h in key order
    for (uint32_t h = 0; h < 32; h++) od[h] = md_hq_lane_splat(ms, h);
}
// md_hq_sfmT for <= 8 heads (Qwen3.5-0.8B / 2B): the 32 output row-pair vectors use lanes 0..7 only, so four of them are packed into one vector
// (lanes 8 k .. 8 k + 7 = row pair 4 m + k) before the max / exp / sum: 16 exp vectors per block instead of 64. The running M / S stay replicated (lane l = head l % 8),
// so every consumer that reads lane h < 8 (centering bias, final M / S, the ms splats) sees head h. Same f32 math as md_hq_sfmT (sum order of its own).
MD_HOTZ
static __attribute__((noinline)) void md_hq_sfmT8(__fp16 * out, HVX_Vector nb, float scale, const __fp16 * mask, bool masked, HVX_Vector * Mh, HVX_Vector * Sh, HVX_Vector * sc) {
    HVX_Vector * E = sc + 32, * O = sc + 40;   // packed even / odd rows (the od area, rewritten with the ms splats at the end)
    const HVX_Vector one = hvx_vec_splat_f16(1.0f), sv = hvx_vec_splat_f32(scale);
    HVX_Vector bm = hvx_vec_splat_f32(-3.0e38f);
    for (uint32_t m = 0; m < 8; m++) {
        HVX_Vector pe = Q6_V_vzero(), po = Q6_V_vzero();
        for (uint32_t k = 0; k < 4; k++) {
            const uint32_t j = 4 * m + k;
            const HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(((const HVX_Vector *) out)[j], one);   // lo = row 2 j, hi = row 2 j + 1 (lane = head)
            HVX_Vector se = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_lo_W(p), nb)), sv));
            HVX_Vector so = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_V_hi_W(p), nb)), sv));
            if (masked) {
                float m0 = (float) mask[2 * j], m1 = (float) mask[2 * j + 1];
                if (!(m0 > -65504.0f)) m0 = -65504.0f;
                if (!(m1 > -65504.0f)) m1 = -65504.0f;
                se = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(se, hvx_vec_splat_f32(m0)));
                so = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(so, hvx_vec_splat_f32(m1)));
            }
            const HVX_VectorPred q = md_hq_lanes(8 * k, 8 * k + 8);
            pe = Q6_V_vmux_QVV(q, Q6_V_vror_VR(se, (128 - 32 * k) & 127), pe);   // lane i -> lane i + 8 k
            po = Q6_V_vmux_QVV(q, Q6_V_vror_VR(so, (128 - 32 * k) & 127), po);
        }
        E[m] = pe; O[m] = po;
        bm = Q6_Vsf_vmax_VsfVsf(bm, Q6_Vsf_vmax_VsfVsf(pe, po));
    }
    bm = Q6_Vsf_vmax_VsfVsf(bm, Q6_V_vror_VR(bm, 32));
    bm = Q6_Vsf_vmax_VsfVsf(bm, Q6_V_vror_VR(bm, 64));   // lane l = max over lanes l mod 8 (+ 8, 16, 24): replicated per-head block max
    const HVX_Vector Mo = *Mh, Mn = Q6_Vsf_vmax_VsfVsf(Mo, bm);
    const HVX_Vector ms = hvx_vec_exp_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(Mo, Mn)));
    HVX_Vector sum = Q6_V_vzero();
    for (uint32_t m = 0; m < 8; m++) {
        const HVX_Vector pe = hvx_vec_exp_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(E[m], Mn)));
        const HVX_Vector po = hvx_vec_exp_f32(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(O[m], Mn)));
        const HVX_Vector ph = hvx_vec_f32_to_f16_shuff(pe, po);   // word l = (P even row, P odd row) of lane l
        const HVX_VectorPair pr = Q6_Wqf32_vmpy_VhfVhf(ph, one);   // the row sum uses the rounded P
        sum = Q6_Vqf32_vadd_Vqf32Vqf32(sum, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(pr), Q6_V_hi_W(pr)));
        for (uint32_t k = 0; k < 4; k++) sc[4 * m + k] = Q6_V_vror_VR(ph, 32 * k);   // row pair 4 m + k back to lanes 0..7 (lanes >= 8: other rows, never read)
    }
    HVX_Vector ss = Q6_Vsf_equals_Vqf32(sum);
    ss = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(ss, Q6_V_vror_VR(ss, 32)));
    ss = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(ss, Q6_V_vror_VR(ss, 64)));   // replicated per-head block sum
    *Sh = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(*Sh, ms), ss));
    *Mh = Mn;
    md_hq_tr32(sc);   // sc[h] word j = rows (2 j, 2 j + 1) of head h (h < 8)
    for (uint32_t h = 0; h < 32; h++) sc[32 + h] = md_hq_lane_splat(ms, h);
}
// per-head max of the raw block output (bias 0) as the f32 lane vector M / scale (lane h), for the centering of a worker's first block
static inline HVX_Vector md_hq_rawmax(const __fp16 * out) {
    HVX_Vector m = ((const HVX_Vector *) out)[0];
    for (uint32_t j = 1; j < 32; j++) m = Q6_Vhf_vmax_VhfVhf(m, ((const HVX_Vector *) out)[j]);
    m = Q6_Vhf_vmax_VhfVhf(m, Q6_V_vror_VR(m, 2));   // low half of word h = max of both rows
    return Q6_V_lo_W(hvx_vec_f16_to_f32(Q6_Vh_vdeal_Vh(m)));   // hf lanes 0..31 = the low halves -> f32 lanes 0..31
}
#endif
MD_HOTZ
static __attribute__((noinline)) void md_fa_thread_bo_xb(struct htp_fa_context * factx, unsigned int ith) {
    const struct htp_ops_context * octx = factx->octx;
    const struct htp_tensor * q     = octx->src[0];
    const struct htp_tensor * k     = octx->src[1];
    const struct htp_tensor * v     = octx->src[2];
    const struct htp_tensor * mask  = octx->src[3];
    const struct htp_tensor * dst   = octx->dst;
    struct htp_context * ctx = octx->ctx;

    const uint32_t nek1 = k->ne[1];
    const uint32_t nbk1 = k->nb[1], nbk2 = k->nb[2];
    const uint32_t nbv1 = v->nb[1], nbv2 = v->nb[2];
    const uint32_t DK = k->ne[0], DV = v->ne[0];
    const size_t size_q_row = DK * ((q->type == HTP_TYPE_F32) ? 4 : 2);
    const size_t k_rs = k->nb[1], v_rs = v->nb[1];
    const bool qk2   = (ctx->md_flags2 & HTP_MD2_FAQK2) != 0;
    const bool pvx   = (ctx->md_f2 & HTP_F2_FAPVX) != 0;
    const bool x64   = qk2 && DK == 64 && DV == 64 && pvx && !factx->has_softcap;
    const bool xok   = (qk2 && DK == 128 && DV == 128 && !factx->has_softcap) || x64;
    const bool post2 = (ctx->md_f2 & HTP_F2_FAPOST2) != 0;
    const bool qkx4  = (ctx->md_f2 & HTP_F2_FAQKX4) != 0;
    const bool qkxu  = (ctx->md_f2 & HTP_F2_FAQKXU) != 0;
    const bool qkz   = (ctx->md_f2 & HTP_F2_FAQKZ) != 0;
    const bool sfm4  = (ctx->md_f2 & HTP_F2_FASFM4) != 0;
    const bool sfx   = (ctx->md_tail2 & HTP_T2_FASFEXACT) != 0;
    // the transposed-tile QK (md-fasf.h mdq_qk) for head_dim 64 GQA-4 groups; q vectors built once per call behind the worker's state (setup sized the area)
    // also head_dim 128 (exact x bodies), groups of 4 / 2 / 1 heads (mdq_qk128_n4 / n2 / n1); qv: (DK / 64) * 16 vectors per head
#if __HVX_ARCH__ >= 69
    const bool qt    = (ctx->md_tail2 & HTP_T2_FAQT) != 0 && ((x64 && qkx4) || (xok && DK == 128 && DV == 128));
#else
    const bool qt    = false;
#endif
    const bool fasf  = (ctx->md_tail2 & HTP_T2_FASF) != 0 && pvx && !factx->has_softcap && DK == DV && (DK == 64 || DK == 128);
    const kvl_fa_qk_fn kq2 = MDSF_SEL(fasf && DK == 128, mdsf_qk128_n2, (kvl_fa_qk_fn) kvl_sel_req(ctx->md_kvl[KVL_FA_QK], 1, !(x64 || DK != 128)));
    const kvl_fa_qk_fn kq4 = MDSF_SEL(fasf && DK == 128, mdsf_qk128_n4, (kvl_fa_qk_fn) kvl_sel_req(ctx->md_kvl[KVL_FA_QK], 2, !(x64 || DK != 128)));
    const kvl_fa_qk_fn kq1 = MDSF_SEL(fasf && DK == 128, mdsf_qk128_n1, (kvl_fa_qk_fn) kvl_sel_req(ctx->md_kvl[KVL_FA_QK], 0, !(x64 || DK != 128)));
    const kvl_fa_pv_fn kp1 = MDSF_SEL(fasf && DK == 128, mdsf_pv128_n1, (kvl_fa_pv_fn) kvl_sel_req(ctx->md_kvl[KVL_FA_PV], 0, !(x64 || DV != 128)));
    const kvl_fa_pv_fn kp2 = MDSF_SEL(fasf && DK == 128, mdsf_pv128_n2, (kvl_fa_pv_fn) kvl_sel_req(ctx->md_kvl[KVL_FA_PV], 1, !(x64 || DV != 128)));
    const kvl_fa_pv_fn kp4 = MDSF_SEL(fasf && DK == 128, mdsf_pv128_n4, (kvl_fa_pv_fn) kvl_sel_req(ctx->md_kvl[KVL_FA_PV], 2, !(x64 || DV != 128)));
    const kvl_fa_qk_fn kq64_1 = MDSF_SEL(fasf && x64, mdsf_qk64_n1, (kvl_fa_qk_fn) kvl_sel_req(ctx->md_kvl[KVL_FA_QK64], 0, x64));
    const kvl_fa_qk_fn kq64_2 = MDSF_SEL(fasf && x64, mdsf_qk64_n2, (kvl_fa_qk_fn) kvl_sel_req(ctx->md_kvl[KVL_FA_QK64], 1, x64));
    const kvl_fa_qk_fn kq64_4 = MDSF_SEL(fasf && x64, mdsf_qk64_n4, (kvl_fa_qk_fn) kvl_sel_req(ctx->md_kvl[KVL_FA_QK64], 2, x64));
    const kvl_fa_pv_fn kp64_1 = MDSF_SEL(fasf && x64, mdsf_pv64_n1, (kvl_fa_pv_fn) kvl_sel_req(ctx->md_kvl[KVL_FA_PV64], 0, x64));
    const kvl_fa_pv_fn kp64_2 = MDSF_SEL(fasf && x64, mdsf_pv64_n2, (kvl_fa_pv_fn) kvl_sel_req(ctx->md_kvl[KVL_FA_PV64], 1, x64));
    const kvl_fa_pv_fn kp64_4 = MDSF_SEL(fasf && x64, mdsf_pv64_n4, (kvl_fa_pv_fn) kvl_sel_req(ctx->md_kvl[KVL_FA_PV64], 2, x64));

    struct htp_thread_trace * tr = &ctx->trace[ith];
    MD_FAPH_DECL(ctx);
    const uint32_t ir0 = factx->qrow_start, n_rows = factx->qrows;   // all heads (<= MD_FABLK_ROWS, checked at setup)
    const size_t sqp = factx->size_q_row_padded;
    const size_t size_vkq_acc_single = hex_round_up(DV * sizeof(float), 128);
    // this worker's VTCM area: Q rows | accumulators | S | M | slopes (one HVX vector per head each)
    uint8_t * area = factx->md_bk_base + factx->md_bk_stride * ith;
    uint8_t * spad_q = area;
    uint8_t * spad_a = spad_q + (size_t) n_rows * sqp;
    HVX_Vector * S_vec = (HVX_Vector *) (spad_a + (size_t) n_rows * size_vkq_acc_single);
    HVX_Vector * M_vec = S_vec + n_rows;
    HVX_Vector * slope_vecs = M_vec + n_rows;
    HVX_Vector * qv_base = slope_vecs + n_rows;   // QV vectors per head (16 per 64 of DK)
    const uint32_t QV = 16 * (DK / 64);
    HVX_Vector sc[4] __attribute__((aligned(128)));
    HVX_Vector sc4[8] __attribute__((aligned(128)));
    HVX_Vector pp[4] __attribute__((aligned(128)));
    HVX_Vector pm[4] __attribute__((aligned(128)));
    struct md_fa_bo_head hd[MD_FABLK_ROWS];
    uint32_t grp_start[MD_FABLK_ROWS], grp_len[MD_FABLK_ROWS], grp_ik2[MD_FABLK_ROWS], grp_iv2[MD_FABLK_ROWS];
    uint32_t n_grp = 0;
    for (uint32_t ir = ir0; ir < ir0 + n_rows; ) {
        const uint32_t ik2 = fastdiv(ir, &factx->broadcast_rk2);
        const uint32_t iv2 = fastdiv(ir, &factx->broadcast_rv2);
        uint32_t G_local = 1;
        while (ir + G_local < ir0 + n_rows && G_local < FA_HVX_G_MAX &&
               fastdiv(ir + G_local, &factx->broadcast_rk2) == ik2 && fastdiv(ir + G_local, &factx->broadcast_rv2) == iv2) {
            G_local++;
        }
        grp_start[n_grp] = ir - ir0; grp_len[n_grp] = G_local; grp_ik2[n_grp] = ik2; grp_iv2[n_grp] = iv2; n_grp++;
        ir += G_local;
    }
    // the Q rows and q vectors are built once (heads split over the workers) in a shared area, then a short spin until every slice is there
    const bool qs = factx->md_qs && qt;
    const uint32_t qs_per = (n_rows + factx->md_bk_nt - 1) / factx->md_bk_nt, qs_a = MIN(ith * qs_per, n_rows), qs_b = MIN(qs_a + qs_per, n_rows);
    if (qs) qv_base = (HVX_Vector *) (factx->md_qs_base + (size_t) n_rows * sqp);
    for (uint32_t s = 0; s < n_rows; s++) {
        const uint32_t r = ir0 + s;
        hd[s].head = r;
        hd[s].q    = qs ? factx->md_qs_base + s * sqp : spad_q + s * sqp;
        hd[s].vkq  = (float *) (spad_a + s * size_vkq_acc_single);
        slope_vecs[s] = hvx_vec_splat_f16(factx->slopes[r]);
        S_vec[s] = hvx_vec_splat_f32(0.0f);
        M_vec[s] = hvx_vec_splat_f32(HTP_FA_M_INITIAL_VAL);
        hvx_splat_f32_a((uint8_t *) hd[s].vkq, 0, DV);
        if (qs && (s < qs_a || s >= qs_b)) continue;   // another worker builds this row
        const dma_addr_t q_row_ptr = q->data + r * q->nb[2];
        if (factx->is_q_fp32) {
            // DMACOH[op-flush]: Q row of the op: produced by the RoPE op (UDMA output) of the same layer; the op prologue htp_tensor_flush_all invalidates it (main.c); under step.l2all the Q DMA is an HVX copy through L2 (dma_queue_push_fresh)
            hvx_copy_f16_f32_au(hd[s].q, (const uint8_t *) (uintptr_t) q_row_ptr, DK);
        } else {
            // DMACOH[op-flush]: Q row of the op: produced by the RoPE op (UDMA output) of the same layer; the op prologue htp_tensor_flush_all invalidates it (main.c); under step.l2all the Q DMA is an HVX copy through L2 (dma_queue_push_fresh)
            memcpy(hd[s].q, (const uint8_t *) (uintptr_t) q_row_ptr, size_q_row);
        }
#if __HVX_ARCH__ >= 69
        if (qt) mdq_prep(hd[s].q, DK, qv_base + (size_t) QV * s);   // the q row this thread just stored (VTCM, same thread)
#endif
    }
    if (qs) {   // every worker's rows and q vectors (HVX stores) complete before the others read them
        hex_ord_rel();
        atomic_fetch_add_explicit(&factx->md_qs_done, 1, memory_order_release);
        uint32_t spins = 0;
        while (atomic_load_explicit(&factx->md_qs_done, memory_order_acquire) < factx->md_bk_nt) {
            asm volatile(" pause(#2)\n");
            if (++spins > (64u << 20)) { md_ss_fail(ctx, 38, 0xe000u | ith, factx->md_bk_nt); break; }
        }
    }

#if __HVX_ARCH__ >= 73
    // this worker's tiles; the block-diagonal Q^T weight tiles are built once per call from its Q rows (setup: one group per KV head, n_rows <= 32)
    const bool hq = factx->md_hq, hq_dbg = hq && (ctx->md_flags2 & HTP_MD2_FADBG) != 0;
    const uint32_t hq_nk = factx->md_hq_nk;
    __fp16 * hq_w = NULL, * hq_a = NULL, * hq_o = NULL; uint8_t * hq_scl = NULL; HVX_Vector * hq_sc = NULL;
    uint32_t hq_seq = 0; bool hq_first = true;
    const bool hq_pv = hq && factx->md_hq_pv;
    const bool hq_sfm = hq_pv && (ctx->md_apoll & HTP_APOLL_FAHQSFM);   // softmax in the transposed layout (md_hq_sfmT)
    HVX_Vector hq_Mh = hvx_vec_splat_f32(HTP_FA_M_INITIAL_VAL), hq_Sh = Q6_V_vzero();
    const bool hq_dg = hq && (ctx->md_apoll & HTP_APOLL_FAHQDG);   // diagnostic: FAPH sub-phases of the HQ path in spare slots
    __fp16 * hq_pt = NULL, * hq_po = NULL; uint32_t hq_hg[MD_FABLK_ROWS];
    if (hq) {
        hq_w = (__fp16 *) (factx->md_hq_base + factx->md_hq_stride * ith);
        hq_a = hq_w + (size_t) hq_nk * MDH_T; hq_o = hq_a + (size_t) 2 * hq_nk * MDH_T;
        hq_scl = (uint8_t *) (hq_o + 2 * MDH_T); hq_sc = (HVX_Vector *) (hq_scl + 2048);
        md_hq_wtiles(hq_w, (HVX_Vector *) hq_a, hd, n_rows, DK, grp_start, grp_len, grp_ik2, n_grp);   // the activation area is free until the first block
        if (hq_pv) {
            hq_pt = (__fp16 *) (hq_sc + 64); hq_po = hq_pt + (size_t) 2 * n_grp * MDH_T;
            for (uint32_t v = 0; v < 2 * n_grp * 16; v++) ((HVX_Vector *) hq_pt)[v] = Q6_V_vzero();
            hmx_init_column_scales(hq_scl + 256, Q6_V_vsplat_R(0x3c00));   // identity (scale 1.0, bias 0)
            for (uint32_t gi = 0; gi < n_grp; gi++) for (uint32_t i = 0; i < grp_len[gi]; i++) hq_hg[grp_start[gi] + i] = grp_ik2[gi];
        }
    }
#else
    const bool hq = false, hq_dbg = false, hq_pv = false, hq_sfm = false;
#endif
#if __HVX_ARCH__ >= 79
    // tile area of this worker: Q tiles (2 per group), K^T 4, V 4, S 2, P 2, O 2, M (one tile: 2 vectors per group, f16 lane-parity layout)
    const bool hx = factx->md_hx == 1, hp2 = factx->md_hx == 2;
    __fp16 * hx_q = NULL, * hx_k = NULL, * hx_v = NULL, * hx_s = NULL, * hx_p = NULL, * hx_o = NULL; HVX_Vector * hx_m = NULL;
    uint32_t hx_seq = 0;
    if (hx) {
        hx_q = (__fp16 *) (factx->md_hx_base + factx->md_hx_stride * ith);
        hx_k = hx_q + (size_t) 2 * n_grp * MDH_T; hx_v = hx_k + 4 * MDH_T; hx_s = hx_v + 4 * MDH_T; hx_p = hx_s + 2 * MDH_T; hx_o = hx_p + 2 * MDH_T;
        hx_m = (HVX_Vector *) (hx_o + 2 * MDH_T);
        for (uint32_t gi = 0; gi < n_grp; gi++) {
            const uint32_t a = grp_start[gi];
            const uint8_t * qs[4] = { hd[a].q, hd[a + 1].q, hd[a + 2].q, hd[a + 3].q };
            md_fah_qtiles(hx_q + (size_t) 2 * gi * MDH_T, qs);
            hx_m[2 * gi] = hx_m[2 * gi + 1] = hvx_vec_splat_f16(HTP_FA_M_INITIAL_VAL);
        }
        for (int v = 0; v < 32; v++) ((HVX_Vector *) hx_p)[v] = Q6_V_vzero();
    }
    __fp16 * hxv[2] = { NULL, NULL }, * hxp[2] = { NULL, NULL }, * hxo[2] = { NULL, NULL };
    uint32_t hx_buf = 0, hx_pseq = 0; bool hx_pend = false;   // the posted, not yet folded PV of the previous group
    float * hx_pacc[4] = { NULL, NULL, NULL, NULL };
    HVX_Vector hx_ppm[4];
    if (hp2) {   // V tiles (4), P tiles (2, zero padded), O tiles (2);: two sets
        for (uint32_t bf = 0; bf < (factx->md_hpipe ? 2u : 1u); bf++) {
            hxv[bf] = (__fp16 *) (factx->md_hx_base + factx->md_hx_stride * ith) + (size_t) bf * 8 * MDH_T;
            hxp[bf] = hxv[bf] + 4 * MDH_T; hxo[bf] = hxp[bf] + 2 * MDH_T;
            for (int v = 0; v < 32; v++) ((HVX_Vector *) hxp[bf])[v] = Q6_V_vzero();
        }
        if (!factx->md_hpipe) { hxv[1] = hxv[0]; hxp[1] = hxp[0]; hxo[1] = hxo[0]; }
        hx_v = hxv[0]; hx_p = hxp[0]; hx_o = hxo[0];
    }
#else
    const bool hx = false, hp2 = false;
#endif
    MD_FAPH(7);
    const uint32_t nt = factx->md_bk_nt;
    // work list of this worker: (block, first group, end group).: whole blocks ib = ith + k nt (rotated by md_bk_off). Tail split (md_ts): the whole
    // blocks below nfull = nb - nb % nt as, then the units (tail block j, group g), u = j n_grp + g, u in [ith U / nt, (ith + 1) U / nt), U = (nb % nt) n_grp.
    const uint32_t ts_r = (factx->md_ts && 2 * (factx->n_blocks % nt) <= nt) ? factx->n_blocks % nt : 0, ts_full = factx->n_blocks - ts_r;   // only for r <= n / 2 tail blocks (host model: each tail piece keeps ~30 % fixed cost; r = 4 of 5 at n_kv 4096 would lose)
    if (factx->md_ts && !(hq && hq_pv && !hq_sfm && !hx && !hp2 && !factx->md_kts && n_grp >= 2)) { md_ss_fail(ctx, 38, 0xc000u | ith, (hq ? 1u : 0u) | (hq_pv ? 2u : 0u) | (hq_sfm ? 4u : 0u) | (hx ? 8u : 0u) | (hp2 ? 16u : 0u) | (factx->md_kts ? 32u : 0u) | (n_grp << 8)); return; }   // tail split only on the + HQ PV path (no silent fall-back)
    uint16_t wl_ib[MD_KVS_MAX_BLOCKS + HTP_MAX_NTHREADS], wl_g0[MD_KVS_MAX_BLOCKS + HTP_MAX_NTHREADS], wl_g1[MD_KVS_MAX_BLOCKS + HTP_MAX_NTHREADS];
    uint32_t wl_n = 0;
    for (uint32_t ib = (ith + nt - factx->md_bk_off % nt) % nt; ib < ts_full && wl_n < MD_KVS_MAX_BLOCKS; ib += nt) { wl_ib[wl_n] = (uint16_t) ib; wl_g0[wl_n] = 0; wl_g1[wl_n] = (uint16_t) n_grp; wl_n++; }
    if (ts_r) {
        const uint32_t U = ts_r * n_grp, u0 = ith * U / nt, u1 = (ith + 1) * U / nt;
        for (uint32_t j = 0; j < ts_r; j++) {
            const uint32_t a = MAX(u0, j * n_grp), b = MIN(u1, (j + 1) * n_grp);
            if (a < b) { wl_ib[wl_n] = (uint16_t) (ts_full + j); wl_g0[wl_n] = (uint16_t) (a - j * n_grp); wl_g1[wl_n] = (uint16_t) (b - j * n_grp); wl_n++; }
        }
    }
    for (uint32_t wi = 0, ib = 0; wi < wl_n && ((ib = wl_ib[wi]), 1); wi++) {   // md_bk_off = 0 and no tail split = the rule (ib = ith, ith + nt,...)
        const uint32_t tg0 = wl_g0[wi], tg1 = wl_g1[wi];
        const bool tsub = tg0 != 0 || tg1 != n_grp;   // tail split: this worker runs groups [tg0, tg1) of the block
        const uint32_t ic_start = ib * FLASH_ATTN_BLOCK_SIZE;
        const uint32_t current_block_size = MIN(FLASH_ATTN_BLOCK_SIZE, nek1 - ic_start);
        const uint8_t * md_kb, * md_vb;
        htp_trace_event_start(tr, HTP_TRACE_EVT_MD_FARW, ib);
        md_fa_blk_wait(factx, ith, ib, &md_kb, &md_vb);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_MD_FARW, ib);
        MD_FAPH(0); MD_FAPH_BLK();
        const __fp16 * m_base = mask ? (const __fp16 *) factx->md_sm + ic_start : NULL;
        const bool xb = xok && current_block_size == FLASH_ATTN_BLOCK_SIZE;
        uint8_t vm_row[128] __attribute__((aligned(128)));
        const bool vmask = xb && m_base && !factx->md_kts && md_fa_vmask_rows(m_base, vm_row);   // KTS / KTSV: V is a tile record (finite rows above cp, no row zeroing)
#if __HVX_ARCH__ >= 73
        if (hq) {   // all heads' scores of the block in one HMX product (full 64-row blocks: checked at setup)
            md_hq_ktiles(hq_a, md_kb + (size_t) tg0 * nbk2, k_rs, nbk2, tg1 - tg0, DK);   // tail split: the K tiles of groups [tg0, tg1) only (one group per KV head on this path)
            __fp16 * hq_wb = hq_w + (size_t) tg0 * (DK / 32) * MDH_T; const uint32_t hq_nkb = tsub ? (tg1 - tg0) * (DK / 32) : hq_nk;   // the block-diagonal Q^T tiles of those groups
            MD_FAPH(hq_dg ? 7 : 1);   // MDFAHQDG: K tiles -> qprep slot
            HVX_Vector mr = Q6_V_vzero();
            if (hq_first || (ctx->md_apoll & HTP_APOLL_FAHQ2P)) {   // the worker's first block (diagnostic MDFAHQ2P: every block): one product without centering for the per-head max
                md_hq_bias(hq_scl, Q6_V_vzero());
                if (!md_fah_call(ctx, ith, &hq_seq, hq_a, hq_wb, hq_o, hq_scl, 2 | (hq_nkb << 8))) break;
                mr = md_hq_rawmax(hq_o);
                hq_first = false;
            } else {
                const float isc = 1.0f / factx->scale;
                HVX_Vector mv = hq_Mh;
                if (!hq_sfm) for (uint32_t s = 0; s < n_rows; s++) mv = Q6_V_vmux_QVV(md_hq_lanes(s, s + 1), M_vec[s], mv);
                const HVX_VectorPred ok = Q6_Q_vcmp_gt_VsfVsf(mv, hvx_vec_splat_f32(-9000.0f));   // HTP_FA_M_INITIAL_VAL = no row of the head seen yet: no centering
                mr = Q6_V_vmux_QVV(ok, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(mv, hvx_vec_splat_f32(isc))), Q6_V_vzero());
            }
            const HVX_Vector nb = md_hq_bias(hq_scl, mr);
            MD_FAPH(1);
            if (!md_fah_call(ctx, ith, &hq_seq, hq_a, hq_wb, hq_o, hq_scl, 2 | (hq_nkb << 8))) break;
            MD_FAPH(hq_dg ? 4 : 1);   // MDFAHQDG: QK product round trip -> rel slot
            if (hq_sfm) { MD_FAPH(1); md_hq_sfmT(hq_o, nb, factx->scale, m_base, vmask, &hq_Mh, &hq_Sh, hq_sc); MD_FAPH(2); }
            else { md_hq_scores(hq_o, nb, factx->scale, n_rows, hq_sc); MD_FAPH(1); }
        }
#endif
#if __HVX_ARCH__ >= 79
        if (hp2 && factx->md_kts) md_kts_block(factx, ith, ib, md_kb, md_vb);   // the V tiles of the record are made current
#endif
#if __HVX_ARCH__ >= 79
        if (hx) {   // full block, 4-head groups (checked at setup)
            const HVX_Vector vinf = Q6_Vh_vsplat_R(0xFC00), vmin = Q6_Vh_vsplat_R(0xFBFF), l2e = hvx_vec_splat_f16(EXP_LOG2E_F);
            HVX_Vector mv = *(const HVX_UVector *) m_base;
            mv = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VhVh(mv, vinf), vmin, mv);
            const HVX_VectorPair mp = Q6_W_vshuff_VVR(mv, mv, -2);   // mask of row n at lanes 2 n, 2 n + 1 (rows 0..31 | 32..63)
            const HVX_Vector mlo = Q6_V_lo_W(mp), mhi = Q6_V_hi_W(mp);
            if (factx->md_kts) md_kts_block(factx, ith, ib, md_kb, md_vb);   // make the record's tiles current
            for (uint32_t gi = 0; gi < n_grp; gi++) {
                const uint32_t s0 = grp_start[gi];
                const uint8_t * k_base = md_kb + (size_t) grp_ik2[gi] * nbk2;
                const uint8_t * v_base = md_vb + (size_t) grp_iv2[gi] * nbv2;
                __fp16 * gk = hx_k, * gv = hx_v;
                if (factx->md_kts) {   // the record already holds this head's tiles (8 KiB per head, K: [row tile][dim tile], V: [dim tile][row tile])
                    gk = (__fp16 *) (uintptr_t) (md_kb + (size_t) grp_ik2[gi] * 8192);
                    gv = (__fp16 *) (uintptr_t) (md_vb + (size_t) grp_iv2[gi] * 8192);
                } else {
                    if (vmask) md_fa_vmask_zero(vm_row, (uint8_t *) (uintptr_t) v_base, v_rs, DV * 2);
                    md_fah_kvtiles(hx_k, hx_v, k_base, v_base, k_rs);
                }
                MD_FAPH(1);
                if (!md_fah_call(ctx, ith, &hx_seq, hx_q + (size_t) 2 * gi * MDH_T, gk, hx_s, factx->md_hx_scqk, 1)) break;
                MD_FAPH(0);
                HVX_Vector msv[4];
                for (uint32_t hp = 0; hp < 2; hp++) {
                    HVX_Vector A0 = hvx_vec_add_f16_f16(((const HVX_Vector *) hx_s)[hp], mlo);
                    HVX_Vector A1 = hvx_vec_add_f16_f16(((const HVX_Vector *) (hx_s + MDH_T))[hp], mhi);
                    const HVX_Vector Mo = hx_m[2 * gi + hp];
                    const HVX_Vector Mn = Q6_Vhf_vmax_VhfVhf(Mo, md_fah_pmax(Q6_Vhf_vmax_VhfVhf(A0, A1)));
                    const HVX_Vector ms = hvx_vec_exp2_f16(hvx_vec_mul_f16_f16(hvx_vec_sub_f16_f16(Mo, Mn), l2e));
                    const HVX_Vector P0 = hvx_vec_exp2_f16(hvx_vec_mul_f16_f16(hvx_vec_sub_f16_f16(A0, Mn), l2e));
                    const HVX_Vector P1 = hvx_vec_exp2_f16(hvx_vec_mul_f16_f16(hvx_vec_sub_f16_f16(A1, Mn), l2e));
                    ((HVX_Vector *) hx_p)[hp] = P0; ((HVX_Vector *) (hx_p + MDH_T))[hp] = P1;
                    const HVX_VectorPair e0 = md_fah_eo(P0), e1 = md_fah_eo(P1), em = md_fah_eo(ms);
                    const HVX_Vector se = hvx_vec_reduce_sum_f32(HVX_OP_ADD_F32(Q6_V_lo_W(e0), Q6_V_lo_W(e1)));
                    const HVX_Vector so = hvx_vec_reduce_sum_f32(HVX_OP_ADD_F32(Q6_V_hi_W(e0), Q6_V_hi_W(e1)));
                    msv[2 * hp] = Q6_V_lo_W(em); msv[2 * hp + 1] = Q6_V_hi_W(em);
                    S_vec[s0 + 2 * hp]     = HVX_OP_ADD_F32(HVX_OP_MUL_F32(S_vec[s0 + 2 * hp], msv[2 * hp]), se);
                    S_vec[s0 + 2 * hp + 1] = HVX_OP_ADD_F32(HVX_OP_MUL_F32(S_vec[s0 + 2 * hp + 1], msv[2 * hp + 1]), so);
                    hx_m[2 * gi + hp] = Mn;
                }
                MD_FAPH(2);
                if (!md_fah_call(ctx, ith, &hx_seq, hx_p, gv, hx_o, factx->md_hx_scid, 1)) break;
                MD_FAPH(0);
                for (uint32_t o = 0; o < 2; o++) {
                    for (uint32_t hp = 0; hp < 2; hp++) {
                        const HVX_VectorPair e = md_fah_eo(((const HVX_Vector *) (hx_o + o * MDH_T))[hp]);
                        for (uint32_t e2 = 0; e2 < 2; e2++) {
                            const uint32_t h = 2 * hp + e2;
                            HVX_Vector * acc = (HVX_Vector *) hd[s0 + h].vkq;
                            acc[o] = HVX_OP_ADD_F32(HVX_OP_MUL_F32(acc[o], msv[h]), e2 ? Q6_V_hi_W(e) : Q6_V_lo_W(e));
                        }
                    }
                }
                MD_FAPH(3);
            }
        } else
#endif
        if (hq_sfm) {   // softmax done for all heads: only the masked V rows of the record are zeroed (the PV tiles below read them)
            if (vmask) for (uint32_t gi = 0; gi < n_grp; gi++) md_fa_vmask_zero(vm_row, (uint8_t *) (uintptr_t) (md_vb + (size_t) grp_iv2[gi] * nbv2), v_rs, DV * 2);
        } else
        for (uint32_t gi = tg0; gi < tg1; gi++) {   // tail split: [tg0, tg1) (whole blocks: all groups)
            const uint32_t s0 = grp_start[gi];
            const uint8_t * k_base = md_kb + (size_t) grp_ik2[gi] * nbk2;
            const uint8_t * v_base = md_vb + (size_t) grp_iv2[gi] * nbv2;
            if (vmask) md_fa_vmask_zero(vm_row, (uint8_t *) (uintptr_t) v_base, v_rs, DV * 2);
            if (!xb) {
                for (uint32_t g = 0; g < grp_len[gi]; g++) {
                    md_fa_bo_single(factx, tr, ir0 + s0 + g, &hd[s0 + g], &S_vec[s0 + g], &M_vec[s0 + g], slope_vecs[s0 + g],
                                    k_base, v_base, m_base, mask != NULL, current_block_size, k_rs, v_rs, DK, DV, qk2);
                }
                continue;
            }
            uint32_t g = 0;
            for (; qkx4 && g + 3 < grp_len[gi]; g += 4) {
                const uint32_t a = s0 + g;
                const uint8_t * qs[4] = { hd[a].q, hd[a + 1].q, hd[a + 2].q, hd[a + 3].q };
                if (hq) {   // the block product's scores (+ MDFADBG: compared with the default x body on the same data)
                    for (uint32_t i = 0; i < 8; i++) sc4[i] = hq_sc[2 * a + i];
                    if (hq_dbg) { HVX_Vector rf[8] __attribute__((aligned(128))); if (x64) md_qkx64_block4(qs, k_base, k_rs, factx->scale, qkz, rf); else md_qkx_block4(qs, k_base, k_rs, factx->scale, rf); md_hq_cmp(sc4, rf, 4, current_block_size, ib); }
                } else
#if __HVX_ARCH__ >= 69
                if (qt) { const HVX_Vector * qvs[4] = { qv_base + QV * a, qv_base + QV * (a + 1), qv_base + QV * (a + 2), qv_base + QV * (a + 3) }; (DK == 64 ? mdq_qk64_n4 : mdq_qk128_n4)(qvs, k_base, k_rs, factx->scale, sc4); }
                else
#endif
                if (x64 && kq64_4) kq64_4(qs, k_base, k_rs, factx->scale, sc4);
                else if (x64) md_qkx64_block4(qs, k_base, k_rs, factx->scale, qkz, sc4);
                else if (kq4) kq4(qs, k_base, k_rs, factx->scale, sc4);
                else if (qkz) md_qkx_block4_z(qs, k_base, k_rs, factx->scale, sc4);
                else          md_qkx_block4(qs, k_base, k_rs, factx->scale, sc4);
                MD_FAPH(1);
                if (pvx && sfm4) {
                    const struct md_fa_bo_head * hh[4] = { &hd[a], &hd[a + 1], &hd[a + 2], &hd[a + 3] };
                    (sfx ? md_fa_bo_sfm4x_ex : md_fa_bo_sfm4x)(hh, &S_vec[a], &M_vec[a], &slope_vecs[a], sc4, v_base, m_base, mask != NULL, current_block_size, pp, pm);
                    MD_FAPH(2);
                    float * const acc[4] = { hd[a].vkq, hd[a + 1].vkq, hd[a + 2].vkq, hd[a + 3].vkq };
                    if (hq_pv) { for (uint32_t i_ = 0; i_ < 4; i_++) { hq_sc[2 * (a + i_)] = pp[i_]; hq_sc[2 * (a + i_) + 1] = pm[i_]; } } else    // PV: P / ms of the group kept (the score slots of these heads are consumed), one HMX PV after the groups
#if __HVX_ARCH__ >= 79
                    if (hp2) {   // O = P V on HMX (P of the four heads as the activation tiles), acc = acc * ms + O on HVX
                        __fp16 * vt_ = hxv[hx_buf];
                        if (factx->md_kts) vt_ = (__fp16 *) (uintptr_t) (md_vb + (size_t) grp_iv2[gi] * 8192);   // the head's V tiles in the record
                        else md_fah_vtiles(vt_, v_base, v_rs);
                        for (uint32_t hq = 0; hq < 2; hq++) {
                            const HVX_VectorPair w = Q6_W_vshuff_VVR(pp[2 * hq + 1], pp[2 * hq], -2);
                            ((HVX_Vector *) hxp[hx_buf])[hq] = Q6_V_lo_W(w); ((HVX_Vector *) (hxp[hx_buf] + MDH_T))[hq] = Q6_V_hi_W(w);
                        }
                        if (factx->md_hpipe) {   // fold the previous group's O (its product ran during this group's QK + softmax), post this one, no wait
                            if (hx_pend && md_fah_wait(ctx, ith, hx_pseq)) md_fah_oupd(hxo[hx_buf ^ 1u], hx_pacc, hx_ppm);
                            md_fah_post(ith, &hx_seq, hxp[hx_buf], vt_, hxo[hx_buf], factx->md_hx_scid);
                            hx_pend = true; hx_pseq = hx_seq;
                            for (uint32_t h = 0; h < 4; h++) { hx_pacc[h] = acc[h]; hx_ppm[h] = pm[h]; }
                            hx_buf ^= 1u;
                        } else if (md_fah_call(ctx, ith, &hx_seq, hxp[0], vt_, hxo[0], factx->md_hx_scid, 1)) {
                            md_fah_oupd(hxo[0], acc, pm);
                        }
                    } else
#endif
                    if (x64) { if (kp64_4) kp64_4(v_base, v_rs, pp, pm, acc); else md_pvx64_4(v_base, v_rs, pp, pm, acc); } else if (kp4) kp4(v_base, v_rs, pp, pm, acc); else md_pvx4(v_base, v_rs, pp, pm, acc);
                    MD_FAPH(3);
                } else if (pvx) {
                    for (uint32_t h = 0; h < 4; h += 2) {
                        (sfx ? md_fa_bo_sfm2x_ex : md_fa_bo_sfm2x)(&hd[a + h], &hd[a + h + 1], &S_vec[a + h], &M_vec[a + h], &S_vec[a + h + 1], &M_vec[a + h + 1],
                                       slope_vecs[a + h], slope_vecs[a + h + 1], &sc4[2 * h], v_base, m_base, mask != NULL, current_block_size,
                                       &pp[h], &pm[h]);
                    }
                    MD_FAPH(2);
                    float * const acc[4] = { hd[a].vkq, hd[a + 1].vkq, hd[a + 2].vkq, hd[a + 3].vkq };
                    if (hq_pv) { for (uint32_t i_ = 0; i_ < 4; i_++) { hq_sc[2 * (a + i_)] = pp[i_]; hq_sc[2 * (a + i_) + 1] = pm[i_]; } } else
                    if (x64) { if (kp64_4) kp64_4(v_base, v_rs, pp, pm, acc); else md_pvx64_4(v_base, v_rs, pp, pm, acc); } else if (kp4) kp4(v_base, v_rs, pp, pm, acc); else md_pvx4(v_base, v_rs, pp, pm, acc);
                    MD_FAPH(3);
                } else for (uint32_t h = 0; h < 4; h += 2) {
                    md_fa_bo_post2(&hd[a + h], &hd[a + h + 1], &S_vec[a + h], &M_vec[a + h], &S_vec[a + h + 1], &M_vec[a + h + 1],
                                   slope_vecs[a + h], slope_vecs[a + h + 1], &sc4[2 * h], v_base, m_base, mask != NULL, current_block_size, v_rs);
                }
            }
            for (; g + 1 < grp_len[gi]; g += 2) {
                const uint32_t a = s0 + g, b = s0 + g + 1;
                if (hq) {
                    for (uint32_t i = 0; i < 2; i++) { sc[i] = hq_sc[2 * a + i]; sc[2 + i] = hq_sc[2 * b + i]; }
                    if (hq_dbg) { HVX_Vector rf[4] __attribute__((aligned(128))); if (x64) md_qkx64_block2(hd[a].q, hd[b].q, k_base, k_rs, factx->scale, qkz, rf); else md_qkx_block2(hd[a].q, hd[b].q, k_base, k_rs, factx->scale, rf); md_hq_cmp(sc, rf, 2, current_block_size, ib); }
                } else
#if __HVX_ARCH__ >= 69
                if (qt) { const HVX_Vector * qvs[2] = { qv_base + QV * a, qv_base + QV * b }; (DK == 64 ? mdq_qk64_n2 : mdq_qk128_n2)(qvs, k_base, k_rs, factx->scale, sc); }
                else
#endif
                if (x64 && kq64_2) { const uint8_t * qs2[2] = { hd[a].q, hd[b].q }; kq64_2(qs2, k_base, k_rs, factx->scale, sc); }
                else if (x64) md_qkx64_block2(hd[a].q, hd[b].q, k_base, k_rs, factx->scale, qkz, sc);
                else if (kq2) { const uint8_t * qs2[2] = { hd[a].q, hd[b].q }; kq2(qs2, k_base, k_rs, factx->scale, sc); }
                else if (qkxu && qkz) md_qkx_block2u_z(hd[a].q, hd[b].q, k_base, k_rs, factx->scale, sc);
                else if (qkxu) md_qkx_block2u(hd[a].q, hd[b].q, k_base, k_rs, factx->scale, sc);
                else      md_qkx_block2(hd[a].q, hd[b].q, k_base, k_rs, factx->scale, sc);
                MD_FAPH(1);
                if (pvx) {
                    (sfx ? md_fa_bo_sfm2x_ex : md_fa_bo_sfm2x)(&hd[a], &hd[b], &S_vec[a], &M_vec[a], &S_vec[b], &M_vec[b], slope_vecs[a], slope_vecs[b], sc,
                                   v_base, m_base, mask != NULL, current_block_size, pp, pm);
                    MD_FAPH(2);
                    float * const acc[2] = { hd[a].vkq, hd[b].vkq };
                    if (hq_pv) { for (uint32_t i_ = 0; i_ < 2; i_++) { hq_sc[2 * (a + i_)] = pp[i_]; hq_sc[2 * (a + i_) + 1] = pm[i_]; } } else
                    if (x64) { if (kp64_2) kp64_2(v_base, v_rs, pp, pm, acc); else md_pvx64_2(v_base, v_rs, pp, pm, acc); } else if (kp2) kp2(v_base, v_rs, pp, pm, acc); else md_pvx2(v_base, v_rs, pp, pm, acc);
                    MD_FAPH(3);
                } else if (post2) {
                    md_fa_bo_post2(&hd[a], &hd[b], &S_vec[a], &M_vec[a], &S_vec[b], &M_vec[b], slope_vecs[a], slope_vecs[b], sc,
                                   v_base, m_base, mask != NULL, current_block_size, v_rs);
                } else {
                    md_fa_bo_post1(&hd[a], &S_vec[a], &M_vec[a], slope_vecs[a], sc[0], sc[1], v_base, m_base, mask != NULL, current_block_size, v_rs);
                    md_fa_bo_post1(&hd[b], &S_vec[b], &M_vec[b], slope_vecs[b], sc[2], sc[3], v_base, m_base, mask != NULL, current_block_size, v_rs);
                }
            }
            if (g < grp_len[gi]) {
                const uint32_t a = s0 + g;
                if (hq) { sc[0] = hq_sc[2 * a]; sc[1] = hq_sc[2 * a + 1]; }
                else
#if __HVX_ARCH__ >= 69
                if (qt) { const HVX_Vector * qvs[1] = { qv_base + QV * a }; (DK == 64 ? mdq_qk64_n1 : mdq_qk128_n1)(qvs, k_base, k_rs, factx->scale, sc); }
                else
#endif
                if (x64 && kq64_1) { const uint8_t * qs1[1] = { hd[a].q }; kq64_1(qs1, k_base, k_rs, factx->scale, sc); }
                else if (x64) md_qkx64_block(hd[a].q, k_base, k_rs, factx->scale, qkz, sc);
                else if (kq1) { const uint8_t * qs1[1] = { hd[a].q }; kq1(qs1, k_base, k_rs, factx->scale, sc); }
                else if (qkz) md_qkx_block_z(hd[a].q, k_base, k_rs, factx->scale, sc);
                else          md_qkx_block(hd[a].q, k_base, k_rs, factx->scale, sc);
                MD_FAPH(1);
                if (pvx) {
                    (sfx ? md_fa_bo_sfm1x_ex : md_fa_bo_sfm1x)(&hd[a], &S_vec[a], &M_vec[a], slope_vecs[a], sc[0], sc[1], v_base, m_base, mask != NULL, current_block_size,
                                   &pp[0], &pm[0]);
                    MD_FAPH(2);
                    float * const acc[1] = { hd[a].vkq };
                    if (hq_pv) { for (uint32_t i_ = 0; i_ < 1; i_++) { hq_sc[2 * (a + i_)] = pp[i_]; hq_sc[2 * (a + i_) + 1] = pm[i_]; } } else
                    if (x64) { if (kp64_1) kp64_1(v_base, v_rs, pp, pm, acc); else md_pvx64_1(v_base, v_rs, pp, pm, acc); } else if (kp1) kp1(v_base, v_rs, pp, pm, acc); else md_pvx1(v_base, v_rs, pp, pm, acc);
                    MD_FAPH(3);
                } else {
                    md_fa_bo_post1(&hd[a], &S_vec[a], &M_vec[a], slope_vecs[a], sc[0], sc[1], v_base, m_base, mask != NULL, current_block_size, v_rs);
                }
            }
        }
#if __HVX_ARCH__ >= 73
        if (hq_pv) {   // PV: O = P V of all heads in one HMX product (V rows of the record as weight tiles in the K activation area), acc = acc * ms + O
            MD_FAPH(3);
            if (tsub) {   // tail split: heads outside [tg0, tg1) keep their accumulator (ms = 1, their P rows are zero in the tiles of these groups: O = 0)
                const uint32_t h0 = grp_start[tg0], h1 = grp_start[tg1 - 1] + grp_len[tg1 - 1];
                for (uint32_t s_ = 0; s_ < n_rows; s_++) if (s_ < h0 || s_ >= h1) hq_sc[2 * s_ + 1] = hvx_vec_splat_f32(1.0f);
            }
            md_hq_vtiles(hq_a, md_vb + (size_t) tg0 * nbv2, v_rs, nbv2, tg1 - tg0, DV);
            MD_FAPH(hq_dg ? 6 : 3);   // MDFAHQDG: V tiles -> merge slot
            if (hq_sfm) md_hq_ptiles(hq_pt, hq_sc, 1, hq_hg, n_rows); else md_hq_ptiles(hq_pt, hq_sc, 2, hq_hg, n_rows);
            MD_FAPH(3);
            if (!md_fah_call(ctx, ith, &hq_seq, hq_pt + (size_t) 2 * tg0 * MDH_T, hq_a, hq_po, hq_scl + 256, 3 | ((2 * (tg1 - tg0)) << 8) | ((DV / 32) << 24))) break;
            MD_FAPH(hq_dg ? 5 : 3);   // MDFAHQDG: PV product round trip -> barrier slot
            if (hq_sfm) md_hq_oupd(hq_po, hd, hq_sc + 32, 1, n_rows, DV); else md_hq_oupd(hq_po, hd, hq_sc + 1, 2, n_rows, DV);
            MD_FAPH(3);
        }
#endif
#if __HVX_ARCH__ >= 79
        if (hx_pend && factx->md_kts) {   // KTSV: the pending product reads this block's V record: fold it before the release
            if (md_fah_wait(ctx, ith, hx_pseq)) md_fah_oupd(hxo[hx_buf ^ 1u], hx_pacc, hx_ppm);
            hx_pend = false;
        }
#endif
        if (ib >= ts_full) {   // tail split: the block has several consumers (workers whose unit range meets it); the last one releases the records
            const uint32_t j = ib - ts_full, U = ts_r * n_grp;
            uint32_t nc = 0;
            for (uint32_t t = 0; t < nt; t++) { const uint32_t a = MAX(t * U / nt, j * n_grp), b = MIN((t + 1) * U / nt, (j + 1) * n_grp); if (a < b) nc++; }
            hex_ord_rel();   // this worker's reads of the records are complete before the count
            if (atomic_fetch_add_explicit(&factx->md_ts_cnt[j], 1, memory_order_acq_rel) + 1 != nc) { MD_FAPH(4); continue; }
        }
        // this worker is the block's only (or last) consumer: its K and V records go back to the agent ring now (md_pf_release_tile: hex_ord_rel before the store)
        md_pf_release_tile(ctx->pf, factx->md_rk0 + 2 * ib);
        md_pf_release_tile(ctx->pf, factx->md_rk0 + 2 * ib + 1);
        atomic_fetch_add_explicit(&factx->md_rp->consumed, 2, memory_order_acq_rel);
        MD_FAPH(4);
    }

#if __HVX_ARCH__ >= 73
    if (hq) md_fah_call(ctx, ith, &hq_seq, NULL, NULL, NULL, NULL, 0);   // done with the HMX thread
    if (hq_sfm) {   // the lane state becomes the per-head splats the merge reads
        for (uint32_t s = 0; s < n_rows; s++) { M_vec[s] = md_hq_lane_splat(hq_Mh, s); S_vec[s] = md_hq_lane_splat(hq_Sh, s); }
    }
#endif
#if __HVX_ARCH__ >= 79
#if __HVX_ARCH__ >= 79
    if (hx_pend) { if (md_fah_wait(ctx, ith, hx_pseq)) md_fah_oupd(hxo[hx_buf ^ 1u], hx_pacc, hx_ppm); hx_pend = false; }   // the last group's O
#endif
    if (hp2) md_fah_call(ctx, ith, &hx_seq, NULL, NULL, NULL, NULL, 0);   // done with the HMX thread
    if (hx) {   // this worker is done with the HMX thread; the f16 lane-parity M state becomes the per-head f32 splats the merge reads
        md_fah_call(ctx, ith, &hx_seq, NULL, NULL, NULL, NULL, 0);
        for (uint32_t gi = 0; gi < n_grp; gi++) for (uint32_t hp = 0; hp < 2; hp++) {
            const HVX_VectorPair e = md_fah_eo(hx_m[2 * gi + hp]);
            M_vec[grp_start[gi] + 2 * hp] = Q6_V_lo_W(e); M_vec[grp_start[gi] + 2 * hp + 1] = Q6_V_hi_W(e);
        }
    }
#endif
    // all partials stored (HVX stores into VTCM) before the count that the merging workers acquire
    hex_ord_rel();
    atomic_fetch_add_explicit(&factx->md_bk_done, 1, memory_order_release);
    {
        uint32_t spins = 0;
        while (atomic_load_explicit(&factx->md_bk_done, memory_order_acquire) < nt) {
            asm volatile(" pause(#4)\n");
            if (++spins > (64u << 20)) { md_ss_fail(ctx, 38, 0xb000u | ith, nt); return; }
        }
    }
    MD_FAPH(5);

    // merge the partials of heads [md_bk_r0[ith], md_bk_r0[ith + 1]) in worker order 0..nt-1 and write the output rows
    const uint32_t nv = DV / 32;   // f32 vectors per accumulator (<= 4: checked at setup)
    const bool msc = (ctx->md_ebv[3] & 0x00002000u) != 0;   // DIAG (GGML_HEXAGON_MDBKMSC): the merge in scalar fp64 with libm exp (isolates the HVX merge arithmetic; not a production path)
    for (uint32_t s = factx->md_bk_r0[ith]; msc && s < factx->md_bk_r0[ith + 1]; s++) {
        double Mx = -3.0e38;
        for (uint32_t t = 0; t < nt; t++) {
            const float * mt = (const float *) ((const HVX_Vector *) (factx->md_bk_base + factx->md_bk_stride * t + (size_t) n_rows * (sqp + size_vkq_acc_single)) + n_rows + s);
            if (mt[0] > Mx) Mx = mt[0];
        }
        double o[128], S = 0.0;
        for (uint32_t d = 0; d < DV; d++) o[d] = 0.0;
        for (uint32_t t = 0; t < nt; t++) {
            uint8_t * at = factx->md_bk_base + factx->md_bk_stride * t;
            const float * st = (const float *) ((const HVX_Vector *) (at + (size_t) n_rows * (sqp + size_vkq_acc_single)) + s);
            const float * mt = (const float *) ((const HVX_Vector *) (at + (size_t) n_rows * (sqp + size_vkq_acc_single)) + n_rows + s);
            const double w = __builtin_exp((double) mt[0] - Mx);
            S += (double) st[0] * w;
            const float * acc = (const float *) (at + (size_t) n_rows * sqp + (size_t) s * size_vkq_acc_single);
            for (uint32_t d = 0; d < DV; d++) o[d] += (double) acc[d] * w;
        }
        float * mine = (float *) (spad_a + (size_t) s * size_vkq_acc_single);
        for (uint32_t d = 0; d < DV; d++) mine[d] = S == 0.0 ? 0.0f : (float) (o[d] / S);
        uint8_t * dst_ptr = (uint8_t *) dst->data + hd[s].head * dst->nb[1];
        if (dst->type == HTP_TYPE_F32) hvx_copy_f32_ua(dst_ptr, (uint8_t *) mine, DV);
        else hvx_copy_f16_f32_ua(dst_ptr, (uint8_t *) mine, DV);
    }
    for (uint32_t s = factx->md_bk_r0[ith]; !msc && s < factx->md_bk_r0[ith + 1]; s++) {
        float Mx = -3.0e38f;
        for (uint32_t t = 0; t < nt; t++) {
            const HVX_Vector * Mt = (const HVX_Vector *) (factx->md_bk_base + factx->md_bk_stride * t + (size_t) n_rows * (sqp + size_vkq_acc_single)) + n_rows + s;
            const float m = hvx_vec_get_f32(*Mt);
            if (m > Mx) Mx = m;
        }
        HVX_Vector o[4];
        for (uint32_t j = 0; j < nv; j++) o[j] = hvx_vec_splat_f32(0.0f);
        float S = 0.0f;
        for (uint32_t t = 0; t < nt; t++) {
            uint8_t * at = factx->md_bk_base + factx->md_bk_stride * t;
            const HVX_Vector * St = (const HVX_Vector *) (at + (size_t) n_rows * (sqp + size_vkq_acc_single)) + s;
            const HVX_Vector * Mt = St + n_rows;
            const float dm = hvx_vec_get_f32(*Mt) - Mx;   // <= 0; a worker whose blocks were all masked keeps M = HTP_FA_M_INITIAL_VAL, S = 0, acc = 0: weight ~0, clamped off the denormal range
            const HVX_Vector wv = hvx_vec_exp_f32(hvx_vec_splat_f32(dm < -80.0f ? -80.0f : dm));
            S += hvx_vec_get_f32(*St) * hvx_vec_get_f32(wv);
            const HVX_Vector * acc = (const HVX_Vector *) (at + (size_t) n_rows * sqp + (size_t) s * size_vkq_acc_single);
            for (uint32_t j = 0; j < nv; j++) o[j] = HVX_OP_ADD_F32(o[j], HVX_OP_MUL_F32(acc[j], wv));
        }
        const HVX_Vector sinv = hvx_vec_splat_f32(S == 0.0f ? 0.0f : 1.0f / S);
        HVX_Vector * mine = (HVX_Vector *) (spad_a + (size_t) s * size_vkq_acc_single);   // this worker's accumulator of head s: read above (worker ith), no other reader
        for (uint32_t j = 0; j < nv; j++) mine[j] = HVX_OP_MUL_F32(o[j], sinv);
        uint8_t * dst_ptr = (uint8_t *) dst->data + hd[s].head * dst->nb[1];
        if (dst->type == HTP_TYPE_F32) {
            hvx_copy_f32_ua(dst_ptr, (uint8_t *) mine, DV);
        } else {
            hvx_copy_f16_f32_ua(dst_ptr, (uint8_t *) mine, DV);
        }
    }
    MD_FAPH(6);
    MD_FAPH_END(ith);
}

// (HTP_APOLL_FABAL, env GGML_HEXAGON_MDFABAL, default off): static balance of the block-split FA. The rule gives worker t the blocks t, t + n,...
// so with nb = q n + r blocks the workers 0..r-1 run q + 1 blocks, and worker 0 also runs the op prologue (FAEARLY: rope k / SET_ROWS K / V, QS rows), while the
// merge heads are split evenly (ceil(H / n): the last worker gets the rest). Measured on Qwen3-4B @1024 (16 blocks, 5 workers, FAPH, as8 S16_faph): worker 0 ends
// ~20 us per layer after the others (barrier wait of workers 1..4). Here: the r extra blocks go to the LAST r workers (owner(ib) = (ib + n - r) % n, each worker's
// blocks stay in ascending order), and the merge heads are water-filled against a cost model in merge-head units (one block of all heads = CB, the prologue of
// worker 0 = CQ, one merged head = 1): CB = 10.2 x (H / 32) x (5 / n), CQ preset (bits 22..23): 0 -> 3.5, 1 -> 0, 2 -> 7, 3 -> 10.5 (calibrated on the FAPH
// numbers above: 12.4 us per block of 32 heads, 1.21 us per merged head with 5 partials, worker 0 prologue +4.2 us). Deterministic (shape only): the merge of
// every head still runs over the workers 0..n-1 in order, so only the summation order of the partials changes with the block owners (exact math, other bits).
static void md_fa_bk_balance(struct htp_fa_context * fx, uint32_t nt, uint32_t H, uint32_t cq_sel) {
    const uint32_t nb = fx->n_blocks, r = nb % nt, q = nb / nt;
    fx->md_bk_off = (nt - r) % nt;
    const float cb = 10.2f * ((float) H / 32.0f) * (5.0f / (float) nt);
    static const float cqs[4] = { 3.5f, 0.0f, 7.0f, 10.5f };
    const float cq = cqs[cq_sel & 3u];
    float base[HTP_MAX_NTHREADS];
    float tot = (float) H;
    for (uint32_t t = 0; t < nt; t++) { base[t] = cb * (float) (q + (t >= nt - r && r ? 1u : 0u)) + (t == 0 ? cq : 0.0f); tot += base[t]; }
    // water level L with sum_t max(0, L - base[t]) = H; then integer heads by largest remainder (ties: lower worker), sum exactly H
    float L = tot / (float) nt;
    for (int it = 0; it < 8; it++) {
        float s = 0.0f; uint32_t na = 0;
        for (uint32_t t = 0; t < nt; t++) if (L > base[t]) { s += L - base[t]; na++; }
        if (!na) break;
        L += ((float) H - s) / (float) na;
    }
    uint32_t h[HTP_MAX_NTHREADS], sum = 0;
    float fr[HTP_MAX_NTHREADS];
    for (uint32_t t = 0; t < nt; t++) { const float w = L > base[t] ? L - base[t] : 0.0f; h[t] = (uint32_t) w; fr[t] = w - (float) h[t]; sum += h[t]; }
    while (sum > H) { uint32_t b = 0; for (uint32_t t = 1; t < nt; t++) if (h[t] > h[b] || (h[t] == h[b] && base[t] > base[b])) b = t; h[b]--; sum--; }
    while (sum < H) { uint32_t b = 0; for (uint32_t t = 1; t < nt; t++) if (fr[t] > fr[b]) b = t; h[b]++; fr[b] = -1.0f; sum++; }
    fx->md_bk_r0[0] = 0;
    for (uint32_t t = 0; t < nt; t++) fx->md_bk_r0[t + 1] = (uint16_t) (fx->md_bk_r0[t] + h[t]);
}

MD_HOTZ
static void md_fa_bo_blk_job(unsigned int nth, unsigned int ith, void * data) {
    struct htp_fa_context * factx = (struct htp_fa_context *) data;
    (void) nth;
    if (ith >= factx->md_bk_nt) return;
    md_fa_sh_prologue(factx, ith);
    md_fa_thread_bo_xb(factx, ith);
}

// ---------------------------------------------------------------------------------------------------------------
// memdec (HTP_MD2_FASK): split-K (flash-decoding) decode FA on the FASH copy. The KV range of every GQA pair is cut
// into segments; (pair, segment) items are taken in segment order from a shared counter (any thread may run any item,
// the item's result does not depend on which), each runs the md_fa_bo_single2 body over its blocks and stores its partial
// softmax state in the item's slot. op_flash_attn_ext reduces the slots in item order afterwards: deterministic, but
// the bits differ from the sequential online softmax of md_fa_thread_bo_s2.
#define MD_FA_SK_STRIDE (32 + 128)  // floats per head partial: M, S, pad to 128 B, acc[DV = 128] (128-aligned)
#define MD_FA_SK_ACC    32
static void md_fa_bo_sk_job(unsigned int nth, unsigned int ith, void * data) {
    struct htp_fa_context * factx = (struct htp_fa_context *) data;
    const struct htp_ops_context * octx = factx->octx;
    const struct htp_tensor * q    = octx->src[0];
    const struct htp_tensor * k    = octx->src[1];
    const struct htp_tensor * v    = octx->src[2];
    const struct htp_tensor * mask = octx->src[3];
    if (factx->md_sk_skip_agent && octx->ctx->pf && ith == octx->ctx->pf->agent_id && ith != 0) {
        return;   // (HTP_MD2_FASKX): the DMA agent keeps streaming weights during the FA
    }
    md_fa_sh_prologue(factx, ith);
    const uint32_t nek1 = k->ne[1], DK = k->ne[0];
    const uint32_t nbk1 = k->nb[1], nbk2 = k->nb[2], nbv1 = v->nb[1], nbv2 = v->nb[2];
    const size_t k_rs = k->nb[1], v_rs = v->nb[1];
    struct htp_thread_trace * tr = &octx->ctx->trace[ith];
    uint8_t * spad_q = factx->spad_q + factx->size_q_block * ith;
    uint8_t * spad_a = factx->spad_a + factx->size_vkq_acc * ith;
    const size_t size_vkq_acc_single = hex_round_up(128 * sizeof(float), 128);
    struct md_fa_bo_head ha, hb;
    ha.q = spad_q; ha.vkq = (float *) spad_a;
    hb.q = spad_q + factx->size_q_row_padded; hb.vkq = (float *) (spad_a + size_vkq_acc_single);
    const uint32_t n_seg = factx->md_sk_n_seg;
    for (;;) {
        const uint32_t it = atomic_fetch_add_explicit(&factx->md_sk_next, 1, memory_order_relaxed);
        if (it >= factx->md_sk_n_items) break;
        const uint32_t seg = it / k->ne[2], g = it % k->ne[2];   // segment-major: early K/V blocks first
        const uint32_t ra = 2 * g, rb = 2 * g + 1;               // the two query heads of KV head g
        ha.head = ra; hb.head = rb;
        // DMACOH[op-flush]: Q row of the op: produced by the RoPE op (UDMA output) of the same layer; the op prologue htp_tensor_flush_all invalidates it (main.c); under step.l2all the Q DMA is an HVX copy through L2 (dma_queue_push_fresh)
        hvx_copy_f16_f32_au(ha.q, (const uint8_t *) (uintptr_t) (q->data + ra * q->nb[2]), DK);
        // DMACOH[op-flush]: Q row of the op: produced by the RoPE op (UDMA output) of the same layer; the op prologue htp_tensor_flush_all invalidates it (main.c); under step.l2all the Q DMA is an HVX copy through L2 (dma_queue_push_fresh)
        hvx_copy_f16_f32_au(hb.q, (const uint8_t *) (uintptr_t) (q->data + rb * q->nb[2]), DK);
        hvx_splat_f32_a((uint8_t *) ha.vkq, 0, 128);
        hvx_splat_f32_a((uint8_t *) hb.vkq, 0, 128);
        HVX_Vector Sa = hvx_vec_splat_f32(0.0f), Sb = Sa;
        HVX_Vector Ma = hvx_vec_splat_f32(HTP_FA_M_INITIAL_VAL), Mb = Ma;
        const HVX_Vector sla = hvx_vec_splat_f16(factx->slopes[ra]), slb = hvx_vec_splat_f16(factx->slopes[rb]);
        const uint32_t ib0 = seg * factx->md_sk_seg_blocks;
        const uint32_t ib1 = MIN(factx->n_blocks, ib0 + factx->md_sk_seg_blocks);
        for (uint32_t ib = ib0; ib < ib1; ib++) {
            const uint32_t ic_start = ib * FLASH_ATTN_BLOCK_SIZE;
            const uint32_t cbs = MIN(FLASH_ATTN_BLOCK_SIZE, nek1 - ic_start);
            if (!factx->md_all) {
                const uint32_t d0 = mask ? 1 : 0;
                MD_KV_TRACE_START(factx, ith, ib);
                MD_FA_YIELD(factx, ith, factx->md_desc[d0 + 2 * ib + 1]);
                if (mask) md_fa_wait(factx->md_desc[0]);
                md_fa_wait(factx->md_desc[d0 + 2 * ib]);
                md_fa_wait(factx->md_desc[d0 + 2 * ib + 1]);
                MD_KV_TRACE_STOP(factx, ith, ib);
            }
            const __fp16 * m_base = mask ? (const __fp16 *) factx->md_sm + ic_start : NULL;
            md_fa_bo_single2(factx, tr, ra, &ha, &hb, &Sa, &Ma, &Sb, &Mb, sla, slb,
                             factx->md_sk + (size_t) ic_start * nbk1 + (size_t) g * nbk2,
                             factx->md_sv + (size_t) ic_start * nbv1 + (size_t) g * nbv2,
                             m_base, mask != NULL, cbs, k_rs, v_rs, DK);
        }
        float * pa = factx->md_sk_part + (size_t) (it * 2 + 0) * MD_FA_SK_STRIDE;
        float * pb = factx->md_sk_part + (size_t) (it * 2 + 1) * MD_FA_SK_STRIDE;
        pa[0] = hvx_vec_get_f32(Ma); pa[1] = hvx_vec_get_f32(Sa);
        pb[0] = hvx_vec_get_f32(Mb); pb[1] = hvx_vec_get_f32(Sb);
        hvx_copy_f32_aa((uint8_t *) (pa + MD_FA_SK_ACC), (const uint8_t *) ha.vkq, 128);
        hvx_copy_f32_aa((uint8_t *) (pb + MD_FA_SK_ACC), (const uint8_t *) hb.vkq, 128);
        (void) n_seg; (void) nth;
    }
}

// combine the partials of every query head in item (segment) order and write the output rows
static void md_fa_sk_reduce(struct htp_fa_context * factx) {
    const struct htp_ops_context * octx = factx->octx;
    const struct htp_tensor * k   = octx->src[1];
    const struct htp_tensor * dst = octx->dst;
    const uint32_t n_kvh = k->ne[2], n_seg = factx->md_sk_n_seg;
    float acc[128] __attribute__((aligned(128)));
    for (uint32_t h = 0; h < 2 * n_kvh; h++) {
        const uint32_t g = h / 2, sl = h % 2;
        float M = -INFINITY;
        for (uint32_t s = 0; s < n_seg; s++) {
            const float * p = factx->md_sk_part + (size_t) ((s * n_kvh + g) * 2 + sl) * MD_FA_SK_STRIDE;
            if (p[0] > M) M = p[0];
        }
        float S = 0.0f;
        hvx_splat_f32_a((uint8_t *) acc, 0, 128);
        for (uint32_t s = 0; s < n_seg; s++) {
            const float * p = factx->md_sk_part + (size_t) ((s * n_kvh + g) * 2 + sl) * MD_FA_SK_STRIDE;
            const float w = expf(p[0] - M);
            S += p[1] * w;
            HVX_Vector vw = hvx_vec_splat_f32(w);
            for (uint32_t i = 0; i < 4; i++) {
                HVX_Vector a = ((const HVX_Vector *) acc)[i];
                HVX_Vector x = ((const HVX_Vector *) (p + MD_FA_SK_ACC))[i];
                ((HVX_Vector *) acc)[i] = HVX_OP_ADD_F32(a, HVX_OP_MUL_F32(x, vw));
            }
        }
        const float S_inv = S == 0.0f ? 0.0f : 1.0f / S;
        hvx_scale_f32_aa((uint8_t *) acc, (const uint8_t *) acc, 128, S_inv);
        uint8_t * dst_ptr = (uint8_t *) dst->data + h * dst->nb[1];
        if (dst->type == HTP_TYPE_F32) {
            hvx_copy_f32_ua(dst_ptr, (uint8_t *) acc, 128);
        } else {
            hvx_copy_f16_f32_ua(dst_ptr, (uint8_t *) acc, 128);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// memdec (HTP_MD2_FAQ8): decode FA on Q8_0 K/V, FASH + FABO structure, single-head body (md_fa_bo_single) unchanged

// one 128-element Q8_0 row (4 x {fp16 d, int8 qs[32]} = 136 B, 2-byte aligned) -> 128 f16 at dst (128-byte aligned).
// int8 -> int16 -> hf is exact; the scale multiply is hf x hf -> qf16 -> hf (same as the HMX Q8_0 weight dequant).
static inline void md_dq8_row128(uint8_t * restrict dst, const uint8_t * restrict src) {
    const HVX_VectorPred q32 = Q6_Q_vsetq_R(32);
    const HVX_VectorPred q64 = Q6_Q_vsetq_R(64);
    const HVX_Vector a = *(const HVX_UVector *) (src + 2);    // qs0 | d1 | qs1 | ...
    const HVX_Vector b = *(const HVX_UVector *) (src + 70);   // qs2 | d3 | qs3 | ...
    const HVX_Vector a2 = Q6_V_vmux_QVV(q32, a, Q6_V_valign_VVR(a, a, 2));
    const HVX_Vector b2 = Q6_V_vmux_QVV(q32, b, Q6_V_valign_VVR(b, b, 2));
    const HVX_Vector s0 = Q6_V_vmux_QVV(q64, Q6_Vh_vsplat_R(*(const uint16_t *) (src + 0)),  Q6_Vh_vsplat_R(*(const uint16_t *) (src + 34)));
    const HVX_Vector s1 = Q6_V_vmux_QVV(q64, Q6_Vh_vsplat_R(*(const uint16_t *) (src + 68)), Q6_Vh_vsplat_R(*(const uint16_t *) (src + 102)));
    const HVX_Vector ha = Q6_Vhf_equals_Vh(Q6_V_lo_W(Q6_Wh_vunpack_Vb(a2)));
    const HVX_Vector hb = Q6_Vhf_equals_Vh(Q6_V_lo_W(Q6_Wh_vunpack_Vb(b2)));
    ((HVX_Vector *) dst)[0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(ha, s0));
    ((HVX_Vector *) dst)[1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(hb, s1));
}

// same with the scale vectors given (s0 = d0 x32 | d1 x32, s1 = d2 x32 | d3 x32)
static inline void md_dq8_row128_s(uint8_t * restrict dst, const uint8_t * restrict src, HVX_Vector s0, HVX_Vector s1) {
    const HVX_VectorPred q32 = Q6_Q_vsetq_R(32);
    const HVX_Vector a = *(const HVX_UVector *) (src + 2);
    const HVX_Vector b = *(const HVX_UVector *) (src + 70);
    const HVX_Vector a2 = Q6_V_vmux_QVV(q32, a, Q6_V_valign_VVR(a, a, 2));
    const HVX_Vector b2 = Q6_V_vmux_QVV(q32, b, Q6_V_valign_VVR(b, b, 2));
    const HVX_Vector ha = Q6_Vhf_equals_Vh(Q6_V_lo_W(Q6_Wh_vunpack_Vb(a2)));
    const HVX_Vector hb = Q6_Vhf_equals_Vh(Q6_V_lo_W(Q6_Wh_vunpack_Vb(b2)));
    ((HVX_Vector *) dst)[0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(ha, s0));
    ((HVX_Vector *) dst)[1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(hb, s1));
}

// 16 rows (row stride nb1) of one head: the 64 scales are gathered from VTCM into one vector (lane 4r + b = d_b of
// row r) and expanded by five vshuff doublings into 32 vectors s[2r] = d0 x32 | d1 x32, s[2r+1] = d2 x32 | d3 x32
static void md_dq8_g_check(const uint8_t * src, size_t nb1, const uint8_t * gs, HVX_Vector sv0, HVX_Vector sv1, uint32_t r) {
    // debug (FADBG): gathered scales vs scalar reads, expanded scale vectors vs the gathered lanes
    HVX_Vector t[2] __attribute__((aligned(128)));
    t[0] = sv0; t[1] = sv1;
    asm volatile("syncht" : : : "memory");
    const uint16_t * g = (const uint16_t *) gs, * a = (const uint16_t *) &t[0], * b = (const uint16_t *) &t[1];
    for (int k = 0; k < 4; k++) if (g[4 * r + k] != *(const uint16_t *) (src + r * nb1 + 34 * k)) atomic_fetch_add(&md_fa_dbg[6], 1);
    for (int l = 0; l < 64; l++) {
        if (a[l] != g[4 * r + (l / 32)])     atomic_fetch_add(&md_fa_dbg[7], 1);
        if (b[l] != g[4 * r + 2 + (l / 32)]) atomic_fetch_add(&md_fa_dbg[7], 1);
    }
}

static inline void md_dq8_rows16_g(uint8_t * restrict dst, size_t rs16, const uint8_t * restrict src, size_t nb1,
                                   HVX_Vector offs, uint8_t * restrict gs, bool dbg) {
    const uint32_t mu = 15 * nb1 + 104;
    Q6_vgather_ARMVh((HVX_Vector *) gs, (size_t) src, mu, offs);
    HVX_Vector S;
    asm volatile("vmem(%1+#0):scatter_release\n%0 = vmem(%1+#0)" : "=v"(S) : "r"(gs) : "memory");   // S = completed gather
    // depth-first doubling (few live registers): level 1 halves = rows 0-7 / 8-15, ..., level 4 = one row (4 scales x16),
    // level 5 = (d0 x32 | d1 x32, d2 x32 | d3 x32)
    const HVX_VectorPair p1 = Q6_W_vshuff_VVR(S, S, -2);
    #pragma unroll
    for (int i1 = 0; i1 < 2; i1++) {
        const HVX_Vector v1 = i1 ? Q6_V_hi_W(p1) : Q6_V_lo_W(p1);
        const HVX_VectorPair p2 = Q6_W_vshuff_VVR(v1, v1, -4);
        #pragma unroll
        for (int i2 = 0; i2 < 2; i2++) {
            const HVX_Vector v2 = i2 ? Q6_V_hi_W(p2) : Q6_V_lo_W(p2);
            const HVX_VectorPair p3 = Q6_W_vshuff_VVR(v2, v2, -8);
            #pragma unroll
            for (int i3 = 0; i3 < 2; i3++) {
                const HVX_Vector v3 = i3 ? Q6_V_hi_W(p3) : Q6_V_lo_W(p3);
                const HVX_VectorPair p4 = Q6_W_vshuff_VVR(v3, v3, -16);
                const HVX_VectorPair pa = Q6_W_vshuff_VVR(Q6_V_lo_W(p4), Q6_V_lo_W(p4), -32);
                const HVX_VectorPair pb = Q6_W_vshuff_VVR(Q6_V_hi_W(p4), Q6_V_hi_W(p4), -32);
                const uint32_t r = i1 * 8 + i2 * 4 + i3 * 2;
                md_dq8_row128_s(dst + r * rs16, src + r * nb1, Q6_V_lo_W(pa), Q6_V_hi_W(pa));
                md_dq8_row128_s(dst + (r + 1) * rs16, src + (r + 1) * nb1, Q6_V_lo_W(pb), Q6_V_hi_W(pb));
                if (dbg) {
                    md_dq8_g_check(src, nb1, gs, Q6_V_lo_W(pa), Q6_V_hi_W(pa), r);
                    md_dq8_g_check(src, nb1, gs, Q6_V_lo_W(pb), Q6_V_hi_W(pb), r + 1);
                }
            }
        }
    }
}

// dequantize KV head h of block ib (K and V rows) into ring slot ib % R
static __attribute__((noinline)) void md_fa_q8_task(struct htp_fa_context * fx, uint32_t ib, uint32_t h, bool dbg, unsigned int ith) {
    const struct htp_tensor * k = fx->octx->src[1];
    const struct htp_tensor * v = fx->octx->src[2];
    const uint32_t ic = ib * FLASH_ATTN_BLOCK_SIZE;
    const uint32_t rows = MIN(FLASH_ATTN_BLOCK_SIZE, k->ne[1] - ic);
    const size_t rs16 = (size_t) k->ne[2] * k->ne[0] * 2;          // f16 position stride (all heads)
    const size_t slot = (size_t) (ib % fx->md_q8_R) * FLASH_ATTN_BLOCK_SIZE * rs16;
    if (ib >= fx->md_q8_R) {   // the slot still holds block ib - R until every thread is done with it
        const uint32_t prev = ib - fx->md_q8_R;
        uint32_t spins = 0;
        uint64_t md_wd_2950 = 0;
        while (atomic_load_explicit(&fx->md_q8_done[prev], memory_order_acquire) < fx->md_q8_npart) { MD_WD(md_wd_2950, 102950, 0);
            if (++spins > (64u << 20)) break;
        }
    }
    const uint8_t * ks = fx->md_sk + (size_t) ic * k->nb[1] + (size_t) h * k->nb[2];
    const uint8_t * vs = fx->md_sv + (size_t) ic * v->nb[1] + (size_t) h * v->nb[2];
    uint8_t * kd = fx->md_q8_k16 + slot + (size_t) h * k->ne[0] * 2;
    uint8_t * vd = fx->md_q8_v16 + slot + (size_t) h * v->ne[0] * 2;
    const uint32_t mf2 = fx->octx->ctx->md_flags2;
    if (mf2 & HTP_MD2_FAQ8N) {
        // timing experiment: no dequant
    } else if (mf2 & HTP_MD2_FAQ8C) {
        const HVX_Vector one = Q6_Vh_vsplat_R(0x3c00);
        for (uint32_t r = 0; r < rows; r++) {
            md_dq8_row128_s(kd + r * rs16, ks + (size_t) r * k->nb[1], one, one);
            md_dq8_row128_s(vd + r * rs16, vs + (size_t) r * v->nb[1], one, one);
        }
    } else if ((mf2 & HTP_MD2_FAQ8G) && rows % 16 == 0) {
        uint8_t * gs = fx->md_q8_gs + ith * 256;   // K and V use separate gather targets
        const HVX_Vector goff = *(const HVX_UVector *) fx->md_q8_goff;
        for (uint32_t r = 0; r < rows; r += 16) {
            md_dq8_rows16_g(kd + r * rs16, rs16, ks + (size_t) r * k->nb[1], k->nb[1], goff, gs, dbg);
            md_dq8_rows16_g(vd + r * rs16, rs16, vs + (size_t) r * v->nb[1], v->nb[1], goff, gs + 128, dbg);
        }
    } else {
        for (uint32_t r = 0; r < rows; r++) {
            md_dq8_row128(kd + r * rs16, ks + (size_t) r * k->nb[1]);
            md_dq8_row128(vd + r * rs16, vs + (size_t) r * v->nb[1]);
        }
    }
    // HVX stores are decoupled from the scalar pipe: drain them before the scalar compare / the ready flag that
    // releases the rows to the other threads
    asm volatile("syncht" : : : "memory");
    if (dbg) {   // HTP_MD2_FADBG: compare with the reference row dequant (hvx_dequantize_row_q8_0_f16)
        __fp16 ref[128] __attribute__((aligned(128)));
        for (uint32_t r = 0; r < rows; r++) {
            for (int kv = 0; kv < 2; kv++) {
                const uint8_t * src = kv ? vs + (size_t) r * v->nb[1] : ks + (size_t) r * k->nb[1];
                const uint8_t * got = kv ? vd + r * rs16 : kd + r * rs16;
                hvx_dequantize_row_q8_0_f16(ref, src, 128);
                asm volatile("syncht" : : : "memory");
                if (memcmp(ref, got, 256)) {
                    if (atomic_fetch_add(&md_fa_dbg[0], 1) == 0) {
                        uint32_t e = 0;
                        while (e < 128 && ((const uint16_t *) ref)[e] == ((const uint16_t *) got)[e]) e++;
                        atomic_store(&md_fa_dbg[1], (r % 16) | (kv << 8) | (e << 16));
                        atomic_store(&md_fa_dbg[2], ((const uint16_t *) got)[e & 127] | ((uint32_t) ((const uint16_t *) ref)[e & 127] << 16));
                        atomic_store(&md_fa_dbg[3], *(const uint16_t *) src | ((uint32_t) src[2 + (e & 127) + 2 * ((e & 127) / 32)] << 16));
                    }
                    atomic_fetch_add(&md_fa_dbg[5], 1u << (4 * (r % 8)));
                }
                atomic_fetch_add(&md_fa_dbg[4], 1);
            }
        }
    }
    atomic_fetch_or_explicit(&fx->md_q8_ready[ib], 1u << h, memory_order_release);
}

// run dequant tasks of block ib until KV head `need` is ready (need = ~0u: take at most one task)
static inline void md_fa_q8_help(struct htp_fa_context * fx, uint32_t ib, uint32_t need, uint32_t n_kvh, bool dbg, unsigned int ith) {
    for (;;) {
        if (need != ~0u && (atomic_load_explicit(&fx->md_q8_ready[ib], memory_order_acquire) & (1u << need))) return;
        const uint32_t t = atomic_fetch_add_explicit(&fx->md_q8_task[ib], 1, memory_order_acq_rel);
        if (t < n_kvh) {
            md_fa_q8_task(fx, ib, t, dbg, ith);
            if (need == ~0u) return;
        } else {
            if (need == ~0u) return;
            uint32_t spins = 0;
            while (!(atomic_load_explicit(&fx->md_q8_ready[ib], memory_order_acquire) & (1u << need))) {
                if (++spins > (64u << 20)) return;
            }
            return;
        }
    }
}

static __attribute__((noinline)) void md_fa_thread_bo_q8(struct htp_fa_context * factx, unsigned int ith, uint32_t ir0, uint32_t ir1) {
    const struct htp_ops_context * octx = factx->octx;
    const struct htp_tensor * q     = octx->src[0];
    const struct htp_tensor * k     = octx->src[1];
    const struct htp_tensor * v     = octx->src[2];
    const struct htp_tensor * mask  = octx->src[3];
    const struct htp_tensor * sinks = octx->src[4];
    const struct htp_tensor * dst   = octx->dst;

    const uint32_t nek1 = k->ne[1];
    const uint32_t DK = k->ne[0], DV = v->ne[0];
    const uint32_t n_kvh = k->ne[2];
    const size_t size_q_row = DK * ((q->type == HTP_TYPE_F32) ? 4 : 2);
    const size_t rs16 = (size_t) n_kvh * DK * 2;      // f16 ring: position stride (k_rs = v_rs of the F16 FASH copy)
    const bool qk2 = (octx->ctx->md_flags2 & HTP_MD2_FAQK2) != 0;
    const bool dbg = (octx->ctx->md_flags2 & HTP_MD2_FADBG) != 0;
    const bool s2  = (octx->ctx->md_flags2 & HTP_MD2_FABOS2) && qk2 && DK == 128 && DV == 128 && !factx->has_softcap;

    struct htp_thread_trace * tr = &octx->ctx->trace[ith];
    uint8_t * spad_q = factx->spad_q + factx->size_q_block * ith;
    uint8_t * spad_a = factx->spad_a + factx->size_vkq_acc * ith;
    const size_t size_vkq_acc_single = hex_round_up(DV * sizeof(float), 128);

    const uint32_t n_rows = ir1 - ir0;
    struct md_fa_bo_head hd[FA_HVX_G_MAX];
    HVX_Vector S_vec[FA_HVX_G_MAX] __attribute__((aligned(128)));
    HVX_Vector M_vec[FA_HVX_G_MAX] __attribute__((aligned(128)));
    HVX_Vector slope_vecs[FA_HVX_G_MAX] __attribute__((aligned(128)));
    uint32_t grp_start[FA_HVX_G_MAX], grp_len[FA_HVX_G_MAX], grp_ik2[FA_HVX_G_MAX];
    uint32_t n_grp = 0;
    for (uint32_t ir = ir0; ir < ir1; ) {
        const uint32_t ik2 = fastdiv(ir, &factx->broadcast_rk2);
        uint32_t G_local = 1;
        while (ir + G_local < ir1 && G_local < FA_HVX_G_MAX && fastdiv(ir + G_local, &factx->broadcast_rk2) == ik2) G_local++;
        grp_start[n_grp] = ir - ir0; grp_len[n_grp] = G_local; grp_ik2[n_grp] = ik2; n_grp++;
        ir += G_local;
    }
    for (uint32_t s = 0; s < n_rows; s++) {
        const uint32_t r = ir0 + s;
        hd[s].head = r;
        hd[s].q    = spad_q + s * factx->size_q_row_padded;
        hd[s].vkq  = (float *) (spad_a + s * size_vkq_acc_single);
        slope_vecs[s] = hvx_vec_splat_f16(factx->slopes[r]);
        S_vec[s] = hvx_vec_splat_f32(0.0f);
        M_vec[s] = hvx_vec_splat_f32(HTP_FA_M_INITIAL_VAL);
        hvx_splat_f32_a((uint8_t *) hd[s].vkq, 0, DV);
        const dma_addr_t q_row_ptr = q->data + r * q->nb[2];
        if (factx->is_q_fp32) {
            // DMACOH[op-flush]: Q row of the op: produced by the RoPE op (UDMA output) of the same layer; the op prologue htp_tensor_flush_all invalidates it (main.c); under step.l2all the Q DMA is an HVX copy through L2 (dma_queue_push_fresh)
            hvx_copy_f16_f32_au(hd[s].q, (const uint8_t *) (uintptr_t) q_row_ptr, DK);
        } else {
            // DMACOH[op-flush]: Q row of the op: produced by the RoPE op (UDMA output) of the same layer; the op prologue htp_tensor_flush_all invalidates it (main.c); under step.l2all the Q DMA is an HVX copy through L2 (dma_queue_push_fresh)
            memcpy(hd[s].q, (const uint8_t *) (uintptr_t) q_row_ptr, size_q_row);
        }
    }

    for (uint32_t ib = 0; ib < factx->n_blocks; ++ib) {
        const uint32_t ic_start = ib * FLASH_ATTN_BLOCK_SIZE;
        const uint32_t current_block_size = MIN(FLASH_ATTN_BLOCK_SIZE, nek1 - ic_start);
        if (!factx->md_all) {
            const uint32_t d0 = mask ? 1 : 0;
            MD_KV_TRACE_START(factx, ith, ib);
            MD_FA_YIELD(factx, ith, factx->md_desc[d0 + 2 * ib + 1]);
            if (mask) md_fa_wait(factx->md_desc[0]);
            md_fa_wait(factx->md_desc[d0 + 2 * ib]);
            md_fa_wait(factx->md_desc[d0 + 2 * ib + 1]);
            MD_KV_TRACE_STOP(factx, ith, ib);
        }
        md_fa_q8_help(factx, ib, ~0u, n_kvh, dbg, ith);    // every thread contributes one task as soon as the block is here
        const __fp16 * m_base = mask ? (const __fp16 *) factx->md_sm + ic_start : NULL;
        const size_t slot = (size_t) (ib % factx->md_q8_R) * FLASH_ATTN_BLOCK_SIZE * rs16;
        for (uint32_t gi = 0; gi < n_grp; gi++) {
            md_fa_q8_help(factx, ib, grp_ik2[gi], n_kvh, dbg, ith);
            const uint32_t s0 = grp_start[gi];
            const uint8_t * k_base = factx->md_q8_k16 + slot + (size_t) grp_ik2[gi] * DK * 2;
            const uint8_t * v_base = factx->md_q8_v16 + slot + (size_t) grp_ik2[gi] * DV * 2;
            if (s2 && grp_len[gi] == 2) {
                md_fa_bo_single2(factx, tr, ir0 + s0, &hd[s0], &hd[s0 + 1], &S_vec[s0], &M_vec[s0], &S_vec[s0 + 1], &M_vec[s0 + 1],
                                 slope_vecs[s0], slope_vecs[s0 + 1], k_base, v_base, m_base, mask != NULL, current_block_size, rs16, rs16, DK);
            } else for (uint32_t g = 0; g < grp_len[gi]; g++) {
                md_fa_bo_single(factx, tr, ir0 + s0 + g, &hd[s0 + g], &S_vec[s0 + g], &M_vec[s0 + g], slope_vecs[s0 + g],
                                k_base, v_base, m_base, mask != NULL, current_block_size, rs16, rs16, DK, DV, qk2);
            }
        }
        hex_ord_rel();   // plan step.release_fence / step.ord: reads of the dequantized slot complete before it may be refilled
        atomic_fetch_add_explicit(&factx->md_q8_done[ib], 1, memory_order_acq_rel);
        // lighter threads keep dequantizing (their next blocks' tasks are taken first by whoever arrives first)
    }

    for (uint32_t s = 0; s < n_rows; s++) {
        const uint32_t head_ir = ir0 + s;
        const uint32_t h = hd[s].head;
        float * VKQ32 = hd[s].vkq;
        float M = hvx_vec_get_f32(M_vec[s]);
        float S = hvx_vec_get_f32(S_vec[s]);
        if (sinks) {
            const float sk = factx->spad_sinks[h];
            float vs = 1.0f;
            if (sk > M) {
                HVX_Vector diff_vec = hvx_vec_splat_f32(M - sk);
                HVX_Vector ms_vec   = hvx_vec_exp_f32(diff_vec);
                hvx_scale_vec_f32_aa((uint8_t *) VKQ32, (const uint8_t *) VKQ32, DV, ms_vec);
                float ms = hvx_vec_get_f32(ms_vec);
                S = S * ms + vs;
            } else {
                HVX_Vector diff_vec = hvx_vec_splat_f32(sk - M);
                vs = hvx_vec_get_f32(hvx_vec_exp_f32(diff_vec));
                S += vs;
            }
        }
        const float S_inv = S == 0.0f ? 0.0f : 1.0f/S;
        hvx_scale_f32_aa((uint8_t *) VKQ32, (const uint8_t *) VKQ32, DV, S_inv);
        uint8_t * dst_ptr = (uint8_t *) dst->data + h * dst->nb[1];
        if (dst->type == HTP_TYPE_F32) {
            hvx_copy_f32_ua(dst_ptr, (uint8_t *) VKQ32, DV);
        } else if (dst->type == HTP_TYPE_F16) {
            hvx_copy_f16_f32_ua(dst_ptr, (uint8_t *) VKQ32, DV);
        }
    }
}

static void md_fa_bo_q8_job(unsigned int nth, unsigned int ith, void * data) {
    struct htp_fa_context * factx = (struct htp_fa_context *) data;
    const uint32_t dr  = factx->qrows_per_thread;
    uint32_t ir0 = factx->qrow_start + dr * ith;
    uint32_t ir1 = MIN(ir0 + dr, factx->qrow_start + factx->qrows);
    if (ir0 >= ir1) return;
    md_fa_sh_prologue(factx, ith);
    md_fa_thread_bo_q8(factx, ith, ir0, ir1);
}

#if __HVX_ARCH__ >= 79   // uses IEEE sf HVX ops (v79+); older targets keep FAQ8
// memdec (HTP_MD_FAQ8I): decode FA on Q8_0 K/V without the F16 dequant pass.
// Prep (once per block and KV head, shared by the threads like the FAQ8 dequant tasks): every 136-byte Q8_0 head row
// (4 x {fp16 d, int8 qs[32]}) is compacted to its 128 int8 values with two aligned loads, two vrdelta (butterfly
// controls per row alignment, built once by mdi_tab_init) and one vmux. K rows are stored as is; V rows are interleaved
// 4 positions per word (two vshuff levels) and offset by +128 (unsigned). The K scales go to f32 vectors lane 4r+b
// (row r, 32-block b), the V scales to f32 vectors per 32-block b (lane = position), normalized by their max.
// QK: q is quantized once per head to int8 per 32-block (as the CPU q8_0 vec_dot); one vrmpy(Vb,Vb) per row and head,
// a vdeal/add tree reduces 8 rows to lane 4r+b, the int32 block sums are scaled by d_k(r,b) * d_q(b) * scale * log2(e)
// in f32 and a float deal/add tree gives the 32-row score vectors (base-2 logits).
// Softmax in f32 with the block-local max: P_loc = 2^(s - m_blk) <= 1; alpha = 2^(M - M_new) rescales the state,
// beta = 2^(m_blk - M_new) this block (one of them is 1). PV: P'(p,b) = P_loc(p) * d_v(p,b) / max d_v as a 14-bit
// integer (two 7-bit digits), each digit applied as a scalar word with vrmpy(Vub, Rb) to the interleaved V; the +128
// offset is removed with 128 * sum_p P'(p,b). int32 accumulation per 32-dim block, one f32 rescale per block.
// NOT bit-identical to the F16 path (int8 q, 14-bit P', f32 exp2 polynomial).
#define MDI_NB      64
#define MDI_SLOT_K  0
#define MDI_SLOT_V  8192
#define MDI_SLOT_DK 16384
#define MDI_SLOT_DV 17408
#define MDI_SLOT_SC 18432
#define MDI_SLOT    18560    // bytes per (block, KV head)
#define MDI_PMAX    16383.0f

struct mdi_head {
    HVX_Vector q8;        // int8 q, 128 dims
    HVX_Vector dq4;       // f32, lane 4r+b = d_q(b) * softmax scale * log2(e)
    HVX_Vector M, S;      // f32 running max (base 2) / sum (all lanes equal)
    HVX_Vector acc[4];    // f32 output accumulator, vector b = dims 32b .. 32b+31
};

// [16 row alignments o = 8 i][A control, B control, A byte mask] + 4 broadcast controls (lane 8b -> all lanes)
static uint8_t mdi_tab[16][3][128] __attribute__((aligned(128)));
static uint8_t mdi_bc[4][128] __attribute__((aligned(128)));
static volatile int mdi_tab_ok = 0;

// controls of the ascending-offset pull butterfly (vrdelta: for off = 1, 2, .., 64: y[k] = c[k] & off ? x[k ^ off] : x[k])
// realizing out[k] = in[src[k]] for the k with src[k] >= 0 (conflict-free for these monotone / broadcast patterns)
static int mdi_route(uint8_t * ctrl, const int16_t * src) {
    int16_t occ[128];
    memset(ctrl, 0, 128);
    for (int bit = 0; bit < 7; bit++) {
        const int mask = (2 << bit) - 1, pm = mask >> 1;
        for (int i = 0; i < 128; i++) occ[i] = -1;
        for (int k = 0; k < 128; k++) {
            const int s = src[k];
            if (s < 0) continue;
            const int pos = (k & mask) | (s & ~mask & 127), prev = (k & pm) | (s & ~pm & 127);
            if (occ[pos] >= 0 && occ[pos] != s) return -1;
            occ[pos] = (int16_t) s;
            if (prev != pos) ctrl[pos] |= (uint8_t) (1 << bit);
        }
    }
    return 0;
}
static int mdi_tab_init(void) {
    if (mdi_tab_ok) return mdi_tab_ok;
    int16_t sa[128], sb[128];
    int ok = 1;
    for (int i = 0; i < 16; i++) {
        for (int k = 0; k < 128; k++) {
            const int a = 8 * i + 2 + k + 2 * (k / 32);
            sa[k] = (int16_t) (a < 128 ? a : -1);
            sb[k] = (int16_t) (a < 128 ? -1 : a - 128);
            mdi_tab[i][2][k] = a < 128 ? 0xff : 0;
        }
        if (mdi_route(mdi_tab[i][0], sa) || mdi_route(mdi_tab[i][1], sb)) ok = -1;
    }
    for (int b = 0; b < 4; b++) {
        for (int k = 0; k < 128; k++) sa[k] = (int16_t) (32 * b + (k & 3));
        if (mdi_route(mdi_bc[b], sa)) ok = -1;
    }
    mdi_tab_ok = ok;
    return ok;
}

static inline HVX_Vector mdi_t1w(HVX_Vector x, HVX_Vector y) {   // lane i < 16 = x[2i] + x[2i+1], lane 16+i = y[2i] + y[2i+1]
    const HVX_VectorPair d = Q6_W_vdeal_VVR(y, x, -4);
    return Q6_Vw_vadd_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));
}
static inline HVX_Vector mdi_t1f(HVX_Vector x, HVX_Vector y) {
    const HVX_VectorPair d = Q6_W_vdeal_VVR(y, x, -4);
    return Q6_Vsf_vadd_VsfVsf(Q6_V_lo_W(d), Q6_V_hi_W(d));
}
static inline HVX_Vector mdi_gread(uint8_t * gs) {
    HVX_Vector s;
    asm volatile("vmem(%1+#0):scatter_release\n%0 = vmem(%1+#0)" : "=v"(s) : "r"(gs) : "memory");
    return s;
}
static inline HVX_Vector mdi_rmax_f32(HVX_Vector v) {
    for (int w = 4; w < 128; w <<= 1) v = Q6_Vsf_vmax_VsfVsf(v, Q6_V_vror_VR(v, w));
    return v;
}
// 2^x (f32, x >= -125 after clamping): x = n + f, n = round(x), f in [-0.5, 0.5], degree-5 Taylor of 2^f (rel. err < 3e-6)
static inline HVX_Vector mdi_exp2_f32(HVX_Vector x) {
    const HVX_Vector magic = Q6_V_vsplat_R(0x4B400000);   // 1.5 * 2^23
    x = Q6_Vsf_vmax_VsfVsf(x, Q6_V_vsplat_R(0xC2FA0000)); // -125
    const HVX_Vector t = HVX_OP_ADD_F32(x, magic);
    const HVX_Vector n = Q6_Vw_vsub_VwVw(t, magic);       // round(x) as int
    const HVX_Vector f = HVX_OP_SUB_F32(x, HVX_OP_SUB_F32(t, magic));
    HVX_Vector p = HVX_OP_ADD_F32(HVX_OP_MUL_F32(f, hvx_vec_splat_f32(0.0013333558f)), hvx_vec_splat_f32(0.0096181291f));
    p = HVX_OP_ADD_F32(HVX_OP_MUL_F32(p, f), hvx_vec_splat_f32(0.0555041087f));
    p = HVX_OP_ADD_F32(HVX_OP_MUL_F32(p, f), hvx_vec_splat_f32(0.2402265070f));
    p = HVX_OP_ADD_F32(HVX_OP_MUL_F32(p, f), hvx_vec_splat_f32(0.6931471806f));
    p = HVX_OP_ADD_F32(HVX_OP_MUL_F32(p, f), hvx_vec_splat_f32(1.0f));
    return Q6_Vw_vadd_VwVw(p, Q6_Vw_vasl_VwR(n, 23));
}
// gather offsets: K lane 4r+b = r * nb1 + 34 b (16 rows), V lane 16b + r
static inline void mdi_goffs(int16_t * ok, int16_t * ov, size_t nb1) {
    for (int l = 0; l < 64; l++) {
        ok[l] = (int16_t) ((l / 4) * nb1 + (l % 4) * 34);
        ov[l] = (int16_t) ((l % 16) * nb1 + (l / 16) * 34);
    }
}

// q (128 f32, any alignment) -> int8 per 32-block + lane 4r+b scale vector (times scale * log2(e))
static void mdi_quant_q(struct mdi_head * h, const float * q, float scale) {
    HVX_Vector w[4];
    float dq[4];
    const HVX_Vector magic = hvx_vec_splat_f32(12582912.0f);   // 1.5 * 2^23: x + magic has round(x) in the low mantissa bits
    for (int b = 0; b < 4; b++) {
        const HVX_Vector v = *(const HVX_UVector *) (q + 32 * b);
        const HVX_Vector am = mdi_rmax_f32(hvx_vec_abs_f32(v));
        const float amax = hvx_vec_get_f32(am);
        dq[b] = amax * (1.0f / 127.0f);
        const HVX_Vector id = amax > 0.0f ? HVX_OP_MUL_F32(hvx_vec_inverse_f32(am), hvx_vec_splat_f32(127.0f)) : Q6_V_vzero();
        w[b] = Q6_Vw_vsub_VwVw(HVX_OP_ADD_F32(HVX_OP_MUL_F32(v, id), magic), magic);
    }
    h->q8 = Q6_Vb_vpacke_VhVh(Q6_Vh_vpacke_VwVw(w[3], w[2]), Q6_Vh_vpacke_VwVw(w[1], w[0]));
    float t[32] __attribute__((aligned(128)));
    for (int l = 0; l < 32; l++) t[l] = dq[l & 3] * scale * 1.44269504f;
    h->dq4 = *(const HVX_Vector *) t;
    h->M = hvx_vec_splat_f32(-10000.0f);
    h->S = Q6_V_vzero();
    for (int b = 0; b < 4; b++) h->acc[b] = Q6_V_vzero();
}

static inline HVX_Vector mdi_row(const uint8_t * row, HVX_Vector ca, HVX_Vector cb, HVX_VectorPred qa) {
    const HVX_Vector * a = (const HVX_Vector *) ((uintptr_t) row & ~(uintptr_t) 127);
    return Q6_V_vmux_QVV(qa, Q6_V_vrdelta_VV(a[0], ca), Q6_V_vrdelta_VV(a[1], cb));
}

// prep of one KV head of one 64-position block: raw rows kb / vb (row stride nb1, nb1 % 128 == 64, all rows at offsets
// that are multiples of 8) -> slot (MDI_SLOT bytes, 128-aligned); gs: 1 KiB VTCM gather area of the calling thread
static __attribute__((noinline)) void mdi_prep(uint8_t * restrict slot, const uint8_t * kb, const uint8_t * vb, size_t nb1,
                                               uint8_t * gs, HVX_Vector goffk, HVX_Vector goffv) {
    const uint32_t mu = 15 * nb1 + 104;
    for (int k = 0; k < 4; k++) Q6_vgather_ARMVh((HVX_Vector *) (gs + 128 * k), (size_t) (kb + 16 * k * nb1), mu, goffk);
    for (int k = 0; k < 4; k++) Q6_vgather_ARMVh((HVX_Vector *) (gs + 512 + 128 * k), (size_t) (vb + 16 * k * nb1), mu, goffv);
    // even / odd rows have the two alignments o0, o1 (K and V views have the same row offsets mod 128)
    const uint32_t i0 = ((uint32_t) (uintptr_t) kb & 127) >> 3, i1 = ((uint32_t) (uintptr_t) (kb + nb1) & 127) >> 3;
    const uint32_t j0 = ((uint32_t) (uintptr_t) vb & 127) >> 3, j1 = ((uint32_t) (uintptr_t) (vb + nb1) & 127) >> 3;
    {
        const HVX_Vector ca0 = *(const HVX_Vector *) mdi_tab[i0][0], cb0 = *(const HVX_Vector *) mdi_tab[i0][1];
        const HVX_Vector ca1 = *(const HVX_Vector *) mdi_tab[i1][0], cb1 = *(const HVX_Vector *) mdi_tab[i1][1];
        const HVX_VectorPred qa0 = Q6_Q_vand_VR(*(const HVX_Vector *) mdi_tab[i0][2], 0x01010101);
        const HVX_VectorPred qa1 = Q6_Q_vand_VR(*(const HVX_Vector *) mdi_tab[i1][2], 0x01010101);
        HVX_Vector * kd = (HVX_Vector *) (slot + MDI_SLOT_K);
        for (int r = 0; r < MDI_NB; r += 2) {
            kd[r]     = mdi_row(kb + r * nb1, ca0, cb0, qa0);
            kd[r + 1] = mdi_row(kb + (r + 1) * nb1, ca1, cb1, qa1);
        }
    }
    {
        const HVX_Vector ca0 = *(const HVX_Vector *) mdi_tab[j0][0], cb0 = *(const HVX_Vector *) mdi_tab[j0][1];
        const HVX_Vector ca1 = *(const HVX_Vector *) mdi_tab[j1][0], cb1 = *(const HVX_Vector *) mdi_tab[j1][1];
        const HVX_VectorPred qa0 = Q6_Q_vand_VR(*(const HVX_Vector *) mdi_tab[j0][2], 0x01010101);
        const HVX_VectorPred qa1 = Q6_Q_vand_VR(*(const HVX_Vector *) mdi_tab[j1][2], 0x01010101);
        const HVX_Vector x80 = Q6_Vb_vsplat_R(0x80);
        HVX_Vector * vd = (HVX_Vector *) (slot + MDI_SLOT_V);
        for (int g = 0; g < 16; g++) {
            const uint8_t * r0 = vb + (size_t) (4 * g) * nb1;
            const HVX_Vector c0 = mdi_row(r0, ca0, cb0, qa0), c1 = mdi_row(r0 + nb1, ca1, cb1, qa1);
            const HVX_Vector c2 = mdi_row(r0 + 2 * nb1, ca0, cb0, qa0), c3 = mdi_row(r0 + 3 * nb1, ca1, cb1, qa1);
            const HVX_VectorPair w01 = Q6_W_vshuff_VVR(c1, c0, -1), w23 = Q6_W_vshuff_VVR(c3, c2, -1);
            const HVX_VectorPair xa = Q6_W_vshuff_VVR(Q6_V_lo_W(w23), Q6_V_lo_W(w01), -2);
            const HVX_VectorPair xb = Q6_W_vshuff_VVR(Q6_V_hi_W(w23), Q6_V_hi_W(w01), -2);
            vd[4 * g + 0] = Q6_V_vxor_VV(Q6_V_lo_W(xa), x80);
            vd[4 * g + 1] = Q6_V_vxor_VV(Q6_V_hi_W(xa), x80);
            vd[4 * g + 2] = Q6_V_vxor_VV(Q6_V_lo_W(xb), x80);
            vd[4 * g + 3] = Q6_V_vxor_VV(Q6_V_hi_W(xb), x80);
        }
    }
    HVX_Vector * dk = (HVX_Vector *) (slot + MDI_SLOT_DK);
    for (int k = 0; k < 4; k++) {
        const HVX_VectorPair p = hvx_vec_f16_to_f32(mdi_gread(gs + 128 * k));
        dk[2 * k] = Q6_V_lo_W(p);
        dk[2 * k + 1] = Q6_V_hi_W(p);
    }
    const HVX_Vector g0 = mdi_gread(gs + 512), g1 = mdi_gread(gs + 640), g2 = mdi_gread(gs + 768), g3 = mdi_gread(gs + 896);
    const HVX_VectorPair l01 = Q6_W_vshuff_VVR(g1, g0, -32), l23 = Q6_W_vshuff_VVR(g3, g2, -32);
    const HVX_VectorPair x = Q6_W_vshuff_VVR(Q6_V_lo_W(l23), Q6_V_lo_W(l01), -64);
    const HVX_VectorPair y = Q6_W_vshuff_VVR(Q6_V_hi_W(l23), Q6_V_hi_W(l01), -64);
    const HVX_Vector n[4] = { Q6_V_lo_W(x), Q6_V_hi_W(x), Q6_V_lo_W(y), Q6_V_hi_W(y) };
    const HVX_Vector mx  = hvx_vec_reduce_max_f16(Q6_Vhf_vmax_VhfVhf(Q6_Vhf_vmax_VhfVhf(n[0], n[1]), Q6_Vhf_vmax_VhfVhf(n[2], n[3])));
    const HVX_Vector dmv = Q6_V_lo_W(hvx_vec_f16_to_f32(mx));
    const float dm = hvx_vec_get_f32(dmv);
    const HVX_Vector inv = dm > 0.0f ? HVX_OP_MUL_F32(hvx_vec_inverse_f32(dmv), hvx_vec_splat_f32(MDI_PMAX)) : Q6_V_vzero();
    HVX_Vector * dv = (HVX_Vector *) (slot + MDI_SLOT_DV);
    for (int b = 0; b < 4; b++) {
        const HVX_VectorPair p = hvx_vec_f16_to_f32(n[b]);
        dv[2 * b]     = HVX_OP_MUL_F32(Q6_V_lo_W(p), inv);
        dv[2 * b + 1] = HVX_OP_MUL_F32(Q6_V_hi_W(p), inv);
    }
    *(HVX_Vector *) (slot + MDI_SLOT_SC) = HVX_OP_MUL_F32(dmv, hvx_vec_splat_f32(1.0f / MDI_PMAX));
}

// mask of one block (64 hf at m) -> f32 (times slope * log2(e)) for positions 0..31 / 32..63 (masked: large negative)
static inline void mdi_mask(HVX_Vector * m2, const __fp16 * m_base, HVX_Vector slope_l2e) {
    if (!m_base) { m2[0] = m2[1] = Q6_V_vzero(); return; }
    HVX_Vector m = *(const HVX_UVector *) m_base;
    const HVX_VectorPred is_inf = Q6_Q_vcmp_eq_VhVh(m, Q6_Vh_vsplat_R(0xFC00));
    m = Q6_V_vmux_QVV(is_inf, Q6_Vh_vsplat_R(0xFBFF), m);
    const HVX_VectorPair mp = hvx_vec_f16_to_f32(m);
    m2[0] = HVX_OP_MUL_F32(Q6_V_lo_W(mp), slope_l2e);
    m2[1] = HVX_OP_MUL_F32(Q6_V_hi_W(mp), slope_l2e);
}

// per-block state passed between the phases of one block (G heads)
struct mdi_blk {
    HVX_Vector sc[2][2];      // scores (base 2), positions 0..31 / 32..63
    HVX_Vector alpha[2], bsc[2];
    HVX_Vector corr[2][4];    // 128 * sum_p P'(p,b), all lanes
};

static inline __attribute__((always_inline)) void mdi_qk(const uint32_t G, const struct mdi_head * h, const uint8_t * restrict slot,
                                                         struct mdi_blk * bk) {
    const HVX_Vector * kd = (const HVX_Vector *) (slot + MDI_SLOT_K);
    const HVX_Vector * dk = (const HVX_Vector *) (slot + MDI_SLOT_DK);
    #pragma unroll
    for (int half = 0; half < 2; half++) {
        HVX_Vector T[2][4];
        #pragma unroll
        for (int jj = 0; jj < 4; jj++) {
            const int j = 4 * half + jj;
            const HVX_Vector * k = kd + 8 * j;
            #pragma unroll
            for (uint32_t g = 0; g < G; g++) {
                const HVX_Vector q = h[g].q8;
                const HVX_Vector z0 = mdi_t1w(Q6_Vw_vrmpy_VbVb(k[0], q), Q6_Vw_vrmpy_VbVb(k[1], q));
                const HVX_Vector z1 = mdi_t1w(Q6_Vw_vrmpy_VbVb(k[2], q), Q6_Vw_vrmpy_VbVb(k[3], q));
                const HVX_Vector z2 = mdi_t1w(Q6_Vw_vrmpy_VbVb(k[4], q), Q6_Vw_vrmpy_VbVb(k[5], q));
                const HVX_Vector z3 = mdi_t1w(Q6_Vw_vrmpy_VbVb(k[6], q), Q6_Vw_vrmpy_VbVb(k[7], q));
                const HVX_Vector w  = mdi_t1w(mdi_t1w(z0, z1), mdi_t1w(z2, z3));
                T[g][jj] = HVX_OP_MUL_F32(Q6_Vsf_equals_Vw(w), HVX_OP_MUL_F32(dk[j], h[g].dq4));
            }
        }
        #pragma unroll
        for (uint32_t g = 0; g < G; g++) bk->sc[g][half] = mdi_t1f(mdi_t1f(T[g][0], T[g][1]), mdi_t1f(T[g][2], T[g][3]));
    }
}

// softmax (base 2, block-local max) of one head and its P' digits: pb = 64-bit (lo, hi) digit words, b0 g0..15, b1, b2, b3
static inline __attribute__((always_inline)) void mdi_smx(struct mdi_head * h, const uint8_t * restrict slot, const HVX_Vector * m2,
                                                          const HVX_Vector * sc, HVX_Vector * alpha, HVX_Vector * bsc,
                                                          HVX_Vector * corr, uint8_t * pb) {
    const HVX_Vector * dv = (const HVX_Vector *) (slot + MDI_SLOT_DV);
    const HVX_Vector scv = *(const HVX_Vector *) (slot + MDI_SLOT_SC);
    const HVX_Vector s0 = HVX_OP_ADD_F32(sc[0], m2[0]), s1 = HVX_OP_ADD_F32(sc[1], m2[1]);
    const HVX_Vector mblk = mdi_rmax_f32(Q6_Vsf_vmax_VsfVsf(s0, s1));
    const HVX_Vector d    = HVX_OP_SUB_F32(mblk, h->M);
    const HVX_VectorPred up = Q6_Q_vcmp_gt_VsfVsf(d, Q6_V_vzero());
    const HVX_Vector e    = mdi_exp2_f32(Q6_V_vmux_QVV(up, HVX_OP_SUB_F32(Q6_V_vzero(), d), d));   // 2^-|d|
    const HVX_Vector one  = hvx_vec_splat_f32(1.0f);
    *alpha = Q6_V_vmux_QVV(up, e, one);
    const HVX_Vector beta = Q6_V_vmux_QVV(up, one, e);
    h->M = Q6_Vsf_vmax_VsfVsf(h->M, mblk);
    const HVX_Vector p0 = mdi_exp2_f32(HVX_OP_SUB_F32(s0, mblk));
    const HVX_Vector p1 = mdi_exp2_f32(HVX_OP_SUB_F32(s1, mblk));
    const HVX_Vector rs = hvx_vec_reduce_sum_f32(HVX_OP_ADD_F32(p0, p1));
    h->S = HVX_OP_ADD_F32(HVX_OP_MUL_F32(h->S, *alpha), HVX_OP_MUL_F32(beta, rs));
    *bsc = HVX_OP_MUL_F32(beta, scv);
    const HVX_Vector magic = hvx_vec_splat_f32(8388608.0f);   // 2^23 (values in [0, 16383])
    const HVX_Vector m7 = Q6_Vh_vsplat_R(0x7f);
    HVX_Vector lo[4], hi[4], cs[4];
    #pragma unroll
    for (int b = 0; b < 4; b++) {
        const HVX_Vector w0 = Q6_Vw_vsub_VwVw(HVX_OP_ADD_F32(HVX_OP_MUL_F32(p0, dv[2 * b]), magic), magic);
        const HVX_Vector w1 = Q6_Vw_vsub_VwVw(HVX_OP_ADD_F32(HVX_OP_MUL_F32(p1, dv[2 * b + 1]), magic), magic);
        cs[b] = Q6_Vw_vadd_VwVw(w0, w1);
        const HVX_Vector u = Q6_Vh_vpacke_VwVw(w1, w0);    // positions 0..63
        lo[b] = Q6_V_vand_VV(u, m7);
        hi[b] = Q6_Vuh_vlsr_VuhR(u, 7);
    }
    // 128 * sum_p P'(p,b): deal/add tree -> lanes 8b..8b+7, three rotations, broadcast lane 8b
    HVX_Vector t = mdi_t1w(mdi_t1w(cs[0], cs[1]), mdi_t1w(cs[2], cs[3]));
    t = Q6_Vw_vadd_VwVw(t, Q6_V_vror_VR(t, 16));
    t = Q6_Vw_vadd_VwVw(t, Q6_V_vror_VR(t, 8));
    t = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(t, Q6_V_vror_VR(t, 4)), 7);
    #pragma unroll
    for (int b = 0; b < 4; b++) corr[b] = Q6_V_vrdelta_VV(t, *(const HVX_Vector *) mdi_bc[b]);
    const HVX_Vector L01 = Q6_Vb_vpacke_VhVh(lo[1], lo[0]), L23 = Q6_Vb_vpacke_VhVh(lo[3], lo[2]);   // [b0 positions | b1]
    const HVX_Vector H01 = Q6_Vb_vpacke_VhVh(hi[1], hi[0]), H23 = Q6_Vb_vpacke_VhVh(hi[3], hi[2]);
    HVX_VectorPair * o = (HVX_VectorPair *) pb;
    o[0] = Q6_W_vshuff_VVR(H01, L01, -4);
    o[1] = Q6_W_vshuff_VVR(H23, L23, -4);
}

static inline __attribute__((always_inline)) void mdi_pv(const uint32_t G, struct mdi_head * h, const uint8_t * restrict slot,
                                                         const struct mdi_blk * bk, const uint8_t * pb) {
    const HVX_Vector * vd = (const HVX_Vector *) (slot + MDI_SLOT_V);
    HVX_Vector al[2][4], ah[2][4];
    #pragma unroll
    for (uint32_t g = 0; g < G; g++) {
        #pragma unroll
        for (int b = 0; b < 4; b++) { al[g][b] = Q6_V_vzero(); ah[g][b] = Q6_V_vzero(); }
    }
    const uint64_t * pw = (const uint64_t *) pb;
    for (int grp = 0; grp < 16; grp++) {
        const HVX_Vector * X = vd + 4 * grp;
        #pragma unroll
        for (uint32_t g = 0; g < G; g++) {
            const uint64_t * w = pw + 64 * g + grp;
            #pragma unroll
            for (int b = 0; b < 4; b++) {
                const uint64_t d = w[16 * b];
                al[g][b] = Q6_Vw_vrmpyacc_VwVubRb(al[g][b], X[b], (uint32_t) d);
                ah[g][b] = Q6_Vw_vrmpyacc_VwVubRb(ah[g][b], X[b], (uint32_t) (d >> 32));
            }
        }
    }
    #pragma unroll
    for (uint32_t g = 0; g < G; g++) {
        #pragma unroll
        for (int b = 0; b < 4; b++) {
            const HVX_Vector t = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwR(ah[g][b], 7), al[g][b]), bk->corr[g][b]));
            h[g].acc[b] = HVX_OP_ADD_F32(HVX_OP_MUL_F32(h[g].acc[b], bk->alpha[g]), HVX_OP_MUL_F32(t, bk->bsc[g]));
        }
    }
}

static __attribute__((noinline)) void mdi_qk2(const struct mdi_head * h, const uint8_t * slot, struct mdi_blk * bk) { mdi_qk(2, h, slot, bk); }
static __attribute__((noinline)) void mdi_qk1(const struct mdi_head * h, const uint8_t * slot, struct mdi_blk * bk) { mdi_qk(1, h, slot, bk); }
static __attribute__((noinline)) void mdi_smx1(struct mdi_head * h, const uint8_t * slot, const HVX_Vector * m2, struct mdi_blk * bk,
                                               uint32_t g, uint8_t * pb) {
    mdi_smx(h, slot, m2, bk->sc[g], &bk->alpha[g], &bk->bsc[g], bk->corr[g], pb);
}
static __attribute__((noinline)) void mdi_pv2(struct mdi_head * h, const uint8_t * slot, const struct mdi_blk * bk, const uint8_t * pb) { mdi_pv(2, h, slot, bk, pb); }
static __attribute__((noinline)) void mdi_pv1(struct mdi_head * h, const uint8_t * slot, const struct mdi_blk * bk, const uint8_t * pb) { mdi_pv(1, h, slot, bk, pb); }

// one block for G (1 or 2) heads of one KV head from its prepared slot; m2: f32 mask (mdi_mask); pb: 512 B per head
static inline void mdi_compute(const uint32_t G, struct mdi_head * h, const uint8_t * slot, const HVX_Vector * m2, uint8_t * pb) {
    struct mdi_blk bk;
    if (G == 2) mdi_qk2(h, slot, &bk); else mdi_qk1(h, slot, &bk);
    for (uint32_t g = 0; g < G; g++) mdi_smx1(&h[g], slot, m2, &bk, g, pb + 512 * g);
    if (G == 2) mdi_pv2(h, slot, &bk, pb); else mdi_pv1(h, slot, &bk, pb);
}
static __attribute__((noinline)) void mdi_compute2(struct mdi_head * h, const uint8_t * slot, const HVX_Vector * m2, uint8_t * pb) {
    mdi_compute(2, h, slot, m2, pb);
}
static __attribute__((noinline)) void mdi_compute1(struct mdi_head * h, const uint8_t * slot, const HVX_Vector * m2, uint8_t * pb) {
    mdi_compute(1, h, slot, m2, pb);
}

// (HTP_MD_FAQ8I) threads: same block / task / ring structure as FAQ8, prep instead of the F16 dequant
static __attribute__((noinline)) void md_fa_q8i_task(struct htp_fa_context * fx, uint32_t ib, uint32_t h, unsigned int ith) {
    const struct htp_tensor * k = fx->octx->src[1];
    const struct htp_tensor * v = fx->octx->src[2];
    const uint32_t ic = ib * FLASH_ATTN_BLOCK_SIZE;
    if (ib >= fx->md_q8_R) {   // the slot still holds block ib - R until every thread is done with it
        const uint32_t prev = ib - fx->md_q8_R;
        uint32_t spins = 0;
        while (atomic_load_explicit(&fx->md_q8_done[prev], memory_order_acquire) < fx->md_q8_npart) {
            if (++spins > (64u << 20)) break;
        }
    }
    uint8_t * slot = fx->md_q8_k16 + ((size_t) (ib % fx->md_q8_R) * k->ne[2] + h) * MDI_SLOT;
    mdi_prep(slot, fx->md_sk + (size_t) ic * k->nb[1] + (size_t) h * k->nb[2], fx->md_sv + (size_t) ic * v->nb[1] + (size_t) h * v->nb[2],
             k->nb[1], fx->md_q8_gs + ith * 1024, *(const HVX_UVector *) fx->md_q8_goff, *(const HVX_UVector *) fx->md_q8i_goffv);
    asm volatile("syncht" : : : "memory");   // the slot is complete before the ready bit
    atomic_fetch_or_explicit(&fx->md_q8_ready[ib], 1u << h, memory_order_release);
}

static inline void md_fa_q8i_help(struct htp_fa_context * fx, uint32_t ib, uint32_t need, uint32_t n_kvh, unsigned int ith) {
    for (;;) {
        if (need != ~0u && (atomic_load_explicit(&fx->md_q8_ready[ib], memory_order_acquire) & (1u << need))) return;
        const uint32_t t = atomic_fetch_add_explicit(&fx->md_q8_task[ib], 1, memory_order_acq_rel);
        if (t < n_kvh) {
            md_fa_q8i_task(fx, ib, t, ith);
            if (need == ~0u) return;
        } else {
            if (need == ~0u) return;
            uint32_t spins = 0;
            while (!(atomic_load_explicit(&fx->md_q8_ready[ib], memory_order_acquire) & (1u << need))) {
                if (++spins > (64u << 20)) return;
            }
            return;
        }
    }
}

#define MDI_MAX_ROWS 4
static __attribute__((noinline)) void md_fa_thread_bo_q8i(struct htp_fa_context * factx, unsigned int ith, uint32_t ir0, uint32_t ir1) {
    const struct htp_ops_context * octx = factx->octx;
    const struct htp_tensor * q     = octx->src[0];
    const struct htp_tensor * k     = octx->src[1];
    const struct htp_tensor * mask  = octx->src[3];
    const struct htp_tensor * dst   = octx->dst;
    const uint32_t nek1 = k->ne[1];
    const uint32_t n_kvh = k->ne[2];
    const uint32_t n_rows = ir1 - ir0;

    struct mdi_head hd[MDI_MAX_ROWS] __attribute__((aligned(128)));
    uint8_t pb[2 * 512] __attribute__((aligned(128)));
    HVX_Vector m2[2] __attribute__((aligned(128)));
    uint32_t grp_start[MDI_MAX_ROWS], grp_len[MDI_MAX_ROWS], grp_ik2[MDI_MAX_ROWS];
    uint32_t n_grp = 0;
    for (uint32_t ir = ir0; ir < ir1; ) {
        const uint32_t ik2 = fastdiv(ir, &factx->broadcast_rk2);
        uint32_t G_local = 1;
        while (ir + G_local < ir1 && G_local < 2 && fastdiv(ir + G_local, &factx->broadcast_rk2) == ik2) G_local++;
        grp_start[n_grp] = ir - ir0; grp_len[n_grp] = G_local; grp_ik2[n_grp] = ik2; n_grp++;
        ir += G_local;
    }
    for (uint32_t s = 0; s < n_rows; s++) {
        // DMACOH[op-flush]: Q row of the op: produced by the RoPE op (UDMA output) of the same layer; the op prologue htp_tensor_flush_all invalidates it (main.c); under step.l2all the Q DMA is an HVX copy through L2 (dma_queue_push_fresh)
        mdi_quant_q(&hd[s], (const float *) (uintptr_t) (q->data + (ir0 + s) * q->nb[2]), factx->scale);
    }
    const HVX_Vector l2e = hvx_vec_splat_f32(1.44269504f);
    for (uint32_t ib = 0; ib < factx->n_blocks; ++ib) {
        const uint32_t ic_start = ib * FLASH_ATTN_BLOCK_SIZE;
        if (!factx->md_all) {
            const uint32_t d0 = mask ? 1 : 0;
            MD_KV_TRACE_START(factx, ith, ib);
            MD_FA_YIELD(factx, ith, factx->md_desc[d0 + 2 * ib + 1]);
            if (mask) md_fa_wait(factx->md_desc[0]);
            md_fa_wait(factx->md_desc[d0 + 2 * ib]);
            md_fa_wait(factx->md_desc[d0 + 2 * ib + 1]);
            MD_KV_TRACE_STOP(factx, ith, ib);
        }
        md_fa_q8i_help(factx, ib, ~0u, n_kvh, ith);    // every thread contributes one task as soon as the block is here
        mdi_mask(m2, mask ? (const __fp16 *) factx->md_sm + ic_start : NULL, l2e);
        for (uint32_t gi = 0; gi < n_grp; gi++) {
            md_fa_q8i_help(factx, ib, grp_ik2[gi], n_kvh, ith);
            const uint8_t * slot = factx->md_q8_k16 + ((size_t) (ib % factx->md_q8_R) * n_kvh + grp_ik2[gi]) * MDI_SLOT;
            if (grp_len[gi] == 2) mdi_compute2(&hd[grp_start[gi]], slot, m2, pb);
            else                  mdi_compute1(&hd[grp_start[gi]], slot, m2, pb);
        }
        hex_ord_rel();   // plan step.release_fence / step.ord: reads of the dequantized slot complete before it may be refilled
        atomic_fetch_add_explicit(&factx->md_q8_done[ib], 1, memory_order_acq_rel);
    }
    for (uint32_t s = 0; s < n_rows; s++) {
        const float S = hvx_vec_get_f32(hd[s].S);
        const HVX_Vector inv = hvx_vec_splat_f32(S == 0.0f ? 0.0f : 1.0f / S);
        uint8_t * dst_ptr = (uint8_t *) dst->data + (ir0 + s) * dst->nb[1];
        HVX_Vector o[4];
        for (int b = 0; b < 4; b++) o[b] = HVX_OP_MUL_F32(hd[s].acc[b], inv);
        if (dst->type == HTP_TYPE_F32) {
            for (int b = 0; b < 4; b++) ((HVX_UVector *) dst_ptr)[b] = o[b];
        } else {
            ((HVX_UVector *) dst_ptr)[0] = hvx_vec_f32_to_f16(o[0], o[1]);
            ((HVX_UVector *) dst_ptr)[1] = hvx_vec_f32_to_f16(o[2], o[3]);
        }
    }
    (void) nek1;
}

static void md_fa_bo_q8i_job(unsigned int nth, unsigned int ith, void * data) {
    struct htp_fa_context * factx = (struct htp_fa_context *) data;
    const uint32_t dr  = factx->qrows_per_thread;
    uint32_t ir0 = factx->qrow_start + dr * ith;
    uint32_t ir1 = MIN(ir0 + dr, factx->qrow_start + factx->qrows);
    if (ith == 0 && (factx->octx->ctx->md_flags2 & HTP_MD2_FADBG)) {
        // probe (FADBG): hf -> h conversion of -4.75 / -4.25, and hvx_vec_exp2_f16(x) * 2^16 for x = -4.25, -4.45
        // -1.45, -0.45, -0.3, -2.75 (exact: 3444, 2998, 23988, 47975, 53232, 9742) in res words 79 / 77 / 78
        const int16_t c0 = (int16_t) Q6_R_vextract_VR(Q6_Vh_equals_Vhf(hvx_vec_splat_f16(-4.75f)), 0);
        const int16_t c1 = (int16_t) Q6_R_vextract_VR(Q6_Vh_equals_Vhf(hvx_vec_splat_f16(-4.25f)), 0);
        const float xs[6] = { -4.25f, -4.45f, -1.45f, -0.45f, -0.3f, -2.75f };
        uint32_t ev[6];
        for (int i = 0; i < 6; i++) {
            const HVX_VectorPair e = hvx_vec_f16_to_f32(hvx_vec_exp2_f16(hvx_vec_splat_f16(xs[i])));
            ev[i] = (uint32_t) (hvx_vec_get_f32(Q6_V_lo_W(e)) * 65536.0f);
        }
        atomic_store(&md_fa_dbg[6], ((uint32_t) (uint16_t) c0) | ((uint32_t) (uint16_t) c1 << 16));
        atomic_store(&md_fa_dbg[7], ev[0]);
        atomic_store(&md_fa_dbg[0], ev[1]); atomic_store(&md_fa_dbg[1], ev[2]); atomic_store(&md_fa_dbg[4], ev[3]);
        atomic_store(&md_fa_dbg[2], ev[4]); atomic_store(&md_fa_dbg[3], ev[5]);
    }
    if (ir0 >= ir1) return;
    md_fa_sh_prologue(factx, ith);
    md_fa_thread_bo_q8i(factx, ith, ir0, ir1);
}
#endif   // __HVX_ARCH__ >= 79
#ifndef MDI_SLOT
#define MDI_SLOT 18560   // prep slot bytes (also used by the VTCM sizing on older targets, where is off)
#endif

static void flash_attn_ext_f16_thread(unsigned int nth, unsigned int ith, void * data) {
    struct htp_fa_context * factx = (struct htp_fa_context *) data;
    const struct htp_ops_context * octx = factx->octx;
    const struct htp_tensor * q     = octx->src[0];
    const struct htp_tensor * k     = octx->src[1];
    const struct htp_tensor * v     = octx->src[2];
    const struct htp_tensor * mask  = octx->src[3];
    const struct htp_tensor * sinks = octx->src[4];
    const struct htp_tensor * dst   = octx->dst;

    const uint32_t neq0 = q->ne[0];
    const uint32_t neq1 = q->ne[1];
    const uint32_t neq2 = q->ne[2];
    const uint32_t neq3 = q->ne[3];

    const uint32_t nek0 = k->ne[0];
    const uint32_t nek1 = k->ne[1];
    const uint32_t nek2 = k->ne[2];
    const uint32_t nek3 = k->ne[3];

    const uint32_t nev0 = v->ne[0];
    const uint32_t nev1 = v->ne[1];
    const uint32_t nev2 = v->ne[2];
    const uint32_t nev3 = v->ne[3];

    const uint32_t nbq1 = q->nb[1];
    const uint32_t nbq2 = q->nb[2];
    const uint32_t nbq3 = q->nb[3];

    const uint32_t nbk1 = k->nb[1];
    const uint32_t nbk2 = k->nb[2];
    const uint32_t nbk3 = k->nb[3];

    const uint32_t nbv1 = v->nb[1];
    const uint32_t nbv2 = v->nb[2];
    const uint32_t nbv3 = v->nb[3];

    const uint32_t ne1 = dst->ne[1];
    const uint32_t ne2 = dst->ne[2];
    const uint32_t ne3 = dst->ne[3];

    const uint32_t nb1 = dst->nb[1];
    const uint32_t nb2 = dst->nb[2];
    const uint32_t nb3 = dst->nb[3];

    // total rows in q
    const uint32_t dr  = factx->qrows_per_thread;
    uint32_t ir0 = factx->qrow_start + dr * ith;
    uint32_t ir1 = MIN(ir0 + dr, factx->qrow_start + factx->qrows);
    if (factx->md_split) {   // memdec (HTP_MD2_FA5P)
        ir0 = factx->md_ir0[ith];
        ir1 = factx->md_ir1[ith];
    }

    if (ir0 >= ir1) return;

    struct htp_thread_trace * tr = &octx->ctx->trace[ith];

    dma_queue * dma_q = octx->ctx->dma[ith];

    const uint32_t DK = nek0;
    const uint32_t DV = nev0;

    const size_t size_q_row = DK * ((q->type == HTP_TYPE_F32) ? 4 : 2);
    const size_t size_k_row = htp_tensor_get_row_size(k->type, DK);
    const size_t size_v_row = htp_tensor_get_row_size(v->type, DV);

    // Scratchpad buffers for Q, K, V, Mask, and VKQ32 accumulator
    uint8_t * spad_q = factx->spad_q + factx->size_q_block * ith;
    uint8_t * spad_k = factx->spad_k + factx->size_k_block * 2 * ith;
    uint8_t * spad_v = factx->spad_v + factx->size_v_block * 2 * ith;
    uint8_t * spad_m = factx->spad_m + (mask ? factx->size_m_block * HVX_FA_DMA_CACHE_SIZE : 0) * ith;
    uint8_t * spad_a = factx->spad_a + factx->size_vkq_acc * ith;

    dma_cache_dm m_cache;
    dma_cache_dm_init(&m_cache, spad_m, factx->size_m_block, HVX_FA_DMA_CACHE_SIZE);

    const size_t size_vkq_acc_single = hex_round_up(DV * sizeof(float), 128);

    const bool   md_sh = factx->md_sk != NULL;
    // memdec (HTP_MD_FAG2): joint GQA-pair path (DK == DV == 128, F16 K/V, no softcap)
    const bool   md_g2 = (octx->ctx->md_flags & HTP_MD_FAG2) && DK == 128 && DV == 128 && !factx->has_softcap &&
                         k->type == HTP_TYPE_F16 && v->type == HTP_TYPE_F16;
    const size_t k_rs  = md_sh ? k->nb[1] : factx->size_k_row_padded;   // K row stride in VTCM
    const size_t v_rs  = md_sh ? v->nb[1] : factx->size_v_row_padded;   // V row stride in VTCM
    if (md_sh) {
        md_fa_sh_prologue((struct htp_fa_context *) factx, ith);
    }

    uint32_t ir = ir0;
    while (ir < ir1) {
        const uint32_t iq3 = fastdiv(ir, &factx->src0_div21);
        const uint32_t iq2 = fastdiv(ir - iq3*neq2*neq1, &factx->src0_div1);
        const uint32_t iq1 = (ir - iq3*neq2*neq1 - iq2 * neq1);

        const uint32_t ik3 = fastdiv(iq3, &factx->broadcast_rk3);
        const uint32_t ik2 = fastdiv(iq2, &factx->broadcast_rk2);

        const uint32_t iv3 = fastdiv(iq3, &factx->broadcast_rv3);
        const uint32_t iv2 = fastdiv(iq2, &factx->broadcast_rv2);

        uint32_t G_local = 1;
        if (neq1 == 1 && (mask == NULL || mask->ne[2] == 1)) {
            while (ir + G_local < ir1 && G_local < FA_HVX_G_MAX) {
                const uint32_t next_ir = ir + G_local;
                const uint32_t next_iq3 = fastdiv(next_ir, &factx->src0_div21);
                const uint32_t next_iq2 = fastdiv(next_ir - next_iq3*neq2*neq1, &factx->src0_div1);
                const uint32_t next_iq1 = (next_ir - next_iq3*neq2*neq1 - next_iq2 * neq1);

                const uint32_t next_ik3 = fastdiv(next_iq3, &factx->broadcast_rk3);
                const uint32_t next_ik2 = fastdiv(next_iq2, &factx->broadcast_rk2);

                const uint32_t next_iv3 = fastdiv(next_iq3, &factx->broadcast_rv3);
                const uint32_t next_iv2 = fastdiv(next_iq2, &factx->broadcast_rv2);

                if (next_ik2 != ik2 || next_ik3 != ik3 || next_iv2 != iv2 || next_iv3 != iv3 || next_iq1 != iq1 || next_iq3 != iq3) {
                    break;
                }
                G_local++;
            }
        }

        uint32_t heads[FA_HVX_G_MAX];
        HVX_Vector slope_vecs[FA_HVX_G_MAX] __attribute__((aligned(128)));
        HVX_Vector S_vec[FA_HVX_G_MAX]      __attribute__((aligned(128)));
        HVX_Vector M_vec[FA_HVX_G_MAX]      __attribute__((aligned(128)));
        uint8_t * q_ptrs[FA_HVX_G_MAX];
        float * vkq_ptrs[FA_HVX_G_MAX];

        for (uint32_t g = 0; g < G_local; ++g) {
            const uint32_t r = ir + g;
            const uint32_t r_iq3 = fastdiv(r, &factx->src0_div21);
            const uint32_t r_iq2 = fastdiv(r - r_iq3*neq2*neq1, &factx->src0_div1);
            const uint32_t r_iq1 = (r - r_iq3*neq2*neq1 - r_iq2 * neq1);

            heads[g] = r_iq2;
            const __fp16 slope = factx->slopes[r_iq2];
            slope_vecs[g] = hvx_vec_splat_f16(slope);

            S_vec[g] = hvx_vec_splat_f32(0.0f);
            M_vec[g] = hvx_vec_splat_f32(HTP_FA_M_INITIAL_VAL);

            uint8_t * q_dst = spad_q + g * factx->size_q_row_padded;
            q_ptrs[g] = q_dst;

            float * vkq_dst = (float *)(spad_a + g * size_vkq_acc_single);
            vkq_ptrs[g] = vkq_dst;
            hvx_splat_f32_a((uint8_t *) vkq_dst, 0, DV);

            // Fetch Q row g
            const dma_addr_t q_row_ptr = q->data + r_iq1*nbq1 + r_iq2*nbq2 + r_iq3*nbq3;
            if (md_sh) {
                // through the cache (the input flush invalidated it): same conversion as the DMA + in-place path
                if (factx->is_q_fp32) {
                    // DMACOH[op-flush]: Q row of the op: produced by the RoPE op (UDMA output) of the same layer; the op prologue htp_tensor_flush_all invalidates it (main.c); under step.l2all the Q DMA is an HVX copy through L2 (dma_queue_push_fresh)
                    hvx_copy_f16_f32_au(q_dst, (const uint8_t *) (uintptr_t) q_row_ptr, DK);
                } else {
                    // DMACOH[op-flush]: Q row of the op: produced by the RoPE op (UDMA output) of the same layer; the op prologue htp_tensor_flush_all invalidates it (main.c); under step.l2all the Q DMA is an HVX copy through L2 (dma_queue_push_fresh)
                    memcpy(q_dst, (const uint8_t *) (uintptr_t) q_row_ptr, size_q_row);
                }
            } else {
                dma_queue_push_fresh(dma_q, dma_make_data(q_dst, q_row_ptr), factx->size_q_row_padded, nbq1, size_q_row, 1);
            }
        }

        dma_addr_t mp_base = 0;
        if (mask) {
            const uint32_t im2 = fastmodulo(iq2, mask->ne[2], &factx->src3_div2);
            const uint32_t im3 = fastmodulo(iq3, mask->ne[3], &factx->src3_div3);
            mp_base = mask->data + iq1*mask->nb[1] + im2*mask->nb[2] + im3*mask->nb[3];
        }

        // Prefetch first two blocks
        for (uint32_t ib = 0; ib < (md_sh ? 0 : MIN(factx->n_blocks, 2)); ++ib) {
            const uint32_t ic_start = ib * FLASH_ATTN_BLOCK_SIZE;
            const uint32_t current_block_size = MIN(FLASH_ATTN_BLOCK_SIZE, nek1 - ic_start);

            // K
            const dma_addr_t k_src = k->data + ic_start*nbk1 + ik2*nbk2 + ik3*nbk3;
            uint8_t * k_dst = spad_k + (ib % 2) * factx->size_k_block;
            dma_queue_push(dma_q, dma_make_data(k_dst, k_src), factx->size_k_row_padded, nbk1, size_k_row, current_block_size);

            // V
            const dma_addr_t v_src = v->data + ic_start*nbv1 + iv2*nbv2 + iv3*nbv3;
            uint8_t * v_dst = spad_v + (ib % 2) * factx->size_v_block;
            dma_queue_push(dma_q, dma_make_data(v_dst, v_src), factx->size_v_row_padded, nbv1, size_v_row, current_block_size);

            // Mask
            if (mask) {
                const dma_addr_t m_src = mp_base + ic_start * sizeof(__fp16);
                dma_cache_dm_push(dma_q, &m_cache, ib, m_src, current_block_size * 2, current_block_size * 2, current_block_size * 2, 1);
            }
        }

        // Pop all Q rows
        for (uint32_t g = 0; g < (md_sh ? 0 : G_local); ++g) {
            uint8_t * q_ptr_vtcm = (void *) dma_queue_pop(dma_q).dst;
            if (factx->is_q_fp32) {
                hvx_copy_f16_f32_aa(q_ptr_vtcm, q_ptr_vtcm, DK);
            }
        }

        const HVX_Vector v_neg_inf = Q6_Vh_vsplat_R(0xfbff);
        const bool has_softcap     = factx->has_softcap;
        const HVX_Vector v_cap     = has_softcap ? hvx_vec_splat_f16(factx->logit_softcap) : Q6_V_vzero();
        const HVX_Vector vinf      = Q6_Vh_vsplat_R(0xFC00);
        const HVX_Vector vmin      = Q6_Vh_vsplat_R(0xFBFF);
        const HVX_Vector v_log2e   = hvx_vec_splat_f16(EXP_LOG2E_F);
        const uint32_t stride_v2   = v_rs * 2;

        for (uint32_t ib = 0; ib < factx->n_blocks; ++ib) {
            const uint32_t ic_start = ib * FLASH_ATTN_BLOCK_SIZE;
            const uint32_t current_block_size = MIN(FLASH_ATTN_BLOCK_SIZE, nek1 - ic_start);

            // Wait for DMA
            uint8_t * k_base;
            uint8_t * v_base;
            __fp16  * m_base;
            if (md_sh) {
                if (!factx->md_all) {
                    const uint32_t d0 = mask ? 1 : 0;
                    MD_KV_TRACE_START(factx, ith, ib);
                    MD_FA_YIELD(factx, ith, factx->md_desc[d0 + 2 * ib + 1]);
                    if (mask) md_fa_wait(factx->md_desc[0]);
                    md_fa_wait(factx->md_desc[d0 + 2 * ib]);
                    md_fa_wait(factx->md_desc[d0 + 2 * ib + 1]);
                    MD_KV_TRACE_STOP(factx, ith, ib);
                }
                k_base = factx->md_sk + (size_t) ic_start * nbk1 + (size_t) ik2 * nbk2;
                v_base = factx->md_sv + (size_t) ic_start * nbv1 + (size_t) iv2 * nbv2;
                m_base = mask ? (__fp16 *) factx->md_sm + ic_start : NULL;
            } else {
                k_base = (void *) dma_queue_pop(dma_q).dst; // K
                v_base = (void *) dma_queue_pop(dma_q).dst; // V
                m_base = mask ? (__fp16 *) dma_queue_pop(dma_q).dst : NULL; // M
            }

            if (factx->k->type == HTP_TYPE_Q8_0) {
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, ir);
                for (uint32_t r = 0; r < current_block_size; ++r) {
                    __fp16 * row_k = (__fp16 *)(k_base + r * factx->size_k_row_padded);
                    hvx_dequantize_row_q8_0_f16(row_k, row_k, DK);
                }
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, ir);
            }
            if (factx->v->type == HTP_TYPE_Q8_0) {
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, ir);
                for (uint32_t r = 0; r < current_block_size; ++r) {
                    __fp16 * row_v = (__fp16 *)(v_base + r * factx->size_v_row_padded);
                    hvx_dequantize_row_q8_0_f16(row_v, row_v, DV);
                }
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, ir);
            }

            if (md_g2 && G_local == 2) {
                // memdec (HTP_MD_FAG2): both heads of the GQA pair in one pass (see md_dot_f16_f16_aa_rx32_g2)
                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_QK, ir);
                HVX_Vector scores_g[2] = { Q6_V_vzero(), Q6_V_vzero() };
                if (current_block_size > 0) {
                    HVX_Vector s00, s10, s01 = Q6_V_vzero(), s11 = Q6_V_vzero();
                    md_dot_f16_f16_aa_rx32_g2(q_ptrs[0], q_ptrs[1], k_base, k_rs, DK, factx->scale, &s00, &s10);
                    if (current_block_size > 32) {
                        md_dot_f16_f16_aa_rx32_g2(q_ptrs[0], q_ptrs[1], k_base + 32 * k_rs, k_rs, DK, factx->scale, &s01, &s11);
                    }
                    scores_g[0] = hvx_vec_f32_to_f16(s00, s01);
                    scores_g[1] = hvx_vec_f32_to_f16(s10, s11);
                }
                HVX_VectorPred q_tail_keep = Q6_Q_vsetq2_R(current_block_size * sizeof(__fp16));
                HVX_Vector v_max_g[2];
                for (uint32_t g = 0; g < 2; ++g) {
                    HVX_Vector scores_f16 = scores_g[g];
                    if (mask) {
                        HVX_Vector m_vals_f16 = *(const HVX_UVector *) m_base;
                        HVX_VectorPred is_inf = Q6_Q_vcmp_eq_VhVh(m_vals_f16, vinf);
                        m_vals_f16 = Q6_V_vmux_QVV(is_inf, vmin, m_vals_f16);

                        HVX_Vector m_scaled = hvx_vec_mul_f16_f16(m_vals_f16, slope_vecs[g]);
                        scores_f16 = Q6_V_vmux_QVV(q_tail_keep, hvx_vec_add_f16_f16(scores_f16, m_scaled), v_neg_inf);
                    } else {
                        scores_f16 = Q6_V_vmux_QVV(q_tail_keep, scores_f16, v_neg_inf);
                    }
                    scores_g[g] = scores_f16;
                    HVX_Vector v_max_f16 = hvx_vec_reduce_max_f16(scores_f16);
                    v_max_g[g] = Q6_V_lo_W(hvx_vec_f16_to_f32(v_max_f16));
                }
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_QK, ir);

                if (!md_sh && ib + 2 < factx->n_blocks) {
                    const uint32_t next_ib = ib + 2;
                    const uint32_t next_ic_start = next_ib * FLASH_ATTN_BLOCK_SIZE;
                    const uint32_t next_block_size = MIN(FLASH_ATTN_BLOCK_SIZE, nek1 - next_ic_start);
                    const dma_addr_t k_src = k->data + next_ic_start*nbk1 + ik2*nbk2 + ik3*nbk3;
                    dma_queue_push(dma_q, dma_make_data(k_base, k_src), factx->size_k_row_padded, nbk1, size_k_row, next_block_size);
                }

                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_SFM, ir);
                HVX_Vector P_g[2], ms_g[2];
                for (uint32_t g = 0; g < 2; ++g) {
                    const HVX_Vector scores_f16 = scores_g[g];
                    HVX_Vector M_new_vec = Q6_Vsf_vmax_VsfVsf(v_max_g[g], M_vec[g]);
                    HVX_Vector diff_vec  = HVX_OP_SUB_F32(M_vec[g], M_new_vec);

                    HVX_Vector diff_f16   = hvx_vec_f32_to_f16(diff_vec, diff_vec);
                    HVX_Vector diff_base2 = hvx_vec_mul_f16_f16(diff_f16, v_log2e);
                    HVX_Vector ms_f16     = hvx_vec_exp2_f16(diff_base2);
                    HVX_Vector ms_vec     = Q6_V_lo_W(hvx_vec_f16_to_f32(ms_f16));

                    M_vec[g] = M_new_vec;

                    HVX_Vector v_m_vec_f16 = hvx_vec_f32_to_f16(M_vec[g], M_vec[g]);
                    HVX_Vector v_s_minus_m = Q6_Vqf16_vsub_VhfVhf(scores_f16, v_m_vec_f16);
                    HVX_Vector v_s_minus_m_base2 = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vqf16(v_s_minus_m), v_log2e);

                    HVX_Vector P = hvx_vec_exp2_f16(v_s_minus_m_base2);
                    P = Q6_V_vmux_QVV(q_tail_keep, P, Q6_V_vzero());

                    HVX_VectorPair P_pair = hvx_vec_f16_to_f32(P);
                    HVX_Vector P0 = Q6_V_lo_W(P_pair);
                    HVX_Vector P1 = Q6_V_hi_W(P_pair);
                    HVX_Vector p_sum_vec = hvx_vec_reduce_sum_f32(HVX_OP_ADD_F32(P0, P1));

                    S_vec[g] = HVX_OP_ADD_F32(HVX_OP_MUL_F32(S_vec[g], ms_vec), p_sum_vec);
                    P_g[g]  = P;
                    ms_g[g] = ms_vec;
                }
                {
                    HVX_VectorPair a0 = ((const HVX_VectorPair *) vkq_ptrs[0])[0];
                    HVX_VectorPair a1 = ((const HVX_VectorPair *) vkq_ptrs[0])[1];
                    HVX_VectorPair b0 = ((const HVX_VectorPair *) vkq_ptrs[1])[0];
                    HVX_VectorPair b1 = ((const HVX_VectorPair *) vkq_ptrs[1])[1];
                    a0 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(a0), ms_g[0]), HVX_OP_MUL_F32(Q6_V_lo_W(a0), ms_g[0]));
                    a1 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(a1), ms_g[0]), HVX_OP_MUL_F32(Q6_V_lo_W(a1), ms_g[0]));
                    b0 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(b0), ms_g[1]), HVX_OP_MUL_F32(Q6_V_lo_W(b0), ms_g[1]));
                    b1 = Q6_W_vcombine_VV(HVX_OP_MUL_F32(Q6_V_hi_W(b1), ms_g[1]), HVX_OP_MUL_F32(Q6_V_lo_W(b1), ms_g[1]));
                    const uint8_t * v_ptr = v_base;
                    const HVX_Vector PA = P_g[0], PB = P_g[1];
                    for (uint32_t j = 0; j < current_block_size; j += 2) {
                        const HVX_Vector SA0 = hvx_vec_repl_f16(Q6_V_vror_VR(PA, j * 2));
                        const HVX_Vector SB0 = hvx_vec_repl_f16(Q6_V_vror_VR(PB, j * 2));
                        const HVX_Vector * vx0 = (const HVX_Vector *) v_ptr;
                        const HVX_Vector x00 = Q6_Vh_vshuff_Vh(vx0[0]);
                        const HVX_Vector x01 = Q6_Vh_vshuff_Vh(vx0[1]);
                        if (j + 1 == current_block_size) {
                            a0 = hvx_vec_mpyacc_f32_f16(a0, x00, SA0);
                            a1 = hvx_vec_mpyacc_f32_f16(a1, x01, SA0);
                            b0 = hvx_vec_mpyacc_f32_f16(b0, x00, SB0);
                            b1 = hvx_vec_mpyacc_f32_f16(b1, x01, SB0);
                            break;
                        }
                        const HVX_Vector SA1 = hvx_vec_repl_f16(Q6_V_vror_VR(PA, (j + 1) * 2));
                        const HVX_Vector SB1 = hvx_vec_repl_f16(Q6_V_vror_VR(PB, (j + 1) * 2));
                        const HVX_Vector * vx1 = (const HVX_Vector *) (v_ptr + v_rs);
                        const HVX_Vector x10 = Q6_Vh_vshuff_Vh(vx1[0]);
                        const HVX_Vector x11 = Q6_Vh_vshuff_Vh(vx1[1]);
                        a0 = hvx_vec_mpyacc_f32_f16(a0, x00, SA0);
                        b0 = hvx_vec_mpyacc_f32_f16(b0, x00, SB0);
                        a0 = hvx_vec_mpyacc_f32_f16(a0, x10, SA1);
                        b0 = hvx_vec_mpyacc_f32_f16(b0, x10, SB1);
                        a1 = hvx_vec_mpyacc_f32_f16(a1, x01, SA0);
                        b1 = hvx_vec_mpyacc_f32_f16(b1, x01, SB0);
                        a1 = hvx_vec_mpyacc_f32_f16(a1, x11, SA1);
                        b1 = hvx_vec_mpyacc_f32_f16(b1, x11, SB1);
                        v_ptr += stride_v2;
                    }
                    ((HVX_VectorPair *) vkq_ptrs[0])[0] = a0;
                    ((HVX_VectorPair *) vkq_ptrs[0])[1] = a1;
                    ((HVX_VectorPair *) vkq_ptrs[1])[0] = b0;
                    ((HVX_VectorPair *) vkq_ptrs[1])[1] = b1;
                }
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_SFM, ir);

                if (!md_sh && ib + 2 < factx->n_blocks) {
                    const uint32_t next_ib = ib + 2;
                    const uint32_t next_ic_start = next_ib * FLASH_ATTN_BLOCK_SIZE;
                    const uint32_t next_block_size = MIN(FLASH_ATTN_BLOCK_SIZE, nek1 - next_ic_start);
                    const dma_addr_t v_src = v->data + next_ic_start*nbv1 + iv2*nbv2 + iv3*nbv3;
                    dma_queue_push(dma_q, dma_make_data(v_base, v_src), factx->size_v_row_padded, nbv1, size_v_row, next_block_size);
                    if (mask) {
                        const dma_addr_t m_src = mp_base + next_ic_start * sizeof(__fp16);
                        dma_cache_dm_push(dma_q, &m_cache, next_ib, m_src, next_block_size * 2, next_block_size * 2, next_block_size * 2, 1);
                    }
                }
                continue;
            }

            for (uint32_t g = 0; g < G_local; ++g) {
                const uint32_t head_ir = ir + g;
                uint8_t * q_ptr_vtcm = q_ptrs[g];
                float * VKQ32 = vkq_ptrs[g];
                const HVX_Vector slope_vec = slope_vecs[g];

                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_QK, head_ir);

                HVX_Vector scores_f16 = Q6_V_vzero();
                if (current_block_size > 0) {
                    HVX_Vector scores0 = hvx_dot_f16_f16_aa_rx32(q_ptr_vtcm, k_base, k_rs, DK, factx->scale);
                    HVX_Vector scores1 = (current_block_size > 32) ? hvx_dot_f16_f16_aa_rx32(q_ptr_vtcm, k_base + 32 * k_rs, k_rs, DK, factx->scale) : Q6_V_vzero();
                    scores_f16 = hvx_vec_f32_to_f16(scores0, scores1);
                }

                if (has_softcap) {
                    scores_f16 = hvx_vec_tanh_f16(scores_f16);
                    scores_f16 = hvx_vec_mul_f16_f16(scores_f16, v_cap);
                }

                HVX_VectorPred q_tail_keep = Q6_Q_vsetq2_R(current_block_size * sizeof(__fp16));

                if (mask) {
                    HVX_Vector m_vals_f16 = *(const HVX_UVector *) m_base;
                    HVX_VectorPred is_inf = Q6_Q_vcmp_eq_VhVh(m_vals_f16, vinf);
                    m_vals_f16 = Q6_V_vmux_QVV(is_inf, vmin, m_vals_f16);

                    HVX_Vector m_scaled = hvx_vec_mul_f16_f16(m_vals_f16, slope_vec);
                    scores_f16 = Q6_V_vmux_QVV(q_tail_keep, hvx_vec_add_f16_f16(scores_f16, m_scaled), v_neg_inf);
                } else {
                    scores_f16 = Q6_V_vmux_QVV(q_tail_keep, scores_f16, v_neg_inf);
                }

                HVX_Vector v_max_f16 = hvx_vec_reduce_max_f16(scores_f16);
                HVX_Vector v_max     = Q6_V_lo_W(hvx_vec_f16_to_f32(v_max_f16));
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_QK, head_ir);

                // prefetch K for block ib + 2 after last head finished QK
                if (!md_sh && g + 1 == G_local && ib + 2 < factx->n_blocks) {
                    const uint32_t next_ib = ib + 2;
                    const uint32_t next_ic_start = next_ib * FLASH_ATTN_BLOCK_SIZE;
                    const uint32_t next_block_size = MIN(FLASH_ATTN_BLOCK_SIZE, nek1 - next_ic_start);

                    const dma_addr_t k_src = k->data + next_ic_start*nbk1 + ik2*nbk2 + ik3*nbk3;
                    dma_queue_push(dma_q, dma_make_data(k_base, k_src), factx->size_k_row_padded, nbk1, size_k_row, next_block_size);
                }

                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_SFM, head_ir);
                {
                    HVX_Vector M_new_vec = Q6_Vsf_vmax_VsfVsf(v_max, M_vec[g]);
                    HVX_Vector diff_vec  = HVX_OP_SUB_F32(M_vec[g], M_new_vec);

                    HVX_Vector diff_f16   = hvx_vec_f32_to_f16(diff_vec, diff_vec);
                    HVX_Vector diff_base2 = hvx_vec_mul_f16_f16(diff_f16, v_log2e);
                    HVX_Vector ms_f16     = hvx_vec_exp2_f16(diff_base2);
                    HVX_Vector ms_vec     = Q6_V_lo_W(hvx_vec_f16_to_f32(ms_f16));

                    M_vec[g] = M_new_vec;

                    HVX_Vector v_m_vec_f16 = hvx_vec_f32_to_f16(M_vec[g], M_vec[g]);
                    HVX_Vector v_s_minus_m = Q6_Vqf16_vsub_VhfVhf(scores_f16, v_m_vec_f16);
                    HVX_Vector v_s_minus_m_base2 = hvx_vec_mul_f16_f16(Q6_Vhf_equals_Vqf16(v_s_minus_m), v_log2e);

                    HVX_Vector P = hvx_vec_exp2_f16(v_s_minus_m_base2);
                    P = Q6_V_vmux_QVV(q_tail_keep, P, Q6_V_vzero());

                    HVX_VectorPair P_pair = hvx_vec_f16_to_f32(P);
                    HVX_Vector P0 = Q6_V_lo_W(P_pair);
                    HVX_Vector P1 = Q6_V_hi_W(P_pair);
                    HVX_Vector p_sum_vec = hvx_vec_reduce_sum_f32(HVX_OP_ADD_F32(P0, P1));

                    S_vec[g] = HVX_OP_ADD_F32(HVX_OP_MUL_F32(S_vec[g], ms_vec), p_sum_vec);

                    const uint8_t * v_ptr = v_base;

                    if (DV == 64) {
                        HVX_VectorPair vkq0 = *((const HVX_VectorPair *) VKQ32);
                        vkq0 = Q6_W_vcombine_VV(
                            HVX_OP_MUL_F32(Q6_V_hi_W(vkq0), ms_vec),
                            HVX_OP_MUL_F32(Q6_V_lo_W(vkq0), ms_vec)
                        );

                        for (uint32_t j = 0; j < current_block_size; j += 2) {
                            HVX_Vector S0 = hvx_vec_repl_f16(Q6_V_vror_VR(P, j * 2));
                            const HVX_Vector * vx0 = (const HVX_Vector *) v_ptr;
                            if (j + 1 == current_block_size) {
                                vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx0[0]), S0);
                                break;
                            }

                            HVX_Vector S1 = hvx_vec_repl_f16(Q6_V_vror_VR(P, (j + 1) * 2));
                            const HVX_Vector * vx1 = (const HVX_Vector *) (v_ptr + v_rs);
                            vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx0[0]), S0);
                            vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx1[0]), S1);
                            v_ptr += stride_v2;
                        }

                        *((HVX_VectorPair *) VKQ32) = vkq0;
                    } else if (DV == 128) {
                        HVX_VectorPair vkq0 = ((const HVX_VectorPair *) VKQ32)[0];
                        HVX_VectorPair vkq1 = ((const HVX_VectorPair *) VKQ32)[1];
                        vkq0 = Q6_W_vcombine_VV(
                            HVX_OP_MUL_F32(Q6_V_hi_W(vkq0), ms_vec),
                            HVX_OP_MUL_F32(Q6_V_lo_W(vkq0), ms_vec)
                        );
                        vkq1 = Q6_W_vcombine_VV(
                            HVX_OP_MUL_F32(Q6_V_hi_W(vkq1), ms_vec),
                            HVX_OP_MUL_F32(Q6_V_lo_W(vkq1), ms_vec)
                        );

                        for (uint32_t j = 0; j < current_block_size; j += 2) {
                            HVX_Vector S0 = hvx_vec_repl_f16(Q6_V_vror_VR(P, j * 2));
                            const HVX_Vector * vx0 = (const HVX_Vector *) v_ptr;
                            if (j + 1 == current_block_size) {
                                vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx0[0]), S0);
                                vkq1 = hvx_vec_mpyacc_f32_f16(vkq1, Q6_Vh_vshuff_Vh(vx0[1]), S0);
                                break;
                            }

                            HVX_Vector S1 = hvx_vec_repl_f16(Q6_V_vror_VR(P, (j + 1) * 2));
                            const HVX_Vector * vx1 = (const HVX_Vector *) (v_ptr + v_rs);
                            vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx0[0]), S0);
                            vkq0 = hvx_vec_mpyacc_f32_f16(vkq0, Q6_Vh_vshuff_Vh(vx1[0]), S1);
                            vkq1 = hvx_vec_mpyacc_f32_f16(vkq1, Q6_Vh_vshuff_Vh(vx0[1]), S0);
                            vkq1 = hvx_vec_mpyacc_f32_f16(vkq1, Q6_Vh_vshuff_Vh(vx1[1]), S1);
                            v_ptr += stride_v2;
                        }

                        ((HVX_VectorPair *) VKQ32)[0] = vkq0;
                        ((HVX_VectorPair *) VKQ32)[1] = vkq1;
                    } else {
                        hvx_scale_vec_f32_aa((uint8_t *) VKQ32, (const uint8_t *) VKQ32, DV, ms_vec);

                        for (uint32_t j = 0; j < current_block_size; j += 2) {
                            if (j + 1 == current_block_size) {
                                HVX_Vector S0 = hvx_vec_repl_f16(Q6_V_vror_VR(P, j * 2));
                                hvx_mad_f32_f16_aa_vec(VKQ32, v_ptr, S0, DV);
                                break;
                            }

                            HVX_Vector S0 = hvx_vec_repl_f16(Q6_V_vror_VR(P, j * 2));
                            HVX_Vector S1 = hvx_vec_repl_f16(Q6_V_vror_VR(P, (j + 1) * 2));

                            hvx_mad_f32_f16_aa_rx2_vec(VKQ32, v_ptr, v_ptr + v_rs, S0, S1, DV);
                            v_ptr += stride_v2;
                        }
                    }
                }
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_SFM, head_ir);

                // prefetch V and mask for block ib + 2 after last head finished V accumulation
                if (!md_sh && g + 1 == G_local && ib + 2 < factx->n_blocks) {
                    const uint32_t next_ib = ib + 2;
                    const uint32_t next_ic_start = next_ib * FLASH_ATTN_BLOCK_SIZE;
                    const uint32_t next_block_size = MIN(FLASH_ATTN_BLOCK_SIZE, nek1 - next_ic_start);

                    // V
                    const dma_addr_t v_src = v->data + next_ic_start*nbv1 + iv2*nbv2 + iv3*nbv3;
                    dma_queue_push(dma_q, dma_make_data(v_base, v_src), factx->size_v_row_padded, nbv1, size_v_row, next_block_size);

                    // Mask
                    if (mask) {
                        const dma_addr_t m_src = mp_base + next_ic_start * sizeof(__fp16);
                        dma_cache_dm_push(dma_q, &m_cache, next_ib, m_src, next_block_size * 2, next_block_size * 2, next_block_size * 2, 1);
                    }
                }
            } // end for g
        } // end for ib

        for (uint32_t g = 0; g < G_local; ++g) {
            const uint32_t head_ir = ir + g;
            const uint32_t h = heads[g];
            float * VKQ32 = vkq_ptrs[g];

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, head_ir);

            float M = hvx_vec_get_f32(M_vec[g]);
            float S = hvx_vec_get_f32(S_vec[g]);

            if (sinks) {
                const float s = factx->spad_sinks[h];

                float vs = 1.0f;

                if (s > M) {
                    HVX_Vector diff_vec = hvx_vec_splat_f32(M - s);
                    HVX_Vector ms_vec   = hvx_vec_exp_f32(diff_vec);
                    hvx_scale_vec_f32_aa((uint8_t *) VKQ32, (const uint8_t *) VKQ32, DV, ms_vec);

                    float ms = hvx_vec_get_f32(ms_vec);
                    S = S * ms + vs;
                } else {
                    HVX_Vector diff_vec = hvx_vec_splat_f32(s - M);
                    vs = hvx_vec_get_f32(hvx_vec_exp_f32(diff_vec));
                    S += vs;
                }
            }

            const float S_inv = S == 0.0f ? 0.0f : 1.0f/S;
            hvx_scale_f32_aa((uint8_t *) VKQ32, (const uint8_t *) VKQ32, DV, S_inv);

            const uint32_t r_iq3 = fastdiv(head_ir, &factx->src0_div21);
            const uint32_t r_iq2 = fastdiv(head_ir - r_iq3*neq2*neq1, &factx->src0_div1);
            const uint32_t r_iq1 = (head_ir - r_iq3*neq2*neq1 - r_iq2 * neq1);

            uint8_t * dst_ptr = (uint8_t *) dst->data + r_iq2 * dst->nb[1] + r_iq1 * dst->nb[2] + r_iq3 * dst->nb[3];

            if (dst->type == HTP_TYPE_F32) {
                hvx_copy_f32_ua(dst_ptr, (uint8_t *) VKQ32, DV);
            } else if (dst->type == HTP_TYPE_F16) {
                hvx_copy_f16_f32_ua(dst_ptr, (uint8_t *) VKQ32, DV);
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, head_ir);
        }

        ir += G_local;
    }
}

// ============================================================================
// HMX Phase args and thread logic
// ============================================================================

typedef struct {
    struct hmx_fa_context * factx;
    uint32_t                kv_rows;
    size_t                  src_stride;
    void *                  curr_k;
    uint32_t                kv_start;
    uint32_t                rows_per_t;
    size_t                  buf_idx;
} fa_k_int_args_t;

MD_HOTZ
static void fa_k_interleave_thread(unsigned int n, unsigned int i, void * data) {
    fa_k_int_args_t *       args  = (fa_k_int_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const uint32_t total_rows = args->kv_rows;
    const uint32_t rows_per_t = args->rows_per_t;
    const uint32_t start      = i * rows_per_t;
    const uint32_t end        = (uint32_t) hex_smin(start + rows_per_t, total_rows);

    if (start >= total_rows) {
        return;
    }

    struct htp_thread_trace * tr = &factx->octx->ctx->trace[i];
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) (args->kv_start + start));
    if (factx->k->type == HTP_TYPE_Q8_0) {
        for (uint32_t r = start; r < end; ++r) {
            __fp16 * row_k = (__fp16 *)((char *)args->curr_k + r * args->src_stride * sizeof(__fp16));
            hvx_dequantize_row_q8_0_f16(row_k, row_k, factx->DK);
        }
    }
    hmx_interleave_rows_to_tiles(factx->vtcm_k_tiles[args->buf_idx], (const __fp16 *) args->curr_k, total_rows, factx->DK_pad,
                             args->src_stride, start, end);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) (args->kv_start + start));
}

// Q35IDLE (HTP_IDLE_FAPREP): K tiles of block b of head h at kvp + (h * n_blocks + b) * (kt + vt), its V tiles right after; the
// interleave of every (head, block) from the resident rows in one dispatch (each thread its row range of every block, as the
// per-block phases split them); same interleave routines on the same rows
typedef struct { struct hmx_fa_context * factx; uint32_t n_kvh, nek1, rows_per_t, n_tiles_per_bc; size_t k_stride, v_stride; } fa_allprep_args_t;
static inline __fp16 * fa_kvp_k(const struct hmx_fa_context * fx, uint32_t h, uint32_t b) {
    return (__fp16 *) (fx->kvp + ((size_t) h * fx->n_kv_blocks + b) * (fx->kvp_kt + fx->kvp_vt));
}
static inline __fp16 * fa_kvp_v(const struct hmx_fa_context * fx, uint32_t h, uint32_t b) {
    return (__fp16 *) ((uint8_t *) fa_kvp_k(fx, h, b) + fx->kvp_kt);
}
static void fa_allprep_thread(unsigned int n, unsigned int i, void * data) {
    fa_allprep_args_t * a = (fa_allprep_args_t *) data;
    struct hmx_fa_context * fx = a->factx;
    struct htp_thread_trace * tr = &fx->octx->ctx->trace[i];
    for (uint32_t h = 0; h < a->n_kvh; h++) {
        for (uint32_t b = 0; b < fx->n_kv_blocks; b++) {
            const uint32_t kv_start = b * fx->Bc, rows = hex_smin(fx->Bc, a->nek1 - kv_start);
            const uint32_t start = i * a->rows_per_t, end = (uint32_t) hex_smin(start + a->rows_per_t, rows);
            if (start >= rows) continue;
            const __fp16 * ks = (const __fp16 *) (fx->kvr_k + (size_t) kv_start * fx->k->nb[1] + (size_t) h * fx->k->nb[2]);
            const __fp16 * vs = (const __fp16 *) (fx->kvr_v + (size_t) kv_start * fx->v->nb[1] + (size_t) h * fx->v->nb[2]);
            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) (kv_start + start));
            hmx_interleave_rows_to_tiles(fa_kvp_k(fx, h, b), ks, rows, fx->DK_pad, a->k_stride, start, end);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_K_PREP, (uint16_t) (kv_start + start));
            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) (kv_start + start));
            hmx_interleave_cols_to_tiles(fa_kvp_v(fx, h, b), vs, rows, fx->DV_pad, a->v_stride, a->n_tiles_per_bc, start, end);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) (kv_start + start));
        }
    }
}

static void fa_phase_k_interleave(struct hmx_fa_context * factx, uint32_t kv_rows, size_t src_stride, void * curr_k, uint32_t kv_start, size_t buf_idx) {
    work_queue_t wp = factx->octx->ctx->work_queue;
    uint32_t n = 1;
    if (factx->n_threads > 1 && kv_rows >= factx->n_threads * 2) {
        n = factx->n_threads;
    }
    uint32_t rows_per_t = hex_align_up(hmx_ceil_div(kv_rows, n), 2);
    fa_k_int_args_t args = { factx, kv_rows, src_stride, curr_k, kv_start, rows_per_t, buf_idx };
    if (n > 1) {
        md_fph_run(wp, fa_k_interleave_thread, &args, n, 0);
    } else {
        fa_k_interleave_thread(1, 0, &args);
    }
}

typedef struct {
    struct hmx_fa_context * factx;
    uint32_t                kv_rows;
    size_t                  src_stride;
    void *                  v_src;
    void *                  v_tiles_dst;
    size_t                  n_col_tiles;
    uint32_t                kv_start;
    uint32_t                rows_per_t;
} fa_v_int_args_t;

MD_HOTZ
static void fa_v_interleave_thread(unsigned int n, unsigned int i, void * data) {
    fa_v_int_args_t *       args  = (fa_v_int_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const uint32_t total_rows = args->kv_rows;
    const uint32_t rows_per_t = args->rows_per_t;
    const uint32_t start      = i * rows_per_t;
    const uint32_t end        = (uint32_t) hex_smin(start + rows_per_t, total_rows);

    if (start >= total_rows) {
        return;
    }

    __fp16 * v_tiles_dst = (__fp16 *) args->v_tiles_dst;

    struct htp_thread_trace * tr = &factx->octx->ctx->trace[i];
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) (args->kv_start + start));
    if (factx->v->type == HTP_TYPE_Q8_0) {
        for (uint32_t r = start; r < end; ++r) {
            __fp16 * row_v = (__fp16 *)((char *)args->v_src + r * args->src_stride * sizeof(__fp16));
            hvx_dequantize_row_q8_0_f16(row_v, row_v, factx->DV);
        }
    }
    hmx_interleave_cols_to_tiles(v_tiles_dst, (const __fp16 *) args->v_src, total_rows, factx->DV_pad,
                             args->src_stride, (uint32_t) args->n_col_tiles, start, end);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_V_PREP, (uint16_t) (args->kv_start + start));
}

static void fa_phase_v_interleave(struct hmx_fa_context * factx,
                                  uint32_t                kv_rows,
                                  size_t                  src_stride,
                                  void *                  v_src,
                                  void *                  v_tiles_dst,
                                  size_t                  n_col_tiles,
                                  uint32_t                kv_start) {
    work_queue_t wp = factx->octx->ctx->work_queue;
    uint32_t n = 1;
    if (factx->n_threads > 1 && kv_rows >= factx->n_threads * 2) {
        n = factx->n_threads;
    }
    uint32_t rows_per_t = hex_align_up(hmx_ceil_div(kv_rows, n), 2);
    fa_v_int_args_t args = { factx, kv_rows, src_stride, v_src, v_tiles_dst, n_col_tiles, kv_start, rows_per_t };
    if (n > 1) {
        md_fph_run(wp, fa_v_interleave_thread, &args, n, 1);
    } else {
        fa_v_interleave_thread(1, 0, &args);
    }
}

typedef struct {
    struct hmx_fa_context *   factx;
    const struct htp_tensor * q;
    uint32_t                  q_start;
    uint32_t                  kv_head;
    uint32_t                  ib3;
    size_t                    n_rows_g;
    size_t                    rows_per_t;
    size_t                    n_rows_q;
    bool                      q_transposed;
    atomic_uint               barrier;
} fa_q_load_args_t;

MD_HOTZ
static void fa_q_load_thread(unsigned int n, unsigned int i, void * data) {
    fa_q_load_args_t *      args  = (fa_q_load_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const size_t n_rows_g = args->n_rows_g;
    const size_t G        = factx->G;
    const size_t DK       = factx->DK;

    // Partition the padded Q rows (g_br) across threads.
    // Keep start/end even so r and r+1 are always in the same thread's range.
    const size_t rows_per_t = args->rows_per_t;
    const size_t start      = (size_t) i * rows_per_t;
    const size_t end        = hex_smin(start + rows_per_t, factx->g_br);

    struct htp_thread_trace * tr = &factx->octx->ctx->trace[i];
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_Q_PREP, (uint16_t) (args->q_start * G + start));

    // Parallel initialization of per-block state
    {
        const uint32_t g_br = factx->g_br;
        const uint32_t DV   = factx->DV;

        const size_t col_vec_bytes = factx->col_vec_bytes;
        const size_t d_tile_bytes  = factx->d_tile_bytes;

        // Initialize vtcm_l_vec & vtcm_m_vec
        const size_t l_bytes_per_t = hex_align_up(col_vec_bytes / n, 128);
        const size_t l_start       = i * l_bytes_per_t;
        const size_t l_end         = hex_smin(l_start + l_bytes_per_t, col_vec_bytes);

        const size_t m_bytes_per_t = hex_align_up(col_vec_bytes / n, 128);
        const size_t m_start       = i * m_bytes_per_t;
        const size_t m_end         = hex_smin(m_start + m_bytes_per_t, col_vec_bytes);

        if (factx->sinks) {
            const float * sinks_data = factx->vtcm_sinks;
            float *       m_vec      = (float *) factx->vtcm_m_vec;
            const size_t  r_start    = l_start / sizeof(float);
            const size_t  r_end      = l_end / sizeof(float);
            const float   scale_factor = EXP_LOG2E_F;

            const HVX_Vector v_scale = hvx_vec_splat_f32(scale_factor);

            for (size_t r = r_start; r < r_end; r += 32) {
                HVX_VectorAlias local_m;
                for (size_t j = 0; j < 32; ++j) {
                    size_t curr_r = r + j;
                    if (curr_r < n_rows_g) {
                        const size_t h_idx = fastmodulo(curr_r, G, &factx->div_G);
                        const size_t head  = args->kv_head * G + h_idx;
                        local_m.fp32[j] = sinks_data[head];
                    } else {
                        local_m.fp32[j] = HTP_FA_M_INITIAL_VAL;
                    }
                }
                HVX_Vector v_scaled = HVX_OP_MUL_F32(local_m.v, v_scale);
                *(HVX_Vector *) (m_vec + r) = v_scaled;
            }
            if (l_start < col_vec_bytes) {
                hvx_splat_u8_a((char *) factx->vtcm_l_vec + l_start, 0, l_end - l_start);
            }
        } else {
            if (l_start < col_vec_bytes) {
                hvx_splat_u8_a((char *) factx->vtcm_l_vec + l_start, 0, l_end - l_start);
            }
            if (m_start < col_vec_bytes) {
                hvx_splat_f32_a((char *) factx->vtcm_m_vec + m_start, HTP_FA_M_INITIAL_VAL, (m_end - m_start) / sizeof(float));
            }
        }

        // Zero the whole rescale region: vtcm_d_tiles[0], the optional vtcm_d_tiles[1]
        // and vtcm_d_inv_l are equal-sized and allocated back to back, so one run covers
        // them all.  The scatter only ever writes the diagonal, ignore the rest.
        const size_t d_bytes_per_t = hex_align_up(d_tile_bytes / n, 128);
        const size_t d_start       = i * d_bytes_per_t;
        const size_t d_end         = hex_smin(d_start + d_bytes_per_t, d_tile_bytes);
        if (d_start < d_tile_bytes) {
            hvx_splat_u8_a((char *) factx->vtcm_d_tiles[0] + d_start, 0, d_end - d_start);
        }
    }

    if (start < factx->g_br) {
        const struct htp_tensor * q       = args->q;
        const uint32_t            q_start = args->q_start;
        const uint32_t            kv_head = args->kv_head;
        const uint32_t            ib3     = args->ib3;

        const bool use_q_dma = (factx->vtcm_q_dma != NULL);

        __fp16 * q_tiles = factx->vtcm_q_tiles;
        const size_t DK_pad = factx->DK_pad;
        if (use_q_dma) {
            const size_t g_rows_end = hex_smin(end, n_rows_g);
            const uint32_t d_limit = factx->is_q_fp32 ? DK / 32 : DK / 64;

            uint8_t * q_flat  = (uint8_t *) factx->vtcm_q_dma;
            if (DK_pad != DK) {
                if (factx->is_q_fp32) {
                    hmx_fa_q_prep_fp32_pad(q_tiles, q_flat, start, end, g_rows_end, DK, DK_pad, G, args->n_rows_q, &factx->div_G, args->q_transposed);
                } else {
                    hmx_fa_q_prep_fp16_pad(q_tiles, q_flat, start, end, g_rows_end, DK, DK_pad, G, args->n_rows_q, &factx->div_G, args->q_transposed);
                }
            } else if (factx->is_q_fp32) {
                switch (d_limit) {
                case 2:  hmx_fa_q_prep_fp32_d2(q_tiles, q_flat, start, end, g_rows_end, DK, G, args->n_rows_q, &factx->div_G, args->q_transposed); break;
                case 4:  hmx_fa_q_prep_fp32_d4(q_tiles, q_flat, start, end, g_rows_end, DK, G, args->n_rows_q, &factx->div_G, args->q_transposed); break;
                default: hmx_fa_q_prep_fp32(   q_tiles, q_flat, start, end, g_rows_end, DK, G, args->n_rows_q, &factx->div_G, d_limit, args->q_transposed); break;
                }
            } else {
                switch (d_limit) {
                case 1:  hmx_fa_q_prep_fp16_d1(q_tiles, q_flat, start, end, g_rows_end, DK, G, args->n_rows_q, &factx->div_G, args->q_transposed); break;
                case 2:  hmx_fa_q_prep_fp16_d2(q_tiles, q_flat, start, end, g_rows_end, DK, G, args->n_rows_q, &factx->div_G, args->q_transposed); break;
                default: hmx_fa_q_prep_fp16(   q_tiles, q_flat, start, end, g_rows_end, DK, G, args->n_rows_q, &factx->div_G, d_limit, args->q_transposed); break;
                }
            }
        } else {
            // Fallback: direct-from-DDR/L2 path
            hmx_fa_q_prep_fallback(q_tiles, q->data, q->nb[1], q->nb[2], q->nb[3],
                                   q_start, kv_head, ib3, start, end, n_rows_g, G, DK, DK_pad, factx->is_q_fp32, &factx->div_G);
        }
    }

    // Synchronize threads before zeroing out vtcm_o_tiles[0] to prevent race condition
    if (n > 1) {
        atomic_fetch_sub(&args->barrier, 1);
        while (atomic_load(&args->barrier) > 0) {
            // spin wait
        }
    }

    // Zero out vtcm_o_tiles[0] as it was used as temp_q_vtcm
    {
        const uint32_t g_br = factx->g_br;
        const uint32_t DV   = factx->DV;
        const size_t o_tile_bytes  = factx->o_tile_bytes;
        const size_t o_bytes_per_t = hex_align_up(o_tile_bytes / n, 128);
        const size_t o_start       = i * o_bytes_per_t;
        const size_t o_end         = hex_smin(o_start + o_bytes_per_t, o_tile_bytes);
        if (o_start < o_tile_bytes) {
            hvx_splat_u8_a((char *) factx->vtcm_o_tiles[0] + o_start, 0, o_end - o_start);
        }
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_Q_PREP, (uint16_t) (args->q_start * G + start));
}

static void fa_phase_q_load(struct hmx_fa_context *   factx,
                            const struct htp_tensor * q,
                            uint32_t                  q_start,
                            uint32_t                  kv_head,
                            uint32_t                  ib3,
                            size_t                    n_rows_g) {
    work_queue_t wp = factx->octx->ctx->work_queue;
    uint32_t n = 1;
    if (factx->n_threads > 1 && n_rows_g >= (size_t) (factx->n_threads * 2)) {
        n = factx->n_threads;
    }
    size_t rows_per_t = hex_align_up(hmx_ceil_div(factx->g_br, n), 2);
    const uint32_t n_rows_q = hex_smin(factx->Br, factx->neq1 - q_start);
    fa_q_load_args_t args;
    args.factx = factx;
    args.q = q;
    args.q_start = q_start;
    args.kv_head = kv_head;
    args.ib3 = ib3;
    args.n_rows_g = n_rows_g;
    args.rows_per_t = rows_per_t;
    args.n_rows_q = n_rows_q;
    args.q_transposed = q->nb[1] < q->nb[2];
    atomic_init(&args.barrier, n);
    if (n > 1) {
        md_fph_run(wp, fa_q_load_thread, &args, n, 2);
    } else {
        fa_q_load_thread(1, 0, &args);
    }
}

typedef struct {
    struct hmx_fa_context *   factx;
    const struct htp_tensor * dst;
    const __fp16 *            o_tile_src;
    uint32_t                  q_start;
    uint32_t                  kv_head;
    uint32_t                  ib3;
    size_t                    n_rows_g;
    size_t                    rows_per_t;
} fa_o_store_args_t;

MD_HOTZ
static void fa_o_store_thread_f32(unsigned int n, unsigned int i, void * data) {
    fa_o_store_args_t *     args  = (fa_o_store_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const size_t n_rows_g = args->n_rows_g;
    const size_t G        = factx->G;
    const size_t DV       = factx->DV;

    const size_t rows_per_t = args->rows_per_t;
    const size_t start      = (size_t) i * rows_per_t;
    const size_t end        = hex_smin(start + rows_per_t, n_rows_g);

    if (start >= n_rows_g) {
        return;
    }

    struct htp_thread_trace * tr = &factx->octx->ctx->trace[i];
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) (args->q_start * G + start));

    const struct htp_tensor * dst        = args->dst;
    const __fp16 *            o_tile_src = args->o_tile_src;
    const uint32_t            q_start    = args->q_start;
    const uint32_t            kv_head    = args->kv_head;
    const uint32_t            ib3        = args->ib3;

    const size_t DV_pad = factx->DV_pad;

    size_t q_idx = fastdiv(start, &factx->div_G);
    size_t h_idx = fastmodulo(start, G, &factx->div_G);

    for (size_t r = start; r < end; ++r) {
        float * out = (float *) ((uint8_t *) dst->data + (kv_head * G + h_idx) * dst->nb[1] +
                                 (q_start + q_idx) * dst->nb[2] + ib3 * dst->nb[3]);

        size_t         r0            = r / HMX_FP16_TILE_N_ROWS;
        size_t         r1            = r % HMX_FP16_TILE_N_ROWS;
        const __fp16 * tile_row_base = o_tile_src + r0 * HMX_FP16_TILE_N_ROWS * DV_pad;

        for (uint32_t d = 0; d < DV / 32; ++d) {
            const HVX_Vector * in_tile = (const HVX_Vector *) (tile_row_base + d * HMX_FP16_TILE_N_ELMS);
            HVX_VectorPair     vp      = hvx_vec_f16_to_f32_shuff(in_tile[r1 / 2]);
            if (r1 % 2 == 0) {
                *(HVX_UVector *) (out + d * 32) = Q6_V_lo_W(vp);
            } else {
                *(HVX_UVector *) (out + d * 32) = Q6_V_hi_W(vp);
            }
        }
        // Ragged tail: DV not a multiple of 32 (e.g. 72 -> last 8 lanes). Partial vector-write
        // for the remaining (DV % 32) floats.
        const uint32_t d_tail = DV / 32;
        const uint32_t rem    = DV - d_tail * 32;
        if (rem) {
            const HVX_Vector * in_tile = (const HVX_Vector *) (tile_row_base + d_tail * HMX_FP16_TILE_N_ELMS);
            HVX_VectorPair     vp      = hvx_vec_f16_to_f32_shuff(in_tile[r1 / 2]);
            HVX_Vector         vd      = (r1 % 2 == 0) ? Q6_V_lo_W(vp) : Q6_V_hi_W(vp);
            hvx_vec_store_u((void *) (out + d_tail * 32), rem * sizeof(float), vd);
        }

        h_idx++;
        if (h_idx == G) {
            h_idx = 0;
            q_idx++;
        }
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) (args->q_start * G + start));
}

static void fa_o_store_thread_f16(unsigned int n, unsigned int i, void * data) {
    fa_o_store_args_t *     args  = (fa_o_store_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const size_t n_rows_g   = args->n_rows_g;
    const size_t rows_per_t = args->rows_per_t;
    const size_t G          = factx->G;
    const size_t DV         = factx->DV;
    const size_t start      = (size_t) i * rows_per_t;
    const size_t end        = hex_smin(start + rows_per_t, n_rows_g);

    if (start >= n_rows_g) {
        return;
    }

    struct htp_thread_trace * tr = &factx->octx->ctx->trace[i];
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) (args->q_start * G + start));

    const struct htp_tensor * dst        = args->dst;
    const __fp16 *            o_tile_src = args->o_tile_src;
    const uint32_t            q_start    = args->q_start;
    const uint32_t            kv_head    = args->kv_head;
    const uint32_t            ib3        = args->ib3;

    // O-tiles use the padded head dim (DV_pad); dst holds the real DV lanes.
    const size_t DV_pad = factx->DV_pad;

    size_t q_idx = fastdiv(start, &factx->div_G);
    size_t h_idx = fastmodulo(start, G, &factx->div_G);

    for (size_t r = start; r < end; ++r) {
        __fp16 * out = (__fp16 *) ((uint8_t *) dst->data + (kv_head * G + h_idx) * dst->nb[1] +
                                   (q_start + q_idx) * dst->nb[2] + ib3 * dst->nb[3]);

        size_t         r0            = r / HMX_FP16_TILE_N_ROWS;
        size_t         r1            = r % HMX_FP16_TILE_N_ROWS;
        const __fp16 * tile_row_base = o_tile_src + r0 * HMX_FP16_TILE_N_ROWS * DV_pad;

        for (uint32_t d = 0; d < DV / 64; ++d) {
            const __fp16 *     in_dtile = tile_row_base + d * HMX_FP16_TILE_N_ELMS * 2;
            const HVX_Vector * pv_in0   = ((const HVX_Vector *) in_dtile) + r1 / 2;
            const HVX_Vector * pv_in1   = pv_in0 + 16;
            HVX_VectorPair     vp       = Q6_W_vdeal_VVR(*pv_in1, *pv_in0, -2);
            if (r1 % 2 == 0) {
                *(HVX_UVector *) (out + d * 64) = Q6_V_lo_W(vp);
            } else {
                *(HVX_UVector *) (out + d * 64) = Q6_V_hi_W(vp);
            }
        }
        // Ragged tail when DV is not a multiple of 64.
        const uint32_t d_tail = DV / 64;
        const uint32_t rem    = DV - d_tail * 64;
        if (rem) {
            const __fp16 *     in_dtile = tile_row_base + d_tail * HMX_FP16_TILE_N_ELMS * 2;
            const HVX_Vector * pv_in0   = ((const HVX_Vector *) in_dtile) + r1 / 2;
            const HVX_Vector * pv_in1   = pv_in0 + 16;
            HVX_VectorPair     vp       = Q6_W_vdeal_VVR(*pv_in1, *pv_in0, -2);
            HVX_Vector         vd       = (r1 % 2 == 0) ? Q6_V_lo_W(vp) : Q6_V_hi_W(vp);
            hvx_vec_store_u((void *) (out + d_tail * 64), rem * sizeof(__fp16), vd);
        }

        h_idx++;
        if (h_idx == G) {
            h_idx = 0;
            q_idx++;
        }
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) (args->q_start * G + start));
}

static void fa_phase_o_store(struct hmx_fa_context *   factx,
                             const struct htp_tensor * dst,
                             const __fp16 *            o_tile_src,
                             uint32_t                  q_start,
                             uint32_t                  kv_head,
                             uint32_t                  ib3,
                             size_t                    n_rows_g) {
    work_queue_t wp = factx->octx->ctx->work_queue;
    uint32_t n = 1;
    if (factx->n_threads > 1 && n_rows_g >= (size_t) (factx->n_threads * 2)) {
        n = factx->n_threads;
    }
    size_t rows_per_t = hmx_ceil_div(n_rows_g, n);
    fa_o_store_args_t args = { factx, dst, o_tile_src, q_start, kv_head, ib3, n_rows_g, rows_per_t };
    worker_callback_t store_fn = factx->is_dst_fp32 ? fa_o_store_thread_f32 : fa_o_store_thread_f16;
    if (n > 1) {
        md_fph_run(wp, store_fn, &args, n, 3);
    } else {
        store_fn(1, 0, &args);
    }
}

typedef struct {
    struct hmx_fa_context *   factx;
    size_t                    buf_idx;
    size_t                    kv_rows;
    size_t                    n_rows_g;
    size_t                    n_col_tiles;
    size_t                    n_tiles_per_bc;
    size_t                    n_row_tiles;
    size_t                    n_row_tiles_g_br;
    uint32_t                  Bc;
    uint32_t                  G;
    uint32_t                  kv_head;
    uint32_t                  kv_start;
    uint32_t                  q_start;
    uint32_t                  ib3;
    bool                      has_alibi;  // true when max_bias != 0 (need slope * mask + add)
    __fp16 *                  slopes;
    const struct htp_tensor * mask;
    const __fp16 *            mask_vtcm;             // VTCM mask buffer base (NULL = DDR fallback)
    size_t                    mask_vtcm_row_stride;  // elements (__fp16) per row in VTCM mask buffer
    struct fastdiv_values     thread_div;
} fa_softmax_args_t;

MD_HOTZ
static inline void fa_softmax_impl(
    unsigned int n, unsigned int i, void * data,
    const bool has_mask,
    const bool mask_broadcast,
    const bool is_g1,
    const bool has_alibi,
    const bool has_softcap
) {
    fa_softmax_args_t *     args  = (fa_softmax_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const size_t n_rows_g       = args->n_rows_g;
    const size_t kv_rows        = args->kv_rows;
    const size_t Bc             = args->Bc;
    const size_t G              = args->G;
    const size_t n_tiles_per_bc = args->n_tiles_per_bc;
    const size_t n_row_vec_cnt  = hmx_ceil_div(n_rows_g, 64);
    const uint32_t im3          = has_mask ? fastmodulo(args->ib3, args->mask->ne[3], &factx->src3_div3) : 0;

    size_t vec_start = 0;
    size_t vec_end   = n_row_vec_cnt;
    if (n > 1) {
        const size_t vecs_per_t = fastdiv(n_row_vec_cnt + n - 1, &args->thread_div);
        vec_start = i * vecs_per_t;
        vec_end   = hex_smin(vec_start + vecs_per_t, n_row_vec_cnt);
    }

    if (vec_start >= n_row_vec_cnt) {
        return;
    }

    struct htp_thread_trace * tr = &factx->octx->ctx->trace[i];
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_FA_SFM, (uint16_t) (args->q_start * G + vec_start * 64));

    // Per-thread row scratch: thread i uses bufs at offset i * 2 * stride
    const size_t row_buf_stride = factx->row_buf_stride;
    HVX_Vector * my_row_buf0    = factx->vtcm_row_bufs + i * 2 * row_buf_stride;
    HVX_Vector * my_row_buf1    = my_row_buf0 + row_buf_stride;

    const HVX_Vector v_neg_inf = Q6_Vh_vsplat_R(0xfbff);

    for (size_t r_vec_idx = vec_start; r_vec_idx < vec_end; ++r_vec_idx) {
        HVX_Vector rowmax_acc_v = v_neg_inf;
        HVX_Vector rowsum_acc_v = Q6_V_vzero();
        HVX_Vector m_prev_v0    = factx->vtcm_m_vec[r_vec_idx * 2 + 0];
        HVX_Vector m_prev_v1    = factx->vtcm_m_vec[r_vec_idx * 2 + 1];

        HVX_Vector v_slopes = Q6_V_vzero();
        if (has_alibi) {
            v_slopes = hvx_vmem(args->slopes + r_vec_idx * 64);
        }

        for (uint32_t r_vec_off = 0; r_vec_off < 64; r_vec_off += 2) {
            uint32_t r = r_vec_idx * 64 + r_vec_off;
            if (r >= hex_align_up(n_rows_g, 2)) {
                break;
            }

            uint32_t r0 = r / HMX_FP16_TILE_N_ROWS;
            uint32_t r1 = r % HMX_FP16_TILE_N_ROWS;

            const __fp16 * s_ld_base = factx->vtcm_s_tiles[args->buf_idx] + r0 * HMX_FP16_TILE_N_ROWS * Bc;
            __fp16 *       p_st_base = factx->vtcm_p_tiles[args->buf_idx] + r0 * HMX_FP16_TILE_N_ROWS * Bc;

            // Decode 2 rows from S tiles into per-thread row buffers
            if (has_softcap) {
                const HVX_Vector v_cap = hvx_vec_splat_f16(factx->logit_softcap);
                for (size_t c = 0; c < kv_rows; c += 64) {
                    size_t             ci       = c / 64;
                    const __fp16 *     in_dtile = s_ld_base + ci * HMX_FP16_TILE_N_ELMS * 2;
                    const HVX_Vector * pv_s_in0 = ((const HVX_Vector *) in_dtile) + r1 / 2;
                    const HVX_Vector * pv_s_in1 = pv_s_in0 + 16;

                    HVX_VectorPair vp_s_drow = Q6_W_vdeal_VVR(*pv_s_in1, *pv_s_in0, -2);
                    HVX_Vector     v_s_row0  = Q6_V_lo_W(vp_s_drow);
                    HVX_Vector     v_s_row1  = Q6_V_hi_W(vp_s_drow);

                    HVX_Vector t0   = hvx_vec_tanh_f16(v_s_row0);
                    my_row_buf0[ci] = hvx_vec_mul_f16_f16(t0, v_cap);

                    HVX_Vector t1   = hvx_vec_tanh_f16(v_s_row1);
                    my_row_buf1[ci] = hvx_vec_mul_f16_f16(t1, v_cap);
                }
            } else {
                size_t c = 0;
                for (; c + 64 < kv_rows; c += 128) {
                    size_t             ci0       = c / 64;
                    size_t             ci1       = ci0 + 1;
                    const __fp16 *     in_dtile0 = s_ld_base + ci0 * HMX_FP16_TILE_N_ELMS * 2;
                    const __fp16 *     in_dtile1 = s_ld_base + ci1 * HMX_FP16_TILE_N_ELMS * 2;
                    const HVX_Vector * pv_s_in0_0 = ((const HVX_Vector *) in_dtile0) + r1 / 2;
                    const HVX_Vector * pv_s_in1_0 = pv_s_in0_0 + 16;
                    const HVX_Vector * pv_s_in0_1 = ((const HVX_Vector *) in_dtile1) + r1 / 2;
                    const HVX_Vector * pv_s_in1_1 = pv_s_in0_1 + 16;

                    HVX_VectorPair vp_s_drow0 = Q6_W_vdeal_VVR(*pv_s_in1_0, *pv_s_in0_0, -2);
                    my_row_buf0[ci0]          = Q6_V_lo_W(vp_s_drow0);
                    my_row_buf1[ci0]          = Q6_V_hi_W(vp_s_drow0);

                    HVX_VectorPair vp_s_drow1 = Q6_W_vdeal_VVR(*pv_s_in1_1, *pv_s_in0_1, -2);
                    my_row_buf0[ci1]          = Q6_V_lo_W(vp_s_drow1);
                    my_row_buf1[ci1]          = Q6_V_hi_W(vp_s_drow1);
                }
                for (; c < kv_rows; c += 64) {
                    size_t             ci       = c / 64;
                    const __fp16 *     in_dtile = s_ld_base + ci * HMX_FP16_TILE_N_ELMS * 2;
                    const HVX_Vector * pv_s_in0 = ((const HVX_Vector *) in_dtile) + r1 / 2;
                    const HVX_Vector * pv_s_in1 = pv_s_in0 + 16;

                    HVX_VectorPair vp_s_drow = Q6_W_vdeal_VVR(*pv_s_in1, *pv_s_in0, -2);
                    my_row_buf0[ci]          = Q6_V_lo_W(vp_s_drow);
                    my_row_buf1[ci]          = Q6_V_hi_W(vp_s_drow);
                }
            }

            // Apply mask & compute rowmax(S)
            HVX_Vector v_slope0 = Q6_V_vzero();
            HVX_Vector v_slope1 = Q6_V_vzero();
            if (has_alibi) {
                v_slope0 = hvx_vec_repl_f16(Q6_V_vror_VR(v_slopes, r_vec_off * 2));
                v_slope1 = (r + 1 < n_rows_g) ? hvx_vec_repl_f16(Q6_V_vror_VR(v_slopes, (r_vec_off + 1) * 2)) : Q6_V_vzero();
            }

            const HVX_Vector v_threshold = Q6_Vh_vsplat_R(0xcc00);  // fp16 -16.0

            HVX_Vector v_s_rowmax0 = v_neg_inf;
            HVX_Vector v_s_rowmax1 = v_neg_inf;
            if (has_mask) {
                for (size_t c = 0; c < kv_rows; c += 64) {
                    size_t         ci          = c / 64;
                    const size_t   ne          = hex_smin(kv_rows - c, 64);
                    HVX_VectorPred q_tail_keep = Q6_Q_vsetq2_R(ne * sizeof(__fp16));

                    HVX_Vector v_mask0, v_mask1;

                    if (mask_broadcast) {
                        if (is_g1) {
                            const size_t qi0 = r + 0;
                            v_mask0 = *(const HVX_Vector *) (args->mask_vtcm + qi0 * args->mask_vtcm_row_stride + c);
                            v_mask1 = v_neg_inf;
                            if (r + 1 < n_rows_g) {
                                const size_t qi1 = r + 1;
                                v_mask1 = *(const HVX_Vector *) (args->mask_vtcm + qi1 * args->mask_vtcm_row_stride + c);
                            }
                        } else {
                            const size_t qi0 = fastdiv(r + 0, &factx->div_G);
                            v_mask0 = *(const HVX_Vector *) (args->mask_vtcm + qi0 * args->mask_vtcm_row_stride + c);
                            v_mask1 = v_neg_inf;
                            if (r + 1 < n_rows_g) {
                                const size_t qi1 = fastdiv(r + 1, &factx->div_G);
                                if (qi1 == qi0) {
                                    v_mask1 = v_mask0;
                                } else {
                                    v_mask1 = *(const HVX_Vector *) (args->mask_vtcm + qi1 * args->mask_vtcm_row_stride + c);
                                }
                            }
                        }
                    } else {
                        // Head-dependent mask: pre-interleaved per row r.
                        const size_t r0 = r + 0;
                        v_mask0 = *(const HVX_Vector *) (args->mask_vtcm + r0 * args->mask_vtcm_row_stride + c);
                        v_mask1 = v_neg_inf;
                        if (r + 1 < n_rows_g) {
                            const size_t r1 = r + 1;
                            v_mask1 = *(const HVX_Vector *) (args->mask_vtcm + r1 * args->mask_vtcm_row_stride + c);
                        }
                    }

                    // Threshold: mask values below -16.0 are treated as -inf (causal mask).
                    HVX_VectorPred q_keep0 = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(v_mask0, v_threshold), q_tail_keep);
                    HVX_VectorPred q_keep1 = Q6_Q_and_QQ(Q6_Q_vcmp_gt_VhfVhf(v_mask1, v_threshold), q_tail_keep);

                    // Scale mask values by log2(e) for base-2 calculations
                    const HVX_Vector v_log2e = hvx_vec_splat_f16(EXP_LOG2E_F);
                    HVX_Vector v_mask0_scaled = hvx_vec_mul_f16_f16(v_mask0, v_log2e);
                    HVX_Vector v_mask1_scaled = hvx_vec_mul_f16_f16(v_mask1, v_log2e);

                    if (has_alibi) {
                        HVX_Vector v_sm0 = hvx_vec_mul_f16_f16(v_mask0_scaled, v_slope0);
                        HVX_Vector v_sm1 = hvx_vec_mul_f16_f16(v_mask1_scaled, v_slope1);
                        my_row_buf0[ci]  = Q6_V_vmux_QVV(q_keep0, hvx_vec_add_f16_f16(my_row_buf0[ci], v_sm0), v_neg_inf);
                        my_row_buf1[ci]  = Q6_V_vmux_QVV(q_keep1, hvx_vec_add_f16_f16(my_row_buf1[ci], v_sm1), v_neg_inf);
                    } else {
                        my_row_buf0[ci] = Q6_V_vmux_QVV(q_keep0, hvx_vec_add_f16_f16(my_row_buf0[ci], v_mask0_scaled), v_neg_inf);
                        my_row_buf1[ci] = Q6_V_vmux_QVV(q_keep1, hvx_vec_add_f16_f16(my_row_buf1[ci], v_mask1_scaled), v_neg_inf);
                    }

                    v_s_rowmax0 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax0, my_row_buf0[ci]);
                    v_s_rowmax1 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax1, my_row_buf1[ci]);
                }
            } else {
                size_t c = 0;
                for (; c + 64 < kv_rows; c += 128) {
                    size_t ci0 = c / 64;
                    size_t ci1 = ci0 + 1;
                    v_s_rowmax0 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax0, my_row_buf0[ci0]);
                    v_s_rowmax1 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax1, my_row_buf1[ci0]);
                    v_s_rowmax0 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax0, my_row_buf0[ci1]);
                    v_s_rowmax1 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax1, my_row_buf1[ci1]);
                }
                for (; c < kv_rows; c += 64) {
                    size_t         ci          = c / 64;
                    const size_t   ne          = hex_smin(kv_rows - c, 64);
                    HVX_VectorPred q_tail_keep = Q6_Q_vsetq2_R(ne * sizeof(__fp16));
                    if (ne < 64) {
                        my_row_buf0[ci] = Q6_V_vmux_QVV(q_tail_keep, my_row_buf0[ci], v_neg_inf);
                        my_row_buf1[ci] = Q6_V_vmux_QVV(q_tail_keep, my_row_buf1[ci], v_neg_inf);
                    }
                    v_s_rowmax0 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax0, my_row_buf0[ci]);
                    v_s_rowmax1 = Q6_Vhf_vmax_VhfVhf(v_s_rowmax1, my_row_buf1[ci]);
                }
            }

            v_s_rowmax0 = hvx_vec_reduce_max_f16(v_s_rowmax0);
            v_s_rowmax1 = hvx_vec_reduce_max_f16(v_s_rowmax1);

            // Splat m_prev[r], m_prev[r+1] from the float per-row accumulators and convert to fp16 vectors
            HVX_Vector v_m_prev0, v_m_prev1;
            if (r_vec_off < 32) {
                HVX_Vector v0 = hvx_vec_repl_f32(Q6_V_vror_VR(m_prev_v0, r_vec_off * 4));
                v_m_prev0 = hvx_vec_f32_to_f16(v0, v0);
                if (r + 1 < n_rows_g) {
                    HVX_Vector v1 = hvx_vec_repl_f32(Q6_V_vror_VR(m_prev_v0, (r_vec_off + 1) * 4));
                    v_m_prev1 = hvx_vec_f32_to_f16(v1, v1);
                } else {
                    v_m_prev1 = Q6_V_vzero();
                }
            } else {
                HVX_Vector v0 = hvx_vec_repl_f32(Q6_V_vror_VR(m_prev_v1, (r_vec_off - 32) * 4));
                v_m_prev0 = hvx_vec_f32_to_f16(v0, v0);
                if (r + 1 < n_rows_g) {
                    HVX_Vector v1 = hvx_vec_repl_f32(Q6_V_vror_VR(m_prev_v1, (r_vec_off + 1 - 32) * 4));
                    v_m_prev1 = hvx_vec_f32_to_f16(v1, v1);
                } else {
                    v_m_prev1 = Q6_V_vzero();
                }
            }

            HVX_Vector v_dup_m0 = Q6_Vhf_vmax_VhfVhf(v_m_prev0, v_s_rowmax0);
            HVX_Vector v_dup_m1 = Q6_Vhf_vmax_VhfVhf(v_m_prev1, v_s_rowmax1);

            // Insert row r, r+1 rowmax into rowmax_acc_v
            {
                HVX_VectorPred p_start = Q6_Q_vsetq_R(r_vec_off * 2);
                HVX_VectorPred p_mid   = Q6_Q_vsetq_R((r_vec_off + 1) * 2);
                HVX_VectorPred p_end   = Q6_Q_vsetq2_R((r_vec_off + 2) * 2);
                HVX_VectorPred p_lane0 = Q6_Q_and_QQn(p_mid, p_start);
                HVX_VectorPred p_lane1 = Q6_Q_and_QQn(p_end, p_mid);
                rowmax_acc_v           = Q6_V_vmux_QVV(p_lane0, v_dup_m0, rowmax_acc_v);
                rowmax_acc_v           = Q6_V_vmux_QVV(p_lane1, v_dup_m1, rowmax_acc_v);
            }

            // Compute P = exp(S - m_new)
            const HVX_Vector v_zero      = Q6_V_vzero();
            HVX_Vector       v_p_rowsum0 = v_zero;
            HVX_Vector       v_p_rowsum1 = v_zero;

            size_t c = 0;
            for (; c + 64 < kv_rows; c += 128) {
                size_t     ci0          = c / 64;
                size_t     ci1          = ci0 + 1;

                HVX_Vector v_s_minus_m0_0 = Q6_Vqf16_vsub_VhfVhf(my_row_buf0[ci0], v_dup_m0);
                HVX_Vector v_s_minus_m1_0 = Q6_Vqf16_vsub_VhfVhf(my_row_buf1[ci0], v_dup_m1);
                HVX_Vector v_s_minus_m0_1 = Q6_Vqf16_vsub_VhfVhf(my_row_buf0[ci1], v_dup_m0);
                HVX_Vector v_s_minus_m1_1 = Q6_Vqf16_vsub_VhfVhf(my_row_buf1[ci1], v_dup_m1);

                HVX_Vector v_p_row0_hf_0  = hvx_vec_exp2_f16(Q6_Vhf_equals_Vqf16(v_s_minus_m0_0));
                HVX_Vector v_p_row1_hf_0  = hvx_vec_exp2_f16(Q6_Vhf_equals_Vqf16(v_s_minus_m1_0));
                HVX_Vector v_p_row0_hf_1  = hvx_vec_exp2_f16(Q6_Vhf_equals_Vqf16(v_s_minus_m0_1));
                HVX_Vector v_p_row1_hf_1  = hvx_vec_exp2_f16(Q6_Vhf_equals_Vqf16(v_s_minus_m1_1));

                __fp16 *     out_dtile0  = p_st_base + ci0 * HMX_FP16_TILE_N_ELMS * 2;
                __fp16 *     out_dtile1  = p_st_base + ci1 * HMX_FP16_TILE_N_ELMS * 2;
                HVX_Vector * pv_p_out0_0  = ((HVX_Vector *) out_dtile0) + r1 / 2;
                HVX_Vector * pv_p_out1_0  = pv_p_out0_0 + 16;
                HVX_Vector * pv_p_out0_1  = ((HVX_Vector *) out_dtile1) + r1 / 2;
                HVX_Vector * pv_p_out1_1  = pv_p_out0_1 + 16;

                HVX_VectorPair vp_p_dual0 = Q6_W_vshuff_VVR(v_p_row1_hf_0, v_p_row0_hf_0, -2);
                *pv_p_out0_0               = Q6_V_lo_W(vp_p_dual0);
                *pv_p_out1_0               = Q6_V_hi_W(vp_p_dual0);

                HVX_VectorPair vp_p_dual1 = Q6_W_vshuff_VVR(v_p_row1_hf_1, v_p_row0_hf_1, -2);
                *pv_p_out0_1               = Q6_V_lo_W(vp_p_dual1);
                *pv_p_out1_1               = Q6_V_hi_W(vp_p_dual1);

                HVX_VectorPair vp_p0_0 = hvx_vec_f16_to_f32_shuff(v_p_row0_hf_0);
                HVX_VectorPair vp_p1_0 = hvx_vec_f16_to_f32_shuff(v_p_row1_hf_0);
                HVX_VectorPair vp_p0_1 = hvx_vec_f16_to_f32_shuff(v_p_row0_hf_1);
                HVX_VectorPair vp_p1_1 = hvx_vec_f16_to_f32_shuff(v_p_row1_hf_1);

                v_p_rowsum0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_p_rowsum0, Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(vp_p0_0), Q6_V_hi_W(vp_p0_0)));
                v_p_rowsum0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_p_rowsum0, Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(vp_p0_1), Q6_V_hi_W(vp_p0_1)));
                v_p_rowsum1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_p_rowsum1, Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(vp_p1_0), Q6_V_hi_W(vp_p1_0)));
                v_p_rowsum1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_p_rowsum1, Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(vp_p1_1), Q6_V_hi_W(vp_p1_1)));
            }
            for (size_t c_rem = c; c_rem < kv_rows; c_rem += 64) {
                size_t     ci           = c_rem / 64;
                HVX_Vector v_s_minus_m0 = Q6_Vqf16_vsub_VhfVhf(my_row_buf0[ci], v_dup_m0);
                HVX_Vector v_s_minus_m1 = Q6_Vqf16_vsub_VhfVhf(my_row_buf1[ci], v_dup_m1);

                HVX_Vector v_p_row0_hf  = hvx_vec_exp2_f16(Q6_Vhf_equals_Vqf16(v_s_minus_m0));
                HVX_Vector v_p_row1_hf  = hvx_vec_exp2_f16(Q6_Vhf_equals_Vqf16(v_s_minus_m1));
                __fp16 *     out_dtile  = p_st_base + ci * HMX_FP16_TILE_N_ELMS * 2;
                HVX_Vector * pv_p_out0  = ((HVX_Vector *) out_dtile) + r1 / 2;
                HVX_Vector * pv_p_out1  = pv_p_out0 + 16;

                HVX_VectorPair vp_p_dual = Q6_W_vshuff_VVR(v_p_row1_hf, v_p_row0_hf, -2);
                *pv_p_out0               = Q6_V_lo_W(vp_p_dual);
                *pv_p_out1               = Q6_V_hi_W(vp_p_dual);

                HVX_VectorPair vp_p0 = hvx_vec_f16_to_f32_shuff(v_p_row0_hf);
                HVX_VectorPair vp_p1 = hvx_vec_f16_to_f32_shuff(v_p_row1_hf);

                v_p_rowsum0 = Q6_Vqf32_vadd_Vqf32Vqf32(v_p_rowsum0, Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(vp_p0), Q6_V_hi_W(vp_p0)));
                v_p_rowsum1 = Q6_Vqf32_vadd_Vqf32Vqf32(v_p_rowsum1, Q6_Vqf32_vadd_VsfVsf(Q6_V_lo_W(vp_p1), Q6_V_hi_W(vp_p1)));
            }

            HVX_Vector rowsum0_sf = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(v_p_rowsum0));
            HVX_Vector rowsum1_sf = hvx_vec_reduce_sum_f32(Q6_Vsf_equals_Vqf32(v_p_rowsum1));
            {
                HVX_Vector rv0_v = hvx_vec_f32_to_f16(rowsum0_sf, rowsum0_sf);
                HVX_Vector rv1_v = hvx_vec_f32_to_f16(rowsum1_sf, rowsum1_sf);

                HVX_VectorPred p_start = Q6_Q_vsetq_R(r_vec_off * 2);
                HVX_VectorPred p_mid   = Q6_Q_vsetq_R((r_vec_off + 1) * 2);
                HVX_VectorPred p_end   = Q6_Q_vsetq2_R((r_vec_off + 2) * 2);
                HVX_VectorPred p_lane0 = Q6_Q_and_QQn(p_mid, p_start);
                HVX_VectorPred p_lane1 = Q6_Q_and_QQn(p_end, p_mid);
                rowsum_acc_v           = Q6_V_vmux_QVV(p_lane0, rv0_v, rowsum_acc_v);
                rowsum_acc_v           = Q6_V_vmux_QVV(p_lane1, rv1_v, rowsum_acc_v);
            }
        }

        // Inline fa_ml_update_and_build_d for this vector (lock-free and in parallel)
        HVX_VectorPair rowmax_acc_pair    = hvx_vec_f16_to_f32(rowmax_acc_v);
        HVX_Vector     v_rowmax_acc_f32_0 = Q6_V_lo_W(rowmax_acc_pair);
        HVX_Vector     v_rowmax_acc_f32_1 = Q6_V_hi_W(rowmax_acc_pair);

        HVX_Vector v_m_curr0 = Q6_Vsf_vmax_VsfVsf(m_prev_v0, v_rowmax_acc_f32_0);
        HVX_Vector v_m_curr1 = Q6_Vsf_vmax_VsfVsf(m_prev_v1, v_rowmax_acc_f32_1);

        HVX_Vector v_m_diff0 = HVX_OP_SUB_F32(m_prev_v0, v_m_curr0);
        HVX_Vector v_m_diff1 = HVX_OP_SUB_F32(m_prev_v1, v_m_curr1);

        HVX_Vector v_m_diff_f16   = hvx_vec_f32_to_f16(v_m_diff0, v_m_diff1);
        HVX_Vector exp_m_diff_f16 = hvx_vec_exp2_f16(v_m_diff_f16);

        HVX_VectorPair exp_m_diff_pair = hvx_vec_f16_to_f32(exp_m_diff_f16);
        HVX_Vector exp_m_diff0 = Q6_V_lo_W(exp_m_diff_pair);
        HVX_Vector exp_m_diff1 = Q6_V_hi_W(exp_m_diff_pair);

        HVX_VectorPair rowsum_acc_pair = hvx_vec_f16_to_f32(rowsum_acc_v);
        HVX_Vector     v_rowsum_acc_f32_0 = Q6_V_lo_W(rowsum_acc_pair);
        HVX_Vector     v_rowsum_acc_f32_1 = Q6_V_hi_W(rowsum_acc_pair);

        HVX_Vector v_l_curr0;
        HVX_Vector v_l_curr1;
        if (args->kv_start == 0 && factx->sinks != NULL) {
            // First KV block with sinks: m_prev holds the seeded sink value (not -inf),
            // so exp_m_diff = exp2(sink - m_curr) is the sink's contribution to the
            // denominator. l_prev is 0 here, so add exp_m_diff directly instead of
            // multiplying the (uninitialized) l_prev term.
            v_l_curr0 = HVX_OP_ADD_F32(exp_m_diff0, v_rowsum_acc_f32_0);
            v_l_curr1 = HVX_OP_ADD_F32(exp_m_diff1, v_rowsum_acc_f32_1);
        } else {
            HVX_Vector l_prev_v0 = factx->vtcm_l_vec[r_vec_idx * 2 + 0];
            HVX_Vector l_prev_v1 = factx->vtcm_l_vec[r_vec_idx * 2 + 1];
            v_l_curr0 = HVX_OP_ADD_F32(HVX_OP_MUL_F32(l_prev_v0, exp_m_diff0), v_rowsum_acc_f32_0);
            v_l_curr1 = HVX_OP_ADD_F32(HVX_OP_MUL_F32(l_prev_v1, exp_m_diff1), v_rowsum_acc_f32_1);
        }

        factx->vtcm_m_vec[r_vec_idx * 2 + 0] = v_m_curr0;
        factx->vtcm_m_vec[r_vec_idx * 2 + 1] = v_m_curr1;
        factx->vtcm_l_vec[r_vec_idx * 2 + 0] = v_l_curr0;
        factx->vtcm_l_vec[r_vec_idx * 2 + 1] = v_l_curr1;

        // Build diagonal tile D = diag(exp(m_diff))
        const HVX_Vector     v_offsets = *(const HVX_Vector *) d_tile_scatter_offsets;
        const HVX_VectorPred q_32_mask = Q6_Q_vsetq_R(32 * sizeof(__fp16));
        HVX_Vector           v_exp_m_diff = exp_m_diff_f16;

        __fp16 * const d_tiles_out = factx->vtcm_d_tiles[args->buf_idx];

        size_t t0 = r_vec_idx * 2;
        if (t0 < args->n_row_tiles) {
            const HVX_Vector v_content = v_exp_m_diff;
            __fp16 *         out_base  = d_tiles_out + t0 * HMX_FP16_TILE_N_ELMS;
            Q6_vscatter_QRMVhV(q_32_mask, (size_t) out_base, HMX_FP16_TILE_SIZE - 1, v_offsets, v_content);
        }

        size_t t1 = r_vec_idx * 2 + 1;
        if (t1 < args->n_row_tiles) {
            const HVX_Vector v_content = Q6_V_vror_VR(v_exp_m_diff, 64);
            __fp16 *         out_base  = d_tiles_out + t1 * HMX_FP16_TILE_N_ELMS;
            Q6_vscatter_QRMVhV(q_32_mask, (size_t) out_base, HMX_FP16_TILE_SIZE - 1, v_offsets, v_content);
        }
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_FA_SFM, (uint16_t) (args->q_start * G + vec_start * 64));
}

static void fa_softmax_thread_nomask(unsigned int n, unsigned int i, void * data) {
    fa_softmax_impl(n, i, data,
                    /*has_mask=*/false,
                    /*mask_broadcast=*/false,
                    /*is_g1=*/false,
                    /*has_alibi=*/false,
                    /*has_softcap=*/false);
}

static void fa_softmax_thread_mask_broadcast_g1(unsigned int n, unsigned int i, void * data) {
    fa_softmax_impl(n, i, data,
                    /*has_mask=*/true,
                    /*mask_broadcast=*/true,
                    /*is_g1=*/true,
                    /*has_alibi=*/false,
                    /*has_softcap=*/false);
}

static void fa_softmax_thread_mask_broadcast_gn(unsigned int n, unsigned int i, void * data) {
    fa_softmax_impl(n, i, data,
                    /*has_mask=*/true,
                    /*mask_broadcast=*/true,
                    /*is_g1=*/false,
                    /*has_alibi=*/false,
                    /*has_softcap=*/false);
}

static void fa_softmax_thread(unsigned int n, unsigned int i, void * data) {
    fa_softmax_args_t *     args  = (fa_softmax_args_t *) data;
    struct hmx_fa_context * factx = args->factx;

    const bool has_mask       = (args->mask != NULL);
    const bool mask_broadcast = factx->mask_broadcast;
    const bool is_g1          = (args->G == 1);
    const bool has_alibi      = args->has_alibi;
    const bool has_softcap    = factx->has_softcap;

    fa_softmax_impl(n, i, data, has_mask, mask_broadcast, is_g1, has_alibi, has_softcap);
}

static __attribute__((noinline)) void fa_build_d_diag_inv_l(struct hmx_fa_context * factx,
                                                            size_t                  n_row_tiles,
                                                            size_t                  n_row_tiles_g_br) {
    const HVX_Vector     v_offsets = *(const HVX_Vector *) d_tile_scatter_offsets;
    const HVX_VectorPred q_32_mask = Q6_Q_vsetq_R(32 * sizeof(__fp16));
    const HVX_Vector     one       = hvx_vec_splat_f32(1.0f);

    HVX_Vector v_content = Q6_V_vzero();
    for (size_t i = 0; i < n_row_tiles; ++i) {
        if ((i % 2) == 0) {
            HVX_Vector inv_lo = HVX_OP_MUL_F32(one, hvx_vec_inverse_f32(factx->vtcm_l_vec[i]));
            HVX_Vector inv_hi = (i + 1 < n_row_tiles) ? HVX_OP_MUL_F32(one, hvx_vec_inverse_f32(factx->vtcm_l_vec[i + 1])) : Q6_V_vzero();
            v_content = hvx_vec_f32_to_f16(inv_lo, inv_hi);
        } else {
            v_content = Q6_V_vror_VR(v_content, 64);
        }

        __fp16 * out_base = factx->vtcm_d_inv_l + i * HMX_FP16_TILE_N_ELMS;
        Q6_vscatter_QRMVhV(q_32_mask, (size_t) out_base, HMX_FP16_TILE_SIZE - 1, v_offsets, v_content);
    }
}

static void fa_phase_softmax_and_build_d(struct hmx_fa_context * factx,
                                         fa_softmax_args_t *     sargs,
                                         size_t                  n_row_tiles,
                                         size_t                  n_row_tiles_g_br) {
    work_queue_t wp = factx->octx->ctx->work_queue;
    const size_t n_row_vec_cnt = hmx_ceil_div(sargs->n_rows_g, 64);

    worker_callback_t softmax_fn = fa_softmax_thread;
    if (sargs->mask == NULL && !factx->has_softcap && !sargs->has_alibi) {
        softmax_fn = fa_softmax_thread_nomask;
    } else if (sargs->mask != NULL && factx->mask_broadcast && !factx->has_softcap && !sargs->has_alibi) {
        if (sargs->G == 1) {
            softmax_fn = fa_softmax_thread_mask_broadcast_g1;
        } else {
            softmax_fn = fa_softmax_thread_mask_broadcast_gn;
        }
    }

    if (factx->n_threads > 1 && n_row_vec_cnt >= 2) {
        uint32_t n_use = (uint32_t) hex_smin((size_t) factx->n_threads, n_row_vec_cnt);
        sargs->thread_div = init_fastdiv_values(n_use);
        md_fph_run(wp, softmax_fn, sargs, n_use, 4);
    } else {
        softmax_fn(1, 0, sargs);
    }
}

// ============================================================================
// HMX job structs and worker functions
// ============================================================================

typedef struct {
    const __fp16 * q_tiles;
    const __fp16 * k_tiles;
    __fp16 *       s_tiles;
    size_t         n_row_tiles;
    size_t         n_col_tiles;
    size_t         n_dot_tiles;  // DK / 32
    size_t         n_tiles_per_bc;
    uint8_t *      hmx_scales;
} hmx_fa_qk_job_t;

MD_HOTZ
static void hmx_fa_qk_dot_worker(void * data) {
    hmx_fa_qk_job_t * job            = (hmx_fa_qk_job_t *) data;
    const size_t      n_row_tiles    = job->n_row_tiles;
    const size_t      n_col_tiles    = job->n_col_tiles;
    const size_t      n_dot_tiles    = job->n_dot_tiles;
    const size_t      n_tiles_per_bc = job->n_tiles_per_bc;
    const __fp16 * restrict q_tiles  = job->q_tiles;
    const __fp16 * restrict k_tiles  = job->k_tiles;
    __fp16 * restrict s_tiles        = job->s_tiles;
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(n_col_tiles > 0);
    __builtin_assume(n_dot_tiles > 0);

    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int)job->hmx_scales));
    const size_t dot_stride = n_dot_tiles * HMX_FP16_TILE_N_ELMS;
    for (size_t r = 0; r < n_row_tiles; ++r) {
        const __fp16 * row_tiles = q_tiles + r * dot_stride;
        const __fp16 * col_tiles = k_tiles;
        __fp16 *       out_tile  = s_tiles + r * n_tiles_per_bc * HMX_FP16_TILE_N_ELMS;

        for (size_t c = 0; c < n_col_tiles; ++c) {
            hmx_fa_qk_dot_tile(row_tiles, col_tiles, out_tile, n_dot_tiles);
            col_tiles += dot_stride;
            out_tile  += HMX_FP16_TILE_N_ELMS;
        }
    }
}

typedef struct {
    __fp16 *       o_curr;
    const __fp16 * o_prev;
    const __fp16 * p_tiles;
    const __fp16 * v_tiles;
    const __fp16 * d_tiles;
    uint8_t *      hmx_scales;
    size_t         n_row_tiles;
    size_t         n_col_tiles;
    size_t         n_row_tiles_g_br;
    size_t         n_tiles_per_bc;
    size_t         DV;
} hmx_fa_o_update_job_t;

MD_HOTZ
static void hmx_fa_o_update_worker(void * data) {
    hmx_fa_o_update_job_t * job              = (hmx_fa_o_update_job_t *) data;
    const size_t            n_row_tiles      = job->n_row_tiles;
    const size_t            n_col_tiles      = job->n_col_tiles;
    const size_t            n_row_tiles_g_br = job->n_row_tiles_g_br;
    const size_t            n_tiles_per_bc   = job->n_tiles_per_bc;
    const size_t            DV_tiles         = job->DV / 32;
    const __fp16 * restrict d_tiles          = job->d_tiles;
    const __fp16 * restrict p_tiles          = job->p_tiles;
    const __fp16 * restrict v_tiles          = job->v_tiles;
    const __fp16 * restrict o_prev           = job->o_prev;
    __fp16 * restrict o_curr                 = job->o_curr;
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(n_col_tiles > 0);
    __builtin_assume(DV_tiles > 0);

    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int)job->hmx_scales));
    const size_t o_stride = n_row_tiles_g_br * HMX_FP16_TILE_N_ELMS;
    const size_t v_stride = n_tiles_per_bc * HMX_FP16_TILE_N_ELMS;
    for (size_t r = 0; r < n_row_tiles; ++r) {
        const __fp16 * d_diag     = d_tiles + r * HMX_FP16_TILE_N_ELMS;
        const __fp16 * p_tile_in  = p_tiles + (r * n_tiles_per_bc) * HMX_FP16_TILE_N_ELMS;
        const __fp16 * o_rc       = o_prev + r * HMX_FP16_TILE_N_ELMS;
        const __fp16 * v_tile_in  = v_tiles;
        __fp16       * o_tile_out = o_curr + r * HMX_FP16_TILE_N_ELMS;

        for (size_t c = 0; c < DV_tiles; ++c) {
            hmx_fa_o_update_tile(d_diag, o_rc, p_tile_in, v_tile_in, o_tile_out, n_col_tiles);
            o_rc       += o_stride;
            v_tile_in  += v_stride;
            o_tile_out += o_stride;
        }
    }
}

typedef struct {
    __fp16 *       o_curr;   // output (row-major tile layout)
    const __fp16 * o_prev;   // input (column-major tile layout)
    const __fp16 * d_tiles;  // diag(1/l) tiles
    uint8_t *      hmx_scales;
    size_t         n_row_tiles;
    size_t         n_row_tiles_g_br;
    size_t         DV;
} hmx_fa_o_norm_job_t;

static void hmx_fa_o_norm_worker(void * data) {
    hmx_fa_o_norm_job_t * job              = (hmx_fa_o_norm_job_t *) data;
    const size_t          n_row_tiles      = job->n_row_tiles;
    const size_t          n_row_tiles_g_br = job->n_row_tiles_g_br;
    const size_t          DV_tiles         = job->DV / 32;
    const __fp16 * restrict d_tiles        = job->d_tiles;
    const __fp16 * restrict o_prev         = job->o_prev;
    __fp16 * restrict o_curr               = job->o_curr;
    __builtin_assume(n_row_tiles > 0);
    __builtin_assume(DV_tiles > 0);

    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int)job->hmx_scales));
    const size_t o_stride = n_row_tiles_g_br * HMX_FP16_TILE_N_ELMS;
    for (size_t r = 0; r < n_row_tiles; ++r) {
        const __fp16 * d_diag = d_tiles + r * HMX_FP16_TILE_N_ELMS;
        const __fp16 * o_rc = o_prev + r * HMX_FP16_TILE_N_ELMS;
        __fp16 *       o_out = o_curr + r * DV_tiles * HMX_FP16_TILE_N_ELMS;

        for (size_t c = 0; c < DV_tiles; ++c) {
            hmx_fa_o_norm_tile(d_diag, o_rc, o_out);
            o_rc  += o_stride;
            o_out += HMX_FP16_TILE_N_ELMS;
        }
    }
}

// Populate per-GQA-row ALiBi slopes for a given KV head.
MD_HOTZ
static __attribute__((noinline)) void fa_compute_slopes(
                              const struct hmx_fa_context * factx,
                              uint32_t                      kv_head,
                              size_t                        n_rows_g) {
    __fp16 * slopes = factx->vtcm_slopes;
    if (factx->max_bias == 0.0f) {
        hvx_splat_f16_a(slopes, 1.0f, n_rows_g);
        return;
    }

    const uint32_t G           = factx->G;
    const uint32_t n_head_log2 = factx->n_head_log2;
    const float    m0          = factx->m0;
    const float    m1          = factx->m1;

    __fp16 temp_slopes[512] __attribute__((aligned(128)));
    if (G <= 32) {
        // Fast path: Compute G unique slope values in vector registers
        HVX_Vector v_val = hvx_alibi_slopes(kv_head, G, n_head_log2, m0, m1);

        __fp16 temp_slopes_aligned[64] __attribute__((aligned(128)));
        hvx_vmem(temp_slopes_aligned) = hvx_vec_f32_to_f16(v_val, Q6_V_vzero());

        for (uint32_t i = 0; i < G; ++i) {
            temp_slopes[i] = temp_slopes_aligned[i];
        }
    } else {
        // Fallback path: G > 32 (rare configurations)
        for (uint32_t i = 0; i < G; ++i) {
            temp_slopes[i] = (__fp16)alibi_slope(kv_head * G + i, n_head_log2, m0, m1);
        }
    }

    // Allocate stack buffer to avoid scalar writes to VTCM (which generates L2 misses)
    __fp16 local_slopes[n_rows_g] __attribute__((aligned(128)));
    for (size_t r = 0; r < n_rows_g; ++r) {
        local_slopes[r] = temp_slopes[fastmodulo(r, G, &factx->div_G)];
    }

    // Copy to VTCM slopes using HVX block copy (both are aligned to 128 bytes)
    hvx_copy_f16_aa((uint8_t *)slopes, (const uint8_t *)local_slopes, n_rows_g);
}

static void fa_push_mask_dma_gqa(
    dma_queue *               dma_q,
    const struct htp_tensor * mask,
    uint32_t                  q_start,
    uint32_t                  im3,
    uint32_t                  kv_start,
    uint32_t                  kv_head,
    uint32_t                  G,
    uint32_t                  m_line_bytes,
    uint32_t                  kv_rows,
    uint32_t                  n_rows_q,
    struct hmx_fa_context *   factx
) {
    for (uint32_t g = 0; g < G; ++g) {
        const uint32_t h_idx = kv_head * G + g;
        const uint32_t im2 = fastmodulo(h_idx, mask->ne[2], &factx->src3_div2);
        const dma_addr_t ms_src = mask->data + q_start * mask->nb[1] +
                                  im2 * mask->nb[2] + im3 * mask->nb[3] + kv_start * sizeof(__fp16);
        uint8_t * ms_dst = (uint8_t *) factx->vtcm_mask_buf + g * m_line_bytes;
        dma_queue_push(dma_q, dma_make_data(ms_dst, ms_src), G * m_line_bytes, mask->nb[1], kv_rows * sizeof(__fp16), n_rows_q);
    }
}

static void fa_pop_mask_dma_gqa(dma_queue * dma_q, uint32_t G) {
    for (uint32_t g = 0; g < G; ++g) {
        dma_queue_pop(dma_q);
    }
}

// ======== (plan qwen35.kv_tiled): decode FA K / V from a shadow of the KV cache in the HMX tile layout ========
// The shadow (host: a buffer of the cache's size, request md_kvt_fd) holds, at the byte range of each 64-position block, that block's K tiles per head
// ([col tile][dim tile], the layout hmx_interleave_rows_to_tiles writes) and V tiles per head ([dim tile][row tile], hmx_interleave_cols_to_tiles).
// The FA DMAs the tile groups (32 positions) below the current position cp straight into the buffers the HMX reads, zero-fills the groups at and above cp
// (masked positions; finite), scatters row cp from the SET_ROWS slot into its tiles (the same scatter / shuffle as the stock interleave), and writes the cp
// group back to the shadow (whole tiles). K tiles are read by QK in the K staging buffer; V tiles rotate over four buffers (two V staging + two V tile
// buffers), so a block's V stays intact until its O update retired. A layer whose shadow is older than the batch's epoch runs the stock path once and
// writes every block's tiles (rebuild). Write-back descriptors share the FA queue: md_fa_pop skips them in push order; the op drains them at its end.
#define MD_KVT_MAXL 64
#define MD_KVT_WBQ  64
static struct {
    uint32_t on, rebuild, bc, wb_n, wb_rd, st_n, st_rd;
    int32_t  cp;
    int64_t  delta;
    const struct htp_tensor * vt;
    uint8_t * vring[4];
    dma_addr_t wb_dst[MD_KVT_WBQ];
    dma_data   st[MD_KVT_WBQ];
} md_kvt;
static struct { uint32_t k, epoch; } md_kvt_l[MD_KVT_MAXL];
static uint32_t md_kvt_nl, md_kvt_fail;
// the same per-layer epoch table for the stream engine's tile records (layer = K cache view address)
static bool md_kvt_layer_current(uint64_t kd, uint32_t epoch) {
    for (uint32_t i = 0; i < md_kvt_nl; i++) if (md_kvt_l[i].k == (uint32_t) kd) return md_kvt_l[i].epoch == epoch;
    return false;
}
static void md_kvt_layer_mark(uint64_t kd, uint32_t epoch) {
    uint32_t i = 0;
    while (i < md_kvt_nl && md_kvt_l[i].k != (uint32_t) kd) i++;
    if (i == md_kvt_nl) { if (md_kvt_nl >= MD_KVT_MAXL) return; md_kvt_l[md_kvt_nl].k = (uint32_t) kd; md_kvt_nl++; }
    md_kvt_l[i].epoch = epoch;
}
static inline uint8_t * md_kvt_sh(const struct htp_tensor * t, uint32_t start, size_t hoff) {   // shadow tiles of block [start, start + bc) of head hoff / nb[2]
    return (uint8_t *) (uintptr_t) ((int64_t) (t->data + (uint64_t) start * t->nb[1]) + md_kvt.delta) + (size_t) (hoff / t->nb[2]) * md_kvt.bc * t->nb[2];
}
static void md_kvt_wb(dma_queue * q, uint8_t * dst, const uint8_t * src, size_t row, size_t stride, uint32_t nrows) {
    if (md_kvt.wb_n >= MD_KVT_WBQ) { md_kvt_fail = 0x100u | md_kvt.wb_n; return; }
    dma_queue_push_hvxsrc(q, dma_make_data(dst, src), stride, stride, row, nrows);
    md_kvt.wb_dst[md_kvt.wb_n++] = (dma_addr_t) (uintptr_t) dst;
}
// K / V block push in tile form: one descriptor (the stock pop order) for the whole block. The decode step reads the full window every step (static window,
// decision: the bound counts it): the groups at / above cp are read too, then overwritten with zeros by the fix-up (masked, finite)
static void md_kvt_push(dma_queue * q, void * dstv, const struct htp_tensor * t, uint32_t start, uint32_t nrows, size_t hoff, size_t row) {
    const uint32_t ng = nrows / 32;
    const uint8_t * sh = md_kvt_sh(t, start, hoff);
    const size_t half = (size_t) 32 * row;   // one group of one head: 32 positions x row bytes
    if (t != md_kvt.vt) {
        if (ng) dma_queue_push(q, dma_make_data(dstv, sh), ng * half, ng * half, ng * half, 1);
        else dma_queue_push(q, dma_make_data(dstv, sh), 0, 0, 0, 0);
        return;
    }
    uint8_t * dst = md_kvt.vring[(start / md_kvt.bc) & 3];
    const size_t rt_stride = (size_t) (md_kvt.bc / 32) * HMX_FP16_TILE_SIZE;   // V: [dim tile][row tile]
    if (ng == md_kvt.bc / 32) dma_queue_push(q, dma_make_data(dst, sh), ng * half, ng * half, ng * half, 1);
    else if (ng) dma_queue_push(q, dma_make_data(dst, sh), rt_stride, rt_stride, (size_t) ng * HMX_FP16_TILE_SIZE, (uint32_t) (row / 64));
    else dma_queue_push(q, dma_make_data(dst, sh), 0, 0, 0, 0);
}
static const uint8_t * md_kvt_cur_row(const struct htp_tensor * t, size_t hoff, size_t row) {   // row cp of this head, kept by SET_ROWS (NULL: not kept)
    const uint64_t a = t->data + (uint64_t) md_kvt.cp * t->nb[1] + hoff;
    for (uint32_t e = 0; e < md_cur.n && e < MD_CUR_N; e++)
        if (md_cur.addr[e] <= a && a + row <= md_cur.addr[e] + md_cur.bytes[e]) { const uint8_t * s = md_cur_slot(e); if (!s) return NULL; md_cur.used |= 1u << e; return s + (a - md_cur.addr[e]); }
    return NULL;
}
// K: zero the groups at / above cp, scatter row cp (stock pair-scatter instructions, one row), write the cp group back
static void md_kvt_kfix(dma_queue * q, uint8_t * kst, const struct htp_tensor * t, uint32_t start, uint32_t nrows, size_t hoff, size_t row) {
    const size_t half = (size_t) 32 * row;
    for (uint32_t g = 0; g < nrows / 32; g++) if (start + 32 * g >= (uint32_t) md_kvt.cp) hvx_splat_u8_a((char *) (kst + g * half), 0, half);
    if ((uint32_t) md_kvt.cp < start || (uint32_t) md_kvt.cp >= start + nrows) { hex_vtcm_dma_fence(); return; }   // the zero stores complete before the HMX job reads the tiles
    const uint8_t * src = md_kvt_cur_row(t, hoff, row);
    if (!src) { md_kvt_fail = 0x200u; return; }
    const uint32_t local = md_kvt.cp - start, ct = local / 32, lr = local % 32, DK = (uint32_t) (row / sizeof(__fp16)), n_k_tiles = DK / 32;
    // dim pair i (dims 2i, 2i + 1) lands at byte i * 128 + lr * 4 of the column's tiles: the bytes the stock pair scatter (hmx_transpose_scatter_offsets) writes,
    // stored here as scalar words (a vscatter's completion before the HMX read would need a scatter release; plain stores complete with the fence below)
    // HVX byte-masked stores (one per 128-B line, the 4 bytes at lr * 4): scalar VTCM stores cost ~2.8 us per call on v79 (sd3q79_4bkvt_dect, K phase 355 us/step)
    uint8_t * col = kst + (size_t) ct * n_k_tiles * HMX_FP16_TILE_SIZE;
    const HVX_VectorPred qm = Q6_Q_and_QQn(Q6_Q_vsetq2_R(lr * 4 + 4), Q6_Q_vsetq_R(lr * 4));   // bytes [lr * 4, lr * 4 + 4) of a line
    HVX_Vector rowv[8] __attribute__((aligned(128)));   // the row (DK <= 512) through HVX into the stack: its words are read by the scalar core from L1, not from VTCM
    if (DK > 512) { md_kvt_fail = 0x500u; return; }
    for (uint32_t j = 0; j < DK / 64; j++) rowv[j] = hvx_vmemu(src + (size_t) j * 128);
    const uint32_t * rw = (const uint32_t *) (const void *) rowv;
    for (uint32_t i = 0; i < DK / 2; ++i) Q6_vmem_QRIV(qm, (HVX_Vector *) (void *) (col + (size_t) i * 128), Q6_V_vsplat_R(rw[i]));
    md_kvt_wb(q, md_kvt_sh(t, start, hoff) + ct * half, kst + ct * half, half, half, 1);   // dma_queue_push_hvxsrc: fence (stores and scatter) first
}
// V: zero the row tiles at / above cp, merge row cp into its line of every dim tile (stock vshuff; odd row: partner from the line), write the row tile back
static void md_kvt_vfix(dma_queue * q, uint8_t * vst, const struct htp_tensor * t, uint32_t start, uint32_t nrows, size_t hoff, size_t row) {
    const uint32_t n_dt = (uint32_t) (row / 64), n_rt = md_kvt.bc / 32;
    const size_t tile_stride = (size_t) n_rt * HMX_FP16_TILE_SIZE;
    for (uint32_t g = 0; g < nrows / 32; g++) if (start + 32 * g >= (uint32_t) md_kvt.cp)
        for (uint32_t d = 0; d < n_dt; d++) hvx_splat_u8_a((char *) (vst + d * tile_stride + g * HMX_FP16_TILE_SIZE), 0, HMX_FP16_TILE_SIZE);
    if ((uint32_t) md_kvt.cp < start || (uint32_t) md_kvt.cp >= start + nrows) { hex_vtcm_dma_fence(); return; }
    const uint8_t * src = md_kvt_cur_row(t, hoff, row);
    if (!src) { md_kvt_fail = 0x300u; return; }
    const uint32_t local = md_kvt.cp - start, r0 = local / 32, r1_half = (local % 32) / 2, odd = local & 1;
    uint8_t * tb0 = vst + (size_t) r0 * HMX_FP16_TILE_SIZE;
    for (uint32_t c = 0; c < row / sizeof(__fp16); c += 64) {
        HVX_Vector * l0 = (HVX_Vector *) (void *) tb0 + r1_half;
        HVX_Vector * l1 = (HVX_Vector *) (void *) (tb0 + tile_stride) + r1_half;
        const HVX_Vector v = hvx_vmemu(src + c * sizeof(__fp16));
        HVX_VectorPair vp;
        if (!odd) vp = Q6_W_vshuff_VVR(Q6_V_vzero(), v, -2);
        else { const HVX_VectorPair dl = Q6_W_vdeal_VVR(*l1, *l0, -2); vp = Q6_W_vshuff_VVR(v, Q6_V_lo_W(dl), -2); }
        *l0 = Q6_V_lo_W(vp); *l1 = Q6_V_hi_W(vp);
        tb0 += 2 * tile_stride;
    }
    md_kvt_wb(q, md_kvt_sh(t, start, hoff) + r0 * HMX_FP16_TILE_SIZE, vst + r0 * HMX_FP16_TILE_SIZE, HMX_FP16_TILE_SIZE, tile_stride, n_dt);
}

// SD item 4: the K or V rows [start, start + nrows) of one head into dst: rows below p by DMA (one descriptor, possibly zero rows: the pop order is the stock one), row p from
// the SET_ROWS slot; rows above p are not written: they are masked (weight exactly 0) and hold finite values by construction (the staging buffers are zeroed at the FA setup and
// afterwards only receive cache rows below p and slot rows). cp < 0: the stock single descriptor.
MD_HOTZ
static void md_fa_kv_push(dma_queue * q, void * dstv, const struct htp_tensor * t, uint32_t start, uint32_t nrows, size_t hoff, size_t dst_stride, size_t row, int32_t cp,
                          const struct htp_ops_context * octx) {
    (void) cp; (void) octx;
    if (md_kvt.on) { md_kvt_push(q, dstv, t, start, nrows, hoff, row); return; }   // (kv_tiled)
    // static window: every decode step reads all nrows rows of the window; with the current-row path (cp >= 0) row p is
    // replaced by the SET_ROWS slot after the pop (md_fa_cur_fix), the rows above p are masked
    const dma_addr_t src = t->data + (uint64_t) start * t->nb[1] + hoff;
    dma_queue_push(q, dma_make_data(dstv, src), dst_stride, t->nb[1], row, nrows);
}

// SD item 4 (current row): after the pop of a K / V block that holds row cp, that row comes from the SET_ROWS slot (the DDR row may not have landed yet)
static void md_fa_cur_fix(struct htp_context * ctx, void * dstv, const struct htp_tensor * t, uint32_t start, uint32_t nrows, size_t hoff, size_t dst_stride, size_t row, int32_t cp) {
    if (cp < 0 || (uint32_t) cp < start || (uint32_t) cp >= start + nrows) return;
    const uint64_t a = t->data + (uint64_t) cp * t->nb[1] + hoff;
    uint32_t e = 0;   // the kept write that covers this head's bytes of row p (a per-head write or a whole-row write)
    while (e < md_cur.n && e < MD_CUR_N && !(md_cur.addr[e] <= a && a + row <= md_cur.addr[e] + md_cur.bytes[e])) e++;
    const uint8_t * s = (e < md_cur.n && e < MD_CUR_N) ? md_cur_slot(e) : NULL;
    if (!s) { md_ss_fail(ctx, 79, (uint32_t) cp, (uint32_t) (a - t->data)); return; }   // the current row of this head was not kept by SET_ROWS: no fallback to the DDR row
    memcpy((uint8_t *) dstv + (size_t) ((uint32_t) cp - start) * dst_stride, s + (a - md_cur.addr[e]), row);
    md_cur.used |= 1u << e;
    asm volatile("syncht" ::: "memory");   // the stores are complete before the interleave reads the buffer
}

// (MDDECT diagnostic): the decode HMX FA's DMA pops (K / V blocks, masks, Q) timed: how much of the FA op is a wait on its own DMAs (record 168)
static volatile uint32_t md_fa_dq;
volatile uint32_t md_dml_on; uint64_t md_dml_rel, md_dml_lnk, md_dml_n;   // (record 202): dmlink split of the decode FA queue (dma-queue.h)
static uint64_t md_fa_t_entry, md_fa_t_loopend;   // (records 200 / 201): op entry (after the unit) and main-loop end of the decode HMX FA
#define MD_FA_T(i, call) do { if (__builtin_expect(md_fa_dq != 0, 0)) { const uint64_t t0_ = HAP_perf_get_qtimer_count(); call; md_q.fa_t[i] += (uint32_t) (HAP_perf_get_qtimer_count() - t0_); } else { call; } } while (0)   // (MDDECT): phase split of the decode HMX FA (records 169 / 186)
static inline dma_data md_fa_pop_raw(dma_queue * q) {
    if (__builtin_expect(!md_fa_dq, 1)) return dma_queue_pop(q);
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    const dma_data r = dma_queue_pop(q);
    md_q.fa_t[3] += (uint32_t) (HAP_perf_get_qtimer_count() - t0); md_q.fa_t[4]++;
    return r;
}
MD_HOTZ
static inline dma_data md_fa_pop(dma_queue * q) {   // (kv_tiled): pops kept while a rebuild write-back was drained come first; write-backs are skipped in push order
    if (__builtin_expect(md_kvt.st_rd < md_kvt.st_n, 0)) return md_kvt.st[md_kvt.st_rd++];
    for (;;) {
        const dma_data r = md_fa_pop_raw(q);
        if (__builtin_expect(md_kvt.wb_rd < md_kvt.wb_n, 0) && r.dst == md_kvt.wb_dst[md_kvt.wb_rd]) { md_kvt.wb_rd++; continue; }
        return r;
    }
}
static void md_kvt_drain(dma_queue * q, bool keep) {   // wait for every write-back pushed so far; keep: other pops are kept for md_fa_pop (rebuild), else there are none (op end)
    if (md_kvt.st_rd == md_kvt.st_n) md_kvt.st_rd = md_kvt.st_n = 0;
    while (md_kvt.wb_rd < md_kvt.wb_n) {
        const dma_data r = md_fa_pop_raw(q);
        if (r.dst == md_kvt.wb_dst[md_kvt.wb_rd]) { md_kvt.wb_rd++; continue; }
        if (!keep || md_kvt.st_n >= MD_KVT_WBQ) { md_kvt_fail = 0x400u | md_kvt.st_n; return; }
        md_kvt.st[md_kvt.st_n++] = r;
    }
}

MD_HOTZ
static inline void fa_prefetch_block(dma_queue * dma_q, const struct htp_tensor * k, const struct htp_tensor * v, const struct htp_tensor * mask,
                                     uint32_t b, size_t Bc, size_t size_k_row_padded, size_t size_k_row, size_t size_v_row_padded, size_t size_v_row,
                                     uint32_t ik2, uint32_t ik3, uint32_t iv2, uint32_t iv3, uint32_t q_start, uint32_t im3, uint32_t kv_head, uint32_t G,
                                     size_t m_line_bytes, size_t n_rows_q, size_t nek1, size_t prefetch_buf, struct hmx_fa_context * factx) {
    const uint32_t  prefetch_start = b * Bc;
    const uint32_t  prefetch_rows  = hex_smin(Bc, nek1 - prefetch_start);
    if (factx->kvr_k) {
        // Q35IDLE FAKVR: the first pass moves the block's full rows (all K/V heads, contiguous) into the resident copy, later
        // passes only push a dummy descriptor (keeps the FIFO pop order); the pop returns the block start in the copy
        uint8_t * kd = factx->kvb ? factx->kvb_k[b] : factx->kvr_k + (size_t) prefetch_start * k->nb[1];   // Q35KV: record of block b
        uint8_t * vd = factx->kvb ? factx->kvb_v[b] : factx->kvr_v + (size_t) prefetch_start * v->nb[1];
        if (kv_head == factx->kvr_head0) {
            dma_queue_push(dma_q, dma_make_data(kd, k->data + prefetch_start * k->nb[1]), prefetch_rows * k->nb[1], prefetch_rows * k->nb[1], prefetch_rows * k->nb[1], 1);
            dma_queue_push(dma_q, dma_make_data(vd, v->data + prefetch_start * v->nb[1]), prefetch_rows * v->nb[1], prefetch_rows * v->nb[1], prefetch_rows * v->nb[1], 1);
        } else {
            dma_queue_push_single_1d(dma_q, dma_make_data(kd, kd), 0);
            dma_queue_push_single_1d(dma_q, dma_make_data(vd, vd), 0);
        }
    } else {
    MD_FA_T(16, md_fa_kv_push(dma_q, factx->vtcm_k_fp16[prefetch_buf], k, prefetch_start, prefetch_rows, ik2 * k->nb[2] + ik3 * k->nb[3], size_k_row_padded, size_k_row, factx->md_cp, factx->octx));
    MD_FA_T(16, md_fa_kv_push(dma_q, factx->vtcm_v_fp16[prefetch_buf], v, prefetch_start, prefetch_rows, iv2 * v->nb[2] + iv3 * v->nb[3], size_v_row_padded, size_v_row, factx->md_cp, factx->octx));
    }

    if (mask) {
        if (__builtin_expect(factx->mask_broadcast, true)) {
            const dma_addr_t ms_src = mask->data + q_start * mask->nb[1] + im3 * mask->nb[3] + prefetch_start * sizeof(__fp16);
            MD_FA_T(17, dma_cache_fa_push(dma_q, &factx->m_cache, ms_src, m_line_bytes, mask->nb[1], prefetch_rows * sizeof(__fp16), n_rows_q));
        } else {
            fa_push_mask_dma_gqa(dma_q, mask, q_start, im3, prefetch_start, kv_head, G, m_line_bytes, prefetch_rows, n_rows_q, factx);
        }
    }
}

// ============================================================================
// Core HMX flash attention algorithm (GQA-merged)
// ============================================================================

static uint32_t md_fa_win0, md_fa_win1;   // ringbits debug (md_hmx_fa_selfcheck)

MD_HOTZ
int hmx_flash_attn_ext(struct htp_ops_context * octx) {
    struct htp_thread_trace * tr_hvx = &octx->ctx->trace[0];
    struct htp_thread_trace * tr_hmx = &octx->ctx->trace[HTP_MAX_NTHREADS];
    const struct htp_tensor * q    = octx->src[0];
    const struct htp_tensor * k    = octx->src[1];
    const struct htp_tensor * v    = octx->src[2];
    const struct htp_tensor * mask = (octx->src[3] && octx->src[3]->data) ? octx->src[3] : NULL;
    const struct htp_tensor * dst  = octx->dst;

    struct htp_context * const ctx = octx->ctx;

    if (!ctx->hmx_enabled) {
        return HTP_STATUS_NO_SUPPORT;
    }

    // Dimensions
    const uint32_t neq0 = q->ne[0];  // head_dim (DK)
    const uint32_t neq1 = q->ne[1];  // n_tokens
    const uint32_t neq2 = q->ne[2];  // n_heads
    const uint32_t neq3 = q->ne[3];  // n_seqs

    const uint32_t nek0 = k->ne[0];  // head_dim
    const uint32_t nek1 = k->ne[1];  // kv_len

    const uint32_t nev0 = v->ne[0];  // head_dim

    const uint32_t DK = neq0;
    const uint32_t DV = nev0;

    // HMX tiles head_dim in units of 64. head_dim need not be 64- (or 32-) aligned:
    // we can operate on DK/DV rounded up to 64 with tail lanes [D, D_pad) zero-filled.
    const uint32_t DK_pad = hex_round_up(DK, 64);
    const uint32_t DV_pad = hex_round_up(DV, 64);
    if (DK == 0 || DV == 0) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const struct htp_fa_kernel_params * kparams = (const struct htp_fa_kernel_params *) octx->kernel_params;
    const uint32_t n_kv_heads = k->ne[2];

    // ======== Build context ========
    struct hmx_fa_context factx;
    memset(&factx, 0, sizeof(factx));
    factx.octx           = octx;
    factx.sinks          = octx->src[4];  // NULL if this op has no attention sinks
    factx.k              = k;
    factx.v              = v;
    factx.n_threads      = kparams->n_threads;
    factx.DK             = DK;
    factx.DV             = DV;
    factx.DK_pad         = DK_pad;
    factx.DV_pad         = DV_pad;
    factx.n_kv           = nek1;
    factx.n_kv_heads     = n_kv_heads;
    factx.n_heads        = neq2;
    factx.G              = kparams->G;
    factx.div_G          = kparams->u.hmx.div_G;
    factx.neq1           = neq1;
    factx.Br             = kparams->Br;
    factx.Bc             = kparams->Bc;
    factx.g_br           = kparams->u.hmx.g_br;
    factx.n_kv_blocks    = kparams->n_kv_blocks;
    factx.is_q_fp32      = (q->type == HTP_TYPE_F32);
    factx.is_dst_fp32    = (dst->type == HTP_TYPE_F32);
    factx.pipeline       = (kparams->u.hmx.pipeline != 0);
    factx.mask_broadcast = (kparams->u.hmx.mask_broadcast != 0);
    if (mask) {
        factx.src3_div2  = kparams->src3_div2;
        factx.src3_div3  = kparams->src3_div3;
    }

    factx.has_softcap   = (kparams->logit_softcap != 0.0f);
    factx.scale         = (__fp16) kparams->scale;
    factx.max_bias      = kparams->max_bias;
    factx.logit_softcap = 0;
    if (factx.has_softcap) {
        factx.logit_softcap = (__fp16) kparams->logit_softcap;
    }

    factx.n_head_log2 = kparams->n_head_log2;
    factx.m0          = kparams->m0;
    factx.m1          = kparams->m1;

    const uint32_t Br = factx.Br;
    const uint32_t Bc = factx.Bc;
    const uint32_t g_br = factx.g_br;
    const bool pipeline = factx.pipeline;
    const uint32_t n_threads = factx.n_threads;
    const uint32_t G = factx.G;

    // Multi-device: prefer head-parallel partitioning (each core owns a disjoint head
    // shard), falling back to Q-block (token) split when heads don't divide evenly.
    const uint32_t n_q_blocks = (neq1 + Br - 1) / Br;
    uint32_t q_start_min  = 0;
    uint32_t q_start_max  = neq1;
    uint32_t kv_head_min  = 0;
    uint32_t kv_head_max  = n_kv_heads;

    if (octx->ctx->mdev.count > 1) {
        const uint32_t mdev_count = octx->ctx->mdev.count;
        const uint32_t mdev_idx   = octx->ctx->mdev.idx;
        const uint32_t dst_e_size = (dst->type == HTP_TYPE_F32) ? sizeof(float) : sizeof(__fp16);
        const bool can_split      = htp_tensor_can_row_partition(dst, dst_e_size);

        if (kparams->head_split && can_split && n_kv_heads >= mdev_count && n_kv_heads % mdev_count == 0) {
            const uint32_t kv_per_core = n_kv_heads / mdev_count;
            kv_head_min = mdev_idx * kv_per_core;
            kv_head_max = kv_head_min + kv_per_core;
        } else {
            const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(n_q_blocks, can_split ? 1 : 0, mdev_idx, mdev_count, &octx->ctx->mdev.count_div);
            const uint32_t block_start = range.start;
            const uint32_t block_end   = range.start + range.count;

            if (block_start >= block_end) {
                return HTP_STATUS_OK;
            }

            q_start_min = block_start * Br;
            q_start_max = MIN(block_end * Br, neq1);
        }
    }

    if (md_fa_win1) {   // ringbits debug: restrict the query rows (self-check below)
        q_start_min = md_fa_win0;
        q_start_max = MIN(md_fa_win1, neq1);
    }

    // ======== VTCM allocation (GQA-aware) ========
    // K/V row sizes drive the DMA descriptors (not the VTCM layout) and are used
    // throughout the KV loop below. The DMA copies only the real DK/DV columns; the
    // staging rows are padded to hold DK_pad/DV_pad columns (tail zero-filled below)
    // so the HMX interleave/tile logic can operate on 64-aligned head dims.
    const size_t size_k_row        = htp_tensor_get_row_size(k->type, DK);
    const size_t size_v_row        = htp_tensor_get_row_size(v->type, DV);
    const size_t size_k_row_padded = hex_round_up(DK_pad * sizeof(__fp16), 128);
    const size_t size_v_row_padded = hex_round_up(DV_pad * sizeof(__fp16), 128);

    // Build the VTCM layout once (shared with the host estimator) and place every
    // scratch buffer at its computed offset. Padded head dims size the HMX tiles.
    struct hmx_fa_vtcm_layout L;
    hmx_fa_vtcm_layout_build(&L, G, DK_pad, DV_pad, Br, Bc, n_threads, pipeline, factx.is_q_fp32, factx.sinks != NULL, factx.n_heads);

    if (L.total_bytes > ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base = ctx->vtcm_base;

    factx.vtcm_q_dma          = VTCM_LAYOUT_PTR(__fp16, base, L.off_q_dma);
    factx.vtcm_q_tiles        = VTCM_LAYOUT_PTR(__fp16, base, L.off_q_tiles);
    factx.vtcm_o_tiles[0]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_o_tiles[0]);
    factx.vtcm_o_tiles[1]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_o_tiles[1]);
    factx.vtcm_k_fp16[0]      = VTCM_LAYOUT_PTR(__fp16, base, L.off_k_fp16[0]);
    factx.vtcm_k_fp16[1]      = VTCM_LAYOUT_PTR(__fp16, base, L.off_k_fp16[1]);
    factx.vtcm_v_fp16[0]      = VTCM_LAYOUT_PTR(__fp16, base, L.off_v_fp16[0]);
    factx.vtcm_v_fp16[1]      = VTCM_LAYOUT_PTR(__fp16, base, L.off_v_fp16[1]);
    factx.vtcm_k_tiles[0]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_k_tiles[0]);
    factx.vtcm_k_tiles[1]     = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_k_tiles[1], pipeline);
    factx.vtcm_v_tiles[0]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_v_tiles[0]);
    factx.vtcm_v_tiles[1]     = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_v_tiles[1], pipeline);
    factx.vtcm_s_tiles[0]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_s_tiles[0]);
    factx.vtcm_s_tiles[1]     = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_s_tiles[1], pipeline);
    factx.vtcm_p_tiles[0]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_p_tiles[0]);
    factx.vtcm_p_tiles[1]     = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_p_tiles[1], pipeline);
    factx.vtcm_d_tiles[0]     = VTCM_LAYOUT_PTR(__fp16, base, L.off_d_tiles[0]);
    factx.vtcm_d_tiles[1]     = VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_d_tiles[1], pipeline);
    factx.vtcm_d_inv_l        = VTCM_LAYOUT_PTR(__fp16, base, L.off_d_inv_l);
    factx.vtcm_m_vec          = VTCM_LAYOUT_PTR(HVX_Vector, base, L.off_m_vec);
    factx.vtcm_l_vec          = VTCM_LAYOUT_PTR(HVX_Vector, base, L.off_l_vec);
    factx.vtcm_s_rowmax       = VTCM_LAYOUT_PTR(HVX_Vector, base, L.off_s_rowmax);
    factx.vtcm_p_rowsum       = VTCM_LAYOUT_PTR(HVX_Vector, base, L.off_p_rowsum);
    factx.vtcm_row_bufs       = VTCM_LAYOUT_PTR(HVX_Vector, base, L.off_row_bufs);
    factx.row_buf_stride      = L.row_buf_stride;
    factx.vtcm_hmx_scales_id  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_hmx_scales_id);
    factx.vtcm_hmx_scales_qk  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_hmx_scales_qk);
    factx.vtcm_mask_buf       = VTCM_LAYOUT_PTR(__fp16, base, L.off_mask_buf);
    factx.mask_buf_row_stride = L.mask_buf_row_stride;
    factx.q_tile_bytes        = L.q_tile_bytes;
    factx.o_tile_bytes        = L.o_tile_bytes;
    factx.col_vec_bytes       = L.col_vec_bytes;
    factx.d_tile_bytes        = L.d_tile_bytes;
    factx.vtcm_slopes         = VTCM_LAYOUT_PTR(__fp16, base, L.off_slopes);
    factx.vtcm_sinks          = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_sinks, factx.sinks != NULL);

    const size_t m_line_bytes = L.m_line_bytes;  // used by the mask DMAs in the KV loop

    dma_cache_fa_init(&factx.m_cache, (uint8_t *) factx.vtcm_mask_buf, L.m_buf_slot_bytes, HMX_FA_DMA_CACHE_SIZE);

    // Q35IDLE (HTP_IDLE_FAKVR): one decode Q block, F16 K/V whose rows hold all K/V heads back to back, pipelined path, room for
    // the resident rows after the stock layout. The K/V interleave then reads the head's columns of the resident rows (row
    // stride nb[1]); the values and every arithmetic step are the stock ones.
    factx.kvr_k = factx.kvr_v = NULL; factx.kvr_head0 = kv_head_min;
    factx.md_cp = -1;
    if (md_cur_on()) {   // SD item 4: the current position from the rows SET_ROWS kept (all of them inside this FA's K and V views, one position)
        int32_t cp = -1; uint32_t nk = 0, nv = 0; bool bad = md_cur.n == 0 || md_cur.n > MD_CUR_N;   // nk / nv: bytes of row p kept for K / V (must be the whole row)
        for (uint32_t e = 0; e < md_cur.n && !bad; e++) {
            const uint64_t a = md_cur.addr[e];
            const struct htp_tensor * t = (a >= k->data && a < k->data + (uint64_t) nek1 * k->nb[1]) ? k : (a >= v->data && a < v->data + (uint64_t) nek1 * v->nb[1]) ? v : NULL;
            if (!t) { bad = true; break; }
            const int32_t p = (int32_t) ((a - t->data) / t->nb[1]);
            if (cp >= 0 && p != cp) bad = true;
            cp = p; if (t == k) nk += md_cur.bytes[e]; else nv += md_cur.bytes[e];
        }
        if (bad || nk != k->nb[1] || nv != v->nb[1] || k->nb[1] != v->nb[1] || k->nb[1] != (size_t) n_kv_heads * k->nb[2]) { md_ss_fail(ctx, 79, md_cur.n, nk | (nv << 8) | (bad ? 0x10000u : 0)); return HTP_STATUS_INTERNAL_ERR; }
        factx.md_cp = cp; md_cur.used = 0;
    }
    factx.kvb = false;
    bool kvr_deep = false;
    const bool kvr_shape = pipeline && neq3 == 1 && q_start_max - q_start_min <= Br && !md_fa_win1 &&
        k->type == HTP_TYPE_F16 && v->type == HTP_TYPE_F16 && DK == DK_pad && DV == DV_pad &&
        k->nb[2] == size_k_row && v->nb[2] == size_v_row && k->nb[1] == (size_t) n_kv_heads * k->nb[2] &&
        v->nb[1] == (size_t) n_kv_heads * v->nb[2] && (k->nb[1] % 128) == 0 && (v->nb[1] % 128) == 0 &&
        ((uintptr_t) k->data % 128) == 0 && ((uintptr_t) v->data % 128) == 0;
    // Q35KV (HTP_IDLE_HKVS): the K/V blocks are records of the agent stream (kind 1 plan of this op); block b's resident rows
    // are its K / V records (Bc = the 64-position record block)
    struct md_pf_plan * hrp = NULL;
    uint32_t hrel = 0;   // records already released (2 per block, in order)
    if ((ctx->md_idle & HTP_IDLE_HKVS) && ctx->pf && neq1 == 1) {
        struct md_pf_plan * p = md_pf_plan_for_op(ctx->pf, octx->op_idx);
        const uint32_t why = !p ? 0 : p->kind != 1 ? 3 : !kvr_shape ? 11 : Bc != 64 ? 12 : factx.n_kv_blocks > 16 ? 13 :
                             (p->kv_src[0] != k->data || p->kv_src[1] != v->data || p->kv_rows != nek1 || p->kv_nb1 != k->nb[1] ||
                              v->nb[1] != k->nb[1] || p->n_tiles != 2 * factx.n_kv_blocks) ? 14 :
                             !md_hmx_rec_take(octx, p, factx.n_kv_blocks, factx.kvb_k, factx.kvb_v) ? 15 : 1;
        if (why == 1) {
            hrp = p; factx.kvb = true;
            factx.kvr_k = factx.kvb_k[0]; factx.kvr_v = factx.kvb_v[0]; factx.kvr_head0 = 0xffffffffu;
            kvr_deep = factx.n_kv_blocks <= HMX_FA_DMA_CACHE_SIZE;
            ctx->pf->kvs_ring++;
        } else if (why) {
            ctx->pf->kvs_fail = ((ctx->pf->kvs_fail >> 16) + 1) << 16 | why;
            // a4k28: qwen35.kv records planned for this FA but unusable (11 shape, 12 Bc != 64, 13 > 16 blocks, 14 plan mismatch, 15 fix-up rows): the step fails instead of
            // the FA loading K / V itself next to the drained records (twice the K / V bytes)
            md_ss_fail(ctx, 104, why | (Bc << 8), octx->op_idx);
            return HTP_STATUS_NO_SUPPORT;
        }
    }
    if (!factx.kvb && (ctx->md_idle & HTP_IDLE_FAKVR) && kvr_shape) {
        const size_t off = hex_align_up(L.total_bytes, 128);
        const size_t kb  = hex_align_up((size_t) nek1 * k->nb[1], 128), vb = hex_align_up((size_t) nek1 * v->nb[1], 128);
        struct md_kv_item * it = ((ctx->md_idle & HTP_IDLE_FAKVPF) && (ctx->md_flags & HTP_MD_KVPF) && ctx->pf && ctx->pf->kv_buf)
                                 ? md_kv_for_op(ctx->pf, octx->op_idx) : NULL;
        if (it && it->k_src == k->data && it->v_src == v->data && it->k_bytes == nek1 * k->nb[1] && it->v_bytes == nek1 * v->nb[1] &&
            md_hmx_kv_take(octx, it, ctx->pf->kv_buf, ctx->pf->kv_buf + kb)) {
            // Q35IDLE FAKVPF: the agent's copy (+ this step's SET_ROWS rows) is the resident copy: every pass pushes dummies
            factx.kvr_k = ctx->pf->kv_buf; factx.kvr_v = ctx->pf->kv_buf + kb; factx.kvr_head0 = 0xffffffffu;
            kvr_deep = factx.n_kv_blocks <= HMX_FA_DMA_CACHE_SIZE;
        } else if (off + kb + vb <= ctx->vtcm_size) {
            factx.kvr_k = base + off; factx.kvr_v = base + off + kb;
            kvr_deep = factx.n_kv_blocks <= HMX_FA_DMA_CACHE_SIZE;   // all blocks in flight from the start (mask lines do not recycle)
        }
    }
    // Q35IDLE (HTP_IDLE_FAPREP): room for the tiles of every (K/V head, block) after the resident rows
    factx.kvp = NULL; factx.kvp_kt = hex_align_up((size_t) Bc * DK_pad * sizeof(__fp16), HTP_FA_HMX_TILE_SIZE);
    factx.kvp_vt = hex_align_up((size_t) Bc * DV_pad * sizeof(__fp16), HTP_FA_HMX_TILE_SIZE);
    if ((ctx->md_idle & HTP_IDLE_FAPREP) && factx.kvr_k && !factx.kvb && kvr_deep && factx.n_kv_blocks <= 16) {
        const size_t need = (size_t) n_kv_heads * factx.n_kv_blocks * (factx.kvp_kt + factx.kvp_vt);
        const size_t top = factx.kvr_k == ctx->vtcm_base + hex_align_up(L.total_bytes, 128)
                           ? hex_align_up(L.total_bytes, 128) + hex_align_up((size_t) nek1 * k->nb[1], 128) + hex_align_up((size_t) nek1 * v->nb[1], 128)
                           : hex_align_up(L.total_bytes, 128);   // FAKVPF: the resident rows are in the reserved region
        if (top + need <= ctx->vtcm_size) factx.kvp = base + top;
    }

    // Head-dim padding: the K/V DMA staging buffers and the flat-Q buffer are laid out
    // with padded row strides (size_{k,v,q}_row_padded, covering D_pad columns) but the
    // DMA only writes the real D columns per row. Zero the whole staging buffers once up
    // front so tail lanes [D, D_pad) stay zero for all KV blocks. No-op when already aligned.
    if (factx.md_cp >= 0) {   // SD item 4: rows above p are never written by md_fa_kv_push; they must be finite (masked weight 0 times NaN would be NaN): zero the staging buffers once per op
        const size_t kb_ = (size_t) factx.Bc * size_k_row_padded, vb_ = (size_t) factx.Bc * size_v_row_padded;
        hvx_splat_u8_a((char *) factx.vtcm_k_fp16[0], 0, kb_); hvx_splat_u8_a((char *) factx.vtcm_k_fp16[1], 0, kb_);
        hvx_splat_u8_a((char *) factx.vtcm_v_fp16[0], 0, vb_); hvx_splat_u8_a((char *) factx.vtcm_v_fp16[1], 0, vb_);
        hex_vtcm_dma_fence();   // the HVX zero stores complete before any K/V DMA into the same buffers (HVX store -> DMA write ordering)
    }
    if (DK_pad != DK || DV_pad != DV) {
        const size_t k_buf_bytes = (size_t) factx.Bc * size_k_row_padded;
        const size_t v_buf_bytes = (size_t) factx.Bc * size_v_row_padded;
        hvx_splat_u8_a((char *) factx.vtcm_k_fp16[0], 0, k_buf_bytes);
        hvx_splat_u8_a((char *) factx.vtcm_k_fp16[1], 0, k_buf_bytes);
        hvx_splat_u8_a((char *) factx.vtcm_v_fp16[0], 0, v_buf_bytes);
        hvx_splat_u8_a((char *) factx.vtcm_v_fp16[1], 0, v_buf_bytes);
        // Flat-Q DMA scratch
        if (factx.vtcm_q_dma) {
            const size_t q_dma_bytes = hex_align_up(factx.g_br * DK * (factx.is_q_fp32 ? sizeof(float) : sizeof(__fp16)), 128);
            hvx_splat_u8_a((char *) factx.vtcm_q_dma, 0, q_dma_bytes);
        }
    }

    // ======== Initialize HMX output scales ========
    hmx_init_column_scales(factx.vtcm_hmx_scales_id, Q6_V_vsplat_R(0x3c00)); // 1.0
    hmx_init_column_scales(factx.vtcm_hmx_scales_qk, hvx_vec_splat_f16(factx.scale));

    if (factx.md_cp >= 0 && factx.kvr_k) { md_ss_fail(ctx, 79, 0x30000u, 0); return HTP_STATUS_INTERNAL_ERR; }   // SD item 4 builds the stock staging blocks only (the resident-row variants read the row from DDR)
    // ======== DMA setup ========
    dma_queue * const dma_q = ctx->dma[0];

    if (factx.sinks) {
        dma_queue_push(dma_q, dma_make_data(factx.vtcm_sinks, factx.sinks->data), L.sinks_bytes, 0, factx.sinks->size, 1);
        md_fa_pop(dma_q);
    }

    const size_t n_row_tiles_g_br = g_br / HMX_FP16_TILE_N_ROWS;
    const size_t n_tiles_per_bc   = Bc / HMX_FP16_TILE_N_COLS;

    const size_t qo_element_size = factx.is_q_fp32 ? sizeof(float) : sizeof(__fp16);

    const bool q_transposed                 = q->nb[1] < q->nb[2];
    const size_t q_src_stride               = q_transposed ? q->nb[2] : q->nb[1];
    const size_t q_row_bytes_untransposed   = factx.G * factx.DK * qo_element_size;
    const size_t q_row_bytes_trans_factor   = factx.DK * qo_element_size;
    const uint32_t kv_rows0                 = hex_smin(Bc, nek1);

    // ======== Reusable job descriptors for pipeline ========
    hmx_fa_qk_job_t       qk_job;
    hmx_fa_o_update_job_t ou_job;
    hmx_fa_o_norm_job_t   on_job;

    // ======== (plan qwen35.fa_heads, HTP_IDLE_FAHEADS): K/V heads in lockstep groups ========
    // Every head of a group gets a full copy of the stock layout (its own staging, tiles and row state) and its own DMA queue (ctx->dma[j]); the heads run the
    // stock per-head pipeline in lockstep, and the phase dispatches of one step run as ONE dispatch for the group (md_fph_open / md_fph_flush), the HMX jobs of a
    // step back to back. Per head the operations, their order over the blocks and their work split are the stock ones: the same arithmetic.
#define MD_FAH_MAXG 4
    struct hmx_fa_context fxg[MD_FAH_MAXG];
    uint32_t fah_g = 0;
    const bool fah = false;   // qwen35.fa_heads retired (deterministic output mismatch, no gain): the lockstep path below is unreachable, kept as the record of what was measured
    if (fah) {
        const size_t lal = hex_align_up(L.total_bytes, 256);
        uint32_t why = !pipeline ? 1 : neq3 != 1 ? 2 : q_start_max - q_start_min > Br ? 3 : factx.kvr_k || factx.kvb || factx.kvp ? 4 : factx.sinks ? 5 : md_fa_win1 ? 6 : 0;
        fah_g = (uint32_t) MIN((size_t) MD_FAH_MAXG, MIN((size_t) (kv_head_max - kv_head_min), ctx->vtcm_size / lal));
        if (!why && fah_g < 2) why = 7;   // the VTCM below the reserve holds fewer than two head layouts
        if (!why && fah_g > ctx->n_threads) why = 8;
        if (why) { md_ss_fail(ctx, 98, why, (uint32_t) (lal >> 10) | ((uint32_t) (ctx->vtcm_size >> 10) << 16)); return HTP_STATUS_INTERNAL_ERR; }   // no silent stock path
        for (uint32_t j = 0; j < fah_g; j++) {
            struct hmx_fa_context * f = &fxg[j];
            *f = factx;
            uint8_t * const bj = base + (size_t) j * lal;
#define MD_FAH_P(fld, T, off) f->fld = factx.fld ? (T *) (void *) (bj + (size_t) ((uint8_t *) (void *) factx.fld - base)) : NULL; (void) (off)
            MD_FAH_P(vtcm_q_dma, __fp16, 0); MD_FAH_P(vtcm_q_tiles, __fp16, 0); MD_FAH_P(vtcm_o_tiles[0], __fp16, 0); MD_FAH_P(vtcm_o_tiles[1], __fp16, 0);
            MD_FAH_P(vtcm_k_fp16[0], __fp16, 0); MD_FAH_P(vtcm_k_fp16[1], __fp16, 0); MD_FAH_P(vtcm_v_fp16[0], __fp16, 0); MD_FAH_P(vtcm_v_fp16[1], __fp16, 0);
            MD_FAH_P(vtcm_k_tiles[0], __fp16, 0); MD_FAH_P(vtcm_k_tiles[1], __fp16, 0); MD_FAH_P(vtcm_v_tiles[0], __fp16, 0); MD_FAH_P(vtcm_v_tiles[1], __fp16, 0);
            MD_FAH_P(vtcm_s_tiles[0], __fp16, 0); MD_FAH_P(vtcm_s_tiles[1], __fp16, 0); MD_FAH_P(vtcm_p_tiles[0], __fp16, 0); MD_FAH_P(vtcm_p_tiles[1], __fp16, 0);
            MD_FAH_P(vtcm_d_tiles[0], __fp16, 0); MD_FAH_P(vtcm_d_tiles[1], __fp16, 0); MD_FAH_P(vtcm_d_inv_l, __fp16, 0);
            MD_FAH_P(vtcm_m_vec, HVX_Vector, 0); MD_FAH_P(vtcm_l_vec, HVX_Vector, 0); MD_FAH_P(vtcm_s_rowmax, HVX_Vector, 0); MD_FAH_P(vtcm_p_rowsum, HVX_Vector, 0);
            MD_FAH_P(vtcm_row_bufs, HVX_Vector, 0); MD_FAH_P(vtcm_hmx_scales_id, uint8_t, 0); MD_FAH_P(vtcm_hmx_scales_qk, uint8_t, 0);
            MD_FAH_P(vtcm_mask_buf, __fp16, 0); MD_FAH_P(vtcm_slopes, __fp16, 0);
#undef MD_FAH_P
            dma_cache_fa_init(&f->m_cache, (uint8_t *) f->vtcm_mask_buf, L.m_buf_slot_bytes, HMX_FA_DMA_CACHE_SIZE);
            if (j > 0) {   // the setup above initialized copy 0 (the stock layout at base); copies j > 0 get the same contents where the stock path relies on them
                if (factx.md_cp >= 0 || DK_pad != DK || DV_pad != DV) {
                    const size_t kb_ = (size_t) factx.Bc * size_k_row_padded, vb_ = (size_t) factx.Bc * size_v_row_padded;
                    hvx_splat_u8_a((char *) f->vtcm_k_fp16[0], 0, kb_); hvx_splat_u8_a((char *) f->vtcm_k_fp16[1], 0, kb_);
                    hvx_splat_u8_a((char *) f->vtcm_v_fp16[0], 0, vb_); hvx_splat_u8_a((char *) f->vtcm_v_fp16[1], 0, vb_);
                }
                if ((DK_pad != DK || DV_pad != DV) && f->vtcm_q_dma) hvx_splat_u8_a((char *) f->vtcm_q_dma, 0, hex_align_up(factx.g_br * DK * (factx.is_q_fp32 ? sizeof(float) : sizeof(__fp16)), 128));
                hmx_init_column_scales(f->vtcm_hmx_scales_id, Q6_V_vsplat_R(0x3c00));
                hmx_init_column_scales(f->vtcm_hmx_scales_qk, hvx_vec_splat_f16(factx.scale));
            }
        }
        hex_vtcm_dma_fence();   // the zero / scale stores complete before any DMA into the copies
        md_fph_fail = 0;
    }

    // (plan qwen35.kv_tiled): the decode FA of a step reads the tile shadow (on) or rebuilds it (layer epoch older than the batch's)
    md_kvt.on = md_kvt.rebuild = 0; md_kvt.wb_n = md_kvt.wb_rd = md_kvt.st_n = md_kvt.st_rd = 0; md_kvt_fail = 0;
    uint32_t kvt_slot = 0;
    if (ctx->md_kvt_cbase && md_ss.run && md_ss.q && neq1 == 1) {
        const uint64_t ke = k->data + (uint64_t) nek1 * k->nb[1], ve = v->data + (uint64_t) nek1 * v->nb[1];
        const uint32_t why = ctx->md_kvt_err ? 1u : !(k->data >= ctx->md_kvt_cbase && ke <= ctx->md_kvt_cend && v->data >= ctx->md_kvt_cbase && ve <= ctx->md_kvt_cend) ? 2u :
                             factx.md_cp < 0 ? 3u : !pipeline ? 4u : (factx.kvr_k || factx.kvb || factx.kvp) ? 5u :
                             (k->type != HTP_TYPE_F16 || v->type != HTP_TYPE_F16) ? 6u : (DK != DK_pad || DV != DV_pad || DK % 64 || DV % 64 || DK != DV) ? 7u :
                             Bc != 64 ? 8u : nek1 % 64 ? 9u : (!mask || !factx.mask_broadcast) ? 10u : neq3 != 1 ? 11u :
                             (k->nb[2] != size_k_row || v->nb[2] != size_v_row || k->nb[1] != (size_t) n_kv_heads * k->nb[2] || v->nb[1] != (size_t) n_kv_heads * v->nb[2]) ? 12u :
                             q_start_max - q_start_min > Br ? 13u : (size_k_row_padded != size_k_row || size_v_row_padded != size_v_row) ? 14u : 0u;
        if (why) { md_ss_fail(ctx, 96, why, ctx->md_kvt_err); return HTP_STATUS_INTERNAL_ERR; }   // reason 96: the plan's kv_tiled cannot run this FA (no silent stock path)
        while (kvt_slot < md_kvt_nl && md_kvt_l[kvt_slot].k != (uint32_t) k->data) kvt_slot++;
        if (kvt_slot == md_kvt_nl) {
            if (md_kvt_nl >= MD_KVT_MAXL) { md_ss_fail(ctx, 96, 15, md_kvt_nl); return HTP_STATUS_INTERNAL_ERR; }
            md_kvt_l[md_kvt_nl].k = (uint32_t) k->data; md_kvt_l[md_kvt_nl].epoch = 0; md_kvt_nl++;
        }
        if (md_kvt_l[kvt_slot].epoch == ctx->md_kvt_epoch) md_kvt.on = 1; else md_kvt.rebuild = 1;
        md_kvt.cp = factx.md_cp; md_kvt.bc = (uint32_t) Bc; md_kvt.delta = ctx->md_kvt_delta; md_kvt.vt = v;
        md_kvt.vring[0] = (uint8_t *) factx.vtcm_v_fp16[0]; md_kvt.vring[1] = (uint8_t *) factx.vtcm_v_fp16[1];
        md_kvt.vring[2] = (uint8_t *) factx.vtcm_v_tiles[0]; md_kvt.vring[3] = (uint8_t *) factx.vtcm_v_tiles[1];
    }
    if (__builtin_expect(md_fa_dq != 0, 0)) md_q.fa_t[18] += (uint32_t) (HAP_perf_get_qtimer_count() - md_fa_t_entry);   // (record 201): op setup up to the main loop
    // ======== Main loop ========
    for (uint32_t ib3 = 0; ib3 < neq3; ++ib3) {
        const uint32_t im3 = mask ? fastmodulo(ib3, mask->ne[3], &factx.src3_div3) : 0;
        for (uint32_t q_start = q_start_min; q_start < q_start_max; q_start += Br) {
            const uint32_t n_rows_q    = hex_smin(Br, neq1 - q_start);
            const size_t   n_rows_g    = n_rows_q * G;
            const size_t   g_br_actual = hex_align_up(n_rows_g, HMX_FP16_TILE_N_ROWS);
            const size_t   n_row_tiles = g_br_actual / HMX_FP16_TILE_N_ROWS;

            if (fah) {   // K/V heads in lockstep groups of fah_g (see the setup above)
                const uint32_t ik3 = fastdiv(ib3, &kparams->broadcast_rk3), iv3 = fastdiv(ib3, &kparams->broadcast_rv3);
                work_queue_t wq = ctx->work_queue;
                for (uint32_t h0 = kv_head_min; h0 < kv_head_max; h0 += fah_g) {
                    const uint32_t ng = MIN(fah_g, kv_head_max - h0);
                    hmx_fa_qk_job_t qkj[MD_FAH_MAXG][2]; hmx_fa_o_update_job_t ouj[MD_FAH_MAXG][2]; hmx_fa_o_norm_job_t onj[MD_FAH_MAXG];
                    __fp16 * oprev[MD_FAH_MAXG], * ocur[MD_FAH_MAXG], * mvt[MD_FAH_MAXG];
                    // 1. Q, block 0 and its mask, block 1 (per head, on the head's queue, stock order)
                    for (uint32_t j = 0; j < ng; j++) {
                        struct hmx_fa_context * f = &fxg[j]; dma_queue * dq = dma_q; const uint32_t kh = h0 + j;
                        const dma_addr_t q_ptr = q->data + q_start * q->nb[1] + (kh * f->G) * q->nb[2] + ib3 * q->nb[3];
                        const size_t q_row_bytes = q_transposed ? n_rows_q * q_row_bytes_trans_factor : q_row_bytes_untransposed;
                        dma_queue_push_fresh(dq, dma_make_data(f->vtcm_q_dma, q_ptr), q_row_bytes, hex_smax(q_src_stride, q_row_bytes), q_row_bytes, q_transposed ? f->G : n_rows_q);
                        if (f->n_kv_blocks > 0) {
                            md_fa_kv_push(dq, f->vtcm_k_fp16[0], k, 0, kv_rows0, kh * k->nb[2] + ik3 * k->nb[3], size_k_row_padded, size_k_row, f->md_cp, octx);
                            md_fa_kv_push(dq, f->vtcm_v_fp16[0], v, 0, kv_rows0, kh * v->nb[2] + iv3 * v->nb[3], size_v_row_padded, size_v_row, f->md_cp, octx);
                            if (mask) {
                                if (__builtin_expect(f->mask_broadcast, true)) dma_cache_fa_push(dq, &f->m_cache, mask->data + q_start * mask->nb[1] + im3 * mask->nb[3], m_line_bytes, mask->nb[1], kv_rows0 * sizeof(__fp16), n_rows_q);
                                else fa_push_mask_dma_gqa(dq, mask, q_start, im3, 0, kh, G, m_line_bytes, kv_rows0, n_rows_q, f);
                            }
                        }
                    }
                    void * k0[MD_FAH_MAXG], * cv[MD_FAH_MAXG], * nk[MD_FAH_MAXG], * nv[MD_FAH_MAXG]; __fp16 * nm[MD_FAH_MAXG];
                    for (uint32_t j = 0; j < ng; j++) {   // one queue for the group (v75: a thread drives one DMA chain): pops in push order, per head Q, K0, V0, mask0
                        md_fa_pop(dma_q);
                        k0[j] = cv[j] = NULL; mvt[j] = NULL;
                        if (fxg[j].n_kv_blocks > 0) {
                            k0[j] = (void *) md_fa_pop(dma_q).dst;
                            cv[j] = (void *) md_fa_pop(dma_q).dst;
                            if (mask) { if (__builtin_expect(fxg[j].mask_broadcast, true)) mvt[j] = (__fp16 *) md_fa_pop(dma_q).dst; else { fa_pop_mask_dma_gqa(dma_q, G); mvt[j] = fxg[j].vtcm_mask_buf; } }
                        }
                    }
                    md_fph_open(); for (uint32_t j = 0; j < ng; j++) MD_FA_T(10, fa_phase_q_load(&fxg[j], q, q_start, h0 + j, ib3, n_rows_g)); md_fph_flush(wq);
                    for (uint32_t j = 0; j < ng; j++) {
                        MD_FA_T(14, fa_compute_slopes(&fxg[j], h0 + j, n_rows_g));
                        oprev[j] = fxg[j].vtcm_o_tiles[0]; ocur[j] = fxg[j].vtcm_o_tiles[1];
                        if (fxg[j].n_kv_blocks > 1)
                            MD_FA_T(12, fa_prefetch_block(dma_q, k, v, mask, 1, Bc, size_k_row_padded, size_k_row, size_v_row_padded, size_v_row, h0 + j, ik3, h0 + j, iv3, q_start, im3, h0 + j, G, m_line_bytes, n_rows_q, nek1, 1, &fxg[j]));
                    }
                    const size_t k_src_stride = size_k_row_padded / sizeof(__fp16), v_src_stride = size_v_row_padded / sizeof(__fp16);
                    {   // 2. K tiles of block 0, QK(0)
                        md_fph_open(); for (uint32_t j = 0; j < ng; j++) MD_FA_T(6, fa_phase_k_interleave(&fxg[j], kv_rows0, k_src_stride, k0[j], 0, 0)); md_fph_flush(wq);
                        for (uint32_t j = 0; j < ng; j++) {
                            hmx_fa_qk_job_t * jb = &qkj[j][0];
                            jb->q_tiles = fxg[j].vtcm_q_tiles; jb->k_tiles = fxg[j].vtcm_k_tiles[0]; jb->s_tiles = fxg[j].vtcm_s_tiles[0]; jb->n_row_tiles = n_row_tiles;
                            jb->n_col_tiles = hmx_ceil_div(kv_rows0, HMX_FP16_TILE_N_COLS); jb->n_dot_tiles = DK_pad / 32; jb->n_tiles_per_bc = n_tiles_per_bc; jb->hmx_scales = fxg[j].vtcm_hmx_scales_qk;
                            MD_FA_T(13, hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_fa_qk_dot_worker, jb)));
                        }
                    }
                    size_t buf_idx = 0;
                    const uint32_t nkb = factx.n_kv_blocks;
                    for (uint32_t kv_blk = 0; kv_blk < nkb; ++kv_blk) {
                        if (md_fa_dq) md_q.fa_t[11]++;
                        const uint32_t kv_start = kv_blk * Bc, kv_rows = hex_smin(Bc, nek1 - kv_start);
                        const size_t n_col_tiles = hmx_ceil_div(kv_rows, HMX_FP16_TILE_N_COLS);
                        const bool has_next = kv_blk + 1 < nkb;
                        const uint32_t next_start = (kv_blk + 1) * Bc, next_rows = has_next ? hex_smin(Bc, nek1 - next_start) : 0;
                        const size_t next_buf = 1 - buf_idx;
                        for (uint32_t j = 0; j < ng; j++) {   // block b + 1 of every head, in push order (K, V, mask per head); V_b / mask_b came with block b's pops
                            nk[j] = nv[j] = NULL; nm[j] = NULL;
                            if (!has_next) continue;
                            nk[j] = (void *) md_fa_pop(dma_q).dst;
                            nv[j] = (void *) md_fa_pop(dma_q).dst;
                            if (mask) { if (__builtin_expect(fxg[j].mask_broadcast, true)) nm[j] = (__fp16 *) md_fa_pop(dma_q).dst; else { fa_pop_mask_dma_gqa(dma_q, G); nm[j] = fxg[j].vtcm_mask_buf; } }
                        }
                        md_fph_open();   // V tiles of block b and K tiles of block b + 1 of every head: one dispatch
                        for (uint32_t j = 0; j < ng; j++) {
                            MD_FA_T(7, fa_phase_v_interleave(&fxg[j], kv_rows, v_src_stride, cv[j], fxg[j].vtcm_v_tiles[buf_idx], n_tiles_per_bc, kv_start));
                            if (has_next) MD_FA_T(6, fa_phase_k_interleave(&fxg[j], next_rows, k_src_stride, nk[j], next_start, next_buf));
                        }
                        md_fph_flush(wq);
                        if (kv_blk > 0) for (uint32_t j = 0; j < ng; j++) {   // O update of block b - 1 (before QK(b + 1): the HMX pops retire in push order)
                            const size_t pb = 1 - buf_idx; hmx_fa_o_update_job_t * jb = &ouj[j][pb];
                            jb->o_curr = ocur[j]; jb->o_prev = oprev[j]; jb->p_tiles = fxg[j].vtcm_p_tiles[pb]; jb->v_tiles = fxg[j].vtcm_v_tiles[pb]; jb->d_tiles = fxg[j].vtcm_d_tiles[pb];
                            jb->hmx_scales = fxg[j].vtcm_hmx_scales_id; jb->n_row_tiles = n_row_tiles; jb->n_col_tiles = hmx_ceil_div(hex_smin(Bc, nek1 - (kv_blk - 1) * Bc), HMX_FP16_TILE_N_COLS);
                            jb->n_row_tiles_g_br = n_row_tiles_g_br; jb->n_tiles_per_bc = n_tiles_per_bc; jb->DV = DV_pad;
                            MD_FA_T(13, hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_fa_o_update_worker, jb)));
                        }
                        if (has_next) for (uint32_t j = 0; j < ng; j++) {
                            hmx_fa_qk_job_t * jb = &qkj[j][next_buf];
                            jb->q_tiles = fxg[j].vtcm_q_tiles; jb->k_tiles = fxg[j].vtcm_k_tiles[next_buf]; jb->s_tiles = fxg[j].vtcm_s_tiles[next_buf]; jb->n_row_tiles = n_row_tiles;
                            jb->n_col_tiles = hmx_ceil_div(next_rows, HMX_FP16_TILE_N_COLS); jb->n_dot_tiles = DK_pad / 32; jb->n_tiles_per_bc = n_tiles_per_bc; jb->hmx_scales = fxg[j].vtcm_hmx_scales_qk;
                            MD_FA_T(13, hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_fa_qk_dot_worker, jb)));
                        }
                        // HMX queue at this point (oldest first): QK(b) of every head, [OU(b - 1) of every head], [QK(b + 1) of every head]
                        for (uint32_t j = 0; j < ng; j++) MD_FA_T(9, hmx_queue_pop(ctx->hmx_queue));   // QK(b) of head j
                        fa_softmax_args_t sa[MD_FAH_MAXG];
                        md_fph_open();
                        for (uint32_t j = 0; j < ng; j++) {
                            memset(&sa[j], 0, sizeof(sa[j]));
                            sa[j].factx = &fxg[j]; sa[j].buf_idx = buf_idx; sa[j].kv_rows = kv_rows; sa[j].n_rows_g = n_rows_g; sa[j].n_col_tiles = n_col_tiles; sa[j].n_tiles_per_bc = n_tiles_per_bc;
                            sa[j].n_row_tiles = n_row_tiles; sa[j].n_row_tiles_g_br = n_row_tiles_g_br; sa[j].Bc = Bc; sa[j].G = G; sa[j].kv_head = h0 + j; sa[j].kv_start = kv_start; sa[j].q_start = q_start;
                            sa[j].ib3 = ib3; sa[j].has_alibi = (fxg[j].max_bias != 0.0f); sa[j].mask = mask; sa[j].mask_vtcm = mvt[j]; sa[j].mask_vtcm_row_stride = fxg[j].mask_buf_row_stride; sa[j].slopes = fxg[j].vtcm_slopes;
                            MD_FA_T(8, fa_phase_softmax_and_build_d(&fxg[j], &sa[j], n_row_tiles, n_row_tiles_g_br));
                        }
                        md_fph_flush(wq);
                        if (kv_blk > 0) for (uint32_t j = 0; j < ng; j++) { MD_FA_T(9, hmx_queue_pop(ctx->hmx_queue)); hex_swap_ptr((void **) &ocur[j], (void **) &oprev[j]); }   // OU(b - 1)
                        for (uint32_t j = 0; j < ng; j++) { cv[j] = nv[j]; mvt[j] = nm[j]; }   // block b + 1's V / mask for the next iteration
                        if (kv_blk + 2 < nkb) for (uint32_t j = 0; j < ng; j++)
                            MD_FA_T(12, fa_prefetch_block(dma_q, k, v, mask, kv_blk + 2, Bc, size_k_row_padded, size_k_row, size_v_row_padded, size_v_row, h0 + j, ik3, h0 + j, iv3, q_start, im3, h0 + j, G, m_line_bytes, n_rows_q, nek1, buf_idx, &fxg[j]));
                        buf_idx = 1 - buf_idx;
                    }
                    if (nkb > 0) {   // epilogue: O update of the last block, 1 / l, final normalization
                        const uint32_t last_blk = nkb - 1;
                        const size_t last_cols = hmx_ceil_div(hex_smin(Bc, nek1 - last_blk * Bc), HMX_FP16_TILE_N_COLS);
                        for (uint32_t j = 0; j < ng; j++) {
                            hmx_fa_o_update_job_t * jb = &ouj[j][0];
                            jb->o_curr = ocur[j]; jb->o_prev = oprev[j]; jb->p_tiles = fxg[j].vtcm_p_tiles[1 - buf_idx]; jb->v_tiles = fxg[j].vtcm_v_tiles[1 - buf_idx]; jb->d_tiles = fxg[j].vtcm_d_tiles[1 - buf_idx];
                            jb->hmx_scales = fxg[j].vtcm_hmx_scales_id; jb->n_row_tiles = n_row_tiles; jb->n_col_tiles = last_cols; jb->n_row_tiles_g_br = n_row_tiles_g_br; jb->n_tiles_per_bc = n_tiles_per_bc; jb->DV = DV_pad;
                            MD_FA_T(13, hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_fa_o_update_worker, jb)));
                        }
                        for (uint32_t j = 0; j < ng; j++) fa_build_d_diag_inv_l(&fxg[j], n_row_tiles, n_row_tiles_g_br);
                        for (uint32_t j = 0; j < ng; j++) { MD_FA_T(9, hmx_queue_pop(ctx->hmx_queue)); hex_swap_ptr((void **) &ocur[j], (void **) &oprev[j]); }
                    }
                    for (uint32_t j = 0; j < ng; j++) {
                        hmx_fa_o_norm_job_t * jb = &onj[j];
                        jb->o_curr = ocur[j]; jb->o_prev = oprev[j]; jb->d_tiles = fxg[j].vtcm_d_inv_l; jb->hmx_scales = fxg[j].vtcm_hmx_scales_id;
                        jb->n_row_tiles = n_row_tiles; jb->n_row_tiles_g_br = n_row_tiles_g_br; jb->DV = DV_pad;
                        MD_FA_T(13, hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_fa_o_norm_worker, jb)));
                    }
                    for (uint32_t j = 0; j < ng; j++) MD_FA_T(9, hmx_queue_pop(ctx->hmx_queue));
                    md_fph_open(); for (uint32_t j = 0; j < ng; j++) fa_phase_o_store(&fxg[j], dst, ocur[j], q_start, h0 + j, ib3, n_rows_g); md_fph_flush(wq);
                    if (md_fph_fail) { md_ss_fail(ctx, 98, 0x100, 0); return HTP_STATUS_INTERNAL_ERR; }
                }
                continue;
            }
            for (uint32_t kv_head = kv_head_min; kv_head < kv_head_max; ++kv_head) {
                const uint32_t ik2 = kv_head;
                const uint32_t ik3 = fastdiv(ib3, &kparams->broadcast_rk3);
                const uint32_t iv2 = kv_head;
                const uint32_t iv3 = fastdiv(ib3, &kparams->broadcast_rv3);

                // 1. Push Q and KV DMAs for the very first iteration.
                // Subsequent iterations are enqueued early at the end of the previous iteration.
                if (ib3 == 0 && q_start == q_start_min && kv_head == kv_head_min) {
                    const dma_addr_t q_ptr = q->data + q_start * q->nb[1] +
                                            (kv_head * factx.G) * q->nb[2] + ib3 * q->nb[3];
                    const size_t q_row_bytes = q_transposed ? n_rows_q * q_row_bytes_trans_factor : q_row_bytes_untransposed;
                    const size_t n_rows      = q_transposed ? factx.G : n_rows_q;
                    dma_queue_push_fresh(dma_q, dma_make_data(factx.vtcm_q_dma, q_ptr), q_row_bytes, hex_smax(q_src_stride, q_row_bytes), q_row_bytes, n_rows);

                    if (factx.n_kv_blocks > 0 && factx.kvr_k && kv_head != factx.kvr_head0) {   // Q35IDLE FAKVPF: resident already
                        dma_queue_push_single_1d(dma_q, dma_make_data(factx.kvr_k, factx.kvr_k), 0);
                        dma_queue_push_single_1d(dma_q, dma_make_data(factx.kvr_v, factx.kvr_v), 0);
                    } else if (factx.n_kv_blocks > 0 && factx.kvr_k) {   // Q35IDLE FAKVR: block 0 full rows (first pass)
                        dma_queue_push(dma_q, dma_make_data(factx.kvr_k, k->data), kv_rows0 * k->nb[1], kv_rows0 * k->nb[1], kv_rows0 * k->nb[1], 1);
                        dma_queue_push(dma_q, dma_make_data(factx.kvr_v, v->data), kv_rows0 * v->nb[1], kv_rows0 * v->nb[1], kv_rows0 * v->nb[1], 1);
                    } else if (factx.n_kv_blocks > 0) {
                        md_fa_kv_push(dma_q, factx.vtcm_k_fp16[0], k, 0, kv_rows0, ik2 * k->nb[2] + ik3 * k->nb[3], size_k_row_padded, size_k_row, factx.md_cp, octx);
                        md_fa_kv_push(dma_q, factx.vtcm_v_fp16[0], v, 0, kv_rows0, iv2 * v->nb[2] + iv3 * v->nb[3], size_v_row_padded, size_v_row, factx.md_cp, octx);
                    }
                    if (factx.n_kv_blocks > 0) {

                        if (factx.pipeline && mask) {
                            if (__builtin_expect(factx.mask_broadcast, true)) {
                                const dma_addr_t ms_src = mask->data + q_start * mask->nb[1] + im3 * mask->nb[3] + 0;
                                dma_cache_fa_push(dma_q, &factx.m_cache, ms_src, m_line_bytes, mask->nb[1], kv_rows0 * sizeof(__fp16), n_rows_q);
                            } else {
                                fa_push_mask_dma_gqa(dma_q, mask, q_start, im3, 0, kv_head, G, m_line_bytes, kv_rows0, n_rows_q, &factx);
                            }
                        }
                    }
                }

                // 2. Pop Q DMA (blocks until Q is loaded)
                md_fa_pop(dma_q);

                // ---- Load Q block & Initialize per-block state ----
                MD_FA_T(10, fa_phase_q_load(&factx, q, q_start, kv_head, ib3, n_rows_g));

                __fp16 * o_tile_prev = factx.vtcm_o_tiles[0];
                __fp16 * o_tile_curr = factx.vtcm_o_tiles[1];

                // ---- KV block loop with DMA double-buffering ----
                size_t buf_idx = 0;

                htp_trace_event_start(tr_hvx, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) q_start);
                MD_FA_T(14, fa_compute_slopes(&factx, kv_head, n_rows_g));
                htp_trace_event_stop(tr_hvx, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) q_start);

                const size_t k_src_stride = factx.kvr_k ? k->nb[1] / sizeof(__fp16) : size_k_row_padded / sizeof(__fp16);
                const size_t v_src_stride = factx.kvr_k ? v->nb[1] / sizeof(__fp16) : size_v_row_padded / sizeof(__fp16);
                const size_t k_hoff = factx.kvr_k ? (size_t) ik2 * k->nb[2] : 0;   // Q35IDLE FAKVR: head columns in the resident rows
                const size_t v_hoff = factx.kvr_k ? (size_t) iv2 * v->nb[2] : 0;

                hmx_queue_t hmx_q = ctx->hmx_queue;
                void * kvt_kt[2] = { NULL, NULL }, * kvt_vt[2] = { factx.vtcm_v_tiles[0], factx.vtcm_v_tiles[1] };   // (kv_tiled): the K / V tiles the HMX jobs read per buffer index
                const size_t kvt_khoff = (size_t) ik2 * k->nb[2] + (size_t) ik3 * k->nb[3], kvt_vhoff = (size_t) iv2 * v->nb[2] + (size_t) iv3 * v->nb[3];

                if (factx.pipeline) {
                    // Double-buffered job structs because HMX queue runs asynchronously
                    hmx_fa_qk_job_t qk_job[2];
                    hmx_fa_o_update_job_t ou_job[2];

                    // Prefetch block 1 early if there are multiple blocks
                    if (factx.n_kv_blocks > 1) {
                        MD_FA_T(12, fa_prefetch_block(dma_q, k, v, mask, 1, Bc, size_k_row_padded, size_k_row, size_v_row_padded, size_v_row,
                                          ik2, ik3, iv2, iv3, q_start, im3, kv_head, G, m_line_bytes, n_rows_q, nek1, 1, &factx));
                    }
                    if (kvr_deep) {   // Q35IDLE FAKVR: the remaining blocks too, in the stock push order (K, V, mask per block)
                        for (uint32_t b = 2; b < factx.n_kv_blocks; ++b) {
                            MD_FA_T(12, fa_prefetch_block(dma_q, k, v, mask, b, Bc, size_k_row_padded, size_k_row, size_v_row_padded, size_v_row,
                                              ik2, ik3, iv2, iv3, q_start, im3, kv_head, G, m_line_bytes, n_rows_q, nek1, b & 1, &factx));
                        }
                    }

                    // Q35IDLE (FAPREP): retire this pass's K / V / mask descriptors in the stock pop order up front (the masks of
                    // the blocks are kept), and in the first pass prepare the tiles of every head and block in one dispatch
                    __fp16 * kvp_mask[16];
                    if (factx.kvp) {
                        for (uint32_t b = 0; b < factx.n_kv_blocks; ++b) {
                            if (b == 0) md_fa_pop(dma_q);   // K0
                            md_fa_pop(dma_q);               // V_b
                            kvp_mask[b] = NULL;
                            if (mask) {
                                if (__builtin_expect(factx.mask_broadcast, true)) kvp_mask[b] = (__fp16 *) md_fa_pop(dma_q).dst;
                                else { fa_pop_mask_dma_gqa(dma_q, G); kvp_mask[b] = factx.vtcm_mask_buf; }
                            }
                            if (b + 1 < factx.n_kv_blocks) md_fa_pop(dma_q);   // K_{b+1}
                        }
                        if (kv_head == kv_head_min) {
                            fa_allprep_args_t aa = { &factx, n_kv_heads, nek1, 0, (uint32_t) n_tiles_per_bc, k_src_stride, v_src_stride };
                            uint32_t nt = (factx.n_threads > 1 && Bc >= factx.n_threads * 2) ? factx.n_threads : 1;
                            aa.rows_per_t = hex_align_up(hmx_ceil_div(Bc, nt), 2);
                            if (nt > 1) md_fph_run(ctx->work_queue, fa_allprep_thread, &aa, nt, 5); else fa_allprep_thread(1, 0, &aa);
                        }
                    } else {
                    // Prep and start QK-dot(0)
                    void * curr_k0 = (uint8_t *) (void *) md_fa_pop(dma_q).dst + k_hoff;
                    if (!md_kvt.on && !factx.kvr_k) md_fa_cur_fix(ctx, curr_k0, k, 0, kv_rows0, kvt_khoff, size_k_row_padded, size_k_row, factx.md_cp);
                    if (md_kvt.on) { MD_FA_T(6, md_kvt_kfix(dma_q, (uint8_t *) curr_k0, k, 0, kv_rows0, kvt_khoff, size_k_row)); kvt_kt[0] = curr_k0; }   // (kv_tiled)
                    else MD_FA_T(6, fa_phase_k_interleave(&factx, kv_rows0, k_src_stride, curr_k0, 0, 0));
                    if (md_kvt.rebuild) { md_kvt_wb(dma_q, md_kvt_sh(k, 0, kvt_khoff), (const uint8_t *) factx.vtcm_k_tiles[0], (size_t) Bc * size_k_row, (size_t) Bc * size_k_row, 1); md_kvt_drain(dma_q, true); }
                    }

                    qk_job[0].q_tiles        = factx.vtcm_q_tiles;
                    qk_job[0].k_tiles        = factx.kvp ? fa_kvp_k(&factx, kv_head, 0) : md_kvt.on ? (__fp16 *) kvt_kt[0] : factx.vtcm_k_tiles[0];
                    qk_job[0].s_tiles        = factx.vtcm_s_tiles[0];
                    qk_job[0].n_row_tiles    = n_row_tiles;
                    qk_job[0].n_col_tiles    = hmx_ceil_div(kv_rows0, HMX_FP16_TILE_N_COLS);
                    qk_job[0].n_dot_tiles    = DK_pad / 32;
                    qk_job[0].n_tiles_per_bc = n_tiles_per_bc;
                    qk_job[0].hmx_scales     = factx.vtcm_hmx_scales_qk;
                    MD_FA_T(13, hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_qk_dot_worker, &qk_job[0])));

                    for (uint32_t kv_blk = 0; kv_blk < factx.n_kv_blocks; ++kv_blk) {
                        if (md_fa_dq) md_q.fa_t[11]++;
                        const uint32_t kv_start    = kv_blk * Bc;
                        const uint32_t kv_rows     = hex_smin(Bc, nek1 - kv_start);
                        const size_t   n_col_tiles = hmx_ceil_div(kv_rows, HMX_FP16_TILE_N_COLS);

                        // ---- 1. Pop and run V-prep for current block ----
                        __fp16 * current_mask_vtcm = NULL;
                        if (factx.kvp) {   // Q35IDLE FAPREP: tiles prepared, descriptors retired
                            current_mask_vtcm = kvp_mask[kv_blk];
                        } else {
                        void * curr_v = (uint8_t *) (void *) md_fa_pop(dma_q).dst + v_hoff;
                        if (!md_kvt.on && !factx.kvr_k) md_fa_cur_fix(ctx, curr_v, v, kv_start, kv_rows, kvt_vhoff, size_v_row_padded, size_v_row, factx.md_cp);
                        if (md_kvt.on) { MD_FA_T(7, md_kvt_vfix(dma_q, (uint8_t *) curr_v, v, kv_start, kv_rows, kvt_vhoff, size_v_row)); kvt_vt[buf_idx] = curr_v; }   // (kv_tiled)
                        else { MD_FA_T(7, fa_phase_v_interleave(&factx, kv_rows, v_src_stride, curr_v, factx.vtcm_v_tiles[buf_idx], n_tiles_per_bc, kv_start)); kvt_vt[buf_idx] = factx.vtcm_v_tiles[buf_idx]; }
                        if (md_kvt.rebuild) { md_kvt_wb(dma_q, md_kvt_sh(v, kv_start, kvt_vhoff), (const uint8_t *) factx.vtcm_v_tiles[buf_idx], (size_t) Bc * size_v_row, (size_t) Bc * size_v_row, 1); md_kvt_drain(dma_q, true); }
                        if (hrp && kv_head + 1 == kv_head_max) {
                            // Q35KV: last pass: K_b (prepared one block earlier) and V_b are in the HMX tiles now; their records go
                            // back to the agent ring at once (in order), so the ring refills during the rest of the FA
                            const uint32_t k0 = ctx->pf->tile_off + hrp->tile_base + 2 * kv_blk;
                            md_pf_release_tile(ctx->pf, k0); md_pf_release_tile(ctx->pf, k0 + 1);
                            hrel = 2 * (kv_blk + 1);
                        }
                        }

                        // ---- 2. Pop and run mask-prep for current block ----
                        if (mask && !factx.kvp) {
                            if (__builtin_expect(factx.mask_broadcast, true)) {
                                current_mask_vtcm = (__fp16 *) md_fa_pop(dma_q).dst;
                            } else {
                                fa_pop_mask_dma_gqa(dma_q, G);
                                current_mask_vtcm = factx.vtcm_mask_buf;
                            }
                        }

                        // ---- 3. Start HMX O update for block kv_blk - 1 (reads P[1 - buf_idx], V[1 - buf_idx], D) ----
                        // O update relys on the previous block's P and V tiles.
                        // O update MUST be pushed before the next block's QK-dot: hmx_queue_pop() retires the
                        // oldest descriptor, so push order alone decides which pop waits for which job.
                        // If OU went in after QK(i+1), the pop below would retire QK(i+1) and leave
                        // OU(i-1) in flight into the next iteration, where V-prep overwrites V[prev_buf].
                        if (kv_blk > 0) {
                            const size_t prev_buf        = 1 - buf_idx;
                            ou_job[prev_buf].o_curr      = o_tile_curr;
                            ou_job[prev_buf].o_prev      = o_tile_prev;
                            ou_job[prev_buf].p_tiles     = factx.vtcm_p_tiles[prev_buf];
                            ou_job[prev_buf].v_tiles     = factx.kvp ? fa_kvp_v(&factx, kv_head, kv_blk - 1) : (__fp16 *) kvt_vt[prev_buf];
                            ou_job[prev_buf].d_tiles     = factx.vtcm_d_tiles[prev_buf];
                            ou_job[prev_buf].hmx_scales  = factx.vtcm_hmx_scales_id;
                            ou_job[prev_buf].n_row_tiles = n_row_tiles;
                            ou_job[prev_buf].n_col_tiles =
                                hmx_ceil_div(hex_smin(Bc, nek1 - (kv_blk - 1) * Bc), HMX_FP16_TILE_N_COLS);
                            ou_job[prev_buf].n_row_tiles_g_br = n_row_tiles_g_br;
                            ou_job[prev_buf].n_tiles_per_bc   = n_tiles_per_bc;
                            ou_job[prev_buf].DV               = DV_pad;
                            MD_FA_T(13, hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_o_update_worker, &ou_job[prev_buf])));
                        }

                        // ---- 4. Pop and run K-prep for next block & push next QK-dot ----
                        if (kv_blk + 1 < factx.n_kv_blocks) {
                            const uint32_t next_start = (kv_blk + 1) * Bc;
                            const uint32_t next_rows  = hex_smin(Bc, nek1 - next_start);
                            const size_t   next_buf   = 1 - buf_idx;

                            if (!factx.kvp) {
                            void * next_k = (uint8_t *) (void *) md_fa_pop(dma_q).dst + k_hoff;
                            if (!md_kvt.on && !factx.kvr_k) md_fa_cur_fix(ctx, next_k, k, next_start, next_rows, kvt_khoff, size_k_row_padded, size_k_row, factx.md_cp);
                            if (md_kvt.on) { MD_FA_T(6, md_kvt_kfix(dma_q, (uint8_t *) next_k, k, next_start, next_rows, kvt_khoff, size_k_row)); kvt_kt[next_buf] = next_k; }   // (kv_tiled)
                            else MD_FA_T(6, fa_phase_k_interleave(&factx, next_rows, k_src_stride, next_k, next_start, next_buf));
                            if (md_kvt.rebuild) { md_kvt_wb(dma_q, md_kvt_sh(k, next_start, kvt_khoff), (const uint8_t *) factx.vtcm_k_tiles[next_buf], (size_t) Bc * size_k_row, (size_t) Bc * size_k_row, 1); md_kvt_drain(dma_q, true); }
                            }

                            qk_job[next_buf].q_tiles        = factx.vtcm_q_tiles;
                            qk_job[next_buf].k_tiles        = factx.kvp ? fa_kvp_k(&factx, kv_head, kv_blk + 1) : md_kvt.on ? (__fp16 *) kvt_kt[next_buf] : factx.vtcm_k_tiles[next_buf];
                            qk_job[next_buf].s_tiles        = factx.vtcm_s_tiles[next_buf];
                            qk_job[next_buf].n_row_tiles    = n_row_tiles;
                            qk_job[next_buf].n_col_tiles    = hmx_ceil_div(next_rows, HMX_FP16_TILE_N_COLS);
                            qk_job[next_buf].n_dot_tiles    = DK_pad / 32;
                            qk_job[next_buf].n_tiles_per_bc = n_tiles_per_bc;
                            qk_job[next_buf].hmx_scales     = factx.vtcm_hmx_scales_qk;
                            MD_FA_T(13, hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_qk_dot_worker, &qk_job[next_buf])));
                        }

                        // ---- 5. Wait for current block's QK-dot to finish ----
                        MD_FA_T(9, hmx_queue_pop(hmx_q));

                        // ---- 6. Phase 2: softmax + build_D ----
                        fa_softmax_args_t sargs;
                        memset(&sargs, 0, sizeof(sargs));
                        sargs.factx                = &factx;
                        sargs.buf_idx              = buf_idx;
                        sargs.kv_rows              = kv_rows;
                        sargs.n_rows_g             = n_rows_g;
                        sargs.n_col_tiles          = n_col_tiles;
                        sargs.n_tiles_per_bc       = n_tiles_per_bc;
                        sargs.n_row_tiles          = n_row_tiles;
                        sargs.n_row_tiles_g_br     = n_row_tiles_g_br;
                        sargs.Bc                   = Bc;
                        sargs.G                    = G;
                        sargs.kv_head              = kv_head;
                        sargs.kv_start             = kv_start;
                        sargs.q_start              = q_start;
                        sargs.ib3                  = ib3;
                        sargs.has_alibi            = (factx.max_bias != 0.0f);
                        sargs.mask                 = mask;
                        sargs.mask_vtcm            = current_mask_vtcm;
                        sargs.mask_vtcm_row_stride = factx.mask_buf_row_stride;
                        sargs.slopes               = factx.vtcm_slopes;

                        // Run Softmax on HVX (blocking call)
                        MD_FA_T(8, fa_phase_softmax_and_build_d(&factx, &sargs, n_row_tiles, n_row_tiles_g_br));

                        // Wait for HMX O update for block kv_blk - 1 to finish
                        if (kv_blk > 0) {
                            MD_FA_T(9, hmx_queue_pop(hmx_q));
                            hex_swap_ptr((void **) &o_tile_curr, (void **) &o_tile_prev);
                        }

                        // Prefetch block kv_blk + 2
                        if (!kvr_deep && kv_blk + 2 < factx.n_kv_blocks) {
                            MD_FA_T(12, fa_prefetch_block(dma_q, k, v, mask, kv_blk + 2, Bc, size_k_row_padded, size_k_row, size_v_row_padded, size_v_row,
                                              ik2, ik3, iv2, iv3, q_start, im3, kv_head, G, m_line_bytes, n_rows_q, nek1, buf_idx, &factx));
                        }

                        buf_idx = 1 - buf_idx;
                    }

                    // Epilogue
                    if (factx.n_kv_blocks > 0) {
                        const uint32_t last_blk = factx.n_kv_blocks - 1;
                        const size_t last_cols  = hmx_ceil_div(hex_smin(Bc, nek1 - last_blk * Bc), HMX_FP16_TILE_N_COLS);
                        ou_job[0].o_curr           = o_tile_curr;
                        ou_job[0].o_prev           = o_tile_prev;
                        ou_job[0].p_tiles          = factx.vtcm_p_tiles[1 - buf_idx];
                        ou_job[0].v_tiles          = factx.kvp ? fa_kvp_v(&factx, kv_head, last_blk) : (__fp16 *) kvt_vt[1 - buf_idx];
                        ou_job[0].d_tiles          = factx.vtcm_d_tiles[1 - buf_idx];
                        ou_job[0].hmx_scales       = factx.vtcm_hmx_scales_id;
                        ou_job[0].n_row_tiles      = n_row_tiles;
                        ou_job[0].n_col_tiles      = last_cols;
                        ou_job[0].n_row_tiles_g_br = n_row_tiles_g_br;
                        ou_job[0].n_tiles_per_bc   = n_tiles_per_bc;
                        ou_job[0].DV               = DV_pad;
                        MD_FA_T(13, hmx_queue_push(hmx_q, hmx_queue_make_desc(hmx_fa_o_update_worker, &ou_job[0])));

                        // Overlapped: run HVX build diag inv L while HMX is busy executing the update
                        htp_trace_event_start(tr_hvx, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) q_start);
                        MD_FA_T(14, fa_build_d_diag_inv_l(&factx, n_row_tiles, n_row_tiles_g_br));
                        htp_trace_event_stop(tr_hvx, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) q_start);
                        MD_FA_T(9, hmx_queue_pop(hmx_q));

                        hex_swap_ptr((void **) &o_tile_curr, (void **) &o_tile_prev);
                    }

                } else {
                    // Fallback path
                    for (uint32_t kv_blk = 0; kv_blk < factx.n_kv_blocks; ++kv_blk) {
                        if (md_fa_dq) md_q.fa_t[11]++;
                        const uint32_t kv_start    = kv_blk * Bc;
                        const uint32_t kv_rows     = hex_smin(Bc, nek1 - kv_start);
                        const size_t   n_col_tiles = hmx_ceil_div(kv_rows, HMX_FP16_TILE_N_COLS);

                        if (mask) {
                            if (__builtin_expect(factx.mask_broadcast, true)) {
                                const dma_addr_t ms_src = mask->data + q_start * mask->nb[1] + im3 * mask->nb[3] + kv_start * sizeof(__fp16);
                                dma_cache_fa_push(dma_q, &factx.m_cache, ms_src, m_line_bytes, mask->nb[1], kv_rows * sizeof(__fp16), n_rows_q);
                            } else {
                                fa_push_mask_dma_gqa(dma_q, mask, q_start, im3, kv_start, kv_head, G, m_line_bytes, kv_rows, n_rows_q, &factx);
                            }
                        }

                        if (kv_blk + 1 < factx.n_kv_blocks) {
                            const uint32_t  prefetch_start = (kv_blk + 1) * Bc;
                            const uint32_t  prefetch_rows  = hex_smin(Bc, nek1 - prefetch_start);
                            const size_t    prefetch_buf   = 1 - buf_idx;
                            md_fa_kv_push(dma_q, factx.vtcm_k_fp16[prefetch_buf], k, prefetch_start, prefetch_rows, ik2 * k->nb[2] + ik3 * k->nb[3], size_k_row_padded, size_k_row, factx.md_cp, octx);
                            md_fa_kv_push(dma_q, factx.vtcm_v_fp16[prefetch_buf], v, prefetch_start, prefetch_rows, iv2 * v->nb[2] + iv3 * v->nb[3], size_v_row_padded, size_v_row, factx.md_cp, octx);
                        }

                        // Wait for current K DMA and interleave
                        void * curr_k = (void *) md_fa_pop(dma_q).dst;
                        if (!factx.kvr_k) md_fa_cur_fix(ctx, curr_k, k, kv_start, kv_rows, (size_t) ik2 * k->nb[2] + (size_t) ik3 * k->nb[3], size_k_row_padded, size_k_row, factx.md_cp);
                        MD_FA_T(6, fa_phase_k_interleave(&factx, kv_rows, k_src_stride, curr_k, kv_start, 0));

                        {
                            qk_job.q_tiles        = factx.vtcm_q_tiles;
                            qk_job.k_tiles        = factx.vtcm_k_tiles[0];
                            qk_job.s_tiles        = factx.vtcm_s_tiles[0];
                            qk_job.n_row_tiles    = n_row_tiles;
                            qk_job.n_col_tiles    = n_col_tiles;
                            qk_job.n_dot_tiles    = (size_t) (DK_pad / 32);
                            qk_job.n_tiles_per_bc = n_tiles_per_bc;
                            qk_job.hmx_scales     = factx.vtcm_hmx_scales_qk;

                            MD_FA_T(13, hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_fa_qk_dot_worker, &qk_job)));
                            MD_FA_T(9, hmx_queue_pop(ctx->hmx_queue));
                        }

                        // Wait for current V DMA and interleave
                        void * curr_v = (void *) md_fa_pop(dma_q).dst;
                        if (!factx.kvr_k) md_fa_cur_fix(ctx, curr_v, v, kv_start, kv_rows, (size_t) iv2 * v->nb[2] + (size_t) iv3 * v->nb[3], size_v_row_padded, size_v_row, factx.md_cp);
                        MD_FA_T(7, fa_phase_v_interleave(&factx, kv_rows, v_src_stride, curr_v, factx.vtcm_v_tiles[0], n_tiles_per_bc, kv_start));

                        // ---- Phase 3: softmax + build_D ----
                        __fp16 * current_mask_vtcm = NULL;
                        if (mask) {
                            if (__builtin_expect(factx.mask_broadcast, true)) {
                                current_mask_vtcm = (__fp16 *) md_fa_pop(dma_q).dst;
                            } else {
                                fa_pop_mask_dma_gqa(dma_q, G);
                                current_mask_vtcm = factx.vtcm_mask_buf;
                            }
                        }

                        fa_softmax_args_t sargs;
                        memset(&sargs, 0, sizeof(sargs));
                        sargs.factx                = &factx;
                        sargs.kv_rows              = kv_rows;
                        sargs.n_rows_g             = n_rows_g;
                        sargs.n_col_tiles          = n_col_tiles;
                        sargs.n_tiles_per_bc       = n_tiles_per_bc;
                        sargs.n_row_tiles          = n_row_tiles;
                        sargs.n_row_tiles_g_br     = n_row_tiles_g_br;
                        sargs.Bc                   = Bc;
                        sargs.G                    = G;
                        sargs.kv_head              = kv_head;
                        sargs.kv_start             = kv_start;
                        sargs.q_start              = q_start;
                        sargs.ib3                  = ib3;
                        sargs.has_alibi            = (factx.max_bias != 0.0f);
                        sargs.mask                 = mask;
                        sargs.mask_vtcm            = current_mask_vtcm;
                        sargs.mask_vtcm_row_stride = factx.mask_buf_row_stride;
                        sargs.slopes               = factx.vtcm_slopes;
                        MD_FA_T(8, fa_phase_softmax_and_build_d(&factx, &sargs, n_row_tiles, n_row_tiles_g_br));

                        {
                            ou_job.o_curr           = o_tile_curr;
                            ou_job.o_prev           = o_tile_prev;
                            ou_job.p_tiles          = factx.vtcm_p_tiles[0];
                            ou_job.v_tiles          = factx.vtcm_v_tiles[0];
                            ou_job.d_tiles          = factx.vtcm_d_tiles[0];
                            ou_job.hmx_scales       = factx.vtcm_hmx_scales_id;
                            ou_job.n_row_tiles      = n_row_tiles;
                            ou_job.n_col_tiles      = n_col_tiles;
                            ou_job.n_row_tiles_g_br = n_row_tiles_g_br;
                            ou_job.n_tiles_per_bc   = n_tiles_per_bc;
                            ou_job.DV               = DV_pad;

                            MD_FA_T(13, hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_fa_o_update_worker, &ou_job)));
                            if (kv_blk + 1 == factx.n_kv_blocks) {
                                // Overlapped: run HVX build diag inv L while HMX is busy executing the update
                                htp_trace_event_start(tr_hvx, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) q_start);
                                MD_FA_T(14, fa_build_d_diag_inv_l(&factx, n_row_tiles, n_row_tiles_g_br));
                                htp_trace_event_stop(tr_hvx, HTP_TRACE_EVT_HVX_O_PROC, (uint16_t) q_start);
                            }
                            MD_FA_T(9, hmx_queue_pop(ctx->hmx_queue));

                            hex_swap_ptr((void **) &o_tile_curr, (void **) &o_tile_prev);
                        }

                        buf_idx = 1 - buf_idx;
                    }
                }

                // Enqueue DMAs for the next iteration early so they overlap with O-PROC
                uint32_t next_kv_head = kv_head + 1;
                uint32_t next_q_start = q_start;
                uint32_t next_ib3     = ib3;
                if (next_kv_head >= kv_head_max) {
                    next_kv_head = kv_head_min;
                    next_q_start = q_start + Br;
                    if (next_q_start >= q_start_max) {
                        next_q_start = q_start_min;
                        next_ib3     = ib3 + 1;
                    }
                }
                bool has_next = (next_ib3 < neq3);

                if (has_next) {
                    const uint32_t next_n_rows_q = hex_smin(Br, neq1 - next_q_start);
                    const dma_addr_t next_q_ptr = q->data + next_q_start * q->nb[1] + (next_kv_head * factx.G) * q->nb[2] + next_ib3 * q->nb[3];
                    const size_t next_q_row_bytes = q_transposed ? next_n_rows_q * q_row_bytes_trans_factor : q_row_bytes_untransposed;
                    const size_t next_n_rows      = q_transposed ? factx.G : next_n_rows_q;
                    dma_queue_push_fresh(dma_q, dma_make_data(factx.vtcm_q_dma, next_q_ptr), next_q_row_bytes, hex_smax(q_src_stride, next_q_row_bytes), next_q_row_bytes, next_n_rows);

                    if (factx.n_kv_blocks > 0) {
                        const uint32_t next_ik2 = next_kv_head;
                        const uint32_t next_iv2 = next_kv_head;
                        uint32_t next_ik3 = ik3;
                        uint32_t next_iv3 = iv3;
                        if (next_ib3 != ib3) {
                            next_ik3 = fastdiv(next_ib3, &kparams->broadcast_rk3);
                            next_iv3 = fastdiv(next_ib3, &kparams->broadcast_rv3);
                        }

                        if (factx.kvr_k) {   // Q35IDLE FAKVR: later passes read the resident rows (one Q block: never the first pass)
                            dma_queue_push_single_1d(dma_q, dma_make_data(factx.kvr_k, factx.kvr_k), 0);
                            dma_queue_push_single_1d(dma_q, dma_make_data(factx.kvr_v, factx.kvr_v), 0);
                        } else {
                        md_fa_kv_push(dma_q, factx.vtcm_k_fp16[0], k, 0, kv_rows0, next_ik2 * k->nb[2] + next_ik3 * k->nb[3], size_k_row_padded, size_k_row, factx.md_cp, octx);
                        md_fa_kv_push(dma_q, factx.vtcm_v_fp16[0], v, 0, kv_rows0, next_iv2 * v->nb[2] + next_iv3 * v->nb[3], size_v_row_padded, size_v_row, factx.md_cp, octx);
                        }

                        if (factx.pipeline && mask) {
                            uint32_t next_im3 = im3;
                            if (next_ib3 != ib3) {
                                next_im3 = fastmodulo(next_ib3, mask->ne[3], &factx.src3_div3);
                            }
                            if (__builtin_expect(factx.mask_broadcast, true)) {
                                const dma_addr_t ms_src = mask->data + next_q_start * mask->nb[1] + next_im3 * mask->nb[3] + 0;
                                dma_cache_fa_push(dma_q, &factx.m_cache, ms_src, m_line_bytes, mask->nb[1], kv_rows0 * sizeof(__fp16), next_n_rows_q);
                            } else {
                                fa_push_mask_dma_gqa(dma_q, mask, next_q_start, next_im3, 0, next_kv_head, G, m_line_bytes, kv_rows0, next_n_rows_q, &factx);
                            }
                        }
                    }
                }

                // ---- Final normalization ----
                {
                    on_job.o_curr           = o_tile_curr;
                    on_job.o_prev           = o_tile_prev;
                    on_job.d_tiles          = factx.vtcm_d_inv_l;
                    on_job.hmx_scales       = factx.vtcm_hmx_scales_id;
                    on_job.n_row_tiles      = n_row_tiles;
                    on_job.n_row_tiles_g_br = n_row_tiles_g_br;
                    on_job.DV               = DV_pad;
                    MD_FA_T(13, hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_fa_o_norm_worker, &on_job)));
                    MD_FA_T(9, hmx_queue_pop(ctx->hmx_queue));
                }

                // ---- Store O block ----
                MD_FA_T(15, fa_phase_o_store(&factx, dst, o_tile_curr, q_start, kv_head, ib3, n_rows_g));
            }
        }
    }

    if (__builtin_expect(md_fa_dq != 0, 0)) md_fa_t_loopend = HAP_perf_get_qtimer_count();
    if (md_kvt.on || md_kvt.rebuild) {   // (kv_tiled): every write-back complete before the op ends; a rebuilt layer is current for this epoch
        md_kvt_drain(dma_q, false);
        if (md_kvt_fail || md_kvt.st_rd != md_kvt.st_n) { md_ss_fail(ctx, 96, 16, md_kvt_fail | (md_kvt.st_n - md_kvt.st_rd) << 16); md_kvt.on = md_kvt.rebuild = 0; return HTP_STATUS_INTERNAL_ERR; }
        if (md_kvt.rebuild) md_kvt_l[kvt_slot].epoch = ctx->md_kvt_epoch;
        md_kvt.on = md_kvt.rebuild = 0;
    }
    if (hrp) {   // Q35KV: every HMX job and interleave pass that read the records is complete: back to the agent ring
        struct md_pf_state * pf = ctx->pf;
        const uint32_t k0 = pf->tile_off + hrp->tile_base;
        for (uint32_t j = hrel; j < hrp->n_tiles; j++) md_pf_release_tile(pf, k0 + j);
        atomic_fetch_add_explicit(&hrp->consumed, hrp->n_tiles, memory_order_acq_rel);
    }
    if (factx.md_cp >= 0) {   // SD item 4: every kept row was built into its block exactly by construction (each head's block holding p was pushed); the registry belongs to the next layer
        if (md_cur.used != (1u << md_cur.n) - 1u) md_ss_fail(ctx, 79, md_cur.used, 0x20000u | md_cur.n);
        md_cur.n = 0; md_cur.used = 0;
    }

    return HTP_STATUS_OK;
}

// ringbits debug (HTP_MD_OPHASH + host GGML_HEXAGON_MDFASELF=m -> kparams->flags = 0x80 | m): recompute an HMX FA with
// another Q blocking (same Bc) into a scratch buffer and compare it with the real output per (token, head) row.
// md_fa_cmp[] (copied by main.c into the op's profile words): [0] differing rows, [1..3] the first three as token << 8 | head,
// [4] differing f32 words, [5] max f32 bit difference, [6] Br | flags << 16.
// m: 0 = windows of 128 tokens from 0; 1 = the real Q blocks [k Br, (k+1) Br), each computed alone (fresh kernel state);
// 2 = windows of 128 tokens from Br; >= 8 = windows of 128 tokens from (m - 8) * 8 (earlier rows not compared)
uint32_t md_fa_cmp[8];
static void md_hmx_fa_selfcheck(struct htp_ops_context * octx) {
    const struct htp_fa_kernel_params * kp = (const struct htp_fa_kernel_params *) octx->kernel_params;
    const struct htp_tensor * dst = octx->dst;
    memset(md_fa_cmp, 0, sizeof(md_fa_cmp));
    md_fa_cmp[6] = kp->Br | ((uint32_t) kp->flags << 16);
    if (dst->type != HTP_TYPE_F32 || dst->ne[3] != 1 || octx->ctx->mdev.count > 1) { md_fa_cmp[0] = 0xfffffffeu; return; }
    const uint32_t mode = kp->flags & 0x7f;
    const uint32_t W = mode == 1 ? kp->Br : 128, per_tok = dst->nb[2] / 4, n_tok = dst->ne[2], n_h = dst->ne[1];
    static uint8_t * buf = NULL;
    static size_t cap = 0;
    const size_t need = (size_t) W * dst->nb[2];
    if (need > cap) { free(buf); buf = memalign(128, need); cap = buf ? need : 0; }
    if (!buf) { md_fa_cmp[0] = 0xffffffffu; return; }
    int32_t save[HTP_OP_MAX_KERN_PARAMS];
    memcpy(save, octx->kernel_params, sizeof(save));
    struct htp_fa_kernel_params * k2 = (struct htp_fa_kernel_params *) octx->kernel_params;
    k2->Br = (uint16_t) W;
    k2->u.hmx.g_br = (kp->G * W + 31) & ~31u;
    struct htp_tensor d2 = *dst;
    uint32_t nd = 0, nw = 0, mx = 0, nl = 0;
    uint32_t lst[3] = { 0xffffffffu, 0xffffffffu, 0xffffffffu };
    // DMACOH[diag]: FA diagnostic (compare / fp64 reference MDFACHK / MDFAREC records), not in production plans
    const int32_t * a = (const int32_t *) (uintptr_t) dst->data;
    const int32_t * b = (const int32_t *) buf;
    const uint32_t w_first = mode == 2 ? ((const struct htp_fa_kernel_params *) save)->Br : mode >= 8 ? (mode - 8) * 8 : 0;
    // mode >= 8: windows of W rows starting at (mode - 8) * 8 tokens (rows before the start are not compared)
    for (uint32_t w0 = w_first; w0 < n_tok; w0 += W) {
        d2.data = (uint64_t) (uintptr_t) buf - (uint64_t) w0 * dst->nb[2];
        octx->dst = &d2;
        md_fa_win0 = w0; md_fa_win1 = w0 + W;
        const int rc = hmx_flash_attn_ext(octx);
        md_fa_win0 = md_fa_win1 = 0;
        octx->dst = dst;
        if (rc != HTP_STATUS_OK) { md_fa_cmp[0] = 0xfffffff0u | (uint32_t) rc; break; }
        qurt_mem_cache_clean((qurt_addr_t) buf, need, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
        for (uint32_t t = w0; t < n_tok && t < w0 + W; t++) {
            for (uint32_t h = 0; h < n_h; h++) {
                uint32_t d = 0;
                for (uint32_t j = 0; j < dst->ne[0]; j++) {
                    const uint32_t o = t * per_tok + h * (dst->nb[1] / 4) + j;
                    const int32_t x = a[o], y = b[o - w0 * per_tok];
                    if (x != y) { d++; const uint32_t u = (uint32_t) (x > y ? x - y : y - x); if (u > mx) mx = u; }
                }
                if (d) { nd++; nw += d; if (nl < 3) lst[nl++] = t << 8 | h; }
            }
        }
    }
    memcpy(octx->kernel_params, save, sizeof(save));
    if (md_fa_cmp[0] == 0) { md_fa_cmp[0] = nd; md_fa_cmp[1] = lst[0]; md_fa_cmp[2] = lst[1]; md_fa_cmp[3] = lst[2]; md_fa_cmp[4] = nw; md_fa_cmp[5] = mx; }
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------------------
// (plan kernels.fa x): one-token decode FA at head_dim 256 (Qwen3.5) on HVX, GQA-batched.
// The HMX FA spends ~8x the work on per-(head, block) fixed costs for this 4-row problem (Q padded to a 32-row tile, K / V tile interleave, tile softmax).
// Here: work item = (KV head, segment of the 64-position KV blocks); per item the G (<= 4) query rows of that KV head are computed together:
//   QK  md_qkx256_block{1,2,4} (md-qkx.c: four 64-lane products per K row, K rows loaded once for the G rows),
//   softmax per block: the x bodies' md_fa_bo_sfm{1,2,4}x (f16, default) or md_fa_sfm_exact (plan kernels.fa_softmax f32),
//   PV  md_pvx{1,2,4} on the two 128-dim halves of V (independent output halves; the same exact PV body as head_dim 128),
// K / V blocks DMA'd row-major per KV head into two staging buffers (block b + 2 issued after block b is computed), row p (current token) from the
// SET_ROWS slot (SD item 4, as the HMX FA), the mask row of the segment once per item. The item's partial (M, S, f32 accumulator) per row goes to
// VTCM; the last item of a KV head (atomic count) merges the segments: M = max M_s, w_s = exp(M_s - M), O = sum w_s acc_s / sum w_s S_s.
// Exactness: class E (exact math, a reduction order of its own: per-row 4-product qf32 chain, split-K over n_seg segments). n_seg = clamp(threads / KV heads, 1, blocks).
// No fallback: a shape outside this kernel ends the op with NO_SUPPORT and step failure 46 (arg = reason); the host never converts such an op for it.
void md_qkx256_block1(const uint8_t * const * q, const uint8_t * k_base, size_t k_rs, float scale, HVX_Vector * out);
void md_qkx256_block2(const uint8_t * const * q, const uint8_t * k_base, size_t k_rs, float scale, HVX_Vector * out);
void md_qkx256_block4(const uint8_t * const * q, const uint8_t * k_base, size_t k_rs, float scale, HVX_Vector * out);

#define MD_X256_MAX_KVH 16
static uint32_t md_x256_seg_thr;   // set per op from md_tail2 (the leaf bench keeps the default rule)
struct md_x256 {
    const struct htp_ops_context * octx;   // NULL in the leaf bench
    dma_addr_t kd, vd, md;                 // K / V / mask data in DDR (op)
    const uint8_t * lk, * lv, * lm;        // leaf bench: K / V windows and the mask row in VTCM (row stride k_nb1); NULL in the op
    const uint8_t * q[MD_X256_MAX_KVH * FA_X256_G_MAX];   // Q rows (f32 or f16)
    uint8_t * o[MD_X256_MAX_KVH * FA_X256_G_MAX];         // output rows
    uint32_t n_kvh, G, n_blocks, n_seg, n_items, n_kv;
    size_t k_nb1, k_nb2, v_nb1, v_nb2;
    float scale;
    bool sfx, has_mask, q_f32, dst_f32;
    int32_t cp;                            // current position (SD item 4 slots), -1: none
    kvl_fa_qk_fn qk;                       // (plan kernels.kvl.fa_qk256): the selected QK body of this G, NULL = md_qkx256_block<G> (the default)
    kvl_fa_pv_fn pv;                       // (plan kernels.kvl.fa_pv256): the selected PV body (both 128-dim halves in one call), NULL = md_pvx<G> on each half
    uint8_t * vt;                          // thread areas, then the partials
    struct fa_x256_layout L;
    struct htp_context * ctx;
    atomic_uint done[MD_X256_MAX_KVH];
    atomic_uint bad;
    // (qwen35.kv records = HTP_IDLE_HKVS on the x256 FA): K / V blocks are the agent's kind-1 records (block b = records rk0 + 2 b (K), + 1 (V), 64 full rows
    // all KV heads, row stride k_nb1), consumed in plan order by thread b % T (all KV heads of the block, then released); fix-up of the rows this step's SET_ROWS wrote
    struct md_pf_plan * rp;                // NULL: per-thread DMA path
    bool agent_in;                         // a4k22: the DMA agent is one of the op's threads (it issues, the other T = n_threads - 1 consume)
    uint32_t rk0, n_fix;
    struct { uint16_t blk, kv; uint32_t off, bytes; uint64_t src; } fix[16];
    // (plan kernels.fa x + fa_qk hmx + fa_hq_pv + fa_hq_sfm; HTP_APOLL_FAHQSFM): per-thread DMA of 64-row blocks of ALL KV heads, QK / softmax / PV of all heads
    // as the block-split path (md_hq_*: one HMX QK and one HMX PV product per block, softmax in the transposed layout); thread t owns segment t of the blocks
    bool hq;
    size_t hq_stride, hq_off_v, hq_off_m, hq_off_q, hq_off_t;   // per-thread area: K slots (2 x 64 rows x k_nb1) | V slots | mask | Q rows (f16) | HQ tiles (2 KiB aligned)
    uint32_t hq_nk, hq_gk;                                       // K tiles per 32 rows of one group (gk x 8); KV heads per group (<= 2)
    bool hq_pv;                                                  // PV on HMX (kernels.fa_hq_pv; false: P x V on HVX, f32 accumulation)
    bool hq_2p;                                                  // diagnostic (env MDFAHQDG on the x256 HQ path): every unit centered on its own raw max (two QK products)
    bool hq_s8;                                                  // <= 8 heads: the packed softmax md_hq_sfmT8 (env MDFAHQ2P forces md_hq_sfmT: A/B switch)
};

// row p of KV head kvh (K: t = 0, V: t = 1) from the SET_ROWS slot into the staging block (thread-safe: the used bits are set atomically)
static void md_x256_cur_row(struct md_x256 * x, uint32_t t, uint32_t kvh, uint8_t * blk, uint32_t b) {
    const uint64_t a = (t ? x->vd + (uint64_t) x->cp * x->v_nb1 + (uint64_t) kvh * x->v_nb2 : x->kd + (uint64_t) x->cp * x->k_nb1 + (uint64_t) kvh * x->k_nb2);
    uint32_t e = 0;
    while (e < md_cur.n && e < MD_CUR_N && !(md_cur.addr[e] <= a && a + 512 <= md_cur.addr[e] + md_cur.bytes[e])) e++;
    const uint8_t * s = (e < md_cur.n && e < MD_CUR_N) ? md_cur_slot(e) : NULL;
    if (!s) { md_ss_fail(x->ctx, 79, (uint32_t) x->cp, 0x80000u | (t << 8) | kvh); atomic_fetch_or(&x->bad, 1u); return; }   // no DDR fallback
    // DMACOH[private]: the slot is the VTCM copy SET_ROWS kept (stored by its workers before this op; ordered by the work-queue barrier)
    memcpy(blk + (size_t) ((uint32_t) x->cp - 64u * b) * 512, s + (a - md_cur.addr[e]), 512);   // read by this thread's QK / PV next (same-thread store -> load)
    __atomic_fetch_or(&md_cur.used, 1u << e, __ATOMIC_RELAXED);
    asm volatile("syncht" ::: "memory");   // the row stores are complete before the HVX loads of QK / PV read the block (as md_fa_cur_fix)
}

static inline void md_x256_push(struct md_x256 * x, dma_queue * q, uint8_t * thr, uint32_t kvh, uint32_t b, uint32_t slot) {
    const uint64_t ko = (uint64_t) b * 64 * x->k_nb1 + (uint64_t) kvh * x->k_nb2, vo = (uint64_t) b * 64 * x->v_nb1 + (uint64_t) kvh * x->v_nb2;
    dma_queue_push(q, dma_make_data(thr + x->L.off_k + slot * 64 * 512, x->kd + ko), 512, x->k_nb1, 512, 64);
    dma_queue_push(q, dma_make_data(thr + x->L.off_v + slot * 64 * 512, x->vd + vo), 512, x->v_nb1, 512, 64);
}

// merge of the n_seg partials of each row of KV head kvh (segment order 0..n_seg-1) and the output rows
MD_HOTZ
static __attribute__((noinline)) void md_x256_merge(struct md_x256 * x, uint32_t kvh, HVX_Vector * o) {   // o: 8 vectors of the merging thread's VTCM state area
    const uint32_t G = x->G;
    for (uint32_t g = 0; g < G; g++) {
        float Mx = HTP_FA_M_INITIAL_VAL;
        for (uint32_t s = 0; s < x->n_seg; s++) { const float m = ((const float *) (x->vt + x->L.part_off + ((size_t) (kvh * x->n_seg + s) * G + g) * FA_X256_PART + 1024))[0]; if (m > Mx) Mx = m; }
        for (int i = 0; i < 8; i++) o[i] = Q6_V_vzero();
        float Ssum = 0.0f;
        for (uint32_t s = 0; s < x->n_seg; s++) {
            const uint8_t * ps = x->vt + x->L.part_off + ((size_t) (kvh * x->n_seg + s) * G + g) * FA_X256_PART;
            const float * ms = (const float *) (ps + 1024);
            const HVX_Vector w = hvx_vec_exp_f32(hvx_vec_splat_f32(ms[0] - Mx));   // 1.0 exactly for the segment holding the maximum
            Ssum += ms[1] * hvx_vec_get_f32(w);
            const HVX_Vector * a = (const HVX_Vector *) ps;
            for (int i = 0; i < 8; i++) o[i] = HVX_OP_ADD_F32(o[i], HVX_OP_MUL_F32(a[i], w));
        }
        const HVX_Vector inv = hvx_vec_splat_f32(Ssum == 0.0f ? 0.0f : 1.0f / Ssum);
        for (int i = 0; i < 8; i++) o[i] = HVX_OP_MUL_F32(o[i], inv);
        uint8_t * dst = x->o[kvh * G + g];
        if (x->dst_f32) hvx_copy_f32_ua(dst, (const uint8_t *) o, 256); else hvx_copy_f16_f32_ua(dst, (const uint8_t *) o, 256);
    }
}

static void md_x256_item(struct md_x256 * x, uint32_t it, unsigned int ith) {
    const uint32_t kvh = it / x->n_seg, seg = it % x->n_seg, G = x->G;
    const uint32_t b0 = seg * x->n_blocks / x->n_seg, b1 = (seg + 1) * x->n_blocks / x->n_seg;
    uint8_t * thr = x->vt + (size_t) ith * x->L.thr_bytes;
    dma_queue * dq = x->octx ? x->ctx->dma[ith] : NULL;
    struct md_fa_bo_head hd[FA_X256_G_MAX];
    // item state in the thread's VTCM area (not on the 16 KB worker stack: overflowed it with these arrays + the QK frame): 4 S, 4 M, 4 slopes, 8 scores, 4 P, 4 ms, (28..31 free), 8 merge vectors at 32
    HVX_Vector * const wv = (HVX_Vector *) (thr + x->L.off_w);
    HVX_Vector * const S = wv, * const M = wv + 4, * const slope = wv + 8, * const sc = wv + 12, * const pp = wv + 20, * const pm = wv + 24;
    if (dq && dma_queue_depth(dq) != 0) { md_ss_fail(x->ctx, 46, 13, (ith << 16) | dma_queue_depth(dq)); atomic_fetch_or(&x->bad, 2u); return; }   // the FA thread's queue must be empty: pops are in push order (no foreign descriptor ahead of ours)
    const uint8_t * qs[FA_X256_G_MAX];
    float * acc_lo[FA_X256_G_MAX], * acc_hi[FA_X256_G_MAX];
    uint8_t * part = x->vt + x->L.part_off + (size_t) it * G * FA_X256_PART;
    for (uint32_t g = 0; g < G; g++) {
        uint8_t * qd = thr + x->L.off_q + g * 512;
        const uint8_t * qsrc = x->q[kvh * G + g];
        // DMACOH[op-flush]: Q row of the op: produced by the RoPE op of the same layer; the op prologue htp_tensor_flush_all invalidates it (main.c), as for the x bodies
        if (x->q_f32) hvx_copy_f16_f32_au(qd, qsrc, 256); else memcpy(qd, qsrc, 512);
        qs[g] = qd;
        acc_lo[g] = (float *) (part + g * FA_X256_PART); acc_hi[g] = acc_lo[g] + 128;
        hvx_splat_f32_a((uint8_t *) acc_lo[g], 0, 256);
        hd[g].q = qd; hd[g].vkq = acc_lo[g]; hd[g].head = kvh * G + g;
        S[g] = hvx_vec_splat_f32(0.0f); M[g] = hvx_vec_splat_f32(HTP_FA_M_INITIAL_VAL); slope[g] = hvx_vec_splat_f16(1.0f);
    }
    const uint8_t * mrow = NULL;
    if (dq) {
        if (x->has_mask) dma_queue_push(dq, dma_make_data(thr + x->L.off_m, x->md + (uint64_t) b0 * 128), (b1 - b0) * 128, (b1 - b0) * 128, (b1 - b0) * 128, 1);
        for (uint32_t b = b0; b < b1 && b < b0 + 2; b++) md_x256_push(x, dq, thr, kvh, b, (b - b0) & 1);
        if (x->has_mask) { dma_queue_pop(dq); mrow = thr + x->L.off_m; }
    } else if (x->has_mask) mrow = x->lm + (size_t) b0 * 128;
    for (uint32_t b = b0; b < b1; b++) {
        const uint8_t * kb, * vb; size_t k_rs, v_rs;
        if (dq) {
            uint8_t * kbuf = (uint8_t *) dma_queue_pop(dq).dst, * vbuf = (uint8_t *) dma_queue_pop(dq).dst;
            if (x->cp >= 0 && (uint32_t) x->cp / 64u == b) { md_x256_cur_row(x, 0, kvh, kbuf, b); md_x256_cur_row(x, 1, kvh, vbuf, b); }
            kb = kbuf; vb = vbuf; k_rs = v_rs = 512;
        } else {
            kb = x->lk + (size_t) b * 64 * x->k_nb1 + (size_t) kvh * x->k_nb2; vb = x->lv + (size_t) b * 64 * x->v_nb1 + (size_t) kvh * x->v_nb2;
            k_rs = x->k_nb1; v_rs = x->v_nb1;
        }
        const __fp16 * mb = mrow ? (const __fp16 *) (mrow + (size_t) (b - b0) * 128) : NULL;
        const bool mk = mb != NULL;
        if (x->qk) x->qk(qs, kb, k_rs, x->scale, sc);   // selected QK (same output layout as md_qkx256_block<G>)
        if (G == 4) {
            if (!x->qk) md_qkx256_block4(qs, kb, k_rs, x->scale, sc);
            const struct md_fa_bo_head * hh[4] = { &hd[0], &hd[1], &hd[2], &hd[3] };
            (x->sfx ? md_fa_bo_sfm4x_ex : md_fa_bo_sfm4x)(hh, S, M, slope, sc, vb, mb, mk, 64, pp, pm);
            if (x->pv) x->pv(vb, v_rs, pp, pm, acc_lo); else { md_pvx4(vb, v_rs, pp, pm, acc_lo); md_pvx4(vb + 256, v_rs, pp, pm, acc_hi); }
        } else if (G == 2) {
            if (!x->qk) md_qkx256_block2(qs, kb, k_rs, x->scale, sc);
            (x->sfx ? md_fa_bo_sfm2x_ex : md_fa_bo_sfm2x)(&hd[0], &hd[1], &S[0], &M[0], &S[1], &M[1], slope[0], slope[1], sc, vb, mb, mk, 64, pp, pm);
            if (x->pv) x->pv(vb, v_rs, pp, pm, acc_lo); else { md_pvx2(vb, v_rs, pp, pm, acc_lo); md_pvx2(vb + 256, v_rs, pp, pm, acc_hi); }
        } else {
            if (!x->qk) md_qkx256_block1(qs, kb, k_rs, x->scale, sc);
            (x->sfx ? md_fa_bo_sfm1x_ex : md_fa_bo_sfm1x)(&hd[0], &S[0], &M[0], slope[0], sc[0], sc[1], vb, mb, mk, 64, pp, pm);
            if (x->pv) x->pv(vb, v_rs, pp, pm, acc_lo); else { md_pvx1(vb, v_rs, pp, pm, acc_lo); md_pvx1(vb + 256, v_rs, pp, pm, acc_hi); }
        }
        if (dq && b + 2 < b1) {   // its staging buffers were last read by this block's QK / PV (HVX loads, same thread) and maybe written by the row-p copy
            hex_vtcm_dma_fence();   // those accesses have executed and completed before the DMA overwrites the buffers
            md_x256_push(x, dq, thr, kvh, b + 2, (b - b0) & 1);
        }
    }
    for (uint32_t g = 0; g < G; g++) {   // M and S after the accumulator (lanes 0 / 1 of one vector)
        float * ms = (float *) (part + g * FA_X256_PART + 1024);
        ms[0] = hvx_vec_get_f32(M[g]); ms[1] = hvx_vec_get_f32(S[g]);
    }
    hex_vtcm_dma_fence();   // the partial (HVX + scalar stores) has executed and is complete (drain + syncht) before the count publishes it to the merging thread
    if (atomic_fetch_add_explicit(&x->done[kvh], 1u, memory_order_acq_rel) + 1u != x->n_seg) return;
    md_x256_merge(x, kvh, wv + 32);   // last segment of this KV head
}

// the rows this batch's SET_ROWS ops wrote into the FA's K / V views (the records may have been issued before them): block, record offset, DDR source.
// Reads the SET_ROWS row indices (control words) as md_hmx_rec_take does. false = a row that does not map (the op fails, no fallback).
static bool md_x256_rec_fixes(const struct htp_ops_context * octx, struct md_x256 * x) {
    struct md_pf_state * pf = octx->ctx->pf;
    const struct md_kv_item * it = &pf->kvs[x->rp->kvs];
    const uint64_t blk_bytes = 64ull * x->k_nb1;
    x->n_fix = 0;
    for (uint32_t j = 0; j < it->n_sr; j++) {
        const struct htp_tensor * s0 = (octx)->md_tens + it->sr_i0[j];
        const struct htp_tensor * s1 = MD_SR1(octx, it, j);
        const struct htp_tensor * d  = (octx)->md_tens + it->sr_id[j];
        for (uint32_t i03 = 0; i03 < s0->ne[3]; i03++) {
            for (uint32_t i02 = 0; i02 < s0->ne[2]; i02++) {
                for (uint32_t i = 0; i < s0->ne[1]; i++) {
                    const uintptr_t a = (uintptr_t) (s1->data + (uint64_t) i * s1->nb[0] + (uint64_t) (i02 % s1->ne[1]) * s1->nb[1] +
                                                     (uint64_t) (i03 % s1->ne[2]) * s1->nb[2]);
                    // DMACOH[host]: SET_ROWS row index (control word written by the host, or the armed step's private slot)
                    const int64_t idx = s1->type == HTP_TYPE_I64 ? *(const int64_t *) a : (int64_t) *(const int32_t *) a;
                    if (idx < 0 || (uint64_t) idx >= d->ne[1]) continue;
                    const uint64_t row = d->data + (uint64_t) idx * d->nb[1] + (uint64_t) i02 * d->nb[2] + (uint64_t) i03 * d->nb[3];
                    const uint32_t rb  = d->nb[1];
                    uint32_t kv = 2; uint64_t rel = 0;
                    if (row >= it->k_src && row + rb <= it->k_src + it->k_bytes) { kv = 0; rel = row - it->k_src; }
                    else if (row >= it->v_src && row + rb <= it->v_src + it->v_bytes) { kv = 1; rel = row - it->v_src; }
                    else if ((row < it->k_src + it->k_bytes && it->k_src < row + rb) || (row < it->v_src + it->v_bytes && it->v_src < row + rb)) return false;
                    if (kv == 2) continue;
                    const uint32_t blk = (uint32_t) (rel / blk_bytes), ro = (uint32_t) (rel - (uint64_t) blk * blk_bytes);
                    if (x->n_fix == 16 || blk >= x->n_blocks || ro + rb > blk_bytes) return false;
                    x->fix[x->n_fix].blk = (uint16_t) blk; x->fix[x->n_fix].kv = (uint16_t) kv; x->fix[x->n_fix].off = ro; x->fix[x->n_fix].bytes = rb; x->fix[x->n_fix].src = row; x->n_fix++;
                }
            }
        }
    }
    return true;
}

// thread ith consumes blocks ith, ith + T,... (in plan order per thread); per block every KV head's G rows (QK / softmax / PV as md_x256_item, reading the record
// in place with row stride k_nb1); the per-(KV head, thread) partial lives in the item partial (kvh * T + ith): accumulator lanes, M and S (lane 0 of the splats, saved and
// re-splatted between blocks; slope is 1.0: no ALiBi on this kernel). Then the partials of every KV head are merged by the last thread (as the segments of md_x256_item).
static void md_x256_rec_job(unsigned int nth, unsigned int ith_w, void * data) {
    struct md_x256 * x = data;
    const uint32_t G = x->G, T = x->n_seg;
    struct md_pf_state * pf = x->ctx->pf;
    if (x->agent_in && ith_w == pf->agent_id) {   // a4k22: the DMA agent is one of the FA threads (threads.fa = n, 4B plans): it only issues (its hook) until every record of the op
        // is back; consuming blocks itself deadlocked the 4B 4096 run (a4k21 job62_kvr: the agent waited in md_pf_wait_tile for records only it issues; V never published)
        uint32_t spins = 0;
        while (atomic_load_explicit(&x->rp->consumed, memory_order_acquire) < x->rp->n_tiles) {
            md_pf_agent_hook(x->ctx);
            if (atomic_load_explicit(&pf->err, memory_order_relaxed) || atomic_load_explicit(&x->bad, memory_order_relaxed) || ++spins > (64u << 20)) break;
        }
        return;
    }
    const uint32_t ith = (x->agent_in && ith_w > pf->agent_id) ? ith_w - 1 : ith_w;   // consumer index (partials, block set); thread area / DMA queue by worker id
    uint8_t * thr = x->vt + (size_t) ith_w * x->L.thr_bytes;
    dma_queue * dq = x->ctx->dma[ith_w];
    HVX_Vector * const wv = (HVX_Vector *) (thr + x->L.off_w);
    HVX_Vector * const S = wv, * const M = wv + 4, * const slope = wv + 8, * const sc = wv + 12, * const pp = wv + 20, * const pm = wv + 24;
    if (ith >= T) return;
    if (dma_queue_depth(dq) != 0) { md_ss_fail(x->ctx, 46, 13, (ith_w << 16) | dma_queue_depth(dq)); atomic_fetch_or(&x->bad, 2u); }
    const bool qok = !(atomic_load_explicit(&x->bad, memory_order_relaxed) & 2u);
    // Q rows of every head into the thread area (the per-thread K / V staging of the DMA path is unused here), partials cleared
    for (uint32_t h = 0; h < x->n_kvh * G; h++) {
        uint8_t * qd = thr + x->L.off_k + (size_t) h * 512;
        // DMACOH[op-flush]: Q row of the op: produced by the RoPE op of the same layer; the op prologue htp_tensor_flush_all invalidates it (main.c), as for the x bodies
        if (x->q_f32) hvx_copy_f16_f32_au(qd, x->q[h], 256); else memcpy(qd, x->q[h], 512);
        uint8_t * part = x->vt + x->L.part_off + ((size_t) ((h / G) * T + ith) * G + (h % G)) * FA_X256_PART;
        hvx_splat_f32_a(part, 0, 256);
        float * ms = (float *) (part + 1024); ms[0] = HTP_FA_M_INITIAL_VAL; ms[1] = 0.0f;
    }
    const uint8_t * mrow = NULL;
    if (x->has_mask && qok && ith < x->n_blocks) {
        const uint32_t mb = x->n_kv * 2;
        dma_queue_push(dq, dma_make_data(thr + x->L.off_m, x->md), mb, mb, mb, 1);
        dma_queue_pop(dq);
        mrow = thr + x->L.off_m;
    }
    struct md_fa_bo_head hd[FA_X256_G_MAX];
    const uint8_t * qs[FA_X256_G_MAX];
    float * acc_lo[FA_X256_G_MAX], * acc_hi[FA_X256_G_MAX];
    for (uint32_t b = ith; b < x->n_blocks; b += T) {
        uint8_t * rk = md_pf_wait_tile(pf, x->rk0 + 2 * b);
        uint8_t * rv = md_pf_wait_tile(pf, x->rk0 + 2 * b + 1);
        const bool ok = rk && rv && qok;
        if (!ok) atomic_fetch_or(&x->bad, 4u);   // agent error (reported by md_pf_fail): the results are not used; the records still go back
        if (ok) for (uint32_t i = 0; i < x->n_fix; i++) {   // this block's rows written by this step's SET_ROWS: re-read by its only consumer after the record landed
            if (x->fix[i].blk != b) continue;
            uint8_t * d = (x->fix[i].kv ? rv : rk) + x->fix[i].off;
            dma_queue_push(dq, dma_make_data(d, x->fix[i].src), x->fix[i].bytes, x->fix[i].bytes, x->fix[i].bytes, 1);
            dma_queue_pop(dq);
        }
        const __fp16 * mb = mrow ? (const __fp16 *) (mrow + (size_t) b * 128) : NULL;
        const bool mk = mb != NULL;
        for (uint32_t kvh = 0; ok && kvh < x->n_kvh; kvh++) {
            const uint8_t * kb = rk + (size_t) kvh * x->k_nb2, * vb = rv + (size_t) kvh * x->v_nb2;
            const size_t k_rs = x->k_nb1, v_rs = x->v_nb1;
            for (uint32_t g = 0; g < G; g++) {
                uint8_t * part = x->vt + x->L.part_off + ((size_t) (kvh * T + ith) * G + g) * FA_X256_PART;
                const float * ms = (const float *) (part + 1024);
                uint8_t * qd = thr + x->L.off_k + (size_t) (kvh * G + g) * 512;
                qs[g] = qd;
                acc_lo[g] = (float *) part; acc_hi[g] = acc_lo[g] + 128;
                hd[g].q = qd; hd[g].vkq = acc_lo[g]; hd[g].head = kvh * G + g;
                M[g] = hvx_vec_splat_f32(ms[0]); S[g] = hvx_vec_splat_f32(ms[1]); slope[g] = hvx_vec_splat_f16(1.0f);
            }
            if (x->qk) x->qk(qs, kb, k_rs, x->scale, sc);
            if (G == 4) {
                if (!x->qk) md_qkx256_block4(qs, kb, k_rs, x->scale, sc);
                const struct md_fa_bo_head * hh[4] = { &hd[0], &hd[1], &hd[2], &hd[3] };
                (x->sfx ? md_fa_bo_sfm4x_ex : md_fa_bo_sfm4x)(hh, S, M, slope, sc, vb, mb, mk, 64, pp, pm);
                if (x->pv) x->pv(vb, v_rs, pp, pm, acc_lo); else { md_pvx4(vb, v_rs, pp, pm, acc_lo); md_pvx4(vb + 256, v_rs, pp, pm, acc_hi); }
            } else if (G == 2) {
                if (!x->qk) md_qkx256_block2(qs, kb, k_rs, x->scale, sc);
                (x->sfx ? md_fa_bo_sfm2x_ex : md_fa_bo_sfm2x)(&hd[0], &hd[1], &S[0], &M[0], &S[1], &M[1], slope[0], slope[1], sc, vb, mb, mk, 64, pp, pm);
                if (x->pv) x->pv(vb, v_rs, pp, pm, acc_lo); else { md_pvx2(vb, v_rs, pp, pm, acc_lo); md_pvx2(vb + 256, v_rs, pp, pm, acc_hi); }
            } else {
                if (!x->qk) md_qkx256_block1(qs, kb, k_rs, x->scale, sc);
                (x->sfx ? md_fa_bo_sfm1x_ex : md_fa_bo_sfm1x)(&hd[0], &S[0], &M[0], slope[0], sc[0], sc[1], vb, mb, mk, 64, pp, pm);
                if (x->pv) x->pv(vb, v_rs, pp, pm, acc_lo); else { md_pvx1(vb, v_rs, pp, pm, acc_lo); md_pvx1(vb + 256, v_rs, pp, pm, acc_hi); }
            }
            for (uint32_t g = 0; g < G; g++) {
                float * ms = (float *) (x->vt + x->L.part_off + ((size_t) (kvh * T + ith) * G + g) * FA_X256_PART + 1024);
                ms[0] = hvx_vec_get_f32(M[g]); ms[1] = hvx_vec_get_f32(S[g]);
            }
        }
        // this thread is the block's only consumer: its K and V records go back to the agent ring (md_pf_release_tile: hex_ord_rel before the store)
        md_pf_release_tile(pf, x->rk0 + 2 * b);
        md_pf_release_tile(pf, x->rk0 + 2 * b + 1);
        atomic_fetch_add_explicit(&x->rp->consumed, 2, memory_order_acq_rel);
    }
    hex_vtcm_dma_fence();   // the partials (HVX + scalar stores) are complete before the counts publish them to the merging thread
    for (uint32_t kvh = 0; kvh < x->n_kvh; kvh++) {
        if (atomic_fetch_add_explicit(&x->done[kvh], 1u, memory_order_acq_rel) + 1u != T) continue;
        md_x256_merge(x, kvh, wv + 32);   // last thread of this KV head
    }
}

#if __HVX_ARCH__ >= 73
// one thread's segment of blocks [b0, b1) with all KV heads per block (K / V double-buffered by the thread's own DMA queue, row stride k_nb1 = all KV heads).
// Numerics = the block-split path (fa-hmx75 afee6194): f16 Q / K / V products accumulated by HMX, per-head centering of the QK output (bias -hf(M / scale))
// f32 softmax of the scaled scores, P rounded to f16 (the row sum uses the rounded P), f16 PV output per block, acc = acc * ms + O in f32; partials merged as md_x256_item.
MD_HOTZ
static void md_x256_hq_job(unsigned int nth, unsigned int ith, void * data) {
    // work unit u = (block b, KV-head group grp) = b * + grp; a group = gk <= 2 KV heads (nqg = gk x G query heads, <= 8: the packed softmax); the 4B (4 KV heads)
    // runs two groups per block so its staging / tiles are those of the 2-KV-head models (VTCM: the op area holds the 0.8B / 2B layout per thread)
    struct md_x256 * x = data;
    struct htp_context * ctx = x->ctx;
    const uint32_t G = x->G, nkv = x->n_kvh, gk = x->hq_gk, G2 = nkv / gk, nqg = gk * G, nk = gk * 8, nq = nkv * G;
    MD_FAPH_DECL(ctx);
    uint32_t hq_seq = 0;
    // (HQ-KVR): qwen35.kv records on the HQ path: the K / V blocks are the agent's kind-1 records (block b = records rk0 + 2 b, + 1; 64 full rows of all KV heads
    // row stride k_nb1), consumed by consumer b % T (as md_x256_rec_job); the per-thread K / V DMA of the segment is not used. Partials per (KV head, consumer) as the HQ path.
    const bool rec = x->rp != NULL;
    struct md_pf_state * pf = ctx->pf;
    if (rec && x->agent_in && ith == pf->agent_id) {   // the DMA agent is one of the op's threads: it only issues until every record of the op is back (as md_x256_rec_job)
        uint32_t spins = 0;
        while (atomic_load_explicit(&x->rp->consumed, memory_order_acquire) < x->rp->n_tiles) {
            md_pf_agent_hook(ctx);
            if (atomic_load_explicit(&pf->err, memory_order_relaxed) || atomic_load_explicit(&x->bad, memory_order_relaxed) || ++spins > (64u << 20)) break;
        }
        md_fah_call(ctx, ith, &hq_seq, NULL, NULL, NULL, NULL, 0);
        return;
    }
    const uint32_t ci = (rec && x->agent_in && ith > pf->agent_id) ? ith - 1 : ith;   // consumer index (segment / partials); thread area, DMA queue, HMX mailbox by worker id
    if (ci >= x->n_seg) { md_fah_call(ctx, ith, &hq_seq, NULL, NULL, NULL, NULL, 0); return; }
    const uint32_t seg = ci, b0 = rec ? 0 : seg * x->n_blocks / x->n_seg, b1 = rec ? x->n_blocks : (seg + 1) * x->n_blocks / x->n_seg, u0 = b0 * G2, u1 = b1 * G2;
    const uint32_t nU = rec ? (seg < x->n_blocks ? (x->n_blocks - seg + x->n_seg - 1) / x->n_seg : 0) * G2 : u1 - u0;   // units of this consumer
    const size_t krs = rec ? x->k_nb1 : (size_t) gk * 512, vrs = rec ? x->v_nb1 : (size_t) gk * 512;   // row stride of the K / V block the tiles read
    uint8_t * rk = NULL, * rv = NULL;
    uint8_t * thr = x->vt + (size_t) ith * x->hq_stride;
    const size_t rs = (size_t) gk * 512, blk = 64 * rs;   // staging row stride / bytes per (block, group)
    uint8_t * ks[2] = { thr, thr + blk }, * vs[2] = { thr + x->hq_off_v, thr + x->hq_off_v + blk };
    dma_queue * dq = ctx->dma[ith];
    __fp16 * hq_w = (__fp16 *) (thr + x->hq_off_t), * hq_a = hq_w + (size_t) nkv * 8 * MDH_T, * hq_o = hq_a + (size_t) 2 * nk * MDH_T;   // W of every group | A | O
    uint8_t * hq_scl = (uint8_t *) (hq_o + 2 * MDH_T);
    HVX_Vector * hq_sc = (HVX_Vector *) (hq_scl + 2048);
    __fp16 * hq_pt = (__fp16 *) (hq_sc + 64), * hq_po = hq_pt + (size_t) 2 * gk * MDH_T;
    HVX_Vector * mlast = (HVX_Vector *) (hq_po + (size_t) 8 * MDH_T);   // 2 vectors per group: final M / S lanes; then 8 merge scratch vectors
    HVX_Vector * mscr = mlast + 2 * MD_X256_MAX_KVH / 2;
    struct md_fa_bo_head hd[MD_FABLK_ROWS];
    uint32_t grp_start[2], grp_len[2], grp_ik2[2], hg[MD_FABLK_ROWS];
    bool ok = true;
    if (dma_queue_depth(dq) != 0) { md_ss_fail(ctx, 46, 13, (ith << 16) | dma_queue_depth(dq)); atomic_fetch_or(&x->bad, 2u); ok = false; }
    for (uint32_t h = 0; h < nq; h++) {
        uint8_t * qd = thr + x->hq_off_q + (size_t) h * 512;
        // DMACOH[op-flush]: Q row of the op: produced by the RoPE op of the same layer; the op prologue htp_tensor_flush_all invalidates it (main.c), as for the x bodies
        if (x->q_f32) hvx_copy_f16_f32_au(qd, x->q[h], 256); else memcpy(qd, x->q[h], 512);
        uint8_t * part = x->vt + x->L.part_off + ((size_t) ((h / G) * x->n_seg + seg) * G + (h % G)) * FA_X256_PART;
        hvx_splat_f32_a(part, 0, 256);
        hd[h].q = qd; hd[h].vkq = (float *) part; hd[h].head = h;
    }
    for (uint32_t h = 0; h < nqg; h++) hg[h] = h / G;   // local KV head of a group's head
    for (uint32_t g = 0; g < gk; g++) { grp_start[g] = g * G; grp_len[g] = G; grp_ik2[g] = g; }
    // DMA: mask row of the segment, then K / V of the first two units (pops in push order)
    const uint8_t * mrow = NULL;
#define MD_XHQ_PUSH(u_, sl_, kv_) do { const uint32_t b_ = (u_) / G2, g_ = (u_) % G2; \
        if (kv_) dma_queue_push(dq, dma_make_data(vs[sl_], x->vd + (uint64_t) b_ * 64 * x->v_nb1 + (uint64_t) g_ * rs), rs, x->v_nb1, rs, 64); \
        else     dma_queue_push(dq, dma_make_data(ks[sl_], x->kd + (uint64_t) b_ * 64 * x->k_nb1 + (uint64_t) g_ * rs), rs, x->k_nb1, rs, 64); } while (0)
    if (ok && nU) {
        if (x->has_mask) dma_queue_push(dq, dma_make_data(thr + x->hq_off_m, x->md + (uint64_t) b0 * 128), (b1 - b0) * 128, (b1 - b0) * 128, (b1 - b0) * 128, 1);
        if (!rec) for (uint32_t u = u0; u < u1 && u < u0 + 2; u++) { MD_XHQ_PUSH(u, (u - u0) & 1, 0); MD_XHQ_PUSH(u, (u - u0) & 1, 1); }
        if (x->has_mask) { dma_queue_pop(dq); mrow = thr + x->hq_off_m; }
    }
    for (uint32_t grp = 0; grp < G2; grp++)   // the block-diagonal Q^T weight tiles of every group (the activation area is free until the first unit)
        md_hq_wtiles(hq_w + (size_t) grp * nk * MDH_T, (HVX_Vector *) hq_a, hd + grp * nqg, nqg, 256, grp_start, grp_len, grp_ik2, gk);
    for (uint32_t v = 0; v < 2 * gk * 16; v++) ((HVX_Vector *) hq_pt)[v] = Q6_V_vzero();
    hmx_init_column_scales(hq_scl + 256, Q6_V_vsplat_R(0x3c00));   // PV: identity (scale 1.0, bias 0)
    HVX_Vector hq_Mh[2], hq_Sh[2];
    bool hq_first[2];
    for (uint32_t grp = 0; grp < 2; grp++) { hq_Mh[grp] = hvx_vec_splat_f32(HTP_FA_M_INITIAL_VAL); hq_Sh[grp] = Q6_V_vzero(); hq_first[grp] = true; }
    MD_FAPH(7);
    uint8_t vm_row[128] __attribute__((aligned(128)));
    bool masked = false;
    for (uint32_t kU = 0; ok && kU < nU; kU++) {
        const uint32_t u = rec ? (seg + (kU / G2) * x->n_seg) * G2 + kU % G2 : u0 + kU;
        const uint32_t sl = kU & 1, b = u / G2, grp = u % G2;
        uint8_t * kb, * vb;
        if (rec) {
            if (grp == 0) {   // the block's records (all KV heads); then the rows this step's SET_ROWS wrote into it (re-read by its only consumer after the record landed)
                rk = md_pf_wait_tile(pf, x->rk0 + 2 * b);
                rv = md_pf_wait_tile(pf, x->rk0 + 2 * b + 1);
                if (!rk || !rv) { ok = false; break; }   // agent error (reported by md_pf_fail)
                for (uint32_t i = 0; i < x->n_fix; i++) {
                    if (x->fix[i].blk != b) continue;
                    uint8_t * d = (x->fix[i].kv ? rv : rk) + x->fix[i].off;
                    dma_queue_push(dq, dma_make_data(d, x->fix[i].src), x->fix[i].bytes, x->fix[i].bytes, x->fix[i].bytes, 1);
                    dma_queue_pop(dq);
                }
            }
            kb = rk + (size_t) grp * gk * 512; vb = rv + (size_t) grp * gk * 512;
        } else { kb = (uint8_t *) dma_queue_pop(dq).dst; vb = (uint8_t *) dma_queue_pop(dq).dst; }
        if (x->cp >= 0 && (uint32_t) x->cp / 64u == b) {   // the current row of the group's KV heads from the SET_ROWS slots
            for (uint32_t t = 0; t < 2; t++) for (uint32_t kvl = 0; kvl < gk; kvl++) {
                const uint32_t kvh = grp * gk + kvl;
                const uint64_t a = t ? x->vd + (uint64_t) x->cp * x->v_nb1 + (uint64_t) kvh * x->v_nb2 : x->kd + (uint64_t) x->cp * x->k_nb1 + (uint64_t) kvh * x->k_nb2;
                uint32_t e = 0;
                while (e < md_cur.n && e < MD_CUR_N && !(md_cur.addr[e] <= a && a + 512 <= md_cur.addr[e] + md_cur.bytes[e])) e++;
                const uint8_t * s = (e < md_cur.n && e < MD_CUR_N) ? md_cur_slot(e) : NULL;
                if (!s) { md_ss_fail(ctx, 79, (uint32_t) x->cp, 0x80000u | (t << 8) | kvh); atomic_fetch_or(&x->bad, 1u); ok = false; break; }
                // DMACOH[private]: the slot is the VTCM copy SET_ROWS kept (stored by its workers before this op; ordered by the work-queue barrier)
                memcpy((t ? vb : kb) + (size_t) ((uint32_t) x->cp - 64u * b) * rs + (size_t) kvl * 512, s + (a - md_cur.addr[e]), 512);
                __atomic_fetch_or(&md_cur.used, 1u << e, __ATOMIC_RELAXED);
            }
            asm volatile("syncht" ::: "memory");   // the row stores are complete before the HVX loads of the tile builds read the block
            if (!ok) break;
        }
        MD_FAPH(0); MD_FAPH_BLK();
        const __fp16 * mb = mrow ? (const __fp16 *) (mrow + (size_t) (b - b0) * 128) : NULL;
        if (grp == 0) masked = mb && md_fa_vmask_rows(mb, vm_row);
        md_hq_ktiles(hq_a, kb, krs, 512, gk, 256);
        if (!rec && u + 2 < u1) MD_XHQ_PUSH(u + 2, sl, 0);   // K slot free after the tile build
        MD_FAPH(1);
        __fp16 * wg = hq_w + (size_t) grp * nk * MDH_T;
        HVX_Vector mr = Q6_V_vzero();
        if (hq_first[grp] || x->hq_2p) {   // the group's first unit on this thread (diagnostic MDFAHQDG: every unit): one product without centering for the per-head max
            md_hq_bias(hq_scl, Q6_V_vzero());
            if (!md_fah_call(ctx, ith, &hq_seq, hq_a, wg, hq_o, hq_scl, 2 | (nk << 8))) { ok = false; break; }
            mr = md_hq_rawmax(hq_o);
            hq_first[grp] = false;
        } else {
            const HVX_VectorPred okm = Q6_Q_vcmp_gt_VsfVsf(hq_Mh[grp], hvx_vec_splat_f32(-9000.0f));   // no row of the head seen yet: no centering
            mr = Q6_V_vmux_QVV(okm, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(hq_Mh[grp], hvx_vec_splat_f32(1.0f / x->scale))), Q6_V_vzero());
        }
        const HVX_Vector nb = md_hq_bias(hq_scl, mr);
        if (!md_fah_call(ctx, ith, &hq_seq, hq_a, wg, hq_o, hq_scl, 2 | (nk << 8))) { ok = false; break; }
        MD_FAPH(1);
        if (x->hq_s8) md_hq_sfmT8(hq_o, nb, x->scale, mb, masked, &hq_Mh[grp], &hq_Sh[grp], hq_sc); else md_hq_sfmT(hq_o, nb, x->scale, mb, masked, &hq_Mh[grp], &hq_Sh[grp], hq_sc);
        MD_FAPH(2);
        if (masked) md_fa_vmask_zero(vm_row, vb, vrs, (uint32_t) rs);   // masked rows: P = 0 against V rows that may hold anything
        if (!x->hq_pv) {   // HVX PV (plan kernels.fa_hq_pv false): P (f16, from the transposed softmax) x V on HVX into the f32 accumulators, acc = acc * ms + P V
            // no f16 rounding of the block output (the HMX PV store); the V slot is read in place, refilled after the products
            for (uint32_t kvl = 0; kvl < gk; kvl++) {
                const uint32_t h0 = kvl * G;
                const uint8_t * vh = vb + (size_t) kvl * 512;
                float * lo[FA_X256_G_MAX], * hi[FA_X256_G_MAX];
                for (uint32_t g = 0; g < G; g++) { lo[g] = hd[grp * nqg + h0 + g].vkq; hi[g] = lo[g] + 128; }
                if (G == 4) { md_pvx4(vh, vrs, hq_sc + h0, hq_sc + 32 + h0, lo); md_pvx4(vh + 256, vrs, hq_sc + h0, hq_sc + 32 + h0, hi); }
                else if (G == 2) { md_pvx2(vh, vrs, hq_sc + h0, hq_sc + 32 + h0, lo); md_pvx2(vh + 256, vrs, hq_sc + h0, hq_sc + 32 + h0, hi); }
                else { md_pvx1(vh, vrs, hq_sc + h0, hq_sc + 32 + h0, lo); md_pvx1(vh + 256, vrs, hq_sc + h0, hq_sc + 32 + h0, hi); }
            }
            if (!rec && u + 2 < u1) MD_XHQ_PUSH(u + 2, sl, 1);
            if (rec && grp + 1 == G2) { md_pf_release_tile(pf, x->rk0 + 2 * b); md_pf_release_tile(pf, x->rk0 + 2 * b + 1); atomic_fetch_add_explicit(&x->rp->consumed, 2, memory_order_acq_rel); }
            MD_FAPH(3);
            continue;
        }
        md_hq_vtiles(hq_a, vb, vrs, 512, gk, 256);
        if (!rec && u + 2 < u1) MD_XHQ_PUSH(u + 2, sl, 1);   // V slot free after the tile build
        if (rec && grp + 1 == G2) {   // K and V of the block are in the HMX tiles: the records go back to the agent ring (md_pf_release_tile: hex_ord_rel before the store)
            md_pf_release_tile(pf, x->rk0 + 2 * b); md_pf_release_tile(pf, x->rk0 + 2 * b + 1);
            atomic_fetch_add_explicit(&x->rp->consumed, 2, memory_order_acq_rel);
        }
        md_hq_ptiles(hq_pt, hq_sc, 1, hg, nqg);
        if (!md_fah_call(ctx, ith, &hq_seq, hq_pt, hq_a, hq_po, hq_scl + 256, 3 | ((2 * gk) << 8) | ((256 / 32) << 24))) { ok = false; break; }
        md_hq_oupd(hq_po, hd + grp * nqg, hq_sc + 32, 1, nqg, 256);
        MD_FAPH(3);
    }
#undef MD_XHQ_PUSH
    md_fah_call(ctx, ith, &hq_seq, NULL, NULL, NULL, NULL, 0);   // done with the HMX thread
    if (!ok) { atomic_fetch_or(&x->bad, 4u); while (dma_queue_depth(dq)) dma_queue_pop(dq); }
    // partial M / S of every head (lane h of its group) into the (kvh, seg, g) partials the merge reads
    for (uint32_t grp = 0; grp < G2; grp++) { mlast[2 * grp] = hq_Mh[grp]; mlast[2 * grp + 1] = hq_Sh[grp]; }
    asm volatile("syncht" ::: "memory");
    for (uint32_t h = 0; h < nq; h++) {
        const uint32_t grp = h / nqg, hl = h % nqg;
        float * ms = (float *) (x->vt + x->L.part_off + ((size_t) ((h / G) * x->n_seg + seg) * G + (h % G)) * FA_X256_PART + 1024);
        ms[0] = nU ? ((const float *) &mlast[2 * grp])[hl] : HTP_FA_M_INITIAL_VAL; ms[1] = nU ? ((const float *) &mlast[2 * grp + 1])[hl] : 0.0f;
    }
    hex_vtcm_dma_fence();   // the partials (HVX + scalar stores) are complete before the counts publish them to the merging thread
    MD_FAPH(5);
    for (uint32_t kvh = 0; kvh < nkv; kvh++) {
        if (atomic_fetch_add_explicit(&x->done[kvh], 1u, memory_order_acq_rel) + 1u != x->n_seg) continue;
        md_x256_merge(x, kvh, mscr);   // last thread of this KV head (8 vectors of scratch)
    }
    MD_FAPH(6);
    MD_FAPH_END(ith);
    (void) nth;
}
#endif

static void md_x256_job(unsigned int nth, unsigned int ith, void * data) {
    struct md_x256 * x = data;
    for (uint32_t it = ith; it < x->n_items; it += nth) md_x256_item(x, it, ith);
}

static uint32_t md_x256_nseg(uint32_t n_threads, uint32_t n_kvh, uint32_t n_blocks) {
    uint32_t s = n_kvh ? n_threads / n_kvh : 1;
    if (md_x256_seg_thr) s = n_threads;   // (HTP_T2_FAXSEG): one segment per thread and KV head: items = n_kvh x n_threads, every thread n_kvh items (n_kv 4096: 64 blocks -> ~13 per item)
    if (s < 1) s = 1;
    if (s > n_blocks) s = n_blocks;
    return s;
}

MD_HOTZ
static int md_fa_x256_op(struct htp_ops_context * octx) {
    struct htp_context * ctx = octx->ctx;
    const struct htp_tensor * q = octx->src[0], * k = octx->src[1], * v = octx->src[2], * mask = octx->src[3], * dst = octx->dst;
    const struct htp_fa_kernel_params * kp = (const struct htp_fa_kernel_params *) octx->kernel_params;
    const uint32_t n_head = q->ne[2], n_kvh = k->ne[2], n_kv = k->ne[1];
    uint32_t why = 0;   // step failure 46 arg: the first unmet condition (the host converts only shapes that meet them all)
    if (q->ne[1] != 1 || q->ne[3] != 1) why = 1;
    else if (k->type != HTP_TYPE_F16 || v->type != HTP_TYPE_F16) why = 2;
    else if (k->ne[0] != 256 || v->ne[0] != 256 || q->ne[0] != 256) why = 3;
    else if (!n_kvh || n_kvh > MD_X256_MAX_KVH || v->ne[2] != n_kvh || n_head % n_kvh || n_head / n_kvh > FA_X256_G_MAX || (n_head / n_kvh) == 3) why = 4;
    else if (n_kv % 64 || v->ne[1] != n_kv || n_kv > 4096) why = 5;
    else if (k->nb[2] != 512 || v->nb[2] != 512 || k->nb[1] % 128 || v->nb[1] % 128) why = 6;
    else if (octx->src[4] || kp->logit_softcap != 0.0f || kp->max_bias != 0.0f) why = 7;
    else if (mask && (mask->type != HTP_TYPE_F16 || mask->ne[2] != 1 || mask->ne[3] != 1 || mask->ne[0] < n_kv)) why = 8;
    else if (md_kvt.on) why = 9;   // qwen35.kv_tiled is an HMX-FA key (md-plan.cpp refuses the pair)
    else if (dst->type != HTP_TYPE_F32 && dst->type != HTP_TYPE_F16) why = 10;
    if (why) { md_ss_fail(ctx, 46, why, octx->op_idx); return HTP_STATUS_NO_SUPPORT; }
    static struct md_x256 x;   // one FA op at a time per context
    memset(&x, 0, sizeof(x));
    x.octx = octx; x.ctx = ctx;
    x.kd = k->data; x.vd = v->data; x.md = mask ? mask->data : 0;
    x.n_kvh = n_kvh; x.G = n_head / n_kvh; x.n_kv = n_kv; x.n_blocks = n_kv / 64;
    md_x256_seg_thr = (ctx->md_tail2 & HTP_T2_FAXSEG) ? 1u : 0u;
    x.n_seg = md_x256_nseg(octx->n_threads, n_kvh, x.n_blocks); x.n_items = n_kvh * x.n_seg;
    md_x256_seg_thr = 0;
    x.k_nb1 = k->nb[1]; x.k_nb2 = k->nb[2]; x.v_nb1 = v->nb[1]; x.v_nb2 = v->nb[2];
    x.scale = kp->scale; x.sfx = (ctx->md_tail2 & HTP_T2_FASFEXACT) != 0; x.has_mask = mask != NULL;
    x.q_f32 = q->type == HTP_TYPE_F32; x.dst_f32 = dst->type == HTP_TYPE_F32;
    // DMACOH[private]: address capture only, no load here (the Q rows are read in md_x256_item under the op-flush tag; the output rows are HVX stores)
    for (uint32_t h = 0; h < n_head; h++) { x.q[h] = (const uint8_t *) (uintptr_t) (q->data + (uint64_t) h * q->nb[2]); x.o[h] = (uint8_t *) (uintptr_t) (dst->data + (uint64_t) h * dst->nb[1]); }
    {   // plan-selected bodies (kernels.kvl.fa_qk256 / fa_pv256); shape index nh 1 / 2 / 4 = G; an unresolved selection dies (kvl.h kvl_bad, step failure 48)
        const int sh = x.G == 4 ? 2 : x.G == 2 ? 1 : 0;
        x.qk = (kvl_fa_qk_fn) kvl_sel_fn(ctx->md_kvl[KVL_FA_QK256], sh);
        x.pv = (kvl_fa_pv_fn) kvl_sel_fn(ctx->md_kvl[KVL_FA_PV256], sh);
    }
    if ((ctx->md_idle & HTP_IDLE_HKVS) && ctx->pf) {   // the K / V blocks of this FA are agent records (qwen35.kv records); no fallback to the per-thread DMA path
        struct md_pf_plan * p = md_pf_plan_for_op(ctx->pf, octx->op_idx);
        const uint32_t rwhy = !p ? 20 : p->kind != 1 ? 21 : (p->kv_src[0] != k->data || p->kv_src[1] != v->data || p->kv_rows != n_kv || p->kv_nb1 != k->nb[1] || v->nb[1] != k->nb[1] ||
                              p->n_tiles != 2 * x.n_blocks || n_head * 512 > 2 * 64 * 512) ? 22 : 0;
        if (rwhy) { md_ss_fail(ctx, 46, rwhy, octx->op_idx); return HTP_STATUS_NO_SUPPORT; }
        x.rp = p; x.rk0 = ctx->pf->tile_off + p->tile_base;
        x.agent_in = ctx->pf->agent_id < octx->n_threads;   // a4k22 (4B plans: threads.fa = n): the agent thread issues, it does not consume
        x.n_seg = octx->n_threads - (x.agent_in ? 1u : 0u); x.n_items = n_kvh * x.n_seg;   // partial (kvh, consumer)
        if (!x.n_seg) { md_ss_fail(ctx, 46, 25, octx->op_idx); return HTP_STATUS_NO_SUPPORT; }
        if (!md_x256_rec_fixes(octx, &x)) { md_ss_fail(ctx, 46, 23, octx->op_idx); return HTP_STATUS_INTERNAL_ERR; }
    }
    fa_x256_layout_build(&x.L, n_kv, octx->n_threads, x.n_items, x.G);
#if __HVX_ARCH__ >= 73
    if (ctx->md_apoll & HTP_APOLL_FAHQSFM) {   // (plan kernels.fa x + fa_qk hmx + fa_hq_pv + fa_hq_sfm): HMX QK / PV of all heads per 64-row block, no fallback
        const uint32_t hwhy = !(ctx->md_apoll & HTP_APOLL_FAHQ) ? 30 : (n_head > 32 || n_head % 2 || n_kvh > 4 || (n_kvh > 2 && n_kvh % 2)) ? 32 :
                              (!ctx->hmx_enabled || !ctx->hmx_queue) ? 33 : (k->nb[1] != v->nb[1] || k->nb[1] != (size_t) n_kvh * 512) ? 34 : 0;
        if (hwhy) { md_ss_fail(ctx, 46, hwhy, octx->op_idx); return HTP_STATUS_NO_SUPPORT; }
        x.hq = true; x.hq_gk = n_kvh >= 2 ? 2 : 1; x.hq_nk = x.hq_gk * 8;
        x.hq_2p = (ctx->md_apoll & HTP_APOLL_FAHQDG) != 0;
        x.hq_pv = (ctx->md_apoll & HTP_APOLL_FAHQPV) != 0;
        x.hq_s8 = (n_head / n_kvh) * x.hq_gk <= 8 && !(ctx->md_apoll & HTP_APOLL_FAHQ2P);   // heads per group   // FAHQ2P (diagnostic) doubles as the switch back to the 32-lane softmax for an A/B
        if (!x.rp) { x.n_seg = octx->n_threads; x.n_items = n_kvh * x.n_seg; }   // HQ-KVR: with records the consumers (set above) own the partials
        const size_t blk = (size_t) 64 * x.hq_gk * 512;   // one (block, group) unit
        x.hq_off_v = x.rp ? 0 : 2 * blk; x.hq_off_m = x.rp ? 0 : x.hq_off_v + 2 * blk; x.hq_off_q = x.hq_off_m + hex_round_up((size_t) n_kv * 2, 128);   // HQ-KVR: no per-thread K / V slots with records (the blocks are read in the ring)
        x.hq_off_t = hex_round_up(x.hq_off_q + (size_t) n_head * 512, 2048);
        const size_t tiles = (size_t) (n_kvh * 8 + 2 * x.hq_nk + 3 + 2 * x.hq_gk + 8) * 2048 + 8192 + (MD_X256_MAX_KVH + 8) * 128;   // W (all groups) | A (2 row tiles) | O | scales | 64 score vectors | P | PO | M, S + merge scratch
        x.hq_stride = hex_round_up(x.hq_off_t + tiles, 2048);
        x.L.part_off = x.hq_stride * octx->n_threads;
        x.L.total_bytes = x.L.part_off + (size_t) x.n_items * x.G * FA_X256_PART;
    }
#endif
    if (x.L.total_bytes > ctx->vtcm_size) { md_ss_fail(ctx, 46, 11, (uint32_t) x.L.total_bytes); return HTP_STATUS_VTCM_TOO_SMALL; }
    x.vt = ctx->vtcm_base;
    x.cp = -1;
    if (md_cur_on()) {   // SD item 4: the current position from the rows SET_ROWS kept (all inside this FA's K and V views, one position), as the HMX FA
        int32_t cp = -1; uint32_t nk = 0, nv = 0; bool bad = md_cur.n == 0 || md_cur.n > MD_CUR_N;
        for (uint32_t e = 0; e < md_cur.n && !bad; e++) {
            const uint64_t a = md_cur.addr[e];
            const struct htp_tensor * t = (a >= k->data && a < k->data + (uint64_t) n_kv * k->nb[1]) ? k : (a >= v->data && a < v->data + (uint64_t) n_kv * v->nb[1]) ? v : NULL;
            if (!t) { bad = true; break; }
            const int32_t p = (int32_t) ((a - t->data) / t->nb[1]);
            if (cp >= 0 && p != cp) bad = true;
            cp = p; if (t == k) nk += md_cur.bytes[e]; else nv += md_cur.bytes[e];
        }
        if (bad || nk != k->nb[1] || nv != v->nb[1]) { md_ss_fail(ctx, 79, md_cur.n, nk | (nv << 8) | (bad ? 0x10000u : 0)); return HTP_STATUS_INTERNAL_ERR; }
        x.cp = cp; md_cur.used = 0;
    }
    if (x.rp && x.cp >= 0) { md_ss_fail(ctx, 46, 24, octx->op_idx); return HTP_STATUS_INTERNAL_ERR; }   // the step-table slots (md_cur) and the records are exclusive (stream engine only)
    if (x.rp) ctx->pf->kvs_ring++;
#if __HVX_ARCH__ >= 73
    if (x.hq) {   // the HMX job serves the workers' mailboxes (md_fah_loop) until every worker posted op 0
        if (!ctx->md_hmx_awake) { hmx_queue_wakeup(ctx->hmx_queue); ctx->md_hmx_awake = true; }
        md_fah_st.nw = octx->n_threads; md_fah_st.ph = (ctx->md_ebv[3] & 0x00040000u) != 0 && octx->n_threads <= 5;
        for (uint32_t t = 0; t < HTP_MAX_NTHREADS; t++) { atomic_store_explicit(&md_fah_st.mb[t].req, 0, memory_order_relaxed); atomic_store_explicit(&md_fah_st.mb[t].done, 0, memory_order_relaxed); }
        atomic_store_explicit(&md_fah_st.fail, 0, memory_order_relaxed);
        if (!hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(md_fah_loop, &md_fah_st))) { md_ss_fail(ctx, 46, 35, octx->op_idx); return HTP_STATUS_NO_SUPPORT; }
        work_queue_run(ctx->work_queue, md_x256_hq_job, &x, octx->n_threads);
        hmx_queue_pop(ctx->hmx_queue);   // the HMX job ended (all workers posted op 0); later HMX of the step pop their own descriptors
        if (atomic_load_explicit(&md_fah_st.fail, memory_order_acquire)) { md_ss_fail(ctx, 38, 0xd0feu, octx->op_idx); atomic_fetch_or(&x.bad, 8u); }
    } else
#endif
    work_queue_run(ctx->work_queue, x.rp ? md_x256_rec_job : md_x256_job, &x, octx->n_threads);
    if (x.cp >= 0) {   // every kept row was built into its block (each KV head's block holding p was pushed); the registry belongs to the next layer
        if (md_cur.used != (1u << md_cur.n) - 1u) md_ss_fail(ctx, 79, md_cur.used, 0x20000u | md_cur.n);
        md_cur.n = 0; md_cur.used = 0;
    }
    if (atomic_load(&x.bad)) return HTP_STATUS_INTERNAL_ERR;
    for (uint32_t kvh = 0; kvh < n_kvh; kvh++) if (atomic_load(&x.done[kvh]) != x.n_seg) { md_ss_fail(ctx, 46, 12, kvh); return HTP_STATUS_INTERNAL_ERR; }
    return HTP_STATUS_OK;
}

// leaf bench (GGML_HEXAGON_MDVBENCH=fa256: md_vbcfg bit 3, htp/kvl/kvl-bench.c): the op's item code on VTCM-resident data (no DMA), one layer
// Qwen3.5-0.8B / 2B shape (2 KV heads x 4 query rows) and of the 4B shape (4 KV heads x 4 rows) ( n_kv 256, head_dim 256, mask: positions > 200 masked), for T = 1, 2, n_threads FA threads and both
// softmax forms; plus the fp64 reference of the same data (max |O - O_ref| / max |O_ref| over all output lanes). Records (cs 56, 4 words):
//   w0 = 56 << 16 | T, w1 = n_seg | sfx << 8 | n_kvh << 16 | G << 24, w2 = ticks per layer x 16, w3 = max rel error x 1e7 (0xffffffff: no check)
MD_HOTZ
static uint32_t * md_fa_x256_leaf1(struct htp_context * ctx, uint32_t * w, uint32_t * end, const uint32_t n_kvh) {
    const uint32_t G = 4, n_kv = 256, cp = 200, nh = n_kvh * G;
    const size_t nb1 = n_kvh * 512;
    static struct md_x256 x;
    uint8_t * base = ctx->vtcm_base;
    const size_t win = (size_t) n_kv * nb1;
    uint8_t * K = base, * V = base + win, * MS = base + 2 * win, * Q = MS + 1024, * O = Q + nh * 512;
    uint8_t * area = O + nh * 1024;
    struct fa_x256_layout L; fa_x256_layout_build(&L, n_kv, ctx->n_threads, n_kvh * n_kv / 64, G);
    if ((size_t) (area - base) + L.total_bytes > ctx->vtcm_size) { if (w + 4 <= end) { w[0] = 56u << 16; w[1] = n_kvh << 16; w[2] = 0; w[3] = 0xfffffffeu; w += 4; } return w; }
    uint32_t s = 12345u;
    for (size_t i = 0; i < 2 * win / 2; i++) { s = s * 1664525u + 1013904223u; ((_Float16 *) K)[i] = (_Float16) (((float) ((int32_t) s >> 8) / 8388608.0f) * 1.5f); }
    for (uint32_t i = 0; i < nh * 128; i++) { s = s * 1664525u + 1013904223u; ((_Float16 *) Q)[i] = (_Float16) (((float) ((int32_t) s >> 8) / 8388608.0f) * 1.5f); }
    for (uint32_t j = 0; j < n_kv; j++) ((_Float16 *) MS)[j] = j <= cp ? (_Float16) 0.0f : (_Float16) -INFINITY;
    // fp64 reference (scale 1/16 = head_dim^-0.5)
    static double ref[16][256]; double rmax = 0;
    for (uint32_t h = 0; h < nh; h++) {
        const uint32_t kv = h / G; double sc_[256], mx = -1e300, sum = 0;
        for (uint32_t j = 0; j <= cp; j++) { double d = 0; for (uint32_t c = 0; c < 256; c++) d += (double) ((_Float16 *) Q)[h * 256 + c] * (double) ((_Float16 *) (K + j * nb1 + kv * 512))[c]; sc_[j] = d / 16.0; if (sc_[j] > mx) mx = sc_[j]; }
        for (uint32_t c = 0; c < 256; c++) ref[h][c] = 0;
        for (uint32_t j = 0; j <= cp; j++) { const double p = exp(sc_[j] - mx); sum += p; for (uint32_t c = 0; c < 256; c++) ref[h][c] += p * (double) ((_Float16 *) (V + j * nb1 + kv * 512))[c]; }
        for (uint32_t c = 0; c < 256; c++) { ref[h][c] /= sum; if (fabs(ref[h][c]) > rmax) rmax = fabs(ref[h][c]); }
    }
    uint32_t tl[3] = { 1, 2, ctx->n_threads }, ntl = 0, tv[3];
    for (uint32_t i = 0; i < 3; i++) { if (tl[i] > ctx->n_threads || (ntl && tv[ntl - 1] == tl[i])) continue; tv[ntl++] = tl[i]; }
    for (uint32_t sfx = 0; sfx < 2; sfx++) for (uint32_t ti = 0; ti < ntl; ti++) {
        const uint32_t T = tv[ti];
        memset(&x, 0, sizeof(x));
        x.ctx = ctx; x.lk = K; x.lv = V; x.lm = MS;
        x.n_kvh = n_kvh; x.G = G; x.n_kv = n_kv; x.n_blocks = n_kv / 64; x.n_seg = md_x256_nseg(T, n_kvh, x.n_blocks); x.n_items = n_kvh * x.n_seg;
        x.k_nb1 = x.v_nb1 = nb1; x.k_nb2 = x.v_nb2 = 512; x.scale = 1.0f / 16.0f; x.sfx = sfx != 0; x.has_mask = true; x.q_f32 = false; x.dst_f32 = true; x.cp = -1;
        for (uint32_t h = 0; h < nh; h++) { x.q[h] = Q + h * 512; x.o[h] = O + h * 1024; }
        fa_x256_layout_build(&x.L, n_kv, T, x.n_items, G); x.vt = area;
        // warm, then timed reps (about 1 ms)
        for (uint32_t k_ = 0; k_ < x.n_kvh; k_++) atomic_store(&x.done[k_], 0);
        work_queue_run(ctx->work_queue, md_x256_job, &x, T);
        double emax = 0;
        for (uint32_t h = 0; h < nh; h++) for (uint32_t c = 0; c < 256; c++) { const double e = fabs((double) ((float *) (O + h * 1024))[c] - ref[h][c]); if (e > emax) emax = e; }
        const uint32_t reps = 64;
        const uint64_t t0 = HAP_perf_get_qtimer_count();
        for (uint32_t r = 0; r < reps; r++) { for (uint32_t k_ = 0; k_ < x.n_kvh; k_++) atomic_store(&x.done[k_], 0); work_queue_run(ctx->work_queue, md_x256_job, &x, T); }
        const uint64_t t1 = HAP_perf_get_qtimer_count();
        if (w + 4 > end) return w;
        w[0] = (56u << 16) | T; w[1] = x.n_seg | (sfx << 8) | (n_kvh << 16) | (G << 24); w[2] = (uint32_t) (((t1 - t0) * 16ull) / reps);
        w[3] = rmax > 0 ? (uint32_t) (emax / rmax * 1e7) : 0xffffffffu; w += 4;
    }
    return w;
}
uint32_t * md_fa_x256_leaf(struct htp_context * ctx, uint32_t * w, uint32_t * end) {
    for (uint32_t n_kvh = 2; n_kvh <= 4; n_kvh += 2) w = md_fa_x256_leaf1(ctx, w, end, n_kvh);   // Qwen3.5-0.8B / 2B (2 KV heads) and 4B (4 KV heads), G = 4
    return w;
}

MD_HOTZ
static int op_flash_attn_ext_impl(struct htp_ops_context * octx) {
    md_fa_ctx = octx->ctx;   // task 2.1
    const struct htp_tensor * q    = octx->src[0];
    const struct htp_tensor * k    = octx->src[1];
    const struct htp_tensor * v    = octx->src[2];
    const struct htp_tensor * mask = octx->src[3];
    const struct htp_tensor * dst  = octx->dst;

    // Check support
    if ((q->type != HTP_TYPE_F16 && q->type != HTP_TYPE_F32) ||
        (k->type != HTP_TYPE_F16 && k->type != HTP_TYPE_Q8_0) ||
        (v->type != HTP_TYPE_F16 && v->type != HTP_TYPE_Q8_0)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    if (htp_tensor_is_extended(dst)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const struct htp_fa_kernel_params * kparams = (const struct htp_fa_kernel_params *) octx->kernel_params;

    if (kparams->kernel_type == HTP_FA_KERNEL_UNSUPPORTED) {
        return HTP_STATUS_NO_SUPPORT;
    }

    if (!htp_ops_context_set_n_threads(octx, kparams->n_threads)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    if (kparams->kernel_type == HTP_FA_KERNEL_X256) return md_fa_x256_op(octx);   // (plan kernels.fa x): before the step-engine FA checks below (they are the block-outer FA's)

    if (kparams->kernel_type == HTP_FA_KERNEL_HMX) {
        const int rc = hmx_flash_attn_ext(octx);
        if (rc == HTP_STATUS_OK && (octx->ctx->md_flags & HTP_MD_OPHASH) && (kparams->flags & 0x80)) md_hmx_fa_selfcheck(octx);
        return rc;
    }

    struct htp_fa_context factx;
    htp_trace_event_start(&octx->ctx->trace[0], HTP_TRACE_EVT_MD_FASET, 1);   // Q4BMEM: op setup phase 1
    factx.octx = octx;
    factx.k = k;
    factx.v = v;

    factx.src0_div21 = kparams->u.hvx.src0_div21;
    factx.src0_div1  = kparams->u.hvx.src0_div1;

    factx.broadcast_rk2 = kparams->broadcast_rk2;
    factx.broadcast_rk3 = kparams->broadcast_rk3;
    factx.broadcast_rv2 = kparams->broadcast_rv2;
    factx.broadcast_rv3 = kparams->broadcast_rv3;

    if (mask) {
        factx.src3_div2 = kparams->src3_div2;
        factx.src3_div3 = kparams->src3_div3;
    }

    factx.is_q_fp32 = (q->type == HTP_TYPE_F32);
    factx.size_q_row_padded = kparams->u.hvx.size_q_row_padded;
    factx.size_k_row_padded = kparams->u.hvx.size_k_row_padded;
    factx.size_v_row_padded = kparams->u.hvx.size_v_row_padded;

    factx.n_blocks = kparams->n_kv_blocks;

    factx.scale = kparams->scale;
    factx.max_bias = kparams->max_bias;
    factx.has_softcap = (kparams->logit_softcap != 0.0f);
    factx.logit_softcap = 0;
    if (factx.has_softcap) {
        factx.logit_softcap = (__fp16) kparams->logit_softcap;
    }

    factx.n_head_log2 = kparams->n_head_log2;
    factx.m0          = kparams->m0;
    factx.m1          = kparams->m1;

    const uint32_t n_head = q->ne[2];
    if (n_head > 512) {
        return HTP_STATUS_NO_SUPPORT;
    }
    for (uint32_t h = 0; h < n_head; ++h) {
        factx.slopes[h] = (__fp16) ((kparams->max_bias > 0.0f) ? alibi_slope(h, factx.n_head_log2, factx.m0, factx.m1) : 1.0f);
    }

    // total rows in q
    const uint32_t neq1 = q->ne[1];
    const uint32_t neq2 = q->ne[2];
    const uint32_t neq3 = q->ne[3];
    const uint32_t total_qrows = neq1 * neq2 * neq3;

    uint32_t qrow_start = 0;
    uint32_t qrows      = total_qrows;

    if (octx->ctx->mdev.count > 1) {
        const uint32_t mdev_count = octx->ctx->mdev.count;
        const uint32_t mdev_idx   = octx->ctx->mdev.idx;
        const uint32_t n_kv_heads = k->ne[2];
        const uint32_t dst_e_size = (dst->type == HTP_TYPE_F32) ? sizeof(float) : sizeof(__fp16);
        const bool can_split      = htp_tensor_can_row_partition(dst, dst_e_size);

        // head range is contiguous in flat row space only when neq3 == 1
        if (kparams->head_split && can_split && neq3 == 1 && n_kv_heads >= mdev_count && n_kv_heads % mdev_count == 0) {
            const uint32_t G              = kparams->G;
            const uint32_t kv_per_core    = n_kv_heads / mdev_count;
            const uint32_t heads_per_core = kv_per_core * G;
            const uint32_t head_start     = mdev_idx * heads_per_core;
            qrow_start = head_start * neq1;
            qrows      = heads_per_core * neq1;
        } else {
            const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(total_qrows, can_split ? 1 : 0, mdev_idx, mdev_count, &octx->ctx->mdev.count_div);
            qrow_start = range.start;
            qrows      = range.count;
        }
    }

    if (qrows == 0) {
        return HTP_STATUS_OK;
    }

    const uint32_t n_threads = octx->n_threads;

    factx.qrows            = qrows;
    factx.qrow_start       = qrow_start;
    factx.qrows_per_thread = fastdiv(qrows + n_threads - 1, &octx->n_threads_div);

    const bool has_mask  = (mask != NULL);
    const bool has_sinks = (octx->src[4] != NULL);
    struct hvx_fa_vtcm_layout L;
    hvx_fa_vtcm_layout_build(&L, k->ne[0], v->ne[0], factx.is_q_fp32, has_mask, has_sinks, n_head, n_threads);

    if (L.total_bytes > octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    factx.size_q_block = L.size_q_block;
    factx.size_k_block = L.size_k_block;
    factx.size_v_block = L.size_v_block;
    factx.size_m_block = L.size_m_block;
    factx.size_vkq_acc = L.size_vkq_acc;

    uint8_t * const base = octx->ctx->vtcm_base;

    factx.spad_q     = VTCM_LAYOUT_PTR(uint8_t, base, L.off_q);
    factx.spad_k     = VTCM_LAYOUT_PTR(uint8_t, base, L.off_k);
    factx.spad_v     = VTCM_LAYOUT_PTR(uint8_t, base, L.off_v);
    factx.spad_m     = VTCM_LAYOUT_PTR_OPTIONAL(uint8_t, base, L.off_m, has_mask);
    factx.spad_a     = VTCM_LAYOUT_PTR(uint8_t, base, L.off_a);
    factx.spad_sinks = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_sinks, has_sinks);

    // VTCM split (HTP_F2_FACOMPACT): the block-outer decode FA (md_fa_bo_job) reads only spad_q / spad_a (+ the resident K/V copy and
    // the mask row); pack those two at the bottom and put the K/V copy right after them. Only when that job is certain to be chosen
    // below (same conditions as its selection; no sinks), so the stock per-thread path never sees the overlapping buffers.
    size_t md_kv_off = hex_align_up(L.total_bytes, 128);
    const size_t md_qb = hex_align_up(L.size_q_block * n_threads, 128);
    const bool md_compact = (octx->ctx->md_f2 & HTP_F2_FACOMPACT) && (octx->ctx->md_flags & HTP_MD_FASHARED) &&
        (octx->ctx->md_flags2 & HTP_MD2_FABO) && !(octx->ctx->md_flags2 & (HTP_MD2_FA5P | HTP_MD2_FASK)) && !has_sinks && neq1 == 1 &&
        neq3 == 1 && (!mask || mask->ne[2] == 1) && k->type == HTP_TYPE_F16 && v->type == HTP_TYPE_F16 &&
        factx.qrows_per_thread <= FA_HVX_G_MAX;
    if (md_compact) md_kv_off = md_qb + hex_align_up(L.size_vkq_acc * n_threads, 128);   // spad_a moves to md_qb once md_sk is set

    if (has_sinks) {
        const struct htp_tensor * sinks = octx->src[4];
        dma_queue * dma_q = octx->ctx->dma[0];
        dma_queue_push(dma_q, dma_make_data(factx.spad_sinks, sinks->data), L.size_sinks, 0, sinks->size, 1);
        md_fa_pop(dma_q);
    }

    // memdec (HTP_MD_FASHARED): single-token decode, F16 K/V views with all heads contiguous per position
    factx.md_sk = factx.md_sv = factx.md_sm = NULL;
    factx.md_n_desc = 0;
    factx.md_all = false;
    factx.md_extra = 0;
    factx.md_kv = NULL;
    factx.md_ring = false;   // memdec
    factx.md_ring_why = 1;   // 1 = the FASHARED shape condition was false
    factx.md_cur = false;    // FACUR
    factx.md_kvw = false;    // memdec
    factx.md_rp = NULL;
    atomic_init(&factx.md_ready, 0);
    atomic_init(&factx.md_curz, 0);
    if ((octx->ctx->md_flags & HTP_MD_FASHARED) && neq1 == 1 && neq3 == 1 && k->ne[3] == 1 && v->ne[3] == 1 &&
        k->type == HTP_TYPE_F16 && v->type == HTP_TYPE_F16 && k->ne[1] == v->ne[1] && k->ne[2] == v->ne[2] &&
        k->nb[2] == k->ne[0] * 2 && k->nb[1] == k->nb[2] * k->ne[2] && v->nb[2] == v->ne[0] * 2 && v->nb[1] == v->nb[2] * v->ne[2] &&
        (k->nb[1] % 128) == 0 && (v->nb[1] % 128) == 0 && (k->nb[2] % 128) == 0 && (v->nb[2] % 128) == 0 &&
        factx.n_blocks <= MD_FA_MAX_BLOCKS &&
        (!mask || (mask->type == HTP_TYPE_F16 && mask->ne[2] == 1 && mask->ne[3] == 1 && mask->nb[0] == 2 && mask->ne[0] >= k->ne[1]))) {
        const size_t off = md_kv_off;   // VTCM split (HTP_F2_FACOMPACT), else hex_align_up(L.total_bytes, 128)
        const size_t kb = hex_align_up((size_t) k->ne[1] * k->nb[1], 128);
        const size_t vb = hex_align_up((size_t) v->ne[1] * v->nb[1], 128);
        const size_t mb = hex_align_up((size_t) k->ne[1] * 2 + 128, 128);
        struct md_kv_item * it = (octx->ctx->md_flags & HTP_MD_KVPF) ? md_kv_for_op(octx->ctx->pf, octx->op_idx) : NULL;
        // memdec (HTP_MD2_KVS): the agent streams the K/V blocks of this FA as records; only the mask row needs VTCM here
        // memdec (HTP_RING_*): the K/V blocks of this FA come through the K/V window (side stream of the agent)
        struct md_pf_state * mpf = octx->ctx->pf;
        struct md_pf_plan * wp = (mpf && mpf->kvw_on && octx->op_idx < MD_PF_MAX_OPS && mpf->kvw_of_op[octx->op_idx] >= 0 &&
                                  atomic_load_explicit(&mpf->active, memory_order_relaxed) && (octx->ctx->md_flags & HTP_MD_XPF_DED) &&
                                  (octx->ctx->md_flags2 & HTP_MD2_FABO) && !(octx->ctx->md_flags2 & HTP_MD2_FASK) &&
                                  (!mask || mask->ne[2] == 1)) ? &mpf->kvw_plan[mpf->kvw_of_op[octx->op_idx]] : NULL;
        if (!wp && (octx->ctx->md_flags2 & HTP_MD2_KVS) && octx->ctx->pf) {   // debug: why no ring mode
            struct md_pf_plan * q = md_pf_plan_for_op(octx->ctx->pf, octx->op_idx);
            const uint32_t why = !q ? 2 : q->kind != 1 ? 3 :
                                 (q->kv_src[0] != k->data || q->kv_src[1] != v->data) ? 4 : q->kv_rows != k->ne[1] ? 5 :
                                 q->n_tiles != 2 * factx.n_blocks ? 6 : !(off + mb <= octx->ctx->vtcm_size) ? 7 : 0;
            if (why) octx->ctx->pf->kvs_fail = ((octx->ctx->pf->kvs_fail >> 16) + 1) << 16 | why;
        }
        struct md_pf_plan * rp = wp ? wp : ((octx->ctx->md_flags2 & HTP_MD2_KVS) && (octx->ctx->md_flags & HTP_MD_XPF_DED) &&
                                  (octx->ctx->md_flags2 & HTP_MD2_FABO) && !(octx->ctx->md_flags2 & HTP_MD2_FASK) &&
                                  (!mask || mask->ne[2] == 1)) ? md_pf_plan_for_op(octx->ctx->pf, octx->op_idx) : NULL;
        const int64_t kts_d = (octx->ctx->pf && (octx->ctx->md_tail2 & (HTP_T2_FAKTS | HTP_T2_FAKTSV))) ? octx->ctx->pf->kts_delta : 0;   // records from the shadow
        const int64_t kts_dk = (octx->ctx->md_tail2 & HTP_T2_FAKTSV) ? 0 : kts_d;   // KTSV: K from the cache
        // diag: the first ring precondition that fails (2 no plan, 3 kind, 4 K src, 5 V src, 6 rows, 7 row bytes, 8 tiles, 9 op area)
        factx.md_ring_why = !rp ? 2u : rp->kind != 1 ? 3u : rp->kv_src[0] != (uint64_t) ((int64_t) k->data + kts_dk) ? 4u : rp->kv_src[1] != (uint64_t) ((int64_t) v->data + kts_d) ? 5u :
                            rp->kv_rows != k->ne[1] ? 6u : (rp->kv_nb1 != k->nb[1] || v->nb[1] != k->nb[1]) ? 7u : rp->n_tiles != 2 * factx.n_blocks ? 8u : off + mb > octx->ctx->vtcm_size ? 9u : 0u;
        if (rp && rp->kind == 1 && rp->kv_src[0] == (uint64_t) ((int64_t) k->data + kts_dk) && rp->kv_src[1] == (uint64_t) ((int64_t) v->data + kts_d) && rp->kv_rows == k->ne[1] &&
            rp->kv_nb1 == k->nb[1] && v->nb[1] == k->nb[1] && FLASH_ATTN_BLOCK_SIZE == 64 && rp->n_tiles == 2 * factx.n_blocks &&
            off + mb <= octx->ctx->vtcm_size) {
            factx.md_ring = true;
            factx.md_rp   = rp;
            factx.md_kvw  = wp != NULL;   // memdec
            factx.md_rk0  = wp ? mpf->kvw_base + mpf->kvw_blk0[mpf->kvw_of_op[octx->op_idx]] : octx->ctx->pf->tile_off + rp->tile_base;
            factx.md_sk = factx.md_sv = factx.md_sm = base + off;
        } else if (it && octx->ctx->pf->kv_buf && it->k_bytes == k->ne[1] * k->nb[1] && it->v_bytes == v->ne[1] * v->nb[1] &&
            it->k_src == k->data && it->v_src == v->data) {
            factx.md_kv = it;
            factx.md_sk = octx->ctx->pf->kv_buf;
            factx.md_sv = factx.md_sk + kb;
            factx.md_sm = factx.md_sv + vb;
        } else if (off + kb + vb + mb <= octx->ctx->vtcm_size) {
            factx.md_sk = base + off;
            factx.md_sv = base + off + kb;
            factx.md_sm = base + off + kb + vb;
        }
    }

    htp_trace_event_stop(&octx->ctx->trace[0], HTP_TRACE_EVT_MD_FASET, 1);
    htp_trace_event_start(&octx->ctx->trace[0], HTP_TRACE_EVT_MD_FASET, 2);   // Q4BMEM: op setup phase 2 (until the dispatch)
    {   // L2F (diagnostic, GGML_HEXAGON_MDL2 on): which FA operand / scratch pointers are NOT in VTCM (bit set), FA K/V mode, per FA op of the step (record 264)
        extern volatile uint32_t md_l2_diag_on; extern uint32_t md_fa_vt[64][2], md_fa_vt_n;
        if (md_l2_diag_on && md_fa_vt_n < 64) {
            const uint64_t pp[14] = { q->data, k->data, v->data, mask ? mask->data : 0, dst->data, octx->src[4] ? octx->src[4]->data : 0,
                (uint64_t) (uintptr_t) factx.spad_q, (uint64_t) (uintptr_t) factx.spad_k, (uint64_t) (uintptr_t) factx.spad_v, (uint64_t) (uintptr_t) factx.spad_m,
                (uint64_t) (uintptr_t) factx.spad_a, (uint64_t) (uintptr_t) factx.md_sk, (uint64_t) (uintptr_t) factx.md_sv, (uint64_t) (uintptr_t) factx.md_sm };
            uint32_t b = 0; for (int i = 0; i < 14; i++) if (pp[i] && !md_in_vtcm((uintptr_t) pp[i])) b |= 1u << i;
            md_fa_vt[md_fa_vt_n][0] = b; md_fa_vt[md_fa_vt_n][1] = (factx.md_ring ? 1u : factx.md_kv ? 2u : 0u) | (factx.md_ring_why << 8) | ((uint32_t) octx->op_idx << 16); md_fa_vt_n++;
        }
    }
    if (md_compact && factx.md_sk) factx.spad_a = base + md_qb;   // VTCM split: the block-outer job is the one chosen below

    // memdec (HTP_MD2_FAQ8): Q8_0 K/V views (all heads contiguous per position, 136-byte head rows), FABO structure
    factx.md_q8 = false;
    factx.md_q8i = false;
    // memdec (HTP_MD_FAQ8I): no-dequant Q8_0 decode FA (implies the FAQ8 structure)
#if __HVX_ARCH__ >= 79
    const bool md_q8i_ok = (octx->ctx->md_flags & HTP_MD_FAQ8I) && factx.is_q_fp32 && factx.max_bias == 0.0f && !octx->src[4] &&
                           (k->ne[1] % FLASH_ATTN_BLOCK_SIZE) == 0 && (k->nb[1] % 128 == 0 || k->nb[1] % 128 == 64) &&
                           factx.qrows_per_thread <= MDI_MAX_ROWS && (dst->type == HTP_TYPE_F32 || dst->type == HTP_TYPE_F16) &&
                           dst->ne[0] == 128 && mdi_tab_init() == 1;
#else
    const bool md_q8i_ok = false;
#endif
    if (!factx.md_sk && (octx->ctx->md_flags & HTP_MD_FASHARED) && ((octx->ctx->md_flags2 & HTP_MD2_FAQ8) || md_q8i_ok) &&
        neq1 == 1 && neq3 == 1 && k->ne[3] == 1 && v->ne[3] == 1 &&
        k->type == HTP_TYPE_Q8_0 && v->type == HTP_TYPE_Q8_0 && k->ne[0] == 128 && v->ne[0] == 128 &&
        k->ne[1] == v->ne[1] && k->ne[2] == v->ne[2] && k->ne[2] <= 32 &&
        k->nb[2] == 136 && k->nb[1] == k->nb[2] * k->ne[2] && v->nb[2] == 136 && v->nb[1] == v->nb[2] * v->ne[2] &&
        ((size_t) FLASH_ATTN_BLOCK_SIZE * k->nb[1]) % 128 == 0 && factx.n_blocks <= MD_FA_Q8_MAX_BLOCKS &&
        factx.qrows_per_thread <= FA_HVX_G_MAX && !factx.has_softcap &&
        (!mask || (mask->type == HTP_TYPE_F16 && mask->ne[2] == 1 && mask->ne[3] == 1 && mask->nb[0] == 2 && mask->ne[0] >= k->ne[1]))) {
        const size_t off  = hex_align_up(L.total_bytes, 128);
        const size_t kb   = hex_align_up((size_t) k->ne[1] * k->nb[1] + 256, 128);   // +256: unaligned row loads read past the end
        const size_t vb   = hex_align_up((size_t) v->ne[1] * v->nb[1] + 256, 128);
        const size_t mb   = hex_align_up((size_t) k->ne[1] * 2 + 128, 128);
        const size_t slot = md_q8i_ok ? (size_t) k->ne[2] * MDI_SLOT / 2                        // prep slots (k16 + v16 halves)
                                      : (size_t) FLASH_ATTN_BLOCK_SIZE * k->ne[2] * 128 * 2;   // one block, all heads, f16
        uint32_t R = MIN(4u, factx.n_blocks);
        const size_t gsb = (size_t) n_threads * (md_q8i_ok ? 1024 : 256);
        while (R > 0 && off + kb + vb + mb + 2 * R * slot + gsb > octx->ctx->vtcm_size) R--;
        if (R > 0) {
            factx.md_sk = base + off;
            factx.md_sv = base + off + kb;
            factx.md_sm = base + off + kb + vb;
            factx.md_q8_k16 = base + off + kb + vb + mb;
            factx.md_q8_v16 = factx.md_q8_k16 + R * slot;
            factx.md_q8_R = R;
            factx.md_q8_gs = factx.md_q8_v16 + R * slot;
            factx.md_q8i = md_q8i_ok;
            for (int l = 0; l < 64; l++) factx.md_q8_goff[l] = (int16_t) ((l / 4) * k->nb[1] + (l % 4) * 34);
            for (int l = 0; l < 64; l++) factx.md_q8i_goffv[l] = (int16_t) ((l % 16) * k->nb[1] + (l / 16) * 34);
            factx.md_q8 = true;
            uint32_t np = 0;
            for (uint32_t t = 0; t < n_threads; t++) {
                const uint32_t a = qrow_start + factx.qrows_per_thread * t;
                if (a < qrow_start + qrows) np++;
            }
            factx.md_q8_npart = np;
            for (uint32_t i = 0; i < MD_FA_Q8_MAX_BLOCKS; i++) {
                atomic_init(&factx.md_q8_task[i], 0);
                atomic_init(&factx.md_q8_ready[i], 0);
                atomic_init(&factx.md_q8_done[i], 0);
            }
        }
    }

    // memdec (HTP_MD2_FA5P): balance the KV-head groups (GQA pairs) over the threads instead of ceil(rows / threads)
    factx.md_split = false;
    if ((octx->ctx->md_flags2 & HTP_MD2_FA5P) && !factx.md_q8 && neq1 == 1 && neq3 == 1 && qrow_start == 0 && qrows == neq2 &&
        k->ne[2] > 0 && neq2 % k->ne[2] == 0 && n_threads <= HTP_MAX_NTHREADS) {
        const uint32_t G = neq2 / k->ne[2], ng = k->ne[2];
        for (uint32_t t = 0; t < n_threads; t++) {
            factx.md_ir0[t] = (uint16_t) ((t * ng / n_threads) * G);
            factx.md_ir1[t] = (uint16_t) (((t + 1) * ng / n_threads) * G);
        }
        factx.md_split = true;
    }
    // memdec (HTP_MD2_FAKV): hand the FASH K/V copy to the DMA agent
    atomic_init(&factx.md_kv_state, 0);
    struct md_pf_state * md_pf = octx->ctx->pf;
    const bool md_fakv = factx.md_sk && !factx.md_kv && (octx->ctx->md_flags2 & HTP_MD2_FAKV) && md_pf &&
                         (octx->ctx->md_flags & HTP_MD_XPF_DED) && atomic_load_explicit(&md_pf->active, memory_order_acquire) &&
                         !atomic_load_explicit(&md_pf->stopped, memory_order_acquire);
    if (md_fakv) {
        atomic_store_explicit(&factx.md_kv_state, 1u, memory_order_release);
        atomic_store_explicit(&md_pf->fakv_fx, (uintptr_t) &factx, memory_order_release);
    }

    // memdec (HTP_MD2_FABO): block-outer decode FA on the FASH copy
    worker_callback_t md_job = flash_attn_ext_f16_thread;
    if (factx.md_sk && (octx->ctx->md_flags2 & HTP_MD2_FABO) && neq1 == 1 && neq3 == 1 &&
        (!mask || mask->ne[2] == 1) && k->type == HTP_TYPE_F16 && v->type == HTP_TYPE_F16) {
        bool fits = true;
        for (uint32_t t = 0; t < n_threads; t++) {
            uint32_t a = qrow_start + factx.qrows_per_thread * t, b = MIN(a + factx.qrows_per_thread, qrow_start + qrows);
            if (factx.md_split) { a = factx.md_ir0[t]; b = factx.md_ir1[t]; }
            if (b > a && b - a > FA_HVX_G_MAX) fits = false;
        }
        if (fits) md_job = md_fa_bo_job;
    }

#if __HVX_ARCH__ >= 79
    if (factx.md_q8) md_job = factx.md_q8i ? md_fa_bo_q8i_job : md_fa_bo_q8_job;   // memdec / (FA5P/FAKV are not combined with it)
#else
    if (factx.md_q8) md_job = md_fa_bo_q8_job;
#endif

    // memdec (HTP_MD2_KVS): ring mode needs the block-outer kernel with thread 0 holding rows (it re-reads the rows
    // this batch's SET_ROWS); otherwise the FASH copy (op_end drains the records)
    if (factx.md_ring) {
        uint32_t np = 0; bool t0 = false;
        for (uint32_t t = 0; t < n_threads; t++) {
            uint32_t a = qrow_start + factx.qrows_per_thread * t, b = MIN(a + factx.qrows_per_thread, qrow_start + qrows);
            if (factx.md_split) { a = factx.md_ir0[t]; b = factx.md_ir1[t]; }
            if (b > a) { np++; if (t == 0) t0 = true; }
        }
        bool ok = md_job == md_fa_bo_job && t0 && !(octx->ctx->md_flags2 & HTP_MD2_FABOSEQ) && (!md_ss.run || np == MD_SS_NW);   // schedule mode: every worker holds rows (its program has items of this op)
        // rows written by this batch's SET_ROWS into the views (same rule as md_fa_kv_fixup)
        const struct md_kv_item * it = &octx->ctx->pf->kvs[factx.md_rp->kvs];
        uint32_t nfx = 0;
        uint8_t  fb[32];
        const bool cur_on = (octx->ctx->md_tail2 & HTP_T2_FACUR) != 0;   // FACUR: no fix-up list; the rows of this batch's SET_ROWS become the final block
        uint32_t cur_kn = 0, cur_vn = 0;
        uint64_t cur_cell[2] = { 0, 0 }, cur_dkey[2] = { 0, 0 }, cur_row[2] = { 0, 0 };
        uint32_t cur_rb = 0;
        factx.md_cur = false;
        memset(factx.md_fix_n, 0, sizeof(factx.md_fix_n));
        for (uint32_t j = 0; j < it->n_sr && ok; j++) {
            const struct htp_tensor * s0 = (octx)->md_tens + it->sr_i0[j];
            const struct htp_tensor * s1 = MD_SR1(octx, it, j);
            const struct htp_tensor * d  = (octx)->md_tens + it->sr_id[j];
            for (uint32_t i03 = 0; i03 < s0->ne[3] && ok; i03++) {
                for (uint32_t i02 = 0; i02 < s0->ne[2] && ok; i02++) {
                    for (uint32_t i = 0; i < s0->ne[1] && ok; i++) {
                        const uintptr_t a = (uintptr_t) (s1->data + (uint64_t) i * s1->nb[0] + (uint64_t) (i02 % s1->ne[1]) * s1->nb[1] +
                                                         (uint64_t) (i03 % s1->ne[2]) * s1->nb[2]);
                        const int64_t idx = s1->type == HTP_TYPE_I64 ? *(const int64_t *) a : (int64_t) *(const int32_t *) a;
                        if (idx < 0 || (uint64_t) idx >= d->ne[1]) continue;
                        const uint64_t row = d->data + (uint64_t) idx * d->nb[1] + (uint64_t) i02 * d->nb[2] + (uint64_t) i03 * d->nb[3];
                        const uint32_t rb  = d->nb[1];
                        uint32_t kv = 2;
                        uint64_t rel = 0;
                        if (row >= it->k_src && row + rb <= it->k_src + it->k_bytes) { kv = 0; rel = row - it->k_src; }
                        else if (row >= it->v_src && row + rb <= it->v_src + it->v_bytes) { kv = 1; rel = row - it->v_src; }
                        else if ((row < it->k_src + it->k_bytes && it->k_src < row + rb) || (row < it->v_src + it->v_bytes && it->v_src < row + rb)) { ok = false; break; }
                        if (kv == 2) continue;
                        if (cur_on) {   // FACUR: remember the row (cache cell = rel / row bytes), do not list it for a fix-up
                            if (rb != k->nb[1] || s0->ne[1] * s0->ne[2] * s0->ne[3] != 1) { ok = false; break; }
                            // DMACOH[private]: address capture only, no load here (the loads are in md_fa_cur_merge, tagged inval)
                            if (kv == 0) { cur_kn++; cur_cell[0] = rel / rb; cur_dkey[0] = d->data; cur_rb = rb; cur_row[0] = row; }
                            // DMACOH[private]: address capture only, no load here (the loads are in md_fa_cur_merge, tagged inval)
                            else         { cur_vn++; cur_cell[1] = rel / rb; cur_dkey[1] = d->data; cur_row[1] = row; }
                            continue;
                        }
                        const uint32_t blk = (uint32_t) (rel / (64u * k->nb[1]));
                        const uint32_t ro  = (uint32_t) (rel - (uint64_t) blk * 64u * k->nb[1]);
                        if (nfx == 32 || blk >= factx.n_blocks || ro + rb > 64u * k->nb[1]) { ok = false; break; }
                        fb[nfx] = (uint8_t) blk; factx.md_fix_kv[nfx] = (uint8_t) kv; factx.md_fix_off[nfx] = ro;
                        factx.md_fix_b[nfx] = rb; factx.md_fix_src[nfx] = row; nfx++;
                    }
                }
            }
        }
        if (cur_on && ok) {
            ok = cur_kn == 1 && cur_vn == 1 && cur_cell[0] == cur_cell[1] && cur_cell[0] < k->ne[1] && mask != NULL && factx.has_softcap == false && k->ne[0] % 64 == 0 && v->ne[0] % 64 == 0 && (!factx.md_split || factx.md_ir0[0] < factx.md_ir1[0])   /* the current-cell zero fill (md_fa_ring_wait) runs on thread 0 (schedule mode , FK, the stream engine) */;
            if (ok && md_cur_on()) {   // runtime-loaded step table (SD item 4): the current row is the SET_ROWS row kept in the md_cur slots (the same slots the HMX FA merges); a row without its slot dies (79)
                const uint8_t * ck = NULL, * cv = NULL;
                for (uint32_t e = 0; e < md_cur.n && e < MD_CUR_N; e++) {
                    if (md_cur.bytes[e] != cur_rb) continue;
                    if (md_cur.addr[e] == cur_row[0]) { ck = md_cur_slot(e); md_cur.used |= 1u << e; }
                    if (md_cur.addr[e] == cur_row[1]) { cv = md_cur_slot(e); md_cur.used |= 1u << e; }
                }
                if (!ck || !cv || md_cur.n != 2 || md_cur.used != 3u) { md_ss_fail(octx->ctx, 79, md_cur.n, md_cur.used | 0x40000u); ok = false; }
                else { factx.md_cur_k = (uint8_t *) ck; factx.md_cur_v = (uint8_t *) cv; factx.md_cur = true; factx.md_cur_idx = (uint32_t) cur_cell[0]; __atomic_fetch_add(&md_cur_ops, 1u, __ATOMIC_RELAXED); }
                md_cur.n = 0; md_cur.used = 0;   // the next layer's SET_ROWS fill the slots again
            } else if (ok) {   // 1.1: the current row comes from the VTCM copy the SET_ROWS workers kept (set-rows-ops.c), found by the cache tensor each slot belongs to; a missing pairing is NO_SUPPORT (no DDR fallback)
                struct md_pf_state * pfc = octx->ctx->pf; int ks = -1, vs = -1;
                if (pfc && pfc->cur_buf && cur_rb <= MD_CUR_ROW) for (int sidx = 0; sidx < 2; sidx++) {
                    const uint64_t key_ = __atomic_load_n(&pfc->cur_key[sidx], __ATOMIC_ACQUIRE);   // pairs with the producer's release after its fence + write completion
                    const uint32_t len_ = __atomic_load_n(&pfc->cur_len[sidx], __ATOMIC_RELAXED);
                    if (key_ == cur_dkey[0] && len_ == cur_rb) ks = sidx;
                    if (key_ == cur_dkey[1] && len_ == cur_rb) vs = sidx;
                }
                if (ks < 0 || vs < 0 || ks == vs) { md_ss_fail(octx->ctx, 36, (uint32_t) (ks + 1) | ((uint32_t) (vs + 1) << 8), cur_rb); ok = false; }
                else { factx.md_cur_k = pfc->cur_buf + (size_t) ks * MD_CUR_ROW; factx.md_cur_v = pfc->cur_buf + (size_t) vs * MD_CUR_ROW; factx.md_cur = true; factx.md_cur_idx = (uint32_t) cur_cell[0]; __atomic_fetch_add(&md_cur_ops, 1u, __ATOMIC_RELAXED); }
            }
        }
        if (cur_on && !ok) return HTP_STATUS_NO_SUPPORT;   // no fallback: the cached pass alone would be wrong
        if (!ok) octx->ctx->pf->kvs_fail = ((octx->ctx->pf->kvs_fail >> 16) + 1) << 16 | (md_job != md_fa_bo_job ? 8 : !t0 ? 9 : 10);
        else octx->ctx->pf->kvs_ring++;
        if (ok) {
            // group the rows by block (stable)
            uint8_t  ok_kv[32]; uint32_t ok_off[32], ok_b[32]; uint64_t ok_src[32];
            uint32_t m = 0;
            for (uint32_t blk = 0; blk < factx.n_blocks; blk++) {
                factx.md_fix_s[blk] = (uint8_t) m;
                for (uint32_t i = 0; i < nfx; i++) {
                    if (fb[i] != blk) continue;
                    ok_kv[m] = factx.md_fix_kv[i]; ok_off[m] = factx.md_fix_off[i]; ok_b[m] = factx.md_fix_b[i]; ok_src[m] = factx.md_fix_src[i];
                    m++;
                }
                factx.md_fix_n[blk] = (uint8_t) (m - factx.md_fix_s[blk]);
            }
            memcpy(factx.md_fix_kv, ok_kv, m); memcpy(factx.md_fix_off, ok_off, m * 4); memcpy(factx.md_fix_b, ok_b, m * 4);
            memcpy(factx.md_fix_src, ok_src, m * 8);
            factx.md_npart = np;
            for (uint32_t i = 0; i < MD_KVS_MAX_BLOCKS; i++) { atomic_init(&factx.md_blk_cnt[i], 0); atomic_init(&factx.md_fixed[i], 0); }
        } else {
            // fall back to the FASH copy in the op area if it fits (the agent's records are drained by md_pf_op_end)
            factx.md_ring = false;
            factx.md_ring_why = 10;   // diag: ring taken, then dropped (fix-up list)
            const size_t off = hex_align_up(L.total_bytes, 128);
            const size_t kb = hex_align_up((size_t) k->ne[1] * k->nb[1], 128);
            const size_t vb = hex_align_up((size_t) v->ne[1] * v->nb[1], 128);
            const size_t mb = hex_align_up((size_t) k->ne[1] * 2 + 128, 128);
            if (off + kb + vb + mb <= octx->ctx->vtcm_size) {
                factx.md_sk = base + off; factx.md_sv = base + off + kb; factx.md_sm = base + off + kb + vb;
            } else {
                return HTP_STATUS_NO_SUPPORT;
            }
        }
    }

    if ((octx->ctx->md_tail2 & HTP_T2_FACUR) && (!factx.md_cur || md_job != md_fa_bo_job || !(octx->ctx->md_f2 & HTP_F2_FAQKX) ||
                                              (octx->ctx->md_flags2 & (HTP_MD2_FASK | HTP_MD2_FABOS2)) || factx.md_q8)) return HTP_STATUS_NO_SUPPORT;
    // (HTP_T2_FABLK, plan threads.fa_balance block): ring-mode FA split by K/V block (md_fa_bo_blk_job). Only the stream engine's record path (no schedule
    // mode, no K/V window, no FACUR), the x bodies, no sinks / softcap, all heads on every worker, the DMA agent outside the FA threads; else the head split below
    factx.md_bk = false;
    atomic_init(&factx.md_bk_done, 0);
    factx.md_hx = 0;
    factx.md_hq = false; factx.md_hq_base = NULL; factx.md_hq_stride = 0; factx.md_hq_nk = 0; factx.md_hq_pv = false; factx.md_hq_sfm = false;
    factx.md_kts = factx.md_kts_rb = false; factx.md_kts_delta = 0; factx.md_kts_scr = NULL; factx.md_kts_scr_stride = 0;
    factx.md_kts_v = factx.md_hpipe = factx.md_qs = false; factx.md_qs_base = NULL; atomic_init(&factx.md_qs_done, 0);
    if ((octx->ctx->md_tail2 & HTP_T2_FABLK) && octx->ctx->md_decode && neq1 == 1 && neq3 == 1) {   // a4k28: a planned block split never degrades to the head split silently
        const uint32_t bm = (!factx.md_ring ? 1u : 0u) | (factx.md_kvw ? 2u : 0u) | (factx.md_cur ? 4u : 0u) | (md_ss.run ? 8u : 0u) | (md_job != md_fa_bo_job ? 0x10u : 0u) |
                            (!(octx->ctx->md_f2 & HTP_F2_FAQKX) ? 0x20u : 0u) | (factx.md_split ? 0x40u : 0u) | ((octx->src[4] || factx.has_softcap) ? 0x80u : 0u) |
                            ((qrow_start != 0 || qrows != neq2 || neq2 < 1 || neq2 > MD_FABLK_ROWS) ? 0x100u : 0u) | ((n_threads < 2 || n_threads > HTP_MAX_NTHREADS) ? 0x200u : 0u) |
                            (factx.n_blocks < n_threads ? 0x400u : 0u) | ((!octx->ctx->pf || octx->ctx->pf->agent_id < n_threads) ? 0x800u : 0u) | (factx.md_sm == NULL ? 0x1000u : 0u) |
                            ((v->ne[0] % 32 != 0 || v->ne[0] > 128) ? 0x2000u : 0u) | ((dst->type != HTP_TYPE_F32 && dst->type != HTP_TYPE_F16) ? 0x4000u : 0u) |
                            ((octx->ctx->md_flags2 & (HTP_MD2_FASK | HTP_MD2_FABOS2 | HTP_MD2_FABOSEQ)) ? 0x8000u : 0u);
        if (bm) { md_ss_fail(octx->ctx, 103, bm | ((factx.md_ring_why & 0xffu) << 16) | ((octx->op_idx & 0xffu) << 24), octx->op_idx); return HTP_STATUS_NO_SUPPORT; }   // ring-setup reason (bits 16..23) and op index low byte (24..31) // reason 103: arg = the unmet preconditions (1 records, 2 K/V window, 4 FACUR, 8 schedule mode,...)
    }
    if ((octx->ctx->md_tail2 & HTP_T2_FABLK) && factx.md_ring && !factx.md_kvw && !factx.md_cur && !md_ss.run && md_job == md_fa_bo_job &&
        (octx->ctx->md_f2 & HTP_F2_FAQKX) && !factx.md_split && !octx->src[4] && !factx.has_softcap && neq1 == 1 && neq3 == 1 &&
        qrow_start == 0 && qrows == neq2 && neq2 >= 1 && neq2 <= MD_FABLK_ROWS && n_threads >= 2 && n_threads <= HTP_MAX_NTHREADS &&
        factx.n_blocks >= n_threads && octx->ctx->pf && octx->ctx->pf->agent_id >= n_threads && factx.md_sm != NULL &&
        v->ne[0] % 32 == 0 && v->ne[0] <= 128 && (dst->type == HTP_TYPE_F32 || dst->type == HTP_TYPE_F16) &&
        !(octx->ctx->md_flags2 & (HTP_MD2_FASK | HTP_MD2_FABOS2 | HTP_MD2_FABOSEQ))) {
        const size_t sacc   = hex_round_up(v->ne[0] * sizeof(float), 128);
        const bool   qtk    = (k->ne[0] == 64 || k->ne[0] == 128);   // QT at head_dim 64 and 128 (16 q vectors per 64 of DK)
        const size_t qvb    = (size_t) 16 * 128 * (k->ne[0] / 64);
        const bool   qsn    = (octx->ctx->md_tail2 & HTP_T2_FAQS) && (octx->ctx->md_tail2 & HTP_T2_FAQT) && qtk;   // one shared q-vector area instead of one per worker
        const size_t qtb    = ((octx->ctx->md_tail2 & HTP_T2_FAQT) && qtk && !qsn) ? qvb : 0;   // q vectors of mdq_qk per head
        const size_t qsb    = qsn ? hex_align_up((size_t) neq2 * (factx.size_q_row_padded + qvb), 128) : 0;
        const size_t stride = hex_align_up((size_t) neq2 * (factx.size_q_row_padded + sacc + 3 * 128 + qtb), 128);
        const size_t boff   = (size_t) ((uint8_t *) factx.md_sm - base) + hex_align_up((size_t) k->ne[1] * 2 + 128, 128);   // behind the mask row
        bool qok = true;
        for (uint32_t t = 1; t < n_threads; t++) if (!dma_queue_empty(octx->ctx->dma[t])) qok = false;   // the fix-up DMAs of workers 1..n-1 are pushed and popped on their own queue
        if (boff + (size_t) n_threads * stride + qsb > octx->ctx->vtcm_size) {   // a4k27: the planned block split (threads.fa_balance block) does not fit: fail, no silent head split
            md_ss_fail(octx->ctx, 102, 1u | ((uint32_t) ((boff + (size_t) n_threads * stride + qsb) >> 10) << 8), (uint32_t) (octx->ctx->vtcm_size >> 10));
            return HTP_STATUS_NO_SUPPORT;
        }
        if (!qok) { md_ss_fail(octx->ctx, 102, 2u, octx->op_idx); return HTP_STATUS_NO_SUPPORT; }   // a4k27: a worker queue still holds descriptors at the op start
        if (qok && boff + (size_t) n_threads * stride + qsb <= octx->ctx->vtcm_size) {   // QS: no block split without its shared area (the workers have no own q vectors then)
            factx.md_bk        = true;
            factx.md_bk_nt     = n_threads;
            factx.md_bk_base   = base + boff;
            factx.md_bk_stride = stride;
            const uint32_t per = (neq2 + n_threads - 1) / n_threads;
            for (uint32_t t = 0; t <= n_threads; t++) factx.md_bk_r0[t] = (uint16_t) MIN(t * per, neq2);
            factx.md_bk_off = 0;
            if (octx->ctx->md_apoll & HTP_APOLL_FABAL) md_fa_bk_balance(&factx, n_threads, neq2, 0);
            factx.md_ts = (octx->ctx->md_apoll & HTP_APOLL_FATS) != 0;   // tail split (md_fa_thread_bo_xb checks the path)
            for (uint32_t t = 0; t < HTP_MAX_NTHREADS; t++) atomic_init(&factx.md_ts_cnt[t], 0);   // remainder blocks to the last workers, merge heads weighted
            md_job = md_fa_bo_blk_job;
            uint8_t * bk_end = factx.md_bk_base + (size_t) n_threads * stride;
            if (qsn) { factx.md_qs = true; factx.md_qs_base = bk_end; bk_end += qsb; }   // shared Q rows + q vectors (fit checked above)
#if __HVX_ARCH__ >= 79
            // HMX tile ops for QK / PV (Llama shape), tile area behind the block-split areas (2 KiB aligned), one HMX job per op
            factx.md_hx = 0;
            const uint32_t ngq = neq2 / 4;
            const size_t hxs = (size_t) (2 * ngq + 4 + 4 + 2 + 2 + 2 + 1) * 2048;
            uint8_t * hxb = (uint8_t *) hex_align_up((uintptr_t) bk_end, 2048);
            const bool hpv = (octx->ctx->md_tail2 & HTP_T2_FAHPV) != 0;   // PV only (QK stays on HVX: kvl or t16)
            const bool hpipe = hpv && (octx->ctx->md_tail2 & HTP_T2_FAHPIPE);   // two P / V / O sets
            const size_t hxs2 = hpv ? (size_t) (4 + 2 + 2) * 2048 * (hpipe ? 2 : 1) : hxs;
            const bool kts = (octx->ctx->md_tail2 & HTP_T2_FAKTS) && factx.md_ring && octx->ctx->pf && octx->ctx->pf->kts_delta != 0;
            const bool ktsv = (octx->ctx->md_tail2 & HTP_T2_FAKTSV) && factx.md_ring && octx->ctx->pf && octx->ctx->pf->kts_delta != 0;
            const size_t hxs3 = hxs2 + ((kts || ktsv) ? (size_t) 64 * k->nb[1] : 0);   // + the 64 KiB staging of the block owner (row-major block / current rows)
            if ((octx->ctx->md_tail2 & HTP_T2_FAHMX) && octx->ctx->hmx_enabled && octx->ctx->hmx_queue && !octx->ctx->md_hmx_awake) {   // a4k27: the plan asks for HMX: wake it, never fall back for that
                hmx_queue_wakeup(octx->ctx->hmx_queue); octx->ctx->md_hmx_awake = true;
            }
            if ((octx->ctx->md_tail2 & HTP_T2_FAHMX) && octx->ctx->hmx_enabled && octx->ctx->hmx_queue && octx->ctx->md_hmx_awake && k->ne[0] == 64 && v->ne[0] == 64 &&
                k->ne[2] > 0 && neq2 == 4 * k->ne[2] && factx.max_bias == 0.0f && mask != NULL && (k->ne[1] % FLASH_ATTN_BLOCK_SIZE) == 0 && k->nb[1] == v->nb[1] &&
                (octx->ctx->md_flags2 & HTP_MD2_FAQK2) && (octx->ctx->md_f2 & HTP_F2_FAPVX) && (octx->ctx->md_f2 & HTP_F2_FAQKX4) &&
                (!hpv || (octx->ctx->md_f2 & HTP_F2_FASFM4)) &&
                (!kts || (!hpv && k->nb[2] == 128 && k->nb[1] == (size_t) k->ne[2] * 128 && v->nb[1] == k->nb[1])) &&
                (!ktsv || (hpv && v->nb[2] == 128 && v->nb[1] == (size_t) v->ne[2] * 128)) &&
                (size_t) (hxb - base) + (size_t) n_threads * hxs3 + 512 <= octx->ctx->vtcm_size) {
                factx.md_hx_base = hxb; factx.md_hx_stride = hxs3;
                factx.md_hx_scqk = hxb + (size_t) n_threads * hxs3; factx.md_hx_scid = factx.md_hx_scqk + 256;
                factx.md_hpipe = hpipe;
                if (kts || ktsv) {
                    factx.md_kts = true; factx.md_kts_v = ktsv; factx.md_kts_delta = octx->ctx->pf->kts_delta;
                    factx.md_kts_scr = hxb + hxs2; factx.md_kts_scr_stride = hxs3;   // after the worker's tiles, 2 KiB aligned
                    factx.md_kts_rb = !md_kvt_layer_current(k->data, octx->ctx->md_kvt_epoch);
                }
                hmx_init_column_scales(factx.md_hx_scqk, hvx_vec_splat_f16(factx.scale));
                hmx_init_column_scales(factx.md_hx_scid, Q6_V_vsplat_R(0x3c00));
                md_fah_st.nw = n_threads; md_fah_st.ph = false;
                for (uint32_t t = 0; t < HTP_MAX_NTHREADS; t++) { atomic_store_explicit(&md_fah_st.mb[t].req, 0, memory_order_relaxed); atomic_store_explicit(&md_fah_st.mb[t].done, 0, memory_order_relaxed); }
                atomic_store_explicit(&md_fah_st.fail, 0, memory_order_relaxed);
                factx.md_hx = hmx_queue_push(octx->ctx->hmx_queue, hmx_queue_make_desc(md_fah_loop, &md_fah_st)) ? (hpv ? 2 : 1) : 0;
                if (!factx.md_hx) factx.md_kts = false;   // no HMX job -> the check before the dispatch fails the op (reason 96) // hex_ord_pub inside: scales and mailboxes visible first
            } else if ((octx->ctx->md_tail2 & HTP_T2_FAHMX) && (size_t) (hxb - base) + (size_t) n_threads * hxs3 + 512 > octx->ctx->vtcm_size) {
                // a4k27: kernels.fa_hmx was planned but its tile areas do not fit the op area: the step fails (reason 102, arg 3 | needed KiB << 8; b = op area KiB),
                // no silent HVX bodies (ring sweep: 7.25 MiB reserve = 768 KiB op area ran the HVX path, +0.43 ms, other text). md-plan refuses such a plan.
                md_ss_fail(octx->ctx, 102, 3u | ((uint32_t) (((size_t) (hxb - base) + (size_t) n_threads * hxs3 + 512) >> 10) << 8), (uint32_t) (octx->ctx->vtcm_size >> 10));
                return HTP_STATUS_NO_SUPPORT;
            } else if (octx->ctx->md_tail2 & HTP_T2_FAHMX) {
                md_ss_fail(octx->ctx, 102, 4u | ((uint32_t) octx->ctx->hmx_enabled << 8) | ((uint32_t) (octx->ctx->hmx_queue != NULL) << 9) | ((uint32_t) k->ne[0] << 16), (uint32_t) neq2);   // a4k27: HMX planned, shape / unit not usable
                return HTP_STATUS_NO_SUPPORT;
            } else if ((kts || ktsv) && (size_t) (hxb - base) + (size_t) n_threads * hxs3 + 512 > octx->ctx->vtcm_size) {
                // a4k24: the tile records need the HMX tile area + a 64-row staging block per worker; on a 1 MiB op area that fits only with the shared q area (kernels.fa_qprep
                // shared): say so (reason 96, arg 0x21, needed / available KiB) instead of the generic "records hold tiles" failure below (hx3r _rz_ktsv: code 156 arg 0x20)
                md_ss_fail(octx->ctx, 96, 0x21u | ((uint32_t) (((size_t) (hxb - base) + (size_t) n_threads * hxs3 + 512) >> 10) << 8), (uint32_t) (octx->ctx->vtcm_size >> 10));
            }
#endif
#if __HVX_ARCH__ >= 73
            // (HTP_APOLL_FAHQ): per-worker HMX area behind the block-split areas (2 KiB aligned); one HMX job per op serves the workers' mailboxes (md_fah_loop, op 2)
            factx.md_hq = false;
            if (octx->ctx->md_apoll & HTP_APOLL_FAHQ) {
                const uint32_t nkv = (uint32_t) k->ne[2], DKh = (uint32_t) k->ne[0];
                const uint32_t nk = nkv ? nkv * DKh / 32 : 0;
                const bool hpv = (octx->ctx->md_apoll & HTP_APOLL_FAHQPV) != 0;
                const size_t hqs = (size_t) (3 * nk + 3 + (hpv ? 2 * nkv + (uint32_t) v->ne[0] / 32 : 0)) * 2048 + 8192;   // + the score vectors (64: md_hq_scores keeps its odd rows in sc[32..63]); PV: P tiles, O tiles
                uint8_t * hqb = (uint8_t *) hex_align_up((uintptr_t) bk_end, 2048);
                const bool shape = nkv > 0 && (DKh == 64 || DKh == 128) && v->ne[0] == DKh && neq2 <= 32 && neq2 % nkv == 0 && neq2 / nkv <= FA_HVX_G_MAX &&
                                   factx.max_bias == 0.0f && mask != NULL && (k->ne[1] % FLASH_ATTN_BLOCK_SIZE) == 0 && (k->nb[1] % 128) == 0 && (k->nb[2] % 128) == 0 &&
                                   (octx->ctx->md_flags2 & HTP_MD2_FAQK2) && (octx->ctx->md_f2 & HTP_F2_FAPVX) && !(octx->ctx->md_tail2 & (HTP_T2_FAQT | HTP_T2_FAHMX)) && !factx.md_hx;
                if (!octx->ctx->hmx_enabled || !octx->ctx->hmx_queue || !shape) {
                    md_ss_fail(octx->ctx, 102, 6u | ((uint32_t) octx->ctx->hmx_enabled << 8) | ((uint32_t) (octx->ctx->hmx_queue != NULL) << 9) | ((uint32_t) shape << 10) | (DKh << 16), (uint32_t) neq2);   // planned, unit / shape not usable
                    return HTP_STATUS_NO_SUPPORT;
                }
                if ((size_t) (hqb - base) + (size_t) n_threads * hqs > octx->ctx->vtcm_size) {   // the plan loader mirrors this fit rule
                    md_ss_fail(octx->ctx, 102, 5u | ((uint32_t) (((size_t) (hqb - base) + (size_t) n_threads * hqs) >> 10) << 8), (uint32_t) (octx->ctx->vtcm_size >> 10));
                    return HTP_STATUS_NO_SUPPORT;
                }
                if (!octx->ctx->md_hmx_awake) { hmx_queue_wakeup(octx->ctx->hmx_queue); octx->ctx->md_hmx_awake = true; }
                if (hpv && (neq2 % 2 || (k->nb[2] % 128) || (v->nb[2] % 128) || (v->nb[1] % 128))) { md_ss_fail(octx->ctx, 102, 8u, (uint32_t) neq2); return HTP_STATUS_NO_SUPPORT; }   // PV: head pairs, aligned V rows
                factx.md_hq_base = hqb; factx.md_hq_stride = hqs; factx.md_hq_nk = nk; factx.md_hq_pv = hpv; factx.md_hq_sfm = hpv && (octx->ctx->md_apoll & HTP_APOLL_FAHQSFM);
                md_fah_st.nw = n_threads; md_fah_st.ph = (octx->ctx->md_ebv[3] & 0x00040000u) != 0 && n_threads <= 5;   // slot 5 free (FA workers 0..4)
                for (uint32_t t = 0; t < HTP_MAX_NTHREADS; t++) { atomic_store_explicit(&md_fah_st.mb[t].req, 0, memory_order_relaxed); atomic_store_explicit(&md_fah_st.mb[t].done, 0, memory_order_relaxed); }
                atomic_store_explicit(&md_fah_st.fail, 0, memory_order_relaxed);
                factx.md_hq = hmx_queue_push(octx->ctx->hmx_queue, hmx_queue_make_desc(md_fah_loop, &md_fah_st));
                if (!factx.md_hq) { md_ss_fail(octx->ctx, 102, 7u, octx->op_idx); return HTP_STATUS_NO_SUPPORT; }
            }
#endif
        }
    }
    // memdec (HTP_MD2_FASK): split-K over (GQA pair, segment) items
    factx.md_sk_on = false;
    factx.md_sk_skip_agent = false;
    {
        static float * md_sk_buf = NULL;
        static size_t  md_sk_cap = 0;
        const uint32_t segb = (octx->ctx->md_flags2 & HTP_MD2_FASK) ? MAX(1u, octx->ctx->md_fask_blocks & 0xff) : 0;
        if (segb && md_job == md_fa_bo_job && !factx.md_split && factx.md_sk && !factx.md_kv && !factx.has_softcap && !octx->src[4] &&
            k->ne[0] == 128 && v->ne[0] == 128 && neq1 == 1 && neq3 == 1 && qrow_start == 0 && qrows == neq2 &&
            k->ne[2] > 0 && neq2 == 2 * k->ne[2] && (octx->ctx->md_flags2 & HTP_MD2_FAQK2) && dst->ne[0] == 128 &&
            (octx->ctx->md_flags2 & HTP_MD2_FABOS2) && factx.size_q_row_padded >= 256 && factx.is_q_fp32) {
            const uint32_t n_seg = (factx.n_blocks + segb - 1) / segb;
            const size_t need = (size_t) n_seg * k->ne[2] * 2 * MD_FA_SK_STRIDE * sizeof(float);
            if (need > md_sk_cap) {
                free(md_sk_buf);
                md_sk_buf = memalign(128, need);
                md_sk_cap = md_sk_buf ? need : 0;
            }
            if (md_sk_buf) {
                factx.md_sk_on = true;
                factx.md_sk_skip_agent = (octx->ctx->md_flags2 & HTP_MD2_FASKX) != 0;
                factx.md_sk_seg_blocks = segb;
                factx.md_sk_n_seg = n_seg;
                factx.md_sk_n_items = n_seg * k->ne[2];
                factx.md_sk_part = md_sk_buf;
                atomic_init(&factx.md_sk_next, 0);
                md_job = md_fa_bo_sk_job;
            }
        }
    }

    htp_trace_event_stop(&octx->ctx->trace[0], HTP_TRACE_EVT_MD_FASET, 2);
    // KVOP1: a step-table FA without K / V records (plan qwen35.kv op) reads its own K / V copy (thread 0's DMAs of the unit): the schedule-mode
    // checks below (ring blocks, block-outer job, fix-ups) belong to FAs whose blocks the agent stream holds
    if (md_ss.run && !(md_ss.q && !md_q_fa_records(octx->op_idx))) {   // a planned FA that cannot run from the schedule is an error, never a silent fall-back (the stream already holds its blocks)
        if (!factx.md_ring || md_job != md_fa_bo_job || n_threads != MD_SS_NW) { md_ss_fail(octx->ctx, 12, octx->op_idx, n_threads); return HTP_STATUS_NO_SUPPORT; }
        md_ss_set_fixup(md_fa_ss_fixup, &factx); md_ss_set_fixup_need(md_fa_ss_fixup_need);
        uint32_t fm = 0;   // blocks that hold a row of this step's SET_ROWS (FIXUP is a no-op for the others); FAEARLY: the workers skip their waits for the other blocks
        for (uint32_t blk = 0; blk < factx.n_blocks && blk < 32; blk++) if (factx.md_fix_n[blk]) fm |= 1u << blk;
        md_ss.fa_fixmask = fm;
        factx.fe = octx->ctx->md_fe;
        if ((octx->ctx->md_tail2 & HTP_T2_FAEARLY) != 0 && (!factx.fe || factx.md_cur || factx.n_blocks > 16)) { md_ss_fail(octx->ctx, 29, factx.fe != NULL, factx.n_blocks); return HTP_STATUS_NO_SUPPORT; }
        if (factx.fe && (uint8_t *) factx.md_sm + hex_align_up((size_t) k->ne[1] * 2 + 128, 128) > (uint8_t *) octx->ctx->vtcm_base + octx->ctx->vtcm_size - md_fe_bytes(factx.fe)) {
            md_ss_fail(octx->ctx, 30, (uint32_t) md_fe_bytes(factx.fe), (uint32_t) ((uint8_t *) factx.md_sm - (uint8_t *) octx->ctx->vtcm_base));   // FA scratch and the pre-stage scratch overlap
            return HTP_STATUS_NO_SUPPORT;
        }
    } else {
        factx.fe = NULL;
    }
    if (factx.md_ring && octx->ctx->pf && (octx->ctx->md_tail2 & (HTP_T2_FAKTS | HTP_T2_FAKTSV)) && octx->ctx->pf->kts_delta && !factx.md_kts) {
        md_ss_fail(octx->ctx, 96, 0x20u, octx->op_idx);   // the records hold tiles; only the block-split HMX path reads them (no silent row-major reading)
        return HTP_STATUS_NO_SUPPORT;
    }
    MD_TE(TE_FAPH, octx->op_idx, 0x71);
    md_fa_tj_fn = md_job;
    work_queue_run(octx->ctx->work_queue, MD_TRC_LIVE() ? md_fa_tj : md_job, &factx, n_threads);
    MD_TE(TE_FAPH, octx->op_idx, 0x72);
    if (md_ss.run) md_ss_set_fixup(NULL, NULL);
    if (factx.md_sk_on) md_fa_sk_reduce(&factx);
#if __HVX_ARCH__ >= 79
    if (factx.md_kts && factx.md_kts_rb) md_kvt_layer_mark(k->data, octx->ctx->md_kvt_epoch);   // this layer's shadow is current from the next FA on
    if (factx.md_bk && factx.md_hx) {   // the HMX job ends after every worker posted its final mailbox entry
        hmx_queue_pop(octx->ctx->hmx_queue);
        if (atomic_load_explicit(&md_fah_st.fail, memory_order_acquire)) md_ss_fail(octx->ctx, 38, 0xd0ffu, octx->op_idx);
    }
#endif

    if (md_fakv) {
        atomic_exchange_explicit(&md_pf->fakv_fx, (uintptr_t) 0, memory_order_acq_rel);
    }

    if (factx.md_sk) {
        for (uint32_t i = 0; i < factx.md_n_desc + factx.md_extra; i++) {
            dma_queue_pop(octx->ctx->dma[0]);
        }
    }

    return HTP_STATUS_OK;
}

// MDFACHK (vbcfg 0x00400000): fp64 reference of every single-token F16 flash attention, compared with what the op just wrote.
// Per op one record (op index, DK, n_kv | n_head << 16, max |err|, max |ref|, bit patterns of the floats) returned through the response words.
uint32_t md_fa_rec[64][7];
uint32_t md_fa_rec_n;
uint32_t md_fa_chk_ord;   // a4k23: decode-FA ordinal inside the batch (MDFACHK=0x1NN), reset with the records (main.c)
extern volatile uint32_t md_in_armed;   // a4k23 (main.c): 1 while an armed (speculative) step runs its ops
static void md_fa_fp64chk(struct htp_ops_context * octx) {
    const struct htp_tensor * q = octx->src[0], * k = octx->src[1], * v = octx->src[2], * mask = octx->src[3], * dst = octx->dst;
    const struct htp_fa_kernel_params * kp = (const struct htp_fa_kernel_params *) octx->kernel_params;
    const uint32_t fsel = octx->ctx->md_ebv[1] & 0xffff0000u;   // a4k26: 'FC' = one FA ordinal, 'FD' = ordinals lo..hi; none = every FA
    if (md_in_armed && fsel != 0x46430000u && fsel != 0x46440000u) return;   // a4k23: all-FA checks skip armed steps (they doubled the step time); a selection checks armed steps too (a4k26: step 13 of fdiag5 was armed)
    if (md_fa_rec_n >= 40 || q->ne[1] != 1 || q->ne[3] != 1 || q->type != HTP_TYPE_F32 || k->type != HTP_TYPE_F16 || v->type != HTP_TYPE_F16 ||
        dst->type != HTP_TYPE_F32 || octx->src[4] || kp->max_bias != 0.0f || kp->logit_softcap != 0.0f || octx->ctx->mdev.count > 1) return;
    if (fsel == 0x46430000u && md_fa_chk_ord++ != (octx->ctx->md_ebv[1] & 0xffu)) return;   // a4k23: only the selected FA ordinal
    if (fsel == 0x46440000u) { const uint32_t o = md_fa_chk_ord++; if (o < (octx->ctx->md_ebv[1] & 0xffu) || o > ((octx->ctx->md_ebv[1] >> 8) & 0xffu)) return; }   // a4k26: ordinals lo..hi
    const uint32_t DK = q->ne[0], DV = v->ne[0], nkv = k->ne[1], nh = q->ne[2], nkh = k->ne[2], G = nh / nkh;
    if (DV > 1024 || nkv > 4096 || nh % nkh) return;
    // the whole K / V views (the earlier size, nb[2] x heads, covered one row: rows read through the cache in an earlier step stayed stale after this step's SET_ROWS DMA)
    qurt_mem_cache_clean((qurt_addr_t) (uintptr_t) k->data, (size_t) (nkv - 1) * k->nb[1] + (size_t) k->nb[2] * nkh, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    qurt_mem_cache_clean((qurt_addr_t) (uintptr_t) v->data, (size_t) (nkv - 1) * v->nb[1] + (size_t) v->nb[2] * nkh, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    // on an arena plan q / dst are arena rows and the mask of an armed step is in the private slots (VTCM): read in place, no cache action on a VTCM address
    if (mask && !md_in_vtcm(mask->data)) qurt_mem_cache_clean((qurt_addr_t) (uintptr_t) mask->data, (size_t) nkv * 2, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    // current position cp = the last unmasked position: a second reference with row cp replaced by zeros (K = V = 0, a never-written cache cell)
    // tells whether the op saw this step's row (err_zero >> err) or not (err_zero << err: the current-row fix-up did not reach the K / V the op read)
    int32_t cp = -1;
    if (mask) for (uint32_t p = 0; p < nkv; p++) { const __fp16 mv = ((const __fp16 *) (uintptr_t) mask->data)[p]; if ((float) mv > -1.0e30f) cp = (int32_t) p; }   // DMACOH[diag]: FA diagnostic (compare / fp64 reference MDFACHK / MDFAREC records), not in production plans
    { const uint32_t pw = octx->ctx->md_ebv[0];   // a4k26 (GGML_HEXAGON_MDFACHKPOS=lo:hi): only steps whose current position cp lies in [lo, hi]
      if (pw && (cp < (int32_t) (pw & 0xffffu) || cp > (int32_t) (pw >> 16))) return; }
    if (!md_in_vtcm(dst->data)) qurt_mem_cache_clean((qurt_addr_t) (uintptr_t) dst->data, (size_t) dst->nb[2], QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    static double sc[4096], acc[1024], acc0[1024];
    double maxerr = 0, maxref = 0, maxerr0 = 0;
    for (uint32_t h = 0; h < nh; h++) {
        // DMACOH[diag]: FA diagnostic (compare / fp64 reference MDFACHK / MDFAREC records), not in production plans
        const float * qh = (const float *) ((const uint8_t *) (uintptr_t) q->data + (size_t) h * q->nb[2]);
        const uint32_t kh = h / G;
        double mx = -1e300;
        for (uint32_t p = 0; p < nkv; p++) {
            // DMACOH[diag]: FA diagnostic (compare / fp64 reference MDFACHK / MDFAREC records), not in production plans
            const __fp16 * kr = (const __fp16 *) ((const uint8_t *) (uintptr_t) k->data + (size_t) p * k->nb[1] + (size_t) kh * k->nb[2]);
            double s = 0; for (uint32_t d = 0; d < DK; d++) s += (double) qh[d] * (double) kr[d];
            s *= (double) kp->scale;
            if (mask) s += (double) ((const __fp16 *) (uintptr_t) mask->data)[p];
            sc[p] = s; if (s > mx) mx = s;
        }
        double sum = 0, sum0 = 0; for (uint32_t d = 0; d < DV; d++) acc[d] = acc0[d] = 0;
        const double s0cp = cp >= 0 ? (double) ((const __fp16 *) (uintptr_t) mask->data)[cp] : 0.0;   // row cp with K = 0: score = 0 * scale + mask   // DMACOH[diag]: FA diagnostic (compare / fp64 reference MDFACHK / MDFAREC records), not in production plans
        const double mx0 = (cp >= 0 && s0cp > mx) ? s0cp : mx;
        for (uint32_t p = 0; p < nkv; p++) {
            if (cp >= 0) {   // the zero-row reference: row cp contributes exp(s0cp - mx0) to the sum and nothing to the accumulator
                const double s_ = (int32_t) p == cp ? s0cp : sc[p];
                const double w0 = s_ == -1.0/0.0 || s_ < mx0 - 700 ? 0.0 : __builtin_exp(s_ - mx0);
                sum0 += w0;
                if ((int32_t) p != cp && w0 != 0.0) {
                    // DMACOH[diag]: FA diagnostic (compare / fp64 reference MDFACHK / MDFAREC records), not in production plans
                    const __fp16 * vr0 = (const __fp16 *) ((const uint8_t *) (uintptr_t) v->data + (size_t) p * v->nb[1] + (size_t) kh * v->nb[2]);
                    for (uint32_t d = 0; d < DV; d++) acc0[d] += w0 * (double) vr0[d];
                }
            }
            const double w = sc[p] == -1.0/0.0 || sc[p] < mx - 700 ? 0.0 : __builtin_exp(sc[p] - mx);
            if (w == 0.0) continue;
            sum += w;
            // DMACOH[diag]: FA diagnostic (compare / fp64 reference MDFACHK / MDFAREC records), not in production plans
            const __fp16 * vr = (const __fp16 *) ((const uint8_t *) (uintptr_t) v->data + (size_t) p * v->nb[1] + (size_t) kh * v->nb[2]);
            for (uint32_t d = 0; d < DV; d++) acc[d] += w * (double) vr[d];
        }
        // DMACOH[diag]: FA diagnostic (compare / fp64 reference MDFACHK / MDFAREC records), not in production plans
        const float * o = (const float *) ((const uint8_t *) (uintptr_t) dst->data + (size_t) h * dst->nb[1]);
        for (uint32_t d = 0; d < DV; d++) {
            const double r = acc[d] / sum, e = (double) o[d] - r;
            if (__builtin_fabs(e) > maxerr) maxerr = __builtin_fabs(e);
            if (__builtin_fabs(r) > maxref) maxref = __builtin_fabs(r);
            if (cp >= 0 && sum0 > 0) { const double e0 = (double) o[d] - acc0[d] / sum0; if (__builtin_fabs(e0) > maxerr0) maxerr0 = __builtin_fabs(e0); }
        }
    }
    uint32_t * r = md_fa_rec[md_fa_rec_n++];
    float fe = (float) maxerr, fr = (float) maxref, fe0 = (float) maxerr0;
    r[0] = octx->op_idx; r[1] = DK | ((uint32_t) (cp + 1) << 12); r[2] = nkv | (nh << 16); memcpy(&r[3], &fe, 4); memcpy(&r[4], &fr, 4); r[5] = kp->kernel_type | (octx->n_threads << 8) | ((octx->ctx->md_tail2 & HTP_T2_FABLK) ? 0x10000u : 0u); memcpy(&r[6], &fe0, 4);
}


// MDFAREC (vbcfg 0x00040000): quiet per-FA record of every single-token FA: [0] counter, [1] op index, [2] n_kv | n_head << 16, [3] hash of the output (all words, as the next op sees it through the cache),
// [4..19] hash of the first 128 bytes of every K row in 16 row blocks, [20..35] same for V. Returned through the response words, kept silently by the host and written at process exit.
#define MD_FAR_W 36
#define MD_FAR_MAX 20
uint32_t md_far_rec[MD_FAR_MAX][MD_FAR_W];
uint32_t md_far_n, md_far_cnt, md_far_ord;   // md_far_ord: decode FA ordinal inside the batch (light mode records one of them)
static inline uint32_t md_far_h(uint32_t h, const volatile uint32_t * p, uint32_t n) { for (uint32_t i = 0; i < n; i++) h = (h ^ p[i]) * 16777619u; return h; }
static void md_far_record(struct htp_ops_context * octx) {
    const struct htp_tensor * q = octx->src[0], * k = octx->src[1], * v = octx->src[2], * dst = octx->dst;
    if (md_far_n >= MD_FAR_MAX || q->ne[1] != 1 || k->type != HTP_TYPE_F16 || v->type != HTP_TYPE_F16 || dst->type != HTP_TYPE_F32) return;
    const bool light = (octx->ctx->md_ebv[1] & 0xffff0000u) == 0x46410000u;   // MDFARECL=<nth>: only the nth decode FA of the batch, output hash only
    if (light && md_far_ord++ != (octx->ctx->md_ebv[1] & 0xffffu)) return;
    uint32_t * r = md_far_rec[md_far_n++];
    const uint32_t nkv = k->ne[1];
    r[0] = md_far_cnt++; r[1] = octx->op_idx; r[2] = nkv | (q->ne[2] << 16);
    uint32_t h = 2166136261u;
    // DMACOH[diag]: FA diagnostic (compare / fp64 reference MDFACHK / MDFAREC records), not in production plans
    for (uint32_t hh = 0; hh < q->ne[2]; hh++) h = md_far_h(h, (const volatile uint32_t *) (uintptr_t) ((const uint8_t *) (uintptr_t) dst->data + (size_t) hh * dst->nb[1]), v->ne[0]);
    r[3] = h;
    if (light) { for (uint32_t j = 4; j < MD_FAR_W; j++) r[j] = 0; return; }
    const uint32_t blk = (nkv + 15) / 16;
    for (uint32_t b = 0; b < 16; b++) {
        uint32_t hk = 2166136261u, hv = 2166136261u;
        for (uint32_t i = b * blk; i < (b + 1) * blk && i < nkv; i++) {
            // DMACOH[diag]: FA diagnostic (compare / fp64 reference MDFACHK / MDFAREC records), not in production plans
            hk = md_far_h(hk, (const volatile uint32_t *) (uintptr_t) ((const uint8_t *) (uintptr_t) k->data + (size_t) i * k->nb[1]), 32);
            // DMACOH[diag]: FA diagnostic (compare / fp64 reference MDFACHK / MDFAREC records), not in production plans
            hv = md_far_h(hv, (const volatile uint32_t *) (uintptr_t) ((const uint8_t *) (uintptr_t) v->data + (size_t) i * v->nb[1]), 32);
        }
        r[4 + b] = hk; r[20 + b] = hv;
    }
}
MD_HOTZ
int op_flash_attn_ext(struct htp_ops_context * octx) {
    md_fph_op = octx->op_idx;
    MD_TE(TE_FAPH, octx->op_idx, 0x70);
    const bool dq = (octx->ctx->md_flags2 & HTP_MD2_DECT) != 0;   // MDDECT stamps: the unit's extra work_queue_run (step path) and the whole op (both paths)
    const uint64_t tf0 = dq ? HAP_perf_get_qtimer_count() : 0;
    if (md_ss.run && md_ss.q && !md_q_fa_records(octx->op_idx)) md_q_fa_unit(octx->ctx);   // runtime-loaded step table, FA without K / V records: the counters / signals of this planned op (the kernel below is the existing FA; its mask and K/V DMAs are the IR's DMAs of the unit)
    const uint64_t tf1 = dq ? HAP_perf_get_qtimer_count() : 0;
    md_fa_dq = (dq && md_ss.run && md_ss.q) ? 1u : 0u;   // time the decode HMX FA's DMA pops (record 168)
    const uint32_t np0 = md_q.fa_t[4];
    md_fa_t_entry = tf1; md_fa_t_loopend = 0;
    md_dml_on = md_fa_dq ? (uint32_t) qurt_thread_get_id() : 0u;   // (record 202): only this thread's descriptor links (the agent thread pushes concurrently)
    const int rc = op_flash_attn_ext_impl(octx);
    if (md_ss.run && md_ss.q && !md_q_fa_records(octx->op_idx) && md_cur.n) { md_cur.n = 0; md_cur.used = 0; }   // KVOP1: a kernel that reads the current row from the cache (base) leaves the SET_ROWS slots unused: the next layer fills them again
    md_dml_on = 0;
    if (md_fa_dq && md_fa_t_loopend) md_q.fa_t[19] += (uint32_t) (HAP_perf_get_qtimer_count() - md_fa_t_loopend);   // (record 201): after the main loop to the op return
    if (md_fa_dq && md_q.fa_t[4] != np0) md_q.fa_t[5]++;
    md_fa_dq = 0;
    MD_TE(TE_FAPH, octx->op_idx, 0x73);
    if (dq) { md_q.fa_t[0] += (md_ss.run && md_ss.q) ? (uint32_t) (tf1 - tf0) : 0; md_q.fa_t[1] += (uint32_t) (HAP_perf_get_qtimer_count() - tf0); md_q.fa_t[2]++; }
    if (rc == HTP_STATUS_OK && (octx->ctx->md_vbcfg & 0x00400000u)) md_fa_fp64chk(octx);
    if (rc == HTP_STATUS_OK && (octx->ctx->md_vbcfg & 0x00040000u)) md_far_record(octx);
    return rc;
}
