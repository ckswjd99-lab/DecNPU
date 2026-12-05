#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include "md-hot.h"   // MD_HOTZ
#include <HAP_farf.h>
#include <HAP_perf.h>

#include <math.h>
#include <string.h>

#include "dma-queue.h"
#include "work-queue.h"
#include "md-step.h"   // SD item 4 (md_ss_fail)
#include "hvx-utils.h"
#include "hex-utils.h"
#include "hvx-copy.h"
#include "hvx-quant.h"
#include "md-step.h"
#include "memdec.h"
#include "md-arena.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"

#include "hex-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "htp/set-rows-ops.h"

#define set_rows_preamble                      \
    const uint32_t ne00 = octx->src[0]->ne[0]; \
    const uint32_t ne01 = octx->src[0]->ne[1]; \
    const uint32_t ne02 = octx->src[0]->ne[2]; \
    const uint32_t ne03 = octx->src[0]->ne[3]; \
                                               \
    const uint32_t ne10 = octx->src[1]->ne[0]; \
    const uint32_t ne11 = octx->src[1]->ne[1]; \
    const uint32_t ne12 = octx->src[1]->ne[2]; \
    const uint32_t ne13 = octx->src[1]->ne[3]; \
                                               \
    const uint32_t nb01 = octx->src[0]->nb[1]; \
    const uint32_t nb02 = octx->src[0]->nb[2]; \
    const uint32_t nb03 = octx->src[0]->nb[3]; \
                                               \
    const uint32_t nb10 = octx->src[1]->nb[0]; \
    const uint32_t nb11 = octx->src[1]->nb[1]; \
    const uint32_t nb12 = octx->src[1]->nb[2]; \
                                               \
    const uint32_t nb1 = octx->dst->nb[1];     \
    const uint32_t nb2 = octx->dst->nb[2];     \
    const uint32_t nb3 = octx->dst->nb[3];     \
                                               \
    const uint32_t ne0 = octx->dst->ne[0];     \
    const uint32_t ne1 = octx->dst->ne[1];     \
    const uint32_t ne2 = octx->dst->ne[2];     \
    const uint32_t ne3 = octx->dst->ne[3];     \
                                               \
    const uint32_t nr  = ne01;

// the SD item 4 current-row copy (VTCM row -> VTCM md_cur slot, one K or V row, 1 KiB on Qwen3.5 0.8B) as HVX vector
// copies when both ends and the length are 128-byte multiples; the libc memcpy of these VTCM operands cost ~3.2 us per op (record 226
// workers 2 / 3 = the K / V workers). Same bytes either way.
static inline void md_cur_copy(uint8_t * dst, const uint8_t * src, uint32_t n) {
    if ((((uintptr_t) dst | (uintptr_t) src | n) & 127u) == 0) hvx_copy_aa(dst, src, n, 1);
    else memcpy(dst, src, n);
}

struct set_rows_context {
    struct htp_ops_context * octx;
    const struct htp_set_rows_kernel_params * kparams;
    struct htp_set_rows_vtcm_layout vtcm_layout;
    uint8_t * vtcm_base;
    uint32_t task_start;
    uint32_t tasks;
    uint32_t tasks_per_thread;
    uint32_t ith_off;   // memdec (MD_PRESR): first worker of this op in a shared dispatch (VTCM slot = ith)
};

// (diag.dect): the slowest worker's time in the final flush (write completion) [0] and in the 1.1 read-back detector [1], summed per step (record 193)
uint32_t md_sr_ft[2];
static volatile uint32_t md_sr_fm[2];
static inline void md_sr_note(int k, uint32_t d) { uint32_t m = md_sr_fm[k]; while (d > m && !__sync_bool_compare_and_swap(&md_sr_fm[k], m, d)) m = md_sr_fm[k]; }
// the FACUR current row without a DMA on the FA path. One f32 row in VTCM (the arena source) -> f16 into the slot
// (HVX), syncht, publish (release: the FA acquires the key); the DDR cache-row write then goes out from the slot on this worker's current-row ring, linked
// into its HW chain, and is not awaited here: the slot's previous write is completed before the slot is rewritten, all of them at batch end (md_sr_cur_end),
// where every row written in the step is read back and compared (reason 35). Returns false when the batch does not have this shape (the DMA path runs).
static uint32_t md_sr_hash(const uint8_t * p, uint32_t n) { uint32_t h = 0x811c9dc5u; for (uint32_t i = 0; i < n; i += 4) h = (h ^ *(const uint32_t *) (p + i)) * 0x01000193u; return h; }
MD_HOTZ
static bool md_sr_cur_fast(struct htp_ops_context * octx, uint32_t ith, uint32_t i, dma_queue * dma_q) {
    struct md_pf_state * pf = octx->ctx->pf;
    const struct htp_tensor * s0 = octx->src[0], * s1 = octx->src[1], * d = octx->dst;
    const uint32_t ne00 = s0->ne[0];
    const uint32_t rb = htp_tensor_get_row_size(d->type, ne00);
    if (!pf || !pf->cur_buf || rb > MD_CUR_ROW || (rb & 127u) || d->type != HTP_TYPE_F16 || s0->type != HTP_TYPE_F32 || ith >= HTP_MAX_NTHREADS || !pf->cq[ith]) return false;
    const uint64_t sa = s0->data + (uint64_t) i * s0->nb[1];
    if (!md_in_arena(sa) || !md_in_arena(sa + ne00 * 4 - 1)) return false;   // the source row is in the VTCM arena: HVX reads it in place (else the DMA path)
    const uint8_t * src = (const uint8_t *) (uintptr_t) (s0->data + (uint64_t) i * s0->nb[1]);   // DMACOH[arena]: md_in_arena checked on the line above
    const uintptr_t ia = (uintptr_t) (s1->data + (uint64_t) i * s1->nb[0]);
    const int64_t i1 = s1->type == HTP_TYPE_I64 ? *(const int64_t *) ia : (int64_t) *(const int32_t *) ia;
    if ((uint64_t) i1 >= (uint64_t) d->ne[1]) return true;   // invalid index: nothing is written (as the DMA path)
    const uint64_t dst_data = d->data + (uint64_t) i1 * d->nb[1];
    const uint32_t cs = __atomic_fetch_add(&pf->cur_ctr, 1u, __ATOMIC_RELAXED) & 1u;
    dma_ring * pr = pf->cur_pend[cs];
    if (pr) { (void) dma_ring_pop(pr); pf->cur_pend[cs] = NULL; }   // the slot's previous DDR write is complete before the slot is rewritten (one layer ago: long done)
    uint8_t * slot = pf->cur_buf + (size_t) cs * MD_CUR_ROW;
    hvx_copy_f16_f32_uu(slot, src, ne00);
    md_hvx_drain(slot + rb - 4);   // the slot stores are complete (data dependence on the last word + syncht): the FA's loads and the DMA's read see them
    __atomic_store_n(&pf->cur_len[cs], rb, __ATOMIC_RELAXED);
    __atomic_store_n(&pf->cur_key[cs], (uint64_t) d->data, __ATOMIC_RELEASE);
    if (!(octx->ctx->md_tail2 & HTP_T2_SRNOVER)) {   // plan step.sr_verify false skips the record and its hash; the row write itself is unchanged
        const uint32_t k = __atomic_fetch_add(&pf->cur_chk_n, 1u, __ATOMIC_RELAXED);
        if (k >= 128) { md_ss_fail(octx->ctx, 98, k, ith); return true; }
        pf->cur_chk_dst[k] = dst_data; pf->cur_chk_len[k] = rb; pf->cur_chk_h[k] = md_sr_hash(slot, rb);
    }
    dma_ring * own = dma_q->ring0, * cr = pf->cq[ith]->ring0;
    cr->tail = own->tail;
    if (!dma_ring_push_single_1d(cr, dma_make_data((uint8_t *) (uintptr_t) dst_data, slot), rb)) { md_ss_fail(octx->ctx, 98, 0x100 | ith, cs); return true; }
    own->tail = cr->tail;
    pf->cur_pend[cs] = cr;
    return true;
}
// batch end (main thread, after the op loop): complete the outstanding current-row writes, then read every row written in the step back and compare
MD_HOTZ
void md_sr_cur_end(struct htp_context * ctx) {
    struct md_pf_state * pf = ctx->pf;
    if (!pf || !pf->cur_buf) return;
    for (uint32_t cs = 0; cs < 2; cs++) if (pf->cur_pend[cs]) { (void) dma_ring_pop(pf->cur_pend[cs]); pf->cur_pend[cs] = NULL; }
    if (ctx->md_tail2 & HTP_T2_SRNOVER) { pf->cur_chk_n = 0; pf->cur_key[0] = pf->cur_key[1] = 0; return; }   // plan step.sr_verify false: the writes are complete (popped above), the read-back check is not run
    const uint32_t n = pf->cur_chk_n < 128 ? pf->cur_chk_n : 128;
    // the read-backs go out together and are awaited once per chunk. The landing area is the step's arena (VTCM, dead after the op loop
    // the next batch, or the armed step, imports its inputs afresh), else slot 0 one row at a time
    uint8_t * area = pf->cur_buf; uint32_t cap = MD_CUR_ROW;
    if (pf->arena && pf->arena_bytes >= 2 * MD_CUR_ROW) { area = pf->arena; cap = pf->arena_bytes; }
    dma_queue * q = ctx->dma[0];
    const uint32_t qcap = dma_queue_capacity(q) > 1 ? dma_queue_capacity(q) - 1 : 1;
    for (uint32_t k0 = 0; k0 < n; ) {
        uint32_t k1 = k0, off = 0;
        while (k1 < n && k1 - k0 < qcap && off + MD_CUR_ROW <= cap) {
            dma_queue_push(q, dma_make_data(area + off, (uint8_t *) (uintptr_t) pf->cur_chk_dst[k1]), pf->cur_chk_len[k1], pf->cur_chk_len[k1], pf->cur_chk_len[k1], 1);
            off += MD_CUR_ROW; k1++;
        }
        for (uint32_t k = k0; k < k1; k++) (void) dma_queue_pop(q);
        for (uint32_t k = k0, o = 0; k < k1; k++, o += MD_CUR_ROW)
            if (md_sr_hash(area + o, pf->cur_chk_len[k]) != pf->cur_chk_h[k]) { md_ss_fail(ctx, 35, k, (uint32_t) pf->cur_chk_dst[k]); k0 = n; break; }
        if (k0 != n) k0 = k1;
    }
    pf->cur_chk_n = 0;
    pf->cur_key[0] = pf->cur_key[1] = 0;   // the slots no longer hold a published row
}

#define SET_ROWS_THREAD_DMA_FN(TYPE_NAME, IDX_TYPE, COMPUTE_EXPR)                                                \
static void set_rows_thread_dma_##TYPE_NAME##_##IDX_TYPE(unsigned int nth, unsigned int ith, void *data) {       \
    struct set_rows_context * srctx = (struct set_rows_context *)data;                                           \
    struct htp_ops_context * octx = srctx->octx;                                                                 \
    const struct htp_set_rows_kernel_params * kparams = srctx->kparams;                                          \
    set_rows_preamble;                                                                                           \
    struct htp_thread_trace * tr = &octx->ctx->trace[ith];                                                       \
    const uint32_t dr  = srctx->tasks_per_thread;                                                                \
    if (ith < srctx->ith_off) {                                                                                  \
        return;                                                                                                  \
    }                                                                                                            \
    const uint32_t ir0 = srctx->task_start + dr * (ith - srctx->ith_off);                                        \
    if (ir0 >= srctx->task_start + srctx->tasks) {                                                               \
        return;                                                                                                  \
    }                                                                                                            \
    const uint32_t ir1 = MIN(ir0 + dr, srctx->task_start + srctx->tasks);                                        \
    dma_queue * dma_q = octx->ctx->dma[ith];                                                                     \
    const struct htp_set_rows_vtcm_layout * vtcm_layout = &srctx->vtcm_layout;                                   \
    uint8_t * vtcm_src0 = srctx->vtcm_base + vtcm_layout->off_src0 + ith * vtcm_layout->src0_bytes_per_thread;   \
    uint8_t * vtcm_dst  = srctx->vtcm_base + vtcm_layout->off_dst  + ith * vtcm_layout->dst_bytes_per_thread;    \
    const uint32_t src0_row_size = ne00 * sizeof(float);                                                         \
    const uint32_t dst_row_size  = htp_tensor_get_row_size(octx->dst->type, ne00);                               \
    const uint32_t nrows_per_thread = ir1 - ir0;                                                                 \
    const uint32_t total_steps = ne03 * ne02 * nrows_per_thread;                                                 \
    if (total_steps == 1 && md_sr_cur_fast(octx, ith, ir0, dma_q)) return;   /* FACUR row without DMA on the FA path */ \
    uint32_t pi_step = 0;                                                                                        \
    uint32_t pi02 = 0;                                                                                           \
    uint32_t pi03 = 0;                                                                                           \
    for (uint32_t step = 0, spad_idx = 0; step < total_steps && spad_idx < 2; ++step, spad_idx++) {              \
        uint32_t i = ir0 + pi_step;                                                                              \
        const dma_addr_t src0_data = octx->src[0]->data + i*nb01 + pi02*nb02 + pi03*nb03;                        \
        dma_queue_push(dma_q,                                                                                    \
                       dma_make_data(octx->dst->data,                                                            \
                                     vtcm_dst + spad_idx * vtcm_layout->dst_spad_half_size),                     \
                       dst_row_size, vtcm_layout->dst_spad_half_size, dst_row_size, 0);                          \
        dma_queue_push_fresh(dma_q,                                                                                    \
                       dma_make_data(vtcm_src0 + spad_idx * vtcm_layout->src0_spad_half_size,                    \
                                     src0_data),                                                                 \
                       vtcm_layout->src0_spad_half_size, src0_row_size, src0_row_size, 1);                       \
        pi_step++;                                                                                               \
        if (pi_step == nrows_per_thread) {                                                                       \
            pi_step = 0;                                                                                         \
            pi02++;                                                                                              \
            if (pi02 == ne02) {                                                                                  \
                pi02 = 0;                                                                                        \
                pi03++;                                                                                          \
            }                                                                                                    \
        }                                                                                                        \
    }                                                                                                            \
    uint32_t ci_step = 0;                                                                                        \
    dma_addr_t cur_chk = 0; int cur_cs = -1;   /* 1.1 */                                                     \
    uint32_t ci02 = 0;                                                                                           \
    uint32_t ci03 = 0;                                                                                           \
    uint32_t ci11_base = 0;                                                                                      \
    uint32_t ci12_base = 0;                                                                                      \
    for (uint32_t step = 0; step < total_steps; ++step) {                                                        \
        void * dst_spad = (void *) dma_queue_pop(dma_q).src;                                                     \
        void * src_spad = (void *) dma_queue_pop(dma_q).dst;                                                     \
        uint32_t i = ir0 + ci_step;                                                                              \
        const uintptr_t src1_addr = octx->src[1]->data + i*nb10 + ci11_base*nb11 + ci12_base*nb12;               \
        const IDX_TYPE i1 = *(const IDX_TYPE *)src1_addr;                                                        \
        const bool valid_i1 = ((uint64_t)i1 < (uint64_t)ne1);                                                    \
        const uint32_t target_i1 = (uint32_t)i1;                                                                 \
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, step);                                                 \
        if (valid_i1) {                                                                                          \
            COMPUTE_EXPR;                                                                                        \
        }                                                                                                        \
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, step);                                                  \
        if (valid_i1) {                                                                                          \
            const dma_addr_t dst_data = octx->dst->data + target_i1*nb1 + ci02*nb2 + ci03*nb3;                   \
            if (md_cur_on() && total_steps <= MD_CUR_N) {   /* SD item 4: keep the f16 row for the FA's current-row construction (same bytes as the DDR row) */ \
                const uint32_t e_ = __atomic_fetch_add(&md_cur.n, 1u, __ATOMIC_RELAXED);                          \
                uint8_t * s_ = md_cur_slot(e_);                                                                   \
                if (!s_ || dst_row_size > MD_CUR_ROW) { md_ss_fail(octx->ctx, 78, e_, (uint32_t) dst_row_size); }  \
                else { md_cur_copy(s_, (const uint8_t *) dst_spad, dst_row_size); md_cur.addr[e_] = dst_data; md_cur.bytes[e_] = (uint32_t) dst_row_size; } \
            }                                                                                                    \
            else if (octx->ctx->pf && octx->ctx->pf->cur_buf && dst_row_size <= MD_CUR_ROW && total_steps == 1) {                \
                /* 1.1: keep the row for the FACUR merge in VTCM (the same bytes as the DDR row); read back and compared after the write completed */  \
                struct md_pf_state * pf_ = octx->ctx->pf;                                                         \
                const uint32_t cs_ = __atomic_fetch_add(&pf_->cur_ctr, 1u, __ATOMIC_RELAXED) & 1u;               \
                memcpy(pf_->cur_buf + (size_t) cs_ * MD_CUR_ROW, dst_spad, dst_row_size);                         \
                cur_chk = dst_data; cur_cs = (int) cs_;   /* the slot is published (key, len) only after the fence and the write's completion, below */ \
            }                                                                                                    \
            dma_queue_push_out(dma_q,                                                                            \
                           dma_make_data(dst_data, dst_spad),                                                    \
                           dst_row_size, vtcm_layout->dst_spad_half_size, dst_row_size, 1,                       \
                           (const uint8_t *) dst_spad + dst_row_size - 4);                                       \
        } else {                                                                                                 \
            dma_queue_push(dma_q,                                                                                \
                           dma_make_data(octx->dst->data, dst_spad),                                             \
                           dst_row_size, vtcm_layout->dst_spad_half_size, dst_row_size, 0);                      \
        }                                                                                                        \
        const uint32_t next_step = step + 2;                                                                     \
        if (next_step < total_steps) {                                                                           \
            uint32_t ni = ir0 + pi_step;                                                                         \
            const dma_addr_t psrc0_data = octx->src[0]->data + ni*nb01 + pi02*nb02 + pi03*nb03;                  \
            dma_queue_push_fresh(dma_q,                                                                                \
                           dma_make_data(src_spad, psrc0_data),                                                  \
                           vtcm_layout->src0_spad_half_size, src0_row_size, src0_row_size, 1);                   \
            pi_step++;                                                                                           \
            if (pi_step == nrows_per_thread) {                                                                   \
                pi_step = 0;                                                                                     \
                pi02++;                                                                                          \
                if (pi02 == ne02) {                                                                              \
                    pi02 = 0;                                                                                    \
                    pi03++;                                                                                      \
                }                                                                                                \
            }                                                                                                    \
        }                                                                                                        \
        ci_step++;                                                                                               \
        if (ci_step == nrows_per_thread) {                                                                       \
            ci_step = 0;                                                                                         \
            ci02++;                                                                                              \
            ci11_base++;                                                                                         \
            if (ci11_base == ne11) {                                                                             \
                ci11_base = 0;                                                                                   \
            }                                                                                                    \
            if (ci02 == ne02) {                                                                                  \
                ci02 = 0;                                                                                        \
                ci03++;                                                                                          \
                ci12_base++;                                                                                     \
                if (ci12_base == ne12) {                                                                         \
                    ci12_base = 0;                                                                               \
                }                                                                                                \
            }                                                                                                    \
        }                                                                                                        \
    }                                                                                                            \
    const uint32_t md_tf0 = (octx->ctx->md_flags2 & HTP_MD2_DECT) ? (uint32_t) HAP_perf_get_qtimer_count() : 0; /* OB */ \
    dma_queue_flush(dma_q);                                                                                      \
    if (md_tf0) md_sr_note(0, (uint32_t) HAP_perf_get_qtimer_count() - md_tf0);                                    \
    const uint32_t md_tf1 = md_tf0 ? (uint32_t) HAP_perf_get_qtimer_count() : 0;                                    \
    if (cur_cs >= 0) {   /* 1.1 detector: UDMA read-back of the DDR row (after the write completed) equals the VTCM copy, else the step dies with a reason */ \
        struct md_pf_state * pf_ = octx->ctx->pf; const uint32_t n_ = dst_row_size;                              \
        dma_queue_push(dma_q, dma_make_data(vtcm_dst, cur_chk), n_, n_, n_, 1);                                  \
        dma_queue_pop(dma_q);                                                                                    \
        if (memcmp(vtcm_dst, pf_->cur_buf + (size_t) cur_cs * MD_CUR_ROW, n_) != 0) md_ss_fail(octx->ctx, 35, (uint32_t) cur_cs, n_); \
        /* publish after the slot stores are complete (fence) and the DDR row is written and read back: release; the FA acquires the key */ \
        asm volatile("syncht" ::: "memory");                                                                     \
        __atomic_store_n(&pf_->cur_len[cur_cs], n_, __ATOMIC_RELAXED);                                           \
        __atomic_store_n(&pf_->cur_key[cur_cs], (uint64_t) octx->dst->data, __ATOMIC_RELEASE);                   \
    }                                                                                                            \
    if (md_tf1) md_sr_note(1, (uint32_t) HAP_perf_get_qtimer_count() - md_tf1);                                    \
}

SET_ROWS_THREAD_DMA_FN(f32,  int32_t, { hvx_copy_f32_uu((uint8_t *)dst_spad, (const uint8_t *)src_spad, ne00); })
SET_ROWS_THREAD_DMA_FN(f32,  int64_t, { hvx_copy_f32_uu((uint8_t *)dst_spad, (const uint8_t *)src_spad, ne00); })

SET_ROWS_THREAD_DMA_FN(f16,  int32_t, { hvx_copy_f16_f32_uu((uint8_t *)dst_spad, (const uint8_t *)src_spad, ne00); })
SET_ROWS_THREAD_DMA_FN(f16,  int64_t, { hvx_copy_f16_f32_uu((uint8_t *)dst_spad, (const uint8_t *)src_spad, ne00); })

SET_ROWS_THREAD_DMA_FN(q8_0, int32_t, { hvx_quantize_row_q8_0_f32(dst_spad, (const float *)src_spad, ne00); })
SET_ROWS_THREAD_DMA_FN(q8_0, int64_t, { hvx_quantize_row_q8_0_f32(dst_spad, (const float *)src_spad, ne00); })

// set up one SET_ROWS (layout for n_layout_threads workers); returns HTP_STATUS_OK and the worker, or an error
MD_HOTZ
static int set_rows_prepare(struct htp_ops_context * octx, struct set_rows_context * srctx, work_queue_func_t * q_func,
                            uint32_t n_layout_threads, bool * empty) {
    const struct htp_set_rows_kernel_params * kparams = (const struct htp_set_rows_kernel_params *)octx->kernel_params;
    set_rows_preamble;
    *empty = false;

    if (octx->src[0]->type != HTP_TYPE_F32) {
        return HTP_STATUS_NO_SUPPORT;
    }

    if (octx->dst->type != HTP_TYPE_F32 && octx->dst->type != HTP_TYPE_F16 && octx->dst->type != HTP_TYPE_Q8_0) {
        return HTP_STATUS_NO_SUPPORT;
    }

    if (htp_tensor_is_extended(octx->src[1])) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const struct htp_tensor * dst = octx->dst;
    const uint32_t total_tasks    = kparams->total_tasks;

    uint32_t task_start = 0;
    uint32_t tasks      = total_tasks;

    if (octx->ctx->mdev.count > 1) {
        const bool can_split = htp_tensor_mdev_data_aligned(dst) && (dst->nb[1] & (HTP_TENSOR_MDEV_LINE_SIZE - 1)) == 0 && !htp_tensor_is_permuted(dst);
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(total_tasks, can_split ? 1 : 0, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        task_start = range.start;
        tasks      = range.count;
    }

    if (tasks == 0) {
        *empty = true;
        return HTP_STATUS_OK;
    }

    if (!htp_ops_context_set_n_threads(octx, (uint32_t) kparams->n_threads)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const uint32_t n_threads = octx->n_threads;

    // l2fetch the src1 (indices) tensor in the main thread
    hex_l2fetch_block((const void *)octx->src[1]->data, octx->src[1]->ne[3] * octx->src[1]->nb[3]);

    srctx->octx = octx;
    srctx->kparams = kparams;
    srctx->task_start = task_start;
    srctx->tasks = tasks;
    srctx->tasks_per_thread = fastdiv(tasks + n_threads - 1, &octx->n_threads_div);
    srctx->ith_off = 0;

    htp_set_rows_vtcm_layout_build(&srctx->vtcm_layout, octx->dst->type, ne00, n_layout_threads ? n_layout_threads : n_threads);
    srctx->vtcm_base = (uint8_t *)octx->ctx->vtcm_base;

    const bool is_i32 = (octx->src[1]->type == HTP_TYPE_I32);

    switch (octx->dst->type) {
        case HTP_TYPE_F32:  *q_func = is_i32 ? set_rows_thread_dma_f32_int32_t  : set_rows_thread_dma_f32_int64_t;  break;
        case HTP_TYPE_F16:  *q_func = is_i32 ? set_rows_thread_dma_f16_int32_t  : set_rows_thread_dma_f16_int64_t;  break;
        case HTP_TYPE_Q8_0: *q_func = is_i32 ? set_rows_thread_dma_q8_0_int32_t : set_rows_thread_dma_q8_0_int64_t; break;
        default:            return HTP_STATUS_NO_SUPPORT;
    }

    FARF(HIGH, "set-rows: (%ux%ux%ux%u) x (%ux%ux%ux%u) -> (%ux%ux%ux%u) : src0-vtcm-size %zu dst-vtcm-size %zu n-threads %d\n",
         octx->src[0]->ne[0], octx->src[0]->ne[1], octx->src[0]->ne[2], octx->src[0]->ne[3],
         octx->src[1]->ne[0], octx->src[1]->ne[1], octx->src[1]->ne[2], octx->src[1]->ne[3],
         octx->dst->ne[0], octx->dst->ne[1], octx->dst->ne[2], octx->dst->ne[3],
         srctx->vtcm_layout.src0_bytes_per_thread * n_threads,
         srctx->vtcm_layout.dst_bytes_per_thread  * n_threads,
         n_threads);
    return HTP_STATUS_OK;
}

// memdec (HTP_MD2_ATTF): one SET_ROWS run entirely by worker ith_off of a shared dispatch (VTCM slots at vtcm_base
// layout for n_layout workers). Returns HTP_STATUS_OK, or an error / -1 (empty) when it cannot run that way.
size_t md_set_rows_ctx_size(void) { return sizeof(struct set_rows_context); }
MD_HOTZ
int md_set_rows_prepare(struct htp_ops_context * octx, void * mem, work_queue_func_t * f, uint32_t n_layout,
                        uint8_t * vtcm_base, uint32_t ith_off) {
    struct set_rows_context * c = (struct set_rows_context *) mem;
    bool empty = false;
    const int st = set_rows_prepare(octx, c, f, n_layout, &empty);
    if (st != HTP_STATUS_OK) return st;
    if (empty || ith_off >= n_layout) return -1;
    c->vtcm_base        = vtcm_base;
    c->ith_off          = ith_off;
    c->tasks_per_thread = c->tasks;
    return HTP_STATUS_OK;
}

// memdec (MD_PRESR): two independent SET_ROWS (K and V cache rows) in one work-queue dispatch.
// Workers [0, nA) run op A, [nA, nA + nB) run op B; each worker uses its own VTCM slot of a layout for nA + nB.
struct md_set_rows_pair {
    struct set_rows_context * c[2];
    work_queue_func_t         f[2];
    uint32_t                  n0;
};

static void md_set_rows_pair_job(unsigned int nth, unsigned int ith, void * data) {
    struct md_set_rows_pair * p = (struct md_set_rows_pair *) data;
    if (ith < p->n0) {
        p->f[0](nth, ith, p->c[0]);
    } else {
        p->f[1](nth, ith, p->c[1]);
    }
}

MD_HOTZ
static int md_set_rows_pair_run(struct htp_ops_context * octx) {
    struct htp_ops_context oa = *octx;
    for (uint32_t i = 0; i < HTP_OP_MAX_INPUTS; i++) {
        oa.src[i] = htp_md_pre_src(octx, i);
    }
    for (uint32_t i = 0; i < HTP_OP_MAX_OUTPUTS; i++) {
        oa.dsts[i] = NULL;
    }
    oa.dsts[0] = htp_md_pre_dst(octx);
    memcpy(oa.op_params, octx->md_pre->params, sizeof(oa.op_params));
    memcpy(oa.kernel_params, octx->md_pre->kernel_params, sizeof(oa.kernel_params));
    oa.md_pre = NULL;

    const struct htp_set_rows_kernel_params * ka = (const struct htp_set_rows_kernel_params *) oa.kernel_params;
    const struct htp_set_rows_kernel_params * kb = (const struct htp_set_rows_kernel_params *) octx->kernel_params;
    const uint32_t n_all = (uint32_t) (ka->n_threads + kb->n_threads);

    struct set_rows_context ca, cb;
    work_queue_func_t fa = NULL, fb = NULL;
    bool ea = false, eb = false;
    int st = set_rows_prepare(&oa, &ca, &fa, n_all, &ea);
    if (st != HTP_STATUS_OK) return st;
    st = set_rows_prepare(octx, &cb, &fb, n_all, &eb);
    if (st != HTP_STATUS_OK) return st;
    if (ea || eb || oa.n_threads + octx->n_threads != n_all) {
        // the host fused this pair (HTP_OPFLAGS_MD_PRESR, plan fuse 'sr') for one K row + one V row on disjoint thread sets; any other shape is a
        // mismatch with the plan's intent: fatal with a reason (pf code 126, arg = ea | eb << 1 | threads a << 8 | threads b << 16 | n_all << 24), never a silent unfused run
        FARF(ERROR, "memdec: fused K+V SET_ROWS op %u not in the planned shape (empty %d/%d, threads %u + %u != %u)", octx->op_idx, ea, eb, oa.n_threads, octx->n_threads, n_all);
        if (octx->ctx->pf) md_pf_fail(octx->ctx->pf, 126, (uint32_t) ea | ((uint32_t) eb << 1) | ((oa.n_threads & 0xffu) << 8) | ((octx->n_threads & 0xffu) << 16) | ((n_all & 0xffu) << 24));
        return HTP_STATUS_INTERNAL_ERR;
    }
    cb.ith_off = oa.n_threads;
    struct md_set_rows_pair p = { { &ca, &cb }, { fa, fb }, oa.n_threads };
    work_queue_run(octx->ctx->work_queue, md_set_rows_pair_job, &p, n_all);
    return HTP_STATUS_OK;
}

// (diag.dect): SET_ROWS split per step: [0] ops, [1] prepare ticks, [2] work_queue_run ticks (fork + kernel + join), [3] the slowest worker's kernel ticks (summed over ops)
uint32_t md_sr_dt[4];
static volatile uint32_t md_sr_kmax;
struct md_sr_wrap { work_queue_func_t f; void * c; };
static void md_sr_wrap_job(unsigned int nth, unsigned int ith, void * data) {
    const struct md_sr_wrap * w = (const struct md_sr_wrap *) data;
    const uint32_t t0 = (uint32_t) HAP_perf_get_qtimer_count();
    w->f(nth, ith, w->c);
    const uint32_t d = (uint32_t) HAP_perf_get_qtimer_count() - t0;
    uint32_t m = md_sr_kmax; while (d > m && !__sync_bool_compare_and_swap(&md_sr_kmax, m, d)) m = md_sr_kmax;
}

MD_HOTZ
int op_set_rows(struct htp_ops_context * octx) {
    const bool dq = (octx->ctx->md_flags2 & HTP_MD2_DECT) != 0;
    const uint32_t t0 = dq ? (uint32_t) HAP_perf_get_qtimer_count() : 0;
    if (octx->md_pre && (octx->flags & HTP_OPFLAGS_MD_PRESR)) {
        const int r = md_set_rows_pair_run(octx);
        if (dq) { md_sr_dt[0]++; md_sr_dt[2] += (uint32_t) HAP_perf_get_qtimer_count() - t0; }   // the pair: prepare inside, no kernel split
        return r;
    }
    struct set_rows_context srctx;
    work_queue_func_t q_func = NULL;
    bool empty = false;
    const int st = set_rows_prepare(octx, &srctx, &q_func, 0, &empty);
    if (st != HTP_STATUS_OK || empty) {
        return st;
    }
    if (dq) {
        const uint32_t t1 = (uint32_t) HAP_perf_get_qtimer_count();
        struct md_sr_wrap w = { q_func, &srctx }; md_sr_kmax = 0;
        work_queue_run(octx->ctx->work_queue, md_sr_wrap_job, &w, octx->n_threads);
        const uint32_t t2 = (uint32_t) HAP_perf_get_qtimer_count();
        md_sr_dt[0]++; md_sr_dt[1] += t1 - t0; md_sr_dt[2] += t2 - t1; md_sr_dt[3] += md_sr_kmax;
        md_sr_ft[0] += md_sr_fm[0]; md_sr_ft[1] += md_sr_fm[1]; md_sr_fm[0] = md_sr_fm[1] = 0;
        return HTP_STATUS_OK;
    }
    work_queue_run(octx->ctx->work_queue, q_func, &srctx, octx->n_threads);
    return HTP_STATUS_OK;
}
