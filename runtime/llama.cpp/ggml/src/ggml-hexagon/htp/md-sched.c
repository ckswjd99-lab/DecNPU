// Schedule interpreter test: executes the per-thread programs generated
// sched/tools/schedir (export.py -> schedtest_table.h) with the md-sync primitives: counters (signal / wait_ge), the hardware completion of
// the agent's DMA chain (wait on the descriptor's done bit after the DMA was issued), DMA issue, and a consumer that checks the ring slot
// against the source slice. GGML_HEXAGON_SCHEDTEST=1 verifies content (mismatches must be 0), =2 skips the content check (flow only).
// Nothing here knows about records, publish flags or release flags: the order is the generated list.
#include "md-hot.h"   // MD_HOTZ
#include <HAP_farf.h>
#include <HAP_perf.h>
#include <qurt.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#include "dma-queue.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "work-queue.h"
#include "md-sync.h"
#include "md-diag.h"
#include "sched-core.h"
#include "hex-utils.h"
#include "schedtest_table.h"
#include "gemvtest_table.h"

// DSP adapter of the interpreter core: the agent chain is ctx->dma[agent]; hardware completion = the done bit of the ordinal-th descriptor.
struct sched_dsp { struct htp_context * ctx; uint32_t base_idx; uint32_t agent; uint32_t popped; };

static bool dsp_push(void * u, uint32_t th, uint8_t * dst, const uint8_t * src, uint32_t bytes, uint32_t row) {
    struct sched_dsp * d = (struct sched_dsp *) u;
    dma_ring * r = d->ctx->dma[th]->ring0;   // the same ring push functions the production agent calls (memdec.c issue loop)
    return row ? dma_ring_push_single_2d(r, dma_make_data(dst, src), row, row, row, bytes / row) : dma_ring_push_single_1d(r, dma_make_data(dst, src), bytes);
}
static uint32_t dsp_retire(void * u, uint32_t th) {
    struct sched_dsp * d = (struct sched_dsp *) u;
    dma_queue * q = d->ctx->dma[th];
    dma_ring * r = q->ring0;
    while (!dma_queue_empty(q) && r->desc[r->pop_idx].done) { dma_queue_pop(q); d->popped++; }
    return d->popped;
}
static void dsp_pause(void * u) { (void) u; hex_pause(); }
static void dsp_poll(void * u, uint32_t th) { (void) u; (void) th; (void) dmpoll(); }
static uint64_t dsp_now(void * u) { (void) u; return HAP_perf_get_qtimer_count(); }

static struct sc_env sc_e;
static struct sched_dsp sc_d;

static void sched_job(unsigned int n, unsigned int ti, void * data) {
    if (ti >= SCHED_NTHREADS) return;
    sc_run_thread(&sc_e, ti, sched_progs[ti], sched_prog_len[ti]);
}

MD_HOTZ
uint32_t * md_schedtest_run(struct htp_context * ctx, const struct htp_buf_desc * bufs, uint32_t n_bufs, uint32_t * w, uint32_t * end, uint32_t mode) {
    memset(&sc_e, 0, sizeof(sc_e));
    memset(&sc_d, 0, sizeof(sc_d));
    // the source is the largest mapped model buffer (the memory kind the weights stream from in production), not DSP heap memory
    uint64_t sb = 0, ss = 0;
    for (uint32_t i = 0; i < n_bufs; i++) if (bufs[i].size > ss) { ss = bufs[i].size; sb = bufs[i].base; }
    if (ctx->vtcm_size < SCHED_RING_BYTES || ctx->n_threads < SCHED_NTHREADS || ss < SCHED_SRCSZ) {
        if (w + 4 <= end) { w[0] = (110u << 16); w[1] = mode; w[2] = 0; w[3] = 0xfffffffeu; w += 4; }
        return w;
    }
    sc_e.ring = ctx->vtcm_base; sc_e.src = (const uint8_t *) (uintptr_t) sb;
    sc_e.nthreads = SCHED_NTHREADS; sc_e.verify = mode == 1 ? 1 : (mode == 3 ? 2 : 0); sc_e.agent_only = mode == 4; sc_e.user = &sc_d;
    sc_e.dma_push = dsp_push; sc_e.retire = dsp_retire; sc_e.pause = dsp_pause; sc_e.poll = dsp_poll; sc_e.now = dsp_now;
    sc_e.timeout_ticks = 19200000ull * 2;
    sc_d.ctx = ctx; sc_d.agent = SCHED_NTHREADS - 1;
    dma_queue * aq = ctx->dma[sc_d.agent];
    while (!dma_queue_empty(aq)) dma_queue_pop(aq);
    sc_d.base_idx = aq->ring0->push_idx;
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    work_queue_run(ctx->work_queue, sched_job, NULL, SCHED_NTHREADS);
    const uint64_t t1 = HAP_perf_get_qtimer_count();
    { uint64_t td = HAP_perf_get_qtimer_count(); while (!dma_queue_empty(aq) && HAP_perf_get_qtimer_count() - td < 19200000ull * 2) { if (aq->ring0->desc[aq->ring0->pop_idx].done) dma_queue_pop(aq); else (void) dmpoll(); } }
    uint32_t bad = 0, nw = 0, ns = 0;
    for (uint32_t i = 0; i < SCHED_NTHREADS; i++) { bad += atomic_load(&sc_e.bad[i]); nw += sc_e.nwait[i]; ns += sc_e.nsig[i]; }
    const uint32_t ab = atomic_load(&sc_e.abort_site);
    if (w + 16 <= end) {
        w[0] = (110u << 16); w[1] = mode; w[2] = SCHED_NITEMS; w[3] = ab ? ab : bad; w += 4;
        w[0] = (111u << 16); w[1] = (uint32_t) (t1 - t0); w[2] = nw; w[3] = ns; w += 4;
        w[0] = (112u << 16); w[1] = SCHED_RING_BYTES; w[2] = (uint32_t) (ss >> 20); w[3] = 0; w += 4;
        {   // debug record: DMAs issued, ring indices, done bits of the first 4 descriptors, status of the DMA unit
            dma_ring * r = aq->ring0;
            uint32_t dn = 0;
            for (uint32_t i = 0; i < 4; i++) dn |= (uint32_t) (r->desc[(sc_d.base_idx + i) & r->idx_mask].done ? 1 : 0) << i;
            w[0] = (113u << 16); w[1] = atomic_load(&sc_e.issued) | (sc_d.base_idx << 16); w[2] = r->push_idx | (r->pop_idx << 16); w[3] = dn | (dmpoll() << 8); w += 4;
        }
    }
    return w;
}


// ---- GEMV through the interpreter: the real md4 split-layout tile kernel on real weights, compared bit for bit with the same kernel run serially on the DRAM tile rows ----
extern void md_ext_quant_act_md4(float * x, uint8_t * y, uint32_t k);
extern void md_ext_gemv_q4_split_tile(uint32_t k, float * s, const void * tile, const void * act, uint32_t valid);
extern bool md_sched_find_gemv(struct htp_context * ctx, uint32_t want_nk, uint64_t * wdata, uint32_t * nk, uint32_t * nct, uint32_t * layout);

static struct { const uint8_t * act; float * out; uint32_t k; uint8_t * ring; } gv;

static void gv_consume(void * u, uint32_t th, uint32_t ring_off, uint32_t bytes, uint32_t item) {
    float tmp[32] __attribute__((aligned(128)));
    md_ext_gemv_q4_split_tile(gv.k, tmp, gv.ring + ring_off, gv.act, 32);
    memcpy(gv.out + (size_t) item * 32, tmp, sizeof(tmp));
}
static void gv_job(unsigned int n, unsigned int ti, void * data) {
    if (ti >= GEMV_NTHREADS) return;
    sc_run_thread(&sc_e, ti, gemv_progs[ti], gemv_prog_len[ti]);
}

uint32_t * md_gemvtest_run(struct htp_context * ctx, uint32_t * w, uint32_t * end) {
    memset(&sc_e, 0, sizeof(sc_e)); memset(&sc_d, 0, sizeof(sc_d));
    uint64_t wd = 0; uint32_t nk = 0, nct = 0, lay = 0;
    if (ctx->vtcm_size < GEMV_RING_BYTES + 128 * 1024 || ctx->n_threads < GEMV_NTHREADS || !md_sched_find_gemv(ctx, 64, &wd, &nk, &nct, &lay) || nct < GEMV_NITEMS) {
        static uint32_t tries;
        if (nk == 0 && ++tries < 64) ctx->md_bench_done = false;   // the first batches are warm-up graphs without a single-token GEMV: try the next batch
        if (w + 4 <= end && (nk != 0 || tries >= 64)) { w[0] = (114u << 16); w[1] = ctx->vtcm_size >> 10; w[2] = nk; w[3] = 0xfffffffeu; w += 4; }
        return w;
    }
    const uint32_t K = nk * 32, tb = nk * 576;
    float * x = (float *) memalign(128, K * 4);
    float * ref = (float *) memalign(128, GEMV_NITEMS * 32 * 4);
    float * out = (float *) memalign(128, GEMV_NITEMS * 32 * 4);
    uint32_t sd = 4242u;
    for (uint32_t i = 0; i < K; i++) { sd = sd * 1664525u + 1013904223u; x[i] = ((float) (int32_t) (sd >> 8) - 8388608.0f) / 4194304.0f; }
    uint8_t * ring = ctx->vtcm_base, * act = ctx->vtcm_base + GEMV_RING_BYTES;
    md_ext_quant_act_md4(x, act, K);
    for (uint32_t c = 0; c < GEMV_NITEMS; c++) md_ext_gemv_q4_split_tile(K, ref + c * 32, (const void *) (uintptr_t) (wd + (uint64_t) c * tb), act, 32);   // serial reference on the DRAM tile rows
    memset(out, 0, GEMV_NITEMS * 32 * 4);
    gv.act = act; gv.out = out; gv.k = K; gv.ring = ring;
    sc_e.ring = ring; sc_e.src = (const uint8_t *) (uintptr_t) wd; sc_e.nthreads = GEMV_NTHREADS; sc_e.user = &sc_d;
    sc_e.dma_push = dsp_push; sc_e.retire = dsp_retire; sc_e.pause = dsp_pause; sc_e.poll = dsp_poll; sc_e.now = dsp_now; sc_e.consume = gv_consume;
    sc_e.timeout_ticks = 19200000ull * 2;
    sc_d.ctx = ctx; sc_d.agent = GEMV_NTHREADS - 1;
    dma_queue * aq = ctx->dma[sc_d.agent];
    while (!dma_queue_empty(aq)) dma_queue_pop(aq);
    sc_d.base_idx = aq->ring0->push_idx;
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    work_queue_run(ctx->work_queue, gv_job, NULL, GEMV_NTHREADS);
    const uint64_t t1 = HAP_perf_get_qtimer_count();
    { uint64_t td = HAP_perf_get_qtimer_count(); while (!dma_queue_empty(aq) && HAP_perf_get_qtimer_count() - td < 19200000ull * 2) { if (aq->ring0->desc[aq->ring0->pop_idx].done) dma_queue_pop(aq); else (void) dmpoll(); } }
    uint32_t bad = 0;
    for (uint32_t i = 0; i < GEMV_NITEMS * 32; i++) { uint32_t a, b; memcpy(&a, &out[i], 4); memcpy(&b, &ref[i], 4); bad += a != b; }
    const uint32_t ab = atomic_load(&sc_e.abort_site);
    if (w + 8 <= end) {
        w[0] = (114u << 16); w[1] = GEMV_NITEMS; w[2] = nk; w[3] = ab ? ab : bad; w += 4;
        w[0] = (115u << 16); w[1] = (uint32_t) (t1 - t0); w[2] = GEMV_RING_BYTES; w[3] = lay; w += 4;
    }
    free(x); free(ref); free(out);
    return w;
}
