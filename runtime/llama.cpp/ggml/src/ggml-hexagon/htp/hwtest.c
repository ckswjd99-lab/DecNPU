// NOTE: variant 2 (producer spins without dmpoll) tests whether a chain advances without its owner polling; the first hang was
// the 64 KiB row (see hw_push), not polling.
// Hardware assumption microtests. GGML_HEXAGON_HWTEST=1: run once in the first batch
// results come back as bench records (cs 100..106) and are printed by the host as "hwtest ..." lines. Every test reports the number
// of iterations and the number of mismatching 32-bit words; PASS = 0 mismatches. "expect>0" variants show that a coherence action
// is NEEDED (a test that cannot fail proves nothing). Not implemented: (HVX store -> HMX read) and (futex ordering, covered
// by the prefill work-queue stress).
#include <HAP_farf.h>
#include <HAP_perf.h>
#include <qurt.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#include "dma-queue.h"
#include "hvx-utils.h"
#include "hvx-copy.h"
#include "hex-utils.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "work-queue.h"
#include "md-sync.h"
#include "hmx-queue.h"
#include "fax-probe.h"

static uint32_t * hw_put(uint32_t * w, uint32_t * end, uint32_t cs, uint32_t thr, uint32_t var, uint32_t desc, uint32_t val) {
    if (w + 4 > end) return w;
    w[0] = (cs << 16) | (thr & 0xffff); w[1] = var; w[2] = desc; w[3] = val;
    return w + 4;
}

// every wait is bounded (0.5 s): on a timeout the test aborts and reports the wait site instead of hanging the DSP
static atomic_uint hw_abort;   // 0 = running, else 0x80000000 | site
static inline bool hw_wait_fail(uint64_t * t0, uint32_t site) {
    const uint64_t now = HAP_perf_get_qtimer_count();
    if (!*t0) { *t0 = now; return atomic_load(&hw_abort) != 0; }
    if (now - *t0 > 9600000ull) { atomic_store(&hw_abort, 0x80000000u | site); return true; }
    return atomic_load(&hw_abort) != 0;
}
#define HW_WAIT(cond, site, poll) { uint64_t t0_ = 0; while (!(cond)) { poll; if (hw_wait_fail(&t0_, site)) break; } }
// rows of 1 KiB with equal strides are one contiguous descriptor (dma_queue_push hot path), identical to a single 64 KiB row on v75/v79
static inline bool hw_push(dma_queue * q, void * dst, const void * src, size_t bytes) {
    return dma_queue_push(q, dma_make_data(dst, src), 1024, 1024, 1024, bytes / 1024);
}
static inline bool hw_done_wait(volatile dma_descriptor_2d * d, uint32_t site) {
    HW_WAIT(d->done, site, dmpoll());
    return d->done;
}
static inline uint32_t pat(uint32_t k, uint32_t i) { return (k * 2654435761u) ^ (i * 40503u + 0x9e3779b9u); }
#define HW_REGION   (64u * 1024u)
#define HW_NW       (HW_REGION / 4)
#define HW_MAXT     8

struct hw_h1 {
    struct htp_context * ctx;
    uint8_t * src;                 // DRAM source (cached mapping, flushed before every DMA)
    uint8_t * dst;                 // VTCM region
    uint32_t iters, nthr;
    atomic_uint seq;               // published (release) by the producer: iteration whose descriptor is valid
    volatile dma_descriptor_2d * desc;
    atomic_uint released;          // consumers that finished verifying iteration seq
    atomic_uint bad[HW_MAXT];
    uint32_t variant;              // 0: consumers verify after observing desc->done; 1: producer pops first, then publishes
};

static void h1_job(unsigned int n, unsigned int i, void * data) {
    struct hw_h1 * h = (struct hw_h1 *) data;
    dma_queue * q = h->ctx->dma[i];
    if (i == 0) {
        for (uint32_t k = 1; k <= h->iters; k++) {
            uint32_t * s = (uint32_t *) h->src;
            for (uint32_t j = 0; j < HW_NW; j++) s[j] = pat(k, j);
            qurt_mem_cache_clean((qurt_addr_t) h->src, HW_REGION, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
            asm volatile("syncht" ::: "memory");
            volatile dma_descriptor_2d * d = &q->ring0->desc[q->ring0->push_idx];
            if (!hw_push(q, h->dst, h->src, HW_REGION)) { atomic_store(&hw_abort, 0x80000000u | 6); }
            h->desc = d;
            atomic_store_explicit(&h->released, 0, memory_order_relaxed);
            if (h->variant == 1) dma_queue_pop(q);
            atomic_store_explicit(&h->seq, k, memory_order_release);
            HW_WAIT(atomic_load_explicit(&h->released, memory_order_acquire) >= n - 1, 1, if (h->variant != 2) dmpoll());   // variant 2: the issuing thread does NOT poll while it waits (is polling needed for the chain to advance?)
            if (h->variant != 1) dma_queue_pop(q);
        }
        return;
    }
    uint32_t bad = 0;
    for (uint32_t k = 1; k <= h->iters; k++) {
        HW_WAIT(atomic_load_explicit(&h->seq, memory_order_acquire) >= k, 2, (void) 0);
        volatile dma_descriptor_2d * d = h->desc;
        HW_WAIT(d->done, 3, (void) 0);
        if (atomic_load(&hw_abort)) break;                       // the done bit, as md_pf_wait_tile does
        const uint32_t * v = (const uint32_t *) h->dst;
        for (uint32_t j = 0; j < HW_NW; j++) bad += v[j] != pat(k, j);
        atomic_fetch_add_explicit(&h->released, 1, memory_order_release);
    }
    atomic_store(&h->bad[i], bad);
}

struct hw_h2 {
    uint8_t * buf; uint32_t iters, hvx; atomic_uint seq, released; atomic_uint bad[HW_MAXT];
};
static void h2_job(unsigned int n, unsigned int i, void * data) {
    struct hw_h2 * h = (struct hw_h2 *) data;
    if (i == 0) {
        for (uint32_t k = 1; k <= h->iters; k++) {
            if (h->hvx) {
                for (uint32_t o = 0; o < HW_REGION; o += 128) { HVX_Vector v = Q6_V_vsplat_R(pat(k, o)); *(volatile HVX_Vector *) (h->buf + o) = v; }
            } else {
                for (uint32_t j = 0; j < HW_NW; j++) ((volatile uint32_t *) h->buf)[j] = pat(k, j);
            }
            atomic_store_explicit(&h->released, 0, memory_order_relaxed);
            atomic_store_explicit(&h->seq, k, memory_order_release);
            HW_WAIT(atomic_load_explicit(&h->released, memory_order_acquire) >= n - 1, 4, (void) 0);
        }
        return;
    }
    uint32_t bad = 0;
    for (uint32_t k = 1; k <= h->iters; k++) {
        HW_WAIT(atomic_load_explicit(&h->seq, memory_order_acquire) >= k, 5, (void) 0);
        if (h->hvx) {
            for (uint32_t o = 0; o < HW_REGION; o += 128) { HVX_Vector v = *(volatile HVX_Vector *) (h->buf + o); HVX_VectorAlias u; u.v = v; for (int l = 0; l < 32; l++) bad += u.w[l] != pat(k, o); }
        } else {
            for (uint32_t j = 0; j < HW_NW; j++) bad += ((volatile uint32_t *) h->buf)[j] != pat(k, j);
        }
        atomic_fetch_add_explicit(&h->released, 1, memory_order_release);
    }
    atomic_store(&h->bad[i], bad);
}

// thread store to cached DRAM, then DMA out of DRAM: flush needed.: DMA into DRAM, then thread read: invalidate needed.
struct hw_h3 { struct htp_context * ctx; uint8_t * dram; uint8_t * vt; uint32_t iters, mode, bad, target; };
static void h3_job(unsigned int n, unsigned int i, void * data) {
    struct hw_h3 * h = (struct hw_h3 *) data;
    if (i != h->target) return;
    dma_queue * q = h->ctx->dma[i];
    uint32_t bad = 0;
    uint32_t * d = (uint32_t *) h->dram, * v = (uint32_t *) h->vt;
    const uint32_t flushed = h->mode & 1, dirt = (h->mode >> 1) & 1;   // mode bit0: coherence action on, bit1: 0 = (store->DMA), 1 = (DMA->load)
    for (uint32_t k = 1; k <= h->iters; k++) {
        if (!dirt) {
            for (uint32_t j = 0; j < HW_NW; j++) d[j] = pat(k, j);
            if (flushed) { md_flush(d, HW_REGION); }
            for (uint32_t j = 0; j < HW_NW; j++) v[j] = 0;
            { volatile dma_descriptor_2d * dsc = &q->ring0->desc[q->ring0->push_idx]; if (!hw_push(q, v, d, HW_REGION)) { atomic_store(&hw_abort, 0x80000000u | 7); break; } if (!hw_done_wait(dsc, 8)) break; dma_queue_pop(q); }
            for (uint32_t j = 0; j < HW_NW; j++) bad += v[j] != pat(k, j);
        } else {
            for (uint32_t j = 0; j < HW_NW; j++) { volatile uint32_t t = d[j]; (void) t; }   // pull the old contents into the cache
            for (uint32_t j = 0; j < HW_NW; j++) v[j] = pat(k, j);
            { volatile dma_descriptor_2d * dsc = &q->ring0->desc[q->ring0->push_idx]; if (!hw_push(q, d, v, HW_REGION)) { atomic_store(&hw_abort, 0x80000000u | 7); break; } if (!hw_done_wait(dsc, 8)) break; dma_queue_pop(q); }
            if (flushed) { md_invalidate(d, HW_REGION); }
            for (uint32_t j = 0; j < HW_NW; j++) bad += d[j] != pat(k, j);
        }
    }
    h->bad = bad;
}

struct hw_h6 { struct htp_context * ctx; uint8_t * vt; uint8_t * dram; uint32_t rounds; atomic_uint phase, small_first, doneA; volatile dma_descriptor_2d * dA; };
static void h6_job(unsigned int n, unsigned int i, void * data) {
    struct hw_h6 * h = (struct hw_h6 *) data;
    dma_queue * q = h->ctx->dma[i];
    const size_t big = 512 * 1024;
    for (uint32_t r = 1; r <= h->rounds; r++) {
        if (i == 0) {
            volatile dma_descriptor_2d * d = &q->ring0->desc[q->ring0->push_idx];
            hw_push(q, h->vt + 3 * HW_REGION, h->dram, big);
            h->dA = d;
            atomic_store_explicit(&h->phase, 2 * r - 1, memory_order_release);          // big issued
            HW_WAIT(atomic_load_explicit(&h->phase, memory_order_acquire) >= 2 * r, 10, dmpoll());   // small done observed by B
            if (!hw_done_wait(d, 11)) return;
            dma_queue_pop(q);
        } else {
            HW_WAIT(atomic_load_explicit(&h->phase, memory_order_acquire) >= 2 * r - 1, 12, (void) 0);
            volatile dma_descriptor_2d * d = &q->ring0->desc[q->ring0->push_idx];
            hw_push(q, h->vt + HW_REGION, h->dram, 1024);
            if (!hw_done_wait(d, 13)) return;
            if (!h->dA->done) atomic_fetch_add(&h->small_first, 1);
            dma_queue_pop(q);
            atomic_store_explicit(&h->phase, 2 * r, memory_order_release);
        }
        if (atomic_load(&hw_abort)) return;
    }
}


// ---- primitive cost microbenchmarks (mask 64): what one signal / satisfied wait / cross-thread wait / flush / qtimer read / dmpoll / DMA push+pop costs ----
struct hw_pp { md_tok_t a, b; uint32_t iters; uint32_t dmpoll_mode; };
static void pp_job(unsigned int n, unsigned int i, void * data) {
    struct hw_pp * p = (struct hw_pp *) data;
    for (uint32_t k = 1; k <= p->iters; k++) {
        if (i == 0) {
            md_signal(&p->a, k);
            if (p->dmpoll_mode) md_wait_ge_dmpoll(&p->b, k, 1); else md_wait_ge(&p->b, k, 1);
        } else if (i == 1) {
            if (p->dmpoll_mode) md_wait_ge_dmpoll(&p->a, k, 2); else md_wait_ge(&p->a, k, 2);
            md_signal(&p->b, k);
        }
    }
}

static uint32_t * prim_bench(struct htp_context * ctx, uint32_t * w, uint32_t * end, uint8_t * dram, uint8_t * vt) {
    const uint32_t N = 100000;
    static md_tok_t t;
    atomic_store(&t, 0);
    uint64_t t0 = HAP_perf_get_qtimer_count();
    for (uint32_t k = 1; k <= N; k++) md_signal(&t, k);
    uint64_t t1 = HAP_perf_get_qtimer_count();
    w = hw_put(w, end, 120, 0, 0, N, (uint32_t) (t1 - t0));                       // md_signal
    t0 = HAP_perf_get_qtimer_count();
    for (uint32_t k = 1; k <= N; k++) md_wait_ge(&t, k, 1);                        // satisfied md_wait_ge
    t1 = HAP_perf_get_qtimer_count();
    w = hw_put(w, end, 121, 0, 0, N, (uint32_t) (t1 - t0));
    t0 = HAP_perf_get_qtimer_count();
    for (uint32_t k = 1; k <= N; k++) md_wait_ge_dmpoll(&t, k, 1);                // satisfied md_wait_ge_dmpoll (no dmpoll executed)
    t1 = HAP_perf_get_qtimer_count();
    w = hw_put(w, end, 122, 0, 0, N, (uint32_t) (t1 - t0));
    t0 = HAP_perf_get_qtimer_count();
    for (uint32_t k = 0; k < N; k++) (void) HAP_perf_get_qtimer_count();           // qtimer read
    t1 = HAP_perf_get_qtimer_count();
    w = hw_put(w, end, 123, 0, 0, N, (uint32_t) (t1 - t0));
    t0 = HAP_perf_get_qtimer_count();
    for (uint32_t k = 0; k < N; k++) (void) dmpoll();                              // dmpoll
    t1 = HAP_perf_get_qtimer_count();
    w = hw_put(w, end, 124, 0, 0, N, (uint32_t) (t1 - t0));
    t0 = HAP_perf_get_qtimer_count();
    for (uint32_t k = 0; k < 10000; k++) md_flush(dram + (k & 63) * 128, 128);     // flush 128 B + syncht
    t1 = HAP_perf_get_qtimer_count();
    w = hw_put(w, end, 125, 0, 0, 10000, (uint32_t) (t1 - t0));
    t0 = HAP_perf_get_qtimer_count();
    for (uint32_t k = 0; k < 10000; k++) md_invalidate(dram + (k & 63) * 128, 128); // invalidate 128 B + syncht
    t1 = HAP_perf_get_qtimer_count();
    w = hw_put(w, end, 126, 0, 0, 10000, (uint32_t) (t1 - t0));
    t0 = HAP_perf_get_qtimer_count();
    for (uint32_t k = 0; k < 10000; k++) asm volatile("syncht" ::: "memory");      // syncht alone
    t1 = HAP_perf_get_qtimer_count();
    w = hw_put(w, end, 127, 0, 0, 10000, (uint32_t) (t1 - t0));
    for (uint32_t pm = 0; pm < 2; pm++) {                                          // ping-pong between two threads: 2 hops per iteration
        static struct hw_pp pp;
        memset(&pp, 0, sizeof(pp)); pp.iters = 20000; pp.dmpoll_mode = pm;
        t0 = HAP_perf_get_qtimer_count();
        work_queue_run(ctx->work_queue, pp_job, &pp, 2);
        t1 = HAP_perf_get_qtimer_count();
        w = hw_put(w, end, 128, 0, pm, 2 * pp.iters, (uint32_t) (t1 - t0));      // per hop
    }
    {   // DMA 1 KiB push -> done -> pop, sequential: the issue + completion latency of one small descriptor
        dma_queue * q = ctx->dma[0];
        t0 = HAP_perf_get_qtimer_count();
        for (uint32_t k = 0; k < 2000; k++) {
            volatile dma_descriptor_2d * d = &q->ring0->desc[q->ring0->push_idx];
            hw_push(q, vt, dram, 1024);
            while (!d->done) (void) dmpoll();   // the owner services UDMA exceptions (cold source pages) while it waits
            dma_queue_pop(q);
        }
        t1 = HAP_perf_get_qtimer_count();
        w = hw_put(w, end, 129, 0, 0, 2000, (uint32_t) (t1 - t0));
    }
    {   // DMA push cost alone (no wait): 200 pushes of 1 KiB, then drain
        dma_queue * q = ctx->dma[0];
        t0 = HAP_perf_get_qtimer_count();
        for (uint32_t k = 0; k < 200; k++) hw_push(q, vt + (k & 15) * 1024, dram, 1024);
        t1 = HAP_perf_get_qtimer_count();
        while (!dma_queue_empty(q)) dma_queue_pop(q);
        w = hw_put(w, end, 130, 0, 0, 200, (uint32_t) (t1 - t0));
    }
    return w;
}


// (GGML_HEXAGON_HWTEST=4096, GGML_HEXAGON_HWTEST_N = millions of reads per arm, default 2; 40 s cap per arm): the op-prologue UDMA read of a
// folded-norm gamma row (md_fused_act: dma_queue_push(aux <- gamma) on dma[0], pop, HVX loads of aux), the one DDR -> VTCM UDMA read that every failing
// v75 Qwen variant has and every clean one lacks. The gamma row is a static weight that no DSP code ever writes, so DDR / L2
// staleness is impossible: a wrong copy can only be made at the destination (the fuse area behind the ring end, while other DMA traffic runs) or by the
// DMA engine / queue state. The test repeats the read on dma[0] of thread 0 into a VTCM destination at the fuse area's position (the reserve region, right
// behind the stream window) and compares every copy with a reference taken once through L2, under the step's neighbours: the agent thread (the last
// work-queue thread: the scalar agent on v75) streams the model weights by UDMA at full rate into a window that ends where the destination begins, and the
// other HVX threads store a DDR row, clean it and read it back by UDMA like op kernels. Arms: 0 A full load, 1 B (the row through L2 by HVX after an
// invalidate: SDGAM) full load, 2 A stream only, 3 A no load. Counts per arm: mismatching 128-B vectors, first mismatch (iteration, vector, reference word,
// read word), the initial UDMA-vs-L2 disagreement of the row, the stream MiB and worker iterations.
// mismatching 128-B vectors of two VTCM rows: OR of all xors (HVX), then a scalar look at the OR vector; the slow per-vector scan runs only on a mismatch
static uint32_t h14_cmp(const uint8_t * ref, const uint8_t * aux, uint32_t nv, uint32_t * first) {
    HVX_Vector acc = Q6_V_vzero();
    for (uint32_t v = 0; v < nv; v++) acc = Q6_V_vor_VV(acc, Q6_V_vxor_VV(((const HVX_Vector *) ref)[v], ((const HVX_Vector *) aux)[v]));
    HVX_Vector t __attribute__((aligned(128))) = acc;
    const volatile uint32_t * tw = (const volatile uint32_t *) &t;
    uint32_t any = 0; for (uint32_t k = 0; k < 32; k++) any |= tw[k];
    if (!any) return 0;
    uint32_t n = 0;
    for (uint32_t v = 0; v < nv; v++) { const uint32_t * a = (const uint32_t *) (ref + v * 128), * b = (const uint32_t *) (aux + v * 128); uint32_t d = 0; for (uint32_t k = 0; k < 32; k++) d |= a[k] ^ b[k]; if (d) { if (!n && first) *first = v; n++; } }
    return n;
}
struct hw_h14 {
    struct htp_context * ctx;
    const uint8_t * row; uint32_t bytes;      // the gamma row in DDR (static weight)
    const uint8_t * wsrc; uint64_t wbytes;     // the weight stream source (largest weight tensor)
    uint8_t * ref; uint8_t * aux;              // reference copy (L2), destination (fuse position)
    uint8_t * win; uint32_t winb;              // stream window (ends at aux)
    uint8_t * wsl; uint8_t * dram;             // worker VTCM slices (HW_REGION each), DRAM scratch (HW_REGION per worker)
    uint32_t arm, iters, nthr, use_stream, use_workers;
    atomic_uint done;                          // tester finished: load threads stop
    uint32_t bad, first_it, first_vec, ref_w, got_w, init_bad, ran;
    atomic_uint stream_mib, wrk_iters;
};
static void h14_job(unsigned int nth, unsigned int ith, void * data) {
    struct hw_h14 * h = (struct hw_h14 *) data;
    struct htp_context * ctx = h->ctx;
    dma_queue * q = ctx->dma[ith];
    const uint32_t nv = h->bytes / 128;
    if (ith == 0) {
        uint8_t * ref = h->ref, * aux = h->aux;
        hex_l2flush((void *) h->row, h->bytes);
        hvx_copy_f32_au(ref, h->row, h->bytes / 4);
        dma_queue_push(q, dma_make_data(aux, h->row), h->bytes, h->bytes, h->bytes, 1); dma_queue_pop(q);
        h->init_bad = h14_cmp(ref, aux, nv, NULL);
        const uint64_t t0 = HAP_perf_get_qtimer_count();
        uint32_t it = 0;
        for (; it < h->iters; it++) {
            if (h->arm != 1) { dma_queue_push(q, dma_make_data(aux, h->row), h->bytes, h->bytes, h->bytes, 1); dma_queue_pop(q); }
            else { hex_l2flush((void *) h->row, h->bytes); hvx_copy_f32_au(aux, h->row, h->bytes / 4); }
            uint32_t fv = 0;
            const uint32_t nb = h14_cmp(ref, aux, nv, &fv);
            if (nb) {
                if (!h->bad) {
                    h->first_it = it; h->first_vec = fv;
                    const uint32_t * a = (const uint32_t *) (ref + fv * 128), * b = (const uint32_t *) (aux + fv * 128);
                    for (uint32_t k = 0; k < 32; k++) if (a[k] != b[k]) { h->ref_w = a[k]; h->got_w = b[k]; break; }
                }
                h->bad += nb;
            }
            if ((it & 1023u) == 0 && HAP_perf_get_qtimer_count() - t0 > 768000000ull) { it++; break; }   // 40 s cap
        }
        h->ran = it;
        atomic_store_explicit(&h->done, 1, memory_order_release);
        return;
    }
    if (ith == nth - 1) {   // the agent thread (scalar on v75): weight stream, 64 KiB chunks of the largest weight tensor, up to 8 in flight, into the window that ends at the destination
        if (!h->use_stream) { while (!atomic_load_explicit(&h->done, memory_order_acquire)) hex_pause(); return; }
        const uint32_t CH = 65536u, NW = h->winb / CH;
        uint64_t off = 0; uint32_t infl = 0, k = 0;
        while (!atomic_load_explicit(&h->done, memory_order_acquire)) {
            if (infl < 8 && dma_queue_push(q, dma_make_data(h->win + (size_t) (k % NW) * CH, h->wsrc + off), CH, CH, CH, 1)) { infl++; k++; off += CH; if (off + CH > h->wbytes) off = 0; }
            else { dma_queue_pop(q); infl--; atomic_fetch_add_explicit(&h->stream_mib, 1, memory_order_relaxed); }
        }
        while (infl) { dma_queue_pop(q); infl--; }
        return;
    }
    {   // op-kernel mimic (HVX threads): HVX stores into a private VTCM slice, HVX copy to a DDR row, clean + syncht, UDMA read of that row back into VTCM (the OP edge)
        if (!h->use_workers) { while (!atomic_load_explicit(&h->done, memory_order_acquire)) hex_pause(); return; }
        uint8_t * sl = h->wsl + (size_t) (ith - 1) * HW_REGION;
        uint8_t * dr = h->dram + (size_t) (ith - 1) * HW_REGION;
        uint32_t k = 0;
        while (!atomic_load_explicit(&h->done, memory_order_acquire)) {
            HVX_Vector pv = Q6_V_vsplat_R(pat(k, ith));
            for (uint32_t v = 0; v < 16384 / 128; v++) ((HVX_Vector *) sl)[v] = Q6_Vw_vadd_VwVw(pv, Q6_V_vsplat_R(v));
            hvx_copy_f32_au(dr, sl, 16384 / 4);
            hex_l2flush(dr, 16384);
            dma_queue_push(q, dma_make_data(sl + 16384, dr), 16384, 16384, 16384, 1); dma_queue_pop(q);
            k++; atomic_fetch_add_explicit(&h->wrk_iters, 1, memory_order_relaxed);
        }
    }
}
static uint32_t * h14_run(struct htp_context * ctx, uint32_t * w, uint32_t * end, uint8_t * dram, uint8_t * vt, uint32_t nt) {
    static struct hw_h14 h;
    const struct htp_op_desc * ops = ctx->md_eb_ops; const struct htp_tensor * tens = ctx->md_eb_tens;
    const struct htp_tensor * g = NULL, * big = NULL;
    for (uint32_t i = 0; ops && tens && i < ctx->md_eb_nops && !g; i++) {
        const struct htp_op_desc * o = &ops[i];
        if ((o->opcode == HTP_OP_RMS_NORM_MUL || o->opcode == HTP_OP_MUL) && o->src[1] != 0xffff) {
            const struct htp_tensor * t = &tens[o->src[1]];
            if ((t->flags & HTP_TENSOR_WEIGHT) && t->type == HTP_TYPE_F32 && t->ne[1] == 1 && t->size >= 1024 && t->size <= 16384 && !(t->size & 127) && !(t->data & 127)) g = t;
        }
    }
    for (uint32_t i = 0; tens && i < ctx->md_eb_ntens; i++) if ((tens[i].flags & HTP_TENSOR_WEIGHT) && (!big || tens[i].size > big->size)) big = &tens[i];
    // layout: the reserve region (ctx->pf_base, pf_size; the ring + areas of a step) holds the stream window [end - 64K - 2M, end - 64K) and the destination at end - 64K
    // (the fuse area's neighbourhood: right behind the ring end); the op-local VTCM (vt) holds the reference copy and the worker slices
    const size_t WINB = 2u << 20, TAIL = 65536;
    // the destination sits at the top of the reserve region when a plan reserved one, else at the top of the op-local VTCM (a 1-token run without a plan)
    uint8_t * top = ctx->pf_base ? ctx->pf_base + ctx->pf_size : ctx->vtcm_base + ctx->vtcm_size;
    const size_t low = 16384 + (size_t) (nt > 2 ? nt - 2 : 0) * HW_REGION;   // reference + worker slices at the bottom of the op-local VTCM
    const uint32_t why = !g ? 1 : !big ? 2 : big->size < (16u << 20) ? 3 : nt < 3 ? 4 : (size_t) (top - ctx->vtcm_base) < low + WINB + TAIL ? 5 : 0;
    if (why) return hw_put(w, end, 116, nt, why, g ? 1 : 0, 0xfffffffeu);
    const uint32_t M = (ctx->md_ebv[3] & 0xfffu ? ctx->md_ebv[3] & 0xfffu : 2u) * 1000000u;
    for (uint32_t arm = 0; arm < 4; arm++) {
        memset(&h, 0, sizeof(h));
    // DMACOH[diag]: gamma UDMA stress test, not in production plans
        h.ctx = ctx; h.row = (const uint8_t *) (uintptr_t) g->data; h.bytes = g->size; h.wsrc = (const uint8_t *) (uintptr_t) big->data; h.wbytes = big->size;
        h.ref = vt; h.wsl = vt + 16384; h.dram = dram;
        h.aux = top - TAIL; h.win = h.aux - WINB; h.winb = (uint32_t) WINB;
        h.arm = arm; h.iters = M; h.nthr = nt; h.use_stream = arm != 3; h.use_workers = arm < 2;
        atomic_init(&h.done, 0); atomic_init(&h.stream_mib, 0); atomic_init(&h.wrk_iters, 0);
        work_queue_run(ctx->work_queue, h14_job, &h, nt);
        w = hw_put(w, end, 116, 0, nt | (arm << 8) | ((h.init_bad & 0xffffu) << 16), h.ran, h.bad);                        // threads | arm << 8 | initial UDMA-vs-L2 mismatch << 16; reads done; mismatching vectors
        w = hw_put(w, end, 117, 0, arm, h.first_it, h.first_vec | (g->size << 16));                                        // first mismatch: iteration, vector | row bytes
        w = hw_put(w, end, 118, 0, h.ref_w, h.got_w, ((atomic_load(&h.stream_mib) >> 4) << 16) | ((atomic_load(&h.wrk_iters) >> 10) & 0xffffu));   // reference word, read word, stream MiB << 16 | worker iterations / 1024
    }
    return w;
}

// L2 line lock / cache partition / geometry probes (GGML_HEXAGON_HWTEST=32768). The QuRT calls are resolved with dlsym at run time
// (a static import of them makes the skel fail to load on v75: session open 0x80000406). Every lock is unlocked before the test returns.
// records 313 symbol (var = index 0 lock 1 unlock 2 set_cache_partition 3 get_l2cache_partition, desc = 1 resolved), 310 lock (var = KiB, desc = lock rc,
// val = unlock rc | lock ticks << 8), 311 geometry (var = stride KiB, desc = lines, val = L2_DU_READ_MISS per pass x 16), 312 partition (before, after MINIMUM, after AUX | final << 8)
#include <dlfcn.h>
static uint32_t * l2k_run(uint32_t * w, uint32_t * end) {
    static const char * nm[4] = { "qurt_mem_l2cache_line_lock", "qurt_mem_l2cache_line_unlock", "qurt_thread_set_cache_partition", "qurt_thread_get_l2cache_partition" };
    void * f[4];
    for (int i = 0; i < 4; i++) { f[i] = dlsym(RTLD_DEFAULT, nm[i]); w = hw_put(w, end, 313, 0, (uint32_t) i, f[i] ? 1u : 0u, 0); }
    int (*lk)(qurt_addr_t, qurt_size_t) = (int (*)(qurt_addr_t, qurt_size_t)) f[0];
    int (*ul)(qurt_addr_t, qurt_size_t) = (int (*)(qurt_addr_t, qurt_size_t)) f[1];
    void (*sp)(unsigned int, unsigned int, unsigned int) = (void (*)(unsigned int, unsigned int, unsigned int)) f[2];
    unsigned int (*gp)(void) = (unsigned int (*)(void)) f[3];
    static const uint32_t kib[] = { 32, 64, 128, 256, 384, 512, 640, 768, 896, 1024, 1280, 1536, 2048 };
    uint8_t * b = (uint8_t *) memalign(4096, 2048 * 1024);
    if (!b) return hw_put(w, end, 310, 0, 0, 0xffffffffu, 0);
    memset(b, 1, 2048 * 1024);
    if (lk && ul) for (uint32_t i = 0; i < sizeof(kib) / sizeof(kib[0]); i++) {
        const uint32_t n = kib[i] * 1024;
        qurt_mem_cache_clean((qurt_addr_t) b, n, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
        const uint64_t t0 = HAP_perf_get_qtimer_count();
        const int rc = lk((qurt_addr_t) b, n);
        const uint32_t tk = (uint32_t) (HAP_perf_get_qtimer_count() - t0);
        const int ru = ul((qurt_addr_t) b, n);
        w = hw_put(w, end, 310, 0, kib[i], (uint32_t) rc, ((uint32_t) ru & 0xffu) | (tk << 8));
        if (rc != QURT_EOK) break;
    }
    {   // geometry: K lines spaced S apart, 64 passes; L2_DU_READ_MISS (PMU event 0x7d on counter 0)
        qurt_pmu_set(QURT_PMUCFG, 0); qurt_pmu_set(QURT_PMUEVTCFG, 0x7d); qurt_pmu_set(QURT_PMUEVTCFG1, 0); qurt_pmu_enable(1);
        static const uint32_t skib[] = { 4, 32, 64, 128, 256 };
        for (uint32_t si = 0; si < 5; si++) {
            const uint32_t S = skib[si] * 1024;
            for (uint32_t K = 4; K <= 32 && (size_t) K * S <= 2048 * 1024; K += 2) {
                qurt_mem_cache_clean((qurt_addr_t) b, 2048 * 1024, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
                volatile uint32_t sink = 0;
                for (uint32_t k = 0; k < K; k++) sink += *(volatile uint32_t *) (b + (size_t) k * S);   // warm
                uint32_t c0[8], c1[8]; hex_get_pmu(c0);
                for (uint32_t pass = 0; pass < 64; pass++) for (uint32_t k = 0; k < K; k++) sink += *(volatile uint32_t *) (b + (size_t) k * S);
                hex_get_pmu(c1);
                (void) sink;
                w = hw_put(w, end, 311, 0, skib[si], K, (c1[0] - c0[0]) * 16 / 64);
            }
        }
    }
    if (sp && gp) {
        const unsigned int before = gp();
        sp(MAIN_PARTITION, MAIN_PARTITION, MINIMUM_PARTITION); const unsigned int got = gp();
        sp(MAIN_PARTITION, MAIN_PARTITION, AUX_PARTITION); const unsigned int got2 = gp();
        sp(MAIN_PARTITION, MAIN_PARTITION, before ? before : MAIN_PARTITION);
        w = hw_put(w, end, 312, 0, before, got, got2 | (gp() << 8));
    }
    free(b);
    return w;
}
// UD: can the User DMA engine execute a descriptor that resides in VTCM? GGML_HEXAGON_HWTEST=16384; arms by GGML_HEXAGON_HWTEST_N bits (0 = all)
// 1 a: heap descriptor, DDR->VTCM (control); 2 b: VTCM descriptor, DDR->VTCM; 4 c: VTCM descriptor, VTCM->DDR; 8 d: 4 VTCM descriptors chained by dmlink;
// 16 e: 4 VTCM descriptors pre-linked through .next, one dmstart; 32 f: 1000 x 256 B descriptors issued by dmlink, heap ring vs VTCM ring (5 reps each, alternating).
// Same 2-D descriptor form as the ring 2-D push of dma-queue.h (desc_size 1, desc_type 9 on v75/v79, bypass 1/1). Raw dmstart / dmlink / dmpoll (no md_dm_err side effects),
// syncht before every start / link. Every wait is bounded (0.5 s qtimer); after a timeout or an error state the engine is paused (dmpause) and the later arms are skipped.
// Records: 300 arm | ok-flags, dmpoll at end, mismatching words; 301 arm, qtimer ticks to done, dmpause value (timeout only), descriptor address; 302 timing; 303 skipped.
static inline uint32_t ud_poll(void) { uint32_t r; asm volatile(" %0 = dmpoll" : "=r"(r) : : "memory"); return r; }
static inline uint32_t ud_pause(void) { uint32_t r; asm volatile(" %0 = dmpause" : "=r"(r) : : "memory"); return r; }
static inline void ud_start(void * d) { asm volatile(" syncht" ::: "memory"); asm volatile(" dmstart(%0)" : : "r"(d) : "memory"); }
static inline void ud_link(void * c, void * n) { asm volatile(" syncht" ::: "memory"); asm volatile(" dmlink(%0, %1)" : : "r"(c), "r"(n) : "memory"); }
static void ud_fill(volatile dma_descriptor_2d * d, void * dst, const void * src, uint32_t row, uint32_t nrows) {
    memset((void *) d, 0, sizeof(*d));
    d->next = NULL; d->desc_size = 1; d->src_bypass = 1; d->dst_bypass = 1; d->src_comp = 0; d->dst_comp = 0; d->order = 0; d->done = 0;
    d->src_stride = row; d->dst_stride = row; d->src = (uint32_t) (uintptr_t) src; d->dst = (uint32_t) (uintptr_t) dst; d->row_size = row;
    d->desc_type = 9; d->reserved0 = 0; d->nrows_lo = nrows & 0xff; d->nrows_hi = nrows >> 8; d->offset = 0; d->reserved1 = 0;
}
// bounded wait for d->done; returns 0 done, 1 timeout, 2 engine error state; *ticks = qtimer ticks
static uint32_t ud_wait(volatile dma_descriptor_2d * d, uint32_t * ticks, uint32_t * st) {
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    uint32_t s = 0;
    for (;;) {
        s = ud_poll();
        if (d->done) { *ticks = (uint32_t) (HAP_perf_get_qtimer_count() - t0); *st = s; return 0; }
        if ((s & 3u) == 2u) { *ticks = (uint32_t) (HAP_perf_get_qtimer_count() - t0); *st = s; return 2; }
        if (HAP_perf_get_qtimer_count() - t0 > 9600000ull) { *ticks = (uint32_t) (HAP_perf_get_qtimer_count() - t0); *st = s; return 1; }
    }
}
static bool ud_idle(void) {   // engine of this thread idle (DM0 [1:0] == 0) within 0.5 s
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    while ((ud_poll() & 3u) != 0u) if (HAP_perf_get_qtimer_count() - t0 > 9600000ull) return false;
    return true;
}
#define UD_B   16384u
static uint32_t * ud_desc_run(struct htp_context * ctx, uint32_t * w, uint32_t * end, uint8_t * dram, uint8_t * vt) {
    uint32_t sel = ctx->md_ebv[3] & 0xfffu; if (!sel) sel = 63;
    uint8_t * vdst = vt, * vsrc = vt + 16384, * vdesc = vt + 65536, * vring = vt + 98304, * vtdst = vt + 32768;
    uint8_t * ddst = dram + 65536;   // DDR destination of arm c
    volatile dma_descriptor_2d * hd = (volatile dma_descriptor_2d *) memalign(64, 64);
    dma_descriptor_2d * hring = (dma_descriptor_2d *) memalign(64, 1000 * sizeof(dma_descriptor_2d));
    if (!hd || !hring) { free((void *) hd); free(hring); return hw_put(w, end, 303, 0, 0, 0, 0xfffffffdu); }
    uint32_t * s32 = (uint32_t *) dram;
    for (uint32_t j = 0; j < UD_B / 4; j++) s32[j] = pat(7, j);
    qurt_mem_cache_clean((qurt_addr_t) dram, UD_B, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
    bool stop = false;
    for (uint32_t arm = 0; arm < 5; arm++) {
        if (!(sel & (1u << arm))) continue;
        if (stop) { w = hw_put(w, end, 303, arm, 0, 0, 0); continue; }
        uint32_t * vs = (uint32_t *) vsrc;
        for (uint32_t j = 0; j < UD_B / 4; j++) vs[j] = pat(11, j);   // VTCM source of arm c
        memset(vdst, 0, UD_B);
        memset(ddst, 0, UD_B); qurt_mem_cache_clean((qurt_addr_t) ddst, UD_B, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
        const bool idle0 = ud_idle();
        volatile dma_descriptor_2d * d[4];
        uint32_t nd = 1;
        uint8_t * dst = arm == 2 ? ddst : vdst; const uint8_t * src = arm == 2 ? vsrc : dram;
        if (arm == 0) d[0] = hd; else d[0] = (volatile dma_descriptor_2d *) vdesc;
        if (arm <= 2) ud_fill(d[0], dst, src, 1024, UD_B / 1024);
        else { nd = 4; for (uint32_t k = 0; k < 4; k++) { d[k] = (volatile dma_descriptor_2d *) (vdesc + 64 * k); ud_fill(d[k], vdst + k * 4096, dram + k * 4096, 1024, 4); }
               if (arm == 4) for (uint32_t k = 0; k < 3; k++) d[k]->next = (void *) d[k + 1]; }
        ud_start((void *) d[0]);
        if (arm == 3) for (uint32_t k = 1; k < 4; k++) ud_link((void *) d[k - 1], (void *) d[k]);
        uint32_t ticks = 0, st = 0, pz = 0;
        const uint32_t r = ud_wait(d[nd - 1], &ticks, &st);
        if (r) { pz = ud_pause(); stop = true; }
        uint32_t ndone = 0; for (uint32_t k = 0; k < nd; k++) ndone += d[k]->done;
        uint32_t bad = 0;
        if (arm == 2) { qurt_mem_cache_clean((qurt_addr_t) ddst, UD_B, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE); const uint32_t * o = (const uint32_t *) ddst; for (uint32_t j = 0; j < UD_B / 4; j++) bad += o[j] != pat(11, j); }
        else { const uint32_t * o = (const uint32_t *) vdst; for (uint32_t j = 0; j < UD_B / 4; j++) bad += o[j] != pat(7, j); }
        if (bad) stop = true;
        w = hw_put(w, end, 300, arm, r | (idle0 ? 0x10u : 0u) | (ndone << 8) | (nd << 16), st, bad);   // var: wait result (0 done, 1 timeout, 2 error) | engine idle before << 4 | done bits << 8 | descriptors << 16
        w = hw_put(w, end, 301, arm, ticks, pz, (uint32_t) (uintptr_t) d[0]);
    }
    if ((sel & 32u) && !stop) {   // f: 1000 descriptors of 256 B, issue cycles (dmstart + 999 dmlink) and qtimer ticks to the last done
        const uint32_t N = 1000;
        for (uint32_t rep = 0; rep < 10 && !stop; rep++) {
            const uint32_t inv = rep & 1;
            dma_descriptor_2d * ring = inv ? (dma_descriptor_2d *) vring : hring;
            for (uint32_t i = 0; i < N; i++) ud_fill(&ring[i], vtdst + (i & 63) * 256, dram + (i & 63) * 256, 256, 1);
            if (!ud_idle()) { stop = true; w = hw_put(w, end, 303, 5, 1, rep, 0); break; }
            const uint64_t q0 = HAP_perf_get_qtimer_count(), c0 = hex_get_cycles();
            ud_start(&ring[0]);
            for (uint32_t i = 1; i < N; i++) ud_link(&ring[i - 1], &ring[i]);
            const uint64_t c1 = hex_get_cycles();
            uint32_t ticks = 0, st = 0;
            const uint32_t r = ud_wait(&ring[N - 1], &ticks, &st);
            const uint32_t tot = (uint32_t) (HAP_perf_get_qtimer_count() - q0);
            uint32_t nd = 0; for (uint32_t i = 0; i < N; i++) nd += ring[i].done;
            if (r) { ud_pause(); stop = true; }
            w = hw_put(w, end, 302, inv | (rep << 4), (uint32_t) (c1 - c0), tot, nd | (r << 16));   // thr: 1 = VTCM ring | rep << 4; issue core cycles; qtimer ticks start -> last done; done count | wait result << 16
        }
    }
    free((void *) hd); free(hring);
    return w;
}
uint32_t * md_hwtest_run(struct htp_context * ctx, uint32_t * w, uint32_t * end) {
    uint8_t * vt = ctx->vtcm_base;
    const size_t vsz = ctx->vtcm_size;
    if (vsz < 3 * HW_REGION || !ctx->work_queue || ctx->n_threads < 3) { return hw_put(w, end, 100, 0, 0, 0, 0xfffffffeu); }
    uint8_t * dram = (uint8_t *) memalign(4096, 8 * HW_REGION);
    if (!dram) return hw_put(w, end, 100, 0, 0, 0, 0xfffffffdu);
    memset(dram, 0, 8 * HW_REGION);
    const uint32_t nt = ctx->n_threads < HW_MAXT ? ctx->n_threads : HW_MAXT;
    const uint32_t mask = ctx->md_ebv[1] ? ctx->md_ebv[1] : 0xffu;   // GGML_HEXAGON_HWTEST=<mask>: 1, 2, 4, 8, 16

    for (uint32_t var = 0; var < 3 && (mask & 1); var++) {
        atomic_store(&hw_abort, 0);   // DMA done bit -> consumer threads (variant 0 wait-on-done in consumers, 1 producer pops first)
        static struct hw_h1 h1;
        memset(&h1, 0, sizeof(h1));
        h1.ctx = ctx; h1.src = dram; h1.dst = vt; h1.iters = 3000; h1.nthr = nt; h1.variant = var;
        work_queue_run(ctx->work_queue, h1_job, &h1, nt);
        uint32_t bad = 0; for (uint32_t i = 1; i < nt; i++) bad += atomic_load(&h1.bad[i]);
        w = hw_put(w, end, 100, nt, var, h1.iters, atomic_load(&hw_abort) ? atomic_load(&hw_abort) : bad);
    }
    for (uint32_t hv = 0; hv < 2 && (mask & 2); hv++) {
        atomic_store(&hw_abort, 0);      // VTCM store by one thread, release token, load by the others
        static struct hw_h2 h2;
        memset(&h2, 0, sizeof(h2));
        h2.buf = vt + HW_REGION; h2.iters = 3000; h2.hvx = hv;
        work_queue_run(ctx->work_queue, h2_job, &h2, nt);
        uint32_t bad = 0; for (uint32_t i = 1; i < nt; i++) bad += atomic_load(&h2.bad[i]);
        w = hw_put(w, end, 101, nt, hv, h2.iters, atomic_load(&hw_abort) ? atomic_load(&hw_abort) : bad);
    }
    for (uint32_t mode = 0; mode < 4 && (mask & 4); mode++) {   // coherence actions around DMA (mode 0/1 = without/with flush, 2/3 = without/with invalidate)
        static struct hw_h3 h3;
        memset(&h3, 0, sizeof(h3));
        h3.ctx = ctx; h3.dram = dram + HW_REGION; h3.vt = vt + 2 * HW_REGION; h3.iters = 300; h3.mode = mode;
        for (uint32_t tg = 0; tg < 2; tg++) {   // target 0: the calling thread, 1: a worker thread
            atomic_store(&hw_abort, 0);
            h3.target = tg; h3.bad = 0;
            work_queue_run(ctx->work_queue, h3_job, &h3, tg + 1);
            const uint32_t ab = atomic_load(&hw_abort);
            w = hw_put(w, end, 102, tg, mode, h3.iters, ab ? ab : h3.bad);
        }
    }
    if (mask & 8) {   // ring depth: pushes until the ring refuses, and the push/pop balance
        dma_queue * q = ctx->dma[0];
        uint32_t pushed = 0;
        while (pushed < 100000 && dma_queue_push(q, dma_make_data(vt + HW_REGION, vt), 128, 128, 128, 1)) pushed++;
        const uint32_t depth = dma_queue_depth(q), cap = dma_queue_capacity(q);
        uint32_t popped = 0;
        while (!dma_queue_empty(q)) { dma_queue_pop(q); popped++; }
        w = hw_put(w, end, 103, 0, cap, pushed, popped == pushed && depth == pushed ? 0 : 1);
    }
    if (mask & 16) {   // completion order on one chain (a small descriptor after a large one must not complete before it)
        dma_queue * q0 = ctx->dma[0];
        uint32_t viol = 0, rounds = 200;
        const size_t big = 512 * 1024;
        atomic_store(&hw_abort, 0);
        if (vsz >= 3 * HW_REGION + big) {
            for (uint32_t r = 0; r < rounds && !atomic_load(&hw_abort); r++) {
                volatile dma_descriptor_2d * db = &q0->ring0->desc[q0->ring0->push_idx];
                hw_push(q0, vt + 3 * HW_REGION, dram, big);
                volatile dma_descriptor_2d * ds = &q0->ring0->desc[q0->ring0->push_idx];
                hw_push(q0, vt + HW_REGION, dram, 1024);
                if (!hw_done_wait(ds, 9)) break;
                if (!db->done) viol++;
                dma_queue_pop(q0); dma_queue_pop(q0);
            }
        }
        const uint32_t ab6 = atomic_load(&hw_abort);
        w = hw_put(w, end, 104, 0, 0, rounds, ab6 ? ab6 : viol);
    }
    if (mask & 32) {   // two chains on two threads: does a small transfer on chain B complete while a large one on chain A is in flight?
        static struct hw_h6 h6;
        memset(&h6, 0, sizeof(h6));
        h6.ctx = ctx; h6.vt = vt; h6.dram = dram; h6.rounds = 100;
        atomic_store(&hw_abort, 0);
        if (vsz >= 3 * HW_REGION + 512 * 1024) work_queue_run(ctx->work_queue, h6_job, &h6, 2);
        const uint32_t ab6 = atomic_load(&hw_abort);
        w = hw_put(w, end, 105, 0, atomic_load(&h6.small_first), h6.rounds, ab6 ? ab6 : 0);
    }
    if (mask & 64) w = prim_bench(ctx, w, end, dram, vt);
    if (mask & 8192) {   // the stock HMX QK tile product on fixed inputs, to compare the phone's HMX with the simulator's (fax-probe.h); record 241
        static struct faxp fp;
        fp.qt = (__fp16 *) vt; fp.kt = (__fp16 *) (vt + 16384); fp.st = (__fp16 *) (vt + 32768); fp.sc = vt + 36864;
        __fp16 * Qs = (__fp16 *) dram, * Ks = (__fp16 *) (dram + 16384);
        for (uint32_t c = 0; c < FAXP_CASES; c++) {
            uint32_t o[3] = { 0xfffffffeu, 0, 0 };
            const uint32_t stage = ctx->md_ebv[3] & 0xfffu;   // GGML_HEXAGON_HWTEST_N: 1 = tiles prepared only, 2 = an empty job on the HMX thread, else the HMX product
            if (ctx->hmx_enabled && ctx->hmx_queue) {
                faxp_prep(&fp, Qs, Ks, c);
                o[0] = 0xfffffffdu;
                if (stage == 1) { o[0] = 0xfffffff1u; o[1] = ((const uint16_t *) fp.qt)[0] | ((uint32_t) ((const uint16_t *) fp.kt)[0] << 16); }
                else if (hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(stage == 2 ? faxp_job_empty : faxp_job, &fp))) {
                    const uint64_t t0 = HAP_perf_get_qtimer_count();
                    while (!atomic_load(&fp.done) && HAP_perf_get_qtimer_count() - t0 < 19200000ull) hex_pause();
                    if (atomic_load(&fp.done)) faxp_report(&fp, o); else o[0] = 0xfffffffcu;
                }
            }
            w = hw_put(w, end, 241, c, o[0], o[1], o[2]);
        }
    }
    if (mask & 16384) w = ud_desc_run(ctx, w, end, dram, vt);   // UD: User DMA descriptor resident in VTCM (records 300-303)
    if (mask & 4096) w = h14_run(ctx, w, end, dram, vt, nt);
    if (mask & 32768) w = l2k_run(w, end);   // (the last thread = the agent, scalar on v75: it runs the stream, no HVX)
    free(dram);
    return w;
}
