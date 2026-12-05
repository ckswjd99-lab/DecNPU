// memdec: DSP-side DMA microbenchmark (GGML_HEXAGON_DMABENCH=1) for Hexagon v79.
// Measures DDR -> VTCM streaming through the per-thread -DMA queues with no compute.

#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-variable"

#include "md-hot.h"
#include <HAP_farf.h>
#include <HAP_perf.h>
#include <string.h>
#include <stdatomic.h>

#include "hex-utils.h"
#include "dma-queue.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "step_table_sel.h"   // STEP_ISLOT_BYTES: the private input slots of the armed step are part of the pf layout
#include "md-carve.h"    // the reserve layout
#include "md-step.h"     // md_ss_fail (ATTF code 5 refuses the op-by-op fallback)
#include "md-trace.h"
#include "memdec.h"
#include "gdn-chk.h"
#include "hvx-copy.h"
#include "md-step.h"
volatile uint32_t md_sd_static_valid, md_sd_static_loads; uint8_t * volatile md_sd_static_base; uint64_t md_sd_static_src;   // resident static area (md_sd_bind)

// MDDREPLAY: capture of the agent's descriptor stream (see md-ebound.c md_dreplay_run)
#define MD_DCAP_MAX 40000
struct md_dcap_ent { uint32_t src, dst, tb, row, rows, dst_stride, src_stride; uint16_t kind, shape; };
struct md_dcap_ent md_dcap[MD_DCAP_MAX];
volatile uint32_t md_dcap_n = 0, md_dcap_state = 0;   // 0 off, 1 capturing, 2 captured
#include "md-fwht.h"

#define MD_PF_MAX_THREADS 10

// qtimer is 19.2 MHz
static inline uint64_t md_ticks(void) { return HAP_perf_get_qtimer_count(); }
static inline uint32_t md_ticks_to_ns(uint64_t t) { return (uint32_t) ((t * 10000ull) / 192ull); }

struct md_stream_job {
    struct htp_context * ctx;
    uint32_t  T;
    uint32_t  desc_bytes;      // bytes read from DDR per descriptor
    uint32_t  two_d;           // 1 = tiled 2D (576 B rows, 640 B VTCM stride), 0 = contiguous
    uint32_t  depth;           // descriptors in flight per thread
    uint32_t  n_desc;          // descriptors per thread
    uint64_t  src_base;
    uint32_t  src_per_thread;  // bytes between thread source regions
    uint8_t * vtcm;
    uint32_t  vtcm_per_thread;
    uint32_t  interleave;      // 1 = thread i reads descriptors i, i + T, i + 2T, ... of one shared region
    uint64_t  t_end[MD_PF_MAX_THREADS];
};

static inline uint64_t md_src_addr(const struct md_stream_job * j, uint32_t i, uint32_t k) {
    return j->interleave ? j->src_base + ((uint64_t) k * j->T + i) * j->desc_bytes
                         : j->src_base + (uint64_t) j->src_per_thread * i + (uint64_t) k * j->desc_bytes;
}

MD_HOTZ
static void md_stream_fn(unsigned int n, unsigned int i, void * data) {
    struct md_stream_job * j = data;
    if (i >= j->T) return;
    dma_queue * q = j->ctx->dma[i];
    const uint32_t B = j->desc_bytes;
    const uint32_t nrows = j->two_d ? B / 576 : 1;
    const uint32_t slot = j->two_d ? nrows * 640 : hex_align_up(B, 128);
    uint8_t * dst = j->vtcm + j->vtcm_per_thread * i;

    uint32_t pushed = 0;
    for (uint32_t d = 0; d < j->depth && pushed < j->n_desc; d++, pushed++) {
        if (j->two_d) {
            dma_queue_push(q, dma_make_data(dst + d * slot, md_src_addr(j, i, pushed)), 640, 576, 576, nrows);
        } else {
            dma_queue_push(q, dma_make_data(dst + d * slot, md_src_addr(j, i, pushed)), B, B, B, 1);
        }
    }
    for (uint32_t k = 0; k < j->n_desc; k++) {
        uint8_t * s = (uint8_t *) dma_queue_pop(q).dst;
        if (pushed < j->n_desc) {
            if (j->two_d) {
                dma_queue_push(q, dma_make_data(s, md_src_addr(j, i, pushed)), 640, 576, 576, nrows);
            } else {
                dma_queue_push(q, dma_make_data(s, md_src_addr(j, i, pushed)), B, B, B, 1);
            }
            pushed++;
        }
    }
    j->t_end[i] = md_ticks();
}

// Latency / ordering / cross-thread visibility tests
struct md_xthread_job {
    struct htp_context * ctx;
    uint64_t src;
    uint8_t * vtcm;
    atomic_uint stage;
    volatile dma_descriptor_2d * desc;
    uint64_t t_push, t_done1, t_seen0;
    uint32_t seen;
    // contention test
    uint32_t stream_bytes;
    uint32_t n_small;
    uint64_t small_ticks;
};

static void md_xthread_fn(unsigned int n, unsigned int i, void * data) {
    struct md_xthread_job * j = data;
    if (i == 1) {
        dma_ring * r = j->ctx->dma[1]->ring0;
        volatile dma_descriptor_2d * d = &r->desc[r->push_idx];
        j->t_push = md_ticks();
        dma_queue_push(j->ctx->dma[1], dma_make_data(j->vtcm + 2 * 1024 * 1024, j->src + 8 * 1024 * 1024), 1 << 20, 1 << 20, 1 << 20, 1);
        j->desc = d;
        atomic_store_explicit(&j->stage, 1, memory_order_release);
        dma_queue_pop(j->ctx->dma[1]);
        j->t_done1 = md_ticks();
    } else if (i == 0) {
        while (atomic_load_explicit(&j->stage, memory_order_acquire) == 0) { }
        uint64_t t0 = md_ticks();
        while (!j->desc->done) {
            if (md_ticks() - t0 > 19200 * 20) { j->seen = 0; return; } // 20 ms timeout
        }
        j->t_seen0 = md_ticks();
        j->seen = 1;
    }
}

static void md_contend_fn(unsigned int n, unsigned int i, void * data) {
    struct md_xthread_job * j = data;
    if (i == 0) {
        // small 4 KB transfers on thread 0 while the others stream
        for (volatile int w = 0; w < 2000; w++) { }
        uint64_t acc = 0;
        for (uint32_t k = 0; k < j->n_small; k++) {
            uint64_t t0 = md_ticks();
            dma_queue_push(j->ctx->dma[0], dma_make_data(j->vtcm, j->src + 64 * 1024 * 1024 + k * 4096), 4096, 4096, 4096, 1);
            dma_queue_pop(j->ctx->dma[0]);
            acc += md_ticks() - t0;
        }
        j->small_ticks = acc;
    } else {
        dma_queue * q = j->ctx->dma[i];
        uint8_t * dst = j->vtcm + 1024 * 1024 * i;
        uint64_t  src = j->src + (uint64_t) i * 8 * 1024 * 1024;
        const uint32_t B = 65536, nd = j->stream_bytes / B;
        uint32_t pushed = 0;
        for (uint32_t d = 0; d < 8 && pushed < nd; d++, pushed++) {
            dma_queue_push(q, dma_make_data(dst + d * B, src + pushed * B), B, B, B, 1);
        }
        for (uint32_t k = 0; k < nd; k++) {
            uint8_t * s = (uint8_t *) dma_queue_pop(q).dst;
            if (pushed < nd) { dma_queue_push(q, dma_make_data(s, src + pushed * B), B, B, B, 1); pushed++; }
        }
    }
}

static uint32_t * md_put(uint32_t * w, uint32_t * end, uint32_t cs, uint32_t thr, uint32_t var, uint32_t desc, uint32_t val) {
    if (w + 4 > end) return w;
    w[0] = (cs << 16) | (thr & 0xffff); w[1] = var; w[2] = desc; w[3] = val;
    return w + 4;
}

// ---------------------------------------------------------------------------------------------------------------
// memdec: descriptor-shape streams, startup address map (HTP_MD3_MAP), stream-cap bench (HTP_MD3_B8)
// ---------------------------------------------------------------------------------------------------------------
// mode 0 = agent 2-D shape (576-B rows, VTCM row stride 640), 1 = 1-D descriptor type, 2 = 2-D type with one row
// 3 = 2-D type with contiguous 576-B rows (src = dst stride 576), 4 = same with 2304-B rows
static inline uint32_t md8_slot(uint32_t B, uint32_t mode) { return mode == 0 ? B / 576 * 640 : mode == 5 ? B / 2304 * 2368 : mode == 6 ? B / 9216 * 9280 : hex_align_up(B, 128); }
static inline bool md8_push(dma_queue * q, uint8_t * dst, uint64_t src, uint32_t B, uint32_t mode) {
    if (mode == 0) return dma_ring_push_single_2d(q->ring0, dma_make_data(dst, src), 640, 576, 576, B / 576);
    if (mode == 1) return dma_ring_push_single_1d(q->ring0, dma_make_data(dst, src), B);
    if (mode == 3) return dma_ring_push_single_2d(q->ring0, dma_make_data(dst, src), 576, 576, 576, B / 576);
    if (mode == 5) return dma_ring_push_single_2d(q->ring0, dma_make_data(dst, src), 2368, 2304, 2304, B / 2304);   // padded dst, 2,304-B rows
    if (mode == 6) return dma_ring_push_single_2d(q->ring0, dma_make_data(dst, src), 9280, 9216, 9216, B / 9216);   // padded dst, 9,216-B rows
    if (mode == 4) return dma_ring_push_single_2d(q->ring0, dma_make_data(dst, src), 2304, 2304, 2304, B / 2304);
    return dma_ring_push_single_2d(q->ring0, dma_make_data(dst, src), B, B, B, 1);
}
// stream `bytes` from src in B-byte descriptors, `depth` in flight; delay_ticks > 0: wait that long before each refill
static uint64_t md8_stream(dma_queue * q, uint8_t * vtcm, uint64_t src, uint32_t bytes, uint32_t B, uint32_t mode,
                           uint32_t depth, uint32_t delay_ticks) {
    const uint32_t slot = md8_slot(B, mode);
    const uint32_t n = bytes / B;
    uint32_t pushed = 0;
    for (; pushed < depth && pushed < n; pushed++) md8_push(q, vtcm + pushed * slot, src + (uint64_t) pushed * B, B, mode);
    for (uint32_t k = 0; k < n; k++) {
        uint8_t * d = (uint8_t *) dma_queue_pop(q).dst;
        if (delay_ticks) { const uint64_t t = md_ticks(); while (md_ticks() - t < delay_ticks) { } }
        if (pushed < n) { md8_push(q, d, src + (uint64_t) pushed * B, B, mode); pushed++; }
    }
    return (uint64_t) n * B;
}
static inline uint32_t md8_mbps(uint64_t bytes, uint64_t ticks) { return ticks ? (uint32_t) (bytes * 19200ull / (ticks * 1000ull)) : 0; }

// slow 8 MiB chunks of the mapped weight buffer (startup map), for the per-chunk descriptor shape (HTP_MD3_SR1D)
// Q4B (HTP_F2_SRALL): up to 4 mapped buffers (range 0 = the weight-buffer map; 1..3 = other weight buffers)
#define MD8_SR_N 4
static uint64_t md8_sr_lo[MD8_SR_N], md8_sr_hi[MD8_SR_N];
static uint32_t md8_sr_bits[MD8_SR_N][4];
static uint32_t md8_sr_n = 0;
MD_HOTZ
static inline bool md8_slow(uint64_t a) {
    for (uint32_t k = 0; k < md8_sr_n; k++) {
        if (a < md8_sr_lo[k] || a >= md8_sr_hi[k]) continue;
        const uint32_t c = (uint32_t) ((a - md8_sr_lo[k]) >> 23);
        return c < 128 && ((md8_sr_bits[k][c >> 5] >> (c & 31)) & 1);
    }
    return false;
}

bool md8_slow_ext(uint64_t a) { return md8_slow(a); }
// md8_slow with a one-entry cache of the 8 MiB chunk of the last address (the agent asks twice per D2R descriptor; consecutive
// descriptors walk one weight in order). The map is built once at startup (md8_map_run); a rebuild invalidates the cache (md8_sc_n).
static uint64_t md8_sc_lo = 1, md8_sc_hi = 0; static bool md8_sc_v; static uint32_t md8_sc_n = 0xffffffffu;
static inline bool md8_slow_c(uint64_t a) {
    if (__builtin_expect(a >= md8_sc_lo && a < md8_sc_hi && md8_sc_n == md8_sr_n, 1)) return md8_sc_v;
    for (uint32_t k = 0; k < md8_sr_n; k++) {
        if (a < md8_sr_lo[k] || a >= md8_sr_hi[k]) continue;
        const uint32_t c = (uint32_t) ((a - md8_sr_lo[k]) >> 23);
        md8_sc_lo = md8_sr_lo[k] + ((uint64_t) c << 23); md8_sc_hi = md8_sc_lo + (8ull << 20); if (md8_sc_hi > md8_sr_hi[k]) md8_sc_hi = md8_sr_hi[k];
        md8_sc_v = c < 128 && ((md8_sr_bits[k][c >> 5] >> (c & 31)) & 1); md8_sc_n = md8_sr_n;
        return md8_sc_v;
    }
    return false;
}
// debug trace: chunk index (8 MiB chunks of the mapped weight buffer) | 0x80 if slow; 0x3f when the address is outside every mapped buffer or no map was made
uint32_t md8_chunk_ext(uint64_t a) {
    for (uint32_t k = 0; k < md8_sr_n; k++) {
        if (a < md8_sr_lo[k] || a >= md8_sr_hi[k]) continue;
        const uint32_t c = (uint32_t) ((a - md8_sr_lo[k]) >> 23);
        return (c & 0x3f) | ((c < 128 && ((md8_sr_bits[k][c >> 5] >> (c & 31)) & 1)) ? 0x80u : 0u);
    }
    return md8_sr_n ? 0x3fu : 0x3eu;   // 0x3e: no startup map at all
}   // MDEBOUND replay: the slow-chunk map of the startup map

// (HTP_MD3_MAP): 8 MiB-chunk map of the largest mapped buffer (>= 160 MiB): the agent 2-D shape over the whole chunk
// and 2 MiB of 1-D 36,864-B descriptors, after a 32 MiB warm-up. Words: case 50 = buffer, case 51 = 2 chunks per record
// (2-D rate / 10 << 16 | 1-D rate / 10, MB/s), case 52 = (slow chunks, ticks). Returns NULL if no buffer qualifies.
static uint32_t md8_wbuf(struct htp_context * ctx, const struct htp_buf_desc * bufs, uint32_t n_bufs) {
    if (ctx->md_wbuf >= 0 && (uint32_t) ctx->md_wbuf < n_bufs) return (uint32_t) ctx->md_wbuf;   // the weight buffer
    uint32_t bi = 0;
    for (uint32_t i = 1; i < n_bufs; i++) if (bufs[i].size > bufs[bi].size) bi = i;
    return bi;
}
static uint32_t * md8_map_run(struct htp_context * ctx, const struct htp_buf_desc * bufs, uint32_t n_bufs, uint32_t * w, uint32_t * end) {
    const uint32_t bi = md8_wbuf(ctx, bufs, n_bufs);
    if (!n_bufs || bufs[bi].size < 160ull * 1024 * 1024) return NULL;
    const uint64_t b0 = (bufs[bi].base + 4095) & ~4095ull, bs = bufs[bi].size - 4096;
    uint32_t NC = (uint32_t) (bs / (8u << 20)); if (NC > 128) NC = 128;
    dma_queue * q = ctx->dma[0];
    uint8_t * vt = ctx->vtcm_base;
    const uint64_t t0 = md_ticks();
    for (int k = 0; k < 8; k++) md8_stream(q, vt, b0, 32u << 20, 65536, 1, 16, 0);   // DDR / clock warm-up (256 MiB)
    static uint16_t r2[128], r1[128], r3[128];
    uint32_t nslow = 0;
    const uint32_t by2 = (8u << 20) / 36864 * 36864, by1 = (2u << 20) / 36864 * 36864;
    for (uint32_t c = 0; c < NC; c++) {
        const uint64_t a = b0 + (uint64_t) c * (8u << 20);
        const uint64_t u0 = md_ticks(); const uint64_t x2 = md8_stream(q, vt, a, by2, 36864, 0, 32, 0);
        const uint64_t u1 = md_ticks(); const uint64_t x1 = md8_stream(q, vt, a + (4u << 20), by1, 36864, 1, 32, 0);
        const uint64_t u2 = md_ticks(); const uint64_t x3 = md8_stream(q, vt, a + (6u << 20), by1, 36864, 3, 32, 0);
        const uint64_t u3 = md_ticks();
        r2[c] = (uint16_t) (md8_mbps(x2, u1 - u0) / 10); r1[c] = (uint16_t) (md8_mbps(x1, u2 - u1) / 10);
        r3[c] = (uint16_t) (md8_mbps(x3, u3 - u2) / 10);
        nslow += r2[c] < 6400;
    }
    md8_sr_lo[0] = b0; md8_sr_hi[0] = b0 + (uint64_t) NC * (8u << 20); md8_sr_n = 1;   md8_sc_n = 0xffffffffu;   // slow-chunk cache invalid (map rebuilt)
    memset(md8_sr_bits, 0, sizeof(md8_sr_bits));
    for (uint32_t c = 0; c < NC; c++) if (r2[c] < 6400) md8_sr_bits[0][c >> 5] |= 1u << (c & 31);
    const uint64_t t1 = md_ticks();
    w = md_put(w, end, 50, bi, NC, (uint32_t) (bufs[bi].size >> 20), (uint32_t) b0);
    for (uint32_t c = 0; c < NC; c += 2) {
        w = md_put(w, end, 51, c, ((uint32_t) r2[c] << 16) | r1[c], c + 1 < NC ? (((uint32_t) r2[c + 1] << 16) | r1[c + 1]) : 0,
                   ((uint32_t) (c + 1 < NC ? r3[c + 1] : 0) << 16) | r3[c]);   // 2-D 576-B contiguous rows (D2R shape)
    }
    w = md_put(w, end, 52, nslow, (uint32_t) (t1 - t0), NC, 0);
    // Q4B (HTP_F2_MAPALL): the other buffers that hold weight bytes, 2-D agent shape per 8 MiB chunk (same probe and threshold).
    // case 53 = buffer (thr = index, var = chunks, desc = MiB, val = base), case 54 = slow bitmap (thr = index << 4 | half,
    // var / desc = two bitmap words), case 55 = (thr = index, var = slow chunks, desc = mean fast << 16 | mean slow MB/s/10, val = ticks)
    if (ctx->md_f2 & HTP_F2_MAPALL) {
        for (uint32_t b = 0; b < n_bufs && b < 64; b++) {
            if (b == bi || !((ctx->md_wbmask >> b) & 1) || bufs[b].size < (16u << 20)) continue;
            const uint64_t a0 = (bufs[b].base + 4095) & ~4095ull, as = bufs[b].size - 4096;
            uint32_t nc = (uint32_t) (as / (8u << 20)); if (nc > 128) nc = 128;
            if (!nc) continue;
            uint32_t bits[4] = { 0, 0, 0, 0 }, ns = 0; uint64_t sf = 0, ss = 0;
            const uint64_t v0 = md_ticks();
            for (uint32_t c = 0; c < nc; c++) {
                const uint64_t a = a0 + (uint64_t) c * (8u << 20);
                const uint64_t u0 = md_ticks(); const uint64_t x2 = md8_stream(q, vt, a, by2, 36864, 0, 32, 0);
                const uint32_t r = md8_mbps(x2, md_ticks() - u0) / 10;
                if (r < 6400) { bits[c >> 5] |= 1u << (c & 31); ns++; ss += r; } else sf += r;
            }
            const uint64_t v1 = md_ticks();
            if ((ctx->md_f2 & HTP_F2_SRALL) && md8_sr_n < MD8_SR_N) {
                md8_sr_lo[md8_sr_n] = a0; md8_sr_hi[md8_sr_n] = a0 + (uint64_t) nc * (8u << 20);
                memcpy(md8_sr_bits[md8_sr_n], bits, sizeof(bits)); md8_sr_n++;
            }
            w = md_put(w, end, 53, b, nc, (uint32_t) (bufs[b].size >> 20), (uint32_t) a0);
            w = md_put(w, end, 54, (b << 4) | 0, bits[0], bits[1], 0);
            w = md_put(w, end, 54, (b << 4) | 1, bits[2], bits[3], 0);
            w = md_put(w, end, 55, b, ns, ((uint32_t) (nc > ns ? sf / (nc - ns) : 0) << 16) | (uint32_t) (ns ? ss / ns : 0), (uint32_t) (v1 - v0));
        }
    }
    return w;
}

// (HTP_MD3_B8): HVX load on worker threads while thread 0 streams (VTCM read loop, register-only vrmpy loop)
struct md8_load_job {
    struct htp_context * ctx;
    uint32_t kind;          // 0 = none, 1 = VTCM vector reads, 2 = register vrmpy
    uint32_t n_load;        // load threads (1 .. n_load)
    uint64_t src; uint32_t bytes, B, mode, depth;
    atomic_uint stop;
    uint64_t dma_ticks, dma_bytes;
    uint64_t ld_bytes[MD_PF_MAX_THREADS];
    uint32_t sink[MD_PF_MAX_THREADS];
};
static void md8_load_fn(unsigned int n, unsigned int i, void * data) {
    struct md8_load_job * j = data;
    if (i == 0) {
        const uint64_t t0 = md_ticks();
        j->dma_bytes = md8_stream(j->ctx->dma[0], j->ctx->vtcm_base, j->src, j->bytes, j->B, j->mode, j->depth, 0);
        j->dma_ticks = md_ticks() - t0;
        atomic_store(&j->stop, 1);
        return;
    }
    if (i > j->n_load || j->kind == 0) return;
    if (j->kind == 3) {   // small-DMA latency probe on this thread's own chain (2 KiB from the far end of the weight region)
        dma_queue * q = j->ctx->dma[i];
        uint8_t * d = j->ctx->vtcm_base + (7u << 20);
        uint64_t lat = 0; uint32_t n = 0;
        while (!atomic_load_explicit(&j->stop, memory_order_relaxed)) {
            const uint64_t t0 = md_ticks();
            dma_queue_push(q, dma_make_data(d, j->src + (48u << 20) + (uint64_t) (n & 1023) * 4096), 2048, 2048, 2048, 1);
            dma_queue_pop(q);
            lat += md_ticks() - t0; n++;
            const uint64_t t1 = md_ticks(); while (md_ticks() - t1 < 38) { }   // ~2 us between probes
        }
        j->sink[i] = n; j->ld_bytes[i] = n ? lat * 10000ull / 192ull : 0;   // total ns
        return;
    }
    const HVX_Vector * v = (const HVX_Vector *) (j->ctx->vtcm_base + (6u << 20) + (i - 1) * (256u << 10));
    HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero(), a2 = Q6_V_vzero(), a3 = Q6_V_vzero();
    uint64_t nb = 0;
    while (!atomic_load_explicit(&j->stop, memory_order_relaxed)) {
        if (j->kind == 1) {
            for (uint32_t k = 0; k < 2048; k += 4) {   // 256 KiB
                a0 = Q6_Vw_vrmpyacc_VwVbVb(a0, v[k], v[k + 1]); a1 = Q6_Vw_vrmpyacc_VwVbVb(a1, v[k + 2], v[k + 3]);
            }
            nb += 256u << 10;
        } else {
            for (uint32_t k = 0; k < 2048; k += 4) {
                a0 = Q6_Vw_vrmpyacc_VwVbVb(a0, a1, a2); a1 = Q6_Vw_vrmpyacc_VwVbVb(a1, a2, a3);
                a2 = Q6_Vw_vrmpyacc_VwVbVb(a2, a3, a0); a3 = Q6_Vw_vrmpyacc_VwVbVb(a3, a0, a1);
            }
            nb += 256u << 10;
        }
    }
    HVX_VectorAlias z; z.v = Q6_V_vxor_VV(Q6_V_vxor_VV(a0, a1), Q6_V_vxor_VV(a2, a3));
    j->sink[i] = z.w[0];
    j->ld_bytes[i] = nb;
}

// (B8 case 64): T threads each stream their own part of one region on their own chain (aggregate rate)
struct md8_multi_job { struct htp_context * ctx; uint64_t src; uint32_t per, B, mode, depth; uint64_t t_end[MD_PF_MAX_THREADS]; };
static void md8_multi_fn(unsigned int n, unsigned int i, void * data) {
    struct md8_multi_job * j = data;
    md8_stream(j->ctx->dma[i], j->ctx->vtcm_base + i * (1u << 20), j->src + (uint64_t) i * j->per, j->per / j->B * j->B, j->B, j->mode, j->depth, 0);
    j->t_end[i] = md_ticks();
}

// T workers stream (continuously or op by op with a join per op through a counter-free restart: every worker loops over ops itself
// waits on a spin barrier), worker T probes 2 KiB loads on its own queue until the streams are done.
struct md8_probe_job { struct htp_context * ctx; uint64_t src; uint32_t T, B, mode, nt, total; atomic_uint stop, bar, bar2; uint64_t t_end[MD_PF_MAX_THREADS]; uint64_t ticks, bytes, lat_ns; uint32_t n; };
static void md8_probe_fn(unsigned int nth, unsigned int i, void * data) {
    struct md8_probe_job * j = data;
    if (i < j->T) {
        const uint64_t t0 = md_ticks();
        const uint32_t per = j->nt ? j->nt * j->B : j->total / j->T / j->B * j->B;
        const uint32_t nops = j->nt ? j->total / (per * j->T) : 1;
        uint64_t moved = 0;
        for (uint32_t k = 0; k < nops; k++) {
            moved += md8_stream(j->ctx->dma[i], j->ctx->vtcm_base + i * (1u << 20), j->src + ((uint64_t) k * per * j->T) % (40ull << 20) + (uint64_t) i * per, per, j->B, j->mode, 16, 0);
            if (j->nt) {   // restart: all workers meet before the next op
                const uint32_t g = atomic_fetch_add(&j->bar, 1) + 1;
                while (atomic_load(&j->bar) < (k + 1) * j->T) { }
                (void) g;
            }
        }
        const uint64_t te = md_ticks(); j->t_end[i] = te;
        if (i == 0) { j->bytes = moved * j->T; }
        if (atomic_fetch_add(&j->bar2, 1) + 1 == j->T) { uint64_t m = 0; for (uint32_t q = 0; q < j->T; q++) if (j->t_end[q] > m) m = j->t_end[q]; j->ticks = m - t0; atomic_store(&j->stop, 1); }
        return;
    }
    dma_queue * q = j->ctx->dma[i];
    uint8_t * d = j->ctx->vtcm_base + (7u << 20);
    uint64_t lat = 0; uint32_t n = 0;
    while (!atomic_load_explicit(&j->stop, memory_order_relaxed)) {
        const uint64_t t0 = md_ticks();
        dma_queue_push(q, dma_make_data(d, j->src + (48u << 20) + (uint64_t) (n & 1023) * 4096), 2048, 2048, 2048, 1);
        dma_queue_pop(q);
        lat += md_ticks() - t0; n++;
        const uint64_t t1 = md_ticks(); while (md_ticks() - t1 < 38) { }
    }
    j->n = n; j->lat_ns = lat * 10000ull / 192ull;
}

static uint32_t * md8_bench(struct htp_context * ctx, const struct htp_buf_desc * bufs, uint32_t n_bufs, uint32_t * w, uint32_t * end) {
    const uint32_t bi = md8_wbuf(ctx, bufs, n_bufs);
    if (!n_bufs || bufs[bi].size < 160ull * 1024 * 1024) return w;
    const uint64_t b0 = (bufs[bi].base + 4095) & ~4095ull;
    const uint64_t reg[2] = { b0 + (16u << 20), ((bufs[bi].base + bufs[bi].size - (80u << 20)) & ~4095ull) };   // early / late
    dma_queue * q = ctx->dma[0];
    uint8_t * vt = ctx->vtcm_base;
    for (int k = 0; k < 16; k++) md8_stream(q, vt, b0, 32u << 20, 65536, 1, 16, 0);   // warm-up (512 MiB)
    static const uint32_t Bs[2] = { 18432, 221184 };
    static const uint32_t Ds[4] = { 2, 4, 16, 48 };
    // case 60: thr = region << 8 | rep, var = mode << 8 | depth, desc = bytes per descriptor, val = MB/s (16 MiB stream);
    // all (mode, size, depth) combinations interleaved, 2 rounds
    for (uint32_t rep = 0; rep < 2; rep++) {
        for (uint32_t r = 0; r < 2; r++) {
            for (uint32_t bi2 = 0; bi2 < 2; bi2++) {
                for (uint32_t di = 0; di < 4; di++) {
                    for (uint32_t mode = 0; mode < 5; mode++) {
                        const uint32_t B = Bs[bi2], D = Ds[di];
                        if (r == 1 && (D != 16 || B != 18432)) continue;
                        if (D == 2 || (D == 4 && rep > 0)) continue;
                        uint32_t Dd = D;
                        while ((uint64_t) Dd * md8_slot(B, mode) > (6u << 20)) Dd--;
                        const uint32_t by = (16u << 20) / B * B;
                        const uint64_t t0 = md_ticks(); const uint64_t x = md8_stream(q, vt, reg[r], by, B, mode, Dd, 0);
                        w = md_put(w, end, 60, (r << 8) | rep, (mode << 8) | Dd, B, md8_mbps(x, md_ticks() - t0));
                    }
                }
            }
        }
    }
    // case 64: aggregate rate of T = 1..3 chains in the early / late region (thr = region << 8 | T, var = mode, desc = per-chain
    // bytes, val = MB/s total); 36,864-B descriptors, depth 16 per chain (16 x 36,864 < 1 MiB VTCM per chain)
    for (uint32_t rep = 0; rep < 2; rep++) {
        for (uint32_t r = 0; r < 2; r++) {
            for (uint32_t mode = 1; mode <= 3; mode += 2) {
                for (uint32_t T = 1; T <= 3 && T < ctx->n_threads; T++) {
                    struct md8_multi_job mj;
                    memset(&mj, 0, sizeof(mj));
                    mj.ctx = ctx; mj.src = reg[r] - (r ? (32u << 20) : 0); mj.per = (48u << 20) / T; mj.B = 36864; mj.mode = mode; mj.depth = 16;
                    const uint64_t t0 = md_ticks();
                    work_queue_run(ctx->work_queue, md8_multi_fn, &mj, T);
                    uint64_t te = t0; for (uint32_t i = 0; i < T; i++) if (mj.t_end[i] > te) te = mj.t_end[i];
                    w = md_put(w, end, 64, (r << 8) | T, mode, mj.per / 36864 * 36864, md8_mbps((uint64_t) T * (mj.per / 36864 * 36864), te - t0));
                }
            }
        }
    }
    // case 63: thread 1 issues 2 KiB DDR -> VTCM DMAs one at a time (latency) while thread 0 streams 64 MiB of 36,864-B
    // descriptors (depth 16) in mode m: thr = mode, var = small DMAs done, desc = mean small latency ns, val = stream MB/s
    for (uint32_t rep = 0; rep < 2; rep++) {
        for (uint32_t mode = 0; mode < 5; mode++) {
            struct md8_load_job jb;
            memset(&jb, 0, sizeof(jb));
            jb.ctx = ctx; jb.kind = 3; jb.n_load = 1; jb.src = reg[0]; jb.B = 36864; jb.mode = mode; jb.depth = 16;
            jb.bytes = (64u << 20) / 36864 * 36864;
            atomic_store(&jb.stop, 0);
            work_queue_run(ctx->work_queue, md8_load_fn, &jb, 2);
            w = md_put(w, end, 63, mode, jb.sink[1], jb.sink[1] ? (uint32_t) (jb.ld_bytes[1] / jb.sink[1]) : 0, md8_mbps(jb.dma_bytes, jb.dma_ticks));
        }
    }
    // case 61: thread 0 streams 64 MiB (1-D type, 36,864 B, depth 16 / agent 2-D shape) while 1..n_load threads run HVX loads
    // thr = kind << 8 | n_load, var = mode, desc = HVX bytes/us (sum), val = DMA MB/s
    for (uint32_t mode = 1; mode < 2; mode++) {
        for (uint32_t kind = 0; kind < 3; kind++) {
            for (uint32_t nl = (kind ? 1 : 0); nl <= (kind ? 5u : 0u); nl += (nl == 1 ? 3 : 1)) {
                if (nl >= ctx->n_threads) break;
                struct md8_load_job jb;
                memset(&jb, 0, sizeof(jb));
                jb.ctx = ctx; jb.kind = kind; jb.n_load = nl; jb.src = reg[0]; jb.B = 36864; jb.mode = mode; jb.depth = 16;
                jb.bytes = (64u << 20) / 36864 * 36864;
                atomic_store(&jb.stop, 0);
                work_queue_run(ctx->work_queue, md8_load_fn, &jb, 1 + nl);
                uint64_t lb = 0; for (uint32_t i = 1; i <= nl; i++) lb += jb.ld_bytes[i];
                w = md_put(w, end, 61, (kind << 8) | nl, mode, md8_mbps(lb, jb.dma_ticks), md8_mbps(jb.dma_bytes, jb.dma_ticks));
                if (kind == 0) break;
            }
        }
    }
    return w;
}

// (MDMERGE = 12): cases 65 / 66 only (the cases above fill the result buffer)
MD_HOTZ
static uint32_t * md8_sec2(struct htp_context * ctx, const struct htp_buf_desc * bufs, uint32_t n_bufs, uint32_t * w, uint32_t * end) {
    const uint32_t bi = md8_wbuf(ctx, bufs, n_bufs);
    if (!n_bufs || bufs[bi].size < 160ull * 1024 * 1024) return w;
    const uint64_t b0 = (bufs[bi].base + 4095) & ~4095ull;
    const uint64_t reg[2] = { b0 + (16u << 20), ((bufs[bi].base + bufs[bi].size - (80u << 20)) & ~4095ull) };
    dma_queue * q = ctx->dma[0];
    uint8_t * vt = ctx->vtcm_base;
    for (int k = 0; k < 16; k++) md8_stream(q, vt, b0, 32u << 20, 65536, 1, 16, 0);   // warm-up (512 MiB)
    // (cases 65 / 66): replay of the stock ggml-hexagon decode-GEMV DMA pattern (htp/matmul-ops.c hvx_mv_2d_tiled): every worker thread
    // streams its own contiguous slice of the weight tensor on its own queue, 36,864-B tile-row descriptors (mode 0 = 64 rows of 576 B,
    // VTCM row stride 640), depth 16 per queue, one op = one join of all workers (restart: every queue drains, then refills).
    // case 65: thr = variant << 8 | rep, var = T << 8 | mode, desc = bytes per op (0 = one continuous stream), val = aggregate MB/s.
    // case 66: probe latency (2 KiB loads on the next worker's queue, 2 us apart) under T streams: thr = variant, var = probes,
    //          desc = mean latency ns, val = aggregate stream MB/s.
    {
        static const uint32_t NT[4] = { 11, 21, 32, 64 };   // tile-rows per worker and op: 2.4 / 4.6 / 7.1 / 14.2 MB at T = 6
        struct sv { uint32_t T, mode, nt; } V[40]; uint32_t nv = 0;
        V[nv++] = (struct sv){ 1, 1, 0 };                                      // 0 clean single stream
        for (uint32_t T = 2; T <= 6; T++) V[nv++] = (struct sv){ T, 1, 0 };    // 1..5 chain count only (1-D)
        V[nv++] = (struct sv){ 1, 0, 0 };                                      // 6 row shape only (stock shape, one chain)
        V[nv++] = (struct sv){ 6, 0, 0 };                                      // 7 stock shape, 6 chains, continuous
        for (uint32_t k = 0; k < 4; k++) V[nv++] = (struct sv){ 6, 0, NT[k] };  // 8..11 stock replay: 6 chains, stock shape, restart per op
        for (uint32_t k = 0; k < 4; k++) V[nv++] = (struct sv){ 6, 1, NT[k] };  // 12..15 6 chains, 1-D, restart per op
        for (uint32_t k = 1; k < 4; k += 2) V[nv++] = (struct sv){ 1, 1, NT[k] * 6 };  // 16, 17 one chain, 1-D, restart per op (same bytes per op)
        V[nv++] = (struct sv){ 1, 0, 21 * 6 };                                 // 18 one chain, stock shape, restart per op
        for (uint32_t T = 2; T <= 5; T++) V[nv++] = (struct sv){ T, 0, 0 };    // 19..22 stock shape, T chains, continuous
        V[nv++] = (struct sv){ 6, 3, 0 };                                      // 23 6 chains, 2-D contiguous 576-B rows (no dst padding)
        V[nv++] = (struct sv){ 6, 4, 0 };                                      // 24 6 chains, 2-D contiguous 2304-B rows
        V[nv++] = (struct sv){ 6, 2, 0 };                                      // 25 6 chains, 2-D type with one 36,864-B row
        for (uint32_t rep = 0; rep < 2; rep++) {
            for (uint32_t vi = 0; vi < nv; vi++) {
                const struct sv * v = &V[vi];
                const uint32_t B = 36864, T = v->T;
                if (T > ctx->n_threads) continue;
                uint64_t tb = 0; uint64_t t0 = md_ticks();
                if (v->nt == 0) {
                    struct md8_multi_job mj; memset(&mj, 0, sizeof(mj));
                    mj.ctx = ctx; mj.src = reg[0]; mj.per = (48u << 20) / T; mj.B = B; mj.mode = v->mode; mj.depth = 16;
                    t0 = md_ticks(); work_queue_run(ctx->work_queue, md8_multi_fn, &mj, T);
                    uint64_t te = t0; for (uint32_t i = 0; i < T; i++) if (mj.t_end[i] > te) te = mj.t_end[i];
                    tb = (uint64_t) T * (mj.per / B * B); w = md_put(w, end, 65, (vi << 8) | rep, (T << 8) | v->mode, 0, md8_mbps(tb, te - t0));
                } else {
                    const uint32_t per = (v->nt >= 66 ? v->nt / T : v->nt) * B;      // bytes per worker and op
                    const uint32_t nops = (uint32_t) ((64ull << 20) / ((uint64_t) per * T)); const uint64_t win = 56ull << 20;
                    t0 = md_ticks();
                    for (uint32_t k = 0; k < nops; k++) {
                        struct md8_multi_job mj; memset(&mj, 0, sizeof(mj));
                        mj.ctx = ctx; mj.src = reg[0] + ((uint64_t) k * per * T) % (win - (uint64_t) per * T); mj.per = per; mj.B = B; mj.mode = v->mode; mj.depth = 16;
                        work_queue_run(ctx->work_queue, md8_multi_fn, &mj, T);
                    }
                    tb = (uint64_t) nops * per * T; w = md_put(w, end, 65, (vi << 8) | rep, (T << 8) | v->mode, per * T, md8_mbps(tb, md_ticks() - t0));
                }
            }
        }
        // probe latency under T streams (T workers stream, worker T probes): 1-D T = 1 (clean), T = 5 1-D, T = 5 stock shape, T = 5 stock shape with restarts
        struct pv { uint32_t T, mode, nt; } P[4] = { { 1, 1, 0 }, { 5, 1, 0 }, { 5, 0, 0 }, { 5, 0, 21 } };
        for (uint32_t rep = 0; rep < 2; rep++) {
            for (uint32_t pi = 0; pi < 4; pi++) {
                const uint32_t T = P[pi].T, B = 36864;
                if (T + 1 > ctx->n_threads) continue;
                struct md8_probe_job pj; memset(&pj, 0, sizeof(pj));
                pj.ctx = ctx; pj.src = reg[0]; pj.T = T; pj.B = B; pj.mode = P[pi].mode; pj.nt = P[pi].nt; pj.total = 64u << 20;
                atomic_store(&pj.stop, 0);
                work_queue_run(ctx->work_queue, md8_probe_fn, &pj, T + 1);
                w = md_put(w, end, 66, (pi << 8) | rep, pj.n, pj.n ? (uint32_t) (pj.lat_ns / pj.n) : 0, md8_mbps(pj.bytes, pj.ticks));
            }
        }
    }
    return w;
}

// (MDMERGE = 13): per-chain descriptor completion timeline of the stock replay. 6 workers stream 8 MiB each (36,864-B descriptors, depth 16)
// the qtimer value after every dma_queue_pop (completion of that descriptor, in order per chain) is stored for descriptors K0-1 .. K0+NK-1 (steady state).
// case 67: thr = cfg << 8 | chain << 4 | r, var / desc / val = three 32-bit qtimer values (19.2 MHz) of stamp 3r .. 3r+2 (13 stamps per chain);
// case 68: thr = cfg << 8 | instrumented << 4 | rep, val = aggregate MB/s of the whole run (instrumentation overhead check).
#define TL_K0 100
#define TL_NS 13
struct md8_tl_job { struct htp_context * ctx; uint64_t src; uint32_t T, B, mode, per, instr; atomic_uint arrive; uint32_t ts[MD_PF_MAX_THREADS][16]; uint64_t t_end[MD_PF_MAX_THREADS]; };
static void md8_tl_fn(unsigned int nth, unsigned int i, void * data) {
    struct md8_tl_job * j = data;
    dma_queue * q = j->ctx->dma[i]; uint8_t * vt = j->ctx->vtcm_base + i * (1u << 20); const uint32_t B = j->B, slot = md8_slot(B, j->mode), n = j->per / B;
    const uint64_t src = j->src + (uint64_t) i * j->per;
    atomic_fetch_add(&j->arrive, 1); while (atomic_load(&j->arrive) < j->T) { }
    uint32_t pushed = 0;
    for (; pushed < 16 && pushed < n; pushed++) md8_push(q, vt + pushed * slot, src + (uint64_t) pushed * B, B, j->mode);
    for (uint32_t k = 0; k < n; k++) {
        uint8_t * d = (uint8_t *) dma_queue_pop(q).dst;
        if (j->instr && k + 1 >= TL_K0 && k + 1 < TL_K0 + TL_NS) j->ts[i][k + 1 - TL_K0] = (uint32_t) md_ticks();
        if (pushed < n) { md8_push(q, d, src + (uint64_t) pushed * B, B, j->mode); pushed++; }
    }
    j->t_end[i] = md_ticks();
}
static uint32_t * md8_tl(struct htp_context * ctx, const struct htp_buf_desc * bufs, uint32_t n_bufs, uint32_t * w, uint32_t * end) {
    const uint32_t bi = md8_wbuf(ctx, bufs, n_bufs);
    if (!n_bufs || bufs[bi].size < 160ull * 1024 * 1024 || ctx->n_threads < 6) return w;
    const uint64_t b0 = (bufs[bi].base + 4095) & ~4095ull; const uint64_t reg0 = b0 + (16u << 20);
    dma_queue * q = ctx->dma[0]; uint8_t * vt = ctx->vtcm_base;
    for (int k = 0; k < 16; k++) md8_stream(q, vt, b0, 32u << 20, 65536, 1, 16, 0);
    static const uint32_t modes[2] = { 0, 1 };
    for (uint32_t rep = 0; rep < 3; rep++) {
        for (uint32_t cfg = 0; cfg < 2; cfg++) {
            for (uint32_t ins = 0; ins < 2; ins++) {
                struct md8_tl_job j; memset(&j, 0, sizeof(j));
                j.ctx = ctx; j.src = reg0; j.T = 6; j.B = 36864; j.mode = modes[cfg]; j.per = (48u << 20) / 6 / 36864 * 36864; j.instr = ins;
                const uint64_t t0 = md_ticks();
                work_queue_run(ctx->work_queue, md8_tl_fn, &j, 6);
                uint64_t te = t0; for (uint32_t i = 0; i < 6; i++) if (j.t_end[i] > te) te = j.t_end[i];
                w = md_put(w, end, 68, (cfg << 8) | (ins << 4) | rep, 0, 0, md8_mbps(6ull * j.per, te - t0));
                if (ins && rep == 1) {
                    for (uint32_t c = 0; c < 6; c++) for (uint32_t r = 0; r < 5; r++)
                        w = md_put(w, end, 67, (cfg << 8) | (c << 4) | r, j.ts[c][3 * r], j.ts[c][3 * r + 1], j.ts[c][3 * r + 2]);
                }
            }
        }
    }
    return w;
}

// (MDMERGE = 14): request-unit sweep. T = 1..6 chains (equal contiguous slices, concurrent), 36,864 B per descriptor as 64 x 576 B (mode 0, stock)
// 16 x 2,304 B (mode 5) or 4 x 9,216 B (mode 6) rows, destination stride = row + 64 B; plus the single 1-D chain (mode 1, T = 1).
// case 69: thr = mode << 8 | T << 4 | rep, val = aggregate MB/s (48 MiB per run).
MD_HOTZ
static uint32_t * md8_unit(struct htp_context * ctx, const struct htp_buf_desc * bufs, uint32_t n_bufs, uint32_t * w, uint32_t * end) {
    const uint32_t bi = md8_wbuf(ctx, bufs, n_bufs);
    if (!n_bufs || bufs[bi].size < 160ull * 1024 * 1024) return w;
    const uint64_t b0 = (bufs[bi].base + 4095) & ~4095ull; const uint64_t reg0 = b0 + (16u << 20);
    dma_queue * q = ctx->dma[0]; uint8_t * vt = ctx->vtcm_base;
    for (int k = 0; k < 16; k++) md8_stream(q, vt, b0, 32u << 20, 65536, 1, 16, 0);
    static const uint32_t modes[4] = { 0, 5, 6, 1 };
    for (uint32_t rep = 0; rep < 4; rep++) {
        for (uint32_t T = 1; T <= 6 && T <= ctx->n_threads; T++) {
            for (uint32_t mi = 0; mi < 4; mi++) {
                const uint32_t mode = modes[mi];
                struct md8_multi_job mj; memset(&mj, 0, sizeof(mj));
                mj.ctx = ctx; mj.src = reg0; mj.per = (48u << 20) / T; mj.B = 36864; mj.mode = mode; mj.depth = 16;
                const uint64_t t0 = md_ticks();
                work_queue_run(ctx->work_queue, md8_multi_fn, &mj, T);
                uint64_t te = t0; for (uint32_t i = 0; i < T; i++) if (mj.t_end[i] > te) te = mj.t_end[i];
                w = md_put(w, end, 69, (mode << 8) | (T << 4) | rep, 0, 0, md8_mbps((uint64_t) T * (mj.per / 36864 * 36864), te - t0));
            }
        }
    }
    return w;
}

#include "px2_bench.h"   // px2 bench (F: bound re-measurement; MDB8 + MDMERGE = px2 case group)
#include <stdlib.h>
#include "leaf_bench.h"  // cold-translation pre-walk bench (MDLEAF HTP_LEAF_BENCH)

uint32_t * md_vbench_run(struct htp_context * ctx, uint32_t * w, uint32_t * end);   // htp/kvl/kvl-bench.c

void md_bench_run(struct htp_context * ctx, const struct htp_buf_desc * bufs, uint32_t n_bufs, uint32_t * res, uint32_t max_words) {
    uint32_t * w = res + 1, * end = res + max_words;
    res[0] = 0;

    uint64_t vbany = 0; for (int k = 0; k < HTP_KVL_VBMASK_WORDS; k++) vbany |= ctx->md_vbmask[k];
    if (vbany) {   // KVL device variant bench (GGML_HEXAGON_MDVBENCH): replaces the other bench cases
        w = md_vbench_run(ctx, w, end - 160);   // below the DECT / TAIL / SPEC result words (the bench keeps its last 4 words for the overflow record 58)
        res[0] = (uint32_t) (w - res - 1);
        return;
    }

    // (HTP_MD3_MAP): startup address map (kept below the DECT / SPEC result words)
    if (ctx->md_fask_blocks & HTP_MD3_MAP) {
        uint32_t * wm = md8_map_run(ctx, bufs, n_bufs, w, res + HTP_MD_RES_WORDS - 42);
        if (wm) { w = wm; ctx->md_map_done = true; }
        if (!(ctx->md_flags & (HTP_MD_BENCH | HTP_MD_KBENCH))) {
            res[0] = (uint32_t) (w - res - 1);
            return;
        }
    }

    if (w + 4 <= end) { w[0] = (119u << 16); w[1] = ctx->md_ebv[1]; w[2] = ctx->md_ebv[2]; w[3] = ctx->md_flags; w += 4; res[0] = (uint32_t) (w - res - 1); }   // bench dispatch marker
    if (ctx->md_ebv[2] == 0x53434844u) {   // SCHEDTEST: schedule interpreter (md-sched.c)
        extern uint32_t * md_schedtest_run(struct htp_context * ctx, const struct htp_buf_desc * bufs, uint32_t n_bufs, uint32_t * w, uint32_t * end, uint32_t mode);
        extern uint32_t * md_gemvtest_run(struct htp_context * ctx, uint32_t * w, uint32_t * end);
        w = ctx->md_ebv[1] == 5 ? md_gemvtest_run(ctx, w, end - 160) : md_schedtest_run(ctx, bufs, n_bufs, w, end - 160, ctx->md_ebv[1] ? ctx->md_ebv[1] : 1);
        res[0] = (uint32_t) (w - res - 1);
        return;
    }

    if (ctx->md_ebv[2] == 0x48575354u) {   // HWTEST: hardware assumption microtests (hwtest.c)
        extern uint32_t * md_hwtest_run(struct htp_context * ctx, uint32_t * w, uint32_t * end);
        w = md_hwtest_run(ctx, w, end - 160);
        res[0] = (uint32_t) (w - res - 1);
        return;
    }

    if (ctx->md_ebv[2] == 0x484d5842u) {   // MDHMXBENCH: HMX GEMM and HVX dequant microbenchmarks (matmul-ops.c)
        extern uint32_t * md_hmxbench_run(struct htp_context * ctx, uint32_t * w, uint32_t * end);
        w = md_hmxbench_run(ctx, w, end - 160);
        res[0] = (uint32_t) (w - res - 1);
        return;
    }

    if (ctx->md_vbcfg & 0x20000) {   // MDEBOUND (after the startup map): DMA-only replay of one decode step
        extern uint32_t * md_ebound_run(struct htp_context * ctx, uint32_t * w, uint32_t * end);
        w = md_ebound_run(ctx, w, end - 160);
        res[0] = (uint32_t) (w - res - 1);
        return;
    }

    if (ctx->md_flags & HTP_MD_KBENCH) {
        w = md_kbench_run(ctx, w, end);
        if (!(ctx->md_flags & HTP_MD_BENCH)) {
            res[0] = (uint32_t) (w - res - 1);
            return;
        }
    }

    if (ctx->md_leaf & HTP_LEAF_BENCH) {
        w = leaf_bench(ctx, w, res + HTP_MD_RES_WORDS - 42);
        res[0] = (uint32_t) (w - res - 1);
        return;
    }

    // biggest mapped buffer as DDR source (read only)
    uint64_t src = 0, src_size = 0;
    for (uint32_t i = 0; i < n_bufs; i++) {
        if (bufs[i].size > src_size) { src_size = bufs[i].size; src = bufs[i].base; }
    }
    if (src_size < 96ull * 1024 * 1024 || ctx->n_threads < 2) {
        w = md_put(w, end, 99, ctx->n_threads, 0, (uint32_t) (src_size >> 20), 0);
        res[0] = (uint32_t) (w - res - 1);
        return;
    }
    if ((ctx->md_fask_blocks & HTP_MD3_B8) && ((ctx->md_fask_blocks & HTP_MD3_MERGE_M) >> HTP_MD3_MERGE_SH) == 14) {   // unit sweep
        w = md8_unit(ctx, bufs, n_bufs, w, res + HTP_MD_RES_WORDS - 42);
        res[0] = (uint32_t) (w - res - 1);
        return;
    }
    if ((ctx->md_fask_blocks & HTP_MD3_B8) && ((ctx->md_fask_blocks & HTP_MD3_MERGE_M) >> HTP_MD3_MERGE_SH) == 13) {   // timeline
        w = md8_tl(ctx, bufs, n_bufs, w, res + HTP_MD_RES_WORDS - 42);
        res[0] = (uint32_t) (w - res - 1);
        return;
    }
    if ((ctx->md_fask_blocks & HTP_MD3_B8) && ((ctx->md_fask_blocks & HTP_MD3_MERGE_M) >> HTP_MD3_MERGE_SH) == 12) {   // replay cases
        w = md8_sec2(ctx, bufs, n_bufs, w, res + HTP_MD_RES_WORDS - 42);
        res[0] = (uint32_t) (w - res - 1);
        return;
    }
    if ((ctx->md_fask_blocks & HTP_MD3_B8) && (ctx->md_fask_blocks & HTP_MD3_MERGE_M)) {   // px2: MERGE field = px2 case group
        w = px2_bench(ctx, bufs, n_bufs, w, res + HTP_MD_RES_WORDS - 42, (ctx->md_fask_blocks & HTP_MD3_MERGE_M) >> HTP_MD3_MERGE_SH);
        res[0] = (uint32_t) (w - res - 1);
        return;
    }
    if (ctx->md_fask_blocks & HTP_MD3_B8) {   // stream-cap cases instead of the cases
        w = md8_bench(ctx, bufs, n_bufs, w, res + HTP_MD_RES_WORDS - 42);
        res[0] = (uint32_t) (w - res - 1);
        return;
    }
    src = (src + 4095) & ~4095ull;
    uint8_t * vtcm = ctx->vtcm_base;
    const uint32_t vtcm_total = (uint32_t) ctx->vtcm_size_total;
    const uint32_t NT = ctx->n_threads;

    // case 1: streaming bandwidth (MB/s), 64 MiB total per case
    static const uint32_t descs[] = { 4608, 18432, 36864, 73728 };
    struct md_stream_job j;
    for (uint32_t two_d = 1; two_d <= 1; two_d++) {
        for (uint32_t di = 0; di < sizeof(descs) / sizeof(descs[0]); di++) {
            for (uint32_t T = 1; T <= NT; T++) {
                memset(&j, 0, sizeof(j));
                j.ctx = ctx; j.T = T; j.desc_bytes = descs[di]; j.two_d = two_d;
                const uint32_t slot = two_d ? descs[di] / 576 * 640 : descs[di];
                j.vtcm_per_thread = (vtcm_total / NT) & ~127u;
                j.depth = j.vtcm_per_thread / slot; if (j.depth > 16) j.depth = 16;
                j.n_desc = (64u * 1024 * 1024 / T) / descs[di];
                j.src_per_thread = j.n_desc * descs[di];
                j.src_base = src; j.vtcm = vtcm;
                uint64_t t0 = md_ticks();
                work_queue_run(ctx->work_queue, md_stream_fn, &j, T);
                uint64_t t1 = md_ticks();
                const uint64_t bytes = (uint64_t) j.n_desc * descs[di] * T;
                const uint32_t mbps = (uint32_t) (bytes * 19200ull / ((t1 - t0) * 1000ull)); // bytes/us = MB/s
                w = md_put(w, end, 1, T, j.depth, descs[di], mbps);
            }
        }
    }
    // case 2: contiguous 1D descriptors, 18 / 36 KiB (one tile-row of K = 1024 / 2048 without the VTCM padding)
    // 64 KiB and 256 KiB, T = 1 and NT
    static const uint32_t descs1[] = { 18432, 36864, 65536, 262144 };
    for (uint32_t di = 0; di < 4; di++) {
        for (uint32_t T = 1; T <= NT; T += (NT - 1)) {
            memset(&j, 0, sizeof(j));
            j.ctx = ctx; j.T = T; j.desc_bytes = descs1[di]; j.two_d = 0;
            j.vtcm_per_thread = (vtcm_total / NT) & ~127u;
            j.depth = j.vtcm_per_thread / descs1[di]; if (j.depth > 16) j.depth = 16;
            j.n_desc = (64u * 1024 * 1024 / T) / descs1[di];
            j.src_per_thread = j.n_desc * descs1[di];
            j.src_base = src; j.vtcm = vtcm;
            uint64_t t0 = md_ticks();
            work_queue_run(ctx->work_queue, md_stream_fn, &j, T);
            uint64_t t1 = md_ticks();
            const uint64_t bytes = (uint64_t) j.n_desc * descs1[di] * T;
            w = md_put(w, end, 2, T, j.depth, descs1[di], (uint32_t) (bytes * 19200ull / ((t1 - t0) * 1000ull)));
        }
    }

    // case 6: interleaved descriptors (all threads stream one region), tiled; var = depth
    // case 7: contiguous partitions, depth sweep; case 8: interleaved, depth sweep
    {
        static const uint32_t d6[] = { 18432, 36864, 55296 };
        for (uint32_t cs = 6; cs <= 8; cs++) {
            for (uint32_t di = 0; di < (cs == 6 ? 3u : 1u); di++) {
                for (uint32_t T = 1; T <= NT; T++) {
                    for (uint32_t depth = (cs == 6 ? 16 : 2); depth <= 16; depth *= 2) {
                        if (cs != 6 && T != 1 && T != NT && T != 3) continue;
                        memset(&j, 0, sizeof(j));
                        j.ctx = ctx; j.T = T; j.desc_bytes = d6[di]; j.two_d = 1; j.interleave = (cs != 7);
                        const uint32_t slot = d6[di] / 576 * 640;
                        j.vtcm_per_thread = (vtcm_total / NT) & ~127u;
                        j.depth = j.vtcm_per_thread / slot; if (j.depth > depth) j.depth = depth;
                        j.n_desc = (64u * 1024 * 1024 / T) / d6[di];
                        j.src_per_thread = j.n_desc * d6[di];
                        j.src_base = src; j.vtcm = vtcm;
                        uint64_t t0 = md_ticks();
                        work_queue_run(ctx->work_queue, md_stream_fn, &j, T);
                        uint64_t t1 = md_ticks();
                        const uint64_t bytes = (uint64_t) j.n_desc * d6[di] * T;
                        w = md_put(w, end, cs, T, j.depth, d6[di], (uint32_t) (bytes * 19200ull / ((t1 - t0) * 1000ull)));
                    }
                }
            }
        }
    }

    // case 3: same-chain ordering on thread 0 (main thread): big 1 MiB then small 4 KiB; ns until each completes
    {
        dma_queue * q = ctx->dma[0];
        dma_ring * r = q->ring0;
        for (int rep = 0; rep < 2; rep++) {
            volatile dma_descriptor_2d * db = &r->desc[r->push_idx];
            uint64_t t0 = md_ticks();
            dma_queue_push(q, dma_make_data(vtcm, src + 16 * 1024 * 1024 + rep * (2 << 20)), 1 << 20, 1 << 20, 1 << 20, 1);
            volatile dma_descriptor_2d * ds = &r->desc[r->push_idx];
            dma_queue_push(q, dma_make_data(vtcm + 1536 * 1024, src + 40 * 1024 * 1024 + rep * 4096), 4096, 4096, 4096, 1);
            uint32_t first = 0;
            uint64_t ts = 0, tb = 0;
            while (!ts || !tb) {
                if (!ts && ds->done) { ts = md_ticks(); if (!tb) first = 1; }
                if (!tb && db->done) { tb = md_ticks(); }
            }
            dma_queue_pop(q); dma_queue_pop(q);
            w = md_put(w, end, 3, 1, rep * 10 + first, 1 << 20, md_ticks_to_ns(tb - t0));
            w = md_put(w, end, 3, 1, rep * 10 + 2 + first, 4096, md_ticks_to_ns(ts - t0));
        }
        // small alone latency (avg of 32)
        uint64_t acc = 0;
        for (int k = 0; k < 32; k++) {
            uint64_t t0 = md_ticks();
            dma_queue_push(q, dma_make_data(vtcm, src + 48 * 1024 * 1024 + k * 4096), 4096, 4096, 4096, 1);
            dma_queue_pop(q);
            acc += md_ticks() - t0;
        }
        w = md_put(w, end, 3, 1, 5, 4096, md_ticks_to_ns(acc / 32));
        // tiled 18 KiB alone latency (avg of 32)
        acc = 0;
        for (int k = 0; k < 32; k++) {
            uint64_t t0 = md_ticks();
            dma_queue_push(q, dma_make_data(vtcm, src + 52 * 1024 * 1024 + k * 18432), 640, 576, 576, 32);
            dma_queue_pop(q);
            acc += md_ticks() - t0;
        }
        w = md_put(w, end, 3, 1, 6, 18432, md_ticks_to_ns(acc / 32));
    }

    // case 4: cross-thread done-bit visibility: thread 1 issues 1 MiB, thread 0 polls the descriptor
    {
        struct md_xthread_job x;
        memset(&x, 0, sizeof(x));
        x.ctx = ctx; x.src = src; x.vtcm = vtcm;
        atomic_store(&x.stage, 0);
        work_queue_run(ctx->work_queue, md_xthread_fn, &x, 2);
        w = md_put(w, end, 4, 2, x.seen, 1 << 20, md_ticks_to_ns(x.t_done1 - x.t_push));
        w = md_put(w, end, 4, 2, 10 + x.seen, 1 << 20, x.seen ? md_ticks_to_ns(x.t_seen0 - x.t_push) : 0);
    }

    // case 5: thread-0 4 KiB latency while threads 1..NT-1 stream 64 KiB descriptors (avg ns)
    {
        struct md_xthread_job x;
        memset(&x, 0, sizeof(x));
        x.ctx = ctx; x.src = src; x.vtcm = vtcm + 7 * 1024 * 1024 + 512 * 1024;
        x.stream_bytes = 4 * 1024 * 1024; x.n_small = 64;
        // stream dst must not overlap the small dst: streams use vtcm + i MiB (i = 1..5), small uses the 7.5 MiB slot
        x.vtcm = vtcm; // stream base
        struct md_xthread_job * px = &x;
        // small dst: reuse the stream base of thread 0 (slot 0..1 MiB is unused by the streams)
        work_queue_run(ctx->work_queue, md_contend_fn, px, NT);
        w = md_put(w, end, 5, NT, 0, 4096, md_ticks_to_ns(x.small_ticks / x.n_small));
    }

    res[0] = (uint32_t) (w - res - 1);
}

// ---------------------------------------------------------------------------------------------------------------
// Cross-op weight streaming agent (GGML_HEXAGON_XPREFETCH=1)
// ---------------------------------------------------------------------------------------------------------------

#include <stdlib.h>
#include "matmul-ops.h"

static struct htp_thread_trace md_null_trace; // max_events = 0: the agent ring's automatic trace events are dropped

MD_HOTZ
int md_pf_init(struct htp_context * ctx) {
    if (ctx->pf) return 0;
    struct md_pf_state * pf = memalign(128, sizeof(struct md_pf_state));
    if (!pf) return -1;
    memset(pf, 0, sizeof(*pf));
    void * qmem = memalign(dma_queue_alignof(), dma_queue_sizeof(MD_PF_TMAX));   // one descriptor per record at most
    if (!qmem) { free(pf); return -1; }
    memset(&md_null_trace, 0, sizeof(md_null_trace));
    pf->aq = dma_queue_init(qmem, MD_PF_TMAX, &md_null_trace);
    void * kmem = memalign(dma_queue_alignof(), dma_queue_sizeof(64));
    if (!kmem) { free(qmem); free(pf); return -1; }
    pf->kq = dma_queue_init(kmem, 64, &md_null_trace);
    void * lmem = memalign(dma_queue_alignof(), dma_queue_sizeof(64));
    if (!lmem) { free(kmem); free(qmem); free(pf); return -1; }
    pf->lq = dma_queue_init(lmem, 64, &md_null_trace);
    for (uint32_t t = 0; t < HTP_MAX_NTHREADS; t++) {   // current-row write rings (one per worker, on that worker's HW chain)
        void * cm = memalign(dma_queue_alignof(), dma_queue_sizeof(16));
        if (!cm) { free(lmem); free(kmem); free(qmem); free(pf); return -1; }
        pf->cq[t] = dma_queue_init(cm, 16, &md_null_trace);
    }
    for (uint32_t i = 0; i < MD_PF_TMAX; i++) atomic_init(&pf->rec[i].seq, 0xffffffffu);
    for (uint32_t i = 0; i < HTP_RING_MAXW; i++) atomic_init(&pf->kvw_slot[i].seq, 0xffffffffu);
    ctx->pf = pf;
    return 0;
}

MD_HOTZ
static bool md_pf_plan_op(struct md_pf_plan * p, const struct htp_op_desc * op, const struct htp_tensor * tens, uint32_t max_units, bool t1d,
                          bool pair) {
    if (op->opcode != HTP_OP_MUL_MAT && op->opcode != HTP_OP_MUL_MAT_ADD && op->opcode != HTP_OP_MUL_MAT_NX) return false;
    const struct htp_mm_kernel_params * kp = (const struct htp_mm_kernel_params *) op->kernel_params;
    if (kp->n_hmx) return false;
    if (kp->kernel_type != HTP_MM_KERNEL_HVX_QUANT_ROW && kp->kernel_type != HTP_MM_KERNEL_HVX_QUANT_BLOCK) return false;
    const bool nx = op->opcode == HTP_OP_MUL_MAT_NX;
    const uint32_t n_w = nx ? kp->n_weights : 1;
    if (n_w == 0 || n_w > MD_PF_MAX_W || n_w >= HTP_OP_MAX_INPUTS) return false;
    if (op->src[n_w] == 0xffff) return false;
    const struct htp_tensor * act = &tens[op->src[n_w]];
    if (act->type != HTP_TYPE_F32) return false;
    if ((uint64_t) act->ne[1] * act->ne[2] * act->ne[3] != 1) return false;
    if (act->ne[0] % 32 || act->ne[0] == 0) return false;
    uint32_t n_tiles = 0, n_split = 0;
    for (uint32_t w = 0; w < n_w; w++) {
        if (op->src[w] == 0xffff) return false;
        if (tens[op->src[w]].flags & HTP_TENSOR_MD_SPLIT) n_split++;   // (MDSPLIT)
        if (op->dst[nx ? w : 0] == 0xffff) return false;
        const struct htp_tensor * W = &tens[op->src[w]];
        if (W->type != HTP_TYPE_Q4_0) return false;
        if (W->ne[0] != act->ne[0] || W->ne[2] != 1 || W->ne[3] != 1 || W->ne[1] == 0) return false;
        if ((W->data >> 32) != 0) return false;
        p->n_ct[w]   = (W->ne[1] + 31) / 32;
        p->w_data[w] = W->data;
        n_tiles     += p->n_ct[w];
    }
    // (MDSPLIT): all weights of the op split, n_k even (128-B aligned scale pairs), no pair consumers; else not planned
    if (n_split && (n_split != n_w || (act->ne[0] / 32) % 2 || pair)) return false;
    p->n_w               = n_w;
    p->n_tiles           = n_tiles;
    p->n_k_tiles         = act->ne[0] / 32;
    p->tile_size         = HTP_MM_WEIGHT_TILE_SIZE_Q4_0;
    p->layout            = n_split ? 2 : (t1d ? 1 : 0);
    // (HTP_MD2_T1D): tiles stay packed in VTCM (576-byte stride) so a tile-row is one contiguous 1D descriptor
    // (MDSPLIT): the split tile-row is also one contiguous 1D descriptor (quants, then scales; all 128-B aligned)
    p->aligned_tile_size = p->layout ? HTP_MM_WEIGHT_TILE_SIZE_Q4_0 : hex_align_up(HTP_MM_WEIGHT_TILE_SIZE_Q4_0, 128);
    p->units             = (p->n_k_tiles * p->aligned_tile_size + MD_PF_UNIT - 1) / MD_PF_UNIT;
    if (p->units * 4 > max_units) return false;
    return true;
}

// schedule interpreter test (md-sched.c): the first planned GEMV of the first batch with a split-layout Q4_0 weight and K = 32 * want_nk (the tile rows to stream)
bool md_sched_find_gemv(struct htp_context * ctx, uint32_t want_nk, uint64_t * wdata, uint32_t * nk, uint32_t * nct, uint32_t * layout) {
    for (uint32_t i = 0; i < ctx->md_eb_nops; i++) {
        struct md_pf_plan p;
        memset(&p, 0, sizeof(p));
        if (!md_pf_plan_op(&p, &ctx->md_eb_ops[i], ctx->md_eb_tens, 1u << 20, false, false)) continue;
        if (p.n_w != 1 || p.layout != 2 || p.n_k_tiles != want_nk) continue;
        *wdata = p.w_data[0]; *nk = p.n_k_tiles; *nct = p.n_ct[0]; *layout = p.layout;
        return true;
    }
    return false;
}

// (HTP_MD2_KVS): a decode FA whose F16 K/V views (all heads contiguous per position, FASH layout) become records of the
// agent stream: K0, V0, K1, V1, ... (64 positions per block, one 1-D descriptor each). The rows that SET_ROWS ops of the batch
// write into the views are re-read by the FA after the block landed (it->sr_*).
#define MD_KVS_BLOCK 64
MD_HOTZ
static bool md_pf_plan_kv(struct md_pf_state * pf, struct md_pf_plan * p, const struct htp_op_desc * o, const struct htp_tensor * tens,
                          const uint16_t * sr_ops, uint32_t n_srops, const struct htp_op_desc * ops, uint32_t max_units) {
    if (o->opcode != HTP_OP_FLASH_ATTN_EXT || pf->n_kvs >= MD_KV_MAX) return false;
    if (o->src[0] == 0xffff || o->src[1] == 0xffff || o->src[2] == 0xffff) return false;
    const struct htp_tensor * q = &tens[o->src[0]];
    const struct htp_tensor * k = &tens[o->src[1]];
    const struct htp_tensor * v = &tens[o->src[2]];
    if (q->ne[1] != 1 || q->ne[3] != 1 || k->type != HTP_TYPE_F16 || v->type != HTP_TYPE_F16) return false;
    if (k->ne[3] != 1 || v->ne[3] != 1 || k->ne[1] != v->ne[1] || k->ne[2] != v->ne[2] || k->ne[1] == 0) return false;
    if (k->nb[2] != k->ne[0] * 2 || k->nb[1] != k->nb[2] * k->ne[2] || v->nb[2] != v->ne[0] * 2 || v->nb[1] != v->nb[2] * v->ne[2]) return false;
    if (k->nb[1] != v->nb[1] || (k->nb[1] % 128) || (k->nb[2] % 128)) return false;
    if ((k->data >> 32) || (v->data >> 32)) return false;
    const uint32_t nb = (k->ne[1] + MD_KVS_BLOCK - 1) / MD_KVS_BLOCK;
    if (nb > MD_KVS_MAX_BLOCKS) { if (!pf->kvs_blocks_over) pf->kvs_blocks_over = nb; return false; }
    struct md_kv_item * it = &pf->kvs[pf->n_kvs];
    it->fa_op = 0; it->k_src = k->data; it->v_src = v->data;
    it->k_bytes = k->ne[1] * k->nb[1]; it->v_bytes = v->ne[1] * v->nb[1]; it->n_sr = 0;
    for (uint32_t jj = 0; jj < n_srops; jj++) {
        const uint32_t j = sr_ops[jj];
        if (ops[j].dst[0] == 0xffff || ops[j].src[0] == 0xffff || ops[j].src[1] == 0xffff) return false;
        const struct htp_tensor * d = &tens[ops[j].dst[0]];
        const uint64_t d0 = d->data, d1 = d->data + d->size;
        const bool hit_k = d0 < it->k_src + it->k_bytes && it->k_src < d1;
        const bool hit_v = d0 < it->v_src + it->v_bytes && it->v_src < d1;
        if (!hit_k && !hit_v) continue;
        const struct htp_tensor * s0 = &tens[ops[j].src[0]];
        const struct htp_tensor * s1 = &tens[ops[j].src[1]];
        if (it->n_sr >= MD_KV_MAX_SR || (uint64_t) s0->ne[1] * s0->ne[2] * s0->ne[3] > 8 ||
            (s1->type != HTP_TYPE_I32 && s1->type != HTP_TYPE_I64) || !s1->ne[1] || !s1->ne[2]) return false;
        it->sr_i0[it->n_sr] = (uint16_t) (s0 - tens); it->sr_i1[it->n_sr] = (uint16_t) (s1 - tens); it->sr_id[it->n_sr] = (uint16_t) (d - tens); it->n_sr++;
    }
    memset(p, 0, sizeof(*p));
    p->kind = 1; p->layout = 3; p->n_w = 1;
    p->n_ct[0] = 2 * nb; p->n_tiles = 2 * nb;
    p->kv_nb1 = k->nb[1]; p->kv_rows = k->ne[1];
    p->kv_src[0] = k->data; p->kv_src[1] = v->data;
    if (pf->kts_delta) {   // the same block ranges of the tile-layout shadow (DMA only; rule zero)
        p->kv_src[0] = pf->kts_vonly ? k->data : (uint64_t) ((int64_t) k->data + pf->kts_delta); p->kv_src[1] = (uint64_t) ((int64_t) v->data + pf->kts_delta);   // KTSV: K stays row-major
        if ((p->kv_src[0] >> 32) || (p->kv_src[1] >> 32)) return false;
    }
    p->n_k_tiles = 1; p->tile_size = MD_KVS_BLOCK * k->nb[1]; p->aligned_tile_size = p->tile_size;
    p->units = (p->tile_size + MD_PF_UNIT - 1) / MD_PF_UNIT;
    if (p->units * 4 > max_units) return false;
    p->kvs = pf->n_kvs++;
    return true;
}

// (HTP_F2_GDNREC): the delta state of a decode GATED_DELTA_NET with an in-place state row (src6 = state cache
// [S*S*H, n_cells] F32, src7 = rs_s_copy, md-gdn.h bit 4) becomes H records of the agent stream (record h = head h of the source
// cell row, S*S*4 bytes, one 1-D descriptor), placed at the op's position in the stream. The row index is read from rs_s_copy at
// batch begin (md_pf_gdn_refresh); the op compares it with its own read and falls back to its own DMA path when they differ.
// No op of the batch before the GDN op may write into the state row (checked here), so the agent may fetch it any time before.
MD_HOTZ
static bool md_pf_plan_gdn(struct md_pf_plan * p, const struct htp_op_desc * ops, uint32_t i, const struct htp_tensor * tens,
                           uint32_t max_units) {
    const struct htp_op_desc * o = &ops[i];
    for (int k = 0; k < 8; k++) if (o->src[k] == 0xffff) return false;
    const struct htp_tensor * sh = (o->src[8] != 0xffff) ? &tens[o->src[8]] : NULL;   // Q35IDLE RSPP shadow
    const struct htp_tensor * v = &tens[o->src[2]];
    const struct htp_tensor * st = &tens[o->src[5]];
    const struct htp_tensor * c = &tens[o->src[6]];
    const struct htp_tensor * x = &tens[o->src[7]];
    const uint32_t S = v->ne[0], H = v->ne[1];
    if (v->ne[2] != 1 || v->ne[3] != 1 || S == 0 || H == 0 || H > 64 || c->type != HTP_TYPE_F32 || x->type != HTP_TYPE_I32) return false;
    if (st->ne[0] != S || st->ne[1] != S || st->ne[2] != H || c->ne[0] != S * S * H || c->nb[1] != st->nb[3] || (c->data >> 32)) return false;
    const uint32_t rb = S * S * 4;
    if (rb % 128) return false;
    const uint64_t c0 = c->data, c1 = c->data + (uint64_t) c->nb[1] * c->ne[1];
    const uint64_t crb = (uint64_t) c->ne[0] * 4;   // bytes of each cell row this op reads (< nb[1]: GDNHG head-group view)
    for (uint32_t j = 0; j < i; j++) {   // nothing before the op writes into the state cache
        for (int d = 0; d < HTP_OP_MAX_OUTPUTS; d++) {
            if (ops[j].dst[d] == 0xffff) continue;
            const struct htp_tensor * t = &tens[ops[j].dst[d]];
            if (!(t->data < c1 && c0 < t->data + t->size)) continue;
            if (crb >= c->nb[1]) return false;
            // GDNHG (GGML_HEXAGON_MDGDNHG): the op reads the head range [c0 + r nb1, + crb) of every cell row r only; the other
            // head groups' write-backs into the same rows do not touch it
            const uint64_t a = t->data, b = t->data + t->size;
            for (uint64_t r = a > c0 ? (a - c0) / c->nb[1] : 0; r < c->ne[1] && c0 + r * c->nb[1] < b; r++) {
                const uint64_t r0 = c0 + r * c->nb[1];
                if (a < r0 + crb && r0 < b) return false;
            }
        }
    }
    memset(p, 0, sizeof(*p));
    p->kind = 2; p->layout = 4; p->n_w = 1;
    p->n_ct[0] = H; p->n_tiles = H;
    p->n_k_tiles = 1; p->tile_size = rb; p->aligned_tile_size = rb;
    p->units = rb / MD_PF_UNIT;
    if (p->units * 4 > max_units) return false;
    p->gdn_cache = c->data; p->gdn_nb1 = c->nb[1]; p->gdn_sidx = x->data;
    p->kv_src[0] = c->data;   // row 0 until md_pf_gdn_refresh
    p->gdn_shadow = (sh && sh->size == c->size && !(sh->data >> 32)) ? sh->data : 0;
    p->kv_src[1] = p->gdn_shadow ? p->gdn_shadow : c->data;
    return true;
}

// source row of every GDN record plan from the current rs_s_copy value (plans are reused across batches)
MD_HOTZ
static void md_pf_gdn_refresh(struct md_pf_state * pf) {
    // one cache invalidate of the address range that holds every GDN layer's state index (the host writes them before the batch)
    // instead of one QuRT call per layer (24-32 calls, the 'plan' part of the prologue); the same lines are invalidated, so the same values are read
    uintptr_t lo = ~(uintptr_t) 0, hi = 0;
    for (uint32_t k = 0; k < pf->n_plan; k++) if (pf->plan[k].kind == 2) { const uintptr_t a = (uintptr_t) pf->plan[k].gdn_sidx; if (a < lo) lo = a; if (a + 4 > hi) hi = a + 4; }
    const bool one = hi > lo && hi - lo <= 16384;
    if (one) qurt_mem_cache_clean((qurt_addr_t) (lo & ~127u), (uint32_t) (((hi + 127u) & ~(uintptr_t) 127u) - (lo & ~(uintptr_t) 127u)), QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    for (uint32_t k = 0; k < pf->n_plan; k++) {
        struct md_pf_plan * p = &pf->plan[k];
        if (p->kind != 2) continue;
        const uintptr_t a = (uintptr_t) p->gdn_sidx;
        if (!one) qurt_mem_cache_clean((qurt_addr_t) (a & ~127u), 128, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
        const int32_t r = *(const volatile int32_t *) a;
        p->kv_src[0] = p->gdn_cache + (uint64_t) (r < 0 ? 0 : (uint32_t) r) * p->gdn_nb1;
        p->kv_src[1] = p->gdn_shadow ? p->gdn_shadow + (p->kv_src[0] - p->gdn_cache) : p->kv_src[0];   // Q35IDLE RSPP
    }
}

// OPLED tables (md_oled_*: memdec.h). Agent side by step parity: first issue, last completion (qtimer low 32), bytes, chain-busy ticks
volatile uint32_t md_oled_on;
uint32_t md_oled_step;
uint32_t md_oled_w[MD_OLED_N], md_oled_wm[MD_OLED_N];
volatile uint32_t md_oled_mtid;
uint32_t md_oled_sf[2][MD_OLED_N], md_oled_sl[2][MD_OLED_N], md_oled_sb[2][MD_OLED_N], md_oled_sy[2][MD_OLED_N];
uint32_t md_sm_t[MD_OLED_N][MD_SM_NC], md_sm_n[MD_OLED_N][MD_SM_NC], md_sm_ct[MD_OLED_N];   // SMAP
volatile uint32_t md_sm_batches;
struct md_bt_ent * md_bt; volatile uint32_t md_bt_en, md_bt_on, md_bt_n; uint32_t md_bt_per, md_bt_lt, md_bt_lk; uint64_t md_bt_t0, md_bt_iss, md_bt_ret;   // (GGML_HEXAGON_MDBUFTRACE)
uint64_t md_pfb_t[8];   // (MDDECT): qtimer stamps inside md_pf_batch_begin (records 197 / 198): entry, after the continuation checks, after the reserve layout, after the plan reuse, after the state refresh, after the record reset, after the step bind
static bool md_fuse_ok_plan(struct htp_context * ctx, const struct htp_op_desc * ops, const struct htp_tensor * tens, uint32_t i, uint32_t n_ops);
MD_HOTZ
void md_pf_batch_begin(struct htp_context * ctx, const struct htp_op_desc * ops, uint32_t n_ops, const struct htp_tensor * tens) {
    md_oled_on = (ctx->md_ebv[3] & 0x00004000u) && ctx->md_decode && ctx->pf && !ctx->md_ebv[2];   // OPLED (decode batches of the stream engine)
    if (md_oled_on) md_oled_step++;
    if (ctx->pf) { ctx->pf->kts_delta = ((ctx->md_tail2 & (HTP_T2_FAKTS | HTP_T2_FAKTSV)) && ctx->md_kvt_cbase && ctx->md_decode) ? ctx->md_kvt_delta : 0; ctx->pf->kts_vonly = (ctx->md_tail2 & HTP_T2_FAKTSV) ? 1u : 0u; }   // KTSV
    struct md_pf_state * pf = ctx->pf;
    const bool pfb_dq = (ctx->md_flags2 & HTP_MD2_DECT) != 0;
#define MD_PFB(i) do { if (pfb_dq) md_pfb_t[i] = HAP_perf_get_qtimer_count(); } while (0)
    MD_PFB(0);
    // the resident static area keeps its rows only while every batch carves it at the same place; any batch that returns before the layout below (or lays out
    // another one) may use that VTCM, so the content key is cleared here and kept only by a layout with the same area (the next fresh stream start reloads otherwise)
    const uint32_t sd_keep = md_sd_static_valid;
    md_sd_static_valid = 0;
    if (!pf) return;
    pf->bind_tens = (struct htp_tensor *) tens;   // 1.4: md_zero_unwritten reads the SET_ROWS index of this batch
    pf->bind_ops = ops; pf->bind_nops = n_ops;
    if (__builtin_expect(md_ss.live, 0)) {   // a continued stream (xcont): which kind of batch follows?
        // the same batch under a new host id (graph generation after the first decode step) continues the stream: the id is adopted by content (md_q_adopt), and the
        // plan cache keeps its plans (same batch); a batch of another content still releases below
        if (md_ss.q && pf->plan_ok && pf->plan_n_ops == n_ops && md_q_adopt(ctx, ops, n_ops, tens)) pf->plan_id = ctx->md_plan_id;
        bool has_mm = false;
        for (uint32_t i = 0; i < n_ops && !has_mm; i++) has_mm = ops[i].opcode == HTP_OP_MUL_MAT || ops[i].opcode == HTP_OP_MUL_MAT_NX;
        // a batch without any MUL_MAT (declared decode kind, e.g. a small graph between steps) does not touch the stream. A batch with MUL_MATs continues the stream
        // only when it is the declared decode step of the same host batch id (md_ss_can_continue); anything else (prefill, a decode step of another host batch id: the
        // first steps before the host saves the graph, a new graph) releases the stream explicitly (counted and reported as `explicit releases`), never silently
        if (md_ss.q ? (!md_q_batch_neutral(ops, n_ops) && !md_ss_can_continue(ctx)) : (has_mm && !md_ss_can_continue(ctx))) md_ss_drop(ctx);   // Qwen3.5: any batch that touches the state buffers or the ring releases the stream
    }
    MD_PFB(1);
    atomic_store_explicit(&pf->active, 0, memory_order_relaxed);
    if ((ctx->md_ebv[3] & (1u << 30)) && n_ops > 50) {   // MDDREPLAY=<k>: capture the agent's descriptor stream of the k-th decode batch (run with MDXCONT=0 MDSPEC=0: one step = one batch)
        static uint32_t dec_cnt = 0;
        if (++dec_cnt == ((ctx->md_ebv[3] >> 20) & 0x3ffu)) { md_dcap_n = 0; md_dcap_state = 1; }
    }
    pf->kvs_ring = pf->kvs_fail = 0;   // debug
    pf->arena = NULL; pf->arena_bytes = 0;   // set below when the decode step carves it
    pf->sd_tag[0] = pf->sd_tag[1] = 0;   // smalldma (SDSH)
    if (pf->handover) {
        // (HTP_MD2_XCONT): the paused agent holds tiles of the next step of the last batch; keep them only if this is
        // that same batch again (same plan, same reserved region and flags)
        const bool same = (ctx->md_flags & HTP_MD_XPF) && ctx->pf_base && (ctx->md_flags & HTP_MD_SAMEBATCH) && pf->plan_ok &&
                          pf->plan_n_ops == n_ops && ctx->md_plan_id != 0 && pf->plan_id == ctx->md_plan_id &&
                          (ctx->md_flags2 & HTP_MD2_XCONT) && ctx->pf_size == pf->hand_pf_size && ctx->md_flags == pf->hand_flags;
        if (!same) md_pf_cont_drain(ctx);
    }
    if (!(ctx->md_flags & HTP_MD_XPF)) return;   // streaming not requested: stock path by plan
    if (!ctx->pf_base || ctx->n_threads < 3) {   // strict (stream.sched): a plan that cannot stream dies with a reason
        if (ctx->md_flags & HTP_MD_XPF) md_pf_fail(pf, 120, (ctx->md_flags & HTP_MD_XPF ? 1u : 0u) | (ctx->pf_base ? 2u : 0u) | (ctx->n_threads << 8));
        return;
    }
    if (n_ops > MD_PF_MAX_OPS) return;   // oversized graph: declared non-stream batch kind

    // (HTP_MD_SAMEBATCH): identical batch (host reused its op batch): keep the plan, reset the dynamic state
    const bool reuse = (ctx->md_flags & HTP_MD_SAMEBATCH) && pf->plan_ok && pf->plan_n_ops == n_ops &&
                       ctx->md_plan_id != 0 && pf->plan_id == ctx->md_plan_id;
    if (!reuse) pf->plan_ok = false;

    // sync points / multi-device ops: no plan
    for (uint32_t i = 0; i < n_ops && !reuse; i++) {
        const uint32_t oc = ops[i].opcode;
        if (oc == HTP_OP_MDEV_GROUP || oc == HTP_OP_FENCE || oc == HTP_OP_ALLREDUCE || oc == HTP_OP_ALLREDUCE_ADD) return;
    }

    const uint32_t scratch = MD_PF_SCRATCH;
    const uint32_t act_area = (ctx->md_flags & HTP_MD_FASTK) ? ((ctx->md_f2 & HTP_F2_ACTHUGE) ? MD_PF_ACT_HUGE :
                              (ctx->md_f2 & HTP_F2_ACTBIG) ? MD_PF_ACT_BIG : MD_PF_ACT_BYTES) : 0;
    // Q35IDLE (HTP_IDLE_KVHALF): K/V area for n_kv <= 256 with 1 KiB rows (Qwen3.5: 2 K/V heads x 256 x F16) instead of 2 KiB rows
    const uint32_t kv_area  = ((ctx->md_flags & HTP_MD_KVPF) && (ctx->md_flags & HTP_MD_FASHARED))
                              ? ((ctx->md_idle & HTP_IDLE_KVHALF) ? MD_PF_KV_HALF : MD_PF_KV_BYTES) : 0;
    pf->kv_cap     = kv_area;
    const uint32_t fuse_area = (ctx->md_flags & HTP_MD_FUSE) ? ((ctx->md_f2 & HTP_F2_ACTHUGE) ? MD_PF_FUSE_HUGE : MD_PF_FUSE_BYTES) : 0;   // Q35BIG
    // (HTP_RING_*): K/V window at the end of the reserved region (needs the KVS conditions; the ring shrinks by it)
    const uint32_t kvw_w = ((ctx->md_flags2 & HTP_MD2_KVS) && (ctx->md_flags & HTP_MD_XPF_DED) && (ctx->md_flags & HTP_MD_FASHARED) &&
                            !kv_area && !(ctx->md_flags2 & HTP_MD2_FAKV)) ? HTP_RING_W(ctx->md_ring) : 0;
    const uint32_t kvw_area = kvw_w * HTP_RING_SLOT;
    const uint32_t lf_area  = (ctx->md_leaf & HTP_LEAF_ON) ? HTP_LEAF_SINK : 0;   // probe sink
    // the stream engine with the armed step (step.varm without stream.sched) carves the private input slots too: vtcm.islot when the plan states it, else 16 KiB (2 x 8 KiB)
    const uint32_t is_area  = !(ctx->md_tail & HTP_TAIL_STEP) ? ((ctx->md_tail & HTP_TAIL_VARM) ? (ctx->md_islot ? ctx->md_islot : 16384u) : 0u) : !(ctx->md_tail & HTP_TAIL_STEPQ) ? STEP_ISLOT_BYTES   // private input slots I[0], I[1] (VTCM, below the ring's neighbours; the generator took them from the ring)
                              : (ctx->md_decode ? ctx->md_islot : 0u);   // Qwen3.5 step plans state them (vtcm.islot, only with step.varm; the generator took them from the ring)
    const uint32_t ar_area  = (ctx->md_decode && ((ctx->md_tail & HTP_TAIL_STEP) || (ctx->md_flags & HTP_MD_XPF_DED))) ? ctx->md_arena : 0;   // also on the stream engine (rule zero for the step-internal values) // VA: arena of the step-internal intermediates (the generator took it from the ring: vtcm.arena)
    const uint32_t cw_area  = (ctx->md_decode && (ctx->md_tail & HTP_TAIL_STEP)) ? ctx->md_cwb : 0;     // option 2: persistent conv windows (vtcm.conv_wb; the generator took them from the ring)
    const uint32_t rb_area  = (ctx->md_decode && (ctx->md_tail & HTP_TAIL_STEP)) ? ctx->md_grb : 0;     // option 4: GDN record double buffer right behind the ring (vtcm.gdn_rec_buf; record items address it ring-relative)
#ifndef STEP_CUR_BYTES
#define STEP_CUR_BYTES 0   // tables generated before the key existed carry no current-row area: a FACUR plan on them dies at the FA setup (reason 36), never reads DDR
#endif
    const uint32_t cu_area = !(ctx->md_decode && !(ctx->md_tail & HTP_TAIL_STEPQ) && (ctx->md_tail2 & HTP_T2_FACUR)) ? 0 : (ctx->md_tail & HTP_TAIL_STEP) ? STEP_CUR_BYTES : 3 * MD_CUR_ROW;   // 1.1; FK: the stream engine (no step.tail step) carves K slot, V slot, zero row (6 KiB) for FACUR too
#ifndef STEP_STATIC_BYTES
#define STEP_STATIC_BYTES 0
#endif
    const uint32_t st_area = !(ctx->md_decode && (ctx->md_tail & HTP_TAIL_STEP)) ? 0u
                             : (ctx->md_tail & HTP_TAIL_STEPQ) ? ctx->md_sres   // Qwen3.5 step plans with resident static rows state the area (vtcm.static; the generator took it from the ring)
                             : (ctx->md_sd & 16u) ? STEP_STATIC_BYTES : 0u;   // resident static area (vtcm.static, rope factors; Llama tables: md_sd bit 16 = rope_ff resident, while a Qwen3.5 plan's bit 16 means rope_ff streamed), behind the current-row area
    pf->md_fuse    = NULL;
    pf->fuse_bytes = 0;
    pf->kvw_on     = false;
    pf->lf_on      = false;
    // the reserve layout is md_carve_layout (md-carve.c): named regions, laid out once, checked pairwise disjoint and inside the reserve (reason 121 / 126)
    struct md_carve cv = { { 0 }, { 0 }, 0 };
    cv.size[MDC_RB] = rb_area; cv.size[MDC_SCRATCH] = scratch; cv.size[MDC_ACT] = act_area; cv.size[MDC_KV] = kv_area; cv.size[MDC_FUSE] = fuse_area;
    cv.size[MDC_ISLOT] = is_area; cv.size[MDC_KVW] = kvw_area; cv.size[MDC_LEAF] = lf_area; cv.size[MDC_ARENA] = ar_area; cv.size[MDC_CWIN] = cw_area;
    cv.size[MDC_CUR] = cu_area; cv.size[MDC_STAT] = st_area;   // 1.1 / SD (Llama tables): current-row area and resident static area, behind the arena (as in the Llama tree)
    const uint32_t cvr = md_carve_layout(&cv, (uint32_t) ctx->pf_size, MD_PF_UNIT, 512 * 1024);
    if (cvr == 1) { md_pf_fail(pf, 121, (uint32_t) (ctx->pf_size >> 10)); return; }   // reserve too small for the areas of the plan
    if (cvr) { md_pf_fail(pf, 126, cvr); return; }
#define MDC_PTR(r) (cv.size[r] ? ctx->pf_base + cv.off[r] : NULL)
    pf->ring       = ctx->pf_base;
    pf->ring_units = cv.ring_units;
    pf->lf_sink    = MDC_PTR(MDC_LEAF);
    pf->lf_on      = lf_area != 0;
    pf->lf_all     = (ctx->md_leaf & HTP_LEAF_ALL) != 0;
    pf->lf_kv      = (ctx->md_leaf & HTP_LEAF_KV) != 0;
    pf->lf_stride  = HTP_LEAF_STRIDE(ctx->md_leaf);
    pf->lf_dist    = HTP_LEAF_DIST(ctx->md_leaf);
    pf->lf_seg     = HTP_LEAF_SEG(ctx->md_leaf);
    pf->scratch    = MDC_PTR(MDC_SCRATCH);   // per-thread scratch (GEMV tile tmp rows): the one pointer every takes
    pf->md_act     = MDC_PTR(MDC_ACT);
    pf->act_bytes  = act_area;
    pf->kv_buf     = MDC_PTR(MDC_KV);
    pf->md_fuse    = MDC_PTR(MDC_FUSE);
    pf->fuse_bytes = fuse_area;
    pf->islot      = MDC_PTR(MDC_ISLOT);
    pf->islot_bytes = is_area;
    pf->cur_buf = cu_area >= 2 * MD_CUR_ROW ? MDC_PTR(MDC_CUR) : NULL;   // 1.1: own area after the arena (works with and without step.varm)
    pf->cur_bytes = cu_area;
    pf->stat = MDC_PTR(MDC_STAT);   // (Llama tables) / (Qwen3.5 tables: resident static rows)
    pf->stat_bytes = st_area;
    if (sd_keep && pf->stat && md_sd_static_base == pf->stat) md_sd_static_valid = 1;   // the same area: its copy stays (the Llama bind / the Qwen fresh start compare the content key)
    pf->cur_key[0] = pf->cur_key[1] = 0; pf->cur_len[0] = pf->cur_len[1] = 0; __atomic_store_n(&pf->cur_ctr, 0u, __ATOMIC_RELAXED);
    for (uint32_t cs = 0; cs < 2; cs++) if (pf->cur_pend[cs]) { (void) dma_ring_pop(pf->cur_pend[cs]); pf->cur_pend[cs] = NULL; }   // no current-row write crosses a batch
    pf->cur_chk_n = 0;
    pf->kvw_buf    = MDC_PTR(MDC_KVW);
    pf->kvw_slots  = kvw_w;
    pf->arena       = MDC_PTR(MDC_ARENA);
    pf->arena_bytes = ar_area;
    pf->cwin        = MDC_PTR(MDC_CWIN);    // option 2
    pf->cwin_bytes  = cw_area;
    pf->grb_bytes   = rb_area;              // option 4: the record buffer is MDC_RB, right behind the ring (records address it ring-relative)
    if (cv.size[MDC_RB] && cv.off[MDC_RB] != cv.ring_units * MD_PF_UNIT) { md_pf_fail(pf, 126, 0x100u); return; }
#undef MDC_PTR
    pf->kvw_cap    = HTP_RING_CAP(ctx->md_ring);
    pf->kvw_always = (ctx->md_ring & HTP_RING_ALWAYS) != 0;
    pf->qcap       = ctx->md_qcap;
    pf->chk_ring   = (ctx->md_vbcfg & 0x00004000u) ? ((ctx->md_vbcfg & 0x00002000u) ? 2u : 1u) : 0u;   // MDCHKRING (=2 injects one overlap)
    pf->agtail_min = (ctx->md_qcap ? ctx->md_qcap : 256 * 1024) / 2;   // Q35IDLE (AGTAIL): >= ~1.7 us of DRAM work queued
    pf->tmax       = (ctx->md_flags2 & HTP_MD2_TMAX256) ? 256 : MD_PF_TMAX;
    pf->t1d        = (ctx->md_flags2 & HTP_MD2_T1D) && (ctx->md_flags & HTP_MD_FASTK) && !(ctx->md_flags & HTP_MD_PAIR);
    pf->t1d_level  = pf->t1d ? MAX(1u, (ctx->md_fask_blocks >> 8) & 3) : 0;
    pf->merge      = (ctx->md_fask_blocks & HTP_MD3_MERGE_M) >> HTP_MD3_MERGE_SH;
    if ((ctx->md_flags & HTP_MD_BENCH) && (ctx->md_fask_blocks & HTP_MD3_B8)) pf->merge = 0;      // Q35WB: MERGE = bench group selector
    pf->d2t        = (ctx->md_fask_blocks & HTP_MD3_D2R) ? 2 : (ctx->md_fask_blocks & HTP_MD3_D2T) ? 1 : 0;
    {
        static const uint16_t md_d2r_rows[16] = { 576, 1152, 2304, 4608, 9216, 288, 192, 128, 256, 512, 64, 96, 144, 576, 576, 576 };
        pf->d2r_row = md_d2r_rows[(ctx->md_fask_blocks & HTP_MD3_D2RS_M) >> HTP_MD3_D2RS_SH];
    }
    pf->poll_mask  = (1u << ((ctx->md_fask_blocks & HTP_MD3_POLL_M) >> HTP_MD3_POLL_SH)) - 1;
    pf->issue_max  = (ctx->md_fask_blocks & HTP_MD3_ISSUE_M) >> HTP_MD3_ISSUE_SH;
    if (pf->issue_max == 0) pf->issue_max = 8;
    atomic_store_explicit(&pf->fakv_fx, (uintptr_t) 0, memory_order_relaxed);
    pf->agent_id   = ctx->n_threads - 1;
    pf->n_consumers = ctx->n_threads - 1;
    pf->inflight   = ((ctx->md_flags >> 8) & 0xff) * ((ctx->md_flags & HTP_MD_INFL16) ? 16 * 1024 : 1024);   // KiB or 16 KiB units
    if (pf->inflight == 0) pf->inflight = 80 * 1024;
    pf->trace      = &ctx->trace[pf->agent_id];

    MD_PFB(2);
    const bool handover = pf->handover;
    pf->handover = false;
    uint32_t n_plan = 0, base = 0, n_self = 0, self_vb = 0;   // MDPERTHREAD: n_self GEMV entries at the top of the plan table
    if (reuse) {
        n_plan = pf->n_plan; base = pf->n_tiles_total;
        const uint64_t tl_b0 = md_ticks();   // TAIL trace
        for (uint32_t p = 0; p < n_plan; p++) {
            atomic_store_explicit(&pf->plan[p].consumed, 0, memory_order_relaxed);
            atomic_store_explicit(&pf->plan[p].next_t, 0, memory_order_relaxed);
        }
        for (uint32_t p = MD_PF_MAX_PLAN - pf->n_self; p < MD_PF_MAX_PLAN; p++) {   // MDPERTHREAD
            atomic_store_explicit(&pf->plan[p].consumed, 0, memory_order_relaxed);
            atomic_store_explicit(&pf->plan[p].next_t, 0, memory_order_relaxed);
        }
        for (uint32_t k = 0; k < pf->n_kv; k++) {
            atomic_store_explicit(&pf->kv[k].state, 0, memory_order_relaxed);
            pf->kv[k].kd = pf->kv[k].vd = NULL;
        }
        pf->kv_next = 0;
        atomic_store_explicit(&pf->cur_op, 0, memory_order_relaxed);
        pf->kvw_on = kvw_w && pf->kvw_n_fa;   // the kept plan's window FAs (same flags: same layout)
        pf->tl_bb = (uint32_t) (md_ticks() - tl_b0);
        goto plan_done;
    }
    // (HTP_MD2_KVS): needs the dedicated agent outside the FA (FA5), the FASH layout, and neither KVPF nor FAKV
    pf->plan_gen++;   // the rebuild below rewrites tile_base of the plan entries (also when it ends early): the Qwen3.5 step bind commits the table's bases again (md_q_start_batch)
    pf->kvs_ring = pf->kvs_fail = 0;
    pf->kvs_on = (ctx->md_flags2 & HTP_MD2_KVS) && (ctx->md_flags & HTP_MD_XPF_DED) &&
                 (ctx->md_flags & HTP_MD_FASHARED) && !pf->kv_buf && !(ctx->md_flags2 & HTP_MD2_FAKV);
    // Q35KV (HTP_IDLE_HKVS): the same K/V records for the HMX decode FA (no FASH layout needed: the HMX FA reads the records
    // as FAKVR resident rows)
    if ((ctx->md_idle & HTP_IDLE_HKVS) && (ctx->md_flags & HTP_MD_XPF_DED) && !pf->kv_buf && !(ctx->md_flags2 & HTP_MD2_FAKV)) pf->kvs_on = true;
    pf->n_kvs = 0; pf->kvs_blocks_over = 0;
    pf->kvw_n_fa = 0; pf->kvw_total = 0;
    uint16_t kvs_sr[128];
    uint32_t n_kvs_sr = 0;
    const uint32_t kvs_sr_max = (ctx->md_f2 & HTP_F2_KVSALL) ? 128 : 64;   // Q4B
    for (uint32_t i = 0; i < n_ops; i++) {
        pf->plan_of_op[i] = -1;
        pf->srow_of_op[i] = -1;
        pf->sg_first[i] = -1; pf->sg_n[i] = 0;
        if ((ctx->md_tail2 & HTP_T2_SROW) && ctx->md_decode) {   // (rule zero step 3): every other static row this op reads becomes a ring record (generic: the tensor points into the ring for the op)
            static const struct { uint32_t op; uint8_t n, s[2]; } SS[] = { { HTP_OP_MD_GDNPREP, 2, { 3, 4 } }, { HTP_OP_MD_GNORM, 1, { 1 } }, { HTP_OP_MD_ROWNORM, 1, { 1 } },
                                                                          { HTP_OP_MD_CONVSTEP, 1, { 3 } }, { HTP_OP_ROPE, 1, { 2 } }, { HTP_OP_RMS_NORM_MUL, 1, { 1 } } };
            const bool folded = ops[i].opcode == HTP_OP_RMS_NORM_MUL && (ops[i].flags & HTP_OPFLAGS_MD_SKIP) && i + 1 < n_ops && (ops[i + 1].flags & HTP_OPFLAGS_MD_PRENORM) &&
                                (ops[i + 1].opcode == HTP_OP_MUL_MAT || ops[i + 1].opcode == HTP_OP_MUL_MAT_NX || ops[i + 1].opcode == HTP_OP_ROPE) && (ctx->md_flags & HTP_MD_FUSE) && md_fuse_ok_plan(ctx, ops, tens, i, n_ops);   // record of the consumer
            for (uint32_t q = 0; q < sizeof(SS) / sizeof(SS[0]) && !folded; q++) {
                if (SS[q].op != ops[i].opcode) continue;
                for (uint32_t z = 0; z < SS[q].n; z++) {
                    const uint16_t ti = ops[i].src[SS[q].s[z]];
                    if (ti == 0xffff) continue;
                    const struct htp_tensor * st = &tens[ti];
                    if (!(st->flags & HTP_TENSOR_WEIGHT) || !st->size || st->size > 256 * 1024 || n_plan + 2 >= MD_PF_MAX_PLAN) { md_pf_fail(pf, 127, i | (z << 16)); continue; }
                    struct md_pf_plan * sp = &pf->plan[n_plan];
                    memset(sp, 0, sizeof(*sp));
                    sp->kind = 3; sp->layout = 4; sp->n_w = 1; sp->n_ct[0] = 1; sp->n_tiles = 1; sp->n_k_tiles = 1;
                    sp->tile_size = sp->aligned_tile_size = (st->size + 127u) & ~127u;   // whole 128-B lines (the tensor's allocation is padded; the extra bytes are not read)
                    sp->units = sp->tile_size / MD_PF_UNIT;
                    sp->w_data[0] = st->data; sp->kvs = ti;
                    sp->op_idx = i; sp->tile_base = base;
                    atomic_store_explicit(&sp->consumed, 0, memory_order_relaxed);
                    atomic_store_explicit(&sp->next_t, 0, memory_order_relaxed);
                    base += 1;
                    if (pf->sg_first[i] < 0) pf->sg_first[i] = (int16_t) n_plan;
                    pf->sg_n[i]++;
                    n_plan++;
                }
            }
        }
        pf->kvw_of_op[i] = -1;
        if (n_plan >= MD_PF_MAX_PLAN) { md_pf_fail(pf, 122, i); continue; }   // ops beyond the plan table were silently left unplanned
        struct md_pf_plan * p = &pf->plan[n_plan];
        if (pf->kvs_on && ops[i].opcode == HTP_OP_SET_ROWS) {
            if (n_kvs_sr < kvs_sr_max) kvs_sr[n_kvs_sr++] = (uint16_t) i; else pf->kvs_on = false;
        }
        if (pf->kvs_on && kvw_w && ops[i].opcode == HTP_OP_FLASH_ATTN_EXT) {
            // the FA's K/V blocks go through the window (side stream), not through the weight stream
            const uint32_t f = pf->kvw_n_fa;
            struct md_pf_plan * q = &pf->kvw_plan[f];
            if (f < MD_KV_MAX && md_pf_plan_kv(pf, q, &ops[i], tens, kvs_sr, n_kvs_sr, ops, pf->ring_units) &&
                2u * MD_KVS_BLOCK * q->kv_nb1 <= HTP_RING_SLOT) {
                q->op_idx = i; q->tile_base = 0;
                atomic_store_explicit(&q->consumed, 0, memory_order_relaxed);
                atomic_store_explicit(&q->next_t, 0, memory_order_relaxed);
                pf->kvw_trig[f] = n_plan ? pf->plan[n_plan - 1].op_idx : 0;
                pf->kvw_blk0[f] = pf->kvw_total;
                pf->kvw_total  += q->n_tiles / 2;
                pf->kvw_blk0[f + 1] = pf->kvw_total;
                pf->kvw_of_op[i] = (int8_t) f;
                pf->kvw_n_fa++;
            }
            continue;
        }
        if (pf->kvs_on && ops[i].opcode == HTP_OP_FLASH_ATTN_EXT) {
            if (md_pf_plan_kv(pf, p, &ops[i], tens, kvs_sr, n_kvs_sr, ops, pf->ring_units)) {
                p->op_idx    = i;
                p->tile_base = base;
                atomic_store_explicit(&p->consumed, 0, memory_order_relaxed);
                atomic_store_explicit(&p->next_t, 0, memory_order_relaxed);
                base += p->n_tiles;
                pf->plan_of_op[i] = (int16_t) n_plan;
                n_plan++;
            }
            continue;
        }
        if ((ctx->md_f2 & HTP_F2_GDNREC) && ops[i].opcode == HTP_OP_GATED_DELTA_NET &&
            (!(ctx->md_flags2 & HTP_MD2_XCONT && ctx->md_flags2 & HTP_MD2_SPEC) || ((ctx->md_idle & HTP_IDLE_RSPP) && ops[i].src[8] != 0xffff))) {
            if (md_pf_plan_gdn(p, ops, i, tens, pf->ring_units)) {
                p->op_idx    = i;
                p->tile_base = base;
                atomic_store_explicit(&p->consumed, 0, memory_order_relaxed);
                atomic_store_explicit(&p->next_t, 0, memory_order_relaxed);
                base += p->n_tiles;
                pf->plan_of_op[i] = (int16_t) n_plan;
                n_plan++;
            }
            continue;
        }
        if ((ctx->md_tail2 & HTP_T2_SROW) && i > 0 && (ops[i].flags & HTP_OPFLAGS_MD_PRENORM) && (ops[i].opcode == HTP_OP_MUL_MAT || ops[i].opcode == HTP_OP_MUL_MAT_NX || ops[i].opcode == HTP_OP_ROPE) &&
            ops[i - 1].opcode == HTP_OP_RMS_NORM_MUL && (ops[i - 1].flags & HTP_OPFLAGS_MD_SKIP) && (ctx->md_flags & HTP_MD_FUSE) && md_fuse_ok_plan(ctx, ops, tens, i - 1, n_ops)) {
            // (rule zero step 3): the folded norm's gamma becomes one record of the agent chain, issued right before the GEMV's weight tile-rows; md_fused_act reads it in the ring
            const struct htp_tensor * gt = ops[i - 1].src[1] != 0xffff ? &tens[ops[i - 1].src[1]] : NULL;
            if (!gt || !(gt->flags & HTP_TENSOR_WEIGHT) || gt->size < 128 || gt->size % 128 || gt->size > 64 * 1024 || n_plan + 1 >= MD_PF_MAX_PLAN) { md_pf_fail(pf, 127, i); continue; }   // a folded gamma that cannot be a ring item
            memset(p, 0, sizeof(*p));
            p->kind = 3; p->layout = 4; p->n_w = 1; p->n_ct[0] = 1; p->n_tiles = 1; p->n_k_tiles = 1;
            p->tile_size = p->aligned_tile_size = (uint32_t) gt->size;
            p->units = ((uint32_t) gt->size + MD_PF_UNIT - 1) / MD_PF_UNIT;
            p->w_data[0] = gt->data;
            p->op_idx = i; p->tile_base = base;
            atomic_store_explicit(&p->consumed, 0, memory_order_relaxed);
            atomic_store_explicit(&p->next_t, 0, memory_order_relaxed);
            base += 1;
            pf->srow_of_op[i] = (int16_t) n_plan;
            n_plan++;
            p = &pf->plan[n_plan];
        }
        if (md_pf_plan_op(p, &ops[i], tens, pf->ring_units, pf->t1d && (pf->t1d_level > 1 || i == n_ops - 1),   // (T1D)
                          (ctx->md_flags & HTP_MD_FASTK) && (ctx->md_flags & HTP_MD_PAIR))) {
            p->kind      = 0;
            p->op_idx    = i;
            p->tile_base = base;
            p->self      = 0;
            atomic_store_explicit(&p->consumed, 0, memory_order_relaxed);
            atomic_store_explicit(&p->next_t, 0, memory_order_relaxed);
            if (__builtin_expect(ctx->md_vbcfg & 0x80u, 0)) {   // MDPERTHREAD: the GEMV is not part of the agent stream; parked at the top of the plan table
                if (n_self + 1 >= MD_PF_MAX_PLAN - n_plan) { md_pf_fail(pf, 122, i); continue; }
                p->self = 1;
                {   const uint32_t vb_ = ((p->layout == 0 && p->aligned_tile_size != p->tile_size) ? p->aligned_tile_size : p->tile_size) * p->n_k_tiles;
                    const uint32_t sb_ = (vb_ + 2047u) & ~2047u; if (!n_self || sb_ > self_vb) self_vb = sb_; }
                const uint32_t at = MD_PF_MAX_PLAN - 1 - n_self;
                pf->plan[at] = *p;   // plain copy (atomics are zero, no reader yet)
                memset(p, 0, sizeof(*p));
                pf->plan_of_op[i] = (int16_t) at;
                n_self++;
                continue;
            }
            base += p->n_tiles;
            pf->plan_of_op[i] = (int16_t) n_plan;
            n_plan++;
        } else if (ctx->md_decode && (ops[i].opcode == HTP_OP_MUL_MAT || ops[i].opcode == HTP_OP_MUL_MAT_NX)) md_pf_fail(pf, 123, i);   // a GEMV of a decode step that the plan cannot stream

    }
    if (!n_plan && !n_self) return;
    pf->kvw_on = kvw_w && pf->kvw_n_fa;

    // KV prefetch items: decode FA ops (single query row, F16 K/V with all heads contiguous per position)
    pf->n_kv = 0; pf->kv_next = 0;
    atomic_store_explicit(&pf->cur_op, 0, memory_order_relaxed);
    if (pf->kv_buf) {
        uint16_t sr_ops[64];
        uint32_t n_srops = 0;
        int32_t last_gemv = -1;
        uint32_t pi = 0;
        for (uint32_t i = 0; i < n_ops && i < MD_PF_MAX_OPS; i++) {
            pf->kv_of_op[i] = -1;
            while (pi < n_plan && pf->plan[pi].op_idx < i) { last_gemv = (int32_t) pf->plan[pi].op_idx; pi++; }
            if (ops[i].opcode == HTP_OP_SET_ROWS) {
                if (n_srops < 64) sr_ops[n_srops++] = (uint16_t) i;
                else last_gemv = -0x7fffffff;   // too many: no KV prefetch after this point
                continue;
            }
            if (ops[i].opcode != HTP_OP_FLASH_ATTN_EXT || last_gemv < 0 || pf->n_kv >= MD_KV_MAX) continue;
            const struct htp_op_desc * o = &ops[i];
            if (o->src[0] == 0xffff || o->src[1] == 0xffff || o->src[2] == 0xffff) continue;
            const struct htp_tensor * q = &tens[o->src[0]];
            const struct htp_tensor * k = &tens[o->src[1]];
            const struct htp_tensor * v = &tens[o->src[2]];
            if (q->ne[1] != 1 || q->ne[3] != 1 || k->type != HTP_TYPE_F16 || v->type != HTP_TYPE_F16) continue;
            if (k->ne[3] != 1 || v->ne[3] != 1 || k->ne[1] != v->ne[1]) continue;
            if (k->nb[2] != k->ne[0] * 2 || k->nb[1] != k->nb[2] * k->ne[2] || v->nb[2] != v->ne[0] * 2 || v->nb[1] != v->nb[2] * v->ne[2]) continue;
            const uint32_t kb = k->ne[1] * k->nb[1], vb = v->ne[1] * v->nb[1];
            if (hex_align_up(kb, 128) + hex_align_up(vb, 128) + 1024 + k->ne[1] * 2 > pf->kv_cap) continue;
            struct md_kv_item * it = &pf->kv[pf->n_kv];
            it->fa_op = i; it->trigger = (uint32_t) last_gemv;
            it->k_src = k->data; it->v_src = v->data; it->k_bytes = kb; it->v_bytes = vb;
            it->kd = it->vd = NULL; it->n_sr = 0;
            bool ok = true;
            for (uint32_t jj = 0; jj < n_srops && ok; jj++) {
                const uint32_t j = sr_ops[jj];
                if (ops[j].dst[0] == 0xffff || ops[j].src[0] == 0xffff || ops[j].src[1] == 0xffff) { ok = false; break; }
                const struct htp_tensor * d = &tens[ops[j].dst[0]];
                const uint64_t d0 = d->data, d1 = d->data + d->size;
                const bool hit_k = d0 < it->k_src + kb && it->k_src < d1;
                const bool hit_v = d0 < it->v_src + vb && it->v_src < d1;
                if (!hit_k && !hit_v) continue;
                const struct htp_tensor * s0 = &tens[ops[j].src[0]];
                const struct htp_tensor * s1 = &tens[ops[j].src[1]];
                if (it->n_sr >= MD_KV_MAX_SR || (uint64_t) s0->ne[1] * s0->ne[2] * s0->ne[3] > 8 ||
                    (s1->type != HTP_TYPE_I32 && s1->type != HTP_TYPE_I64) || !s1->ne[1] || !s1->ne[2]) { ok = false; break; }
                it->sr_i0[it->n_sr] = (uint16_t) (s0 - tens); it->sr_i1[it->n_sr] = (uint16_t) (s1 - tens); it->sr_id[it->n_sr] = (uint16_t) (d - tens); it->n_sr++;
            }
            if (!ok) continue;
            atomic_store_explicit(&it->state, 0, memory_order_relaxed);
            pf->kv_of_op[i] = (int16_t) pf->n_kv;
            pf->n_kv++;
        }
    }

    pf->plan_ok    = ctx->md_plan_id != 0;
    pf->plan_n_ops = n_ops;
    pf->plan_id    = ctx->md_plan_id;
plan_done:
    MD_PFB(3);
    pf->srow_vk = 0;
    pf->sgp_n = 0;
    { extern uint64_t md_srow_lo, md_srow_hi; if (ctx->md_tail2 & HTP_T2_SROW) { md_srow_lo = (uint64_t) (uintptr_t) pf->ring; md_srow_hi = md_srow_lo + (uint64_t) pf->ring_units * MD_PF_UNIT; } else md_srow_lo = md_srow_hi = 0; }
    pf->n_plan        = n_plan;
    if (!reuse) { pf->n_self = n_self; pf->self_vb = self_vb; }   // MDPERTHREAD
    pf->self_base = NULL; pf->self_slot = 0;
    if (pf->n_self) {   // MDPERTHREAD: per-thread double buffers carved off the front of the ring (the agent keeps the rest for its K/V records)
        const uint32_t slot = 2u * pf->self_vb, need = (slot * ctx->n_threads + MD_PF_UNIT - 1) / MD_PF_UNIT;
        if (2u * need > pf->ring_units) { md_pf_fail(pf, 125, need); }
        else { pf->self_base = pf->ring; pf->ring += (size_t) need * MD_PF_UNIT; pf->ring_units -= need; pf->self_slot = slot; }   // front of the ring (2 KiB aligned: slot is a multiple of 2 KiB)
    }
    pf->n_tiles_total = base;
    pf->n_gdnrec = pf->gdnrec_fail = 0;
    atomic_store_explicit(&pf->wb_on, 0, memory_order_relaxed);   // Q35WB (an error path may have left it set)
    if (ctx->md_f2 & HTP_F2_GDNREC) md_pf_gdn_refresh(pf);
    MD_PFB(4);
    // the stream engine's continuation again (deleted by stage 4 with the old speculation): the agent continues into the next step when the plan
    // has stream.xcont with the armed step (step.varm, the V protocol) or XCNA; the old in-place speculation is not a reason any more
    pf->cont          = (ctx->md_flags2 & HTP_MD2_XCONT) && ((ctx->md_tail & HTP_TAIL_VARM) || (ctx->md_idle & HTP_IDLE_XCNA)) && pf->plan_ok &&
                        !(ctx->md_flags2 & HTP_MD2_FAKV) && !pf->kv_buf;
    pf->fill0 = handover && (ctx->md_tail & HTP_TAIL_FILL0);   // TAIL (FILL0)
    if (handover) {
        // the agent already issued tiles of this batch (as the next step of the last one): continue its stream
        pf->tile_off += base;
        pf->fill0_k = pf->tile_off;
        pf->n_hand++;
        pf->hand_issued = pf->issued - pf->tile_off;
    } else {
        pf->iss_par  = ctx->md_rs_par;   // Q35IDLE RSPP
        pf->iss_step = md_oled_step; pf->oled_prev = 0;   // OPLED: a fresh stream issues this batch's step
        pf->tile_off = 0;
        pf->issued = pf->done_k = pf->tail = 0;
        pf->kvw_tq_h = pf->kvw_tq_t;   // (KVTRACE): positions refer to the old record numbering
        pf->inflight_bytes = 0;
        pf->head_unit = pf->used_units = 0;
        md_bt_ret = md_bt_iss;   // a fresh stream (records of the old one count as retired)
        pf->cur_p = pf->cur_w = pf->cur_ct = 0;
        pf->lf_p = pf->lf_w = 0; pf->lf_off = 0; pf->lf_next = 0; pf->lf_lead = 0;   // probe cursor = issue cursor
        for (uint32_t i = 0; i < MD_PF_TMAX; i++) {
            atomic_store_explicit(&pf->rec[i].seq, 0xffffffffu, memory_order_relaxed);
            atomic_store_explicit(&pf->rec[i].released, 0, memory_order_relaxed);
        }
    }
    pf->issue_end = pf->tile_off + base + (pf->cont ? base : 0);
    if (pf->kvw_on) {
        // side blocks of this batch start where the last batch stopped; blocks it issued but never released (aborted
        // step) are dropped: a new DMA into the same slot runs after the old one on the same (in-order) chain
        pf->kvw_base = pf->kvw_issued;
        atomic_store_explicit(&pf->kvw_rel, pf->kvw_issued, memory_order_relaxed);
        pf->kvw_fa_cur = 0;
        pf->kvw_fallback = 0;
        for (uint32_t f = 0; f < pf->kvw_n_fa; f++) atomic_store_explicit(&pf->kvw_plan[f].consumed, 0, memory_order_relaxed);
    }
    pf->hand_pf_size = ctx->pf_size;
    pf->hand_flags   = ctx->md_flags;
    pf->tl_on        = (ctx->md_tail & HTP_TAIL_TRACE) != 0;   // TAIL trace
    pf->tl_first     = 0;
    atomic_store_explicit(&pf->pause_req, 0, memory_order_relaxed);
    atomic_store_explicit(&pf->paused, 0, memory_order_relaxed);
    // the agent ring is empty here (batch_end retired everything)
    atomic_store_explicit(&pf->stop, 0, memory_order_relaxed);
    atomic_store_explicit(&pf->stopped, 0, memory_order_relaxed);
    atomic_store_explicit(&pf->gemv_active, 0, memory_order_relaxed);
    atomic_store_explicit(&pf->tc_ready, 0, memory_order_relaxed);
    atomic_store_explicit(&pf->shared_op, (ctx->md_flags & HTP_MD_XPF_DED) ? 0 : 1, memory_order_relaxed);
    work_queue_set_hook(ctx->work_queue, pf->agent_id, md_pf_agent_hook, ctx);
    // schedule mode is decided BEFORE the agent can see the batch as active: the bind loop takes milliseconds, and the old agent protocol must never issue
    // a descriptor of a batch that runs from the schedule (md_ss.run diverts the agent hook before it looks at pf->active)
    MD_PFB(5);
    if (ctx->md_tail & HTP_TAIL_STEPQ) { const uint64_t te = HAP_perf_get_qtimer_count(); md_q_start_batch(ctx, pf, ops, n_ops, tens); md_q.t_enter = te; md_q.t_exit = HAP_perf_get_qtimer_count(); }
    else if (ctx->md_tail & HTP_TAIL_STEP) md_ss_start_batch(ctx, pf);
    MD_PFB(6);   // Qwen3.5 tables (md-q35.c)
    for (uint32_t i = 0; i < pf->n_plan; i++) {   // D2R row count per plan, once per batch (the v75 has no integer divide: tb % row and tb / row per descriptor cost ~100 agent cycles)
        struct md_pf_plan * q = &pf->plan[i];
        const uint32_t tb1 = q->tile_size * q->n_k_tiles;
        q->d2r_q = (pf->d2t == 2 && pf->d2r_row && q->kind == 0 && tb1 % pf->d2r_row == 0) ? tb1 / pf->d2r_row : 0u;
    }
    atomic_store_explicit(&pf->active, 1, memory_order_release);
}


// ---------------------------------------------------------------------------------------------------------------
// Schedule-driven decode step (HTP_TAIL_STEP, md-step.c): bind the generated tables to the plan of this batch. A batch whose plan does not match the tables
// (warm-up graphs, other shapes) runs the old path (logged, counted); a matching decode batch runs from the schedule.
// ---------------------------------------------------------------------------------------------------------------
static uint32_t md_ss_n_run, md_ss_n_fall;
static uint32_t md_ss_check(struct htp_context * ctx, struct md_pf_state * pf) {
    if (!(ctx->md_flags & HTP_MD_XPF_DED)) return 1;
    if (ctx->md_flags2 & HTP_MD2_XCONT) return 2;   // the old speculation handover is not used by the schedule; VARM = the V-protocol arming (main.c)
    if (pf->kvs_blocks_over) return 18;   // the K/V window of a decode FA has more 64-row blocks than MD_KVS_MAX_BLOCKS (htp/memdec.h)
    if (pf->kvw_on || pf->kv_buf || !pf->kvs_on) return 3;
    if (pf->n_plan != STEP_NGOPS) return 4;
    if (pf->ring_units != STEP_RING_UNITS) return 5;
    if (((ctx->md_tail2 & HTP_T2_KVAFTER) != 0) != (STEP_KV_AFTER != 0)) return 15;   // the plan's K/V order is not the order this build's table was generated with
    if (((ctx->md_tail2 & HTP_T2_KVRAW) != 0) != (STEP_KV_RAW != 0)) return 17;   // plan sched.kv_order raw against the table of this build
#ifndef STEP_FA_FIXUP
#define STEP_FA_FIXUP 0   // tables generated before the key existed are batch tables
#endif
    if (((ctx->md_tail2 >> HTP_T2_FAFIX_SHIFT) & 7u) != (uint32_t) STEP_FA_FIXUP) return 19;   // plan sched.fa_fixup against the fix-up placement of this build's table (the plan key changes the table, not the runtime: a mismatch must not run)
#ifdef STEP_SYNC_GROUP
    if (((ctx->md_tail2 >> HTP_T2_SYNCG_SHIFT) & 63u) != (uint32_t) STEP_SYNC_GROUP) return 21;   // 2.4b: plan stream.sync_group against the group this build's table was generated with (a stale table would bind silently)
#endif
#ifdef STEP_FA_CUR
    if (!(ctx->md_tail2 & HTP_T2_FACUR)) return 20;   // a FACUR table (no K/V fix-up) under a plan that does not merge the current row would read a stale row
#else
    if (ctx->md_tail2 & HTP_T2_FACUR) return 20;      // plan kernels.fa_cur with a table that still repairs the rows: the plan and the table disagree
#endif
    if (STEP_KV_SLOTS) return 16;                                                   // the K/V FIFO family has no runtime support yet (generator-only, predicted worse)
    if (ctx->n_threads - 1 != STEP_NW || pf->n_consumers != STEP_NW) return 6;
    if (pf->merge || pf->d2t != 2 || pf->d2r_row != 576) return 7;
#ifdef STEP_XCONT
    if (!(ctx->md_tail & HTP_TAIL_STEPX)) return 8;   // the table is the steady state of a continued stream: the plan must say stream.xcont
#else
    if (ctx->md_tail & HTP_TAIL_STEPX) return 9;      // plan says stream.xcont but the table was generated without it
#endif
#ifndef STEP_SD
#define STEP_SD 0
#endif
    if (ctx->md_sd != (uint32_t) STEP_SD) return 34;   // the plan's static-row placement (stream.static) is not the one this build's table was generated with
#ifdef STEP_FA_EARLY
    if (!(ctx->md_tail2 & HTP_T2_FAEARLY)) return 15;   // the table has conditional FA waits (kernels.fa_early) but the plan does not say so
#else
    if (ctx->md_tail2 & HTP_T2_FAEARLY) return 16;      // plan says kernels.fa_early but the table was generated without it
#endif
    return 0;
}
// task 1.4: the K / V cells beyond the current position were never written in this context and hold whatever DDR held (host memset, or page reuse). A masked cell has weight exactly 0
// but 0 * inf / NaN is NaN, so these cells must be finite by construction: at the first bind of a decode plan the DSP zero-fills the cells (idx + 1 .. n_kv - 1) of every layer's K and V view by UDMA from a
// zero row in the current-row area (STEP_CUR_BYTES: slot K, slot V, zero row). Done once per bind (rebind), before any FA reads the cells; later steps write the cells themselves.
static void md_zero_unwritten(struct htp_context * ctx, struct md_pf_state * pf) {
    if (!ctx->md_decode || !pf->cur_buf || pf->cur_bytes < 3 * MD_CUR_ROW || pf->n_kvs == 0 || !pf->bind_tens) return;
    const struct md_kv_item * it0 = &pf->kvs[0];
    if (!it0->n_sr) return;
    const struct htp_tensor * s1 = pf->bind_tens + it0->sr_i1[0];
    const struct htp_tensor * sd = pf->bind_tens + it0->sr_id[0];
    const uint32_t rb = sd->nb[1];
    if (!rb || rb > MD_CUR_ROW || !it0->k_bytes) return;
    hex_l2flush((void *) (uintptr_t) s1->data, 8);   // the host wrote the index: read it fresh
    const int64_t idx = s1->type == HTP_TYPE_I64 ? *(const int64_t *) (uintptr_t) s1->data : (int64_t) *(const int32_t *) (uintptr_t) s1->data;   // DMACOH[host]: SET_ROWS index of the batch, written by the host
    const uint32_t n_cells = it0->k_bytes / rb;
    if (idx < 0 || (uint64_t) idx + 1 >= n_cells) return;
    uint8_t * zero = pf->cur_buf + 2 * MD_CUR_ROW;
    memset(zero, 0, rb);
    asm volatile("syncht" ::: "memory");
    dma_queue * q = ctx->dma[0];
    const uint32_t c0 = (uint32_t) idx + 1, rows = n_cells - c0;
    for (uint32_t i = 0; i < pf->n_kvs; i++) {
        const struct md_kv_item * it = &pf->kvs[i];
        for (uint32_t kv = 0; kv < 2; kv++) {
            const uint64_t dst = (kv ? it->v_src : it->k_src) + (uint64_t) c0 * rb;
            for (uint32_t r = 0; r < rows; r++) {   // one 1-D row per descriptor (a 2-D descriptor with source stride 0 is not relied upon)
                dma_queue_push(q, dma_make_data(dst + (uint64_t) r * rb, zero), rb, rb, rb, 1);
                dma_queue_pop(q);
            }
        }
    }
    FARF(HIGH, "memdec: zero-filled the never-written K/V cells %u..%u of %u layers", c0, n_cells - 1, pf->n_kvs);
}

// the ROPE src-2 entries md_sd_bind pointed at the static area in this batch's table (restored to src by md_sd_unbind at batch end)
static struct { struct htp_tensor * tens; const struct htp_op_desc * ops; uint32_t nops; uint64_t src; bool on; } md_sd_rp;
// SD. Static rows in the stream placement: every norm gamma is an agent-chain item (step_stat: item, norm op, consumer op); its source is the norm op's src 1.
// Rope factors resident: the one frequency-factor tensor of every ROPE op (src 2) is copied once into the static area (HVX through L2; the weight is never written) and the
// ropes read it there; the copy stays valid while every batch carves the area at the same address (md_pf_batch_begin clears it otherwise).
#if STEP_SD
static uint32_t md_sd_bind(struct htp_context * ctx, struct md_pf_state * pf, bool rebind, uint32_t * at) {
    const struct htp_op_desc * ops = pf->bind_ops; struct htp_tensor * tens = pf->bind_tens;
    if (!ops || !tens || pf->bind_nops != STEP_NOPS) { *at = pf->bind_nops; return 35; }
    for (uint32_t i = 0; i < 512; i++) md_ss.st_item[i] = 0;
    for (uint32_t s = 0; s < STEP_NSTAT; s++) {
        const uint32_t k = step_stat[s][0], nrm = step_stat[s][1], cons = step_stat[s][2];
        if (k >= STEP_NITEMS || nrm >= STEP_NOPS || cons >= 512 || (cons != nrm && cons != nrm + 1) || ops[nrm].opcode != HTP_OP_RMS_NORM_MUL || ops[nrm].src[1] == 0xffff || !step_main_hw[cons]) { *at = s; return 35; }
        const uint32_t ti = ops[nrm].src[1];
        if (tens[ti].size != step_item_bytes[k] || !(tens[ti].flags & HTP_TENSOR_WEIGHT) || (tens[ti].data & 1ull)) { *at = s | 0x10000; return 35; }
        if (rebind) { md_ss.src[k] = tens[ti].data; md_ss.form[k] = 0; }
        else if (md_ss.src[k] != tens[ti].data) { *at = s | 0x20000; return 35; }
        md_ss.st_tidx[k] = (uint16_t) ti; md_ss.st_item[cons] = (uint16_t) (k + 1); md_ss.st_nrm[cons] = (uint16_t) nrm;
    }
    if (STEP_SD & 16) {   // resident rope factors
        uint32_t ti = 0xffff;
        for (uint32_t i = 0; i < pf->bind_nops; i++) if (ops[i].opcode == HTP_OP_ROPE && ops[i].src[2] != 0xffff) {
            if (ti == 0xffff) ti = ops[i].src[2]; else if (ops[i].src[2] != ti && tens[ops[i].src[2]].data != tens[ti].data) { *at = i; return 36; }   // one tensor for every rope
        }
        if (ti == 0xffff || !pf->stat || tens[ti].size > pf->stat_bytes || !(tens[ti].flags & HTP_TENSOR_WEIGHT)) { *at = ti | (pf->stat ? 0 : 0x10000); return 36; }
        const uint64_t src = tens[ti].data;
        if (!md_sd_static_valid || md_sd_static_base != pf->stat || md_sd_static_src != src) {
            hvx_copy_uu(pf->stat, (const uint8_t *) (uintptr_t) src, tens[ti].size, 1);   // once per stream: the static area is not overwritten while the batches carve it
            md_sd_static_base = pf->stat; md_sd_static_src = src; md_sd_static_valid = 1; md_sd_static_loads++;
        }
        for (uint32_t i = 0; i < pf->bind_nops; i++) if (ops[i].opcode == HTP_OP_ROPE && ops[i].src[2] != 0xffff) tens[ops[i].src[2]].data = (uint64_t) (uintptr_t) pf->stat;
        // the redirect lives for this batch only. md_pf_batch_end (md_sd_unbind) puts the DDR address back, so the table leaves the batch with host
        // addresses (the invariant of md_arena_end). Before this the VTCM address stayed in the table, the armed step copied it, and the alias guard
        // md_vs_build_run refused it at the first arm (failure 97, arm reason 119, tensor = rope_freqs.weight at the static area).
        md_sd_rp.tens = tens; md_sd_rp.ops = ops; md_sd_rp.nops = pf->bind_nops; md_sd_rp.src = src; md_sd_rp.on = true;
    }
    return 0;
}
#endif
static void md_sd_unbind(void) {
    if (!md_sd_rp.on) return;
    for (uint32_t i = 0; i < md_sd_rp.nops; i++) if (md_sd_rp.ops[i].opcode == HTP_OP_ROPE && md_sd_rp.ops[i].src[2] != 0xffff) md_sd_rp.tens[md_sd_rp.ops[i].src[2]].data = md_sd_rp.src;
    md_sd_rp.on = false;
}

int md_ss_start_batch(struct htp_context * ctx, struct md_pf_state * pf) {
    _Static_assert(STEP_NITEMS <= MD_SS_MAXITEMS, "step table larger than the src array");
    uint32_t why = md_ss_check(ctx, pf), at = 0;
    // the item sources (weight rows, K/V blocks) depend on the batch only: bound once per host batch id (the host reuses the batch of every decode step);
    // rebinding 15,912 items per step cost ~0.5 ms of DSP time before the first op (dect 'pre')
    const bool rebind = !(md_ss.bound && ctx->md_plan_id != 0 && md_ss.bound_id == ctx->md_plan_id);
    md_ss.bound = false;
    for (uint32_t pi = 0; !why && pi < pf->n_plan; pi++) {
        struct md_pf_plan * p = &pf->plan[pi];
        const uint32_t * g = step_gop[pi];   // kind, first, n, K, n weights, ct of weight 0
        if (g[0] != p->kind || g[2] != p->n_tiles) { why = 10; at = pi; break; }
        if (p->kind == 0) {
            if (!(p->layout == 2 || (p->layout == 1 && p->aligned_tile_size == p->tile_size && !step_item_2d[g[1]])) || p->n_k_tiles * 32 != g[3] || p->n_w != g[4] || p->n_ct[0] != g[5]) { why = 11; at = pi; break; }
            uint32_t i = 0;
            if (rebind) for (uint32_t w = 0; w < p->n_w && !why; w++) {
                for (uint32_t ct = 0; ct < p->n_ct[w]; ct++, i++) {
                    const uint32_t k = g[1] + i, bytes = p->tile_size * p->n_k_tiles;
                    if (step_item_bytes[k] != bytes) { why = 12; at = pi; break; }
                    const uint64_t src = p->w_data[w] + (uint64_t) ct * p->n_k_tiles * p->tile_size;
                    md_ss.src[k] = src;
                    md_ss.form[k] = step_item_2d[k] && bytes % 576 == 0 &&
                                    !((ctx->md_fask_blocks & HTP_MD3_SR1D) && (md8_slow(src) || md8_slow(src + bytes - 1)));
                }
            }
        } else {
            const uint32_t bb = 64u * p->kv_nb1;
            if (p->n_tiles != 2 * ((p->kv_rows + 63) / 64) || p->kv_rows % 64) { why = 13; at = pi; break; }
            if (rebind) for (uint32_t j = 0; j < p->n_tiles; j++) {
                const uint32_t k = g[1] + j;
                if (step_item_bytes[k] != bb) { why = 14; at = pi; break; }
                md_ss.src[k] = p->kv_src[j & 1] + (uint64_t) (j >> 1) * bb;
                md_ss.form[k] = 0;
            }
        }
    }
    if (!why) {   // task 2.5: the item sources are bound once per plan id; a batch of the same plan whose tensors moved (new context, re-allocated graph) must not stream from the old addresses
        uint64_t h = 1469598103934665603ull;
        for (uint32_t pi = 0; pi < pf->n_plan; pi++) {
            const struct md_pf_plan * p = &pf->plan[pi];
            if (p->kind == 0) { for (uint32_t w = 0; w < p->n_w; w++) { h ^= p->w_data[w]; h *= 1099511628211ull; } }
            else { h ^= p->kv_src[0]; h *= 1099511628211ull; h ^= p->kv_src[1]; h *= 1099511628211ull; }
        }
        if (rebind) md_ss.src_hash = h;
        else if (h != md_ss.src_hash) { why = 22; at = 0; }
    }
#if STEP_SD
    if (!why) why = md_sd_bind(ctx, pf, rebind, &at);   // static-row item sources, consumer map, resident rope factors (reasons 35 / 36)
#endif
    if (!why) for (uint32_t pi = 0; pi < pf->n_plan; pi++) pf->plan[pi].tile_base = step_gop[pi][1];   // committed only after the complete bind succeeded: a mismatch leaves the plan untouched
    if (why && !ctx->md_decode) {   // declared batch kind (host: some MUL_MAT has several activation rows = prefill): runs the old path
        md_ss_n_fall++;
        md_ss.run = false;
        return (int) why;
    }
    if (why) {   // under stream.sched a planned batch that does not match the generated tables is an error (no fallback to the old protocol)
        md_ss_n_fall++;
        FARF(ERROR, "memdec step: plan does not match the generated tables (reason %u at %u, plan ops %u of %u)", why, at, pf->n_plan, (uint32_t) STEP_NGOPS);
        md_ss.run = false;
        md_pf_fail(pf, 100 + why, at | (pf->n_plan << 16));
        return (int) why;
    }
    if (rebind) md_zero_unwritten(ctx, pf);   // 1.4
    md_ss.bound = true; md_ss.bound_id = ctx->md_plan_id;
    md_ss_n_run++;
    pf->n_tiles_total = STEP_NITEMS;
    pf->tile_off = 0;
    md_ss_begin(ctx);
    return 0;
}

MD_HOTZ
void md_pf_fail(struct md_pf_state * pf, uint32_t code, uint32_t k) {
    unsigned int z = 0;
    if (!atomic_compare_exchange_strong(&pf->err, &z, code)) return;
    md_diag_fixed(9, MD_DS_PF_FAIL, code, k, pf->issued, pf->done_k);   // hang diagnostics: the first pf failure of the session (code, tile, issued, done)
    struct md_pf_rec * r = &pf->rec[k & (MD_PF_TMAX - 1)];
    pf->diag[0]  = k;
    pf->diag[1]  = atomic_load(&r->seq);
    pf->diag[2]  = r->desc ? r->desc->done : 0xdead;
    pf->diag[3]  = pf->issued;
    pf->diag[4]  = pf->done_k;
    pf->diag[5]  = pf->tail;
    pf->diag[6]  = pf->used_units;
    pf->diag[7]  = pf->n_hook_calls;
    pf->diag[8]  = pf->dm_status;
    pf->diag[9]  = atomic_load(&pf->gemv_active);
    pf->diag[10] = pf->n_tiles_total;
    pf->diag[11] = pf->n_plan;
    pf->diag[12] = pf->plan[0].op_idx;
    pf->diag[13] = pf->cur_p;
    pf->diag[14] = pf->aq->ring0->push_idx | (pf->aq->ring0->pop_idx << 16);
    pf->diag[15] = pf->ring_units;
    {   // (deep analysis of the static-row deadlock): which plan entry the record belongs to, and why the agent stopped issuing
        uint32_t pe = 0xffff; const uint32_t rel = k - pf->tile_off;
        for (uint32_t q = 0; q < pf->n_plan; q++) if (rel >= pf->plan[q].tile_base && rel < pf->plan[q].tile_base + pf->plan[q].n_tiles) { pe = q; break; }
        const struct md_pf_plan * pp = pe != 0xffff ? &pf->plan[pe] : NULL;
        pf->diag[16] = pe | (pp ? pp->kind << 16 : 0xff0000u);
        pf->diag[17] = pp ? pp->op_idx | (pp->units << 16) : 0;
        const struct md_pf_plan * cp = &pf->plan[pf->cur_p];
        pf->diag[18] = cp->kind | (cp->op_idx << 8) | (pf->cur_ct << 20);
        pf->diag[19] = pf->inflight_bytes;
        pf->diag[20] = pf->head_unit | (pf->sgp_n << 24);
        pf->diag[21] = pf->issue_end;
        pf->diag[22] = pf->tile_off;
        pf->diag[23] = atomic_load(&pf->cur_op);
    }
}

void md_pf_report(struct htp_context * ctx, uint32_t * res, uint32_t max_words) {
    struct md_pf_state * pf = ctx->pf;
    if (!pf) return;
    uint32_t * w = res + 1, * end = res + max_words;
    const uint32_t e = atomic_load(&pf->err);
    if (e) w = md_put(w, end, 131, e & 0xffff, pf->diag[0], atomic_load(&md_ss.abort_site), md_ss.wseg[0] | (md_ss.wpc[0] << 16));   // step failure: code, argument, abort site, w0 cursor
    w = md_put(w, end, 90, e, pf->n_hook_calls, pf->dm_status, pf->n_tiles_total);
    if (e) {
        for (uint32_t i = 0; i < 24; i += 2) w = md_put(w, end, 91, i, pf->diag[i], 0, pf->diag[i + 1]);
    }
    res[0] = (uint32_t) (w - res - 1);
}

uint64_t md_srow_lo, md_srow_hi;
int md_pf_srow_ring(uint64_t a) { return (a >= md_srow_lo && a < md_srow_hi) ? 1 : 0; }
MD_HOT(012) void md_pf_srow_pre(struct htp_context * ctx, struct htp_tensor * tens, uint32_t op_idx) {
    struct md_pf_state * pf = ctx->pf;
    if (!pf || !atomic_load_explicit(&pf->active, memory_order_relaxed) || op_idx >= MD_PF_MAX_OPS || pf->sg_first[op_idx] < 0) return;
    for (uint32_t z = 0; z < pf->sg_n[op_idx]; z++) {
        const uint32_t pl = (uint32_t) pf->sg_first[op_idx] + z;
        struct md_pf_plan * p = &pf->plan[pl];
        struct htp_tensor * t = &tens[p->kvs];
        const uint32_t k = pf->tile_off + p->tile_base;
        uint64_t orig = t->data;
        for (uint32_t e = 0; e < pf->sgp_n; e++) if (pf->sgp[e].t == t) orig = pf->sgp[e].orig;   // the tensor is in the ring for an earlier op still (rope factors): its DDR address is that entry's
        if (orig != p->w_data[0] || pf->sgp_n >= 64) { md_pf_fail(pf, 128, op_idx | (z << 16)); return; }
        uint8_t * r = md_pf_wait_tile(pf, k);   // x_dma_then_load: the record's descriptor is done
        if (!r) return;
        pf->sgp[pf->sgp_n].t = t; pf->sgp[pf->sgp_n].orig = orig; pf->sgp[pf->sgp_n].k = k; pf->sgp[pf->sgp_n].pl = (uint16_t) pl; pf->sgp_n++;
        t->data = (uint64_t) (uintptr_t) r;   // the op (and an op that runs it later, ATTF) reads the row in the ring
    }
}
MD_HOTZ
void md_pf_srow_restore(struct htp_context * ctx, uint32_t upto_op) {
    struct md_pf_state * pf = ctx->pf;
    if (!pf || !pf->sgp_n) return;
    uint32_t w = 0;
    for (uint32_t e = 0; e < pf->sgp_n; e++) {
        struct md_pf_plan * p = &pf->plan[pf->sgp[e].pl];
        if (p->op_idx > upto_op) { pf->sgp[w++] = pf->sgp[e]; continue; }
        pf->sgp[e].t->data = pf->sgp[e].orig;
        md_pf_release_tile(pf, pf->sgp[e].k);
        atomic_fetch_add_explicit(&p->consumed, 1, memory_order_release);
    }
    pf->sgp_n = w;
    for (uint32_t e = 0; e < w; e++) pf->sgp[e].t->data = (uint64_t) (uintptr_t) pf->rec[pf->sgp[e].k & (MD_PF_TMAX - 1)].ptr;   // kept entries: a shared tensor restored above points to its kept cell again
}

MD_HOTZ
void md_pf_op_end(struct htp_context * ctx, uint32_t op_idx) {
    struct md_pf_state * pf = ctx->pf;
    if (pf && pf->kvw_on && op_idx < MD_PF_MAX_OPS && pf->kvw_of_op[op_idx] >= 0 && atomic_load_explicit(&pf->active, memory_order_relaxed)) {
        // an FA that did not consume its side blocks (fell back): mark them released so the side stream moves on
        const uint32_t f = (uint32_t) pf->kvw_of_op[op_idx];
        if (atomic_load_explicit(&pf->kvw_plan[f].consumed, memory_order_acquire) != pf->kvw_blk0[f + 1] - pf->kvw_blk0[f]) {
            const uint32_t e = pf->kvw_base + pf->kvw_blk0[f + 1];
            unsigned int r = atomic_load_explicit(&pf->kvw_rel, memory_order_acquire);
            while ((int32_t) (e - r) > 0 && !atomic_compare_exchange_weak(&pf->kvw_rel, &r, e)) { }
            pf->kvw_fallback++;
            if (ctx->md_decode) md_pf_fail(pf, 125, op_idx);   // FA left its window blocks
        }
        return;
    }
    if (pf && (ctx->md_tail2 & HTP_T2_SROW) && md_pf_plan_for_op(pf, op_idx)) {   // at the end of a planned GEMV, every static-row record planned up to it was read (the
        // ROPE ones of the ATTF dispatch run at the SET_ROWS op, before the next GEMV); an unread one is a construction error (fold decision and plan disagree): no silent drain
        for (; pf->srow_vk < pf->n_plan && pf->plan[pf->srow_vk].op_idx <= op_idx; pf->srow_vk++) {
            const struct md_pf_plan * s = &pf->plan[pf->srow_vk];
            if (s->kind == 3 && atomic_load_explicit(&s->consumed, memory_order_acquire) != 1) { md_pf_fail(pf, 126, s->op_idx); break; }
        }
    }
    struct md_pf_plan * p = md_pf_plan_for_op(pf, op_idx);
    if (!p) return;
    atomic_store_explicit(&pf->gemv_active, 0, memory_order_release);
    if (md_ss.run) {   // schedule mode: a planned op that did not consume all its items is a table mismatch, never drained
        if (atomic_load_explicit(&p->consumed, memory_order_acquire) != p->n_tiles) { unsigned int z = 0; if (atomic_compare_exchange_strong(&md_ss.abort_site, &z, 0x80000000u | 8u)) { FARF(ERROR, "memdec step: op %u consumed %u of %u items", op_idx, atomic_load(&p->consumed), p->n_tiles); md_pf_fail(pf, 68, op_idx); } }
        return;
    }
    if (atomic_load_explicit(&p->consumed, memory_order_acquire) == p->n_tiles) return;
    // the op did not run the consumer path (error / unexpected path): release its tiles in order
    FARF(ERROR, "memdec: op %u planned but consumed %u of %u tiles, draining", op_idx,
         atomic_load(&p->consumed), p->n_tiles);
    if (atomic_load(&pf->err)) return;
    for (uint32_t k = pf->tile_off + p->tile_base; k < pf->tile_off + p->tile_base + p->n_tiles; k++) {
        struct md_pf_rec * r = &pf->rec[k & (MD_PF_TMAX - 1)];
        uint32_t s, spins = 0;
        while ((int32_t) ((s = atomic_load_explicit(&r->seq, memory_order_acquire)) - k) < 0 || s == 0xffffffffu) {
            if (++spins > (64u << 20)) { md_pf_fail(pf, 3, k); return; }
        }
        if (s == k && !atomic_load_explicit(&r->released, memory_order_acquire)) {
            while (!r->desc->done) { if (++spins > (64u << 20)) { md_pf_fail(pf, 4, k); return; } }
            md_pf_release_tile_agent(pf, k);
        }
    }
}

MD_HOTZ
void md_pf_batch_end(struct htp_context * ctx) {
    struct md_pf_state * pf = ctx->pf;
    md_sd_unbind();   // before any return: the batch's table gets its DDR rope-factor address back (before md_vs_arm copies it)
    if (!pf || !atomic_load_explicit(&pf->active, memory_order_relaxed)) return;
    md_pf_srow_restore(ctx, 0xffffffffu);   // no tensor leaves the batch pointing into the ring
    if (md_ss.run || atomic_load_explicit(&md_ss.abort_site, memory_order_relaxed)) { md_ss_finish(ctx); atomic_store_explicit(&pf->active, 0, memory_order_release); return; }   // schedule mode (also a batch of a failed stream: the old protocol's stop handshake would wait for an agent that is dead)
    atomic_store_explicit(&pf->stop, 1, memory_order_release);
    if (md_dcap_state == 1 && md_dcap_n > 100) md_dcap_state = 2;   // MDDREPLAY: the batch's stream is captured
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    while (!atomic_load_explicit(&pf->stopped, memory_order_acquire)) {
        if (HAP_perf_get_qtimer_count() - t0 > 19200ull * 200) { // 200 ms
            md_pf_fail(pf, 5, pf->tail);
            break;
        }
    }
    atomic_store_explicit(&pf->active, 0, memory_order_release);
}

// memdec: the ops from op_idx on will not run (speculative step given up before its lm_head)
// stop the agent and release every tile it already issued for them once the transfer is done
MD_HOTZ
void md_pf_abort_from(struct htp_context * ctx, uint32_t op_idx) {
    struct md_pf_state * pf = ctx->pf;
    if (!pf || !atomic_load_explicit(&pf->active, memory_order_relaxed)) return;
    uint32_t k = pf->tile_off + pf->n_tiles_total;
    for (uint32_t p = 0; p < pf->n_plan; p++) {
        if (pf->plan[p].op_idx >= op_idx) { k = pf->tile_off + pf->plan[p].tile_base; break; }
    }
    atomic_store_explicit(&pf->stop, 1, memory_order_release);
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    while (!atomic_load_explicit(&pf->stopped, memory_order_acquire)) {
        struct md_pf_rec * r = &pf->rec[k & (MD_PF_TMAX - 1)];
        if ((int32_t) (k - pf->issue_end) < 0 && atomic_load_explicit(&r->seq, memory_order_acquire) == k && r->desc->done) {
            md_pf_release_tile(pf, k);
            k++;
            continue;
        }
        if (HAP_perf_get_qtimer_count() - t0 > 19200ull * 200) { md_pf_fail(pf, 7, k); break; }
        hex_pause();
    }
}

// (HTP_MD2_XCONT): end of a batch whose agent keeps the next step's tiles: pause the agent (no stop / drain)
// (the agent first fills the ring with next-step tiles, without the in-flight cap, then acknowledges)
MD_HOTZ
void md_pf_batch_end_cont(struct htp_context * ctx) {
    struct md_pf_state * pf = ctx->pf;
    if (!pf || !atomic_load_explicit(&pf->active, memory_order_relaxed)) return;
    md_pf_srow_restore(ctx, 0xffffffffu);
    atomic_store_explicit(&pf->ack_now, 0, memory_order_relaxed);   // TAIL (FASTACK)
    atomic_store_explicit(&pf->pause_req, 1, memory_order_release);
    pf->handover = true;
    pf->pause_wait = true;
}

// wait until the agent acknowledged the pause (main thread owns the agent state afterwards)
MD_HOTZ
void md_pf_pause_wait(struct htp_context * ctx) {
    struct md_pf_state * pf = ctx->pf;
    if (!pf || !pf->pause_wait) return;
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    while (!atomic_load_explicit(&pf->paused, memory_order_acquire)) {
        if (HAP_perf_get_qtimer_count() - t0 > 19200ull * 200) { md_pf_fail(pf, 8, pf->tail); break; }
    }
    atomic_store_explicit(&pf->active, 0, memory_order_release);
    pf->pause_wait = false;
}

// (HTP_MD2_XCONT): forget the paused agent's stream: wait for every issued descriptor, then empty the ring
MD_HOTZ
void md_pf_cont_drain(struct htp_context * ctx) {
    struct md_pf_state * pf = ctx->pf;
    if (!pf || !pf->handover) return;
    md_pf_pause_wait(ctx);
    pf->n_drain++;
    // Q4B: the issued descriptors are on the agent thread's DMA chain. A chain that stops on a DMA exception (e.g. a TLB miss
    // of the source page) continues only when that thread executes a DMA instruction; dmpoll on this (main) thread does not
    // service it. After the pause the agent's hook returns early (active = 0), so without `svc` a stalled descriptor never
    // completes (15 s timeout, code 9, then INTERNAL-ERROR). The agent therefore polls its chain while we wait here; a
    // suspended work queue is woken for that time.
    const bool svc = !(ctx->md_f2 & HTP_F2_DRAINOLD);
    bool woke = false;
    if (svc) {
        atomic_store_explicit(&pf->svc, 1, memory_order_release);
        woke = work_queue_resume(ctx->work_queue);
        pf->n_svc_wake += woke;
    }
    const uint32_t M = MD_PF_TMAX - 1;
    for (uint32_t k = pf->done_k; k != pf->issued; k++) {
        volatile dma_descriptor_2d * d = pf->rec[k & M].desc;
        uint32_t spins = 0;
        while (!d->done) { dmpoll(); if (++spins > (64u << 20)) { md_pf_fail(pf, 9, k); break; } }
    }
    {   // side K/V descriptors (kq ring, same chain) of the dropped stream
        dma_ring * kr = pf->kq->ring0;
        uint32_t spins = 0;
        while (kr->pop_idx != kr->push_idx) {
            if (kr->desc[kr->pop_idx].done) { kr->pop_idx = (kr->pop_idx + 1) & kr->idx_mask; continue; }
            dmpoll();
            if (++spins > (64u << 20)) { md_pf_fail(pf, 9, 0xffffu); break; }
        }
        pf->kvw_tq_h = pf->kvw_tq_t;
    }
    {   // probe descriptors (lq ring, same chain) of the dropped stream
        dma_ring * lr = pf->lq->ring0;
        uint32_t spins = 0;
        while (lr->pop_idx != lr->push_idx) {
            if (lr->desc[lr->pop_idx].done) { lr->pop_idx = (lr->pop_idx + 1) & lr->idx_mask; continue; }
            dmpoll();
            if (++spins > (64u << 20)) { md_pf_fail(pf, 9, 0xfffeu); break; }
        }
    }
    if (svc) {
        atomic_store_explicit(&pf->svc, 0, memory_order_release);
        if (woke) work_queue_suspend(ctx->work_queue);
    }
    dma_ring * ar = pf->aq->ring0;
    ar->pop_idx = ar->push_idx;
    pf->done_k = pf->tail = pf->issued;
    pf->inflight_bytes = 0;
    pf->used_units = pf->head_unit = 0;
    md_bt_ret = md_bt_iss;   // drained records count as retired
    pf->handover = false;
}

static inline uint32_t p_bytes_next(const struct md_pf_state * pf) {
    const struct md_pf_plan * p = &pf->plan[pf->cur_p];
    if (p->kind == 2) return p->tile_size;   // one delta-state head
    if (p->kind == 1) {   // (KVS): block cur_ct / 2 (the last one may be partial)
        const uint32_t r0 = (pf->cur_ct >> 1) * MD_KVS_BLOCK;
        return MIN((uint32_t) MD_KVS_BLOCK, p->kv_rows - r0) * p->kv_nb1;
    }
    return p->n_k_tiles * p->tile_size;
}

// smalldma (HTP_F2_SDCNT): see dma-queue.h
volatile uint32_t md_sd_on, md_sd_ph = 3;
uint32_t md_sd_wb[4], md_sd_wait;
static uint32_t md_sd_t[4];
static uint64_t md_sd_last;
MD_HOTZ
void md_sd_phase(uint32_t ph) {
    if (!md_sd_on) return;
    const uint64_t t = hex_get_cycles();   // core cycles (a qtimer read costs ~1 us)
    if (md_sd_last) md_sd_t[md_sd_ph & 3] += (uint32_t) (t - md_sd_last);
    md_sd_last = t;
    md_sd_ph = ph;
}
MD_HOTZ
void md_sd_res(struct htp_context * ctx, uint32_t * res) {
    uint32_t md_sd_n[4] = { 0 }, md_sd_b[4] = { 0 };
    for (uint32_t t = 0; t < ctx->n_threads; t++) {
        dma_ring * r = ctx->dma[t]->ring0;
        for (int i = 0; i < 4; i++) { md_sd_n[i] += r->sd_n[i]; md_sd_b[i] += r->sd_b[i]; r->sd_n[i] = r->sd_b[i] = 0; }
    }
    static uint32_t n_calls;
    if (!md_sd_on) return;
    md_sd_phase(3);
    const bool put = ++n_calls > 3;   // the first batches may carry the startup map in these words
    if (put) res[HTP_MD_RES_SD] = 0x4d445344u;   // 'MDSD'
    for (int i = 0; i < 4 && put; i++) {
        res[HTP_MD_RES_SD + 1 + 4 * i + 0] = md_sd_n[i];
        res[HTP_MD_RES_SD + 1 + 4 * i + 1] = md_sd_b[i];
        res[HTP_MD_RES_SD + 1 + 4 * i + 2] = md_sd_t[i];
        res[HTP_MD_RES_SD + 1 + 4 * i + 3] = md_sd_wb[i];
    }
    if (put) res[HTP_MD_RES_SD + 17] = md_sd_wait;
    if (put) res[HTP_MD_RES_SD + 18] = ctx->pf ? ctx->pf->sd_hits : 0;
    if (put) res[HTP_MD_RES_SD + 19] = ctx->pf ? ctx->pf->sd_miss : 0;
    if (ctx->pf) ctx->pf->sd_hits = ctx->pf->sd_miss = 0;
    for (int i = 0; i < 4; i++) md_sd_t[i] = md_sd_wb[i] = 0;
    md_sd_wait = 0;
    md_sd_last = 0;
}

// TAIL (HTP_TAIL_AGENTRSP): run a pending response job (claimed by CAS: the main thread may settle it itself)
MD_HOT(011) void md_pf_try_rsp(struct htp_context * ctx) {
    struct md_pf_state * pf = ctx->pf;
    unsigned int one = 1;
    if (atomic_load_explicit(&pf->rsp_state, memory_order_acquire) != 1 ||
        !atomic_compare_exchange_strong(&pf->rsp_state, &one, 2u)) return;
    pf->rsp_fn(ctx);
    pf->tl_rsp = md_ticks();
    atomic_store_explicit(&pf->rsp_state, 3u, memory_order_release);
}

// (HTP_LEAF_ON): the agent just pushed a weight descriptor of tb bytes; keep the probe cursor lf_dist weight bytes ahead
// of the issue cursor (same plan order, K/V and state records skipped, wraps with XCONT like the issue cursor). For every lf_seg
// bytes it passes, one 2-D descriptor of 64-B rows at lf_stride (rows inside the weight, stride phase kept across segments of the
// weight) goes onto the agent chain right behind that weight descriptor, if a row lies in a slow chunk of the startup map.
void md_lf_issue(struct md_pf_state * pf, dma_ring * own, uint32_t tb) {   // also called by the Qwen step agent (md-q35.c)
    pf->lf_lead -= tb;
    dma_ring * lr = pf->lq->ring0;
    for (uint32_t guard = 0; pf->lf_lead < (int64_t) pf->lf_dist && guard < 4; guard++) {
        if (pf->lf_p >= pf->n_plan) {
            if (!pf->cont) { pf->lf_lead = (int64_t) 1 << 40; return; }
            pf->lf_p = pf->lf_w = 0; pf->lf_off = 0;
        }
        const struct md_pf_plan * q = &pf->plan[pf->lf_p];
        if (q->kind == 1 && pf->lf_kv) {   // K/V records: rows of K and V of the same positions, lf_seg / 2 bytes each
            const uint64_t kvb = (uint64_t) q->kv_rows * q->kv_nb1;
            const uint64_t half = MIN((uint64_t) pf->lf_seg / 2, kvb - pf->lf_off);
            for (uint32_t x = 0; x < 2; x++) {
                const uint64_t a = q->kv_src[x] + pf->lf_off, lim = MIN(a + half, q->kv_src[x] + kvb - 64);
                uint32_t n = a < lim ? (uint32_t) ((lim - 1 - a) / pf->lf_stride) + 1 : 0;
                if (n > HTP_LEAF_SINK / 64) n = HTP_LEAF_SINK / 64;
                if (!n) continue;
                if (((lr->push_idx + 1) & lr->idx_mask) != lr->pop_idx) {
                    lr->tail = own->tail;
                    dma_ring_push_single_2d(lr, dma_make_data(pf->lf_sink, a), 64, pf->lf_stride, 64, n);
                    own->tail = lr->tail;
                    pf->lf_n++; pf->lf_rows += n;
                } else pf->lf_skip++;
            }
            pf->lf_off += half; pf->lf_lead += (int64_t) (2 * half);
            if (pf->lf_off >= kvb) { pf->lf_off = 0; pf->lf_p++; }
            continue;
        }
        if (q->kind != 0) { pf->lf_p++; pf->lf_w = 0; pf->lf_off = 0; continue; }
        const uint64_t wb = (uint64_t) q->n_ct[pf->lf_w] * q->n_k_tiles * q->tile_size;
        const uint64_t base = q->w_data[pf->lf_w], a0 = base + pf->lf_off;
        const uint64_t seg = MIN((uint64_t) pf->lf_seg, wb - pf->lf_off);
        if (pf->lf_off == 0 || pf->lf_next < a0) pf->lf_next = a0;
        const uint64_t a = pf->lf_next, lim = MIN(a0 + seg, base + wb - 64);
        uint32_t n = a < lim ? (uint32_t) ((lim - 1 - a) / pf->lf_stride) + 1 : 0;
        if (n > HTP_LEAF_SINK / 64) n = HTP_LEAF_SINK / 64;
        if (n && (pf->lf_all || md8_slow(a) || md8_slow(a + (uint64_t) (n - 1) * pf->lf_stride))) {
            if (((lr->push_idx + 1) & lr->idx_mask) != lr->pop_idx) {
                lr->tail = own->tail;
                dma_ring_push_single_2d(lr, dma_make_data(pf->lf_sink, a), 64, pf->lf_stride, 64, n);
                own->tail = lr->tail;
                pf->lf_n++; pf->lf_rows += n;
            } else pf->lf_skip++;
        }
        if (n) pf->lf_next = a + (uint64_t) n * pf->lf_stride;
        pf->lf_off += seg; pf->lf_lead += (int64_t) seg;
        if (pf->lf_off >= wb) { pf->lf_off = 0; if (++pf->lf_w == q->n_w) { pf->lf_w = 0; pf->lf_p++; } }
    }
}


extern volatile uint32_t md_ag_fast_on;   // (MDAGFAST, main.c)
// agent-only ring pushes for the stream issue loop when no diagnostic is on (dx_any false): the same descriptor words as dma_ring_push_single_1d / _2d
// (dma-queue.h), forced inline (the 2-D push was an out-of-line call with stack spills on the agent's hot path), without the ledger / trace / dmlink-timer
// tests (diagnostics that are off: md_led, htp_trace_event_start, md_dml_on, which only ever matches the decode FA thread). The v75 agent shares its core with
// the HVX workers and its per-record instruction count bounds the stream rate.
static inline __attribute__((always_inline)) bool md_ag_push_1d(dma_ring * r, dma_data ddata, size_t size) {
    if (((r->push_idx + 1) & r->idx_mask) == r->pop_idx) return false;
    dma_descriptor_1d * desc = (dma_descriptor_1d *) &r->desc[r->push_idx];
    desc->src  = (uint32_t) ddata.src;
    desc->dst  = (uint32_t) ddata.dst;
    desc->size = size;
    r->data[r->push_idx] = ddata;
    if (size) {
        desc->next = NULL; desc->desc_size = 0; desc->src_bypass = 1; desc->dst_bypass = 1; desc->order = md_dma_order; desc->done = 0;
        asm volatile(" release(%0):at" : : "r"(desc));
        asm volatile(" dmlink(%0, %1)" : : "r"(r->tail), "r"(desc));
        r->tail = (dma_descriptor_2d *) desc;
    } else { desc->desc_size = 0; desc->done = 1; }
    r->push_idx = (r->push_idx + 1) & r->idx_mask;
    return true;
}
static inline __attribute__((always_inline)) bool md_ag_push_2d(dma_ring * r, dma_data ddata, size_t dst_stride, size_t src_stride, size_t row_size, size_t nrows) {
#if __HVX_ARCH__ > 79
    return dma_ring_push_single_2d(r, ddata, dst_stride, src_stride, row_size, nrows);
#else
    if (((r->push_idx + 1) & r->idx_mask) == r->pop_idx) return false;
    dma_descriptor_2d * desc = &r->desc[r->push_idx];
    desc->next = NULL; desc->reserved1 = 0; desc->desc_size = 1; desc->src_bypass = 1; desc->dst_bypass = 1; desc->src_comp = 0; desc->dst_comp = 0;
    desc->order = md_dma_order; desc->done = 0; desc->src_stride = src_stride; desc->dst_stride = dst_stride;
    desc->src = (uint32_t) ddata.src; desc->dst = (uint32_t) ddata.dst; desc->row_size = row_size;
#if __HVX_ARCH__ < 75
    desc->reserved0 = 0; desc->desc_type = 0; desc->nrows = nrows; desc->src_offset = 0; desc->dst_offset = 0;
#else
    desc->reserved0 = 0; desc->desc_type = 9; desc->nrows_lo = (nrows & 0xff); desc->nrows_hi = (nrows >> 8); desc->offset = 0;
#endif
    r->data[r->push_idx] = ddata;
    if (nrows) {
        asm volatile(" release(%0):at" : : "r"(desc));
        asm volatile(" dmlink(%0, %1)" : : "r"(r->tail), "r"(desc));
        r->tail = desc;
    } else { desc->done = 1; }
    r->push_idx = (r->push_idx + 1) & r->idx_mask;
    return true;
#endif
}
// (MDAGFAST): the issue loop's descriptor-form selection with the agent-only pushes (same forms, same words as the generic expression below)
static inline __attribute__((always_inline)) bool md_ag_issue(dma_ring * ar, const struct md_pf_plan * p, struct md_pf_state * pf, struct htp_context * ctx, uint8_t * dst, uint64_t src, size_t tb, uint32_t g) {
    if (p->kind) return md_ag_push_1d(ar, dma_make_data(dst, src), tb);
    if (p->layout == 0) return md_ag_push_2d(ar, dma_make_data(dst, src), p->aligned_tile_size, p->tile_size, p->tile_size, p->n_k_tiles);
    if (p->layout == 2 && pf->d2t == 1) return md_ag_push_2d(ar, dma_make_data(dst, src), tb, tb, tb, 1);
    if (p->layout == 2 && pf->d2t == 2) {
        const uint32_t d2n = p->d2r_q ? p->d2r_q * g : (tb % pf->d2r_row == 0 ? (uint32_t) (tb / pf->d2r_row) : 0u);
        if (d2n && !((ctx->md_fask_blocks & HTP_MD3_SR1D) && (md8_slow_c(src) || md8_slow_c(src + tb - 1))))
            return md_ag_push_2d(ar, dma_make_data(dst, src), pf->d2r_row, pf->d2r_row, pf->d2r_row, d2n);
    }
    return md_ag_push_1d(ar, dma_make_data(dst, src), tb);
}
static uint32_t md_ag_last_src;   // MDHANGMARK: low 32 bits of the source of the last agent descriptor
// HOT: 4 KiB aligned start of the hot text group (sorted first: section .text.hot.md.000)
MD_HOT_ANCHOR void md_hot_anchor(void) { }
MD_HOT(010) void md_pf_agent_hook(void * arg) {
    if (__builtin_expect(md_ord_agent_tid == 0, 0) && (((struct htp_context *) arg)->md_flags & HTP_MD_AGENTX)) md_ord_agent_tid = (uint32_t) qurt_thread_get_id();   // step.ord guard (hex-ord.h)
    struct htp_context * ctx = (struct htp_context *) arg;
    struct md_pf_state * pf = ctx->pf;
    { extern volatile uint32_t md_bw_on; extern void md_bw_agent_step(struct htp_context *); if (__builtin_expect(md_bw_on, 0)) { md_bw_agent_step(ctx); return; } }   // checked bandwidth test (plan diag.bw_check) or the DMA load generator of the HVX compute test
    { extern volatile uint32_t md_hvt_on; if (__builtin_expect(md_hvt_on, 0)) { (void) dmpoll(); hex_pause(); return; } }   // checked HVX compute test: the agent thread only polls
    if (__builtin_expect(md_ss.live, 0)) { md_ss_agent_step(ctx); return; }   // schedule mode (also between the steps of a continued stream)
    { static uint32_t md_ag_n; if ((++md_ag_n & 0xfffu) == 0) md_diag4(MD_DS_AGENT, pf->issued, pf->done_k | (pf->tail << 16), pf->used_units | (atomic_load_explicit(&pf->active, memory_order_relaxed) << 24) | (atomic_load_explicit(&pf->stopped, memory_order_relaxed) << 25) | (atomic_load_explicit(&pf->svc, memory_order_relaxed) << 27), md_ag_last_src); }   // hang diagnostics: agent counters + source of the last descriptor it pushed (every 4096 hook calls)
    if (atomic_load_explicit(&pf->svc, memory_order_acquire)) {   // Q4B: main drains the paused stream: keep this thread's chain going
        pf->dm_status = dmpoll();
        hex_pause();
        return;
    }
    if (!atomic_load_explicit(&pf->active, memory_order_acquire) || atomic_load_explicit(&pf->stopped, memory_order_relaxed)) {
        md_ag_st(pf, 0);
        md_pf_try_rsp(ctx);   // TAIL (AGENTRSP)
        hex_pause();
        return;
    }
    const bool pause = atomic_load_explicit(&pf->pause_req, memory_order_acquire) != 0;   // (XCONT): batch boundary
    // (XCONT): once this step's tiles are all issued, the next step's go out without the in-flight cap
    const bool fill = pause || pf->fill0 || (pf->cont && (int32_t) (pf->issued - (pf->tile_off + pf->n_tiles_total)) >= 0);
    if (pause && atomic_load_explicit(&pf->paused, memory_order_relaxed)) {
        pf->dm_status = dmpoll();   // keep servicing the chain (its descriptors run on)
        md_ag_st(pf, (pf->issued == pf->done_k || pf->rec[(pf->issued - 1) & (MD_PF_TMAX - 1)].desc->done) ? 3u : 0u);
        md_pf_try_rsp(ctx);   // TAIL (AGENTRSP)
        hex_pause();
        return;
    }
    const uint32_t M = MD_PF_TMAX - 1;
    bool progress = false;
    if ((pf->n_hook_calls++ & pf->poll_mask) == 0) pf->dm_status = dmpoll();   // (HTP_MD3_POLL): cadence knob
    if (__builtin_expect(pf->dg_on, 0)) {   // is the engine running whenever a record is pending? (DM0 [1:0]: 0 idle, 1 run, 2 error)
        pf->dx[0]++;
        if (pf->done_k != pf->issued && !pf->rec[pf->done_k & M].desc->done) {
            pf->dx[1]++;
            if ((pf->dm_status & 3u) == 0) pf->dx[2]++; else if ((pf->dm_status & 3u) != 1u) pf->dx[3]++;
        }
        if (pf->dm_status) { pf->dx[4]++; pf->dx[5] |= pf->dm_status; }
    }
    if (atomic_load_explicit(&pf->err, memory_order_relaxed)) {
        // error: stop issuing, just wait for outstanding descriptors so VTCM can be released
        while (pf->done_k != pf->issued && pf->rec[pf->done_k & M].desc->done) pf->done_k++;
        if (pf->done_k == pf->issued) atomic_store_explicit(&pf->stopped, 1, memory_order_release);
        else hex_pause();
        return;
    }

    // 1. completions (in-flight accounting + trace)
    const bool kvw_tr = pf->kvw_tq_h != pf->kvw_tq_t;   // (KVTRACE): side descriptors queued before these records
    // (MDAGFAST): with every per-record diagnostic of the completion / retire loops off, a lean loop (the same accounting: in-flight bytes, done_k)
    if (__builtin_expect(md_ag_fast_on != 0, 1) && !kvw_tr && !pf->dg_on && !md_oled_on && !md_sd_on && !md_bt_en && pf->trace->max_events == 0) {
        uint32_t dk = pf->done_k, ib = pf->inflight_bytes;
        while (dk != pf->issued) {
            const struct md_pf_rec * r = &pf->rec[dk & M];
            if (!r->desc->done) break;
            ib -= r->bytes; dk++;
        }
        if (dk != pf->done_k) { pf->inflight_bytes = ib; pf->done_k = dk; progress = true; }
    }
    while (pf->done_k != pf->issued) {
        struct md_pf_rec * r = &pf->rec[pf->done_k & M];
        if (kvw_tr) {
            bool wait = false;
            while (pf->kvw_tq_h != pf->kvw_tq_t && (int32_t) (pf->kvw_tq[pf->kvw_tq_h & 63].pos - pf->done_k) <= 0) {
                if (!pf->kvw_tq[pf->kvw_tq_h & 63].d->done) { wait = true; break; }
                htp_trace_event_stop(pf->trace, HTP_TRACE_EVT_DMA_PF, (uint16_t) pf->kvw_tq[pf->kvw_tq_h & 63].tinfo);
                pf->kvw_tq_h++;
            }
            if (wait) break;
        }
        if (!r->desc->done) break;
        htp_trace_event_stop(pf->trace, HTP_TRACE_EVT_DMA_PF, (uint16_t) r->tinfo);
        if (__builtin_expect(md_sd_on != 0, 0)) md_sd_wb[md_sd_ph & 3] += r->bytes;   // smalldma
        pf->inflight_bytes -= r->bytes;
        if (__builtin_expect(pf->dg_on, 0)) { pf->br_kb[pf->cur_cls < 6 ? pf->cur_cls : 0] += r->bytes >> 10; pf->bk_kb[r->kind < 3 ? r->kind : 0] += r->bytes >> 10; }
        if (__builtin_expect(md_oled_on, 0)) {   // OPLED: the chain served this record from max(its issue, the previous completion) to now (one chain, in order)
            const uint32_t now = (uint32_t) HAP_perf_get_qtimer_count();
            const uint32_t st = (pf->oled_prev && (int32_t) (pf->oled_prev - r->t_iss) > 0) ? pf->oled_prev : r->t_iss;
            if (r->op < MD_OLED_N && r->spar < 2) { md_oled_sl[r->spar][r->op] = now; md_oled_sy[r->spar][r->op] += (int32_t) (now - st) > 0 ? now - st : 0; }
            pf->oled_prev = now;
        }
        pf->done_k++;
        progress = true;
    }
    while (pf->kvw_tq_h != pf->kvw_tq_t && (int32_t) (pf->kvw_tq[pf->kvw_tq_h & 63].pos - pf->done_k) <= 0 &&
           pf->kvw_tq[pf->kvw_tq_h & 63].d->done) {   // (KVTRACE): side descriptors after the last completed record
        htp_trace_event_stop(pf->trace, HTP_TRACE_EVT_DMA_PF, (uint16_t) pf->kvw_tq[pf->kvw_tq_h & 63].tinfo);
        pf->kvw_tq_h++;
    }
    // Q35WB (HTP_IDLE_AGWB): delta-state write-backs of the running GDN op on this chain (before the K/V ring retire below:
    // a descriptor the kq ring pops in this call has been seen done here first)
    if (atomic_load_explicit(&pf->wb_on, memory_order_acquire)) {
        const uint32_t wti = 0x6000u | MIN(pf->wb_bytes >> 7, 0x1fffu);   // KVTRACE info of a write-back (bits 13 + 14, bytes / 128)
        while (pf->wb_done != pf->wb_next && pf->wb_d[pf->wb_done]->done) {
            if (ctx->md_flags2 & HTP_MD2_KVTRACE) htp_trace_event_stop(pf->trace, HTP_TRACE_EVT_DMA_PF, (uint16_t) wti);
            if (ctx->md_vbcfg & 0x04000000u) {   // MDGDNCHK D: the DDR row of the head after its write-back completed
                struct gc_ent * e = gc_find(pf->wb_dst + (uint64_t) pf->wb_done * pf->wb_bytes, 0);
                if (e && pf->wb_bytes == 65536) {
                    const uint8_t * row = (const uint8_t *) (uintptr_t) (pf->wb_dst + (uint64_t) pf->wb_done * pf->wb_bytes);
                    const uint32_t wvm = atomic_load_explicit(&e->wv, memory_order_acquire);
                    for (uint32_t s = 0; s < GC_NS; s++) {
                        if (!(wvm >> s & 1)) continue;
                        hex_l2flush((void *) (row + s * 4096), GC_SBYTES);
                        const uint32_t d = gc_sum(row + s * 4096);
                        e->d[s] = d; gc_cnt[4]++;
                        if (d != e->w[s]) {
                            gc_cnt[2]++;
                            uint32_t z = 0; atomic_compare_exchange_strong((_Atomic uint32_t *) &gc_cnt[6], &z, (2u << 28) | ((e->step & 0xffff) << 12) | ((pf->wb_done & 63) << 6) | s);
                            if (gc_nlog++ < 48) FARF(ERROR, "MDGDNCHK W!=D layer %u step %u head %u sample %u: %08x %08x", e->layer, e->step, pf->wb_done, s, e->w[s], d);
                        }
                    }
                    atomic_fetch_or_explicit(&e->dv, wvm, memory_order_release);
                }
            }
            md_pf_release_tile_agent(pf, pf->wb_rk0 + pf->wb_done);   // agent thread: the record was read by its own polled DMA
            if (__builtin_expect(pf->dg_on, 0)) { pf->bk_kb[3] += pf->wb_bytes >> 10; pf->wbl_tk += (uint32_t) (HAP_perf_get_qtimer_count() - pf->wbl_t0[pf->wb_done & 63]); pf->wbl_kb += pf->wbl_kb0[pf->wb_done & 63]; pf->wbl_n++; }
            pf->wb_done++;
            progress = true;
        }
        if (pf->wb_next != pf->wb_n) {
            const uint32_t rdy = atomic_load_explicit(&pf->wb_ready, memory_order_acquire) >> pf->wb_next;
            uint32_t av = 0;
            while (pf->wb_next + av < pf->wb_n && ((rdy >> av) & 1)) av++;
            if (av && (av >= pf->wb_group || pf->wb_next + av == pf->wb_n)) {
                dma_ring * kr0 = pf->kq->ring0;
                dma_ring * own0 = ctx->dma[pf->agent_id]->ring0;
                kr0->tail = own0->tail;
                md_dma_order = (ctx->md_vbcfg & 0x00800000u) ? 1u : 0u;   // MDGDNORD: write-backs ordered as well
                for (uint32_t x = 0; x < av; x++) {
                    const uint32_t h = pf->wb_next;
                    struct md_pf_rec * r = &pf->rec[(pf->wb_rk0 + h) & M];
                    volatile dma_descriptor_2d * d = &kr0->desc[kr0->push_idx];
                    if (!dma_ring_push_single_2d(kr0, dma_make_data(pf->wb_dst + (uint64_t) h * pf->wb_bytes, r->ptr),
                                                 pf->wb_bytes, pf->wb_bytes, pf->wb_bytes, 1)) break;   // ring full: next call
                    pf->wb_d[h] = d;
                    if (__builtin_expect(pf->dg_on, 0)) { pf->wbl_t0[h & 63] = HAP_perf_get_qtimer_count(); pf->wbl_kb0[h & 63] = (pf->inflight_bytes + (pf->wb_next - pf->wb_done) * pf->wb_bytes + pf->wb_bytes) >> 10; }
                    if (ctx->md_flags2 & HTP_MD2_KVTRACE) htp_trace_event_start(pf->trace, HTP_TRACE_EVT_DMA_PF, (uint16_t) wti);
                    pf->wb_next++;
                    pf->n_wb_desc++;
                }
                md_dma_order = 0;
                own0->tail = kr0->tail;
                progress = true;
            }
        }
        if (pf->wb_done == pf->wb_n) atomic_store_explicit(&pf->wb_on, 0, memory_order_release);
    }

    // 2. retire released tiles in order (frees ring space and the descriptor entry)
    dma_ring * ar = pf->aq->ring0;
    while (pf->tail != pf->done_k) {
        struct md_pf_rec * r = &pf->rec[pf->tail & M];
        if (!atomic_load_explicit(&r->released, memory_order_acquire)) break;
        pf->used_units -= r->units;
        if (__builtin_expect(md_bt_en, 0)) md_bt_ret += r->bytes;
        ar->pop_idx = (ar->pop_idx + r->dpop) & ar->idx_mask;   // one descriptor per merged group
        pf->tail++;
        progress = true;
    }
    if (pf->used_units == 0) pf->head_unit = 0;
    if (pf->fill0 && (int32_t) (pf->tail - pf->fill0_k) > 0) pf->fill0 = false;   // TAIL (FILL0): consumption started

    // retire finished K/V copies (in order)
    dma_ring * kr = pf->kq->ring0;
    while (kr->pop_idx != kr->push_idx && kr->desc[kr->pop_idx].done) {
        kr->pop_idx = (kr->pop_idx + 1) & kr->idx_mask;
    }
    dma_ring * lr = pf->lq->ring0;   // finished probes
    while (lr->pop_idx != lr->push_idx && lr->desc[lr->pop_idx].done) lr->pop_idx = (lr->pop_idx + 1) & lr->idx_mask;

    if (atomic_load_explicit(&pf->stop, memory_order_acquire)) {
        if (pf->tail == pf->issued && kr->pop_idx == kr->push_idx && lr->pop_idx == lr->push_idx) {
            for (; pf->kvw_tq_h != pf->kvw_tq_t; pf->kvw_tq_h++)   // (KVTRACE): the rest of the side descriptors (all done)
                htp_trace_event_stop(pf->trace, HTP_TRACE_EVT_DMA_PF, (uint16_t) pf->kvw_tq[pf->kvw_tq_h & 63].tinfo);
            atomic_store_explicit(&pf->stopped, 1, memory_order_release);
        }
        else if (!progress) hex_pause();
        return;
    }

    // (HTP_MD2_FAKV): K/V blocks of the running decode FA, ahead of further weight tiles
    if (atomic_load_explicit(&pf->fakv_fx, memory_order_relaxed)) {
        const uintptr_t fx = atomic_exchange_explicit(&pf->fakv_fx, (uintptr_t) 0, memory_order_acq_rel);
        if (fx) { md_fa_agent_issue((void *) fx); progress = true; }
    }

    // (HTP_MD_KVPF): K/V views of the next decode FA, ahead of further weight tiles
    if (pf->kv_next < pf->n_kv) {
        struct md_kv_item * it = &pf->kv[pf->kv_next];
        if (atomic_load_explicit(&pf->cur_op, memory_order_acquire) > it->trigger) {
            unsigned int z = 0;
            if (atomic_compare_exchange_strong(&it->state, &z, 3u)) {   // 3 = being issued
                dma_ring * own = ctx->dma[pf->agent_id]->ring0;
                uint8_t * dk = pf->kv_buf;
                uint8_t * dv = pf->kv_buf + hex_align_up(it->k_bytes, 128);
                kr->tail = own->tail;
                volatile dma_descriptor_2d * d0 = &kr->desc[kr->push_idx];
                bool ok = dma_ring_push_single_2d(kr, dma_make_data(dk, it->k_src), it->k_bytes, it->k_bytes, it->k_bytes, 1);
                volatile dma_descriptor_2d * d1 = &kr->desc[kr->push_idx];
                ok = ok && dma_ring_push_single_2d(kr, dma_make_data(dv, it->v_src), it->v_bytes, it->v_bytes, it->v_bytes, 1);
                own->tail = kr->tail;
                if (!ok) md_pf_fail(pf, 6, pf->kv_next);
                it->kd = d0; it->vd = d1;
                atomic_store_explicit(&it->state, 1, memory_order_release);   // publishes kd / vd
            }
            pf->kv_next++;
            progress = true;
        }
    }

    // (HTP_RING_*): K/V blocks of the decode FAs into free window slots, ahead of every later weight descriptor
    bool kvw_capped = false;
    if (pf->kvw_on && pf->kvw_issued != pf->kvw_base + pf->kvw_total) {
        const uint32_t end = pf->kvw_base + pf->kvw_total;
        const uint32_t rel = atomic_load_explicit(&pf->kvw_rel, memory_order_acquire);
        if ((int32_t) (rel - pf->kvw_issued) > 0) pf->kvw_issued = rel;   // blocks of an FA that fell back (released by op_end)
        dma_ring * own0 = ctx->dma[pf->agent_id]->ring0;
        for (uint32_t n = 0; n < 2 && !pause && pf->kvw_issued != end && pf->kvw_issued - rel < pf->kvw_slots; n++) {
            if (((kr->push_idx + 1) & kr->idx_mask) == kr->pop_idx || ((kr->push_idx + 2) & kr->idx_mask) == kr->pop_idx) break;
            if (pf->kvw_tq_t - pf->kvw_tq_h > 62) break;
            const uint32_t sb = pf->kvw_issued, j = sb - pf->kvw_base;
            while (pf->kvw_fa_cur + 1 < pf->kvw_n_fa && j >= pf->kvw_blk0[pf->kvw_fa_cur + 1]) pf->kvw_fa_cur++;
            const struct md_pf_plan * q = &pf->kvw_plan[pf->kvw_fa_cur];
            const uint32_t r0 = (j - pf->kvw_blk0[pf->kvw_fa_cur]) * MD_KVS_BLOCK;
            const uint32_t kb = MIN((uint32_t) MD_KVS_BLOCK, q->kv_rows - r0) * q->kv_nb1;
            const uint32_t slot = sb % pf->kvw_slots;
            uint8_t * dst = pf->kvw_buf + (size_t) slot * HTP_RING_SLOT;
            const uint64_t off = (uint64_t) r0 * q->kv_nb1;
            kr->tail = own0->tail;
            volatile dma_descriptor_2d * kd = &kr->desc[kr->push_idx];
            bool ok = dma_ring_push_single_1d(kr, dma_make_data(dst, q->kv_src[0] + off), kb);
            volatile dma_descriptor_2d * vd = &kr->desc[kr->push_idx];
            ok = ok && dma_ring_push_single_1d(kr, dma_make_data(dst + (size_t) MD_KVS_BLOCK * q->kv_nb1, q->kv_src[1] + off), kb);
            own0->tail = kr->tail;
            if (!ok) { md_pf_fail(pf, 10, sb); break; }
            if (ctx->md_flags2 & HTP_MD2_KVTRACE) {   // bits 13 + 14 = side K/V block, bytes / 128
                const uint32_t ti = 0x6000u | MIN(kb >> 7, 0x1fffu);
                for (uint32_t x = 0; x < 2; x++) {
                    htp_trace_event_start(pf->trace, HTP_TRACE_EVT_DMA_PF, (uint16_t) ti);
                    pf->kvw_tq[pf->kvw_tq_t & 63].pos = pf->issued;
                    pf->kvw_tq[pf->kvw_tq_t & 63].tinfo = ti;
                    pf->kvw_tq[pf->kvw_tq_t & 63].d = x ? vd : kd;
                    pf->kvw_tq_t++;
                }
            }
            pf->kvw_slot[slot].kd = kd;
            pf->kvw_slot[slot].vd = vd;
            atomic_store_explicit(&pf->kvw_slot[slot].seq, sb, memory_order_release);
            pf->kvw_issued++;
            progress = true;
        }
        // weight in-flight cap while the side stream still feeds the FA whose QKV GEMV has started (K/V queue behind it)
        kvw_capped = pf->kvw_cap && !fill && pf->kvw_issued != end &&
                     (pf->kvw_always || atomic_load_explicit(&pf->cur_op, memory_order_acquire) >= pf->kvw_trig[pf->kvw_fa_cur]);
    }

    // 3. issue
    bool bounded = !fill && !atomic_load_explicit(&pf->gemv_active, memory_order_acquire) &&
                    atomic_load_explicit(&pf->shared_op, memory_order_acquire) && !(ctx->md_f2 & HTP_F2_FAYIELD);   // 3b
    if (bounded && (ctx->md_flags & HTP_MD_FAUNB) && work_queue_hook_tasks(ctx->work_queue) != pf->agent_tasks_at_op) {
        bounded = false; // the agent already ran its job of the shared op: nothing of that op queues behind it any more
    }
    dma_ring * own = ctx->dma[pf->agent_id]->ring0;
    bool blocked = pf->issued == pf->issue_end;   // nothing (more) to issue: the agent may compute instead
    const uint32_t st_iss0 = pf->issued;
    if (__builtin_expect(pf->dg_on, 0) && pf->issued != pf->issue_end && pf->dg_busy &&
        (pf->issued == pf->done_k || pf->rec[(pf->issued - 1) & M].desc->done)) {   // the chain ran dry since the last call that left it busy
        pf->dg[0]++; pf->dg[1] += (uint32_t) (HAP_perf_get_qtimer_count() - pf->dg_t_busy); pf->dg_busy = 0;
    }
    uint32_t sm_c = 7;   // SMAP: why the loop stopped (7 = nothing left to issue)
    // every per-descriptor diagnostic switch of the issue loop folded into one register (they change only at batch boundaries / trace start
    // the v75 agent shares its core with the HVX workers and pays every load)
    const bool dx_any = pf->dg_on || MD_TRC_LIVE() || md_dcap_state == 1 || pf->lf_on || pf->tl_on || pf->chk_ring || md_oled_on ||
                        (ctx->md_flags2 & HTP_MD2_KVTRACE) || pf->trace->max_events != 0;
    const bool ag_fast = md_ag_fast_on && !dx_any && !md_led_on && !(ar->trace && ar->trace->max_events);   // (GGML_HEXAGON_MDAGFAST, default off): agent-only pushes
    for (uint32_t n_new = 0; n_new < pf->issue_max && pf->issued != pf->issue_end; n_new++) {
        // MDOPSCOPE (md_vbcfg bit 6, ladder rung "Rop"): operator-scoped transfers. A descriptor is issued only while the main thread
        // runs the op it belongs to (op_idx == cur_op): no transfer crosses an operator boundary, neither to the next op nor to the next step.
        // Inside the op the transfer stays tile-streamed. Bytes, kernels and order of computation are unchanged.
        if (__builtin_expect(ctx->md_vbcfg & 0x40u, 0) && pf->cur_p < pf->n_plan &&
            pf->plan[pf->cur_p].op_idx != atomic_load_explicit(&pf->cur_op, memory_order_acquire)) { sm_c = 3; if (pause) blocked = true; break; }   // at a batch end (XCONT pause) the agent acknowledges at once: no next-step fill
        const uint32_t bytes = p_bytes_next(pf);
        if (bounded && pf->inflight_bytes && pf->inflight_bytes + bytes > pf->inflight) { sm_c = 3; break; }
        if (!fill && pf->qcap && pf->inflight_bytes && pf->inflight_bytes + bytes > pf->qcap) { sm_c = 4; break; }
        if (kvw_capped && pf->inflight_bytes && pf->inflight_bytes + bytes > pf->kvw_cap) { sm_c = 5; break; }
        if (pf->issued - pf->tail >= pf->tmax) { blocked = true; pf->fill0 = false; sm_c = 1; break; }
        const struct md_pf_plan * p = &pf->plan[pf->cur_p];
        // (HTP_MD3_MERGE): up to 1 + merge contiguous split ct-rows of the same weight in one descriptor
        uint32_t g = 1;
        if (p->layout == 2 && pf->merge) {
            g = MIN(1 + pf->merge, p->n_ct[pf->cur_w] - pf->cur_ct);
            g = MIN(g, pf->issue_end - pf->issued);
            g = MIN(g, pf->tmax - (pf->issued - pf->tail));
            if (bounded) while (g > 1 && pf->inflight_bytes + g * bytes > pf->inflight) g--;
            if (!fill && pf->qcap) while (g > 1 && pf->inflight_bytes + g * bytes > pf->qcap) g--;
            if (kvw_capped) while (g > 1 && pf->inflight_bytes + g * bytes > pf->kvw_cap) g--;
        }
        uint32_t at = pf->head_unit, waste = 0;
        if (at + g * p->units > pf->ring_units) {
            const uint32_t gf = (pf->ring_units - at) / p->units;   // ct-rows that still fit before the ring end
            if (gf >= 1) g = gf; else { waste = pf->ring_units - at; at = 0; }
        }
        if (p->kind == 1 && pf->kts_delta) {   // tile records start on a 2 KiB boundary (HMX mxmem tiles); the pad units belong to the record (released with it)
            const uint32_t pad = (uint32_t) ((2048u - (((uintptr_t) pf->ring + (size_t) at * MD_PF_UNIT) & 2047u)) & 2047u) / MD_PF_UNIT;
            if (at + pad + p->units > pf->ring_units) { waste += pf->ring_units - at; at = 0; }   // ring base is 2 KiB aligned (pf_base = vtcm + op area)
            else { at += pad; waste += pad; }
        }
        while (g > 1 && pf->used_units + waste + g * p->units > pf->ring_units) g--;
        if (pf->used_units + waste + g * p->units > pf->ring_units) { blocked = true; pf->fill0 = false; sm_c = 0; break; }

        uint8_t * dst = pf->ring + (size_t) at * MD_PF_UNIT;
        if (p->kind == 2 && pf->cur_ct == 0) ((struct md_pf_plan *) p)->gdn_ipar = pf->iss_par;   // Q35IDLE RSPP
        const uint64_t src = p->kind == 2 ? p->kv_src[(ctx->md_idle & HTP_IDLE_RSPP) ? (pf->iss_par & 1) : 0] + (uint64_t) pf->cur_ct * p->tile_size   // delta-state head
            : p->kind == 1   // (KVS): K block / V block
            ? p->kv_src[pf->cur_ct & 1] + (uint64_t) (pf->cur_ct >> 1) * MD_KVS_BLOCK * p->kv_nb1
            : p->w_data[pf->cur_w] + (uint64_t) pf->cur_ct * p->n_k_tiles * p->tile_size;
        volatile dma_descriptor_2d * d = &ar->desc[ar->push_idx];

        if (p->kind == 2 && (ctx->md_vbcfg & 0x01000000u) && (atomic_load_explicit(&pf->wb_on, memory_order_acquire) || pf->kq->ring0->pop_idx != pf->kq->ring0->push_idx)) { sm_c = 6; break; }   // MDGDNSYNC: a state read waits until every write-back / side copy of the chain is done
        const bool ord1 = p->kind == 2 && (ctx->md_vbcfg & 0x00800000u);   // the global is written only around an ordered push
        if (ord1) md_dma_order = 1u;   // MDGDNORD: the state record read is ordered after the previous descriptors (read-after-write on the state rows)
        uint32_t d2n = 0;   // D2R rows of this descriptor
        // one HW chain per thread: link after whatever this thread queued last (its own op DMAs included)
        ar->tail = own->tail;
        const size_t tb = p->kind ? (size_t) bytes : (size_t) p->tile_size * p->n_k_tiles * g;
        const bool pushed = __builtin_expect(ag_fast, 1) ? md_ag_issue(ar, p, pf, ctx, dst, src, tb, g)   // (MDAGFAST)
            : p->kind ? dma_ring_push_single_1d(ar, dma_make_data(dst, src), tb)
            : p->layout == 0
            ? dma_ring_push_single_2d(ar, dma_make_data(dst, src), p->aligned_tile_size, p->tile_size, p->tile_size, p->n_k_tiles)
            : (p->layout == 2 && pf->d2t == 1) ? dma_ring_push_single_2d(ar, dma_make_data(dst, src), tb, tb, tb, 1)   // (HTP_MD3_D2T)
            : (p->layout == 2 && pf->d2t == 2 && (d2n = p->d2r_q ? p->d2r_q * g : (tb % pf->d2r_row == 0 ? (uint32_t) (tb / pf->d2r_row) : 0u)) != 0 &&   // precomputed rows (division only for a plan whose ct-row is not a row multiple)
               !((ctx->md_fask_blocks & HTP_MD3_SR1D) && (md8_slow_c(src) || md8_slow_c(src + tb - 1))))   // 1-D in slow chunks (last-chunk cache)
                  ? dma_ring_push_single_2d(ar, dma_make_data(dst, src), pf->d2r_row, pf->d2r_row, pf->d2r_row, d2n)   // (HTP_MD3_D2R)
            : dma_ring_push_single_1d(ar, dma_make_data(dst, src), tb);   // (T1D) / (split)
        if (ord1) md_dma_order = 0;
        if (!pushed) {
            sm_c = 2;
            break;
        }
        own->tail = ar->tail;
        pf->n_desc++;
        md_ag_last_src = (uint32_t) src;
        if (__builtin_expect(dx_any, 0)) {   // diagnostics of the issued descriptor (one register test when all are off)
        if (__builtin_expect(pf->dg_on, 0) && ar->desc[(ar->push_idx - 1) & ar->idx_mask].desc_size == 1) pf->dx[3]++;   // 2-D descriptors issued (the rest are 1-D)
        if (MD_TRC_LIVE()) { volatile dma_descriptor_2d * pdt = &ar->desc[(ar->push_idx - 1) & ar->idx_mask]; md_te(TE_ISS, pf->n_desc & 0xffff, md8_chunk_ext(p->kind ? 0 : src) | (pdt->desc_size == 1 ? 0x40u : 0u), (uint32_t) hex_get_cycles()); }   // debug trace (old protocol: issue only; arg: chunk | slow 0x80 | 2-D 0x40)
        if (md_dcap_state == 1 && md_dcap_n < MD_DCAP_MAX) {   // MDDREPLAY capture: the exact descriptor stream of one decode step (one iss_par period)
            struct md_dcap_ent * ce = &md_dcap[md_dcap_n++];
            ce->src = (uint32_t) src; ce->dst = (uint32_t) (uintptr_t) dst; ce->tb = (uint32_t) tb; ce->kind = (uint16_t) p->kind;
            volatile dma_descriptor_2d * pd = &ar->desc[(ar->push_idx - 1) & ar->idx_mask];   // the descriptor as pushed
            if (pd->desc_size == 1) {
                ce->shape = 1; ce->row = pd->row_size; ce->src_stride = pd->src_stride; ce->dst_stride = pd->dst_stride;
#if __HVX_ARCH__ < 75
                ce->rows = pd->nrows;
#else
                ce->rows = pd->nrows_lo | ((uint32_t) pd->nrows_hi << 8);
#endif
            } else { ce->shape = 0; ce->rows = 1; ce->row = (uint32_t) tb; ce->dst_stride = 0; ce->src_stride = 0; }
        }
        if (pf->lf_on && (p->kind == 0 || (p->kind == 1 && pf->lf_kv))) md_lf_issue(pf, own, (uint32_t) tb);
        if (pf->tl_on && !pause && !pf->tl_first) pf->tl_first = md_ticks();   // TAIL trace: first issue of the step
        }   // (dx_any)

        for (uint32_t i = 0; i < g; i++) {
            struct md_pf_rec * r = &pf->rec[pf->issued & M];
            // with MDKVTRACE the trace info carries the record's bytes / 128 (bit 14 = K/V record of KVS) instead of the index
            r->tinfo = (__builtin_expect(dx_any, 0) && (ctx->md_flags2 & HTP_MD2_KVTRACE))
                ? ((p->kind == 1 ? 0x4000u : p->kind == 2 ? 0x2000u : 0u) | ((uint32_t) bytes >> 7 > 0x1fffu ? 0x1fffu : (uint32_t) bytes >> 7))
                : (pf->issued & 0x7fff);
            if (__builtin_expect(dx_any, 0)) htp_trace_event_start(pf->trace, HTP_TRACE_EVT_DMA_PF, (uint16_t) r->tinfo);
            r->ptr   = dst + (size_t) i * p->units * MD_PF_UNIT;
            if (__builtin_expect(dx_any, 0) && pf->chk_ring != 0) {   // C2: the new tile's bytes must not overlap a tile that is issued and not yet released
                const uint8_t * a = r->ptr; const size_t len = bytes;   // bytes the DMA writes (units also hold wrap waste and padding)
                const bool inj = pf->chk_ring == 2 && pf->issued == 500;
                for (uint32_t j = pf->tail; j != pf->issued; j++) {
                    const struct md_pf_rec * o = &pf->rec[j & M];
                    if (atomic_load_explicit(&o->released, memory_order_acquire) && !inj) continue;
                    if (inj ? (j == pf->issued - 1) : (a < o->ptr + o->bytes && o->ptr < a + len)) { md_pf_fail(pf, 20, j); break; }
                }
            }
            r->desc  = d;
            r->units = (i == 0 ? waste : 0) + p->units;
            r->bytes = bytes;
            r->kind  = p->kind;
            if (__builtin_expect(dx_any, 0) && md_oled_on) {   // OPLED: the op and step of the record, first issue and bytes of the op in this step
                const uint32_t op = p->op_idx < MD_OLED_N ? p->op_idx : MD_OLED_N - 1, sp = pf->iss_step & 1u, now = (uint32_t) HAP_perf_get_qtimer_count();
                r->op = (uint16_t) op; r->spar = (uint16_t) sp; r->t_iss = now;
                if (!md_oled_sb[sp][op]) md_oled_sf[sp][op] = now;
                md_oled_sb[sp][op] += bytes;
            }
            r->dpop  = (i == g - 1) ? 1 : 0;
            pf->inflight_bytes += bytes;
            if (__builtin_expect(md_bt_en, 0)) md_bt_iss += bytes;
            atomic_store_explicit(&r->released, 0, memory_order_relaxed);
            atomic_store_explicit(&r->seq, pf->issued, memory_order_release);
            pf->issued++;
            if (++pf->cur_ct == p->n_ct[pf->cur_w]) {
                pf->cur_ct = 0;
                if (++pf->cur_w == p->n_w) { pf->cur_w = 0; if (++pf->cur_p == pf->n_plan && pf->cont) { pf->cur_p = 0; pf->iss_par ^= 1; pf->iss_step++; } }
            }
        }
        pf->head_unit   = at + g * p->units;
        pf->used_units += waste + g * p->units;
        progress = true;
    }
    md_ag_st(pf, (pf->issued != st_iss0 || !blocked || !(pf->issued == pf->done_k || pf->rec[(pf->issued - 1) & M].desc->done)) ? 0u : pf->issued == pf->issue_end ? 2u : 1u);   // chain empty and nothing issued in this call
    if (__builtin_expect(pf->dg_on, 0)) {   // stamp the calls that leave the chain busy
        pf->dg_busy = !(pf->issued == pf->done_k || pf->rec[(pf->issued - 1) & M].desc->done);
        if (pf->st_kind == 1) {   // window-full idle by op class (time between two consecutive calls that both end window-full)
            const uint64_t nw = HAP_perf_get_qtimer_count();
            if (pf->wf_prev) pf->wf[pf->cur_cls < 6 ? pf->cur_cls : 0] += (uint32_t) (nw - pf->wf_t);
            pf->wf_t = nw; pf->wf_prev = 1;
        } else pf->wf_prev = 0;
        if (pf->dg_busy) {
            pf->dg_t_busy = HAP_perf_get_qtimer_count();
            if (pf->br_prev) {
                pf->br_tk[pf->cur_cls < 6 ? pf->cur_cls : 0] += (uint32_t) (pf->dg_t_busy - pf->br_t);
                pf->bk_tk[pf->bk_prev < 3 ? pf->bk_prev : 0] += (uint32_t) (pf->dg_t_busy - pf->br_t);   // the interval belongs to the record that was at the head when it began
            }
            pf->bk_prev = pf->done_k != pf->issued ? pf->rec[pf->done_k & M].kind : 0;
            pf->br_t = pf->dg_t_busy; pf->br_prev = 1;
        } else pf->br_prev = 0;
    }
    if (__builtin_expect(pf->sm_on, 0) && md_sm_batches >= MD_SM_B0 &&
        (pf->sm_kind || (pf->issued == st_iss0 && (pf->issued == pf->done_k || pf->rec[(pf->issued - 1) & M].desc->done)))) {   // SMAP: the interval from a call that left the chain empty to this call goes to that call's bin; the timer is read only around empty-chain calls (smap1 read it on every call: +0.1 ms on 0.8B)
        const uint64_t nw = HAP_perf_get_qtimer_count();
        if (pf->sm_kind) {
            const uint32_t dt = (uint32_t) (nw - pf->sm_t0);
            md_sm_t[pf->sm_pos][pf->sm_cause] += dt; md_sm_n[pf->sm_pos][pf->sm_cause]++;
            if (pf->sm_cause <= 2 && pf->sm_con < MD_OLED_N) md_sm_ct[pf->sm_con] += dt;
        }
        pf->sm_kind = pf->issued == st_iss0 && (pf->issued == pf->done_k || pf->rec[(pf->issued - 1) & M].desc->done);   // chain empty, nothing issued in this call
        if (pf->sm_kind) {
            const uint32_t op = pf->issued != pf->issue_end && pf->cur_p < pf->n_plan ? pf->plan[pf->cur_p].op_idx : MD_OLED_N - 1;
            pf->sm_pos = op < MD_OLED_N ? op : MD_OLED_N - 1; pf->sm_cause = sm_c; pf->sm_con = atomic_load_explicit(&pf->cur_op, memory_order_relaxed); pf->sm_t0 = nw;
        }
    }
    if (__builtin_expect(md_bt_on, 0)) {   // buffer-state sample (period elapsed, consumer op changed, or blocked / chain-empty state changed)
        const uint32_t now = (uint32_t) (HAP_perf_get_qtimer_count() - md_bt_t0);
        const uint32_t op = atomic_load_explicit(&pf->cur_op, memory_order_relaxed);
        const uint32_t emp = pf->issued == pf->done_k || pf->rec[(pf->issued - 1) & M].desc->done;
        const uint32_t k = (op < 511 ? op : 511) | ((sm_c & 7u) << 9) | ((blocked ? 1u : 0u) << 12) | (emp << 13);
        if (now - md_bt_lt >= md_bt_per || ((k ^ md_bt_lk) & 0x31ffu)) {
            const uint32_t ub = pf->used_units * (MD_PF_UNIT / 128), ib = pf->inflight_bytes >> 7;
            md_bt_put((262u << 16) | k, now, ((ub > 0xffffu ? 0xffffu : ub) << 16) | (ib > 0xffffu ? 0xffffu : ib));
            md_bt_lt = now; md_bt_lk = k;
        }
    }
    if (pause) {
        // ring full (or this step's and the next step's tiles all issued): hand the state to the main thread
        if ((blocked || pf->issued == pf->issue_end || atomic_load_explicit(&pf->ack_now, memory_order_acquire)) &&   // TAIL (FASTACK)
            !atomic_load_explicit(&pf->wb_on, memory_order_acquire)) {   // Q35WB: write-backs first
            if (pf->tl_on) { pf->tl_paused = md_ticks(); pf->tl_iss_paused = pf->issued; }   // TAIL trace
            atomic_store_explicit(&pf->paused, 1, memory_order_release);
        }
        return;
    }
    {   // MDKVTRACE: one event per ring-full entry (edge), info = bytes in flight / 128 at that moment
        static bool blk_prev = false;
        if (blocked && !blk_prev && (ctx->md_flags2 & HTP_MD2_KVTRACE)) {
            const uint32_t ib = pf->inflight_bytes >> 7; htp_trace_event_start(pf->trace, HTP_TRACE_EVT_MD_AGBLK, (uint16_t) (ib > 0xffffu ? 0xffffu : ib)); htp_trace_event_stop(pf->trace, HTP_TRACE_EVT_MD_AGBLK, (uint16_t) (ib > 0xffffu ? 0xffffu : ib));
        }
        blk_prev = blocked;
    }
    if (blocked && atomic_load_explicit(&pf->rsp_state, memory_order_relaxed) == 1) md_pf_try_rsp(ctx);   // TAIL (AGENTRSP): ring full
    if (ctx->md_flags & HTP_MD_AGENTX) {
        // HVX-less agent thread (v75 5th thread): no GEMV tiles, no HVX of any kind on this thread
    } else if (__builtin_expect(pf->dg_on, 0) && blocked && (ctx->md_vbcfg & 0x20000 || !ctx->md_vbrsv || pf->inflight_bytes >= ctx->md_vbrsv * 1024u)) {   // the same agent tile, timed
        const uint64_t t0 = HAP_perf_get_qtimer_count();
        if (md_gemv_agent_tile(ctx)) {
            const uint32_t dt = (uint32_t) (HAP_perf_get_qtimer_count() - t0);
            pf->dg[2]++; pf->dg[3] += dt;
            if (pf->issued == pf->done_k || pf->rec[(pf->issued - 1) & M].desc->done) { pf->dg[4]++; pf->dg[5] += dt; }
            progress = true;
        }
    } else if (blocked && (ctx->md_vbcfg & 0x20000 || !ctx->md_vbrsv || pf->inflight_bytes >= ctx->md_vbrsv * 1024u) && md_gemv_agent_tile(ctx)) {   // MDAGMIN (A/B): the agent computes a tile only while >= MDAGMIN KiB are in flight
        progress = true;
    } else if ((ctx->md_idle & HTP_IDLE_AGTAIL) && pf->inflight_bytes >= pf->agtail_min && md_gemv_agent_tail(ctx)) {
        progress = true;   // Q35IDLE (AGTAIL): last-round tile of the running GEMV while the chain has enough bytes in flight
    }
    if (!progress) {
        asm volatile(" pause(#16)\n");
    }
}

// ---------------------------------------------------------------------------------------------------------------
// (HTP_MD_ROWDIRTY): SET_ROWS writes a few rows of a large cache view; only those rows need dirty tracking
// ---------------------------------------------------------------------------------------------------------------
#include "htp-tensor.h"

#define MD_ROWDIRTY_MAX 8

MD_HOTZ
bool md_set_rows_rowdirty_ok(const struct htp_ops_context * octx) {
    const struct htp_tensor * s0 = octx->src[0];
    const struct htp_tensor * s1 = octx->src[1];
    const struct htp_tensor * d  = octx->dst;
    if (!s0 || !s1 || !d) return false;
    if (s1->type != HTP_TYPE_I32 && s1->type != HTP_TYPE_I64) return false;
    if (!s1->ne[1] || !s1->ne[2]) return false;
    return (uint64_t) s0->ne[1] * s0->ne[2] * s0->ne[3] <= MD_ROWDIRTY_MAX;
}

MD_HOTZ
static uint32_t md_set_rows_dirty_rows(const struct htp_ops_context * octx, struct htp_tensor * rows,
                                       const struct htp_tensor ** rp, uint32_t n);

MD_HOTZ
void md_set_rows_mark_dirty(struct htp_context * ctx, const struct htp_ops_context * octx) {
    struct htp_tensor rows[MD_ROWDIRTY_MAX];
    const struct htp_tensor * rp[MD_ROWDIRTY_MAX];
    const uint32_t n = md_set_rows_dirty_rows(octx, rows, rp, 0);
    for (uint32_t i = 0; i < n; i += HTP_OP_MAX_OUTPUTS) {
        htp_tensor_dirty_all(ctx, rp + i, MIN(HTP_OP_MAX_OUTPUTS, n - i));
    }
}

// both SET_ROWS of a folded pair (rows of a and b in one table update when they fit)
MD_HOTZ
void md_set_rows_mark_dirty2(struct htp_context * ctx, const struct htp_ops_context * a, const struct htp_ops_context * b) {
    struct htp_tensor rows[2 * MD_ROWDIRTY_MAX];
    const struct htp_tensor * rp[2 * MD_ROWDIRTY_MAX];
    uint32_t n = md_set_rows_dirty_rows(a, rows, rp, 0);
    n = md_set_rows_dirty_rows(b, rows, rp, n);
    for (uint32_t i = 0; i < n; i += HTP_OP_MAX_OUTPUTS) {
        htp_tensor_dirty_all(ctx, rp + i, MIN(HTP_OP_MAX_OUTPUTS, n - i));
    }
}

static uint32_t md_set_rows_dirty_rows(const struct htp_ops_context * octx, struct htp_tensor * rows,
                                       const struct htp_tensor ** rp, uint32_t n) {
    const struct htp_tensor * s0 = octx->src[0];
    const struct htp_tensor * s1 = octx->src[1];
    const struct htp_tensor * d  = octx->dst;
    for (uint32_t i03 = 0; i03 < s0->ne[3]; i03++) {
        for (uint32_t i02 = 0; i02 < s0->ne[2]; i02++) {
            for (uint32_t i = 0; i < s0->ne[1]; i++) {
                const uint32_t i11 = i02 % s1->ne[1];
                const uint32_t i12 = i03 % s1->ne[2];
                const uintptr_t a = (uintptr_t) (s1->data + (uint64_t) i * s1->nb[0] + (uint64_t) i11 * s1->nb[1] + (uint64_t) i12 * s1->nb[2]);
                const int64_t idx = s1->type == HTP_TYPE_I64 ? *(const int64_t *) a : (int64_t) *(const int32_t *) a;
                if (idx < 0 || (uint64_t) idx >= d->ne[1]) continue;   // the op skips invalid indices too
                memset(&rows[n], 0, sizeof(rows[n]));
                rows[n].data = d->data + (uint64_t) idx * d->nb[1] + (uint64_t) i02 * d->nb[2] + (uint64_t) i03 * d->nb[3];
                rows[n].size = d->nb[1];
                rp[n] = &rows[n];
                n++;
            }
        }
    }
    return n;
}

// ---------------------------------------------------------------------------------------------------------------
// memdec: op fusion for decode. The host flags op i MD_SKIP and op i + 1 MD_PRE* when the intermediate tensor
// (dst of op i) has no other consumer. The DSP folds the pair only if this check passes; otherwise both ops run
// unfused (op i writes its dst as usual), so a failed check never changes results.
#include "rope-ops.h"
#include "set-rows-ops.h"

static inline const struct htp_tensor * md_t(const struct htp_tensor * tens, uint16_t i) {
    return i == 0xffff ? NULL : &tens[i];
}

MD_HOTZ
static inline bool md_f32_row(const struct htp_tensor * t, uint32_t ne0) {
    return t && t->type == HTP_TYPE_F32 && t->ne[0] == ne0 && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1 &&
           t->nb[0] == sizeof(float) && (t->data & 3) == 0;
}

static inline uint32_t md_op_threads(const struct htp_context * ctx) {
    return ((ctx->md_flags & HTP_MD_XPF_DED) && ctx->n_threads > 2) ? ctx->n_threads - 1 : ctx->n_threads;
}

static uint32_t md_fuse_planning = 0;   // md_pf_batch_begin's static-row planner evaluates the fold of op i before op i + 1 is planned
MD_HOTZ
bool md_fuse_ok(struct htp_context * ctx, const struct htp_op_desc * ops, const struct htp_tensor * tens, uint32_t i, uint32_t n_ops) {
    if (!(ctx->md_flags & HTP_MD_FUSE) || i + 1 >= n_ops || ctx->mdev.count > 1) return false;
    const struct htp_op_desc * a = &ops[i];
    const struct htp_op_desc * b = &ops[i + 1];
    if (!(a->flags & HTP_OPFLAGS_MD_SKIP) || (a->flags & (HTP_OPFLAGS_MD_PRENORM | HTP_OPFLAGS_MD_PREGLU | HTP_OPFLAGS_MD_PRESR))) return false;
    const uint32_t fb = b->flags;

    if (fb & (HTP_OPFLAGS_MD_PRENORM | HTP_OPFLAGS_MD_PREGLU)) {
        const struct htp_tensor * ad = md_t(tens, a->dst[0]);
        if (!ad) return false;
        if (b->opcode == HTP_OP_MUL_MAT || b->opcode == HTP_OP_MUL_MAT_ADD || b->opcode == HTP_OP_MUL_MAT_NX) {
            struct md_pf_state * pf = ctx->pf;
            if ((!md_fuse_planning && !md_pf_plan_for_op(pf, i + 1)) || !pf->md_fuse) return false;   // the record planner asks before op i + 1 has its plan entry (a GEMV the plan cannot stream fails 123 there)
            const struct htp_mm_kernel_params * kp = (const struct htp_mm_kernel_params *) b->kernel_params;
            const uint32_t n_w = b->opcode == HTP_OP_MUL_MAT_NX ? kp->n_weights : 1;
            if (n_w == 0 || n_w >= HTP_OP_MAX_INPUTS) return false;
            const struct htp_tensor * act = md_t(tens, b->src[n_w]);
            if (!act || act->data != ad->data) return false;
            const uint32_t K = act->ne[0];
            if (!md_f32_row(act, K) || !md_f32_row(ad, K) || (K % QK_Q8_0_TILED) != 0) return false;
            if (fb & HTP_OPFLAGS_MD_PRENORM) {
                if (a->opcode != HTP_OP_RMS_NORM_MUL) return false;
                return md_f32_row(md_t(tens, a->src[0]), K) && md_f32_row(md_t(tens, a->src[1]), K) &&
                       2 * K * sizeof(float) <= pf->fuse_bytes;
            }
            if (a->opcode != HTP_OP_GLU_SWIGLU) return false;
            return md_f32_row(md_t(tens, a->src[0]), K) && md_f32_row(md_t(tens, a->src[1]), K) &&
                   2 * K * sizeof(float) <= pf->fuse_bytes;
        }
        if (b->opcode == HTP_OP_ROPE && (fb & HTP_OPFLAGS_MD_PRENORM) && a->opcode == HTP_OP_RMS_NORM_MUL) {
            const struct htp_tensor * x = md_t(tens, a->src[0]);
            const struct htp_tensor * g = md_t(tens, a->src[1]);
            const struct htp_tensor * r = md_t(tens, b->src[0]);
            if (!x || !g || !r || r->data != ad->data) return false;
            if (x->type != HTP_TYPE_F32 || r->type != HTP_TYPE_F32 || g->type != HTP_TYPE_F32) return false;
            for (int d = 0; d < 4; d++) if (x->ne[d] != r->ne[d] || x->ne[d] != ad->ne[d]) return false;
            if (x->nb[0] != sizeof(float) || (x->ne[0] % 32) != 0 || (x->data & 3) || (x->nb[1] & 3)) return false;
            if (!md_f32_row(g, x->ne[0])) return false;
            const struct htp_rope_kernel_params * rk = (const struct htp_rope_kernel_params *) b->kernel_params;
            if (rk->src0_row_size_aligned < x->ne[0] * sizeof(float)) return false;
            return hex_align_up(rk->vtcm_size, 128) + hex_align_up(x->ne[0] * sizeof(float), 128) <= ctx->vtcm_size;
        }
        return false;
    }

    if ((fb & HTP_OPFLAGS_MD_PRESR) && a->opcode == HTP_OP_SET_ROWS && b->opcode == HTP_OP_SET_ROWS) {
        const struct htp_tensor * a0 = md_t(tens, a->src[0]), * a1 = md_t(tens, a->src[1]), * ad = md_t(tens, a->dst[0]);
        const struct htp_tensor * b0 = md_t(tens, b->src[0]), * b1 = md_t(tens, b->src[1]), * bd = md_t(tens, b->dst[0]);
        if (!a0 || !a1 || !ad || !b0 || !b1 || !bd) return false;
        if (a0->type != HTP_TYPE_F32 || b0->type != HTP_TYPE_F32 || a0->ne[0] != b0->ne[0] || ad->type != bd->type) return false;
        if (ad->type != HTP_TYPE_F32 && ad->type != HTP_TYPE_F16 && ad->type != HTP_TYPE_Q8_0) return false;
        if ((a1->type != HTP_TYPE_I32 && a1->type != HTP_TYPE_I64) || (b1->type != HTP_TYPE_I32 && b1->type != HTP_TYPE_I64)) return false;
        const struct htp_set_rows_kernel_params * ka = (const struct htp_set_rows_kernel_params *) a->kernel_params;
        const struct htp_set_rows_kernel_params * kb = (const struct htp_set_rows_kernel_params *) b->kernel_params;
        if (ka->n_threads <= 0 || kb->n_threads <= 0 || (uint32_t) (ka->n_threads + kb->n_threads) > md_op_threads(ctx)) return false;
        // the two ops must be independent: B reads nothing A writes and vice versa
        const uint64_t ad0 = ad->data, ad1 = ad->data + ad->size, bd0 = bd->data, bd1 = bd->data + bd->size;
        if ((b0->data < ad1 && ad0 < b0->data + b0->size) || (b1->data < ad1 && ad0 < b1->data + b1->size)) return false;
        if ((a0->data < bd1 && bd0 < a0->data + a0->size) || (a1->data < bd1 && bd0 < a1->data + a1->size)) return false;
        if (ad0 < bd1 && bd0 < ad1) return false;
        struct htp_set_rows_vtcm_layout L;
        htp_set_rows_vtcm_layout_build(&L, ad->type, a0->ne[0], ka->n_threads + kb->n_threads);
        return L.total_bytes <= ctx->vtcm_size;
    }
    return false;
}
static bool md_fuse_ok_plan(struct htp_context * ctx, const struct htp_op_desc * ops, const struct htp_tensor * tens, uint32_t i, uint32_t n_ops) {
    md_fuse_planning = 1; const bool r = md_fuse_ok(ctx, ops, tens, i, n_ops); md_fuse_planning = 0; return r;
}

MD_HOTZ
const uint8_t * md_fuse_decide(struct htp_context * ctx, const struct htp_op_desc * ops, const struct htp_tensor * tens, uint32_t n_ops) {
    struct md_pf_state * pf = ctx->pf;
    if (!pf || !(ctx->md_flags & HTP_MD_FUSE) || n_ops > MD_PF_MAX_OPS) return NULL;
    if ((ctx->md_flags & HTP_MD_SAMEBATCH) && ctx->md_plan_id != 0 && pf->fuse_id == ctx->md_plan_id && pf->fuse_n_ops == n_ops) {
        return pf->fuse_ok;
    }
    for (uint32_t i = 0; i < n_ops; i++) {
        pf->fuse_ok[i] = (ops[i].flags & HTP_OPFLAGS_MD_SKIP) && md_fuse_ok(ctx, ops, tens, i, n_ops);
    }
    pf->fuse_id    = ctx->md_plan_id;
    pf->fuse_n_ops = n_ops;
    return pf->fuse_ok;
}

// ---------------------------------------------------------------------------------------------------------------
// memdec (HTP_MD2_ATTF): attention preparation of one layer in one dispatch.
// Pattern (after the folds): j-5 q_norm (MD_SKIP) -> j-4 ROPE q (MD_PRENORM) -> j-3 k_norm (MD_SKIP) -> j-2 ROPE k
// (MD_PRENORM) -> j-1 SET_ROWS K (MD_SKIP) -> j SET_ROWS V (MD_PRESR). ROPE q and ROPE k are deferred; at op j one
// work-queue job runs workers 0..2: norm+RoPE of the q rows, worker 3: norm+RoPE of the k rows and then SET_ROWS K
// (on its own DMA queue, after its RoPE output DMA completed), worker 4: SET_ROWS V. Every row is computed by the same
// functions as the separate ops (rope_job_f32, set_rows_thread_dma_*), so the results are unchanged.
size_t md_rope_ctx_size(void);
int    md_rope_prepare(struct htp_ops_context * octx, void * rctx, uint8_t * vtcm_base, float * gamma_dst, uint32_t ith_off, uint32_t n_workers);
int    md_rope_prepare_ff(struct htp_ops_context * octx, void * rctx, uint8_t * vtcm_base, float * ff_dst, uint32_t ith_off, uint32_t n_workers);
void   md_rope_job(unsigned int nth, unsigned int ith, void * rctx);
size_t md_set_rows_ctx_size(void);
int    md_set_rows_prepare(struct htp_ops_context * octx, void * mem, work_queue_func_t * f, uint32_t n_layout, uint8_t * vtcm_base, uint32_t ith_off);

// workers of the one dispatch: 5 (3 for the q rows, 1 for k + SET_ROWS K, 1 for SET_ROWS V) with 5 op threads (v79), 4 (2 q workers) with 4 op threads
// (v75 with the HVX-less scalar agent); set by md_attf_decide from the op thread count
static uint32_t md_attf_nw_cur = 5;
#define MD_ATTF_NW md_attf_nw_cur
#define MD_ATTF_QW (md_attf_nw_cur - 2)
#define MD_ATTF_NN 0xa77   // LLAMA: md_attf_vtcm selector of the no-norm pattern (llama arch: no q/k norm, RoPE with freq factors)

MD_HOTZ
static void md_octx_setup(struct htp_ops_context * o, struct htp_context * ctx, const struct htp_op_desc * ops,
                          const struct htp_tensor * tens, uint32_t idx) {
    const struct htp_op_desc * op = &ops[idx];
    memset(o, 0, sizeof(*o));
    o->ctx = ctx;
    memcpy(o->op_params, op->params, sizeof(o->op_params));
    memcpy(o->kernel_params, op->kernel_params, sizeof(o->kernel_params));
    o->flags         = op->flags;
    o->op            = op->opcode;
    o->n_threads     = ctx->n_threads;
    o->n_threads_div = ctx->n_threads_div;
    if ((ctx->md_flags & HTP_MD_XPF_DED) && ctx->n_threads > 2) {
        o->n_threads     = ctx->n_threads - 1;
        o->n_threads_div = ctx->n_threads_m1_div;
    }
    o->op_idx  = idx;
    o->md_tens = tens;
    o->status  = HTP_STATUS_OK;
    for (uint32_t i = 0; i < HTP_OP_MAX_INPUTS; i++)  o->src[i]  = op->src[i] == 0xffff ? NULL : &tens[op->src[i]];
    for (uint32_t i = 0; i < HTP_OP_MAX_OUTPUTS; i++) o->dsts[i] = op->dst[i] == 0xffff ? NULL : &tens[op->dst[i]];
}

static inline bool md_rng_overlap(const struct htp_tensor * a, const struct htp_tensor * b) {
    return a && b && a->data < b->data + b->size && b->data < a->data + a->size;
}

MD_HOTZ
static uint32_t md_attf_vtcm(const struct htp_op_desc * ops, const struct htp_tensor * tens, uint32_t j, size_t * off_k, size_t * off_g, size_t * off_sr,
                             uint32_t q8) {
    // F16 pattern: RoPE q at j - 4, RoPE k at j - 2; Q8 pattern (q8 != 0): j - 7, j - 3
    // LLAMA no-norm pattern (q8 == MD_ATTF_NN): RoPE q at j - 3, RoPE k at j - 2, two gamma-sized slots hold the freq factors
    const bool nn = q8 == MD_ATTF_NN;
    const struct htp_rope_kernel_params * kq = (const struct htp_rope_kernel_params *) ops[j - (nn ? 3 : (q8 ? 7 : 4))].kernel_params;
    const struct htp_rope_kernel_params * kk = (const struct htp_rope_kernel_params *) ops[j - (nn ? 2 : (q8 ? 3 : 2))].kernel_params;
    size_t off = hex_align_up((size_t) kq->spad_per_thread * MD_ATTF_QW, 128);
    *off_k = off;
    off += hex_align_up((size_t) kk->spad_per_thread, 128);
    *off_g = off;
    off += 2 * 1024;                                    // two gammas (<= 256 floats each) / LLAMA: two freq-factor vectors (<= 1 KiB each)
    *off_sr = off;
    const struct htp_tensor * d = &tens[ops[j].dst[0]];
    const struct htp_tensor * s0 = &tens[ops[j].src[0]];
    struct htp_set_rows_vtcm_layout L;
    htp_set_rows_vtcm_layout_build(&L, d->type, s0->ne[0], MD_ATTF_NW);
    return (uint32_t) (off + L.total_bytes);
}

MD_HOTZ
const uint8_t * md_attf_decide(struct htp_context * ctx, const struct htp_op_desc * ops, const struct htp_tensor * tens, uint32_t n_ops,
                               const uint8_t * fz) {
    struct md_pf_state * pf = ctx->pf;
    if (!pf || !fz || !(ctx->md_flags2 & HTP_MD2_ATTF) || n_ops > MD_PF_MAX_OPS || ctx->mdev.count > 1) return NULL;
    md_attf_nw_cur = md_op_threads(ctx) >= 5 ? 5 : 4;
    if ((ctx->md_flags & HTP_MD_SAMEBATCH) && ctx->md_plan_id != 0 && pf->attf_id == ctx->md_plan_id && pf->attf_n_ops == n_ops) {
        return pf->attf;
    }
    memset(pf->attf, 0, n_ops);
    if (md_op_threads(ctx) < 4) { pf->attf_id = 0; return pf->attf; }
    for (uint32_t j = 5; j < n_ops; j++) {
        const struct htp_op_desc * o5 = &ops[j - 5], * o4 = &ops[j - 4], * o3 = &ops[j - 3], * o2 = &ops[j - 2], * o1 = &ops[j - 1], * o0 = &ops[j];
        if (o0->opcode != HTP_OP_SET_ROWS || !(o0->flags & HTP_OPFLAGS_MD_PRESR) || !fz[j - 1]) continue;
        if (o1->opcode != HTP_OP_SET_ROWS || !(o1->flags & HTP_OPFLAGS_MD_SKIP)) continue;
        if (o2->opcode != HTP_OP_ROPE || !(o2->flags & HTP_OPFLAGS_MD_PRENORM) || !fz[j - 3]) continue;
        if (o3->opcode != HTP_OP_RMS_NORM_MUL || !(o3->flags & HTP_OPFLAGS_MD_SKIP)) continue;
        if (o4->opcode != HTP_OP_ROPE || !(o4->flags & HTP_OPFLAGS_MD_PRENORM) || !fz[j - 5]) continue;
        if (o5->opcode != HTP_OP_RMS_NORM_MUL || !(o5->flags & HTP_OPFLAGS_MD_SKIP)) continue;
        if (o4->src[2] != 0xffff || o2->src[2] != 0xffff) continue;                  // no freq factors
        const struct htp_tensor * qd = md_t(tens, o4->dst[0]), * kd = md_t(tens, o2->dst[0]);
        const struct htp_tensor * sk0 = md_t(tens, o1->src[0]), * sv0 = md_t(tens, o0->src[0]);
        const struct htp_tensor * skd = md_t(tens, o1->dst[0]), * svd = md_t(tens, o0->dst[0]);
        if (!qd || !kd || !sk0 || !sv0 || !skd || !svd) continue;
        if (sk0->data < kd->data || sk0->data + sk0->size > kd->data + kd->size) continue;   // SET_ROWS K reads RoPE k
        // nothing of the later ops reads RoPE q's output, and RoPE outputs / cache rows do not alias other inputs
        bool ok = true;
        const struct htp_op_desc * later[4] = { o3, o2, o1, o0 };
        for (int a = 0; a < 4 && ok; a++)
            for (int i = 0; i < HTP_OP_MAX_INPUTS && ok; i++) if (md_rng_overlap(md_t(tens, later[a]->src[i]), qd)) ok = false;
        for (int i = 0; i < HTP_OP_MAX_INPUTS && ok; i++) {
            const struct htp_tensor * t = md_t(tens, o0->src[i]);
            if (md_rng_overlap(t, kd) || md_rng_overlap(t, skd)) ok = false;
        }
        for (int i = 0; i < HTP_OP_MAX_INPUTS && ok; i++) {
            const struct htp_tensor * t5 = md_t(tens, o5->src[i]), * t4 = md_t(tens, o4->src[i]);
            const struct htp_tensor * t3 = md_t(tens, o3->src[i]), * t2 = md_t(tens, o2->src[i]);
            if (md_rng_overlap(t5, skd) || md_rng_overlap(t5, svd) || md_rng_overlap(t4, skd) || md_rng_overlap(t4, svd) ||
                md_rng_overlap(t3, skd) || md_rng_overlap(t3, svd) || md_rng_overlap(t2, skd) || md_rng_overlap(t2, svd) ||
                md_rng_overlap(t3, qd) || md_rng_overlap(t2, qd)) ok = false;
        }
        if (!ok) continue;
        const struct htp_tensor * xq = md_t(tens, o5->src[0]), * xk = md_t(tens, o3->src[0]);
        if (!xq || !xk || xq->ne[0] > 256 || xk->ne[0] > 256) continue;            // gamma slots of 1 KiB
        size_t ok_, og, osr;
        if (md_attf_vtcm(ops, tens, j, &ok_, &og, &osr, 0) > ctx->vtcm_size) continue;
        pf->attf[j - 4] = 1; pf->attf[j - 2] = 1; pf->attf[j] = 2;
        j += 5;
    }
    // option 3 (Qwen3.5, plan fuse attf_arena): the q norm is its own op (MD_ROWNORM at j - 5, not part of the group), so the pattern is j-4 ROPE q (no
    // prenorm) -> j-3 RMS_NORM_MUL k (MD_SKIP) -> j-2 ROPE k (MD_PRENORM) -> j-1 SET_ROWS K (MD_SKIP) -> j SET_ROWS V (MD_PRESR); code 5 at op j
    for (uint32_t j = 5; j < n_ops && (ctx->md_popt & 8u); j++) {
        const struct htp_op_desc * o5 = &ops[j - 5], * o4 = &ops[j - 4], * o3 = &ops[j - 3], * o2 = &ops[j - 2], * o1 = &ops[j - 1], * o0 = &ops[j];
        if (pf->attf[j] || pf->attf[j - 1] || pf->attf[j - 2] || pf->attf[j - 3] || pf->attf[j - 4]) continue;
        if (o0->opcode != HTP_OP_SET_ROWS || !(o0->flags & HTP_OPFLAGS_MD_PRESR) || !fz[j - 1]) continue;
        if (o1->opcode != HTP_OP_SET_ROWS || !(o1->flags & HTP_OPFLAGS_MD_SKIP)) continue;
        if (o2->opcode != HTP_OP_ROPE || !(o2->flags & HTP_OPFLAGS_MD_PRENORM) || !fz[j - 3]) continue;
        if (o3->opcode != HTP_OP_RMS_NORM_MUL || !(o3->flags & HTP_OPFLAGS_MD_SKIP)) continue;
        if (o4->opcode != HTP_OP_ROPE || (o4->flags & HTP_OPFLAGS_MD_MASK)) continue;
        if (o5->opcode != HTP_OP_MD_ROWNORM) continue;
        if (o4->src[2] != 0xffff || o2->src[2] != 0xffff) continue;                  // no freq factors
        const struct htp_tensor * qd = md_t(tens, o4->dst[0]), * kd = md_t(tens, o2->dst[0]);
        const struct htp_tensor * sk0 = md_t(tens, o1->src[0]), * sv0 = md_t(tens, o0->src[0]);
        const struct htp_tensor * skd = md_t(tens, o1->dst[0]), * svd = md_t(tens, o0->dst[0]);
        if (!qd || !kd || !sk0 || !sv0 || !skd || !svd) continue;
        if (sk0->data < kd->data || sk0->data + sk0->size > kd->data + kd->size) continue;   // SET_ROWS K reads RoPE k
        bool ok = true;
        const struct htp_op_desc * later[4] = { o3, o2, o1, o0 };
        for (int a = 0; a < 4 && ok; a++)
            for (int i = 0; i < HTP_OP_MAX_INPUTS && ok; i++) if (md_rng_overlap(md_t(tens, later[a]->src[i]), qd)) ok = false;
        for (int i = 0; i < HTP_OP_MAX_INPUTS && ok; i++) {
            const struct htp_tensor * t = md_t(tens, o0->src[i]);
            if (md_rng_overlap(t, kd) || md_rng_overlap(t, skd)) ok = false;
        }
        for (int i = 0; i < HTP_OP_MAX_INPUTS && ok; i++) {
            const struct htp_tensor * t4 = md_t(tens, o4->src[i]), * t3 = md_t(tens, o3->src[i]), * t2 = md_t(tens, o2->src[i]);
            if (md_rng_overlap(t4, skd) || md_rng_overlap(t4, svd) || md_rng_overlap(t3, skd) || md_rng_overlap(t3, svd) || md_rng_overlap(t2, skd) || md_rng_overlap(t2, svd) ||
                md_rng_overlap(t3, qd) || md_rng_overlap(t2, qd)) ok = false;
        }
        if (!ok) continue;
        const struct htp_tensor * xk = md_t(tens, o3->src[0]);
        if (!xk || xk->ne[0] > 256) continue;                                        // gamma slot of 1 KiB
        size_t ok_, og, osr;
        if (md_attf_vtcm(ops, tens, j, &ok_, &og, &osr, 0) > ctx->vtcm_size) continue;
        pf->attf[j - 4] = 1; pf->attf[j - 2] = 1; pf->attf[j] = 5;
        j += 5;
    }
    // LLAMA (HTP_MD2_ATTF, llama arch): no q/k norm, so the pattern is j-3 ROPE q -> j-2 ROPE k -> j-1 SET_ROWS K (MD_SKIP) -> j SET_ROWS V
    // (MD_PRESR); the RoPEs may carry freq factors (llama3 rope scaling; DMA'd to the layout's freq-factor slots). Code 4 at op j.
    for (uint32_t j = 3; j < n_ops; j++) {
        const struct htp_op_desc * o3 = &ops[j - 3], * o2 = &ops[j - 2], * o1 = &ops[j - 1], * o0 = &ops[j];
        if (pf->attf[j] || pf->attf[j - 1] || pf->attf[j - 2] || pf->attf[j - 3]) continue;
        if (o0->opcode != HTP_OP_SET_ROWS || !(o0->flags & HTP_OPFLAGS_MD_PRESR) || !fz[j - 1]) continue;
        if (o1->opcode != HTP_OP_SET_ROWS || !(o1->flags & HTP_OPFLAGS_MD_SKIP)) continue;
        if (o2->opcode != HTP_OP_ROPE || (o2->flags & HTP_OPFLAGS_MD_MASK)) continue;
        if (o3->opcode != HTP_OP_ROPE || (o3->flags & HTP_OPFLAGS_MD_MASK)) continue;
        const struct htp_tensor * qd = md_t(tens, o3->dst[0]), * kd = md_t(tens, o2->dst[0]);
        const struct htp_tensor * sk0 = md_t(tens, o1->src[0]), * sv0 = md_t(tens, o0->src[0]);
        const struct htp_tensor * skd = md_t(tens, o1->dst[0]), * svd = md_t(tens, o0->dst[0]);
        if (!qd || !kd || !sk0 || !sv0 || !skd || !svd) continue;
        if (sk0->data < kd->data || sk0->data + sk0->size > kd->data + kd->size) continue;   // SET_ROWS K reads RoPE k
        if (o3->src[2] != 0xffff && md_t(tens, o3->src[2])->ne[0] * 4 > 1024) continue;      // freq-factor slots of 1 KiB
        if (o2->src[2] != 0xffff && md_t(tens, o2->src[2])->ne[0] * 4 > 1024) continue;
        // nothing of the later ops reads RoPE q's output, and RoPE outputs / cache rows do not alias other inputs
        bool ok = true;
        const struct htp_op_desc * later[3] = { o2, o1, o0 };
        for (int a = 0; a < 3 && ok; a++)
            for (int i = 0; i < HTP_OP_MAX_INPUTS && ok; i++) if (md_rng_overlap(md_t(tens, later[a]->src[i]), qd)) ok = false;
        for (int i = 0; i < HTP_OP_MAX_INPUTS && ok; i++) {
            const struct htp_tensor * t = md_t(tens, o0->src[i]);
            if (md_rng_overlap(t, kd) || md_rng_overlap(t, skd)) ok = false;
        }
        for (int i = 0; i < HTP_OP_MAX_INPUTS && ok; i++) {
            const struct htp_tensor * t3 = md_t(tens, o3->src[i]), * t2 = md_t(tens, o2->src[i]);
            if (md_rng_overlap(t3, skd) || md_rng_overlap(t3, svd) || md_rng_overlap(t2, skd) || md_rng_overlap(t2, svd) ||
                md_rng_overlap(t2, qd)) ok = false;
        }
        if (!ok) continue;
        size_t ok_, og, osr;
        if (md_attf_vtcm(ops, tens, j, &ok_, &og, &osr, MD_ATTF_NN) > ctx->vtcm_size) continue;
        pf->attf[j - 3] = 1; pf->attf[j - 2] = 1; pf->attf[j] = 4;
        j += 3;
    }
    // (HTP_MD2_ATTFQ): the same with llama.cpp's KV rotation (quantized KV) between them
    // norm q | RoPE q | MUL_MAT(H, q) | MUL_MAT(H, v) | norm k | RoPE k | MUL_MAT(H, k) | SET_ROWS K | SET_ROWS V
    pf->attfq_dbg = 0; pf->attfq_n = 0;
    for (uint32_t j = 8; (ctx->md_flags2 & HTP_MD2_ATTFQ) && j < n_ops; j++) {
        const struct htp_op_desc * o[9];
        for (int a = 0; a < 9; a++) o[a] = &ops[j - a];   // o[0] = SET_ROWS V ... o[8] = norm q
        if (o[0]->opcode != HTP_OP_SET_ROWS || !(o[0]->flags & HTP_OPFLAGS_MD_PRESR) || !fz[j - 1]) continue;
        pf->attfq_dbg += 0x10000u;   // candidates seen
        if (o[1]->opcode != HTP_OP_SET_ROWS || !(o[1]->flags & HTP_OPFLAGS_MD_SKIP)) { pf->attfq_dbg = (pf->attfq_dbg & 0xffff0000u) | 2; continue; }
        if (o[2]->opcode != HTP_OP_MUL_MAT || o[2]->params[1] != 1) { pf->attfq_dbg = (pf->attfq_dbg & 0xffff0000u) | 3; continue; }   // GGML_HINT_SRC0_IS_HADAMARD
        if (o[3]->opcode != HTP_OP_ROPE || !(o[3]->flags & HTP_OPFLAGS_MD_PRENORM) || !fz[j - 4]) { pf->attfq_dbg = (pf->attfq_dbg & 0xffff0000u) | 4; continue; }
        if (o[4]->opcode != HTP_OP_RMS_NORM_MUL || !(o[4]->flags & HTP_OPFLAGS_MD_SKIP)) { pf->attfq_dbg = (pf->attfq_dbg & 0xffff0000u) | 5; continue; }
        if (o[5]->opcode != HTP_OP_MUL_MAT || o[5]->params[1] != 1) { pf->attfq_dbg = (pf->attfq_dbg & 0xffff0000u) | 6; continue; }
        if (o[6]->opcode != HTP_OP_MUL_MAT || o[6]->params[1] != 1) { pf->attfq_dbg = (pf->attfq_dbg & 0xffff0000u) | 7; continue; }
        if (o[7]->opcode != HTP_OP_ROPE || !(o[7]->flags & HTP_OPFLAGS_MD_PRENORM) || !fz[j - 8]) { pf->attfq_dbg = (pf->attfq_dbg & 0xffff0000u) | 8; continue; }
        if (o[8]->opcode != HTP_OP_RMS_NORM_MUL || !(o[8]->flags & HTP_OPFLAGS_MD_SKIP)) { pf->attfq_dbg = (pf->attfq_dbg & 0xffff0000u) | 9; continue; }
        if (o[7]->src[2] != 0xffff || o[3]->src[2] != 0xffff) { pf->attfq_dbg = (pf->attfq_dbg & 0xffff0000u) | 10; continue; }                   // no freq factors
        const struct htp_tensor * qd = md_t(tens, o[7]->dst[0]), * kd = md_t(tens, o[3]->dst[0]);
        const struct htp_tensor * hq = md_t(tens, o[6]->src[0]), * xq = md_t(tens, o[6]->src[1]), * rq = md_t(tens, o[6]->dst[0]);
        const struct htp_tensor * hv = md_t(tens, o[5]->src[0]), * xv = md_t(tens, o[5]->src[1]), * rv = md_t(tens, o[5]->dst[0]);
        const struct htp_tensor * hk = md_t(tens, o[2]->src[0]), * xk = md_t(tens, o[2]->src[1]), * rk = md_t(tens, o[2]->dst[0]);
        const struct htp_tensor * sk0 = md_t(tens, o[1]->src[0]), * sv0 = md_t(tens, o[0]->src[0]);
        const struct htp_tensor * skd = md_t(tens, o[1]->dst[0]), * svd = md_t(tens, o[0]->dst[0]);
        if (!qd || !kd || !hq || !xq || !rq || !hv || !xv || !rv || !hk || !xk || !rk || !sk0 || !sv0 || !skd || !svd) { pf->attfq_dbg = (pf->attfq_dbg & 0xffff0000u) | 11; continue; }
        const struct htp_tensor * H[3] = { hq, hk, hv }, * X[3] = { xq, xk, xv }, * R[3] = { rq, rk, rv };
        bool ok = true;
        for (int a = 0; a < 3 && ok; a++) {
            const uint32_t n = H[a]->ne[0];
            ok = H[a]->type == HTP_TYPE_F32 && H[a]->ne[1] == n && (n == 64 || n == 128) && X[a]->type == HTP_TYPE_F32 &&
                 R[a]->type == HTP_TYPE_F32 && X[a]->ne[0] == n && R[a]->ne[0] == n && X[a]->nb[1] == n * 4 && R[a]->nb[1] == n * 4 &&
                 R[a]->ne[1] == X[a]->ne[1] && X[a]->ne[2] * X[a]->ne[3] == 1 && R[a]->ne[2] * R[a]->ne[3] == 1 &&
                 !(R[a]->data & 127) && !(X[a]->data & 127);
        }
        if (!ok) { pf->attfq_dbg = (pf->attfq_dbg & 0xffff0000u) | 12; continue; }
        // the rotations read exactly the RoPE outputs (q, k) / V; the RoPE outputs are dense rows of the rotation width
        if (xq->data != qd->data || xq->size != qd->size || xk->data != kd->data || xk->size != kd->size) { pf->attfq_dbg = (pf->attfq_dbg & 0xffff0000u) | 13; continue; }
        if (qd->ne[0] % hq->ne[0] || kd->ne[0] % hk->ne[0] || qd->nb[1] != qd->ne[0] * 4 || kd->nb[1] != kd->ne[0] * 4) { pf->attfq_dbg = (pf->attfq_dbg & 0xffff0000u) | 14; continue; }
        if (sk0->data < rk->data || sk0->data + sk0->size > rk->data + rk->size) { pf->attfq_dbg = (pf->attfq_dbg & 0xffff0000u) | 15; continue; }   // SET_ROWS K reads rotated k
        if (sv0->data < rv->data || sv0->data + sv0->size > rv->data + rv->size) { pf->attfq_dbg = (pf->attfq_dbg & 0xffff0000u) | 16; continue; }   // SET_ROWS V reads rotated v
        // the RoPE outputs are not written any more: no later op may read that memory before something else rewrites it
        // (RoPE may be in place; the allocator reuses the memory for later tensors)
        {
            bool live_q = true, live_k = true;
            for (uint32_t i = j + 1; i < n_ops && ok && (live_q || live_k); i++) {
                for (int a = 0; a < HTP_OP_MAX_INPUTS && ok; a++) {
                    const struct htp_tensor * t = md_t(tens, ops[i].src[a]);
                    if ((live_q && md_rng_overlap(t, qd)) || (live_k && md_rng_overlap(t, kd))) ok = false;
                }
                for (int d = 0; d < HTP_OP_MAX_OUTPUTS; d++) {
                    const struct htp_tensor * t = md_t(tens, ops[i].dst[d]);
                    if (!t) continue;
                    if (t->data <= qd->data && t->data + t->size >= qd->data + qd->size) live_q = false;
                    if (t->data <= kd->data && t->data + t->size >= kd->data + kd->size) live_k = false;
                }
            }
            if (!ok) { pf->attfq_dbg = (pf->attfq_dbg & 0xffff0000u) | 17; continue; }
        }
        // V and the inputs of the pattern are not written by it except through its own outputs (in order)
        const struct htp_tensor * outs[5] = { rq, rv, rk, skd, svd };
        for (int a = 1; a < 9 && ok; a++) {
            for (int i = 0; i < HTP_OP_MAX_INPUTS && ok; i++) {
                const struct htp_tensor * t = md_t(tens, o[a]->src[i]);
                if (!t) continue;
                for (int b = 0; b < 5 && ok; b++) {
                    if (t == outs[b] || (t->data >= outs[b]->data && t->data + t->size <= outs[b]->data + outs[b]->size)) continue;
                    if (md_rng_overlap(t, outs[b])) { ok = false; pf->attfq_dbg = (pf->attfq_dbg & 0xffff0000u) | (a << 12) | (i << 8) | (b << 5) | 20; }
                }
            }
        }
        if (!ok) continue;
        const struct htp_tensor * nq = md_t(tens, o[8]->src[0]), * nk = md_t(tens, o[4]->src[0]);
        if (!nq || !nk || nq->ne[0] > 256 || nk->ne[0] > 256) { pf->attfq_dbg = (pf->attfq_dbg & 0xffff0000u) | 21; continue; }
        size_t ok_, og, osr;
        if (md_attf_vtcm(ops, tens, j, &ok_, &og, &osr, 4) > ctx->vtcm_size) { pf->attfq_dbg = (pf->attfq_dbg & 0xffff0000u) | 22; continue; }
        pf->attf[j - 7] = 1; pf->attf[j - 6] = 1; pf->attf[j - 5] = 1; pf->attf[j - 3] = 1; pf->attf[j - 2] = 1; pf->attf[j] = 3;
        pf->attfq_n++;
        j += 8;
    }
    pf->attf_id    = ctx->md_plan_id;
    pf->attf_n_ops = n_ops;
    return pf->attf;
}

struct md_attf_job {
    void * rq; void * rk; void * sk; void * sv;
    work_queue_func_t fk, fv;
};

MD_HOTZ
static void md_attf_job_fn(unsigned int nth, unsigned int ith, void * data) {
    struct md_attf_job * J = (struct md_attf_job *) data;
    if (ith < MD_ATTF_QW) {
        md_rope_job(nth, ith, J->rq);
    } else if (ith == MD_ATTF_QW) {
        md_rope_job(nth, ith, J->rk);
        J->fk(nth, ith, J->sk);
    } else if (ith == MD_ATTF_QW + 1) {
        J->fv(nth, ith, J->sv);
    }
}

static int md_attf_exec_impl(struct htp_context * ctx, const struct htp_op_desc * ops, const struct htp_tensor * tens, uint32_t j, bool qpre);
int md_attf_exec(struct htp_context * ctx, const struct htp_op_desc * ops, const struct htp_tensor * tens, uint32_t j) { return md_attf_exec_impl(ctx, ops, tens, j, true); }
// option 3 (code 5, Qwen3.5): the same dispatch without the folded q norm (MD_ROWNORM ran as its own op)
int md_attf_exec_q35(struct htp_context * ctx, const struct htp_op_desc * ops, const struct htp_tensor * tens, uint32_t j) { return md_attf_exec_impl(ctx, ops, tens, j, false); }
MD_HOTZ
static int md_attf_exec_impl(struct htp_context * ctx, const struct htp_op_desc * ops, const struct htp_tensor * tens, uint32_t j, bool qpre) {
    struct htp_ops_context oq, ok, osk, osv;
    md_octx_setup(&oq, ctx, ops, tens, j - 4); oq.md_pre = qpre ? &ops[j - 5] : NULL;
    md_octx_setup(&ok, ctx, ops, tens, j - 2); ok.md_pre = &ops[j - 3];
    md_octx_setup(&osk, ctx, ops, tens, j - 1);
    md_octx_setup(&osv, ctx, ops, tens, j);

    // input flush / output dirty of the six ops (same tensors as their separate preps)
    htp_trace_event_start(&ctx->trace[0], HTP_TRACE_EVT_PREP_FLUSH, (uint16_t) j);
    {
        const struct htp_tensor * all[4 * 2 * HTP_OP_MAX_INPUTS];
        uint32_t n = 0;
        struct htp_ops_context * os[4] = { &oq, &ok, &osk, &osv };
        for (int a = 0; a < 4; a++) {
            for (uint32_t i = 0; i < HTP_OP_MAX_INPUTS; i++) {
                if (os[a]->src[i]) all[n++] = os[a]->src[i];
                if (os[a]->md_pre) { const struct htp_tensor * t = htp_md_pre_src(os[a], i); if (t) all[n++] = t; }
            }
        }
        for (uint32_t i = 0; i < n; i += HTP_OP_MAX_INPUTS) htp_tensor_flush_all(ctx, all + i, MIN(HTP_OP_MAX_INPUTS, n - i));
    }
    htp_trace_event_stop(&ctx->trace[0], HTP_TRACE_EVT_PREP_FLUSH, (uint16_t) j);
    htp_trace_event_start(&ctx->trace[0], HTP_TRACE_EVT_PREP_DIRTY, (uint16_t) j);
    htp_tensor_dirty_all(ctx, oq.dsts, HTP_OP_MAX_OUTPUTS);
    htp_tensor_dirty_all(ctx, ok.dsts, HTP_OP_MAX_OUTPUTS);
    const bool rd = (ctx->md_flags & HTP_MD_ROWDIRTY) && md_set_rows_rowdirty_ok(&osk) && md_set_rows_rowdirty_ok(&osv);
    if (!rd) {
        htp_tensor_dirty_all(ctx, osk.dsts, HTP_OP_MAX_OUTPUTS);
        htp_tensor_dirty_all(ctx, osv.dsts, HTP_OP_MAX_OUTPUTS);
    }
    htp_trace_event_stop(&ctx->trace[0], HTP_TRACE_EVT_PREP_DIRTY, (uint16_t) j);

    size_t off_k, off_g, off_sr;
    md_attf_vtcm(ops, tens, j, &off_k, &off_g, &off_sr, 0);
    uint8_t * base = (uint8_t *) ctx->vtcm_base;
    uint64_t rq_mem[64], rk_mem[64], sk_mem[48], sv_mem[48];   // >= sizeof the rope / set_rows contexts (checked)
    int st = HTP_STATUS_INTERNAL_ERR;
    work_queue_func_t fk = NULL, fv = NULL;
    const uint32_t d0 = dma_queue_depth(ctx->dma[0]);
    if (md_rope_ctx_size() <= sizeof(rq_mem) && md_set_rows_ctx_size() <= sizeof(sk_mem)) {
        st = md_rope_prepare(&oq, rq_mem, base, (float *) (base + off_g), 0, MD_ATTF_QW);
        if (st == HTP_STATUS_OK) st = md_rope_prepare(&ok, rk_mem, base + off_k, (float *) (base + off_g + 1024), MD_ATTF_QW, 1);
        if (st == HTP_STATUS_OK) st = md_set_rows_prepare(&osk, sk_mem, &fk, MD_ATTF_NW, base + off_sr, MD_ATTF_QW);
        if (st == HTP_STATUS_OK) st = md_set_rows_prepare(&osv, sv_mem, &fv, MD_ATTF_NW, base + off_sr, MD_ATTF_QW + 1);
    }
    while (dma_queue_depth(ctx->dma[0]) > d0) dma_queue_pop(ctx->dma[0]);   // gamma rows of the two folded norms
    if (st != HTP_STATUS_OK && (!qpre || (md_ss.run && md_ss.q))) { md_ss_fail(ctx, 94, j, (uint32_t) st); return HTP_STATUS_INTERNAL_ERR; }   // the plan declared the dispatch (table MK_ATTF): no op-by-op fallback (code 5, and code 2 under a runtime-loaded step table)
    if (st != HTP_STATUS_OK) {
        // not runnable as one dispatch: run the four ops one after the other (preps above already done)
        int s1 = op_rope(&oq), s2 = op_rope(&ok);
        osv.md_pre = &ops[j - 1];
        int s3 = op_set_rows(&osv);
        st = s1 != HTP_STATUS_OK ? s1 : (s2 != HTP_STATUS_OK ? s2 : s3);
    } else {
        struct md_attf_job J = { rq_mem, rk_mem, sk_mem, sv_mem, fk, fv };
        work_queue_run(ctx->work_queue, md_attf_job_fn, &J, MD_ATTF_NW);
    }
    if (rd) md_set_rows_mark_dirty2(ctx, &osk, &osv);
    return st;
}

// LLAMA (HTP_MD2_ATTF, code 4): md_attf_exec for the no-norm pattern of llama-arch models (RoPE q at j - 3, RoPE k at j - 2, SET_ROWS
// K / V at j - 1 / j); the same workers and row functions, the freq factors of each RoPE in its own VTCM slot
MD_HOTZ
int md_attf_exec_nn(struct htp_context * ctx, const struct htp_op_desc * ops, const struct htp_tensor * tens, uint32_t j) {
    struct htp_ops_context oq, ok, osk, osv;
    md_octx_setup(&oq, ctx, ops, tens, j - 3);
    md_octx_setup(&ok, ctx, ops, tens, j - 2);
    md_octx_setup(&osk, ctx, ops, tens, j - 1);
    md_octx_setup(&osv, ctx, ops, tens, j);

    // input flush / output dirty of the six ops (same tensors as their separate preps)
    htp_trace_event_start(&ctx->trace[0], HTP_TRACE_EVT_PREP_FLUSH, (uint16_t) j);
    {
        const struct htp_tensor * all[4 * 2 * HTP_OP_MAX_INPUTS];
        uint32_t n = 0;
        struct htp_ops_context * os[4] = { &oq, &ok, &osk, &osv };
        for (int a = 0; a < 4; a++) {
            for (uint32_t i = 0; i < HTP_OP_MAX_INPUTS; i++) {
                if (os[a]->src[i]) all[n++] = os[a]->src[i];
                if (os[a]->md_pre) { const struct htp_tensor * t = htp_md_pre_src(os[a], i); if (t) all[n++] = t; }
            }
        }
        for (uint32_t i = 0; i < n; i += HTP_OP_MAX_INPUTS) htp_tensor_flush_all(ctx, all + i, MIN(HTP_OP_MAX_INPUTS, n - i));
    }
    htp_trace_event_stop(&ctx->trace[0], HTP_TRACE_EVT_PREP_FLUSH, (uint16_t) j);
    htp_trace_event_start(&ctx->trace[0], HTP_TRACE_EVT_PREP_DIRTY, (uint16_t) j);
    htp_tensor_dirty_all(ctx, oq.dsts, HTP_OP_MAX_OUTPUTS);
    htp_tensor_dirty_all(ctx, ok.dsts, HTP_OP_MAX_OUTPUTS);
    const bool rd = (ctx->md_flags & HTP_MD_ROWDIRTY) && md_set_rows_rowdirty_ok(&osk) && md_set_rows_rowdirty_ok(&osv);
    if (!rd) {
        htp_tensor_dirty_all(ctx, osk.dsts, HTP_OP_MAX_OUTPUTS);
        htp_tensor_dirty_all(ctx, osv.dsts, HTP_OP_MAX_OUTPUTS);
    }
    htp_trace_event_stop(&ctx->trace[0], HTP_TRACE_EVT_PREP_DIRTY, (uint16_t) j);

    size_t off_k, off_g, off_sr;
    md_attf_vtcm(ops, tens, j, &off_k, &off_g, &off_sr, MD_ATTF_NN);
    uint8_t * base = (uint8_t *) ctx->vtcm_base;
    uint64_t rq_mem[64], rk_mem[64], sk_mem[48], sv_mem[48];   // >= sizeof the rope / set_rows contexts (checked)
    int st = HTP_STATUS_INTERNAL_ERR;
    work_queue_func_t fk = NULL, fv = NULL;
    const uint32_t d0 = dma_queue_depth(ctx->dma[0]);
    if (md_rope_ctx_size() <= sizeof(rq_mem) && md_set_rows_ctx_size() <= sizeof(sk_mem)) {
        st = md_rope_prepare_ff(&oq, rq_mem, base, (float *) (base + off_g), 0, MD_ATTF_QW);
        if (st == HTP_STATUS_OK) st = md_rope_prepare_ff(&ok, rk_mem, base + off_k, (float *) (base + off_g + 1024), MD_ATTF_QW, 1);
        if (st == HTP_STATUS_OK) st = md_set_rows_prepare(&osk, sk_mem, &fk, MD_ATTF_NW, base + off_sr, MD_ATTF_QW);
        if (st == HTP_STATUS_OK) st = md_set_rows_prepare(&osv, sv_mem, &fv, MD_ATTF_NW, base + off_sr, MD_ATTF_QW + 1);
    }
    while (dma_queue_depth(ctx->dma[0]) > d0) dma_queue_pop(ctx->dma[0]);
    if (st != HTP_STATUS_OK) {
        // not runnable as one dispatch: run the four ops one after the other (preps above already done)
        int s1 = op_rope(&oq), s2 = op_rope(&ok);
        osv.md_pre = &ops[j - 1];
        int s3 = op_set_rows(&osv);
        st = s1 != HTP_STATUS_OK ? s1 : (s2 != HTP_STATUS_OK ? s2 : s3);
    } else {
        struct md_attf_job J = { rq_mem, rk_mem, sk_mem, sv_mem, fk, fv };
        work_queue_run(ctx->work_queue, md_attf_job_fn, &J, MD_ATTF_NW);
    }
    if (rd) md_set_rows_mark_dirty2(ctx, &osk, &osv);
    return st;
}

// ---------------------------------------------------------------------------------------------------------------
// FAEARLY (HTP_T2_FAEARLY, plan kernels.fa_early): in a schedule-driven decode step the per-layer sequence
//   ROPE q | ROPE k | SET_ROWS K | SET_ROWS V | FLASH_ATTN_EXT
// runs as ROPE q | (nothing, nothing, nothing) | FA job, where the main thread (= FA worker 0, work-queue job index 0) executes ROPE k, SET_ROWS K and SET_ROWS V at the start
// of its part of the FA job (md_fa_bo_job, after the prologue), while workers 1..4 already run the blocks that hold no row of this step. The three ops use exactly the functions of
// md_attf_exec_nn (md_rope_prepare_ff / md_rope_job / md_set_rows_prepare: same rows, same arithmetic, same DMA outputs), on the main thread's own DMA chain (dma[0], after the FA prologue's mask-row
// descriptor, whose pop the flush of the RoPE takes over: md_fa_bo_job corrects md_n_desc), with their VTCM scratch at the top of the op area (the FA scratch is at the bottom). Anything that does not match the pattern dies (md_ss_fail 26..29).
// The rows of the SET_ROWS are fixed into the K/V slots by w0 (FIXUP) after them, in the same thread, so the only cross-thread dependency left is the wait of a worker for the fix-up of
// the block that holds the row.
struct md_fe_state {
    struct htp_ops_context ok, osk, osv;
    uint64_t rk_mem[64], sk_mem[48], sv_mem[48];
    work_queue_func_t fk, fv;
    bool rd;
    size_t bytes;                  // VTCM scratch at the top of the op area
    uint32_t f;                    // FA op index
};
static struct md_fe_state md_fe_st;
static uint8_t md_fe_cls[MD_PF_MAX_OPS];
static uint32_t md_fe_id, md_fe_n_ops;
// The pre-stage runs on the main thread, so every DMA of it goes through the main thread's own chain dma[0] (a DMA chain belongs to the thread that programs it: the first version ran the ops as
// worker slots 3 / 4 of the fused dispatch, i.e. on the chains of other threads, and the first decode step hung in the RoPE's DMA wait).

// class per op: 1 = deferred into the FA op (ROPE k, SET_ROWS K, SET_ROWS V), 2 = FA op that executes them. Dies (returns NULL, reason in *why) when an FA op does not match.
MD_HOTZ
const uint8_t * md_fe_decide(struct htp_context * ctx, const struct htp_op_desc * ops, const struct htp_tensor * tens, uint32_t n_ops, uint32_t * why) {
    *why = 0;
    if (n_ops > MD_PF_MAX_OPS) { *why = 1; return NULL; }
    if (ctx->md_plan_id != 0 && md_fe_id == ctx->md_plan_id && md_fe_n_ops == n_ops) return md_fe_cls;
    memset(md_fe_cls, 0, n_ops);
    for (uint32_t f = 0; f < n_ops; f++) {
        if (ops[f].opcode != HTP_OP_FLASH_ATTN_EXT) continue;
        if (f < 4) { *why = 2; return NULL; }
        const struct htp_op_desc * o3 = &ops[f - 4], * o2 = &ops[f - 3], * o1 = &ops[f - 2], * o0 = &ops[f - 1];
        if (o0->opcode != HTP_OP_SET_ROWS || o1->opcode != HTP_OP_SET_ROWS || o2->opcode != HTP_OP_ROPE || o3->opcode != HTP_OP_ROPE) { *why = 3; return NULL; }
        if ((o0->flags | o1->flags | o2->flags) & HTP_OPFLAGS_MD_MASK) { *why = 4; return NULL; }   // folded / fused ops are not part of the pattern
        const struct htp_tensor * qd = md_t(tens, o3->dst[0]), * kd = md_t(tens, o2->dst[0]), * fq = md_t(tens, ops[f].src[0]);
        const struct htp_tensor * sk0 = md_t(tens, o1->src[0]), * sv0 = md_t(tens, o0->src[0]);
        const struct htp_tensor * skd = md_t(tens, o1->dst[0]), * svd = md_t(tens, o0->dst[0]);
        if (!qd || !kd || !fq || !sk0 || !sv0 || !skd || !svd) { *why = 5; return NULL; }
        if (fq->data < qd->data || fq->data + fq->size > qd->data + qd->size) { *why = 6; return NULL; }      // the FA reads RoPE q
        if (sk0->data < kd->data || sk0->data + sk0->size > kd->data + kd->size) { *why = 7; return NULL; }   // SET_ROWS K reads RoPE k
        if (o2->src[2] != 0xffff && md_t(tens, o2->src[2])->ne[0] * 4 > 1024) { *why = 8; return NULL; }      // freq-factor slot of 1 KiB
        // nothing may alias the outputs the deferral moves in time: RoPE k's output and the cache rows are read only by the ops of the pattern
        bool ok = true;
        for (int i = 0; i < HTP_OP_MAX_INPUTS && ok; i++) {
            const struct htp_tensor * t = md_t(tens, o0->src[i]);
            if (md_rng_overlap(t, kd) || md_rng_overlap(t, skd)) ok = false;
            const struct htp_tensor * t2 = md_t(tens, o2->src[i]);
            if (md_rng_overlap(t2, skd) || md_rng_overlap(t2, svd) || md_rng_overlap(t2, qd)) ok = false;
        }
        if (!ok) { *why = 9; return NULL; }
        size_t ok_, og, osr;
        if (md_attf_vtcm(ops, tens, f - 1, &ok_, &og, &osr, MD_ATTF_NN) + 4096 > ctx->vtcm_size) { *why = 10; return NULL; }
        md_fe_cls[f - 3] = md_fe_cls[f - 2] = md_fe_cls[f - 1] = 1; md_fe_cls[f] = 2;
    }
    md_fe_id = ctx->md_plan_id; md_fe_n_ops = n_ops;
    return md_fe_cls;
}

// at the FA op: the preparation the three deferred ops would have done at their own positions (flush of the inputs, dirty marks of the outputs, contexts), VTCM scratch at the top of the op area
int md_fe_prepare(struct htp_context * ctx, const struct htp_op_desc * ops, const struct htp_tensor * tens, uint32_t f) {
    struct md_fe_state * S = &md_fe_st;
    const bool probe = (ctx->md_flags2 & HTP_MD2_DECT) != 0 && f == 18;   // timeline probe (layer 1): slot 15 = prepare start, 16 = prepare end, 17 = end of the pre-stage on the main thread
    if (probe) md_ss_stamp(15);
    const uint32_t j = f - 1;
    md_octx_setup(&S->ok, ctx, ops, tens, j - 2);
    md_octx_setup(&S->osk, ctx, ops, tens, j - 1);
    md_octx_setup(&S->osv, ctx, ops, tens, j);
    {
        const struct htp_tensor * all[3 * HTP_OP_MAX_INPUTS];
        uint32_t n = 0;
        struct htp_ops_context * os[3] = { &S->ok, &S->osk, &S->osv };
        for (int a = 0; a < 3; a++) for (uint32_t i = 0; i < HTP_OP_MAX_INPUTS; i++) if (os[a]->src[i]) all[n++] = os[a]->src[i];
        for (uint32_t i = 0; i < n; i += HTP_OP_MAX_INPUTS) htp_tensor_flush_all(ctx, all + i, MIN(HTP_OP_MAX_INPUTS, n - i));
    }
    htp_tensor_dirty_all(ctx, S->ok.dsts, HTP_OP_MAX_OUTPUTS);
    S->rd = (ctx->md_flags & HTP_MD_ROWDIRTY) && md_set_rows_rowdirty_ok(&S->osk) && md_set_rows_rowdirty_ok(&S->osv);
    if (!S->rd) {
        htp_tensor_dirty_all(ctx, S->osk.dsts, HTP_OP_MAX_OUTPUTS);
        htp_tensor_dirty_all(ctx, S->osv.dsts, HTP_OP_MAX_OUTPUTS);
    }
    size_t off_k, off_g, off_sr;
    const size_t total = md_attf_vtcm(ops, tens, j, &off_k, &off_g, &off_sr, MD_ATTF_NN);
    S->bytes = (total + 127) & ~(size_t) 127;
    if (S->bytes + 4096 > ctx->vtcm_size) { md_ss_fail(ctx, 27, (uint32_t) S->bytes, (uint32_t) ctx->vtcm_size); return HTP_STATUS_VTCM_TOO_SMALL; }
    uint8_t * base = (uint8_t *) ctx->vtcm_base + ((ctx->vtcm_size - S->bytes) & ~(size_t) 127);
    int st = HTP_STATUS_INTERNAL_ERR;
    S->fk = S->fv = NULL;
    const uint32_t d0 = dma_queue_depth(ctx->dma[0]);
    if (md_rope_ctx_size() <= sizeof(S->rk_mem) && md_set_rows_ctx_size() <= sizeof(S->sk_mem)) {
        st = md_rope_prepare_ff(&S->ok, S->rk_mem, base + off_k, (float *) (base + off_g + 1024), 0, 1);
        if (st == HTP_STATUS_OK) st = md_set_rows_prepare(&S->osk, S->sk_mem, &S->fk, 5, base + off_sr, 0);
        if (st == HTP_STATUS_OK) st = md_set_rows_prepare(&S->osv, S->sv_mem, &S->fv, 5, base + off_sr, 0);   // sequential after SET_ROWS K: the same VTCM slot
    }
    while (dma_queue_depth(ctx->dma[0]) > d0) dma_queue_pop(ctx->dma[0]);   // the freq-factor row of the RoPE
    if (st != HTP_STATUS_OK) { md_ss_fail(ctx, 28, (uint32_t) st, f); return st > 0 ? st : HTP_STATUS_INTERNAL_ERR; }
    S->f = f;
    ctx->md_fe = S;
    if (probe) md_ss_stamp(16);
    return HTP_STATUS_OK;
}

// main thread (job index 0 of the FA job), after the FA prologue: the three ops, one after the other on the DMA queues of slots 3 and 4 (nth = the job's thread count, as the fused dispatch)
void md_fe_run(struct md_fe_state * S, unsigned int nth) {
    md_rope_job(nth, 0, S->rk_mem);
    S->fk(nth, 0, S->sk_mem);
    S->fv(nth, 0, S->sv_mem);
    if (S->f == 18 && (S->ok.ctx->md_flags2 & HTP_MD2_DECT)) md_ss_stamp(17);
}
size_t md_fe_bytes(const struct md_fe_state * S) { return S->bytes; }

void md_fe_finish(struct htp_context * ctx) {
    struct md_fe_state * S = &md_fe_st;
    if (S->rd) md_set_rows_mark_dirty2(ctx, &S->osk, &S->osv);
    ctx->md_fe = NULL;
}

// ---------------------------------------------------------------------------------------------------------------
// (HTP_MD2_ATTFQ): the attention prep of a layer with the KV rotation in one dispatch.
//   workers 0-2: q rows norm + RoPE + Hadamard (VTCM) -> rotated q;  worker 3: k rows norm + RoPE + Hadamard -> rotated k,
//   then SET_ROWS K;  worker 4: Hadamard of the V rows -> rotated v (L2, flushed), then SET_ROWS V.
// The un-rotated RoPE outputs are not written (nothing else reads them).
void md_rope_set_fwht(void * rctx, uint32_t n, const struct htp_tensor * out);

struct md_attfq_job {
    void * rq; void * rk; void * sk; void * sv;
    work_queue_func_t fk, fv;
    const struct htp_tensor * xv, * rv;
    uint32_t nv;
};

static void md_attfq_job_fn(unsigned int nth, unsigned int ith, void * data) {
    struct md_attfq_job * J = (struct md_attfq_job *) data;
    if (ith < MD_ATTF_QW) {
        md_rope_job(nth, ith, J->rq);
    } else if (ith == MD_ATTF_QW) {
        md_rope_job(nth, ith, J->rk);
        J->fk(nth, ith, J->sk);
    } else if (ith == MD_ATTF_QW + 1) {
        const uint32_t rows = J->xv->ne[1];
        for (uint32_t r = 0; r < rows; r++) {
            float * dst = (float *) (uintptr_t) (J->rv->data + (size_t) r * J->rv->nb[1]);
            // DMACOH[op-flush]: PRESR fused path: the V source row of the previous op, copied by HVX through L2 and followed by hex_l2flush before the SET_ROWS V DMA reads it (line below)
            memcpy(dst, (const void *) (uintptr_t) (J->xv->data + (size_t) r * J->xv->nb[1]), J->nv * 4);
            md_fwh_row_inplace(dst, J->nv);
        }
        hex_l2flush((void *) (uintptr_t) J->rv->data, (size_t) rows * J->rv->nb[1]);   // SET_ROWS V reads it by DMA
        J->fv(nth, ith, J->sv);
    }
}

MD_HOTZ
int md_attfq_exec(struct htp_context * ctx, const struct htp_op_desc * ops, const struct htp_tensor * tens, uint32_t j) {
    struct htp_ops_context oq, ok, orq, orv, ork, osk, osv;
    md_octx_setup(&oq, ctx, ops, tens, j - 7);  oq.md_pre = &ops[j - 8];
    md_octx_setup(&orq, ctx, ops, tens, j - 6);
    md_octx_setup(&orv, ctx, ops, tens, j - 5);
    md_octx_setup(&ok, ctx, ops, tens, j - 3);  ok.md_pre = &ops[j - 4];
    md_octx_setup(&ork, ctx, ops, tens, j - 2);
    md_octx_setup(&osk, ctx, ops, tens, j - 1);
    md_octx_setup(&osv, ctx, ops, tens, j);

    htp_trace_event_start(&ctx->trace[0], HTP_TRACE_EVT_PREP_FLUSH, (uint16_t) j);
    {
        const struct htp_tensor * all[7 * 2 * HTP_OP_MAX_INPUTS];
        uint32_t n = 0;
        struct htp_ops_context * os[7] = { &oq, &orq, &orv, &ok, &ork, &osk, &osv };
        for (int a = 0; a < 7; a++) {
            for (uint32_t i = 0; i < HTP_OP_MAX_INPUTS; i++) {
                if (os[a]->src[i]) all[n++] = os[a]->src[i];
                if (os[a]->md_pre) { const struct htp_tensor * t = htp_md_pre_src(os[a], i); if (t) all[n++] = t; }
            }
        }
        for (uint32_t i = 0; i < n; i += HTP_OP_MAX_INPUTS) htp_tensor_flush_all(ctx, all + i, MIN(HTP_OP_MAX_INPUTS, n - i));
    }
    htp_trace_event_stop(&ctx->trace[0], HTP_TRACE_EVT_PREP_FLUSH, (uint16_t) j);
    htp_trace_event_start(&ctx->trace[0], HTP_TRACE_EVT_PREP_DIRTY, (uint16_t) j);
    htp_tensor_dirty_all(ctx, orq.dsts, HTP_OP_MAX_OUTPUTS);
    htp_tensor_dirty_all(ctx, orv.dsts, HTP_OP_MAX_OUTPUTS);
    htp_tensor_dirty_all(ctx, ork.dsts, HTP_OP_MAX_OUTPUTS);
    const bool rd = (ctx->md_flags & HTP_MD_ROWDIRTY) && md_set_rows_rowdirty_ok(&osk) && md_set_rows_rowdirty_ok(&osv);
    if (!rd) {
        htp_tensor_dirty_all(ctx, osk.dsts, HTP_OP_MAX_OUTPUTS);
        htp_tensor_dirty_all(ctx, osv.dsts, HTP_OP_MAX_OUTPUTS);
    }
    htp_trace_event_stop(&ctx->trace[0], HTP_TRACE_EVT_PREP_DIRTY, (uint16_t) j);

    size_t off_k, off_g, off_sr;
    md_attf_vtcm(ops, tens, j, &off_k, &off_g, &off_sr, 1);
    uint8_t * base = (uint8_t *) ctx->vtcm_base;
    uint64_t rq_mem[64], rk_mem[64], sk_mem[48], sv_mem[48];
    int st = HTP_STATUS_INTERNAL_ERR;
    work_queue_func_t fk = NULL, fv = NULL;
    const uint32_t d0 = dma_queue_depth(ctx->dma[0]);
    if (md_rope_ctx_size() <= sizeof(rq_mem) && md_set_rows_ctx_size() <= sizeof(sk_mem)) {
        st = md_rope_prepare(&oq, rq_mem, base, (float *) (base + off_g), 0, MD_ATTF_QW);
        if (st == HTP_STATUS_OK) st = md_rope_prepare(&ok, rk_mem, base + off_k, (float *) (base + off_g + 1024), MD_ATTF_QW, 1);
        if (st == HTP_STATUS_OK) st = md_set_rows_prepare(&osk, sk_mem, &fk, MD_ATTF_NW, base + off_sr, MD_ATTF_QW);
        if (st == HTP_STATUS_OK) st = md_set_rows_prepare(&osv, sv_mem, &fv, MD_ATTF_NW, base + off_sr, MD_ATTF_QW + 1);
    }
    while (dma_queue_depth(ctx->dma[0]) > d0) dma_queue_pop(ctx->dma[0]);   // gamma rows of the two folded norms
    if (st != HTP_STATUS_OK) {
        return HTP_STATUS_INTERNAL_ERR;   // md_attf_decide checked the VTCM layout; the preparations do not fail otherwise
    }
    md_rope_set_fwht(rq_mem, orq.src[0]->ne[0], orq.dst);
    md_rope_set_fwht(rk_mem, ork.src[0]->ne[0], ork.dst);
    struct md_attfq_job J = { rq_mem, rk_mem, sk_mem, sv_mem, fk, fv, orv.src[1], orv.dst, orv.src[0]->ne[0] };
    work_queue_run(ctx->work_queue, md_attfq_job_fn, &J, MD_ATTF_NW);
    if (rd) md_set_rows_mark_dirty2(ctx, &osk, &osv);
    return HTP_STATUS_OK;
}

// ---------------------------------------------------------------------------------------------------------------------------------------------------------------
// OB byte ledger (md-ledger.h; plan diag.ledger). Counting at the lowest push layer; one table per ring (single pushing thread per ring).
#include "md-ledger.h"
volatile uint32_t md_led_on, md_led_aop;
struct md_led_e { uint32_t key, n; uint64_t b; };
static struct md_led_e md_led_tab[MD_LED_RINGS][MD_LED_CAP];
static const void * md_led_ring[MD_LED_RINGS];
static uint32_t md_led_thr[MD_LED_RINGS], md_led_nring, md_led_agent = 0xff, md_led_state, md_led_batches, md_led_lost[MD_LED_RINGS], md_led_cur_r, md_led_cur_e, md_led_nops;
static uint64_t md_led_vlo, md_led_vhi;
static volatile uint32_t md_led_opi;
static const struct htp_tensor * md_led_tens;
static const struct htp_op_desc * md_led_ops;

static inline bool md_led_vtcm(uint64_t a) { return a - md_led_vlo < md_led_vhi - md_led_vlo; }
MD_HOTZ
static uint32_t md_led_slot_of(const struct htp_op_desc * o, uint64_t a) {
    for (uint32_t s = 0; s < 5; s++) { const uint16_t t = o->src[s]; if (t == 0xffff) continue; const struct htp_tensor * x = &md_led_tens[t]; if (a - x->data < (uint64_t) x->size) return s; }
    for (uint32_t s = 0; s < 2; s++) { const uint16_t t = o->dst[s]; if (t == 0xffff) continue; const struct htp_tensor * x = &md_led_tens[t]; if (a - x->data < (uint64_t) x->size) return 5 + s; }
    return 15;
}
void md_led_count(const void * ring, uint64_t dst, uint64_t src, uint32_t bytes) {
    uint32_t r = 0;
    while (r < md_led_nring && md_led_ring[r] != ring) r++;
    if (r == md_led_nring) { if (md_led_nring == MD_LED_RINGS) return; md_led_ring[r] = ring; md_led_thr[r] = 0xe; md_led_nring++; }   // a ring outside the registry (thread 14 = unknown)
    const bool vd = md_led_vtcm(dst), vs = md_led_vtcm(src);
    const uint32_t dir = (vd && !vs) ? 0u : (vs && !vd) ? 1u : (vs && vd) ? 2u : 3u;
    const uint64_t a = dir == 0 ? src : dst;
    uint32_t op, kind = 0, slot = 15;
    if (r == md_led_agent && md_led_aop) { op = md_led_aop & 0xffffu; kind = (md_led_aop >> 16) & 0x7fu; }
    else op = md_led_opi;
    if (dir <= 1 && r != md_led_agent && md_led_ops && op < md_led_nops) {   // agent-chain items are classified by their kind (no tensor lookup on the agent thread: the op tables may be gone between batches)
        slot = md_led_slot_of(&md_led_ops[op], a);
        if (slot == 15 && op > 0) { const uint32_t s2 = md_led_slot_of(&md_led_ops[op - 1], a); if (s2 != 15) slot = 8 + s2; }
    }
    const uint32_t key = ((op & 0x3ffu) << 16) | (kind << 8) | (slot << 4) | dir | 0x80000000u;
    uint32_t h = (key * 2654435761u) >> 22;
    for (uint32_t p = 0; p < MD_LED_CAP; p++, h = (h + 1) & (MD_LED_CAP - 1)) {
        struct md_led_e * e = &md_led_tab[r][h];
        if (e->key == key) { e->n++; e->b += bytes; return; }
        if (!e->key) { e->key = key; e->n = 1; e->b = bytes; return; }
    }
    md_led_lost[r]++;
}
// counting window = [end of the first decode batch, end of the (MD_LED_N + 1)-th]: exactly MD_LED_N step periods of the continued stream, each with the head of the next
// step that the agent prefetches during the host round trip; the first batch (fresh stream start: the head of its own step is issued inside it) is not counted
static uint32_t md_led_cur;   // the running batch is decode-sized and enabled
MD_HOTZ
void md_led_batch_begin(struct htp_context * ctx, uint32_t n_ops, uint32_t enabled) {
    md_led_cur = 0;
    if (!enabled || md_led_state == 2 || md_led_state == 3 || !ctx->md_decode || n_ops < MD_LED_MIN_OPS || !ctx->pf) { if (md_led_state != 4) md_led_on = 0; return; }   // states: 0 idle, 1 warm-up batch, 4 counting, 2 dumping, 3 done
    if (md_led_state == 0) {
        memset(md_led_tab, 0, sizeof(md_led_tab)); memset(md_led_lost, 0, sizeof(md_led_lost)); md_led_nring = 0; md_led_batches = 0;
        for (uint32_t t = 0; t < MD_LED_RINGS; t++) if ((t < ctx->n_threads || t == ctx->pf->agent_id) && ctx->dma[t]) { md_led_ring[md_led_nring] = ctx->dma[t]->ring0; md_led_thr[md_led_nring] = t; if (t == ctx->pf->agent_id) md_led_agent = md_led_nring; md_led_nring++; }   // v75 agentx: the scalar agent thread's ring is beyond the HVX threads
        if (md_led_nring < MD_LED_RINGS && ctx->pf->lq) { md_led_ring[md_led_nring] = ctx->pf->lq->ring0; md_led_thr[md_led_nring] = 0xd; md_led_nring++; }   // the prewalk probe ring (stream.prewalk) = 'prewalk'
        md_led_vlo = (uintptr_t) ctx->vtcm_base; md_led_vhi = (uintptr_t) ctx->vtcm_base + ctx->vtcm_size_total;
        md_led_state = 1;   // warm-up batch: not counted
    }
    md_led_nops = n_ops; md_led_ops = NULL; md_led_opi = 0; md_led_aop = 0;
    md_led_cur = 1;
}
void md_led_op(const struct htp_tensor * tens, const struct htp_op_desc * ops, uint32_t i) { md_led_tens = tens; md_led_ops = ops; md_led_opi = i; }
void md_led_batch_end(void) {   // counting stays on between the decode batches (the agent prefetches the head of the next step during the host round trip); the op tables of the batch are gone
    if (!md_led_cur) return;
    md_led_cur = 0; md_led_ops = NULL;
    if (md_led_state == 1) { md_led_state = 4; md_led_on = 1; return; }   // end of the warm-up batch: the window opens
    if (md_led_state == 4 && ++md_led_batches == MD_LED_N) { md_led_on = 0; md_led_state = 2; md_led_cur_r = 0; md_led_cur_e = 0; }
}
// records: 187 header (batches counted | rings << 16, agent ring | lost entries << 8, ring -> thread map 4 bits each), then per entry 186 | ring << 12: key, descriptors, bytes / MD_LED_N (bytes per batch);
// 188 once at the end of the dump. Chunks of at most 200 entries per response.
MD_HOTZ
uint32_t md_led_dump(uint32_t * res, uint32_t w, uint32_t wmax) {
    if (md_led_state != 2) return w;
    if (w + 4 >= wmax) return w;
    uint32_t lost = 0, map = 0; for (uint32_t r = 0; r < md_led_nring; r++) { lost += md_led_lost[r]; map |= (md_led_thr[r] & 0xfu) << (4 * r); }
    res[w] = (187u << 16) | (md_led_cur_r << 12) | (md_led_cur_e & 0xfffu); res[w + 1] = md_led_batches | (md_led_nring << 16); res[w + 2] = md_led_agent | (lost << 8); res[w + 3] = map; w += 4;
    uint32_t k = 0;
    while (md_led_cur_r < md_led_nring && k < 200 && w + 4 < wmax) {
        const struct md_led_e * e = &md_led_tab[md_led_cur_r][md_led_cur_e];
        if (e->key) { res[w] = (186u << 16) | (md_led_cur_r << 12); res[w + 1] = e->key; res[w + 2] = e->n; res[w + 3] = (uint32_t) (e->b / MD_LED_N); w += 4; k++; }
        if (++md_led_cur_e == MD_LED_CAP) { md_led_cur_e = 0; md_led_cur_r++; }
    }
    if (md_led_cur_r >= md_led_nring && w + 4 < wmax) { res[w] = (188u << 16); res[w + 1] = md_led_batches; res[w + 2] = 0; res[w + 3] = 0; w += 4; md_led_state = 3; }
    return w;
}
