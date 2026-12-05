// memdec EFFECTIVE BOUND bench (GGML_HEXAGON_MDEBOUND=<n_kv>): the time the DMA engine alone needs to move the bytes of one decode step from the runtime's
// ACTUAL allocations (the weight buffers with their real page backing, the K/V cache buffers), on a single descriptor chain, no compute. It runs in the
// first batch of the run (the prompt batch; its MUL_MAT / FLASH_ATTN_EXT / GATED_DELTA_NET ops give the same weights, in the same order, as a decode step):
//  * every quantized weight tensor streams as one 1-D descriptor per tile-row (split layout, as the plans use; the 640-B tiled layout as a 2-D descriptor of
//    576-B rows), in op order, into a VTCM ring of 4 MiB with at most 2 MiB in flight;
//  * FLASH_ATTN_EXT: the K / V window of n_kv rows per KV head (1-D descriptors) and the write of the new K / V row (per head, VTCM -> DDR);
//  * GATED_DELTA_NET (Qwen3.5): the delta-state row of the cell is read and written back (src6);
//  * steady state: the step is replayed S times back to back, the median of the later steps is reported;
//  * mode 1 adds the translation pre-walk (one 64-B probe per 64 KiB of every weight tensor, 12 per descriptor, issued 1 MiB ahead of the stream on the same chain).
// Records (cs = 62): w0 = (62 << 16) | mode, w1 = descriptors per step, w2 = bytes per step / 1024, w3 = median step ticks (19.2 MHz qtimer).
#include <HAP_farf.h>
#include <HAP_perf.h>
#include <stdint.h>
#include <string.h>
#include "htp-ctx.h"
#include "htp-ops.h"
#include "dma-queue.h"
#include "work-queue.h"
#include "kvl/kvl.h"
#include "hex-profile.h"
#include <qurt_error.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <qurt_hvx.h>

#define EB_MAX_DESC   98304
#define EB_MAX_PROBE  131072
#define EB_RING       (4u << 20)
#define EB_INFL_BYTES (2u << 20)
#define EB_STEPS      12

struct eb_desc { uint64_t addr; uint32_t bytes; uint16_t kind; uint16_t rows; uint32_t src_stride; uint32_t pad; };   // kind 0 weight 1-D, 1 weight 2-D (576 of 640), 2 K/V read, 3 write, 4 state read
struct eb_probe { uint64_t pos; uint64_t addr; };
static struct eb_desc  eb_d[EB_MAX_DESC];
static struct eb_probe eb_p[EB_MAX_PROBE];

static inline bool eb_weight(const struct htp_tensor * t) {
    return (t->flags & HTP_TENSOR_WEIGHT) && t->size >= 65536 && t->ne[0] >= 32 && t->ne[1] >= 32;
}

extern bool md8_slow_ext(uint64_t a);
struct eb_job { struct htp_context * ctx; uint32_t nd, np; uint64_t med[8]; uint32_t stuck, stuck_i, stuck_s;
                // contended replay (GGML_HEXAGON_MDEBCONT=<K>:<T>): T GEMV threads run Llama-shape tiles out of VTCM while the chain streams
                uint32_t cK, cT; uint32_t pmu[8]; uint64_t win_ticks; volatile uint32_t phase; uint32_t v_infl, v_gap, v_stall, v_drain, v_sthr, v_sper; volatile uint32_t v_on; uint8_t * v_small; uint32_t v_ring, v_unl, v_shape; uint32_t pm_m[8][8]; uint64_t gt[8], gc[8]; size_t gstride; kvl_gemv_fn gf; uint8_t * gbase, * gshared;
                uint32_t ckind, cq, c0, refuse; volatile uint32_t nohvx;   // compute kind (0 GEMV, 1 HVX VTCM loads only, 2 scalar ALU only), chain thread index, first compute thread, refusal reason (record 71)
};
static void eb_fill(uint8_t * p, size_t n, uint32_t seed) { uint32_t s = seed * 2654435761u + 1u; for (size_t i = 0; i + 4 <= n; i += 4) { s = s * 1664525u + 1013904223u; memcpy(p + i, &s, 4); } }
static inline void eb_tile(struct eb_job * j, uint32_t t) {   // one r = 1 tile of K x 32 (the default GEMV kernel), operands of thread t
    uint8_t * b = j->gbase + (size_t) t * j->gstride; const uint32_t nk = j->cK / 32;
    if (j->ckind == 1) {   // HVX VTCM loads only: read the tile's operand bytes (2 x nk x 576 B, the GEMV's weight + activation footprint) with vector loads, no arithmetic but one XOR
        const HVX_Vector * v = (const HVX_Vector *) b; const uint32_t nv = (uint32_t) (2 * nk * 576 / 128); HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero();
        for (uint32_t i = 0; i + 1 < nv; i += 2) { a0 = Q6_V_vxor_VV(a0, v[i]); a1 = Q6_V_vxor_VV(a1, v[i + 1]); }
        *(HVX_Vector *) (b + (size_t) 2 * nk * 576) = Q6_V_vxor_VV(a0, a1);
        return;
    }
    if (j->ckind == 2) {   // scalar ALU only (no memory traffic): an LCG chain of 4 x nk steps, the result kept in the thread's output word
        uint32_t x = t + 1, y = t * 7 + 3; for (uint32_t i = 0; i < 4 * nk; i++) { x = x * 1664525u + 1013904223u; y ^= x >> 7; }
        *(volatile uint32_t *) (b + (size_t) 2 * nk * 576) = x ^ y;
        return;
    }
    j->gf(j->cK, (float *) (b + (size_t) 2 * nk * 576), b, b + (size_t) nk * 576, j->gshared, 32);
}
// pop with a 200 ms timeout: a descriptor that never completes is reported (index of the stuck pop) instead of hanging the DSP
#define EB_POP() do { volatile dma_descriptor_2d * dd_ = &q->ring0->desc[q->ring0->pop_idx]; const uint64_t tt_ = HAP_perf_get_qtimer_count(); \
    while (!dd_->done) { dmpoll(); if (HAP_perf_get_qtimer_count() - tt_ > 3840000ull) { j->stuck = 1; j->stuck_i = st; j->stuck_s = (mode << 12) | (rep << 8) | step; return; } } dma_queue_pop(q); } while (0)
// the replay runs on worker 0 (the DMA queues belong to the worker hardware threads; the dspqueue thread cannot drive them)
static void eb_dma(struct eb_job * j) {
    struct htp_context * ctx = j->ctx; const uint32_t nd = j->nd, np = j->np;
    const uint32_t ring_sz = j->v_ring ? j->v_ring * 1024u : EB_RING;   // MDEBVAR ring KiB (up to 7168)
    uint8_t * ring = ctx->vtcm_base; uint8_t * sink = ctx->vtcm_base + ring_sz;
    dma_queue * q = ctx->dma[j->cq];   // the chain thread's own queue (0, or the scalar thread beyond the HVX contexts)
    uint32_t cap = dma_queue_capacity(q); cap = cap > 8 ? cap - 2 : 6; if (cap > 200) cap = 200;   // never more descriptors in flight than the ring holds
    for (uint32_t mode = 0; mode < 4; mode++) {   // 0 plain, 1 pre-walk, 2 plain with T GEMV threads running (cK != 0), 3 plain with the decode-like variants (MDEBVAR)
        if (mode == 3 && !(j->v_infl || j->v_gap || j->v_stall || j->v_sthr || j->v_ring || j->v_unl || j->v_shape)) continue;
        if (mode == 1 && (ctx->md_vbcfg & 0x200000)) continue;   // debug: 0x200000 = plain mode only
        if (mode == 2 && !j->cK) continue;
        for (int rep = 0; rep < 2; rep++) {
            uint32_t pm0[8], pm1[8]; uint64_t wt0 = 0;
            if (mode == 3 && j->v_sthr) j->v_on = 1;
            hex_get_pmu(pm0); wt0 = HAP_perf_get_qtimer_count();
            if (mode == 2) { j->phase = 1; }
            uint64_t ticks[EB_STEPS];
            for (uint32_t step = 0; step < EB_STEPS; step++) {
                uint32_t i_cur = 0; (void) i_cur; uint8_t * last_v = ring; uint32_t ring_off = 0, infl_b = 0, depth = 0, pp = 0; uint64_t pushed = 0; uint32_t sizes[256]; uint32_t sh = 0, st = 0;
                const uint64_t t0 = HAP_perf_get_qtimer_count();
                for (uint32_t i = 0; i < nd; i++) {
                    const struct eb_desc * d = &eb_d[i]; i_cur = i;
                    if (mode == 1) {   // probes up to 1 MiB ahead of the weight stream (same chain)
                        while (pp < np && eb_p[pp].pos < pushed + (1u << 20)) {
                            uint32_t rows = 1; while (rows < 12 && pp + rows < np && eb_p[pp + rows].addr == eb_p[pp].addr + (uint64_t) rows * 65536) rows++;
                            while (depth >= cap) { EB_POP(); depth--; uint32_t b = sizes[st++ & 255]; infl_b -= b; }
                            dma_queue_push(q, dma_make_data(sink, eb_p[pp].addr), 64, 65536, 64, rows); sizes[sh++ & 255] = 0; depth++;
                            pp += rows;
                        }
                    }
                    const uint32_t b = d->bytes;
                    const uint32_t infl_cap = (mode == 3 && j->v_infl) ? j->v_infl * 1024u : (mode == 3 && j->v_unl) ? ring_sz - (160u << 10) : EB_INFL_BYTES;
                    if (mode == 3 && j->v_stall && i > 0 && (d->kind < 2) && eb_d[i - 1].pad != d->pad) {   // op boundary (another weight tensor): optional drain, then a stall
                        if (j->v_drain) while (depth > 0) { EB_POP(); depth--; infl_b -= sizes[st++ & 255]; }
                        const uint64_t ts_ = HAP_perf_get_qtimer_count() + (uint64_t) j->v_stall * 192 / 10; while (HAP_perf_get_qtimer_count() < ts_) asm volatile(" pause(#4)\n");
                    }
                    while (depth >= cap || (infl_b + b > infl_cap && depth > 0)) {
                        if (mode == 2 && j->cT >= 6) { const uint64_t g0 = HAP_perf_get_qtimer_count(); eb_tile(j, 0); j->gt[0] += HAP_perf_get_qtimer_count() - g0; j->gc[0]++; }   // the chain's own thread computes a tile while the ring is full (agent policy)
                        EB_POP(); depth--; infl_b -= sizes[st++ & 255]; }
                    if (ring_off + b > ring_sz) ring_off = 0;
                    uint8_t * v;
                    if (d->kind == 3) v = last_v;   // write back the bytes read by the preceding descriptor
                    else { v = ring + ring_off; last_v = v; ring_off = (ring_off + b + 127) & ~127u; if (ring_off >= ring_sz) ring_off = 0; }
                    if (d->kind == 3) dma_queue_push(q, dma_make_data(d->addr, v), b, b, b, 1);
                    else if (d->kind == 1) dma_queue_push(q, dma_make_data(v, d->addr), 576, d->src_stride, 576, d->rows);
                    else if (d->kind == 2) dma_queue_push(q, dma_make_data(v, d->addr), d->pad, d->src_stride, d->pad, d->rows);
                    else if (mode == 3 && j->v_shape && d->kind == 0 && !md8_slow_ext(d->addr) && !md8_slow_ext(d->addr + b - 1) && b % 576 == 0) dma_queue_push_single_2d(q, dma_make_data(v, d->addr), 576, 576, 576, b / 576);   // the plan's real shape: 2-D 576-B rows on fast chunks (MDD2R), 1-D on slow ones (SR1D)
                    else dma_queue_push(q, dma_make_data(v, d->addr), b, b, b, 1);
                    sizes[sh++ & 255] = b; depth++; infl_b += b;
                    if (mode == 3 && j->v_gap) { const uint64_t tg_ = HAP_perf_get_qtimer_count() + (uint64_t) j->v_gap * 192 / 10000 + 1; while (HAP_perf_get_qtimer_count() < tg_) asm volatile(" pause(#2)\n"); }   // issue cadence
                    if (d->kind == 0 || d->kind == 1) pushed += b;
                }
                while (depth > 0) { EB_POP(); depth--; infl_b -= sizes[st++ & 255]; }
                ticks[step] = HAP_perf_get_qtimer_count() - t0;
            }
            // median of steps 3..11
            uint64_t s[EB_STEPS]; uint32_t n = 0; for (uint32_t k = 3; k < EB_STEPS; k++) s[n++] = ticks[k];
            for (uint32_t a = 0; a < n; a++) for (uint32_t b = a + 1; b < n; b++) if (s[b] < s[a]) { uint64_t t = s[a]; s[a] = s[b]; s[b] = t; }
            j->med[mode * 2 + rep] = s[n / 2];
            if (mode == 3) j->v_on = 0;
            hex_get_pmu(pm1); for (int c = 0; c < 8; c++) j->pm_m[mode * 2 + rep][c] = pm1[c] - pm0[c];
            if (mode == 2) { j->phase = 0; j->win_ticks += HAP_perf_get_qtimer_count() - wt0; for (int c = 0; c < 8; c++) j->pmu[c] += pm1[c] - pm0[c]; }
        }
    }
    j->phase = 3;
}

static void eb_fn(unsigned int n, unsigned int ii, void * data) {
    struct eb_job * j = data; (void) n;
    if (ii == j->cq) { eb_dma(j); return; }
    if (j->cK && (ii < j->c0 || ii >= j->c0 + j->cT)) return;   // not a compute thread of this run
    if (j->v_sthr && ii <= j->v_sthr && !j->cK) {   // small-DMA thread: a 4 KiB read from the weight region every v_sper us on its own queue while mode 3 runs
        dma_queue * q2 = j->ctx->dma[ii]; uint8_t * dst = j->ctx->vtcm_base + (j->v_ring ? j->v_ring * 1024u : EB_RING) + 8192 + (size_t) ii * 4096; uint64_t k = 0;
        for (;;) { uint32_t p; while (!(j->v_on) && (p = j->phase) != 3) asm volatile(" pause(#16)\n"); if (j->phase == 3) break;
          while (j->v_on) { dma_queue_push(q2, dma_make_data(dst, eb_d[(k * 97 + ii * 31) % j->nd].addr & ~63ull), 4096, 4096, 4096, 1); dma_queue_pop(q2); k++;
            const uint64_t te = HAP_perf_get_qtimer_count() + (uint64_t) j->v_sper * 192 / 10; while (HAP_perf_get_qtimer_count() < te) asm volatile(" pause(#8)\n"); } }
        return; }
    if (j->ckind != 2) {   // take an HVX context before spinning (a spinning thread never yields one: with more HVX than free contexts the replay never joined on v75
        // obK75 cont_gemv4); 50 ms without one = this thread does not compute and the run is refused (record 71 reason 5), never a partial result
        const uint64_t t0 = HAP_perf_get_qtimer_count(); int got = 0;
        while (!(got = (qurt_hvx_try_lock(QURT_HVX_MODE_128B) == QURT_EOK)) && HAP_perf_get_qtimer_count() - t0 < 960000ull) asm volatile(" pause(#64)\n");
        if (!got) { __atomic_fetch_or(&j->nohvx, 1u << ii, __ATOMIC_RELAXED); return; }
    }
    for (;;) {   // GEMV thread: run tiles while phase == 1, count calls and ticks
        uint32_t p; while ((p = j->phase) == 0) asm volatile(" pause(#16)\n");
        if (p == 3) break;
        const uint64_t t0 = HAP_perf_get_qtimer_count(); uint64_t calls = 0;
        while (j->phase == 1) { for (int r = 0; r < 8; r++) eb_tile(j, ii); calls += 8; }
        j->gt[ii] += HAP_perf_get_qtimer_count() - t0; j->gc[ii] += calls;
    }
    if (j->ckind != 2) qurt_hvx_unlock();
}

static uint32_t * eb_one(struct htp_context * ctx, uint32_t n_kv, uint32_t tag, uint32_t * w, uint32_t * end) {
    const struct htp_op_desc * ops = ctx->md_eb_ops; const struct htp_tensor * tens = ctx->md_eb_tens;
    const uint32_t n_ops = ctx->md_eb_nops, n_tens = ctx->md_eb_ntens;
    uint32_t nd = 0, np = 0, wseen_n = 0; uint64_t wbytes = 0, kvbytes = 0, stbytes = 0, stream_pos = 0;
    static uint16_t wseen[4096], wsm[4096]; uint32_t wsm_n = 0;
    for (uint32_t i = 0; i < n_ops; i++) {
        const struct htp_op_desc * o = &ops[i];
        if (o->opcode == HTP_OP_FLASH_ATTN_EXT && (ctx->md_vbcfg & 0x40000)) continue;   // debug: skip K/V
        if (o->opcode == HTP_OP_GATED_DELTA_NET && (ctx->md_vbcfg & 0x80000)) continue;   // debug: skip state
        if (o->opcode == HTP_OP_FLASH_ATTN_EXT) {
            for (int s = 1; s <= 2; s++) {   // K, V
                const uint16_t ti = o->src[s]; if (ti >= n_tens) continue;
                const struct htp_tensor * t = &tens[ti];
                const uint32_t nh = t->ne[2] ? t->ne[2] : 1;
                // the window of n_kv positions with all heads of a position contiguous (one 1-D descriptor per cache; every head is read, so the bytes are the same as per-head reads)
                const uint32_t bytes = n_kv * (uint32_t) t->nb[1];
                if (nd + 2 < EB_MAX_DESC) { eb_d[nd++] = (struct eb_desc) { t->data, bytes, 2, 1, bytes, bytes }; kvbytes += bytes; }
                (void) nh;
            }
            for (int s = 1; s <= 2 && !(ctx->md_vbcfg & 0x400000); s++) {   // write of the new row of every head (debug bit 0x400000 skips)
                const uint16_t ti = o->src[s]; if (ti >= n_tens) continue;
                const struct htp_tensor * t = &tens[ti]; const uint32_t nh = t->ne[2] ? t->ne[2] : 1;
                const uint32_t nn = n_kv, rb = t->ne[0] * (uint32_t) t->nb[0];
                for (uint32_t h = 0; h < nh && nd + 2 < EB_MAX_DESC; h++) {   // read the row back first and write the same bytes: the cache is not modified by the bench
                    const uint64_t a = t->data + (uint64_t) h * t->nb[2] + (uint64_t) (nn - 1) * t->nb[1];
                    eb_d[nd++] = (struct eb_desc) { a, rb, 4, 1, 0, 1 };   // pad = 1: not counted
                    eb_d[nd++] = (struct eb_desc) { a, rb, 3, 1, 0, 0 };
                    kvbytes += rb;
                }
            }
            continue;
        }
        if (o->opcode == HTP_OP_GATED_DELTA_NET && o->src[5] < n_tens && o->src[2] < n_tens) {   // delta state: read + write back of the H state matrices S_v x S_v (f32)
            const struct htp_tensor * t = &tens[o->src[5]]; const struct htp_tensor * v = &tens[o->src[2]];
            const uint32_t b = v->ne[0] * v->ne[0] * 4, H = v->ne[1];
            for (uint32_t h = 0; h < H && nd + 2 < EB_MAX_DESC; h++) {
                eb_d[nd++] = (struct eb_desc) { t->data + (uint64_t) h * b, b, 4, 1, 0, 0 }; eb_d[nd++] = (struct eb_desc) { t->data + (uint64_t) h * b, b, 3, 1, 0, 0 };
                stbytes += 2ull * b;
            }
            continue;
        }
        if (o->opcode == HTP_OP_SSM_CONV && o->src[0] < n_tens && o->src[1] < n_tens && nd + 2 < EB_MAX_DESC) {   // conv state: (k - 1) x channels f32, read + write back
            const struct htp_tensor * t = &tens[o->src[0]]; const uint32_t b = (tens[o->src[1]].ne[0] - 1) * t->ne[1] * 4;
            eb_d[nd++] = (struct eb_desc) { t->data, b, 4, 1, 0, 0 }; eb_d[nd++] = (struct eb_desc) { t->data, b, 3, 1, 0, 0 };
            stbytes += 2ull * b;
            continue;
        }
        for (int s = 0; s < HTP_OP_MAX_INPUTS; s++) {
            const uint16_t ti = o->src[s]; if (ti >= n_tens) continue;
            const struct htp_tensor * t = &tens[ti];
            if ((t->flags & HTP_TENSOR_WEIGHT) && t->size < 65536 && wsm_n < 4096 && nd < EB_MAX_DESC) {   // norms and other small weights: one read each
                bool sn = false; for (uint32_t k = 0; k < wsm_n; k++) if (wsm[k] == ti) { sn = true; break; }
                if (!sn) { wsm[wsm_n++] = ti; eb_d[nd++] = (struct eb_desc) { t->data, (uint32_t) t->size, 4, 1, 0, 0 }; wbytes += t->size; }
                continue;
            }
            if (!eb_weight(t) || !(t->flags & HTP_TENSOR_REPACK)) continue;
            bool seen = false; for (uint32_t k = 0; k < wseen_n; k++) if (wseen[k] == ti) { seen = true; break; }
            if (seen || wseen_n >= 4096) continue;
            wseen[wseen_n++] = ti;
            const uint32_t K = t->ne[0], N = t->ne[1], nk = K / 32, trows = (N + 31) / 32;
            const bool split = (t->flags & HTP_TENSOR_MD_SPLIT) != 0 || t->size < (uint64_t) trows * nk * 640;   // split or packed 576-B tiles (lm_head): one contiguous tile-row; else the 640-B tiled layout
            const uint32_t rowb = nk * 576;
            // probes: one per 64 KiB of the tensor region, positioned at the stream position of its tile-row
            for (uint64_t off = 0; off < t->size && np < EB_MAX_PROBE; off += 65536) eb_p[np++] = (struct eb_probe) { stream_pos + off * (uint64_t) rowb / (split ? rowb : (nk * 640)), t->data + off };
            for (uint32_t r = 0; r < trows && nd < EB_MAX_DESC; r++) {
                if (split) eb_d[nd++] = (struct eb_desc) { t->data + (uint64_t) r * rowb, rowb, 0, 1, 0, ti };
                else for (uint32_t r0 = 0; r0 < nk && nd < EB_MAX_DESC; r0 += 128) {   // 2-D descriptors of <= 128 rows (one ring slot each)
                    const uint32_t rr = nk - r0 < 128 ? nk - r0 : 128;
                    eb_d[nd++] = (struct eb_desc) { t->data + ((uint64_t) r * nk + r0) * 640, rr * 576, 1, rr, 640, ti };
                }
            }
            wbytes += (uint64_t) trows * rowb; stream_pos += (uint64_t) trows * rowb;
        }
    }
    if (nd == 0 || nd >= EB_MAX_DESC) { return w; }
    if ((ctx->md_vbrsv >> 16) && (ctx->md_vbrsv >> 16) < nd) nd = ctx->md_vbrsv >> 16;   // debug: descriptor limit (MDEBOUND = n_kv | limit << 16; n_kv is 16 bits so that 4096 fits)
    if ((ctx->md_vbcfg >> 22) & 15u) { const uint32_t st0 = ((ctx->md_vbcfg >> 22) & 15u) * 16u; if (st0 < nd) { memmove(eb_d, eb_d + st0, (nd - st0) * sizeof(eb_d[0])); nd -= st0; np = 0; } }   // debug: start at descriptor
    const uint64_t step_bytes = wbytes + kvbytes + stbytes;
    if (w + 4 <= end) { w[0] = (63u << 16) | (tag << 8) | ((ctx->md_vbcfg >> 18) & 0xf) | (ctx->md_eb_batch << 12); w[1] = (uint32_t) (wbytes >> 10); w[2] = (uint32_t) (kvbytes >> 10); w[3] = (uint32_t) (stbytes >> 10); w += 4; }   // byte breakdown: weights / K,V / state (KiB)
    if (w + 4 <= end) { uint32_t fk = 0, fw = 0; for (uint32_t k = 0; k < nd; k++) { if (!fk && eb_d[k].kind == 2) fk = (uint32_t) eb_d[k].addr; if (!fw && eb_d[k].kind < 2) fw = (uint32_t) eb_d[k].addr; }
        w[0] = 68u << 16; w[1] = fk; w[2] = fw; w[3] = (uint32_t) (ctx->vtcm_base) ; w += 4; }
    struct eb_job job; memset(&job, 0, sizeof(job)); job.ctx = ctx; job.nd = nd; job.np = np;
    job.v_infl = ctx->md_ebv[0] & 0xffff; job.v_gap = ctx->md_ebv[0] >> 16; job.v_stall = ctx->md_ebv[1] & 0xffff; job.v_drain = ctx->md_ebv[1] >> 16; job.v_sthr = ctx->md_ebv[2] & 0xff; job.v_sper = (ctx->md_ebv[2] >> 8) ? (ctx->md_ebv[2] >> 8) : 10;
    job.v_ring = ctx->md_ebv[3] & 0xffff; if (job.v_ring > 7168) job.v_ring = 7168; job.v_unl = (ctx->md_ebv[3] >> 16) & 1; job.v_shape = (ctx->md_ebv[3] >> 17) & 1;
    const uint32_t ckc = (ctx->md_vbcfg >> 8) & 7u, cT = (ctx->md_vbcfg >> 11) & 7u;
    job.cq = 0; job.c0 = 1;
    if (ckc && cT >= 1 && cT <= 6) {
        const struct kvl_variant * gv = kvl_find(((ctx->md_vbcfg >> 15) & 1) ? "gemv.a1.k4.shr.p" : "gemv.default");   // bit 15: the kv4 variant
        job.cK = (ckc == 2 || ckc == 5) ? 8192 : 2048; job.cT = cT; job.gf = gv ? (kvl_gemv_fn) gv->fn[0] : NULL;
        job.ckind = ckc <= 2 ? 0 : (ckc == 4 ? 2 : 1);   // ckc 1/2 GEMV K 2048/8192, 3/5 HVX VTCM loads only K 2048/8192, 4 scalar only
        // (root cause of the v75 hang, obY75 14:02): v75 has 4 HVX contexts and the queue's last thread (index n_threads - 1) is the scalar agent without one
        // a 4-thread run put a GEMV on it, which never got an HVX context, so the replay never joined (host blocked in dspqueue_read). Placement now: HVX compute on
        // threads holding a context; the chain moves to the scalar thread when the compute needs every context (decode's own layout on v75); else refused (record 71)
        const uint32_t nh = (qurt_hvx_get_units() >> 8) & 0xFF, nt = ctx->n_threads;
        if (job.ckind == 2) { if (cT + 1 > nt) job.refuse = 1; }
        else if (cT >= 6) { if (nh < 6) job.refuse = 2; }
        else if (cT + 1 <= nh) { }   // chain on 0, compute on 1..cT (all hold contexts)
        else if (cT <= nh && nt > nh) { job.cq = nt - 1; job.c0 = 0; }   // compute on 0..cT-1 (main included), chain on the scalar thread
        else job.refuse = 3;
        { extern volatile uint32_t md_ord_nohvx;   // (obK75 gemv4 / obKC75 scalar4 hangs, both with a job on queue index n_threads - 1): on v75 that thread is the dedicated
          // scalar agent (AGENTX); a bench job placed on it never ran, whatever its kind. Every placement that needs it is refused (reason 6)
          const uint32_t jobs = job.cq ? nt : 1 + (cT >= 6 ? 5 : cT);
          if (!job.refuse && md_ord_nohvx != 0xffffffffu && jobs > md_ord_nohvx) job.refuse = 6; }
        if (job.refuse) job.cK = 0;
        const uint32_t nk = job.cK / 32;
        job.gstride = ((size_t) 2 * nk * 576 + 512 + 127) & ~(size_t) 127;
        job.gshared = ctx->vtcm_base + EB_RING + 4096;                       // activation (md4 layout) outside the ring
        job.gbase = ((ctx->md_vbcfg >> 14) & 1) ? ctx->vtcm_base : job.gshared + (size_t) nk * 1280 + 4096;   // bit 14: tile operands inside the DMA ring (same VTCM banks the chain is writing)
        if (!job.cK) { }
        else if (!job.gf || (job.gbase + (size_t) 6 * job.gstride) > ctx->vtcm_base + ctx->vtcm_size_total || (job.gshared + (size_t) nk * 1280) > ctx->vtcm_base + ctx->vtcm_size_total) job.cK = 0;
        else { for (uint32_t t = 0; t < 6; t++) eb_fill(job.gbase + t * job.gstride, job.gstride, t + 1); eb_fill(job.gshared, (size_t) nk * 1280, 77); }
    }
    if (ckc && !job.cK) {   // a requested contended replay that cannot run is refused visibly (record 71: reason, requested threads, HVX contexts, queue threads); no replay runs
        if (w + 4 <= end) { w[0] = (71u << 16) | (job.refuse ? job.refuse : 4u); w[1] = cT | (ckc << 8); w[2] = (qurt_hvx_get_units() >> 8) & 0xFF; w[3] = ctx->n_threads; w += 4; }
        return w;
    }
    FARF(ALWAYS, "ebound: nd %u np %u start", nd, np);
    work_queue_run(ctx->work_queue, eb_fn, &job, job.cK ? (job.cq ? ctx->n_threads : 1 + (job.cT >= 6 ? 5 : job.cT)) : (job.v_sthr ? 1 + (job.v_sthr > 4 ? 4 : job.v_sthr) : 1));
    if (job.nohvx) {   // a compute thread got no HVX context within 50 ms: refused (record 71 reason 5: mask of those threads), the rates of this run are not reported
        if (w + 4 <= end) { w[0] = (71u << 16) | 5u; w[1] = cT | (ckc << 8); w[2] = (qurt_hvx_get_units() >> 8) & 0xFF; w[3] = ctx->n_threads | (job.nohvx << 8); w += 4; }
        return w;
    }
    if (job.stuck && w + 4 <= end) { w[0] = 64u << 16; w[1] = job.stuck_i; w[2] = (uint32_t) eb_d[job.stuck_i].addr; w[3] = (uint32_t) (eb_d[job.stuck_i].addr >> 32) | (eb_d[job.stuck_i].kind << 28); w += 4; if (w + 4 > end) return w; w[0] = (65u << 16) | job.stuck_s; w[1] = eb_d[job.stuck_i].bytes; w[2] = eb_d[job.stuck_i].rows; w[3] = eb_d[job.stuck_i].src_stride; w += 4; if (w + 4 <= end && eb_d[job.stuck_i].kind < 2) { const struct htp_tensor * T = &ctx->md_eb_tens[eb_d[job.stuck_i].pad]; w[0] = 66u << 16 | (T->flags & 0xffff); w[1] = (uint32_t) T->data; w[2] = (uint32_t) T->size; w[3] = T->ne[0] | 0; w += 4; if (w + 4 <= end) { w[0] = 67u << 16; w[1] = T->ne[1]; w[2] = 0; w[3] = 0; w += 4; } } return w; }
    for (uint32_t mode = 0; mode < 4; mode++) for (int rep = 0; rep < 2; rep++)
        if (w + 4 <= end && (mode < 2 || (mode == 2 && job.cK) || (mode == 3 && (job.v_infl || job.v_gap || job.v_stall || job.v_sthr || job.v_ring || job.v_unl || job.v_shape)))) { w[0] = (62u << 16) | mode | (ctx->md_eb_batch << 4) | (tag << 8); w[1] = nd; w[2] = (uint32_t) (step_bytes >> 10); w[3] = (uint32_t) job.med[mode * 2 + rep]; w += 4; }
    if (job.cK) for (uint32_t t = 0; t < 6; t++) if (job.gc[t] && w + 4 <= end) { w[0] = (69u << 16) | (job.cT << 4) | ckc; w[1] = t; w[2] = (uint32_t) job.gc[t]; w[3] = (uint32_t) job.gt[t]; w += 4; }   // per thread: tiles computed, ticks
    for (uint32_t mm = 0; mm < 4; mm += 3) if (job.pm_m[mm * 2 + 1][0] | job.pm_m[mm * 2 + 1][1] | job.pm_m[mm * 2 + 1][2] | job.pm_m[mm * 2 + 1][3] | job.pm_m[mm * 2 + 1][4] | job.pm_m[mm * 2 + 1][5] | job.pm_m[mm * 2 + 1][6] | job.pm_m[mm * 2 + 1][7]) if (w + 8 <= end) {
        const uint32_t * pq = job.pm_m[mm * 2 + 1];   // PMU deltas of the last rep of mode 0 / 3: 8 counters in two records
        w[0] = (72u << 16) | (mm << 8) | 0; w[1] = pq[0]; w[2] = pq[1]; w[3] = pq[2]; w[4] = (72u << 16) | (mm << 8) | 1; w[5] = pq[3]; w[6] = pq[4]; w[7] = pq[5]; w += 8;
        if (w + 4 <= end) { w[0] = (72u << 16) | (mm << 8) | 2; w[1] = pq[6]; w[2] = pq[7]; w[3] = 0; w += 4; }
    }
    if (job.cK && w + 12 <= end) {   // PMU deltas over the contended windows (GGML_HEXAGON_PROFILE=<8 events> enables the counters)
        w[0] = (70u << 16) | 0; w[1] = job.pmu[0]; w[2] = job.pmu[1]; w[3] = job.pmu[2];
        w[4] = (70u << 16) | 1; w[5] = job.pmu[3]; w[6] = job.pmu[4]; w[7] = job.pmu[5];
        w[8] = (70u << 16) | 2; w[9] = job.pmu[6]; w[10] = job.pmu[7]; w[11] = (uint32_t) job.win_ticks; w += 12;
    }
    return w;
}

// MDEBOUND = 1: n_kv 256 and 1024 (tag 0 / 1); MDEBOUND = n (> 1): that window only (tag 0)
uint32_t * md_ebound_run(struct htp_context * ctx, uint32_t * w, uint32_t * end) {
    if (ctx->md_vbcfg & 0x100000) return w;   // debug: no replay at all
    if ((ctx->md_vbrsv & 0xffff) > 1) return eb_one(ctx, ctx->md_vbrsv & 0xffff, 0, w, end);
    w = eb_one(ctx, 256, 0, w, end);
    return eb_one(ctx, 1024, 1, w, end);
}

// ---- MDDREPLAY: differential replay of the captured agent stream of one decode step (memdec.c md_dcap) -----------------------------------------------------
struct md_dcap_ent { uint32_t src, dst, tb, row, rows, dst_stride, src_stride; uint16_t kind, shape; };
extern struct md_dcap_ent md_dcap[];
extern volatile uint32_t md_dcap_n, md_dcap_state;
struct dr_job { struct htp_context * ctx; uint32_t mode; volatile uint32_t phase; uint64_t med; kvl_gemv_fn gf; uint8_t * gbase, * gshared; size_t gstride; uint32_t cK; uint64_t gc[8]; };
static void dr_tile(struct dr_job * j, uint32_t t) { uint8_t * b = j->gbase + (size_t) t * j->gstride; const uint32_t nk = j->cK / 32; j->gf(j->cK, (float *) (b + (size_t) 2 * nk * 576), b, b + (size_t) nk * 576, j->gshared, 32); }
static void dr_fn(unsigned int n, unsigned int ii, void * data) {
    struct dr_job * j = data; struct htp_context * ctx = j->ctx; (void) n;
    if (ii != 0) {   // mode 1: HVX workers read VTCM (the ring region the DMA is writing) flat out while the stream replays
        for (;;) { uint32_t p; while ((p = j->phase) == 0) asm volatile(" pause(#16)\n"); if (p == 3) break; while (j->phase == 1) { for (int r = 0; r < 8; r++) dr_tile(j, ii); j->gc[ii] += 8; } }
        return;
    }
    dma_queue * q = ctx->dma[0]; dma_ring * ring = q->ring0;
    uint32_t cap = dma_queue_capacity(q); cap = cap > 8 ? cap - 2 : 6; if (cap > 200) cap = 200;
    const uint32_t N = md_dcap_n; uint64_t ticks[10];
    for (uint32_t step = 0; step < 10; step++) {
        uint32_t depth = 0; if (j->mode == 1) j->phase = 1;
        const uint64_t t0 = HAP_perf_get_qtimer_count();
        for (uint32_t i = 0; i < N; i++) {
            const struct md_dcap_ent * e = &md_dcap[i];
            while (depth >= cap) { volatile dma_descriptor_2d * dd = &ring->desc[ring->pop_idx]; while (!dd->done) dmpoll(); dma_queue_pop(q); depth--; }
            q->ring0->tail = q->ring0->tail;   // the chain tail is the ring's own
            if (e->shape) dma_ring_push_single_2d(ring, dma_make_data(e->dst, e->src), e->dst_stride, e->src_stride, e->row, e->rows);
            else dma_ring_push_single_1d(ring, dma_make_data(e->dst, e->src), e->tb);
            depth++;
        }
        while (depth > 0) { volatile dma_descriptor_2d * dd = &ring->desc[ring->pop_idx]; while (!dd->done) dmpoll(); dma_queue_pop(q); depth--; }
        ticks[step] = HAP_perf_get_qtimer_count() - t0; if (j->mode == 1) j->phase = 0;
    }
    uint64_t s[8]; uint32_t k = 0; for (uint32_t i = 2; i < 10; i++) s[k++] = ticks[i];
    for (uint32_t a = 0; a < k; a++) for (uint32_t b = a + 1; b < k; b++) if (s[b] < s[a]) { uint64_t t = s[a]; s[a] = s[b]; s[b] = t; }
    j->med = s[k / 2]; j->phase = 3;
}
// after the capture batch: replay (a) exactly as captured, back-to-back through the ring; (c) = (a) with 5 HVX workers running GEMV tiles from the ring region. Records cs 81: variant | N | KiB | ticks.
uint32_t * md_dreplay_run(struct htp_context * ctx, uint32_t * res) {
    if (md_dcap_state != 2 || md_dcap_n < 100) return NULL;
    md_dcap_state = 3;
    uint32_t * w = res + 1, * end = res + 4000; uint64_t bytes = 0; for (uint32_t i = 0; i < md_dcap_n; i++) bytes += md_dcap[i].tb;
    uint32_t n2 = 0, nshape = 0; for (uint32_t i = 0; i < md_dcap_n; i++) { if (md_dcap[i].shape) nshape++; if (md_dcap[i].kind) n2++; }
    *w++ = (82u << 16); *w++ = md_dcap_n; *w++ = nshape; *w++ = n2;   // stream summary: descriptors, 2-D descriptors, K/V-or-state records
    work_queue_wakeup(ctx->work_queue);
    for (uint32_t mode = 0; mode < 2; mode++) {
        struct dr_job j; memset(&j, 0, sizeof(j)); j.ctx = ctx; j.mode = mode;
        if (mode == 1) {
            const struct kvl_variant * gv = kvl_find("gemv.default"); j.gf = gv ? (kvl_gemv_fn) gv->fn[0] : NULL; j.cK = 2048;
            const uint32_t nk = 64; j.gstride = ((size_t) 2 * nk * 576 + 512 + 127) & ~(size_t) 127; j.gbase = ctx->vtcm_base; j.gshared = ctx->vtcm_base + (7u << 20);
            if (!j.gf) continue;
            for (uint32_t t = 0; t < 6; t++) eb_fill(j.gbase + t * j.gstride, j.gstride, t + 1); eb_fill(j.gshared, (size_t) nk * 1280, 77);
        }
        work_queue_run(ctx->work_queue, dr_fn, &j, mode ? 6 : 1);
        if (w + 4 <= end) { *w++ = (81u << 16) | mode; *w++ = md_dcap_n; *w++ = (uint32_t) (bytes >> 10); *w++ = (uint32_t) j.med; }
    }
    res[0] = (uint32_t) (w - res - 1);
    return w;
}
