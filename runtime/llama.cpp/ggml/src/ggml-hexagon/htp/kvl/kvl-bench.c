// KVL device-side variant bench (GGML_HEXAGON_MDVBENCH=<group> [MDVSET=<ids>] [MDVSHAPE=<n,...>] [MDVTHR=<max threads>]): every selected registry
// variant runs on VTCM-resident data (no DMA, a single set of HVX worker threads, no concurrent DMA chain) for T = 1, 2, n_threads worker threads and
// the shapes of the models; one result record (4 words) per (variant, shape, param, T):
//   w0 = (60 << 16) | T   w1 = registry index | shape << 16   w2 = param (GEMV K, fixed-op n, 0 for FA)   w3 = ticks per call x 16 (19.2 MHz qtimer)
// The host turns them into "mdvb <id> <shape> thr <n> us <t> gbps <r>" lines (ggml-hexagon.cpp). Called from md_bench_run (memdec.c).
#include <HAP_perf.h>
#include <stdint.h>
#include <string.h>
#include "kvl.h"
#include "kvl-check.h"   // ops: setup / call / fp64 check shared with the simulator sweep
#include "../htp-ctx.h"
#include "../htp-ops.h"

#define VB_CS 60

struct vb_job {
    const struct kvl_variant * v;
    int       shape;
    uint32_t  param;
    uint8_t * base;
    size_t    stride;
    uint8_t * shared;   // GEMV activation (md4 layout), read by every thread
    uint32_t * actc;    // compact activation words (gemv.xg.*: vx1 of the r = 1 call), NULL for the other variants
    uint32_t  reps;
};

static void vb_fill(uint8_t * p, size_t n, uint32_t seed) {
    uint32_t s = seed * 2654435761u + 1u;
    for (size_t i = 0; i + 4 <= n; i += 4) { s = s * 1664525u + 1013904223u; memcpy(p + i, &s, 4); }
}

static void vb_fn(unsigned int n, unsigned int i, void * data) {
    (void) n;
    struct vb_job * j = data;
    uint8_t * b = j->base + (size_t) i * j->stride;
    const uint32_t reps = j->reps;
    if (kvlc_is2(j->v->op)) { kvlc_timing = 1; for (uint32_t r = 0; r < reps; r++) kvlc_call(j->v->op, j->v->fn[j->shape], j->shape, b, KO_O); return; }   // (state evolves in place)
    switch (j->v->op) {
        case KVL_FA_QK: case KVL_FA_QK64: {
            const size_t rs = j->v->op == KVL_FA_QK ? 256 : 128;
            const uint8_t * q[4] = { b + 16384, b + 16384 + 256, b + 16384 + 512, b + 16384 + 768 };
            HVX_Vector * out = (HVX_Vector *) (b + 20480);
            const kvl_fa_qk_fn f = (kvl_fa_qk_fn) j->v->fn[j->shape];
            for (uint32_t r = 0; r < reps; r++) f(q, b, rs, 0.0883883f, out);
            break;
        }
        case KVL_FA_PV: case KVL_FA_PV64: {
            const size_t rs = j->v->op == KVL_FA_PV ? 256 : 128;
            const HVX_Vector * P = (const HVX_Vector *) (b + 16384);
            const HVX_Vector * ms = (const HVX_Vector *) (b + 16384 + 512);
            float * vk[4] = { (float *) (b + 20480), (float *) (b + 20480 + 512), (float *) (b + 20480 + 1024), (float *) (b + 20480 + 1536) };
            const kvl_fa_pv_fn f = (kvl_fa_pv_fn) j->v->fn[j->shape];
            for (uint32_t r = 0; r < reps; r++) f(b, rs, P, ms, vk);
            break;
        }
        case KVL_GEMV_Q4_0: {
            const uint32_t nk = j->param / 32;
            const uint8_t * w0 = b, * w1 = b + (size_t) nk * 576;
            float * s = (float *) (b + (size_t) 2 * nk * 576);
            const kvl_gemv_fn f = (kvl_gemv_fn) j->v->fn[j->shape];
            const void * x1 = j->actc ? (const void *) j->actc : (const void *) w1;   // r = 1 xg variants read the compact words through vx1
            for (uint32_t r = 0; r < reps; r++) f(j->param, s, w0, x1, j->shared, 32);
            break;
        }
        case KVL_RMSNORM: {
            const float * x = (const float *) b, * w = (const float *) (b + j->param * 4); float * y = (float *) (b + 2 * j->param * 4);
            const kvl_rms_fn f = (kvl_rms_fn) j->v->fn[0];
            for (uint32_t r = 0; r < reps; r++) f(x, w, y, j->param, 1e-6f);
            break;
        }
        default: {   // swiglu, add: two inputs, one output
            const float * x = (const float *) b, * w = (const float *) (b + j->param * 4); float * y = (float *) (b + 2 * j->param * 4);
            const kvl_add_fn f = (kvl_add_fn) j->v->fn[0];
            for (uint32_t r = 0; r < reps; r++) f(x, w, y, j->param);
            break;
        }
    }
}


// ---- device correctness check (md_vbcfg bit 16, GGML_HEXAGON_MDVCHECK=1): the variant against an fp64 reference computed on the DSP, next to the default kernel
// on the same data. The simulator cannot see silicon-only precision loss (e.g. qf32 x qf32 multiplies); this is the gate that keeps a less precise variant out.
// Record: w0 = (61 << 16) | pass, w1 = idx | shape << 16, w2 = rms error x 1000 (condition ulps) of the variant, w3 = of the default kernel
// (GEMV / fixed ops: w2 = max relative difference to the default kernel x 1e9, w3 = 0). pass: rms_var <= 1.15 rms_def + 0.05 for FA.
static uint32_t vc_s = 7;
static double vc_g(void) { double a = 0; for (int i = 0; i < 4; i++) { vc_s = vc_s * 1664525u + 1013904223u; a += (double) ((int32_t) vc_s >> 8) / 8388608.0; } return a * 0.866; }
static double vc_pow2(int e) { double r = 1; while (e > 0) { r *= 2; e--; } while (e < 0) { r *= 0.5; e++; } return r; }

static void vc_fa(const struct kvl_variant * v, int sh, uint8_t * b, double * rv, double * rd) {
    const int is64 = v->op == KVL_FA_QK64 || v->op == KVL_FA_PV64, isqk = v->op == KVL_FA_QK || v->op == KVL_FA_QK64;
    const int dk = is64 ? 64 : 128, nh = sh == 0 ? 1 : sh == 1 ? 2 : 4;
    const struct kvl_variant * dq = kvl_find(is64 ? "fa_qk64.default" : "fa_qk.default"), * dp = kvl_find(is64 ? "fa_pv64.default" : "fa_pv.default");
    _Float16 * K = (_Float16 *) b, * V = (_Float16 *) (b + 16384), * Q = (_Float16 *) (b + 32768);
    HVX_Vector * out = (HVX_Vector *) (b + 36864); HVX_Vector * P = (HVX_Vector *) (b + 40960), * ms = (HVX_Vector *) (b + 41472);
    float * acc0 = (float *) (b + 42496), * acc1 = (float *) (b + 45056), * acc2 = (float *) (b + 47616);
    double sq[2] = { 0, 0 }; int n[2] = { 0, 0 };
    vc_s = 7;
    for (int trial = 0; trial < 3; trial++) {
        double ck[128];
        for (int d = 0; d < 128; d++) { vc_s = vc_s * 1664525u + 1013904223u; ck[d] = trial == 0 ? 1.0 : vc_pow2((int) ((vc_s >> 20) % (trial == 1 ? 7 : 11)) - (trial == 1 ? 3 : 5)); }
        for (int r = 0; r < 64; r++) for (int d = 0; d < dk; d++) K[r * dk + d] = (_Float16) (float) (vc_g() * ck[d]);
        for (int h = 0; h < 4; h++) for (int d = 0; d < dk; d++) Q[h * 128 + d] = (_Float16) (float) (vc_g() * ck[d]);
        for (int r = 0; r < 64; r++) for (int d = 0; d < dk; d++) V[r * dk + d] = (_Float16) (float) (vc_g() * ck[(d * 7) & 127]);
        const uint8_t * q[4] = { (const uint8_t *) (Q), (const uint8_t *) (Q + 128), (const uint8_t *) (Q + 256), (const uint8_t *) (Q + 384) };
        for (int pass = 0; pass < 2; pass++) {
            const struct kvl_variant * f = pass ? (isqk ? dq : v) : v;
            if (isqk) {
                const kvl_fa_qk_fn fn = (kvl_fa_qk_fn) (pass ? dq->fn[sh] : v->fn[sh]);
                fn(q, (const uint8_t *) K, (size_t) dk * 2, 0.0883883f, out);
                const float * o = (const float *) out;
                for (int h = 0; h < nh; h++) for (int r = 0; r < 64; r++) {
                    double a = 0, c = 0; for (int d = 0; d < dk; d++) { const double p = (double) K[r * dk + d] * (double) Q[h * 128 + d]; a += p; c += (p < 0 ? -p : p); }
                    a *= 0.0883883f; c = c * 0.0883883f + 1e-300;
                    const double e = ((double) o[(h * 2 + r / 32) * 32 + r % 32] - a) / c * 16777216.0; sq[pass] += e * e; n[pass]++;
                }
            } else {
                (void) f;
                const kvl_fa_pv_fn fn = (kvl_fa_pv_fn) (pass ? dp->fn[sh] : v->fn[sh]);
                float * accs[4] = { acc0, acc0 + 128, acc0 + 256, acc0 + 384 };
                for (int h = 0; h < nh; h++) {
                    uint16_t * ph = (uint16_t *) &P[h]; double m = 0;
                    for (int r = 0; r < 64; r++) { vc_s = vc_s * 1664525u + 1013904223u; const _Float16 pv = (_Float16) ((float) (vc_s >> 12) * (1.0f / 1048576.0f)); __builtin_memcpy(&ph[r], &pv, 2); m += (double) pv; }
                    (void) m;
                    const float msf = 0.9f; __builtin_memcpy(&ms[h], &msf, 4); { uint32_t w = *(uint32_t *) &msf; ms[h] = Q6_V_vsplat_R(w); }
                    for (int i = 0; i < 128; i++) { acc1[h * 128 + i] = 0.3f * (float) vc_g(); acc0[h * 128 + i] = acc1[h * 128 + i]; }
                }
                fn((const uint8_t *) V, (size_t) dk * 2, P, ms, accs);
                for (int h = 0; h < nh; h++) for (int d = 0; d < dk; d++) {
                    double ref = (double) acc1[h * 128 + d] * (double) 0.9f, c = ref < 0 ? -ref : ref;
                    for (int r = 0; r < 64; r++) { _Float16 pv; __builtin_memcpy(&pv, (uint16_t *) &P[h] + r, 2); const double t = (double) pv * (double) V[r * dk + d]; ref += t; c += (t < 0 ? -t : t); }
                    const double e = ((double) acc0[h * 128 + d] - ref) / (c + 1e-300) * 16777216.0; sq[pass] += e * e; n[pass]++;
                }
            }
        }
        (void) acc2;
    }
    *rv = __builtin_sqrt(sq[0] / (n[0] ? n[0] : 1)); *rd = __builtin_sqrt(sq[1] / (n[1] ? n[1] : 1));
}

static uint32_t vb_dropped = 0;   // records that did not fit (reported by record 58 at the end: a truncated bench is void, never silently short)

static uint32_t * vb_put(uint32_t * w, uint32_t * end, uint32_t thr, uint32_t idx, uint32_t shape, uint32_t param, uint32_t t16) {
    if (w + 4 > end) { vb_dropped++; return w; }
    w[0] = (VB_CS << 16) | (thr & 0xffff); w[1] = idx | (shape << 16); w[2] = param; w[3] = t16;
    return w + 4;
}

static const uint32_t vb_gemv_k[] = { 1024, 2048, 4096, 8192, 14336 };
static const uint32_t vb_rms_n[]  = { 1024, 2048, 4096 };
static const uint32_t vb_glu_n[]  = { 3072, 6144, 8192, 9728, 14336 };
static const uint32_t vb_add_n[]  = { 1024, 2048, 4096 };

uint32_t * md_fa_x256_leaf(struct htp_context * ctx, uint32_t * w, uint32_t * end);   // leaf (flash-attn-ops.c)
// (kvl-gemv-xg.c): the gemv.xg.* bench needs real md4 operands (replicated words) and the compact copy; record 59 = lanes differing from gemv.default
int  kvl_gemv_is_xg(const void * fn);
void kvl_gemv_xg_bench_w(uint8_t * w, uint32_t K, uint32_t trial);
void kvl_gemv_xg_bench_act(uint8_t * act, uint32_t * actc, uint32_t K, uint32_t trial);
uint32_t kvl_gemv_xg_bench_cmp(const void * f, const void * d, const uint8_t * w0, const uint8_t * w1, const uint8_t * act, const uint32_t * actc, uint32_t K);
static uint32_t vb_actc[(14336 / 32 + 4) * 16] __attribute__((aligned(128)));   // cached DDR (scalar loads from VTCM are slow)

uint32_t * md_vbench_run(struct htp_context * ctx, uint32_t * w, uint32_t * end_all) {
    uint32_t * const end = end_all - 4;   // the last 4 words are kept for record 58
    if (ctx->md_vbcfg & 0x8) return md_fa_x256_leaf(ctx, w, end_all);   // GGML_HEXAGON_MDVBENCH=fa256: the head_dim-256 decode FA body instead of the registry variants
    vb_dropped = 0;
    if (kvl_registry_n > 64u * HTP_KVL_VBMASK_WORDS) {   // rows past the mask would silently never run (md_vbmask was 128 bits for 157 rows)
        w[0] = (58u << 16) | 2u; w[1] = kvl_registry_n; w[2] = 64u * HTP_KVL_VBMASK_WORDS; w[3] = 0; return w + 4;
    }
    uint8_t * base = ctx->vtcm_base;
    const size_t cap = ctx->vtcm_size_total ? ctx->vtcm_size_total : ctx->vtcm_size;
    const uint32_t thr_max = (ctx->md_vbcfg >> 8) & 0xff ? (ctx->md_vbcfg >> 8) & 0xff : ctx->n_threads;
    const uint32_t shape_mask = (ctx->md_vbcfg & 7) ? (ctx->md_vbcfg & 7) : 7;
    uint32_t tl[4] = { 1, 2, 5, 0 }; uint32_t ntl = 0;   // T = 5 op threads (the 6th is the agent)
    for (uint32_t k = 0; k < 4; k++) { uint32_t T = k < 3 ? tl[k] : ctx->n_threads; if (T > thr_max || T > ctx->n_threads) continue; if (ntl && tl[ntl - 1] == T) continue; tl[ntl++] = T; }
    for (uint32_t idx = 0; idx < kvl_registry_n; idx++) {
        if (!((ctx->md_vbmask[idx >> 6] >> (idx & 63)) & 1)) continue;
        const struct kvl_variant * v = &kvl_registry[idx];
        for (uint32_t sh = 0; sh < 3; sh++) {
            if (!((shape_mask >> sh) & 1) || !kvl_sel_probe((uint8_t) (idx + 1), (int) sh)) continue;
            if (ctx->md_vbcfg & 0x10000) {   // correctness check instead of timing
                if (kvlc_is2(v->op)) {   // the simulator sweep's check on the silicon (record 61 as for FA, then record 59: bits vs the default)
                    static double kref[128 + 128 * 128];
                    const struct kvl_variant * d = kvl_find(kvlc_default_id(v->op));
                    if (!d || !d->fn[sh] || cap < KVLC_BYTES) continue;
                    struct kvlc_res R; kvlc_check(v->op, v->fn[sh], d->fn[sh], (int) sh, base, kref, &R);
                    if (w + 8 <= end) { w[0] = (61u << 16) | (uint32_t) R.pass; w[1] = idx | (sh << 16); w[2] = (uint32_t) (R.rv * 1000.0); w[3] = (uint32_t) (R.rd * 1000.0);
                                        w[4] = 59u << 16; w[5] = idx | (sh << 16); w[6] = R.bits; w[7] = R.n; w += 8; } else vb_dropped += 2;
                    continue;
                }
                if (v->op == KVL_FA_QK || v->op == KVL_FA_PV || v->op == KVL_FA_QK64 || v->op == KVL_FA_PV64) {
                    double rv, rd; vc_fa(v, (int) sh, base, &rv, &rd);
                    const uint32_t ok = (rv <= 1.15 * rd + 0.05) ? 1u : 0u;
                    if (w + 4 <= end) { w[0] = (61u << 16) | ok; w[1] = idx | (sh << 16); w[2] = (uint32_t) (rv * 1000.0); w[3] = (uint32_t) (rd * 1000.0); w += 4; } else vb_dropped++;
                }
                continue;
            }
            const uint32_t * params; uint32_t np;
            switch (v->op) {
                case KVL_GEMV_Q4_0: params = vb_gemv_k; np = 5; break;
                case KVL_RMSNORM:   params = vb_rms_n;  np = 3; break;
                case KVL_SWIGLU:    params = vb_glu_n;  np = 5; break;
                case KVL_ADD:       params = vb_add_n;  np = 3; break;
                default: { static const uint32_t z[1] = { 0 }; params = z; np = 1; break; }
            }
            if (sh > 0 && (v->op == KVL_RMSNORM || v->op == KVL_SWIGLU || v->op == KVL_ADD)) continue;
            if (sh > 1 && v->op == KVL_GEMV_Q4_0) continue;
            for (uint32_t pi = 0; pi < np; pi++) {
                const uint32_t param = params[pi];
                size_t stride, shared_bytes = 0;
                switch (v->op) {
                    case KVL_GEMV_Q4_0: stride = ((size_t) 2 * (param / 32) * 576 + 512 + 127) & ~(size_t) 127; shared_bytes = (size_t) (param / 32) * 1280; break;
                    case KVL_RMSNORM: case KVL_SWIGLU: case KVL_ADD: stride = (size_t) 3 * param * 4; break;
                    default: stride = kvlc_is2(v->op) ? KVLC_BYTES : 65536; break;
                }
                stride = (stride + 127) & ~(size_t) 127;
                const size_t sh_off = (size_t) ctx->n_threads * stride;
                if (sh_off + shared_bytes + 4096 > cap || sh_off + shared_bytes + 4096 > (size_t) 7 * 1024 * 1024) continue;
                struct vb_job j;
                j.v = v; j.shape = (int) sh; j.param = param; j.base = base; j.stride = stride; j.shared = base + sh_off; j.reps = 1; j.actc = NULL;
                for (uint32_t t = 0; t < ctx->n_threads; t++) { if (kvlc_is2(v->op)) kvlc_setup(v->op, 1, base + (size_t) t * stride); else vb_fill(base + (size_t) t * stride, stride, t + 1); }
                if (shared_bytes) vb_fill(j.shared, shared_bytes, 77);
                if (v->op == KVL_GEMV_Q4_0 && sh == 0 && kvl_gemv_is_xg(v->fn[0])) {   // bitwise check vs gemv.default (3 scale regimes x 2 tile-rows), then time on the last operands
                    const struct kvl_variant * d = kvl_find("gemv.default");
                    const uint32_t nk = param / 32;
                    uint32_t diff = 0, n = 0;
                    for (uint32_t trial = 0; trial < 3; trial++) {
                        for (uint32_t t = 0; t < ctx->n_threads; t++) { kvl_gemv_xg_bench_w(base + (size_t) t * stride, param, trial); kvl_gemv_xg_bench_w(base + (size_t) t * stride + (size_t) nk * 576, param, trial); }
                        kvl_gemv_xg_bench_act(j.shared, vb_actc, param, trial);
                        diff += kvl_gemv_xg_bench_cmp(v->fn[0], d->fn[0], base, base + (size_t) nk * 576, j.shared, vb_actc, param); n += 64;
                    }
                    if (w + 4 <= end) { w[0] = 59u << 16; w[1] = idx | (sh << 16); w[2] = diff; w[3] = n; w += 4; } else vb_dropped++;
                    j.actc = vb_actc;
                }
                if (v->op == KVL_FA_QK || v->op == KVL_FA_QK64 || v->op == KVL_FA_PV || v->op == KVL_FA_PV64) {   // sane operands: hf values with exponents around 1
                    for (uint32_t t = 0; t < ctx->n_threads; t++) { uint16_t * h = (uint16_t *) (base + (size_t) t * stride); for (uint32_t k = 0; k < 10240; k++) h[k] = (uint16_t) (0x3000 | (h[k] & 0x8fff & 0x0fff) | (h[k] & 0x8000)); }
                }
                // calibrate: 4 calls on one thread -> reps for about 1 ms
                uint64_t t0 = HAP_perf_get_qtimer_count();
                j.reps = 4; work_queue_run(ctx->work_queue, vb_fn, &j, 1);
                uint64_t t1 = HAP_perf_get_qtimer_count();
                const uint64_t per = (t1 - t0 + 3) / 4 + 1;
                uint32_t reps = (uint32_t) (19200ull / per); if (reps < 4) reps = 4; if (reps > 4000) reps = 4000;
                for (uint32_t ti = 0; ti < ntl; ti++) {
                    j.reps = reps;
                    work_queue_run(ctx->work_queue, vb_fn, &j, tl[ti]);   // warm
                    t0 = HAP_perf_get_qtimer_count();
                    work_queue_run(ctx->work_queue, vb_fn, &j, tl[ti]);
                    t1 = HAP_perf_get_qtimer_count();
                    w = vb_put(w, end, tl[ti], idx, sh, param, (uint32_t) (((t1 - t0) * 16ull) / reps));
                }
            }
        }
    }
    if (vb_dropped) { w[0] = (58u << 16) | 1u; w[1] = vb_dropped; w[2] = 0; w[3] = 0; w += 4; }   // in the 4 kept words
    return w;
}
