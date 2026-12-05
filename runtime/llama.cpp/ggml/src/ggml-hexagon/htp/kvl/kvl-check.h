// data setup, one call and the fp64 check of the ops (fa_qk256, fa_pv256, gdn, conv, silu, rownorm, rmsso, gnorm, gatemul).
// Shared by the hexagon-sim sweep and the device bench / check (kvl-bench.c, GGML_HEXAGON_MDVBENCH / MDVCHECK): one code path
// so the simulator cull and the silicon check judge the same thing.
// Metric: per output lane |x - ref| / (|ref| + 1e-3 max |ref|) x 2^24 (fp32-epsilon units relative to the value); RMS and max over all lanes and trials.
// Pass (exact math, error vs fp64 not larger than the default kernel's): rms_var <= 1.15 rms_def + 0.5 and max_var <= 2 max_def + 4.
// bits = output lanes that differ bitwise from the default on the same inputs (0: bit-identical on this data; recorded as bitwise_info by kvl_gen.py).
// The buffer b must hold KVLC_BYTES (128-B aligned).
#pragma once
#include <math.h>
#include <string.h>
#include "kvl.h"

#define KVLC_BYTES (512 * 1024)
static inline int kvlc_is2(int op) { return op == KVL_FA_QK256 || op == KVL_FA_PV256 || op == KVL_GDN || op == KVL_CONV || op == KVL_SILU || op == KVL_ROWNORM ||
                                            op == KVL_RMSSO || op == KVL_GNORM || op == KVL_GATEMUL; }
static uint32_t kvlc_s = 1;
static int kvlc_timing = 0;   // set by the timing loops: no per-call input refresh (the gdn state copy)
static inline double kvlc_g(void) { double a = 0; for (int i = 0; i < 4; i++) { kvlc_s = kvlc_s * 1664525u + 1013904223u; a += (double) ((int32_t) kvlc_s >> 8) / 8388608.0; } return a * 0.866; }
static inline int kvlc_nh(int sh) { return sh == 0 ? 1 : sh == 1 ? 2 : 4; }
// layout inside b (byte offsets)
#define KO_K  0            // fa: K / V block 64 x 256 f16 (32 KiB); gdn: state 128 x 128 f32 (64 KiB)
#define KO_K2 65536        // gdn: copy of the initial state
#define KO_V  131072       // fa: V block
#define KO_Q  196608       // fa: 4 Q rows (2 KiB); gdn: q, k, v, g (4 x 512 B); row ops: x, w, z (3 x 2 KiB)
#define KO_P  204800       // fa: P (4 vectors), ms (4 vectors)
#define KO_O  212992       // outputs (8 KiB)
#define KO_A  229376       // fa_pv: accumulators in (4 x 1 KiB), conv: kernel w
#define KO_R  262144       // second output (the default's) for the bitwise compare
#define KO_A2 393216       // fa_pv: accumulator copy
#define KVLC_GDN_S(off) ((off) == KO_O ? 327680u : 393216u)   // gdn state copies of the variant / default call
#define KVLC_N 512         // row-op length (S of the Qwen3.5 row ops)
#define KVLC_CONV_CH 1024  // conv channels (0.8B conv channels 6144 / workers: one slice)
static inline void kvlc_setup(int op, int trial, uint8_t * b) {
    kvlc_s = 7 + 131 * trial;
    if (op == KVL_FA_QK256 || op == KVL_FA_PV256) {
        _Float16 * K = (_Float16 *) (b + KO_K), * V = (_Float16 *) (b + KO_V), * Q = (_Float16 *) (b + KO_Q);
        double ck[256]; for (int d = 0; d < 256; d++) ck[d] = trial == 0 ? 1.0 : exp((trial == 1 ? 1.5 : 2.5) * kvlc_g());
        for (int r = 0; r < 64; r++) for (int d = 0; d < 256; d++) { K[r * 256 + d] = (_Float16) (float) (kvlc_g() * ck[d]); V[r * 256 + d] = (_Float16) (float) kvlc_g(); }
        for (int h = 0; h < 4; h++) for (int d = 0; d < 256; d++) Q[h * 256 + d] = (_Float16) (float) (kvlc_g() * ck[d] * 0.5);
        for (int h = 0; h < 4; h++) {
            for (int r = 0; r < 64; r++) { kvlc_s = kvlc_s * 1664525u + 1013904223u; ((_Float16 *) (b + KO_P))[h * 64 + r] = (_Float16) ((float) (kvlc_s >> 12) * (1.0f / 1048576.0f)); }
            const float m = 0.9f; uint32_t w; memcpy(&w, &m, 4); for (int l = 0; l < 32; l++) ((uint32_t *) (b + KO_P + 512))[h * 32 + l] = w;
            for (int i = 0; i < 256; i++) ((float *) (b + KO_A))[h * 256 + i] = 0.3f * (float) kvlc_g();
        }
    } else if (op == KVL_GDN) {
        float * S = (float *) (b + KO_K), * q = (float *) (b + KO_Q), * k = q + 128, * v = k + 128, * g = v + 128;
        double nk = 0;
        for (int i = 0; i < 128 * 128; i++) S[i] = (float) (0.05 * kvlc_g() * (trial == 2 ? 20.0 : 1.0));
        for (int i = 0; i < 128; i++) { q[i] = (float) kvlc_g(); k[i] = (float) kvlc_g(); nk += (double) k[i] * k[i]; v[i] = (float) kvlc_g(); }
        for (int i = 0; i < 128; i++) { k[i] = (float) (k[i] / sqrt(nk)); q[i] = (float) (q[i] / sqrt(128.0)); }   // l2-normalized k, scaled q as after gdnprep
        g[0] = (float) (-0.05 - 0.3 * fabs(kvlc_g()));
        memcpy(b + KO_K2, S, 128 * 128 * 4);
    } else if (op == KVL_CONV) {
        float * X = (float *) (b + KO_K), * W = (float *) (b + KO_V);
        for (int i = 0; i < 4 * KVLC_CONV_CH; i++) { X[i] = (float) kvlc_g(); W[i] = (float) (0.5 * kvlc_g()); }
    } else {
        float * x = (float *) (b + KO_K), * w = x + KVLC_N, * z = w + KVLC_N;
        const double sc = trial == 2 ? 30.0 : trial == 1 ? 0.05 : 1.0;
        for (int i = 0; i < KVLC_N; i++) { x[i] = (float) (sc * kvlc_g()); w[i] = (float) (0.5 + 0.5 * fabs(kvlc_g())); z[i] = (float) (2.0 * kvlc_g()); }
    }
}
// one call of fn (shape sh) on the data in b, output to b + off
static inline void kvlc_call(int op, const void * fn, int sh, uint8_t * b, uint32_t off) {
    const int nh = kvlc_nh(sh);
    switch (op) {
        case KVL_FA_QK256: {
            const uint8_t * q[4] = { b + KO_Q, b + KO_Q + 512, b + KO_Q + 1024, b + KO_Q + 1536 };
            ((kvl_fa_qk_fn) fn)(q, b + KO_K, 512, 0.0625f, (HVX_Vector *) (b + off)); break;
        }
        case KVL_FA_PV256: {
            float * acc = (float *) (b + off); memcpy(acc, b + KO_A, (size_t) nh * 1024);
            float * vk[4] = { acc, acc + 256, acc + 512, acc + 768 };
            ((kvl_fa_pv_fn) fn)(b + KO_V, 512, (const HVX_Vector *) (b + KO_P), (const HVX_Vector *) (b + KO_P + 512), vk); break;
        }
        case KVL_GDN: {
            float * S = (float *) (b + KVLC_GDN_S(off));   // the state the call updates: a copy of the initial state (64 KiB, its own region per output slot)
            if (off != KO_O || !kvlc_timing) memcpy(S, b + KO_K2, 128 * 128 * 4);   // timing: the state evolves in place (|exp(g)| < 1 keeps it bounded); v79: the 64 KiB copy per call was ~220 us of the 221 measured
            const float * q = (const float *) (b + KO_Q);
            ((kvl_gdn_fn) fn)(S, (float *) (b + off), q, q + 128, q + 256, q + 384, 0.7f, 1.0f, 128); break;
        }
        case KVL_CONV: ((kvl_conv_fn) fn)((const float *) (b + KO_K), (const float *) (b + KO_V), (float *) (b + off), KVLC_CONV_CH); break;
        case KVL_SILU: ((kvl_silu_fn) fn)((float *) (b + off), (const float *) (b + KO_K), KVLC_N); break;
        case KVL_ROWNORM: ((kvl_rms_fn) fn)((const float *) (b + KO_K), (const float *) (b + KO_K) + KVLC_N, (float *) (b + off), KVLC_N, 1e-6f); break;
        case KVL_RMSSO: ((kvl_rmsso_fn) fn)((const float *) (b + KO_K), (float *) (b + off), KVLC_N, 1e-6f, 0.0883883f, 0.0f); break;
        case KVL_GNORM: ((kvl_gnorm_fn) fn)((const float *) (b + KO_K), (const float *) (b + KO_K) + KVLC_N, (const float *) (b + KO_K) + 2 * KVLC_N, (float *) (b + off), KVLC_N, 1e-6f); break;
        case KVL_GATEMUL: ((kvl_add_fn) fn)((const float *) (b + KO_K), (const float *) (b + KO_K) + 2 * KVLC_N, (float *) (b + off), KVLC_N); break;
        default: break;
    }
}
// number of output floats of a call and their location relative to off (gdn: output row values, then the 128 x 128 state)
static inline uint32_t kvlc_nout(int op, int sh) {
    const int nh = kvlc_nh(sh);
    switch (op) { case KVL_FA_QK256: return (uint32_t) nh * 64; case KVL_FA_PV256: return (uint32_t) nh * 256; case KVL_GDN: return 128 + 128 * 128;
                  case KVL_CONV: return KVLC_CONV_CH; default: return KVLC_N; }
}
static inline float kvlc_out(int op, const uint8_t * b, uint32_t off, uint32_t i) {
    const uint8_t * o = b + off;
    if (op == KVL_FA_QK256) { const uint32_t h = i / 64, r = i % 64; return ((const float *) o)[(h * 2 + r / 32) * 32 + r % 32]; }
    if (op == KVL_GDN) return i < 128 ? ((const float *) o)[i] : ((const float *) (b + KVLC_GDN_S(off)))[i - 128];
    return ((const float *) o)[i];
}
static inline double kvlc_sig(double x) { return 1.0 / (1.0 + exp(-x)); }
// fp64 reference of output lane i (computed for all lanes into ref[])
static void kvlc_ref(int op, int sh, const uint8_t * b, double * ref) {
    const int nh = kvlc_nh(sh);
    if (op == KVL_FA_QK256) {
        const _Float16 * K = (const _Float16 *) (b + KO_K), * Q = (const _Float16 *) (b + KO_Q);
        for (int h = 0; h < nh; h++) for (int r = 0; r < 64; r++) { double a = 0; for (int d = 0; d < 256; d++) a += (double) K[r * 256 + d] * (double) Q[h * 256 + d]; ref[h * 64 + r] = a * 0.0625; }
    } else if (op == KVL_FA_PV256) {
        const _Float16 * V = (const _Float16 *) (b + KO_V), * P = (const _Float16 *) (b + KO_P);
        for (int h = 0; h < nh; h++) for (int d = 0; d < 256; d++) { double a = (double) ((const float *) (b + KO_A))[h * 256 + d] * (double) 0.9f; for (int j = 0; j < 64; j++) a += (double) P[h * 64 + j] * (double) V[j * 256 + d]; ref[h * 256 + d] = a; }
    } else if (op == KVL_GDN) {
        const float * S0 = (const float *) (b + KO_K2), * q = (const float *) (b + KO_Q), * k = q + 128, * v = k + 128, * g = v + 128;
        const double gt = exp((double) g[0]);
        for (int j = 0; j < 128; j++) {
            double rg[128], s1 = 0, s2 = 0;
            for (int i = 0; i < 128; i++) { rg[i] = (double) S0[j * 128 + i] * gt; s1 += rg[i] * k[i]; }
            const double dl = ((double) v[j] - s1) * (double) 0.7f;
            for (int i = 0; i < 128; i++) { const double nw = rg[i] + (double) k[i] * dl; ref[128 + j * 128 + i] = nw; s2 += nw * q[i]; }
            ref[j] = s2;
        }
    } else if (op == KVL_CONV) {
        const float * X = (const float *) (b + KO_K), * W = (const float *) (b + KO_V);
        for (int c = 0; c < KVLC_CONV_CH; c++) { const int cb = c / 32 * 32, l = c % 32; double a = 0; for (int t = 0; t < 4; t++) a += (double) X[cb * 4 + 4 * l + t] * (double) W[cb * 4 + 4 * l + t]; ref[c] = a; }
    } else {
        const float * x = (const float *) (b + KO_K), * w = x + KVLC_N, * z = w + KVLC_N;
        double ss = 0; for (int i = 0; i < KVLC_N; i++) ss += (double) x[i] * x[i];
        const double rs = 1.0 / sqrt(ss / KVLC_N + 1e-6);
        for (int i = 0; i < KVLC_N; i++) {
            switch (op) {
                case KVL_SILU: ref[i] = x[i] * kvlc_sig(x[i]); break;
                case KVL_ROWNORM: ref[i] = x[i] * rs * w[i]; break;
                case KVL_RMSSO: ref[i] = x[i] * rs * (double) 0.0883883f; break;
                case KVL_GNORM: ref[i] = x[i] * rs * w[i] * z[i] * kvlc_sig(z[i]); break;
                default: ref[i] = x[i] * kvlc_sig(z[i]); break;   // gatemul: a = x, g = z
            }
        }
    }
}
struct kvlc_res { double rv, rd, mv, md; uint32_t bits, n; int pass; };
// variant fn against the default dfn on 3 trials (fresh inputs for every call: gdn updates its state copy)
static void kvlc_check(int op, const void * fn, const void * dfn, int sh, uint8_t * b, double * ref, struct kvlc_res * R) {
    kvlc_timing = 0;   // the check refreshes every input per call
    double sv = 0, sd = 0; R->mv = R->md = 0; R->bits = 0; R->n = 0;
    const uint32_t no = kvlc_nout(op, sh);
    for (int t = 0; t < 3; t++) {
        kvlc_setup(op, t, b);
        kvlc_ref(op, sh, b, ref);
        double mx = 0; for (uint32_t i = 0; i < no; i++) if (fabs(ref[i]) > mx) mx = fabs(ref[i]);
        kvlc_call(op, fn, sh, b, KO_O);
        kvlc_call(op, dfn, sh, b, KO_R);
        for (uint32_t i = 0; i < no; i++) {
            const float x = kvlc_out(op, b, KO_O, i), y = kvlc_out(op, b, KO_R, i);
            const double den = fabs(ref[i]) + 1e-3 * mx + 1e-30;
            const double ev = fabs((double) x - ref[i]) / den * 16777216.0, ed = fabs((double) y - ref[i]) / den * 16777216.0;
            sv += ev * ev; sd += ed * ed; if (!(ev <= R->mv)) R->mv = ev; if (!(ed <= R->md)) R->md = ed;
            uint32_t ux, uy; memcpy(&ux, &x, 4); memcpy(&uy, &y, 4); R->bits += ux != uy; R->n++;
        }
    }
    R->rv = sqrt(sv / R->n); R->rd = sqrt(sd / R->n);
    R->pass = R->rv <= 1.15 * R->rd + 0.5 && R->mv <= 2.0 * R->md + 4.0;
}
static inline const char * kvlc_default_id(int op) {
    switch (op) { case KVL_FA_QK256: return "fa_qk256.default"; case KVL_FA_PV256: return "fa_pv256.default"; case KVL_GDN: return "gdn.default"; case KVL_CONV: return "conv4.default";
                  case KVL_SILU: return "silu.default"; case KVL_ROWNORM: return "rownorm.default"; case KVL_RMSSO: return "rmsso.default"; case KVL_GNORM: return "gnorm.default"; default: return "gatemul.default"; }
}
