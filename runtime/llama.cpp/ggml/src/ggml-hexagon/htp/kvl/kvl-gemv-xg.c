// (v75 0.8B HVX-consumer-bound GEMV): split-layout Q4_0 tile-row kernels with scalar-operand vrmpy, bit-identical to md4_vec_dot_q4_0_1t_s2.
//
// Why: on v75 an HVX thread issues about one HVX packet per 2 cycles, and the default kernel is held to ~17 packets per k-tile by its 15 vector loads
// (4 weight + 10 md4 activation + 1 unaligned scale). The 8 md4 operand vectors of a k-tile are replicated 32-bit words, so vrmpy(Vu.ub, Vv.b) with a
// replicated Vv is vrmpy(Vu.ub, Rt.b) with Rt = that word (the same integer products and sums). The words come from a compact copy in cached DDR
// (md_actc: 16 words per k-tile, [0..7] = operand words g = 0..7, [8] = the bias word = word 0 of md4 vector 9), written by the md4 quant tasks right
// after they write the md4 blocks (kvl_gemv_xg_actc). Scalar loads from VTCM cost ~55 cycles each (unpipelined), so the copy must not be in VTCM.
// Per k-tile pair: one aligned load of the 2 x 32 weight scales (the high half of the pair vector = k-tile 2j + 1, as md4_vec_dot_q4_0_1t_s) and one
// fp16 x fp16 scale product (lanes 0..31 = k-tile 2j, 32..63 = 2j + 1; the product of two fp16 values is exact in sf, so the values are those of the
// per-k-tile lower32 product).
// Float tail: per k-tile, in k order, the default's helper calls (hvx_vec_add_f32_f32 / hvx_vec_mul_f32_f32 / hvx_vec_mul_f16_f16_to_f32_*), so each arch
// takes the default's branch (v75 and v79 libraries: acc = sf(qf32(acc + sf(qf32(sf(dot) * sc)))), disassembly of xn1). This file is compiled with
// -mllvm -disable-qfp-opt (kvl/CMakeLists.txt) so the sequence is emitted as written. Integer part: exact (only the order of int32 additions differs; the high-nibble sum is a multiple of 16, so its asr is exact).
// hexagon-sim v75 (data in VTCM, K 1024 / 3584): 0 bits differ vs the production-flag default over 3 scale regimes; 1520 -> 917 (rt) / 911 (rtp) cycles.
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-variable"
#include "md-hot.h"   // MD_HOTZ
#include "kvl.h"
#include "kvl-deps.h"

#define XG_KT 1280   // = MD4_KT_BYTES
#define XG_AW 16     // compact words per k-tile
#define XGINL static inline __attribute__((always_inline))

// int32 dot of one k-tile (4 weight vectors), operand words a[0..7], acc init = the bias vector; 2 accumulators (lo with the bias, hi x 16)
XGINL HVX_Vector xg_dot(const HVX_Vector * restrict w, const uint32_t * restrict a, HVX_Vector m_lo, HVX_Vector m_hi) {
    HVX_VectorPair p1 = Q6_W_vshuff_VVR(w[1], w[0], -1);
    HVX_VectorPair p2 = Q6_W_vshuff_VVR(Q6_V_hi_W(p1), Q6_V_lo_W(p1), -1);
    HVX_VectorPair p3 = Q6_W_vshuff_VVR(w[3], w[2], -1);
    HVX_VectorPair p4 = Q6_W_vshuff_VVR(Q6_V_hi_W(p3), Q6_V_lo_W(p3), -1);
    const HVX_Vector o0 = Q6_V_lo_W(p2), o1 = Q6_V_hi_W(p2), o2 = Q6_V_lo_W(p4), o3 = Q6_V_hi_W(p4);
    HVX_Vector l = Q6_Vw_vrmpyacc_VwVubRb(Q6_V_vsplat_R(a[8]), Q6_V_vand_VV(o0, m_lo), a[0]);
    HVX_Vector h = Q6_Vw_vrmpy_VubRb(Q6_V_vand_VV(o0, m_hi), a[1]);
    l = Q6_Vw_vrmpyacc_VwVubRb(l, Q6_V_vand_VV(o1, m_lo), a[2]);
    h = Q6_Vw_vrmpyacc_VwVubRb(h, Q6_V_vand_VV(o1, m_hi), a[3]);
    l = Q6_Vw_vrmpyacc_VwVubRb(l, Q6_V_vand_VV(o2, m_lo), a[4]);
    h = Q6_Vw_vrmpyacc_VwVubRb(h, Q6_V_vand_VV(o2, m_hi), a[5]);
    l = Q6_Vw_vrmpyacc_VwVubRb(l, Q6_V_vand_VV(o3, m_lo), a[6]);
    h = Q6_Vw_vrmpyacc_VwVubRb(h, Q6_V_vand_VV(o3, m_hi), a[7]);
    return Q6_Vw_vadd_VwVw(l, Q6_Vw_vasr_VwR(h, 4));
}

// the production float tail of one k-tile, through the default's own helpers (hvx-base.h / hvx-mm-kernels-tiled.h, the calls of md_scale_q4_0 and
// md4_vec_dot_q4_0_1t_s2), so every arch takes the same branch as the default: acc = add_f32(acc, mul_f32(sf(dot), sc))
XGINL HVX_Vector xg_tail(HVX_Vector acc, HVX_Vector dot, HVX_Vector sc) {
    return hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(Q6_Vsf_equals_Vw(dot), sc));
}

// the scale products of a k-tile pair: = hvx_vec_mul_f16_f16_to_f32_pair (lo = lanes 0..31 = the default's lower32 of k-tile 2j, hi = lanes 32..63)
XGINL HVX_VectorPair xg_sc_pair(HVX_Vector ws, HVX_Vector as) { return hvx_vec_mul_f16_f16_to_f32_pair(ws, as); }

// a single k-tile with the unaligned per-k-tile scale load (odd n_k tail, or scales not 128-B aligned)
XGINL HVX_Vector xg_one(HVX_Vector acc, const uint8_t * restrict q, const uint8_t * restrict sc, const uint8_t * restrict y, const uint32_t * restrict aw,
                        uint32_t kt, HVX_Vector m_lo, HVX_Vector m_hi) {
    const HVX_Vector * restrict va = (const HVX_Vector *) (y + (size_t) kt * XG_KT);
    const HVX_Vector d = xg_dot((const HVX_Vector *) (q + (size_t) kt * 512), aw + kt * XG_AW, m_lo, m_hi);
    const HVX_Vector sv = *(const HVX_UVector *) (sc + (size_t) kt * 64);
    return xg_tail(acc, d, hvx_vec_mul_f16_f16_to_f32_lower32(sv, va[8]));   // = md_scale_q4_0 (default per k-tile)
}

// gemv.xg.rt: k-tile pairs, the compiler schedules the loop (vx1 = md_actc)
void kvl_gemv_xg_rt(uint32_t n, float * s, const void * vx0, const void * vx1, const void * vy, uint32_t valid_rows) {
    const uint8_t * restrict q = vx0, * restrict y = vy;
    const uint32_t * restrict aw = vx1;
    const uint32_t nk = n / 32;
    const uint8_t * restrict scb = q + nk * 512;
    const HVX_Vector m_lo = Q6_Vb_vsplat_R(0x0F), m_hi = Q6_Vb_vsplat_R(0xF0);
    HVX_Vector acc = Q6_V_vzero();
    uint32_t kt = 0;
    if (!((uintptr_t) scb & 127)) {
        const HVX_Vector * restrict sc = (const HVX_Vector *) scb;
        const HVX_VectorPred qlo = Q6_Q_vsetq_R(64);
        const uint32_t np = nk / 2;
        for (uint32_t j = 0; j < np; j++) {
            const uint32_t kt = 2 * j;
            const HVX_Vector * restrict va0 = (const HVX_Vector *) (y + (size_t) kt * XG_KT);
            const HVX_Vector * restrict va1 = va0 + XG_KT / 128;
            const HVX_Vector d0 = xg_dot((const HVX_Vector *) (q + (size_t) kt * 512), aw + kt * XG_AW, m_lo, m_hi);
            const HVX_Vector d1 = xg_dot((const HVX_Vector *) (q + (size_t) kt * 512 + 512), aw + kt * XG_AW + XG_AW, m_lo, m_hi);
            const HVX_VectorPair sp = xg_sc_pair(sc[kt >> 1], Q6_V_vmux_QVV(qlo, va0[8], va1[8]));
            acc = xg_tail(acc, d0, Q6_V_lo_W(sp));
            acc = xg_tail(acc, d1, Q6_V_hi_W(sp));
        }
        kt = 2 * np;
    }
    for (; kt < nk; kt++) acc = xg_one(acc, q, scb, y, aw, kt, m_lo, m_hi);
    hvx_vec_store_u(s, valid_rows * sizeof(float), acc);
}

// gemv.xg.rtp: as rt with a manual software pipeline: the integer dots and the scale product of pair j + 1 are issued before the float tail of pair j
// (the dots do not depend on the accumulator; the tail order is unchanged)
MD_HOTZ
void kvl_gemv_xg_rtp(uint32_t n, float * s, const void * vx0, const void * vx1, const void * vy, uint32_t valid_rows) {
    const uint8_t * restrict q = vx0, * restrict y = vy;
    const uint32_t * restrict aw = vx1;
    const uint32_t nk = n / 32, np = nk / 2;
    const uint8_t * restrict scb = q + nk * 512;
    const HVX_Vector m_lo = Q6_Vb_vsplat_R(0x0F), m_hi = Q6_Vb_vsplat_R(0xF0);
    HVX_Vector acc = Q6_V_vzero();
    uint32_t kt = 0;
    if (!((uintptr_t) scb & 127) && np) {
        const HVX_Vector * restrict sc = (const HVX_Vector *) scb;
        const HVX_VectorPred qlo = Q6_Q_vsetq_R(64);
#define XG_DOTS(k, D0, D1, SP) do { \
            const HVX_Vector * restrict va0_ = (const HVX_Vector *) (y + (size_t) (k) * XG_KT); \
            D0 = xg_dot((const HVX_Vector *) (q + (size_t) (k) * 512), aw + (k) * XG_AW, m_lo, m_hi); \
            D1 = xg_dot((const HVX_Vector *) (q + (size_t) (k) * 512 + 512), aw + (k) * XG_AW + XG_AW, m_lo, m_hi); \
            SP = xg_sc_pair(sc[(k) >> 1], Q6_V_vmux_QVV(qlo, va0_[8], va0_[XG_KT / 128 + 8])); } while (0)
        HVX_Vector c0, c1; HVX_VectorPair csp;
        XG_DOTS(0, c0, c1, csp);
        for (uint32_t j = 1; j < np; j++) {
            HVX_Vector n0, n1; HVX_VectorPair nsp;
            XG_DOTS(2 * j, n0, n1, nsp);
            acc = xg_tail(acc, c0, Q6_V_lo_W(csp));
            acc = xg_tail(acc, c1, Q6_V_hi_W(csp));
            c0 = n0; c1 = n1; csp = nsp;
        }
        acc = xg_tail(acc, c0, Q6_V_lo_W(csp));
        acc = xg_tail(acc, c1, Q6_V_hi_W(csp));
        kt = 2 * np;
#undef XG_DOTS
    }
    for (; kt < nk; kt++) acc = xg_one(acc, q, scb, y, aw, kt, m_lo, m_hi);
    hvx_vec_store_u(s, valid_rows * sizeof(float), acc);
}

// lane -> word index within its 64-byte half (bytes 4w..4w+3 -> w), for the compaction predicates
static const uint8_t __attribute__((aligned(128))) xg_widx[128] = {
    0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3, 4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7, 8,8,8,8, 9,9,9,9, 10,10,10,10, 11,11,11,11, 12,12,12,12, 13,13,13,13, 14,14,14,14, 15,15,15,15,
    0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3, 4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7, 8,8,8,8, 9,9,9,9, 10,10,10,10, 11,11,11,11, 12,12,12,12, 13,13,13,13, 14,14,14,14, 15,15,15,15,
};

// md_actc for k-tiles [kt0, kt0 + nkt) of the md4 activation act (kt0 and nkt even; actc 128-B aligned): one 128-B vector per k-tile pair,
// words 0..7 / 8 = k-tile kt0 + 2i operands / bias, words 16..23 / 24 = k-tile kt0 + 2i + 1. The md4 vectors 0..7 and 9 are replicated words (md4v
// quantizer: vrdelta multicast / vdelta broadcast), so word lane g of the compact vector takes that vector's lane g. HVX stores into cached DDR; the
// readers are scalar loads of other threads after the op's quant -> consume barrier (coherence: chip_hazards 'L2SCR').
MD_HOTZ
void kvl_gemv_xg_actc(const uint8_t * act, uint32_t * actc, uint32_t kt0, uint32_t nkt) {
    const HVX_Vector widx = *(const HVX_Vector *) xg_widx;
    const HVX_VectorPred qlo = Q6_Q_vsetq_R(64);
    HVX_VectorPred qg[9];
    #pragma unroll
    for (int g = 0; g < 9; g++) qg[g] = Q6_Q_vcmp_eq_VbVb(widx, Q6_Vb_vsplat_R(g));
    for (uint32_t kt = kt0; kt + 2 <= kt0 + nkt; kt += 2) {
        const HVX_Vector * restrict va0 = (const HVX_Vector *) (act + (size_t) kt * XG_KT);
        const HVX_Vector * restrict va1 = va0 + XG_KT / 128;
        HVX_Vector c = Q6_V_vzero();
        #pragma unroll
        for (int g = 0; g < 9; g++) {
            const int vi = g < 8 ? g : 9;
            c = Q6_V_vmux_QVV(qg[g], Q6_V_vmux_QVV(qlo, va0[vi], va1[vi]), c);
        }
        *(HVX_Vector *) (actc + (size_t) kt * XG_AW) = c;
    }
}

// bounded form used by the md4 quant tasks (the unbounded write overran md_actc_buf at the 4B ffn_down, K 9216): the compact words of k-tiles
// [kt0, kt0 + nkt) only if they fit into cap_kt k-tiles of actc; returns 0 when written, -1 (nothing written) when kt0 + nkt > cap_kt
int kvl_gemv_xg_actc_bounded(const uint8_t * act, uint32_t * actc, uint32_t cap_kt, uint32_t kt0, uint32_t nkt) {
    if (kt0 + nkt > cap_kt || kt0 + nkt < kt0) return -1;
    kvl_gemv_xg_actc(act, actc, kt0, nkt);
    return 0;
}

MD_HOTZ
int kvl_gemv_is_xg(const void * fn) { return fn == (const void *) kvl_gemv_xg_rt || fn == (const void *) kvl_gemv_xg_rtp; }

// ---- device leaf bench support (kvl-bench.c, GGML_HEXAGON_MDVBENCH=gemv): sane operands, the compact copy, and the bitwise compare against the default
static uint32_t xg_rs = 4242;
static inline uint32_t xg_rn(void) { xg_rs = xg_rs * 1664525u + 1013904223u; return xg_rs; }
// weight scales of a split tile-row of K: fp16 with exponents around 2^-7 (random bytes would give inf / NaN scales); the quants stay as filled
void kvl_gemv_xg_bench_w(uint8_t * w, uint32_t K, uint32_t trial) {
    const uint32_t nk = K / 32;
    uint16_t * sc = (uint16_t *) (w + nk * 512);
    for (uint32_t i = 0; i < nk * 32; i++) {
        const uint32_t x = xg_rn();
        uint16_t h = (uint16_t) (((x >> 31) << 15) | (0x2000 + ((x >> 8) & 0x1FFF)));
        if (trial == 1 && (x & 15) == 0) h = 0;
        if (trial == 2) h = (uint16_t) (((x >> 31) << 15) | (0x0400 + ((x >> 8) & 0x5FFF)));
        sc[i] = h;
    }
}
// md4 activation of K random floats (the production quantizer md4v_quantize_block_f32_q8_0) + its compact copy
void kvl_gemv_xg_bench_act(uint8_t * act, uint32_t * actc, uint32_t K, uint32_t trial) {
    float __attribute__((aligned(128))) x[128];
    for (uint32_t b = 0; b < K / 128; b++) {
        for (int i = 0; i < 128; i++) x[i] = (float) ((int32_t) xg_rn() >> 8) * (1.0f / 8388608.0f) * (trial == 2 ? 300.0f : 1.0f);
        md4v_quantize_block_f32_q8_0(x, act + (size_t) b * 4 * XG_KT);
        kvl_gemv_xg_actc(act, actc, 4 * b, 4);
    }
}
// lanes (of 2 tile-rows x 32) whose bits differ between the variant f and the default d on the same operands (w0 / w1: two split tile-rows)
uint32_t kvl_gemv_xg_bench_cmp(const void * f, const void * d, const uint8_t * w0, const uint8_t * w1, const uint8_t * act, const uint32_t * actc, uint32_t K) {
    float __attribute__((aligned(128))) a[32], b[32];
    uint32_t diff = 0;
    for (int t = 0; t < 2; t++) {
        const uint8_t * w = t ? w1 : w0;
        __builtin_memset(a, 0x55, sizeof a); __builtin_memset(b, 0x55, sizeof b);
        ((kvl_gemv_fn) f)(K, a, w, actc, act, 32);
        ((kvl_gemv_fn) d)(K, b, w, w, act, 32);
        for (int i = 0; i < 32; i++) diff += __builtin_memcmp(&a[i], &b[i], 4) != 0;
    }
    return diff;
}
