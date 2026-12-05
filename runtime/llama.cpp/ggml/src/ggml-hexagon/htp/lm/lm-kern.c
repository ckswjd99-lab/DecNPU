// lm_head consumer kernels for the packed Q4_0 tile-row (576-B k-tiles at a 576-byte stride: plan stream.desc lm_head 1d / MDT1D, the lm_head
// layout of the Qwen3.5 and Llama step tables) with the md4 activation layout (1280 B per k-tile: 8 replicated operand words, the fp16 scale vector,
// splat(-8 * sum(a))).
//
// Reference: md4_vec_dot_q4_0_1t_c (memdec-kern.h) AS THE PRODUCTION BUILD EXECUTES IT. Its source writes acc = sf(sf(acc) + sf(p[kt])) per k-tile, but the
// compiler (QFP optimizer on v75, -enable-xqf-gen + QFP on v79; disassembly of both libraries, build-sd3qa) keeps two values in qf32 per k-tile pair:
//   even kt: p0 = sf(qf32 mpy(sf(int dot), sc)); t = qf32 add(acc, p0)              (acc, p0 in sf)
//   odd  kt: p1 = qf32 mpy(sf(int dot), sc);     acc = sf(qf32 add(t, p1))          (t, p1 in qf32: no rounding between)
//   a last even k-tile of an odd count: acc = sf(qf32 add(acc, p0)).
// sc = the exact fp16 x fp16 product of the weight row scale and the activation scale (qf32 vmpy, rounded to sf: exact, 22-bit significands).
// This file is compiled without LTO / xqf-gen and with -disable-qfp-opt (lm/CMakeLists.txt), so the sequence above is emitted as written and the outputs are
// bit-identical to the reference on both chips. The integer dots are md4_accum's (exact; the order of integer additions is free).
//
// What is faster: (1) one scale product per k-tile pair (lanes 0..31 = kt, 32..63 = kt + 1; the weight scales of kt + 1 are the high half of the aligned
// vector 8, the activation scale vector holds one fp16 value in all 64 lanes), (2) no realignment of the odd k-tile's scale vector, (3) software
// pipelining: the integer dots of step j + 1 are issued before the float tail of step j (the dots do not depend on the accumulator, so its serial
// qf32 chain no longer stalls the next loads). Checked bit for bit against the reference on hexagon-sim.
#include "../md-hot.h"
#include <stddef.h>
#include <stdint.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>
#include "../lm-kern.h"

#define LM_KT_BYTES 1280   // = MD4_KT_BYTES

// = md4_accum (memdec-kern.h): int32 dot of one 32x32 Q4_0 k-tile (4 packed vectors) with one md4 activation k-tile, word r = row r
static inline HVX_Vector lm_accum(const HVX_Vector * restrict w, const HVX_Vector * restrict va, HVX_Vector m_lo, HVX_Vector m_hi) {
    HVX_Vector acc_lo = va[9];
    HVX_Vector acc_hi = Q6_V_vzero();
    #pragma unroll
    for (int P = 0; P < 2; P++) {
        HVX_VectorPair p1 = Q6_W_vshuff_VVR(w[2 * P + 1], w[2 * P], -1);
        HVX_VectorPair p2 = Q6_W_vshuff_VVR(Q6_V_hi_W(p1), Q6_V_lo_W(p1), -1);
        HVX_Vector o0 = Q6_V_lo_W(p2), o1 = Q6_V_hi_W(p2);
        acc_lo = Q6_Vw_vrmpyacc_VwVubVb(acc_lo, Q6_V_vand_VV(o0, m_lo), va[4 * P + 0]);
        acc_hi = Q6_Vw_vrmpyacc_VwVubVb(acc_hi, Q6_V_vand_VV(o0, m_hi), va[4 * P + 1]);
        acc_lo = Q6_Vw_vrmpyacc_VwVubVb(acc_lo, Q6_V_vand_VV(o1, m_lo), va[4 * P + 2]);
        acc_hi = Q6_Vw_vrmpyacc_VwVubVb(acc_hi, Q6_V_vand_VV(o1, m_hi), va[4 * P + 3]);
    }
    return Q6_Vw_vadd_VwVw(acc_lo, Q6_Vw_vasr_VwR(acc_hi, 4));
}

// sf(qf32) of the fp16 x fp16 products, as hvx_vec_mul_f16_f16_to_f32_pair (lo = lanes 0..31, hi = lanes 32..63)
static inline HVX_VectorPair lm_scale_pair(HVX_Vector ws, HVX_Vector as) {
    HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(ws, as);
    return Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(Q6_V_hi_W(p)), Q6_Vsf_equals_Vqf32(Q6_V_lo_W(p)), -4);
}

struct lm_pair { HVX_Vector s0, s1; HVX_VectorPair sc; };

// integer dots (converted to sf) and scale products of the k-tile pair (kt even, kt + 1); b = the pair's 9 aligned vectors
static inline struct lm_pair lm_dots(const HVX_Vector * restrict b, const HVX_Vector * restrict va0, HVX_Vector m_lo, HVX_Vector m_hi, HVX_VectorPred qlo) {
    const HVX_Vector * restrict va1 = va0 + LM_KT_BYTES / 128;
    HVX_Vector w1[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) w1[i] = Q6_V_valign_VVR(b[i + 5], b[i + 4], 64);
    struct lm_pair r;
    r.s0 = Q6_Vsf_equals_Vw(lm_accum(b, va0, m_lo, m_hi));
    r.s1 = Q6_Vsf_equals_Vw(lm_accum(w1, va1, m_lo, m_hi));
    r.sc = lm_scale_pair(Q6_V_vmux_QVV(qlo, b[4], b[8]), Q6_V_vmux_QVV(qlo, va0[8], va1[8]));
    return r;
}

// the production float tail of one pair
static inline HVX_Vector lm_tail(HVX_Vector acc, const struct lm_pair * p) {
    const HVX_Vector p0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p->s0, Q6_V_lo_W(p->sc)));
    const HVX_Vector t  = Q6_Vqf32_vadd_VsfVsf(acc, p0);
    const HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(p->s1, Q6_V_hi_W(p->sc));
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(t, p1));
}

// a last single k-tile (aligned: it follows an even number of k-tiles)
static inline HVX_Vector lm_single(HVX_Vector acc, const HVX_Vector * restrict b, const HVX_Vector * restrict va, HVX_Vector m_lo, HVX_Vector m_hi) {
    const HVX_Vector s = Q6_Vsf_equals_Vw(lm_accum(b, va, m_lo, m_hi));
    const HVX_Vector sc = Q6_V_lo_W(lm_scale_pair(b[4], va[8]));
    const HVX_Vector p0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(s, sc));
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(acc, p0));
}

// partial store of the first valid_rows floats (= hvx_vec_store_u, hvx-base.h)
static inline void lm_store(float * s, uint32_t valid_rows, HVX_Vector v) {
    void * dst = s;
    v = Q6_V_vlalign_VVR(v, v, (size_t) dst);
    const uint32_t left_off = (size_t) dst & 127, right_off = left_off + valid_rows * sizeof(float);
    HVX_VectorPred ql_not = Q6_Q_vsetq_R((size_t) dst);
    HVX_VectorPred qr = Q6_Q_vsetq2_R(right_off);
    if (right_off > 128) {
        Q6_vmem_QRIV(qr, (HVX_Vector *) dst + 1, v);
        qr = Q6_Q_vcmp_eq_VbVb(v, v);
    }
    ql_not = Q6_Q_or_QQn(ql_not, qr);
    Q6_vmem_QnRIV(ql_not, (HVX_Vector *) dst, v);
}

// the k-loop of p (a macro: as an inlined helper the compiler scheduled it ~5 % slower)
#define LM_P_BODY(acc, n, vx, vy) do { \
 \
    const uint8_t * restrict tile_ptr = vx; \
    const uint8_t * restrict y_q = vy; \
    const HVX_Vector m_lo = Q6_Vb_vsplat_R(0x0F); \
    const HVX_Vector m_hi = Q6_Vb_vsplat_R(0xF0); \
    const HVX_VectorPred qlo = Q6_Q_vsetq_R(64); \
    const uint32_t n_k_tiles = n / 32, np = n_k_tiles / 2; \
    acc = Q6_V_vzero(); \
    if (np) { \
        struct lm_pair cur = lm_dots((const HVX_Vector *) tile_ptr, (const HVX_Vector *) y_q, m_lo, m_hi, qlo); \
        for (uint32_t j = 1; j < np; j++) { \
            const struct lm_pair nx = lm_dots((const HVX_Vector *) (tile_ptr + j * 1152), (const HVX_Vector *) (y_q + 2 * j * LM_KT_BYTES), m_lo, m_hi, qlo); \
            acc = lm_tail(acc, &cur); \
            cur = nx; \
        } \
        acc = lm_tail(acc, &cur); \
    } \
    if (n_k_tiles & 1) acc = lm_single(acc, (const HVX_Vector *) (tile_ptr + np * 1152), (const HVX_Vector *) (y_q + 2 * np * LM_KT_BYTES), m_lo, m_hi); \
} while (0)

MD_HOT(061) void lm_vec_dot_q4_0_1t_p(uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows) {
    HVX_Vector acc;
    LM_P_BODY(acc, n, vx, vy);
    lm_store(s, valid_rows, acc);
}

MD_HOT(060) void lm_vec_dot_q4_0_1t_p4(uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q = vy;
    const HVX_Vector m_lo = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector m_hi = Q6_Vb_vsplat_R(0xF0);
    const HVX_VectorPred qlo = Q6_Q_vsetq_R(64);
    const uint32_t n_k_tiles = n / 32, np = n_k_tiles / 2, nq = np / 2;
    HVX_Vector acc = Q6_V_vzero();
    uint32_t j = 0;   // pairs done
    if (nq) {
        struct lm_pair a = lm_dots((const HVX_Vector *) tile_ptr, (const HVX_Vector *) y_q, m_lo, m_hi, qlo);
        struct lm_pair b = lm_dots((const HVX_Vector *) (tile_ptr + 1152), (const HVX_Vector *) (y_q + 2 * LM_KT_BYTES), m_lo, m_hi, qlo);
        for (uint32_t q = 1; q < nq; q++) {
            const struct lm_pair na = lm_dots((const HVX_Vector *) (tile_ptr + 2 * q * 1152), (const HVX_Vector *) (y_q + 4 * q * LM_KT_BYTES), m_lo, m_hi, qlo);
            const struct lm_pair nb = lm_dots((const HVX_Vector *) (tile_ptr + (2 * q + 1) * 1152), (const HVX_Vector *) (y_q + (4 * q + 2) * LM_KT_BYTES), m_lo, m_hi, qlo);
            acc = lm_tail(acc, &a);
            acc = lm_tail(acc, &b);
            a = na; b = nb;
        }
        acc = lm_tail(acc, &a);
        acc = lm_tail(acc, &b);
        j = 2 * nq;
    }
    if (j < np) {
        const struct lm_pair a = lm_dots((const HVX_Vector *) (tile_ptr + j * 1152), (const HVX_Vector *) (y_q + 2 * j * LM_KT_BYTES), m_lo, m_hi, qlo);
        acc = lm_tail(acc, &a);
    }
    if (n_k_tiles & 1) acc = lm_single(acc, (const HVX_Vector *) (tile_ptr + np * 1152), (const HVX_Vector *) (y_q + 2 * np * LM_KT_BYTES), m_lo, m_hi);
    lm_store(s, valid_rows, acc);
}

#if __HVX_ARCH__ == 75
// GEMV-75: kernels.lm_head p15 (MDLMK=3) = p as a modulo-scheduled pair loop, bit-identical to p
#include "lm-p15.inc"
#endif
