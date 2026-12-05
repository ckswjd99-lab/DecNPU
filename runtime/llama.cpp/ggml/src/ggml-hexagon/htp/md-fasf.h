// (plan kernels.fa_sf, GGML_HEXAGON_MDFASF, HTP_T2_FASF): decode FA QK / PV bodies for one 64-row K/V block on the v79 IEEE HVX
// instructions (vdmpy / vmpy hf x hf -> sf with accumulate), instead of the qf32 products + horizontal reduction trees of the kvl bodies.
//
// QK: the K block of one KV head (64 rows x DK hf, row stride k_rs) is transposed once per block as 32-bit words (one word = 2 hf of one row)
// with 5 vshuff butterfly passes per 32 x 32 word tile, so that a vector holds the same d-pair of 32 consecutive rows. Then for each head of
// the GQA group: score[r] += K[r][2p] q[2p] + K[r][2p+1] q[2p+1] with one vdmpyacc (sf accumulate) per d-pair and 32-row half, the q pair
// splatted as a word. No horizontal reduction. Output = the kvl_fa_qk_fn layout: out[2h] rows 0..31, out[2h + 1] rows 32..63 (sf), times scale.
// PV: acc[d] = acc[d] * ms + sum_r P[r] V[r][d] with one vmpyacc (hf x hf -> sf pair) per row and head; the V row is half-word shuffled once
// per row (shared by the heads of the group) so that the pair's lo / hi are d 0..31 / 32..63 (as in the kvl bodies); DV 64 or 128.
// Exact math, IEEE sf accumulation (not the bits of the qf32 bodies). v79+ only: the callers fall back to the kvl / md-qkx bodies below.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>

#if __HVX_ARCH__ >= 79
#define MDSF_INL static inline __attribute__((always_inline))

// transpose a 32 x 32 tile of 32-bit words in place (r[i] = row i -> r[j] = column j)
MDSF_INL void mdsf_tr32(HVX_Vector * r) {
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

// QK of NH heads (q[h]: DK hf, 128-aligned) over one 64-row block; DK = 64 or 128
MDSF_INL void mdsf_qk(const uint8_t * const * q, uint32_t nh, uint32_t dk, const uint8_t * k_base, size_t k_rs, float scale, HVX_Vector * out) {
    HVX_Vector acc[4][2];
    for (uint32_t h = 0; h < nh; h++) acc[h][0] = acc[h][1] = Q6_V_vzero();
    HVX_Vector t[32];
    for (uint32_t c = 0; c < dk / 64; c++) {          // 64 hf = 32 words of each row per column tile
        for (uint32_t rh = 0; rh < 2; rh++) {         // rows 0..31, 32..63
            const uint8_t * kb = k_base + (size_t) (32 * rh) * k_rs + 128 * c;
#pragma unroll
            for (int i = 0; i < 32; i++) t[i] = *(const HVX_Vector *) (kb + (size_t) i * k_rs);
            mdsf_tr32(t);                              // t[p] = word p (d-pair 32 c + p) of rows 32 rh .. 32 rh + 31
            for (uint32_t h = 0; h < nh; h++) {
                const uint32_t * qw = (const uint32_t *) q[h] + 32 * c;
                HVX_Vector a0 = acc[h][rh], a1 = Q6_V_vzero();   // two chains: latency of the accumulate
#pragma unroll
                for (int p = 0; p < 32; p += 2) {
                    a0 = Q6_Vsf_vdmpyacc_VsfVhfVhf(a0, t[p], Q6_V_vsplat_R(qw[p]));
                    a1 = Q6_Vsf_vdmpyacc_VsfVhfVhf(a1, t[p + 1], Q6_V_vsplat_R(qw[p + 1]));
                }
                acc[h][rh] = Q6_Vsf_vadd_VsfVsf(a0, a1);
            }
        }
    }
    union { float f; int32_t i; } u = { .f = scale };
    const HVX_Vector sv = Q6_V_vsplat_R(u.i);
    for (uint32_t h = 0; h < nh; h++) { out[2 * h] = Q6_Vsf_vmpy_VsfVsf(acc[h][0], sv); out[2 * h + 1] = Q6_Vsf_vmpy_VsfVsf(acc[h][1], sv); }
}

// PV of NH heads over one 64-row block: vkq[h] (DV f32, 128-aligned) = vkq[h] * ms[h] + sum_r P[h][r] V[r]; P[h] = 64 hf (rows), ms[h] = sf splat
MDSF_INL void mdsf_pv(const uint8_t * v_base, size_t v_rs, uint32_t nh, uint32_t dv, const HVX_Vector * P, const HVX_Vector * ms, float * const * vkq) {
    HVX_Vector pb[4] __attribute__((aligned(128)));
    for (uint32_t h = 0; h < nh; h++) pb[h] = P[h];
    for (uint32_t c = 0; c < dv / 64; c++) {
        HVX_VectorPair a[4];
        for (uint32_t h = 0; h < nh; h++) {
            const HVX_Vector * x = (const HVX_Vector *) vkq[h] + 2 * c;
            a[h] = Q6_W_vcombine_VV(Q6_Vsf_vmpy_VsfVsf(x[1], ms[h]), Q6_Vsf_vmpy_VsfVsf(x[0], ms[h]));
        }
        const uint8_t * vb = v_base + 128 * c;
        if (nh == 4) {
#pragma unroll 2
            for (uint32_t j = 0; j < 64; j++) {
                const HVX_Vector x0 = Q6_Vh_vshuff_Vh(*(const HVX_Vector *) (vb + (size_t) j * v_rs));
#pragma unroll
                for (int h = 0; h < 4; h++) {
                    const uint32_t hh = ((const uint16_t *) &pb[h])[j];
                    a[h] = Q6_Wsf_vmpyacc_WsfVhfVhf(a[h], x0, Q6_V_vsplat_R(hh | (hh << 16)));
                }
            }
        } else {
            for (uint32_t j = 0; j < 64; j++) {
                const HVX_Vector x0 = Q6_Vh_vshuff_Vh(*(const HVX_Vector *) (vb + (size_t) j * v_rs));
                for (uint32_t h = 0; h < nh; h++) {
                    const uint32_t hh = ((const uint16_t *) &pb[h])[j];
                    a[h] = Q6_Wsf_vmpyacc_WsfVhfVhf(a[h], x0, Q6_V_vsplat_R(hh | (hh << 16)));
                }
            }
        }
        for (uint32_t h = 0; h < nh; h++) {
            HVX_Vector * x = (HVX_Vector *) vkq[h] + 2 * c;
            x[0] = Q6_V_lo_W(a[h]); x[1] = Q6_V_hi_W(a[h]);
        }
    }
}
#endif

// kvl_fa_qk_fn / kvl_fa_pv_fn shaped entry points (head count and head_dim fixed per symbol)
#if __HVX_ARCH__ >= 79
#define MDSF_QK(dk_, n_) static __attribute__((noinline)) void mdsf_qk##dk_##_n##n_(const uint8_t * const * q, const uint8_t * k, size_t rs, float sc, HVX_Vector * o) { mdsf_qk(q, n_, dk_, k, rs, sc, o); }
#define MDSF_PV(dv_, n_) static __attribute__((noinline)) void mdsf_pv##dv_##_n##n_(const uint8_t * v, size_t rs, const HVX_Vector * P, const HVX_Vector * ms, float * const * a) { mdsf_pv(v, rs, n_, dv_, P, ms, a); }
MDSF_QK(64, 1) MDSF_QK(64, 2) MDSF_QK(64, 4) MDSF_QK(128, 1) MDSF_QK(128, 2) MDSF_QK(128, 4)
MDSF_PV(64, 1) MDSF_PV(64, 2) MDSF_PV(64, 4) MDSF_PV(128, 1) MDSF_PV(128, 2) MDSF_PV(128, 4)
#define MDSF_SEL(c_, f_, d_) ((c_) ? (f_) : (d_))
#else
#define MDSF_SEL(c_, f_, d_) (d_)
#endif

// (plan kernels.fa_qk "t16", GGML_HEXAGON_MDFAQT, HTP_T2_FAQT): QK of one 64-row block without a reduction tree and without spills.
// K is read in 16-row x 32-word tiles (one word = 2 hf of a row) and transposed in registers with 4 vshuff passes: t[i] = word i of rows 0..15 in
// lanes 0..15 and word 16 + i in lanes 16..31. Each head multiplies t[i] by its pre-built q vector qv[i] (word i in lanes 0..15, word 16 + i in lanes
// 16..31; mdq_prep, once per FA call) with the native hf x hf -> qf32 widening product (lo = even hf, hi = odd hf of each word) and keeps two qf32
// accumulators; the two 16-lane halves are added at the end of the tile row. 16 vector registers of K, 8 accumulators: everything stays in registers.
#if __HVX_ARCH__ >= 69
#define MDQ_INL static inline __attribute__((always_inline))
// qv: (dk / 64) * 16 vectors per head
// vector-only: the q row was just stored by HVX, and scalar loads of it would wait for those stores (device: 37 us per op and worker)
// rotate word i to lane 0 (word 16 + i lands in lane 16), keep lanes 0 and 16, then double the copies 1 -> 16 within each 64-byte half
MDQ_INL void mdq_prep(const uint8_t * q, uint32_t dk, HVX_Vector * qv) {
    const HVX_Vector keep = Q6_V_vmux_QVV(Q6_Q_vsetq_R(4), Q6_V_vsplat_R(-1), Q6_V_vmux_QVV(Q6_Q_vsetq_R(64), Q6_V_vzero(), Q6_V_vmux_QVV(Q6_Q_vsetq_R(68), Q6_V_vsplat_R(-1), Q6_V_vzero())));
    for (uint32_t c = 0; c < dk / 64; c++) {
        const HVX_Vector x = ((const HVX_Vector *) q)[c];
#pragma unroll 4
        for (uint32_t i = 0; i < 16; i++) {
            HVX_Vector y = Q6_V_vand_VV(Q6_V_vror_VR(x, 4 * i), keep);   // lane 0 = word i, lane 16 = word 16 + i
            y = Q6_V_vor_VV(y, Q6_V_vror_VR(y, 128 - 4));
            y = Q6_V_vor_VV(y, Q6_V_vror_VR(y, 128 - 8));
            y = Q6_V_vor_VV(y, Q6_V_vror_VR(y, 128 - 16));
            y = Q6_V_vor_VV(y, Q6_V_vror_VR(y, 128 - 32));
            qv[16 * c + i] = y;
        }
    }
}
MDQ_INL void mdq_tr16(HVX_Vector * r) {
#pragma unroll
    for (int s = 0; s < 4; s++) {
        const int w = 1 << s;
#pragma unroll
        for (int i = 0; i < 16; i++) {
            if (i & w) continue;
            const HVX_VectorPair p = Q6_W_vshuff_VVR(r[i + w], r[i], 4 << s);
            r[i] = Q6_V_lo_W(p); r[i + w] = Q6_V_hi_W(p);
        }
    }
}
MDQ_INL void mdq_qk(const HVX_Vector * const * qv, const uint32_t nh, const uint32_t dk, const uint8_t * k_base, size_t k_rs, float scale, HVX_Vector * out) {
    union { float f; int32_t i; } u = { .f = scale };
    const HVX_Vector sv = Q6_V_vsplat_R(u.i);
    const HVX_VectorPred lo = Q6_Q_vsetq_R(64);
    HVX_Vector half[4];
#pragma unroll 1
    for (uint32_t rq = 0; rq < 4; rq++) {
        HVX_Vector al[4], ah[4];
#pragma unroll
        for (uint32_t h = 0; h < nh; h++) al[h] = ah[h] = Q6_V_vzero();
#pragma unroll
        for (uint32_t c = 0; c < dk / 64; c++) {
            HVX_Vector t[16];
            const uint8_t * kb = k_base + (size_t) (16 * rq) * k_rs + 128 * c;
#pragma unroll
            for (int i = 0; i < 16; i++) t[i] = *(const HVX_Vector *) (kb + (size_t) i * k_rs);
            mdq_tr16(t);
#pragma unroll
            for (int i = 0; i < 16; i++) {
#pragma unroll
                for (uint32_t h = 0; h < nh; h++) {
                    const HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(t[i], qv[h][16 * c + i]);
                    al[h] = Q6_Vqf32_vadd_Vqf32Vqf32(al[h], Q6_V_lo_W(p));
                    ah[h] = Q6_Vqf32_vadd_Vqf32Vqf32(ah[h], Q6_V_hi_W(p));
                }
            }
        }
#pragma unroll
        for (uint32_t h = 0; h < nh; h++) {
            const HVX_Vector s = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(al[h], ah[h]));            // lanes 0..15: words 0..15, 16..31: words 16..31 (rows 16 rq + lane)
            const HVX_Vector f = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s, Q6_V_vror_VR(s, 64)));      // lanes 0..15: the full dot products
            if (rq & 1) out[2 * h + (rq >> 1)] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(Q6_V_vmux_QVV(lo, half[h], Q6_V_vror_VR(f, 64)), sv));
            else half[h] = f;
        }
    }
}
#define MDQ_QK(dk_, n_) static __attribute__((noinline)) void mdq_qk##dk_##_n##n_(const HVX_Vector * const * qv, const uint8_t * k, size_t rs, float sc, HVX_Vector * o) { mdq_qk(qv, n_, dk_, k, rs, sc, o); }
MDQ_QK(64, 1) MDQ_QK(64, 2) MDQ_QK(64, 4) MDQ_QK(128, 1) MDQ_QK(128, 2) MDQ_QK(128, 4)
#endif
