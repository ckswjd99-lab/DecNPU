#ifndef HTP_MD_FWHT_H
#define HTP_MD_FWHT_H

// memdec (HTP_MD2_FWHT / HTP_MD2_ATTFQ): in-place fast Walsh-Hadamard transform of one f32 row on HVX
// y = H_n x / sqrt(n) (Sylvester order, = llama.cpp's orthonormal rotation matrix), n = 32 * 2^k <= 256, 128-aligned row.

#include <math.h>
#include "hvx-base.h"

#define MD_FWH_ADD(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b))
#define MD_FWH_SUB(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a, b))
#define MD_FWH_MUL(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b))

static inline HVX_Vector md_fwh_lanes(HVX_Vector v, uint32_t sl, HVX_VectorPred lo) {
    const HVX_Vector up = Q6_V_vror_VR(v, sl * 4);          // lane i <- v[i + s]
    const HVX_Vector dn = Q6_V_vror_VR(v, 128 - sl * 4);    // lane i <- v[i - s]
    return Q6_V_vmux_QVV(lo, MD_FWH_ADD(v, up), MD_FWH_SUB(dn, v));
}

static inline void md_fwh_row_inplace(float * row, uint32_t n) {
    static const int32_t lane[32] __attribute__((aligned(128))) = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 };
    const HVX_Vector li = *(const HVX_Vector *) lane;
    HVX_VectorPred lo[5];
    for (uint32_t b = 0; b < 5; b++) lo[b] = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(li, Q6_V_vsplat_R(1 << b)), Q6_V_vzero());
    const uint32_t nv = n / 32;
    HVX_Vector * v = (HVX_Vector *) row;
    HVX_Vector t[8];
    for (uint32_t i = 0; i < nv; i++) {
        HVX_Vector x = v[i];
        for (uint32_t b = 0; b < 5; b++) x = md_fwh_lanes(x, 1u << b, lo[b]);
        t[i] = x;
    }
    for (uint32_t s = 1; s < nv; s *= 2) {
        for (uint32_t i = 0; i < nv; i++) {
            if (i & s) continue;
            const HVX_Vector a = t[i], c = t[i + s];
            t[i]     = MD_FWH_ADD(a, c);
            t[i + s] = MD_FWH_SUB(a, c);
        }
    }
    const HVX_Vector sc = hvx_vec_splat_f32(1.0f / sqrtf((float) n));
    for (uint32_t i = 0; i < nv; i++) v[i] = MD_FWH_MUL(t[i], sc);
}

#endif
