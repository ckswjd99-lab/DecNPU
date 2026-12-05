#include "md-hot.h"   // MD_HOTZ
// memdec: faster Q4_0 x Q8_0 GEMV tile kernels for the DMA-agent consumer path (GGML_HEXAGON_MDKERN).
// Included by matmul-ops.c after hvx-mm-kernels-tiled.h.
//
// The repacked Q4_0 tile (htp layout) stores, in each of its 4 packed vectors, the nibbles of row r in the bytes
// r, r + 32, r + 64, r + 96 (low and high nibble). The original kernel (accum_4bit_32x1) builds the row-per-word
// operand with vshuff(-1) + 2 x valign + 2 x vshuff(-2) per packed vector (5 permutes). Here the bytes are
// transposed with two single-vector byte shuffles (vshuff(vshuff(v)): word r = bytes r, r+32, r+64, r+96), and
// the nibbles are split afterwards with vand / vlsr. The activation is quantized into a matching layout
// ("md" layout: same int8 values and scales, the 4 bytes per word re-ordered: low-nibble operand gets the
// even k of each 8-k group, high-nibble operand the odd k), so every int32 dot product is a permutation of
// the same exact integer addends, and the float tail (scale multiply and the accumulation order over k-tiles)
// is the one of tiled_vec_dot_q4_0_32x1: the results are bit-identical.

#ifndef HTP_MEMDEC_KERN_H
#define HTP_MEMDEC_KERN_H

// q8_0 tiled block (4 k-tiles of 32) in the md layout: per k-tile 8 operand vectors + scale vector (1152 B)
static inline void md_quantize_block_f32_q8_0_tiled(float * restrict x, uint8_t * restrict y_block) {
    HVX_Vector * vx = (HVX_Vector *) x;
    HVX_Vector zero = Q6_V_vzero();

    HVX_Vector vmax0_sf = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx[0]));
    HVX_Vector vmax1_sf = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx[1]));
    HVX_Vector vmax2_sf = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx[2]));
    HVX_Vector vmax3_sf = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx[3]));

    HVX_Vector vx0_qf = Q6_Vqf32_vsub_VsfVsf(vx[0], zero);
    HVX_Vector vx1_qf = Q6_Vqf32_vsub_VsfVsf(vx[1], zero);
    HVX_Vector vx2_qf = Q6_Vqf32_vsub_VsfVsf(vx[2], zero);
    HVX_Vector vx3_qf = Q6_Vqf32_vsub_VsfVsf(vx[3], zero);

    HVX_Vector vmax0_qf = Q6_Vqf32_vsub_VsfVsf(vmax0_sf, zero);
    HVX_Vector vmax1_qf = Q6_Vqf32_vsub_VsfVsf(vmax1_sf, zero);
    HVX_Vector vmax2_qf = Q6_Vqf32_vsub_VsfVsf(vmax2_sf, zero);
    HVX_Vector vmax3_qf = Q6_Vqf32_vsub_VsfVsf(vmax3_sf, zero);

    HVX_Vector vmax01_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vmax1_qf, vmax0_qf)));
    HVX_Vector vmax23_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vmax3_qf, vmax2_qf)));

    HVX_Vector vx01_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vx1_qf, vx0_qf)));
    HVX_Vector vx23_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vx3_qf, vx2_qf)));

    HVX_Vector vd01_qf16 = Q6_Vqf16_vmpy_VhfVhf(vmax01_hf, Q6_Vh_vsplat_R(0x2008));
    HVX_Vector vd23_qf16 = Q6_Vqf16_vmpy_VhfVhf(vmax23_hf, Q6_Vh_vsplat_R(0x2008));
    HVX_Vector vd01_hf   = Q6_Vhf_equals_Vqf16(vd01_qf16);
    HVX_Vector vd23_hf   = Q6_Vhf_equals_Vqf16(vd23_qf16);

    HVX_Vector vd01_inv_hf = hvx_vec_inverse_f16(vd01_hf);
    HVX_Vector vd23_inv_hf = hvx_vec_inverse_f16(vd23_hf);
    vx01_hf                = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vx01_hf, vd01_inv_hf));
    vx23_hf                = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vx23_hf, vd23_inv_hf));

    HVX_Vector vx01_i16 = hvx_vec_i16_from_hf_rnd_sat(vx01_hf);
    HVX_Vector vx23_i16 = hvx_vec_i16_from_hf_rnd_sat(vx23_hf);
    HVX_Vector vx_i8    = Q6_Vb_vpack_VhVh_sat(vx23_i16, vx01_i16);

    HVX_VectorPair vp01 = Q6_W_vshuff_VVR(vd01_hf, vd01_hf, -64);
    HVX_VectorPair vp23 = Q6_W_vshuff_VVR(vd23_hf, vd23_hf, -64);

    // even bytes (even k) -> bytes 0..63, odd bytes -> 64..127: block b even k 2m at 16b + m, odd at 64 + 16b + m
    HVX_Vector vd = Q6_Vb_vdeal_Vb(vx_i8);

    static const uint8_t __attribute__((aligned(128))) repl[128] = {
        0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x10, 0x10, 0x10, 0x10, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x20, 0x20, 0x20, 0x20, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x10, 0x10, 0x10, 0x10, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x40, 0x40, 0x40, 0x40, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x10, 0x10, 0x10, 0x10, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x20, 0x20, 0x20, 0x20, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x10, 0x10, 0x10, 0x10, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
    };
    HVX_Vector v_repl_ctrl = * (const HVX_Vector *) repl;

    #pragma unroll
    for (int b = 0; b < 4; b++) {
        HVX_Vector r_scale;
        if (b == 0) {
            r_scale = Q6_V_lo_W(vp01);
        } else if (b == 1) {
            r_scale = Q6_V_hi_W(vp01);
        } else if (b == 2) {
            r_scale = Q6_V_lo_W(vp23);
        } else {
            r_scale = Q6_V_hi_W(vp23);
        }
        HVX_Vector * restrict dst = (HVX_Vector *) (y_block + b * 1152);
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            // operand 2i: k 8i, 8i+2, 8i+4, 8i+6 (low nibbles); operand 2i+1: k 8i+1, +3, +5, +7 (high nibbles)
            dst[2 * i + 0] = Q6_V_vdelta_VV(Q6_V_vror_VR(vd, 16 * b + 4 * i), v_repl_ctrl);
            dst[2 * i + 1] = Q6_V_vdelta_VV(Q6_V_vror_VR(vd, 64 + 16 * b + 4 * i), v_repl_ctrl);
        }
        dst[8] = r_scale;
    }
}

static void md_quantize_row_f32_q8_0_tiled(float * restrict x, uint8_t * restrict y, uint32_t k) {
    const uint32_t nb = (k + QK_Q8_0_TILED - 1) / QK_Q8_0_TILED;
    for (uint32_t i = 0; i < nb; i++) {
        md_quantize_block_f32_q8_0_tiled(x + i * QK_Q8_0_TILED, y + i * 4 * 1152);
    }
}

// int32 dot products of one 32x32 Q4_0 tile (640 B VTCM slot) with one md-layout k-tile, word r = row r
static inline HVX_Vector md_accum_q4_0_32x1(const HVX_Vector * restrict vptr, const HVX_Vector * restrict v_act,
                                            HVX_Vector mask_h4, HVX_Vector i8) {
    HVX_Vector v_sum0 = Q6_V_vzero();
    HVX_Vector v_sum1 = Q6_V_vzero();
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        HVX_Vector t  = Q6_Vb_vshuff_Vb(Q6_Vb_vshuff_Vb(vptr[i]));
        HVX_Vector lo = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(t, mask_h4), i8);
        HVX_Vector hi = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(t, 4), i8);
        v_sum0 = Q6_Vw_vrmpyacc_VwVbVb(v_sum0, lo, v_act[i * 2 + 0]);
        v_sum1 = Q6_Vw_vrmpyacc_VwVbVb(v_sum1, hi, v_act[i * 2 + 1]);
    }
    return Q6_Vw_vadd_VwVw(v_sum0, v_sum1);
}

static inline HVX_Vector md_scale_q4_0(HVX_Vector v_sum, HVX_Vector v_scale_w, HVX_Vector v_scale_a) {
    HVX_Vector v_sum_sf    = Q6_Vsf_equals_Vw(v_sum);
    HVX_Vector v_scale_comb = hvx_vec_mul_f16_f16_to_f32_lower32(v_scale_w, v_scale_a);
    return hvx_vec_mul_f32_f32(v_sum_sf, v_scale_comb);
}

// one tile row (n / 32 k-tiles), same result as tiled_vec_dot_q4_0_32x1(n, s, vx, vy_orig_layout, valid_rows, NULL)
static void md_vec_dot_q4_0_1t(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy,
                               uint32_t valid_rows) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q = vy;
    HVX_Vector v_sum_float = Q6_V_vzero();
    const HVX_Vector i8 = Q6_Vb_vsplat_R(8);
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    const uint32_t n_k_tiles = n / 32;
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr  = (const HVX_Vector *) (tile_ptr + kt * 640);
        const HVX_Vector * restrict v_act = (const HVX_Vector *) (y_q + kt * 1152);
        HVX_Vector v_sum = md_accum_q4_0_32x1(vptr, v_act, mask_h4, i8);
        v_sum_float = hvx_vec_add_f32_f32(v_sum_float, md_scale_q4_0(v_sum, vptr[4], v_act[8]));
    }
    hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum_float);
}

// two tile rows sharing the activation loads; each output is computed exactly as by md_vec_dot_q4_0_1t
static void md_vec_dot_q4_0_2t(const uint32_t n, float * restrict s0, float * restrict s1,
                               const void * restrict vx0, const void * restrict vx1, const void * restrict vy,
                               uint32_t valid0, uint32_t valid1) {
    const uint8_t * restrict t0 = vx0;
    const uint8_t * restrict t1 = vx1;
    const uint8_t * restrict y_q = vy;
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    const HVX_Vector i8 = Q6_Vb_vsplat_R(8);
    const HVX_Vector mask_h4 = Q6_Vb_vsplat_R(0x0F);
    const uint32_t n_k_tiles = n / 32;
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict w0    = (const HVX_Vector *) (t0 + kt * 640);
        const HVX_Vector * restrict w1    = (const HVX_Vector *) (t1 + kt * 640);
        const HVX_Vector * restrict v_act = (const HVX_Vector *) (y_q + kt * 1152);
        HVX_Vector a00 = Q6_V_vzero(), a01 = Q6_V_vzero(), a10 = Q6_V_vzero(), a11 = Q6_V_vzero();
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            const HVX_Vector x0 = v_act[i * 2 + 0];
            const HVX_Vector x1 = v_act[i * 2 + 1];
            HVX_Vector p  = Q6_Vb_vshuff_Vb(Q6_Vb_vshuff_Vb(w0[i]));
            HVX_Vector q  = Q6_Vb_vshuff_Vb(Q6_Vb_vshuff_Vb(w1[i]));
            a00 = Q6_Vw_vrmpyacc_VwVbVb(a00, Q6_Vb_vsub_VbVb(Q6_V_vand_VV(p, mask_h4), i8), x0);
            a01 = Q6_Vw_vrmpyacc_VwVbVb(a01, Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(p, 4), i8), x1);
            a10 = Q6_Vw_vrmpyacc_VwVbVb(a10, Q6_Vb_vsub_VbVb(Q6_V_vand_VV(q, mask_h4), i8), x0);
            a11 = Q6_Vw_vrmpyacc_VwVbVb(a11, Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(q, 4), i8), x1);
        }
        const HVX_Vector sa = v_act[8];
        acc0 = hvx_vec_add_f32_f32(acc0, md_scale_q4_0(Q6_Vw_vadd_VwVw(a00, a01), w0[4], sa));
        acc1 = hvx_vec_add_f32_f32(acc1, md_scale_q4_0(Q6_Vw_vadd_VwVw(a10, a11), w1[4], sa));
    }
    hvx_vec_store_u(s0, valid0 * sizeof(float), acc0);
    hvx_vec_store_u(s1, valid1 * sizeof(float), acc1);
}

// ---------------------------------------------------------------------------------------------------------------
// md3 variant: 4x32 byte transpose of a PAIR of packed vectors with two 2-vector byte shuffles (vshuff(Vu,Vv,-1)
// twice = rotate-left-2 of the 8-bit (vector, byte) index), nibbles split with vand 0x0F / 0xF0 (the high part is
// accumulated x16 and shifted back exactly), and the activation applied as a scalar word (vrmpy(Vu.ub, Rt.b)):
// the activation is the same in every lane, so each operand is just 4 bytes. The -8 offset of Q4_0 becomes the
// exact integer term -8 * sum(a) that initialises the accumulator. Same int32 per row and k-tile as the original,
// same float tail -> bit-identical.
//
// md3 activation layout, 256 B per k-tile: [0, 128) the replicated fp16 scale vector (= dst[8] of the q8_0 tiled
// layout); then 8 words W[g], g = 4P + 2v + nib, byte j of W[g] = a[16P + 4j + 2v + nib]; then word 8 = -8 * sum(a).
// Output vector v of pair P (packed vectors 2P, 2P+1) holds in word r, byte j = 2s + p6, the packed byte of vector
// 2P+s at quarter 2*p6 + v of row r; quarter q, nibble nib of packed vector i is k = 8i + 2q + nib.

#define MD3_KT_BYTES 256

static inline void md3_quantize_block_f32_q8_0(float * restrict x, uint8_t * restrict y_block) {
    // identical int8 values and scales as quantize_block_f32_q8_0_tiled
    HVX_Vector * vx = (HVX_Vector *) x;
    HVX_Vector zero = Q6_V_vzero();

    HVX_Vector vmax0_sf = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx[0]));
    HVX_Vector vmax1_sf = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx[1]));
    HVX_Vector vmax2_sf = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx[2]));
    HVX_Vector vmax3_sf = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx[3]));

    HVX_Vector vx0_qf = Q6_Vqf32_vsub_VsfVsf(vx[0], zero);
    HVX_Vector vx1_qf = Q6_Vqf32_vsub_VsfVsf(vx[1], zero);
    HVX_Vector vx2_qf = Q6_Vqf32_vsub_VsfVsf(vx[2], zero);
    HVX_Vector vx3_qf = Q6_Vqf32_vsub_VsfVsf(vx[3], zero);

    HVX_Vector vmax0_qf = Q6_Vqf32_vsub_VsfVsf(vmax0_sf, zero);
    HVX_Vector vmax1_qf = Q6_Vqf32_vsub_VsfVsf(vmax1_sf, zero);
    HVX_Vector vmax2_qf = Q6_Vqf32_vsub_VsfVsf(vmax2_sf, zero);
    HVX_Vector vmax3_qf = Q6_Vqf32_vsub_VsfVsf(vmax3_sf, zero);

    HVX_Vector vmax01_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vmax1_qf, vmax0_qf)));
    HVX_Vector vmax23_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vmax3_qf, vmax2_qf)));

    HVX_Vector vx01_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vx1_qf, vx0_qf)));
    HVX_Vector vx23_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vx3_qf, vx2_qf)));

    HVX_Vector vd01_qf16 = Q6_Vqf16_vmpy_VhfVhf(vmax01_hf, Q6_Vh_vsplat_R(0x2008));
    HVX_Vector vd23_qf16 = Q6_Vqf16_vmpy_VhfVhf(vmax23_hf, Q6_Vh_vsplat_R(0x2008));
    HVX_Vector vd01_hf   = Q6_Vhf_equals_Vqf16(vd01_qf16);
    HVX_Vector vd23_hf   = Q6_Vhf_equals_Vqf16(vd23_qf16);

    HVX_Vector vd01_inv_hf = hvx_vec_inverse_f16(vd01_hf);
    HVX_Vector vd23_inv_hf = hvx_vec_inverse_f16(vd23_hf);
    vx01_hf                = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vx01_hf, vd01_inv_hf));
    vx23_hf                = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vx23_hf, vd23_inv_hf));

    HVX_Vector vx01_i16 = hvx_vec_i16_from_hf_rnd_sat(vx01_hf);
    HVX_Vector vx23_i16 = hvx_vec_i16_from_hf_rnd_sat(vx23_hf);
    HVX_Vector vx_i8    = Q6_Vb_vpack_VhVh_sat(vx23_i16, vx01_i16);

    HVX_VectorPair vp01 = Q6_W_vshuff_VVR(vd01_hf, vd01_hf, -64);
    HVX_VectorPair vp23 = Q6_W_vshuff_VVR(vd23_hf, vd23_hf, -64);

    HVX_Vector * vy = (HVX_Vector *) y_block;
    vy[0 * (MD3_KT_BYTES / 128)] = Q6_V_lo_W(vp01);
    vy[1 * (MD3_KT_BYTES / 128)] = Q6_V_hi_W(vp01);
    vy[2 * (MD3_KT_BYTES / 128)] = Q6_V_lo_W(vp23);
    vy[3 * (MD3_KT_BYTES / 128)] = Q6_V_hi_W(vp23);

    int8_t __attribute__((aligned(128))) a8[128];
    *(HVX_Vector *) a8 = vx_i8;
    for (int b = 0; b < 4; b++) {
        const int8_t * a = a8 + 32 * b;
        uint32_t * wd = (uint32_t *) (y_block + b * MD3_KT_BYTES + 128);
        int32_t sum = 0;
        for (int k = 0; k < 32; k++) sum += a[k];
        for (int g = 0; g < 8; g++) {
            const int P = g >> 2, m = g & 3;   // m = 2v + nib
            const uint8_t * u = (const uint8_t *) a + 16 * P + m;
            wd[g] = (uint32_t) u[0] | ((uint32_t) u[4] << 8) | ((uint32_t) u[8] << 16) | ((uint32_t) u[12] << 24);
        }
        wd[8] = (uint32_t) (-8 * sum);
    }
}

static void md3_quantize_row_f32_q8_0(float * restrict x, uint8_t * restrict y, uint32_t k) {
    const uint32_t nb = (k + QK_Q8_0_TILED - 1) / QK_Q8_0_TILED;
    for (uint32_t i = 0; i < nb; i++) {
        md3_quantize_block_f32_q8_0(x + i * QK_Q8_0_TILED, y + i * 4 * MD3_KT_BYTES);
    }
}

// int32 dot products of one tile k-tile (word r = row r), same integers as accum_4bit_32x1 with the q8_0 layout
static inline HVX_Vector md3_accum(const HVX_Vector * restrict w, const uint32_t * restrict aw,
                                   HVX_Vector m_lo, HVX_Vector m_hi) {
    HVX_Vector acc_lo = Q6_V_vsplat_R(aw[8]);
    HVX_Vector acc_hi = Q6_V_vzero();
    #pragma unroll
    for (int P = 0; P < 2; P++) {
        HVX_VectorPair p1 = Q6_W_vshuff_VVR(w[2 * P + 1], w[2 * P], -1);
        HVX_VectorPair p2 = Q6_W_vshuff_VVR(Q6_V_hi_W(p1), Q6_V_lo_W(p1), -1);
        HVX_Vector o0 = Q6_V_lo_W(p2), o1 = Q6_V_hi_W(p2);
        acc_lo = Q6_Vw_vrmpyacc_VwVubRb(acc_lo, Q6_V_vand_VV(o0, m_lo), aw[4 * P + 0]);
        acc_hi = Q6_Vw_vrmpyacc_VwVubRb(acc_hi, Q6_V_vand_VV(o0, m_hi), aw[4 * P + 1]);
        acc_lo = Q6_Vw_vrmpyacc_VwVubRb(acc_lo, Q6_V_vand_VV(o1, m_lo), aw[4 * P + 2]);
        acc_hi = Q6_Vw_vrmpyacc_VwVubRb(acc_hi, Q6_V_vand_VV(o1, m_hi), aw[4 * P + 3]);
    }
    return Q6_Vw_vadd_VwVw(acc_lo, Q6_Vw_vasr_VwR(acc_hi, 4));
}

static void md3_vec_dot_q4_0_1t(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy,
                                uint32_t valid_rows) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q = vy;
    HVX_Vector acc = Q6_V_vzero();
    const HVX_Vector m_lo = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector m_hi = Q6_Vb_vsplat_R(0xF0);
    const uint32_t n_k_tiles = n / 32;
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict w  = (const HVX_Vector *) (tile_ptr + kt * 640);
        const uint8_t * restrict    ya = y_q + kt * MD3_KT_BYTES;
        HVX_Vector v_sum = md3_accum(w, (const uint32_t *) (ya + 128), m_lo, m_hi);
        acc = hvx_vec_add_f32_f32(acc, md_scale_q4_0(v_sum, w[4], *(const HVX_Vector *) ya));
    }
    hvx_vec_store_u(s, valid_rows * sizeof(float), acc);
}

static void md3_vec_dot_q4_0_2t(const uint32_t n, float * restrict s0, float * restrict s1,
                                const void * restrict vx0, const void * restrict vx1, const void * restrict vy,
                                uint32_t valid0, uint32_t valid1) {
    const uint8_t * restrict t0 = vx0;
    const uint8_t * restrict t1 = vx1;
    const uint8_t * restrict y_q = vy;
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    const HVX_Vector m_lo = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector m_hi = Q6_Vb_vsplat_R(0xF0);
    const uint32_t n_k_tiles = n / 32;
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict w0 = (const HVX_Vector *) (t0 + kt * 640);
        const HVX_Vector * restrict w1 = (const HVX_Vector *) (t1 + kt * 640);
        const uint8_t * restrict    ya = y_q + kt * MD3_KT_BYTES;
        const uint32_t * aw = (const uint32_t *) (ya + 128);
        const HVX_Vector sa = *(const HVX_Vector *) ya;
        HVX_Vector v0 = md3_accum(w0, aw, m_lo, m_hi);
        HVX_Vector v1 = md3_accum(w1, aw, m_lo, m_hi);
        acc0 = hvx_vec_add_f32_f32(acc0, md_scale_q4_0(v0, w0[4], sa));
        acc1 = hvx_vec_add_f32_f32(acc1, md_scale_q4_0(v1, w1[4], sa));
    }
    hvx_vec_store_u(s0, valid0 * sizeof(float), acc0);
    hvx_vec_store_u(s1, valid1 * sizeof(float), acc1);
}

static void md3_vec_dot_q4_0_4t(const uint32_t n, float * restrict s, const uint8_t * const * restrict tiles,
                                const void * restrict vy) {
    const uint8_t * restrict y_q = vy;
    HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero(), acc2 = Q6_V_vzero(), acc3 = Q6_V_vzero();
    const HVX_Vector m_lo = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector m_hi = Q6_Vb_vsplat_R(0xF0);
    const uint8_t * t0 = tiles[0], * t1 = tiles[1], * t2 = tiles[2], * t3 = tiles[3];
    const uint32_t n_k_tiles = n / 32;
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const uint8_t * restrict ya = y_q + kt * MD3_KT_BYTES;
        const uint32_t * aw = (const uint32_t *) (ya + 128);
        const HVX_Vector sa = *(const HVX_Vector *) ya;
        const HVX_Vector * w0 = (const HVX_Vector *) (t0 + kt * 640);
        const HVX_Vector * w1 = (const HVX_Vector *) (t1 + kt * 640);
        const HVX_Vector * w2 = (const HVX_Vector *) (t2 + kt * 640);
        const HVX_Vector * w3 = (const HVX_Vector *) (t3 + kt * 640);
        acc0 = hvx_vec_add_f32_f32(acc0, md_scale_q4_0(md3_accum(w0, aw, m_lo, m_hi), w0[4], sa));
        acc1 = hvx_vec_add_f32_f32(acc1, md_scale_q4_0(md3_accum(w1, aw, m_lo, m_hi), w1[4], sa));
        acc2 = hvx_vec_add_f32_f32(acc2, md_scale_q4_0(md3_accum(w2, aw, m_lo, m_hi), w2[4], sa));
        acc3 = hvx_vec_add_f32_f32(acc3, md_scale_q4_0(md3_accum(w3, aw, m_lo, m_hi), w3[4], sa));
    }
    hvx_vec_store_u(s +  0, 128, acc0);
    hvx_vec_store_u(s + 32, 128, acc1);
    hvx_vec_store_u(s + 64, 128, acc2);
    hvx_vec_store_u(s + 96, 128, acc3);
}

// ---------------------------------------------------------------------------------------------------------------
// md4 variant: md3's pair transpose and nibble masks, but the activation as replicated vectors in VTCM
// (vrmpy(Vu.ub, Vv.b)); scalar loads from VTCM are slow. Layout per k-tile, 1280 B: vectors 0..7 = W[g] replicated
// (g = 4P + 2v + nib as in md3), vector 8 = fp16 scale vector, vector 9 = splat(-8 * sum(a)).

#define MD4_KT_BYTES 1280

static inline void md4_quantize_block_f32_q8_0(float * restrict x, uint8_t * restrict y_block) {
    uint8_t __attribute__((aligned(128))) tmp[4 * MD3_KT_BYTES];
    md3_quantize_block_f32_q8_0(x, tmp);
    for (int b = 0; b < 4; b++) {
        const uint32_t * wd = (const uint32_t *) (tmp + b * MD3_KT_BYTES + 128);
        HVX_Vector * dst = (HVX_Vector *) (y_block + b * MD4_KT_BYTES);
        for (int g = 0; g < 8; g++) dst[g] = Q6_V_vsplat_R(wd[g]);
        dst[8] = *(const HVX_Vector *) (tmp + b * MD3_KT_BYTES);
        dst[9] = Q6_V_vsplat_R(wd[8]);
    }
}

static void md4_quantize_row_f32_q8_0(float * restrict x, uint8_t * restrict y, uint32_t k) {
    const uint32_t nb = (k + QK_Q8_0_TILED - 1) / QK_Q8_0_TILED;
    for (uint32_t i = 0; i < nb; i++) {
        md4_quantize_block_f32_q8_0(x + i * QK_Q8_0_TILED, y + i * 4 * MD4_KT_BYTES);
    }
}

static inline HVX_Vector md4_accum(const HVX_Vector * restrict w, const HVX_Vector * restrict va,
                                   HVX_Vector m_lo, HVX_Vector m_hi) {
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

MD_HOTZ
static void md4_vec_dot_q4_0_1t(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy,
                                uint32_t valid_rows) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q = vy;
    HVX_Vector acc = Q6_V_vzero();
    const HVX_Vector m_lo = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector m_hi = Q6_Vb_vsplat_R(0xF0);
    const uint32_t n_k_tiles = n / 32;
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict w  = (const HVX_Vector *) (tile_ptr + kt * 640);
        const HVX_Vector * restrict va = (const HVX_Vector *) (y_q + kt * MD4_KT_BYTES);
        acc = hvx_vec_add_f32_f32(acc, md_scale_q4_0(md4_accum(w, va, m_lo, m_hi), w[4], va[8]));
    }
    hvx_vec_store_u(s, valid_rows * sizeof(float), acc);
}

// (HTP_MD2_T1D level 2): odd tiles read with unaligned vector loads (load slots) instead of valign (permute slot)
static void md4_vec_dot_q4_0_1t_u(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy,
                                  uint32_t valid_rows) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q = vy;
    HVX_Vector acc = Q6_V_vzero();
    const HVX_Vector m_lo = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector m_hi = Q6_Vb_vsplat_R(0xF0);
    const uint32_t n_k_tiles = n / 32;
    for (uint32_t kt = 0; kt < n_k_tiles; kt += 2) {
        const HVX_Vector * restrict b = (const HVX_Vector *) (tile_ptr + kt * 576);
        const HVX_Vector * restrict va0 = (const HVX_Vector *) (y_q + kt * MD4_KT_BYTES);
        acc = hvx_vec_add_f32_f32(acc, md_scale_q4_0(md4_accum(b, va0, m_lo, m_hi), b[4], va0[8]));
        if (kt + 1 < n_k_tiles) {
            const HVX_UVector * restrict u = (const HVX_UVector *) (tile_ptr + (kt + 1) * 576);
            HVX_Vector w1[5];
            #pragma unroll
            for (int i = 0; i < 5; i++) w1[i] = u[i];
            const HVX_Vector * restrict va1 = (const HVX_Vector *) (y_q + (kt + 1) * MD4_KT_BYTES);
            acc = hvx_vec_add_f32_f32(acc, md_scale_q4_0(md4_accum(w1, va1, m_lo, m_hi), w1[4], va1[8]));
        }
    }
    hvx_vec_store_u(s, valid_rows * sizeof(float), acc);
}

// (HTP_MD2_T1D): same per tile, tiles packed at a 576-byte stride (odd tiles start 64 bytes into a vector)
MD_HOTZ
static void md4_vec_dot_q4_0_1t_c(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy,
                                  uint32_t valid_rows) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q = vy;
    HVX_Vector acc = Q6_V_vzero();
    const HVX_Vector m_lo = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector m_hi = Q6_Vb_vsplat_R(0xF0);
    const uint32_t n_k_tiles = n / 32;
    for (uint32_t kt = 0; kt < n_k_tiles; kt += 2) {
        // two tiles = 1152 bytes = nine aligned vectors; the odd tile is realigned by 64 bytes
        const HVX_Vector * restrict b = (const HVX_Vector *) (tile_ptr + kt * 576);
        const HVX_Vector * restrict va0 = (const HVX_Vector *) (y_q + kt * MD4_KT_BYTES);
        acc = hvx_vec_add_f32_f32(acc, md_scale_q4_0(md4_accum(b, va0, m_lo, m_hi), b[4], va0[8]));
        if (kt + 1 < n_k_tiles) {
            HVX_Vector w1[5];
            #pragma unroll
            for (int i = 0; i < 5; i++) w1[i] = Q6_V_valign_VVR(b[i + 5], b[i + 4], 64);
            const HVX_Vector * restrict va1 = (const HVX_Vector *) (y_q + (kt + 1) * MD4_KT_BYTES);
            acc = hvx_vec_add_f32_f32(acc, md_scale_q4_0(md4_accum(w1, va1, m_lo, m_hi), w1[4], va1[8]));
        }
    }
    hvx_vec_store_u(s, valid_rows * sizeof(float), acc);
}

// ---------------------------------------------------------------------------------------------------------------
// (HTP_TENSOR_MD_SPLIT): "split" Q4_0 tile-row layout (same bytes as n_k 576-B tiles, permuted at load time)
//   [n_k x 512 B quants (tile kt at kt * 512)] [n_k x 64 B fp16 scales (tile kt at n_k * 512 + kt * 64)]
// Every quant block and every scale pair is 128-B aligned when n_k is even, so a whole tile-row is one contiguous
// 1-D DMA and all kernel loads are aligned. The scales of tiles 2j and 2j + 1 share one vector: tile 2j uses its low
// half exactly as the 640-B layout (lower32), tile 2j + 1 the high half of the same pair product
// (hvx_vec_mul_f16_f16_to_f32_pair: per-lane fp16 x fp16 products, only reordered) -> same values, same float tail.

static inline HVX_Vector md_scale_q4_0_c(HVX_Vector v_sum, HVX_Vector v_scale_comb) {
    HVX_Vector v_sum_sf = Q6_Vsf_equals_Vw(v_sum);
    return hvx_vec_mul_f32_f32(v_sum_sf, v_scale_comb);
}

// md4 kernel on one split tile-row (same result as md4_vec_dot_q4_0_1t on the 640-B layout); n_k must be even
static void md4_vec_dot_q4_0_1t_s(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy,
                                  uint32_t valid_rows) {
    const uint8_t * restrict q = vx;
    const uint8_t * restrict y_q = vy;
    const uint32_t n_k_tiles = n / 32;
    const HVX_Vector * restrict sc = (const HVX_Vector *) (q + n_k_tiles * 512);
    HVX_Vector acc = Q6_V_vzero();
    const HVX_Vector m_lo = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector m_hi = Q6_Vb_vsplat_R(0xF0);
    for (uint32_t kt = 0; kt < n_k_tiles; kt += 2) {
        const HVX_Vector sv = sc[kt >> 1];
        const HVX_Vector * restrict w0  = (const HVX_Vector *) (q + kt * 512);
        const HVX_Vector * restrict va0 = (const HVX_Vector *) (y_q + kt * MD4_KT_BYTES);
        const HVX_Vector * restrict w1  = w0 + 4;
        const HVX_Vector * restrict va1 = va0 + MD4_KT_BYTES / 128;
        acc = hvx_vec_add_f32_f32(acc, md_scale_q4_0_c(md4_accum(w0, va0, m_lo, m_hi), hvx_vec_mul_f16_f16_to_f32_lower32(sv, va0[8])));
        acc = hvx_vec_add_f32_f32(acc, md_scale_q4_0_c(md4_accum(w1, va1, m_lo, m_hi), Q6_V_hi_W(hvx_vec_mul_f16_f16_to_f32_pair(sv, va1[8]))));
    }
    hvx_vec_store_u(s, valid_rows * sizeof(float), acc);
}

// variant: one unaligned scale load per tile (lower32 for every tile), same loop shape as md4_vec_dot_q4_0_1t
MD_HOTZ
static void md4_vec_dot_q4_0_1t_s2(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy,
                                   uint32_t valid_rows) {
    const uint8_t * restrict q = vx;
    const uint8_t * restrict y_q = vy;
    const uint32_t n_k_tiles = n / 32;
    const uint8_t * restrict sc = q + n_k_tiles * 512;
    HVX_Vector acc = Q6_V_vzero();
    const HVX_Vector m_lo = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector m_hi = Q6_Vb_vsplat_R(0xF0);
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict w  = (const HVX_Vector *) (q + kt * 512);
        const HVX_Vector * restrict va = (const HVX_Vector *) (y_q + kt * MD4_KT_BYTES);
        const HVX_Vector sv = *(const HVX_UVector *) (sc + kt * 64);
        acc = hvx_vec_add_f32_f32(acc, md_scale_q4_0(md4_accum(w, va, m_lo, m_hi), sv, va[8]));
    }
    hvx_vec_store_u(s, valid_rows * sizeof(float), acc);
}

// upstream kernel (tiled_vec_dot_q4_0_32x1) on one split tile-row; same statements as upstream except the tile
// addresses and an unaligned load of the tile's 64 scale bytes (low half of the vector, as in the 640-B layout)
MD_HOTZ
static void tiled_vec_dot_q4_0s_32x1(const uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows, const float * restrict sz) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y_q = vy;

    HVX_Vector v_sum_float = Q6_V_vzero();
    HVX_Vector i8 = Q6_Vb_vsplat_R(8);

    uint32_t n_k_tiles = n / 32;
    const uint8_t * restrict sc_ptr = tile_ptr + n_k_tiles * 512;
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 512);
        const HVX_Vector * restrict v_act = (const HVX_Vector *) (y_q + kt * 1152);

        HVX_Vector v_sum = accum_4bit_32x1(vptr, v_act, i8);
        HVX_Vector v_sum_sf = Q6_Vsf_equals_Vw(v_sum);

        HVX_Vector v_scale_w = *(const HVX_UVector *) (sc_ptr + kt * 64);
        HVX_Vector v_scale_a = v_act[8];
        HVX_Vector v_scale_comb = hvx_vec_mul_f16_f16_to_f32_lower32(v_scale_w, v_scale_a);
        HVX_Vector v_sum_scaled = hvx_vec_mul_f32_f32(v_sum_sf, v_scale_comb);

        v_sum_float = hvx_vec_add_f32_f32(v_sum_float, v_sum_scaled);
    }

    if (sz) {
        hvx_vec_store_u(s, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float, hvx_vmemu(sz)));
    } else {
        hvx_vec_store_u(s, valid_rows * sizeof(float), v_sum_float);
    }
}

static void tiled_vec_dot_q4_0s_32x2(const uint32_t n, float * restrict s0, float * restrict s1, const void * restrict vx, const void * restrict vy0, const void * restrict vy1, uint32_t valid_rows, const float * restrict sz0, const float * restrict sz1) {
    const uint8_t * restrict tile_ptr = vx;
    const uint8_t * restrict y0_q = vy0;
    const uint8_t * restrict y1_q = vy1;

    HVX_Vector v_sum_float_c0 = Q6_V_vzero();
    HVX_Vector v_sum_float_c1 = Q6_V_vzero();
    HVX_Vector i8 = Q6_Vb_vsplat_R(8);

    uint32_t n_k_tiles = n / 32;
    const uint8_t * restrict sc_ptr = tile_ptr + n_k_tiles * 512;
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict vptr = (const HVX_Vector *) (tile_ptr + kt * 512);
        const HVX_Vector * restrict v_act0 = (const HVX_Vector *) (y0_q + kt * 1152);
        const HVX_Vector * restrict v_act1 = (const HVX_Vector *) (y1_q + kt * 1152);

        HVX_VectorPair v_sums = accum_4bit_32x2(vptr, v_act0, v_act1, i8);
        HVX_Vector v_sum_c0 = Q6_V_lo_W(v_sums);
        HVX_Vector v_sum_c1 = Q6_V_hi_W(v_sums);

        HVX_Vector v_sum_sf_c0 = Q6_Vsf_equals_Vw(v_sum_c0);
        HVX_Vector v_sum_sf_c1 = Q6_Vsf_equals_Vw(v_sum_c1);

        HVX_Vector v_scale_w = *(const HVX_UVector *) (sc_ptr + kt * 64);
        HVX_Vector v_scale_a_c0 = v_act0[8];
        HVX_Vector v_scale_a_c1 = v_act1[8];

        HVX_Vector v_scale_comb_c0 = hvx_vec_mul_f16_f16_to_f32_lower32(v_scale_w, v_scale_a_c0);
        HVX_Vector v_scale_comb_c1 = hvx_vec_mul_f16_f16_to_f32_lower32(v_scale_w, v_scale_a_c1);

        HVX_Vector v_sum_scaled_c0 = hvx_vec_mul_f32_f32(v_sum_sf_c0, v_scale_comb_c0);
        HVX_Vector v_sum_scaled_c1 = hvx_vec_mul_f32_f32(v_sum_sf_c1, v_scale_comb_c1);

        v_sum_float_c0 = hvx_vec_add_f32_f32(v_sum_float_c0, v_sum_scaled_c0);
        v_sum_float_c1 = hvx_vec_add_f32_f32(v_sum_float_c1, v_sum_scaled_c1);
    }

    if (sz0) {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c0, hvx_vmemu(sz0)));
    } else {
        hvx_vec_store_u(s0, valid_rows * sizeof(float), v_sum_float_c0);
    }
    if (sz1) {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), hvx_vec_add_f32_f32(v_sum_float_c1, hvx_vmemu(sz1)));
    } else {
        hvx_vec_store_u(s1, valid_rows * sizeof(float), v_sum_float_c1);
    }
}

static void md4_vec_dot_q4_0_2t(const uint32_t n, float * restrict s0, float * restrict s1,
                                const void * restrict vx0, const void * restrict vx1, const void * restrict vy,
                                uint32_t valid0, uint32_t valid1) {
    const uint8_t * restrict t0 = vx0;
    const uint8_t * restrict t1 = vx1;
    const uint8_t * restrict y_q = vy;
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    const HVX_Vector m_lo = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector m_hi = Q6_Vb_vsplat_R(0xF0);
    const uint32_t n_k_tiles = n / 32;
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict w0 = (const HVX_Vector *) (t0 + kt * 640);
        const HVX_Vector * restrict w1 = (const HVX_Vector *) (t1 + kt * 640);
        const HVX_Vector * restrict va = (const HVX_Vector *) (y_q + kt * MD4_KT_BYTES);
        HVX_Vector v0 = md4_accum(w0, va, m_lo, m_hi);
        HVX_Vector v1 = md4_accum(w1, va, m_lo, m_hi);
        acc0 = hvx_vec_add_f32_f32(acc0, md_scale_q4_0(v0, w0[4], va[8]));
        acc1 = hvx_vec_add_f32_f32(acc1, md_scale_q4_0(v1, w1[4], va[8]));
    }
    hvx_vec_store_u(s0, valid0 * sizeof(float), acc0);
    hvx_vec_store_u(s1, valid1 * sizeof(float), acc1);
}

// split tile-rows (MDSPLIT, 512-B quants + 64-B scales per k-tile), two tile-rows per pass over the activation (the 8 + 2 activation vectors of a
// k-tile are loaded once for both rows): the per-row arithmetic is that of md4_vec_dot_q4_0_1t_s2, so the results are bit-identical.
// Simulator (hexagon-sim, K = 1024, 4 tile-rows): v75 1993 -> 1582 cycles per tile-row (-20.6 %), v79 -12 %.
static void md4_vec_dot_q4_0_2t_s2(const uint32_t n, float * restrict s0, float * restrict s1, const void * restrict vx0, const void * restrict vx1,
                                   const void * restrict vy) {
    const uint8_t * restrict q0 = vx0;
    const uint8_t * restrict q1 = vx1;
    const uint8_t * restrict y_q = vy;
    const uint32_t nk = n / 32;
    const uint8_t * restrict sc0 = q0 + nk * 512;
    const uint8_t * restrict sc1 = q1 + nk * 512;
    HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero();
    const HVX_Vector m_lo = Q6_Vb_vsplat_R(0x0F), m_hi = Q6_Vb_vsplat_R(0xF0);
    for (uint32_t kt = 0; kt < nk; kt++) {
        const HVX_Vector * restrict w0 = (const HVX_Vector *) (q0 + kt * 512);
        const HVX_Vector * restrict w1 = (const HVX_Vector *) (q1 + kt * 512);
        const HVX_Vector * restrict va = (const HVX_Vector *) (y_q + kt * MD4_KT_BYTES);
        const HVX_Vector v0 = md4_accum(w0, va, m_lo, m_hi), v1 = md4_accum(w1, va, m_lo, m_hi);
        const HVX_Vector sv0 = *(const HVX_UVector *) (sc0 + kt * 64), sv1 = *(const HVX_UVector *) (sc1 + kt * 64);
        acc0 = hvx_vec_add_f32_f32(acc0, md_scale_q4_0(v0, sv0, va[8]));
        acc1 = hvx_vec_add_f32_f32(acc1, md_scale_q4_0(v1, sv1, va[8]));
    }
    hvx_vec_store_u(s0, 128, acc0);
    hvx_vec_store_u(s1, 128, acc1);
}

static void md4_vec_dot_q4_0_4t(const uint32_t n, float * restrict s, const uint8_t * t0, const uint8_t * t1,
                                const uint8_t * t2, const uint8_t * t3, const void * restrict vy) {
    const uint8_t * restrict y_q = vy;
    HVX_Vector acc0 = Q6_V_vzero(), acc1 = Q6_V_vzero(), acc2 = Q6_V_vzero(), acc3 = Q6_V_vzero();
    const HVX_Vector m_lo = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector m_hi = Q6_Vb_vsplat_R(0xF0);
    const uint32_t n_k_tiles = n / 32;
    for (uint32_t kt = 0; kt < n_k_tiles; kt++) {
        const HVX_Vector * restrict va = (const HVX_Vector *) (y_q + kt * MD4_KT_BYTES);
        const HVX_Vector * w0 = (const HVX_Vector *) (t0 + kt * 640);
        const HVX_Vector * w1 = (const HVX_Vector *) (t1 + kt * 640);
        const HVX_Vector * w2 = (const HVX_Vector *) (t2 + kt * 640);
        const HVX_Vector * w3 = (const HVX_Vector *) (t3 + kt * 640);
        HVX_Vector v0 = md4_accum(w0, va, m_lo, m_hi);
        HVX_Vector v1 = md4_accum(w1, va, m_lo, m_hi);
        HVX_Vector v2 = md4_accum(w2, va, m_lo, m_hi);
        HVX_Vector v3 = md4_accum(w3, va, m_lo, m_hi);
        acc0 = hvx_vec_add_f32_f32(acc0, md_scale_q4_0(v0, w0[4], va[8]));
        acc1 = hvx_vec_add_f32_f32(acc1, md_scale_q4_0(v1, w1[4], va[8]));
        acc2 = hvx_vec_add_f32_f32(acc2, md_scale_q4_0(v2, w2[4], va[8]));
        acc3 = hvx_vec_add_f32_f32(acc3, md_scale_q4_0(v3, w3[4], va[8]));
    }
    hvx_vec_store_u(s +  0, 128, acc0);
    hvx_vec_store_u(s + 32, 128, acc1);
    hvx_vec_store_u(s + 64, 128, acc2);
    hvx_vec_store_u(s + 96, 128, acc3);
}

// vectorized md4 quantizer (production path): operand g = 4P + m of block b = vrdelta(vror(vx_i8, 32b + 16P + m))
// with a control that gathers bytes 0, 4, 8, 12 into every word (low-to-high delta network, multicast)
static const uint8_t __attribute__((aligned(128))) md4_rd_ctrl[128] = {
    0x00,0x04,0x08,0x08,0x04,0x01,0x08,0x08,0x08,0x08,0x02,0x04,0x08,0x09,0x04,0x02,
    0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,0x10,
    0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,
    0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,0x20,
    0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,
    0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,
    0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,
    0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,0x40,
};

MD_HOTZ
static inline void md4v_quantize_block_f32_q8_0(float * restrict x, uint8_t * restrict y_block) {
    HVX_Vector * vx = (HVX_Vector *) x;
    HVX_Vector zero = Q6_V_vzero();

    HVX_Vector vmax0_sf = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx[0]));
    HVX_Vector vmax1_sf = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx[1]));
    HVX_Vector vmax2_sf = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx[2]));
    HVX_Vector vmax3_sf = hvx_vec_reduce_max_f32(hvx_vec_abs_f32(vx[3]));

    HVX_Vector vx0_qf = Q6_Vqf32_vsub_VsfVsf(vx[0], zero);
    HVX_Vector vx1_qf = Q6_Vqf32_vsub_VsfVsf(vx[1], zero);
    HVX_Vector vx2_qf = Q6_Vqf32_vsub_VsfVsf(vx[2], zero);
    HVX_Vector vx3_qf = Q6_Vqf32_vsub_VsfVsf(vx[3], zero);

    HVX_Vector vmax0_qf = Q6_Vqf32_vsub_VsfVsf(vmax0_sf, zero);
    HVX_Vector vmax1_qf = Q6_Vqf32_vsub_VsfVsf(vmax1_sf, zero);
    HVX_Vector vmax2_qf = Q6_Vqf32_vsub_VsfVsf(vmax2_sf, zero);
    HVX_Vector vmax3_qf = Q6_Vqf32_vsub_VsfVsf(vmax3_sf, zero);

    HVX_Vector vmax01_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vmax1_qf, vmax0_qf)));
    HVX_Vector vmax23_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vmax3_qf, vmax2_qf)));

    HVX_Vector vx01_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vx1_qf, vx0_qf)));
    HVX_Vector vx23_hf = Q6_Vh_vdeal_Vh(Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(vx3_qf, vx2_qf)));

    HVX_Vector vd01_qf16 = Q6_Vqf16_vmpy_VhfVhf(vmax01_hf, Q6_Vh_vsplat_R(0x2008));
    HVX_Vector vd23_qf16 = Q6_Vqf16_vmpy_VhfVhf(vmax23_hf, Q6_Vh_vsplat_R(0x2008));
    HVX_Vector vd01_hf   = Q6_Vhf_equals_Vqf16(vd01_qf16);
    HVX_Vector vd23_hf   = Q6_Vhf_equals_Vqf16(vd23_qf16);

    HVX_Vector vd01_inv_hf = hvx_vec_inverse_f16(vd01_hf);
    HVX_Vector vd23_inv_hf = hvx_vec_inverse_f16(vd23_hf);
    vx01_hf                = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vx01_hf, vd01_inv_hf));
    vx23_hf                = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vmpy_VhfVhf(vx23_hf, vd23_inv_hf));

    HVX_Vector vx01_i16 = hvx_vec_i16_from_hf_rnd_sat(vx01_hf);
    HVX_Vector vx23_i16 = hvx_vec_i16_from_hf_rnd_sat(vx23_hf);
    HVX_Vector vx_i8    = Q6_Vb_vpack_VhVh_sat(vx23_i16, vx01_i16);

    HVX_VectorPair vp01 = Q6_W_vshuff_VVR(vd01_hf, vd01_hf, -64);
    HVX_VectorPair vp23 = Q6_W_vshuff_VVR(vd23_hf, vd23_hf, -64);

    static const uint8_t __attribute__((aligned(128))) repl[128] = {
        0x00, 0x00, 0x00, 0x00, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x10, 0x10, 0x10, 0x10, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x20, 0x20, 0x20, 0x20, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x10, 0x10, 0x10, 0x10, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x40, 0x40, 0x40, 0x40, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x10, 0x10, 0x10, 0x10, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x20, 0x20, 0x20, 0x20, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
        0x10, 0x10, 0x10, 0x10, 0x04, 0x04, 0x04, 0x04, 0x08, 0x08, 0x08, 0x08, 0x04, 0x04, 0x04, 0x04,
    };
    const HVX_Vector v_repl = * (const HVX_Vector *) repl;
    const HVX_Vector v_rd   = * (const HVX_Vector *) md4_rd_ctrl;

    // block sums (word 8b = sum of the 32 int8 of block b), as in the q8_1 quantizer
    HVX_Vector v_sums = Q6_Vw_vrmpy_VbVb(vx_i8, Q6_Vb_vsplat_R(1));
    v_sums = Q6_Vw_vadd_VwVw(v_sums, Q6_V_vror_VR(v_sums, 4));
    v_sums = Q6_Vw_vadd_VwVw(v_sums, Q6_V_vror_VR(v_sums, 8));
    v_sums = Q6_Vw_vadd_VwVw(v_sums, Q6_V_vror_VR(v_sums, 16));

    #pragma unroll
    for (int b = 0; b < 4; b++) {
        HVX_Vector * restrict dst = (HVX_Vector *) (y_block + b * MD4_KT_BYTES);
        #pragma unroll
        for (int g = 0; g < 8; g++) {
            const int P = g >> 2, m = g & 3;
            dst[g] = Q6_V_vrdelta_VV(Q6_V_vror_VR(vx_i8, 32 * b + 16 * P + m), v_rd);
        }
        HVX_Vector r_scale;
        if (b == 0) {
            r_scale = Q6_V_lo_W(vp01);
        } else if (b == 1) {
            r_scale = Q6_V_hi_W(vp01);
        } else if (b == 2) {
            r_scale = Q6_V_lo_W(vp23);
        } else {
            r_scale = Q6_V_hi_W(vp23);
        }
        dst[8] = r_scale;
        HVX_Vector vs = Q6_V_vdelta_VV(Q6_V_vror_VR(v_sums, 32 * b), v_repl);
        dst[9] = Q6_Vw_vsub_VwVw(zero, Q6_Vw_vasl_VwR(vs, 3));
    }
}

#endif // HTP_MEMDEC_KERN_H
