#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include "md-hot.h"   // MD_HOTZ
#include <HAP_farf.h>
#include <HAP_perf.h>

#include <math.h>
#include <string.h>
#include <stdlib.h>

#include "dma-queue.h"
#include "hvx-utils.h"
#include "hex-fastdiv.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "rope-ops.h"
#include "md-fwht.h"

// Redefined the rope type constants as we can't include ggml.h
#define HTP_ROPE_TYPE_NORMAL 0
#define HTP_ROPE_TYPE_NEOX   2
#define HTP_ROPE_TYPE_MROPE  8
#define HTP_ROPE_TYPE_VISION 24
#define HTP_ROPE_TYPE_IMROPE 40

#define htp_rope_preamble              \
    const uint32_t ne00 = src0->ne[0]; \
    const uint32_t ne01 = src0->ne[1]; \
    const uint32_t ne02 = src0->ne[2]; \
    const uint32_t ne03 = src0->ne[3]; \
                                       \
    const uint32_t ne0 = dst->ne[0];   \
    const uint32_t ne1 = dst->ne[1];   \
    const uint32_t ne2 = dst->ne[2];   \
    const uint32_t ne3 = dst->ne[3];   \
                                       \
    const uint32_t nb00 = src0->nb[0]; \
    const uint32_t nb01 = src0->nb[1]; \
    const uint32_t nb02 = src0->nb[2]; \
    const uint32_t nb03 = src0->nb[3]; \
                                       \
    const uint32_t nb0 = dst->nb[0];   \
    const uint32_t nb1 = dst->nb[1];   \
    const uint32_t nb2 = dst->nb[2];   \
    const uint32_t nb3 = dst->nb[3];

struct htp_rope_context {
    int32_t n_dims;
    int32_t n_offs;
    int32_t mode;
    int32_t n_ctx_orig;
    int32_t sections[4];

    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;
    float theta_scale;
    float theta_scale_32;
    float theta_powers[32];
    float corr_dims[2];

    uint32_t src0_nrows_per_thread;

    struct htp_ops_context * octx;

    uint8_t * vtcm_base;
    size_t    spad_per_thread;
    size_t    theta_cache_offset;

    size_t src0_row_size;
    size_t src0_row_stride;
    size_t dst_row_size;
    size_t dst_row_stride;
    size_t src0_row_size_aligned;
    uint32_t src0_nrows;
    uint32_t row_start;
    uint32_t nrows;

    struct fastdiv_values div_ne2_ne1;
    struct fastdiv_values div_ne1;

    const float * freq_factors;

    // memdec (MD_PRENORM): RMS_NORM_MUL of the folded q/k norm applied to each row after its DMA, before ROPE
    const float * md_gamma;
    float         md_eps;
    // memdec (HTP_MD2_ATTF): this rope runs on workers [md_ith_off, md_ith_off + n) of a shared dispatch
    uint32_t      md_ith_off;
    // memdec (HTP_MD2_ATTFQ): each roped row is also Hadamard-rotated (n = md_fwht_n) in VTCM and written to the
    // rows of md_out (the folded rotation MUL_MAT's dst) instead of dst
    uint32_t      md_fwht_n;
    const struct htp_tensor * md_out;
};

static float rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / MAX(0.001f, high - low);

    return (1 - MIN(1, MAX(0, y)));
}

// Compute one (cos, sin) pair into cache[i0], cache[i0+1] applying YaRN scaling.
static inline void rope_yarn_one(float theta, float freq_scale, float * corr_dims,
                                 uint32_t i0, float ext_factor, float mscale,
                                 float * cache) {
    float theta_extrap = theta;

    // Get n-d rotational scaling corrected for extrapolation
    float theta_interp = freq_scale * theta_extrap;
    float theta_final  = theta_interp;
    float mscale_final = mscale;

    if (ext_factor != 0.0f) {
        float ramp_mix = rope_yarn_ramp(corr_dims[0], corr_dims[1], i0) * ext_factor;
        theta_final    = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;

        // Get n-d magnitude scaling corrected for interpolation
        mscale_final  *= 1.0f + 0.1f * logf(1.0f / freq_scale);
    }

    const uint32_t b = i0 / 64;
    const uint32_t k = (i0 % 64) / 2;
    cache[b * 64 + k]      = cosf(theta_final) * mscale_final;
    cache[b * 64 + 32 + k] = sinf(theta_final) * mscale_final;
}

// 32 thetas -> 32 deinterleaved pairs [cos[32] | sin[32]] at cache[i0].
static inline void rope_cache_hvx_32(float * cache, uint32_t i0,
                                     HVX_Vector v_theta,
                                     const float * freq_factors,
                                     HVX_Vector v_freq_scale,
                                     HVX_Vector v_mscale) {
    if (freq_factors) {
        HVX_Vector v_ff = hvx_vmemu(freq_factors + i0 / 2);
        v_theta = hvx_vec_mul_f32_f32(v_theta, hvx_vec_inverse_f32(v_ff));
    }

    HVX_Vector v_theta_final = hvx_vec_mul_f32_f32(v_theta, v_freq_scale);
    HVX_Vector vcos;
    HVX_Vector vsin;
    hvx_vec_sincos_f32(v_theta_final, &vcos, &vsin);
    vcos = hvx_vec_mul_f32_f32(vcos, v_mscale);
    vsin = hvx_vec_mul_f32_f32(vsin, v_mscale);

    if (((uintptr_t) (cache + i0)) % 128 == 0) {
        hvx_vmem(cache + i0 + 0)  = vcos;
        hvx_vmem(cache + i0 + 32) = vsin;
    } else {
        hvx_vec_store_u(cache + i0 + 0,  32 * sizeof(float), vcos);
        hvx_vec_store_u(cache + i0 + 32, 32 * sizeof(float), vsin);
    }
}

MD_HOTZ
static __attribute__((noinline)) void rope_cache_init(const float    theta_base,
                            const float    freq_scale,
                            const float *  freq_factors,
                            float *        corr_dims,
                            const uint32_t n_cache,
                            const float    ext_factor,
                            const float    mscale,
                            float *        cache,
                            const float    theta_scale,
                            const float *  theta_powers,
                            const float    theta_scale_32) {
    // ref: https://github.com/jquesnelle/yarn/blob/master/scaled_rope/LlamaYaRNScaledRotaryEmbedding.py
    if (ext_factor == 0.0f) {
        // Fast path: fully vectorized
        // We process 32 pairs (64 elements) per iteration.
        const uint32_t n_blocks = n_cache / 64;

        HVX_Vector v_theta_powers = hvx_vmemu(theta_powers);
        HVX_Vector v_freq_scale = hvx_vec_splat_f32(freq_scale);
        HVX_Vector v_mscale = hvx_vec_splat_f32(mscale);

        float theta_block = theta_base;

        for (uint32_t b = 0; b < n_blocks; b++) {
            uint32_t i0 = b * 64;
            HVX_Vector v_theta_base = hvx_vec_splat_f32(theta_block);
            HVX_Vector v_theta = hvx_vec_mul_f32_f32(v_theta_base, v_theta_powers);
            rope_cache_hvx_32(cache, i0, v_theta, freq_factors, v_freq_scale, v_mscale);
            theta_block *= theta_scale_32;
        }

        // Leftovers
        float theta = theta_block;
        for (uint32_t i0 = n_blocks * 64; i0 < n_cache; i0 += 2) {
            const float ff = freq_factors ? freq_factors[i0 / 2] : 1.0f;
            rope_yarn_one(theta / ff, freq_scale, corr_dims, i0, ext_factor, mscale, cache);
            theta *= theta_scale;
        }
    } else {
        float theta = theta_base;
        for (uint32_t i0 = 0; i0 < n_cache; i0 += 2) {
            const float ff = freq_factors ? freq_factors[i0 / 2] : 1.0f;
            rope_yarn_one(theta / ff, freq_scale, corr_dims, i0, ext_factor, mscale, cache);
            theta *= theta_scale;
        }
    }
}

static inline float mrope_pick_theta(float theta_t, float theta_h, float theta_w, float theta_e,
                                     int sector, const int32_t sections[4], int sec_w, int sec_e,
                                     bool is_imrope) {
    if (is_imrope) {
        if      (sector % 3 == 0 && sector < 3 * sections[0]) { return theta_t; }
        else if (sector % 3 == 1 && sector < 3 * sections[1]) { return theta_h; }
        else if (sector % 3 == 2 && sector < 3 * sections[2]) { return theta_w; }
        else                                                   { return theta_e; }
    }
    if      (sector < sections[0]) { return theta_t; }
    else if (sector < sec_w)       { return theta_h; }
    else if (sector < sec_e)       { return theta_w; }
    else                           { return theta_e; }
}

// lane j is 1 when (j % 3) == rem
static const float __attribute__((aligned(128))) mrope_mod3_eq0[32] = {
    1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0
};
static const float __attribute__((aligned(128))) mrope_mod3_eq1[32] = {
    0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1
};
static const float __attribute__((aligned(128))) mrope_mod3_eq2[32] = {
    0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0,1,0,0
};

static const float __attribute__((aligned(128))) mrope_k_ramp[32] = {
    0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
    16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
};

static inline HVX_VectorPred mrope_mask_eq1(const float * m) {
    return Q6_Q_vcmp_gt_VsfVsf(hvx_vmemu(m), Q6_V_vzero());
}

// IMROPE without wrap: theta[k] = pos[k % 3] * scale^k
static inline HVX_Vector mrope_thetas_imrope_mod3(float pos_t, float pos_h, float pos_w,
                                                  uint32_t k0, HVX_Vector v_powers, float scale_block) {
    const int r = (int) (k0 % 3);
    const float * mt = (r == 0) ? mrope_mod3_eq0 : (r == 1) ? mrope_mod3_eq2 : mrope_mod3_eq1;
    const float * mh = (r == 0) ? mrope_mod3_eq1 : (r == 1) ? mrope_mod3_eq0 : mrope_mod3_eq2;

    HVX_Vector v = hvx_vec_splat_f32(pos_w);
    v = Q6_V_vmux_QVV(mrope_mask_eq1(mh), hvx_vec_splat_f32(pos_h), v);
    v = Q6_V_vmux_QVV(mrope_mask_eq1(mt), hvx_vec_splat_f32(pos_t), v);
    v = hvx_vec_mul_f32_f32(v, v_powers);
    return hvx_vec_mul_f32_f32(v, hvx_vec_splat_f32(scale_block));
}

// Contiguous MROPE without wrap: theta[k] = pos[section(k)] * scale^k
static inline HVX_Vector mrope_thetas_contig(float pos_t, float pos_h, float pos_w, float pos_e,
                                             uint32_t k0, int s0, int sec_w, int sec_e,
                                             HVX_Vector v_powers, float scale_block) {
    HVX_Vector v_k = hvx_vec_add_f32_f32(hvx_vec_splat_f32((float) k0), hvx_vmemu(mrope_k_ramp));
    HVX_VectorPred lt_s0 = Q6_Q_vcmp_gt_VsfVsf(hvx_vec_splat_f32((float) s0), v_k);
    HVX_VectorPred lt_sw = Q6_Q_vcmp_gt_VsfVsf(hvx_vec_splat_f32((float) sec_w), v_k);
    HVX_VectorPred lt_se = Q6_Q_vcmp_gt_VsfVsf(hvx_vec_splat_f32((float) sec_e), v_k);

    HVX_Vector v = hvx_vec_splat_f32(pos_e);
    v = Q6_V_vmux_QVV(lt_se, hvx_vec_splat_f32(pos_w), v);
    v = Q6_V_vmux_QVV(lt_sw, hvx_vec_splat_f32(pos_h), v);
    v = Q6_V_vmux_QVV(lt_s0, hvx_vec_splat_f32(pos_t), v);
    v = hvx_vec_mul_f32_f32(v, v_powers);
    return hvx_vec_mul_f32_f32(v, hvx_vec_splat_f32(scale_block));
}

// pos_t/h/w/e: the four position ids for this sequence step (t=time, h=height, w=width, e=extra).
// sections[4]: number of head dims assigned to each position component.
MD_HOTZ
static __attribute__((noinline)) void mrope_cache_init(const float    pos_t,
                             const float    pos_h,
                             const float    pos_w,
                             const float    pos_e,
                             const int32_t  sections[4],
                             const bool     is_imrope,
                             const bool     indep_sects,
                             const float    freq_scale,
                             const float *  freq_factors,
                             float *        corr_dims,
                             const uint32_t n_cache,
                             const float    ext_factor,
                             const float    mscale,
                             float *        cache,
                             const float    theta_scale,
                             const float *  theta_powers,
                             const float    theta_scale_32) {
    const int sect_dims = sections[0] + sections[1] + sections[2] + sections[3];
    const int sec_w     = sections[0] + sections[1];
    const int sec_e     = sec_w + sections[2];
    const uint32_t n_pairs = n_cache / 2;

    const bool no_wrap = (sect_dims > 0) && (n_pairs <= (uint32_t) sect_dims);
    const bool imrope_mod3 = is_imrope && !indep_sects && no_wrap
        && sections[0] > 0 && sections[1] > 0 && sections[2] > 0
        && n_pairs <= (uint32_t) (3 * sections[0])
        && n_pairs <= (uint32_t) (3 * sections[1])
        && n_pairs <= (uint32_t) (3 * sections[2]);
    const bool contig = !is_imrope && !indep_sects && no_wrap;

    if (ext_factor == 0.0f && (imrope_mod3 || contig)) {
        HVX_Vector v_powers     = hvx_vmemu(theta_powers);
        HVX_Vector v_freq_scale = hvx_vec_splat_f32(freq_scale);
        HVX_Vector v_mscale     = hvx_vec_splat_f32(mscale);
        float scale_block = 1.0f;
        const uint32_t n_blocks = n_cache / 64;

        for (uint32_t b = 0; b < n_blocks; b++) {
            const uint32_t i0 = b * 64;
            const uint32_t k0 = b * 32;
            HVX_Vector v_theta = imrope_mod3
                ? mrope_thetas_imrope_mod3(pos_t, pos_h, pos_w, k0, v_powers, scale_block)
                : mrope_thetas_contig(pos_t, pos_h, pos_w, pos_e, k0, sections[0], sec_w, sec_e,
                                      v_powers, scale_block);
            rope_cache_hvx_32(cache, i0, v_theta, freq_factors, v_freq_scale, v_mscale);
            scale_block *= theta_scale_32;
        }

        float theta_k = scale_block;
        for (uint32_t k = n_blocks * 32; k < n_pairs; k++) {
            const uint32_t i0 = 2 * k;
            const float pos = mrope_pick_theta(pos_t, pos_h, pos_w, pos_e,
                                               (int) k, sections, sec_w, sec_e, is_imrope);
            const float ff = freq_factors ? freq_factors[k] : 1.0f;
            rope_yarn_one(pos * theta_k / ff, freq_scale, corr_dims, i0, ext_factor, mscale, cache);
            theta_k *= theta_scale;
        }
        return;
    }

    float theta_t = pos_t;
    float theta_h = pos_h;
    float theta_w = pos_w;
    float theta_e = pos_e;

    const bool use_hvx = (ext_factor == 0.0f);
    float __attribute__((aligned(128))) thetas[32];
    uint32_t n_thetas = 0;
    uint32_t block_i0 = 0;

    HVX_Vector v_freq_scale = hvx_vec_splat_f32(freq_scale);
    HVX_Vector v_mscale     = hvx_vec_splat_f32(mscale);

    for (uint32_t i0 = 0; i0 < n_cache; i0 += 2) {
        const int sector = (i0 / 2) % sect_dims;

        if (indep_sects) {
            // Reset theta when crossing into a new section.
            if      (sector == 0)           { theta_t = pos_t; }
            else if (sector == sections[0]) { theta_h = pos_h; }
            else if (sector == sec_w)       { theta_w = pos_w; }
            else if (sector == sec_e)       { theta_e = pos_e; }
        }

        const float theta = mrope_pick_theta(theta_t, theta_h, theta_w, theta_e,
                                             sector, sections, sec_w, sec_e, is_imrope);

        if (use_hvx) {
            if (n_thetas == 0) {
                block_i0 = i0;
            }
            thetas[n_thetas++] = theta;
            if (n_thetas == 32) {
                rope_cache_hvx_32(cache, block_i0, hvx_vmemu(thetas), freq_factors, v_freq_scale, v_mscale);
                n_thetas = 0;
            }
        } else {
            const float ff = freq_factors ? freq_factors[i0 / 2] : 1.0f;
            rope_yarn_one(theta / ff, freq_scale, corr_dims, i0, ext_factor, mscale, cache);
        }

        theta_t *= theta_scale;
        theta_h *= theta_scale;
        theta_w *= theta_scale;
        theta_e *= theta_scale;
    }

    for (uint32_t k = 0; k < n_thetas; k++) {
        const uint32_t i0 = block_i0 + 2 * k;
        const float ff = freq_factors ? freq_factors[i0 / 2] : 1.0f;
        rope_yarn_one(thetas[k] / ff, freq_scale, corr_dims, i0, ext_factor, mscale, cache);
    }
}

#define M_PI 3.1415926535897932384626433

static void rope_corr_dims(int     n_dims,
                           int     n_ctx_orig,
                           float   freq_base,
                           float   beta_fast,
                           float   beta_slow,
                           float * dims) {
    float start = floorf(n_dims * logf(n_ctx_orig / (beta_fast * 2 * (float) M_PI)) / (2 * logf(freq_base)));
    float end   = ceilf(n_dims * logf(n_ctx_orig / (beta_slow * 2 * (float) M_PI)) / (2 * logf(freq_base)));
    dims[0]     = MAX(0, start);
    dims[1]     = MIN(n_dims - 1, end);
}

static inline void hvx_rope_neox_mul(HVX_Vector v0, HVX_Vector v1, HVX_Vector vcos, HVX_Vector vsin,
                                     HVX_Vector * o0, HVX_Vector * o1) {
    HVX_Vector vx0_c = Q6_Vqf32_vmpy_VsfVsf(v0, vcos);
    HVX_Vector vx0_s = Q6_Vqf32_vmpy_VsfVsf(v0, vsin);
    HVX_Vector vx1_c = Q6_Vqf32_vmpy_VsfVsf(v1, vcos);
    HVX_Vector vx1_s = Q6_Vqf32_vmpy_VsfVsf(v1, vsin);
    *o0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(vx0_c, vx1_s));
    *o1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(vx0_s, vx1_c));
}

// theta_cache full 32-pair blocks are deinterleaved [cos | sin].
static inline void hvx_rope_neox_f32_aa(float * restrict dst, const float * restrict src0, uint32_t ne, const float * restrict theta_cache) {
    const uint32_t he = ne / 2;
    const uint32_t nvec = he / 32;
    const uint32_t nloe = he % 32;

    if (nloe == 0) {
        const HVX_Vector * vs = (const HVX_Vector *) src0;
        const HVX_Vector * vt = (const HVX_Vector *) theta_cache;
        HVX_Vector * vd = (HVX_Vector *) dst;
        for (uint32_t i = 0; i < nvec; i++) {
            HVX_Vector o0, o1;
            hvx_rope_neox_mul(vs[i], vs[nvec + i], vt[i * 2 + 0], vt[i * 2 + 1], &o0, &o1);
            vd[i] = o0;
            vd[nvec + i] = o1;
        }
        return;
    }

    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector o0, o1;
        hvx_rope_neox_mul(((const HVX_Vector *) src0)[i],
                          hvx_vmemu(src0 + he + i * 32),
                          ((const HVX_Vector *) theta_cache)[i * 2 + 0],
                          ((const HVX_Vector *) theta_cache)[i * 2 + 1],
                          &o0, &o1);
        ((HVX_Vector *) dst)[i] = o0;
        hvx_vmemu(dst + he + i * 32) = o1;
    }

    HVX_Vector v0 = hvx_vmemu(src0 + nvec * 32);
    HVX_Vector v1 = hvx_vmemu(src0 + he + nvec * 32);
    HVX_Vector vcos = hvx_vmemu(theta_cache + nvec * 64);
    HVX_Vector vsin = hvx_vmemu(theta_cache + nvec * 64 + 32);
    HVX_Vector o0, o1;
    hvx_rope_neox_mul(v0, v1, vcos, vsin, &o0, &o1);
    hvx_vec_store_u(dst + nvec * 32, nloe * sizeof(float), o0);
    hvx_vec_store_u(dst + he + nvec * 32, nloe * sizeof(float), o1);
}

static inline void hvx_rope_f32_aa(float * restrict dst, const float * restrict src0, uint32_t ne, const float * restrict theta_cache) {
    const uint32_t nvec = ne / 64;
    const uint32_t nloe = ne % 64;

    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector v0 = ((const HVX_Vector *) src0)[i * 2 + 0];
        HVX_Vector v1 = ((const HVX_Vector *) src0)[i * 2 + 1];

        HVX_Vector vcos = ((const HVX_Vector *) theta_cache)[i * 2 + 0];
        HVX_Vector vsin = ((const HVX_Vector *) theta_cache)[i * 2 + 1];

        HVX_VectorPair vx0_x1 = Q6_W_vdeal_VVR(v1, v0, -4);

        HVX_Vector vx0_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vx0_x1), vcos);
        HVX_Vector vx0_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vx0_x1), vsin);
        HVX_Vector vx1_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vx0_x1), vcos);
        HVX_Vector vx1_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vx0_x1), vsin);

        HVX_Vector v4 = Q6_Vqf32_vsub_Vqf32Vqf32(vx0_c, vx1_s);
        HVX_Vector v5 = Q6_Vqf32_vadd_Vqf32Vqf32(vx0_s, vx1_c);

        HVX_VectorPair vstore = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(v5), Q6_Vsf_equals_Vqf32(v4), -4);

        ((HVX_Vector *) dst)[i * 2 + 0] = Q6_V_lo_W(vstore);
        ((HVX_Vector *) dst)[i * 2 + 1] = Q6_V_hi_W(vstore);
    }

    if (nloe > 0) {
        if (nloe <= 32) {
            HVX_Vector v0 = hvx_vmemu(src0 + nvec * 64);
            HVX_Vector vcos = hvx_vmemu(theta_cache + nvec * 64);
            HVX_Vector vsin = hvx_vmemu(theta_cache + nvec * 64 + 32);

            HVX_VectorPair vx0_x1 = Q6_W_vdeal_VVR(Q6_V_vzero(), v0, -4);

            HVX_Vector vx0_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vx0_x1), vcos);
            HVX_Vector vx0_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vx0_x1), vsin);
            HVX_Vector vx1_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vx0_x1), vcos);
            HVX_Vector vx1_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vx0_x1), vsin);

            HVX_Vector v4 = Q6_Vqf32_vsub_Vqf32Vqf32(vx0_c, vx1_s);
            HVX_Vector v5 = Q6_Vqf32_vadd_Vqf32Vqf32(vx0_s, vx1_c);

            HVX_VectorPair vstore = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(v5), Q6_Vsf_equals_Vqf32(v4), -4);

            hvx_vec_store_u(dst + nvec * 64, nloe * sizeof(float), Q6_V_lo_W(vstore));
        } else {
            HVX_Vector v0 = hvx_vmemu(src0 + nvec * 64);
            HVX_Vector v1 = hvx_vmemu(src0 + nvec * 64 + 32);

            HVX_Vector vcos = hvx_vmemu(theta_cache + nvec * 64);
            HVX_Vector vsin = hvx_vmemu(theta_cache + nvec * 64 + 32);

            HVX_VectorPair vx0_x1 = Q6_W_vdeal_VVR(v1, v0, -4);

            HVX_Vector vx0_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vx0_x1), vcos);
            HVX_Vector vx0_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_lo_W(vx0_x1), vsin);
            HVX_Vector vx1_c = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vx0_x1), vcos);
            HVX_Vector vx1_s = Q6_Vqf32_vmpy_VsfVsf(Q6_V_hi_W(vx0_x1), vsin);

            HVX_Vector v4 = Q6_Vqf32_vsub_Vqf32Vqf32(vx0_c, vx1_s);
            HVX_Vector v5 = Q6_Vqf32_vadd_Vqf32Vqf32(vx0_s, vx1_c);

            HVX_VectorPair vstore = Q6_W_vshuff_VVR(Q6_Vsf_equals_Vqf32(v5), Q6_Vsf_equals_Vqf32(v4), -4);

            ((HVX_Vector *) dst)[nvec * 2 + 0] = Q6_V_lo_W(vstore);
            hvx_vec_store_u(dst + nvec * 64 + 32, (nloe - 32) * sizeof(float), Q6_V_hi_W(vstore));
        }
    }
}

static void inline rope_basic_f32_inplace(struct htp_rope_context * rctx, uint8_t * src,
                   uint32_t nr, const float * restrict theta_cache) {
    const uint32_t n_offs = rctx->n_offs;
    #pragma unroll(4)
    for (uint32_t i = 0; i < nr; i++) {
        float * s = (float *) (src + i * rctx->src0_row_size_aligned);
        hvx_rope_f32_aa(s + n_offs, s + n_offs, rctx->n_dims, theta_cache);
    }
}

static void inline rope_neox_f32_inplace(struct htp_rope_context * rctx, uint8_t * src,
                   uint32_t nr, uint32_t ne, const float * restrict theta_cache) {
    const uint32_t n_offs = rctx->n_offs;
    #pragma unroll(4)
    for (uint32_t i = 0; i < nr; i++) {
        float * s = (float *) (src + i * rctx->src0_row_size_aligned);
        hvx_rope_neox_f32_aa(s + n_offs, s + n_offs, ne, theta_cache);
    }
}

// per-worker memo of the last theta cache. A one-position decode step runs the same RoPE (same position ids, same op
// params) in every attention layer on every RoPE worker (v75 Qwen3.5 0.8B: 3 workers x 6 layers), and each run rebuilt the identical
// (cos, sin) table: ~4.6 us per job (the IMROPE sections 11/11/10 with 32 pairs miss mrope_cache_init's vector paths, so the scalar
// per-pair loop runs). The memo is keyed on every input of rope_cache_init / mrope_cache_init (the position ids as integers, n_cache,
// mode, sections, freq_scale, ext_factor, attn_factor, theta_scale, theta_scale_32, corr_dims, theta_powers); a hit copies the stored
// table, which those pure functions produced from equal inputs: bit-identical. Not used with freq factors (a pointer to data, not keyed),
// nor for more than one position (prefill), nor above MD_TC_FLOATS. One memo per worker index: no sharing between threads.
#define MD_TC_FLOATS 256
#define MD_TC_KEYW   49
struct md_tc_memo {
    float    cache[MD_TC_FLOATS];
    uint32_t key[MD_TC_KEYW];
    uint32_t valid;
} __attribute__((aligned(128)));
static struct md_tc_memo md_tc[HTP_MAX_NTHREADS] __attribute__((aligned(128)));
static inline void md_tc_key(uint32_t * k, const struct htp_rope_context * r, const int32_t * pos, uint32_t i2, uint32_t ne2, uint32_t n_cache,
                             bool is_mrope) {
    uint32_t n = 0;
    k[n++] = n_cache;
    k[n++] = (uint32_t) r->mode;
    k[n++] = (uint32_t) pos[i2];
    if (is_mrope) {
        k[n++] = (uint32_t) pos[i2 + ne2]; k[n++] = (uint32_t) pos[i2 + ne2 * 2]; k[n++] = (uint32_t) pos[i2 + ne2 * 3];
        for (int s = 0; s < 4; s++) k[n++] = (uint32_t) r->sections[s];
    } else {
        for (int s = 0; s < 7; s++) k[n++] = 0;
    }
    memcpy(&k[n], &r->freq_scale, 4); n++;
    memcpy(&k[n], &r->ext_factor, 4); n++;
    memcpy(&k[n], &r->attn_factor, 4); n++;
    memcpy(&k[n], &r->theta_scale, 4); n++;
    memcpy(&k[n], &r->theta_scale_32, 4); n++;
    memcpy(&k[n], &r->corr_dims[0], 8); n += 2;
    memcpy(&k[n], r->theta_powers, 32 * sizeof(float)); n += 32;
}

MD_HOTZ
static void rope_job_f32(unsigned int nth, unsigned int ith, void * data) {
    struct htp_rope_context * rctx = (struct htp_rope_context *) data;
    struct htp_ops_context * octx = rctx->octx;

    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * src2 = octx->src[2];
    const struct htp_tensor * dst  = octx->dst;

    htp_rope_preamble;

    const uint32_t src0_nrows = rctx->nrows;
    const uint32_t src0_nrows_per_thread = rctx->src0_nrows_per_thread;

    if (ith < rctx->md_ith_off) {
        return;
    }
    const uint32_t src0_start_row = rctx->row_start + src0_nrows_per_thread * (ith - rctx->md_ith_off);
    const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_thread, rctx->row_start + src0_nrows);

    // no work for this thread
    if (src0_start_row >= src0_end_row) {
        return;
    }

    const int32_t mode    = rctx->mode;
    // MROPE, IMROPE and VISION use NEOX-style pairing for the rotation
    const bool    is_neox = (mode & HTP_ROPE_TYPE_NEOX) || (mode & HTP_ROPE_TYPE_MROPE);
    const bool    is_vision = (mode == HTP_ROPE_TYPE_VISION);

    // VTCM setup
    uint8_t * src0_spad_base = rctx->vtcm_base + ((ith - rctx->md_ith_off) * rctx->spad_per_thread);
    float *   theta_cache    = (float *) (src0_spad_base);
              src0_spad_base = src0_spad_base + rctx->theta_cache_offset;

    dma_queue * dma_q = octx->ctx->dma[ith];
    struct htp_thread_trace * tr = &octx->ctx->trace[ith];
    // DMACOH[host]: position ids of the batch, written by the host (fastrpc cache maintenance)
    const int32_t * pos = (const int32_t *) (uintptr_t) src1->data;
    const float * freq_factors = rctx->freq_factors;

    const uint32_t i3_start = fastdiv(src0_start_row, &rctx->div_ne2_ne1);
    const uint32_t rem      = fastmodulo(src0_start_row, ne2 * ne1, &rctx->div_ne2_ne1);
    const uint32_t i2_start = fastdiv(rem, &rctx->div_ne1);
    const uint32_t i1_start = fastmodulo(rem, ne1, &rctx->div_ne1);

    uint32_t ir = src0_start_row;
    uint32_t prev_i2 = (uint32_t) -1;
    uint32_t cur_slot = 0;

    for (uint32_t i3 = i3_start; i3 < ne3; i3++) { // batch
        const uint32_t i2_init = (i3 == i3_start) ? i2_start : 0;
        for (uint32_t i2 = i2_init; i2 < ne2; i2++) { // seq-len
            const uint32_t i1_init = (i3 == i3_start && i2 == i2_start) ? i1_start : 0;
            for (uint32_t i1 = i1_init; i1 < ne1; ) { // attn-heads
                if (ir >= src0_end_row) goto done;

                // Rows in this block
                const uint32_t nrows = MIN(src0_end_row - ir, ne1 - i1);

                // Depth before prefetch
                const uint32_t dma_depth = dma_queue_depth(dma_q);

                // Prefetch up to 2 blocks
                const uint32_t p_nrows = MIN(nrows, 2 * HTP_ROPE_SPAD_BLOCK);
                for (uint32_t pr = 0; pr < p_nrows; pr += HTP_ROPE_SPAD_BLOCK) {
                    const uint32_t pnr = MIN(nrows - pr, HTP_ROPE_SPAD_BLOCK);
                    const uint32_t slot = (cur_slot + pr / HTP_ROPE_SPAD_BLOCK) % HTP_ROPE_SPAD_NSLOTS;
                    uint8_t * spad_slot = rope_spad_slot(src0_spad_base, slot, rctx->src0_row_size_aligned);
                    const dma_addr_t src0_data = src0->data + i3 * nb03 + i2 * nb02 + (i1 + pr) * nb01;

                    // Dummy DMA transaction for sequencing (interleaving wr, rd, wr, rd, ...)
                    dma_queue_push(dma_q, dma_make_data(dst->data, spad_slot), 0, 0, 0, 0);

                    dma_queue_push_fresh(dma_q, dma_make_data(spad_slot, src0_data),
                        rctx->src0_row_size_aligned, rctx->src0_row_stride, rctx->src0_row_size, pnr);
                }

                // Update theta cache
                if (i2 != prev_i2) {
                    prev_i2 = i2;

                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, i2);
                    // VISION rotates the full row; other modes only rotate n_dims.
                    const uint32_t n_cache = is_vision ? ne0 : (uint32_t) rctx->n_dims;
                    const bool is_mrope = (rctx->mode & HTP_ROPE_TYPE_MROPE) != 0;
                    // the table spans the 64-float blocks rope_cache_hvx_32 / rope_yarn_one write (b * 64 + 32 + k)
                    const uint32_t tc_bytes = ((n_cache + 63) / 64) * 64 * sizeof(float);
                    const bool tc_memo = !freq_factors && ne2 == 1 && ne3 == 1 && ith < HTP_MAX_NTHREADS && tc_bytes <= sizeof(md_tc[0].cache);
                    uint32_t tc_key[MD_TC_KEYW];
                    if (tc_memo) md_tc_key(tc_key, rctx, pos, i2, ne2, n_cache, is_mrope);
                    const bool tc_hit = tc_memo && md_tc[ith].valid && memcmp(tc_key, md_tc[ith].key, sizeof(tc_key)) == 0;
                    if (tc_hit) {
                        hvx_copy_uu((uint8_t *) theta_cache, (const uint8_t *) md_tc[ith].cache, tc_bytes, 1);   // the stored table (equal inputs)
                    } else if (is_mrope) {
                        // src1 holds four position arrays stacked along ne0:
                        // pos[i2], pos[i2+ne2], pos[i2+ne2*2], pos[i2+ne2*3]
                        const bool is_imrope = (rctx->mode == HTP_ROPE_TYPE_IMROPE);
                        mrope_cache_init(
                            (float) pos[i2],
                            (float) pos[i2 + ne2],
                            (float) pos[i2 + ne2 * 2],
                            (float) pos[i2 + ne2 * 3],
                            rctx->sections, is_imrope, is_vision,
                            rctx->freq_scale, freq_factors, rctx->corr_dims,
                            n_cache, rctx->ext_factor, rctx->attn_factor,
                            theta_cache, rctx->theta_scale, rctx->theta_powers, rctx->theta_scale_32);
                    } else {
                       rope_cache_init(pos[i2], rctx->freq_scale, freq_factors, rctx->corr_dims,
                                        n_cache, rctx->ext_factor, rctx->attn_factor,
                                        theta_cache, rctx->theta_scale, rctx->theta_powers, rctx->theta_scale_32);
                    }
                    if (tc_memo && !tc_hit) {   // keep this table for the next equal key
                        hvx_copy_uu((uint8_t *) md_tc[ith].cache, (const uint8_t *) theta_cache, tc_bytes, 1);
                        memcpy(md_tc[ith].key, tc_key, sizeof(tc_key));
                        md_tc[ith].valid = 1;
                    }
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, i2);
                }

                // Skip output DMA transactions from prev block (if any)
                for (uint32_t d = 0; d < dma_depth; d++) { dma_queue_pop_nowait(dma_q); }

                // Compute loop
                const uint32_t ne = is_vision ? ne0 : rctx->n_dims;
                const uint32_t base_i1 = i1;
                const uint32_t base_ir = ir;

                for (uint32_t cnr = 0, cr = 0; cr < nrows; cr += cnr) {
                    cnr = MIN(nrows - cr, HTP_ROPE_SPAD_BLOCK);
                    const uint32_t slot = (cur_slot + cr / HTP_ROPE_SPAD_BLOCK) % HTP_ROPE_SPAD_NSLOTS;
                    const uint32_t cur_ir   = base_ir + cr;
                    const uint32_t cur_i1   = base_i1 + cr;

                    dma_queue_pop(dma_q);
                    uint8_t * cur_spad = (uint8_t *) dma_queue_pop(dma_q).dst;

                    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, cur_ir);
                    if (rctx->md_gamma) {
                        // same kernel and operands as unary-ops.c rms_norm_mul_f32 (VTCM row, broadcast gamma)
                        for (uint32_t r = 0; r < cnr; r++) {
                            uint8_t * row = cur_spad + r * rctx->src0_row_size_aligned;
                            hvx_fast_rms_norm_mul_f32(row, (const uint8_t *) rctx->md_gamma, row, ne00, rctx->md_eps);
                        }
                    }
                    if (is_neox || is_vision) {
                        rope_neox_f32_inplace(rctx, cur_spad, cnr, ne, theta_cache);
                    } else {
                        rope_basic_f32_inplace(rctx, cur_spad, cnr, theta_cache);
                    }
                    if (rctx->md_fwht_n) {
                        for (uint32_t r = 0; r < cnr; r++) {
                            float * row = (float *) (cur_spad + r * rctx->src0_row_size_aligned);
                            for (uint32_t c = 0; c < ne00; c += rctx->md_fwht_n) md_fwh_row_inplace(row + c, rctx->md_fwht_n);
                        }
                    }
                    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, cur_ir);

                    dma_addr_t dst_data = dst->data + i3 * nb3 + i2 * nb2 + cur_i1 * nb1;
                    if (rctx->md_out) {   // rows of the rotation's [n, rows] dst (same element order, dense rows)
                        dst_data = rctx->md_out->data + (size_t) ((i3 * ne2 + i2) * ne1 + cur_i1) * rctx->dst_row_size;
                    }
                    dma_queue_push(dma_q, dma_make_data(dst_data, cur_spad),
                        rctx->md_out ? rctx->dst_row_size : rctx->dst_row_stride, rctx->src0_row_size_aligned, rctx->dst_row_size, cnr);

                    // Prefetch 2 blocks ahead into the slot just freed
                    if ((cr + 2 * HTP_ROPE_SPAD_BLOCK) < nrows) {
                        const uint32_t p_cr   = cr + 2 * HTP_ROPE_SPAD_BLOCK;
                        const uint32_t pnr    = MIN(nrows - p_cr, HTP_ROPE_SPAD_BLOCK);
                        const uint32_t p_slot = (cur_slot + p_cr / HTP_ROPE_SPAD_BLOCK) % HTP_ROPE_SPAD_NSLOTS;
                        uint8_t * p_spad      = rope_spad_slot(src0_spad_base, p_slot, rctx->src0_row_size_aligned);
                        const dma_addr_t p_src0_data = src0->data + i3 * nb03 + i2 * nb02 + (base_i1 + p_cr) * nb01;

                        dma_queue_push_fresh(dma_q, dma_make_data(p_spad, p_src0_data),
                            rctx->src0_row_size_aligned, rctx->src0_row_stride, rctx->src0_row_size, pnr);
                    }
                }

                const uint32_t n_chunks = (nrows + HTP_ROPE_SPAD_BLOCK - 1) / HTP_ROPE_SPAD_BLOCK;
                cur_slot = (cur_slot + n_chunks) % HTP_ROPE_SPAD_NSLOTS;

                ir += nrows;
                i1 += nrows;
            }
        }
    }

done:
    dma_queue_flush(dma_q);

    FARF(HIGH, "rope-f32: %d/%d: (%u:%u)\n", ith, nth, src0_start_row, src0_end_row);
}

MD_HOTZ
static int rope_prepare_f32(struct htp_ops_context * octx, struct htp_rope_context * rctx_out, uint8_t * md_vtcm_base,
                            float * md_gamma_dst, bool md_gamma_nowait, float * md_ff_dst);

static int execute_op_rope_f32(struct htp_ops_context * octx) {
    struct htp_rope_context rctx;
    const int err = rope_prepare_f32(octx, &rctx, NULL, NULL, false, NULL);
    if (err != HTP_STATUS_OK || rctx.nrows == 0) {
        return err;
    }
    work_queue_run(octx->ctx->work_queue, rope_job_f32, &rctx, octx->n_threads);
    return HTP_STATUS_OK;
}

// memdec (HTP_MD2_ATTF): prepare a rope for a shared dispatch. VTCM slots at md_vtcm_base (slot = worker - offset)
// the folded norm's gamma DMA'd to md_gamma_dst on dma[0] (not waited for when md_gamma_nowait: caller pops).
size_t md_rope_ctx_size(void) { return sizeof(struct htp_rope_context); }
int md_rope_prepare(struct htp_ops_context * octx, void * rctx, uint8_t * vtcm_base, float * gamma_dst, uint32_t ith_off,
                    uint32_t n_workers) {
    struct htp_rope_context * r = (struct htp_rope_context *) rctx;
    const int err = rope_prepare_f32(octx, r, vtcm_base, gamma_dst, true, NULL);
    if (err != HTP_STATUS_OK) return err;
    r->md_ith_off = ith_off;
    r->src0_nrows_per_thread = (r->nrows + n_workers - 1) / n_workers;
    return HTP_STATUS_OK;
}
MD_HOTZ
void md_rope_job(unsigned int nth, unsigned int ith, void * rctx) { rope_job_f32(nth, ith, rctx); }
// LLAMA (HTP_MD2_ATTF, no-norm pattern): as md_rope_prepare without a folded norm, with the rope's freq factors (llama3 rope scaling,
// src2) DMA'd to the caller's VTCM slot ff_dst (<= 1 KiB) instead of the stock per-op offset
int md_rope_prepare_ff(struct htp_ops_context * octx, void * rctx, uint8_t * vtcm_base, float * ff_dst, uint32_t ith_off, uint32_t n_workers) {
    struct htp_rope_context * r = (struct htp_rope_context *) rctx;
    const int err = rope_prepare_f32(octx, r, vtcm_base, NULL, true, ff_dst);
    if (err != HTP_STATUS_OK) return err;
    r->md_ith_off = ith_off;
    r->src0_nrows_per_thread = (r->nrows + n_workers - 1) / n_workers;
    return HTP_STATUS_OK;
}
// (HTP_MD2_ATTFQ): Hadamard-rotate every roped row (in n-element chunks) and write it to out's dense rows
void md_rope_set_fwht(void * rctx, uint32_t n, const struct htp_tensor * out) {
    struct htp_rope_context * r = (struct htp_rope_context *) rctx;
    r->md_fwht_n = n;
    r->md_out    = out;
}

static int rope_prepare_f32(struct htp_ops_context * octx, struct htp_rope_context * rctx_out, uint8_t * md_vtcm_base,
                            float * md_gamma_dst, bool md_gamma_nowait, float * md_ff_dst) {
    int err = HTP_STATUS_OK;
    rctx_out->nrows = 0;

    const struct htp_tensor * src0 = octx->src[0];
    const struct htp_tensor * src1 = octx->src[1];
    const struct htp_tensor * src2 = octx->src[2];
    const struct htp_tensor * dst  = octx->dst;

    switch (octx->op) {
        case HTP_OP_ROPE:
            break;

        default:
            FARF(ERROR, "Unsupported Op %u\n", octx->op);
            return HTP_STATUS_NO_SUPPORT;
    }

    const struct htp_rope_kernel_params * kparams = (const struct htp_rope_kernel_params *) octx->kernel_params;
    if (!htp_ops_context_set_n_threads(octx, kparams->n_threads)) {
        return HTP_STATUS_INVAL_PARAMS;
    }
    assert(octx->ctx->vtcm_size >= kparams->vtcm_size);

    // memdec (MD_PRENORM): read the rows of the norm input instead of the (never written) norm output
    const float * md_gamma = NULL;
    float md_eps = 0.f;
    if (octx->md_pre && (octx->flags & HTP_OPFLAGS_MD_PRENORM)) {
        const struct htp_tensor * x = htp_md_pre_src(octx, 0);
        const struct htp_tensor * g = htp_md_pre_src(octx, 1);
        octx->src[0] = x;
        src0 = x;
        float * gv = md_gamma_dst ? md_gamma_dst : (float *) ((uint8_t *) octx->ctx->vtcm_base + hex_align_up(kparams->vtcm_size, 128));
        const size_t gb = x->ne[0] * sizeof(float);
        struct md_pf_state * spf = octx->ctx->pf;
        struct md_pf_plan * srp = md_pf_srow_for_op(spf, octx->op_idx);   // (stream.srow ring): the gamma is the kind-3 record of this ROPE's folded norm
        const uint8_t * srg = NULL;
        if (srp) {
            const uint32_t srk = spf->tile_off + srp->tile_base;
            if (srp->w_data[0] != g->data || srp->tile_size != hex_align_up(gb, 128)) md_pf_fail(spf, 128, octx->op_idx);
            srg = md_pf_wait_tile(spf, srk);   // x_dma_then_load: the record's descriptor is done
            if (srg) {   // copied into the gamma slot (VTCM -> VTCM, HVX) and released at once: the ROPE of the ATTF dispatch may run ops later than its own op index
                hvx_copy_f32_au((uint8_t *) gv, srg, (uint32_t) (gb / sizeof(float)));
                md_pf_release_tile(spf, srk);
                atomic_fetch_add_explicit(&srp->consumed, 1, memory_order_release);
            }
        }
        if (srg) { }
        else if (md_q_static_src(g->data, MD_SD_GAMMA) == 1) {
            gv = (float *) (uintptr_t) g->data;   // the gamma is an agent-chain item in the ring (stream placement): read in place, no side DMA (also in the ATTF dispatch, md_gamma_dst unused)
        } else {
            dma_queue * dq = octx->ctx->dma[0];
            dma_queue_push(dq, dma_make_data(gv, g->data), hex_align_up(gb, 128), gb, gb, 1);   // same as the unary op
            if (!md_gamma_nowait) dma_queue_pop(dq);
            if (__builtin_expect(md_arena_wit != 0, 0) && !md_gamma_nowait) md_wit_rec(MD_WIT_GAMMA_ROPE, octx->op_idx, 0, gv, (uint32_t) gb);   // the UDMA'd gamma row
        }
        memcpy(&md_eps, &octx->md_pre->params[0], sizeof(float));
        md_gamma = gv;
    }

    if (htp_tensor_is_extended(src1)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint32_t total_rows = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const size_t dst_data_row_size = dst->ne[0] * sizeof(float);

    uint32_t row_start = 0;
    uint32_t nrows     = total_rows;

    if (octx->ctx->mdev.count > 1) {
        uint32_t rows_per_chunk = 0;
        htp_tensor_mdev_rows_per_chunk(dst, sizeof(float), (uint32_t) dst_data_row_size, &rows_per_chunk);
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            total_rows, rows_per_chunk, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        row_start = range.start;
        nrows     = range.count;
    }

    if (nrows == 0) {
        return HTP_STATUS_OK;
    }

    const uint32_t n_threads = octx->n_threads;

    const uint32_t ne0 = dst->ne[0];
    const size_t src0_row_size   = src0->ne[0] * sizeof(float);
    const size_t src0_row_stride = src0->nb[1];
    const size_t dst_row_size    = dst->ne[0] * sizeof(float);
    const size_t dst_row_stride  = dst->nb[1];

    struct htp_rope_context rctx;
    memset(&rctx, 0, sizeof(struct htp_rope_context));
    if (md_vtcm_base && src2 && (!md_ff_dst || kparams->freq_factors_size > 1024)) {
        return HTP_STATUS_NO_SUPPORT;   // memdec: freq factors in a shared dispatch only with a caller slot (LLAMA: md_ff_dst, <= 1 KiB)
    }

    rctx.octx                  = octx;
    rctx.vtcm_base             = md_vtcm_base ? md_vtcm_base : (uint8_t *) octx->ctx->vtcm_base;
    rctx.spad_per_thread       = kparams->spad_per_thread;
    rctx.theta_cache_offset    = kparams->theta_cache_offset;

    if (src2 && md_sd_resident(src2->data)) {
        rctx.freq_factors = (float *) (uintptr_t) src2->data;   // the rope factors are resident in VTCM (loaded once per stream, md_sd_bind): read in place, no side DMA
    } else if (src2 && md_sd_ff_required()) {   // the step table keeps the rope factors resident: a factor row outside the resident area is a construction error, never a side DMA (step failure 96)
        md_ss_fail(octx->ctx, 96, (uint32_t) src2->data, octx->op_idx);
        return HTP_STATUS_INTERNAL_ERR;
    } else if (src2) {
        dma_queue * dma_q = octx->ctx->dma[0];
        const size_t ff_size = src2->ne[0] * sizeof(float);
        float * vtcm_freq_factors = md_ff_dst ? md_ff_dst : (float *) (rctx.vtcm_base + kparams->freq_factors_offset);   // LLAMA: shared-dispatch slot
        dma_queue_push(dma_q, dma_make_data(vtcm_freq_factors, src2->data),
                       kparams->freq_factors_size, 0, ff_size, 1);
        dma_queue_pop(dma_q);
        rctx.freq_factors = vtcm_freq_factors;
    }

    const int32_t * op_params = &octx->op_params[0];
    rctx.n_dims     = ((const int32_t *) op_params)[1];
    rctx.mode       = ((const int32_t *) op_params)[2];
    rctx.n_ctx_orig = ((const int32_t *) op_params)[4];
    rctx.n_offs     = ((const int32_t *) op_params)[15];

    memcpy(&rctx.freq_base,   (int32_t *) op_params + 5,  sizeof(float));
    memcpy(&rctx.freq_scale,  (int32_t *) op_params + 6,  sizeof(float));
    memcpy(&rctx.ext_factor,  (int32_t *) op_params + 7,  sizeof(float));
    memcpy(&rctx.attn_factor, (int32_t *) op_params + 8,  sizeof(float));
    memcpy(&rctx.beta_fast,   (int32_t *) op_params + 9,  sizeof(float));
    memcpy(&rctx.beta_slow,   (int32_t *) op_params + 10, sizeof(float));
    memcpy(&rctx.sections,    (int32_t *) op_params + 11, sizeof(int) * 4);

    // memdec (HTP_MD_FUSE): the scalar powf/logf setup only depends on the op params; reuse the last result
    static struct {
        bool    valid;
        int32_t key[5];
        float   theta_scale, theta_scale_32, theta_powers[32], corr_dims[2];
    } md_rc;
    int32_t md_key[5] = { rctx.n_dims, rctx.n_ctx_orig, op_params[5], op_params[9], op_params[10] };
    if ((octx->ctx->md_flags & HTP_MD_FUSE) && md_rc.valid && !memcmp(md_rc.key, md_key, sizeof(md_key))) {
        rctx.theta_scale    = md_rc.theta_scale;
        rctx.theta_scale_32 = md_rc.theta_scale_32;
        memcpy(rctx.theta_powers, md_rc.theta_powers, sizeof(rctx.theta_powers));
        memcpy(rctx.corr_dims, md_rc.corr_dims, sizeof(rctx.corr_dims));
    } else {
    rctx.theta_scale = powf(rctx.freq_base, -2.0f / rctx.n_dims);
    rctx.theta_powers[0] = 1.0f;
    for (int j = 1; j < 32; j++) {
        rctx.theta_powers[j] = rctx.theta_powers[j - 1] * rctx.theta_scale;
    }
    rctx.theta_scale_32 = rctx.theta_powers[31] * rctx.theta_scale;

    rope_corr_dims(rctx.n_dims, rctx.n_ctx_orig, rctx.freq_base, rctx.beta_fast, rctx.beta_slow, rctx.corr_dims);
    if (octx->ctx->md_flags & HTP_MD_FUSE) {
        md_rc.valid          = true;
        memcpy(md_rc.key, md_key, sizeof(md_key));
        md_rc.theta_scale    = rctx.theta_scale;
        md_rc.theta_scale_32 = rctx.theta_scale_32;
        memcpy(md_rc.theta_powers, rctx.theta_powers, sizeof(rctx.theta_powers));
        memcpy(md_rc.corr_dims, rctx.corr_dims, sizeof(rctx.corr_dims));
    }
    }

    rctx.src0_row_size         = src0_row_size;
    rctx.src0_row_stride       = src0_row_stride;
    rctx.dst_row_size          = dst_row_size;
    rctx.dst_row_stride        = dst_row_stride;
    rctx.src0_row_size_aligned = kparams->src0_row_size_aligned;

    rctx.md_gamma              = md_gamma;
    rctx.md_eps                = md_eps;
    rctx.src0_nrows            = nrows;
    rctx.nrows                 = nrows;
    rctx.row_start             = row_start;
    rctx.src0_nrows_per_thread = fastdiv(nrows + n_threads - 1, &octx->n_threads_div);
    rctx.div_ne2_ne1           = kparams->div_ne2_ne1;
    rctx.div_ne1               = kparams->div_ne1;

    FARF(HIGH, "rope-f32 n-rows %u n-dims %d ne0 %u ext-factor %.6f theta-scale %.6f attn-factor %.6f\n", rctx.src0_nrows, rctx.n_dims, ne0,
         rctx.ext_factor, rctx.theta_scale, rctx.attn_factor);

    *rctx_out = rctx;
    return err;
}

MD_HOTZ
int op_rope(struct htp_ops_context * octx) {
    switch (octx->src[0]->type) {
        case HTP_TYPE_F32:
            return execute_op_rope_f32(octx);

        default:
            return HTP_STATUS_NO_SUPPORT;
    }
}
