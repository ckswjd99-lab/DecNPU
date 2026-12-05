#include "md-hot.h"
#include <stdint.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include <HAP_farf.h>
#include <HAP_perf.h>
#include <stdlib.h>
#include <qurt.h>

#include "hvx-base.h"
#include "hvx-copy.h"
#include "hvx-reduce.h"
#include "hvx-exp.h"
#include "dma-queue.h"
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-tensor.h"
#include "htp-vtcm.h"
#include "hmx-utils.h"
#include "hmx-fa-kernels.h"
#include "hmx-queue.h"
#include "gated-delta-net-ops.h"
#include "memdec.h"
#include "md-step.h"
#include "md-trace.h"
#include "gdn-chk.h"
#include "kvl/kvl.h"   // kernels.kvl.gdn (md_kvl[KVL_GDN])

#ifndef MIN
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#endif

struct htp_gdn_context {
    struct htp_ops_context * octx;
    const struct htp_gdn_kernel_params * kparams;
    struct htp_gdn_vtcm_layout layout;
    uint8_t * vtcm_base;
    uint32_t row_start;
    uint32_t nrows;
};

static inline HVX_Vector gdn_mul_dot_f32(float * restrict dst, const HVX_Vector * restrict mul, const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc = Q6_V_vzero();
    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vd   = hvx_vmemu(dst + i * epv);
        HVX_Vector vm   = mul[i];
        HVX_Vector vdot = dot[i];
        HVX_Vector out  = hvx_vec_mul_f32_f32(vd, vm);
        hvx_vmemu(dst + i * epv) = out;
        acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(out, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vm = mul[nvec];
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out = hvx_vec_mul_f32_f32(hvx_vmemu(dst + off), vm);
        hvx_vec_store_u(dst + off, nloe * sizeof(float), out);
        acc = hvx_vec_add_f32_f32(acc, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out, vdot), zero));
    }

    return hvx_vec_reduce_sum_f32(acc);
}

static inline HVX_Vector gdn_mul_scalar_dot_f32(float * restrict dst, HVX_Vector vmul, const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc = Q6_V_vzero();
    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vd   = hvx_vmemu(dst + i * epv);
        HVX_Vector vdot = dot[i];
        HVX_Vector out  = hvx_vec_mul_f32_f32(vd, vmul);
        hvx_vmemu(dst + i * epv) = out;
        acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(out, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out = hvx_vec_mul_f32_f32(hvx_vmemu(dst + off), vmul);
        hvx_vec_store_u(dst + off, nloe * sizeof(float), out);
        acc = hvx_vec_add_f32_f32(acc, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out, vdot), zero));
    }

    return hvx_vec_reduce_sum_f32(acc);
}

static inline HVX_Vector gdn_add_scaled_dot_f32(float * restrict dst, const HVX_Vector * restrict src,
        HVX_Vector vscale, const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc = Q6_V_vzero();
    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vd   = hvx_vmemu(dst + i * epv);
        HVX_Vector vs   = src[i];
        HVX_Vector vdot = dot[i];
        HVX_Vector out  = hvx_vec_add_f32_f32(vd, hvx_vec_mul_f32_f32(vs, vscale));
        hvx_vmemu(dst + i * epv) = out;
        acc = hvx_vec_add_f32_f32(acc, hvx_vec_mul_f32_f32(out, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vs   = src[nvec];
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out = hvx_vec_add_f32_f32(hvx_vmemu(dst + off), hvx_vec_mul_f32_f32(vs, vscale));
        hvx_vec_store_u(dst + off, nloe * sizeof(float), out);
        acc = hvx_vec_add_f32_f32(acc, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out, vdot), zero));
    }

    return hvx_vec_reduce_sum_f32(acc);
}

static inline HVX_Vector gdn_mul_dot4_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3,
        const HVX_Vector * restrict mul, const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vm   = mul[i];
        HVX_Vector vdot = dot[i];

        HVX_Vector out0 = hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + i * epv), vm);
        HVX_Vector out1 = hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + i * epv), vm);
        HVX_Vector out2 = hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + i * epv), vm);
        HVX_Vector out3 = hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + i * epv), vm);

        hvx_vmemu(dst0 + i * epv) = out0;
        hvx_vmemu(dst1 + i * epv) = out1;
        hvx_vmemu(dst2 + i * epv) = out2;
        hvx_vmemu(dst3 + i * epv) = out3;

        acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(out0, vdot));
        acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(out1, vdot));
        acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(out2, vdot));
        acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(out3, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vm = mul[nvec];
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out0 = hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + off), vm);
        HVX_Vector out1 = hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + off), vm);
        HVX_Vector out2 = hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + off), vm);
        HVX_Vector out3 = hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + off), vm);

        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), out0);
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), out1);
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), out2);
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), out3);

        acc0 = hvx_vec_add_f32_f32(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vdot), zero));
        acc1 = hvx_vec_add_f32_f32(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vdot), zero));
        acc2 = hvx_vec_add_f32_f32(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vdot), zero));
        acc3 = hvx_vec_add_f32_f32(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vdot), zero));
    }

    HVX_Vector_x4 acc = { .v = { acc0, acc1, acc2, acc3 } };
    return hvx_vec_reduce_sum_f32x4(acc);
}

static inline HVX_Vector gdn_mul_scalar_dot4_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3,
        HVX_Vector vmul, const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vdot = dot[i];

        HVX_Vector out0 = hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + i * epv), vmul);
        HVX_Vector out1 = hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + i * epv), vmul);
        HVX_Vector out2 = hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + i * epv), vmul);
        HVX_Vector out3 = hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + i * epv), vmul);

        hvx_vmemu(dst0 + i * epv) = out0;
        hvx_vmemu(dst1 + i * epv) = out1;
        hvx_vmemu(dst2 + i * epv) = out2;
        hvx_vmemu(dst3 + i * epv) = out3;

        acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(out0, vdot));
        acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(out1, vdot));
        acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(out2, vdot));
        acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(out3, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out0 = hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + off), vmul);
        HVX_Vector out1 = hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + off), vmul);
        HVX_Vector out2 = hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + off), vmul);
        HVX_Vector out3 = hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + off), vmul);

        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), out0);
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), out1);
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), out2);
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), out3);

        acc0 = hvx_vec_add_f32_f32(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vdot), zero));
        acc1 = hvx_vec_add_f32_f32(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vdot), zero));
        acc2 = hvx_vec_add_f32_f32(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vdot), zero));
        acc3 = hvx_vec_add_f32_f32(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vdot), zero));
    }

    HVX_Vector_x4 acc = { .v = { acc0, acc1, acc2, acc3 } };
    return hvx_vec_reduce_sum_f32x4(acc);
}

static inline HVX_Vector gdn_add_scaled_dot4_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3,
        const HVX_Vector * restrict src, const float * restrict scale,
        const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();
    const HVX_Vector scale0 = hvx_vec_splat_f32(scale[0]);
    const HVX_Vector scale1 = hvx_vec_splat_f32(scale[1]);
    const HVX_Vector scale2 = hvx_vec_splat_f32(scale[2]);
    const HVX_Vector scale3 = hvx_vec_splat_f32(scale[3]);

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vs   = src[i];
        HVX_Vector vdot = dot[i];

        HVX_Vector out0 = hvx_vec_add_f32_f32(hvx_vmemu(dst0 + i * epv), hvx_vec_mul_f32_f32(vs, scale0));
        HVX_Vector out1 = hvx_vec_add_f32_f32(hvx_vmemu(dst1 + i * epv), hvx_vec_mul_f32_f32(vs, scale1));
        HVX_Vector out2 = hvx_vec_add_f32_f32(hvx_vmemu(dst2 + i * epv), hvx_vec_mul_f32_f32(vs, scale2));
        HVX_Vector out3 = hvx_vec_add_f32_f32(hvx_vmemu(dst3 + i * epv), hvx_vec_mul_f32_f32(vs, scale3));

        hvx_vmemu(dst0 + i * epv) = out0;
        hvx_vmemu(dst1 + i * epv) = out1;
        hvx_vmemu(dst2 + i * epv) = out2;
        hvx_vmemu(dst3 + i * epv) = out3;

        acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(out0, vdot));
        acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(out1, vdot));
        acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(out2, vdot));
        acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(out3, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vs   = src[nvec];
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out0 = hvx_vec_add_f32_f32(hvx_vmemu(dst0 + off), hvx_vec_mul_f32_f32(vs, scale0));
        HVX_Vector out1 = hvx_vec_add_f32_f32(hvx_vmemu(dst1 + off), hvx_vec_mul_f32_f32(vs, scale1));
        HVX_Vector out2 = hvx_vec_add_f32_f32(hvx_vmemu(dst2 + off), hvx_vec_mul_f32_f32(vs, scale2));
        HVX_Vector out3 = hvx_vec_add_f32_f32(hvx_vmemu(dst3 + off), hvx_vec_mul_f32_f32(vs, scale3));

        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), out0);
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), out1);
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), out2);
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), out3);

        acc0 = hvx_vec_add_f32_f32(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vdot), zero));
        acc1 = hvx_vec_add_f32_f32(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vdot), zero));
        acc2 = hvx_vec_add_f32_f32(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vdot), zero));
        acc3 = hvx_vec_add_f32_f32(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vdot), zero));
    }

    HVX_Vector_x4 acc = { .v = { acc0, acc1, acc2, acc3 } };
    return hvx_vec_reduce_sum_f32x4(acc);
}

static inline HVX_Vector gdn_mul_dot8_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3, float * restrict dst4,
        float * restrict dst5, float * restrict dst6, float * restrict dst7,
        const HVX_Vector * restrict mul, const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();
    HVX_Vector acc4 = Q6_V_vzero();
    HVX_Vector acc5 = Q6_V_vzero();
    HVX_Vector acc6 = Q6_V_vzero();
    HVX_Vector acc7 = Q6_V_vzero();

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vm   = mul[i];
        HVX_Vector vdot = dot[i];

        HVX_Vector out0 = hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + i * epv), vm);
        HVX_Vector out1 = hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + i * epv), vm);
        HVX_Vector out2 = hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + i * epv), vm);
        HVX_Vector out3 = hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + i * epv), vm);
        HVX_Vector out4 = hvx_vec_mul_f32_f32(hvx_vmemu(dst4 + i * epv), vm);
        HVX_Vector out5 = hvx_vec_mul_f32_f32(hvx_vmemu(dst5 + i * epv), vm);
        HVX_Vector out6 = hvx_vec_mul_f32_f32(hvx_vmemu(dst6 + i * epv), vm);
        HVX_Vector out7 = hvx_vec_mul_f32_f32(hvx_vmemu(dst7 + i * epv), vm);

        hvx_vmemu(dst0 + i * epv) = out0;
        hvx_vmemu(dst1 + i * epv) = out1;
        hvx_vmemu(dst2 + i * epv) = out2;
        hvx_vmemu(dst3 + i * epv) = out3;
        hvx_vmemu(dst4 + i * epv) = out4;
        hvx_vmemu(dst5 + i * epv) = out5;
        hvx_vmemu(dst6 + i * epv) = out6;
        hvx_vmemu(dst7 + i * epv) = out7;

        acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(out0, vdot));
        acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(out1, vdot));
        acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(out2, vdot));
        acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(out3, vdot));
        acc4 = hvx_vec_add_f32_f32(acc4, hvx_vec_mul_f32_f32(out4, vdot));
        acc5 = hvx_vec_add_f32_f32(acc5, hvx_vec_mul_f32_f32(out5, vdot));
        acc6 = hvx_vec_add_f32_f32(acc6, hvx_vec_mul_f32_f32(out6, vdot));
        acc7 = hvx_vec_add_f32_f32(acc7, hvx_vec_mul_f32_f32(out7, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vm = mul[nvec];
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out0 = hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + off), vm);
        HVX_Vector out1 = hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + off), vm);
        HVX_Vector out2 = hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + off), vm);
        HVX_Vector out3 = hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + off), vm);
        HVX_Vector out4 = hvx_vec_mul_f32_f32(hvx_vmemu(dst4 + off), vm);
        HVX_Vector out5 = hvx_vec_mul_f32_f32(hvx_vmemu(dst5 + off), vm);
        HVX_Vector out6 = hvx_vec_mul_f32_f32(hvx_vmemu(dst6 + off), vm);
        HVX_Vector out7 = hvx_vec_mul_f32_f32(hvx_vmemu(dst7 + off), vm);

        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), out0);
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), out1);
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), out2);
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), out3);
        hvx_vec_store_u(dst4 + off, nloe * sizeof(float), out4);
        hvx_vec_store_u(dst5 + off, nloe * sizeof(float), out5);
        hvx_vec_store_u(dst6 + off, nloe * sizeof(float), out6);
        hvx_vec_store_u(dst7 + off, nloe * sizeof(float), out7);

        acc0 = hvx_vec_add_f32_f32(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vdot), zero));
        acc1 = hvx_vec_add_f32_f32(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vdot), zero));
        acc2 = hvx_vec_add_f32_f32(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vdot), zero));
        acc3 = hvx_vec_add_f32_f32(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vdot), zero));
        acc4 = hvx_vec_add_f32_f32(acc4, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out4, vdot), zero));
        acc5 = hvx_vec_add_f32_f32(acc5, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out5, vdot), zero));
        acc6 = hvx_vec_add_f32_f32(acc6, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out6, vdot), zero));
        acc7 = hvx_vec_add_f32_f32(acc7, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out7, vdot), zero));
    }

    HVX_Vector_x4 accA = { .v = { acc0, acc1, acc2, acc3 } };
    HVX_Vector_x4 accB = { .v = { acc4, acc5, acc6, acc7 } };
    HVX_Vector rA = hvx_vec_reduce_sum_f32x4(accA);
    HVX_Vector rB = hvx_vec_reduce_sum_f32x4(accB);
    HVX_VectorPred q16 = Q6_Q_vsetq2_R(16);
    return Q6_V_vmux_QVV(q16, rA, Q6_V_vror_VR(rB, 128 - 16));
}

static inline HVX_Vector gdn_mul_scalar_dot8_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3, float * restrict dst4,
        float * restrict dst5, float * restrict dst6, float * restrict dst7,
        HVX_Vector vmul, const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();
    HVX_Vector acc4 = Q6_V_vzero();
    HVX_Vector acc5 = Q6_V_vzero();
    HVX_Vector acc6 = Q6_V_vzero();
    HVX_Vector acc7 = Q6_V_vzero();

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vdot = dot[i];

        HVX_Vector out0 = hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + i * epv), vmul);
        HVX_Vector out1 = hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + i * epv), vmul);
        HVX_Vector out2 = hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + i * epv), vmul);
        HVX_Vector out3 = hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + i * epv), vmul);
        HVX_Vector out4 = hvx_vec_mul_f32_f32(hvx_vmemu(dst4 + i * epv), vmul);
        HVX_Vector out5 = hvx_vec_mul_f32_f32(hvx_vmemu(dst5 + i * epv), vmul);
        HVX_Vector out6 = hvx_vec_mul_f32_f32(hvx_vmemu(dst6 + i * epv), vmul);
        HVX_Vector out7 = hvx_vec_mul_f32_f32(hvx_vmemu(dst7 + i * epv), vmul);

        hvx_vmemu(dst0 + i * epv) = out0;
        hvx_vmemu(dst1 + i * epv) = out1;
        hvx_vmemu(dst2 + i * epv) = out2;
        hvx_vmemu(dst3 + i * epv) = out3;
        hvx_vmemu(dst4 + i * epv) = out4;
        hvx_vmemu(dst5 + i * epv) = out5;
        hvx_vmemu(dst6 + i * epv) = out6;
        hvx_vmemu(dst7 + i * epv) = out7;

        acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(out0, vdot));
        acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(out1, vdot));
        acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(out2, vdot));
        acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(out3, vdot));
        acc4 = hvx_vec_add_f32_f32(acc4, hvx_vec_mul_f32_f32(out4, vdot));
        acc5 = hvx_vec_add_f32_f32(acc5, hvx_vec_mul_f32_f32(out5, vdot));
        acc6 = hvx_vec_add_f32_f32(acc6, hvx_vec_mul_f32_f32(out6, vdot));
        acc7 = hvx_vec_add_f32_f32(acc7, hvx_vec_mul_f32_f32(out7, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out0 = hvx_vec_mul_f32_f32(hvx_vmemu(dst0 + off), vmul);
        HVX_Vector out1 = hvx_vec_mul_f32_f32(hvx_vmemu(dst1 + off), vmul);
        HVX_Vector out2 = hvx_vec_mul_f32_f32(hvx_vmemu(dst2 + off), vmul);
        HVX_Vector out3 = hvx_vec_mul_f32_f32(hvx_vmemu(dst3 + off), vmul);
        HVX_Vector out4 = hvx_vec_mul_f32_f32(hvx_vmemu(dst4 + off), vmul);
        HVX_Vector out5 = hvx_vec_mul_f32_f32(hvx_vmemu(dst5 + off), vmul);
        HVX_Vector out6 = hvx_vec_mul_f32_f32(hvx_vmemu(dst6 + off), vmul);
        HVX_Vector out7 = hvx_vec_mul_f32_f32(hvx_vmemu(dst7 + off), vmul);

        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), out0);
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), out1);
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), out2);
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), out3);
        hvx_vec_store_u(dst4 + off, nloe * sizeof(float), out4);
        hvx_vec_store_u(dst5 + off, nloe * sizeof(float), out5);
        hvx_vec_store_u(dst6 + off, nloe * sizeof(float), out6);
        hvx_vec_store_u(dst7 + off, nloe * sizeof(float), out7);

        acc0 = hvx_vec_add_f32_f32(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vdot), zero));
        acc1 = hvx_vec_add_f32_f32(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vdot), zero));
        acc2 = hvx_vec_add_f32_f32(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vdot), zero));
        acc3 = hvx_vec_add_f32_f32(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vdot), zero));
        acc4 = hvx_vec_add_f32_f32(acc4, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out4, vdot), zero));
        acc5 = hvx_vec_add_f32_f32(acc5, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out5, vdot), zero));
        acc6 = hvx_vec_add_f32_f32(acc6, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out6, vdot), zero));
        acc7 = hvx_vec_add_f32_f32(acc7, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out7, vdot), zero));
    }

    HVX_Vector_x4 accA = { .v = { acc0, acc1, acc2, acc3 } };
    HVX_Vector_x4 accB = { .v = { acc4, acc5, acc6, acc7 } };
    HVX_Vector rA = hvx_vec_reduce_sum_f32x4(accA);
    HVX_Vector rB = hvx_vec_reduce_sum_f32x4(accB);
    HVX_VectorPred q16 = Q6_Q_vsetq2_R(16);
    return Q6_V_vmux_QVV(q16, rA, Q6_V_vror_VR(rB, 128 - 16));
}

MD_HOTZ
static inline HVX_Vector gdn_add_scaled_dot8_f32(float * restrict dst0, float * restrict dst1,
        float * restrict dst2, float * restrict dst3, float * restrict dst4,
        float * restrict dst5, float * restrict dst6, float * restrict dst7,
        const HVX_Vector * restrict src, const float * restrict scale,
        const HVX_Vector * restrict dot, uint32_t n) {
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();
    HVX_Vector acc4 = Q6_V_vzero();
    HVX_Vector acc5 = Q6_V_vzero();
    HVX_Vector acc6 = Q6_V_vzero();
    HVX_Vector acc7 = Q6_V_vzero();
    const HVX_Vector scale0 = hvx_vec_splat_f32(scale[0]);
    const HVX_Vector scale1 = hvx_vec_splat_f32(scale[1]);
    const HVX_Vector scale2 = hvx_vec_splat_f32(scale[2]);
    const HVX_Vector scale3 = hvx_vec_splat_f32(scale[3]);
    const HVX_Vector scale4 = hvx_vec_splat_f32(scale[4]);
    const HVX_Vector scale5 = hvx_vec_splat_f32(scale[5]);
    const HVX_Vector scale6 = hvx_vec_splat_f32(scale[6]);
    const HVX_Vector scale7 = hvx_vec_splat_f32(scale[7]);

    const uint32_t epv = 128 / sizeof(float);
    const uint32_t nvec = n / epv;
    const uint32_t nloe = n % epv;
    for (uint32_t i = 0; i < nvec; ++i) {
        HVX_Vector vs   = src[i];
        HVX_Vector vdot = dot[i];

        HVX_Vector out0 = hvx_vec_add_f32_f32(hvx_vmemu(dst0 + i * epv), hvx_vec_mul_f32_f32(vs, scale0));
        HVX_Vector out1 = hvx_vec_add_f32_f32(hvx_vmemu(dst1 + i * epv), hvx_vec_mul_f32_f32(vs, scale1));
        HVX_Vector out2 = hvx_vec_add_f32_f32(hvx_vmemu(dst2 + i * epv), hvx_vec_mul_f32_f32(vs, scale2));
        HVX_Vector out3 = hvx_vec_add_f32_f32(hvx_vmemu(dst3 + i * epv), hvx_vec_mul_f32_f32(vs, scale3));
        HVX_Vector out4 = hvx_vec_add_f32_f32(hvx_vmemu(dst4 + i * epv), hvx_vec_mul_f32_f32(vs, scale4));
        HVX_Vector out5 = hvx_vec_add_f32_f32(hvx_vmemu(dst5 + i * epv), hvx_vec_mul_f32_f32(vs, scale5));
        HVX_Vector out6 = hvx_vec_add_f32_f32(hvx_vmemu(dst6 + i * epv), hvx_vec_mul_f32_f32(vs, scale6));
        HVX_Vector out7 = hvx_vec_add_f32_f32(hvx_vmemu(dst7 + i * epv), hvx_vec_mul_f32_f32(vs, scale7));

        hvx_vmemu(dst0 + i * epv) = out0;
        hvx_vmemu(dst1 + i * epv) = out1;
        hvx_vmemu(dst2 + i * epv) = out2;
        hvx_vmemu(dst3 + i * epv) = out3;
        hvx_vmemu(dst4 + i * epv) = out4;
        hvx_vmemu(dst5 + i * epv) = out5;
        hvx_vmemu(dst6 + i * epv) = out6;
        hvx_vmemu(dst7 + i * epv) = out7;

        acc0 = hvx_vec_add_f32_f32(acc0, hvx_vec_mul_f32_f32(out0, vdot));
        acc1 = hvx_vec_add_f32_f32(acc1, hvx_vec_mul_f32_f32(out1, vdot));
        acc2 = hvx_vec_add_f32_f32(acc2, hvx_vec_mul_f32_f32(out2, vdot));
        acc3 = hvx_vec_add_f32_f32(acc3, hvx_vec_mul_f32_f32(out3, vdot));
        acc4 = hvx_vec_add_f32_f32(acc4, hvx_vec_mul_f32_f32(out4, vdot));
        acc5 = hvx_vec_add_f32_f32(acc5, hvx_vec_mul_f32_f32(out5, vdot));
        acc6 = hvx_vec_add_f32_f32(acc6, hvx_vec_mul_f32_f32(out6, vdot));
        acc7 = hvx_vec_add_f32_f32(acc7, hvx_vec_mul_f32_f32(out7, vdot));
    }

    if (nloe) {
        const uint32_t off = nvec * epv;
        HVX_Vector vs   = src[nvec];
        HVX_Vector vdot = dot[nvec];
        HVX_VectorPred mask = Q6_Q_vsetq2_R(nloe * sizeof(float));
        HVX_Vector zero = Q6_V_vzero();

        HVX_Vector out0 = hvx_vec_add_f32_f32(hvx_vmemu(dst0 + off), hvx_vec_mul_f32_f32(vs, scale0));
        HVX_Vector out1 = hvx_vec_add_f32_f32(hvx_vmemu(dst1 + off), hvx_vec_mul_f32_f32(vs, scale1));
        HVX_Vector out2 = hvx_vec_add_f32_f32(hvx_vmemu(dst2 + off), hvx_vec_mul_f32_f32(vs, scale2));
        HVX_Vector out3 = hvx_vec_add_f32_f32(hvx_vmemu(dst3 + off), hvx_vec_mul_f32_f32(vs, scale3));
        HVX_Vector out4 = hvx_vec_add_f32_f32(hvx_vmemu(dst4 + off), hvx_vec_mul_f32_f32(vs, scale4));
        HVX_Vector out5 = hvx_vec_add_f32_f32(hvx_vmemu(dst5 + off), hvx_vec_mul_f32_f32(vs, scale5));
        HVX_Vector out6 = hvx_vec_add_f32_f32(hvx_vmemu(dst6 + off), hvx_vec_mul_f32_f32(vs, scale6));
        HVX_Vector out7 = hvx_vec_add_f32_f32(hvx_vmemu(dst7 + off), hvx_vec_mul_f32_f32(vs, scale7));

        hvx_vec_store_u(dst0 + off, nloe * sizeof(float), out0);
        hvx_vec_store_u(dst1 + off, nloe * sizeof(float), out1);
        hvx_vec_store_u(dst2 + off, nloe * sizeof(float), out2);
        hvx_vec_store_u(dst3 + off, nloe * sizeof(float), out3);
        hvx_vec_store_u(dst4 + off, nloe * sizeof(float), out4);
        hvx_vec_store_u(dst5 + off, nloe * sizeof(float), out5);
        hvx_vec_store_u(dst6 + off, nloe * sizeof(float), out6);
        hvx_vec_store_u(dst7 + off, nloe * sizeof(float), out7);

        acc0 = hvx_vec_add_f32_f32(acc0, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out0, vdot), zero));
        acc1 = hvx_vec_add_f32_f32(acc1, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out1, vdot), zero));
        acc2 = hvx_vec_add_f32_f32(acc2, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out2, vdot), zero));
        acc3 = hvx_vec_add_f32_f32(acc3, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out3, vdot), zero));
        acc4 = hvx_vec_add_f32_f32(acc4, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out4, vdot), zero));
        acc5 = hvx_vec_add_f32_f32(acc5, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out5, vdot), zero));
        acc6 = hvx_vec_add_f32_f32(acc6, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out6, vdot), zero));
        acc7 = hvx_vec_add_f32_f32(acc7, Q6_V_vmux_QVV(mask, hvx_vec_mul_f32_f32(out7, vdot), zero));
    }

    HVX_Vector_x4 accA = { .v = { acc0, acc1, acc2, acc3 } };
    HVX_Vector_x4 accB = { .v = { acc4, acc5, acc6, acc7 } };
    HVX_Vector rA = hvx_vec_reduce_sum_f32x4(accA);
    HVX_Vector rB = hvx_vec_reduce_sum_f32x4(accB);
    HVX_VectorPred q16 = Q6_Q_vsetq2_R(16);
    return Q6_V_vmux_QVV(q16, rA, Q6_V_vror_VR(rB, 128 - 16));
}

static inline void gdn_step_kda_f32(
    float * restrict s_work,
    float * restrict attn_out,
    const float * restrict q_t,
    const float * restrict k_t,
    const float * restrict v_t,
    const float * restrict g_t,
    float beta_val,
    float scale,
    uint32_t S_v
) {
    const uint32_t epv  = 128 / sizeof(float);
    const uint32_t nvec = S_v / epv;
    const uint32_t nloe = S_v % epv;

    HVX_Vector vq[4];
    HVX_Vector vk[4];
    HVX_Vector vg[4];

    for (uint32_t i = 0; i < nvec; ++i) {
        vq[i] = hvx_vmemu(q_t + i * epv);
        vk[i] = hvx_vmemu(k_t + i * epv);
        vg[i] = hvx_vec_exp_f32(hvx_vmemu(g_t + i * epv));
    }
    if (nloe) {
        vq[nvec] = hvx_vmemu(q_t + nvec * epv);
        vk[nvec] = hvx_vmemu(k_t + nvec * epv);
        vg[nvec] = hvx_vec_exp_f32(hvx_vmemu(g_t + nvec * epv));
    }

    const HVX_Vector vbeta  = hvx_vec_splat_f32(beta_val);
    const HVX_Vector vscale = hvx_vec_splat_f32(scale);

    float delta[8] __attribute__((aligned(128)));

    uint32_t j = 0;
    for (; j + 8 <= S_v; j += 8) {
        float * row0 = s_work + (uint64_t) (j + 0) * S_v;
        float * row1 = s_work + (uint64_t) (j + 1) * S_v;
        float * row2 = s_work + (uint64_t) (j + 2) * S_v;
        float * row3 = s_work + (uint64_t) (j + 3) * S_v;
        float * row4 = s_work + (uint64_t) (j + 4) * S_v;
        float * row5 = s_work + (uint64_t) (j + 5) * S_v;
        float * row6 = s_work + (uint64_t) (j + 6) * S_v;
        float * row7 = s_work + (uint64_t) (j + 7) * S_v;

        HVX_Vector vsums = gdn_mul_dot8_f32(row0, row1, row2, row3, row4, row5, row6, row7,
                                            vg, vk, S_v);

        HVX_Vector vv_t   = hvx_vmemu(v_t + j);
        HVX_Vector diff   = hvx_vec_sub_f32_f32(vv_t, vsums);
        HVX_Vector vdelta = hvx_vec_mul_f32_f32(diff, vbeta);
        hvx_vec_store_u(delta, 8 * sizeof(float), vdelta);

        HVX_Vector vattn = gdn_add_scaled_dot8_f32(row0, row1, row2, row3, row4, row5, row6, row7,
                                                   vk, delta, vq, S_v);

        HVX_Vector res_attn = hvx_vec_mul_f32_f32(vattn, vscale);
        hvx_vec_store_u(attn_out + j, 8 * sizeof(float), res_attn);
    }
    for (; j + 4 <= S_v; j += 4) {
        float * row0 = s_work + (uint64_t) (j + 0) * S_v;
        float * row1 = s_work + (uint64_t) (j + 1) * S_v;
        float * row2 = s_work + (uint64_t) (j + 2) * S_v;
        float * row3 = s_work + (uint64_t) (j + 3) * S_v;

        HVX_Vector vsums = gdn_mul_dot4_f32(row0, row1, row2, row3, vg, vk, S_v);

        HVX_Vector vv_t   = hvx_vmemu(v_t + j);
        HVX_Vector diff   = hvx_vec_sub_f32_f32(vv_t, vsums);
        HVX_Vector vdelta = hvx_vec_mul_f32_f32(diff, vbeta);
        hvx_vec_store_u(delta, 4 * sizeof(float), vdelta);

        HVX_Vector vattn = gdn_add_scaled_dot4_f32(row0, row1, row2, row3, vk, delta, vq, S_v);

        HVX_Vector res_attn = hvx_vec_mul_f32_f32(vattn, vscale);
        hvx_vec_store_u(attn_out + j, 4 * sizeof(float), res_attn);
    }
    for (; j < S_v; ++j) {
        float * row = s_work + (uint64_t) j * S_v;
        HVX_Vector vsum = gdn_mul_dot_f32(row, vg, vk, S_v);
        HVX_Vector vv_t = hvx_vec_splat_f32(v_t[j]);
        HVX_Vector vdj  = hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_t, vsum), vbeta);
        HVX_Vector vres = gdn_add_scaled_dot_f32(row, vk, vdj, vq, S_v);
        attn_out[j] = hvx_vec_get_f32(hvx_vec_mul_f32_f32(vres, vscale));
    }
}

MD_HOTZ
static inline void gdn_step_scalar_rows_f32(
    float * restrict s_work,
    float * restrict attn_out,
    const float * restrict q_t,
    const float * restrict k_t,
    const float * restrict v_t,
    const float * restrict g_t,
    float beta_val,
    float scale,
    uint32_t S_v,
    uint32_t nr
) {
    const uint32_t epv  = 128 / sizeof(float);
    const uint32_t nvec = S_v / epv;
    const uint32_t nloe = S_v % epv;

    HVX_Vector vq[4];
    HVX_Vector vk[4];

    for (uint32_t i = 0; i < nvec; ++i) {
        vq[i] = hvx_vmemu(q_t + i * epv);
        vk[i] = hvx_vmemu(k_t + i * epv);
    }
    if (nloe) {
        vq[nvec] = hvx_vmemu(q_t + nvec * epv);
        vk[nvec] = hvx_vmemu(k_t + nvec * epv);
    }

    const HVX_Vector vgate  = hvx_vec_exp_f32(hvx_vec_splat_f32(g_t[0]));
    const HVX_Vector vbeta  = hvx_vec_splat_f32(beta_val);
    const HVX_Vector vscale = hvx_vec_splat_f32(scale);

    float delta[8] __attribute__((aligned(128)));
    HVX_Vector chk_mm = Q6_V_vzero(), chk_st = Q6_V_vzero(), chk_prev = Q6_V_vzero();
    uint32_t chk_n = 0;
    const bool chk = md_ck_on != 0;   // guard mode: count scalar reads of delta[] that differ from the vector just stored

    uint32_t j = 0;
    for (; j + 8 <= nr; j += 8) {
        float * row0 = s_work + (uint64_t) (j + 0) * S_v;
        float * row1 = s_work + (uint64_t) (j + 1) * S_v;
        float * row2 = s_work + (uint64_t) (j + 2) * S_v;
        float * row3 = s_work + (uint64_t) (j + 3) * S_v;
        float * row4 = s_work + (uint64_t) (j + 4) * S_v;
        float * row5 = s_work + (uint64_t) (j + 5) * S_v;
        float * row6 = s_work + (uint64_t) (j + 6) * S_v;
        float * row7 = s_work + (uint64_t) (j + 7) * S_v;

        HVX_Vector vsums = gdn_mul_scalar_dot8_f32(row0, row1, row2, row3, row4, row5, row6, row7,
                                                   vgate, vk, S_v);

        HVX_Vector vv_t   = hvx_vmemu(v_t + j);
        HVX_Vector diff   = hvx_vec_sub_f32_f32(vv_t, vsums);
        HVX_Vector vdelta = hvx_vec_mul_f32_f32(diff, vbeta);
        hvx_vec_store_u(delta, 8 * sizeof(float), vdelta);
        if (__builtin_expect(chk, 0)) {
            for (uint32_t ci = 0; ci < 8; ci++) {
                const HVX_Vector vs  = hvx_vec_splat_f32(*(volatile const float *) &delta[ci]);   // the scalar load of the handoff
                const HVX_Vector cur = Q6_V_vror_VR(vdelta, 4 * ci), prv = Q6_V_vror_VR(chk_prev, 4 * ci);
                const HVX_VectorPred neq = Q6_Q_not_Q(Q6_Q_vcmp_eq_VwVw(vs, cur));
                chk_mm = Q6_Vw_vadd_VwVw(chk_mm, Q6_V_vand_QR(neq, 1));
                chk_st = Q6_Vw_vadd_VwVw(chk_st, Q6_V_vand_QR(Q6_Q_and_QQ(neq, Q6_Q_vcmp_eq_VwVw(vs, prv)), 1));
            }
            chk_prev = vdelta; chk_n += 8;
        }

        HVX_Vector vattn = gdn_add_scaled_dot8_f32(row0, row1, row2, row3, row4, row5, row6, row7,
                                                   vk, delta, vq, S_v);

        HVX_Vector res_attn = hvx_vec_mul_f32_f32(vattn, vscale);
        hvx_vec_store_u(attn_out + j, 8 * sizeof(float), res_attn);
    }
    for (; j + 4 <= nr; j += 4) {
        float * row0 = s_work + (uint64_t) (j + 0) * S_v;
        float * row1 = s_work + (uint64_t) (j + 1) * S_v;
        float * row2 = s_work + (uint64_t) (j + 2) * S_v;
        float * row3 = s_work + (uint64_t) (j + 3) * S_v;

        HVX_Vector vsums = gdn_mul_scalar_dot4_f32(row0, row1, row2, row3, vgate, vk, S_v);

        HVX_Vector vv_t   = hvx_vmemu(v_t + j);
        HVX_Vector diff   = hvx_vec_sub_f32_f32(vv_t, vsums);
        HVX_Vector vdelta = hvx_vec_mul_f32_f32(diff, vbeta);
        hvx_vec_store_u(delta, 4 * sizeof(float), vdelta);

        HVX_Vector vattn = gdn_add_scaled_dot4_f32(row0, row1, row2, row3, vk, delta, vq, S_v);

        HVX_Vector res_attn = hvx_vec_mul_f32_f32(vattn, vscale);
        hvx_vec_store_u(attn_out + j, 4 * sizeof(float), res_attn);
    }
    for (; j < nr; ++j) {
        float * row = s_work + (uint64_t) j * S_v;
        HVX_Vector vsum = gdn_mul_scalar_dot_f32(row, vgate, vk, S_v);
        HVX_Vector vv_t = hvx_vec_splat_f32(v_t[j]);
        HVX_Vector vdj  = hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv_t, vsum), vbeta);
        HVX_Vector vres = gdn_add_scaled_dot_f32(row, vk, vdj, vq, S_v);
        attn_out[j] = hvx_vec_get_f32(hvx_vec_mul_f32_f32(vres, vscale));
    }
    if (__builtin_expect(chk, 0)) {   // element 0 holds the counts (the other elements compare other lanes and are ignored)
        HVX_Vector t[2] __attribute__((aligned(128)));
        t[0] = chk_mm; t[1] = chk_st;
        asm volatile("syncht" ::: "memory");
        const uint32_t * tw = (const uint32_t *) t;
        __atomic_fetch_add(&md_gdn_mm, tw[0] & 0xffffu, __ATOMIC_RELAXED); __atomic_fetch_add(&md_gdn_st, tw[32] & 0xffffu, __ATOMIC_RELAXED); __atomic_fetch_add(&md_gdn_n, chk_n, __ATOMIC_RELAXED);
    }
}


// kernels.kvl.gdn = the GDN decode-step kernel of every one-token GDN path below (tg, tg_rows, tg_rec, the step engine's tg_q and the
// diag.hvx_test A/B arm), plan-selected through the kernel variant library (md_kvl[KVL_GDN], kvl.h). sel 0 = gdn_step_scalar_rows_f32 (the default, registry id
// gdn.default). A selected variant runs only where its preconditions hold: S_v 128, rows % 8 == 0 (kvl_gdn_fn), no KDA, and for the aligned forms (axes al=a) a
// 128-B aligned state row block; otherwise the selection is unresolved (kvl_bad, cause 4) and the batch dies with step failure 48 / pf fail 129 (no silent default).
// The hand kernels rows1p / rows2pa (slot 13) are retired: their structures are the registry points gdn.r4.p1.* / gdn.r4.p2.p.a.x.
_Static_assert(KVL_GDN == HTP_KVL_SLOT_KGDN && KVL_CONV == 12 && KVL_SILU == 16, "md_kvl slot plan (htp-ops.h) != enum kvl_op (kvl.h)");
struct md_gdnk { kvl_gdn_fn fn; uint8_t sel, al; };
MD_HOTZ
static inline struct md_gdnk md_gdnk_resolve(const struct htp_context * ctx, bool usable) {   // once per job: the variant of this batch (fn NULL = the default)
    struct md_gdnk r = { 0, ctx->md_kvl[KVL_GDN], 0 };
    if (!r.sel) return r;
    r.fn = (kvl_gdn_fn) kvl_sel_req(r.sel, 0, usable);
    if (r.fn) r.al = strstr(kvl_registry[r.sel - 1].axes, "al=a") != NULL;
    return r;
}
static inline bool md_gdnk_usable(uint32_t S_v, uint32_t nr, bool kda) { return S_v == 128 && (nr & 7u) == 0 && !kda; }

static inline void md_gdn_step(const struct md_gdnk * K, float * restrict s_work, float * restrict attn_out, const float * restrict q_t, const float * restrict k_t,
                               const float * restrict v_t, const float * restrict g_t, float beta_val, float scale, uint32_t S_v, uint32_t nr) {
    if (K->fn) {
        if (!(K->al && ((uintptr_t) s_work & 127u))) { K->fn(s_work, attn_out, q_t, k_t, v_t, g_t, beta_val, scale, nr); return; }
        kvl_bad(K->sel, 0, KVL_WHY_SITE);   // aligned variant on an unaligned state block: unresolved, the op finishes on the default and the batch dies (48 / 129)
    }
    gdn_step_scalar_rows_f32(s_work, attn_out, q_t, k_t, v_t, g_t, beta_val, scale, S_v, nr);
}

// memdec: rows [0, nr) of one head (s_work, attn_out and v_t point at row 0 of the range). Every row of the
// state is updated independently (8 / 4 / 1-row groups from the first row), so a range starting at a multiple of 8
// gives the same per-row operations as the whole head.
static inline void gdn_step_scalar_f32(float * restrict s_work, float * restrict attn_out, const float * restrict q_t,
                                       const float * restrict k_t, const float * restrict v_t, const float * restrict g_t,
                                       float beta_val, float scale, uint32_t S_v) {
    gdn_step_scalar_rows_f32(s_work, attn_out, q_t, k_t, v_t, g_t, beta_val, scale, S_v, S_v);
}

static void gated_delta_net_f32_pp_thread(unsigned int nth, unsigned int ith, void * data) {
    struct htp_gdn_context * gctx = (struct htp_gdn_context *) data;
    struct htp_ops_context * octx = gctx->octx;
    const struct htp_gdn_kernel_params * kparams = gctx->kparams;

    const struct htp_tensor * q     = octx->src[0];
    const struct htp_tensor * k     = octx->src[1];
    const struct htp_tensor * v     = octx->src[2];
    const struct htp_tensor * g     = octx->src[3];
    const struct htp_tensor * beta  = octx->src[4];
    const struct htp_tensor * state = octx->src[5];
    const struct htp_tensor * dst   = octx->dst;

    const uint32_t S_v      = kparams->S_v;
    const uint32_t H        = kparams->H;
    const uint32_t n_tokens = kparams->n_tokens;
    const uint32_t n_seqs   = kparams->n_seqs;
    const uint32_t K        = kparams->K;
    const uint32_t row_end  = gctx->row_start + gctx->nrows;

    if (ith >= gctx->nrows) {
        return;
    }

    const struct htp_tensor * dst_cache = octx->dsts[1];
    const float scale = kparams->scale;
    float * dst_base       = (float *) (uintptr_t) dst->data;
    float * state_out_base = dst_cache ? (float *) (uintptr_t) dst_cache->data : (dst_base + S_v * H * n_tokens * n_seqs);

    dma_queue * dma_q = octx->ctx->dma[ith];
    const struct htp_gdn_vtcm_layout * layout = &gctx->layout;
    float * s_work[2];
    s_work[0] = (float *) (gctx->vtcm_base + layout->bytes_per_thread * ith);
    s_work[1] = s_work[0] + layout->state_aligned / sizeof(float);

    const struct fastdiv_values * fd_H   = &kparams->div_H;
    const struct fastdiv_values * fd_q1  = &kparams->div_q1;
    const struct fastdiv_values * fd_k1  = &kparams->div_k1;
    const struct fastdiv_values * fd_rq3 = &kparams->div_rq3;
    const struct fastdiv_values * fd_rk3 = &kparams->div_rk3;

    const uint32_t state_seq_stride = kparams->state_seq_stride;
    const uint64_t state_size_per_snap = (uint64_t) kparams->state_size_per_snap;
    const dma_addr_t state_out_dma_base = dst_cache ? dst_cache->data : (dst->data + S_v * H * n_tokens * n_seqs * sizeof(float));

    uint32_t ir_prefetch = gctx->row_start + ith;
    int spad_idx = 0;

    // Prefetch preamble (up to 2 steps)
    for (int step = 0; step < 2 && ir_prefetch < row_end; step++) {
        const uint32_t piv1 = fastmodulo(ir_prefetch, H, fd_H);
        const uint32_t piv3 = fastdiv(ir_prefetch, fd_H);
        dma_addr_t ps_in  = state->data + ((uint64_t) piv3 * state_seq_stride + (uint64_t) piv1 * S_v * S_v) * sizeof(float);
        dma_addr_t ps_out = state_out_dma_base + ((uint64_t) piv3 * H + piv1) * S_v * S_v * sizeof(float);

        // Push dummy write-back
        dma_queue_push(dma_q, dma_make_data(ps_out, s_work[spad_idx]),
                       S_v * sizeof(float), S_v * sizeof(float),
                       S_v * sizeof(float), 0);

        // Push fetch
        dma_queue_push(dma_q, dma_make_data(s_work[spad_idx], ps_in),
                       S_v * sizeof(float), S_v * sizeof(float),
                       S_v * sizeof(float), S_v);

        ir_prefetch += nth;
        spad_idx ^= 1;
    }

    struct htp_thread_trace * tr = &octx->ctx->trace[ith];

    int curr_spad_idx = 0;
    for (uint32_t ir = gctx->row_start + ith; ir < row_end; ir += nth) {
        dma_queue_pop(dma_q);
        dma_queue_pop(dma_q);

        float * s_work_curr = s_work[curr_spad_idx];

        const uint32_t iv1 = fastmodulo(ir, H, fd_H);
        const uint32_t iv3 = fastdiv(ir, fd_H);

        const uint32_t iq1 = fastmodulo(iv1, q->ne[1], fd_q1);
        const uint32_t ik1 = fastmodulo(iv1, k->ne[1], fd_k1);
        const uint32_t iq3 = fastdiv(iv3, fd_rq3);
        const uint32_t ik3 = fastdiv(iv3, fd_rk3);

        dma_addr_t s_out  = state_out_dma_base + ((uint64_t) iv3 * H + iv1) * S_v * S_v * sizeof(float);
        float * attn_data = dst_base + ((uint64_t) iv3 * n_tokens * H + iv1) * S_v;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);
        for (uint32_t t = 0; t < n_tokens; ++t) {
            // DMACOH[op-flush]: Qwen3.5 GDN op input (q, k, v, g, beta): not in Llama plans; same op-prologue rule (htp_tensor_flush_all) as the Qwen tree
            const float * q_t = (const float *) ((const uint8_t *) (uintptr_t) q->data +
                    (uint64_t) iq3 * q->nb[3] + (uint64_t) t * q->nb[2] + (uint64_t) iq1 * q->nb[1]);
            // DMACOH[op-flush]: Qwen3.5 GDN op input (q, k, v, g, beta): not in Llama plans; same op-prologue rule (htp_tensor_flush_all) as the Qwen tree
            const float * k_t = (const float *) ((const uint8_t *) (uintptr_t) k->data +
                    (uint64_t) ik3 * k->nb[3] + (uint64_t) t * k->nb[2] + (uint64_t) ik1 * k->nb[1]);
            // DMACOH[op-flush]: Qwen3.5 GDN op input (q, k, v, g, beta): not in Llama plans; same op-prologue rule (htp_tensor_flush_all) as the Qwen tree
            const float * v_t = (const float *) ((const uint8_t *) (uintptr_t) v->data +
                    (uint64_t) iv3 * v->nb[3] + (uint64_t) t * v->nb[2] + (uint64_t) iv1 * v->nb[1]);
            // DMACOH[op-flush]: Qwen3.5 GDN op input (q, k, v, g, beta): not in Llama plans; same op-prologue rule (htp_tensor_flush_all) as the Qwen tree
            const float * g_t = (const float *) ((const uint8_t *) (uintptr_t) g->data +
                    (uint64_t) iv3 * g->nb[3] + (uint64_t) t * g->nb[2] + (uint64_t) iv1 * g->nb[1]);
            // DMACOH[op-flush]: Qwen3.5 GDN op input (q, k, v, g, beta): not in Llama plans; same op-prologue rule (htp_tensor_flush_all) as the Qwen tree
            const float beta_val = *(const float *) ((const uint8_t *) (uintptr_t) beta->data +
                    (uint64_t) iv3 * beta->nb[3] + (uint64_t) t * beta->nb[2] + (uint64_t) iv1 * beta->nb[1]);

            if (kparams->kda) {
                gdn_step_kda_f32(s_work_curr, attn_data, q_t, k_t, v_t, g_t, beta_val, scale, S_v);
            } else {
                gdn_step_scalar_f32(s_work_curr, attn_data, q_t, k_t, v_t, g_t, beta_val, scale, S_v);
            }

            if (K > 1) {
                const int64_t target_slot = (int64_t) n_tokens - 1 - (int64_t) t;
                if (target_slot > 0 && target_slot < (int64_t) K) {
                    float * curr_state_o = state_out_base + (uint64_t) target_slot * state_size_per_snap + ((uint64_t) iv3 * H + iv1) * S_v * S_v;
                    hvx_copy_f32_uu((uint8_t *) curr_state_o, (const uint8_t *) s_work_curr, S_v * S_v);
                }
            }

            attn_data += (uint64_t) S_v * H;
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);

        // Push real write-back
        dma_queue_push(dma_q, dma_make_data(s_out, s_work_curr),
                       S_v * sizeof(float), S_v * sizeof(float),
                       S_v * sizeof(float), S_v);

        // Prefetch next block (if any)
        if (ir_prefetch < row_end) {
            const uint32_t piv1 = fastmodulo(ir_prefetch, H, fd_H);
            const uint32_t piv3 = fastdiv(ir_prefetch, fd_H);
            dma_addr_t ps_in = state->data + ((uint64_t) piv3 * state_seq_stride + (uint64_t) piv1 * S_v * S_v) * sizeof(float);

            dma_queue_push(dma_q, dma_make_data(s_work[spad_idx], ps_in),
                           S_v * sizeof(float), S_v * sizeof(float),
                           S_v * sizeof(float), S_v);

            ir_prefetch += nth;
            spad_idx ^= 1;
        }

        curr_spad_idx ^= 1;
    }
    dma_queue_flush(dma_q);
}

static void gated_delta_net_f32_tg_thread(unsigned int nth, unsigned int ith, void * data) {
    struct htp_gdn_context * gctx = (struct htp_gdn_context *) data;
    struct htp_ops_context * octx = gctx->octx;
    const struct htp_gdn_kernel_params * kparams = gctx->kparams;

    const struct htp_tensor * q     = octx->src[0];
    const struct htp_tensor * k     = octx->src[1];
    const struct htp_tensor * v     = octx->src[2];
    const struct htp_tensor * g     = octx->src[3];
    const struct htp_tensor * beta  = octx->src[4];
    const struct htp_tensor * state = octx->src[5];
    const struct htp_tensor * dst   = octx->dst;

    const uint32_t S_v      = kparams->S_v;
    const uint32_t H        = kparams->H;
    const uint32_t n_seqs   = kparams->n_seqs;
    const uint32_t row_end  = gctx->row_start + gctx->nrows;

    if (ith >= gctx->nrows) {
        return;
    }
    const struct md_gdnk gk = md_gdnk_resolve(octx->ctx, md_gdnk_usable(S_v, S_v, kparams->kda));   // kernels.kvl.gdn

    const struct htp_tensor * dst_cache = octx->dsts[1];
    const float scale = kparams->scale;
    float * dst_base  = (float *) (uintptr_t) dst->data;

    dma_queue * dma_q = octx->ctx->dma[ith];
    const struct htp_gdn_vtcm_layout * layout = &gctx->layout;
    float * s_work[2];
    s_work[0] = (float *) (gctx->vtcm_base + layout->bytes_per_thread * ith);
    s_work[1] = s_work[0] + layout->state_aligned / sizeof(float);

    const struct fastdiv_values * fd_H   = &kparams->div_H;
    const struct fastdiv_values * fd_q1  = &kparams->div_q1;
    const struct fastdiv_values * fd_k1  = &kparams->div_k1;
    const struct fastdiv_values * fd_rq3 = &kparams->div_rq3;
    const struct fastdiv_values * fd_rk3 = &kparams->div_rk3;

    const uint32_t state_seq_stride = kparams->state_seq_stride;
    const dma_addr_t state_out_dma_base = dst_cache ? dst_cache->data : (dst->data + S_v * H * n_seqs * sizeof(float));

    uint32_t ir_prefetch = gctx->row_start + ith;
    int spad_idx = 0;

    // Prefetch preamble (up to 2 steps)
    for (int step = 0; step < 2 && ir_prefetch < row_end; step++) {
        const uint32_t piv1 = fastmodulo(ir_prefetch, H, fd_H);
        const uint32_t piv3 = fastdiv(ir_prefetch, fd_H);
        dma_addr_t ps_in  = state->data + ((uint64_t) piv3 * state_seq_stride + (uint64_t) piv1 * S_v * S_v) * sizeof(float);
        dma_addr_t ps_out = state_out_dma_base + ((uint64_t) piv3 * H + piv1) * S_v * S_v * sizeof(float);

        // Push dummy write-back
        dma_queue_push(dma_q, dma_make_data(ps_out, s_work[spad_idx]),
                       S_v * sizeof(float), S_v * sizeof(float),
                       S_v * sizeof(float), 0);

        // Push fetch
        dma_queue_push(dma_q, dma_make_data(s_work[spad_idx], ps_in),
                       S_v * sizeof(float), S_v * sizeof(float),
                       S_v * sizeof(float), S_v);

        ir_prefetch += nth;
        spad_idx ^= 1;
    }

    struct htp_thread_trace * tr = &octx->ctx->trace[ith];

    int curr_spad_idx = 0;
    for (uint32_t ir = gctx->row_start + ith; ir < row_end; ir += nth) {
        dma_queue_pop(dma_q);
        dma_queue_pop(dma_q);

        float * s_work_curr = s_work[curr_spad_idx];

        const uint32_t iv1 = fastmodulo(ir, H, fd_H);
        const uint32_t iv3 = fastdiv(ir, fd_H);

        const uint32_t iq1 = fastmodulo(iv1, q->ne[1], fd_q1);
        const uint32_t ik1 = fastmodulo(iv1, k->ne[1], fd_k1);
        const uint32_t iq3 = fastdiv(iv3, fd_rq3);
        const uint32_t ik3 = fastdiv(iv3, fd_rk3);

        dma_addr_t s_out  = state_out_dma_base + ((uint64_t) iv3 * H + iv1) * S_v * S_v * sizeof(float);
        float * attn_data = dst_base + ((uint64_t) iv3 * H + iv1) * S_v;

        // DMACOH[op-flush]: Qwen3.5 GDN op input (q, k, v, g, beta): not in Llama plans; same op-prologue rule (htp_tensor_flush_all) as the Qwen tree
        const float * q_t = (const float *) ((const uint8_t *) (uintptr_t) q->data +
                (uint64_t) iq3 * q->nb[3] + (uint64_t) iq1 * q->nb[1]);
        // DMACOH[op-flush]: Qwen3.5 GDN op input (q, k, v, g, beta): not in Llama plans; same op-prologue rule (htp_tensor_flush_all) as the Qwen tree
        const float * k_t = (const float *) ((const uint8_t *) (uintptr_t) k->data +
                (uint64_t) ik3 * k->nb[3] + (uint64_t) ik1 * k->nb[1]);
        // DMACOH[op-flush]: Qwen3.5 GDN op input (q, k, v, g, beta): not in Llama plans; same op-prologue rule (htp_tensor_flush_all) as the Qwen tree
        const float * v_t = (const float *) ((const uint8_t *) (uintptr_t) v->data +
                (uint64_t) iv3 * v->nb[3] + (uint64_t) iv1 * v->nb[1]);
        // DMACOH[op-flush]: Qwen3.5 GDN op input (q, k, v, g, beta): not in Llama plans; same op-prologue rule (htp_tensor_flush_all) as the Qwen tree
        const float * g_t = (const float *) ((const uint8_t *) (uintptr_t) g->data +
                (uint64_t) iv3 * g->nb[3] + (uint64_t) iv1 * g->nb[1]);
        // DMACOH[op-flush]: Qwen3.5 GDN op input (q, k, v, g, beta): not in Llama plans; same op-prologue rule (htp_tensor_flush_all) as the Qwen tree
        const float beta_val = *(const float *) ((const uint8_t *) (uintptr_t) beta->data +
                (uint64_t) iv3 * beta->nb[3] + (uint64_t) iv1 * beta->nb[1]);

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);
        if (kparams->kda) {
            gdn_step_kda_f32(s_work_curr, attn_data, q_t, k_t, v_t, g_t, beta_val, scale, S_v);
        } else {
            md_gdn_step(&gk, s_work_curr, attn_data, q_t, k_t, v_t, g_t, beta_val, scale, S_v, S_v);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) ir);

        // Push real write-back
        dma_queue_push(dma_q, dma_make_data(s_out, s_work_curr),
                       S_v * sizeof(float), S_v * sizeof(float),
                       S_v * sizeof(float), S_v);

        // Prefetch next block (if any)
        if (ir_prefetch < row_end) {
            const uint32_t piv1 = fastmodulo(ir_prefetch, H, fd_H);
            const uint32_t piv3 = fastdiv(ir_prefetch, fd_H);
            dma_addr_t ps_in = state->data + ((uint64_t) piv3 * state_seq_stride + (uint64_t) piv1 * S_v * S_v) * sizeof(float);

            dma_queue_push(dma_q, dma_make_data(s_work[spad_idx], ps_in),
                           S_v * sizeof(float), S_v * sizeof(float),
                           S_v * sizeof(float), S_v);

            ir_prefetch += nth;
            spad_idx ^= 1;
        }

        curr_spad_idx ^= 1;
    }
    dma_queue_flush(dma_q);
}

// memdec (kparams->n_heads_batch = NS > 1 on the HVX recurrent kernel, one token, scalar gate): decode with
// each head split into NS row ranges (S_v / NS rows, a multiple of 8), H * n_seqs * NS work items over the threads:
// 16 heads on 5 threads take 4 rounds of whole heads, 64 quarter heads take 13 rounds of a quarter (3.25 heads).
static void gated_delta_net_f32_tg_rows_thread(unsigned int nth, unsigned int ith, void * data) {
    struct htp_gdn_context * gctx = (struct htp_gdn_context *) data;
    struct htp_ops_context * octx = gctx->octx;
    const struct htp_gdn_kernel_params * kparams = gctx->kparams;

    const struct htp_tensor * q     = octx->src[0];
    const struct htp_tensor * k     = octx->src[1];
    const struct htp_tensor * v     = octx->src[2];
    const struct htp_tensor * g     = octx->src[3];
    const struct htp_tensor * beta  = octx->src[4];
    const struct htp_tensor * state = octx->src[5];
    const struct htp_tensor * dst   = octx->dst;

    const uint32_t S_v = kparams->S_v;
    const uint32_t H   = kparams->H;
    const uint32_t NS  = kparams->n_heads_batch;
    const uint32_t RR  = S_v / NS;                       // rows per item
    const struct md_gdnk gk = md_gdnk_resolve(octx->ctx, md_gdnk_usable(S_v, RR, kparams->kda));   // kernels.kvl.gdn
    const uint32_t n_items = gctx->nrows * NS;            // gctx rows = heads (row_start = 0)

    const struct htp_tensor * dst_cache = octx->dsts[1];
    const float scale = kparams->scale;
    float * dst_base  = (float *) (uintptr_t) dst->data;

    dma_queue * dma_q = octx->ctx->dma[ith];
    float * s_work[2];
    s_work[0] = (float *) (gctx->vtcm_base + (size_t) 2 * RR * S_v * sizeof(float) * ith);
    s_work[1] = s_work[0] + RR * S_v;

    const struct fastdiv_values * fd_H   = &kparams->div_H;
    const struct fastdiv_values * fd_q1  = &kparams->div_q1;
    const struct fastdiv_values * fd_k1  = &kparams->div_k1;
    const struct fastdiv_values * fd_rq3 = &kparams->div_rq3;
    const struct fastdiv_values * fd_rk3 = &kparams->div_rk3;

    const uint32_t state_seq_stride = kparams->state_seq_stride;
    const dma_addr_t state_out_dma_base = dst_cache ? dst_cache->data : (dst->data + S_v * H * kparams->n_seqs * sizeof(float));
    const size_t rbytes = (size_t) RR * S_v * sizeof(float);

#define GDN_ROWS_ITEM(it, ir, r0) const uint32_t ir = gctx->row_start + (it) / NS; const uint32_t r0 = ((it) % NS) * RR
    uint32_t it_pf = ith;
    int spad_idx = 0;
    for (int step = 0; step < 2 && it_pf < n_items; step++) {
        GDN_ROWS_ITEM(it_pf, pir, pr0);
        const uint32_t piv1 = fastmodulo(pir, H, fd_H);
        const uint32_t piv3 = fastdiv(pir, fd_H);
        dma_addr_t ps_in = state->data + ((uint64_t) piv3 * state_seq_stride + (uint64_t) piv1 * S_v * S_v + (uint64_t) pr0 * S_v) * sizeof(float);
        dma_queue_push(dma_q, dma_make_data(state_out_dma_base, s_work[spad_idx]), rbytes, rbytes, rbytes, 0);   // dummy write-back
        dma_queue_push(dma_q, dma_make_data(s_work[spad_idx], ps_in), rbytes, rbytes, rbytes, 1);
        it_pf += nth;
        spad_idx ^= 1;
    }

    int curr = 0;
    for (uint32_t it = ith; it < n_items; it += nth) {
        dma_queue_pop(dma_q);
        dma_queue_pop(dma_q);

        GDN_ROWS_ITEM(it, ir, r0);
        float * sw = s_work[curr];
        const uint32_t iv1 = fastmodulo(ir, H, fd_H);
        const uint32_t iv3 = fastdiv(ir, fd_H);
        const uint32_t iq1 = fastmodulo(iv1, q->ne[1], fd_q1);
        const uint32_t ik1 = fastmodulo(iv1, k->ne[1], fd_k1);
        const uint32_t iq3 = fastdiv(iv3, fd_rq3);
        const uint32_t ik3 = fastdiv(iv3, fd_rk3);

        dma_addr_t s_out  = state_out_dma_base + (((uint64_t) iv3 * H + iv1) * S_v * S_v + (uint64_t) r0 * S_v) * sizeof(float);
        float * attn_data = dst_base + ((uint64_t) iv3 * H + iv1) * S_v + r0;

        // DMACOH[op-flush]: Qwen3.5 GDN op input (q, k, v, g, beta): not in Llama plans; same op-prologue rule (htp_tensor_flush_all) as the Qwen tree
        const float * q_t = (const float *) ((const uint8_t *) (uintptr_t) q->data + (uint64_t) iq3 * q->nb[3] + (uint64_t) iq1 * q->nb[1]);
        // DMACOH[op-flush]: Qwen3.5 GDN op input (q, k, v, g, beta): not in Llama plans; same op-prologue rule (htp_tensor_flush_all) as the Qwen tree
        const float * k_t = (const float *) ((const uint8_t *) (uintptr_t) k->data + (uint64_t) ik3 * k->nb[3] + (uint64_t) ik1 * k->nb[1]);
        // DMACOH[op-flush]: Qwen3.5 GDN op input (q, k, v, g, beta): not in Llama plans; same op-prologue rule (htp_tensor_flush_all) as the Qwen tree
        const float * v_t = (const float *) ((const uint8_t *) (uintptr_t) v->data + (uint64_t) iv3 * v->nb[3] + (uint64_t) iv1 * v->nb[1]) + r0;
        // DMACOH[op-flush]: Qwen3.5 GDN op input (q, k, v, g, beta): not in Llama plans; same op-prologue rule (htp_tensor_flush_all) as the Qwen tree
        const float * g_t = (const float *) ((const uint8_t *) (uintptr_t) g->data + (uint64_t) iv3 * g->nb[3] + (uint64_t) iv1 * g->nb[1]);
        // DMACOH[op-flush]: Qwen3.5 GDN op input (q, k, v, g, beta): not in Llama plans; same op-prologue rule (htp_tensor_flush_all) as the Qwen tree
        const float beta_val = *(const float *) ((const uint8_t *) (uintptr_t) beta->data + (uint64_t) iv3 * beta->nb[3] + (uint64_t) iv1 * beta->nb[1]);

        md_gdn_step(&gk, sw, attn_data, q_t, k_t, v_t, g_t, beta_val, scale, S_v, RR);

        dma_queue_push(dma_q, dma_make_data(s_out, sw), rbytes, rbytes, rbytes, 1);

        if (it_pf < n_items) {
            GDN_ROWS_ITEM(it_pf, pir, pr0);
            const uint32_t piv1 = fastmodulo(pir, H, fd_H);
            const uint32_t piv3 = fastdiv(pir, fd_H);
            dma_addr_t ps_in = state->data + ((uint64_t) piv3 * state_seq_stride + (uint64_t) piv1 * S_v * S_v + (uint64_t) pr0 * S_v) * sizeof(float);
            dma_queue_push(dma_q, dma_make_data(s_work[spad_idx], ps_in), rbytes, rbytes, rbytes, 1);
            it_pf += nth;
            spad_idx ^= 1;
        }
        curr ^= 1;
    }
#undef GDN_ROWS_ITEM
    dma_queue_flush(dma_q);
}

// memdec (HTP_F2_GDNREC): row-split decode (same items and per-row arithmetic as gated_delta_net_f32_tg_rows_thread)
// on the delta state that the DMA agent streamed into its VTCM ring: record h = head h of the source state row (S_v x S_v F32).
// Each item (head, row range) is updated in place in the record, its rows are DMA-ed to the destination row on the thread's own
// chain, and when the write-backs of all NS items of a head have completed the record goes back to the agent (release in order
// is the agent's job). Bit-identical to the rows thread: the same routine on the same bytes.
struct md_gdnrec_ctx {
    struct htp_gdn_context * g;
    struct md_pf_plan *      plan;
    uint32_t                 rk0;        // global record index of head 0
    atomic_uint              cnt[64];    // finished items per head
    atomic_uint              err;
    bool                     agwb;       // Q35WB (HTP_IDLE_AGWB): write-backs by the agent
    bool                     gc_on;      // MDGDNCHK
    uint32_t                 gc_step;
    uint32_t *               gc_rec;     // this op's record (NULL when the batch's records are full)
    uint64_t                 gc_src;     // DDR address of head 0's source row
};

// Q35IDLE: the oldest descriptor of the queue has completed (non-blocking; the caller polled the engine)
static inline bool md_dmaq_head_done(dma_queue * q) {
    dma_ring * r = q->ring0;
    return r->push_idx != r->pop_idx && ((volatile dma_descriptor_2d *) &r->desc[r->pop_idx])->done;
}

struct gc_ent gc_tab[GC_SLOTS];
uint32_t gc_cnt[12];
uint32_t gc_nlog;
uint32_t gc_rec[GC_REC_MAX][GC_REC_W];
uint32_t gc_rec_n;
static void gc_log(uint32_t kind, uint32_t layer, uint32_t step, uint32_t head, uint32_t s, uint32_t a, uint32_t b, uint32_t c) {
    const uint32_t word = (kind << 28) | ((step & 0xffff) << 12) | ((head & 63) << 6) | (s & 15);
    uint32_t z = 0;
    atomic_compare_exchange_strong((_Atomic uint32_t *) &gc_cnt[6], &z, word);
    if (atomic_fetch_add((_Atomic uint32_t *) &gc_nlog, 1) < 48)
        FARF(ERROR, "MDGDNCHK %s layer %u step %u head %u sample %u: %08x %08x %08x", kind == 1 ? "R!=D" : kind == 2 ? "W!=D" : "R!=W(no D)", layer, step, head, s, a, b, c);
}
static inline void md_gdnrec_done(struct md_gdnrec_ctx * c, struct md_pf_state * pf, uint32_t h, uint32_t NS) {
    if (atomic_fetch_add_explicit(&c->cnt[h], 1, memory_order_acq_rel) + 1 == NS) {
        md_pf_release_tile(pf, c->rk0 + h);
        atomic_fetch_add_explicit(&c->plan->consumed, 1, memory_order_acq_rel);
    }
}

MD_HOTZ
static void gated_delta_net_f32_tg_rec_thread(unsigned int nth, unsigned int ith, void * data) {
    struct md_gdnrec_ctx *   c    = (struct md_gdnrec_ctx *) data;
    struct htp_gdn_context * gctx = c->g;
    struct htp_ops_context * octx = gctx->octx;
    const struct htp_gdn_kernel_params * kparams = gctx->kparams;
    struct md_pf_state * pf = octx->ctx->pf;

    const struct htp_tensor * q    = octx->src[0];
    const struct htp_tensor * k    = octx->src[1];
    const struct htp_tensor * v    = octx->src[2];
    const struct htp_tensor * g    = octx->src[3];
    const struct htp_tensor * beta = octx->src[4];
    const struct htp_tensor * dst  = octx->dst;

    const uint32_t S_v = kparams->S_v;
    const uint32_t H   = kparams->H;
    const uint32_t NS  = kparams->n_heads_batch;
    const uint32_t RR  = S_v / NS;
    const struct md_gdnk gk = md_gdnk_resolve(octx->ctx, md_gdnk_usable(S_v, RR, kparams->kda));   // kernels.kvl.gdn
    const uint32_t n_items = gctx->nrows * NS;

    const struct htp_tensor * dst_cache = octx->dsts[1];
    const float scale = kparams->scale;
    float * dst_base  = (float *) (uintptr_t) dst->data;
    dma_queue * dma_q = octx->ctx->dma[ith];

    const struct fastdiv_values * fd_H   = &kparams->div_H;
    const struct fastdiv_values * fd_q1  = &kparams->div_q1;
    const struct fastdiv_values * fd_k1  = &kparams->div_k1;
    const struct fastdiv_values * fd_rq3 = &kparams->div_rq3;
    const struct fastdiv_values * fd_rk3 = &kparams->div_rk3;

    const dma_addr_t state_out_dma_base = dst_cache ? dst_cache->data : (dst->data + S_v * H * kparams->n_seqs * sizeof(float));
    const size_t rbytes = (size_t) RR * S_v * sizeof(float);

    struct htp_thread_trace * tr = &octx->ctx->trace[ith];
    int32_t pend = -1;
    const bool gcon = c->gc_on && S_v == 128;   // MDGDNCHK
    const uint32_t rbytes_h = S_v * S_v * sizeof(float), gc_layer = c->plan->tile_base, gc_step = c->gc_step;
    const uint64_t gc_dst = (uint64_t) state_out_dma_base, gc_src = c->gc_src;
    const bool lazy = (octx->ctx->md_idle & HTP_IDLE_GDNLAZY) && (n_items + nth - 1) / nth <= 64;   // Q35IDLE
    const bool agwb = c->agwb;   // Q35WB
    uint8_t pq[64]; uint32_t pq_h = 0, pq_n = 0;   // heads of the write-backs in flight (items of this thread, oldest first)
    if (octx->ctx->md_idle & HTP_IDLE_GDNPF) {   // Q35IDLE GDNPF: q / k / v rows of this thread's items (flushed by the prologue)
        for (uint32_t it = ith; it < n_items; it += nth) {
            const uint32_t ir = gctx->row_start + it / NS, r0 = (it % NS) * RR;
            const uint32_t iv1 = fastmodulo(ir, H, fd_H), iv3 = fastdiv(ir, fd_H);
            const uint32_t iq1 = fastmodulo(iv1, q->ne[1], fd_q1), ik1 = fastmodulo(iv1, k->ne[1], fd_k1);
            const uint32_t iq3 = fastdiv(iv3, fd_rq3), ik3 = fastdiv(iv3, fd_rk3);
            // DMACOH[op-flush]: Qwen3.5 GDN op input (q, k, v, g, beta): not in Llama plans; same op-prologue rule (htp_tensor_flush_all) as the Qwen tree
            hex_l2fetch((const uint8_t *) (uintptr_t) q->data + (uint64_t) iq3 * q->nb[3] + (uint64_t) iq1 * q->nb[1], S_v * 4, S_v * 4, 1);
            // DMACOH[op-flush]: Qwen3.5 GDN op input (q, k, v, g, beta): not in Llama plans; same op-prologue rule (htp_tensor_flush_all) as the Qwen tree
            hex_l2fetch((const uint8_t *) (uintptr_t) k->data + (uint64_t) ik3 * k->nb[3] + (uint64_t) ik1 * k->nb[1], S_v * 4, S_v * 4, 1);
            // DMACOH[op-flush]: Qwen3.5 GDN op input (q, k, v, g, beta): not in Llama plans; same op-prologue rule (htp_tensor_flush_all) as the Qwen tree
            hex_l2fetch((const uint8_t *) (uintptr_t) v->data + (uint64_t) iv3 * v->nb[3] + (uint64_t) iv1 * v->nb[1] + r0 * 4, RR * 4, RR * 4, 1);
        }
    }
    for (uint32_t it = ith; it < n_items; it += nth) {
        const uint32_t ir = gctx->row_start + it / NS;
        const uint32_t r0 = (it % NS) * RR;
        htp_trace_event_start(tr, HTP_TRACE_EVT_MD_KV, (uint16_t) it);   // wait for the record (trace only)
        uint8_t * rec = md_pf_wait_tile(pf, c->rk0 + ir);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_MD_KV, (uint16_t) it);
        if (!rec) { atomic_store(&c->err, 1); break; }   // agent error (reported by md_pf_fail): results are not used
        float * sw = (float *) rec + (size_t) r0 * S_v;
        if (gcon) {   // MDGDNCHK R: the record as read at this step, before the kernel touches it
            const uint64_t ksrc = gc_src + (uint64_t) ir * rbytes_h;
            struct gc_ent * e = gc_find(ksrc, 0);
            for (uint32_t s = r0 / 8; s < (r0 + RR) / 8 && s < GC_NS; s++) {
                const uint32_t r = gc_sum((const uint8_t *) rec + (size_t) s * 4096);
                if (!e) { atomic_fetch_add((_Atomic uint32_t *) &gc_cnt[5], 1); continue; }
                const uint32_t dvm = atomic_load_explicit(&e->dv, memory_order_acquire), wvm = atomic_load_explicit(&e->wv, memory_order_acquire);
                if (dvm >> s & 1) { atomic_fetch_add((_Atomic uint32_t *) &gc_cnt[0], 1); if (r != e->d[s]) { atomic_fetch_add((_Atomic uint32_t *) &gc_cnt[1], 1); gc_log(1, e->layer, e->step, ir, s, e->w[s], e->d[s], r); } }
                else if (wvm >> s & 1) { if (r != e->w[s]) { atomic_fetch_add((_Atomic uint32_t *) &gc_cnt[3], 1); gc_log(3, e->layer, e->step, ir, s, e->w[s], 0, r); } }
                else atomic_fetch_add((_Atomic uint32_t *) &gc_cnt[5], 1);
            }
        }

        const uint32_t iv1 = fastmodulo(ir, H, fd_H);
        const uint32_t iv3 = fastdiv(ir, fd_H);
        const uint32_t iq1 = fastmodulo(iv1, q->ne[1], fd_q1);
        const uint32_t ik1 = fastmodulo(iv1, k->ne[1], fd_k1);
        const uint32_t iq3 = fastdiv(iv3, fd_rq3);
        const uint32_t ik3 = fastdiv(iv3, fd_rk3);

        dma_addr_t s_out  = state_out_dma_base + (((uint64_t) iv3 * H + iv1) * S_v * S_v + (uint64_t) r0 * S_v) * sizeof(float);
        float * attn_data = dst_base + ((uint64_t) iv3 * H + iv1) * S_v + r0;

        // DMACOH[op-flush]: Qwen3.5 GDN op input (q, k, v, g, beta): not in Llama plans; same op-prologue rule (htp_tensor_flush_all) as the Qwen tree
        const float * q_t = (const float *) ((const uint8_t *) (uintptr_t) q->data + (uint64_t) iq3 * q->nb[3] + (uint64_t) iq1 * q->nb[1]);
        // DMACOH[op-flush]: Qwen3.5 GDN op input (q, k, v, g, beta): not in Llama plans; same op-prologue rule (htp_tensor_flush_all) as the Qwen tree
        const float * k_t = (const float *) ((const uint8_t *) (uintptr_t) k->data + (uint64_t) ik3 * k->nb[3] + (uint64_t) ik1 * k->nb[1]);
        // DMACOH[op-flush]: Qwen3.5 GDN op input (q, k, v, g, beta): not in Llama plans; same op-prologue rule (htp_tensor_flush_all) as the Qwen tree
        const float * v_t = (const float *) ((const uint8_t *) (uintptr_t) v->data + (uint64_t) iv3 * v->nb[3] + (uint64_t) iv1 * v->nb[1]) + r0;
        // DMACOH[op-flush]: Qwen3.5 GDN op input (q, k, v, g, beta): not in Llama plans; same op-prologue rule (htp_tensor_flush_all) as the Qwen tree
        const float * g_t = (const float *) ((const uint8_t *) (uintptr_t) g->data + (uint64_t) iv3 * g->nb[3] + (uint64_t) iv1 * g->nb[1]);
        // DMACOH[op-flush]: Qwen3.5 GDN op input (q, k, v, g, beta): not in Llama plans; same op-prologue rule (htp_tensor_flush_all) as the Qwen tree
        const float beta_val = *(const float *) ((const uint8_t *) (uintptr_t) beta->data + (uint64_t) iv3 * beta->nb[3] + (uint64_t) iv1 * beta->nb[1]);

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) it);
        md_gdn_step(&gk, sw, attn_data, q_t, k_t, v_t, g_t, beta_val, scale, S_v, RR);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, (uint16_t) it);
        if (gcon) {   // MDGDNCHK W: the record as computed, before the write-back (our stores are visible to ourselves)
            asm volatile ("syncht" : : : "memory");
            struct gc_ent * e = gc_find(gc_dst + (uint64_t) ir * rbytes_h, 1);
            if (e) for (uint32_t s = r0 / 8; s < (r0 + RR) / 8 && s < GC_NS; s++) {
                e->w[s] = gc_sum((const uint8_t *) rec + (size_t) s * 4096);
                e->layer = gc_layer; e->step = gc_step;
                if (c->gc_rec) atomic_fetch_add((_Atomic uint32_t *) &c->gc_rec[7 + (ir >> 3 & 3)], e->w[s]);
                atomic_fetch_and_explicit(&e->dv, ~(1u << s), memory_order_acq_rel);
                atomic_fetch_or_explicit(&e->wv, 1u << s, memory_order_release);
            }
        }

        if (agwb) {
            // Q35WB (HTP_IDLE_AGWB): the agent writes the head back once all its items are computed (our HVX stores to the
            // record must be complete before its DMA reads them)
            hex_vtcm_dma_fence();   // VA / item 2: record stores (HVX, ring VTCM) executed and complete before the agent's write-back UDMA
            if (atomic_fetch_add_explicit(&c->cnt[ir], 1, memory_order_acq_rel) + 1 == NS) {
                atomic_fetch_add_explicit(&c->plan->consumed, 1, memory_order_acq_rel);
                atomic_fetch_or_explicit(&pf->wb_ready, 1u << ir, memory_order_release);
            }
            continue;
        }
        dma_queue_push(dma_q, dma_make_data(s_out, sw), rbytes, rbytes, rbytes, 1);
        if (lazy) {
            // Q35IDLE (HTP_IDLE_GDNLAZY): retire only the write-backs that have already completed (no wait); their heads are
            // released when the last item of the head is retired (the agent gets the space a little later, nothing waits)
            pq[pq_n++] = (uint8_t) ir;
            dmpoll();
            while (pq_h < pq_n && md_dmaq_head_done(dma_q)) { dma_queue_pop(dma_q); md_gdnrec_done(c, pf, pq[pq_h++], NS); }
            continue;
        }
        if (pend >= 0) { dma_queue_pop(dma_q); md_gdnrec_done(c, pf, (uint32_t) pend, NS); }
        pend = (int32_t) ir;
    }
    if (lazy) { while (pq_h < pq_n) { dma_queue_pop(dma_q); md_gdnrec_done(c, pf, pq[pq_h++], NS); } return; }
    if (pend >= 0) { dma_queue_pop(dma_q); md_gdnrec_done(c, pf, (uint32_t) pend, NS); }
}

// Qwen3.5 schedule (md-q35.c): the head records of the delta state arrive in the ring by the agent's DMAs; the worker programs name the records (one whole head per
// item), wait for their DMA, signal their release; the agent writes the updated records back to the next state slot. Same per-row routine as the rec thread above (rows are
// independent: a whole head is the same arithmetic as the row halves of the row-split items).
// ---------------------------------------------------------------------------------------------------------------------------------------------------------------
// checked HVX compute test (plan diag.hvx_test): the GDN decode kernel (gdn_step_scalar_rows_f32, S_v = 128, 8-row groups) runs on a private state in VTCM with fixed inputs, no DMA, no ring, no agent protocol;
// the state is restored from a pristine DDR copy before every iteration and the result (128 outputs + 16384 state words) is compared with the result of the first iteration of the same thread (taken cool) and,
// across threads, with thread 0. Arms: n_active compute threads at a duty cycle for a duration, so that heat (duty) and layout (threads) can be varied separately. A mismatch counts the iteration.
struct md_hvt_cfg {
    uint32_t n_active, duty_pct; uint64_t dur_ticks; uint8_t * vtcm; uint8_t * ddr[8];
    uint32_t ref_a[8], ref_s[8]; float ref_out[8][128];
    uint64_t it[8], mm[8], mm_out_words[8], mm_state_words[8], first_it[8]; uint64_t cyc0, cyc1, q0, q1;
    uint32_t cmp;                           // A/B arm (plan diag.hvx_test with kernels.kvl.gdn): per iteration the default kernel and the selected variant (kfn) each run HVT_K times
    kvl_gdn_fn kfn;
    uint64_t cyc_old[8], cyc_new[8];        // on a fresh copy of the same state; their outputs and states are compared every iteration; kernel cycles (the copies and hashes not included)
};
#define HVT_K 4
static struct md_hvt_cfg md_hvt;
volatile uint32_t md_hvt_on;
static uint32_t hvt_hash(const void * p, size_t n, uint32_t * x2) {   // HVX sum and xor of all words (position blind, enough to detect a changed word)
    const HVX_UVector * v = (const HVX_UVector *) p;
    HVX_Vector a = Q6_V_vzero(), b = Q6_V_vzero();
    for (size_t k = 0; k < n / 128; k++) { const HVX_Vector x = v[k]; a = Q6_Vw_vadd_VwVw(a, x); b = Q6_V_vxor_VV(Q6_Vw_vadd_VwVw(b, b), x); }
    HVX_Vector t[2] __attribute__((aligned(128))); t[0] = a; t[1] = b;
    asm volatile("syncht" ::: "memory");
    uint32_t sa = 0, sb = 0; const uint32_t * w = (const uint32_t *) t;
    for (uint32_t i = 0; i < 32; i++) { sa = (sa << 3 | sa >> 29) + w[i]; sb = (sb << 5 | sb >> 27) ^ w[32 + i]; }
    *x2 = sb; return sa;
}
static void hvt_job(unsigned int nth, unsigned int ith, void * data) {
    (void) nth; (void) data;
    struct md_hvt_cfg * c = &md_hvt;
    if (ith >= c->n_active) return;
    uint8_t * base = c->vtcm + (size_t) ith * (128u << 10);
    float * s = (float *) base, * q = (float *) (base + 65536), * k = q + 128, * v = k + 128, * g = v + 128, * out = g + 128;
    const uint8_t * pr = c->ddr[ith];
    const uint64_t qt0 = HAP_perf_get_qtimer_count();
    if (ith == 0) { c->cyc0 = hex_get_cycles(); c->q0 = qt0; }
    c->it[ith] = c->mm[ith] = c->mm_out_words[ith] = c->mm_state_words[ith] = 0; c->first_it[ith] = 0; c->cyc_old[ith] = c->cyc_new[ith] = 0;
    uint64_t burst_end = qt0 + 19200;   // 1 ms bursts
    for (uint64_t it = 0; ; it++) {
        if ((it & 63u) == 0) {
            const uint64_t now = HAP_perf_get_qtimer_count();
            if (now - qt0 >= c->dur_ticks) break;
            if (c->duty_pct < 100 && now >= burst_end) {   // idle gap: duty = busy / (busy + idle)
                const uint64_t gap = 19200ull * (100 - c->duty_pct) / c->duty_pct;
                const uint64_t until = now + gap;
                while (HAP_perf_get_qtimer_count() < until) hex_pause();
                burst_end = HAP_perf_get_qtimer_count() + 19200;
            }
        }
        if (c->cmp) {   // default, then the variant, each HVT_K calls on a fresh copy; any difference counts the iteration (mm_out_words: words of the outputs that differ; a class-E variant differs by design)
            memcpy(base, pr, 65536 + 5 * 512);
            asm volatile("syncht" ::: "memory");
            const uint64_t t0 = hex_get_cycles();
            for (uint32_t r = 0; r < HVT_K; r++) gdn_step_scalar_rows_f32(s, out, q, k, v, g, 0.5f, 0.0883883476f, 128, 128);
            const uint64_t t1 = hex_get_cycles();
            float out_old[128] __attribute__((aligned(128)));
            memcpy(out_old, out, 512);
            uint32_t xo0, xs0; const uint32_t ha0 = hvt_hash(out, 512, &xo0), hs0 = hvt_hash(s, 65536, &xs0);
            memcpy(base, pr, 65536 + 5 * 512);
            asm volatile("syncht" ::: "memory");
            const uint64_t t2 = hex_get_cycles();
            for (uint32_t r = 0; r < HVT_K; r++) c->kfn(s, out, q, k, v, g, 0.5f, 0.0883883476f, 128);   // the kernels.kvl.gdn variant (state at VTCM base + 128 KiB x ith: aligned)
            const uint64_t t3 = hex_get_cycles();
            c->cyc_old[ith] += t1 - t0; c->cyc_new[ith] += t3 - t2;
            uint32_t xo1, xs1; const uint32_t ha1 = hvt_hash(out, 512, &xo1), hs1 = hvt_hash(s, 65536, &xs1);
            if ((ha0 ^ xo0) != (ha1 ^ xo1) || (hs0 ^ xs0) != (hs1 ^ xs1)) {
                c->mm[ith]++; if (!c->first_it[ith]) c->first_it[ith] = it + 1;
                for (uint32_t i = 0; i < 128; i++) if (out[i] != out_old[i]) c->mm_out_words[ith]++;
                if ((hs0 ^ xs0) != (hs1 ^ xs1)) c->mm_state_words[ith]++;
            }
            if (it == 0) { c->ref_a[ith] = ha1 ^ xo1; c->ref_s[ith] = hs1 ^ xs1; }
            else if ((ha1 ^ xo1) != c->ref_a[ith] || (hs1 ^ xs1) != c->ref_s[ith]) c->mm[ith]++;   // the variant's result changed against its first iteration
            c->it[ith] = it + 1;
            continue;
        }
        memcpy(base, pr, 65536 + 5 * 512);
        asm volatile("syncht" ::: "memory");
        gdn_step_scalar_rows_f32(s, out, q, k, v, g, 0.5f, 0.0883883476f, 128, 128);
        uint32_t xo, xs; const uint32_t ha = hvt_hash(out, 512, &xo), hs = hvt_hash(s, 65536, &xs);
        if (it == 0) { c->ref_a[ith] = ha ^ xo; c->ref_s[ith] = hs ^ xs; memcpy(c->ref_out[ith], out, 512); }
        else if ((ha ^ xo) != c->ref_a[ith] || (hs ^ xs) != c->ref_s[ith]) {
            c->mm[ith]++; if (!c->first_it[ith]) c->first_it[ith] = it;
            for (uint32_t i = 0; i < 128; i++) if (out[i] != c->ref_out[ith][i]) c->mm_out_words[ith]++;
            if ((hs ^ xs) != c->ref_s[ith]) c->mm_state_words[ith]++;   // state words counted as iterations with a changed state (full word compare would need the reference state)
        }
        c->it[ith] = it + 1;
    }
    if (ith == 0) { c->cyc1 = hex_get_cycles(); c->q1 = HAP_perf_get_qtimer_count(); }
}
// returns 0 on success; out[]: n_active, duty, seconds*10, iterations (thousands), mismatching iterations, mismatching output words, iterations with a changed state, clock MHz*10 (core cycles per qtimer us)
uint32_t md_gdn_hvt_arm(struct htp_context * ctx, uint8_t * vtcm, uint32_t n_active, uint32_t duty_pct, uint32_t ms, uint32_t out[8]) {
    struct md_hvt_cfg * c = &md_hvt;
    static bool init = false;
    if (!init) {
        for (uint32_t t = 0; t < 8; t++) {
            c->ddr[t] = (uint8_t *) memalign(128, 65536 + 5 * 512);
            if (!c->ddr[t]) return 1;
            uint32_t r = 0x9e3779b9u + t * 0u;
            float * f = (float *) c->ddr[t];
            for (uint32_t i = 0; i < (65536 + 5 * 512) / 4; i++) { r ^= r << 13; r ^= r >> 17; r ^= r << 5; f[i] = ((float) (r & 0xffffu) / 65536.0f - 0.5f) * 0.2f; }
            for (uint32_t i = 0; i < 128; i++) { ((float *) (c->ddr[t] + 65536 + 3 * 512))[i] = -0.02f - 0.001f * (i & 7); }   // g: decay in (0, 1) after exp
        }
        qurt_mem_cache_clean(0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
        init = true;
    }
    c->n_active = n_active; c->duty_pct = duty_pct; c->dur_ticks = 19200ull * ms; c->vtcm = vtcm;
    c->cmp = ctx->md_kvl[KVL_GDN];   // kernels.kvl.gdn turns the arms into the A/B comparison default vs variant (S_v 128, 128 rows, aligned state)
    c->kfn = c->cmp ? (kvl_gdn_fn) kvl_sel_req((uint8_t) c->cmp, 0, 1) : NULL;
    if (c->cmp && !c->kfn) return 2;   // unresolved (kvl_bad recorded: the batch ends with failure 48)
    md_hvt_on = 1;
    work_queue_run(ctx->work_queue, hvt_job, NULL, MD_SS_NW);
    md_hvt_on = 0;
    uint64_t it = 0, mm = 0, mo = 0, ms_ = 0;
    for (uint32_t t = 0; t < n_active; t++) { it += c->it[t]; mm += c->mm[t]; mo += c->mm_out_words[t]; ms_ += c->mm_state_words[t]; if (t && (c->ref_a[t] != c->ref_a[0] || c->ref_s[t] != c->ref_s[0])) mm += 1ull << 32; }   // bit 32: references of two threads differ
    out[0] = n_active; out[1] = duty_pct; out[2] = (uint32_t) (c->dur_ticks / 1920000); out[3] = (uint32_t) (it / 1000); out[4] = (uint32_t) mm; out[5] = (uint32_t) mo; out[6] = (uint32_t) ms_;
    out[7] = c->q1 > c->q0 ? (uint32_t) ((c->cyc1 - c->cyc0) * 192ull / (c->q1 - c->q0)) : 0;   // MHz x 10
    if (c->cmp) {   // A/B arm: out[1] bit 9 = A/B; out[5] / out[6] = cycles per head call of the default / the variant (mean over threads and iterations),
        uint64_t co = 0, cn = 0;   // out[4] = iterations with a difference (default vs variant, or variant vs its first iteration), bit 31 = references of two threads differ
        for (uint32_t t = 0; t < n_active; t++) { co += c->cyc_old[t]; cn += c->cyc_new[t]; }
        const uint64_t calls = it * HVT_K;
        out[1] |= 0x200u;
        out[4] = (uint32_t) (mm & 0x7fffffffu) | ((mm >> 32) ? 0x80000000u : 0u);
        out[5] = calls ? (uint32_t) (co / calls) : 0; out[6] = calls ? (uint32_t) (cn / calls) : 0;
    }
    return 0;
}

struct md_gdnq_ctx {
    struct htp_gdn_context * g;
    struct md_pf_plan *      plan;
    const uint8_t *          vstg;   // the v rows (written by the conv step's DMA) staged in VTCM, row iv1 at iv1 * S_v * 4
};

static void gated_delta_net_f32_tg_q_thread(unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct md_gdnq_ctx *     c    = (struct md_gdnq_ctx *) data;
    struct htp_gdn_context * gctx = c->g;
    struct htp_ops_context * octx = gctx->octx;
    struct htp_context *     ctx  = octx->ctx;
    const struct htp_gdn_kernel_params * kparams = gctx->kparams;
    const struct htp_tensor * q    = octx->src[0];
    const struct htp_tensor * k    = octx->src[1];
    const struct htp_tensor * v    = octx->src[2];
    const struct htp_tensor * g    = octx->src[3];
    const struct htp_tensor * beta = octx->src[4];
    const struct htp_tensor * dst  = octx->dst;
    const uint32_t S_v = kparams->S_v, H = kparams->H;
    const float scale = kparams->scale;
    float * dst_base = (float *) (uintptr_t) dst->data;
    const struct fastdiv_values * fd_H   = &kparams->div_H;
    const struct fastdiv_values * fd_q1  = &kparams->div_q1;
    const struct fastdiv_values * fd_k1  = &kparams->div_k1;
    const struct fastdiv_values * fd_rq3 = &kparams->div_rq3;
    const struct fastdiv_values * fd_rk3 = &kparams->div_rk3;
    int32_t it;
    const struct md_qabs * A = md_q_abs_of_op(octx->op_idx);   // absorbed prep / gated norm of this GDN op (NULL: none)
    bool prep_done = false; uint32_t nr = 0; uint8_t rows[128];
    const struct md_gdnk gk = md_gdnk_resolve(ctx, md_gdnk_usable(S_v, S_v, kparams->kda));   // kernels.kvl.gdn (an unresolved selection ends the batch: failure 48)
    MD_TE(TE_JOB_S, octx->op_idx, ith); MD_WOP(octx->op_idx, ith);
    while ((it = md_ss_next(ctx, ith)) >= 0) {
        if ((uint32_t) it & MD_Q_GPREP) {   // once, before the first record of the unit
            if (prep_done || nr || !md_gabs_prep(ctx, A, ith, (uint32_t) it & ~MD_Q_GPREP, H)) { if (prep_done || nr) md_ss_fail(ctx, 90, ith, 9); return; }
            prep_done = true; continue;
        }
        if ((uint32_t) it & MD_Q_GNP) {     // once, after the last record of the unit
            if (!md_gabs_gnorm(ctx, A, ith, (uint32_t) it & ~MD_Q_GNP, rows, nr)) return;
            nr = 0xff; continue;
        }
        if ((uint32_t) it & MD_Q_CONV) { md_ss_fail(ctx, 90, ith, 10); return; }
        if (A && (((A->mask & 1u) && !prep_done) || nr == 0xff)) { md_ss_fail(ctx, 90, ith, 11); return; }   // a record before the prep / after the gated norm: the unit is not the table's shape
        const uint32_t ir = md_q_item_pos((uint32_t) it);
        if ((uint32_t) it < c->plan->tile_base || (uint32_t) it - c->plan->tile_base >= H || ir >= H || ir != (uint32_t) it - c->plan->tile_base) { md_ss_fail(ctx, 23, (uint32_t) it, ir); return; }
        float * sw = (float *) md_ss_item_ptr((uint32_t) it);
        if (__builtin_expect(md_ck_on, 0)) md_ck_ring_pre[ir & 63u] = md_ck_rec_sample(sw, c->plan->tile_size);   // guard mode: ring copy of the record when the consumer starts
        const uint32_t iv1 = fastmodulo(ir, H, fd_H);
        const uint32_t iv3 = fastdiv(ir, fd_H);
        const uint32_t iq1 = fastmodulo(iv1, q->ne[1], fd_q1);
        const uint32_t ik1 = fastmodulo(iv1, k->ne[1], fd_k1);
        const uint32_t iq3 = fastdiv(iv3, fd_rq3);
        const uint32_t ik3 = fastdiv(iv3, fd_rk3);
        float * attn_data = dst_base + ((uint64_t) iv3 * H + iv1) * S_v;
        // DMACOH[op-flush]: Qwen3.5 GDN op input (q, k, v, g, beta): same op-prologue rule (htp_tensor_flush_all of the op inputs after the producing op completed); under absorption the rows come from VTCM (md_gabs_*)
        const float * q_t = (const float *) ((const uint8_t *) (uintptr_t) q->data + (uint64_t) iq3 * q->nb[3] + (uint64_t) iq1 * q->nb[1]);
        const float * k_t = (const float *) ((const uint8_t *) (uintptr_t) k->data + (uint64_t) ik3 * k->nb[3] + (uint64_t) ik1 * k->nb[1]);
        const bool pab = A && (A->mask & 1u);
        if (pab && (iq3 || ik3 || iv3 || !md_gabs_qk(ctx, A, ith, iq1, ik1, &q_t, &k_t))) { if (iq3 || ik3 || iv3) md_ss_fail(ctx, 90, ith, 12); return; }   // the record's q / k rows from the prep's inputs
        // DMACOH[op-flush]: Qwen3.5 GDN op input (q, k, v, g, beta): same op-prologue rule (htp_tensor_flush_all of the op inputs after the producing op completed); under absorption the rows come from VTCM (md_gabs_*)
        const float * v_t = c->vstg ? (const float *) (c->vstg + (size_t) iv1 * S_v * 4) : (const float *) ((const uint8_t *) (uintptr_t) v->data + (uint64_t) iv3 * v->nb[3] + (uint64_t) iv1 * v->nb[1]);
        if (pab) md_gabs_gb(ctx, ith, iv1);   // this head's gate / beta (once per head per layer, over all workers)
        const float * g_t = pab ? md_gabs_gate(ctx, ith) + iv1 : (const float *) ((const uint8_t *) (uintptr_t) g->data + (uint64_t) iv3 * g->nb[3] + (uint64_t) iv1 * g->nb[1]);
        const float beta_val = pab ? md_gabs_beta(ctx, ith)[iv1] : *(const float *) ((const uint8_t *) (uintptr_t) beta->data + (uint64_t) iv3 * beta->nb[3] + (uint64_t) iv1 * beta->nb[1]);
        if (A && (A->mask & 2u)) { if (nr >= 128) { md_ss_fail(ctx, 90, ith, 13); return; } rows[nr++] = (uint8_t) (iv3 * H + iv1); }   // rows of the gated norm of this unit
        md_gdn_step(&gk, sw, attn_data, q_t, k_t, v_t, g_t, beta_val, scale, S_v, S_v);   // the default or the plan's variant
        hex_vtcm_dma_fence();   // VA / item 2: the stores into the record have executed and are complete before the release signal and the agent's write-back DMA
        if (__builtin_expect(md_ck_on, 0)) md_ck_ring_end[md_ck_rank & 63u][ir & 63u] = md_ck_rec_sample(sw, c->plan->tile_size);   // guard mode: the record the write-back will read
        atomic_fetch_add_explicit(&c->plan->consumed, 1, memory_order_acq_rel);
    }
    if (A && !atomic_load_explicit(&md_ss.abort_site, memory_order_relaxed) && (((A->mask & 1u) && !prep_done) || ((A->mask & 2u) && nr != 0xff))) md_ss_fail(ctx, 90, ith, 14);   // the unit ended without its absorbed parts
    MD_TE(TE_JOB_E, octx->op_idx, ith); MD_WOP(0xffff, ith);
}

static bool md_gdnq_run(struct htp_gdn_context * gctx, uint32_t n_tokens) {
    struct htp_ops_context * octx = gctx->octx;
    struct htp_context *     ctx  = octx->ctx;
    const struct htp_gdn_kernel_params * kp = gctx->kparams;
    struct md_pf_plan * p = ctx->pf ? md_pf_plan_for_op(ctx->pf, octx->op_idx) : NULL;
    const uint32_t why = !p || p->kind != 2 ? 1 : n_tokens != 1 ? 2 : kp->kda ? 3 : gctx->row_start != 0 ? 4 : gctx->nrows != kp->H || kp->n_seqs != 1 ? 5 :
                         p->n_tiles != kp->H ? 6 : p->tile_size != kp->S_v * kp->S_v * sizeof(float) ? 7 : kp->S_v > 128 ? 8 : 0;
    if (why) { md_ss_fail(ctx, 23, 0x100 | why, octx->op_idx); return true; }
    struct md_gdnq_ctx c = { gctx, p, NULL };
    if (ctx->md_idle & HTP_IDLE_DMAIN) {   // the v rows were written by the conv step's DMA: fetched by DMA into VTCM, never read through the cache. No fallback: a shape that does not fit ends the batch.
        const struct htp_tensor * v = octx->src[2];
        const size_t rb = (size_t) kp->S_v * 4, off = 64u << 10;
        const uint32_t bad = (rb & 127u) ? 1 : v->nb[0] != 4 ? 2 : kp->H > 128 ? 3 : off + kp->H * rb > ctx->vtcm_size ? 4 : v->ne[1] != kp->H ? 5 : 0;
        if (bad) { md_ss_fail(ctx, 23, 0x200 | bad, octx->op_idx); return true; }
        uint8_t * st = ctx->vtcm_base + off;
        dma_queue * dq = ctx->dma[0];
        for (uint32_t r = 0; r < kp->H; r++) dma_queue_push(dq, dma_make_data(st + (size_t) r * rb, (uint8_t *) (uintptr_t) v->data + (size_t) r * v->nb[1]), rb, rb, rb, 1);
        for (uint32_t r = 0; r < kp->H; r++) dma_queue_pop(dq);
        c.vstg = st;
    }
    work_queue_run(ctx->work_queue, gated_delta_net_f32_tg_q_thread, &c, MD_SS_NW);
    return true;
}

// returns true when the op ran on the agent's records (false: the caller runs its own DMA path; md_pf_op_end drains the records)
MD_HOTZ
static bool md_gdnrec_run(struct htp_gdn_context * gctx, uint32_t n_tokens, uint32_t md_ns) {
    if (md_ss.run && md_ss.q) return md_gdnq_run(gctx, n_tokens);   // Qwen3.5 schedule
    struct htp_ops_context * octx = gctx->octx;
    struct htp_context *     ctx  = octx->ctx;
    if (!(ctx->md_f2 & HTP_F2_GDNREC) || !ctx->pf) return false;
    struct md_pf_plan * p = md_pf_plan_for_op(ctx->pf, octx->op_idx);
    if (!p || p->kind != 2) return false;
    const struct htp_gdn_kernel_params * kp = gctx->kparams;
    const uint32_t why = n_tokens != 1 ? 1 : md_ns < 2 ? 2 : kp->kda ? 3 : (kp->S_v % (8 * md_ns)) ? 4 : gctx->row_start != 0 ? 5 :
                         gctx->nrows != kp->H || kp->n_seqs != 1 || kp->H > 64 ? 6 : p->n_tiles != kp->H ? 7 :
                         p->tile_size != kp->S_v * kp->S_v * sizeof(float) ? 8 :
                         p->kv_src[((ctx->md_idle & HTP_IDLE_RSPP) ? p->gdn_ipar : 0) & 1] != octx->src[5]->data ? 9 : 0;   // Q35IDLE RSPP
    if (why) { ctx->pf->gdnrec_fail = ((ctx->pf->gdnrec_fail >> 16) + 1) << 16 | why; return false; }
    struct md_gdnrec_ctx c;
    c.g = gctx; c.plan = p; c.rk0 = ctx->pf->tile_off + p->tile_base;
    for (uint32_t h = 0; h < 64; h++) atomic_init(&c.cnt[h], 0);
    atomic_init(&c.err, 0);
    c.gc_on = (ctx->md_vbcfg & 0x04000000u) != 0; c.gc_step = gc_cnt[7]; c.gc_src = octx->src[5]->data;
    c.gc_rec = NULL;
    if (c.gc_on) {
        if (gc_rec_n < GC_REC_MAX) { c.gc_rec = gc_rec[gc_rec_n]; memset(c.gc_rec, 0, GC_REC_W * 4); c.gc_rec[0] = gc_cnt[7]; c.gc_rec[1] = p->tile_base; gc_rec_n++; }
        // MDGDNCHK inputs: hash of q / k / v / g / beta as the workers would read them (cache view), then after clean+invalidate (DDR truth)
        for (uint32_t i = 0; i < 5; i++) {
            const struct htp_tensor * t = octx->src[i]; if (!t) continue;
            const uint32_t nb = t->nb[3] * t->ne[3] ? t->nb[3] * t->ne[3] : t->nb[2] * t->ne[2];
            uint32_t h1 = 2166136261u, h2 = 2166136261u;
            const volatile uint32_t * w = (const volatile uint32_t *) (uintptr_t) t->data;
            for (uint32_t j = 0; j < nb / 4; j++) h1 = (h1 ^ w[j]) * 16777619u;
            hex_l2flush((void *) (uintptr_t) t->data, nb);
            for (uint32_t j = 0; j < nb / 4; j++) h2 = (h2 ^ w[j]) * 16777619u;
            gc_cnt[8]++;
            if (c.gc_rec) c.gc_rec[2 + i] = h2;
            if (h1 != h2) { gc_cnt[9]++; if (!gc_cnt[10]) gc_cnt[10] = ((i + 1) << 24) | (gc_cnt[7] & 0xffff);
                if (gc_nlog++ < 48) FARF(ERROR, "MDGDNCHK input src%u stale in cache: step %u layer %u bytes %u hash %08x -> %08x", i, gc_cnt[7], c.plan->tile_base, nb, h1, h2); }
        }
        gc_cnt[7]++;
    }
    c.agwb = (ctx->md_idle & HTP_IDLE_AGWB) && kp->H <= 32;
    if (c.agwb) {   // Q35WB: describe this op's write-backs to the agent (after the previous GDN op's are all done)
        struct md_pf_state * pf = ctx->pf;
        uint32_t spins = 0;
        uint64_t md_wd_1541 = 0;
        while (atomic_load_explicit(&pf->wb_on, memory_order_acquire)) { MD_WD(md_wd_1541, 201541, 0);
            if (++spins > (64u << 20)) { md_pf_fail(pf, 11, c.rk0); return true; }
            hex_pause();
        }
        const struct htp_tensor * dc = octx->dsts[1];
        pf->wb_dst   = dc ? dc->data : (octx->dst->data + (uint64_t) kp->S_v * kp->H * kp->n_seqs * sizeof(float));
        pf->wb_rk0   = c.rk0;
        pf->wb_n     = kp->H;
        pf->wb_bytes = kp->S_v * kp->S_v * sizeof(float);
        pf->wb_group = HTP_IDLE_WBG(ctx->md_idle) ? HTP_IDLE_WBG(ctx->md_idle) : kp->H;
        pf->wb_next  = pf->wb_done = 0;
        atomic_store_explicit(&pf->wb_ready, 0, memory_order_relaxed);
        pf->n_wb_ops++;
        atomic_store_explicit(&pf->wb_on, 1, memory_order_release);
    }
    const uint32_t nt = MIN(octx->n_threads, gctx->nrows * md_ns);
    work_queue_run(ctx->work_queue, gated_delta_net_f32_tg_rec_thread, &c, nt);
    ctx->pf->n_gdnrec++;
    return true;
}

struct htp_gdn_hmx_gemm_task {
    const __fp16 * row_tiles;
    const __fp16 * col_tiles;
    __fp16 *       out_tiles;
    uint32_t       n_row_tiles;
    uint32_t       n_col_tiles;
    uint32_t       n_dot_tiles;
    uint32_t       dot_stride;
    uint8_t *      hmx_scales;
};

static void htp_gdn_hmx_gemm_worker(void * data) {
    struct htp_gdn_hmx_gemm_task * task = (struct htp_gdn_hmx_gemm_task *) data;
    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int)task->hmx_scales));

    const size_t dot_stride = task->dot_stride;
    for (uint32_t r = 0; r < task->n_row_tiles; ++r) {
        const __fp16 * r_tiles = task->row_tiles + r * dot_stride;
        const __fp16 * c_tiles = task->col_tiles;
        __fp16 *       o_tile  = task->out_tiles + r * task->n_col_tiles * HMX_FP16_TILE_N_ELMS;

        for (uint32_t c = 0; c < task->n_col_tiles; ++c) {
            hmx_fa_qk_dot_tile(r_tiles, c_tiles, o_tile, task->n_dot_tiles);
            c_tiles += dot_stride;
            o_tile  += HMX_FP16_TILE_N_ELMS;
        }
    }
}

static inline void htp_gdn_push_hmx_gemm_task(
    hmx_queue_t q,
    struct htp_gdn_hmx_gemm_task * task,
    const __fp16 * row_tiles,
    const __fp16 * col_tiles,
    __fp16 * out_tiles,
    uint32_t n_row_tiles,
    uint32_t n_col_tiles,
    uint32_t n_dot_tiles,
    uint8_t * scales
) {
    task->row_tiles   = row_tiles;
    task->col_tiles   = col_tiles;
    task->out_tiles   = out_tiles;
    task->n_row_tiles = n_row_tiles;
    task->n_col_tiles = n_col_tiles;
    task->n_dot_tiles = n_dot_tiles;
    task->dot_stride  = n_dot_tiles * HMX_FP16_TILE_N_ELMS;
    task->hmx_scales  = scales;

    hmx_queue_push(q, hmx_queue_make_desc(htp_gdn_hmx_gemm_worker, task));
}

static inline void gdn_unpack_64x64_tiles_to_vectors(
    HVX_Vector * restrict rows,
    const __fp16 * restrict tiles
) {
    const HVX_Vector * t00 = (const HVX_Vector *) (tiles + 0 * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * t01 = (const HVX_Vector *) (tiles + 1 * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * t10 = (const HVX_Vector *) (tiles + 2 * HMX_FP16_TILE_N_ELMS);
    const HVX_Vector * t11 = (const HVX_Vector *) (tiles + 3 * HMX_FP16_TILE_N_ELMS);

    for (uint32_t r = 0; r < 16; ++r) {
        HVX_VectorPair vp0 = Q6_W_vdeal_VVR(t01[r], t00[r], -2);
        rows[2 * r + 0] = Q6_V_lo_W(vp0);
        rows[2 * r + 1] = Q6_V_hi_W(vp0);

        HVX_VectorPair vp1 = Q6_W_vdeal_VVR(t11[r], t10[r], -2);
        rows[32 + 2 * r + 0] = Q6_V_lo_W(vp1);
        rows[32 + 2 * r + 1] = Q6_V_hi_W(vp1);
    }
}

static inline void gdn_pack_64x64_vectors_to_tiles(
    __fp16 * restrict tiles,
    const HVX_Vector * restrict rows
) {
    HVX_Vector * t00 = (HVX_Vector *) (tiles + 0 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * t01 = (HVX_Vector *) (tiles + 1 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * t10 = (HVX_Vector *) (tiles + 2 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * t11 = (HVX_Vector *) (tiles + 3 * HMX_FP16_TILE_N_ELMS);

    for (uint32_t r = 0; r < 16; ++r) {
        HVX_VectorPair vp0 = Q6_W_vshuff_VVR(rows[2 * r + 1], rows[2 * r + 0], -2);
        t00[r] = Q6_V_lo_W(vp0);
        t01[r] = Q6_V_hi_W(vp0);

        HVX_VectorPair vp1 = Q6_W_vshuff_VVR(rows[32 + 2 * r + 1], rows[32 + 2 * r + 0], -2);
        t10[r] = Q6_V_lo_W(vp1);
        t11[r] = Q6_V_hi_W(vp1);
    }
}

static inline void gdn_unpack_64xS_tiles_to_f32(
    float * restrict dst_f32,
    const __fp16 * restrict tiles,
    uint32_t S_v
) {
    const uint32_t n_col_tiles = S_v / 32;
    for (uint32_t r0 = 0; r0 < 2; ++r0) {
        for (uint32_t d = 0; d < S_v / 64; ++d) {
            const HVX_Vector * t0 = (const HVX_Vector *) (tiles + (r0 * n_col_tiles + 2 * d + 0) * HMX_FP16_TILE_N_ELMS);
            const HVX_Vector * t1 = (const HVX_Vector *) (tiles + (r0 * n_col_tiles + 2 * d + 1) * HMX_FP16_TILE_N_ELMS);

            for (uint32_t r = 0; r < 16; ++r) {
                HVX_VectorPair vp01 = Q6_W_vdeal_VVR(t1[r], t0[r], -2);
                HVX_VectorPair p0 = hvx_vec_f16_to_f32(Q6_V_lo_W(vp01));
                HVX_VectorPair p1 = hvx_vec_f16_to_f32(Q6_V_hi_W(vp01));

                float * out0 = dst_f32 + (r0 * 32 + 2 * r + 0) * S_v + d * 64;
                float * out1 = dst_f32 + (r0 * 32 + 2 * r + 1) * S_v + d * 64;

                hvx_vmem(out0 + 0)  = Q6_V_lo_W(p0);
                hvx_vmem(out0 + 32) = Q6_V_hi_W(p0);
                hvx_vmem(out1 + 0)  = Q6_V_lo_W(p1);
                hvx_vmem(out1 + 32) = Q6_V_hi_W(p1);
            }
        }
    }
}

static inline void gdn_unpack_64xS_tiles_to_f16(
    __fp16 * restrict dst_f16,
    const __fp16 * restrict tiles,
    uint32_t S_v
) {
    const uint32_t n_col_tiles = S_v / 32;
    for (uint32_t r0 = 0; r0 < 2; ++r0) {
        for (uint32_t d = 0; d < S_v / 64; ++d) {
            const HVX_Vector * t0 = (const HVX_Vector *) (tiles + (r0 * n_col_tiles + 2 * d + 0) * HMX_FP16_TILE_N_ELMS);
            const HVX_Vector * t1 = (const HVX_Vector *) (tiles + (r0 * n_col_tiles + 2 * d + 1) * HMX_FP16_TILE_N_ELMS);

            for (uint32_t r = 0; r < 16; ++r) {
                HVX_VectorPair vp01 = Q6_W_vdeal_VVR(t1[r], t0[r], -2);
                __fp16 * out0 = dst_f16 + (r0 * 32 + 2 * r + 0) * S_v + d * 64;
                __fp16 * out1 = dst_f16 + (r0 * 32 + 2 * r + 1) * S_v + d * 64;

                hvx_vmem(out0) = Q6_V_lo_W(vp01);
                hvx_vmem(out1) = Q6_V_hi_W(vp01);
            }
        }
    }
}

static inline void gdn_unpack_SxS_tiles_to_f32(
    float * restrict dst_f32,
    const __fp16 * restrict tiles,
    uint32_t S_v
) {
    const uint32_t n_tiles = S_v / 32;
    for (uint32_t r0 = 0; r0 < n_tiles; ++r0) {
        for (uint32_t d = 0; d < S_v / 64; ++d) {
            const HVX_Vector * t0 = (const HVX_Vector *) (tiles + (r0 * n_tiles + 2 * d + 0) * HMX_FP16_TILE_N_ELMS);
            const HVX_Vector * t1 = (const HVX_Vector *) (tiles + (r0 * n_tiles + 2 * d + 1) * HMX_FP16_TILE_N_ELMS);

            for (uint32_t r = 0; r < 16; ++r) {
                HVX_VectorPair vp01 = Q6_W_vdeal_VVR(t1[r], t0[r], -2);
                HVX_VectorPair p0 = hvx_vec_f16_to_f32(Q6_V_lo_W(vp01));
                HVX_VectorPair p1 = hvx_vec_f16_to_f32(Q6_V_hi_W(vp01));

                float * out0 = dst_f32 + (r0 * 32 + 2 * r + 0) * S_v + d * 64;
                float * out1 = dst_f32 + (r0 * 32 + 2 * r + 1) * S_v + d * 64;

                hvx_vmem(out0 + 0)  = Q6_V_lo_W(p0);
                hvx_vmem(out0 + 32) = Q6_V_hi_W(p0);
                hvx_vmem(out1 + 0)  = Q6_V_lo_W(p1);
                hvx_vmem(out1 + 32) = Q6_V_hi_W(p1);
            }
        }
    }
}

static inline void gdn_f32_to_hmx_row_tiles_and_f16(
    __fp16 * restrict dst_tiles,
    __fp16 * restrict dst_prime_tiles,
    __fp16 * restrict dst_f16,
    const float * restrict src,
    const __fp16 * restrict scale_per_row,
    uint32_t n_rows,
    uint32_t n_cols
) {
    const uint32_t n_col_tiles = n_cols / 32;
    const uint32_t * scale_pairs = (const uint32_t *) scale_per_row;

    for (uint32_t r = 0; r < n_rows; r += 2) {
        uint32_t r0 = r / 32;
        uint32_t r1 = (r % 32) / 2;
        const float * p0 = src + (r + 0) * n_cols;
        const float * p1 = src + (r + 1) * n_cols;

        HVX_Vector v_scale;
        if (dst_prime_tiles) {
            uint32_t scale_pair = scale_pairs ? scale_pairs[r / 2] : 0x3c003c00;
            v_scale = Q6_V_vsplat_R(scale_pair);
        }

        for (uint32_t c = 0; c < n_col_tiles; c += 2) {
            HVX_Vector v0_0 = hvx_vmem(p0 + (c + 0) * 32);
            HVX_Vector v1_0 = hvx_vmem(p1 + (c + 0) * 32);
            HVX_Vector v0_1 = hvx_vmem(p0 + (c + 1) * 32);
            HVX_Vector v1_1 = hvx_vmem(p1 + (c + 1) * 32);

            HVX_Vector vh0 = hvx_vec_f32_to_f16_shuff(v0_0, v1_0);
            HVX_Vector vh1 = hvx_vec_f32_to_f16_shuff(v0_1, v1_1);
            __fp16 * tile0 = dst_tiles + (r0 * n_col_tiles + c + 0) * HMX_FP16_TILE_N_ELMS;
            __fp16 * tile1 = dst_tiles + (r0 * n_col_tiles + c + 1) * HMX_FP16_TILE_N_ELMS;
            ((HVX_Vector *) tile0)[r1] = vh0;
            ((HVX_Vector *) tile1)[r1] = vh1;

            if (dst_prime_tiles) {
                HVX_Vector vh0_s = hvx_vec_mul_f16_f16(vh0, v_scale);
                HVX_Vector vh1_s = hvx_vec_mul_f16_f16(vh1, v_scale);
                __fp16 * tile0_s = dst_prime_tiles + (r0 * n_col_tiles + c + 0) * HMX_FP16_TILE_N_ELMS;
                __fp16 * tile1_s = dst_prime_tiles + (r0 * n_col_tiles + c + 1) * HMX_FP16_TILE_N_ELMS;
                ((HVX_Vector *) tile0_s)[r1] = vh0_s;
                ((HVX_Vector *) tile1_s)[r1] = vh1_s;
            }

            if (dst_f16) {
                HVX_VectorPair vp01 = Q6_W_vdeal_VVR(vh1, vh0, -2);
                hvx_vmem(dst_f16 + (r + 0) * n_cols + c * 32) = Q6_V_lo_W(vp01);
                hvx_vmem(dst_f16 + (r + 1) * n_cols + c * 32) = Q6_V_hi_W(vp01);
            }
        }
    }
}

static inline void hvx_transpose_32x32_words(HVX_Vector * restrict m, HVX_Vector * restrict tmp) {
    for (int i = 0; i < 16; ++i) {
        HVX_VectorPair p = Q6_W_vshuff_VVR(m[2*i + 1], m[2*i], -4);
        tmp[2*i + 0] = Q6_V_lo_W(p);
        tmp[2*i + 1] = Q6_V_hi_W(p);
    }

    for (int b = 0; b < 32; b += 4) {
        HVX_VectorPair p0 = Q6_W_vshuff_VVR(tmp[b + 2], tmp[b + 0], -8);
        HVX_VectorPair p1 = Q6_W_vshuff_VVR(tmp[b + 3], tmp[b + 1], -8);
        m[b + 0] = Q6_V_lo_W(p0); m[b + 1] = Q6_V_hi_W(p0);
        m[b + 2] = Q6_V_lo_W(p1); m[b + 3] = Q6_V_hi_W(p1);
    }

    for (int b = 0; b < 32; b += 8) {
        for (int i = 0; i < 4; ++i) {
            HVX_VectorPair p = Q6_W_vshuff_VVR(m[b + i + 4], m[b + i], -16);
            tmp[b + 2*i + 0] = Q6_V_lo_W(p);
            tmp[b + 2*i + 1] = Q6_V_hi_W(p);
        }
    }

    for (int b = 0; b < 32; b += 16) {
        for (int i = 0; i < 8; ++i) {
            HVX_VectorPair p = Q6_W_vshuff_VVR(tmp[b + i + 8], tmp[b + i], -32);
            m[b + 2*i + 0] = Q6_V_lo_W(p);
            m[b + 2*i + 1] = Q6_V_hi_W(p);
        }
    }

    for (int i = 0; i < 16; ++i) {
        HVX_VectorPair p = Q6_W_vshuff_VVR(m[i + 16], m[i], -64);
        tmp[2 * i + 0]   = Q6_V_lo_W(p);
        tmp[2 * i + 1]   = Q6_V_hi_W(p);
    }

    for (int i = 0; i < 32; ++i) {
        m[i] = tmp[i];
    }
}

static inline void gdn_pack_d_t_row_tiles(
    __fp16 * restrict dst_tiles,
    const __fp16 * restrict src_d,
    uint32_t S_v,
    HVX_Vector * restrict m,
    HVX_Vector * restrict tmp
) {
    for (uint32_t col_half = 0; col_half < S_v / 64; ++col_half) {
        uint32_t r0_base = col_half * 2;
        for (uint32_t c0 = 0; c0 < 2; ++c0) {
            for (uint32_t s_local = 0; s_local < 32; ++s_local) {
                uint32_t s = c0 * 32 + s_local;
                m[s_local] = hvx_vmem(src_d + s * S_v + col_half * 64);
            }

            hvx_transpose_32x32_words(m, tmp);

            uint32_t tile0_idx = (r0_base + 0) * 2 + c0;
            uint32_t tile1_idx = (r0_base + 1) * 2 + c0;
            HVX_Vector * t0 = (HVX_Vector *)(dst_tiles + tile0_idx * HMX_FP16_TILE_N_ELMS);
            HVX_Vector * t1 = (HVX_Vector *)(dst_tiles + tile1_idx * HMX_FP16_TILE_N_ELMS);

            for (uint32_t r = 0; r < 16; ++r) {
                t0[r] = m[r];
                t1[r] = m[16 + r];
            }
        }
    }
}

static __attribute__((noinline)) void gdn_build_inv_l_blocks(
    __fp16 * restrict inv_row_tiles,
    const HVX_Vector * restrict rows_kk,
    const __fp16 * restrict decay_m,
    const float * restrict beta,
    __fp16 * restrict l10_tile,
    __fp16 * restrict neg_a11_tile
) {
    const HVX_Vector v_one_f16 = hvx_vec_splat_f16(1.0f);
    const HVX_VectorPred q_mask64 = Q6_Q_vsetq2_R(64);

    uint16_t beta_u16[64] __attribute__((aligned(128)));
    uint16_t l00[32][32]  __attribute__((aligned(128)));
    uint16_t l11[32][32]  __attribute__((aligned(128)));

    HVX_Vector * restrict p_l00 = (HVX_Vector *) l00;
    HVX_Vector * restrict p_l11 = (HVX_Vector *) l11;
    HVX_Vector * restrict p_l10_tile = (HVX_Vector *) l10_tile;

    HVX_Vector * restrict tile00 = (HVX_Vector *) (inv_row_tiles + 0 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict tile01 = (HVX_Vector *) (inv_row_tiles + 1 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict tile11 = (HVX_Vector *) (inv_row_tiles + 3 * HMX_FP16_TILE_N_ELMS);
    HVX_Vector * restrict p_neg_a11 = (HVX_Vector *) neg_a11_tile;

    hvx_vmem(beta_u16) = hvx_vec_f32_to_f16(hvx_vmem(beta + 0), hvx_vmem(beta + 32));

    for (uint32_t r = 0; r < 16; ++r) {
        tile01[r] = Q6_V_vzero();
    }

    for (uint32_t r = 0; r < 16; ++r) {
        uint32_t t0 = 2 * r;
        uint32_t t1 = t0 + 1;

        HVX_Vector v_d0 = hvx_vmem(decay_m + t0 * 64);
        HVX_Vector v_d1 = hvx_vmem(decay_m + t1 * 64);
        HVX_Vector v_b0 = Q6_Vh_vsplat_R(beta_u16[t0]);
        HVX_Vector v_b1 = Q6_Vh_vsplat_R(beta_u16[t1]);

        HVX_Vector r0 = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(rows_kk[t0], v_d0), v_b0);
        HVX_Vector r1 = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(rows_kk[t1], v_d1), v_b1);

        p_l00[r] = Q6_V_vmux_QVV(q_mask64, r0, Q6_V_vror_VR(r1, 64));
    }

    for (uint32_t r = 0; r < 16; ++r) {
        uint32_t t0 = 32 + 2 * r;
        uint32_t t1 = t0 + 1;

        HVX_Vector v_d0 = hvx_vmem(decay_m + t0 * 64);
        HVX_Vector v_d1 = hvx_vmem(decay_m + t1 * 64);
        HVX_Vector v_b0 = Q6_Vh_vsplat_R(beta_u16[t0]);
        HVX_Vector v_b1 = Q6_Vh_vsplat_R(beta_u16[t1]);

        HVX_Vector r0 = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(rows_kk[t0], v_d0), v_b0);
        HVX_Vector r1 = hvx_vec_mul_f16_f16(hvx_vec_mul_f16_f16(rows_kk[t1], v_d1), v_b1);

        HVX_VectorPair vp_l10 = Q6_W_vshuff_VVR(r1, r0, -2);
        p_l10_tile[r] = Q6_V_lo_W(vp_l10);
        p_l11[r] = Q6_V_vmux_QVV(q_mask64, Q6_V_vror_VR(r0, 64), r1);
    }

    HVX_Vector a_rows[32];
    for (uint32_t t = 0; t < 32; ++t) {
        HVX_Vector v_inv = Q6_V_vzero();
        for (uint32_t k = 0; k < t; ++k) {
            HVX_Vector v_lk = Q6_Vh_vsplat_R(l00[t][k]);
            v_inv = hvx_vec_sub_f16_f16(v_inv, hvx_vec_mul_f16_f16(v_lk, a_rows[k]));
        }
        HVX_VectorPred q_diag = (t == 0) ? Q6_Q_vsetq2_R(2) : Q6_Q_and_QQn(Q6_Q_vsetq2_R(2 * (t + 1)), Q6_Q_vsetq2_R(2 * t));
        a_rows[t] = Q6_V_vand_QV(q_mask64, Q6_V_vmux_QVV(q_diag, v_one_f16, v_inv));
    }

    for (uint32_t r = 0; r < 16; ++r) {
        HVX_VectorPair vp = Q6_W_vshuff_VVR(a_rows[2 * r + 1], a_rows[2 * r + 0], -2);
        tile00[r] = Q6_V_lo_W(vp);
    }

    for (uint32_t t = 0; t < 32; ++t) {
        HVX_Vector v_inv = Q6_V_vzero();
        for (uint32_t k = 0; k < t; ++k) {
            HVX_Vector v_lk = Q6_Vh_vsplat_R(l11[t][k]);
            v_inv = hvx_vec_sub_f16_f16(v_inv, hvx_vec_mul_f16_f16(v_lk, a_rows[k]));
        }
        HVX_VectorPred q_diag = (t == 0) ? Q6_Q_vsetq2_R(2) : Q6_Q_and_QQn(Q6_Q_vsetq2_R(2 * (t + 1)), Q6_Q_vsetq2_R(2 * t));
        a_rows[t] = Q6_V_vand_QV(q_mask64, Q6_V_vmux_QVV(q_diag, v_one_f16, v_inv));
    }

    for (uint32_t r = 0; r < 16; ++r) {
        HVX_VectorPair vp = Q6_W_vshuff_VVR(a_rows[2 * r + 1], a_rows[2 * r + 0], -2);
        tile11[r] = Q6_V_lo_W(vp);

        HVX_Vector n0 = hvx_vec_sub_f16_f16(Q6_V_vzero(), a_rows[2 * r + 0]);
        HVX_Vector n1 = hvx_vec_sub_f16_f16(Q6_V_vzero(), a_rows[2 * r + 1]);
        HVX_VectorPair vp_neg = Q6_W_vshuff_VVR(n1, n0, -2);
        p_neg_a11[r] = Q6_V_lo_W(vp_neg);
    }
}


static inline void gdn_dma_push_chunk_inputs(
    dma_queue * dma_q,
    float * vtcm_q,
    float * vtcm_k,
    float * vtcm_v,
    const struct htp_tensor * q,
    const struct htp_tensor * k,
    const struct htp_tensor * v,
    uint32_t iq3, uint32_t iq1,
    uint32_t ik3, uint32_t ik1,
    uint32_t iv3, uint32_t iv1,
    uint32_t t_chunk,
    uint32_t chunk_size,
    uint32_t S_v
) {
    const dma_addr_t q_dma = q->data + (uint64_t) iq3 * q->nb[3] + (uint64_t) t_chunk * q->nb[2] + (uint64_t) iq1 * q->nb[1];
    const dma_addr_t k_dma = k->data + (uint64_t) ik3 * k->nb[3] + (uint64_t) t_chunk * k->nb[2] + (uint64_t) ik1 * k->nb[1];
    const dma_addr_t v_dma = v->data + (uint64_t) iv3 * v->nb[3] + (uint64_t) t_chunk * v->nb[2] + (uint64_t) iv1 * v->nb[1];

    dma_queue_push(dma_q, dma_make_data(vtcm_q, q_dma), S_v * sizeof(float), q->nb[2], S_v * sizeof(float), chunk_size);
    dma_queue_push(dma_q, dma_make_data(vtcm_k, k_dma), S_v * sizeof(float), k->nb[2], S_v * sizeof(float), chunk_size);
    dma_queue_push(dma_q, dma_make_data(vtcm_v, v_dma), S_v * sizeof(float), v->nb[2], S_v * sizeof(float), chunk_size);
}

static inline void gdn_dma_push_chunk_gb(
    dma_queue * dma_q,
    float * vtcm_g_raw,
    float * vtcm_b_raw,
    const struct htp_tensor * g,
    const struct htp_tensor * beta,
    uint32_t iv3,
    uint32_t iv1,
    uint32_t t_chunk,
    uint32_t chunk_size,
    uint32_t n_batch
) {
    const dma_addr_t g_dma    = g->data + (uint64_t) iv3 * g->nb[3] + (uint64_t) t_chunk * g->nb[2] + (uint64_t) iv1 * g->nb[1];
    const dma_addr_t beta_dma = beta->data + (uint64_t) iv3 * beta->nb[3] + (uint64_t) t_chunk * beta->nb[2] + (uint64_t) iv1 * beta->nb[1];
    const uint32_t row_bytes  = n_batch * sizeof(float);

    dma_queue_push(dma_q, dma_make_data(vtcm_g_raw, g_dma), row_bytes, g->nb[2], row_bytes, chunk_size);
    dma_queue_push(dma_q, dma_make_data(vtcm_b_raw, beta_dma), row_bytes, beta->nb[2], row_bytes, chunk_size);
}

static inline void gdn_pack_s_col_tiles(
    __fp16 * restrict vtcm_s_col_tiles,
    __fp16 * restrict vtcm_s_f16,
    const float * restrict vtcm_s_state,
    uint32_t S_v
) {
    for (uint32_t j = 0; j < S_v; ++j) {
        for (uint32_t i = 0; i < S_v; i += 64) {
            HVX_Vector v0 = hvx_vmem(vtcm_s_state + j * S_v + i + 0);
            HVX_Vector v1 = (i + 32 < S_v) ? hvx_vmem(vtcm_s_state + j * S_v + i + 32) : Q6_V_vzero();
            hvx_vmem(vtcm_s_f16 + j * S_v + i) = hvx_vec_f32_to_f16(v0, v1);
        }
    }
    hmx_interleave_rows_to_tiles(vtcm_s_col_tiles, vtcm_s_f16, S_v, S_v, S_v, 0, S_v);
}

struct htp_gdn_head_ptrs {
    float *  s_state;
    __fp16 * s_f16;
    __fp16 * s_col_tiles;
    float *  s_update_f32;
    __fp16 * s_update_tiles;

    float * q_f32[2];
    float * k_f32[2];
    float * v_f32[2];
    float * g_f32[2];
    float * b_f32[2];
    float * o_f32[2];

    float * v_inter_f32;
    float * o_inter_f32;
    float * o_intra_f32;

    __fp16 * k_f16;
    __fp16 * v_prime_f16;
    __fp16 * delta_f16;
    __fp16 * d_f16;

    __fp16 * q_row_tiles;
    __fp16 * q_prime_row_tiles;
    __fp16 * k_row_tiles;
    __fp16 * k_col_tiles;
    __fp16 * k_prime_row_tiles;
    __fp16 * k_col_tiles_64x128;
    __fp16 * kk_tiles;
    __fp16 * qk_tiles;
    __fp16 * v_inter_tiles;
    __fp16 * o_inter_tiles;
    __fp16 * inv_row_tiles;
    __fp16 * a_row_tiles;
    __fp16 * v_prime_col_tiles;
    __fp16 * delta_tiles;
    __fp16 * delta_col_tiles;
    __fp16 * o_intra_tiles;
    __fp16 * d_row_tiles;

    __fp16 * gamma;
    float *  lambda_init;
    __fp16 * lambda_init_f16;
    __fp16 * decay_m;
    __fp16 * decay_a;

    HVX_Vector * rows_kk;
    HVX_Vector * rows_qk;
    HVX_Vector * rows_inv;
    HVX_Vector * rows_a;

    HVX_Vector * vtcm_m;
    HVX_Vector * vtcm_tmp;

    uint32_t iv1;
    uint32_t iv3;
    uint32_t iq1;
    uint32_t ik1;
    uint32_t iq3;
    uint32_t ik3;
    dma_addr_t state_in_dma;
    dma_addr_t state_out_dma;
};

static inline void gdn_init_head_ptrs(
    struct htp_gdn_head_ptrs * head,
    const struct htp_gdn_hmx_vtcm_layout * L,
    uint8_t * vtcm_base,
    uint32_t h,
    uint32_t base_iv1,
    uint32_t iv3,
    const struct htp_tensor * q,
    const struct htp_tensor * k,
    const struct htp_tensor * v,
    const struct htp_tensor * state,
    const struct htp_tensor * dst,
    const struct htp_tensor * dst_cache,
    const struct htp_gdn_kernel_params * kparams,
    uint32_t S_v,
    uint32_t H,
    uint32_t n_tokens,
    uint32_t chunk_size
) {
    const size_t dma_scalar_sz = hex_round_up(chunk_size * sizeof(float), 128);
    const size_t decay_sz      = 64 * 64 * sizeof(__fp16);
    const size_t row_vecs_sz   = 64 * 128;

    head->s_state        = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_s_state + h * L->state_f32_bytes);
    head->s_f16          = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_s_f16 + h * L->state_f16_bytes);
    head->s_col_tiles    = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_s_col_tiles + h * L->state_tiles_bytes);
    head->s_update_f32   = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_s_update_f32 + h * L->state_f32_bytes);
    head->s_update_tiles = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_s_update_tiles + h * L->state_tiles_bytes);

    head->q_f32[0] = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_q_f32[0] + h * L->dma_chunk_bytes);
    head->q_f32[1] = L->pipeline ? VTCM_LAYOUT_PTR(float, vtcm_base, L->off_q_f32[1] + h * L->dma_chunk_bytes) : head->q_f32[0];
    head->k_f32[0] = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_k_f32[0] + h * L->dma_chunk_bytes);
    head->k_f32[1] = L->pipeline ? VTCM_LAYOUT_PTR(float, vtcm_base, L->off_k_f32[1] + h * L->dma_chunk_bytes) : head->k_f32[0];
    head->v_f32[0] = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_v_f32[0] + h * L->dma_chunk_bytes);
    head->v_f32[1] = L->pipeline ? VTCM_LAYOUT_PTR(float, vtcm_base, L->off_v_f32[1] + h * L->dma_chunk_bytes) : head->v_f32[0];
    head->g_f32[0] = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_g_f32[0] + h * dma_scalar_sz);
    head->g_f32[1] = L->pipeline ? VTCM_LAYOUT_PTR(float, vtcm_base, L->off_g_f32[1] + h * dma_scalar_sz) : head->g_f32[0];
    head->b_f32[0] = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_b_f32[0] + h * dma_scalar_sz);
    head->b_f32[1] = L->pipeline ? VTCM_LAYOUT_PTR(float, vtcm_base, L->off_b_f32[1] + h * dma_scalar_sz) : head->b_f32[0];
    head->o_f32[0] = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_o_f32[0] + h * L->dma_chunk_bytes);
    head->o_f32[1] = L->pipeline ? VTCM_LAYOUT_PTR(float, vtcm_base, L->off_o_f32[1] + h * L->dma_chunk_bytes) : head->o_f32[0];

    head->v_inter_f32 = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_v_inter_f32 + h * L->dma_chunk_bytes);
    head->o_inter_f32 = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_o_inter_f32 + h * L->dma_chunk_bytes);
    head->o_intra_f32 = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_o_intra_f32 + h * L->dma_chunk_bytes);

    head->k_f16       = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_k_f16 + h * L->act_f16_bytes);
    head->v_prime_f16 = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_v_prime_f16 + h * L->act_f16_bytes);
    head->delta_f16   = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_delta_f16 + h * L->act_f16_bytes);
    head->d_f16       = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_d_f16 + h * L->act_f16_bytes);

    head->q_row_tiles        = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_q_row_tiles + h * L->tile_64xSv_bytes);
    head->q_prime_row_tiles  = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_q_prime_row_tiles + h * L->tile_64xSv_bytes);
    head->k_row_tiles        = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_k_row_tiles + h * L->tile_64xSv_bytes);
    head->k_col_tiles        = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_k_col_tiles + h * L->tile_64xSv_bytes);
    head->k_prime_row_tiles  = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_k_prime_row_tiles + h * L->tile_64xSv_bytes);
    head->k_col_tiles_64x128 = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_k_col_tiles_64x128 + h * L->tile_64xSv_bytes);
    head->kk_tiles           = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_kk_tiles + h * L->tile_64x64_bytes);
    head->qk_tiles           = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_qk_tiles + h * L->tile_64x64_bytes);
    head->v_inter_tiles      = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_v_inter_tiles + h * L->tile_64xSv_bytes);
    head->o_inter_tiles      = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_o_inter_tiles + h * L->tile_64xSv_bytes);
    head->inv_row_tiles      = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_inv_row_tiles + h * L->tile_64x64_bytes);
    head->a_row_tiles        = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_a_row_tiles + h * L->tile_64x64_bytes);
    head->v_prime_col_tiles  = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_v_prime_col_tiles + h * L->tile_64xSv_bytes);
    head->delta_tiles        = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_delta_tiles + h * L->tile_64xSv_bytes);
    head->delta_col_tiles    = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_delta_col_tiles + h * L->tile_64xSv_bytes);
    head->o_intra_tiles      = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_o_intra_tiles + h * L->tile_64xSv_bytes);
    head->d_row_tiles        = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_d_row_tiles + h * L->tile_64xSv_bytes);

    head->gamma           = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_gamma + h * dma_scalar_sz);
    head->lambda_init_f16 = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_gamma + h * dma_scalar_sz + 128);
    head->lambda_init     = VTCM_LAYOUT_PTR(float, vtcm_base, L->off_lambda_init + h * dma_scalar_sz);
    head->decay_m     = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_decay_m + h * decay_sz);
    head->decay_a     = VTCM_LAYOUT_PTR(__fp16, vtcm_base, L->off_decay_a + h * decay_sz);

    head->rows_kk  = VTCM_LAYOUT_PTR(HVX_Vector, vtcm_base, L->off_rows_kk + h * row_vecs_sz);
    head->rows_qk  = VTCM_LAYOUT_PTR(HVX_Vector, vtcm_base, L->off_rows_qk + h * row_vecs_sz);
    head->rows_inv = VTCM_LAYOUT_PTR(HVX_Vector, vtcm_base, L->off_rows_inv + h * row_vecs_sz);
    head->rows_a   = VTCM_LAYOUT_PTR(HVX_Vector, vtcm_base, L->off_rows_a + h * row_vecs_sz);

    head->vtcm_m   = VTCM_LAYOUT_PTR(HVX_Vector, vtcm_base, L->off_thread_scratch + h * (64 * 128));
    head->vtcm_tmp = head->vtcm_m + 32;

    head->iv1 = base_iv1 + h;
    head->iv3 = iv3;
    head->iq1 = fastmodulo(head->iv1, q->ne[1], &kparams->div_q1);
    head->ik1 = fastmodulo(head->iv1, k->ne[1], &kparams->div_k1);
    head->iq3 = fastdiv(head->iv3, &kparams->div_rq3);
    head->ik3 = fastdiv(head->iv3, &kparams->div_rk3);

    head->state_in_dma = state->data +
        ((uint64_t) head->iv3 * kparams->state_seq_stride + (uint64_t) head->iv1 * S_v * S_v) * sizeof(float);

    head->state_out_dma = dst_cache ?
        (dst_cache->data + ((uint64_t) head->iv3 * H + head->iv1) * S_v * S_v * sizeof(float)) :
        (dst->data + ((uint64_t) S_v * H * n_tokens * kparams->n_seqs + (uint64_t) (head->iv3 * H + head->iv1) * S_v * S_v) * sizeof(float));
}

struct htp_gdn_batch_context {
    struct htp_gdn_head_ptrs * heads;
    const float *              vtcm_g_raw;
    const float *              vtcm_b_raw;
    uint32_t                   curr_buf;
    uint32_t                   c;
    uint32_t                   n_batch;
    uint32_t                   S_v;
    float                      scale;
    struct htp_ops_context *   octx;
    const struct htp_gdn_kernel_params * kparams;
};

static void gdn_hvx_init_state_worker(unsigned int n, unsigned int i, void * data) {
    (void) n;
    struct htp_gdn_batch_context * bctx = (struct htp_gdn_batch_context *) data;
    struct htp_thread_trace * tr = &bctx->octx->ctx->trace[i];
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, 0);

    struct htp_gdn_head_ptrs * head = &bctx->heads[i];
    gdn_pack_s_col_tiles(head->s_col_tiles, head->s_f16, head->s_state, bctx->S_v);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, 0);
}

static inline __attribute__((unused)) HVX_Vector hvx_clamp_neg20_0(HVX_Vector v, HVX_Vector v_zero, HVX_Vector v_neg20) {
    HVX_VectorPred p_gt = Q6_Q_vcmp_gt_VsfVsf(v, v_zero);
    v = Q6_V_vmux_QVV(p_gt, v_zero, v);
    HVX_VectorPred p_lt = Q6_Q_vcmp_gt_VsfVsf(v_neg20, v);
    return Q6_V_vmux_QVV(p_lt, v_neg20, v);
}

static inline HVX_Vector hvx_prefix_scan_f32(HVX_Vector v, HVX_Vector carry_in) {
    const HVX_Vector zero = Q6_V_vzero();

    v = hvx_vec_add_f32_f32(v, Q6_V_vlalign_VVR(v, zero,  4));
    v = hvx_vec_add_f32_f32(v, Q6_V_vlalign_VVR(v, zero,  8));
    v = hvx_vec_add_f32_f32(v, Q6_V_vlalign_VVR(v, zero, 16));
    v = hvx_vec_add_f32_f32(v, Q6_V_vlalign_VVR(v, zero, 32));
    v = hvx_vec_add_f32_f32(v, Q6_V_vlalign_VVR(v, zero, 64));
    v = hvx_vec_add_f32_f32(v, carry_in);

    return v;
}

static inline HVX_Vector hvx_splat_last_f32(HVX_Vector v) {
    return hvx_vec_repl4(Q6_V_vror_VR(v, 124));
}

static void gdn_hvx_phase1a_worker(unsigned int n, unsigned int i, void * data) {
    (void) n;
    struct htp_gdn_batch_context * bctx = (struct htp_gdn_batch_context *) data;
    struct htp_thread_trace * tr = &bctx->octx->ctx->trace[i];
    const uint16_t info = (uint16_t) bctx->c;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_PREP, info);

    struct htp_gdn_head_ptrs * head = &bctx->heads[i];
    const uint32_t curr_buf = bctx->curr_buf;
    const uint32_t S_v = bctx->S_v;
    const uint32_t n_batch = bctx->n_batch;

    if (n_batch == 1) {
        hvx_vmem(head->g_f32[curr_buf] + 0)  = hvx_vmem(bctx->vtcm_g_raw + 0);
        hvx_vmem(head->g_f32[curr_buf] + 32) = hvx_vmem(bctx->vtcm_g_raw + 32);
        hvx_vmem(head->b_f32[curr_buf] + 0)  = hvx_vmem(bctx->vtcm_b_raw + 0);
        hvx_vmem(head->b_f32[curr_buf] + 32) = hvx_vmem(bctx->vtcm_b_raw + 32);
    } else {
        int32_t offsets[32] __attribute__((aligned(128)));
        for (int k = 0; k < 32; ++k) {
            offsets[k] = k * n_batch * sizeof(float);
        }
        HVX_Vector vv = *(const HVX_Vector *) offsets;
        const size_t rt_g = (size_t) ((const uint8_t *) bctx->vtcm_g_raw + i * sizeof(float));
        const size_t rt_b = (size_t) ((const uint8_t *) bctx->vtcm_b_raw + i * sizeof(float));
        const size_t mu   = 64 * n_batch * sizeof(float);

        Q6_vgather_ARMVw((HVX_Vector *) (head->g_f32[curr_buf] + 0),  rt_g, mu, vv);
        Q6_vgather_ARMVw((HVX_Vector *) (head->g_f32[curr_buf] + 32), rt_g + 32 * n_batch * sizeof(float), mu, vv);
        Q6_vgather_ARMVw((HVX_Vector *) (head->b_f32[curr_buf] + 0),  rt_b, mu, vv);
        Q6_vgather_ARMVw((HVX_Vector *) (head->b_f32[curr_buf] + 32), rt_b + 32 * n_batch * sizeof(float), mu, vv);
    }

    const uint32_t t_chunk = bctx->c * 64;
    const uint32_t valid_tokens = hex_smin(64, bctx->kparams->n_tokens - t_chunk);
    if (valid_tokens < 64) {
        for (uint32_t t = valid_tokens; t < 64; ++t) {
            head->g_f32[curr_buf][t] = 0.0f;
            head->b_f32[curr_buf][t] = 0.0f;
        }
        const HVX_Vector vzero = Q6_V_vzero();
        for (uint32_t t = valid_tokens; t < 64; ++t) {
            for (uint32_t j = 0; j < S_v; j += 32) {
                hvx_vmem(head->q_f32[curr_buf] + t * S_v + j) = vzero;
                hvx_vmem(head->k_f32[curr_buf] + t * S_v + j) = vzero;
                hvx_vmem(head->v_f32[curr_buf] + t * S_v + j) = vzero;
            }
        }
    }

    const HVX_Vector v_g0 = hvx_vmem(head->g_f32[curr_buf] + 0);
    const HVX_Vector v_g1 = hvx_vmem(head->g_f32[curr_buf] + 32);

    HVX_Vector v_gamma0 = hvx_prefix_scan_f32(v_g0, Q6_V_vzero());
    HVX_Vector v_carry  = hvx_splat_last_f32(v_gamma0);
    HVX_Vector v_gamma1 = hvx_prefix_scan_f32(v_g1, v_carry);

    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_neg20 = hvx_vec_splat_f32(-20.0f);

    hvx_vmem(head->gamma) = hvx_vec_f32_to_f16(v_gamma0, v_gamma1);

    HVX_Vector v_l0 = hvx_vec_exp_f32(hvx_clamp_neg20_0(v_gamma0, v_zero, v_neg20));
    HVX_Vector v_l1 = hvx_vec_exp_f32(hvx_clamp_neg20_0(v_gamma1, v_zero, v_neg20));

    hvx_vmem(head->lambda_init + 0)  = v_l0;
    hvx_vmem(head->lambda_init + 32) = v_l1;
    hvx_vmem(head->lambda_init_f16)  = hvx_vec_f32_to_f16(v_l0, v_l1);

    gdn_f32_to_hmx_row_tiles_and_f16(head->k_row_tiles, head->k_prime_row_tiles, head->k_f16,
                                     head->k_f32[curr_buf], head->lambda_init_f16, 64, S_v);
    hmx_interleave_rows_to_tiles(head->k_col_tiles, head->k_f16, 64, S_v, S_v, 0, 64);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_PREP, info);
}

static void gdn_hvx_phase1b_worker(unsigned int n, unsigned int i, void * data) {
    (void) n;
    struct htp_gdn_batch_context * bctx = (struct htp_gdn_batch_context *) data;
    struct htp_thread_trace * tr = &bctx->octx->ctx->trace[i];
    const uint16_t info = (uint16_t) bctx->c;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_PREP, info);

    struct htp_gdn_head_ptrs * head = &bctx->heads[i];
    const uint32_t curr_buf = bctx->curr_buf;
    const uint32_t S_v = bctx->S_v;

    gdn_f32_to_hmx_row_tiles_and_f16(head->q_row_tiles, head->q_prime_row_tiles, NULL,
                                     head->q_f32[curr_buf], head->lambda_init_f16, 64, S_v);

    hmx_interleave_cols_to_tiles(head->k_col_tiles_64x128, head->k_f16, 64, S_v, S_v, 2, 0, 64);

    const uint16_t * gamma_u16 = (const uint16_t *) head->gamma;
    const HVX_Vector v_gamma   = hvx_vmem(head->gamma);

    const HVX_Vector v_zero_f16  = Q6_V_vzero();
    const HVX_Vector v_neg20_f16 = hvx_vec_splat_f16(-20.0f);
    const HVX_Vector v_log2e_f16 = hvx_vec_splat_f16(1.4426950408889634f);
    const HVX_Vector v_one_f16   = hvx_vec_splat_f16(1.0f);

    hvx_vmem(head->decay_m + 0) = Q6_V_vzero();
    hvx_vmem(head->decay_a + 0) = Q6_V_vand_QV(Q6_Q_vsetq2_R(2), v_one_f16);

    for (uint32_t t = 1; t < 63; t += 2) {
        uint32_t t0 = t;
        uint32_t t1 = t + 1;

        HVX_Vector v_gamma_t0  = Q6_Vh_vsplat_R(gamma_u16[t0]);
        HVX_Vector v_gamma_t1  = Q6_Vh_vsplat_R(gamma_u16[t1]);

        HVX_Vector diff0       = hvx_vec_sub_f16_f16(v_gamma_t0, v_gamma);
        HVX_Vector diff1       = hvx_vec_sub_f16_f16(v_gamma_t1, v_gamma);

        HVX_VectorPred p_gt0   = Q6_Q_vcmp_gt_VhfVhf(diff0, v_zero_f16);
        HVX_VectorPred p_gt1   = Q6_Q_vcmp_gt_VhfVhf(diff1, v_zero_f16);

        diff0                  = Q6_V_vmux_QVV(p_gt0, v_zero_f16, diff0);
        diff1                  = Q6_V_vmux_QVV(p_gt1, v_zero_f16, diff1);

        diff0                  = Q6_Vhf_vmax_VhfVhf(v_neg20_f16, diff0);
        diff1                  = Q6_Vhf_vmax_VhfVhf(v_neg20_f16, diff1);

        HVX_Vector diff_log2e0 = hvx_vec_mul_f16_f16(diff0, v_log2e_f16);
        HVX_Vector diff_log2e1 = hvx_vec_mul_f16_f16(diff1, v_log2e_f16);

        HVX_Vector v_exp0      = hvx_vec_exp2_f16(diff_log2e0);
        HVX_Vector v_exp1      = hvx_vec_exp2_f16(diff_log2e1);

        HVX_VectorPred mask_lt0 = Q6_Q_vsetq2_R(2 * t0);
        HVX_VectorPred mask_lt1 = Q6_Q_vsetq2_R(2 * t1);

        HVX_Vector v_m0         = Q6_V_vand_QV(mask_lt0, v_exp0);
        HVX_Vector v_m1         = Q6_V_vand_QV(mask_lt1, v_exp1);

        HVX_VectorPred mask_le0 = Q6_Q_vsetq2_R(2 * (t0 + 1));
        HVX_VectorPred mask_le1 = Q6_Q_vsetq2_R(2 * (t1 + 1));

        HVX_VectorPred mask_diag0 = Q6_Q_and_QQn(mask_le0, mask_lt0);
        HVX_VectorPred mask_diag1 = Q6_Q_and_QQn(mask_le1, mask_lt1);

        HVX_Vector v_a0         = Q6_V_vmux_QVV(mask_diag0, v_one_f16, v_m0);
        HVX_Vector v_a1         = Q6_V_vmux_QVV(mask_diag1, v_one_f16, v_m1);

        hvx_vmem(head->decay_m + t0 * 64) = v_m0;
        hvx_vmem(head->decay_a + t0 * 64) = v_a0;
        hvx_vmem(head->decay_m + t1 * 64) = v_m1;
        hvx_vmem(head->decay_a + t1 * 64) = v_a1;
    }

    {
        HVX_Vector v_gamma_t     = Q6_Vh_vsplat_R(gamma_u16[63]);
        HVX_Vector diff          = hvx_vec_sub_f16_f16(v_gamma_t, v_gamma);
        HVX_VectorPred p_gt      = Q6_Q_vcmp_gt_VhfVhf(diff, v_zero_f16);
        diff                     = Q6_V_vmux_QVV(p_gt, v_zero_f16, diff);
        diff                     = Q6_Vhf_vmax_VhfVhf(v_neg20_f16, diff);

        HVX_Vector diff_log2e    = hvx_vec_mul_f16_f16(diff, v_log2e_f16);
        HVX_Vector v_exp         = hvx_vec_exp2_f16(diff_log2e);

        HVX_VectorPred mask_lt_t = Q6_Q_vsetq2_R(2 * 63);
        HVX_Vector v_m           = Q6_V_vand_QV(mask_lt_t, v_exp);

        HVX_VectorPred mask_le_t = Q6_Q_vcmp_eq_VhVh(v_zero_f16, v_zero_f16);
        HVX_VectorPred mask_diag = Q6_Q_and_QQn(mask_le_t, mask_lt_t);
        HVX_Vector v_a           = Q6_V_vmux_QVV(mask_diag, v_one_f16, v_m);

        hvx_vmem(head->decay_m + 63 * 64) = v_m;
        hvx_vmem(head->decay_a + 63 * 64) = v_a;
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_PREP, info);
}

static void gdn_hvx_phase2_worker(unsigned int n, unsigned int i, void * data) {
    (void) n;
    struct htp_gdn_batch_context * bctx = (struct htp_gdn_batch_context *) data;
    struct htp_thread_trace * tr = &bctx->octx->ctx->trace[i];
    const uint16_t info = (uint16_t) bctx->c;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_SOLVE, info);

    struct htp_gdn_head_ptrs * head = &bctx->heads[i];
    const uint32_t curr_buf = bctx->curr_buf;

    gdn_unpack_64x64_tiles_to_vectors(head->rows_kk, head->kk_tiles);

    gdn_build_inv_l_blocks(
        head->inv_row_tiles,
        head->rows_kk,
        head->decay_m,
        head->b_f32[curr_buf],
        (__fp16 *) head->vtcm_m,
        (__fp16 *) head->vtcm_m + HMX_FP16_TILE_N_ELMS
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_SOLVE, info);
}

static void gdn_hvx_phase3_worker(unsigned int n, unsigned int i, void * data) {
    (void) n;
    struct htp_gdn_batch_context * bctx = (struct htp_gdn_batch_context *) data;
    struct htp_thread_trace * tr = &bctx->octx->ctx->trace[i];
    const uint16_t info = (uint16_t) bctx->c;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_V_PREP, info);

    struct htp_gdn_head_ptrs * head = &bctx->heads[i];
    const uint32_t curr_buf = bctx->curr_buf;
    const uint32_t S_v = bctx->S_v;

    gdn_unpack_64xS_tiles_to_f32(head->v_inter_f32, head->v_inter_tiles, S_v);

    HVX_VectorAlias local_b[2];
    local_b[0].v = hvx_vmem(head->b_f32[curr_buf] + 0);
    local_b[1].v = hvx_vmem(head->b_f32[curr_buf] + 32);

    for (uint32_t t = 0; t < 64; ++t) {
        HVX_Vector vb = hvx_vec_splat_f32(local_b[t / 32].fp32[t % 32]);
        for (uint32_t j = 0; j < S_v; j += 64) {
            HVX_Vector vv0 = hvx_vmem(head->v_f32[curr_buf] + t * S_v + j + 0);
            HVX_Vector vv1 = (j + 32 < S_v) ? hvx_vmem(head->v_f32[curr_buf] + t * S_v + j + 32) : Q6_V_vzero();
            HVX_Vector vi0 = hvx_vmem(head->v_inter_f32 + t * S_v + j + 0);
            HVX_Vector vi1 = (j + 32 < S_v) ? hvx_vmem(head->v_inter_f32 + t * S_v + j + 32) : Q6_V_vzero();

            HVX_Vector vp0 = hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv0, vi0), vb);
            HVX_Vector vp1 = hvx_vec_mul_f32_f32(hvx_vec_sub_f32_f32(vv1, vi1), vb);

            hvx_vmem(head->v_prime_f16 + t * S_v + j) = hvx_vec_f32_to_f16(vp0, vp1);
        }
    }

    hmx_interleave_cols_to_tiles(head->v_prime_col_tiles, head->v_prime_f16, 64, S_v, S_v, 2, 0, 64);

    gdn_unpack_64x64_tiles_to_vectors(head->rows_qk, head->qk_tiles);
    for (uint32_t t = 0; t < 64; ++t) {
        HVX_Vector v_decay_a = hvx_vmem(head->decay_a + t * 64);
        head->rows_a[t]      = hvx_vec_mul_f16_f16(head->rows_qk[t], v_decay_a);
    }
    gdn_pack_64x64_vectors_to_tiles(head->a_row_tiles, head->rows_a);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_V_PREP, info);
}

static void gdn_hvx_phase4_worker(unsigned int n, unsigned int i, void * data) {
    (void) n;
    struct htp_gdn_batch_context * bctx = (struct htp_gdn_batch_context *) data;
    struct htp_thread_trace * tr = &bctx->octx->ctx->trace[i];
    const uint16_t info = (uint16_t) bctx->c;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_D_PREP, info);

    struct htp_gdn_head_ptrs * head = &bctx->heads[i];
    const uint32_t S_v = bctx->S_v;

    gdn_unpack_64xS_tiles_to_f16(head->delta_f16, head->delta_tiles, S_v);
    hmx_interleave_cols_to_tiles(head->delta_col_tiles, head->delta_f16, 64, S_v, S_v, 2, 0, 64);

    const uint16_t * decay_last = (const uint16_t *) (head->decay_a + 63 * 64);
    const HVX_Vector vzero      = Q6_V_vzero();

    for (uint32_t s = 0; s < 64; ++s) {
        HVX_Vector vs         = Q6_Vh_vsplat_R(decay_last[s]);
        HVX_VectorPred p_zero = Q6_Q_vcmp_eq_VhVh(vs, vzero);
        for (uint32_t j = 0; j < S_v; j += 64) {
            HVX_Vector vd   = hvx_vmem(head->delta_f16 + s * S_v + j);
            HVX_Vector prod = hvx_vec_mul_f16_f16(vd, vs);
            hvx_vmem(head->d_f16 + s * S_v + j) = Q6_V_vmux_QVV(p_zero, vzero, prod);
        }
    }

    gdn_pack_d_t_row_tiles(head->d_row_tiles, head->d_f16, S_v, head->vtcm_m, head->vtcm_tmp);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_D_PREP, info);
}

static void gdn_hvx_phase5_worker(unsigned int n, unsigned int i, void * data) {
    (void) n;
    struct htp_gdn_batch_context * bctx = (struct htp_gdn_batch_context *) data;
    struct htp_thread_trace * tr = &bctx->octx->ctx->trace[i];
    const uint16_t info = (uint16_t) bctx->c;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_OUT, info);

    struct htp_gdn_head_ptrs * head = &bctx->heads[i];
    const uint32_t curr_buf = bctx->curr_buf;
    const uint32_t S_v = bctx->S_v;
    const float scale = bctx->scale;

    gdn_unpack_64xS_tiles_to_f32(head->o_inter_f32, head->o_inter_tiles, S_v);
    gdn_unpack_64xS_tiles_to_f32(head->o_intra_f32, head->o_intra_tiles, S_v);

    HVX_Vector vscale = hvx_vec_splat_f32(scale);
    for (uint32_t j = 0; j < 64 * S_v / 32; ++j) {
        HVX_Vector vi = hvx_vmem(head->o_inter_f32 + j * 32);
        HVX_Vector va = hvx_vmem(head->o_intra_f32 + j * 32);
        hvx_vmem(head->o_f32[curr_buf] + j * 32) = hvx_vec_mul_f32_f32(hvx_vec_add_f32_f32(vi, va), vscale);
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_OUT, info);
}

static void gdn_hvx_phase6_worker(unsigned int n, unsigned int i, void * data) {
    (void) n;
    struct htp_gdn_batch_context * bctx = (struct htp_gdn_batch_context *) data;
    struct htp_thread_trace * tr = &bctx->octx->ctx->trace[i];
    const uint16_t info = (uint16_t) bctx->c;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_GDN_STATE, info);

    struct htp_gdn_head_ptrs * head = &bctx->heads[i];
    const uint32_t S_v = bctx->S_v;
    const uint32_t c = bctx->c;
    const uint32_t n_chunks = bctx->kparams->n_chunks;

    gdn_unpack_SxS_tiles_to_f32(head->s_update_f32, head->s_update_tiles, S_v);

    HVX_VectorAlias last_lambda;
    last_lambda.v = hvx_vmem(head->lambda_init + 32);
    HVX_Vector v_l_final = hvx_vec_splat_f32(last_lambda.fp32[31]);

    for (uint32_t j = 0; j < S_v * S_v / 32; ++j) {
        HVX_Vector vs_old = hvx_vmem(head->s_state + j * 32);
        HVX_Vector vsu    = hvx_vmem(head->s_update_f32 + j * 32);
        hvx_vmem(head->s_state + j * 32) = hvx_vec_add_f32_f32(hvx_vec_mul_f32_f32(vs_old, v_l_final), vsu);
    }

    if (c + 1 < n_chunks) {
        gdn_pack_s_col_tiles(head->s_col_tiles, head->s_f16, head->s_state, S_v);
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_GDN_STATE, info);
}


static int gated_delta_net_f32_hmx_chunked(
    struct htp_ops_context * octx,
    const struct htp_gdn_kernel_params * kparams,
    uint32_t row_start,
    uint32_t nrows
) {
    const struct htp_tensor * q         = octx->src[0];
    const struct htp_tensor * k         = octx->src[1];
    const struct htp_tensor * v         = octx->src[2];
    const struct htp_tensor * g         = octx->src[3];
    const struct htp_tensor * beta      = octx->src[4];
    const struct htp_tensor * state     = octx->src[5];
    const struct htp_tensor * dst       = octx->dst;
    const struct htp_tensor * dst_cache = octx->dsts[1];

    const uint32_t S_v        = kparams->S_v;
    const uint32_t H          = kparams->H;
    const uint32_t n_tokens   = kparams->n_tokens;
    const float    scale      = kparams->scale;
    const uint32_t chunk_size = kparams->chunk_size;
    const uint32_t n_chunks   = kparams->n_chunks;
    const uint32_t n_sv_tiles = S_v / 32;

    struct htp_gdn_hmx_vtcm_layout L;
    htp_gdn_hmx_vtcm_layout_build(&L, S_v, chunk_size, kparams->n_heads_batch, kparams->n_threads, kparams->pipeline != 0);

    if (L.total_bytes > octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const vtcm_base = (uint8_t *) octx->ctx->vtcm_base;

    float * vtcm_g_raw[2] = {
        VTCM_LAYOUT_PTR(float, vtcm_base, L.off_g_raw[0]),
        L.pipeline ? VTCM_LAYOUT_PTR(float, vtcm_base, L.off_g_raw[1]) : VTCM_LAYOUT_PTR(float, vtcm_base, L.off_g_raw[0])
    };
    float * vtcm_b_raw[2] = {
        VTCM_LAYOUT_PTR(float, vtcm_base, L.off_b_raw[0]),
        L.pipeline ? VTCM_LAYOUT_PTR(float, vtcm_base, L.off_b_raw[1]) : VTCM_LAYOUT_PTR(float, vtcm_base, L.off_b_raw[0])
    };

    uint8_t * vtcm_scales_1 = VTCM_LAYOUT_PTR(uint8_t, vtcm_base, L.off_scales_1);
    hmx_init_column_scales(vtcm_scales_1, Q6_V_vsplat_R(0x3c00));

    hmx_queue_t  hmx_q = octx->ctx->hmx_queue;
    dma_queue *  dma_q = octx->ctx->dma[0];
    work_queue_t wp    = octx->ctx->work_queue;

    struct htp_gdn_head_ptrs heads[8];
    struct htp_gdn_hmx_gemm_task gemm_tasks[8][9];

    uint32_t n_batch = 1;
    for (uint32_t r = row_start; r < row_start + nrows; r += n_batch) {
        const uint32_t head_in_seq         = fastmodulo(r, H, &kparams->div_H);
        const uint32_t iv3                 = fastdiv(r, &kparams->div_H);
        const uint32_t heads_left_in_seq   = H - head_in_seq;
        const uint32_t heads_left_in_range = (row_start + nrows) - r;
        n_batch = hex_smin((uint32_t) kparams->n_heads_batch, hex_smin(heads_left_in_seq, heads_left_in_range));

        for (uint32_t h = 0; h < n_batch; ++h) {
            gdn_init_head_ptrs(&heads[h], &L, vtcm_base, h, head_in_seq, iv3,
                               q, k, v, state, dst, dst_cache, kparams, S_v, H, n_tokens, chunk_size);
        }

        struct htp_gdn_batch_context bctx;
        bctx.heads      = heads;
        bctx.vtcm_g_raw = NULL;
        bctx.vtcm_b_raw = NULL;
        bctx.curr_buf   = 0;
        bctx.c          = 0;
        bctx.n_batch    = n_batch;
        bctx.S_v        = S_v;
        bctx.scale      = scale;
        bctx.octx       = octx;
        bctx.kparams    = kparams;

        for (uint32_t h = 0; h < n_batch; ++h) {
            dma_queue_push(dma_q, dma_make_data(heads[h].s_state, heads[h].state_in_dma),
                           S_v * sizeof(float), S_v * sizeof(float), S_v * sizeof(float), S_v);
        }
        for (uint32_t h = 0; h < n_batch; ++h) {
            dma_queue_pop(dma_q);
        }

        if (n_chunks > 0) {
            work_queue_run(wp, gdn_hvx_init_state_worker, &bctx, n_batch);

            const uint32_t chunk0_tokens = hex_smin(chunk_size, n_tokens);
            for (uint32_t h = 0; h < n_batch; ++h) {
                gdn_dma_push_chunk_inputs(dma_q, heads[h].q_f32[0], heads[h].k_f32[0], heads[h].v_f32[0],
                                          q, k, v, heads[h].iq3, heads[h].iq1, heads[h].ik3, heads[h].ik1,
                                          heads[h].iv3, heads[h].iv1, 0, chunk0_tokens, S_v);
            }
            gdn_dma_push_chunk_gb(dma_q, vtcm_g_raw[0], vtcm_b_raw[0], g, beta, iv3, head_in_seq, 0, chunk0_tokens, n_batch);
        }

        for (uint32_t c = 0; c < n_chunks; ++c) {
            const uint32_t curr_buf = c & 1;
            const uint32_t next_buf = (c + 1) & 1;
            const uint32_t t_chunk  = c * chunk_size;

            bctx.curr_buf   = curr_buf;
            bctx.c          = c;
            bctx.vtcm_g_raw = vtcm_g_raw[curr_buf];
            bctx.vtcm_b_raw = vtcm_b_raw[curr_buf];

            for (uint32_t h = 0; h < n_batch; ++h) {
                dma_queue_pop(dma_q);
                dma_queue_pop(dma_q);
                dma_queue_pop(dma_q);
            }
            dma_queue_pop(dma_q);
            dma_queue_pop(dma_q);

            if (c + 1 < n_chunks) {
                const uint32_t next_t_chunk = (c + 1) * chunk_size;
                const uint32_t next_tokens  = hex_smin(chunk_size, n_tokens - next_t_chunk);
                for (uint32_t h = 0; h < n_batch; ++h) {
                    gdn_dma_push_chunk_inputs(dma_q, heads[h].q_f32[next_buf], heads[h].k_f32[next_buf], heads[h].v_f32[next_buf],
                                              q, k, v, heads[h].iq3, heads[h].iq1, heads[h].ik3, heads[h].ik1,
                                              heads[h].iv3, heads[h].iv1, next_t_chunk, next_tokens, S_v);
                }
                gdn_dma_push_chunk_gb(dma_q, vtcm_g_raw[next_buf], vtcm_b_raw[next_buf],
                                      g, beta, iv3, head_in_seq, next_t_chunk, next_tokens, n_batch);
            }

            if (c > 0) {
                for (uint32_t h = 0; h < n_batch; ++h) {
                    dma_queue_pop(dma_q);
                }
            }

            work_queue_run(wp, gdn_hvx_phase1a_worker, &bctx, n_batch);

            for (uint32_t h = 0; h < n_batch; ++h) {
                htp_gdn_push_hmx_gemm_task(hmx_q, &gemm_tasks[h][0], heads[h].k_row_tiles, heads[h].k_col_tiles, heads[h].kk_tiles, 2, 2, n_sv_tiles, vtcm_scales_1);
            }
            for (uint32_t h = 0; h < n_batch; ++h) {
                htp_gdn_push_hmx_gemm_task(hmx_q, &gemm_tasks[h][2], heads[h].k_prime_row_tiles, heads[h].s_col_tiles, heads[h].v_inter_tiles, 2, n_sv_tiles, n_sv_tiles, vtcm_scales_1);
            }

            work_queue_run(wp, gdn_hvx_phase1b_worker, &bctx, n_batch);

            for (uint32_t h = 0; h < n_batch; ++h) {
                hmx_queue_pop(hmx_q);
            }

            for (uint32_t h = 0; h < n_batch; ++h) {
                htp_gdn_push_hmx_gemm_task(hmx_q, &gemm_tasks[h][1], heads[h].q_row_tiles, heads[h].k_col_tiles, heads[h].qk_tiles, 2, 2, n_sv_tiles, vtcm_scales_1);
            }
            for (uint32_t h = 0; h < n_batch; ++h) {
                htp_gdn_push_hmx_gemm_task(hmx_q, &gemm_tasks[h][3], heads[h].q_prime_row_tiles, heads[h].s_col_tiles, heads[h].o_inter_tiles, 2, n_sv_tiles, n_sv_tiles, vtcm_scales_1);
            }

            work_queue_run(wp, gdn_hvx_phase2_worker, &bctx, n_batch);

            for (uint32_t h = 0; h < n_batch; ++h) {
                hmx_queue_pop(hmx_q);
            }
            for (uint32_t h = 0; h < n_batch; ++h) {
                hmx_queue_pop(hmx_q);
            }

            for (uint32_t h = 0; h < n_batch; ++h) {
                htp_gdn_push_hmx_gemm_task(
                    hmx_q, &gemm_tasks[h][7],
                    (__fp16 *) heads[h].vtcm_m,
                    heads[h].inv_row_tiles + 0 * HMX_FP16_TILE_N_ELMS,
                    (__fp16 *) heads[h].vtcm_tmp,
                    1, 1, 1, vtcm_scales_1
                );
            }
            for (uint32_t h = 0; h < n_batch; ++h) {
                htp_gdn_push_hmx_gemm_task(
                    hmx_q, &gemm_tasks[h][8],
                    (__fp16 *) heads[h].vtcm_m + HMX_FP16_TILE_N_ELMS,
                    (__fp16 *) heads[h].vtcm_tmp,
                    heads[h].inv_row_tiles + 2 * HMX_FP16_TILE_N_ELMS,
                    1, 1, 1, vtcm_scales_1
                );
            }

            work_queue_run(wp, gdn_hvx_phase3_worker, &bctx, n_batch);

            for (uint32_t h = 0; h < n_batch; ++h) {
                hmx_queue_pop(hmx_q);
            }
            for (uint32_t h = 0; h < n_batch; ++h) {
                hmx_queue_pop(hmx_q);
            }
            for (uint32_t h = 0; h < n_batch; ++h) {
                hmx_queue_pop(hmx_q);
            }

            for (uint32_t h = 0; h < n_batch; ++h) {
                htp_gdn_push_hmx_gemm_task(hmx_q, &gemm_tasks[h][4], heads[h].inv_row_tiles, heads[h].v_prime_col_tiles, heads[h].delta_tiles, 2, n_sv_tiles, 2, vtcm_scales_1);
            }

            for (uint32_t h = 0; h < n_batch; ++h) {
                hmx_queue_pop(hmx_q);
            }

            work_queue_run(wp, gdn_hvx_phase4_worker, &bctx, n_batch);

            for (uint32_t h = 0; h < n_batch; ++h) {
                htp_gdn_push_hmx_gemm_task(hmx_q, &gemm_tasks[h][5], heads[h].a_row_tiles, heads[h].delta_col_tiles, heads[h].o_intra_tiles, 2, n_sv_tiles, 2, vtcm_scales_1);
            }
            for (uint32_t h = 0; h < n_batch; ++h) {
                htp_gdn_push_hmx_gemm_task(hmx_q, &gemm_tasks[h][6], heads[h].d_row_tiles, heads[h].k_col_tiles_64x128, heads[h].s_update_tiles, n_sv_tiles, n_sv_tiles, 2, vtcm_scales_1);
            }

            for (uint32_t h = 0; h < n_batch; ++h) {
                hmx_queue_pop(hmx_q);
            }

            work_queue_run(wp, gdn_hvx_phase5_worker, &bctx, n_batch);

            const uint32_t valid_tokens = hex_smin(chunk_size, n_tokens - t_chunk);
            for (uint32_t h = 0; h < n_batch; ++h) {
                const dma_addr_t attn_chunk_dma = dst->data +
                    ((uint64_t) heads[h].iv3 * n_tokens * H + (uint64_t) t_chunk * H + heads[h].iv1) * S_v * sizeof(float);
                dma_queue_push(dma_q, dma_make_data(attn_chunk_dma, heads[h].o_f32[curr_buf]),
                               dst->nb[1], S_v * sizeof(float), S_v * sizeof(float), valid_tokens);
            }

            for (uint32_t h = 0; h < n_batch; ++h) {
                hmx_queue_pop(hmx_q);
            }

            work_queue_run(wp, gdn_hvx_phase6_worker, &bctx, n_batch);
        }

        if (n_chunks > 0) {
            for (uint32_t h = 0; h < n_batch; ++h) {
                dma_queue_pop(dma_q);
            }
        }

        for (uint32_t h = 0; h < n_batch; ++h) {
            dma_queue_push(dma_q, dma_make_data(heads[h].state_out_dma, heads[h].s_state),
                           S_v * sizeof(float), S_v * sizeof(float), S_v * sizeof(float), S_v);
        }
        for (uint32_t h = 0; h < n_batch; ++h) {
            dma_queue_pop(dma_q);
        }
    }

    dma_queue_flush(dma_q);
    return HTP_STATUS_OK;
}

MD_HOTZ
int op_gated_delta_net(struct htp_ops_context * octx) {
    const struct htp_tensor * q     = octx->src[0];
    const struct htp_tensor * k     = octx->src[1];
    const struct htp_tensor * v     = octx->src[2];
    const struct htp_tensor * g     = octx->src[3];
    const struct htp_tensor * beta  = octx->src[4];
    const struct htp_tensor * state = octx->src[5];
    const struct htp_tensor * dst   = octx->dst;

    if (q->type != HTP_TYPE_F32 || k->type != HTP_TYPE_F32 || v->type != HTP_TYPE_F32 ||
        g->type != HTP_TYPE_F32 || beta->type != HTP_TYPE_F32 || state->type != HTP_TYPE_F32 ||
        dst->type != HTP_TYPE_F32) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint32_t S_v      = v->ne[0];
    const uint32_t H        = v->ne[1];
    const uint32_t n_tokens = v->ne[2];
    const uint32_t n_seqs   = v->ne[3];
    const uint32_t K        = octx->op_params[0];

    if (S_v == 0 || S_v > HTP_GDN_MAX_SV || H == 0 || n_tokens == 0 || n_seqs == 0) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if ((g->ne[0] != 1 && g->ne[0] != S_v) || beta->ne[0] != 1) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (q->ne[0] != S_v || k->ne[0] != S_v || q->ne[1] == 0 || k->ne[1] == 0 ||
        q->ne[2] != n_tokens || k->ne[2] != n_tokens || q->ne[3] == 0 || k->ne[3] == 0 ||
        (n_seqs % q->ne[3]) != 0 || (n_seqs % k->ne[3]) != 0) {
        return HTP_STATUS_NO_SUPPORT;
    }
    // state holds s0 only: [S_v, S_v, H, n_seqs]
    if (state->ne[0] != S_v || state->ne[1] != S_v || state->ne[2] != H || state->ne[3] != n_seqs) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (dst->ne[0] != S_v * H || dst->ne[1] != n_tokens * n_seqs + S_v * n_seqs * K) {
        return HTP_STATUS_NO_SUPPORT;
    }

    for (int i = 0; i < 5; i++) {
        if (htp_tensor_is_extended(octx->src[i])) {
            return HTP_STATUS_NO_SUPPORT;
        }
    }
    if (htp_tensor_is_extended(octx->dst)) {
        return HTP_STATUS_NO_SUPPORT;
    }
    if (octx->dsts[1]) {
        const struct htp_tensor * dst_cache = octx->dsts[1];
        if (dst_cache->type != HTP_TYPE_F32 || htp_tensor_is_extended(dst_cache)) {
            return HTP_STATUS_NO_SUPPORT;
        }
    }

    const struct htp_gdn_kernel_params * kparams = (const struct htp_gdn_kernel_params *) octx->kernel_params;
    struct htp_gdn_kernel_params kparams_local;
    if (!kparams || kparams->S_v == 0) {
        const uint32_t rq3 = n_seqs / q->ne[3];
        const uint32_t rk3 = n_seqs / k->ne[3];
        const uint32_t total_rows = H * n_seqs;
        uint32_t n_threads = (total_rows < octx->n_threads) ? total_rows : octx->n_threads;
        if (n_threads == 0) {
            n_threads = 1;
        }

        memset(&kparams_local, 0, sizeof(kparams_local));
        kparams_local.n_threads           = n_threads;
        kparams_local.S_v                 = S_v;
        kparams_local.H                   = H;
        kparams_local.n_tokens            = n_tokens;
        kparams_local.n_seqs              = n_seqs;
        kparams_local.K                   = K;
        kparams_local.total_rows          = total_rows;
        kparams_local.rows_per_thread     = (total_rows + n_threads - 1) / n_threads;
        const bool can_use_hmx = (octx->ctx->hmx_enabled) &&
                                 (S_v % 64 == 0) &&
                                 (n_tokens >= HTP_GDN_MIN_TOKENS) &&
                                 (g->ne[0] == 1) &&
                                 (K == 1);

        struct htp_gdn_hmx_vtcm_layout hmx_layout_local;
        struct htp_gdn_vtcm_layout hvx_layout_local;
        uint32_t n_heads_batch = 1;

        if (can_use_hmx && htp_gdn_hmx_solve_layout(&hmx_layout_local, S_v, HTP_GDN_CHUNK_SIZE, total_rows, octx->ctx->vtcm_size, n_threads, true, &n_heads_batch)) {
            kparams_local.kernel_type     = HTP_GDN_KERNEL_HMX_CHUNKED;
            kparams_local.pipeline        = hmx_layout_local.pipeline ? 1 : 0;
            kparams_local.chunk_size      = HTP_GDN_CHUNK_SIZE;
            kparams_local.n_chunks        = (n_tokens + HTP_GDN_CHUNK_SIZE - 1) / HTP_GDN_CHUNK_SIZE;
            kparams_local.n_heads_batch   = (uint16_t) n_heads_batch;
            kparams_local.vtcm_size       = (uint32_t) hmx_layout_local.total_bytes;
            kparams_local.state_aligned   = (uint32_t) hmx_layout_local.state_f32_bytes;
            kparams_local.vtcm_per_thread = (uint32_t) (hmx_layout_local.total_bytes / (n_threads > 0 ? n_threads : 1));
        } else {
            htp_gdn_vtcm_layout_build(&hvx_layout_local, S_v, n_threads);
            kparams_local.kernel_type     = HTP_GDN_KERNEL_HVX_RECURRENT;
            kparams_local.pipeline        = 0;
            kparams_local.n_heads_batch   = 1;
            kparams_local.state_aligned   = (uint32_t) hvx_layout_local.state_aligned;
            kparams_local.vtcm_per_thread = (uint32_t) hvx_layout_local.bytes_per_thread;
            kparams_local.vtcm_size       = (uint32_t) hvx_layout_local.total_bytes;
        }
        kparams_local.kda                 = (g->ne[0] == S_v) ? 1 : 0;
        kparams_local.scale               = 1.0f / sqrtf((float) S_v);
        kparams_local.state_seq_stride    = (uint32_t) (state->nb[3] / sizeof(float));
        kparams_local.state_size_per_snap = S_v * S_v * H * n_seqs;

        kparams_local.div_H         = init_fastdiv_values(H);
        kparams_local.div_q1        = init_fastdiv_values(q->ne[1]);
        kparams_local.div_k1        = init_fastdiv_values(k->ne[1]);
        kparams_local.div_rq3       = init_fastdiv_values(rq3);
        kparams_local.div_rk3       = init_fastdiv_values(rk3);
        kparams_local.div_n_threads = init_fastdiv_values(n_threads);

        kparams = &kparams_local;
    }

    const uint32_t total_rows = kparams->total_rows;
    uint32_t row_start = 0;
    uint32_t nrows     = total_rows;

    if (octx->ctx->mdev.count > 1) {
        const bool can_split = htp_tensor_mdev_data_aligned(dst) &&
                               ((dst->nb[1] & (HTP_TENSOR_MDEV_LINE_SIZE - 1)) == 0);
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(
            total_rows,
            can_split ? 1 : 0,
            octx->ctx->mdev.idx,
            octx->ctx->mdev.count,
            &octx->ctx->mdev.count_div
        );
        row_start = range.start;
        nrows     = range.count;
    } else if (octx->op_params[1] != 0) {
        row_start = octx->op_params[1];
        nrows     = octx->op_params[2];
    }

    if (nrows == 0) {
        return HTP_STATUS_OK;
    }

    if (kparams->kernel_type == HTP_GDN_KERNEL_HMX_CHUNKED) {
        return gated_delta_net_f32_hmx_chunked(octx, kparams, row_start, nrows);
    }

    const uint32_t n_threads = (nrows < kparams->n_threads) ? nrows : kparams->n_threads;

    struct htp_gdn_context gctx;
    gctx.octx      = octx;
    gctx.kparams   = kparams;
    gctx.row_start = row_start;
    gctx.nrows     = nrows;
    gctx.vtcm_base = octx->ctx->vtcm_base;

    htp_gdn_vtcm_layout_build(&gctx.layout, S_v, n_threads);

    if (gctx.layout.total_bytes > octx->ctx->vtcm_size) {
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    FARF(HIGH, "gated-delta-net-f32: q(%ux%ux%ux%u) k(%ux%ux%ux%u) v(%ux%ux%ux%u) state(%ux%ux%ux%u) -> (%ux%ux%ux%u) : "
         "vtcm-size %zu n_threads %u\n",
         q->ne[0], q->ne[1], q->ne[2], q->ne[3],
         k->ne[0], k->ne[1], k->ne[2], k->ne[3],
         v->ne[0], v->ne[1], v->ne[2], v->ne[3],
         state->ne[0], state->ne[1], state->ne[2], state->ne[3],
         dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3],
         gctx.layout.total_bytes, n_threads);

    const uint32_t md_ns = kparams->n_heads_batch;   // memdec: row-split decode (set by the host, md-gdn.h)
    if (md_gdnrec_run(&gctx, n_tokens, md_ns)) {      // memdec: state from the agent's records
    } else if (n_tokens == 1 && md_ns > 1 && !kparams->kda && (S_v % (8 * md_ns)) == 0 && row_start == 0 &&
        (size_t) 2 * S_v * S_v * sizeof(float) / md_ns * octx->n_threads <= octx->ctx->vtcm_size) {
        const uint32_t nt = MIN(octx->n_threads, nrows * md_ns);
        work_queue_run(octx->ctx->work_queue, gated_delta_net_f32_tg_rows_thread, &gctx, nt);
    } else if (n_tokens == 1) {
        work_queue_run(octx->ctx->work_queue, gated_delta_net_f32_tg_thread, &gctx, n_threads);
    } else {
        work_queue_run(octx->ctx->work_queue, gated_delta_net_f32_pp_thread, &gctx, n_threads);
    }

    return HTP_STATUS_OK;
}

// the default GDN state-update kernel as a kernel-variant-library entry (registry id gdn.default, kvl_gdn_fn): S_v 128, rows [0, nr)
MD_HOT(080) void kvl_def_gdn(float * s, float * o, const float * q, const float * k, const float * v, const float * g, float beta, float scale, uint32_t nr) {
    gdn_step_scalar_rows_f32(s, o, q, k, v, g, beta, scale, 128, nr);
}
