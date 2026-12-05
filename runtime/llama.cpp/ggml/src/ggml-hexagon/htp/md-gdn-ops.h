#ifndef HTP_MD_GDN_OPS_H
#define HTP_MD_GDN_OPS_H

// memdec: decode-step ops for the gated-delta-net (GDN) layers of Qwen3.5 (one sequence, one token).
// Shared between the host (ggml-hexagon.cpp, md-gdn.h) and the DSP (md-gdn-ops.c).

#include <stdint.h>

// HTP_OP_MD_CONVSTEP kernel_params
#define HTP_MD_CONVSTEP_SILU 1u   // dst0 = silu(conv) (the SILU node that follows SSM_CONV is folded in)

struct htp_md_convstep_params {
    uint32_t flags;    // HTP_MD_CONVSTEP_*
    uint32_t n_ch;     // conv channels C (multiple of 32)
    uint32_t d_conv;   // 4
};

// HTP_OP_MD_GDNPREP: the small ops between the conv step and GATED_DELTA_NET in one dispatch:
//   q = scale(rms_norm(q_conv)), k = scale(rms_norm(k_conv)) (the GDN l2 norm), g = softplus(alpha + dt) * a, b = sigmoid(beta)
//   src: q_conv, k_conv (views [S, H]), alpha [H], dt [H], a [H], beta [H]; dst: q, k, g, b
struct htp_md_gdnprep_params {
    float eps_q, scale_q, bias_q;
    float eps_k, scale_k, bias_k;
};

// HTP_OP_MD_GNORM: gated output norm rms_norm_mul(o, w) * silu(z) (RMS_NORM+MUL, SILU, MUL in one dispatch)
//   src: o [S, H], w [S], z [S, H]; dst: out [S, H]
struct htp_md_gnorm_params {
    float eps;
};

// HTP_OP_MD_ROWNORM: RMS_NORM then MUL by a broadcast weight row (two roundings, as the unfused pair), strided rows in
//   src: x [S, R] (any nb[1]), w [S]; dst: out [S, R]   (attention q norm of Qwen3.5: x is a view of the joint q / gate rows)
// HTP_OP_MD_GATEMUL: out = a * sigmoid(g) (CONT + SIGMOID + MUL of the attention output gate)
//   src: a, g; dst: out, each read / written as R rows of S floats with the row strides of the params
struct htp_md_rownorm_params {
    float eps;
};
struct htp_md_gatemul_params {
    uint32_t S, R;
    uint32_t nb_a, nb_g, nb_o;
};

#ifndef __cplusplus
struct htp_ops_context;
int op_md_rownorm(struct htp_ops_context * octx);
int op_md_gatemul(struct htp_ops_context * octx);
int op_md_gdnprep(struct htp_ops_context * octx);
int op_md_gnorm(struct htp_ops_context * octx);
int op_md_convstep(struct htp_ops_context * octx);
int op_md_rssync(struct htp_ops_context * octx);
int op_md_gdn_delta(struct htp_ops_context * octx);
#endif

#endif // HTP_MD_GDN_OPS_H
