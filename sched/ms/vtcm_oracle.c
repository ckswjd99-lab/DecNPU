// Host build of the DSP runtime's VTCM layout code, so the plan validator (vtcm_check.py) uses the runtime's own functions:
// htp_mm_hvx_vtcm_layout_build / sizes (htp/matmul-ops.h) and md_pf_plan_op (htp/memdec.c, extracted by vtcm_check.py at build time).
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "htp-ops.h"
#include "memdec.h"
#include "matmul-ops.h"
#include "md_plan_op.inc"   // generated: md_pf_plan_op copied from htp/memdec.c

uint64_t o_layout(int kernel_type, int K, int act_nrows, int n_threads, uint64_t dst_row, uint64_t src0_row, uint64_t act_row,
                  uint64_t bias_row, int n_prefetch, int fused_nx) {
    struct htp_mm_hvx_vtcm_layout L;
    htp_mm_hvx_vtcm_layout_build(&L, kernel_type, HTP_TYPE_Q4_0, K, act_nrows, n_threads, dst_row, src0_row, act_row, bias_row, n_prefetch, false, fused_nx);
    return L.total_bytes;
}
// solver used by the host for the tiled non-NX branch (htp_mm_hvx_solve_vtcm_params); returns total or 0 if no solution
uint64_t o_solve(int kernel_type, int K, int act_nrows, int n_threads, uint64_t dst_row, uint64_t src0_row, uint64_t act_row,
                 uint64_t bias_row, int n_prefetch, uint64_t budget) {
    struct htp_mm_hvx_vtcm_layout L; uint32_t mc;
    if (!htp_mm_hvx_solve_vtcm_params(kernel_type, HTP_TYPE_Q4_0, K, act_nrows, n_threads, dst_row, src0_row, act_row, bias_row, n_prefetch, budget, &L, &mc)) return 0;
    return L.total_bytes;
}
uint64_t o_act_row(int K) { return htp_mm_q8_0_tiled_row_size(K); }
uint64_t o_round(uint64_t x, uint64_t a) { return hex_round_up(x, a); }
int o_kt_row(void) { return HTP_MM_KERNEL_HVX_QUANT_ROW; }
int o_kt_block(void) { return HTP_MM_KERNEL_HVX_QUANT_BLOCK; }
int o_qk_tiled(void) { return QK_Q8_0_TILED; }
int o_plan_ok(int opcode, int K, int N0, int N1, int N2, int n_w, int split, int pair, int max_units) {
    static struct htp_tensor tens[16]; struct htp_op_desc op; struct md_pf_plan p;
    memset(&op, 0, sizeof op); memset(tens, 0, sizeof tens); memset(&p, 0, sizeof p);
    struct htp_mm_kernel_params * kp = (struct htp_mm_kernel_params *) op.kernel_params; kp->kernel_type = HTP_MM_KERNEL_HVX_QUANT_ROW;
    op.opcode = opcode;
    for (int i = 0; i < HTP_OP_MAX_INPUTS; i++) op.src[i] = 0xffff;
    for (int i = 0; i < HTP_OP_MAX_OUTPUTS; i++) op.dst[i] = 0xffff;
    const int Ns[3] = { N0, N1, N2 };
    for (int w = 0; w < n_w; w++) {
        op.src[w] = 1 + w; op.dst[opcode == HTP_OP_MUL_MAT_NX ? w : 0] = 8 + w;
        tens[1 + w].type = HTP_TYPE_Q4_0; tens[1 + w].ne[0] = K; tens[1 + w].ne[1] = Ns[w]; tens[1 + w].ne[2] = tens[1 + w].ne[3] = 1;
        tens[1 + w].data = 0x10000000; tens[1 + w].flags = split ? HTP_TENSOR_MD_SPLIT : 0;
    }
    op.src[n_w] = 6; tens[6].type = HTP_TYPE_F32; tens[6].ne[0] = K; tens[6].ne[1] = tens[6].ne[2] = tens[6].ne[3] = 1;
    if (opcode == HTP_OP_MUL_MAT_NX) kp->n_weights = n_w;
    return md_pf_plan_op(&p, &op, tens, max_units, 0, pair);
}
