// memdec: decode-step ops for the gated-delta-net (GDN) layers of Qwen3.5 (one sequence, one token).
//
// HTP_OP_MD_CONVSTEP replaces, per GDN layer, the stock chain
//   GET_ROWS(conv cache, rs_s_copy) -> CONCAT(conv_states, x^T) -> CPY(conv_input[:, 1:4] -> conv cache) -> SSM_CONV [-> SILU]
// with one dispatch: the 3-tap conv window of the source cell and the new input x are DMA-ed into VTCM once, the
// 4-tap causal conv is computed in tap-major form, and the shifted window [s1, s2, x] is written back to the cache row.
//   src0 conv cache [3*C, n_cells] F32 (row = cell; per channel 3 consecutive taps), src1 rs_s_copy I32 (src0 row of
//   the source cell), src2 x (view [1, C], nb[1] = 4), src3 conv kernel [4, C] F32;
//   dst0 conv output [C] F32 (SILU applied with HTP_MD_CONVSTEP_SILU), dst1 conv cache row to write (view [3*C]) F32.
// Numerics: products and the add tree are those of ssm-conv.c hvx_ssm_conv_decode_4 (p_t = qf32(x_t * w_t),
// out = (p0 + p1) + (p2 + p3)); the stock kernel only applies them in channel-major lanes and deals the products into
// tap-major vectors afterwards, which is a lane permutation of the same element-wise operations.
// Two phases: A = every thread loads its channel slice and computes into VTCM, B = write-back, so outputs may alias inputs. SILU is the
// element-wise sequence of unary-ops.c silu_f32. Outputs are bit-identical to the stock chain.
//
// md_gdn_delta: GATED_DELTA_NET dispatch. When the host dropped the state GET_ROWS (src6 = state cache [S*S*H,
// n_cells], src7 = rs_s_copy), the delta-net kernel reads the state row of the source cell in place (its per-head
// DMA fetch / write-back is unchanged; heads are disjoint, so reading and writing the same cell row is safe).

#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-function"

#include "md-hot.h"   // MD_HOTZ
#include "md-convperm.h"   // kernels.conv perm (sched/tools/hvx/benes.py)
#include <HAP_farf.h>
#include <hexagon_protos.h>
#include <hexagon_types.h>
#include <string.h>

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "dma-queue.h"
#include "hex-profile.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "hvx-utils.h"
#include "hvx-sigmoid.h"
#include "hvx-norm.h"
#include "hvx-scale.h"
#include <math.h>
#include "md-gdn-ops.h"
#include "md-diag.h"
#include "md-step.h"
#include "md-trace.h"
#include "kvl/kvl.h"   // kernels.kvl.conv / silu (md_kvl[KVL_CONV] / md_kvl[KVL_SILU])

// copy of ssm-conv.c hvx_ssm_conv_decode_4 (static there): the stock decode arithmetic on the [4, n] window
static inline void md_ssm_conv_decode_4(const float * x, const float * w, float * out, uint32_t n_ch) {
    for (uint32_t cb = 0; cb < n_ch; cb += VLEN_FP32) {
        const float * xp = x + cb * 4;
        const float * wp = w + cb * 4;

        HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(xp +  0), *(const HVX_Vector *)(wp +  0));
        HVX_Vector p1 = Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(xp + 32), *(const HVX_Vector *)(wp + 32));
        HVX_Vector p2 = Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(xp + 64), *(const HVX_Vector *)(wp + 64));
        HVX_Vector p3 = Q6_Vqf32_vmpy_VsfVsf(*(const HVX_Vector *)(xp + 96), *(const HVX_Vector *)(wp + 96));

        HVX_VectorPair p01 = Q6_W_vdeal_VVR(p1, p0, -4);
        HVX_VectorPair p23 = Q6_W_vdeal_VVR(p3, p2, -4);

        HVX_VectorPair q02 = Q6_W_vdeal_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -4);
        HVX_VectorPair q13 = Q6_W_vdeal_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -4);

        HVX_Vector a = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(q02), Q6_V_lo_W(q13));
        HVX_Vector b = Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_hi_W(q02), Q6_V_hi_W(q13));

        *(HVX_Vector *)(out + cb) = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a, b));
    }
}

// SiLU of the conv output, n floats (n % 32 == 0), out = x * sigmoid(x). The same per-vector operations as hvx_sigmoid_f32_aa followed
// hvx_mul_f32_aaa (hvx_vec_fast_sigmoid_f32_guard, then HVX_OP_MUL_F32 of hvx-arith.h, the multiply of hvx_mul_f32_aaa on both chips), on four independent vectors per iteration so that their
// dependency chains (about 25 dependent qf32 operations each, measured 76 us per worker per step on v75 0.8B, record 222) overlap; one pass instead of two.
// Bit-identical by construction (each lane sees the same instruction sequence on the same value).
#if __HVX_ARCH__ < 79   // the multiply of hvx_mul_f32_aaa (hvx-arith.h HVX_OP_MUL_F32, undefined at the end of that header)
#define MD_SILU_MUL(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b))
#else
#define MD_SILU_MUL(a, b) Q6_Vsf_vmpy_VsfVsf(a, b)
#endif
MD_HOTZ
static void md_silu4_f32(float * restrict out, const float * restrict x, uint32_t n) {
    const HVX_Vector one = hvx_vec_splat_f32(1.f), max_exp = hvx_vec_splat_f32(87.f), min_exp = hvx_vec_splat_f32(-87.f);
    const HVX_Vector * vx = (const HVX_Vector *) x; HVX_Vector * vo = (HVX_Vector *) out;
    const uint32_t nv = n / 32;   // n % 32 == 0 (conv slices are 32-channel blocks)
    uint32_t i = 0;
    for (; i + 4 <= nv; i += 4) {
        const HVX_Vector a = vx[i], b = vx[i + 1], c = vx[i + 2], d = vx[i + 3];
        const HVX_Vector sa = hvx_vec_fast_sigmoid_f32_guard(a, one, max_exp, min_exp), sb = hvx_vec_fast_sigmoid_f32_guard(b, one, max_exp, min_exp);
        const HVX_Vector sc = hvx_vec_fast_sigmoid_f32_guard(c, one, max_exp, min_exp), sd = hvx_vec_fast_sigmoid_f32_guard(d, one, max_exp, min_exp);
        vo[i] = MD_SILU_MUL(a, sa);
        vo[i + 1] = MD_SILU_MUL(b, sb);
        vo[i + 2] = MD_SILU_MUL(c, sc);
        vo[i + 3] = MD_SILU_MUL(d, sd);
    }
    for (; i < nv; i++) vo[i] = MD_SILU_MUL(vx[i], hvx_vec_fast_sigmoid_f32_guard(vx[i], one, max_exp, min_exp));
}

// the conv unit's two kernels through the kernel variant library. kernels.kvl.conv = the 4-tap conv step of the gathers form (md_ssm_conv_decode_4
// on the gathered [4, n] window; kernels.conv perm has no such call, so a selection there is unresolved), kernels.kvl.silu = the SiLU of the conv output (both forms).
// sel 0 = the default kernels below (registry conv4.default / silu.default). Preconditions: conv n % (32 x blocks per iteration of the variant, axes bpi=<b>) == 0
// for this worker's channel slice, silu n % 32 == 0. An unresolved selection runs the default and ends the batch (kvl.h: step failure 48 / pf fail 129).
static inline uint32_t md_conv4_bpi(uint8_t sel) {
    if (!sel || sel > kvl_registry_n) return 1;
    const char * a = strstr(kvl_registry[sel - 1].axes, "bpi=");
    return (a && a[4] >= '1' && a[4] <= '9') ? (uint32_t) (a[4] - '0') : 1;
}
static inline void md_conv4(const struct htp_context * ctx, const float * x, const float * w, float * out, uint32_t n) {
    const uint8_t sel = ctx->md_kvl[KVL_CONV];
    const kvl_conv_fn f = (kvl_conv_fn) kvl_sel_req(sel, 0, n % (32u * md_conv4_bpi(sel)) == 0);
    if (f) f(x, w, out, n); else md_ssm_conv_decode_4(x, w, out, n);
}
static inline void md_silu(const struct htp_context * ctx, float * out, const float * x, uint32_t n) {
    const kvl_silu_fn f = (kvl_silu_fn) kvl_sel_req(ctx->md_kvl[KVL_SILU], 0, (n & 31u) == 0);
    if (f) f(out, x, n); else md_silu4_f32(out, x, n);
}

// (plan kernels.conv perm, md_kvl[HTP_KVL_SLOT_CONV] = 1): the conv step of n channels without gathers. Per 32-channel block the tap-major
// window X0..X2 is built from R = [s0 s1 s2] x 32 by vrdelta / vdelta word permutations and vmux (md-convperm.h), the kernel W [c][4] is dealt into its
// four taps exactly as md_ssm_conv_decode_4 deals its products (two vdeal levels, word size), so each lane computes the same four sf x sf -> qf32 products
// and the same sum ((t0 + t1) + (t2 + t3)) as the gather form: bit-identical by construction. SO (new window [s1 s2 x]) = R shifted by one float with x
// on the lanes 3c + 2. Data movement only besides that arithmetic.
static inline HVX_Vector md_cvp_perm(HVX_Vector v, int k) {
    return Q6_V_vdelta_VV(Q6_V_vrdelta_VV(v, *(const HVX_Vector *) md_cvp_tab[k][MD_CVP_R]), *(const HVX_Vector *) md_cvp_tab[k][MD_CVP_D]);
}
static inline HVX_VectorPred md_cvp_q(int k) { return Q6_Q_vand_VR(*(const HVX_Vector *) md_cvp_tab[k][MD_CVP_M], 0x01010101); }
static void md_conv_perm_block(const float * R, const float * xb, const float * Wb, float * so, float * out) {
    const HVX_Vector A = *(const HVX_Vector *) (R + 0), B = *(const HVX_Vector *) (R + 32), C = *(const HVX_Vector *) (R + 64), X = *(const HVX_Vector *) xb;
    HVX_Vector T[3];
    for (int t = 0; t < 3; t++) {
        HVX_Vector v = md_cvp_perm(A, 3 * t + 0);
        v = Q6_V_vmux_QVV(md_cvp_q(3 * t + 1), md_cvp_perm(B, 3 * t + 1), v);
        v = Q6_V_vmux_QVV(md_cvp_q(3 * t + 2), md_cvp_perm(C, 3 * t + 2), v);
        T[t] = v;
    }
    // kernel taps: the same deal as md_ssm_conv_decode_4 applies to its products (lo(q02) = tap 0, lo(q13) = tap 1, hi(q02) = tap 2, hi(q13) = tap 3)
    const HVX_Vector w0 = *(const HVX_Vector *) (Wb + 0), w1 = *(const HVX_Vector *) (Wb + 32), w2 = *(const HVX_Vector *) (Wb + 64), w3 = *(const HVX_Vector *) (Wb + 96);
    HVX_VectorPair w01 = Q6_W_vdeal_VVR(w1, w0, -4), w23 = Q6_W_vdeal_VVR(w3, w2, -4);
    HVX_VectorPair W02 = Q6_W_vdeal_VVR(Q6_V_lo_W(w23), Q6_V_lo_W(w01), -4), W13 = Q6_W_vdeal_VVR(Q6_V_hi_W(w23), Q6_V_hi_W(w01), -4);
    const HVX_Vector p0 = Q6_Vqf32_vmpy_VsfVsf(T[0], Q6_V_lo_W(W02)), p1 = Q6_Vqf32_vmpy_VsfVsf(T[1], Q6_V_lo_W(W13));
    const HVX_Vector p2 = Q6_Vqf32_vmpy_VsfVsf(T[2], Q6_V_hi_W(W02)), p3 = Q6_Vqf32_vmpy_VsfVsf(X, Q6_V_hi_W(W13));
    const HVX_Vector a = Q6_Vqf32_vadd_Vqf32Vqf32(p0, p1), b = Q6_Vqf32_vadd_Vqf32Vqf32(p2, p3);
    *(HVX_Vector *) out = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(a, b));
    // new window: R shifted by one float (the next vector of R supplies the last lane; it is overwritten by x there), x on the lanes 3c + 2
    const HVX_Vector D = *(const HVX_Vector *) (R + 96);
    *(HVX_Vector *) (so + 0)  = Q6_V_vmux_QVV(md_cvp_q(9),  md_cvp_perm(X, 9),  Q6_V_valign_VVR(B, A, 4));
    *(HVX_Vector *) (so + 32) = Q6_V_vmux_QVV(md_cvp_q(10), md_cvp_perm(X, 10), Q6_V_valign_VVR(C, B, 4));
    *(HVX_Vector *) (so + 64) = Q6_V_vmux_QVV(md_cvp_q(11), md_cvp_perm(X, 11), Q6_V_valign_VVR(D, C, 4));
}

struct md_convstep_ctx {
    struct htp_ops_context * octx;
    uint32_t                 flags;
    uint32_t                 n_ch;
    uint32_t                 blk_per_thread;   // 32-channel blocks per thread
    uint32_t                 vtcm_per_thread;
    uint64_t                 state_src;        // DDR address of the source cell row
    uint64_t                 state_dst;        // DDR address of the row the new window is written to
    uint8_t *                cwin;             // option 2 (qwen35.conv_wb agent): this conv op's persistent window area [worker] (NULL: the unit writes its window back itself)
    uint32_t                 cw;               // window stride
};

// per-thread VTCM layout (bytes, n = channels of the thread):
//   R   [4n + 32] floats : taps (3n, channel-major) then x (n); +32 pad
//   W   [4n]             : kernel, channel-major
//   XW  [4n]             : conv window [s0 s1 s2 x], channel-major (= the stock CONCAT layout, gathered)
//   SO  [3n]             : new window [s1, s2, x], channel-major (gathered)
//   O   [n], O2 [n]      : conv output, silu output
static inline uint32_t md_convstep_vtcm_bytes(uint32_t n) {
    return (16 * n + 128) + 16 * n + 16 * n + 12 * n + 4 * n + 4 * n;
}

// phase A: load the channel slice, build the window and the new state with VTCM gathers, conv + SILU into VTCM
static void md_convstep_thread_a_impl(unsigned int nth, unsigned int ith, void * data);
static void md_convstep_thread_b_impl(unsigned int nth, unsigned int ith, void * data);
MD_HOTZ
static void md_convstep_thread_a(unsigned int nth, unsigned int ith, void * data) {
    const struct md_convstep_ctx * cc = (const struct md_convstep_ctx *) data;
    if (!(md_ss.run && md_ss.q)) MD_TE(TE_JOB_S, cc->octx->op_idx, ith);   // old protocol: the job of a worker begins with thread_a and ends with thread_b
    if (ith < 5 && (cc->octx->ctx->md_flags2 & HTP_MD2_DECT)) { const uint64_t t0 = HAP_perf_get_qtimer_count(); md_convstep_thread_a_impl(nth, ith, data); md_q.cv_a[ith] += (uint32_t) (HAP_perf_get_qtimer_count() - t0); md_q.cv_n[ith]++; }
    else md_convstep_thread_a_impl(nth, ith, data);
}
MD_HOTZ
static void md_convstep_thread_b(unsigned int nth, unsigned int ith, void * data) {
    const struct md_convstep_ctx * cc = (const struct md_convstep_ctx *) data;
    if (ith < 5 && (cc->octx->ctx->md_flags2 & HTP_MD2_DECT)) { const uint64_t t0 = HAP_perf_get_qtimer_count(); md_convstep_thread_b_impl(nth, ith, data); md_q.cv_b[ith] += (uint32_t) (HAP_perf_get_qtimer_count() - t0); }
    else md_convstep_thread_b_impl(nth, ith, data);
    if (!(md_ss.run && md_ss.q)) MD_TE(TE_JOB_E, cc->octx->op_idx, ith);
}
MD_HOTZ
static void md_convstep_thread_a_impl(unsigned int nth, unsigned int ith, void * data) {
    struct md_convstep_ctx * c    = (struct md_convstep_ctx *) data;
    struct htp_ops_context * octx = c->octx;

    const uint32_t nblk = c->n_ch / 32;
    const uint32_t b0   = ith * c->blk_per_thread;
    if (b0 >= nblk) return;
    const uint32_t nb = MIN(c->blk_per_thread, nblk - b0);
    const uint32_t n  = nb * 32;
    const uint32_t c0 = b0 * 32;

    const struct htp_tensor * x = octx->src[2];
    const struct htp_tensor * w = octx->src[3];

    uint8_t * base = octx->ctx->vtcm_base + (size_t) ith * c->vtcm_per_thread;
    float * R  = (float *) base;
    float * W  = (float *) (base + 16 * n + 128);
    float * XW = W + 4 * n;
    float * SO = c->cwin ? (float *) (c->cwin + (size_t) ith * c->cw) : XW + 4 * n;   // the new window is gathered straight into its persistent slot (the agent writes it back)
    float * O  = XW + 4 * n + 3 * n;
    float * O2 = O + n;
    // (stream placement of the conv kernels): this worker's kernel slice is an agent-chain item, landed in the ring before the unit started (MQ_WAIT_HW): read in place
    const uint8_t * Wr = (md_ss.run && md_ss.q) ? md_q_conv_kernel(ith, 16 * n) : NULL;
    if (Wr == (const uint8_t *) (uintptr_t) 1) { md_ss_fail(octx->ctx, 76, ith, 16 * n); return; }
    if (!Wr && (md_q_sd() & MD_SD_CONVK)) { md_ss_fail(octx->ctx, 76, ith, 0x10000); return; }   // the table streams the kernels: a unit without its item is a table error
    const float * Wk = Wr ? (const float *) Wr : W;

    dma_queue * q = octx->ctx->dma[ith];
    md_diag4(MD_DS_CONV, 1, (uint32_t) c->state_src, (uint32_t) (uintptr_t) base | (n << 24), c0);   // hang diagnostics: conv step stage 1 (DMA push; state_src, VTCM slice, channels)
    const uint8_t * Sr = (md_ss.run && md_ss.q) ? md_q_conv_state(octx->ctx, octx->op_idx, ith, 12 * n, c->state_src + (uint64_t) c0 * 12) : NULL;   // state slice in the ring (qwen35.conv_state stream)
    if (Sr == (const uint8_t *) (uintptr_t) 1) { md_ss_fail(octx->ctx, 78, ith, 12 * n); return; }   // item of another kind / size / row: the table and the batch disagree (no fallback)
    if (Sr) hvx_copy_f32_aa((uint8_t *) R, Sr, 3 * n);   // VTCM -> VTCM, the same bytes the DMA would have landed
    else dma_queue_push(q, dma_make_data((uint8_t *) R, c->state_src + (uint64_t) c0 * 12), 12 * n, 12 * n, 12 * n, 1);
    dma_queue_push_fresh(q, dma_make_data((uint8_t *) (R + 3 * n), x->data + (uint64_t) c0 * 4), 4 * n, 4 * n, 4 * n, 1);
    if (!Wr) dma_queue_push(q, dma_make_data((uint8_t *) W, w->data + (uint64_t) c0 * 16), 16 * n, 16 * n, 16 * n, 1);

    const bool cvd = ith < 8 && (octx->ctx->md_flags2 & HTP_MD2_DECT);   // record 222 (thread_a split)
    if (octx->ctx->md_kvl[HTP_KVL_SLOT_CONV] == 1) {   // plan kernels.conv perm (no gathers; bit-identical to the gather form below)
        md_diag4(MD_DS_CONV, 2, q->ring0->push_idx | (q->ring0->pop_idx << 16), q->ring0->idx_mask + 1, (uint32_t) (uintptr_t) q->ring0->tail);
        const uint64_t t0 = cvd ? HAP_perf_get_qtimer_count() : 0;
        if (!Sr) dma_queue_pop(q);
        dma_queue_pop(q);
        if (!Wr) dma_queue_pop(q);   // kernel
        const uint64_t t1 = cvd ? HAP_perf_get_qtimer_count() : 0;
        md_diag(MD_DS_CONV, 6, 0, 0);
        if (octx->ctx->md_kvl[KVL_CONV]) kvl_bad(octx->ctx->md_kvl[KVL_CONV], 0, KVL_WHY_SITE);   // kernels.kvl.conv selects the gathers form's conv step (md-plan refuses it with perm)
        for (uint32_t b = 0; b < nb; b++) md_conv_perm_block(R + 96 * b, R + 3 * n + 32 * b, Wk + 128 * b, SO + 96 * b, O + 32 * b);
        const uint64_t t2 = cvd ? HAP_perf_get_qtimer_count() : 0;
        if (c->flags & HTP_MD_CONVSTEP_SILU) md_silu(octx->ctx, O2, O, n);   // = hvx_sigmoid_f32_aa + hvx_mul_f32_aaa, bit for bit (or kernels.kvl.silu)
        if (cvd) { md_q.cv_s[ith][0] += (uint32_t) (t1 - t0); md_q.cv_s[ith][1] += (uint32_t) (t2 - t1); md_q.cv_s[ith][2] += (uint32_t) (HAP_perf_get_qtimer_count() - t2); }
        return;
    }
    // gather offsets (bytes into R) of block 0 and their per-block increments.
    // XW vector k: lane l -> i = 32 k + l, channel i / 4, tap i % 4: tap < 3 -> R[3 ch + tap], tap 3 -> x[ch] = R[3n + ch]
    // SO vector k: lane l -> i = 32 k + l, i % 3 < 2 -> R[i + 1] (taps shifted by one), i % 3 == 2 -> x[i / 3]
    int32_t __attribute__((aligned(128))) ow[4][32], dw[4][32], os[3][32], ds[3][32];
    for (uint32_t l = 0; l < 32; l++) {
        for (uint32_t k = 0; k < 4; k++) {
            const uint32_t i = 32 * k + l, ch = i / 4, t = i % 4;
            if (t < 3) { ow[k][l] = (int32_t) ((3 * ch + t) * 4); dw[k][l] = 384; }
            else       { ow[k][l] = (int32_t) ((3 * n + ch) * 4); dw[k][l] = 128; }
        }
        for (uint32_t k = 0; k < 3; k++) {
            const uint32_t i = 32 * k + l;
            if (i % 3 < 2) { os[k][l] = (int32_t) ((i + 1) * 4);         ds[k][l] = 384; }
            else           { os[k][l] = (int32_t) ((3 * n + i / 3) * 4); ds[k][l] = 128; }
        }
    }
    HVX_Vector vow[4], vdw[4], vos[3], vds[3];
    for (int k = 0; k < 4; k++) { vow[k] = *(const HVX_Vector *) ow[k]; vdw[k] = *(const HVX_Vector *) dw[k]; }
    for (int k = 0; k < 3; k++) { vos[k] = *(const HVX_Vector *) os[k]; vds[k] = *(const HVX_Vector *) ds[k]; }

    md_diag4(MD_DS_CONV, 2, q->ring0->push_idx | (q->ring0->pop_idx << 16), q->ring0->idx_mask + 1, (uint32_t) (uintptr_t) q->ring0->tail);   // stage 2: waiting for the state / x DMAs (b = push_idx | pop_idx << 16 of this thread's DMA ring, c = ring size, d = chain tail descriptor)
    const uint64_t tg0 = cvd ? HAP_perf_get_qtimer_count() : 0;
    if (!Sr) dma_queue_pop(q);
    dma_queue_pop(q);
    md_diag(MD_DS_CONV, 3, 0, 0);   // stage 3: gathers
    const uint64_t tg1 = cvd ? HAP_perf_get_qtimer_count() : 0;

    const uint32_t mu = 4 * n * 4 - 1;
    for (uint32_t b = 0; b < nb; b++) {
        for (int k = 0; k < 4; k++) {
            Q6_vgather_ARMVw((HVX_Vector *) (XW + 128 * b + 32 * k), (size_t) R, mu, vow[k]);
            vow[k] = Q6_Vw_vadd_VwVw(vow[k], vdw[k]);
        }
        for (int k = 0; k < 3; k++) {
            Q6_vgather_ARMVw((HVX_Vector *) (SO + 96 * b + 32 * k), (size_t) R, mu, vos[k]);
            vos[k] = Q6_Vw_vadd_VwVw(vos[k], vds[k]);
        }
    }
    md_diag(MD_DS_CONV, 4, 0, 0);   // stage 4: gather sync
    hvx_gather_sync(SO + 96 * (nb - 1) + 64);
    hvx_gather_sync(XW + 128 * (nb - 1) + 96);

    md_diag(MD_DS_CONV, 5, 0, 0);   // stage 5: kernel DMA
    if (!Wr) dma_queue_pop(q);   // kernel
    md_diag(MD_DS_CONV, 6, 0, 0);   // stage 6: conv arithmetic
    md_conv4(octx->ctx, XW, Wk, O, n);   // the default or kernels.kvl.conv
    const uint64_t tg2 = cvd ? HAP_perf_get_qtimer_count() : 0;

    if (c->flags & HTP_MD_CONVSTEP_SILU) md_silu(octx->ctx, O2, O, n);   // = hvx_sigmoid_f32_aa + hvx_mul_f32_aaa, bit for bit (or kernels.kvl.silu)
    if (cvd) { md_q.cv_s[ith][0] += (uint32_t) (tg1 - tg0); md_q.cv_s[ith][1] += (uint32_t) (tg2 - tg1); md_q.cv_s[ith][2] += (uint32_t) (HAP_perf_get_qtimer_count() - tg2); }
}

// phase B (after every thread finished phase A): outputs may alias inputs (the allocator can give the conv output the
// memory of x, and the source and destination cache rows can be the same cell)
MD_HOTZ
static void md_convstep_thread_b_impl(unsigned int nth, unsigned int ith, void * data) {
    struct md_convstep_ctx * c    = (struct md_convstep_ctx *) data;
    struct htp_ops_context * octx = c->octx;

    const uint32_t nblk = c->n_ch / 32;
    const uint32_t b0   = ith * c->blk_per_thread;
    if (b0 >= nblk) return;
    const uint32_t n  = MIN(c->blk_per_thread, nblk - b0) * 32;
    const uint32_t c0 = b0 * 32;

    uint8_t * base = octx->ctx->vtcm_base + (size_t) ith * c->vtcm_per_thread;
    float * SO = (float *) (base + 16 * n + 128) + 4 * n + 4 * n;
    float * O  = SO + 3 * n;
    const float * res = (c->flags & HTP_MD_CONVSTEP_SILU) ? O + n : O;

    dma_queue * q = octx->ctx->dma[ith];
    if (c->cwin) {   // option 2: the window stays in its persistent slot; only the result goes out (arena dst: HVX choke copy, no DMA wait); the gathers complete before the unit's release signal (reads the slot)
        dma_queue_push_hvxsrc(q, dma_make_data(octx->dsts[0]->data + (uint64_t) c0 * 4, (uint8_t *) res), 4 * n, 4 * n, 4 * n, 1);   // res: this thread's HVX (arena dst: choke copy)
        dma_queue_pop(q);
        hex_vtcm_dma_fence();
        return;
    }
    dma_queue_push_hvxsrc(q, dma_make_data(c->state_dst + (uint64_t) c0 * 12, (uint8_t *) SO), 12 * n, 12 * n, 12 * n, 1);   // SO: this thread's gathers (phase A)
    dma_queue_push_hvxsrc(q, dma_make_data(octx->dsts[0]->data + (uint64_t) c0 * 4, (uint8_t *) res), 4 * n, 4 * n, 4 * n, 1);   // res: this thread's HVX (arena dst: choke copy)
    dma_queue_pop(q);
    dma_queue_pop(q);
}

// Q35IDLE (HTP_IDLE_RSPP): the shadow of a state cache tensor (op input after the stock ones), NULL when not used
static inline const struct htp_tensor * md_rs_shadow(const struct htp_ops_context * octx, int i) {
    return (octx->ctx->md_idle & HTP_IDLE_RSPP) ? octx->src[i] : NULL;
}
// the same row of the other buffer (shadow <-> cache: the shadow mirrors the cache tensor byte for byte)
static inline uint64_t md_rs_map(const struct htp_tensor * from, const struct htp_tensor * to, uint64_t a) {
    return to->data + (a - from->data);
}

// schedule mode (md-q35.c): every worker runs its conv unit: phase A (state slice, x slice and kernel slice by DMA on its own chain, gathers, conv) and phase B (new window
// and result by DMA, drain), without the barrier between them of the old path: the slices of the threads are disjoint, the state slots differ (ping-pong) and the output either
// is the x slice itself or does not overlap x (checked below)
static void md_q_conv_job(unsigned int nth, unsigned int ith, void * data) {
    struct md_convstep_ctx * c = (struct md_convstep_ctx *) data;
    struct htp_context * ctx = c->octx->ctx;
    int32_t it;
    MD_TE(TE_JOB_S, c->octx->op_idx, ith); MD_WOP(c->octx->op_idx, ith);
    for (;;) {
        const bool dq = ith < 5 && (ctx->md_flags2 & HTP_MD2_DECT);
        const uint64_t tc0 = dq ? HAP_perf_get_qtimer_count() : 0;
        it = md_ss_next(ctx, ith);
        if (dq) md_q.cv_c[ith] += (uint32_t) (HAP_perf_get_qtimer_count() - tc0);
        if (it < 0) break;
        if ((uint32_t) it < MD_Q_CONV || md_q_conv_worker((uint32_t) it & ~MD_Q_CONV) != ith) { md_ss_fail(ctx, 22, ith, (uint32_t) it); return; }
        md_convstep_thread_a(nth, ith, c);
        md_convstep_thread_b(nth, ith, c);
    }
    MD_TE(TE_JOB_E, c->octx->op_idx, ith); MD_WOP(0xffff, ith);
}
static int md_q_conv_op(struct htp_ops_context * octx, struct md_convstep_ctx * c, uint32_t n_used);

static int op_md_convstep_impl(struct htp_ops_context * octx);
MD_HOTZ
int op_md_convstep(struct htp_ops_context * octx) {   // MDDECT stamps: whole op vs the busiest worker (cursor incl. waits + thread_a + thread_b): the rest is fork / join / barrier
    const bool dq = (octx->ctx->md_flags2 & HTP_MD2_DECT) != 0;
    if (!dq) return op_md_convstep_impl(octx);
    for (int k = 0; k < 5; k++) { md_q.cv_snap[0][k] = md_q.cv_c[k]; md_q.cv_snap[1][k] = md_q.cv_a[k]; md_q.cv_snap[2][k] = md_q.cv_b[k]; }
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    const int rc = op_md_convstep_impl(octx);
    const uint32_t tt = (uint32_t) (HAP_perf_get_qtimer_count() - t0);
    uint32_t mx = 0;
    for (int k = 0; k < 5; k++) { const uint32_t b = (md_q.cv_c[k] - md_q.cv_snap[0][k]) + (md_q.cv_a[k] - md_q.cv_snap[1][k]) + (md_q.cv_b[k] - md_q.cv_snap[2][k]); if (b > mx) mx = b; }
    md_q.cvop[0] += tt; md_q.cvop[1] += mx; md_q.cvop[2]++;
    return rc;
}
MD_HOTZ
static int op_md_convstep_impl(struct htp_ops_context * octx) {
    const struct htp_tensor * cache = octx->src[0];
    const struct htp_tensor * sidx  = octx->src[1];
    const struct htp_tensor * x     = octx->src[2];
    const struct htp_tensor * w     = octx->src[3];
    const struct htp_tensor * out   = octx->dsts[0];
    const struct htp_tensor * st    = octx->dsts[1];
    if (!cache || !sidx || !x || !w || !out || !st) return HTP_STATUS_INVAL_PARAMS;

    const struct htp_md_convstep_params * kp = (const struct htp_md_convstep_params *) octx->kernel_params;
    const uint32_t C = kp->n_ch;
    if (kp->d_conv != 4 || C == 0 || (C % 32) || cache->ne[0] != 3 * C || st->ne[0] != 3 * C || w->ne[0] != 4 ||
        w->ne[1] != C || out->ne[0] != C || x->nb[1] != 4) {
        return HTP_STATUS_NO_SUPPORT;
    }
    // DMACOH[op-flush]: Qwen3.5 GDN conv / state op input: not in Llama plans; op-prologue flush rule, state rows are read after the record release
    const int32_t r = *(const int32_t *) (uintptr_t) sidx->data;
    if (r < 0 || (uint32_t) r >= cache->ne[1]) return HTP_STATUS_INVAL_PARAMS;

    const uint32_t nth = octx->n_threads;
    struct md_convstep_ctx c;
    c.octx            = octx;
    c.flags           = kp->flags;
    c.n_ch            = C;
    c.blk_per_thread  = (C / 32 + nth - 1) / nth;
    c.vtcm_per_thread = hex_round_up(md_convstep_vtcm_bytes(c.blk_per_thread * 32), 128);
    c.state_src       = cache->data + (uint64_t) r * cache->nb[1];
    c.cwin            = NULL; c.cw = 0;
    if ((size_t) c.vtcm_per_thread * nth > octx->ctx->vtcm_size) return HTP_STATUS_VTCM_TOO_SMALL;
    if (md_ss.run && md_ss.q) return md_q_conv_op(octx, &c, (C / 32 + c.blk_per_thread - 1) / c.blk_per_thread);   // Qwen3.5 schedule: the conv units of the worker programs
    // Q35IDLE RSPP: read the row from P[par], write the new window into P[1 - par]
    const struct htp_tensor * sh = md_rs_shadow(octx, 4);
    struct htp_tensor st1;
    if (sh) {
        if (sh->size != cache->size || st->data < cache->data || st->data + st->size > cache->data + cache->size) return HTP_STATUS_INVAL_PARAMS;
        if (octx->ctx->md_rs_par) c.state_src = md_rs_map(cache, sh, c.state_src);
        else { st1 = *st; st1.data = md_rs_map(cache, sh, st->data); octx->dsts[1] = &st1; }
    }

    const uint32_t n_used = (C / 32 + c.blk_per_thread - 1) / c.blk_per_thread;
    c.state_dst = octx->dsts[1]->data;
    work_queue_run(octx->ctx->work_queue, md_convstep_thread_a, &c, n_used);
    work_queue_run(octx->ctx->work_queue, md_convstep_thread_b, &c, n_used);
    return HTP_STATUS_OK;
}

static int md_q_conv_op(struct htp_ops_context * octx, struct md_convstep_ctx * c, uint32_t n_used) {
    struct htp_context * ctx = octx->ctx;
    const struct htp_tensor * cache = octx->src[0];
    const struct htp_tensor * sh = md_rs_shadow(octx, 4);
    const struct htp_tensor * x = octx->src[2], * out = octx->dsts[0], * st = octx->dsts[1];
    const uint64_t row0 = c->state_src;   // slot 0 = the cache row of the source cell; the new window of an in-place step goes to the same row
    const uint32_t C = c->n_ch;
    if (!sh || sh->size != cache->size || n_used > MD_SS_NW || st->data != row0) { md_ss_fail(ctx, 22, 1, n_used); return HTP_STATUS_INVAL_PARAMS; }
    if (out->data != x->data && !(out->data + (uint64_t) C * 4 <= x->data || x->data + (uint64_t) C * 4 <= out->data)) { md_ss_fail(ctx, 22, 2, 0); return HTP_STATUS_INVAL_PARAMS; }
    const uint32_t pr = (md_q.ver0 + md_ss.nrel) & 1u;
    if (pr != (ctx->md_rs_par & 1u)) { md_ss_fail(ctx, 22, 3, pr); return HTP_STATUS_INVAL_PARAMS; }
    const uint64_t row1 = md_rs_map(cache, sh, row0);
    c->state_src = pr ? row1 : row0;
    c->state_dst = pr ? row0 : row1;
    if (md_q_cwb_bind(ctx, octx->op_idx, row0, row1, c->blk_per_thread * 32 * 12, &c->cwin, &c->cw) != 0) return HTP_STATUS_INVAL_PARAMS;   // option 2: window slot of this conv op, its rows for the agent's write-back
    work_queue_run(ctx->work_queue, md_q_conv_job, c, MD_SS_NW);
    return HTP_STATUS_OK;
}

MD_HOTZ
int op_md_gdn_delta(struct htp_ops_context * octx) {
    const struct htp_tensor * cache = octx->src[6];
    const struct htp_tensor * sidx  = octx->src[7];
    const struct htp_tensor * sh    = (cache && sidx) ? md_rs_shadow(octx, 8) : NULL;   // Q35IDLE RSPP
    struct htp_tensor st, dc;
    if (cache && sidx && octx->src[5]) {
        // DMACOH[op-flush]: Qwen3.5 GDN conv / state op input: not in Llama plans; op-prologue flush rule, state rows are read after the record release
        const int32_t r = *(const int32_t *) (uintptr_t) sidx->data;
        if (r < 0 || (uint32_t) r >= cache->ne[1] || cache->nb[1] != octx->src[5]->nb[3]) return HTP_STATUS_INVAL_PARAMS;
        st      = *octx->src[5];
        st.data = cache->data + (uint64_t) r * cache->nb[1];
        if (sh && octx->ctx->md_rs_par) st.data = md_rs_map(cache, sh, st.data);   // state of this step in the shadow
        octx->src[5] = &st;
    }
    if (sh) {   // the new state goes to the other buffer
        const struct htp_tensor * d = octx->dsts[1];
        if (!d || sh->size != cache->size || d->data < cache->data || d->data + d->size > cache->data + cache->size) return HTP_STATUS_INVAL_PARAMS;
        if (!octx->ctx->md_rs_par) { dc = *d; dc.data = md_rs_map(cache, sh, d->data); octx->dsts[1] = &dc; }
    }
    return op_gated_delta_net(octx);
}

// HTP_OP_MD_RSSYNC: the current recurrent state is in the shadow (parity 1): copy it back into the cache buffer, parity 0
int op_md_rssync(struct htp_ops_context * octx) {
    const struct htp_tensor * sh = octx->src[0];
    const struct htp_tensor * cb = octx->dst;
    if (!sh || !cb || sh->size != cb->size) return HTP_STATUS_INVAL_PARAMS;
    if (octx->ctx->md_rs_par) {
        dma_queue * q = octx->ctx->dma[0];
        const uint64_t chunk = 4u << 20;
        for (uint64_t off = 0; off < sh->size; off += chunk) {
            const uint64_t n = sh->size - off < chunk ? sh->size - off : chunk;
            dma_queue_push(q, dma_make_data(cb->data + off, sh->data + off), n, n, n, 1);
            dma_queue_pop(q);
        }
    }
    octx->ctx->md_rs_par = 0;
    return HTP_STATUS_OK;
}

// ---------------------------------------------------------------------------------------------------------------------
// HTP_OP_MD_GDNPREP / HTP_OP_MD_GNORM: each row is copied into VTCM and processed with the same HVX routines, in the
// same order, as the stock row-block kernels (unary-ops.c rms_norm_f32 / scale_f32 / softplus_f32 / sigmoid_f32 /
// silu_f32 / rms_norm_mul_f32, binary-ops.c add / mul), so the results are bit-identical; only the dispatches go.

static inline void md_row_in(float * restrict v, const struct htp_tensor * t, uint32_t r, uint32_t n) {
    // DMACOH[op-flush]: Qwen3.5 GDN conv / state op input: not in Llama plans; op-prologue flush rule, state rows are read after the record release
    const uint8_t * s = (const uint8_t *) (uintptr_t) t->data + (size_t) r * t->nb[1];
    for (uint32_t i = 0; i < n; i += 32) *(HVX_Vector *) (v + i) = *(const HVX_UVector *) (s + i * 4);
}
static inline void md_row_out(const struct htp_tensor * t, uint32_t r, const float * restrict v, uint32_t n) {
    uint8_t * d = (uint8_t *) (uintptr_t) t->data + (size_t) r * t->nb[1];
    for (uint32_t i = 0; i < n; i += 32) {
        if (n - i >= 32) *(HVX_UVector *) (d + i * 4) = *(const HVX_Vector *) (v + i);
        else hvx_vec_store_u(d + i * 4, (n - i) * 4, *(const HVX_Vector *) (v + i));
    }
}

// Q35IDLE (HTP_IDLE_L2PF): the inputs of these row ops were flushed (clean + invalidate) by the op prologue or written by a
// DMA, so every HVX load misses L2 and waits for DRAM, one row after another. Each thread first issues one l2fetch per input
// row it will read (non-blocking); the loads below then hit L2. Data movement only.
static inline void md_l2pf_rows(const struct htp_ops_context * octx, const struct htp_tensor * t, uint32_t r0, uint32_t r1,
                                uint32_t step, uint32_t row_bytes, size_t nb) {
    if (!(octx->ctx->md_idle & HTP_IDLE_L2PF) || !t) return;
    // DMACOH[op-flush]: Qwen3.5 GDN conv / state op input: not in Llama plans; op-prologue flush rule, state rows are read after the record release
    for (uint32_t r = r0; r < r1; r += step) hex_l2fetch((const uint8_t *) (uintptr_t) t->data + (size_t) r * nb, row_bytes, row_bytes, 1);
}

// rows of a tensor that an earlier op wrote by DMA are fetched by DMA into VTCM (the main thread's chain, before the workers start) and the workers read the VTCM copy
static bool md_dmain_rows(struct htp_ops_context * octx, const struct htp_tensor * t, uint32_t nrows, uint32_t row_bytes, uint8_t * dst) {
    dma_queue * q = octx->ctx->dma[0];
    if (nrows > 128) return false;
    for (uint32_t r = 0; r < nrows; r++) dma_queue_push(q, dma_make_data(dst + (size_t) r * row_bytes, (uint8_t *) (uintptr_t) t->data + (size_t) r * t->nb[1]), row_bytes, row_bytes, row_bytes, 1);
    for (uint32_t r = 0; r < nrows; r++) dma_queue_pop(q);
    return true;
}
#define MD_DMAIN_OFF (64u << 10)   // staging area in the VTCM op area: above the per-thread row buffers of the row ops (4 x 8 KiB), below any FA / GEMV layout (ops are serialized)

struct md_rows_ctx {
    struct htp_ops_context * octx;
    uint32_t                 S, H;
    uint32_t                 Hv;   // Q35BIG: MD_GDNPREP gate / beta length (v heads); the other row ops leave it 0
    const float *            stg;  // q rows [0, H) then k rows [H, 2H) staged in VTCM (NULL: read through the cache as before)
    uint32_t                 gb0[4], gbn[4];   // MD_GDNPREP gate / beta slice [gb0, gb0 + gbn) of each thread (elementwise: the same values as one thread computing all)
};

MD_HOTZ
static void md_gdnprep_thread(unsigned int nth, unsigned int ith, void * data) {
    struct md_rows_ctx *     c    = (struct md_rows_ctx *) data;
    struct htp_ops_context * octx = c->octx;
    const struct htp_md_gdnprep_params * kp = (const struct htp_md_gdnprep_params *) octx->kernel_params;
    const uint32_t S = c->S, H = c->H;

    float * a = (float *) (octx->ctx->vtcm_base + (size_t) ith * 4 * 128 * 4 * 4);   // 4 rows of up to 512 floats
    float * b = a + 512;
    float * t = b + 512;
    float * u = t + 512;
    if (!c->stg) for (uint32_t r = ith; r < 2 * H; r += nth) {   // Q35IDLE L2PF
        const bool isq = r < H;
        md_l2pf_rows(octx, octx->src[isq ? 0 : 1], isq ? r : r - H, (isq ? r : r - H) + 1, 1, S * 4, octx->src[isq ? 0 : 1]->nb[1]);
    }
    if (c->Hv && ith < 4 && c->gbn[ith]) for (int i = 2; i < 6; i++) md_l2pf_rows(octx, octx->src[i], 0, 1, 1, H * 4, 0);
    for (uint32_t r = ith; r < 2 * H; r += nth) {
        const bool isq = r < H;
        const uint32_t rr = isq ? r : r - H;
        const float * ain = a;
        if (c->stg) ain = c->stg + (size_t) r * S; else md_row_in(a, octx->src[isq ? 0 : 1], rr, S);
        hvx_fast_rms_norm_f32((const uint8_t *) ain, (uint8_t *) t, S, isq ? kp->eps_q : kp->eps_k);
        hvx_scale_offset_f32_aa((uint8_t *) b, (const uint8_t *) t, S, isq ? kp->scale_q : kp->scale_k, isq ? kp->bias_q : kp->bias_k);
        md_row_out(octx->dsts[isq ? 0 : 1], rr, b, S);
    }
    if (ith < 4 && c->gbn[ith]) {   // gate and beta of this thread's slice (elementwise, the same routines per element as one thread over all Hv values: bit-identical).
        // The four inputs are only read here; the main thread writes g / b after the join (they may share memory with the inputs of another thread's slice)
        const struct htp_tensor * al = octx->src[2];
        const struct htp_tensor * dt = octx->src[3];
        const struct htp_tensor * av = octx->src[4];
        const struct htp_tensor * be = octx->src[5];
        const uint32_t i0 = c->gb0[ith], n = c->gbn[ith];
        float * x5 = u + 128, * x6 = u + 256, * x7 = u + 384;
        // DMACOH[op-flush]: Qwen3.5 GDN conv / state op input: not in Llama plans; op-prologue flush rule, state rows are read after the record release
        memcpy(a,  (const float *) (uintptr_t) al->data + i0, n * 4);
        // DMACOH[op-flush]: Qwen3.5 GDN conv / state op input: not in Llama plans; op-prologue flush rule, state rows are read after the record release
        memcpy(b,  (const float *) (uintptr_t) dt->data + i0, n * 4);
        // DMACOH[op-flush]: Qwen3.5 GDN conv / state op input: not in Llama plans; op-prologue flush rule, state rows are read after the record release
        memcpy(x5, (const float *) (uintptr_t) av->data + i0, n * 4);
        // DMACOH[op-flush]: Qwen3.5 GDN conv / state op input: not in Llama plans; op-prologue flush rule, state rows are read after the record release
        memcpy(x6, (const float *) (uintptr_t) be->data + i0, n * 4);
        hvx_add_f32_aaa((uint8_t *) t, (const uint8_t *) a, (const uint8_t *) b, n);      // ADD(alpha, dt)
        for (uint32_t i = 0; i < n; i++) {                                               // SOFTPLUS (softplus_f32)
            float xv = t[i];
            u[i] = (xv > 20.0f) ? xv : logf(1.0f + expf(xv));
        }
        hvx_mul_f32_aaa((uint8_t *) t, (const uint8_t *) u, (const uint8_t *) x5, n);     // MUL(softplus, a): gate slice at t
        hvx_sigmoid_f32_aa((uint8_t *) x7, (const uint8_t *) x6, n);                      // SIGMOID(beta): beta slice at x7
    }
}

MD_HOTZ
int op_md_gdnprep(struct htp_ops_context * octx) {
    for (int i = 0; i < 6; i++) if (!octx->src[i] || octx->src[i]->type != HTP_TYPE_F32) return HTP_STATUS_INVAL_PARAMS;
    for (int i = 0; i < 4; i++) if (!octx->dsts[i] || octx->dsts[i]->type != HTP_TYPE_F32) return HTP_STATUS_INVAL_PARAMS;
    struct md_rows_ctx c = { octx, octx->src[0]->ne[0], octx->src[0]->ne[1],
                             octx->dsts[2]->ne[0] * octx->dsts[2]->ne[1] * octx->dsts[2]->ne[2] * octx->dsts[2]->ne[3] };
    if (c.S > 512 || c.H > 128 || (c.S % 32) || octx->src[1]->ne[0] != c.S || octx->src[1]->ne[1] != c.H) return HTP_STATUS_NO_SUPPORT;
    if (c.Hv < c.H || c.Hv > 128) return HTP_STATUS_NO_SUPPORT;
    const uint32_t nth = MIN(octx->n_threads, 4);
    if ((size_t) nth * 4 * 128 * 4 * 4 > octx->ctx->vtcm_size) return HTP_STATUS_VTCM_TOO_SMALL;
    if (octx->ctx->md_idle & HTP_IDLE_DMAIN) {   // the q / k rows come from the conv step (written by DMA): fetched by DMA, not read through the cache
        const size_t rb = (size_t) c.S * 4;
        if ((rb & 127u) || MD_DMAIN_OFF + 2 * (size_t) c.H * rb > octx->ctx->vtcm_size || octx->src[0]->nb[0] != 4 || octx->src[1]->nb[0] != 4) return HTP_STATUS_VTCM_TOO_SMALL;   // refuse, no fallback
        uint8_t * st = octx->ctx->vtcm_base + MD_DMAIN_OFF;
        md_dmain_rows(octx, octx->src[0], c.H, (uint32_t) rb, st);
        md_dmain_rows(octx, octx->src[1], c.H, (uint32_t) rb, st + (size_t) c.H * rb);
        c.stg = (const float *) st;
    }
    {   // gate / beta slices of Hv values over the threads (was all on the last thread, ~4 us while the others waited at the join)
        const uint32_t per = (c.Hv + nth - 1) / nth;
        for (uint32_t t = 0; t < 4; t++) { const uint32_t i0 = t < nth ? MIN(c.Hv, t * per) : c.Hv; c.gb0[t] = i0; c.gbn[t] = t < nth ? MIN(c.Hv, i0 + per) - i0 : 0; }
    }
    work_queue_run(octx->ctx->work_queue, md_gdnprep_thread, &c, nth);
    for (uint32_t t = 0; t < nth; t++) {   // all inputs were read before the join: g / b written now (thread t's slice is in its scratch: t at +1024 floats, x7 at +1920 floats)
        if (!c.gbn[t]) continue;
        const float * sc = (const float *) (octx->ctx->vtcm_base + (size_t) t * 4 * 128 * 4 * 4);
        // DMACOH[op-flush]: Qwen3.5 GDN conv / state op input: not in Llama plans; op-prologue flush rule, state rows are read after the record release
        memcpy((float *) (uintptr_t) octx->dsts[2]->data + c.gb0[t], sc + 1024, c.gbn[t] * 4);
        // DMACOH[op-flush]: Qwen3.5 GDN conv / state op input: not in Llama plans; op-prologue flush rule, state rows are read after the record release
        memcpy((float *) (uintptr_t) octx->dsts[3]->data + c.gb0[t], sc + 1536 + 384, c.gbn[t] * 4);
    }
    return HTP_STATUS_OK;
}

MD_HOTZ
static void md_gnorm_thread(unsigned int nth, unsigned int ith, void * data) {
    struct md_rows_ctx *     c    = (struct md_rows_ctx *) data;
    struct htp_ops_context * octx = c->octx;
    const struct htp_md_gnorm_params * kp = (const struct htp_md_gnorm_params *) octx->kernel_params;
    const uint32_t S = c->S, H = c->H;

    float * a = (float *) (octx->ctx->vtcm_base + (size_t) ith * 5 * 512 * 4);
    float * w = a + 512;
    float * z = w + 512;
    float * t = z + 512;
    float * u = t + 512;
    md_l2pf_rows(octx, octx->src[0], ith, H, nth, S * 4, octx->src[0]->nb[1]);   // Q35IDLE L2PF
    md_l2pf_rows(octx, octx->src[2], ith, H, nth, S * 4, octx->src[2]->nb[1]);
    md_row_in(w, octx->src[1], 0, S);
    for (uint32_t r = ith; r < H; r += nth) {
        md_row_in(a, octx->src[0], r, S);
        md_row_in(z, octx->src[2], r, S);
        hvx_fast_rms_norm_mul_f32((const uint8_t *) a, (const uint8_t *) w, (uint8_t *) t, S, kp->eps);   // RMS_NORM+MUL
        hvx_sigmoid_f32_aa((uint8_t *) u, (const uint8_t *) z, S);                                        // SILU(z)
        hvx_mul_f32_aaa((uint8_t *) u, (const uint8_t *) z, (const uint8_t *) u, S);
        hvx_mul_f32_aaa((uint8_t *) a, (const uint8_t *) t, (const uint8_t *) u, S);                      // MUL
        md_row_out(octx->dsts[0], r, a, S);
    }
}

MD_HOTZ
int op_md_gnorm(struct htp_ops_context * octx) {
    for (int i = 0; i < 3; i++) if (!octx->src[i] || octx->src[i]->type != HTP_TYPE_F32) return HTP_STATUS_INVAL_PARAMS;
    if (!octx->dsts[0] || octx->dsts[0]->type != HTP_TYPE_F32) return HTP_STATUS_INVAL_PARAMS;
    struct md_rows_ctx c = { octx, octx->src[0]->ne[0], octx->src[0]->ne[1] };
    if (c.S > 512 || (c.S % 32) || octx->src[2]->ne[0] != c.S || octx->src[2]->ne[1] != c.H || octx->src[1]->ne[0] != c.S) return HTP_STATUS_NO_SUPPORT;
    const uint32_t nth = MIN(octx->n_threads, 4);
    if ((size_t) nth * 5 * 512 * 4 > octx->ctx->vtcm_size) return HTP_STATUS_VTCM_TOO_SMALL;
    work_queue_run(octx->ctx->work_queue, md_gnorm_thread, &c, nth);
    return HTP_STATUS_OK;
}

// HTP_OP_MD_ROWNORM / HTP_OP_MD_GATEMUL (attention layers): same per-row routines as unary-ops.c rms_norm_f32 /
// sigmoid_f32 and binary-ops.c mul, in the same order.
MD_HOTZ
static void md_rownorm_thread(unsigned int nth, unsigned int ith, void * data) {
    struct md_rows_ctx *     c    = (struct md_rows_ctx *) data;
    struct htp_ops_context * octx = c->octx;
    const struct htp_md_rownorm_params * kp = (const struct htp_md_rownorm_params *) octx->kernel_params;
    float * a = (float *) (octx->ctx->vtcm_base + (size_t) ith * 3 * 512 * 4);
    float * w = a + 512;
    float * t = w + 512;
    md_l2pf_rows(octx, octx->src[0], ith, c->H, nth, c->S * 4, octx->src[0]->nb[1]);   // Q35IDLE L2PF
    md_row_in(w, octx->src[1], 0, c->S);
    for (uint32_t r = ith; r < c->H; r += nth) {
        md_row_in(a, octx->src[0], r, c->S);
        hvx_fast_rms_norm_f32((const uint8_t *) a, (uint8_t *) t, c->S, kp->eps);
        hvx_mul_f32_aaa((uint8_t *) a, (const uint8_t *) t, (const uint8_t *) w, c->S);
        md_row_out(octx->dsts[0], r, a, c->S);
    }
}

MD_HOTZ
static void md_gatemul_thread(unsigned int nth, unsigned int ith, void * data) {
    struct md_rows_ctx *     c    = (struct md_rows_ctx *) data;
    struct htp_ops_context * octx = c->octx;
    const struct htp_md_gatemul_params * kp = (const struct htp_md_gatemul_params *) octx->kernel_params;
    float * a = (float *) (octx->ctx->vtcm_base + (size_t) ith * 3 * 512 * 4);
    float * g = a + 512;
    float * t = g + 512;
    md_l2pf_rows(octx, octx->src[0], ith, kp->R, nth, kp->S * 4, kp->nb_a);   // Q35IDLE L2PF
    md_l2pf_rows(octx, octx->src[1], ith, kp->R, nth, kp->S * 4, kp->nb_g);
    for (uint32_t r = ith; r < kp->R; r += nth) {
        // DMACOH[op-flush]: Qwen3.5 GDN conv / state op input: not in Llama plans; op-prologue flush rule, state rows are read after the record release
        const HVX_UVector * pa = (const HVX_UVector *) ((const uint8_t *) (uintptr_t) octx->src[0]->data + (size_t) r * kp->nb_a);
        // DMACOH[op-flush]: Qwen3.5 GDN conv / state op input: not in Llama plans; op-prologue flush rule, state rows are read after the record release
        const HVX_UVector * pg = (const HVX_UVector *) ((const uint8_t *) (uintptr_t) octx->src[1]->data + (size_t) r * kp->nb_g);
        for (uint32_t i = 0; i < kp->S / 32; i++) { ((HVX_Vector *) a)[i] = pa[i]; ((HVX_Vector *) g)[i] = pg[i]; }
        hvx_sigmoid_f32_aa((uint8_t *) t, (const uint8_t *) g, kp->S);
        hvx_mul_f32_aaa((uint8_t *) g, (const uint8_t *) a, (const uint8_t *) t, kp->S);
        HVX_UVector * po = (HVX_UVector *) ((uint8_t *) (uintptr_t) octx->dsts[0]->data + (size_t) r * kp->nb_o);
        for (uint32_t i = 0; i < kp->S / 32; i++) po[i] = ((const HVX_Vector *) g)[i];
    }
}

MD_HOTZ
int op_md_gatemul(struct htp_ops_context * octx) {
    const struct htp_md_gatemul_params * kp = (const struct htp_md_gatemul_params *) octx->kernel_params;
    if (!octx->src[0] || !octx->src[1] || !octx->dsts[0]) return HTP_STATUS_INVAL_PARAMS;
    if (kp->S > 512 || (kp->S % 32) || kp->R == 0) return HTP_STATUS_NO_SUPPORT;
    const uint32_t nth = MIN(octx->n_threads, MIN(4, kp->R));
    if ((size_t) nth * 3 * 512 * 4 > octx->ctx->vtcm_size) return HTP_STATUS_VTCM_TOO_SMALL;
    struct md_rows_ctx c = { octx, kp->S, kp->R };
    work_queue_run(octx->ctx->work_queue, md_gatemul_thread, &c, nth);
    return HTP_STATUS_OK;
}

static int md_rows_run(struct htp_ops_context * octx, uint32_t n_src, worker_callback_t fn) {
    for (uint32_t i = 0; i < n_src; i++) if (!octx->src[i] || octx->src[i]->type != HTP_TYPE_F32) return HTP_STATUS_INVAL_PARAMS;
    if (!octx->dsts[0] || octx->dsts[0]->type != HTP_TYPE_F32) return HTP_STATUS_INVAL_PARAMS;
    struct md_rows_ctx c = { octx, octx->dsts[0]->ne[0], octx->dsts[0]->ne[1] };
    if (c.S > 512 || (c.S % 32) || octx->src[0]->ne[0] != c.S || octx->src[0]->ne[1] != c.H) return HTP_STATUS_NO_SUPPORT;
    const uint32_t nth = MIN(octx->n_threads, MIN(4, c.H));
    if ((size_t) nth * 3 * 512 * 4 > octx->ctx->vtcm_size) return HTP_STATUS_VTCM_TOO_SMALL;
    work_queue_run(octx->ctx->work_queue, fn, &c, nth);
    return HTP_STATUS_OK;
}

int op_md_rownorm(struct htp_ops_context * octx) { return md_rows_run(octx, 2, md_rownorm_thread); }

// ---------------------------------------------------------------------------------------------------------------------
// option 1 (plan fuse gdnprep / gnorm): the GDN unit of a worker runs the absorbed MD_GDNPREP and MD_GNORM for what it consumes.
// The same row routines, in the same order, on the same input rows as md_gdnprep_thread / md_gnorm_thread: bit-identical by construction.
//   prep  (MQ_GPREP, once per unit, before the first record): gate / beta of ALL heads (elementwise, so any worker's copy has the same values) into the
//         worker's scratch at vtcm_base + ith * MD_GABS_STRIDE (the op area; ops are serialized);
//   q / k (per record): the scaled rms-norm rows of the record's q / k head into the scratch;
//   gnorm (MQ_GNP, once per unit, after the last record): the gated norm of the output rows of the records this worker consumed.
// Every row the parts read or write is in VTCM (arena / ring), checked here (reason 91): no cache maintenance of the absorbed ops exists.
#define MD_GABS_STRIDE 16384u
static inline bool md_gabs_vt(const void * p) { return md_in_vtcm((uintptr_t) p); }
static inline const uint8_t * md_gabs_src(const struct htp_tensor * T, uint32_t item, uint32_t slot) {
    // DMACOH[arena]: a pointer, not read here: every caller checks it with md_gabs_vt (md_in_vtcm, reason 91) before reading; the absorbed rows are in VTCM
    if (!item) return (const uint8_t *) (uintptr_t) T->data;
    return md_q_item_pos(item - 1) == slot ? md_q_item_ptr(item - 1) : NULL;
}
float * md_gabs_scr(struct htp_context * ctx, uint32_t ith) { return (float *) (ctx->vtcm_base + (size_t) ith * MD_GABS_STRIDE); }

// returns false (after md_ss_fail) on a table / tensor mismatch
bool md_gabs_prep(struct htp_context * ctx, const struct md_qabs * A, uint32_t ith, uint32_t code, uint32_t Hv) {
    const struct htp_tensor * tens = md_q.mtens;
    if (!A || !(A->mask & 1u) || !tens) { md_ss_fail(ctx, 90, ith, 1); return false; }
    const uint32_t it = code & 0xffffu, n = (code >> 16) & 0xffu;
    if ((it && n != 2) || (!it && n)) { md_ss_fail(ctx, 90, ith, 2); return false; }
    const struct htp_tensor * al = &tens[A->t_al], * dt = &tens[A->t_dt], * av = &tens[A->t_a], * be = &tens[A->t_be];
    const uint8_t * pdt = md_gabs_src(dt, it, 3), * pav = md_gabs_src(av, it ? it + 1 : 0, 4);
    if (!pdt || !pav || Hv > 128) { md_ss_fail(ctx, 90, ith, 3); return false; }
    if (!md_gabs_vt((const void *) (uintptr_t) al->data) || !md_gabs_vt((const void *) (uintptr_t) be->data) || !md_gabs_vt(pdt) || !md_gabs_vt(pav)) { md_ss_fail(ctx, 91, ith, A->gdn_op); return false; }
    float * a = md_gabs_scr(ctx, ith);   // same layout as md_gdnprep_thread's last thread: a, b, t, u (512 floats each)
    float * b = a + 512, * t = b + 512, * u = t + 512;
    float * x5 = u + 128, * x6 = u + 256;
    (void) t;
    // only the raw inputs are copied here (the ring items of dt / a are released after this call); gate / beta of a head are computed when this worker
    // consumes its record (md_gabs_gb), so every head is computed once per layer over all workers, not once per worker for all heads
    // DMACOH[arena]: al / be checked in VTCM by md_gabs_vt (md_in_vtcm) above (reason 91): no DDR, no cache involved
    memcpy(a,  (const void *) (uintptr_t) al->data, Hv * 4);
    memcpy(b,  pdt, Hv * 4);
    memcpy(x5, pav, Hv * 4);
    // DMACOH[arena]: be->data was checked in VTCM by md_gabs_vt(be->data) at the top of md_gabs_prep (reason 91)
    memcpy(x6, (const void *) (uintptr_t) be->data, Hv * 4);
    return true;
}
// gate / beta of head i (i < Hv of md_gabs_prep) from the raw inputs, with the routines of the all-heads form applied to that element alone (elementwise: bit-identical)
// results at their all-heads places (gate t[i], beta x7[i]); temporaries in the free upper parts of the a / b areas (the raw inputs hold at most 128 values each)
void md_gabs_gb(struct htp_context * ctx, uint32_t ith, uint32_t i) {
    float * a = md_gabs_scr(ctx, ith);
    float * b = a + 512, * t = b + 512, * u = t + 512;
    float * x5 = u + 128, * x6 = u + 256, * x7 = u + 384;
    float * p0 = a + 128, * p1 = a + 256, * p2 = a + 384, * p3 = b + 128, * p4 = b + 256, * p5 = b + 384;
    p0[0] = a[i]; p1[0] = b[i];
    hvx_add_f32_aaa((uint8_t *) p2, (const uint8_t *) p0, (const uint8_t *) p1, 1);   // ADD(alpha, dt)
    const float xv = p2[0];
    p3[0] = (xv > 20.0f) ? xv : logf(1.0f + expf(xv));                                // SOFTPLUS (softplus_f32)
    p4[0] = x5[i];
    hvx_mul_f32_aaa((uint8_t *) p5, (const uint8_t *) p3, (const uint8_t *) p4, 1);   // MUL(softplus, a)
    t[i] = p5[0];
    p0[0] = x6[i];
    hvx_sigmoid_f32_aa((uint8_t *) p1, (const uint8_t *) p0, 1);                      // SIGMOID(beta)
    x7[i] = p1[0];
}
const float * md_gabs_gate(struct htp_context * ctx, uint32_t ith) { return md_gabs_scr(ctx, ith) + 1024; }
const float * md_gabs_beta(struct htp_context * ctx, uint32_t ith) { return md_gabs_scr(ctx, ith) + 1536 + 384; }

// q / k rows of one record (rows iq1 / ik1 of the prep's src 0 / 1) into the scratch above the gate area; returns false on failure
bool md_gabs_qk(struct htp_context * ctx, const struct md_qabs * A, uint32_t ith, uint32_t iq1, uint32_t ik1, const float ** qo, const float ** ko) {
    const struct htp_tensor * tens = md_q.mtens;
    const struct htp_tensor * tq = &tens[A->t_q], * tk = &tens[A->t_k];
    const uint32_t S = tq->ne[0];
    if (iq1 >= tq->ne[1] || ik1 >= tk->ne[1] || tk->ne[0] != S) { md_ss_fail(ctx, 90, ith, 4); return false; }
    if (!md_gabs_vt((const void *) (uintptr_t) tq->data) || !md_gabs_vt((const void *) (uintptr_t) tk->data)) { md_ss_fail(ctx, 91, ith, A->gdn_op | 0x10000); return false; }
    float * base = md_gabs_scr(ctx, ith) + 2048;   // [8 KiB, 16 KiB): in, t, q, k (512 floats each)
    float * in = base, * t = base + 512, * q = base + 1024, * k = base + 1536;
    md_row_in(in, tq, iq1, S);
    hvx_fast_rms_norm_f32((const uint8_t *) in, (uint8_t *) t, S, A->eps_q);
    hvx_scale_offset_f32_aa((uint8_t *) q, (const uint8_t *) t, S, A->scale_q, A->bias_q);
    md_row_in(in, tk, ik1, S);
    hvx_fast_rms_norm_f32((const uint8_t *) in, (uint8_t *) t, S, A->eps_k);
    hvx_scale_offset_f32_aa((uint8_t *) k, (const uint8_t *) t, S, A->scale_k, A->bias_k);
    *qo = q; *ko = k;
    return true;
}

// gated norm of the rows in rows[0..nr) (the records of this worker's unit); the gate / beta area is free again (every record ran)
bool md_gabs_gnorm(struct htp_context * ctx, const struct md_qabs * A, uint32_t ith, uint32_t code, const uint8_t * rows, uint32_t nr) {
    const struct htp_tensor * tens = md_q.mtens;
    if (!A || !(A->mask & 2u) || !tens) { md_ss_fail(ctx, 90, ith, 5); return false; }
    const uint32_t it = code & 0xffffu, n = (code >> 16) & 0xffu;
    if ((it && n != 1) || (!it && n)) { md_ss_fail(ctx, 90, ith, 6); return false; }
    const struct htp_tensor * ti = &tens[A->t_gin], * tw = &tens[A->t_gw], * tz = &tens[A->t_z], * to = &tens[A->t_gout];
    const uint8_t * pw = md_gabs_src(tw, it, 1);
    const uint32_t S = ti->ne[0];
    if (!pw || tz->ne[0] != S || tw->ne[0] != S) { md_ss_fail(ctx, 90, ith, 7); return false; }
    if (!md_gabs_vt((const void *) (uintptr_t) ti->data) || !md_gabs_vt((const void *) (uintptr_t) tz->data) || !md_gabs_vt((const void *) (uintptr_t) to->data) || !md_gabs_vt(pw)) { md_ss_fail(ctx, 91, ith, A->gdn_op | 0x20000); return false; }
    float * a = md_gabs_scr(ctx, ith);   // same layout as md_gnorm_thread: a, w, z, t, u
    float * w = a + 512, * z = w + 512, * t = z + 512, * u = t + 512;
    for (uint32_t i = 0; i < S; i += 32) *(HVX_Vector *) (w + i) = *(const HVX_UVector *) (pw + i * 4);   // md_row_in of row 0
    for (uint32_t j = 0; j < nr; j++) {
        const uint32_t r = rows[j];
        if (r >= ti->ne[1]) { md_ss_fail(ctx, 90, ith, 8); return false; }
        md_row_in(a, ti, r, S);
        md_row_in(z, tz, r, S);
        hvx_fast_rms_norm_mul_f32((const uint8_t *) a, (const uint8_t *) w, (uint8_t *) t, S, A->eps_g);   // RMS_NORM+MUL
        hvx_sigmoid_f32_aa((uint8_t *) u, (const uint8_t *) z, S);                                        // SILU(z)
        hvx_mul_f32_aaa((uint8_t *) u, (const uint8_t *) z, (const uint8_t *) u, S);
        hvx_mul_f32_aaa((uint8_t *) a, (const uint8_t *) t, (const uint8_t *) u, S);                      // MUL
        md_row_out(to, r, a, S);
    }
    return true;
}

// the default conv-step and SiLU kernels as kernel-variant-library entries (registry ids conv4.default, silu.default)
void kvl_def_conv4(const float * x, const float * w, float * out, uint32_t n_ch) { md_ssm_conv_decode_4(x, w, out, n_ch); }
void kvl_def_silu(float * out, const float * x, uint32_t n) { md_silu4_f32(out, x, n); }
