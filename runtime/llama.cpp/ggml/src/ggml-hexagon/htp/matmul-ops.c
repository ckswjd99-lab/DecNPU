#pragma clang diagnostic ignored "-Wgnu-zero-variadic-macro-arguments"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include "md-hot.h"
#include <HAP_farf.h>
#include <HAP_perf.h>
#include <HAP_compute_res.h>

#include <math.h>
#include <string.h>
#include <stdatomic.h>

#include "dma-queue.h"
#include "md-arena.h"
#include "hvx-utils.h"
#include "hvx-dump.h"
#include "hvx-arith.h"
#include "hvx-reduce.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "matmul-ops.h"
#include "htp-vtcm.h"

typedef struct {
    float        *dst;
    dma_addr_t    bias_addr;
    size_t        bias_bytes;
    dma_addr_t    act_dma_addr;
    dma_addr_t    weight;
    dma_queue *   weight_dma;
    int           m;
    int           k;
    int           n;
    int           act_stride;
    uint32_t      act_elem_size;  // 4=F32 src1, 2=F16 src1
    int           weight_stride;
    int           dst_stride;
    uint32_t      bias_stride;
    int           ne02;
    int           ne03;
    int           ne12;
    int           ne13;
    size_t        src0_nb2;
    size_t        src0_nb3;
    size_t        act_nb2;
    size_t        act_nb3;
    size_t        bias_nb2;
    size_t        bias_nb3;
    size_t        dst_nb2;
    size_t        dst_nb3;
    int           r2;
    int           r3;
    struct fastdiv_values div_r2;
    struct fastdiv_values div_r3;
} hmx_mm_f16_f32_batched_params_t;

static bool htp_matmul_has_extended_weight(const struct htp_ops_context * octx, uint32_t n_weights) {
    for (uint32_t i = 0; i < n_weights; ++i) {
        if (htp_tensor_is_extended(octx->src[i])) {
            return true;
        }
    }
    return false;
}

struct htp_mm_context {
    const char * type;
    struct htp_ops_context * octx;
    const struct htp_tensor * act;

    void (*vec_dot_1x1)(const uint32_t n, float * restrict s0,
         const void * restrict vx0,
         const void * restrict vy0);

    void (*vec_dot_2x1)(const uint32_t n, float * restrict s0,
         const void * restrict vx0, const void * restrict vx1,
         const void * restrict vy0);

    void (*vec_dot_2x2)(const uint32_t n, float * restrict s0, float * restrict s1,
         const void * restrict vx0, const void * restrict vx1,
         const void * restrict vy0, const void * restrict vy1);

    void (*vec_dot_32x1)(const uint32_t n, float * restrict s,
         const void * restrict vx,
         const void * restrict vy, uint32_t valid_rows,
         const float * restrict sz);

    // Precomputed values
    uint32_t src0_nrows_per_thread;
    uint32_t src0_row_start;
    uint32_t src0_row_end;
    uint32_t src0_row_size_padded;
    uint32_t act_nrows;
    uint32_t cur_m_start;
    uint32_t cur_m_rows;

    struct fastdiv_values mm_div_ne12_ne1;
    struct fastdiv_values mm_div_ne1;
    struct fastdiv_values mm_div_r2;
    struct fastdiv_values mm_div_r3;
    struct fastdiv_values mm_div_ne11;

    // Precomputed block-parallel quantization values
    uint32_t          quant_ib_first[WORK_QUEUE_MAX_N_THREADS];
    uint32_t          quant_ib_last[WORK_QUEUE_MAX_N_THREADS];
    uint32_t          quant_r[WORK_QUEUE_MAX_N_THREADS];
    uint32_t          quant_c[WORK_QUEUE_MAX_N_THREADS];
    uint32_t          n_quant_tasks;
    uint32_t          n_quant_rows_per_thread;

    // Fields for scattered mapping & HMX support in MUL_MAT_ID
    const uint32_t * matrix_row_counts;
    const struct mmid_row_mapping * matrix_rows;
    uint32_t mapping_stride;

    // Dynamic VTCM pointers allocated sequentially
    uint8_t * vtcm_src0;
    uint8_t * vtcm_act;
    uint8_t * vtcm_bias;
    uint8_t * vtcm_dst;
    uint8_t * vtcm_act_raw;

    // Cached strides
    uint32_t vtcm_src0_stride;
    uint32_t vtcm_act_stride;
    uint32_t vtcm_act_raw_stride;

    // Cached thread offsets/sizes
    uint32_t vtcm_src0_size_per_thread;
    uint32_t vtcm_act_size_per_thread;
    uint32_t vtcm_dst_size_per_thread;

    // memdec: planned op streamed by the DMA agent (NULL = classic per-thread rings)
    const struct md_pf_plan * md_plan;
    bool md_fastk;  // activation quantized in the md4 layout (pf act area) for md4_vec_dot_q4_0_*
    uint8_t * md_act;
    float * md_glu_up;   // (MD_PREGLU + fastk): SWIGLU up operand in VTCM, the quant tasks apply SWIGLU per block
    float * md_glu_tmp;  // per-block sigmoid scratch (same index range as the activation)
    const float * md_glu_gate;   // step 3 (b): SWIGLU gate read in place in the arena (md_quantize_glu_ip_q8_0_tiled_block)
    HVX_Vector md_nrm_scale;          // (qwen35.norm_split): RMS scale of the folded norm (pass 1, main thread); the quant tasks apply pass 2 per block
    const float * md_nrm_x;           // norm input row (arena or fuse copy)
    const float * md_nrm_g;           // gamma row
};

MD_HOTZ
static int htp_mm_init_context(
    struct htp_ops_context * octx,
    const struct htp_mm_kernel_params * kparams
) {
    if (!htp_ops_context_set_n_threads(octx, (uint32_t) kparams->n_threads)) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    if (kparams->n_hmx) {
        if (kparams->n_act_threads <= 0 || kparams->n_act_threads > (int32_t) octx->n_threads) {
            return HTP_STATUS_INVAL_PARAMS;
        }
    }

    return HTP_STATUS_OK;
}

// vdelta control to expand first 32 e8m0 values into 32 uint32 elements
static const uint8_t __attribute__((aligned(128))) expand_x32_e8m0[128] = {
    0x00, 0x00, 0x00, 0x00, 0x01, 0x04, 0x00, 0x00, 0x02, 0x00, 0x08, 0x08, 0x01, 0x02, 0x00, 0x04, 0x04, 0x00, 0x00,
    0x00, 0x11, 0x10, 0x10, 0x10, 0x02, 0x00, 0x04, 0x00, 0x01, 0x02, 0x08, 0x08, 0x08, 0x08, 0x00, 0x00, 0x01, 0x04,
    0x00, 0x00, 0x22, 0x20, 0x20, 0x20, 0x21, 0x22, 0x20, 0x24, 0x04, 0x00, 0x00, 0x00, 0x09, 0x08, 0x00, 0x00, 0x02,
    0x00, 0x04, 0x00, 0x11, 0x12, 0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x01, 0x04, 0x00, 0x00, 0x02, 0x00, 0x08, 0x08,
    0x01, 0x02, 0x00, 0x04, 0x44, 0x40, 0x40, 0x40, 0x41, 0x40, 0x40, 0x40, 0x42, 0x40, 0x44, 0x40, 0x41, 0x42, 0x48,
    0x48, 0x08, 0x08, 0x00, 0x00, 0x01, 0x04, 0x00, 0x00, 0x12, 0x10, 0x10, 0x10, 0x01, 0x02, 0x00, 0x04, 0x04, 0x00,
    0x00, 0x00, 0x09, 0x08, 0x00, 0x00, 0x22, 0x20, 0x24, 0x20, 0x21, 0x22, 0x20, 0x20,
};

// IQ4_NL dequantization LUT: maps 4-bit index (0-15) to int8 kvalue
// kvalues: -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
static const uint8_t __attribute__((aligned(VLEN))) kvalues_iq4nl_lut[] = {
    0x81, 0, 0x98, 0, 0xAD, 0, 0xBF, 0, 0xCF, 0, 0xDD, 0, 0xEA, 0, 0xF6, 0, 0x01, 0, 0x0D, 0, 0x19, 0, 0x26, 0,
    0x35, 0, 0x45, 0, 0x59, 0, 0x71, 0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0,
    0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0,
    0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0,
    0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0, 0,    0,
};

static const uint8_t __attribute__((aligned(VLEN))) kvalues_mxfp4_lut[] = {
    0,    0, 1,    0, 2,    0, 3, 0, 4, 0, 6, 0, 8, 0, 12, 0, 0, 0, 0xff, 0, 0xfe, 0, 0xfd, 0, 0xfc, 0,
    0xfa, 0, 0xf8, 0, 0xf4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0,    0, 0,    0, 0,    0, 0,    0,
    0,    0, 0,    0, 0,    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0,    0, 0,    0, 0,    0, 0,    0,
    0,    0, 0,    0, 0,    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0,    0, 0,    0, 0,    0, 0,    0,
    0,    0, 0,    0, 0,    0, 0, 0, 0, 0, 0, 0, 0, 0, 0,  0, 0, 0, 0,    0, 0,    0, 0,    0,
};

#define htp_matmul_tensors_preamble                                 \
    const struct htp_tensor * restrict src0 = octx->src[0];         \
    const struct htp_tensor * restrict src1 = octx->src[1];         \
    const struct htp_tensor * restrict src2 = octx->src[2];         \
    const struct htp_tensor * restrict  dst = octx->dst;            \
    const struct htp_tensor * restrict  act = src1;                 \
                                                                    \
    const uint32_t ne00 = src0->ne[0];                              \
    const uint32_t ne01 = src0->ne[1];                              \
    const uint32_t ne02 = src0->ne[2];                              \
    const uint32_t ne03 = src0->ne[3];                              \
                                                                    \
    const uint32_t ne10 = src1->ne[0];                              \
    const uint32_t ne11 = src1->ne[1];                              \
    const uint32_t ne12 = src1->ne[2];                              \
    const uint32_t ne13 = src1->ne[3];                              \
                                                                    \
    const uint32_t ne20 = src2 ? src2->ne[0] : 0;                   \
    const uint32_t ne21 = src2 ? src2->ne[1] : 0;                   \
    const uint32_t ne22 = src2 ? src2->ne[2] : 0;                   \
    const uint32_t ne23 = src2 ? src2->ne[3] : 0;                   \
                                                                    \
    const uint32_t ne0 = dst->ne[0];                                \
    const uint32_t ne1 = dst->ne[1];                                \
    const uint32_t ne2 = dst->ne[2];                                \
    const uint32_t ne3 = dst->ne[3];                                \
                                                                    \
    const uint32_t nb00 = src0->nb[0];                              \
    const uint32_t nb01 = src0->nb[1];                              \
    const uint32_t nb02 = src0->nb[2];                              \
    const uint32_t nb03 = src0->nb[3];                              \
                                                                    \
    const uint32_t nb10 = src1->nb[0];                              \
    const uint32_t nb11 = src1->nb[1];                              \
    const uint32_t nb12 = src1->nb[2];                              \
    const uint32_t nb13 = src1->nb[3];                              \
                                                                    \
    const uint32_t nb0 = dst->nb[0];                                \
    const uint32_t nb1 = dst->nb[1];                                \
    const uint32_t nb2 = dst->nb[2];                                \
    const uint32_t nb3 = dst->nb[3];

#define htp_matmul_preamble                                         \
    struct htp_mm_context * mmctx  = data;                          \
    struct htp_ops_context * octx  = mmctx->octx;                   \
    dma_queue * dma_q              = octx->ctx->dma[ith];           \
    uint32_t src0_nrows_per_thread = mmctx->src0_nrows_per_thread;  \
    htp_matmul_tensors_preamble;




// hvx kernels first: the HMX Q6_K dequantizer reuses unpack_q6_k_group from there
#include "hvx-mm-kernels-tiled.h"
#include "hvx-mm-kernels-float.h"
#include "hmx-mm-kernels-tiled.h"
#include "memdec-kern.h"
#include "lm-kern.h"   // lm_head consumer kernels (separate object, pinned qf32 sequence)
#include "kvl/kvl.h"
// (gemv.xg.*): compact copy of the md4 activation operand words in cached DDR (16 words per k-tile: kvl/kvl-gemv-xg.c), written by the md4 quant tasks
// when the plan selects an xg GEMV variant, read by scalar loads in the tile kernels (passed as vx1 of the r = 1 call; every other r = 1 variant ignores vx1).
// Sized for the largest md4 activation area (MD_PF_ACT_BIG / MD4_KT_BYTES k-tiles). Not VTCM: scalar loads from VTCM cost ~55 cycles each.
int  kvl_gemv_xg_actc_bounded(const uint8_t * act, uint32_t * actc, uint32_t cap_kt, uint32_t kt0, uint32_t nkt);   // -1 = would not fit, nothing written
int  kvl_gemv_is_xg(const void * fn);
// (v75 4B hang): sized for the largest md4 area of ANY flag set: HTP_F2_ACTHUGE (MD_PF_ACT_HUGE, K up to 9824 = 307 k-tiles); the first build sized it
// for MD_PF_ACT_BIG (157 k-tiles) and the 4B ffn_down (K 9216, 288 k-tiles) overwrote md_sr_n / md_ss behind it. Every write is also bounded (md_xg_actc_blocks).
#define MD_ACTC_KT (MD_PF_ACT_HUGE / MD4_KT_BYTES + 4)
_Static_assert(MD_PF_ACT_HUGE >= MD_PF_ACT_BIG && MD_PF_ACT_BIG >= MD_PF_ACT_BYTES, "md_actc_buf must cover the largest md4 activation area");
uint32_t md_actc_buf[MD_ACTC_KT * 16] __attribute__((aligned(128)));
static inline bool md_xg_on(const struct htp_context * ctx) {
    const uint8_t sel = ctx->md_kvl[KVL_GEMV_Q4_0];
    return sel && sel <= kvl_registry_n && kvl_gemv_is_xg(kvl_registry[sel - 1].fn[0]);
}
// the compact words of md4 blocks [ib0, ib1) (4 k-tiles each), then syncht: the HVX stores into DDR complete before this task signals the consume barrier
static inline void md_xg_actc_blocks(const struct htp_context * ctx, const uint8_t * md_act, uint32_t ib0, uint32_t ib1) {
    if (!md_xg_on(ctx) || ib1 <= ib0) return;
    for (uint32_t ib = ib0; ib < ib1; ib++)   // bounded: a block past MD_ACTC_KT is a SITE failure of the selection (loud), never a write past the buffer
        if (kvl_gemv_xg_actc_bounded(md_act, md_actc_buf, MD_ACTC_KT, 4 * ib, 4)) { kvl_bad(ctx->md_kvl[KVL_GEMV_Q4_0], 0, KVL_WHY_SITE); return; }
    asm volatile("syncht" ::: "memory");
}
#include "md-step.h"
#include "hex-ord.h"
#include "md-q35tab.h"
#include "md-trace.h"
_Static_assert(MD4_KT_BYTES == 1280, "md-q35.c (CKW activation hash) assumes MD4_KT_BYTES == 1280");

// Specialized repacked matmul macros
// memdec (MDSPLIT): weight tile-row DMA arguments (dst_stride, src_stride, row_size, nrows): the 640-B padded 2-D
// transfer, or (SPLIT) one contiguous tile-row of the split layout into the same slot (kernels read it split)
#define MD_TROW_ARGS(SPLIT, ats, ts, nk) (SPLIT) ? (ts) * (nk) : (ats), (ts), (SPLIT) ? (ts) * (nk) : (ts), (SPLIT) ? 1u : (nk)

#define MATMUL_2D_REPACKED_IMPL_X(SUFFIX, TILE_SIZE, DOT_2X2, DOT_2X1, SPLIT)                                                                       \
static void hvx_mm_2d_repacked_##SUFFIX(unsigned int nth, unsigned int ith, void * data) {                                                 \
    htp_matmul_preamble;                                                                                                                   \
                                                                                                                                           \
    const uint32_t src0_nrows = mmctx->src0_row_end - mmctx->src0_row_start;                                                               \
    const uint32_t act_nrows = mmctx->cur_m_rows ? mmctx->cur_m_rows : (ne11 * ne12 * ne13);                                               \
    const uint32_t cur_m_start = mmctx->cur_m_start;                                                                                       \
                                                                                                                                           \
    const uint32_t src0_start_row  = mmctx->src0_row_start + src0_nrows_per_thread * ith;                                                  \
    const uint32_t src0_end_row    = MIN(src0_start_row + src0_nrows_per_thread, mmctx->src0_row_end);                                     \
                                                                                                                                           \
    struct htp_thread_trace * tr = &octx->ctx->trace[ith];                                                                                 \
                                                                                                                                           \
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;                               \
    const uint32_t n_prefetch = kparams->n_prefetch;                                                                                       \
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);                                  \
                                                                                                                                           \
    const size_t dst_row_size  = nb1;                                                                                                      \
    const size_t act_row_size = nb11;                                                                                                      \
    const size_t act_stride = mmctx->vtcm_act_stride;                                                                                      \
    const size_t src2_stride = src2 ? ((src2->ne[1] == 1) ? 0 : src2->nb[1]) : 0;                                                          \
                                                                                                                                           \
    uint8_t * restrict vtcm_dst_ptr  = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_thread  * ith;                                          \
    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_thread * ith;                                          \
    uint8_t * restrict act_data = mmctx->vtcm_act;                                                                                         \
                                                                                                                                           \
    const dma_addr_t src0_row = src0->data;                                                                                                \
                                                                                                                                           \
    const uint32_t tile_size = TILE_SIZE;                                                                                                  \
    const uint32_t aligned_tile_size = hex_align_up(tile_size, 128);                                                                       \
                                                                                                                                           \
    uint32_t n_k_tiles_w = ne00 / 32;                                                                                                      \
    uint32_t n_k_tiles_a = ne10 / 32;                                                                                                      \
    uint32_t tile_row_stride = n_k_tiles_w * tile_size;                                                                                    \
    uint32_t tile_row_transfer_size_aligned = n_k_tiles_a * aligned_tile_size;                                                             \
                                                                                                                                           \
    uint32_t ct_start = src0_start_row / 32;                                                                                               \
    uint32_t ct_end   = (src0_end_row + 31) / 32;                                                                                          \
                                                                                                                                           \
    uint32_t push_ct = ct_start;                                                                                                           \
    if (src0_start_row < src0_end_row) {                                                                                                   \
        for (uint32_t d = 0; d < n_prefetch && push_ct < ct_end; d++, push_ct++) {                                                         \
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + d * tile_row_transfer_size_aligned,                                        \
                           src0_row + push_ct * tile_row_stride), MD_TROW_ARGS(SPLIT, aligned_tile_size, tile_size, n_k_tiles_a));         \
        }                                                                                                                                  \
    }                                                                                                                                      \
                                                                                                                                           \
    if (src0_start_row >= src0_end_row) {                                                                                                  \
        return;                                                                                                                            \
    }                                                                                                                                      \
                                                                                                                                           \
    for (uint32_t ct = ct_start; ct < ct_end; ct++) {                                                                                      \
        const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;                                                                        \
                                                                                                                                           \
        int valid_rows = (int)ne0 - (int)(ct * 32);                                                                                        \
        valid_rows = MIN(32, MAX(0, valid_rows));                                                                                          \
                                                                                                                                           \
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);                                                                             \
        uint32_t ir1 = 0;                                                                                                                  \
        for (; ir1 + 1 < act_nrows; ir1 += 2) {                                                                                            \
            const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (ir1+0) * act_stride);                                       \
            const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (ir1+1) * act_stride);                                       \
            float * restrict dst_row0 = (float *) (dst->data + ((cur_m_start + ir1+0) * dst_row_size));                                    \
            float * restrict dst_row1 = (float *) (dst->data + ((cur_m_start + ir1+1) * dst_row_size));                                    \
                                                                                                                                           \
            float * dst_ptr0 = &dst_row0[ct * 32];                                                                                         \
            float * dst_ptr1 = &dst_row1[ct * 32];                                                                                         \
                                                                                                                                           \
            const float * src2_ptr0 = NULL;                                                                                                \
            const float * src2_ptr1 = NULL;                                                                                                \
            if (src2) {                                                                                                                    \
                const float * restrict src2_row0 = (const float *) ((const uint8_t *) src2->data + ((cur_m_start + ir1+0) * src2_stride)); \
                const float * restrict src2_row1 = (const float *) ((const uint8_t *) src2->data + ((cur_m_start + ir1+1) * src2_stride)); \
                src2_ptr0 = &src2_row0[ct * 32];                                                                                           \
                src2_ptr1 = &src2_row1[ct * 32];                                                                                           \
            }                                                                                                                              \
            DOT_2X2(ne10, dst_ptr0, dst_ptr1, w_tile, act_col0, act_col1, valid_rows, src2_ptr0, src2_ptr1);                               \
        }                                                                                                                                  \
                                                                                                                                           \
        for (; ir1 < act_nrows; ++ir1) {                                                                                                   \
            const uint8_t * restrict act_col = (const uint8_t *) (act_data + ir1 * act_stride);                                            \
            float * restrict dst_row          = (float *) (dst->data + ((cur_m_start + ir1) * dst_row_size));                              \
            float * dst_ptr = &dst_row[ct * 32];                                                                                           \
                                                                                                                                           \
            const float * src2_ptr = NULL;                                                                                                 \
            if (src2) {                                                                                                                    \
                const float * restrict src2_row = (const float *) ((const uint8_t *) src2->data + ((cur_m_start + ir1) * src2_stride));    \
                src2_ptr = &src2_row[ct * 32];                                                                                             \
            }                                                                                                                              \
            DOT_2X1(ne10, dst_ptr, w_tile, act_col, valid_rows, src2_ptr);                                                                 \
        }                                                                                                                                  \
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);                                                                              \
                                                                                                                                           \
        if (push_ct < ct_end) {                                                                                                            \
            dma_queue_push(dma_q, dma_make_data(w_tile, src0_row + push_ct * tile_row_stride),                                             \
                           MD_TROW_ARGS(SPLIT, aligned_tile_size, tile_size, n_k_tiles_a));                                                \
            push_ct++;                                                                                                                     \
        }                                                                                                                                  \
    }                                                                                                                                      \
}
#define MATMUL_2D_REPACKED_IMPL(SUFFIX, TILE_SIZE, DOT_2X2, DOT_2X1) MATMUL_2D_REPACKED_IMPL_X(SUFFIX, TILE_SIZE, DOT_2X2, DOT_2X1, 0)

#define MATVEC_2D_REPACKED_IMPL_X(SUFFIX, TILE_SIZE, DOT_2X1, SPLIT)                                                              \
static void hvx_mv_2d_repacked_##SUFFIX(unsigned int nth, unsigned int ith, void * data) {                               \
    htp_matmul_preamble;                                                                                                 \
                                                                                                                         \
    const uint32_t src0_nrows = mmctx->src0_row_end - mmctx->src0_row_start;                                             \
                                                                                                                         \
    const uint32_t src0_start_row  = mmctx->src0_row_start + src0_nrows_per_thread * ith;                                \
    const uint32_t src0_end_row    = MIN(src0_start_row + src0_nrows_per_thread, mmctx->src0_row_end);                   \
                                                                                                                         \
    struct htp_thread_trace * tr = &octx->ctx->trace[ith];                                                               \
                                                                                                                         \
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;             \
    const uint32_t n_prefetch = kparams->n_prefetch;                                                                     \
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);                \
                                                                                                                         \
    const size_t dst_row_size  = nb1;                                                                                    \
    const size_t act_row_size = nb11;                                                                                    \
    const size_t act_stride = mmctx->vtcm_act_stride;                                                                    \
                                                                                                                         \
    uint8_t * vtcm_dst_ptr  = mmctx->vtcm_dst + mmctx->vtcm_dst_size_per_thread * ith;                                   \
    uint8_t * vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_thread * ith;                                 \
    uint8_t * act_data = mmctx->vtcm_act;                                                                                \
                                                                                                                         \
    float * tmp = (float *) vtcm_dst_ptr;                                                                                \
                                                                                                                         \
    const dma_addr_t src0_row = src0->data;                                                                              \
                                                                                                                         \
    const uint8_t * restrict act_col = (const uint8_t *) act_data;                                                       \
    float * restrict dst_col          = (float *) dst->data;                                                             \
                                                                                                                         \
    const uint32_t tile_size = TILE_SIZE;                                                                                \
    const uint32_t aligned_tile_size = hex_align_up(tile_size, 128);                                                     \
                                                                                                                         \
    uint32_t n_k_tiles_w = ne00 / 32;                                                                                    \
    uint32_t n_k_tiles_a = ne10 / 32;                                                                                    \
    uint32_t tile_row_stride = n_k_tiles_w * tile_size;                                                                  \
    uint32_t tile_row_transfer_size_aligned = n_k_tiles_a * aligned_tile_size;                                           \
                                                                                                                         \
    uint32_t ct_start = src0_start_row / 32;                                                                             \
    uint32_t ct_end   = (src0_end_row + 31) / 32;                                                                        \
                                                                                                                         \
    uint32_t push_ct = ct_start;                                                                                         \
    if (src0_start_row < src0_end_row) {                                                                                 \
        if (src2) {                                                                                                      \
            float * vtcm_bias_ptr = (float *) mmctx->vtcm_bias + src0_start_row;                                         \
            const dma_addr_t src2_addr = src2->data + src0_start_row * sizeof(float);                                    \
            int slice_size = (int)MIN(src0_end_row, ne0) - (int)src0_start_row;                                          \
            if (slice_size > 0) {                                                                                        \
                dma_queue_push(dma_q, dma_make_data(vtcm_bias_ptr, src2_addr),                                           \
                               slice_size * sizeof(float), slice_size * sizeof(float), slice_size * sizeof(float), 1);   \
                dma_queue_pop_nowait(dma_q);                                                                             \
            }                                                                                                            \
        }                                                                                                                \
        for (uint32_t d = 0; d < n_prefetch && push_ct < ct_end; d++, push_ct++) {                                       \
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + d * tile_row_transfer_size_aligned,                      \
                           src0_row + push_ct * tile_row_stride), MD_TROW_ARGS(SPLIT, aligned_tile_size, tile_size, n_k_tiles_a)); \
        }                                                                                                                \
    }                                                                                                                    \
                                                                                                                         \
    if (src0_start_row >= src0_end_row) {                                                                                \
        return;                                                                                                          \
    }                                                                                                                    \
                                                                                                                         \
    for (uint32_t ct = ct_start; ct < ct_end; ct++) {                                                                    \
        const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;                                                      \
                                                                                                                         \
        float * dst_ptr = &tmp[ct * 32 - src0_start_row];                                                                \
        int valid_rows = (int)ne0 - (int)(ct * 32);                                                                      \
        valid_rows = MIN(32, MAX(0, valid_rows));                                                                        \
                                                                                                                         \
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);                                                           \
        if (!(octx->ctx->md_flags & HTP_MD_NOCOMP)) {                                                                    \
            DOT_2X1(ne10, dst_ptr, w_tile, act_col, valid_rows, NULL);                                                   \
        }                                                                                                                \
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);                                                            \
                                                                                                                         \
        if (push_ct < ct_end) {                                                                                          \
            dma_queue_push(dma_q, dma_make_data(w_tile, src0_row + push_ct * tile_row_stride),                           \
                           MD_TROW_ARGS(SPLIT, aligned_tile_size, tile_size, n_k_tiles_a));                              \
            push_ct++;                                                                                                   \
        }                                                                                                                \
    }                                                                                                                    \
                                                                                                                         \
    int copy_cnt = (int)MIN(src0_end_row, ne0) - (int)src0_start_row;                                                    \
    if (copy_cnt > 0) {                                                                                                  \
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct_end);                                                       \
        if (src2) {                                                                                                      \
            hvx_add_f32_uuu((uint8_t *) &dst_col[src0_start_row],                                                        \
                            (const uint8_t *) tmp,                                                                       \
                            (const uint8_t *) ((const float *) mmctx->vtcm_bias + src0_start_row),                       \
                            copy_cnt);                                                                                   \
        } else {                                                                                                         \
            hvx_copy_f32_ua((uint8_t *) &dst_col[src0_start_row], (uint8_t *) tmp, copy_cnt);                            \
        }                                                                                                                \
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct_end);                                                        \
    }                                                                                                                    \
}
#define MATVEC_2D_REPACKED_IMPL(SUFFIX, TILE_SIZE, DOT_2X1) MATVEC_2D_REPACKED_IMPL_X(SUFFIX, TILE_SIZE, DOT_2X1, 0)

#define MATMUL_NX_2D_REPACKED_IMPL_X(SUFFIX, TILE_SIZE, DOT_2X2, DOT_2X1, SPLIT)                                                           \
static void hvx_mm_nx_2d_repacked_##SUFFIX(unsigned int nth, unsigned int ith, void * data) {                                     \
    struct htp_mm_context * mmctx = data;                                                                                         \
    struct htp_ops_context * octx = mmctx->octx;                                                                                  \
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;                      \
    const uint32_t n_weights = kparams->n_weights;                                                                                \
                                                                                                                                  \
    const struct htp_tensor * restrict act = octx->src[n_weights]; /* x */                                                        \
    const uint32_t ne10 = act->ne[0];                                                                                             \
    const uint32_t act_nrows = act->ne[1] * act->ne[2] * act->ne[3];                                                              \
    const size_t act_stride = mmctx->vtcm_act_stride;                                                                             \
                                                                                                                                  \
    uint8_t * restrict vtcm_weight_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_thread * ith;                               \
    uint8_t * restrict act_data        = mmctx->vtcm_act;                                                                         \
                                                                                                                                  \
    struct htp_thread_trace * tr = &octx->ctx->trace[ith];                                                                        \
    const uint32_t n_prefetch = kparams->n_prefetch;                                                                              \
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);                         \
                                                                                                                                  \
    const uint32_t tile_size = TILE_SIZE;                                                                                         \
    const uint32_t aligned_tile_size = hex_align_up(tile_size, 128);                                                              \
    uint32_t n_k_tiles_a = ne10 / 32;                                                                                             \
    uint32_t tile_row_transfer_size_aligned = n_k_tiles_a * aligned_tile_size;                                                    \
                                                                                                                                  \
    for (uint32_t widx = 0; widx < n_weights; widx++) {                                                                           \
        const struct htp_tensor * restrict src_w = octx->src[widx];                                                               \
        const struct htp_tensor * restrict dst   = octx->dsts[widx];                                                              \
        if (!src_w || !dst) continue;                                                                                             \
        dma_queue * dma_q = octx->ctx->dma[ith];                                                                                  \
                                                                                                                                  \
        const uint32_t ne00 = src_w->ne[0];                                                                                       \
        const uint32_t ne01 = src_w->ne[1];                                                                                       \
        const size_t dst_row_size = dst->nb[1];                                                                                   \
        const dma_addr_t src_w_row = src_w->data;                                                                                 \
                                                                                                                                  \
        uint32_t n_k_tiles_w = ne00 / 32;                                                                                         \
        uint32_t tile_row_stride = n_k_tiles_w * tile_size;                                                                       \
                                                                                                                                  \
        uint32_t src0_start_row = 0;                                                                                              \
        uint32_t src0_end_row   = ne01;                                                                                           \
        if (octx->ctx->mdev.count > 1) {                                                                                          \
            const bool can_split = htp_tensor_can_row_partition(dst, sizeof(float));                                              \
            const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(ne01, can_split ? 32 : 0,                        \
                                                         octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div); \
            src0_start_row = range.start;                                                                                         \
            src0_end_row   = range.start + range.count;                                                                           \
        }                                                                                                                         \
                                                                                                                                  \
        const uint32_t nrows = src0_end_row - src0_start_row;                                                                     \
        uint32_t src0_nrows_per_thread = fastdiv(nrows + nth - 1, &octx->n_threads_div);                                          \
        src0_nrows_per_thread = hex_round_up(src0_nrows_per_thread, 32);                                                          \
                                                                                                                                  \
        const uint32_t start_row = src0_start_row + src0_nrows_per_thread * ith;                                                  \
        const uint32_t end_row   = MIN(start_row + src0_nrows_per_thread, src0_end_row);                                          \
        if (start_row >= end_row) continue;                                                                                       \
                                                                                                                                  \
        uint32_t ct_start = start_row / 32;                                                                                       \
        uint32_t ct_end   = (end_row + 31) / 32;                                                                                  \
                                                                                                                                  \
        uint32_t push_ct = ct_start;                                                                                              \
        for (uint32_t d = 0; d < n_prefetch && push_ct < ct_end; d++, push_ct++) {                                                \
            dma_queue_push(dma_q, dma_make_data(vtcm_weight_ptr + d * tile_row_transfer_size_aligned,                             \
                           src_w_row + push_ct * tile_row_stride), MD_TROW_ARGS(SPLIT, aligned_tile_size, tile_size, n_k_tiles_a)); \
        }                                                                                                                         \
                                                                                                                                  \
        for (uint32_t ct = ct_start; ct < ct_end; ct++) {                                                                         \
            const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;                                                           \
            int valid_rows = (int)ne01 - (int)(ct * 32);                                                                          \
            valid_rows = MIN(32, MAX(0, valid_rows));                                                                             \
                                                                                                                                  \
            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);                                                                \
            uint32_t ir1 = 0;                                                                                                     \
            for (; ir1 + 1 < act_nrows; ir1 += 2) {                                                                               \
                const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (ir1+0) * act_stride);                          \
                const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (ir1+1) * act_stride);                          \
                                                                                                                                  \
                float * restrict dst_row0 = (float *) (dst->data + ((ir1+0) * dst_row_size));                                     \
                float * restrict dst_row1 = (float *) (dst->data + ((ir1+1) * dst_row_size));                                     \
                float * dst_ptr0 = &dst_row0[ct * 32];                                                                            \
                float * dst_ptr1 = &dst_row1[ct * 32];                                                                            \
                                                                                                                                  \
                DOT_2X2(ne10, dst_ptr0, dst_ptr1, w_tile, act_col0, act_col1, valid_rows, NULL, NULL);                            \
            }                                                                                                                     \
                                                                                                                                  \
            for (; ir1 < act_nrows; ++ir1) {                                                                                      \
                const uint8_t * restrict act_col = (const uint8_t *) (act_data + ir1 * act_stride);                               \
                float * restrict dst_row = (float *) (dst->data + (ir1 * dst_row_size));                                          \
                float * dst_ptr = &dst_row[ct * 32];                                                                              \
                DOT_2X1(ne10, dst_ptr, w_tile, act_col, valid_rows, NULL);                                                        \
            }                                                                                                                     \
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);                                                                 \
                                                                                                                                  \
            if (push_ct < ct_end) {                                                                                               \
                dma_queue_push(dma_q, dma_make_data(w_tile, src_w_row + push_ct * tile_row_stride),                               \
                               MD_TROW_ARGS(SPLIT, aligned_tile_size, tile_size, n_k_tiles_a));                                   \
                push_ct++;                                                                                                        \
            }                                                                                                                     \
        }                                                                                                                         \
    }                                                                                                                             \
}
#define MATMUL_NX_2D_REPACKED_IMPL(SUFFIX, TILE_SIZE, DOT_2X2, DOT_2X1) MATMUL_NX_2D_REPACKED_IMPL_X(SUFFIX, TILE_SIZE, DOT_2X2, DOT_2X1, 0)

MATMUL_2D_REPACKED_IMPL(q4_0,       576,  tiled_vec_dot_q4_0_32x2,  tiled_vec_dot_q4_0_32x1)
MATMUL_2D_REPACKED_IMPL_X(q4_0s,    576,  tiled_vec_dot_q4_0s_32x2, tiled_vec_dot_q4_0s_32x1, 1)   // memdec (MDSPLIT)
MATMUL_2D_REPACKED_IMPL(q4_1,       640,  tiled_vec_dot_q4_1_32x2,  tiled_vec_dot_q4_1_32x1)
MATMUL_2D_REPACKED_IMPL(q8_0,       1088, tiled_vec_dot_q8_0_32x2,  tiled_vec_dot_q8_0_32x1)
MATMUL_2D_REPACKED_IMPL(q6_k,       896,  tiled_vec_dot_q6_k_32x2,  tiled_vec_dot_q6_k_32x1)
MATMUL_2D_REPACKED_IMPL(q5_k,       768,  tiled_vec_dot_q5_k_32x2,  tiled_vec_dot_q5_k_32x1)
MATMUL_2D_REPACKED_IMPL(q3_k,       512,  tiled_vec_dot_q3_k_32x2,  tiled_vec_dot_q3_k_32x1)
MATMUL_2D_REPACKED_IMPL(q2_k,       512,  tiled_vec_dot_q2_k_32x2,  tiled_vec_dot_q2_k_32x1)
MATMUL_2D_REPACKED_IMPL(iq4nl,      576,  tiled_vec_dot_iq4nl_32x2, tiled_vec_dot_iq4nl_32x1)
MATMUL_2D_REPACKED_IMPL(mxfp4,      544,  tiled_vec_dot_mxfp4_32x2, tiled_vec_dot_mxfp4_32x1)

// memdec: GEMV consumer for ops streamed by the DMA agent (1-row activation, Q4_0, MUL_MAT / MUL_MAT_ADD / MUL_MAT_NX).
// Tiles (all ct-rows of weight 0, then weight 1, ...) are taken dynamically from p->next_t by the GEMV jobs and, in
// dedicated mode, by the agent thread when it cannot issue more DMA. Per tile the result is bit-identical to
// hvx_mv_2d_repacked_q4_0 / hvx_mm_nx_2d_repacked_q4_0: same dot kernel, same residual add.
// memdec: running arg-max of a consumer slot over the 32 outputs of tile-row ct (ties: lower index)
// the full, unbanned tiles go into a per-slot vector state instead: per lane the largest value and its lowest row (ties: lower row), 6 HVX
// operations per tile and no vector -> scalar transfer (the HVX reduction + scalar search cost about 0.18 ms per step on the v75 0.8B lm_head, whose 4 workers are
// compute-bound). md_amax_fold reduces the lanes into md_amax_val / md_amax_idx with the same rule after the op: the same token as the scalar path, bit for bit.
// The state lives in VTCM (the top 4 KiB of the op scratch below the reserve; nothing else uses that area during the lm_head, the last op): in DSP heap memory
// every tile paid an L2 round trip for 2 vector loads and 2 stores (v75 0.8B: lm_head +0.20 ms with the state in DDR)
#ifndef MD_AMAX_VTCM_OFF
#define MD_AMAX_VTCM_OFF 4096u
#endif
// layout (agreed with LM): md_amax_st[slot][0] = largest value per lane, [1] = its row (INT32_MAX = none); 256 B per slot, adjacent, 256-B aligned; ctx->md_amax_st points to it
static inline HVX_Vector (*md_amax_st_of(struct htp_context * ctx))[2] { return (HVX_Vector (*)[2]) (ctx->vtcm_base + ctx->vtcm_size - MD_AMAX_VTCM_OFF); }
#define MD_AMAX_ST(c) ((HVX_Vector (*)[2]) (c)->md_amax_st)
_Static_assert(2 * (HTP_MAX_NTHREADS + 1) * 128 <= MD_AMAX_VTCM_OFF, "arg-max state fits its VTCM area");
static const int32_t md_amax_iota[32] __attribute__((aligned(128))) = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 };
MD_HOTZ
void md_amax_fold(struct htp_context * ctx) {
    if (ctx->md_amax_folded || !ctx->md_amax_valid || !ctx->md_amax_st) return;   // nothing tracked in this batch (the state of an earlier batch is not read)
    ctx->md_amax_folded = true;
    HVX_Vector lv[2] __attribute__((aligned(128)));
    for (uint32_t s = 0; s <= HTP_MAX_NTHREADS; s++) {
        lv[0] = MD_AMAX_ST(ctx)[s][0]; lv[1] = MD_AMAX_ST(ctx)[s][1];
        asm volatile("syncht" ::: "memory");   // the vector stores above complete before the scalar loads below
        const float * v = (const float *) &lv[0];
        const int32_t * r = (const int32_t *) &lv[1];
        float best = ctx->md_amax_val[s]; int32_t bi = ctx->md_amax_idx[s];
        for (int l = 0; l < 32; l++) {
            if (r[l] == INT32_MAX || v[l] == -INFINITY) continue;   // no tile in this lane, or only -inf values (never a best, as in the scalar path)
            if (bi < 0 || v[l] > best || (v[l] == best && r[l] < bi)) { best = v[l]; bi = r[l]; }
        }
        ctx->md_amax_val[s] = best; ctx->md_amax_idx[s] = bi;
    }
}
static inline void md_amax_tile(struct htp_context * ctx, uint32_t slot, uint32_t row0, const float * tmp, int valid) {
    // MDAMAXFIX (vbcfg 0x80000000): the kernel wrote tmp with HVX stores; the scalar loads below must not run ahead of them (a stale read finds no element equal to the maximum and
    // the tile silently drops out of the arg-max: a speculated token that differs from the logits' arg-max, seen as a rare spurious spec miss on v75)
    const bool fix = (ctx->md_vbcfg & 0x80000000u) != 0;
    if (fix) asm volatile("syncht" ::: "memory");
    float best = ctx->md_amax_val[slot];
    int32_t bi = ctx->md_amax_idx[slot];
    bool banned = false;
    for (uint32_t b = 0; b < ctx->md_amax_nban; b++) {
        const int32_t r = ctx->md_amax_ban[b];
        banned = banned || (r >= (int32_t) row0 && r < (int32_t) row0 + 32);
    }
    if (valid == 32 && !banned && !fix) {   // vector state (MDAMAXFIX keeps the scalar path as its own diagnostic)
        HVX_Vector * const pv = &MD_AMAX_ST(ctx)[slot][0], * const pr = &MD_AMAX_ST(ctx)[slot][1];
        const HVX_Vector v = *(const HVX_Vector *) tmp, vm = *pv, vr = *pr;
        const HVX_Vector rows = Q6_Vw_vadd_VwVw(*(const HVX_Vector *) md_amax_iota, Q6_V_vsplat_R((int32_t) row0));
        const HVX_VectorPred gt = Q6_Q_vcmp_gt_VsfVsf(v, vm), lt = Q6_Q_vcmp_gt_VsfVsf(vm, v);
        const HVX_VectorPred eq = Q6_Q_not_Q(Q6_Q_or_QQ(gt, lt));   // equal values (logits are never NaN)
        const HVX_VectorPred take = Q6_Q_or_QQ(gt, Q6_Q_and_QQ(eq, Q6_Q_vcmp_gt_VwVw(vr, rows)));
        *pv = Q6_V_vmux_QVV(take, v, vm);
        *pr = Q6_V_vmux_QVV(take, rows, vr);
        return;
    }
    if (valid == 32 && !banned) {
        HVX_VectorAlias m;
        m.v = hvx_vec_reduce_max_f32(*(const HVX_Vector *) tmp);
        const float mv = m.fp32[0];
        if (bi >= 0 && (mv < best || (mv == best && (int32_t) row0 > bi))) return;
        if (bi < 0 && mv == -INFINITY) return;
        for (int i = 0; i < 32; i++) {
            if (tmp[i] == mv) {
                if (bi < 0 || mv > best || (int32_t) (row0 + i) < bi) { ctx->md_amax_val[slot] = mv; ctx->md_amax_idx[slot] = (int32_t) (row0 + i); }
                return;
            }
        }
        if (fix) ctx->md_amax_bad = 1;   // no element equals the maximum that the HVX reduction found
        return;
    }
    for (int i = 0; i < valid; i++) {
        const int32_t r = (int32_t) row0 + i;
        bool ban = false;
        for (uint32_t b = 0; b < ctx->md_amax_nban; b++) ban = ban || ctx->md_amax_ban[b] == r;
        if (ban) continue;
        const float v = tmp[i];
        if (bi < 0 ? v != -INFINITY : (v > best || (v == best && r < bi))) { best = v; bi = r; }
    }
    ctx->md_amax_val[slot] = best;
    ctx->md_amax_idx[slot] = bi;
}

// smalldma (HTP_F2_SDSH): the output row also goes to the VTCM shadow (aligned: ct * 32 floats); the DDR row gets the same
// bytes (the residual sum is computed once, into the shadow, then copied)
static inline void md_tile_store_sh(const struct md_tile_ctx * tc, uint32_t w, uint32_t ct, const float * tmp, int valid) {
    float * d  = tc->dst[w] + ct * 32;
    float * sh = tc->sh[w] + ct * 32;
    if (tc->src2) {
        hvx_add_f32_uuu((uint8_t *) sh, (const uint8_t *) tmp, (const uint8_t *) (tc->src2 + ct * 32), valid);
    } else {
        hvx_copy_f32_aa((uint8_t *) sh, (const uint8_t *) tmp, valid);
    }
    hvx_copy_f32_ua((uint8_t *) d, (const uint8_t *) sh, valid);
}

// `lean` = the consumer loop of the stream engine found, once per job, that no per-tile diagnostic or fence mode is on (hang table, trace, guard
// mode, release fence / step.ord, ring check, schedule mode): the tile then runs without loading those per-batch constants again for every tile. The arithmetic,
// the wait for the tile's DMA and the release store are the same.
static inline __attribute__((always_inline)) bool md_gemv_tile_q4_0_i(struct htp_context * ctx, const struct md_tile_ctx * tc, uint32_t t, uint32_t slot, const bool lean) {
    struct md_pf_state * pf = ctx->pf;
    const struct md_pf_plan * p = tc->plan;
    uint32_t w = 0, ct = t;
    while (w < p->n_w && ct >= p->n_ct[w]) { ct -= p->n_ct[w]; w++; }
    const uint32_t k = pf->tile_off + p->tile_base + t;
    if (!lean) md_diag(MD_DS_GEMV_TILE, k, pf->tile_off + (uint32_t) ((struct md_pf_plan *) tc->plan)->tile_base, (uint32_t) t | (slot << 24));   // hang diagnostics (single tile)
    // Q8: Qwen3.5 step tables: the cursor has already waited for the tile's DMA; its ring address is one inline table read (item_off of the op was fetched at the job start),
    // not the md_pf_wait_tile -> md_ss_item_ptr -> md_q_item_ptr call chain per tile
    const uint8_t * tile = lean ? md_pf_wait_tile_stream(pf, k) : (md_ss.run && md_ss.q) ? md_ss.ring + (size_t) md_ss.q->item_off[k] * 128 : md_pf_wait_tile(pf, k);
    if (!tile) return false;
    asm volatile("" ::: "memory");

    struct htp_thread_trace * tr = &ctx->trace[slot];
    float * tmp = (float *) (pf->scratch + 256 * slot);   // the carve's per-thread scratch (not ring + ring_units: the GDN record buffer sits there, vtcm.gdn_rec_buf)
    int valid = (int) tc->ne1[w] - (int) (ct * 32);
    valid = MIN(32, MAX(0, valid));
    const bool ckw = !lean && __builtin_expect(md_trc.ck == 6 && md_trc.state == 1, 0);   // CKW: weights as read from the ring, before and after the dot product
    uint64_t ckw_pre = 0;
    if (ckw) ckw_pre = md_ckw_pre(tile, p->aligned_tile_size);

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
    if (!tc->nocomp && !__builtin_expect((ctx->md_ebv[3] >> 31) != 0, 0)) {   // GGML_HEXAGON_MDNULLC also on the stream path: the tile is waited for and released, its bytes are never read (timing only, output INVALID)
        if (p->layout == 2) {   // (MDSPLIT): split tile-row, all loads aligned
            const kvl_gemv_fn kvg = (kvl_gemv_fn) kvl_sel_req(ctx->md_kvl[KVL_GEMV_Q4_0], 0, tc->fastk && (p->n_k_tiles <= MD_ACTC_KT || !md_xg_on(ctx)));   // kernel variant library (plan key kvl.gemv);: the compact copy covers the op
            if (kvg) kvg(p->n_k_tiles * 32, tmp, tile, md_actc_buf, tc->act, valid);   // vx1 = md_actc (read by gemv.xg.*, ignored by the other r = 1 variants)
            else if (tc->fastk && (ctx->md_fask_blocks & HTP_MD3_SK2)) md4_vec_dot_q4_0_1t_s(p->n_k_tiles * 32, tmp, tile, tc->act, valid);
            else if (tc->fastk) md4_vec_dot_q4_0_1t_s2(p->n_k_tiles * 32, tmp, tile, tc->act, valid);
            else           tiled_vec_dot_q4_0s_32x1(p->n_k_tiles * 32, tmp, tile, tc->act, valid, NULL);
        } else if (tc->fastk && p->aligned_tile_size == p->tile_size && ctx->pf->t1d_level == 2) {
            md4_vec_dot_q4_0_1t_u(p->n_k_tiles * 32, tmp, tile, tc->act, valid);   // (HTP_MD2_T1D, unaligned loads)
        } else if (tc->fastk && p->aligned_tile_size == p->tile_size) {   // (HTP_MD2_T1D): packed 576-B tile-row (the lm_head of the step tables)
            const uint8_t lmk = ctx->md_kvl[HTP_KVL_SLOT_LMHEAD];   // (plan key kernels.lm_head): 0 = c, 1 = p, 2 = p4, 3 = p15 (v75 only); all bit-identical (lm/lm-kern.c)
            if (lmk == 0)      md4_vec_dot_q4_0_1t_c(p->n_k_tiles * 32, tmp, tile, tc->act, valid);
            else if (lmk == 1) lm_vec_dot_q4_0_1t_p(p->n_k_tiles * 32, tmp, tile, tc->act, valid);
            else if (lmk == 2) lm_vec_dot_q4_0_1t_p4(p->n_k_tiles * 32, tmp, tile, tc->act, valid);
#if __HVX_ARCH__ == 75
            else if (lmk == 3) lm_vec_dot_q4_0_1t_p15(p->n_k_tiles * 32, tmp, tile, tc->act, valid);   // GEMV-75 (another chip: reason 160 below)
#endif
            else { md_ss_fail(ctx, 160, lmk, p->op_idx); md_pf_release_tile(pf, k); return false; }   // 160: unknown lm_head kernel selector
        } else if (tc->fastk) {
            md4_vec_dot_q4_0_1t(p->n_k_tiles * 32, tmp, tile, tc->act, valid);
        } else {
            tiled_vec_dot_q4_0_32x1(p->n_k_tiles * 32, tmp, tile, tc->act, valid, NULL);
        }
    }
    if (ckw) md_ckw_done(p->op_idx, t, ckw_pre, tile, p->aligned_tile_size, tmp, (uint32_t) valid, tc->act, tc->fastk ? p->n_k_tiles * MD4_KT_BYTES : 0);
    if (lean) atomic_store_explicit(&pf->rec[k & (MD_PF_TMAX - 1)].released, 1, memory_order_release);   // the release store alone (no fence mode, no ring check: decided per job)
    else md_pf_release_tile(pf, k);
    if (tc->amax) md_amax_tile(ctx, slot, ct * 32, tmp, valid);   // also after kernels.lm_head p (sim: +85 cycles per tile; a fused update in the kernel was slower)
    float * d = tc->dst[w] + ct * 32;
    if (valid > 0 && !(tc->amax && ctx->md_logits_skip)) {   // store skip of an armed token-mode step;: md_logits_skip is never set, every step stores its logits row
        if (tc->sh[w]) {
            md_tile_store_sh(tc, w, ct, tmp, valid);   // smalldma (SDSH)
        } else if (tc->src2 && !tc->addb) {
            hvx_add_f32_uuu((uint8_t *) d, (const uint8_t *) tmp, (const uint8_t *) (tc->src2 + ct * 32), valid);
        } else {
            hvx_copy_f32_ua((uint8_t *) d, (const uint8_t *) tmp, valid);
        }
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);
    return true;
}
MD_HOT(031) static bool md_gemv_tile_q4_0(struct htp_context * ctx, const struct md_tile_ctx * tc, uint32_t t, uint32_t slot) { return md_gemv_tile_q4_0_i(ctx, tc, t, slot, false); }
MD_HOT(032) static __attribute__((noinline)) bool md_gemv_tile_q4_0_lean(struct htp_context * ctx, const struct md_tile_ctx * tc, uint32_t t, uint32_t slot) { return md_gemv_tile_q4_0_i(ctx, tc, t, slot, true); }

// memdec (HTP_MD_PAIR, requires HTP_MD_FASTK): tiles t and t + 1 with one activation pass
static inline void md_tile_locate(const struct md_pf_plan * p, uint32_t t, uint32_t * w_out, uint32_t * ct_out) {
    uint32_t w = 0, ct = t;
    while (w < p->n_w && ct >= p->n_ct[w]) { ct -= p->n_ct[w]; w++; }
    *w_out = w; *ct_out = ct;
}

MD_HOTZ
static inline void md_tile_store(const struct md_tile_ctx * tc, uint32_t w, uint32_t ct, const float * tmp) {
    int valid = (int) tc->ne1[w] - (int) (ct * 32);
    valid = MIN(32, MAX(0, valid));
    if (valid <= 0) return;
    float * d = tc->dst[w] + ct * 32;
    if (tc->sh[w]) {
        md_tile_store_sh(tc, w, ct, tmp, valid);   // smalldma (SDSH)
    } else if (tc->src2 && !tc->addb) {
        hvx_add_f32_uuu((uint8_t *) d, (const uint8_t *) tmp, (const uint8_t *) (tc->src2 + ct * 32), valid);
    } else {
        hvx_copy_f32_ua((uint8_t *) d, (const uint8_t *) tmp, valid);
    }
}

static bool md_gemv_tile2_q4_0(struct htp_context * ctx, const struct md_tile_ctx * tc, uint32_t t, uint32_t slot) {
    struct md_pf_state * pf = ctx->pf;
    const struct md_pf_plan * p = tc->plan;
    uint32_t w0, ct0, w1, ct1;
    md_tile_locate(p, t, &w0, &ct0);
    md_tile_locate(p, t + 1, &w1, &ct1);
    const uint32_t k = pf->tile_off + p->tile_base + t;
    md_diag(MD_DS_GEMV_TILE, k, pf->tile_off + (uint32_t) ((struct md_pf_plan *) tc->plan)->tile_base, (uint32_t) t | (slot << 24));   // hang diagnostics: the tile pair this consumer is about to wait for
    const uint8_t * tile0 = md_pf_wait_tile(pf, k);
    if (!tile0) return false;
    const uint8_t * tile1 = md_pf_wait_tile(pf, k + 1);
    if (!tile1) return false;
    asm volatile("" ::: "memory");
    const bool ckw = __builtin_expect(md_trc.ck == 6 && md_trc.state == 1, 0);   // CKW
    uint64_t ckw_pre0 = 0, ckw_pre1 = 0;
    if (ckw) { ckw_pre0 = md_ckw_pre(tile0, p->aligned_tile_size); ckw_pre1 = md_ckw_pre(tile1, p->aligned_tile_size); }

    struct htp_thread_trace * tr = &ctx->trace[slot];
    float * tmp0 = (float *) (pf->scratch + 256 * slot);   // see above
    float * tmp1 = tmp0 + 32;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct0);
    if (!tc->nocomp) {
        const kvl_gemv_fn kvg2 = (kvl_gemv_fn) kvl_sel_req(ctx->md_kvl[KVL_GEMV_Q4_0], 1, p->layout == 2);   // kernel variant library (r = 2)
        if (kvg2) kvg2(p->n_k_tiles * 32, tmp0, tile0, tile1, tc->act, 32);
        else if (p->layout == 2 && !(ctx->md_fask_blocks & HTP_MD3_SK2)) md4_vec_dot_q4_0_2t_s2(p->n_k_tiles * 32, tmp0, tmp1, tile0, tile1, tc->act);   // split tile-rows
        else md4_vec_dot_q4_0_2t(p->n_k_tiles * 32, tmp0, tmp1, tile0, tile1, tc->act, 32, 32);
    }
    if (ckw) {
        md_ckw_done(p->op_idx, t, ckw_pre0, tile0, p->aligned_tile_size, tmp0, (uint32_t) MIN(32, MAX(0, (int) tc->ne1[w0] - (int) (ct0 * 32))), tc->act, p->n_k_tiles * MD4_KT_BYTES);
        md_ckw_done(p->op_idx, t + 1, ckw_pre1, tile1, p->aligned_tile_size, tmp1, (uint32_t) MIN(32, MAX(0, (int) tc->ne1[w1] - (int) (ct1 * 32))), tc->act, p->n_k_tiles * MD4_KT_BYTES);
    }
    md_pf_release_tile(pf, k);
    md_pf_release_tile(pf, k + 1);
    if (tc->amax) {
        md_amax_tile(ctx, slot, ct0 * 32, tmp0, MIN(32, MAX(0, (int) tc->ne1[w0] - (int) (ct0 * 32))));
        md_amax_tile(ctx, slot, ct1 * 32, tmp1, MIN(32, MAX(0, (int) tc->ne1[w1] - (int) (ct1 * 32))));
    }
    md_tile_store(tc, w0, ct0, tmp0);
    md_tile_store(tc, w1, ct1, tmp1);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct0);
    return true;
}

// Qwen3.5 step tables (md-q35.c): the common table instruction (a satisfied MQ_CONSUMEW of one tile) is executed inline in the consumer loop with the program counter in a
// register; everything else (unsatisfied wait, other instructions, runs, assist, failures) goes to md_q_next_run, which stays the only place with the blocking waits and the
// reason codes. The wait stays per tile.
struct md_gq { const uint32_t * prog; uint32_t pc, obase, comp; bool fast; };   // comp: register copy of md_q.comp_c[ith] (the one completion cache), handed over at every slow-path call
static inline int32_t md_gq_next(struct htp_context * ctx, uint32_t ith, struct md_gq * g, uint32_t * rem, int32_t * st) {
    if (__builtin_expect(g->fast, 1)) {
        const uint32_t * p = g->prog + g->pc;
        // rev.: a SIGNAL is executed here too (the release fence of hex_ord_rel and the release store of the slow path, unchanged). Before, every
        // SIGNAL left the inline path for the out-of-line md_q_next_run, whose CONSUMEW then re-read md_ss.completed through a second, stale completion cache:
        // ~0.15 us per SIGNAL on the worker's cursor (sigcost.py: 0.211 vs 0.064 us per tile on xf7_75_r08)
        while (p[0] == MQ_SIGNAL) {
            if (((g->pc >> 2) & 15u) == 0) hex_l2fetch(g->prog + g->pc + 256, 1024, 1024, 1);   // as the slow path: the program is streamed once per step
            hex_ord_rel();   // plan step.release_fence / step.ord: the loads of the tile just consumed complete before the cell is released
            atomic_store_explicit(&md_ss.ctr[p[1]].v, atomic_load_explicit(&md_ss.ctr[p[1]].v, memory_order_relaxed) + 1, memory_order_release);   // one producer per counter (inline SIGNAL)
            g->pc += 4; p += 4;
        }
        if (__builtin_expect(p[0] == MQ_CONSUMEW && (p[3] == 0 || (p[3] == 0x80000000u && !md_q.assist)), 1)) {
            // Q8 / MX: md_ss.completed lives on a line the agent rewrites at every hook call; it is re-read only when the tile's ordinal is beyond the last value seen
            // (completions only grow within a stream, so a cached value that already covers the ordinal is exact), not once per tile. rev.: the cache is
            // md_q.comp_c[ith], the one md_q_next_run uses too (the gq copy of it went stale while the slow path ran and made it re-read the line)
            const uint32_t ord = p[2] + g->obase;
            if ((int32_t) (g->comp - ord) < 0) g->comp = atomic_load_explicit(&md_ss.completed, memory_order_acquire);
            if (__builtin_expect((int32_t) (g->comp - ord) >= 0, 1)) {
                if (((g->pc >> 2) & 15u) == 0) hex_l2fetch(g->prog + g->pc + 256, 1024, 1024, 1);   // as md_q_next: the program is streamed once per step
                g->pc += 4;
                return (int32_t) p[1];
            }
        }
        md_ss.wpc[ith] = g->pc;
        md_q.comp_c[ith & 7].v = g->comp;   // the cache is handed to the slow path (one value, never two independent copies)
        const int32_t a = md_q_next_run(ctx, ith, rem, st);
        g->pc = md_ss.wpc[ith]; g->comp = md_q.comp_c[ith & 7].v;
        return a;
    }
    return md_ss_next_run(ctx, ith, rem, st);
}

// MDPERTHREAD (md_vbcfg bit 7, ladder rung "Rpt"): per-thread weight DMA. The GEMV is not part of the agent stream (plan entry self = 1)
// consumer thread ith takes a static contiguous slice of the op's tile-rows and loads them itself, on its own DMA queue, double-buffered into its own
// slot of the (otherwise idle for weights) stream ring, then runs the same md4 / split kernel and epilogue as the stream consumer. Op-scoped by construction.
static uint32_t md_gemv_self_q4_0(struct htp_context * ctx, const struct md_tile_ctx * tc, const struct md_pf_plan * p, unsigned int nth, unsigned int ith) {
    struct md_pf_state * pf = ctx->pf;
    const uint32_t n = p->n_tiles, per = (n + nth - 1) / nth, t0 = per * ith, t1 = MIN(n, t0 + per);
    if (t0 >= t1) return 0;
    const bool two_d = p->layout == 0 && p->aligned_tile_size != p->tile_size;   // 640-B tiles: one 2-D descriptor per tile-row
    const size_t sb = pf->self_vb;   // 2 KiB aligned slot of one tile-row (largest of the step)
    if (!pf->self_base || ith >= ctx->n_threads) { md_pf_fail(pf, 125, p->op_idx | (ith << 16)); return 0; }
    uint8_t * slot0 = pf->self_base + (size_t) pf->self_slot * ith;
    dma_queue * q = ctx->dma[ith];
    dma_queue_flush(q);   // nothing of an earlier op may be in front of the tile-rows
    float * tmp = (float *) (pf->scratch + 256 * ith);
    uint32_t cnt = 0;
#define MD_SELF_PUSH(T) do { \
        uint32_t w_ = 0, ct_ = (T); while (w_ < p->n_w && ct_ >= p->n_ct[w_]) { ct_ -= p->n_ct[w_]; w_++; } \
        const uint64_t src_ = p->w_data[w_] + (uint64_t) ct_ * p->n_k_tiles * p->tile_size; \
        uint8_t * dst_ = slot0 + (size_t) ((T) & 1) * sb; \
        if (two_d) dma_queue_push_single_2d(q, dma_make_data(dst_, src_), p->aligned_tile_size, p->tile_size, p->tile_size, p->n_k_tiles); \
        else dma_queue_push_single_1d(q, dma_make_data(dst_, src_), (size_t) p->tile_size * p->n_k_tiles); \
    } while (0)
    MD_SELF_PUSH(t0);
    if (t0 + 1 < t1) MD_SELF_PUSH(t0 + 1);
    for (uint32_t t = t0; t < t1; t++) {
        const uint8_t * tile = (const uint8_t *) (uintptr_t) dma_queue_pop(q).dst;
        uint32_t w = 0, ct = t;
        while (w < p->n_w && ct >= p->n_ct[w]) { ct -= p->n_ct[w]; w++; }
        int valid = (int) tc->ne1[w] - (int) (ct * 32);
        valid = MIN(32, MAX(0, valid));
        if (p->layout == 2) {
            const kvl_gemv_fn kvg = (kvl_gemv_fn) kvl_sel_req(ctx->md_kvl[KVL_GEMV_Q4_0], 0, tc->fastk && (p->n_k_tiles <= MD_ACTC_KT || !md_xg_on(ctx)));
            if (kvg) kvg(p->n_k_tiles * 32, tmp, tile, md_actc_buf, tc->act, valid);
            else if (tc->fastk && (ctx->md_fask_blocks & HTP_MD3_SK2)) md4_vec_dot_q4_0_1t_s(p->n_k_tiles * 32, tmp, tile, tc->act, valid);
            else if (tc->fastk) md4_vec_dot_q4_0_1t_s2(p->n_k_tiles * 32, tmp, tile, tc->act, valid);
            else           tiled_vec_dot_q4_0s_32x1(p->n_k_tiles * 32, tmp, tile, tc->act, valid, NULL);
        } else if (tc->fastk && p->aligned_tile_size == p->tile_size && pf->t1d_level == 2) {
            md4_vec_dot_q4_0_1t_u(p->n_k_tiles * 32, tmp, tile, tc->act, valid);
        } else if (tc->fastk && p->aligned_tile_size == p->tile_size) {
            const uint8_t lmk = ctx->md_kvl[HTP_KVL_SLOT_LMHEAD];
            if (lmk == 0)      md4_vec_dot_q4_0_1t_c(p->n_k_tiles * 32, tmp, tile, tc->act, valid);
            else if (lmk == 1) lm_vec_dot_q4_0_1t_p(p->n_k_tiles * 32, tmp, tile, tc->act, valid);
            else if (lmk == 2) lm_vec_dot_q4_0_1t_p4(p->n_k_tiles * 32, tmp, tile, tc->act, valid);
            else { md_pf_fail(pf, 160, lmk); break; }
        } else if (tc->fastk) {
            md4_vec_dot_q4_0_1t(p->n_k_tiles * 32, tmp, tile, tc->act, valid);
        } else {
            tiled_vec_dot_q4_0_32x1(p->n_k_tiles * 32, tmp, tile, tc->act, valid, NULL);
        }
        if (t + 2 < t1) MD_SELF_PUSH(t + 2);   // the slot of tile t is free again (its dot product is done)
        if (tc->amax) md_amax_tile(ctx, ith, ct * 32, tmp, valid);
        float * d = tc->dst[w] + ct * 32;
        if (valid > 0 && !(tc->amax && ctx->md_logits_skip)) {
            if (tc->sh[w]) md_tile_store_sh(tc, w, ct, tmp, valid);
            else if (tc->src2 && !tc->addb) hvx_add_f32_uuu((uint8_t *) d, (const uint8_t *) tmp, (const uint8_t *) (tc->src2 + ct * 32), valid);
            else hvx_copy_f32_ua((uint8_t *) d, (const uint8_t *) tmp, valid);
        }
        cnt++;
    }
#undef MD_SELF_PUSH
    dma_queue_flush(q);
    return cnt;
}

MD_HOT(030) static void md_gemv_consume_q4_0(unsigned int nth, unsigned int ith, void * data) {
    struct htp_mm_context * mmctx = data;
    struct htp_context * ctx = mmctx->octx->ctx;
    struct md_pf_state * pf = ctx->pf;
    const struct md_tile_ctx * tc = &pf->tc;
    struct md_pf_plan * p = (struct md_pf_plan *) tc->plan;
    uint32_t cnt = 0;
    const bool qd = (ctx->md_flags2 & HTP_MD2_DECT) && ith < 5;   // MDDECT (old and new path alike): where the worker's time goes per tile
    const uint32_t opi = mmctx->octx->op_idx < 400 ? mmctx->octx->op_idx : 399;
    MD_TE(TE_JOB_S, mmctx->octx->op_idx, ith); MD_WOP(mmctx->octx->op_idx, ith);
#define MD_DQ_NEXT(EXPR) do { \
        const uint64_t tn0 = qd ? HAP_perf_get_qtimer_count() : 0; \
        EXPR; \
        if (qd) { const uint64_t tn1 = HAP_perf_get_qtimer_count(); md_q.w_next[ith] += (uint32_t) (tn1 - tn0); if (!cnt) md_q.tf[ith][opi] = (uint32_t) tn1; } \
    } while (0)
    if (__builtin_expect(p->self, 0)) { cnt = md_gemv_self_q4_0(ctx, tc, p, nth, ith); } else   // MDPERTHREAD
    if (md_ss.run) {   // schedule mode (md-step.c): the worker's program names the items (static tile assignment), waits for their DMA and releases them
        const bool nullc = (ctx->md_ebv[3] & 0x80000000u) != 0;   // plan replay with infinitely fast GEMV consumers (timing only, the output is invalid)
        int32_t it = 0, st = 0;
        uint32_t rem = 0;   // tiles of the current table run still to come (the run is one table instruction: its wait covered the last tile)
        struct md_gq gq = { NULL, 0, 0, 0, false };
        if (md_ss.q) {
            gq.prog = md_ss.q->progs[ith]; gq.pc = md_ss.wpc[ith]; gq.obase = (md_ss.nrel + 1u) * md_ss.q->n_dma; gq.comp = md_q.comp_c[ith & 7].v; gq.fast = true;   // rev.: register copy of the one completion cache
            // Q8: the ring offsets of the op's items are fetched once per op (exact extent), not missed per tile
            hex_l2fetch_exact(&md_ss.q->item_off[pf->tile_off + p->tile_base], (size_t) p->n_tiles * sizeof(uint32_t));
        }
        for (;;) {
            if (rem) { it += st; rem--; }
            else {
                if (ith == 1) MD_TE(TE_TILE, mmctx->octx->op_idx, 0);
                MD_DQ_NEXT(it = md_gq_next(ctx, ith, &gq, &rem, &st));
                if (it < 0) break;
            }
            if (ith == 1) MD_TE(TE_TILE, mmctx->octx->op_idx, 1);
            const uint64_t tn1 = qd ? HAP_perf_get_qtimer_count() : 0;
            if (!nullc && !md_gemv_tile_q4_0(ctx, tc, (uint32_t) it - p->tile_base, ith)) break;   // (GGML_HEXAGON_MDNULLC): the tile is released without being computed
            if (qd) { const uint64_t tn2 = HAP_perf_get_qtimer_count(); md_q.w_call[ith] += (uint32_t) (tn2 - tn1); md_q.w_ntile[ith]++; md_q.tl[ith][opi] = (uint32_t) tn2; }
            if (ith == 1) MD_TE(TE_TILE, mmctx->octx->op_idx, 2);
            cnt++;
        }
        if (gq.fast) { md_ss.wpc[ith] = gq.pc; md_q.comp_c[ith & 7].v = gq.comp; }   // rev.: the cache goes back with the pc
    } else
    if (tc->pair && p->layout == 2) {   // split tile-rows only (the 640-B / packed 576-B layouts of the other ops take the single-tile path)
        // pairs from the front; a last odd tile is taken alone
        for (;;) {
            const uint32_t t = atomic_fetch_add_explicit(&p->next_t, 2, memory_order_relaxed);
            if (t >= p->n_tiles) break;
            if (t + 1 < p->n_tiles) {
                if (!md_gemv_tile2_q4_0(ctx, tc, t, ith)) break;
                cnt += 2;
            } else {
                if (!md_gemv_tile_q4_0(ctx, tc, t, ith)) break;
                cnt++;
            }
        }
    } else if (!qd && !md_diag_res && !MD_TRC_LIVE() && md_trc.ck == 0 && !md_relfence && !md_ord && !pf->chk_ring && !md_ss.run) {   // lean stream consumer (see md_gemv_tile_q4_0_i)
        for (;;) {
            const uint32_t t = atomic_fetch_add_explicit(&p->next_t, 1, memory_order_relaxed);
            if (t >= p->n_tiles) break;
            if (!md_gemv_tile_q4_0_lean(ctx, tc, t, ith)) break;
            cnt++;
        }
    } else {
        for (;;) {
            uint32_t t;
            if (ith == 1) MD_TE(TE_TILE, mmctx->octx->op_idx, 0);
            MD_DQ_NEXT(t = atomic_fetch_add_explicit(&p->next_t, 1, memory_order_relaxed));
            if (t >= p->n_tiles) break;
            if (ith == 1) MD_TE(TE_TILE, mmctx->octx->op_idx, 1);
            const uint64_t tn1 = qd ? HAP_perf_get_qtimer_count() : 0;
            if (!md_gemv_tile_q4_0(ctx, tc, t, ith)) break;
            if (qd) { const uint64_t tn2 = HAP_perf_get_qtimer_count(); md_q.w_call[ith] += (uint32_t) (tn2 - tn1); md_q.w_ntile[ith]++; md_q.tl[ith][opi] = (uint32_t) tn2; }
            if (ith == 1) MD_TE(TE_TILE, mmctx->octx->op_idx, 2);
            cnt++;
        }
    }
#undef MD_DQ_NEXT
    MD_TE(TE_JOB_E, mmctx->octx->op_idx, ith); MD_WOP(0xffff, ith);
    atomic_fetch_add_explicit(&p->consumed, cnt, memory_order_release);
    if (ith == 0) {
        // tiles taken by the agent thread must be finished before the op ends
        uint32_t md_sp = 0;
        while (atomic_load_explicit(&p->consumed, memory_order_acquire) < p->n_tiles &&
               !atomic_load_explicit(&pf->err, memory_order_relaxed)) { MD_SPIN_DIAG(md_sp, MD_DS_GEMV_CONS, atomic_load_explicit(&p->consumed, memory_order_relaxed), p->n_tiles, ith); }
        if (tc->addb && tc->src2 && !atomic_load_explicit(&pf->err, memory_order_relaxed)) {   // MDADDB: dst = dst + residual over the whole row (same fp32 add per element as the per-tile path)
            hvx_add_f32_uuu((uint8_t *) tc->dst[0], (const uint8_t *) tc->dst[0], (const uint8_t *) tc->src2, tc->ne1[0]);
        }
    }
}

// agent thread: take one already-issued tile of the running GEMV, if any (dedicated mode)
MD_HOTZ
bool md_gemv_agent_tile(struct htp_context * ctx) {
    struct md_pf_state * pf = ctx->pf;
    if (md_ss.run) return false;   // schedule mode: the agent only runs its program
    if (ctx->md_flags & HTP_MD_AGENTX) return false;   // the agent thread has no HVX context
    if (!atomic_load_explicit(&pf->tc_ready, memory_order_acquire)) return false;
    const struct md_tile_ctx * tc = &pf->tc;
    struct md_pf_plan * p = (struct md_pf_plan *) tc->plan;
    if (p->self) return false;   // MDPERTHREAD: the consumer threads load and compute these tiles themselves
    unsigned int cur = atomic_load_explicit(&p->next_t, memory_order_relaxed);
    // only tiles whose DMA the agent has already seen complete: it must never wait on its own chain here
    if (cur >= p->n_tiles || (int32_t) (pf->tile_off + p->tile_base + cur - pf->done_k) >= 0) return false;
    if (!atomic_compare_exchange_strong(&p->next_t, &cur, cur + 1)) return false;
    if (md_gemv_tile_q4_0(ctx, tc, cur, pf->agent_id)) {
        atomic_fetch_add_explicit(&p->consumed, 1, memory_order_release);
    }
    return true;
}

// schedule mode: the agent computes tile `item` of planned op `gop` (static assignment of the generated schedule); the program has waited for the activation (main counter)
// and for the tile's DMA; the op-local join (consumed == n_tiles) is the same as for the workers
bool md_gemv_agent_consume(struct htp_context * ctx, uint32_t gop, uint32_t item) {
    struct md_pf_state * pf = ctx->pf;
    if (!atomic_load_explicit(&pf->tc_ready, memory_order_acquire) || gop >= pf->n_plan) return false;
    const struct md_tile_ctx * tc = &pf->tc;
    struct md_pf_plan * p = (struct md_pf_plan *) tc->plan;
    if (p != &pf->plan[gop] || item < p->tile_base || item - p->tile_base >= p->n_tiles) return false;
    if (!md_gemv_tile_q4_0(ctx, tc, item - p->tile_base, pf->agent_id)) return false;
    atomic_fetch_add_explicit(&p->consumed, 1, memory_order_release);
    return true;
}

// Q35IDLE (HTP_IDLE_AGTAIL): the agent takes a tile of the running GEMV's last round (fewer tiles left than consumers, so a
// consumer would finish later than the others); same tile kernel and the same per-tile arithmetic as md_gemv_agent_tile
bool md_gemv_agent_tail(struct htp_context * ctx) {
    struct md_pf_state * pf = ctx->pf;
    if (md_ss.run) return false;
    if (!atomic_load_explicit(&pf->tc_ready, memory_order_acquire)) return false;
    const struct md_tile_ctx * tc = &pf->tc;
    struct md_pf_plan * p = (struct md_pf_plan *) tc->plan;
    if (p->self) return false;   // MDPERTHREAD: the consumer threads load and compute these tiles themselves
    const unsigned int cur = atomic_load_explicit(&p->next_t, memory_order_relaxed);
    const uint32_t k = (ctx->md_idle >> HTP_IDLE_AGTK_SH) & 0xfu;   // last k rounds (0 = 1)
    if (cur >= p->n_tiles || p->n_tiles - cur >= (k ? k : 1u) * pf->n_consumers) return false;
    return md_gemv_agent_tile(ctx);
}

// (HTP_EBV3_LOGDMA, plan step.logits_dma): the lm_head GEMV (the arg-max op of the step) writes its output tiles into the op area of VTCM; after the consumers'
// join the main thread moves the row to the logits tensor by one UDMA on dma[0] and leaves it in flight: main.c md_tailq_settle pops it (after md_vs_wait on the armed path,
// right after the op loop on the host path) before any other dma[0] use. Only with an arena bound (the workers' job-end HVX drain orders their tile stores before the read)
// and the fast-K activation (the op area is not the GEMV's activation area then).
struct md_logd_state md_logd;
uint32_t md_embd_dma[2];   // residual rows moved into VTCM by UDMA / left on the cache path (queue busy or no slot area); record 255 | 1 (main.c)
MD_HOT(033) static void md_gemv_setup(struct htp_ops_context * octx, struct htp_mm_context * mmctx, struct md_pf_plan * p) {
    struct md_pf_state * pf = octx->ctx->pf;
    struct md_tile_ctx * tc = &pf->tc;
    const bool nx = (octx->op == HTP_OP_MUL_MAT_NX);
    tc->plan   = p;
    tc->act    = mmctx->md_fastk ? mmctx->md_act : mmctx->vtcm_act;
    tc->nocomp = (octx->ctx->md_flags & HTP_MD_NOCOMP) != 0;
    tc->fastk  = mmctx->md_fastk;
    tc->pair   = tc->fastk && (octx->ctx->md_flags & HTP_MD_PAIR) != 0;
    // DMACOH[op-flush]: optional src2 of the GEMV op (bias): input of the op, op-prologue flush rule
    tc->src2   = (!nx && octx->src[2]) ? (const float *) (uintptr_t) octx->src[2]->data : NULL;
    tc->amax   = octx->ctx->md_amax_op == (int32_t) octx->op_idx && p->n_w == 1 && !tc->src2;
    if (tc->amax) {
        octx->ctx->md_amax_st = md_amax_st_of(octx->ctx);
        for (uint32_t i = 0; i <= HTP_MAX_NTHREADS; i++) { octx->ctx->md_amax_val[i] = -INFINITY; octx->ctx->md_amax_idx[i] = -1; MD_AMAX_ST(octx->ctx)[i][0] = hvx_vec_splat_f32(-INFINITY); MD_AMAX_ST(octx->ctx)[i][1] = Q6_V_vsplat_R(INT32_MAX); }
        octx->ctx->md_amax_bad = 0;
        octx->ctx->md_amax_folded = false;
        octx->ctx->md_amax_valid = true;
    }
    tc->addb   = false;
    for (uint32_t w = 0; w < p->n_w; w++) {
        tc->dst[w] = (float *) (uintptr_t) (nx ? octx->dsts[w] : octx->dst)->data;
        tc->ne1[w] = octx->src[w]->ne[1];
        tc->sh[w]  = NULL;
    }
    // smalldma (HTP_F2_SDSH): every shadow is stale from here on (the fused prep of this op used the fuse area); pick this
    // op's shadows: one output -> slot 0 (md_fuse + n), two equal outputs -> w0 in slot 0, w1 in slot 1 (md_fuse + 0)
    pf->sd_tag[0] = pf->sd_tag[1] = pf->sd_pend[0] = pf->sd_pend[1] = 0;
    if ((octx->ctx->md_f2 & HTP_F2_SDSH) && pf->md_fuse && !tc->amax && p->n_w <= 2) {
        const uint32_t n = tc->ne1[0];
        const bool ok = (n % 32) == 0 && 2 * n * sizeof(float) <= pf->fuse_bytes && (p->n_w == 1 || tc->ne1[1] == n) &&
                        (nx ? octx->dsts[0] : octx->dst)->ne[1] == 1;
        if (ok) {
            for (uint32_t w = 0; w < p->n_w; w++) {
                tc->sh[w]       = (float *) pf->md_fuse + (w == 0 ? n : 0);
                pf->sd_pend[w]  = (uint64_t) (uintptr_t) tc->dst[w];
                pf->sd_pn[w]    = n;
            }
        }
    }
    // MDADDB (A/B, md_vbcfg bit 30): the residual add once per row after the last tile instead of per tile (DDR reads of src2 inside the tile loop);
    // MDADDPF (bit 29): l2fetch of the residual row at the start of the op
    if (tc->src2 && !tc->sh[0] && p->n_w == 1 && (octx->ctx->md_vbcfg & 0x40000000u)) tc->addb = true;
    if (tc->src2 && (octx->ctx->md_vbcfg & 0x20000000u)) hex_l2fetch(tc->src2, tc->ne1[0] * 4, tc->ne1[0] * 4, 1);
    md_logd.on = false;
    if ((octx->ctx->md_ebv[3] & HTP_EBV3_LOGDMA) && tc->amax && !nx && p->n_w == 1 && !tc->sh[0] && !(octx->ctx->md_idle & HTP_IDLE_AGTAIL)) {   // (AGTAIL: the agent would store tiles too) // the logits row into VTCM, out by UDMA after the join
        const uint32_t nb = tc->ne1[0] * 4;
        if (md_arena_hi != 0 && tc->fastk && hex_align_up(nb, 2048) + MD_AMAX_VTCM_OFF <= octx->ctx->vtcm_size && !md_in_vtcm((uint64_t) (uintptr_t) tc->dst[0])) {
            md_logd.on = true; md_logd.ddr = tc->dst[0]; md_logd.bytes = nb; md_logd.vt = (float *) octx->ctx->vtcm_base;
            tc->dst[0] = md_logd.vt;
        } else md_logd.n_skip++;
    }
    // (HTP_T2_ARMDMA, plan step.arm_dma; rule zero): a residual operand outside VTCM (the host's embedding row of an unarmed step: layer 0's MUL_MAT_ADD src2; an armed
    // step reads it from its private slot) is moved by UDMA into the private input slot area and read there. In an unarmed step neither slot is read (the arm after the step
    // rewrites the one it uses). The prologue's DMAs on dma[0] are popped by now (checked: an occupied queue keeps the cache read and is counted). Only an MD_IN tensor qualifies.
    if (tc->src2 && (octx->ctx->md_tail2 & HTP_T2_ARMDMA) && (octx->src[2]->flags & HTP_TENSOR_MD_IN) && !md_in_vtcm((uint64_t) (uintptr_t) tc->src2)) {   // host-written (flushed by the host) only: a DDR intermediate may still sit dirty in L2
        const uint32_t nb = tc->ne1[0] * 4;
        dma_queue * q = octx->ctx->dma[0];
        if (pf->islot && hex_align_up(nb, 128) <= pf->islot_bytes && !((uintptr_t) pf->islot & 127) && dma_queue_depth(q) == 0) {
            dma_queue_push(q, dma_make_data(pf->islot, tc->src2), nb, nb, nb, 1);
            const dma_data got = dma_queue_pop(q);
            if (__builtin_expect((uintptr_t) got.dst != (uintptr_t) pf->islot, 0)) md_ss_fail(octx->ctx, 59, octx->op_idx | (7u << 12), (uint32_t) (uintptr_t) got.dst);   // the pop returned another descriptor
            tc->src2 = (const float *) pf->islot;
            md_embd_dma[0]++;
        } else md_embd_dma[1]++;
    }
}

MD_HOTZ
static void md_logd_out(struct htp_ops_context * octx) {   // VTCM row -> logits tensor, one UDMA left in flight on dma[0] (md_tailq_settle pops it)
    md_logd.on = false;
    dma_queue * q = octx->ctx->dma[0];
    if (dma_queue_depth(q) != 0 || md_tailq.n >= MD_TAILQ_N) { md_ss_fail(octx->ctx, 59, octx->op_idx | (8u << 12), dma_queue_depth(q)); return; }   // the main queue must hold no foreign descriptor
    hex_vtcm_dma_fence();   // the main thread's own tile stores (it is worker 0) have completed; the other workers drained at their job end (arena batch)
    dma_queue_push(q, dma_make_data(md_logd.ddr, md_logd.vt), md_logd.bytes, md_logd.bytes, md_logd.bytes, 1);
    md_tailq.dst[md_tailq.n++] = (uintptr_t) md_logd.ddr;
    md_logd.n_dma++;
}

MD_HOTZ
static void md_gemv_run(struct htp_ops_context * octx, struct htp_mm_context * mmctx, worker_callback_t fn, uint32_t n_jobs) {
    struct md_pf_state * pf = octx->ctx->pf;
    md_q_main_quant_done(octx->ctx, octx->op_idx);   // the prologue read its static rows (folded norm computed): their ring cells may be released before the fork
    md_gemv_setup(octx, mmctx, (struct md_pf_plan *) mmctx->md_plan);
    if (octx->ctx->md_flags & HTP_MD_XPF_DED) {
        atomic_store_explicit(&pf->tc_ready, 1, memory_order_release);
    }
    md_sd_phase(2);   // smalldma
    md_ss_main_sig(octx->op_idx, 1);   // schedule mode: the activation is quantized and the tile context published (agent consumers)
    MD_TE(TE_FORK, octx->op_idx, 0);
    work_queue_run(octx->ctx->work_queue, fn, mmctx, n_jobs);
    md_sd_phase(1);
    if (!atomic_load_explicit(&pf->err, memory_order_relaxed)) {   // smalldma (SDSH): shadows complete (all tiles consumed)
        for (int j = 0; j < 2; j++) { pf->sd_tag[j] = pf->sd_pend[j]; pf->sd_n[j] = pf->sd_pn[j]; }
    }
    if (md_logd.on && octx->ctx->md_logits_skip) md_logd.on = false;   // L2R: step.logits_out none (no row was stored)
    if (md_logd.on) md_logd_out(octx);
    atomic_store_explicit(&pf->tc_ready, 0, memory_order_release);
}

// memdec (HTP_F2_QFUSE): activation quantization and the consumer phase of a planned decode GEMV in ONE dispatch
// the quant threads quantize their blocks, all consumer threads meet at a spin barrier (the last arrival publishes the tile
// context to the agent), then every thread runs the consumer loop. Same quantizer, same consumers: saves one work-queue
// dispatch + join per GEMV.
struct md_qc_ctx {
    struct htp_mm_context * mm;
    worker_callback_t       q, fn;
    uint32_t                nq, nj;
    bool                    ded;
    atomic_uint             arrive;
};
MD_HOTZ
static void md_qc_job(unsigned int nth, unsigned int ith, void * data) {
    struct md_qc_ctx * c = (struct md_qc_ctx *) data;
    MD_TE(TE_WK, c->mm->octx->op_idx, ith);
    if (ith < c->nq) c->q(c->nq, ith, c->mm);
    hex_ord_pub();   // plan step.pub_fence / step.ord: this thread's quantized activation blocks are complete before the other consumers may read them
    const uint32_t a = atomic_fetch_add_explicit(&c->arrive, 1, memory_order_acq_rel) + 1;
    if (a == c->nj) {
        if (c->ded) atomic_store_explicit(&c->mm->octx->ctx->pf->tc_ready, 1, memory_order_release);
        md_ss_main_sig(c->mm->octx->op_idx, 1);   // schedule mode: tile context published (agent consumers); one signalling thread per op
    } else {
        uint32_t md_sp = 0;
        while (atomic_load_explicit(&c->arrive, memory_order_acquire) < c->nj) { hex_pause(); MD_SPIN_DIAG(md_sp, MD_DS_GEMV_ARR, atomic_load_explicit(&c->arrive, memory_order_relaxed), c->nj, ith); }
    }
    MD_TE(TE_QB, c->mm->octx->op_idx, ith);
    c->fn(nth, ith, c->mm);
}
MD_HOTZ
static void md_gemv_run_q(struct htp_ops_context * octx, struct htp_mm_context * mmctx, worker_callback_t q, uint32_t nq,
                          worker_callback_t fn, uint32_t n_jobs) {
    struct md_pf_state * pf = octx->ctx->pf;
    md_q_main_quant_done(octx->ctx, octx->op_idx);   // (as md_gemv_run)
    md_gemv_setup(octx, mmctx, (struct md_pf_plan *) mmctx->md_plan);
    struct md_qc_ctx c = { mmctx, q, fn, nq, n_jobs, (octx->ctx->md_flags & HTP_MD_XPF_DED) != 0 };
    atomic_init(&c.arrive, 0);
    md_sd_phase(2);   // smalldma
    MD_TE(TE_FORK, octx->op_idx, 0);
    work_queue_run(octx->ctx->work_queue, md_qc_job, &c, n_jobs);
    md_sd_phase(1);
    if (!atomic_load_explicit(&pf->err, memory_order_relaxed)) {   // smalldma (SDSH): shadows complete (all tiles consumed)
        for (int j = 0; j < 2; j++) { pf->sd_tag[j] = pf->sd_pend[j]; pf->sd_n[j] = pf->sd_pn[j]; }
    }
    if (md_logd.on && octx->ctx->md_logits_skip) md_logd.on = false;   // L2R: step.logits_out none (no row was stored)
    if (md_logd.on) md_logd_out(octx);
    atomic_store_explicit(&pf->tc_ready, 0, memory_order_release);
}

void __attribute__((noinline)) md_l2all_copy_rows(uint8_t * dst, const uint8_t * src, size_t dst_stride, size_t src_stride, size_t row_size, size_t nrows) {
    for (size_t r = 0; r < nrows; r++) hvx_copy_uu(dst + r * dst_stride, src + r * src_stride, (uint32_t) row_size, 1);
}
extern volatile uint32_t md_actchk, md_actchk_n;
// (plan diag.act_check): the bytes a UDMA just copied from DDR into VTCM must equal the same bytes read through L2 now. The source row was
// written by the previous op (worker HVX stores, then job-end syncht), cleaned by this op's prologue (main thread, dccleaninva + syncht) and read by the UDMA.
// A mismatch = the UDMA saw DDR content that is not the producer's final data: the decode batch ends with step failure 41 (die with reason), fail_a = op index |
// site << 10 | first mismatching 32-bit word << 12, fail_b = the word through L2, fail_c = the word the UDMA delivered. Sites: 0 folded-norm x row, 1 gamma row,
// 2 GLU gate row, 3 GLU up row / plain activation row. Decode batches of the schedule engine only (md_ss.run).
MD_HOTZ
static void md_actchk_row(struct htp_context * ctx, uint32_t op_idx, uint32_t site, const void * vtcm, uint64_t ddr, size_t bytes) {
    if (__builtin_expect(!md_actchk || !md_ss.run, 1)) return;
    const volatile uint32_t * a = (const volatile uint32_t *) vtcm;
    const volatile uint32_t * b = (const volatile uint32_t *) (uintptr_t) ddr;
    const uint32_t n = (uint32_t) (bytes / 4);
    md_actchk_n++;
    for (uint32_t i = 0; i < n; i++) {
        const uint32_t va = a[i], vb = b[i];
        if (__builtin_expect(va != vb, 0)) {
            md_ss.fail_c = va;
            md_ss_fail(ctx, 41, (op_idx & 0x3ffu) | ((site & 3u) << 10) | ((i & 0xfffffu) << 12), vb);
            return;
        }
    }
}

MD_HOTZ
static void hvx_mm_transfer_act_dma(
    struct htp_ops_context * octx,
    const struct htp_mm_kernel_params * kparams,
    const struct htp_tensor * act,
    uint8_t * dst_base,
    size_t dst_row_size,
    uint32_t m_start,
    uint32_t m_rows
) {
    if (m_rows == 0) {
        return;
    }

    dma_queue * dma_q = octx->ctx->dma[0];
    const uint32_t ne0 = act->ne[0];
    const size_t elem_size = (act->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const size_t row_bytes = ne0 * elem_size;
    const size_t act_nb1 = act->nb[1];
    const dma_addr_t act_base = act->data;

    const bool is_contiguous = (act->nb[2] == act->ne[1] * act_nb1) &&
                               (act->nb[3] == act->ne[2] * act->nb[2]);

    if (is_contiguous && m_rows <= 4 && (octx->ctx->md_f2 & HTP_F2_SDACT) && !((uintptr_t) dst_base & 127) && !(dst_row_size & 127) &&
        md_pf_plan_for_op(octx->ctx->pf, octx->op_idx)) {
        // smalldma (SDACT): decode-GEMV activation rows by HVX loads (the producer's output is in L2) instead of a small DMA
        for (uint32_t ir = 0; ir < m_rows; ++ir) {
            hvx_copy_au(dst_base + ir * dst_row_size, (const uint8_t *) (uintptr_t) (act_base + (m_start + ir) * act_nb1), row_bytes, 1);
        }
    } else if ((octx->ctx->md_f2 & HTP_F2_SDACT) && is_contiguous && m_rows <= 4 && md_pf_plan_for_op(octx->ctx->pf, octx->op_idx)) {
        // plan step.ord: the same rows through L2 by HVX when the VTCM row stride is not 128-B aligned (unaligned stores)
        for (uint32_t ir = 0; ir < m_rows; ++ir) {
            hvx_copy_uu(dst_base + ir * dst_row_size, (const uint8_t *) (uintptr_t) (act_base + (m_start + ir) * act_nb1), row_bytes, 1);
        }
    } else if ((octx->ctx->md_f2 & HTP_F2_SDACT) && md_ss.run && md_pf_plan_for_op(octx->ctx->pf, octx->op_idx)) {
        md_ss_fail(octx->ctx, 43, octx->op_idx, (is_contiguous ? 1u : 0u) | (m_rows << 4) | ((uint32_t) ((uintptr_t) dst_base & 127) << 16));   // SDACT (step.ord / l2act): this activation row cannot take the L2 path: die, never a UDMA fallback
        return;
    } else if (is_contiguous) {
        const dma_addr_t src_addr = act_base + m_start * act_nb1;
        md_act_src_chk(src_addr, act->flags);   // closure by construction (reason 55)
        dma_queue_push(dma_q, dma_make_data(dst_base, src_addr),
                       dst_row_size, act_nb1, row_bytes, m_rows);
        const uint64_t tw0 = md_sd_on ? hex_get_cycles() : 0;
        { const dma_data got = dma_queue_pop(dma_q); if (__builtin_expect((uintptr_t) got.dst != (uintptr_t) dst_base, 0) && md_ss.run) md_ss_fail(octx->ctx, 59, octx->op_idx | (3u << 12), (uint32_t) got.dst); }   // own descriptor or die
        if (md_sd_on && md_sd_ph == 1) md_sd_wait += (uint32_t) (hex_get_cycles() - tw0);
        if (md_pf_plan_for_op(octx->ctx->pf, octx->op_idx))
            for (uint32_t ir = 0; ir < m_rows; ++ir) md_actchk_row(octx->ctx, octx->op_idx, 3, dst_base + ir * dst_row_size, src_addr + (uint64_t) ir * act_nb1, row_bytes);
    } else {
        const uint32_t ne12_ne1 = act->ne[2] * act->ne[1];
        const bool use_fastdiv = kparams->div_ne12_ne1.mp != 0;
        for (uint32_t ir = 0; ir < m_rows; ++ir) {
            const uint32_t ir1 = m_start + ir;
            uint32_t i11, i12, i13;
            if (use_fastdiv) {
                i13 = fastdiv(ir1, &kparams->div_ne12_ne1);
                const uint32_t rem = ir1 - i13 * ne12_ne1;
                i12 = fastdiv(rem, &kparams->div_ne1);
                i11 = rem - i12 * act->ne[1];
            } else {
                i13 = ne12_ne1 ? ir1 / ne12_ne1 : 0;
                const uint32_t rem = ir1 - i13 * ne12_ne1;
                i12 = act->ne[1] ? rem / act->ne[1] : 0;
                i11 = rem - i12 * act->ne[1];
            }
            const dma_addr_t row_src = act_base + (i11 * act->nb[1] +
                                                   i12 * act->nb[2] +
                                                   i13 * act->nb[3]);
            uint8_t * row_dst = dst_base + ir * dst_row_size;
            md_act_src_chk(row_src, act->flags);
            dma_queue_push(dma_q, dma_make_data(row_dst, row_src),
                           dst_row_size, act_nb1, row_bytes, 1);
            dma_queue_pop(dma_q);
        }
    }

    if (dst_row_size > row_bytes) {
        struct htp_thread_trace * tr = &octx->ctx->trace[0];
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) m_start);
        const uint32_t pad_elems = (dst_row_size - row_bytes) / elem_size;
        if (elem_size == sizeof(float)) {
            for (uint32_t ir = 0; ir < m_rows; ++ir) {
                hvx_splat_f32_u(dst_base + ir * dst_row_size + row_bytes, 0.0f, pad_elems);
            }
        } else {
            for (uint32_t ir = 0; ir < m_rows; ++ir) {
                hvx_splat_f16_u(dst_base + ir * dst_row_size + row_bytes, (_Float16) 0.0f, pad_elems);
            }
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, (uint16_t) m_start);
    }
}

#define QUANTIZE_IMPL(name, log_name, kernel_fn, dst_row_size_expr)                                        \
static void name(unsigned int nth, unsigned int ith, void * data) {                                        \
    (void) nth;                                                                                            \
    struct htp_mm_context * mmctx = data;                                                                  \
    struct htp_ops_context * octx = mmctx->octx;                                                           \
    const struct htp_tensor * src = mmctx->act;                                                            \
    const uint32_t ne0 = src->ne[0];                                                                       \
    const uint32_t nrows = mmctx->cur_m_rows ? mmctx->cur_m_rows : mmctx->act_nrows;                       \
    const uint32_t nrows_per_thread = mmctx->n_quant_rows_per_thread;                                      \
                                                                                                           \
    const uint32_t ir_first = nrows_per_thread * ith;                                                      \
    if (ir_first >= nrows) {                                                                               \
        return;                                                                                            \
    }                                                                                                      \
                                                                                                           \
    struct htp_thread_trace * tr = &octx->ctx->trace[ith];                                                 \
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, ir_first);                                        \
                                                                                                           \
    uint8_t * restrict dst = mmctx->vtcm_act;                                                              \
    const uint32_t ir_last = MIN(ir_first + nrows_per_thread, nrows);                                      \
    const size_t raw_row_size = mmctx->vtcm_act_raw_stride;                                                \
    const size_t dst_row_size = (dst_row_size_expr);                                                       \
                                                                                                           \
    const uint8_t * restrict src_data = (const uint8_t *) mmctx->vtcm_act_raw + (raw_row_size * ir_first); \
    uint8_t * restrict dst_data = (uint8_t *) dst + (dst_row_size * ir_first);                             \
    kernel_fn(src_data, dst_data, NULL, ne0, ir_last - ir_first, raw_row_size, dst_row_size);              \
                                                                                                           \
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, ir_first);                                         \
}

QUANTIZE_IMPL(quantize_f32_q8_0_tiled, "quantize-f32-q8_0_tiled", quantize_f32_q8_0_tiled_kernel, htp_mm_q8_0_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f32_q8_1_tiled, "quantize-f32-q8_1_tiled", quantize_f32_q8_1_tiled_kernel, htp_mm_q8_1_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f32_q8_1_s16_tiled, "quantize-f32-q8_1_s16_tiled", quantize_f32_q8_1_s16_tiled_kernel, htp_mm_q8_1_tiled_row_size(ne0))
QUANTIZE_IMPL(quantize_f32_f32,        "quantize-f32-f32",        quantize_f32_f32_kernel,        mmctx->vtcm_act_stride)
QUANTIZE_IMPL(quantize_f32_f16,        "quantize-f32-f16",        quantize_f32_f16_kernel,        mmctx->vtcm_act_stride)
QUANTIZE_IMPL(quantize_f16_f16,        "quantize-f16-f16",        quantize_f16_f16_kernel,        mmctx->vtcm_act_stride)

static void quantize_f32_q8_0_tiled_block(unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_ops_context * octx = mmctx->octx;
    struct htp_thread_trace * tr = &octx->ctx->trace[ith];
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f32_q8_0_tiled_block_kernel(
        (const float *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_q8_0_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static void quantize_f32_q8_1_tiled_block(unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_ops_context * octx = mmctx->octx;
    struct htp_thread_trace * tr = &octx->ctx->trace[ith];
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f32_q8_1_tiled_block_kernel(
        (const float *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_q8_1_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

static void quantize_f32_q8_1_s16_tiled_block(unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_ops_context * octx = mmctx->octx;
    struct htp_thread_trace * tr = &octx->ctx->trace[ith];
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;

    quantize_f32_q8_1_s16_tiled_block_kernel(
        (const float *) mmctx->vtcm_act_raw,
        mmctx->vtcm_act,
        NULL,
        src->ne[0],
        mmctx->quant_ib_first[ith],
        mmctx->quant_ib_last[ith],
        mmctx->vtcm_act_raw_stride,
        htp_mm_q8_1_tiled_row_size(src->ne[0]),
        mmctx->quant_r[ith],
        mmctx->quant_c[ith]
    );

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

// (record 226, MDDECT): planned-GEMV activation branches per batch: [0] plain x in the arena (read in place), [1] plain x copied / DMA'd, [2] folded SWIGLU in place
// [3] folded SWIGLU with copies; [4..7] / counters (md-q35.c). Main thread only for [0..3]; emitted and cleared by md_q_dect_append (main.c)
uint32_t md_d7_cnt[8];

// memdec (HTP_MD_FASTK): same partitioning as quantize_f32_q8_0_tiled_block, md activation layout
MD_HOTZ
static void md_quantize_f32_q8_0_tiled_block(unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_ops_context * octx = mmctx->octx;
    struct htp_thread_trace * tr = &octx->ctx->trace[ith];
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);

    const struct htp_tensor * src = mmctx->act;
    const uint32_t qk = QK_Q8_0_TILED;
    const uint32_t nb = (src->ne[0] + qk - 1) / qk;
    // one activation row (planned decode GEMVs only): blocks [ib_first, ib_last) of row 0
    (void) nb;
    for (uint32_t ib = mmctx->quant_ib_first[ith]; ib < mmctx->quant_ib_last[ith]; ++ib) {
        const float * src_ptr = (const float *) ((const uint8_t *) mmctx->vtcm_act_raw + ib * qk * sizeof(float));
        md4v_quantize_block_f32_q8_0((float *) src_ptr, mmctx->md_act + ib * 4 * MD4_KT_BYTES);
    }

    md_xg_actc_blocks(octx->ctx, mmctx->md_act, mmctx->quant_ib_first[ith], mmctx->quant_ib_last[ith]);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

// memdec (MD_PREGLU + HTP_MD_FASTK): SWIGLU folded into the activation quantization. Each quant task applies the
// SWIGLU kernel of act-ops.c (swiglu_f32: dst = sigmoid(x0); dst = x0 * dst * x1) to its 128-element blocks in place,
// then quantizes them exactly as md_quantize_f32_q8_0_tiled_block. Both kernels are element-wise per HVX vector,
// so the f32 activation is bit-identical to the unfused SWIGLU output.
static void md_quantize_glu_q8_0_tiled_block(unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_ops_context * octx = mmctx->octx;
    struct htp_thread_trace * tr = &octx->ctx->trace[ith];
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
    const uint32_t qk = QK_Q8_0_TILED;
    for (uint32_t ib = mmctx->quant_ib_first[ith]; ib < mmctx->quant_ib_last[ith]; ++ib) {
        float * g       = (float *) ((uint8_t *) mmctx->vtcm_act_raw + ib * qk * sizeof(float));
        const float * u = mmctx->md_glu_up + ib * qk;
        float * t       = mmctx->md_glu_tmp + ib * qk;
        hvx_sigmoid_f32_aa((uint8_t *) t, (const uint8_t *) g, qk);
        hvx_mul_mul_f32_aa((uint8_t *) g, (const uint8_t *) g, (const uint8_t *) t, (const uint8_t *) u, qk);
        md4v_quantize_block_f32_q8_0(g, mmctx->md_act + ib * 4 * MD4_KT_BYTES);
    }
    md_xg_actc_blocks(octx->ctx, mmctx->md_act, mmctx->quant_ib_first[ith], mmctx->quant_ib_last[ith]);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

// step 3 (b): the same SWIGLU + quantization as md_quantize_glu_q8_0_tiled_block with the gate read in place in the arena (md_glu_gate) and the product written
// into the raw activation: t = sigmoid(g); raw = g * t * up (the same hvx_sigmoid_f32_aa / hvx_mul_mul_f32_aa calls, element-wise per HVX vector, so the f32 product and
// its quantization are bit-identical; only the destination differs). The arena gate is not modified.
MD_HOTZ
static void md_quantize_glu_ip_q8_0_tiled_block(unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_ops_context * octx = mmctx->octx;
    struct htp_thread_trace * tr = &octx->ctx->trace[ith];
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
    const uint32_t qk = QK_Q8_0_TILED;
    for (uint32_t ib = mmctx->quant_ib_first[ith]; ib < mmctx->quant_ib_last[ith]; ++ib) {
        const float * g = mmctx->md_glu_gate + ib * qk;
        float * raw     = (float *) ((uint8_t *) mmctx->vtcm_act_raw + ib * qk * sizeof(float));
        const float * u = mmctx->md_glu_up + ib * qk;
        float * t       = mmctx->md_glu_tmp + ib * qk;
        hvx_sigmoid_f32_aa((uint8_t *) t, (const uint8_t *) g, qk);
        hvx_mul_mul_f32_aa((uint8_t *) raw, (const uint8_t *) g, (const uint8_t *) t, (const uint8_t *) u, qk);
        md4v_quantize_block_f32_q8_0(raw, mmctx->md_act + ib * 4 * MD4_KT_BYTES);
    }
    md_xg_actc_blocks(octx->ctx, mmctx->md_act, mmctx->quant_ib_first[ith], mmctx->quant_ib_last[ith]);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

// (plan qwen35.norm_split): the folded RMS norm's pass 2 (x * scale * gamma, elementwise per HVX vector; a quant block is whole vectors) in the quant tasks
// every worker normalizes its own blocks into the raw activation and quantizes them. Same instructions per vector as hvx_fast_rms_norm_mul_f32 (bit-identical).
static void md_quantize_nrm_q8_0_tiled_block(unsigned int nth, unsigned int ith, void * data) {
    (void) nth;
    struct htp_mm_context * mmctx = data;
    if (mmctx->quant_ib_first[ith] >= mmctx->quant_ib_last[ith]) {
        return;
    }
    struct htp_ops_context * octx = mmctx->octx;
    struct htp_thread_trace * tr = &octx->ctx->trace[ith];
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
    const uint32_t qk = QK_Q8_0_TILED;
    _Static_assert(QK_Q8_0_TILED % VLEN_FP32 == 0, "an activation block is whole HVX vectors of f32");
    const int vpb = QK_Q8_0_TILED / VLEN_FP32;   // HVX vectors per block
    hvx_rms_apply_f32((const uint8_t *) mmctx->md_nrm_x, (const uint8_t *) mmctx->md_nrm_g, (uint8_t *) mmctx->vtcm_act_raw,
                      (int) mmctx->quant_ib_first[ith] * vpb, (int) mmctx->quant_ib_last[ith] * vpb, 0, mmctx->md_nrm_scale);
    for (uint32_t ib = mmctx->quant_ib_first[ith]; ib < mmctx->quant_ib_last[ith]; ++ib) {
        md4v_quantize_block_f32_q8_0((float *) ((uint8_t *) mmctx->vtcm_act_raw + ib * qk * sizeof(float)), mmctx->md_act + ib * 4 * MD4_KT_BYTES);
    }
    md_xg_actc_blocks(octx->ctx, mmctx->md_act, mmctx->quant_ib_first[ith], mmctx->quant_ib_last[ith]);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, mmctx->quant_ib_first[ith]);
}

// in-step gamma stress: first differing 32-bit word (xor, nonzero) of two VTCM rows, or 0 when equal; HVX OR-reduce, scalar look only on a mismatch
static uint32_t __attribute__((noinline)) md_gs_cmp(const uint8_t * a, const uint8_t * b, uint32_t bytes) {
    HVX_Vector acc = Q6_V_vzero();
    for (uint32_t v = 0; v < bytes / 128; v++) acc = Q6_V_vor_VV(acc, Q6_V_vxor_VV(((const HVX_Vector *) a)[v], ((const HVX_Vector *) b)[v]));
    HVX_Vector t __attribute__((aligned(128))) = acc;
    const volatile uint32_t * tw = (const volatile uint32_t *) &t;
    uint32_t any = 0; for (uint32_t k = 0; k < 32; k++) any |= tw[k];
    if (!any) return 0;
    const uint32_t * x = (const uint32_t *) a, * y = (const uint32_t *) b;
    for (uint32_t k = 0; k < bytes / 4; k++) if (x[k] != y[k]) return (x[k] ^ y[k]) | 1u;
    return 1u;
}
// memdec: activation of a planned decode GEMV whose producer op (RMS_NORM_MUL or SWIGLU, one row of K floats)
// was folded into it. Replaces hvx_mm_transfer_act_dma: DMAs the producer's inputs, computes RMS_NORM_MUL with the
// same kernel and operand layout as unary-ops.c into vtcm_act_raw (or prepares the per-block SWIGLU), returns the
// quantization task to run.
MD_HOTZ
static worker_callback_t md_fused_act(struct htp_ops_context * octx, struct htp_mm_context * mmctx, uint32_t K,
                                      worker_callback_t quant_task_func) {
    struct md_pf_state * pf = octx->ctx->pf;
    dma_queue * q = octx->ctx->dma[0];
    const struct htp_tensor * x0 = htp_md_pre_src(octx, 0);
    const struct htp_tensor * x1 = htp_md_pre_src(octx, 1);
    float * raw = (float *) mmctx->vtcm_act_raw;
    float * aux = (float *) pf->md_fuse;          // [0, K): gamma or up, [K, 2K): x or sigmoid scratch
    const size_t row = K * sizeof(float);
    struct htp_thread_trace * tr = &octx->ctx->trace[0];
    const uint32_t f2 = octx->ctx->md_f2;
    if (octx->flags & HTP_OPFLAGS_MD_PRENORM) {
        // smalldma (SDACT / SDGAM): the same bytes by HVX loads (the producer's output is in L2) instead of a small DMA
        uint32_t nd = 0;
        const void * nd_dst[2] = { NULL, NULL };   // the destinations pushed, in order: every pop must return its own descriptor (reason 59)
        const bool shx = (f2 & HTP_F2_SDSH) && pf->sd_tag[0] == (uint64_t) x0->data && pf->sd_n[0] == K;   // x already at aux + K
        if (f2 & HTP_F2_SDSH) { if (shx) pf->sd_hits++; else pf->sd_miss++; }
        // (stream.srow ring): the gamma is the kind-3 record issued before this GEMV's weights: wait for it (x_dma_then_load), read it in the ring, release after the norm
        struct md_pf_plan * srp = md_pf_srow_for_op(pf, octx->op_idx);
        uint32_t srk = 0;
        const float * srg = NULL;
        if (srp) {
            if (srp->w_data[0] != x1->data || srp->tile_size != row) md_pf_fail(pf, 128, octx->op_idx);
            srk = pf->tile_off + srp->tile_base;
            srg = (const float *) md_pf_wait_tile(pf, srk);
            if (!srg) srp = NULL;   // agent error (reported): the side DMA below keeps the op well defined, the step is failed already
        }
        const int gst = srg ? 1 : md_static_src(x1->data, MD_SD_GAMMA);   // the gamma is an agent-chain item in the ring (stream placement): read in place, no side DMA
        if (gst < 0) md_ss_fail(octx->ctx, 75, octx->op_idx, 0);   // the table streams the gammas but this one is not in the ring: construction error (Qwen: md_q_static_src failed it already)
        // DMACOH[ring]: SD stream placement: x1->data points into the agent ring (VTCM) only when gst == 1 (md_static_src on the line above); otherwise the UDMA copy in aux
        const float * gam = srg ? srg : gst == 1 ? (const float *) (uintptr_t) x1->data : aux;
        if (gst == 1) { }
        else if (f2 & HTP_F2_SDGAM) hvx_copy_f32_au((uint8_t *) aux, (const uint8_t *) (uintptr_t) x1->data, K);
        else { dma_queue_push(q, dma_make_data(aux, x1->data), row, row, row, 1); nd_dst[nd++] = aux; }
        // x in the arena (VTCM, 128-B aligned): the norm reads it there (no copy into the fuse area)
        const bool arx = !shx && md_arena_hi != 0 && md_in_arena(x0->data) && !(x0->data & 127);
        if (shx || arx) { }
        // DMACOH[op-flush]: decode-GEMV activation row (SDACT / SDGAM, ACT category): read through L2 by HVX, the producer output is in L2 (HVX stores) or invalidated by the op prologue (UDMA output)
        else if (f2 & HTP_F2_SDACT) hvx_copy_f32_au((uint8_t *) (aux + K), (const uint8_t *) (uintptr_t) x0->data, K);
        else { md_act_src_chk(x0->data, x0->flags); dma_queue_push(q, dma_make_data(aux + K, x0->data), row, row, row, 1); nd_dst[nd++] = aux + K; }   // check
        const uint64_t tw0 = md_sd_on ? hex_get_cycles() : 0;
        for (uint32_t pi = 0; pi < nd; pi++) { const dma_data got = dma_queue_pop(q); if (__builtin_expect((uintptr_t) got.dst != (uintptr_t) nd_dst[pi], 0)) md_ss_fail(octx->ctx, 59, octx->op_idx | (pi << 12), (uint32_t) got.dst); }   // (ported): the pop returned another op's descriptor
        if (md_sd_on) md_sd_wait += (uint32_t) (hex_get_cycles() - tw0);
        if (__builtin_expect(md_arena_wit != 0, 0) && !(f2 & HTP_F2_SDGAM) && gst != 1) md_wit_rec(MD_WIT_GAMMA_FUSED, octx->op_idx, 0, aux, (uint32_t) row);   // the UDMA'd gamma row
        if (__builtin_expect(octx->ctx->md_gamma_stress != 0, 0) && !(f2 & HTP_F2_SDGAM) && gst != 1 && 3 * row <= pf->fuse_bytes) {   // no side read of a streamed gamma
            // in-step stress (plan diag.gamma_stress N / diag.gamma_stress_l2): the real gamma UDMA read of this prologue, repeated N times into the same
            // fuse address with the ring, agent and worker DMA of the step active; every copy is compared with a reference read through L2 (aux + 2K). A mismatch
            // ends the step with reason 57 (a = op | rep << 16, b = first differing word xor). This adds N DMA round trips to every folded prologue (timing change).
            const uint32_t N = octx->ctx->md_gamma_stress & 15u, l2 = (octx->ctx->md_gamma_stress >> 4) & 1u;
            uint8_t * ref = (uint8_t *) (aux + 2 * K);
            hex_l2flush((void *) (uintptr_t) x1->data, row); hvx_copy_f32_au(ref, (const uint8_t *) (uintptr_t) x1->data, K);
            for (uint32_t r = 0; r < N; r++) {
                if (l2) { hex_l2flush((void *) (uintptr_t) x1->data, row); hvx_copy_f32_au((uint8_t *) aux, (const uint8_t *) (uintptr_t) x1->data, K); }
                else { dma_queue_push(q, dma_make_data(aux, x1->data), row, row, row, 1); dma_queue_pop(q); }
                const uint32_t bad = md_gs_cmp((const uint8_t *) aux, ref, (uint32_t) row);
                if (bad) { md_ss_fail(octx->ctx, 57, octx->op_idx | (r << 16) | (l2 << 31), bad); break; }
            }
        }
        if (__builtin_expect(md_arena_wit != 0, 0) && !shx && !arx && !(f2 & HTP_F2_SDACT) && !md_in_arena(x0->data)) md_wit_rec(MD_WIT_HOST_UDMA, octx->op_idx, 0, aux + K, (uint32_t) row);   // a DDR norm input read by UDMA (in an arena batch only the host's embedding row)
        if (!(f2 & HTP_F2_SDGAM) && gst != 1) md_actchk_row(octx->ctx, octx->op_idx, 1, aux, x1->data, row);
        if (!shx && !arx && !(f2 & HTP_F2_SDACT)) md_actchk_row(octx->ctx, octx->op_idx, 0, aux + K, x0->data, row);
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, 0);
        float eps = 0.f;
        memcpy(&eps, &octx->md_pre->params[0], sizeof(float));
        // DMACOH[arena]: x0 is read in the arena only when arx (md_in_arena above); otherwise the copy in the fuse area
        const uint8_t * nx = (arx && md_in_arena(x0->data)) ? (const uint8_t *) (uintptr_t) x0->data : (const uint8_t *) (aux + K);
        if ((octx->ctx->md_idle & HTP_IDLE_NRMSPLIT) && __builtin_expect(!mmctx->md_fastk || K % QK_Q8_0_TILED != 0, 0)) md_ss_fail(octx->ctx, 99, K | ((uint32_t) mmctx->md_fastk << 31), octx->op_idx);   // reason 99: a folded norm the split cannot take (no md4 fast-K quant, or K not whole quant blocks): the step dies; the op below only keeps the memory defined
        else if ((octx->ctx->md_idle & HTP_IDLE_NRMSPLIT) && mmctx->md_fastk) {   // (qwen35.norm_split): pass 1 here, pass 2 in the quant tasks
            mmctx->md_nrm_scale = hvx_rms_scale_f32(nx, (int) K, eps);
            // a gamma read in place from the ring (gst == 1) is a static row whose cell md_q_main_quant_done releases before the fork: the quant tasks
            // read it after the release, so it is copied into the fuse area first (aux[0, K) is free when the gamma is in the ring); same bytes
            if (gst == 1) { hvx_copy_f32_au((uint8_t *) aux, (const uint8_t *) gam, K); gam = aux; }
            if (srp) { md_pf_release_tile(pf, srk); atomic_fetch_add_explicit(&srp->consumed, 1, memory_order_release); }   // the copy in aux is complete (release drains the vector stores)
            mmctx->md_nrm_x = (const float *) nx; mmctx->md_nrm_g = gam;
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, 0);
            return md_quantize_nrm_q8_0_tiled_block;
        }
        hvx_fast_rms_norm_mul_f32(nx, (const uint8_t *) gam, (uint8_t *) raw, K, eps);
        if (srp) { md_pf_release_tile(pf, srk); atomic_fetch_add_explicit(&srp->consumed, 1, memory_order_release); }   // the norm read the gamma (loads complete before the release)
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, 0);
        return quant_task_func;
    }
    // MD_PREGLU: x0 = gate (src0 of the SWIGLU), x1 = up
    // up in the arena (VTCM, 128-B aligned): the SWIGLU reads it there (no copy into the fuse area); the gate is still copied into raw (modified in place)
    const bool aru = md_arena_hi != 0 && md_in_arena(x1->data) && !(x1->data & 127);
    // DMACOH[arena]: up is read in the arena only when aru (md_in_arena on the line above)
    const float * up = aru ? (const float *) (uintptr_t) x1->data : aux;
    const bool shg = (f2 & HTP_F2_SDSH) && pf->sd_tag[0] == (uint64_t) x0->data && pf->sd_n[0] == K;   // gate at aux + K
    const bool shu = (f2 & HTP_F2_SDSH) && pf->sd_tag[1] == (uint64_t) x1->data && pf->sd_n[1] == K;   // up at aux
    if (f2 & HTP_F2_SDSH) { if (shg && shu) pf->sd_hits++; else pf->sd_miss++; }
    // step 3 (b): gate and up both in the arena (VTCM, 128-B aligned, whole quant blocks) with the md4 fast-K quantizer: no copy at all; the quant tasks read the gate
    // place and write the product into raw. DMACOH[arena]: md_in_arena(x0) checked on the condition line, x1 by aru
    if (mmctx->md_fastk && aru && md_in_arena(x0->data) && !(x0->data & 127) && (K % QK_Q8_0_TILED) == 0) {
        mmctx->md_glu_gate = (const float *) (uintptr_t) x0->data;
        mmctx->md_glu_up   = (float *) up;
        mmctx->md_glu_tmp  = aux + K;
        md_d7_cnt[2]++;
        return md_quantize_glu_ip_q8_0_tiled_block;
    }
    md_d7_cnt[3]++;
    if (shg || shu) {
        uint32_t nd = 0;
        if (shg) hvx_copy_f32_aa((uint8_t *) raw, (const uint8_t *) (aux + K), K);   // VTCM -> VTCM
        else { md_act_src_chk(x0->data, x0->flags); dma_queue_push(q, dma_make_data(raw, x0->data), row, row, row, 1); nd++; }   // check
        if (!shu && !aru) md_act_src_chk(x1->data, x1->flags);   // check
        if (!shu && !aru) { dma_queue_push(q, dma_make_data(aux, x1->data), row, row, row, 1); nd++; }
        while (nd--) dma_queue_pop(q);
        if (!shg) md_actchk_row(octx->ctx, octx->op_idx, 2, raw, x0->data, row);
        if (!shu) if (!aru) md_actchk_row(octx->ctx, octx->op_idx, 3, aux, x1->data, row);
    } else if (f2 & HTP_F2_SDACT) {
        // DMACOH[op-flush]: decode-GEMV activation row (SDACT / SDGAM, ACT category): read through L2 by HVX, the producer output is in L2 (HVX stores) or invalidated by the op prologue (UDMA output)
        hvx_copy_f32_au((uint8_t *) raw, (const uint8_t *) (uintptr_t) x0->data, K);
        // DMACOH[op-flush]: decode-GEMV activation row (SDACT / SDGAM, ACT category): read through L2 by HVX, the producer output is in L2 (HVX stores) or invalidated by the op prologue (UDMA output)
        if (!aru) hvx_copy_f32_au((uint8_t *) aux, (const uint8_t *) (uintptr_t) x1->data, K);
    } else {
        md_act_src_chk(x0->data, x0->flags); if (!aru) md_act_src_chk(x1->data, x1->flags);   // check
        dma_queue_push(q, dma_make_data(raw, x0->data), row, row, row, 1);
        if (!aru) dma_queue_push(q, dma_make_data(aux, x1->data), row, row, row, 1);
        const uint64_t tw0 = md_sd_on ? hex_get_cycles() : 0;
        dma_queue_pop(q);
        if (!aru) dma_queue_pop(q);
        if (md_sd_on) md_sd_wait += (uint32_t) (hex_get_cycles() - tw0);
        md_actchk_row(octx->ctx, octx->op_idx, 2, raw, x0->data, row);
        if (!aru) md_actchk_row(octx->ctx, octx->op_idx, 3, aux, x1->data, row);
    }
    if (mmctx->md_fastk) {
        mmctx->md_glu_up  = (float *) up;
        mmctx->md_glu_tmp = aux + K;
        return md_quantize_glu_q8_0_tiled_block;
    }
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, 0);
    hvx_sigmoid_f32_aa((uint8_t *) (aux + K), (const uint8_t *) raw, K);
    hvx_mul_mul_f32_aa((uint8_t *) raw, (const uint8_t *) raw, (const uint8_t *) (aux + K), (const uint8_t *) up, K);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, 0);
    return quant_task_func;
}

// q8_1 for weight types with offsets (q8_1_s16 for Q2_K), otherwise q8_0
static inline worker_callback_t htp_mm_act_quant_row_func(int weight_type) {
    if (weight_type == HTP_TYPE_Q2_K) {
        return quantize_f32_q8_1_s16_tiled;
    }
    return htp_mm_weight_has_offset(weight_type) ? quantize_f32_q8_1_tiled : quantize_f32_q8_0_tiled;
}

static inline worker_callback_t htp_mm_act_quant_block_func(int weight_type) {
    if (weight_type == HTP_TYPE_Q2_K) {
        return quantize_f32_q8_1_s16_tiled_block;
    }
    return htp_mm_weight_has_offset(weight_type) ? quantize_f32_q8_1_tiled_block : quantize_f32_q8_0_tiled_block;
}

MATVEC_2D_REPACKED_IMPL(q4_0,       576,  tiled_vec_dot_q4_0_32x1)
MATVEC_2D_REPACKED_IMPL_X(q4_0s,    576,  tiled_vec_dot_q4_0s_32x1, 1)   // memdec (MDSPLIT)
MATVEC_2D_REPACKED_IMPL(q4_1,       640,  tiled_vec_dot_q4_1_32x1)
MATVEC_2D_REPACKED_IMPL(q8_0,       1088, tiled_vec_dot_q8_0_32x1)
MATVEC_2D_REPACKED_IMPL(q5_k,       768,  tiled_vec_dot_q5_k_32x1)
MATVEC_2D_REPACKED_IMPL(q6_k,       896,  tiled_vec_dot_q6_k_32x1)
MATVEC_2D_REPACKED_IMPL(q3_k,       512,  tiled_vec_dot_q3_k_32x1)
MATVEC_2D_REPACKED_IMPL(q2_k,       512,  tiled_vec_dot_q2_k_32x1)
MATVEC_2D_REPACKED_IMPL(iq4nl,      576,  tiled_vec_dot_iq4nl_32x1)
MATVEC_2D_REPACKED_IMPL(mxfp4,      544,  tiled_vec_dot_mxfp4_32x1)

MATMUL_NX_2D_REPACKED_IMPL(q4_0,    576,  tiled_vec_dot_q4_0_32x2,  tiled_vec_dot_q4_0_32x1)
MATMUL_NX_2D_REPACKED_IMPL_X(q4_0s, 576,  tiled_vec_dot_q4_0s_32x2, tiled_vec_dot_q4_0s_32x1, 1)   // memdec (MDSPLIT)
MATMUL_NX_2D_REPACKED_IMPL(q4_1,    640,  tiled_vec_dot_q4_1_32x2,  tiled_vec_dot_q4_1_32x1)
MATMUL_NX_2D_REPACKED_IMPL(q8_0,    1088, tiled_vec_dot_q8_0_32x2,  tiled_vec_dot_q8_0_32x1)
MATMUL_NX_2D_REPACKED_IMPL(iq4nl,   576,  tiled_vec_dot_iq4nl_32x2, tiled_vec_dot_iq4nl_32x1)
MATMUL_NX_2D_REPACKED_IMPL(mxfp4,   544,  tiled_vec_dot_mxfp4_32x2, tiled_vec_dot_mxfp4_32x1)
MATMUL_NX_2D_REPACKED_IMPL(q5_k,    768,  tiled_vec_dot_q5_k_32x2,  tiled_vec_dot_q5_k_32x1)
MATMUL_NX_2D_REPACKED_IMPL(q3_k,    512,  tiled_vec_dot_q3_k_32x2,  tiled_vec_dot_q3_k_32x1)
MATMUL_NX_2D_REPACKED_IMPL(q2_k,    512,  tiled_vec_dot_q2_k_32x2,  tiled_vec_dot_q2_k_32x1)

#define MATMUL_4D_REPACKED_IMPL_X(SUFFIX, TILE_SIZE, DOT_2X2, DOT_2X1, SPLIT)                                                                                        \
static void hvx_mm_4d_repacked_##SUFFIX(unsigned int nth, unsigned int ith, void * data) {                                                                  \
    htp_matmul_preamble;                                                                                                                                    \
                                                                                                                                                            \
    const uint32_t src0_nrows = mmctx->src0_row_end - mmctx->src0_row_start;                                                                                \
    const uint32_t cur_m_rows = mmctx->cur_m_rows ? mmctx->cur_m_rows : (ne11 * ne12 * ne13);                                                               \
    const uint32_t cur_m_start = mmctx->cur_m_start;                                                                                                        \
                                                                                                                                                            \
    const uint32_t src0_start_row  = mmctx->src0_row_start + src0_nrows_per_thread * ith;                                                                   \
    const uint32_t src0_end_row    = MIN(src0_start_row + src0_nrows_per_thread, mmctx->src0_row_end);                                                      \
                                                                                                                                                            \
    struct htp_thread_trace * tr = &octx->ctx->trace[ith];                                                                                                  \
                                                                                                                                                            \
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;                                                \
    const uint32_t n_prefetch = kparams->n_prefetch;                                                                                                        \
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);                                                   \
                                                                                                                                                            \
    const size_t dst_row_size = nb1;                                                                                                                        \
    const size_t act_stride = mmctx->vtcm_act_stride;                                                                                                       \
                                                                                                                                                            \
    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_thread * ith;                                                           \
    uint8_t * restrict act_data = mmctx->vtcm_act;                                                                                                          \
                                                                                                                                                            \
    const uint32_t tile_size = TILE_SIZE;                                                                                                                   \
    const uint32_t aligned_tile_size = hex_align_up(tile_size, 128);                                                                                        \
                                                                                                                                                            \
    const uint32_t n_k_tiles_w = ne00 / 32;                                                                                                                 \
    const uint32_t n_k_tiles_a = ne10 / 32;                                                                                                                 \
    const uint32_t tile_row_stride = n_k_tiles_w * tile_size;                                                                                               \
    const uint32_t tile_row_transfer_size_aligned = n_k_tiles_a * aligned_tile_size;                                                                        \
    const uint32_t src0_slice_stride = ((ne01 + 31) / 32) * tile_row_stride;                                                                                \
                                                                                                                                                            \
    const uint32_t ct_start = src0_start_row / 32;                                                                                                          \
    const uint32_t ct_end   = (src0_end_row + 31) / 32;                                                                                                     \
                                                                                                                                                            \
                                                                                                                                                            \
    if (src0_start_row >= src0_end_row || cur_m_rows == 0) {                                                                                                \
        return;                                                                                                                                             \
    }                                                                                                                                                       \
                                                                                                                                                            \
    const uint32_t total_batches = ne12 * ne13;                                                                                                             \
    const uint32_t b_start = fastdiv(cur_m_start, &kparams->div_ne1);                                                                                       \
    uint32_t b_end = fastdiv(cur_m_start + cur_m_rows + ne11 - 1, &kparams->div_ne1);                                                                       \
    b_end = MIN(b_end, total_batches);                                                                                                                      \
                                                                                                                                                            \
    uint32_t b_grp_start = b_start;                                                                                                                         \
    while (b_grp_start < b_end) {                                                                                                                           \
        const uint32_t b3 = fastdiv(b_grp_start, &kparams->div_ne12);                                                                                       \
        const uint32_t b2 = b_grp_start - b3 * ne12;                                                                                                        \
        const uint32_t i02 = fastdiv(b2, &kparams->div_r2);                                                                                                 \
        const uint32_t i03 = fastdiv(b3, &kparams->div_r3);                                                                                                 \
                                                                                                                                                            \
        uint32_t b_grp_end = b_grp_start + 1;                                                                                                               \
        while (b_grp_end < b_end) {                                                                                                                         \
            const uint32_t cur_b3 = fastdiv(b_grp_end, &kparams->div_ne12);                                                                                 \
            const uint32_t cur_b2 = b_grp_end - cur_b3 * ne12;                                                                                              \
            const uint32_t cur_i02 = fastdiv(cur_b2, &kparams->div_r2);                                                                                     \
            const uint32_t cur_i03 = fastdiv(cur_b3, &kparams->div_r3);                                                                                     \
            if (cur_i02 != i02 || cur_i03 != i03) {                                                                                                         \
                break;                                                                                                                                      \
            }                                                                                                                                               \
            b_grp_end++;                                                                                                                                    \
        }                                                                                                                                                   \
                                                                                                                                                            \
        const uint32_t slice_idx = i03 * ne02 + i02;                                                                                                        \
        const dma_addr_t src0_slice = src0->data + (size_t) slice_idx * src0_slice_stride;                                                                  \
                                                                                                                                                            \
        uint32_t push_ct = ct_start;                                                                                                                        \
        for (uint32_t d = 0; d < n_prefetch && push_ct < ct_end; d++, push_ct++) {                                                                          \
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + d * tile_row_transfer_size_aligned,                                                         \
                           src0_slice + (size_t) push_ct * tile_row_stride),                                                                                \
                           MD_TROW_ARGS(SPLIT, aligned_tile_size, tile_size, n_k_tiles_a));                                                                 \
        }                                                                                                                                                   \
                                                                                                                                                            \
        for (uint32_t ct = ct_start; ct < ct_end; ct++) {                                                                                                   \
            const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;                                                                                     \
                                                                                                                                                            \
            int valid_rows = (int)ne0 - (int)(ct * 32);                                                                                                     \
            valid_rows = MIN(32, MAX(0, valid_rows));                                                                                                       \
                                                                                                                                                            \
            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);                                                                                          \
            for (uint32_t b = b_grp_start; b < b_grp_end; b++) {                                                                                            \
                const uint32_t b_m_start = b * ne11;                                                                                                        \
                const uint32_t m_first = MAX(cur_m_start, b_m_start);                                                                                       \
                const uint32_t m_last  = MIN(cur_m_start + cur_m_rows, b_m_start + ne11);                                                                   \
                if (m_first >= m_last) continue;                                                                                                            \
                                                                                                                                                            \
                const uint32_t cur_b3 = fastdiv(b, &kparams->div_ne12);                                                                                     \
                const uint32_t cur_b2 = b - cur_b3 * ne12;                                                                                                  \
                uint8_t * dst_batch_base = (uint8_t *) dst->data + (size_t) cur_b2 * nb2 + (size_t) cur_b3 * nb3;                                           \
                                                                                                                                                            \
                const uint32_t chunk_m_offset = m_first - cur_m_start;                                                                                      \
                const uint32_t dst_m_offset   = m_first - b_m_start;                                                                                        \
                const uint32_t batch_nrows    = m_last - m_first;                                                                                           \
                                                                                                                                                            \
                uint32_t ir1 = 0;                                                                                                                           \
                for (; ir1 + 1 < batch_nrows; ir1 += 2) {                                                                                                   \
                    const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (chunk_m_offset + ir1 + 0) * act_stride);                             \
                    const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (chunk_m_offset + ir1 + 1) * act_stride);                             \
                    float * restrict dst_row0 = (float *) (dst_batch_base + (dst_m_offset + ir1 + 0) * dst_row_size);                                       \
                    float * restrict dst_row1 = (float *) (dst_batch_base + (dst_m_offset + ir1 + 1) * dst_row_size);                                       \
                    float * dst_ptr0 = &dst_row0[ct * 32];                                                                                                  \
                    float * dst_ptr1 = &dst_row1[ct * 32];                                                                                                  \
                    DOT_2X2(ne10, dst_ptr0, dst_ptr1, w_tile, act_col0, act_col1, valid_rows, NULL, NULL);                                                  \
                }                                                                                                                                           \
                for (; ir1 < batch_nrows; ++ir1) {                                                                                                          \
                    const uint8_t * restrict act_col = (const uint8_t *) (act_data + (chunk_m_offset + ir1) * act_stride);                                  \
                    float * restrict dst_row = (float *) (dst_batch_base + (dst_m_offset + ir1) * dst_row_size);                                            \
                    float * dst_ptr = &dst_row[ct * 32];                                                                                                    \
                    DOT_2X1(ne10, dst_ptr, w_tile, act_col, valid_rows, NULL);                                                                              \
                }                                                                                                                                           \
            }                                                                                                                                               \
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);                                                                                           \
                                                                                                                                                            \
            if (push_ct < ct_end) {                                                                                                                         \
                dma_queue_push(dma_q, dma_make_data(w_tile, src0_slice + (size_t) push_ct * tile_row_stride),                                               \
                               MD_TROW_ARGS(SPLIT, aligned_tile_size, tile_size, n_k_tiles_a));                                                             \
                push_ct++;                                                                                                                                  \
            }                                                                                                                                               \
        }                                                                                                                                                   \
        b_grp_start = b_grp_end;                                                                                                                            \
    }                                                                                                                                                       \
    if (src2) {                                                                                                                                             \
        hvx_tensor_add_f32_grid(dst, src2, cur_m_start, cur_m_start + cur_m_rows, src0_start_row, src0_end_row, &kparams->div_ne12_ne1, &kparams->div_ne1); \
    }                                                                                                                                                       \
}
#define MATMUL_4D_REPACKED_IMPL(SUFFIX, TILE_SIZE, DOT_2X2, DOT_2X1) MATMUL_4D_REPACKED_IMPL_X(SUFFIX, TILE_SIZE, DOT_2X2, DOT_2X1, 0)

MATMUL_4D_REPACKED_IMPL(q4_0,       576,  tiled_vec_dot_q4_0_32x2,  tiled_vec_dot_q4_0_32x1)
MATMUL_4D_REPACKED_IMPL_X(q4_0s,    576,  tiled_vec_dot_q4_0s_32x2, tiled_vec_dot_q4_0s_32x1, 1)   // memdec (MDSPLIT)
MATMUL_4D_REPACKED_IMPL(q4_1,       640,  tiled_vec_dot_q4_1_32x2,  tiled_vec_dot_q4_1_32x1)
MATMUL_4D_REPACKED_IMPL(q8_0,       1088, tiled_vec_dot_q8_0_32x2,  tiled_vec_dot_q8_0_32x1)
MATMUL_4D_REPACKED_IMPL(q6_k,       896,  tiled_vec_dot_q6_k_32x2,  tiled_vec_dot_q6_k_32x1)
MATMUL_4D_REPACKED_IMPL(q5_k,       768,  tiled_vec_dot_q5_k_32x2,  tiled_vec_dot_q5_k_32x1)
MATMUL_4D_REPACKED_IMPL(q3_k,       512,  tiled_vec_dot_q3_k_32x2,  tiled_vec_dot_q3_k_32x1)
MATMUL_4D_REPACKED_IMPL(q2_k,       512,  tiled_vec_dot_q2_k_32x2,  tiled_vec_dot_q2_k_32x1)
MATMUL_4D_REPACKED_IMPL(iq4nl,      576,  tiled_vec_dot_iq4nl_32x2, tiled_vec_dot_iq4nl_32x1)
MATMUL_4D_REPACKED_IMPL(mxfp4,      544,  tiled_vec_dot_mxfp4_32x2, tiled_vec_dot_mxfp4_32x1)

static void hvx_mm_2d(unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);
    const uint32_t prefetch_mask = n_prefetch - 1;

    const uint32_t src0_nrows = mmctx->src0_row_end - mmctx->src0_row_start;  // src0 rows
    const uint32_t act_nrows = mmctx->cur_m_rows ? mmctx->cur_m_rows : mmctx->act_nrows;
    const uint32_t cur_m_start = mmctx->cur_m_start;

    const uint32_t src0_start_row  = mmctx->src0_row_start + src0_nrows_per_thread * ith;
    const uint32_t src0_end_row    = MIN(src0_start_row + src0_nrows_per_thread, mmctx->src0_row_end);
    const uint32_t src0_end_row_x2 = src0_start_row + ((src0_end_row - src0_start_row) & ~1U);

    struct htp_thread_trace * tr = &octx->ctx->trace[ith];

    const size_t dst_row_size  = nb1;
    const size_t src0_row_size = nb01;
    const size_t act_row_size = nb11;

    const size_t src0_stride = mmctx->vtcm_src0_stride;
    const size_t act_stride = mmctx->vtcm_act_stride;

    // Per-thread VTCMs for all tensors
    uint8_t * restrict vtcm_dst_ptr  = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_thread  * ith;
    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_thread * ith;
    uint8_t * restrict act_data      = mmctx->vtcm_act;

    const dma_addr_t src0_row = src0->data;


    // Prefill vtcm with src0 rows
    if (src0_start_row < src0_end_row) {
        for (uint32_t ir0 = src0_start_row; ir0 < src0_end_row_x2; ir0 += 2) {
            const int is0 = (ir0 - src0_start_row);
            if (is0 >= (int)n_prefetch) {
                break;
            }
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + ir0 * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 2);
        }
    }

    if (src0_start_row >= src0_end_row) {
        return;
    }

    // Process src0 rows
    for (uint32_t ir0 = src0_start_row; ir0 < src0_end_row_x2; ir0 += 2) {
        const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
        // Process act columns in pairs (2x2 tiling)
        uint32_t ir1 = 0;
        for (; ir1 + 1 < act_nrows; ir1 += 2) {
            const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (ir1+0) * act_stride);
            const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (ir1+1) * act_stride);
            float * restrict dst_row0 = (float *) (dst->data + ((cur_m_start + ir1+0) * dst_row_size));
            float * restrict dst_row1 = (float *) (dst->data + ((cur_m_start + ir1+1) * dst_row_size));
            mmctx->vec_dot_2x2(ne00, &dst_row0[ir0], &dst_row1[ir0], ss0, ss0 + src0_stride, act_col0, act_col1);
        }

        // Handle remaining act rows (fallback to 2x1)
        for (; ir1 < act_nrows; ++ir1) {
            const uint8_t * restrict act_col = (const uint8_t *) (act_data + ir1 * act_stride);
            float * restrict dst_row          = (float *) (dst->data + ((cur_m_start + ir1) * dst_row_size));
            mmctx->vec_dot_2x1(ne00, &dst_row[ir0], ss0, ss0 + src0_stride, act_col);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);

        // Prefetch next (n + vtcm_nrows) row
        const int pr0 = (ir0 + n_prefetch);
        const int is0 = (pr0 - src0_start_row) & prefetch_mask;
        if (pr0 < src0_end_row_x2) {
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + pr0 * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 2);
        }
    }

    // Process the last row (if any)
    if (src0_end_row != src0_end_row_x2) {
        uint32_t  ir0 = src0_end_row_x2;
        const int is0 = (ir0 - src0_start_row) & prefetch_mask;
        dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + ir0 * src0_row_size),
                       src0_stride, src0_row_size, src0_row_size, 1);
        const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
        #pragma unroll(2)
        for (uint32_t ir1 = 0; ir1 < act_nrows; ++ir1) {
            const uint8_t * restrict act_col = (const uint8_t *) (act_data + ir1 * act_stride);
            float * restrict dst_row          = (float *) (dst->data + ((cur_m_start + ir1) * dst_row_size));
            mmctx->vec_dot_1x1(ne00, &dst_row[ir0], ss0, act_col);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
    }
    if (src2) {
        hvx_tensor_add_f32_grid(dst, src2, cur_m_start, cur_m_start + act_nrows, src0_start_row, src0_end_row, &kparams->div_ne12_ne1, &kparams->div_ne1);
    }
}

static void hvx_mv_2d(unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const uint32_t src0_nrows = mmctx->src0_row_end - mmctx->src0_row_start;

    const uint32_t src0_start_row  = mmctx->src0_row_start + src0_nrows_per_thread * ith;
    const uint32_t src0_end_row    = MIN(src0_start_row + src0_nrows_per_thread, mmctx->src0_row_end);

    struct htp_thread_trace * tr = &octx->ctx->trace[ith];

    const size_t dst_row_size  = nb1;
    const size_t src0_row_size = nb01;
    const size_t act_row_size  = nb11;

    const size_t src0_stride = mmctx->vtcm_src0_stride;
    const size_t act_stride  = mmctx->vtcm_act_stride;

    // Per-thread VTCMs for all tensors
    uint8_t * vtcm_dst_ptr  = mmctx->vtcm_dst  + mmctx->vtcm_dst_size_per_thread  * ith;
    uint8_t * vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_thread * ith;
    uint8_t * act_data      = mmctx->vtcm_act;

    float * tmp = (float *) vtcm_dst_ptr;

    const dma_addr_t src0_row = src0->data;
    const uint8_t * restrict act_col = (const uint8_t *) act_data;
    float * restrict dst_col         = (float *) dst->data;

    const uint32_t src0_end_row_x2 = src0_start_row + ((src0_end_row - src0_start_row) & ~1U);

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);
    const uint32_t prefetch_mask = n_prefetch - 1;

    // Prefill vtcm with 2x src0 rows
    if (src0_start_row < src0_end_row) {
        if (src2) {
            float * vtcm_bias_ptr = (float *) mmctx->vtcm_bias + src0_start_row;
            const dma_addr_t src2_addr = src2->data + src0_start_row * sizeof(float);
            int slice_size = (int)src0_end_row - (int)src0_start_row;
            if (slice_size > 0) {
                dma_queue_push(dma_q, dma_make_data(vtcm_bias_ptr, src2_addr),
                               slice_size * sizeof(float), slice_size * sizeof(float), slice_size * sizeof(float), 1);
                dma_queue_pop_nowait(dma_q);
            }
        }
        for (uint32_t ir0 = src0_start_row; ir0 < src0_end_row_x2; ir0 += 2) {
            const uint32_t is0 = (ir0 - src0_start_row);
            if (is0 >= n_prefetch) {
                break;
            }
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + ir0 * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 2);
        }
    }


    if (src0_start_row >= src0_end_row) {
        return;
    }

    // Process src0 rows
    for (uint32_t ir0 = src0_start_row; ir0 < src0_end_row_x2; ir0 += 2) {
        const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
        mmctx->vec_dot_2x1(ne00, &tmp[ir0 - src0_start_row], ss0, ss0 + src0_stride, act_col);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);

        // Prefetch next (n + vtcm_nrows) row
        const uint32_t pr0 = (ir0 + n_prefetch);
        const uint32_t is0 = (pr0 - src0_start_row) & prefetch_mask;
        if (pr0 < src0_end_row_x2) {
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + pr0 * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 2);
        }
    }

    // Process the last row (if any)
    if (src0_end_row != src0_end_row_x2) {
        const uint32_t ir0 = src0_end_row_x2;
        const uint32_t is0 = (ir0 - src0_start_row) & prefetch_mask;
        dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + ir0 * src0_row_size),
                       src0_stride, src0_row_size, src0_row_size, 1);
        const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
        mmctx->vec_dot_1x1(ne00, &tmp[ir0 - src0_start_row], ss0, act_col);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
    }

    int copy_cnt = src0_end_row - src0_start_row;
    if (copy_cnt > 0) {
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, src0_end_row);
        if (src2) {
            hvx_add_f32_uuu((uint8_t *) &dst_col[src0_start_row],
                            (const uint8_t *) tmp,
                            (const uint8_t *) ((const float *) mmctx->vtcm_bias + src0_start_row),
                            copy_cnt);
        } else {
            hvx_copy_f32_ua((uint8_t *) &dst_col[src0_start_row], (uint8_t *) tmp, copy_cnt);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, src0_end_row);
    }
}

static void hvx_mm_4d(unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);
    const uint32_t prefetch_mask = n_prefetch - 1;

    const uint32_t src0_nrows = mmctx->src0_row_end - mmctx->src0_row_start;
    const uint32_t cur_m_rows = mmctx->cur_m_rows ? mmctx->cur_m_rows : (ne11 * ne12 * ne13);
    const uint32_t cur_m_start = mmctx->cur_m_start;

    const uint32_t src0_start_row  = mmctx->src0_row_start + src0_nrows_per_thread * ith;
    const uint32_t src0_end_row    = MIN(src0_start_row + src0_nrows_per_thread, mmctx->src0_row_end);
    const uint32_t src0_end_row_x2 = src0_start_row + ((src0_end_row - src0_start_row) & ~1U);

    struct htp_thread_trace * tr = &octx->ctx->trace[ith];

    const size_t dst_row_size  = nb1;
    const size_t src0_row_size = nb01;
    const size_t src0_stride = mmctx->vtcm_src0_stride;
    const size_t act_stride  = mmctx->vtcm_act_stride;

    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_thread * ith;
    uint8_t * restrict act_data      = mmctx->vtcm_act;


    if (src0_start_row >= src0_end_row || cur_m_rows == 0) {
        return;
    }

    const uint32_t total_batches = ne12 * ne13;
    const uint32_t b_start = fastdiv(cur_m_start, &kparams->div_ne1);
    uint32_t b_end = fastdiv(cur_m_start + cur_m_rows + ne11 - 1, &kparams->div_ne1);
    b_end = MIN(b_end, total_batches);

    uint32_t b_grp_start = b_start;
    while (b_grp_start < b_end) {
        const uint32_t b3 = fastdiv(b_grp_start, &kparams->div_ne12);
        const uint32_t b2 = b_grp_start - b3 * ne12;
        const uint32_t i02 = fastdiv(b2, &kparams->div_r2);
        const uint32_t i03 = fastdiv(b3, &kparams->div_r3);

        uint32_t b_grp_end = b_grp_start + 1;
        while (b_grp_end < b_end) {
            const uint32_t cur_b3 = fastdiv(b_grp_end, &kparams->div_ne12);
            const uint32_t cur_b2 = b_grp_end - cur_b3 * ne12;
            const uint32_t cur_i02 = fastdiv(cur_b2, &kparams->div_r2);
            const uint32_t cur_i03 = fastdiv(cur_b3, &kparams->div_r3);
            if (cur_i02 != i02 || cur_i03 != i03) {
                break;
            }
            b_grp_end++;
        }

        const dma_addr_t src0_row = src0->data + ((size_t) i02 * nb02 + (size_t) i03 * nb03);

        for (uint32_t ir0 = src0_start_row; ir0 < src0_end_row_x2; ir0 += 2) {
            const int is0 = (ir0 - src0_start_row);
            if (is0 >= (int)n_prefetch) {
                break;
            }
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + (size_t) ir0 * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 2);
        }

        for (uint32_t ir0 = src0_start_row; ir0 < src0_end_row_x2; ir0 += 2) {
            const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
            for (uint32_t b = b_grp_start; b < b_grp_end; b++) {
                const uint32_t b_m_start = b * ne11;
                const uint32_t m_first = MAX(cur_m_start, b_m_start);
                const uint32_t m_last  = MIN(cur_m_start + cur_m_rows, b_m_start + ne11);
                if (m_first >= m_last) continue;

                const uint32_t cur_b3 = fastdiv(b, &kparams->div_ne12);
                const uint32_t cur_b2 = b - cur_b3 * ne12;
                uint8_t * dst_batch_base = (uint8_t *) dst->data + (size_t) cur_b2 * nb2 + (size_t) cur_b3 * nb3;

                const uint32_t chunk_m_offset = m_first - cur_m_start;
                const uint32_t dst_m_offset   = m_first - b_m_start;
                const uint32_t batch_nrows    = m_last - m_first;

                uint32_t ir1 = 0;
                for (; ir1 + 1 < batch_nrows; ir1 += 2) {
                    const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (chunk_m_offset + ir1 + 0) * act_stride);
                    const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (chunk_m_offset + ir1 + 1) * act_stride);
                    float * restrict dst_row0 = (float *) (dst_batch_base + (dst_m_offset + ir1 + 0) * dst_row_size);
                    float * restrict dst_row1 = (float *) (dst_batch_base + (dst_m_offset + ir1 + 1) * dst_row_size);
                    mmctx->vec_dot_2x2(ne00, &dst_row0[ir0], &dst_row1[ir0], ss0, ss0 + src0_stride, act_col0, act_col1);
                }
                for (; ir1 < batch_nrows; ++ir1) {
                    const uint8_t * restrict act_col = (const uint8_t *) (act_data + (chunk_m_offset + ir1) * act_stride);
                    float * restrict dst_row          = (float *) (dst_batch_base + (dst_m_offset + ir1) * dst_row_size);
                    mmctx->vec_dot_2x1(ne00, &dst_row[ir0], ss0, ss0 + src0_stride, act_col);
                }
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);

            const int pr0 = (ir0 + n_prefetch);
            const int is0 = (pr0 - src0_start_row) & prefetch_mask;
            if (pr0 < src0_end_row_x2) {
                dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + (size_t) pr0 * src0_row_size),
                               src0_stride, src0_row_size, src0_row_size, 2);
            }
        }

        if (src0_end_row != src0_end_row_x2) {
            uint32_t ir0 = src0_end_row_x2;
            const int is0 = (ir0 - src0_start_row) & prefetch_mask;
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + (size_t) ir0 * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 1);
            const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
            for (uint32_t b = b_grp_start; b < b_grp_end; b++) {
                const uint32_t b_m_start = b * ne11;
                const uint32_t m_first = MAX(cur_m_start, b_m_start);
                const uint32_t m_last  = MIN(cur_m_start + cur_m_rows, b_m_start + ne11);
                if (m_first >= m_last) continue;

                const uint32_t cur_b3 = fastdiv(b, &kparams->div_ne12);
                const uint32_t cur_b2 = b - cur_b3 * ne12;
                uint8_t * dst_batch_base = (uint8_t *) dst->data + (size_t) cur_b2 * nb2 + (size_t) cur_b3 * nb3;

                const uint32_t chunk_m_offset = m_first - cur_m_start;
                const uint32_t dst_m_offset   = m_first - b_m_start;
                const uint32_t batch_nrows    = m_last - m_first;

                for (uint32_t ir1 = 0; ir1 < batch_nrows; ++ir1) {
                    const uint8_t * restrict act_col = (const uint8_t *) (act_data + (chunk_m_offset + ir1) * act_stride);
                    float * restrict dst_row          = (float *) (dst_batch_base + (dst_m_offset + ir1) * dst_row_size);
                    mmctx->vec_dot_1x1(ne00, &dst_row[ir0], ss0, act_col);
                }
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
        }

        b_grp_start = b_grp_end;
    }

    if (src2) {
        hvx_tensor_add_f32_grid(dst, src2, cur_m_start, cur_m_start + cur_m_rows, src0_start_row, src0_end_row, &kparams->div_ne12_ne1, &kparams->div_ne1);
    }
}

#define MMID_MATRIX_ROW(row_id, i1) matrix_rows[(row_id) * mmctx->mapping_stride + (i1)]

static void hvx_mm_id(unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const struct htp_tensor * restrict ids = octx->src[2];

    const uint32_t src0_nrows      = mmctx->src0_row_end - mmctx->src0_row_start;  // src0 rows per expert
    const uint32_t act_nrows       = ne11;
    const uint32_t src0_start_row  = mmctx->src0_row_start + src0_nrows_per_thread * ith;
    const uint32_t src0_end_row    = MIN(src0_start_row + src0_nrows_per_thread, mmctx->src0_row_end);


    if (src0_start_row >= src0_end_row) {
        return;
    }

    struct htp_thread_trace * tr = &octx->ctx->trace[ith];

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);

    const uint32_t n_ids = ids->ne[0];  // n_expert_used
    const uint32_t n_as  = ne02;        // n_expert

    const uint32_t *                matrix_row_counts = mmctx->matrix_row_counts;
    const struct mmid_row_mapping * matrix_rows       = mmctx->matrix_rows;

    const size_t dst_row_size  = nb1;
    const size_t act_row_size  = htp_mm_q8_0_tiled_row_size(ne10);

    const size_t act_stride = mmctx->vtcm_act_stride;

    // Per-thread VTCMs for all tensors
    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_thread * ith;
    uint8_t * restrict act_data = mmctx->vtcm_act;

    for (uint32_t cur_a = 0; cur_a < n_as; ++cur_a) {
        const int32_t cne1 = matrix_row_counts[cur_a];
        if (cne1 == 0) {
            continue;
        }

        const dma_addr_t src0_row = src0->data + cur_a * nb02;

        const uint32_t tile_size = htp_mm_get_weight_tile_size(src0->type);
        const uint32_t aligned_tile_size = htp_mm_get_weight_aligned_tile_size(src0->type);
        const uint32_t n_k_tiles_w = ne00 / 32;
        const uint32_t n_k_tiles_a = ne10 / 32;
        const uint32_t tile_row_stride = n_k_tiles_w * tile_size;
        const uint32_t tile_row_transfer_size_aligned = n_k_tiles_a * aligned_tile_size;

        const uint32_t ct_start = src0_start_row / 32;
        const uint32_t ct_end   = (src0_end_row + 31) / 32;

        uint32_t push_ct = ct_start;
        for (uint32_t d = 0; d < n_prefetch && push_ct < ct_end; d++, push_ct++) {
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + d * tile_row_transfer_size_aligned, src0_row + push_ct * tile_row_stride),
                           aligned_tile_size, tile_size, tile_size, n_k_tiles_a);
        }

        for (uint32_t ct = ct_start; ct < ct_end; ct++) {
            const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;

            int valid_rows = (int)ne01 - (int)(ct * 32);
            valid_rows = MIN(32, MAX(0, valid_rows));

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
            for (uint32_t cid = 0; cid < cne1; ++cid) {
                struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, cid);
                const int               rm1         = row_mapping.i1;  // expert idx
                const int               rm2         = row_mapping.i2;  // token idx

                const uint32_t ir1 = fastmodulo(rm1, ne11, &mmctx->mm_div_ne11);        // act row idx
                const uint8_t * restrict act_col = (const uint8_t *) (act_data + (ir1 + rm2 * ne11 + 0) * act_stride);
                float * restrict dst_row = (float *) (dst->data + (rm1 * nb1 + rm2 * nb2 + 0));

                mmctx->vec_dot_32x1(ne10, &dst_row[ct * 32], w_tile, act_col, valid_rows, NULL);
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

            if (push_ct < ct_end) {
                dma_queue_push(dma_q, dma_make_data(w_tile, src0_row + push_ct * tile_row_stride),
                               aligned_tile_size, tile_size, tile_size, n_k_tiles_a);
                push_ct++;
            }
        }
    }
}

static void hvx_mv_id(unsigned int nth, unsigned int ith, void * data) {
    htp_matmul_preamble;

    const struct htp_tensor * restrict ids = octx->src[2];

    const uint32_t src0_nrows      = mmctx->src0_row_end - mmctx->src0_row_start;  // src0 rows per expert
    const uint32_t src0_start_row  = mmctx->src0_row_start + src0_nrows_per_thread * ith;
    const uint32_t src0_end_row    = MIN(src0_start_row + src0_nrows_per_thread, mmctx->src0_row_end);


    if (src0_start_row >= src0_end_row) {
        return;
    }

    struct htp_thread_trace * tr = &octx->ctx->trace[ith];

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);

    assert(ne13 % ne03 == 0);

    const size_t dst_row_size  = nb1;
    const size_t act_row_size = htp_mm_q8_0_tiled_row_size(ne10);

    const uint32_t n_aids = src2->ne[0];  // num activated experts
    const uint32_t n_ids  = ne02;         // num experts

    // Per-thread VTCMs for all tensors
    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_thread * ith;
    uint8_t * restrict act_data = mmctx->vtcm_act;

    for (uint32_t ie1 = 0; ie1 < n_aids; ++ie1) {  // for each expert
        const int32_t eid = *(const int32_t *) ((const uint8_t *) src2->data + ie1 * src2->nb[0]);
        if (eid < 0) {
            continue;
        }
        assert(eid < (int32_t) n_ids);

        const dma_addr_t src0_row = src0->data + eid * nb02;
        const uint8_t * restrict act_col = (const uint8_t *) act_data;
        float * restrict dst_row          = (float *) (dst->data + ie1 * nb1);

        const uint32_t tile_size = htp_mm_get_weight_tile_size(src0->type);
        const uint32_t aligned_tile_size = htp_mm_get_weight_aligned_tile_size(src0->type);
        const uint32_t n_k_tiles_w = ne00 / 32;
        const uint32_t n_k_tiles_a = ne10 / 32;
        const uint32_t tile_row_stride = n_k_tiles_w * tile_size;
        const uint32_t tile_row_transfer_size_aligned = n_k_tiles_a * aligned_tile_size;

        const uint32_t ct_start = src0_start_row / 32;
        const uint32_t ct_end   = (src0_end_row + 31) / 32;

        uint32_t push_ct = ct_start;
        for (uint32_t d = 0; d < n_prefetch && push_ct < ct_end; d++, push_ct++) {
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + d * tile_row_transfer_size_aligned, src0_row + push_ct * tile_row_stride),
                           aligned_tile_size, tile_size, tile_size, n_k_tiles_a);
        }

        for (uint32_t ct = ct_start; ct < ct_end; ct++) {
            const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;

            int valid_rows = (int)ne01 - (int)(ct * 32);
            valid_rows = MIN(32, MAX(0, valid_rows));

            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
            mmctx->vec_dot_32x1(ne10, &dst_row[ct * 32], w_tile, act_col, valid_rows, NULL);
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

            if (push_ct < ct_end) {
                dma_queue_push(dma_q, dma_make_data(w_tile, src0_row + push_ct * tile_row_stride),
                               aligned_tile_size, tile_size, tile_size, n_k_tiles_a);
                push_ct++;
            }
        }
    }
}

static void hvx_mv_id_nx(unsigned int nth, unsigned int ith, void * data) {
    struct htp_mm_context * mmctx = (struct htp_mm_context *) data;
    struct htp_ops_context * octx = mmctx->octx;
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_weights      = kparams->n_weights;
    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict act  = octx->src[n_weights];
    const struct htp_tensor * restrict ids  = octx->src[n_weights + 1];


    struct htp_thread_trace * tr = &octx->ctx->trace[ith];

    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);

    const uint32_t n_aids = ids->ne[0];
    const uint32_t n_ids  = src0->ne[2];

    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_thread * ith;
    uint8_t * restrict act_data = mmctx->vtcm_act;

    for (uint32_t ie1 = 0; ie1 < n_aids; ++ie1) {
        const int32_t eid = *(const int32_t *) ((const uint8_t *) ids->data + ie1 * ids->nb[0]);
        if (eid < 0) continue;
        assert(eid < (int32_t) n_ids);

        for (uint32_t p = 0; p < n_weights; ++p) {
            const struct htp_tensor * restrict src_w = octx->src[p];
            const struct htp_tensor * restrict dst   = octx->dsts[p];
            if (!src_w || !dst) continue;
            dma_queue * dma_q = octx->ctx->dma[ith];

            const uint32_t ne01 = src_w->ne[1];
            uint32_t start_row = 0;
            uint32_t end_row   = ne01;
            if (octx->ctx->mdev.count > 1) {
                const bool can_split = htp_tensor_can_row_partition(dst, sizeof(float));
                const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(ne01, can_split ? 32 : 0, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
                start_row = range.start;
                end_row   = range.start + range.count;
            }

            const uint32_t nrows = end_row - start_row;
            uint32_t src0_nrows_per_thread = fastdiv(nrows + nth - 1, &octx->n_threads_div);
            src0_nrows_per_thread = hex_round_up(src0_nrows_per_thread, 32);

            const uint32_t src0_start_row = start_row + src0_nrows_per_thread * ith;
            const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_thread, end_row);
            if (src0_start_row >= src0_end_row) continue;

            const dma_addr_t src0_row = src_w->data + eid * src_w->nb[2];
            const uint8_t * restrict act_col = (const uint8_t *) act_data;
            float * restrict dst_row = (float *) (dst->data + ie1 * dst->nb[1]);

            const uint32_t tile_size = htp_mm_get_weight_tile_size(src_w->type);
            const uint32_t aligned_tile_size = htp_mm_get_weight_aligned_tile_size(src_w->type);
            const uint32_t n_k_tiles_w = src_w->ne[0] / 32;
            const uint32_t n_k_tiles_a = act->ne[0] / 32;
            const uint32_t tile_row_stride = n_k_tiles_w * tile_size;
            const uint32_t tile_row_transfer_size_aligned = n_k_tiles_a * aligned_tile_size;

            const uint32_t ct_start = src0_start_row / 32;
            const uint32_t ct_end   = (src0_end_row + 31) / 32;

            uint32_t push_ct = ct_start;
            for (uint32_t d = 0; d < n_prefetch && push_ct < ct_end; d++, push_ct++) {
                dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + d * tile_row_transfer_size_aligned, src0_row + push_ct * tile_row_stride),
                               aligned_tile_size, tile_size, tile_size, n_k_tiles_a);
            }

            for (uint32_t ct = ct_start; ct < ct_end; ct++) {
                const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;

                int valid_rows = (int)src_w->ne[1] - (int)(ct * 32);
                valid_rows = MIN(32, MAX(0, valid_rows));

                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
                mmctx->vec_dot_32x1(act->ne[0], &dst_row[ct * 32], w_tile, act_col, valid_rows, NULL);
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

                if (push_ct < ct_end) {
                    dma_queue_push(dma_q, dma_make_data(w_tile, src0_row + push_ct * tile_row_stride),
                                   aligned_tile_size, tile_size, tile_size, n_k_tiles_a);
                    push_ct++;
                }
            }
        }
    }
}

static void hvx_mm_id_nx(unsigned int nth, unsigned int ith, void * data) {
    struct htp_mm_context * mmctx = (struct htp_mm_context *) data;
    struct htp_ops_context * octx = mmctx->octx;
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_weights      = kparams->n_weights;
    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict act  = octx->src[n_weights];
    const struct htp_tensor * restrict ids  = octx->src[n_weights + 1];


    struct htp_thread_trace * tr = &octx->ctx->trace[ith];

    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);

    const uint32_t n_as = src0->ne[2];

    const uint32_t * matrix_row_counts = mmctx->matrix_row_counts;
    const struct mmid_row_mapping * matrix_rows = mmctx->matrix_rows;

    const size_t act_stride = mmctx->vtcm_act_stride;

    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_thread * ith;
    uint8_t * restrict act_data = mmctx->vtcm_act;

    for (uint32_t cur_a = 0; cur_a < n_as; ++cur_a) {
        const int32_t cne1 = matrix_row_counts[cur_a];
        if (cne1 == 0) continue;

        for (uint32_t p = 0; p < n_weights; ++p) {
            const struct htp_tensor * restrict src_w = octx->src[p];
            const struct htp_tensor * restrict dst   = octx->dsts[p];
            if (!src_w || !dst) continue;
            dma_queue * dma_q = octx->ctx->dma[ith];

            const uint32_t ne01 = src_w->ne[1];
            uint32_t start_row = 0;
            uint32_t end_row   = ne01;
            if (octx->ctx->mdev.count > 1) {
                const bool can_split = htp_tensor_can_row_partition(dst, sizeof(float));
                const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(ne01, can_split ? 32 : 0, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
                start_row = range.start;
                end_row   = range.start + range.count;
            }

            const uint32_t nrows = end_row - start_row;
            uint32_t src0_nrows_per_thread = fastdiv(nrows + nth - 1, &octx->n_threads_div);
            src0_nrows_per_thread = hex_round_up(src0_nrows_per_thread, 32);

            const uint32_t src0_start_row = start_row + src0_nrows_per_thread * ith;
            const uint32_t src0_end_row   = MIN(src0_start_row + src0_nrows_per_thread, end_row);
            if (src0_start_row >= src0_end_row) continue;

            const dma_addr_t src0_row = src_w->data + cur_a * src_w->nb[2];

            const uint32_t tile_size = htp_mm_get_weight_tile_size(src_w->type);
            const uint32_t aligned_tile_size = htp_mm_get_weight_aligned_tile_size(src_w->type);
            const uint32_t n_k_tiles_w = src_w->ne[0] / 32;
            const uint32_t n_k_tiles_a = act->ne[0] / 32;
            const uint32_t tile_row_stride = n_k_tiles_w * tile_size;
            const uint32_t tile_row_transfer_size_aligned = n_k_tiles_a * aligned_tile_size;

            const uint32_t ct_start = src0_start_row / 32;
            const uint32_t ct_end   = (src0_end_row + 31) / 32;

            uint32_t push_ct = ct_start;
            for (uint32_t d = 0; d < n_prefetch && push_ct < ct_end; d++, push_ct++) {
                dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + d * tile_row_transfer_size_aligned, src0_row + push_ct * tile_row_stride),
                               aligned_tile_size, tile_size, tile_size, n_k_tiles_a);
            }

            for (uint32_t ct = ct_start; ct < ct_end; ct++) {
                const uint8_t * w_tile = (void *) dma_queue_pop(dma_q).dst;

                int valid_rows = (int)src_w->ne[1] - (int)(ct * 32);
                valid_rows = MIN(32, MAX(0, valid_rows));

                htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ct);
                for (uint32_t cid = 0; cid < (uint32_t) cne1; ++cid) {
                    struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, cid);
                    const int rm1 = row_mapping.i1;
                    const int rm2 = row_mapping.i2;

                    const uint32_t ir1 = fastmodulo(rm1, act->ne[1], &mmctx->mm_div_ne11);
                    const uint8_t * restrict act_col = (const uint8_t *) (act_data + (ir1 + rm2 * act->ne[1]) * act_stride);
                    float * restrict dst_row = (float *) (dst->data + (rm1 * dst->nb[1] + rm2 * dst->nb[2]));

                    mmctx->vec_dot_32x1(act->ne[0], &dst_row[ct * 32], w_tile, act_col, valid_rows, NULL);
                }
                htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ct);

                if (push_ct < ct_end) {
                    dma_queue_push(dma_q, dma_make_data(w_tile, src0_row + push_ct * tile_row_stride),
                                   aligned_tile_size, tile_size, tile_size, n_k_tiles_a);
                    push_ct++;
                }
            }
        }
    }
}

MD_HOTZ
static int hvx_mm_init_vec_dot(struct htp_mm_context * mmctx, enum htp_data_type type) {
    switch (type) {
        case HTP_TYPE_Q4_0:
            mmctx->type         = "q4_0_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q4_0_32x1;
            return 0;
        case HTP_TYPE_Q4_1:
        case HTP_TYPE_Q4_K:
            mmctx->type         = "q4_1_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q4_1_32x1;
            return 0;
        case HTP_TYPE_Q8_0:
            mmctx->type         = "q8_0_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q8_0_32x1;
            return 0;
        case HTP_TYPE_Q5_K:
            mmctx->type         = "q5_k_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q5_k_32x1;
            return 0;
        case HTP_TYPE_Q6_K:
            mmctx->type         = "q6_k_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q6_k_32x1;
            return 0;
        case HTP_TYPE_Q3_K:
            mmctx->type         = "q3_k_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q3_k_32x1;
            return 0;
        case HTP_TYPE_Q2_K:
            mmctx->type         = "q2_k_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_q2_k_32x1;
            return 0;
        case HTP_TYPE_IQ4_NL:
            mmctx->type         = "iq4nl_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_iq4nl_32x1;
            return 0;
        case HTP_TYPE_MXFP4:
            mmctx->type         = "mxfp4_tiled-f32";
            mmctx->vec_dot_32x1 = tiled_vec_dot_mxfp4_32x1;
            return 0;
        default:
            return -1;
    }
}

// memdec (HTP_RING_DECKP): a decode GEMV streamed by the DMA agent (planned, one activation row) needs only its activation
// rows in the op area (weight tiles come from the ring, outputs go to DDR): the quantized row (unless md4 uses the reserved region)
// and the raw f32 row. When the stock layout (sized for the per-thread weight prefetch of the fallback kernel) does not fit the op
// area, they are placed at the op-area base: quantized row at 0, raw row after it.
MD_HOTZ
static bool md_gemv_compact(struct htp_ops_context * octx, uint32_t act_nrows, uint32_t K, size_t act_row_size) {
    struct md_pf_state * pf = octx->ctx->pf;
    if (!(octx->ctx->md_ring & HTP_RING_DECKP) || act_nrows != 1 || !pf) return false;
    const struct md_pf_plan * p = md_pf_plan_for_op(pf, octx->op_idx);
    if (!p || p->kind != 0) return false;
    return hex_round_up(act_row_size, 128) + hex_round_up(K * sizeof(float), QK_Q8_0_TILED * sizeof(float)) <= octx->ctx->vtcm_size;
}

MD_HOTZ
static int hvx_mm_matmul(struct htp_ops_context * octx) {
    htp_matmul_tensors_preamble;

    struct htp_thread_trace * tr = &octx->ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    struct htp_mm_context mmctx_struct = {0};
    struct htp_mm_context * mmctx = &mmctx_struct;
    mmctx->octx = octx;
    mmctx->act = act;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;

    const uint32_t src0_nrows = ne01;
    const uint32_t act_nrows  = ne11 * ne12 * ne13;
    mmctx->act_nrows = act_nrows;

    uint32_t src0_row_start = 0;
    uint32_t src0_row_end   = src0_nrows;

    if (octx->ctx->mdev.count > 1) {
        const bool can_split = htp_tensor_can_row_partition(dst, sizeof(float));
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(src0_nrows, can_split ? 32 : 0, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        src0_row_start = range.start;
        src0_row_end   = range.start + range.count;
    }

    if (src0_row_start >= src0_row_end) {
        return HTP_STATUS_OK;
    }

    const uint32_t nrows = src0_row_end - src0_row_start;
    mmctx->src0_row_start = src0_row_start;
    mmctx->src0_row_end   = src0_row_end;

    bool is_repacked = (src0->type == HTP_TYPE_Q4_0 || src0->type == HTP_TYPE_Q4_1 ||
                        src0->type == HTP_TYPE_Q8_0 || src0->type == HTP_TYPE_IQ4_NL ||
                        src0->type == HTP_TYPE_MXFP4 || src0->type == HTP_TYPE_Q6_K ||
                        src0->type == HTP_TYPE_Q4_K || src0->type == HTP_TYPE_Q5_K ||
                        src0->type == HTP_TYPE_Q3_K || src0->type == HTP_TYPE_Q2_K);

    // memdec (MDSPLIT): split-layout Q4_0 weights have their own kernels (contiguous tile-row, even n_k, same K)
    const bool md_split = (src0->flags & HTP_TENSOR_MD_SPLIT) != 0;
    if (md_split && (src0->type != HTP_TYPE_Q4_0 || ne00 != ne10 || (ne00 / 32) % 2)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    // Compute src0_nrows_per_thread
    mmctx->src0_nrows_per_thread  = fastdiv(nrows + octx->n_threads - 1, &octx->n_threads_div);
    if (is_repacked) {
        mmctx->src0_nrows_per_thread = hex_round_up(mmctx->src0_nrows_per_thread, 32);
    } else {
        mmctx->src0_nrows_per_thread += (mmctx->src0_nrows_per_thread & 1); // round up to even
    }

    const size_t src0_row_size = nb01;
    const size_t dst_row_size  = nb1;
    size_t       act_row_size  = nb11;

    const size_t src0_row_size_padded = hex_round_up(src0_row_size, 128);

    worker_callback_t quant_task_func;
    worker_callback_t matmul_job_func;
    uint32_t n_quant_tasks = 1;
    const bool is_batched = (ne12 > 1 || ne13 > 1 || ne02 > 1 || ne03 > 1);
    if (is_batched) {
        if (is_repacked) {
            switch (src0->type) {
                case HTP_TYPE_Q4_0:   matmul_job_func = md_split ? hvx_mm_4d_repacked_q4_0s : hvx_mm_4d_repacked_q4_0;   break;
                case HTP_TYPE_Q4_1:
                case HTP_TYPE_Q4_K:   matmul_job_func = hvx_mm_4d_repacked_q4_1;   break;
                case HTP_TYPE_Q8_0:   matmul_job_func = hvx_mm_4d_repacked_q8_0;   break;
                case HTP_TYPE_Q6_K:   matmul_job_func = hvx_mm_4d_repacked_q6_k;   break;
                case HTP_TYPE_Q5_K:   matmul_job_func = hvx_mm_4d_repacked_q5_k;   break;
                case HTP_TYPE_Q3_K:   matmul_job_func = hvx_mm_4d_repacked_q3_k;   break;
                case HTP_TYPE_Q2_K:   matmul_job_func = hvx_mm_4d_repacked_q2_k;   break;
                case HTP_TYPE_IQ4_NL: matmul_job_func = hvx_mm_4d_repacked_iq4nl;  break;
                case HTP_TYPE_MXFP4:  matmul_job_func = hvx_mm_4d_repacked_mxfp4;  break;
                default:              return HTP_STATUS_NO_SUPPORT;
            }
        } else {
            matmul_job_func = hvx_mm_4d;
        }
    } else if (act_nrows > 1) {
        if (is_repacked) {
            switch (src0->type) {
                case HTP_TYPE_Q4_0:   matmul_job_func = md_split ? hvx_mm_2d_repacked_q4_0s : hvx_mm_2d_repacked_q4_0;   break;
                case HTP_TYPE_Q4_1:
                case HTP_TYPE_Q4_K:   matmul_job_func = hvx_mm_2d_repacked_q4_1;   break;
                case HTP_TYPE_Q8_0:   matmul_job_func = hvx_mm_2d_repacked_q8_0;   break;
                case HTP_TYPE_Q6_K:   matmul_job_func = hvx_mm_2d_repacked_q6_k;   break;
                case HTP_TYPE_Q5_K:   matmul_job_func = hvx_mm_2d_repacked_q5_k;   break;
                case HTP_TYPE_Q3_K:   matmul_job_func = hvx_mm_2d_repacked_q3_k;   break;
                case HTP_TYPE_Q2_K:   matmul_job_func = hvx_mm_2d_repacked_q2_k;   break;
                case HTP_TYPE_IQ4_NL: matmul_job_func = hvx_mm_2d_repacked_iq4nl;  break;
                case HTP_TYPE_MXFP4:  matmul_job_func = hvx_mm_2d_repacked_mxfp4;  break;
                default:              return HTP_STATUS_NO_SUPPORT;
            }
        } else {
            matmul_job_func = hvx_mm_2d;
        }
    } else {
        if (is_repacked) {
            switch (src0->type) {
                case HTP_TYPE_Q4_0:   matmul_job_func = md_split ? hvx_mv_2d_repacked_q4_0s : hvx_mv_2d_repacked_q4_0;   break;
                case HTP_TYPE_Q4_1:
                case HTP_TYPE_Q4_K:   matmul_job_func = hvx_mv_2d_repacked_q4_1;   break;
                case HTP_TYPE_Q8_0:   matmul_job_func = hvx_mv_2d_repacked_q8_0;   break;
                case HTP_TYPE_Q5_K:   matmul_job_func = hvx_mv_2d_repacked_q5_k;   break;
                case HTP_TYPE_Q6_K:   matmul_job_func = hvx_mv_2d_repacked_q6_k;   break;
                case HTP_TYPE_Q3_K:   matmul_job_func = hvx_mv_2d_repacked_q3_k;   break;
                case HTP_TYPE_Q2_K:   matmul_job_func = hvx_mv_2d_repacked_q2_k;   break;
                case HTP_TYPE_IQ4_NL: matmul_job_func = hvx_mv_2d_repacked_iq4nl;  break;
                case HTP_TYPE_MXFP4:  matmul_job_func = hvx_mv_2d_repacked_mxfp4;  break;
                default:              return HTP_STATUS_NO_SUPPORT;
            }
        } else {
            matmul_job_func = hvx_mv_2d;
        }
    }

    bool need_quant = true;

    switch (kparams->kernel_type) {
        case HTP_MM_KERNEL_HVX_F16_F16_VTCM:
            quant_task_func        = (act->type == HTP_TYPE_F32) ? quantize_f32_f16 : quantize_f16_f16;
            need_quant             = (act->type == HTP_TYPE_F32);
            mmctx->type            = (act->type == HTP_TYPE_F32) ? "f32-f16" : "f16-f16";
            mmctx->vec_dot_1x1     = vec_dot_f16_f16_aa_1x1;
            mmctx->vec_dot_2x1     = vec_dot_f16_f16_aa_2x1;
            mmctx->vec_dot_2x2     = vec_dot_f16_f16_aa_2x2;
            act_row_size           = kparams->act_row_size;
            break;

        case HTP_MM_KERNEL_HVX_F32_F32_VTCM:
            quant_task_func        = NULL;
            need_quant             = false;
            mmctx->type            = "f32-f32";
            mmctx->vec_dot_1x1     = vec_dot_f32_f32_aa_1x1;
            mmctx->vec_dot_2x1     = vec_dot_f32_f32_aa_2x1;
            mmctx->vec_dot_2x2     = vec_dot_f32_f32_aa_2x2;
            act_row_size           = kparams->act_row_size;
            break;

        case HTP_MM_KERNEL_HVX_QUANT_BLOCK:
        case HTP_MM_KERNEL_HVX_QUANT_ROW:
        default:
            if (hvx_mm_init_vec_dot(mmctx, src0->type) != 0) {
                return HTP_STATUS_NO_SUPPORT;
            }

            const uint32_t qk = QK_Q8_0_TILED;
            const uint32_t nb = (ne10 + qk - 1) / qk;
            const uint32_t total_nb = act_nrows * nb;

            if (act_nrows < octx->n_threads && !is_batched) {
                n_quant_tasks = MIN(total_nb, octx->n_threads);
                quant_task_func = htp_mm_act_quant_block_func(src0->type);
                for (uint32_t ith = 0; ith < n_quant_tasks; ++ith) {
                    uint32_t ib_first = (total_nb * ith) / n_quant_tasks;
                    uint32_t ib_last  = (total_nb * (ith + 1)) / n_quant_tasks;
                    mmctx->quant_ib_first[ith] = ib_first;
                    mmctx->quant_ib_last[ith]  = ib_last;
                    mmctx->quant_r[ith]        = ib_first / nb;
                    mmctx->quant_c[ith]        = ib_first % nb;
                }
            } else {
                n_quant_tasks = MIN(act_nrows, octx->n_threads);
                quant_task_func = htp_mm_act_quant_row_func(src0->type);
            }
            act_row_size = kparams->act_row_size;
            break;
    }

    const uint32_t m_chunk = (kparams->m_chunk > 0 && (uint32_t) kparams->m_chunk < act_nrows)
                           ? (uint32_t) kparams->m_chunk : act_nrows;
    const uint32_t m_layout_rows = m_chunk;

    struct htp_mm_hvx_vtcm_layout L;
    htp_mm_hvx_vtcm_layout_build(&L, kparams->kernel_type, src0->type, ne10, m_layout_rows, octx->n_threads,
                                 dst_row_size, src0_row_size, act_row_size, src2 ? src2->nb[1] : 0, kparams->n_prefetch, false, false);

    if (kparams->kernel_type == HTP_MM_KERNEL_HVX_F16_F16_VTCM ||
        kparams->kernel_type == HTP_MM_KERNEL_HVX_F32_F32_VTCM ||
        kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW ||
        kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK) {
        mmctx->vtcm_act_size_per_thread = L.act_bytes;
    } else {
        mmctx->vtcm_act_size_per_thread = fastdiv(L.act_bytes, &octx->n_threads_div);
    }

    mmctx->vtcm_src0_size_per_thread = fastdiv(L.src0_bytes, &octx->n_threads_div);
    mmctx->vtcm_dst_size_per_thread  = fastdiv(L.dst_bytes, &octx->n_threads_div);

    const size_t vtcm_size = L.total_bytes;
    const bool md_compact = octx->ctx->vtcm_size < vtcm_size && md_gemv_compact(octx, act_nrows, ne10, act_row_size);

    FARF(HIGH, "matmul-%s : src0-vtcm-size %zu act-vtcm-size %zu dst-vtcm-size %zu (%zu)\n", mmctx->type,
         L.src0_bytes, L.act_bytes, L.dst_bytes, vtcm_size);

    FARF(HIGH, "matmul-%s : %ux%ux%ux%u * %ux%ux%ux%u-> %ux%ux%ux%u (0x%p, 0x%p, 0x%p)\n", mmctx->type, src0->ne[0],
         src0->ne[1], src0->ne[2], src0->ne[3], act->ne[0], act->ne[1], act->ne[2], act->ne[3], dst->ne[0],
         dst->ne[1], dst->ne[2], dst->ne[3], src0->data, act->data, dst->data);

    if (octx->ctx->vtcm_size < vtcm_size && !md_compact) {
        FARF(ERROR, "matmul-%s : current VTCM reservation %zu is too small, needed %zu\n", mmctx->type,
             octx->ctx->vtcm_size, vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;
    mmctx->vtcm_act      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act);
    mmctx->vtcm_src0     = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src0);
    mmctx->vtcm_bias     = VTCM_LAYOUT_PTR(uint8_t, base, L.off_bias);
    mmctx->vtcm_dst      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_dst);
    mmctx->vtcm_act_raw  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act_raw);
    if (md_compact) { mmctx->vtcm_act = base; mmctx->vtcm_act_raw = base + hex_round_up(act_row_size, 128); mmctx->vtcm_src0 = mmctx->vtcm_bias = mmctx->vtcm_dst = NULL; }

    mmctx->vtcm_src0_stride = src0_row_size_padded;
    mmctx->vtcm_act_stride  = act_row_size;
    if (kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK || kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW) {
        mmctx->vtcm_act_raw_stride = hex_round_up(ne10 * sizeof(float), QK_Q8_0_TILED * sizeof(float));
    } else if (kparams->kernel_type == HTP_MM_KERNEL_HVX_F16_F16_VTCM) {
        mmctx->vtcm_act_raw_stride = hex_round_up(ne10 * sizeof(float), 128);
    } else {
        mmctx->vtcm_act_raw_stride = 0;
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    if (kparams->m_chunk > 0 && (uint32_t) kparams->m_chunk < act_nrows) {
        for (uint32_t m_start = 0; m_start < act_nrows; m_start += m_chunk) {
            const uint32_t cur_m_rows = MIN(act_nrows - m_start, m_chunk);
            mmctx->cur_m_start = m_start;
            mmctx->cur_m_rows  = cur_m_rows;

            if (need_quant) {
                hvx_mm_transfer_act_dma(octx, kparams, act, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, m_start, cur_m_rows);

                const uint32_t qk = QK_Q8_0_TILED;
                const uint32_t nb = (ne10 + qk - 1) / qk;
                const uint32_t total_nb = cur_m_rows * nb;
                uint32_t quant_tasks;
                work_queue_func_t q_func;
                if (cur_m_rows < octx->n_threads && (kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK || kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW)) {
                    quant_tasks = MIN(total_nb, octx->n_threads);
                    q_func = htp_mm_act_quant_block_func(src0->type);
                    for (uint32_t ith = 0; ith < quant_tasks; ++ith) {
                        uint32_t ib_first = (total_nb * ith) / quant_tasks;
                        uint32_t ib_last  = (total_nb * (ith + 1)) / quant_tasks;
                        mmctx->quant_ib_first[ith] = ib_first;
                        mmctx->quant_ib_last[ith]  = ib_last;
                        mmctx->quant_r[ith]        = ib_first / nb;
                        mmctx->quant_c[ith]        = ib_first % nb;
                    }
                } else {
                    quant_tasks = MIN(cur_m_rows, octx->n_threads);
                    q_func = quant_task_func;
                    mmctx->n_quant_rows_per_thread = (cur_m_rows + quant_tasks - 1) / quant_tasks;
                }
                mmctx->n_quant_tasks = quant_tasks;
                work_queue_run(octx->ctx->work_queue, q_func, mmctx, quant_tasks);
            } else {
                hvx_mm_transfer_act_dma(octx, kparams, act, mmctx->vtcm_act, mmctx->vtcm_act_stride, m_start, cur_m_rows);
            }

            work_queue_run(octx->ctx->work_queue, matmul_job_func, mmctx, octx->n_threads);
        }
    } else {
        mmctx->cur_m_start = 0;
        mmctx->cur_m_rows  = act_nrows;

        uint32_t n_jobs = octx->n_threads;
        struct md_pf_plan * mdp = md_pf_plan_for_op(octx->ctx->pf, octx->op_idx);
        if (mdp) {
            atomic_store_explicit(&octx->ctx->pf->gemv_active, 1, memory_order_release);
            matmul_job_func = md_gemv_consume_q4_0;
            mmctx->md_plan  = mdp;
            n_jobs          = octx->ctx->pf->n_consumers;
            mmctx->md_fastk = (octx->ctx->md_flags & HTP_MD_FASTK) && quant_task_func == quantize_f32_q8_0_tiled_block &&
                              octx->ctx->pf->md_act && mdp->n_k_tiles * MD4_KT_BYTES <= octx->ctx->pf->act_bytes;
            mmctx->md_act   = octx->ctx->pf->md_act;
            if (mmctx->md_fastk) {
                quant_task_func = md_quantize_f32_q8_0_tiled_block;
            }
        }

        const bool md_qf = mdp && need_quant && (octx->ctx->md_f2 & HTP_F2_QFUSE) && n_quant_tasks <= n_jobs;
        if (need_quant && mdp && octx->md_pre) {
            // memdec: producer op folded into this GEMV
            quant_task_func = md_fused_act(octx, mmctx, act->ne[0], quant_task_func);
            mmctx->n_quant_rows_per_thread = (act_nrows + n_quant_tasks - 1) / n_quant_tasks;
            mmctx->n_quant_tasks = n_quant_tasks;
            if (!md_qf) work_queue_run(octx->ctx->work_queue, quant_task_func, mmctx, n_quant_tasks);
        } else if (need_quant) {
            if (mdp && mmctx->md_fastk && quant_task_func == md_quantize_f32_q8_0_tiled_block && act_nrows == 1 && act->type == HTP_TYPE_F32 &&
                md_arena_hi != 0 && md_in_arena(act->data) && !(act->data & 127) && (act->ne[0] % QK_Q8_0_TILED) == 0) {
                // step 3 (a): the op_matmul_nx_impl VA branch for MUL_MAT / MUL_MAT_ADD (sout+add, wo+add, wo, lm_head): the activation row is in the arena, the md4
                // quantizer reads it in place (it only loads its input; the residual src2 is read by the tile epilogue). DMACOH[arena]: md_in_arena checked on the condition above
                mmctx->vtcm_act_raw = (uint8_t *) (uintptr_t) act->data;
                md_d7_cnt[0]++;
            } else {
                hvx_mm_transfer_act_dma(octx, kparams, act, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, 0, act_nrows);
                if (mdp) md_d7_cnt[1]++;
            }
            mmctx->n_quant_rows_per_thread = (act_nrows + n_quant_tasks - 1) / n_quant_tasks;
            mmctx->n_quant_tasks = n_quant_tasks;
            if (!md_qf) work_queue_run(octx->ctx->work_queue, quant_task_func, mmctx, n_quant_tasks);
        } else {
            hvx_mm_transfer_act_dma(octx, kparams, act, mmctx->vtcm_act, mmctx->vtcm_act_stride, 0, act_nrows);
        }

        if (md_qf) {
            md_gemv_run_q(octx, mmctx, quant_task_func, n_quant_tasks, matmul_job_func, n_jobs);
        } else if (mdp) {
            md_gemv_run(octx, mmctx, matmul_job_func, n_jobs);
        } else {
            work_queue_run(octx->ctx->work_queue, matmul_job_func, mmctx, n_jobs);
        }
    }

    return HTP_STATUS_OK;
}

static void hvx_mm_nx_2d(unsigned int nth, unsigned int ith, void * data) {
    struct htp_mm_context * mmctx = data;
    struct htp_ops_context * octx = mmctx->octx;
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_weights = kparams->n_weights;

    const struct htp_tensor * restrict act = octx->src[n_weights];
    const uint32_t act_nrows = act->ne[1] * act->ne[2] * act->ne[3];
    const size_t act_stride  = mmctx->vtcm_act_stride;

    uint8_t * restrict vtcm_src0_ptr = mmctx->vtcm_src0 + mmctx->vtcm_src0_size_per_thread * ith;
    uint8_t * restrict act_data      = mmctx->vtcm_act;

    const uint32_t n_prefetch = kparams->n_prefetch;
    assert(n_prefetch >= 2 && n_prefetch <= HTP_MM_MAX_PREFETCH && (n_prefetch & (n_prefetch - 1)) == 0);
    const uint32_t prefetch_mask = n_prefetch - 1;

    struct htp_thread_trace * tr = &octx->ctx->trace[ith];


    for (uint32_t widx = 0; widx < n_weights; widx++) {
        const struct htp_tensor * restrict src_w = octx->src[widx];
        const struct htp_tensor * restrict dst   = octx->dsts[widx];
        if (!src_w || !dst) continue;
        dma_queue * dma_q = octx->ctx->dma[ith];

        const uint32_t ne00 = src_w->ne[0];
        const uint32_t ne01 = src_w->ne[1];
        uint32_t start_row = 0;
        uint32_t end_row   = ne01;
        if (octx->ctx->mdev.count > 1) {
            const bool can_split = htp_tensor_can_row_partition(dst, sizeof(float));
            const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(ne01, can_split ? 32 : 0, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
            start_row = range.start;
            end_row   = range.start + range.count;
        }

        const uint32_t nrows = end_row - start_row;
        uint32_t src0_nrows_per_thread = fastdiv(nrows + nth - 1, &octx->n_threads_div);
        src0_nrows_per_thread += (src0_nrows_per_thread & 1);

        const uint32_t src0_start_row  = start_row + src0_nrows_per_thread * ith;
        const uint32_t src0_end_row    = MIN(src0_start_row + src0_nrows_per_thread, end_row);
        const uint32_t src0_end_row_x2 = src0_start_row + ((src0_end_row - src0_start_row) & ~1U);
        if (src0_start_row >= src0_end_row) continue;

        const size_t dst_row_size  = dst->nb[1];
        const size_t src0_row_size = src_w->nb[1];
        const size_t src0_stride   = hex_round_up(src0_row_size, 128);

        const dma_addr_t src0_row = src_w->data;

        for (uint32_t ir0 = src0_start_row; ir0 < src0_end_row_x2; ir0 += 2) {
            const int is0 = (ir0 - src0_start_row);
            if (is0 >= (int)n_prefetch) break;
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + ir0 * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 2);
        }

        for (uint32_t ir0 = src0_start_row; ir0 < src0_end_row_x2; ir0 += 2) {
            const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;
            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
            uint32_t ir1 = 0;
            for (; ir1 + 1 < act_nrows; ir1 += 2) {
                const uint8_t * restrict act_col0 = (const uint8_t *) (act_data + (ir1+0) * act_stride);
                const uint8_t * restrict act_col1 = (const uint8_t *) (act_data + (ir1+1) * act_stride);
                float * restrict dst_row0 = (float *) (dst->data + ((ir1+0) * dst_row_size));
                float * restrict dst_row1 = (float *) (dst->data + ((ir1+1) * dst_row_size));
                mmctx->vec_dot_2x2(ne00, &dst_row0[ir0], &dst_row1[ir0], ss0, ss0 + src0_stride, act_col0, act_col1);
            }
            for (; ir1 < act_nrows; ++ir1) {
                const uint8_t * restrict act_col = (const uint8_t *) (act_data + ir1 * act_stride);
                float * restrict dst_row = (float *) (dst->data + (ir1 * dst_row_size));
                mmctx->vec_dot_2x1(ne00, &dst_row[ir0], ss0, ss0 + src0_stride, act_col);
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);

            const int pr0 = (ir0 + n_prefetch);
            const int is0 = (pr0 - src0_start_row) & prefetch_mask;
            if (pr0 < src0_end_row_x2) {
                dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + pr0 * src0_row_size),
                               src0_stride, src0_row_size, src0_row_size, 2);
            }
        }

        if (src0_end_row != src0_end_row_x2) {
            uint32_t ir0 = src0_end_row_x2;
            const int is0 = (ir0 - src0_start_row) & prefetch_mask;
            dma_queue_push(dma_q, dma_make_data(vtcm_src0_ptr + is0 * src0_stride, src0_row + ir0 * src0_row_size),
                           src0_stride, src0_row_size, src0_row_size, 1);
            const uint8_t * ss0 = (void *) dma_queue_pop(dma_q).dst;
            htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
            for (uint32_t ir1 = 0; ir1 < act_nrows; ++ir1) {
                const uint8_t * restrict act_col = (const uint8_t *) (act_data + ir1 * act_stride);
                float * restrict dst_row = (float *) (dst->data + (ir1 * dst_row_size));
                mmctx->vec_dot_1x1(ne00, &dst_row[ir0], ss0, act_col);
            }
            htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_COMP, ir0);
        }
    }
}

#define DEQUANTIZE_WORKER_LOOP_IMPL(SUFFIX)                                                     \
static void dequantize_tiled_worker_loop_##SUFFIX(unsigned int n, unsigned int i, void *data) { \
    tiled_dequantize_state_t *state = (tiled_dequantize_state_t *)data;                         \
    struct htp_thread_trace * tr = &state->traces[i];                                           \
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_W_DEQUANT, i);                                  \
    md_diag(MD_DS_DQ_START, i, state->n_tasks, state->n_tot_tiles);                             \
    for (unsigned int task_id = i; task_id < (unsigned int)state->n_tasks; task_id += n) {      \
        int start = task_id * state->n_tiles_per_task;                                          \
        int end   = hex_smin(start + state->n_tiles_per_task, state->n_tot_tiles);              \
        md_diag(MD_DS_DQ_TASK, task_id, start, end);                                            \
        dequantize_tiled_weight_to_fp16_task_##SUFFIX(state, start, end);                       \
    }                                                                                           \
    md_diag(MD_DS_DQ_DONE, i, 0, 0);                                                            \
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_W_DEQUANT, i);                                   \
}

DEQUANTIZE_WORKER_LOOP_IMPL(q4_0)
DEQUANTIZE_WORKER_LOOP_IMPL(q4_0s)   // memdec (MDSPLIT)
DEQUANTIZE_WORKER_LOOP_IMPL(q4_1)
DEQUANTIZE_WORKER_LOOP_IMPL(iq4_nl)
DEQUANTIZE_WORKER_LOOP_IMPL(mxfp4)
DEQUANTIZE_WORKER_LOOP_IMPL(q8_0)
DEQUANTIZE_WORKER_LOOP_IMPL(q6_k)
DEQUANTIZE_WORKER_LOOP_IMPL(q5_k)
DEQUANTIZE_WORKER_LOOP_IMPL(q3_k)
DEQUANTIZE_WORKER_LOOP_IMPL(q2_k)

static void convert_f16_worker_loop(unsigned int n, unsigned int i, void *data) {
    tiled_dequantize_state_t *state = (tiled_dequantize_state_t *)data;
    struct htp_thread_trace * tr = &state->traces[i];
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_W_DEQUANT, i);
    for (unsigned int task_id = i; task_id < (unsigned int)state->n_tasks; task_id += n) {
        int start = task_id * state->n_tiles_per_task;
        int end   = hex_smin(start + state->n_tiles_per_task, state->n_tot_tiles);
        convert_f16_weight_to_fp16_tiles_task(state, start, end);
    }
    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_W_DEQUANT, i);
}

static void quantize_f32_worker_loop(unsigned int n, unsigned int i, void *data) {
    tiled_dequantize_state_t *state = (tiled_dequantize_state_t *)data;

    struct htp_thread_trace * tr = &state->traces[i];
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_QUANT, i);

    for (unsigned int task_id = i; task_id < (unsigned int)state->n_tasks; task_id += n) {
        int start = task_id * state->n_tiles_per_task;
        int end   = hex_smin(start + state->n_tiles_per_task, state->n_tot_tiles);
        quantize_f32_weight_to_fp16_tiles_task(state, start, end);
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_QUANT, i);
}

static void transfer_output_chunk_worker_fn(unsigned int n, unsigned int i, void *data) {
    output_transfer_task_state_t *st = (output_transfer_task_state_t *) data;

    struct htp_thread_trace * tr = &st->traces[i];

    int start_chunk_idx = i * st->n_chunks_per_task;
    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, start_chunk_idx);

    for (unsigned int task_id = i; task_id < (unsigned int)st->n_tasks; task_id += n) {
        int    chunk_idx  = task_id * st->n_chunks_per_task;
        size_t chunk_size = hex_smin(st->n_tot_chunks - chunk_idx, st->n_chunks_per_task);

        float        *dst      = st->dst      + chunk_idx * st->dst_stride;
        const float  *src2     = st->src2     ? (st->src2     + chunk_idx * st->src2_stride) : NULL;
        transfer_output_chunk_fp16_to_fp32(dst, src2, st->vtcm_src, chunk_idx, chunk_size, st->n_cols, st->dst_stride, st->src2_stride, st->dst_cols);
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, start_chunk_idx);
}

typedef struct {
    struct htp_context            * ctx;
    struct htp_thread_trace       * traces;
    __fp16                        * dst;
    dma_addr_t                      act_dma_addr;
    float                         * vtcm_f32_act;
    uint32_t                        n_tasks;
    uint32_t                        n_tot_chunks;
    uint32_t                        n_chunks_per_task;
    uint32_t                        k_block;
    uint32_t                        k_stride;
    uint32_t                        k_valid;
    size_t                          vtcm_f32_act_bytes_per_thread;
    uint32_t                        dma_step_rows;
    uint32_t                        dma_step_rows_shift;
    uint32_t                        act_elem_size;  // 4=F32 src1, 2=F16 src1
} activation_transfer_task_state_t;

typedef struct {
    struct htp_context            * ctx;
    struct htp_thread_trace       * traces;
    __fp16                        * dst;
    dma_addr_t                      act_dma_addr;
    float                         * vtcm_f32_act;
    uint32_t                        n_rows;
    uint32_t                        k_block;
    uint32_t                        k_stride;
    uint32_t                        k_valid;
    uint32_t                        n_col_chunks;
    struct fastdiv_values           n_threads_div;
    size_t                          vtcm_f32_act_bytes;
    uint32_t                        dma_step_rows;
    uint32_t                        dma_step_rows_shift;
} activation_transfer_col_chunk_state_t;

static void transfer_activation_chunk_fp32_to_fp16_dma_pipelined_col_chunk(
        dma_queue *dma_q,
        __fp16 *restrict vtcm_dst,
        dma_addr_t act_dma_addr,
        uint32_t n_rows,
        uint32_t k_block,
        uint32_t k_stride,
        uint32_t k_chunk_valid,
        uint32_t c_first,
        uint32_t c_len,
        float *thread_f32_act,
        struct htp_thread_trace *tr,
        uint32_t dma_step_rows,
        uint32_t dma_step_rows_shift) {

    const uint32_t R = dma_step_rows;
    const uint32_t n_rows_padded = hex_align_up(n_rows, HTP_MM_HMX_TILE_N_ROWS);

    const uint32_t n_steps = n_rows_padded >> dma_step_rows_shift;

    // Push step 0
    if (n_steps > 0 && n_rows > 0) {
        uint32_t nrows_to_fetch = hex_smin(n_rows, R);
        dma_queue_push(dma_q, dma_make_data(thread_f32_act, act_dma_addr + (size_t) c_first * sizeof(float)),
                       c_len * sizeof(float), k_stride * sizeof(float), k_chunk_valid * sizeof(float), nrows_to_fetch);
    }
    // Push step 1
    if (n_steps > 1) {
        uint32_t next_r = R * 1;
        if (next_r < n_rows) {
            uint32_t nrows_to_fetch = hex_smin(n_rows - next_r, R);
            float *next_buf = thread_f32_act + 1 * R * c_len;
            dma_queue_push(dma_q, dma_make_data(next_buf, act_dma_addr + ((size_t) next_r * k_stride + c_first) * sizeof(float)),
                           c_len * sizeof(float), k_stride * sizeof(float), k_chunk_valid * sizeof(float), nrows_to_fetch);
        }
    }
    for (uint32_t s = 0; s < n_steps; ++s) {
        uint32_t r = s << dma_step_rows_shift;
        float *curr_buf = thread_f32_act;

        if (r < n_rows) {
            curr_buf = (float *) dma_queue_pop(dma_q).dst;
        }

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, r);
        for (uint32_t p = 0; p < (R >> 1); ++p) {
            uint32_t row_idx = r + (p << 1);
            float *pair_buf = curr_buf + (p << 1) * c_len;
            bool r0_valid = ((row_idx + 0) < n_rows);
            bool r1_valid = ((row_idx + 1) < n_rows);

            transfer_activation_row_pair_fp32_to_fp16_col_chunk(
                vtcm_dst, pair_buf, pair_buf + c_len, row_idx, k_block, c_first, c_len, k_chunk_valid, r0_valid, r1_valid
            );
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, r);

        // Push step s + 2
        uint32_t next_s = s + 2;
        uint32_t next_r = next_s << dma_step_rows_shift;
        if (next_r < n_rows) {
            uint32_t nrows_to_fetch = hex_smin(n_rows - next_r, R);
            dma_queue_push(dma_q, dma_make_data(curr_buf, act_dma_addr + ((size_t) next_r * k_stride + c_first) * sizeof(float)),
                           c_len * sizeof(float), k_stride * sizeof(float), k_chunk_valid * sizeof(float), nrows_to_fetch);
        }
    }
}

static void transfer_activation_chunk_col_chunk_worker_fn(unsigned int n, unsigned int i, void *data) {
    activation_transfer_col_chunk_state_t *st = (activation_transfer_col_chunk_state_t *) data;
    struct htp_thread_trace * tr = &st->traces[i];

    uint32_t n_blocks = st->k_block / 32;
    uint32_t b_first = fastdiv(n_blocks * i, &st->n_threads_div);
    uint32_t b_last  = fastdiv(n_blocks * (i + 1), &st->n_threads_div);
    uint32_t c_first = b_first * 32;
    uint32_t c_last = b_last * 32;
    uint32_t c_len = c_last - c_first;

    if (c_len == 0) {
        return;
    }

    uint32_t k_chunk_valid = 0;
    if (st->k_valid > c_first) {
        k_chunk_valid = hex_smin(st->k_valid, c_last) - c_first;
    }

    __fp16 *dst = st->dst;

    size_t thread_scratch_bytes = hex_align_down(fastdiv(st->vtcm_f32_act_bytes, &st->n_threads_div), 128);
    float *thread_f32_act = (float *)((char *)st->vtcm_f32_act + i * thread_scratch_bytes);

    transfer_activation_chunk_fp32_to_fp16_dma_pipelined_col_chunk(
        st->ctx->dma[i], dst, st->act_dma_addr, st->n_rows, st->k_block, st->k_stride, k_chunk_valid,
        c_first, c_len, thread_f32_act, tr, st->dma_step_rows, st->dma_step_rows_shift
    );
}

static void transfer_activation_chunk_to_fp16_dma_pipelined(
        dma_queue *dma_q,
        __fp16 *restrict vtcm_dst,
        dma_addr_t act_dma_addr,
        uint32_t n_rows,
        uint32_t k_block,
        uint32_t k_stride,
        uint32_t k_valid,
        uint8_t *thread_act,
        uint32_t act_elem_size,
        struct htp_thread_trace *tr,
        uint32_t dma_step_rows,
        uint32_t dma_step_rows_shift) {

    const uint32_t R = dma_step_rows;
    const uint32_t n_rows_padded = hex_align_up(n_rows, HTP_MM_HMX_TILE_N_ROWS);

    const uint32_t n_steps = n_rows_padded >> dma_step_rows_shift;

    const bool act_is_f16 = (act_elem_size == sizeof(__fp16));
    const size_t row_bytes = (size_t) k_block * act_elem_size;  // staging row (DMA dst stride)
    const size_t src_row_bytes = (size_t) k_stride * act_elem_size;  // DDR row (DMA src stride)
    const size_t width_bytes = (size_t) k_valid * act_elem_size;

    // Push step 0
    if (n_steps > 0 && n_rows > 0) {
        uint32_t nrows_to_fetch = hex_smin(n_rows, R);
        dma_queue_push(dma_q, dma_make_data(thread_act, act_dma_addr),
                       row_bytes, src_row_bytes, width_bytes, nrows_to_fetch);
    }
    // Push step 1 (if valid)
    if (n_steps > 1) {
        uint32_t next_r = R * 1;
        if (next_r < n_rows) {
            uint32_t nrows_to_fetch = hex_smin(n_rows - next_r, R);
            uint8_t *next_buf = thread_act + 1 * R * row_bytes;
            dma_queue_push(dma_q, dma_make_data(next_buf, act_dma_addr + (size_t) next_r * src_row_bytes),
                           row_bytes, src_row_bytes, width_bytes, nrows_to_fetch);
        }
    }
    for (uint32_t s = 0; s < n_steps; ++s) {
        uint32_t r = s << dma_step_rows_shift;
        uint8_t *curr_buf = thread_act;

        if (r < n_rows) {
            curr_buf = (uint8_t *) dma_queue_pop(dma_q).dst;
        }

        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, r);
        // Two copies of the pair loop so the type is resolved once per step and the
        // row-pair kernels stay direct (inlinable) calls.
        if (act_is_f16) {
            for (uint32_t p = 0; p < (R >> 1); ++p) {
                uint32_t row_idx = r + (p << 1);
                const __fp16 *pair_buf = (const __fp16 *) (curr_buf + (p << 1) * row_bytes);
                bool r0_valid = ((row_idx + 0) < n_rows);
                bool r1_valid = ((row_idx + 1) < n_rows);

                transfer_activation_row_pair_f16_to_f16(vtcm_dst, pair_buf, pair_buf + k_block, row_idx, k_block, k_valid, r0_valid, r1_valid);
            }
        } else {
            for (uint32_t p = 0; p < (R >> 1); ++p) {
                uint32_t row_idx = r + (p << 1);
                const float *pair_buf = (const float *) (curr_buf + (p << 1) * row_bytes);
                bool r0_valid = ((row_idx + 0) < n_rows);
                bool r1_valid = ((row_idx + 1) < n_rows);

                transfer_activation_row_pair_fp32_to_fp16(vtcm_dst, pair_buf, pair_buf + k_block, row_idx, k_block, k_valid, r0_valid, r1_valid);
            }
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, r);

        // Push step s + 2
        uint32_t next_s = s + 2;
        uint32_t next_r = next_s << dma_step_rows_shift;
        if (next_r < n_rows) {
            uint32_t nrows_to_fetch = hex_smin(n_rows - next_r, R);
            dma_queue_push(dma_q, dma_make_data(curr_buf, act_dma_addr + (size_t) next_r * src_row_bytes),
                           row_bytes, src_row_bytes, width_bytes, nrows_to_fetch);
        }
    }
}

static void transfer_activation_chunk_worker_fn(unsigned int n, unsigned int i, void *data) {
    activation_transfer_task_state_t *st = (activation_transfer_task_state_t *) data;

    struct htp_thread_trace * tr = &st->traces[i];

    for (unsigned int task_id = i; task_id < (unsigned int)st->n_tasks; task_id += n) {
        int    chunk_idx  = task_id * st->n_chunks_per_task;
        size_t chunk_size = hex_smin(st->n_tot_chunks - chunk_idx, st->n_chunks_per_task);

        __fp16      *dst = st->dst + chunk_idx * st->k_block;
        const dma_addr_t act_dma_addr = st->act_dma_addr + (size_t) chunk_idx * st->k_stride * st->act_elem_size;

        uint8_t *thread_act = (uint8_t *) st->vtcm_f32_act + i * st->vtcm_f32_act_bytes_per_thread;
        transfer_activation_chunk_to_fp16_dma_pipelined(
            st->ctx->dma[i], dst, act_dma_addr, chunk_size, st->k_block, st->k_stride, st->k_valid, thread_act, st->act_elem_size, tr, st->dma_step_rows, st->dma_step_rows_shift
        );
    }
}

typedef struct {
    struct htp_thread_trace       * traces;
    const struct mmid_row_mapping * matrix_rows;
    __fp16                        * dst;
    const float                   * src;
    uint32_t                        n_tasks;
    uint32_t                        n_tot_chunks;
    uint32_t                        n_chunks_per_task;
    uint32_t                        k_block;
    uint32_t                        cur_a;
    uint32_t                        mapping_stride;
    uint32_t                        ne11;
    struct fastdiv_values           ne11_div;
    size_t                          nb11;
    size_t                          nb12;
    uint32_t                        start_row;
    uint32_t                        cne1;
    uint32_t                        k_valid;
} activation_transfer_gathered_task_state_t;

typedef struct {
    struct htp_thread_trace       * traces;
    const struct mmid_row_mapping * matrix_rows;
    const __fp16                  * vtcm_src;
    float                         * dst;
    uint32_t                        n_tasks;
    uint32_t                        n_tot_chunks;
    uint32_t                        n_chunks_per_task;
    uint32_t                        n_cols;
    uint32_t                        cur_a;
    uint32_t                        mapping_stride;
    size_t                          dst_nb1;
    size_t                          dst_nb2;
    uint32_t                        start_row;
    uint32_t                        cne1;
} output_transfer_scattered_task_state_t;

static void transfer_activation_chunk_gathered_worker_fn(unsigned int n, unsigned int i, void *data) {
    activation_transfer_gathered_task_state_t *st = data;
    struct htp_thread_trace * tr = &st->traces[i];
    int chunk_idx      = i;
    int chunk_size     = st->n_chunks_per_task;
    int vtcm_start_row = chunk_idx * chunk_size;
    int start_row      = st->start_row + vtcm_start_row;
    int n_rows         = hex_smin(st->cne1 - start_row, chunk_size);
    if (n_rows > 0) {
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, chunk_idx);
        transfer_activation_chunk_fp32_to_fp16_gathered(
            st->dst, st->src, start_row, vtcm_start_row, n_rows, st->k_block,
            st->matrix_rows, st->cur_a, st->mapping_stride,
            st->ne11, &st->ne11_div, st->nb11, st->nb12, st->cne1, st->k_valid);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, chunk_idx);
    }
}

static void transfer_activation_chunk_gathered_worker_flat_fn(unsigned int n, unsigned int i, void *data) {
    activation_transfer_gathered_task_state_t *st = data;
    struct htp_thread_trace * tr = &st->traces[i];
    int chunk_idx = i;
    int chunk_size = st->n_chunks_per_task;
    int vtcm_start_row = chunk_idx * chunk_size;
    int start_row = st->start_row + vtcm_start_row;
    int n_rows = hex_smin(st->cne1 - start_row, chunk_size);
    if (n_rows > 0) {
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_A_PREP, chunk_idx);
        transfer_activation_chunk_fp32_to_fp16_gathered_flat(
            st->dst, st->src, start_row, vtcm_start_row, n_rows, st->k_block,
            st->matrix_rows, st->cur_a, st->mapping_stride,
            st->nb12, st->cne1, st->k_valid);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_A_PREP, chunk_idx);
    }
}

static void transfer_output_chunk_scattered_worker_fn(unsigned int n, unsigned int i, void *data) {
    output_transfer_scattered_task_state_t *st = data;
    struct htp_thread_trace * tr = &st->traces[i];
    int chunk_idx = i;
    int chunk_size = st->n_chunks_per_task;
    int vtcm_start_row = chunk_idx * chunk_size;
    int start_row = st->start_row + vtcm_start_row;
    int n_rows = hex_smin(st->cne1 - start_row, chunk_size);
    if (n_rows > 0) {
        htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, chunk_idx);
        transfer_output_chunk_fp16_to_fp32_scattered(
            st->dst, st->vtcm_src, start_row, vtcm_start_row, n_rows, st->n_cols,
            st->matrix_rows, st->cur_a, st->mapping_stride,
            st->dst_nb1, st->dst_nb2, st->cne1);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, chunk_idx);
    }
}

// --- HMX Dispatchers & Entry Points ---

static void dequantize_tiled_weight_chunk_to_fp16_tiles(
        struct htp_context *ctx, __fp16 *vtcm_dst,
        const void *weight_src_ddr,
        int n_cols, int k_block,
        size_t row_stride, int weight_type,
        int n_k_tiles, struct fastdiv_values n_k_tiles_div,
        worker_callback_t dequant_worker_fn, int n_threads) {

    assert(k_block % HTP_MM_HMX_TILE_N_COLS == 0);

    size_t n_col_tiles = hmx_ceil_div(n_cols, HTP_MM_HMX_TILE_N_COLS);
    size_t n_tot_tiles = n_col_tiles * n_k_tiles;

    size_t n_tiles_per_task = (n_threads == 1) ? n_tot_tiles : hmx_ceil_div(n_tot_tiles, n_threads);

    tiled_dequantize_state_t state;
    state.n_tasks          = (n_tot_tiles + n_tiles_per_task - 1) / n_tiles_per_task;
    state.n_tot_tiles      = n_tot_tiles;
    state.n_tiles_per_task = n_tiles_per_task;
    state.dst              = vtcm_dst;
    state.src              = (const uint8_t *)weight_src_ddr;
    state.n_cols           = n_cols;
    state.k_block          = k_block;
    state.row_stride       = row_stride;
    state.weight_type      = weight_type;
    state.n_k_tiles        = n_k_tiles;
    state.n_k_tiles_div    = n_k_tiles_div;
    state.traces           = ctx->trace;
    state.ctx              = ctx;

    state.tile_size = htp_mm_get_weight_tile_size(weight_type);
    state.aligned_tile_size = htp_mm_get_weight_aligned_tile_size(weight_type);

    if (state.n_tasks == 1 || n_threads == 1) {
        dequant_worker_fn(1, 0, &state);
    } else {
        int n_tasks = hex_smin((int) state.n_tasks, n_threads);
        worker_pool_run_func(ctx->worker_pool, dequant_worker_fn, &state, n_tasks);
    }
}

typedef struct {
    struct htp_context      * ctx;
    struct htp_thread_trace * traces;
    float                   * dst;
    const __fp16            * vtcm_src;
    const float             * src2;
    uint32_t                  n_rows;
    uint32_t                  n_cols;
    uint32_t                  dst_stride;
    uint32_t                  src2_stride;
    uint32_t                  dst_cols;
    struct fastdiv_values     n_threads_div;
} output_transfer_col_chunk_state_t;

static void transfer_output_chunk_col_chunk_worker_fn(unsigned int n, unsigned int i, void *data) {
    (void) n;
    output_transfer_col_chunk_state_t *st = (output_transfer_col_chunk_state_t *) data;
    struct htp_thread_trace * tr = &st->traces[i];

    // Round up: the last block is partial when N is not 32-aligned. Its pad
    // columns are dropped by the dst_cols clamp inside the store.
    uint32_t n_blocks = hmx_ceil_div(st->n_cols, 32);
    uint32_t b_first  = fastdiv(n_blocks * i, &st->n_threads_div);
    uint32_t b_last   = fastdiv(n_blocks * (i + 1), &st->n_threads_div);
    uint32_t c_first  = b_first * 32;
    uint32_t c_last   = b_last * 32;
    uint32_t c_len    = c_last - c_first;

    if (c_len == 0) return;

    htp_trace_event_start(tr, HTP_TRACE_EVT_HVX_O_PROC, c_first);

    const __fp16 *vtcm_src = st->vtcm_src + b_first * HTP_MM_HMX_TILE_N_ELMS;
    const float *src2      = st->src2 ? (st->src2 + c_first) : NULL;
    float *dst             = st->dst + c_first;

    int chunk_dst_cols = (int)st->dst_cols - (int)c_first;
    if (chunk_dst_cols > 0) {
        transfer_output_chunk_fp16_to_fp32_col_chunk(
            dst, src2, vtcm_src, 0, st->n_rows, c_len, st->n_cols,
            st->dst_stride, st->src2_stride, (uint32_t)chunk_dst_cols
        );
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_HVX_O_PROC, c_first);
}

static void transfer_output_chunk_threaded(struct htp_context *ctx, float *dst, const float *src2, const __fp16 *vtcm_src,
                                              int n_rows, int n_cols, int dst_stride, uint32_t src2_stride, int dst_cols, int n_threads) {
    if (n_rows <= 0) return;

    uint32_t n_blocks = hmx_ceil_div((uint32_t) n_cols, 32);
    if (n_threads > 1 && n_blocks >= (uint32_t)n_threads) {
        struct fastdiv_values n_threads_div = (n_threads == (int)ctx->n_threads) ? ctx->n_threads_div : init_fastdiv_values(n_threads);
        output_transfer_col_chunk_state_t col_state;
        col_state.dst = dst;
        col_state.src2 = src2;
        col_state.vtcm_src = vtcm_src;
        col_state.n_rows = (uint32_t)n_rows;
        col_state.n_cols = (uint32_t)n_cols;
        col_state.dst_stride = (uint32_t)dst_stride;
        col_state.src2_stride = src2_stride;
        col_state.dst_cols = (uint32_t)dst_cols;
        col_state.n_threads_div = n_threads_div;
        col_state.traces = ctx->trace;
        col_state.ctx = ctx;

        worker_pool_run_func(ctx->worker_pool, transfer_output_chunk_col_chunk_worker_fn, &col_state, n_threads);
        return;
    }

    size_t n_tot_chunks      = n_rows;
    size_t n_chunks_per_task = (n_threads == 1) ? n_tot_chunks : hmx_ceil_div(n_rows, n_threads);
    n_chunks_per_task        = hex_align_up(n_chunks_per_task, 2);

    int actual_threads = hmx_ceil_div(n_rows, n_chunks_per_task);

    output_transfer_task_state_t state;
    state.n_tasks           = actual_threads;
    state.n_tot_chunks      = n_tot_chunks;
    state.n_chunks_per_task = n_chunks_per_task;
    state.dst               = dst;
    state.src2              = src2;
    state.vtcm_src          = vtcm_src;
    state.n_cols            = n_cols;
    state.dst_stride        = dst_stride;
    state.src2_stride       = src2_stride;
    state.dst_cols          = dst_cols;
    state.traces            = ctx->trace;

    if (actual_threads <= 1) {
        transfer_output_chunk_worker_fn(1, 0, &state);
    } else {
        worker_pool_run_func(ctx->worker_pool, transfer_output_chunk_worker_fn, &state, actual_threads);
    }
}

struct activation_transfer_params {
    struct htp_context *          ctx;
    __fp16 *                      dst;
    dma_addr_t                    act_dma_addr;
    int                           n_rows;
    int                           k_block;
    int                           k_stride;
    int                           n_threads;
    const struct fastdiv_values * act_threads_div;
    const struct fastdiv_values * k_div;
    int                           k_valid;
    float *                       vtcm_f32_act;
    size_t                        vtcm_f32_act_bytes;
    uint32_t                      act_elem_size;  // 4=F32 src1, 2=F16 src1
};

static void transfer_activation_chunk_threaded(const struct activation_transfer_params * params) {
    struct htp_context *          ctx                = params->ctx;
    __fp16 *                      dst                = params->dst;
    const dma_addr_t              act_dma_addr       = params->act_dma_addr;
    int                           n_rows             = params->n_rows;
    int                           k_block            = params->k_block;
    int                           k_stride           = params->k_stride;
    int                           n_threads          = params->n_threads;
    const struct fastdiv_values * act_threads_div    = params->act_threads_div;
    const struct fastdiv_values * k_div              = params->k_div;
    int                           k_valid            = params->k_valid;
    float *                       vtcm_f32_act       = params->vtcm_f32_act;
    size_t                        vtcm_f32_act_bytes = params->vtcm_f32_act_bytes;
    // element size of the activation rows (4 = F32, 2 = F16).
    const uint32_t                act_elem_size      = params->act_elem_size ? params->act_elem_size : (uint32_t) sizeof(float);

    if (n_rows <= 0) {
        return;
    }

    const size_t n_tasks = (n_rows + 31) >> 5;
    if (act_elem_size == sizeof(float) && n_threads > 1 && k_block > 32 && n_tasks < (size_t) n_threads) {
        // Calculate step rows parameters for column-chunked dma pipelining
        uint32_t dma_step_rows = 2;
        uint32_t dma_step_rows_shift = 1;
        if (vtcm_f32_act_bytes > 0) {
            size_t thread_scratch_bytes = hex_align_down(fastdiv(vtcm_f32_act_bytes, act_threads_div), 128);
            size_t thread_scratch_elements = thread_scratch_bytes / sizeof(float);
            size_t dma_step_rows_max = fastdiv(thread_scratch_elements / 2, k_div);
            if (dma_step_rows_max >= 4) {
                dma_step_rows = 4;
                dma_step_rows_shift = 2;
            }
        }

        activation_transfer_col_chunk_state_t col_state;
        col_state.dst = dst;
        col_state.act_dma_addr = act_dma_addr;
        col_state.n_rows = n_rows;
        col_state.k_block = k_block;
        col_state.k_stride = k_stride;
        col_state.k_valid = k_valid;
        col_state.n_col_chunks = n_threads;
        col_state.n_threads_div = *act_threads_div;
        col_state.vtcm_f32_act = vtcm_f32_act;
        col_state.vtcm_f32_act_bytes = vtcm_f32_act_bytes;
        col_state.traces = ctx->trace;
        col_state.ctx = ctx;
        col_state.dma_step_rows = dma_step_rows;
        col_state.dma_step_rows_shift = dma_step_rows_shift;

        worker_pool_run_func(ctx->worker_pool, transfer_activation_chunk_col_chunk_worker_fn, &col_state, n_threads);
        return;
    }

    assert(k_block % HTP_MM_HMX_TILE_N_COLS == 0 && k_stride % HTP_MM_HMX_TILE_N_COLS == 0);

    size_t n_tot_chunks      = n_rows;
    size_t n_chunks_per_task = (n_threads == 1) ? n_tot_chunks : 32;  // must be multiple of 32 to ensure correct destination address

    activation_transfer_task_state_t state;
    state.n_tasks            = (n_threads == 1) ? 1 : hmx_ceil_div(n_tot_chunks, 32);
    state.n_tot_chunks       = n_tot_chunks;
    state.n_chunks_per_task  = n_chunks_per_task;
    state.dst                = dst;
    state.act_dma_addr       = act_dma_addr;
    state.k_block            = k_block;
    state.k_stride           = k_stride;
    state.k_valid            = k_valid;
    state.traces             = ctx->trace;
    state.ctx                = ctx;
    state.vtcm_f32_act       = vtcm_f32_act;
    state.act_elem_size = act_elem_size;

    state.vtcm_f32_act_bytes_per_thread = hex_align_down(fastdiv(vtcm_f32_act_bytes, act_threads_div), 128);

    uint32_t dma_step_rows = 2;
    uint32_t dma_step_rows_shift = 1;
    if (state.vtcm_f32_act_bytes_per_thread > 0) {
        size_t thread_scratch_elements = state.vtcm_f32_act_bytes_per_thread / sizeof(float);
        size_t dma_step_rows_max = fastdiv(thread_scratch_elements / 2, k_div);
        if (dma_step_rows_max >= 4) {
            dma_step_rows = 4;
            dma_step_rows_shift = 2;
        }
    }
    state.dma_step_rows      = dma_step_rows;
    state.dma_step_rows_shift = dma_step_rows_shift;

    int active_threads = hex_smin(n_threads, (int)state.n_tasks);
    if (state.n_tasks == 1 || n_threads == 1) {
        transfer_activation_chunk_worker_fn(1, 0, &state);
    } else {
        worker_pool_run_func(ctx->worker_pool, transfer_activation_chunk_worker_fn, &state, active_threads);
    }
}
// --- Async HMX matmul job (for pipeline overlap) ---

typedef struct {
    __fp16 *       output;
    const __fp16 * activation;
    const __fp16 * weight;
    const __fp16 * scales;
    uint32_t       n_row_tiles;
    uint32_t       n_col_tiles;
    uint32_t       n_dot_tiles;
} hmx_matmul_job_t;

static void hmx_matmul_worker_fn(void * data) {
    hmx_matmul_job_t * job = (hmx_matmul_job_t *) data;
    FARF(HIGH, "hmx-mm-job: n_row_tiles %u n_col_tiles %u n_dot_tiles %u", job->n_row_tiles, job->n_col_tiles, job->n_dot_tiles);
    core_dot_chunk_fp16(job->output, job->activation, job->weight, job->scales, job->n_row_tiles, job->n_col_tiles, job->n_dot_tiles);
}

static inline void hmx_matmul_job_init(hmx_matmul_job_t * job,
                                       __fp16 *           output,
                                       const __fp16 *     activation,
                                       const __fp16 *     weight,
                                       const __fp16 *     scales,
                                       uint32_t           n_row_tiles,
                                       uint32_t           n_col_tiles,
                                       uint32_t           n_dot_tiles) {
    job->output      = output;
    job->activation  = activation;
    job->weight      = weight;
    job->scales      = scales;
    job->n_row_tiles = n_row_tiles;
    job->n_col_tiles = n_col_tiles;
    job->n_dot_tiles = n_dot_tiles;
}

// memdec (MDSPLIT): HMX weight chunk DMA. 640-B layout: one 2-D descriptor of (n_ct x n_k) 576-B tiles into 640-B
// slots; split layout (snk = n_k): one 2-D descriptor of n_ct contiguous tile-rows into the same n_k x 640-B ct-row slots
static inline bool md_hmx_wpush(uint32_t snk, dma_queue * q, dma_data d, size_t dst_stride, size_t src_stride, size_t width, size_t height) {
    if (snk) return dma_queue_push(q, d, dst_stride * snk, src_stride * snk, width * snk, height / snk);
    return dma_queue_push(q, d, dst_stride, src_stride, width, height);
}

static int hmx_mm_2d_f32(struct htp_context *ctx,
                                  dma_queue *weight_dma,
                                  float *restrict dst,
                                  dma_addr_t src2_addr,
                                  size_t src2_bytes,
                                  dma_addr_t act_dma_addr,
                                  dma_addr_t weight,
                                  int m, int k, int n,
                                  int act_stride,
                                  uint32_t act_elem_size,  // 4=F32 src1, 2=F16 src1
                                  int weight_stride,
                                  int weight_type,
                                  int k_valid,
                                  int dst_stride,
                                  uint32_t src2_stride,
                                  int dst_cols,
                                  int m_chunk,
                                  int n_chunk,
                                  int pipeline,
                                  int n_threads,
                                  int act_threads,
                                  const struct fastdiv_values * act_threads_div,
                                  const struct fastdiv_values * k_div,
                                  int tile_size,
                                  int aligned_tile_size,
                                  int vtcm_size) {
    struct htp_thread_trace * tr = &ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    // Quantized weights are repacked and padded to 32, so we it has to be 32-aligned.
    // Only F16/F32 weights can be non-32-aligned, they will be padded in the following kernel.
    const bool wtype_is_quant = (weight_type != HTP_TYPE_F16 && weight_type != HTP_TYPE_F32);
    if (k % 32 != 0 || (wtype_is_quant && n % 32 != 0)) {
        return -1;
    }
    if (!hex_is_aligned(dst, VLEN) || (act_dma_addr & (VLEN - 1)) != 0) { return -1; }

    size_t row_stride = htp_mm_get_tiled_row_stride(weight_type, k);
    if (row_stride == 0) {
        return -1;
    }

    worker_callback_t dequant_worker_fn = NULL;
    switch (weight_type) {
        case HTP_TYPE_Q4_0:   dequant_worker_fn = dequantize_tiled_worker_loop_q4_0; break;
        case HTP_TYPE_IQ4_NL: dequant_worker_fn = dequantize_tiled_worker_loop_iq4_nl; break;
        case HTP_TYPE_Q4_1:
        case HTP_TYPE_Q4_K:   dequant_worker_fn = dequantize_tiled_worker_loop_q4_1; break;
        case HTP_TYPE_MXFP4:  dequant_worker_fn = dequantize_tiled_worker_loop_mxfp4; break;
        case HTP_TYPE_Q8_0:   dequant_worker_fn = dequantize_tiled_worker_loop_q8_0; break;
        case HTP_TYPE_Q5_K:   dequant_worker_fn = dequantize_tiled_worker_loop_q5_k; break;
        case HTP_TYPE_Q6_K:   dequant_worker_fn = dequantize_tiled_worker_loop_q6_k; break;
        case HTP_TYPE_Q3_K:   dequant_worker_fn = dequantize_tiled_worker_loop_q3_k; break;
        case HTP_TYPE_Q2_K:   dequant_worker_fn = dequantize_tiled_worker_loop_q2_k; break;
        case HTP_TYPE_F16:    dequant_worker_fn = convert_f16_worker_loop; break;
        case HTP_TYPE_F32:    dequant_worker_fn = quantize_f32_worker_loop; break;
        default:
            return -1;
    }

    const int n_k_tiles = k / HTP_MM_HMX_TILE_N_COLS;
    const struct fastdiv_values n_k_tiles_div = init_fastdiv_values(n_k_tiles);

    const bool is_quant       = (weight_type != HTP_TYPE_F16 && weight_type != HTP_TYPE_F32);
    // memdec (MDSPLIT): split-layout Q4_0 weight (ctx->md_wsplit set by the caller for this op)
    const uint32_t md_snk = (ctx->md_wsplit && is_quant) ? (uint32_t) n_k_tiles : 0;
    if (md_snk && (weight_type != HTP_TYPE_Q4_0 || (n_k_tiles & 1))) { return -1; }
    if (md_snk) dequant_worker_fn = dequantize_tiled_worker_loop_q4_0s;
    const size_t vec_dot_size = k * sizeof(__fp16);
    const size_t vtcm_budget  = ctx->vtcm_size;

    const uint32_t dma_dst_stride  = is_quant ? aligned_tile_size : row_stride;
    const uint32_t dma_src_stride  = is_quant ? tile_size : weight_stride;
    const uint32_t dma_width_bytes = is_quant ? tile_size : row_stride;

    size_t m_chunk_n_rows = m_chunk;
    size_t n_chunk_n_cols = n_chunk;
    size_t vtcm_used      = vtcm_size;

    const size_t qweight_row_stride = is_quant ? (size_t)(n_k_tiles * aligned_tile_size) / 32 : 0;

    struct htp_mm_hmx_vtcm_layout L;
    htp_mm_hmx_vtcm_layout_build(&L, HTP_MM_KERNEL_HMX_2D, weight_type, k, m_chunk_n_rows, n_chunk_n_cols, 1, pipeline, act_threads, aligned_tile_size, src2_bytes);

    vtcm_used = L.total_bytes;
    if (vtcm_used > vtcm_budget) {
        FARF(ERROR, "hmx-mm-2d-precomputed: VTCM overflow: used %zu budget %zu, m %d k %d n %d mc %zu nc %zu",
             vtcm_used, vtcm_budget, m, k, n, m_chunk_n_rows, n_chunk_n_cols);
        return -1;
    }

    uint8_t * const base = (uint8_t *) ctx->vtcm_base;
    __fp16  *vtcm_weight_raw[2] = {
        VTCM_LAYOUT_PTR(__fp16, base, L.off_weight[0]),
        VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_weight[1], pipeline)
    };

    __fp16  *vtcm_f16_act    = VTCM_LAYOUT_PTR(__fp16, base, L.off_act);
    float   *vtcm_f32_act    = VTCM_LAYOUT_PTR(float, base, L.off_act_f32);
    __fp16  *vtcm_output     = VTCM_LAYOUT_PTR(__fp16, base, L.off_dst[0]);
    void    *vtcm_scratch0   = VTCM_LAYOUT_PTR(void, base, L.off_scratch[0]);
    void    *vtcm_scratch1   = VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_scratch[1], pipeline);
    void    *vtcm_scratch2   = VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_dst[1], pipeline);
    __fp16  *vtcm_scales     = VTCM_LAYOUT_PTR(__fp16, base, L.off_scales);

    hmx_init_column_scales(vtcm_scales, Q6_V_vsplat_R(0x3c00));  // scale: 1.0, bias: 0.0 in FP16

    const bool has_bias      = (src2_bytes > 0 && src2_addr != 0);
    float   *vtcm_bias       = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_bias, has_bias);
    if (has_bias) {
        dma_queue_push(weight_dma, dma_make_data(vtcm_bias, src2_addr), hex_align_up(src2_bytes, 128), 0, src2_bytes, 1);
        dma_queue_pop(weight_dma);
    }

    FARF(HIGH, "hmx-mm-2d: m %d k %d n %d wtype %d mc %zu nc %zu vtcm %zu/%zu",
         m, k, n, weight_type, m_chunk_n_rows, n_chunk_n_cols, vtcm_used, vtcm_budget);

    int n_chunk_cnt = hmx_ceil_div(n, n_chunk_n_cols);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    if (pipeline) {
        // --- Asynchronous Pipelined Loop ---
        hmx_matmul_job_t job_slots[2];  // persistent double-buffered job descriptors

        for (size_t mr = 0; mr < m; mr += m_chunk_n_rows) {
            const size_t n_rows = hex_smin(m - mr, m_chunk_n_rows);

            void *vtcm_weight_bufs[2] = { vtcm_scratch0, vtcm_scratch1 };
            void *vtcm_output_bufs[2] = { vtcm_output,   vtcm_scratch2 };

            struct activation_transfer_params act_params = {
                .ctx = ctx,
                .dst = vtcm_f16_act,
                .act_dma_addr = act_dma_addr + (size_t) mr * act_stride * act_elem_size,  // byte offset (F16/F32)
                .n_rows = (int) n_rows,
                .k_block = k,
                .k_stride = act_stride,
                .n_threads = act_threads,
                .act_threads_div = act_threads_div,
                .k_div = k_div,
                .k_valid = k_valid,
                .vtcm_f32_act = vtcm_f32_act,
                .vtcm_f32_act_bytes = L.act_f32_bytes,
                .act_elem_size = act_elem_size,
            };
            transfer_activation_chunk_threaded(&act_params);

            // Prologue: push A0 and optionally A1 (if n_chunk_cnt > 1)
            const size_t   n_cols_A0 = hex_smin(n - 0 * n_chunk_n_cols, n_chunk_n_cols);
            const uint32_t height_A0 = is_quant ? hmx_ceil_div(n_cols_A0, 32) * n_k_tiles : n_cols_A0;
            md_hmx_wpush(md_snk, weight_dma, dma_make_data(vtcm_weight_raw[0], weight),
                           dma_dst_stride, dma_src_stride, dma_width_bytes, height_A0);

            if (1 < n_chunk_cnt) {
                const size_t   n_cols_A1 = hex_smin(n - 1 * n_chunk_n_cols, n_chunk_n_cols);
                const uint32_t height_A1 = is_quant ? hmx_ceil_div(n_cols_A1, 32) * n_k_tiles : n_cols_A1;
                md_hmx_wpush(md_snk, weight_dma, dma_make_data(vtcm_weight_raw[1], weight + n_chunk_n_cols * weight_stride),
                               dma_dst_stride, dma_src_stride, dma_width_bytes, height_A1);
            }

            // Main loop: pop A_i -> dequantize A_i -> push A_{i+2} -> submit C_i -> wait C_{i-1} and store D_{i-1}
            for (int i = 0; i < n_chunk_cnt; ++i) {
                const size_t nc    = i * n_chunk_n_cols;
                const size_t nc_p2 = nc + 2 * n_chunk_n_cols;

                const size_t n_cols    = hex_smin(n - nc, n_chunk_n_cols);
                const size_t n_cols_p2 = hex_smin(n - nc_p2, n_chunk_n_cols);

                // 1. pop A_i
                void * curr_raw = (void *) dma_queue_pop(weight_dma).dst;

                // 2. dequantize A_i
                dequantize_tiled_weight_chunk_to_fp16_tiles(
                    ctx, vtcm_weight_bufs[i % 2], curr_raw,
                    n_cols, k, row_stride, weight_type,
                    n_k_tiles, n_k_tiles_div, dequant_worker_fn, n_threads);

                // 3. push A_{i+2} (if i+2 < n_chunk_cnt)
                if (i + 2 < n_chunk_cnt) {
                    const uint32_t height_p2 = is_quant ? hmx_ceil_div(n_cols_p2, 32) * n_k_tiles : n_cols_p2;
                    md_hmx_wpush(md_snk, weight_dma, dma_make_data(curr_raw, weight + nc_p2 * weight_stride),
                                   dma_dst_stride, dma_src_stride, dma_width_bytes, height_p2);
                }

                // 4. submit C_i
                hmx_matmul_job_init(&job_slots[i % 2], (__fp16 *) vtcm_output_bufs[i % 2],
                                    (__fp16 *) vtcm_f16_act, (__fp16 *) vtcm_weight_bufs[i % 2],
                                    vtcm_scales, hmx_ceil_div(n_rows, HTP_MM_HMX_TILE_N_ROWS),
                                    hmx_ceil_div(n_cols, HTP_MM_HMX_TILE_N_COLS), k / HTP_MM_HMX_TILE_N_ROWS);
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &job_slots[i % 2]));

                // 5. wait C_{i-1} and store D_{i-1} (multi-thread HVX, parallel with C_i)
                if (i > 0) {
                    hmx_queue_pop(ctx->hmx_queue);
                    const size_t nc_prev = (i - 1) * n_chunk_n_cols;
                    const size_t n_cols_prev = hex_smin(n - nc_prev, n_chunk_n_cols);
                    float *output_chunk = dst + (mr * dst_stride + nc_prev);
                    const float *bias_chunk = has_bias ? (vtcm_bias + mr * src2_stride + nc_prev) : NULL;
                    int chunk_dst_cols = dst_cols - (int)nc_prev;
                    if (chunk_dst_cols > 0) {
                        transfer_output_chunk_threaded(ctx, output_chunk, bias_chunk, vtcm_output_bufs[(i - 1) % 2], n_rows, n_cols_prev, dst_stride, src2_stride, chunk_dst_cols, n_threads);
                    }
                }
            }

            // Epilogue: wait C_{last} and store D_{last}
            hmx_queue_pop(ctx->hmx_queue);
            const size_t nc_last = (n_chunk_cnt - 1) * n_chunk_n_cols;
            const size_t n_cols_last = hex_smin(n - nc_last, n_chunk_n_cols);
            float *output_chunk = dst + (mr * dst_stride + nc_last);
            const float *bias_chunk = has_bias ? (vtcm_bias + mr * src2_stride + nc_last) : NULL;
            int chunk_dst_cols = dst_cols - (int)nc_last;
            if (chunk_dst_cols > 0) {
                transfer_output_chunk_threaded(ctx, output_chunk, bias_chunk, vtcm_output_bufs[(n_chunk_cnt - 1) % 2], n_rows, n_cols_last, dst_stride, src2_stride, chunk_dst_cols, n_threads);
            }
        }
    } else {
        // --- Synchronous loop (m <= 32 or fallback) ---
        hmx_matmul_job_t job;
        for (size_t mr = 0; mr < m; mr += m_chunk_n_rows) {
            const size_t n_rows = hex_smin(m - mr, m_chunk_n_rows);

            struct activation_transfer_params act_params = {
                .ctx = ctx,
                .dst = vtcm_f16_act,
                .act_dma_addr = act_dma_addr + (size_t) mr * act_stride * act_elem_size,  // byte offset (F16/F32)
                .n_rows = (int) n_rows,
                .k_block = k,
                .k_stride = act_stride,
                .n_threads = act_threads,
                .act_threads_div = act_threads_div,
                .k_div = k_div,
                .k_valid = k_valid,
                .vtcm_f32_act = vtcm_f32_act,
                .vtcm_f32_act_bytes = L.act_f32_bytes,
                .act_elem_size = act_elem_size,
            };
            transfer_activation_chunk_threaded(&act_params);

            // A0: Pre-fetch the first weight chunk (nc = 0)
            if (n > 0) {
                const size_t n_cols = hex_smin(n, n_chunk_n_cols);
                const uint32_t height = is_quant ? hmx_ceil_div(n_cols, 32) * n_k_tiles : n_cols;
                md_hmx_wpush(md_snk, weight_dma, dma_make_data(vtcm_weight_raw[0], weight), dma_dst_stride, dma_src_stride, dma_width_bytes, height);
            }

            for (size_t nc = 0; nc < n; nc += n_chunk_n_cols) {
                const size_t n_cols = hex_smin(n - nc, n_chunk_n_cols);
                const size_t n_row_tiles = hmx_ceil_div(n_rows, HTP_MM_HMX_TILE_N_ROWS);
                const size_t n_col_tiles = hmx_ceil_div(n_cols, HTP_MM_HMX_TILE_N_COLS);

                // A: Wait for weight DMA
                void * curr_raw = (void *) dma_queue_pop(weight_dma).dst;

                // B: Weight Dequantize (Threaded)
                dequantize_tiled_weight_chunk_to_fp16_tiles(
                    ctx, vtcm_scratch0, curr_raw,
                    n_cols, k, row_stride, weight_type,
                    n_k_tiles, n_k_tiles_div, dequant_worker_fn, n_threads);

                // Start weight DMA for the next chunk early
                const size_t nc_next = nc + n_chunk_n_cols;
                if (nc_next < n) {
                    const size_t n_cols_next = hex_smin(n - nc_next, n_chunk_n_cols);
                    const uint32_t height_next = is_quant ? hmx_ceil_div(n_cols_next, 32) * n_k_tiles : n_cols_next;
                    md_hmx_wpush(md_snk, weight_dma, dma_make_data(curr_raw, weight + nc_next * weight_stride), dma_dst_stride, dma_src_stride, dma_width_bytes, height_next);
                }

                // C: HMX Compute (Queue-based)
                hmx_matmul_job_init(&job, vtcm_output, vtcm_f16_act, vtcm_scratch0, vtcm_scales, n_row_tiles, n_col_tiles, k / HTP_MM_HMX_TILE_N_ROWS);
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &job));
                hmx_queue_pop(ctx->hmx_queue);

                // D: Output Store
                float *output_chunk = dst + (mr * dst_stride + nc);
                const float *bias_chunk = has_bias ? (vtcm_bias + mr * src2_stride + nc) : NULL;
                int chunk_dst_cols = dst_cols - (int)nc;
                if (chunk_dst_cols > 0) {
                    transfer_output_chunk_threaded(ctx, output_chunk, bias_chunk, vtcm_output, n_rows, n_cols, dst_stride, src2_stride, chunk_dst_cols, n_threads);
                }
            }
        }
    }

    return 0;
}

static int hmx_mm_nx_2d_f32(struct htp_ops_context * octx, const struct htp_mm_kernel_params * kparams) {
    struct htp_context * ctx = octx->ctx;
    struct htp_thread_trace * tr = &ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    const uint32_t n_weights = kparams->n_weights;
    if (n_weights == 0 || n_weights > HTP_OP_MAX_OUTPUTS) {
        return HTP_STATUS_INVAL_PARAMS;
    }

    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict act  = octx->src[n_weights];

    const int weight_type = (int) src0->type;
    const int k           = (int) act->ne[0];
    const int k_valid     = (int) act->ne[0];
    const int m           = (int) (act->ne[1] * act->ne[2] * act->ne[3]);
    const uint32_t act_elem_size = (act->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const int act_stride  = (int) (act->nb[1] / act_elem_size);
    const dma_addr_t act_dma_addr = act->data;

    if (k % 32 != 0) { return HTP_STATUS_NO_SUPPORT; }
    if ((act_dma_addr & (VLEN - 1)) != 0) { return HTP_STATUS_NO_SUPPORT; }

    size_t row_stride = htp_mm_get_tiled_row_stride(weight_type, k);
    if (row_stride == 0) {
        return HTP_STATUS_NO_SUPPORT;
    }

    worker_callback_t dequant_worker_fn = NULL;
    switch (weight_type) {
        case HTP_TYPE_Q4_0:   dequant_worker_fn = dequantize_tiled_worker_loop_q4_0; break;
        case HTP_TYPE_IQ4_NL: dequant_worker_fn = dequantize_tiled_worker_loop_iq4_nl; break;
        case HTP_TYPE_Q4_1:
        case HTP_TYPE_Q4_K:   dequant_worker_fn = dequantize_tiled_worker_loop_q4_1; break;
        case HTP_TYPE_MXFP4:  dequant_worker_fn = dequantize_tiled_worker_loop_mxfp4; break;
        case HTP_TYPE_Q8_0:   dequant_worker_fn = dequantize_tiled_worker_loop_q8_0; break;
        case HTP_TYPE_Q5_K:   dequant_worker_fn = dequantize_tiled_worker_loop_q5_k; break;
        case HTP_TYPE_Q6_K:   dequant_worker_fn = dequantize_tiled_worker_loop_q6_k; break;
        case HTP_TYPE_Q3_K:   dequant_worker_fn = dequantize_tiled_worker_loop_q3_k; break;
        case HTP_TYPE_Q2_K:   dequant_worker_fn = dequantize_tiled_worker_loop_q2_k; break;
        case HTP_TYPE_F16:    dequant_worker_fn = convert_f16_worker_loop; break;
        case HTP_TYPE_F32:    dequant_worker_fn = quantize_f32_worker_loop; break;
        default:
            return HTP_STATUS_NO_SUPPORT;
    }

    const int n_k_tiles = k / HTP_MM_HMX_TILE_N_COLS;
    const struct fastdiv_values n_k_tiles_div = init_fastdiv_values(n_k_tiles);

    const bool is_quant       = (weight_type != HTP_TYPE_F16 && weight_type != HTP_TYPE_F32);
    // memdec (MDSPLIT): all weights split (or none)
    uint32_t md_nsplit = 0;
    for (uint32_t w = 0; w < n_weights; w++) md_nsplit += octx->src[w] && (octx->src[w]->flags & HTP_TENSOR_MD_SPLIT);
    const uint32_t md_snk = (md_nsplit && is_quant) ? (uint32_t) n_k_tiles : 0;
    if (md_nsplit && (md_nsplit != n_weights || weight_type != HTP_TYPE_Q4_0 || (n_k_tiles & 1))) { return HTP_STATUS_NO_SUPPORT; }
    if (md_snk) dequant_worker_fn = dequantize_tiled_worker_loop_q4_0s;
    const size_t vtcm_budget  = ctx->vtcm_size;

    const int m_chunk_n_rows  = kparams->m_chunk;
    const int n_chunk_n_cols  = kparams->n_chunk;
    const int pipeline        = kparams->pipeline;
    const int n_threads       = octx->n_threads;
    const int act_threads     = kparams->n_act_threads;
    const struct fastdiv_values * act_threads_div = &kparams->div_n_act_threads;
    const struct fastdiv_values * k_div           = &kparams->div_ne00_padded;
    const int tile_size       = kparams->tile_size;
    const int aligned_tile_size = kparams->aligned_tile_size;

    const uint32_t dma_dst_stride  = is_quant ? aligned_tile_size : row_stride;
    const uint32_t dma_width_bytes = is_quant ? tile_size : row_stride;

    struct htp_mm_hmx_vtcm_layout L;
    htp_mm_hmx_vtcm_layout_build(&L, HTP_MM_KERNEL_HMX_2D, weight_type, k, m_chunk_n_rows, n_chunk_n_cols, 1, pipeline, act_threads, aligned_tile_size, 0);

    if (L.total_bytes > vtcm_budget) {
        FARF(ERROR, "hmx-mm-nx-2d: VTCM overflow: used %zu budget %zu, m %d k %d mc %d nc %d",
             L.total_bytes, vtcm_budget, m, k, m_chunk_n_rows, n_chunk_n_cols);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base = (uint8_t *) ctx->vtcm_base;
    __fp16  *vtcm_weight_raw[2] = {
        VTCM_LAYOUT_PTR(__fp16, base, L.off_weight[0]),
        VTCM_LAYOUT_PTR_OPTIONAL(__fp16, base, L.off_weight[1], pipeline)
    };

    __fp16  *vtcm_f16_act    = VTCM_LAYOUT_PTR(__fp16, base, L.off_act);
    float   *vtcm_f32_act    = VTCM_LAYOUT_PTR(float, base, L.off_act_f32);
    __fp16  *vtcm_output     = VTCM_LAYOUT_PTR(__fp16, base, L.off_dst[0]);
    void    *vtcm_scratch0   = VTCM_LAYOUT_PTR(void, base, L.off_scratch[0]);
    void    *vtcm_scratch1   = VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_scratch[1], pipeline);
    void    *vtcm_scratch2   = VTCM_LAYOUT_PTR_OPTIONAL(void, base, L.off_dst[1], pipeline);
    __fp16  *vtcm_scales     = VTCM_LAYOUT_PTR(__fp16, base, L.off_scales);

    hmx_init_column_scales(vtcm_scales, Q6_V_vsplat_R(0x3c00));  // scale: 1.0, bias: 0.0 in FP16

    int m_start = 0;
    int m_rows  = m;
    if (octx->ctx->mdev.count > 1) {
        bool can_split = htp_tensor_can_row_partition(act, act_elem_size);
        if (can_split) {
            for (uint32_t p = 0; p < n_weights; ++p) {
                const struct htp_tensor * restrict dst = octx->dsts[p];
                if (!htp_tensor_can_row_partition(dst, sizeof(float))) {
                    can_split = false;
                    break;
                }
            }
        }
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition((uint32_t) m, can_split ? 1 : 0, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        m_start = (int) range.start;
        m_rows  = (int) range.count;
    }

    if (m_rows == 0) {
        return HTP_STATUS_OK;
    }

    FARF(HIGH, "hmx-mm-nx-2d: n_weights %u m %d (%d..%d) k %d wtype %d mc %d nc %d vtcm %zu/%zu",
         n_weights, m, m_start, m_start + m_rows, k, weight_type, m_chunk_n_rows, n_chunk_n_cols, L.total_bytes, vtcm_budget);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    const size_t mr_end = (size_t)(m_start + m_rows);

    if (pipeline) {
        hmx_matmul_job_t job_slots[2];

        for (size_t mr = (size_t) m_start; mr < mr_end; mr += m_chunk_n_rows) {
            const size_t n_rows = hex_smin(mr_end - mr, m_chunk_n_rows);

            void *vtcm_weight_bufs[2] = { vtcm_scratch0, vtcm_scratch1 };
            void *vtcm_output_bufs[2] = { vtcm_output,   vtcm_scratch2 };

            struct activation_transfer_params act_params = {
                .ctx = ctx,
                .dst = vtcm_f16_act,
                .act_dma_addr = act_dma_addr + (size_t) mr * act_stride * act_elem_size,
                .n_rows = (int) n_rows,
                .k_block = k,
                .k_stride = act_stride,
                .n_threads = act_threads,
                .act_threads_div = act_threads_div,
                .k_div = k_div,
                .k_valid = k_valid,
                .vtcm_f32_act = vtcm_f32_act,
                .vtcm_f32_act_bytes = L.act_f32_bytes,
                .act_elem_size = act_elem_size,
            };
            transfer_activation_chunk_threaded(&act_params);

            for (uint32_t p = 0; p < n_weights; p++) {
                const struct htp_tensor * restrict src_w = octx->src[p];
                const struct htp_tensor * restrict dst   = octx->dsts[p];
                if (!src_w || !dst) continue;

                const dma_addr_t weight       = src_w->data;
                dma_queue * weight_dma      = octx->ctx->dma[0];
                float * dst_ptr            = (float *) dst->data;
                const size_t n             = src_w->ne[1];
                if (n == 0) continue;
                const size_t weight_stride = src_w->nb[1];
                const size_t dst_stride    = dst->nb[1] / sizeof(float);
                const int dst_cols         = (int) dst->ne[0];
                const int n_chunk_cnt      = hmx_ceil_div(n, n_chunk_n_cols);

                const uint32_t dma_src_stride = is_quant ? tile_size : weight_stride;

                const size_t   n_cols_A0 = hex_smin(n - 0 * n_chunk_n_cols, n_chunk_n_cols);
                const uint32_t height_A0 = is_quant ? hmx_ceil_div(n_cols_A0, 32) * n_k_tiles : n_cols_A0;
                md_hmx_wpush(md_snk, weight_dma, dma_make_data(vtcm_weight_raw[0], weight),
                               dma_dst_stride, dma_src_stride, dma_width_bytes, height_A0);

                if (1 < n_chunk_cnt) {
                    const size_t   n_cols_A1 = hex_smin(n - 1 * n_chunk_n_cols, n_chunk_n_cols);
                    const uint32_t height_A1 = is_quant ? hmx_ceil_div(n_cols_A1, 32) * n_k_tiles : n_cols_A1;
                    md_hmx_wpush(md_snk, weight_dma, dma_make_data(vtcm_weight_raw[1], weight + n_chunk_n_cols * weight_stride),
                                   dma_dst_stride, dma_src_stride, dma_width_bytes, height_A1);
                }

                for (int i = 0; i < n_chunk_cnt; ++i) {
                    const size_t nc    = i * n_chunk_n_cols;
                    const size_t nc_p2 = nc + 2 * n_chunk_n_cols;

                    const size_t n_cols    = hex_smin(n - nc, n_chunk_n_cols);
                    const size_t n_cols_p2 = hex_smin(n - nc_p2, n_chunk_n_cols);

                    void * curr_raw = (void *) dma_queue_pop(weight_dma).dst;

                    dequantize_tiled_weight_chunk_to_fp16_tiles(
                        ctx, vtcm_weight_bufs[i % 2], curr_raw,
                        n_cols, k, row_stride, weight_type,
                        n_k_tiles, n_k_tiles_div, dequant_worker_fn, n_threads);

                    if (i + 2 < n_chunk_cnt) {
                        const uint32_t height_p2 = is_quant ? hmx_ceil_div(n_cols_p2, 32) * n_k_tiles : n_cols_p2;
                        md_hmx_wpush(md_snk, weight_dma, dma_make_data(curr_raw, weight + nc_p2 * weight_stride),
                                       dma_dst_stride, dma_src_stride, dma_width_bytes, height_p2);
                    }

                    hmx_matmul_job_init(&job_slots[i % 2], (__fp16 *) vtcm_output_bufs[i % 2],
                                        (__fp16 *) vtcm_f16_act, (__fp16 *) vtcm_weight_bufs[i % 2],
                                        vtcm_scales, hmx_ceil_div(n_rows, HTP_MM_HMX_TILE_N_ROWS),
                                        hmx_ceil_div(n_cols, HTP_MM_HMX_TILE_N_COLS), k / HTP_MM_HMX_TILE_N_ROWS);
                    hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &job_slots[i % 2]));

                    if (i > 0) {
                        hmx_queue_pop(ctx->hmx_queue);
                        const size_t nc_prev = (i - 1) * n_chunk_n_cols;
                        const size_t n_cols_prev = hex_smin(n - nc_prev, n_chunk_n_cols);
                        float *output_chunk = dst_ptr + (mr * dst_stride + nc_prev);
                        int chunk_dst_cols = dst_cols - (int)nc_prev;
                        if (chunk_dst_cols > 0) {
                            transfer_output_chunk_threaded(ctx, output_chunk, NULL, vtcm_output_bufs[(i - 1) % 2], n_rows, n_cols_prev, dst_stride, 0, chunk_dst_cols, n_threads);
                        }
                    }
                }

                hmx_queue_pop(ctx->hmx_queue);
                const size_t nc_last = (n_chunk_cnt - 1) * n_chunk_n_cols;
                const size_t n_cols_last = hex_smin(n - nc_last, n_chunk_n_cols);
                float *output_chunk = dst_ptr + (mr * dst_stride + nc_last);
                int chunk_dst_cols = dst_cols - (int)nc_last;
                if (chunk_dst_cols > 0) {
                    transfer_output_chunk_threaded(ctx, output_chunk, NULL, vtcm_output_bufs[(n_chunk_cnt - 1) % 2], n_rows, n_cols_last, dst_stride, 0, chunk_dst_cols, n_threads);
                }
            }
        }
    } else {
        hmx_matmul_job_t job;
        for (size_t mr = (size_t) m_start; mr < mr_end; mr += m_chunk_n_rows) {
            const size_t n_rows = hex_smin(mr_end - mr, m_chunk_n_rows);

            struct activation_transfer_params act_params = {
                .ctx = ctx,
                .dst = vtcm_f16_act,
                .act_dma_addr = act_dma_addr + (size_t) mr * act_stride * act_elem_size,
                .n_rows = (int) n_rows,
                .k_block = k,
                .k_stride = act_stride,
                .n_threads = act_threads,
                .act_threads_div = act_threads_div,
                .k_div = k_div,
                .k_valid = k_valid,
                .vtcm_f32_act = vtcm_f32_act,
                .vtcm_f32_act_bytes = L.act_f32_bytes,
                .act_elem_size = act_elem_size,
            };
            transfer_activation_chunk_threaded(&act_params);

            for (uint32_t p = 0; p < n_weights; p++) {
                const struct htp_tensor * restrict src_w = octx->src[p];
                const struct htp_tensor * restrict dst   = octx->dsts[p];
                if (!src_w || !dst) continue;

                const dma_addr_t weight       = src_w->data;
                dma_queue * weight_dma      = octx->ctx->dma[0];
                float * dst_ptr            = (float *) dst->data;
                const size_t n             = src_w->ne[1];
                if (n == 0) continue;
                const size_t weight_stride = src_w->nb[1];
                const size_t dst_stride    = dst->nb[1] / sizeof(float);
                const int dst_cols         = (int) dst->ne[0];

                const uint32_t dma_src_stride = is_quant ? tile_size : weight_stride;

                if (n > 0) {
                    const size_t n_cols = hex_smin(n, n_chunk_n_cols);
                    const uint32_t height = is_quant ? hmx_ceil_div(n_cols, 32) * n_k_tiles : n_cols;
                    md_hmx_wpush(md_snk, weight_dma, dma_make_data(vtcm_weight_raw[0], weight), dma_dst_stride, dma_src_stride, dma_width_bytes, height);
                }

                for (size_t nc = 0; nc < n; nc += n_chunk_n_cols) {
                    const size_t n_cols = hex_smin(n - nc, n_chunk_n_cols);
                    const size_t n_row_tiles = hmx_ceil_div(n_rows, HTP_MM_HMX_TILE_N_ROWS);
                    const size_t n_col_tiles = hmx_ceil_div(n_cols, HTP_MM_HMX_TILE_N_COLS);

                    void * curr_raw = (void *) dma_queue_pop(weight_dma).dst;

                    dequantize_tiled_weight_chunk_to_fp16_tiles(
                        ctx, vtcm_scratch0, curr_raw,
                        n_cols, k, row_stride, weight_type,
                        n_k_tiles, n_k_tiles_div, dequant_worker_fn, n_threads);

                    const size_t nc_next = nc + n_chunk_n_cols;
                    if (nc_next < n) {
                        const size_t n_cols_next = hex_smin(n - nc_next, n_chunk_n_cols);
                        const uint32_t height_next = is_quant ? hmx_ceil_div(n_cols_next, 32) * n_k_tiles : n_cols_next;
                        md_hmx_wpush(md_snk, weight_dma, dma_make_data(curr_raw, weight + nc_next * weight_stride), dma_dst_stride, dma_src_stride, dma_width_bytes, height_next);
                    }

                    hmx_matmul_job_init(&job, vtcm_output, vtcm_f16_act, vtcm_scratch0, vtcm_scales, n_row_tiles, n_col_tiles, k / HTP_MM_HMX_TILE_N_ROWS);
                    hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &job));
                    hmx_queue_pop(ctx->hmx_queue);

                    float *output_chunk = dst_ptr + (mr * dst_stride + nc);
                    int chunk_dst_cols = dst_cols - (int)nc;
                    if (chunk_dst_cols > 0) {
                        transfer_output_chunk_threaded(ctx, output_chunk, NULL, vtcm_output, n_rows, n_cols, dst_stride, 0, chunk_dst_cols, n_threads);
                    }
                }
            }
        }
    }

    return HTP_STATUS_OK;
}

static inline dma_addr_t hmx_mm_weight_batch_data(const hmx_mm_f16_f32_batched_params_t *params,
                                                         int dst_b2, int dst_b3) {
    const size_t b2_idx = (params->r2 <= 1) ? (size_t) dst_b2 : (size_t) fastdiv((uint32_t) dst_b2, &params->div_r2);
    const size_t b3_idx = (params->r3 <= 1) ? (size_t) dst_b3 : (size_t) fastdiv((uint32_t) dst_b3, &params->div_r3);
    return params->weight + b2_idx * params->src0_nb2 + b3_idx * params->src0_nb3;
}

static inline dma_addr_t hmx_mm_act_batch_addr(const hmx_mm_f16_f32_batched_params_t *params,
                                                int dst_b2, int dst_b3) {
    return params->act_dma_addr + dst_b2 * params->act_nb2 +
           dst_b3 * params->act_nb3;
}

static inline float *hmx_mm_dst_batch_ptr(const hmx_mm_f16_f32_batched_params_t *params,
                                              int dst_b2, int dst_b3) {
    return (float *) ((uint8_t *) params->dst +
                      (size_t) dst_b2 * params->dst_nb2 +
                      (size_t) dst_b3 * params->dst_nb3);
}

static int hmx_mm_f16_f32_batched_simple(struct htp_context *ctx,
                                                        const hmx_mm_f16_f32_batched_params_t *params,
                                                        int m_chunk, int n_chunk, int pipeline, int n_threads, int act_threads, int vtcm_size,
                                                        const struct fastdiv_values * act_threads_div, const struct fastdiv_values * k_div) {
    int ret = 0;
    for (int b3 = 0; b3 < params->ne13 && ret == 0; ++b3) {
        for (int b2 = 0; b2 < params->ne12 && ret == 0; ++b2) {
            dma_addr_t cur_bias_addr = params->bias_addr ? (params->bias_addr +
                                       b2 * params->bias_nb2 +
                                       b3 * params->bias_nb3) : 0;
            ret = hmx_mm_2d_f32(ctx, params->weight_dma, hmx_mm_dst_batch_ptr(params, b2, b3),
                                cur_bias_addr, params->bias_bytes,
                                hmx_mm_act_batch_addr(params, b2, b3),
                                hmx_mm_weight_batch_data(params, b2, b3),
                                params->m, params->k, params->n,
                                params->act_stride, params->act_elem_size, params->weight_stride * (int)sizeof(__fp16),
                                HTP_TYPE_F16, params->k, params->dst_stride, params->bias_stride, params->n,
                                m_chunk, n_chunk, pipeline, n_threads, act_threads,
                                act_threads_div, k_div, 0, 0, vtcm_size);
        }
    }
    return ret;
}

static int hmx_mm_f16_f32_batched(struct htp_context *ctx, const hmx_mm_f16_f32_batched_params_t *params,
                               int m_chunk, int n_chunk, int pipeline, int n_threads, int act_threads,
                               const struct fastdiv_values * act_threads_div,
                               const struct fastdiv_values * k_div,
                               int vtcm_size) {
    if (params->act_stride < params->k || params->weight_stride < params->k || params->dst_stride < params->n) { return -1; }
    if (params->ne02 <= 0 || params->ne03 <= 0 || params->ne12 <= 0 || params->ne13 <= 0) { return -1; }
    if (params->ne12 % params->ne02 != 0 || params->ne13 % params->ne03 != 0) { return -1; }
    // N (the weight row count) does not have to be 32-aligned:
    if (params->k % 32 != 0) { return -1; }
    if (!hex_is_aligned(params->dst, VLEN) || (params->act_dma_addr & (VLEN - 1)) != 0) { return -1; }

    const int group_size = params->r2;
    const size_t vtcm_budget  = ctx->vtcm_size;

    // Check if the precomputed parameters are grouped or simple.
    // If simple, or if group_size <= 1, we use simple fallback loop.
    // Grouped path is only valid if group_size > 1 and it fits within VTCM budget.
    bool run_grouped = (group_size > 1 && (size_t)vtcm_size <= vtcm_budget);
    if (!run_grouped) {
        return hmx_mm_f16_f32_batched_simple(ctx, params, m_chunk, n_chunk, pipeline, n_threads, act_threads, vtcm_size, act_threads_div, k_div);
    }

    struct htp_thread_trace * tr = &ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    const size_t vec_dot_size = params->k * sizeof(__fp16);

    size_t m_chunk_n_rows = m_chunk;
    size_t n_chunk_n_cols = n_chunk;
    size_t vtcm_used = vtcm_size;

    struct htp_mm_hmx_vtcm_layout L;
    htp_mm_hmx_vtcm_layout_build(&L, HTP_MM_KERNEL_HMX_F16_BATCHED, HTP_TYPE_F16, params->k, m_chunk_n_rows, n_chunk_n_cols, group_size, false, act_threads, 0, params->bias_bytes);

    if (L.total_bytes > vtcm_budget) {
        FARF(HIGH, "%s: grouped layout overflowed VTCM, falling back to simple batched loop", __func__);
        htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);
        return hmx_mm_f16_f32_batched_simple(ctx, params, m_chunk, n_chunk, pipeline, n_threads, act_threads, vtcm_size, act_threads_div, k_div);
    }

    uint8_t * const base = (uint8_t *) ctx->vtcm_base;
    __fp16  *vtcm_weight     = VTCM_LAYOUT_PTR(__fp16, base, L.off_weight[0]);
    __fp16  *vtcm_f16_act    = VTCM_LAYOUT_PTR(__fp16, base, L.off_act);
    __fp16  *vtcm_output     = VTCM_LAYOUT_PTR(__fp16, base, L.off_dst[0]);
    void    *vtcm_scratch0   = VTCM_LAYOUT_PTR(void, base, L.off_scratch[0]);
    void    *vtcm_scratch1   = VTCM_LAYOUT_PTR(void, base, L.off_scratch[1]);
    __fp16  *vtcm_scales     = VTCM_LAYOUT_PTR(__fp16, base, L.off_scales);
    float   *vtcm_f32_act    = VTCM_LAYOUT_PTR(float, base, L.off_act_f32);

    const bool has_bias      = (params->bias_bytes > 0 && params->bias_addr != 0);
    float   *vtcm_bias       = VTCM_LAYOUT_PTR_OPTIONAL(float, base, L.off_bias, has_bias);
    if (has_bias) {
        dma_queue_push(params->weight_dma, dma_make_data(vtcm_bias, params->bias_addr), hex_align_up(params->bias_bytes, 128), 0, params->bias_bytes, 1);
        dma_queue_pop(params->weight_dma);
    }

    hmx_init_column_scales(vtcm_scales, Q6_V_vsplat_R(0x3c00));  // scale: 1.0, bias: 0.0 in FP16

    FARF(HIGH, "%s: grouped path m=%d k=%d n=%d group=%d streams=%d mc=%zu nc=%zu vtcm=%zu/%zu",
            __func__, params->m, params->k, params->n, group_size, params->ne13,
            m_chunk_n_rows, n_chunk_n_cols,
            L.total_bytes, vtcm_budget);

    const size_t fp16_row_bytes   = (size_t) params->k * sizeof(__fp16);
    const size_t weight_row_bytes = (size_t) params->weight_stride * sizeof(__fp16);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    hmx_matmul_job_t job;

    for (int b3 = 0; b3 < params->ne13; ++b3) {
        for (int b2_base = 0; b2_base < params->ne12; b2_base += group_size) {
            const dma_addr_t weight_group = hmx_mm_weight_batch_data(params, b2_base, b3);
            dma_queue * weight_dma = params->weight_dma;

            for (size_t mr = 0; mr < (size_t) params->m; mr += m_chunk_n_rows) {
                const size_t n_rows = hex_smin((size_t) params->m - mr, m_chunk_n_rows);
                const size_t n_row_tiles = hmx_ceil_div((int) n_rows, HTP_MM_HMX_TILE_N_ROWS);

                // Pre-load activations for all heads in the group (once per m_chunk).
                // When the source is strided (permuted Q), use 2D DMA to gather
                // contiguous rows into a VTCM scratch buffer first, then HVX
                // converts from the contiguous VTCM buffer.  This avoids L2 cache
                // thrashing from HVX loads at large strides.
                for (int g = 0; g < group_size; ++g) {
                    const dma_addr_t act_dma_addr = hmx_mm_act_batch_addr(params, b2_base + g, b3) +
                                                      (size_t) mr * params->act_stride * params->act_elem_size;
                    __fp16 *vtcm_act_g = vtcm_f16_act + (size_t) g * L.act_head_stride;
                    struct activation_transfer_params act_params = {
                        .ctx = ctx,
                        .dst = vtcm_act_g,
                        .act_dma_addr = act_dma_addr,
                        .n_rows = (int) n_rows,
                        .k_block = params->k,
                        .k_stride = params->act_stride,
                        .n_threads = act_threads,
                        .act_threads_div = act_threads_div,
                        .k_div = k_div,
                        .k_valid = params->k,
                        .vtcm_f32_act = vtcm_f32_act,
                        .vtcm_f32_act_bytes = L.act_f32_bytes,
                        .act_elem_size = params->act_elem_size,
                    };
                    transfer_activation_chunk_threaded(&act_params);
                }

                // Prologue: Push A0 and A1 (if exists)
                {
                    const size_t n_cols_first = hex_smin((size_t) params->n, n_chunk_n_cols);
                    dma_queue_push(weight_dma, dma_make_data(vtcm_scratch0, weight_group),
                                      fp16_row_bytes, weight_row_bytes, fp16_row_bytes, n_cols_first);
                }
                if (n_chunk_n_cols < (size_t) params->n) {
                    const size_t n_cols_second = hex_smin((size_t) params->n - n_chunk_n_cols, n_chunk_n_cols);
                    const dma_addr_t second_weight_chunk = weight_group + n_chunk_n_cols * params->weight_stride * sizeof(__fp16);
                    dma_queue_push(weight_dma, dma_make_data(vtcm_scratch1, second_weight_chunk),
                                      fp16_row_bytes, weight_row_bytes, fp16_row_bytes, n_cols_second);
                }

                for (size_t nc = 0; nc < (size_t) params->n; nc += n_chunk_n_cols) {
                    const size_t n_cols      = hex_smin((size_t) params->n - nc, n_chunk_n_cols);
                    const size_t n_col_tiles = hmx_ceil_div((int) n_cols, HTP_MM_HMX_TILE_N_COLS);

                    {
                        void * curr_raw = (void *) dma_queue_pop(weight_dma).dst;

                        const size_t n_cols_tiled = hex_align_up(n_cols, HTP_MM_HMX_TILE_N_COLS);

                        hmx_interleave_rows_to_tiles(vtcm_weight, (const __fp16 *) curr_raw, (uint32_t) n_cols, params->k, params->k, 0, (uint32_t) n_cols_tiled);

                        const size_t nc_next = nc + n_chunk_n_cols * 2;
                        if (nc_next < (size_t) params->n) {
                            const size_t n_cols_next = hex_smin((size_t) params->n - nc_next, n_chunk_n_cols);
                            const dma_addr_t next_weight_chunk = weight_group + nc_next * params->weight_stride * sizeof(__fp16);

                            dma_queue_push(weight_dma, dma_make_data(curr_raw, next_weight_chunk),
                                              fp16_row_bytes, weight_row_bytes, fp16_row_bytes, n_cols_next);
                        }
                    }

                    // Reuse the interleaved weight for every q_head in this GQA group
                    for (int g = 0; g < group_size; ++g) {
                        {
                            const __fp16 * vtcm_act_g = vtcm_f16_act + (size_t) g * L.act_head_stride;
                            hmx_matmul_job_init(&job, vtcm_output, vtcm_act_g, vtcm_weight, vtcm_scales, n_row_tiles, n_col_tiles, params->k / 32);
                            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &job));
                            hmx_queue_pop(ctx->hmx_queue);
                        }

                        {
                            float *output = hmx_mm_dst_batch_ptr(params, b2_base + g, b3) + mr * params->dst_stride + nc;
                            const float *bias_chunk = has_bias ? (vtcm_bias + mr * params->bias_stride + nc) : NULL;
                            int chunk_dst_cols = params->n - (int)nc;
                            if (chunk_dst_cols > 0) {
                                transfer_output_chunk_threaded(ctx, output, bias_chunk, vtcm_output, (int) n_rows, (int) n_cols,
                                                               params->dst_stride, params->bias_stride, chunk_dst_cols, n_threads);
                            }
                        }
                    }
                }
            }
        }
    }

    return 0;
}

static void transfer_activation_chunk_gathered_threaded(
            struct htp_context *ctx,
            __fp16 *dst,
            const float *src,
            int start_row,
            int n_rows,
            int k_block,
            const struct mmid_row_mapping *matrix_rows,
            int cur_a,
            int mapping_stride,
            int ne11,
            size_t nb11,
            size_t nb12,
            int cne1,
            int n_threads,
            int k_valid) {
    if (n_rows <= 0) return;
    int chunks_per_thread = hmx_ceil_div(n_rows, n_threads);
    chunks_per_thread = hex_align_up(chunks_per_thread, 2);

    int actual_threads = hmx_ceil_div(n_rows, chunks_per_thread);

    activation_transfer_gathered_task_state_t state = {
        .dst               = dst,
        .src               = src,
        .n_tasks           = actual_threads,
        .n_tot_chunks      = n_rows,
        .n_chunks_per_task = chunks_per_thread,
        .k_block           = k_block,
        .matrix_rows       = matrix_rows,
        .cur_a             = cur_a,
        .mapping_stride    = mapping_stride,
        .ne11              = ne11,
        .ne11_div          = ne11 > 1 ? init_fastdiv_values(ne11) : (struct fastdiv_values){0, 0},
        .nb11              = nb11,
        .nb12              = nb12,
        .start_row         = start_row,
        .cne1              = cne1,
        .k_valid           = k_valid,
        .traces            = ctx->trace,
    };

    worker_callback_t worker_fn = ne11 == 1 ? transfer_activation_chunk_gathered_worker_flat_fn :
                                              transfer_activation_chunk_gathered_worker_fn;

    if (actual_threads <= 1) {
        worker_fn(1, 0, &state);
    } else {
        worker_pool_run_func(ctx->worker_pool, worker_fn, &state, actual_threads);
    }
}

static void transfer_output_chunk_scattered_threaded(
            struct htp_context *ctx,
            float *dst,
            const __fp16 *vtcm_src,
            int start_row,
            int n_rows,
            int n_cols,
            const struct mmid_row_mapping *matrix_rows,
            int cur_a,
            int mapping_stride,
            size_t dst_nb1,
            size_t dst_nb2,
            int cne1,
            int n_threads) {
    if (n_rows <= 0) return;
    int chunks_per_thread = hmx_ceil_div(n_rows, n_threads);
    chunks_per_thread = hex_align_up(chunks_per_thread, 2);

    int actual_threads = hmx_ceil_div(n_rows, chunks_per_thread);

    output_transfer_scattered_task_state_t state = {
        .vtcm_src          = vtcm_src,
        .dst               = dst,
        .n_tasks           = actual_threads,
        .n_tot_chunks      = n_rows,
        .n_chunks_per_task = chunks_per_thread,
        .n_cols            = n_cols,
        .matrix_rows       = matrix_rows,
        .cur_a             = cur_a,
        .mapping_stride    = mapping_stride,
        .dst_nb1           = dst_nb1,
        .dst_nb2           = dst_nb2,
        .start_row         = start_row,
        .cne1              = cne1,
        .traces            = ctx->trace,
    };

    if (actual_threads <= 1) {
        transfer_output_chunk_scattered_worker_fn(1, 0, &state);
    } else {
        worker_pool_run_func(ctx->worker_pool, transfer_output_chunk_scattered_worker_fn, &state, actual_threads);
    }
}

static int hmx_mm_id_2d_f32(struct htp_context *ctx,
                                         dma_queue *weight_dma,
                                         float *restrict dst,
                                         const float *activation,
                                         dma_addr_t weight,
                                         int m, int k, int n,
                                         int k_valid,
                                         int ne11,
                                         size_t act_nb1, size_t act_nb2,
                                         size_t dst_nb1, size_t dst_nb2,
                                         int weight_stride,
                                         int weight_type,
                                         const struct mmid_row_mapping *matrix_rows,
                                         int cur_a,
                                         int mapping_stride,
                                         int m_start,
                                         int m_end,
                                         int n_threads) {
    struct htp_thread_trace * tr = &ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    const int cne1 = m;
    const int m_core = m_end - m_start;
    const int m_core_padded = hex_align_up(m_core > 0 ? m_core : 1, 32);

    if (k % 32 != 0 || n % 32 != 0) { return -1; }
    if (!hex_is_aligned(dst, VLEN) || !hex_is_aligned(activation, VLEN)) { return -1; }

    size_t row_stride = htp_mm_get_tiled_row_stride(weight_type, k);
    if (row_stride == 0) {
        return -1;
    }

    worker_callback_t dequant_worker_fn = NULL;
    switch (weight_type) {
        case HTP_TYPE_Q4_0:   dequant_worker_fn = dequantize_tiled_worker_loop_q4_0; break;
        case HTP_TYPE_IQ4_NL: dequant_worker_fn = dequantize_tiled_worker_loop_iq4_nl; break;
        case HTP_TYPE_Q4_1:
        case HTP_TYPE_Q4_K:   dequant_worker_fn = dequantize_tiled_worker_loop_q4_1; break;
        case HTP_TYPE_MXFP4:  dequant_worker_fn = dequantize_tiled_worker_loop_mxfp4; break;
        case HTP_TYPE_Q8_0:   dequant_worker_fn = dequantize_tiled_worker_loop_q8_0; break;
        case HTP_TYPE_Q5_K:   dequant_worker_fn = dequantize_tiled_worker_loop_q5_k; break;
        case HTP_TYPE_Q6_K:   dequant_worker_fn = dequantize_tiled_worker_loop_q6_k; break;
        case HTP_TYPE_Q3_K:   dequant_worker_fn = dequantize_tiled_worker_loop_q3_k; break;
        case HTP_TYPE_Q2_K:   dequant_worker_fn = dequantize_tiled_worker_loop_q2_k; break;
        case HTP_TYPE_F16:    dequant_worker_fn = convert_f16_worker_loop; break;
        case HTP_TYPE_F32:    dequant_worker_fn = quantize_f32_worker_loop; break;
        default:
            return -1;
    }

    const int n_k_tiles = k / HTP_MM_HMX_TILE_N_COLS;
    const struct fastdiv_values n_k_tiles_div = init_fastdiv_values(n_k_tiles);

    const bool is_quant   = (weight_type != HTP_TYPE_F16 && weight_type != HTP_TYPE_F32);

    const size_t vec_dot_size = k * sizeof(__fp16);
    const size_t vtcm_budget  = ctx->vtcm_size;
    size_t vtcm_used = 0;

    int tile_size = htp_mm_get_weight_tile_size(weight_type);
    int aligned_tile_size = htp_mm_get_weight_aligned_tile_size(weight_type);

    const uint32_t dma_dst_stride  = is_quant ? aligned_tile_size : row_stride;
    const uint32_t dma_src_stride  = is_quant ? tile_size : weight_stride;
    const uint32_t dma_width_bytes = is_quant ? tile_size : row_stride;

    const size_t qweight_row_stride = is_quant ? (size_t)(n_k_tiles * aligned_tile_size) / 32 : 0;
    const size_t weight_row_stride = is_quant ? qweight_row_stride : row_stride;

    size_t size_per_n = 0, size_per_m = 0, size_per_mn = 0;
    htp_mm_hmx_get_2d_chunk_costs(weight_type, k, /*pipeline=*/false, aligned_tile_size,
                                  &size_per_n, &size_per_m, &size_per_mn);

    const size_t overhead = htp_mm_hmx_get_2d_overhead(/*pipeline=*/false, /*is_matmul_id=*/true);
    size_t m_chunk_n_rows = 0, n_chunk_n_cols = 0;
    if (htp_mm_hmx_compute_chunks(vtcm_budget, overhead, size_per_n, size_per_m, size_per_mn,
                           m_core_padded, n,
                           /*m_block_cost=*/(size_t) n * HTP_MM_HMX_COST_W_DEQUANT,
                           /*n_block_cost=*/(size_t) m_core_padded * HTP_MM_HMX_COST_A_CONVERT, &m_chunk_n_rows, &n_chunk_n_cols, &vtcm_used)) {
        FARF(ERROR, "hmx-mm-id-2d: VTCM too small : m %d k %d n %d budget %zu", m_core_padded, k, n, vtcm_budget);
        return -1;
    }

    const size_t weight_area_size = hex_align_up(n_chunk_n_cols * weight_row_stride, HTP_MM_HMX_TILE_SIZE);
    const size_t act_area_size    = hex_align_up(m_chunk_n_rows * vec_dot_size, HTP_MM_HMX_TILE_SIZE);
    const size_t output_area_size = hex_align_up(m_chunk_n_rows * n_chunk_n_cols * sizeof(__fp16), HTP_MM_HMX_TILE_SIZE);

    size_t scratch0_size = hex_align_up(n_chunk_n_cols * vec_dot_size, HTP_MM_HMX_TILE_SIZE);

    uint8_t *vtcm_ptr      = (uint8_t *) ctx->vtcm_base;
    __fp16  *vtcm_weight   = weight_area_size ? (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, weight_area_size) : NULL;
    __fp16  *vtcm_f16_act  = (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, act_area_size);
    __fp16  *vtcm_output   = (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, output_area_size);
    void    *vtcm_scratch0 = vtcm_seq_alloc(&vtcm_ptr, scratch0_size);
    __fp16  *vtcm_scales   = (__fp16 *) vtcm_seq_alloc(&vtcm_ptr, 256);

    vtcm_used = vtcm_ptr - (uint8_t *) ctx->vtcm_base;
    if (vtcm_used > vtcm_budget) {
        FARF(ERROR, "hmx-mm-id-2d: VTCM overflow: used %zu budget %zu", vtcm_used, vtcm_budget);
        return -1;
    }

    hmx_init_column_scales(vtcm_scales, Q6_V_vsplat_R(0x3c00));

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    hmx_matmul_job_t job;

    for (size_t mr = (size_t) m_start; mr < (size_t) m_end; mr += m_chunk_n_rows) {
        const size_t n_rows = hex_smin((size_t) m_end - mr, m_chunk_n_rows);
        const size_t n_row_tiles = hmx_ceil_div(n_rows, HTP_MM_HMX_TILE_N_ROWS);

        transfer_activation_chunk_gathered_threaded(
            ctx, vtcm_f16_act, activation, (int) mr, (int) n_rows, k,
            matrix_rows, cur_a, mapping_stride, ne11, act_nb1, act_nb2, cne1, n_threads, k_valid);

        // A0: Pre-fetch the first weight chunk (nc = 0)
        if (n > 0) {
            const size_t n_cols = hex_smin((size_t) n, n_chunk_n_cols);
            const uint32_t height = is_quant ? hmx_ceil_div(n_cols, 32) * n_k_tiles : n_cols;
            dma_queue_push(weight_dma, dma_make_data(vtcm_weight, weight),
                           dma_dst_stride, dma_src_stride, dma_width_bytes, height);
        }

        for (size_t nc = 0; nc < (size_t) n; nc += n_chunk_n_cols) {
            const size_t n_cols = hex_smin((size_t) n - nc, n_chunk_n_cols);
            const size_t n_col_tiles = hmx_ceil_div(n_cols, HTP_MM_HMX_TILE_N_COLS);

            // A: Wait for weight DMA
            void * curr_raw = (void *) dma_queue_pop(weight_dma).dst;

            // B: Weight Dequantize (Threaded)
            dequantize_tiled_weight_chunk_to_fp16_tiles(
                ctx, vtcm_scratch0, curr_raw,
                n_cols, k, row_stride, weight_type,
                n_k_tiles, n_k_tiles_div, dequant_worker_fn, n_threads
            );

            // Start weight DMA for the next chunk early
            const size_t nc_next = nc + n_chunk_n_cols;
            if (nc_next < (size_t) n) {
                const size_t n_cols_next = hex_smin((size_t) n - nc_next, n_chunk_n_cols);
                const uint32_t height_next = is_quant ? hmx_ceil_div(n_cols_next, 32) * n_k_tiles : n_cols_next;
                dma_queue_push(weight_dma, dma_make_data(curr_raw, weight + nc_next * weight_stride),
                               dma_dst_stride, dma_src_stride, dma_width_bytes, height_next);
            }

            // C: HMX Compute (Queue-based)
            hmx_matmul_job_init(&job, vtcm_output, vtcm_f16_act, vtcm_scratch0, vtcm_scales, n_row_tiles, n_col_tiles, k / HTP_MM_HMX_TILE_N_ROWS);
            hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &job));
            hmx_queue_pop(ctx->hmx_queue);

            // D: Output Store
            transfer_output_chunk_scattered_threaded(
                ctx, dst + nc, vtcm_output, (int) mr, (int) n_rows, (int) n_cols,
                matrix_rows, cur_a, mapping_stride, dst_nb1, dst_nb2, cne1, n_threads);
        }
    }

    return 0;
}

// --- Dispatchers and Public Entry Points ---

static int hmx_mm_op_matmul(struct htp_ops_context * octx, const struct htp_mm_kernel_params * kparams) {
    htp_matmul_tensors_preamble;

    int k = (int) src0->ne[0];
    int n = (int) src0->ne[1];
    const int m_total    = (int) act->ne[1];
    const uint32_t act_elem_size = (act->type == HTP_TYPE_F16) ? sizeof(__fp16) : sizeof(float);
    const int act_stride = (int) (act->nb[1] / act_elem_size);
    const int wgt_stride = (int)(src0->nb[1] / sizeof(__fp16));

    int m_start = 0;
    int m_rows  = m_total;
    if (octx->ctx->mdev.count > 1) {
        bool can_split = htp_tensor_can_row_partition(dst, sizeof(float)) &&
                         htp_tensor_can_row_partition(act, act_elem_size);
        if (src2 && src2->ne[1] > 1 && !htp_tensor_can_row_partition(src2, sizeof(float))) {
            can_split = false;
        }
        const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition((uint32_t) m_total, can_split ? 1 : 0, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
        m_start = (int) range.start;
        m_rows  = (int) range.count;
    }

    if (m_rows == 0) {
        return HTP_STATUS_OK;
    }

    dma_addr_t src2_addr = 0;
    size_t src2_bytes = 0;
    uint32_t src2_stride = 0;
    size_t src2_nb2 = 0;
    size_t src2_nb3 = 0;
    if (src2) {
        src2_stride = (src2->ne[1] == 1) ? 0 : (uint32_t) (src2->nb[1] / sizeof(float));
        src2_addr = src2->data + m_start * src2_stride * sizeof(float);
        src2_bytes = (size_t) kparams->vtcm_bias_size;
        src2_nb2 = (src2->ne[2] == 1) ? 0 : src2->nb[2];
        src2_nb3 = (src2->ne[3] == 1) ? 0 : src2->nb[3];
    }

    const int dst_stride = (int)(dst->nb[1] / sizeof(float));
    float       * dst_ptr = (float *) dst->data + m_start * dst_stride;
    // byte offset, act_stride is in activation elements (F16 or F32)
    const dma_addr_t act_addr = act->data + (size_t) m_start * act_stride * act_elem_size;

    int ret = -1;
    const int n_threads = kparams->n_threads;
    if (kparams->kernel_type == HTP_MM_KERNEL_HMX_F16_BATCHED) {
        hmx_mm_f16_f32_batched_params_t batch_params = {
            .dst             = dst_ptr,
            .bias_addr       = src2_addr,
            .bias_bytes      = src2_bytes,
            .act_dma_addr    = act_addr,
            .weight          = src0->data,
            .weight_dma      = octx->ctx->dma[0],
            .m               = m_rows,
            .k               = k,
            .n               = n,
            .act_stride      = act_stride,
            .act_elem_size = act_elem_size,
            .weight_stride   = wgt_stride,
            .dst_stride      = dst_stride,
            .bias_stride     = src2_stride,
            .ne02            = ne02,
            .ne03            = ne03,
            .ne12            = ne12,
            .ne13            = ne13,
            .src0_nb2        = src0->nb[2],
            .src0_nb3        = src0->nb[3],
            .act_nb2         = act->nb[2],
            .act_nb3         = act->nb[3],
            .dst_nb2         = dst->nb[2],
            .dst_nb3         = dst->nb[3],
            .bias_nb2        = src2_nb2,
            .bias_nb3        = src2_nb3,
            .r2              = (ne02 > 0) ? (ne12 / ne02) : 1,
            .r3              = (ne03 > 0) ? (ne13 / ne03) : 1,
            .div_r2          = kparams->div_r2,
            .div_r3          = kparams->div_r3,
        };
        ret = hmx_mm_f16_f32_batched(octx->ctx, &batch_params,
                                     kparams->m_chunk, kparams->n_chunk,
                                     kparams->pipeline, n_threads,
                                     kparams->n_act_threads,
                                     &kparams->div_n_act_threads,
                                     &kparams->div_ne00_padded,
                                     kparams->vtcm_size);
    } else {
        octx->ctx->md_wsplit = (src0->flags & HTP_TENSOR_MD_SPLIT) != 0;   // memdec (MDSPLIT)
        ret = hmx_mm_2d_f32(
            octx->ctx, octx->ctx->dma[0], dst_ptr, src2_addr, src2_bytes,
            act_addr, src0->data,
            m_rows, k, n, act_stride, act_elem_size, (int) src0->nb[1], (int) src0->type, (int) act->ne[0],
            dst_stride, src2_stride, (int)dst->ne[0],
            kparams->m_chunk, kparams->n_chunk, kparams->pipeline, n_threads,
            kparams->n_act_threads,
            &kparams->div_n_act_threads,
            &kparams->div_ne00_padded,
            kparams->tile_size, kparams->aligned_tile_size, kparams->vtcm_size
        );
        octx->ctx->md_wsplit = false;
    }

    if (ret != 0) {
        FARF(ERROR, "HMX matmul failed (ret=%d)\n", ret);
        return HTP_STATUS_INTERNAL_ERR;
    }
    return HTP_STATUS_OK;
}

static inline void htp_mm_tensor_collapse_rows(struct htp_tensor * c, const struct htp_tensor * t, uint32_t stride) {
    *c = *t;
    c->ne[1] = t->ne[1] * t->ne[2] * t->ne[3];
    c->ne[2] = 1;
    c->ne[3] = 1;
    c->nb[1] = stride;
    c->nb[2] = c->nb[1] * c->ne[1];
    c->nb[3] = c->nb[2];
}

MD_HOT(035) static int op_matmul_impl(struct htp_ops_context * octx) {
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;

    const int status = htp_mm_init_context(octx, kparams);
    if (status != HTP_STATUS_OK) {
        return status;
    }

    if (kparams->n_hmx) {
        return hmx_mm_op_matmul(octx, kparams);
    }

    return hvx_mm_matmul(octx);
}

// ---------------------------------------------------------------------------------------------------------------
// memdec (HTP_MD2_FWHT): MUL_MAT whose src0 is llama.cpp's orthonormal Walsh-Hadamard matrix (op hint
// GGML_HINT_SRC0_IS_HADAMARD, KV-cache rotation of quantized K/V) as a fast Walsh-Hadamard transform on HVX:
// y = H_n x per row, n = 32 * 2^k <= 256, f32. NOT bit-identical to the matmul (different summation order / rounding).
#define MD_FW_ADD(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(a, b))
#define MD_FW_SUB(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(a, b))
#define MD_FW_MUL(a, b) Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(a, b))
static inline HVX_Vector md_fwht_lanes(HVX_Vector v, uint32_t sl, HVX_VectorPred lo) {
    const HVX_Vector up = Q6_V_vror_VR(v, sl * 4);          // lane i <- v[i + s]
    const HVX_Vector dn = Q6_V_vror_VR(v, 128 - sl * 4);    // lane i <- v[i - s]
    return Q6_V_vmux_QVV(lo, MD_FW_ADD(v, up), MD_FW_SUB(dn, v));
}

static bool md_fwht_ok(const struct htp_ops_context * octx) {
    const struct htp_tensor * h = octx->src[0], * x = octx->src[1], * y = octx->dst;
    if (!h || !x || !y || h->type != HTP_TYPE_F32 || x->type != HTP_TYPE_F32 || y->type != HTP_TYPE_F32) return false;
    const uint32_t n = h->ne[0];
    if (h->ne[1] != n || (n != 32 && n != 64 && n != 128 && n != 256)) return false;
    if (x->ne[0] != n || y->ne[0] != n || x->nb[0] != 4 || y->nb[0] != 4) return false;
    if (x->ne[2] * x->ne[3] != 1 || y->ne[1] != x->ne[1] || y->ne[2] * y->ne[3] != 1) return false;
    if ((x->data & 127) || (y->data & 127) || (x->nb[1] & 127) || (y->nb[1] & 127)) return false;
    return true;
}

struct md_fwht_job {
    const struct htp_tensor * x, * y;
    uint32_t n, rows;
};

// R rows at once (independent chains interleave: the single-row transform is latency bound)
#define MD_FWHT_R 4
static inline void md_fwht_rows(const struct htp_tensor * x, const struct htp_tensor * y, uint32_t r0, uint32_t nr, uint32_t nv,
                                const HVX_VectorPred * lo, HVX_Vector sc) {
    HVX_Vector v[MD_FWHT_R][8];
    for (uint32_t k = 0; k < MD_FWHT_R; k++) {
        const HVX_Vector * xs = (const HVX_Vector *) (uintptr_t) (x->data + (size_t) (r0 + (k < nr ? k : 0)) * x->nb[1]);
        for (uint32_t i = 0; i < nv; i++) v[k][i] = xs[i];
    }
    for (uint32_t b = 0; b < 5; b++) {
        for (uint32_t i = 0; i < nv; i++) {
            for (uint32_t k = 0; k < MD_FWHT_R; k++) v[k][i] = md_fwht_lanes(v[k][i], 1u << b, lo[b]);
        }
    }
    for (uint32_t s = 1; s < nv; s *= 2) {            // strides 32, 64, 128 lanes: across vectors
        for (uint32_t i = 0; i < nv; i++) {
            if (i & s) continue;
            for (uint32_t k = 0; k < MD_FWHT_R; k++) {
                const HVX_Vector a = v[k][i], c = v[k][i + s];
                v[k][i]     = MD_FW_ADD(a, c);
                v[k][i + s] = MD_FW_SUB(a, c);
            }
        }
    }
    for (uint32_t k = 0; k < nr; k++) {
        HVX_Vector * ys = (HVX_Vector *) (uintptr_t) (y->data + (size_t) (r0 + k) * y->nb[1]);
        for (uint32_t i = 0; i < nv; i++) ys[i] = MD_FW_MUL(v[k][i], sc);
    }
}

static void md_fwht_thread(unsigned int nth, unsigned int ith, void * data) {
    const struct md_fwht_job * j = (const struct md_fwht_job *) data;
    static const int32_t lane[32] __attribute__((aligned(128))) = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 };
    const HVX_Vector li = *(const HVX_Vector *) lane;
    HVX_VectorPred lo[5];
    for (uint32_t b = 0; b < 5; b++) {
        lo[b] = Q6_Q_vcmp_eq_VwVw(Q6_V_vand_VV(li, Q6_V_vsplat_R(1 << b)), Q6_V_vzero());
    }
    const HVX_Vector sc = hvx_vec_splat_f32(1.0f / sqrtf((float) j->n));
    const uint32_t nv = j->n / 32;
    // rows split in contiguous chunks of MD_FWHT_R
    const uint32_t n_chunks = (j->rows + MD_FWHT_R - 1) / MD_FWHT_R;
    for (uint32_t c = ith; c < n_chunks; c += nth) {
        const uint32_t r0 = c * MD_FWHT_R;
        md_fwht_rows(j->x, j->y, r0, MIN(MD_FWHT_R, j->rows - r0), nv, lo, sc);
    }
}

static int md_fwht(struct htp_ops_context * octx) {
    struct md_fwht_job j = { octx->src[1], octx->dst, octx->src[0]->ne[0], octx->src[1]->ne[1] };
    const uint32_t nt = (octx->ctx->md_flags2 & HTP_MD2_FWHT1) ? 1 : MIN(octx->n_threads, (j.rows + 7) / 8);   // >= 8 rows per thread
    if (nt <= 1) {
        md_fwht_thread(1, 0, &j);
    } else {
        work_queue_run(octx->ctx->work_queue, md_fwht_thread, &j, nt);
    }
    return HTP_STATUS_OK;
}

MD_HOTZ
int op_matmul(struct htp_ops_context * octx) {
    if ((octx->ctx->md_flags2 & HTP_MD2_FWHT) && octx->op == HTP_OP_MUL_MAT && octx->op_params[1] == 1 /* GGML_HINT_SRC0_IS_HADAMARD */ &&
        md_fwht_ok(octx)) {
        return md_fwht(octx);   // memdec
    }
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;

    if (kparams->collapse) {
        const struct htp_tensor * act  = octx->src[1];
        const struct htp_tensor * dst  = octx->dst;
        const uint32_t s_act = (act->ne[1] > 1) ? act->nb[1] : ((act->ne[2] > 1) ? act->nb[2] : act->nb[3]);
        const uint32_t sd    = (dst->ne[1] > 1) ? dst->nb[1] : ((dst->ne[2] > 1) ? dst->nb[2] : dst->nb[3]);
        struct htp_tensor act_collapsed, dst_collapsed;
        htp_mm_tensor_collapse_rows(&act_collapsed, act, s_act);
        htp_mm_tensor_collapse_rows(&dst_collapsed, dst, sd);
        octx->src[1] = &act_collapsed;
        octx->dst    = &dst_collapsed;

        struct htp_tensor src2_collapsed;
        const struct htp_tensor * src2 = octx->src[2];
        if (src2 && (src2->ne[1] * src2->ne[2] * src2->ne[3] > 1)) {
            const uint32_t s2 = (src2->ne[1] > 1) ? src2->nb[1] : ((src2->ne[2] > 1) ? src2->nb[2] : src2->nb[3]);
            htp_mm_tensor_collapse_rows(&src2_collapsed, src2, s2);
            octx->src[2] = &src2_collapsed;
        }

        const int status = op_matmul_impl(octx);
        octx->src[1] = act;
        octx->dst    = dst;
        if (src2) {
            octx->src[2] = src2;
        }
        return status;
    }

    return op_matmul_impl(octx);
}

static int hmx_mm_op_matmul_id(
    struct htp_ops_context * octx,
    struct htp_mm_context * mmctx
) {
    const uint32_t *                matrix_row_counts = mmctx->matrix_row_counts;
    const struct mmid_row_mapping * matrix_rows       = mmctx->matrix_rows;
    htp_matmul_tensors_preamble;
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const int n_ids = octx->src[2]->ne[0];
    const int n_as  = ne02;

    const bool mdev_split = (octx->ctx->mdev.count > 1) && htp_tensor_can_row_partition(dst, sizeof(float));
    if (octx->ctx->mdev.count > 1 && !mdev_split && octx->ctx->mdev.idx > 0) {
        return HTP_STATUS_OK;
    }
    uint32_t n_active = 0;
    if (mdev_split) {
        for (uint32_t a = 0; a < (uint32_t) n_as; ++a) {
            if (matrix_row_counts[a] > 0) n_active++;
        }
    }
    const bool expert_split = mdev_split && (n_active >= octx->ctx->mdev.count);

    uint32_t target_dev = 0;
    for (uint32_t cur_a = 0; cur_a < (uint32_t) n_as; ++cur_a) {
        const int32_t cne1 = matrix_row_counts[cur_a];
        if (cne1 == 0) continue;

        const int m_padded = hex_align_up(cne1, 32);
        int m_start = 0, m_end = m_padded;
        if (expert_split) {
            const bool my_expert = (target_dev == octx->ctx->mdev.idx);
            if (++target_dev == octx->ctx->mdev.count) {
                target_dev = 0;
            }
            if (!my_expert) continue;
        } else if (mdev_split) {
            const bool can_split = (uint32_t) cne1 >= octx->ctx->mdev.count;
            const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition((uint32_t) m_padded, can_split ? 1 : 0, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
            m_start = (int) range.start;
            m_end   = (int) (range.start + range.count);
        }
        if (m_start >= m_end) continue;

        int ret = hmx_mm_id_2d_f32(octx->ctx, octx->ctx->dma[0], (float*) dst->data, (float*) act->data,
                                   src0->data + cur_a * nb02,
                                   cne1, ne00, ne01,
                                   ne10,
                                   ne11,
                                   nb11, nb12,
                                   nb1, nb2,
                                   (int) src0->nb[1], (int) src0->type,
                                   matrix_rows, cur_a, mmctx->mapping_stride,
                                   m_start, m_end, (int) octx->n_threads);
        if (ret != 0) {
            FARF(ERROR, "HMX matmul failed for expert %u, error %d\n", cur_a, ret);
            return HTP_STATUS_NO_SUPPORT;
        }
    }

    return HTP_STATUS_OK;
}

static int hvx_mm_matmul_id(
    struct htp_ops_context * octx,
    struct htp_mm_context * mmctx,
    work_queue_func_t hvx_mmid_task_func
) {
    htp_matmul_tensors_preamble;
    const uint32_t src0_row_size_padded = mmctx->src0_row_size_padded;
    const uint32_t act_nrows            = mmctx->act_nrows;

    struct htp_thread_trace * tr = &octx->ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const struct htp_tensor * restrict ids = octx->src[2];
    const size_t src0_row_size = nb01;

    const uint32_t qk = QK_Q8_0_TILED;
    const uint32_t nb = (ne10 + qk - 1) / qk;
    const uint32_t total_nb = act_nrows * nb;

    work_queue_func_t quant_task_func;
    uint32_t n_quant_tasks = 1;
    if (act_nrows < octx->n_threads) {
        n_quant_tasks = MIN(total_nb, octx->n_threads);
        quant_task_func = htp_mm_act_quant_block_func(src0->type);
        for (uint32_t ith = 0; ith < n_quant_tasks; ++ith) {
            uint32_t ib_first = (total_nb * ith) / n_quant_tasks;
            uint32_t ib_last  = (total_nb * (ith + 1)) / n_quant_tasks;
            mmctx->quant_ib_first[ith] = ib_first;
            mmctx->quant_ib_last[ith]  = ib_last;
            mmctx->quant_r[ith]        = ib_first / nb;
            mmctx->quant_c[ith]        = ib_first % nb;
        }
    } else {
        n_quant_tasks = MIN(act_nrows, octx->n_threads);
        quant_task_func = htp_mm_act_quant_row_func(src0->type);
    }
    size_t act_row_size   = htp_mm_weight_has_offset(src0->type) ? htp_mm_q8_1_tiled_row_size(ne10) : htp_mm_q8_0_tiled_row_size(ne10);

    struct htp_mm_hvx_vtcm_layout L;
    htp_mm_hvx_vtcm_layout_build(&L, kparams->kernel_type, src0->type, ne10, act_nrows, octx->n_threads,
                                 0, src0_row_size, act_row_size, 0, kparams->n_prefetch, true, false);

    const size_t vtcm_size = L.total_bytes;

    FARF(HIGH, "matmul-id-%s : src0-spad-size %zu act-spad-size %zu bias-spad-size 0 dst-spad-size %zu (%zu)\n", mmctx->type,
         L.src0_bytes, L.act_bytes, L.dst_bytes, vtcm_size);

    FARF(HIGH, "matmul-id-%s : %ux%ux%ux%u * %ux%ux%ux%u (%ux%ux%ux%u) -> %ux%ux%ux%u (0x%p, 0x%p, 0x%p)\n", mmctx->type,
         src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3], act->ne[0], act->ne[1], act->ne[2], act->ne[3],
         ids->ne[0], ids->ne[1], ids->ne[2], ids->ne[3], dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3], src0->data,
         act->data, dst->data);

    // Make sure the reserved vtcm size is sufficient
    if (octx->ctx->vtcm_size < vtcm_size) {
        FARF(ERROR, "matmul-id-%s : current VTCM reservation %zu is too small, needed %zu\n", mmctx->type, octx->ctx->vtcm_size, vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;
    mmctx->vtcm_act      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act);
    mmctx->vtcm_src0     = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src0);
    mmctx->vtcm_bias     = NULL;
    mmctx->vtcm_dst      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_dst);
    mmctx->vtcm_act_raw  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act_raw);

    mmctx->vtcm_src0_stride    = src0_row_size_padded;
    mmctx->vtcm_act_stride     = act_row_size;
    mmctx->vtcm_act_raw_stride = hex_round_up(ne10 * sizeof(float), QK_Q8_0_TILED * sizeof(float));

    mmctx->vtcm_src0_size_per_thread = fastdiv(L.src0_bytes, &octx->n_threads_div);
    mmctx->vtcm_act_size_per_thread  = L.act_bytes;
    mmctx->vtcm_dst_size_per_thread  = fastdiv(L.dst_bytes, &octx->n_threads_div);

    mmctx->cur_m_start = 0;
    mmctx->cur_m_rows  = act_nrows;

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    hvx_mm_transfer_act_dma(octx, kparams, act, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, 0, act_nrows);

    mmctx->n_quant_rows_per_thread = (act_nrows + n_quant_tasks - 1) / n_quant_tasks;
    mmctx->n_quant_tasks = n_quant_tasks;
    work_queue_run(octx->ctx->work_queue, quant_task_func, mmctx, n_quant_tasks);

    work_queue_run(octx->ctx->work_queue, hvx_mmid_task_func, mmctx, octx->n_threads);

    return HTP_STATUS_OK;
}

static int hmx_mm_op_matmul_id_nx(
    struct htp_ops_context * octx,
    struct htp_mm_context * mmctx
) {
    const uint32_t *                matrix_row_counts = mmctx->matrix_row_counts;
    const struct mmid_row_mapping * matrix_rows       = mmctx->matrix_rows;
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_weights = kparams->n_weights;
    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict act  = octx->src[n_weights];
    const int n_as = src0->ne[2];

    bool mdev_split = (octx->ctx->mdev.count > 1);
    for (uint32_t p = 0; p < n_weights && mdev_split; ++p) {
        const struct htp_tensor * restrict dst = octx->dsts[p];
        mdev_split = htp_tensor_can_row_partition(dst, sizeof(float));
    }
    if (octx->ctx->mdev.count > 1 && !mdev_split && octx->ctx->mdev.idx > 0) {
        return HTP_STATUS_OK;
    }
    uint32_t n_active = 0;
    if (mdev_split) {
        for (uint32_t a = 0; a < (uint32_t) n_as; ++a) {
            if (matrix_row_counts[a] > 0) n_active++;
        }
    }
    const bool expert_split = mdev_split && (n_active >= octx->ctx->mdev.count);

    uint32_t target_dev = 0;
    for (uint32_t cur_a = 0; cur_a < (uint32_t) n_as; ++cur_a) {
        const int32_t cne1 = matrix_row_counts[cur_a];
        if (cne1 == 0) continue;

        const int m_padded = hex_align_up(cne1, 32);
        int m_start = 0, m_end = m_padded;
        if (expert_split) {
            const bool my_expert = (target_dev == octx->ctx->mdev.idx);
            if (++target_dev == octx->ctx->mdev.count) {
                target_dev = 0;
            }
            if (!my_expert) continue;
        } else if (mdev_split) {
            const bool can_split = (uint32_t) cne1 >= octx->ctx->mdev.count;
            const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition((uint32_t) m_padded, can_split ? 1 : 0, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
            m_start = (int) range.start;
            m_end   = (int) (range.start + range.count);
        }
        if (m_start >= m_end) continue;

        for (uint32_t p = 0; p < n_weights; ++p) {
            const struct htp_tensor * restrict src_w = octx->src[p];
            const struct htp_tensor * restrict dst   = octx->dsts[p];
            if (!src_w || !dst) continue;

            int ret = hmx_mm_id_2d_f32(octx->ctx, octx->ctx->dma[0], (float*) dst->data, (float*) act->data,
                                       src_w->data + cur_a * src_w->nb[2],
                                       cne1, src_w->ne[0], src_w->ne[1],
                                       act->ne[0],
                                       act->ne[1],
                                       act->nb[1], act->nb[2],
                                       dst->nb[1], dst->nb[2],
                                       (int) src_w->nb[1], (int) src_w->type,
                                       matrix_rows, cur_a, mmctx->mapping_stride,
                                       m_start, m_end, (int) octx->n_threads);
            if (ret != 0) {
                FARF(ERROR, "HMX matmul ID NX failed for expert %u weight %u, error %d\n", cur_a, p, ret);
                return HTP_STATUS_NO_SUPPORT;
            }
        }
    }

    return HTP_STATUS_OK;
}

static int hvx_mm_matmul_id_nx(
    struct htp_ops_context * octx,
    struct htp_mm_context * mmctx,
    work_queue_func_t hvx_mmid_task_func
) {
    const uint32_t src0_row_size_padded = mmctx->src0_row_size_padded;
    const uint32_t act_nrows            = mmctx->act_nrows;

    struct htp_thread_trace * tr = &octx->ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    const uint32_t n_weights = kparams->n_weights;
    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict act  = octx->src[n_weights];
    const struct htp_tensor * restrict ids  = octx->src[n_weights + 1];
    const size_t src0_row_size = src0->nb[1];

    const uint32_t qk = QK_Q8_0_TILED;
    const uint32_t nb = (act->ne[0] + qk - 1) / qk;
    const uint32_t total_nb = act_nrows * nb;

    work_queue_func_t quant_task_func;
    uint32_t n_quant_tasks = 1;
    if (act_nrows < octx->n_threads) {
        n_quant_tasks = MIN(total_nb, octx->n_threads);
        quant_task_func = htp_mm_act_quant_block_func(src0->type);
        for (uint32_t ith = 0; ith < n_quant_tasks; ++ith) {
            uint32_t ib_first = (total_nb * ith) / n_quant_tasks;
            uint32_t ib_last  = (total_nb * (ith + 1)) / n_quant_tasks;
            mmctx->quant_ib_first[ith] = ib_first;
            mmctx->quant_ib_last[ith]  = ib_last;
            mmctx->quant_r[ith]        = ib_first / nb;
            mmctx->quant_c[ith]        = ib_first % nb;
        }
    } else {
        n_quant_tasks = MIN(act_nrows, octx->n_threads);
        quant_task_func = htp_mm_act_quant_row_func(src0->type);
    }
    size_t act_row_size  = htp_mm_weight_has_offset(src0->type) ? htp_mm_q8_1_tiled_row_size(act->ne[0]) : htp_mm_q8_0_tiled_row_size(act->ne[0]);

    struct htp_mm_hvx_vtcm_layout L;
    htp_mm_hvx_vtcm_layout_build(&L, kparams->kernel_type, src0->type, act->ne[0], act_nrows, octx->n_threads,
                                 0, src0_row_size, act_row_size, 0, kparams->n_prefetch, true, false);

    const size_t vtcm_size = L.total_bytes;

    if (octx->ctx->vtcm_size < vtcm_size) {
        FARF(ERROR, "matmul-id-nx: current VTCM reservation %zu is too small, needed %zu\n",
             octx->ctx->vtcm_size, vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;
    mmctx->vtcm_src0     = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src0);
    mmctx->vtcm_act      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act);
    mmctx->vtcm_dst      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_dst);
    mmctx->vtcm_act_raw  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act_raw);

    mmctx->vtcm_src0_stride    = 0;
    mmctx->vtcm_act_stride     = act_row_size;
    mmctx->vtcm_act_raw_stride = hex_round_up(act->ne[0] * sizeof(float), QK_Q8_0_TILED * sizeof(float));

    mmctx->vtcm_src0_size_per_thread = fastdiv(L.src0_bytes, &octx->n_threads_div);
    mmctx->vtcm_act_size_per_thread  = L.act_bytes;
    mmctx->vtcm_dst_size_per_thread  = fastdiv(L.dst_bytes, &octx->n_threads_div);

    mmctx->cur_m_start = 0;
    mmctx->cur_m_rows  = act_nrows;

    FARF(HIGH, "matmul-id-nx: src0 %d:%d:%d type %s nrows %u, act %d:%d:%d nrows %u, vtcm %zu/%zu, threads %d\n",
         src0->ne[0], src0->ne[1], src0->ne[2], mmctx->type, src0->ne[1],
         act->ne[0], act->ne[1], act->ne[2], act_nrows,
         L.total_bytes, octx->ctx->vtcm_size, octx->n_threads);

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    hvx_mm_transfer_act_dma(octx, kparams, act, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, 0, act_nrows);

    mmctx->n_quant_rows_per_thread = (act_nrows + n_quant_tasks - 1) / n_quant_tasks;
    mmctx->n_quant_tasks           = n_quant_tasks;
    work_queue_run(octx->ctx->work_queue, quant_task_func, mmctx, n_quant_tasks);

    work_queue_run(octx->ctx->work_queue, hvx_mmid_task_func, mmctx, octx->n_threads);

    return HTP_STATUS_OK;
}

static inline void scan_expert_ids_n(
    const struct htp_tensor * ids,
    const uint32_t n_ids,
    uint32_t n_as,
    uint32_t * counts,
    struct mmid_row_mapping * matrix_rows,
    uint32_t mapping_stride
) {
    const size_t ids_nb1 = ids->nb[1];
    const uint8_t * ids_data = (const uint8_t *) ids->data;

    for (uint32_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
        const int32_t * row_ptr = (const int32_t *) (ids_data + iid1 * ids_nb1);
        for (uint32_t id = 0; id < n_ids; ++id) {
            const int32_t i02 = row_ptr[id];
            if (i02 < 0) {
                continue;
            }
            assert(i02 < n_as);

            if (matrix_rows) {
                matrix_rows[i02 * mapping_stride + counts[i02]] = (struct mmid_row_mapping) { id, iid1 };
            }
            counts[i02] += 1;
        }
    }
}

static inline void scan_expert_ids(
    const struct htp_tensor * ids,
    uint32_t n_ids,
    uint32_t n_as,
    uint32_t * counts,
    struct mmid_row_mapping * matrix_rows,
    uint32_t mapping_stride
) {
    const size_t ids_nb0 = ids->nb[0];

    if (ids_nb0 == 4) {
        switch (n_ids) {
            case 8:  scan_expert_ids_n(ids, 8,     n_as, counts, matrix_rows, mapping_stride); break;
            case 4:  scan_expert_ids_n(ids, 4,     n_as, counts, matrix_rows, mapping_stride); break;
            case 2:  scan_expert_ids_n(ids, 2,     n_as, counts, matrix_rows, mapping_stride); break;
            default: scan_expert_ids_n(ids, n_ids, n_as, counts, matrix_rows, mapping_stride); break;
        }
    } else {
        // Strided fallback
        const size_t ids_nb1 = ids->nb[1];
        const uint8_t * ids_data = (const uint8_t *) ids->data;
        for (uint32_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
            const int32_t * row_ptr = (const int32_t *) (ids_data + iid1 * ids_nb1);
            for (uint32_t id = 0; id < n_ids; ++id) {
                const int32_t i02 = *(const int32_t *) ((const uint8_t *) row_ptr + id * ids_nb0);
                if (i02 < 0) {
                    continue;
                }
                assert(i02 < n_as);

                if (matrix_rows) {
                    matrix_rows[i02 * mapping_stride + counts[i02]] = (struct mmid_row_mapping) { id, iid1 };
                }
                counts[i02] += 1;
            }
        }
    }
}

int op_matmul_id(struct htp_ops_context * octx) {
    htp_matmul_tensors_preamble;

    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    struct htp_mm_context mmctx_struct = {0};
    struct htp_mm_context * mmctx = &mmctx_struct;

    const int status = htp_mm_init_context(octx, kparams);
    if (status != HTP_STATUS_OK) {
        return status;
    }

    struct htp_thread_trace * tr = &octx->ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    mmctx->octx = octx;
    mmctx->act = act;

    const struct htp_tensor * restrict ids = octx->src[2];
    if (htp_tensor_is_extended(ids) || htp_tensor_is_extended(act) || htp_tensor_is_extended(dst)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const size_t src0_row_size = nb01;
    const size_t dst_row_size  = nb1;

    const size_t src0_row_size_padded = hex_round_up(src0_row_size, 128);

    const uint32_t src0_nrows = ne01;  // per expert
    const uint32_t act_nrows  = ne11 * ne12 * ne13;

    // row groups
    const int n_ids = ids->ne[0];  // n_expert_used
    const int n_as  = ne02;        // n_expert

    uint8_t  * mapping_buf       = octx->ctx->ddr_spad_base;
    uint32_t   mapping_stride    = 1;
    uint32_t * matrix_row_counts = (uint32_t *) mapping_buf;
    struct mmid_row_mapping * matrix_rows = NULL;

    if (act_nrows > 1) {
        const size_t matrix_row_counts_size = n_as * sizeof(uint32_t);
        assert(octx->ctx->ddr_spad_size >= matrix_row_counts_size);

        hex_l2fetch_block((const void *) ids->data, ids->ne[1] * ids->nb[1]);

        memset(matrix_row_counts, 0, matrix_row_counts_size);
        scan_expert_ids(ids, n_ids, n_as, matrix_row_counts, NULL, 0);

        uint32_t max_count = hvx_reduce_max_i32((const uint8_t *) matrix_row_counts, n_as);
        mapping_stride = max_count > 0 ? max_count : 1;

        size_t matrix_row_map_size  = n_as * mapping_stride * sizeof(struct mmid_row_mapping);
        const size_t total_map_size = matrix_row_counts_size + matrix_row_map_size;

        if (total_map_size > octx->ctx->ddr_spad_size) {
            mapping_buf = memalign(128, total_map_size);
            if (!mapping_buf) {
                return HTP_STATUS_INTERNAL_ERR;
            }
        }

        matrix_row_counts = (uint32_t *) mapping_buf;
        matrix_rows       = (struct mmid_row_mapping *) (mapping_buf + matrix_row_counts_size);

        memset(matrix_row_counts, 0, n_as * sizeof(uint32_t));
        scan_expert_ids(ids, n_ids, n_as, matrix_row_counts, matrix_rows, mapping_stride);
    }

    mmctx->matrix_row_counts    = matrix_row_counts;
    mmctx->matrix_rows          = matrix_rows;
    mmctx->mapping_stride       = mapping_stride;
    mmctx->mm_div_ne11          = kparams->div_ne1;
    mmctx->src0_row_size_padded = src0_row_size_padded;
    mmctx->act_nrows            = act_nrows;
    mmctx->cur_m_start          = 0;
    mmctx->cur_m_rows           = act_nrows;

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    int s;
    if (kparams->n_hmx) {
        s = hmx_mm_op_matmul_id(octx, mmctx);
    } else {
        uint32_t src0_row_start = 0;
        uint32_t src0_row_end   = src0_nrows;
        if (octx->ctx->mdev.count > 1) {
            const bool can_split = htp_tensor_can_row_partition(dst, sizeof(float));
            const struct htp_tensor_mdev_range range = htp_tensor_mdev_partition(src0_nrows, can_split ? 32 : 0, octx->ctx->mdev.idx, octx->ctx->mdev.count, &octx->ctx->mdev.count_div);
            src0_row_start = range.start;
            src0_row_end   = range.start + range.count;
        }

        if (src0_row_start >= src0_row_end) {
            if (mapping_buf != octx->ctx->ddr_spad_base) {
                free(mapping_buf);
            }
            return HTP_STATUS_OK;
        }

        const uint32_t nrows = src0_row_end - src0_row_start;
        mmctx->src0_row_start = src0_row_start;
        mmctx->src0_row_end   = src0_row_end;

        mmctx->src0_nrows_per_thread = fastdiv(nrows + octx->n_threads - 1, &octx->n_threads_div);
        mmctx->src0_nrows_per_thread = hex_round_up(mmctx->src0_nrows_per_thread, 32);

        if (hvx_mm_init_vec_dot(mmctx, src0->type) == 0) {
            s = hvx_mm_matmul_id(octx, mmctx, act_nrows > 1 ? hvx_mm_id : hvx_mv_id);
        } else {
            s = HTP_STATUS_NO_SUPPORT;
        }
    }

    if (mapping_buf != octx->ctx->ddr_spad_base) {
        free(mapping_buf);
    }

    return s;
}

int op_matmul_id_nx(struct htp_ops_context * octx) {
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;
    struct htp_mm_context mmctx_struct = {0};
    struct htp_mm_context * mmctx = &mmctx_struct;

    const int status = htp_mm_init_context(octx, kparams);
    if (status != HTP_STATUS_OK) {
        return status;
    }

    struct htp_thread_trace * tr = &octx->ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    mmctx->octx = octx;
    const uint32_t n_weights = kparams->n_weights;
    const struct htp_tensor * restrict src0 = octx->src[0];
    const struct htp_tensor * restrict act  = octx->src[n_weights];
    const struct htp_tensor * restrict ids  = octx->src[n_weights + 1];
    if (htp_tensor_is_extended(ids) || htp_tensor_is_extended(act)) {
        return HTP_STATUS_NO_SUPPORT;
    }
    for (uint32_t p = 0; p < n_weights; p++) {
        if (htp_tensor_is_extended(octx->dsts[p])) {
            return HTP_STATUS_NO_SUPPORT;
        }
    }

    mmctx->act = act;

    const size_t src0_row_size = src0->nb[1];
    const size_t src0_row_size_padded = hex_round_up(src0_row_size, 128);

    const uint32_t act_nrows = act->ne[1] * act->ne[2] * act->ne[3];

    const int n_ids = ids->ne[0];
    const int n_as  = src0->ne[2];

    uint8_t  * mapping_buf       = octx->ctx->ddr_spad_base;
    uint32_t   mapping_stride    = 1;
    uint32_t * matrix_row_counts = (uint32_t *) mapping_buf;
    struct mmid_row_mapping * matrix_rows = NULL;

    if (act_nrows > 1) {
        const size_t matrix_row_counts_size = n_as * sizeof(uint32_t);
        assert(octx->ctx->ddr_spad_size >= matrix_row_counts_size);

        hex_l2fetch_block((const void *) ids->data, ids->ne[1] * ids->nb[1]);

        memset(matrix_row_counts, 0, matrix_row_counts_size);
        scan_expert_ids(ids, n_ids, n_as, matrix_row_counts, NULL, 0);

        uint32_t max_count = hvx_reduce_max_i32((const uint8_t *) matrix_row_counts, n_as);
        mapping_stride = max_count > 0 ? max_count : 1;

        size_t matrix_row_map_size  = n_as * mapping_stride * sizeof(struct mmid_row_mapping);
        const size_t total_map_size = matrix_row_counts_size + matrix_row_map_size;

        if (total_map_size > octx->ctx->ddr_spad_size) {
            mapping_buf = memalign(128, total_map_size);
            if (!mapping_buf) {
                return HTP_STATUS_INTERNAL_ERR;
            }
        }

        matrix_row_counts = (uint32_t *) mapping_buf;
        matrix_rows       = (struct mmid_row_mapping *) (mapping_buf + matrix_row_counts_size);

        memset(matrix_row_counts, 0, n_as * sizeof(uint32_t));
        scan_expert_ids(ids, n_ids, n_as, matrix_row_counts, matrix_rows, mapping_stride);
    }

    mmctx->matrix_row_counts    = matrix_row_counts;
    mmctx->matrix_rows          = matrix_rows;
    mmctx->mapping_stride       = mapping_stride;
    mmctx->mm_div_ne11          = kparams->div_ne1;
    mmctx->src0_row_size_padded = src0_row_size_padded;
    mmctx->act_nrows            = act_nrows;
    mmctx->cur_m_start          = 0;
    mmctx->cur_m_rows           = act_nrows;

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    int s;
    if (kparams->n_hmx) {
        s = hmx_mm_op_matmul_id_nx(octx, mmctx);
    } else {
        if (hvx_mm_init_vec_dot(mmctx, src0->type) == 0) {
            s = hvx_mm_matmul_id_nx(octx, mmctx, act_nrows > 1 ? hvx_mm_id_nx : hvx_mv_id_nx);
        } else {
            s = HTP_STATUS_NO_SUPPORT;
        }
    }

    if (mapping_buf != octx->ctx->ddr_spad_base) {
        free(mapping_buf);
    }

    return s;
}
MD_HOT(034) static int op_matmul_nx_impl(struct htp_ops_context * octx) {
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;

    const int status = htp_mm_init_context(octx, kparams);
    if (status != HTP_STATUS_OK) {
        return status;
    }

    if (kparams->n_hmx) {
        return hmx_mm_nx_2d_f32(octx, kparams);
    }

    struct htp_thread_trace * tr = &octx->ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_INIT, 0);

    const uint32_t n_weights = kparams->n_weights;

    const struct htp_tensor * restrict src0 = octx->src[0]; // first weight
    const struct htp_tensor * restrict act  = octx->src[n_weights]; // activation x

    bool is_repacked = (src0->type == HTP_TYPE_Q4_0 || src0->type == HTP_TYPE_Q4_1 ||
                        src0->type == HTP_TYPE_Q8_0 || src0->type == HTP_TYPE_IQ4_NL ||
                        src0->type == HTP_TYPE_MXFP4 || src0->type == HTP_TYPE_Q4_K ||
                        src0->type == HTP_TYPE_Q5_K || src0->type == HTP_TYPE_Q3_K ||
                        src0->type == HTP_TYPE_Q2_K);

    // memdec (MDSPLIT): all weights split or none; split kernels need Q4_0, even n_k and K = activation K
    uint32_t md_n_split = 0;
    for (uint32_t w = 0; w < n_weights; w++) md_n_split += (octx->src[w]->flags & HTP_TENSOR_MD_SPLIT) != 0;
    const bool md_split = md_n_split != 0;
    if (md_split && (md_n_split != n_weights || src0->type != HTP_TYPE_Q4_0 || src0->ne[0] != act->ne[0] || (src0->ne[0] / 32) % 2)) {
        return HTP_STATUS_NO_SUPPORT;
    }

    struct htp_mm_context mmctx_struct = {0};
    struct htp_mm_context * mmctx = &mmctx_struct;
    mmctx->octx = octx;
    mmctx->act  = act;

    const uint32_t act_nrows = act->ne[1] * act->ne[2] * act->ne[3];
    mmctx->act_nrows   = act_nrows;
    mmctx->cur_m_start = 0;
    mmctx->cur_m_rows  = act_nrows;

    const size_t src0_row_size = src0->nb[1];
    const size_t src0_row_size_padded = hex_round_up(src0_row_size, 128);

    if (hvx_mm_init_vec_dot(mmctx, src0->type) != 0) {
        return HTP_STATUS_NO_SUPPORT;
    }

    const uint32_t qk = QK_Q8_0_TILED;
    const uint32_t nb = (act->ne[0] + qk - 1) / qk;
    const uint32_t total_nb = act_nrows * nb;

    worker_callback_t quant_task_func;
    uint32_t n_quant_tasks = 1;
    if (act_nrows < octx->n_threads) {
        n_quant_tasks = MIN(total_nb, octx->n_threads);
        quant_task_func = htp_mm_act_quant_block_func(src0->type);
        for (uint32_t ith = 0; ith < n_quant_tasks; ++ith) {
            uint32_t ib_first = (total_nb * ith) / n_quant_tasks;
            uint32_t ib_last  = (total_nb * (ith + 1)) / n_quant_tasks;
            mmctx->quant_ib_first[ith] = ib_first;
            mmctx->quant_ib_last[ith]  = ib_last;
            mmctx->quant_r[ith]        = ib_first / nb;
            mmctx->quant_c[ith]        = ib_first % nb;
        }
    } else {
        n_quant_tasks = MIN(act_nrows, octx->n_threads);
        quant_task_func = htp_mm_act_quant_row_func(src0->type);
    }

    const size_t act_row_size = htp_mm_weight_has_offset(src0->type)
                               ? htp_mm_q8_1_tiled_row_size(act->ne[0])
                               : htp_mm_q8_0_tiled_row_size(act->ne[0]);

    struct htp_mm_hvx_vtcm_layout L;
    htp_mm_hvx_vtcm_layout_build(&L, kparams->kernel_type, src0->type, act->ne[0], act_nrows, octx->n_threads,
                                 0, src0_row_size, act_row_size, 0, kparams->n_prefetch, false, true);

    const size_t vtcm_size = L.total_bytes;
    const bool md_compact = octx->ctx->vtcm_size < vtcm_size && md_gemv_compact(octx, act_nrows, act->ne[0], act_row_size);

    if (octx->ctx->vtcm_size < vtcm_size && !md_compact) {
        FARF(ERROR, "matmul-nx: current VTCM reservation %zu is too small, needed %zu\n",
             octx->ctx->vtcm_size, vtcm_size);
        return HTP_STATUS_VTCM_TOO_SMALL;
    }

    uint8_t * const base = (uint8_t *) octx->ctx->vtcm_base;
    mmctx->vtcm_src0     = VTCM_LAYOUT_PTR(uint8_t, base, L.off_src0);
    mmctx->vtcm_act      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act);
    mmctx->vtcm_dst      = VTCM_LAYOUT_PTR(uint8_t, base, L.off_dst);
    mmctx->vtcm_act_raw  = VTCM_LAYOUT_PTR(uint8_t, base, L.off_act_raw);
    if (md_compact) { mmctx->vtcm_act = base; mmctx->vtcm_act_raw = base + hex_round_up(act_row_size, 128); mmctx->vtcm_src0 = mmctx->vtcm_dst = NULL; }

    mmctx->vtcm_src0_stride    = is_repacked ? 0 : src0_row_size_padded;
    mmctx->vtcm_act_stride     = act_row_size;
    mmctx->vtcm_act_raw_stride = hex_round_up(act->ne[0] * sizeof(float), QK_Q8_0_TILED * sizeof(float));

    mmctx->vtcm_src0_size_per_thread = fastdiv(L.src0_bytes, &octx->n_threads_div);
    mmctx->vtcm_act_size_per_thread  = L.act_bytes;
    mmctx->vtcm_dst_size_per_thread  = fastdiv(L.dst_bytes, &octx->n_threads_div);

    // Run fused matmul
    const uint32_t n_matmul_jobs = octx->n_threads;
    worker_callback_t matmul_job_func;
    if (is_repacked) {
        switch (src0->type) {
            case HTP_TYPE_Q4_0:   matmul_job_func = md_split ? hvx_mm_nx_2d_repacked_q4_0s : hvx_mm_nx_2d_repacked_q4_0;   break;
            case HTP_TYPE_Q4_1:
            case HTP_TYPE_Q4_K:   matmul_job_func = hvx_mm_nx_2d_repacked_q4_1;   break;
            case HTP_TYPE_Q5_K:   matmul_job_func = hvx_mm_nx_2d_repacked_q5_k;   break;
            case HTP_TYPE_Q3_K:   matmul_job_func = hvx_mm_nx_2d_repacked_q3_k;   break;
            case HTP_TYPE_Q2_K:   matmul_job_func = hvx_mm_nx_2d_repacked_q2_k;   break;
            case HTP_TYPE_Q8_0:   matmul_job_func = hvx_mm_nx_2d_repacked_q8_0;   break;
            case HTP_TYPE_IQ4_NL: matmul_job_func = hvx_mm_nx_2d_repacked_iq4nl;  break;
            case HTP_TYPE_MXFP4:  matmul_job_func = hvx_mm_nx_2d_repacked_mxfp4;  break;
            default:
                htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);
                return HTP_STATUS_NO_SUPPORT;
        }
    } else {
        matmul_job_func = hvx_mm_nx_2d;
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_INIT, 0);

    uint32_t n_jobs = n_matmul_jobs;
    struct md_pf_plan * mdp = md_pf_plan_for_op(octx->ctx->pf, octx->op_idx);
    if (mdp) {
        atomic_store_explicit(&octx->ctx->pf->gemv_active, 1, memory_order_release);
        matmul_job_func = md_gemv_consume_q4_0;
        mmctx->md_plan  = mdp;
        n_jobs          = octx->ctx->pf->n_consumers;
        mmctx->md_fastk = (octx->ctx->md_flags & HTP_MD_FASTK) && quant_task_func == quantize_f32_q8_0_tiled_block &&
                          octx->ctx->pf->md_act && mdp->n_k_tiles * MD4_KT_BYTES <= octx->ctx->pf->act_bytes;
        mmctx->md_act   = octx->ctx->pf->md_act;
        if (mmctx->md_fastk) {
            quant_task_func = md_quantize_f32_q8_0_tiled_block;
        }
    }

    if (mdp && octx->md_pre) {
        // memdec: producer op folded into this GEMV
        quant_task_func = md_fused_act(octx, mmctx, act->ne[0], quant_task_func);
    } else if (mdp && mmctx->md_fastk && quant_task_func == md_quantize_f32_q8_0_tiled_block && act_nrows == 1 && act->type == HTP_TYPE_F32 &&
               md_arena_hi != 0 && md_in_arena(act->data) && !(act->data & 127) && (act->ne[0] % QK_Q8_0_TILED) == 0) {
        // the activation row is in the arena (VTCM, 128-B aligned, whole 128-element blocks): the md4 quantizer reads it in place (no copy into
        // vtcm_act_raw; md4v_quantize_block_f32_q8_0 only loads its input). DMACOH[arena]: md_in_arena checked on the condition above
        mmctx->vtcm_act_raw = (uint8_t *) (uintptr_t) act->data;
    } else {
        hvx_mm_transfer_act_dma(octx, kparams, act, mmctx->vtcm_act_raw, mmctx->vtcm_act_raw_stride, 0, act_nrows);
    }

    mmctx->n_quant_rows_per_thread = (act_nrows + n_quant_tasks - 1) / n_quant_tasks;
    mmctx->n_quant_tasks = n_quant_tasks;
    const bool md_qf = mdp && (octx->ctx->md_f2 & HTP_F2_QFUSE) && n_quant_tasks <= n_jobs;
    if (!md_qf) work_queue_run(octx->ctx->work_queue, quant_task_func, mmctx, n_quant_tasks);

    if (md_qf) {
        md_gemv_run_q(octx, mmctx, quant_task_func, n_quant_tasks, matmul_job_func, n_jobs);
    } else if (mdp) {
        md_gemv_run(octx, mmctx, matmul_job_func, n_jobs);
    } else {
        work_queue_run(octx->ctx->work_queue, matmul_job_func, mmctx, n_jobs);
    }

    return HTP_STATUS_OK;
}

MD_HOTZ
int op_matmul_nx(struct htp_ops_context * octx) {
    const struct htp_mm_kernel_params * kparams = (const struct htp_mm_kernel_params *) octx->kernel_params;

    if (kparams->collapse) {
        const uint32_t n_weights = kparams->n_weights;
        const struct htp_tensor * act = octx->src[n_weights];
        const uint32_t s1 = (act->ne[1] > 1) ? act->nb[1] : ((act->ne[2] > 1) ? act->nb[2] : act->nb[3]);
        struct htp_tensor act_collapsed;
        struct htp_tensor dsts_collapsed[HTP_OP_MAX_OUTPUTS];
        const struct htp_tensor * orig_dsts[HTP_OP_MAX_OUTPUTS];

        htp_mm_tensor_collapse_rows(&act_collapsed, act, s1);
        octx->src[n_weights] = &act_collapsed;

        for (uint32_t p = 0; p < n_weights; p++) {
            orig_dsts[p] = octx->dsts[p];
            const struct htp_tensor * d = octx->dsts[p];
            const uint32_t sd = (d->ne[1] > 1) ? d->nb[1] : ((d->ne[2] > 1) ? d->nb[2] : d->nb[3]);
            htp_mm_tensor_collapse_rows(&dsts_collapsed[p], d, sd);
            octx->dsts[p] = &dsts_collapsed[p];
        }

        const int status = op_matmul_nx_impl(octx);

        octx->src[n_weights] = act;
        for (uint32_t p = 0; p < n_weights; p++) {
            octx->dsts[p] = orig_dsts[p];
        }
        return status;
    }

    return op_matmul_nx_impl(octx);
}

// ---------------------------------------------------------------------------------------------------------------
// memdec: GEMV tile-kernel microbenchmark (GGML_HEXAGON_DMABENCH=2). VTCM resident synthetic Q4_0 tiles
// (K = 1024), no DMA. Checks md_vec_dot_q4_0_{1t,2t} against tiled_vec_dot_q4_0_32x1 bit for bit and measures
// the aggregate weight-byte throughput of each kernel with T = 1..n_threads threads.
// ---------------------------------------------------------------------------------------------------------------

#define MDK_NROW 48   // tile rows (32 output rows each)
#define MDK_K    1024

struct mdk_job {
    uint8_t * tiles;
    uint8_t * aq_orig;
    uint8_t * aq_md;
    uint8_t * aq_md3;
    uint8_t * aq_md4;
    float *   out;      // per thread MDK_NROW * 32 floats
    uint32_t  variant;
    uint32_t  reps;
    uint8_t * tiles_s;  // split layout copy (ct-row slots of n_k x 640 B)
    uint8_t * tiles_c;  // packed 576-B tiles (T1D)
};

static void mdk_fn(unsigned int n, unsigned int i, void * data) {
    struct mdk_job * j = data;
    float * out = j->out + (size_t) i * MDK_NROW * 32;
    const uint32_t row_bytes = (MDK_K / 32) * 640;
    for (uint32_t r = 0; r < j->reps; r++) {
        if (j->variant == 0) {
            for (uint32_t c = 0; c < MDK_NROW; c++) {
                tiled_vec_dot_q4_0_32x1(MDK_K, out + c * 32, j->tiles + c * row_bytes, j->aq_orig, 32, NULL);
            }
        } else if (j->variant == 1) {
            for (uint32_t c = 0; c < MDK_NROW; c++) {
                md_vec_dot_q4_0_1t(MDK_K, out + c * 32, j->tiles + c * row_bytes, j->aq_md, 32);
            }
        } else if (j->variant == 2) {
            for (uint32_t c = 0; c < MDK_NROW; c += 2) {
                md_vec_dot_q4_0_2t(MDK_K, out + c * 32, out + c * 32 + 32, j->tiles + c * row_bytes,
                                   j->tiles + (c + 1) * row_bytes, j->aq_md, 32, 32);
            }
        } else if (j->variant == 3) {
            for (uint32_t c = 0; c < MDK_NROW; c++) {
                md3_vec_dot_q4_0_1t(MDK_K, out + c * 32, j->tiles + c * row_bytes, j->aq_md3, 32);
            }
        } else if (j->variant == 4) {
            for (uint32_t c = 0; c < MDK_NROW; c += 2) {
                md3_vec_dot_q4_0_2t(MDK_K, out + c * 32, out + c * 32 + 32, j->tiles + c * row_bytes,
                                    j->tiles + (c + 1) * row_bytes, j->aq_md3, 32, 32);
            }
        } else if (j->variant == 5) {
            for (uint32_t c = 0; c < MDK_NROW; c++) {
                md4_vec_dot_q4_0_1t(MDK_K, out + c * 32, j->tiles + c * row_bytes, j->aq_md4, 32);
            }
        } else if (j->variant == 6) {
            for (uint32_t c = 0; c < MDK_NROW; c += 2) {
                md4_vec_dot_q4_0_2t(MDK_K, out + c * 32, out + c * 32 + 32, j->tiles + c * row_bytes,
                                    j->tiles + (c + 1) * row_bytes, j->aq_md4, 32, 32);
            }
        } else if (j->variant == 7) {
            for (uint32_t c = 0; c < MDK_NROW; c += 4) {
                md4_vec_dot_q4_0_4t(MDK_K, out + c * 32, j->tiles + c * row_bytes, j->tiles + (c + 1) * row_bytes,
                                    j->tiles + (c + 2) * row_bytes, j->tiles + (c + 3) * row_bytes, j->aq_md4);
            }
        } else if (j->variant == 8) {   // md4 on the split layout
            for (uint32_t c = 0; c < MDK_NROW; c++) {
                md4_vec_dot_q4_0_1t_s(MDK_K, out + c * 32, j->tiles_s + c * row_bytes, j->aq_md4, 32);
            }
        } else if (j->variant == 9) {   // T1D: md4 on packed 576-B tiles (valign)
            for (uint32_t c = 0; c < MDK_NROW; c++) {
                md4_vec_dot_q4_0_1t_c(MDK_K, out + c * 32, j->tiles_c + c * (MDK_K / 32) * 576, j->aq_md4, 32);
            }
        } else if (j->variant == 10) {  // upstream kernel on the split layout
            for (uint32_t c = 0; c < MDK_NROW; c++) {
                tiled_vec_dot_q4_0s_32x1(MDK_K, out + c * 32, j->tiles_s + c * row_bytes, j->aq_orig, 32, NULL);
            }
        } else {                        // md4 split, one unaligned scale load per tile
            for (uint32_t c = 0; c < MDK_NROW; c++) {
                md4_vec_dot_q4_0_1t_s2(MDK_K, out + c * 32, j->tiles_s + c * row_bytes, j->aq_md4, 32);
            }
        }
    }
}

static uint32_t * mdk_put(uint32_t * w, uint32_t * end, uint32_t cs, uint32_t thr, uint32_t var, uint32_t desc, uint32_t val) {
    if (w + 4 > end) return w;
    w[0] = (cs << 16) | (thr & 0xffff); w[1] = var; w[2] = desc; w[3] = val;
    return w + 4;
}

uint32_t * md_kbench_run(struct htp_context * ctx, uint32_t * w, uint32_t * end) {
    uint8_t * base = ctx->vtcm_base;
    const uint32_t row_bytes = (MDK_K / 32) * 640;
    uint8_t * tiles   = base;                                     // 48 x 20 KiB
    float *   x       = (float *) (base + 1024 * 1024);
    uint8_t * aq_orig = base + 1024 * 1024 + 8 * 1024;
    uint8_t * aq_md   = base + 1024 * 1024 + 64 * 1024;
    float *   ref     = (float *) (base + 1024 * 1024 + 128 * 1024);
    float *   o1      = ref + MDK_NROW * 32;
    float *   o2      = o1 + MDK_NROW * 32;
    float *   outs    = (float *) (base + 2 * 1024 * 1024);       // n_threads x 6 KiB
    uint8_t * aq_md3  = base + 3 * 1024 * 1024;
    float *   o3      = (float *) (base + 3 * 1024 * 1024 + 64 * 1024);
    float *   o4      = o3 + MDK_NROW * 32;
    float *   o5      = o4 + MDK_NROW * 32;
    uint8_t * aq_md4  = base + 4 * 1024 * 1024;
    float *   o6      = (float *) (base + 4 * 1024 * 1024 + 64 * 1024);
    float *   o7      = o6 + MDK_NROW * 32;
    float *   o8      = o7 + MDK_NROW * 32;

    uint32_t s = 12345u;
    for (uint32_t c = 0; c < MDK_NROW * (MDK_K / 32); c++) {
        uint8_t * t = tiles + (size_t) c * 640;
        for (uint32_t b = 0; b < 512; b += 4) {
            s = s * 1664525u + 1013904223u;
            memcpy(t + b, &s, 4);
        }
        for (uint32_t r = 0; r < 32; r++) {
            s = s * 1664525u + 1013904223u;
            const uint16_t h = (uint16_t) (0x1400 + ((s >> 8) & 0x0fff));   // 2^-10 .. 2^-6
            memcpy(t + 512 + 2 * r, &h, 2);
        }
        memset(t + 576, 0, 64);
    }
    for (uint32_t k = 0; k < MDK_K; k++) {
        s = s * 1664525u + 1013904223u;
        x[k] = ((float) (int32_t) (s >> 8) - 8388608.0f) / 4194304.0f;   // (-2, 2)
    }
    quantize_row_f32_q8_0_tiled(x, aq_orig, MDK_K);
    md_quantize_row_f32_q8_0_tiled(x, aq_md, MDK_K);
    md3_quantize_row_f32_q8_0(x, aq_md3, MDK_K);
    md4_quantize_row_f32_q8_0(x, aq_md4, MDK_K);

    uint32_t bad1 = 0, bad2 = 0, first = 0xffffffffu;
    for (uint32_t c = 0; c < MDK_NROW; c++) {
        tiled_vec_dot_q4_0_32x1(MDK_K, ref + c * 32, tiles + c * row_bytes, aq_orig, 32, NULL);
        md_vec_dot_q4_0_1t(MDK_K, o1 + c * 32, tiles + c * row_bytes, aq_md, 32);
    }
    for (uint32_t c = 0; c < MDK_NROW; c += 2) {
        md_vec_dot_q4_0_2t(MDK_K, o2 + c * 32, o2 + c * 32 + 32, tiles + c * row_bytes, tiles + (c + 1) * row_bytes, aq_md, 32, 32);
    }
    for (uint32_t i = 0; i < MDK_NROW * 32; i++) {
        uint32_t a, b, d;
        memcpy(&a, ref + i, 4); memcpy(&b, o1 + i, 4); memcpy(&d, o2 + i, 4);
        if (a != b) { bad1++; if (first == 0xffffffffu) first = i; }
        if (a != d) { bad2++; if (first == 0xffffffffu) first = i | 0x10000; }
    }
    uint32_t r0, r1;
    memcpy(&r0, ref, 4); memcpy(&r1, ref + 77, 4);
    for (uint32_t c = 0; c < MDK_NROW; c++) {
        md3_vec_dot_q4_0_1t(MDK_K, o3 + c * 32, tiles + c * row_bytes, aq_md3, 32);
    }
    for (uint32_t c = 0; c < MDK_NROW; c += 2) {
        md3_vec_dot_q4_0_2t(MDK_K, o4 + c * 32, o4 + c * 32 + 32, tiles + c * row_bytes, tiles + (c + 1) * row_bytes, aq_md3, 32, 32);
    }
    for (uint32_t c = 0; c < MDK_NROW; c += 4) {
        const uint8_t * tp[4] = { tiles + c * row_bytes, tiles + (c + 1) * row_bytes, tiles + (c + 2) * row_bytes, tiles + (c + 3) * row_bytes };
        md3_vec_dot_q4_0_4t(MDK_K, o5 + c * 32, tp, aq_md3);
    }
    uint32_t bad3 = 0, bad4 = 0, bad5 = 0, first3 = 0xffffffffu;
    for (uint32_t i = 0; i < MDK_NROW * 32; i++) {
        uint32_t a, b3, b4, b5;
        memcpy(&a, ref + i, 4); memcpy(&b3, o3 + i, 4); memcpy(&b4, o4 + i, 4); memcpy(&b5, o5 + i, 4);
        if (a != b3) { bad3++; if (first3 == 0xffffffffu) first3 = i; }
        if (a != b4) bad4++;
        if (a != b5) bad5++;
    }
    for (uint32_t c = 0; c < MDK_NROW; c++) {
        md4_vec_dot_q4_0_1t(MDK_K, o6 + c * 32, tiles + c * row_bytes, aq_md4, 32);
    }
    for (uint32_t c = 0; c < MDK_NROW; c += 2) {
        md4_vec_dot_q4_0_2t(MDK_K, o7 + c * 32, o7 + c * 32 + 32, tiles + c * row_bytes, tiles + (c + 1) * row_bytes, aq_md4, 32, 32);
    }
    for (uint32_t c = 0; c < MDK_NROW; c += 4) {
        md4_vec_dot_q4_0_4t(MDK_K, o8 + c * 32, tiles + c * row_bytes, tiles + (c + 1) * row_bytes,
                            tiles + (c + 2) * row_bytes, tiles + (c + 3) * row_bytes, aq_md4);
    }
    uint32_t bad6 = 0, bad7 = 0, bad8 = 0, first5 = 0xffffffffu, first8 = 0xffffffffu;
    for (uint32_t i = 0; i < MDK_NROW * 32; i++) {
        uint32_t a, b5, b6, b7, b8;
        memcpy(&a, ref + i, 4); memcpy(&b5, o5 + i, 4); memcpy(&b6, o6 + i, 4); memcpy(&b7, o7 + i, 4); memcpy(&b8, o8 + i, 4);
        if (a != b5 && first5 == 0xffffffffu) first5 = i;
        if (a != b6) bad6++;
        if (a != b7) bad7++;
        if (a != b8) { bad8++; if (first8 == 0xffffffffu) first8 = i; }
    }
    {
        // vectorized md4 quantizer vs the scalar-assembled reference (byte compare)
        uint8_t * aq_v = base + 5 * 1024 * 1024;
        const uint32_t nbytes = (MDK_K / 32) * MD4_KT_BYTES;
        for (uint32_t i = 0; i < MDK_K / QK_Q8_0_TILED; i++) {
            md4v_quantize_block_f32_q8_0(x + i * QK_Q8_0_TILED, aq_v + i * 4 * MD4_KT_BYTES);
        }
        uint32_t badq = 0, firstq = 0xffffffffu;
        for (uint32_t i = 0; i < nbytes; i++) {
            if (aq_v[i] != aq_md4[i]) { badq++; if (firstq == 0xffffffffu) firstq = i; }
        }
        w = mdk_put(w, end, 30, 8, badq, firstq, nbytes);
    }
    w = mdk_put(w, end, 30, 6, bad6, bad7, bad8);
    w = mdk_put(w, end, 30, 7, first5, first8, 0);
    w = mdk_put(w, end, 30, 0, bad1, bad2, first);
    w = mdk_put(w, end, 30, 3, bad3, bad4, bad5);
    {
        uint32_t b3;
        memcpy(&b3, o3 + (first3 == 0xffffffffu ? 0 : first3), 4);
        w = mdk_put(w, end, 30, 4, first3, b3, 0);
    }
    w = mdk_put(w, end, 30, 1, r0, r1, 0);   // sample reference bits (sanity: not all zero)

    // (HTP_MD3_B8): split / packed copies of the same tile-rows; bit compare against the 640-B layout kernels and the
    // HMX dequant task (first 2 tile-rows)
    const bool b8 = (ctx->md_fask_blocks & HTP_MD3_B8) != 0;
    uint8_t * tiles_s = base + 6 * 1024 * 1024;                       // 48 x 20 KiB slots
    uint8_t * tiles_c = base + 7 * 1024 * 1024 + 64 * 1024;           // 48 x 18 KiB
    if (b8) {
        const uint32_t nk = MDK_K / 32;
        for (uint32_t c = 0; c < MDK_NROW; c++) {
            for (uint32_t kt = 0; kt < nk; kt++) {
                const uint8_t * t = tiles + (size_t) c * row_bytes + kt * 640;
                memcpy(tiles_s + (size_t) c * row_bytes + kt * 512, t, 512);
                memcpy(tiles_s + (size_t) c * row_bytes + nk * 512 + kt * 64, t + 512, 64);
                memcpy(tiles_c + (size_t) c * nk * 576 + kt * 576, t, 576);
            }
        }
        float * os = (float *) (base + 7 * 1024 * 1024);
        float * oc = os + MDK_NROW * 32;
        float * ob = oc + MDK_NROW * 32;
        for (uint32_t c = 0; c < MDK_NROW; c++) {
            md4_vec_dot_q4_0_1t_s(MDK_K, os + c * 32, tiles_s + c * row_bytes, aq_md4, 32);
            md4_vec_dot_q4_0_1t_c(MDK_K, oc + c * 32, tiles_c + c * nk * 576, aq_md4, 32);
            tiled_vec_dot_q4_0s_32x1(MDK_K, ob + c * 32, tiles_s + c * row_bytes, aq_orig, 32, NULL);
        }
        float * o2s = ob + MDK_NROW * 32;
        for (uint32_t c = 0; c < MDK_NROW; c++) md4_vec_dot_q4_0_1t_s2(MDK_K, o2s + c * 32, tiles_s + c * row_bytes, aq_md4, 32);
        uint32_t bs = 0, bc = 0, bb = 0, bs6 = 0, bs2 = 0;
        for (uint32_t i = 0; i < MDK_NROW * 32; i++) {
            uint32_t a, x6, xs, xc, xb, x2;
            memcpy(&a, ref + i, 4); memcpy(&x6, o6 + i, 4); memcpy(&xs, os + i, 4); memcpy(&xc, oc + i, 4); memcpy(&xb, ob + i, 4);
            memcpy(&x2, o2s + i, 4);
            bs += xs != a; bc += xc != a; bb += xb != a; bs6 += xs != x6; bs2 += x2 != a;
        }
        w = mdk_put(w, end, 32, 0, bs, bc, bb);      // split md4 / packed md4 / split base vs the base 640-B kernel
        w = mdk_put(w, end, 32, 1, bs6, bs2, MDK_NROW * 32);
        // HMX dequant: 640-B task vs split task on the first 2 tile-rows (2 x 32 tiles of 32 x 32 fp16)
        __fp16 * d0 = (__fp16 *) (base + 5 * 1024 * 1024 + 64 * 1024);   // 128 KiB each
        __fp16 * d1 = d0 + 64 * 1024;
        tiled_dequantize_state_t st;
        memset(&st, 0, sizeof(st));
        st.n_k_tiles = nk; st.n_k_tiles_div = init_fastdiv_values(nk);
        st.tile_size = 576; st.aligned_tile_size = 640;
        st.traces = ctx->trace; st.n_tot_tiles = 2 * nk; st.n_tiles_per_task = 2 * nk; st.n_tasks = 1;
        st.src = tiles; st.dst = d0;
        dequantize_tiled_worker_loop_q4_0(1, 0, &st);     // (the worker loops, so the tasks stay inlined as in production)
        st.src = tiles_s; st.dst = d1;
        dequantize_tiled_worker_loop_q4_0s(1, 0, &st);
        uint32_t bd = 0;
        for (uint32_t i = 0; i < 2 * nk * 1024; i++) bd += ((const uint16_t *) d0)[i] != ((const uint16_t *) d1)[i];
        w = mdk_put(w, end, 32, 2, bd, 2 * nk * 1024, 0);
    }

    struct mdk_job j;
    j.tiles = tiles; j.aq_orig = aq_orig; j.aq_md = aq_md; j.aq_md3 = aq_md3; j.aq_md4 = aq_md4; j.out = outs; j.reps = 20;
    j.tiles_s = tiles_s; j.tiles_c = tiles_c;
    for (uint32_t v = 0; v < (b8 ? 12u : 8u); v++) {
        if (v == 3 || v == 4) continue; // md3 (scalar VTCM loads) is slow
        for (uint32_t T = 1; T <= ctx->n_threads; T++) {
            j.variant = v;
            const uint64_t t0 = HAP_perf_get_qtimer_count();
            work_queue_run(ctx->work_queue, mdk_fn, &j, T);
            const uint64_t t1 = HAP_perf_get_qtimer_count();
            const uint64_t bytes = (uint64_t) T * j.reps * MDK_NROW * (MDK_K / 32) * 576;
            w = mdk_put(w, end, 31, T, v, 0, (uint32_t) (bytes * 19200ull / ((t1 - t0) * 1000ull)));
        }
    }
    return w;
}

// schedule interpreter (md-sched.c): the production Q4_0 split-layout GEMV tile kernel and the md4 activation quantizer, unchanged, called through plain functions
MD_HOTZ
void md_ext_quant_act_md4(float * x, uint8_t * y, uint32_t k) { md4_quantize_row_f32_q8_0(x, y, k); }
void md_ext_gemv_q4_split_tile(uint32_t k, float * s, const void * tile, const void * act, uint32_t valid) { md4_vec_dot_q4_0_1t_s2(k, s, tile, act, valid); }

// MDHMXBENCH (GGML_HEXAGON_HMXBENCH=1): VTCM-resident microbenchmarks, no DMA. Records: cs 90 = HMX fp16 GEMM job (core_dot_chunk_fp16, the production job)
// thr = row tiles, var = col tiles << 16 | dot tiles, desc = jobs, val = qtimer ticks (19.2 MHz) of all jobs, pipelined two slots deep like the prefill loop;
// cs 91 = HVX Q4_0 split tile-row -> fp16 tile dequant (the production task loop), thr = threads, var = n_k_tiles, desc = tiles per rep x reps, val = ticks
uint32_t * md_hmxbench_run(struct htp_context * ctx, uint32_t * w, uint32_t * end) {
    uint8_t * base = ctx->vtcm_base;
    const size_t vsz = ctx->vtcm_size;
    // --- HMX ---
    static const uint32_t shp[][3] = { { 4, 8, 64 }, { 8, 4, 64 }, { 4, 4, 64 }, { 2, 8, 64 }, { 4, 8, 32 }, { 4, 8, 128 }, { 1, 8, 64 }, { 4, 16, 32 } };
    if (!ctx->hmx_queue) { w = mdk_put(w, end, 90, 0, 0, 0, 0xffffffffu); }
    else {
        hmx_queue_wakeup(ctx->hmx_queue); ctx->md_hmx_awake = true;
        for (uint32_t si = 0; si < sizeof(shp) / sizeof(shp[0]); si++) {
            const uint32_t R = shp[si][0], C = shp[si][1], D = shp[si][2];
            const size_t act_b = (size_t) R * D * 2048, w_b = (size_t) C * D * 2048, out_b = (size_t) R * C * 2048;
            if (act_b + w_b + out_b + 4096 > vsz) { w = mdk_put(w, end, 90, R, (C << 16) | D, 0, 0xfffffffeu); continue; }
            uint8_t * act = base, * wt = base + act_b, * out = base + act_b + w_b, * scl = out + out_b;
            uint32_t s = 777u;
            for (size_t b = 0; b < act_b + w_b; b += 4) { s = s * 1664525u + 1013904223u; const uint32_t v = 0x20002000u | (s & 0x07ff07ffu); memcpy(act + b, &v, 4); }   // small positive fp16
            hmx_init_column_scales(scl, Q6_V_vsplat_R(0x3c00));
            hmx_matmul_job_t job[2];
            for (int i = 0; i < 2; i++) hmx_matmul_job_init(&job[i], (__fp16 *) out, (const __fp16 *) act, (const __fp16 *) wt, (const __fp16 *) scl, R, C, D);
            const uint32_t reps = 64;
            for (uint32_t i = 0; i < 4; i++) { hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &job[i & 1])); if (i) hmx_queue_pop(ctx->hmx_queue); }
            hmx_queue_pop(ctx->hmx_queue);
            const uint64_t t0 = HAP_perf_get_qtimer_count();
            for (uint32_t i = 0; i < reps; i++) {
                hmx_queue_push(ctx->hmx_queue, hmx_queue_make_desc(hmx_matmul_worker_fn, &job[i & 1]));
                if (i) hmx_queue_pop(ctx->hmx_queue);
            }
            hmx_queue_pop(ctx->hmx_queue);
            const uint64_t t1 = HAP_perf_get_qtimer_count();
            w = mdk_put(w, end, 90, R, (C << 16) | D, reps, (uint32_t) (t1 - t0));
        }
    }
    // --- HVX dequant ---
    {
        const uint32_t nk = 64, nct = 8, ntiles = nk * nct;
        uint8_t * raw = base;                                   // nct x nk x 640 B
        __fp16 * dst = (__fp16 *) (base + 512 * 1024);         // ntiles x 2 KiB
        if ((size_t) 512 * 1024 + (size_t) ntiles * 2048 > vsz) { w = mdk_put(w, end, 91, 0, nk, 0, 0xfffffffeu); return w; }
        uint32_t s = 4242u;
        for (size_t b = 0; b < (size_t) nct * nk * 640; b += 4) { s = s * 1664525u + 1013904223u; memcpy(raw + b, &s, 4); }
        for (uint32_t c = 0; c < nct * nk; c++) { uint8_t * sc = raw + (size_t) (c / nk) * nk * 640 + nk * 512 + (c % nk) * 2; (void) sc; }
        for (uint32_t ct = 0; ct < nct; ct++) for (uint32_t k = 0; k < nk * 32; k++) { const uint16_t h = (uint16_t) (0x1400 + (k & 0x3ff)); memcpy(raw + (size_t) ct * nk * 640 + nk * 512 + k * 2, &h, 2); }   // finite scales
        tiled_dequantize_state_t st;
        memset(&st, 0, sizeof(st));
        st.n_k_tiles = nk; st.n_k_tiles_div = init_fastdiv_values(nk);
        st.tile_size = 576; st.aligned_tile_size = 640;
        st.traces = ctx->trace; st.n_tot_tiles = ntiles; st.n_tiles_per_task = 16; st.n_tasks = ntiles / 16;
        st.src = raw; st.dst = dst;
        for (uint32_t T = 1; T <= ctx->n_threads && T <= 6; T++) {
            const uint32_t reps = 40;
            work_queue_run(ctx->work_queue, dequantize_tiled_worker_loop_q4_0s, &st, T);
            const uint64_t t0 = HAP_perf_get_qtimer_count();
            for (uint32_t i = 0; i < reps; i++) work_queue_run(ctx->work_queue, dequantize_tiled_worker_loop_q4_0s, &st, T);
            const uint64_t t1 = HAP_perf_get_qtimer_count();
            w = mdk_put(w, end, 91, T, nk, ntiles * reps, (uint32_t) (t1 - t0));
        }
    }
    return w;
}

