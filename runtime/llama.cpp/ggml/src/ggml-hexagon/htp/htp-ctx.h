#ifndef HTP_CTX_H
#define HTP_CTX_H

#include "dma-queue.h"
#include "hmx-queue.h"
#include "htp-ops.h"
#include "hex-profile.h"
#include "work-queue.h"
#include "hex-fastdiv.h"
#include "memdec.h"

#include <assert.h>
#include <dspqueue.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdbool.h>

#ifndef HTP_MAX_NTHREADS
#define HTP_MAX_NTHREADS 10
#endif

#define HTP_MAX_MMAPS        64
#define HTP_MAX_DIRTY_RANGES 64

// Memory mapping
struct htp_mmap {
    uint64_t size;
    uint64_t base;
    uint32_t fd;
    uint32_t flags;
};

struct htp_dirty_range {
    uint32_t start;
    uint32_t end;
};

// Scratchpad state
struct htp_spad {
    const struct htp_tensor * src;             // original src of the data (for reuse)
    uint8_t *                 data;            // pointer to an area in vtcm
    uint32_t                  stride;          // stride used inside this spad
    uint32_t                  size;            // total size
    uint32_t                  size_per_thread; // size per thread
};

struct htp_mdev_group {
    uint16_t              idx;
    uint16_t              count;
    struct fastdiv_values count_div;
    uint8_t *             fence_base;
    uint32_t              fence_seq;
};

struct htp_context;

// Context while processing an Op
// TODO: fold this into the main context
struct htp_ops_context {
    struct htp_context * ctx;

    enum htp_op_code    op; // FIXME: rename to opcode
    int32_t             op_params[HTP_OP_MAX_PARAMS];
    int32_t             kernel_params[HTP_OP_MAX_KERN_PARAMS];

    const struct htp_tensor * src[HTP_OP_MAX_INPUTS];
    union {
        const struct htp_tensor * dst;
        const struct htp_tensor * dsts[HTP_OP_MAX_OUTPUTS];
    };

    // TODO convert these to an array
    struct htp_spad src0_spad;
    struct htp_spad src1_spad;
    struct htp_spad src2_spad;
    struct htp_spad src3_spad;
    struct htp_spad dst_spad;

    uint32_t              flags;
    uint32_t              n_threads;
    struct fastdiv_values n_threads_div;
    int                   status;
    uint32_t              op_idx;   // memdec: index of the op in the batch
    const struct htp_op_desc * md_pre;  // memdec: previous (skipped) op folded into this one, NULL = none
    const struct htp_tensor *  md_tens; // memdec: tensor table of the batch (resolves md_pre->src/dst)
};

// memdec: tensors of the folded op
static inline const struct htp_tensor * htp_md_pre_src(const struct htp_ops_context * octx, uint32_t k) {
    const uint16_t i = octx->md_pre->src[k];
    return i == 0xffff ? NULL : octx->md_tens + i;
}
static inline const struct htp_tensor * htp_md_pre_dst(const struct htp_ops_context * octx) {
    const uint16_t i = octx->md_pre->dst[0];
    return i == 0xffff ? NULL : octx->md_tens + i;
}

// Main context for htp DSP backend
struct htp_context {
    dspqueue_t             dsp_queue;

    struct htp_mmap        mmap[HTP_MAX_MMAPS];
    dma_queue_t            dma[HTP_MAX_NTHREADS];
    struct htp_thread_trace trace[HTP_MAX_NTHREADS + 1];
    work_queue_t           work_queue;
    hmx_queue_t            hmx_queue;

    uint32_t               n_threads;
    struct fastdiv_values  n_threads_div;
    struct fastdiv_values  n_threads_m1_div;  // memdec: for n_threads - 1 (dedicated DMA agent)

    int                    thread_id;
    int                    thread_prio;

    bool                   hmx_enabled;
    bool                   etm;
    uint32_t               profiler;

    uint8_t *              vtcm_base;
    size_t                 vtcm_size;        // VTCM usable by ops (total minus the memdec prefetch region)
    size_t                 vtcm_size_total;  // memdec: whole VTCM page
    uint8_t *              pf_base;          // memdec: reserved prefetch region (top of VTCM), NULL if none
    size_t                 pf_size;
    uint32_t               md_flags;         // memdec: HTP_MD_* of the current batch
    uint32_t               md_qcap;          // memdec: agent in-flight cap (bytes)
    uint32_t               md_warm;          // memdec: HTP_MD3_WARM level (req md_qcap bits 30..31): 1 code l2fetch, 2 page touch, 3 both
    uint32_t               md_flags2;        // memdec: HTP_MD2_* of the current batch
    uint32_t               md_plan_id;       // memdec: host batch id (htp_opbatch_req.md_rsv)
    uint32_t               md_f2;            // memdec F2: HTP_F2_* of the current batch
    uint32_t               md_ring;          // memdec: HTP_RING_* of the current batch
    uint32_t               md_tail;          // memdec TAIL: HTP_TAIL_* of the current batch
    uint32_t               md_tail2;         // MX: HTP_T2_* of the current batch (request md_tail2: the Llama-tree step options)
    uint32_t               md_apoll;         // agent poll word of the current batch (request md_tail2_rsv, HTP_APOLL_*)
    uint32_t               md_arena;         // arena bytes of the decode batch (htp_opbatch_req.md_tail_rsv, plan vtcm.arena; 0 = off)
    uint32_t               md_sd;            // static-row placement of the decode batch (htp_opbatch_req.md_ring_rsv bits 1..5 = md_qtab.sd; 0 = legacy side reads)
    uint32_t               md_cwb;           // bytes of the persistent conv-window area (md_ring_rsv bits 11..18 x 4 KiB = plan vtcm.conv_wb)
    uint32_t               md_grb;           // bytes of the GDN record double buffer (md_ring_rsv bits 19..27 x 4 KiB = plan vtcm.gdn_rec_buf)
    uint64_t               md_kvt_cbase;     // (qwen35.kv_tiled): DSP address range of the KV cache buffer and the byte offset of its tile shadow (0 = off)
    uint64_t               md_kvt_cend;
    int64_t                md_kvt_delta;
    uint32_t               md_kvt_epoch;     // cache epoch of this batch (request md_kvt_epoch)
    uint32_t               md_kvt_err;       // shadow / cache buffer missing or of a different size (the decode FA dies with reason 96)
    uint32_t               md_sres;          // bytes of the resident static area of a Qwen3.5 step plan (request md_sres = plan vtcm.static): the reserve's MDC_STAT
    uint32_t               md_islot;         // bytes of the armed step's two private input slots on a Qwen3.5 step plan (request md_qtab_rsv = plan vtcm.islot)
    uint32_t               md_dv;            // descriptor variant of the decode batch (md_ring_rsv bits 28..31 = md_qtab.dv)
    uint32_t               md_qtab_req, md_qtab_err;   // (plan stream.table): fingerprint of the requested step table, loader error (md_q_load_blob code)
    uint32_t               md_popt;          // plan options of the decode batch (htp_opbatch_req.md_ring_rsv bits 6..10 = md_qtab.opt: 1 fuse gdnprep, 2 fuse gnorm, 4 conv_wb agent, 8 fuse attf_arena, 16 gdn_rec_buf)
    uint32_t               md_arena_carve;   // carve the arena from the ring but move no tensor (measurement control)
    uint32_t               md_arena_cnt;     // arena copy counters in the response (records 176 / 177)
    uint32_t               md_arena_wit;     // UDMA witness hashes of the op-prologue DDR reads (plan diag.udma_witness, md-arena.h)
    uint32_t               md_gamma_stress;  // in-step gamma read stress (md_fused_act): bits 0-3 repeats, bit 4 = L2 copy instead of UDMA
    uint32_t               md_dmaq;          // diag.dmaq: queue-empty invariant also checked on the worker queues at every op start
    uint32_t               md_decode;        // host-declared batch kind (htp_opbatch_req.md_ring_rsv bit 0): every MUL_MAT of the batch has one activation row (a decode step)
    uint32_t               md_idle;          // memdec Q35IDLE: HTP_IDLE_* of the current batch
    uint32_t               md_rs_par;        // memdec Q35IDLE (RSPP): recurrent-state parity of the running step (0 = cache, 1 = shadow)
    uint32_t               md_leaf;          // memdec: HTP_LEAF_* of the current batch
    struct md_fe_state *   md_fe;            // plan kernels.fa_early: rope_k / SET_ROWS K / V deferred into the FA op that follows (set by the op loop around that FA op, memdec.c md_fe_*)
    uint32_t               md_inj;           // declared diagnostic (GGML_HEXAGON_MDFAILINJ): inject a step failure: bits 0..7 class (1 worker consume, 2 fix-up of w0, 3 agent issue), 8..23 step index
    bool                   md_hmx_awake;     // memdec F3: the HMX queue holds the HMX lock (woken, not suspended)
    uint32_t               md_pwr_applied;   // memdec F1: HTP_PWR_* currently applied
    uint32_t               md_pwr_rc;        // memdec F1: return codes (8 bit each: ddrperf, bw, ceng, v3)
    uint32_t               md_pwr_info;      // memdec F1: core clock MHz | max bus bw GB/s << 16 (HAP_power_get)
    uint64_t               md_vbmask[HTP_KVL_VBMASK_WORDS];     // KVL device bench selection (htp_opbatch_req.md_vbmask)
    uint32_t               md_vbcfg;
    uint32_t               md_eb_runs, md_eb_batch;   // MDEBOUND: batches benched so far / index of the running one
    uint32_t               md_ebv[4];
    uint32_t               md_vbrsv;          // MDEBOUND: n_kv of the replayed decode step
    const struct htp_op_desc * md_eb_ops;     // MDEBOUND: ops / tensors of the first batch (set by main.c before md_bench_run)
    const struct htp_tensor *  md_eb_tens;
    uint32_t               md_eb_nops, md_eb_ntens;
    uint8_t                md_kvl[HTP_KVL_SLOTS];        // kernel variant library selectors (htp_opbatch_req.md_kvl)
    uint32_t               md_fask_blocks;   // memdec: htp_opbatch_req.md_rsv2 (FASK blocks, T1D level, HTP_MD3_* flags)
    bool                   md_wsplit;        // memdec: the running HMX matmul streams split-layout Q4_0 weights
    bool                   md_bench_done;
    bool                   md_map_done;      // memdec (HTP_MD3_MAP): startup map taken
    int32_t                md_wbuf;          // memdec: index of the weight buffer in the batch (-1 = none)
    uint64_t               md_wbmask;        // Q4B: buffers of the map batch that hold weight bytes (bit per buffer index < 64)
    struct md_pf_state *   pf;               // memdec: cross-op prefetch state
    struct md_vs_state * spec;             // memdec: speculative next decode step
    atomic_uint            md_vs_busy;     // DEV2: 1 while the dspqueue thread runs an armed speculative step (it may write K/V rows / flush L2 into the host buffers)
    atomic_uint            md_unmap_req;     // DEV2: htp_iface_munmap asks the speculative step to give up (restore + flush) before the buffer goes away
    int32_t                md_amax_op;       // memdec: op whose GEMV consumers track the arg-max of the outputs (-1 = none)
    uint32_t               md_amax_nban;
    const int32_t *        md_amax_ban;      // excluded output rows (host -inf logit bias)
    bool                   md_amax_valid;    // the consumers of md_amax_op ran in this batch
    uint32_t               md_amax_bad;      // MDAMAXFIX: a tile whose maximum could not be located (the speculated token is then taken from the logits instead)
    void *                 md_amax_st;       // HVX_Vector[HTP_MAX_NTHREADS + 1][2]; per-slot arg-max state in VTCM ([slot][0] value per lane, [1] row; 256 B per slot, 256-B aligned), set by md_gemv_setup for the arg-max op
    bool                   md_amax_folded;
    bool                   md_logits_skip;   // (HTP_IDLE_LTOKEN): the running armed step's logits are consumed as a token only: the lm_head consumer may skip the output stores // the per-slot vector arg-max states were folded into md_amax_val / md_amax_idx (md_amax_fold)
    float                  md_amax_val[HTP_MAX_NTHREADS + 1];
    int32_t                md_amax_idx[HTP_MAX_NTHREADS + 1];
    uint64_t               md_t_last_batch;  // memdec: qtimer at the end of the last batch (busy-poll window)
    uint32_t               vtcm_rctx;
    atomic_bool            vtcm_valid;
    atomic_bool            vtcm_needs_release;

    uint64_t               max_vmem;
    struct htp_dirty_range dirty_ranges[HTP_MAX_DIRTY_RANGES];
    uint32_t dirty_hi;   // memdec (HTP_F2_DIRTYHI): no active dirty range at index >= dirty_hi (an upper bound; scans stop there)

    // Persistent DDR scratchpad for MUL_MAT_ID mappings
    void *                 ddr_spad_base;
    size_t                 ddr_spad_size;

    struct htp_mdev_group  mdev;
    struct htp_ops_context octx;

    qurt_thread_t          main_thread;
    void *                 main_stack;
    atomic_bool            killed;
    size_t                 footprint;
};

static inline bool htp_ops_context_set_n_threads(struct htp_ops_context * octx, uint32_t n_threads) {
    if (n_threads == 0 || n_threads > octx->ctx->n_threads) {
        return false;
    }

    if (n_threads != octx->n_threads) {
        octx->n_threads = n_threads;
        octx->n_threads_div = n_threads == octx->ctx->n_threads
            ? octx->ctx->n_threads_div
            : init_fastdiv_values(n_threads);
    }

    return true;
}

static inline void htp_ops_context_set_status(struct htp_ops_context * octx, int status) {
    if (status > HTP_STATUS_OK && octx->status == HTP_STATUS_OK) {
        octx->status = status;
    }
}

int op_matmul(struct htp_ops_context * octx);
int op_matmul_id(struct htp_ops_context * octx);
int op_matmul_nx(struct htp_ops_context * octx);
int op_matmul_id_nx(struct htp_ops_context * octx);
int op_binary(struct htp_ops_context * octx);
int op_unary(struct htp_ops_context * octx);
int op_sum(struct htp_ops_context * octx);
int op_sum_rows(struct htp_ops_context * octx);
int op_argmax(struct htp_ops_context * octx);
int op_activations(struct htp_ops_context * octx);
int op_softmax(struct htp_ops_context * octx);
int op_add_id(struct htp_ops_context * octx);
int op_rope(struct htp_ops_context * octx);
int op_flash_attn_ext(struct htp_ops_context * octx);
int op_set_rows(struct htp_ops_context * octx);
int op_get_rows(struct htp_ops_context * octx);
int op_cpy(struct htp_ops_context * octx);
int op_repeat(struct htp_ops_context * octx);
int op_argsort(struct htp_ops_context * octx);
int op_top_k(struct htp_ops_context * octx);
int op_ssm_conv(struct htp_ops_context * octx);
int op_cumsum(struct htp_ops_context * octx);
int op_fill(struct htp_ops_context * octx);
int op_concat(struct htp_ops_context * octx);
int op_diag(struct htp_ops_context * octx);
int op_solve_tri(struct htp_ops_context * octx);
int op_gated_delta_net(struct htp_ops_context * octx);
int op_pad(struct htp_ops_context * octx);
int op_im2col(struct htp_ops_context * octx);
int op_pool_2d(struct htp_ops_context * octx);
int op_pool_1d(struct htp_ops_context * octx);
int op_allreduce(struct htp_ops_context * octx);
int op_roll(struct htp_ops_context * octx);

#endif /* HTP_CTX_H */
