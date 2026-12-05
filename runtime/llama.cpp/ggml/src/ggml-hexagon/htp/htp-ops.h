#ifndef HTP_OPS_H
#define HTP_OPS_H

#include <assert.h>

// ggml-common.h must be included prio to this header

enum htp_status {
    HTP_STATUS_OK             = 1,
    HTP_STATUS_INTERNAL_ERR   = 2,
    HTP_STATUS_NO_SUPPORT     = 3,
    HTP_STATUS_INVAL_PARAMS   = 4,
    HTP_STATUS_VTCM_TOO_SMALL = 5,
};

// First set of values must match the ggml_type.
// Duplicated here because we can't include full ggml.h in the htp build.
// We have some static_asserts in the cpp code to ensure things are in sync.
enum htp_data_type {
    HTP_TYPE_F32    = 0,
    HTP_TYPE_F16    = 1,
    HTP_TYPE_Q4_0   = 2,
    HTP_TYPE_Q4_1   = 3,
    HTP_TYPE_Q8_0   = 8,
    HTP_TYPE_Q2_K   = 10,
    HTP_TYPE_Q3_K   = 11,
    HTP_TYPE_Q4_K   = 12,
    HTP_TYPE_Q5_K   = 13,
    HTP_TYPE_Q6_K   = 14,
    HTP_TYPE_IQ4_NL = 20,
    HTP_TYPE_I32    = 26,
    HTP_TYPE_I64    = 27,
    HTP_TYPE_MXFP4  = 39,

    // types used internally for repack, dyn.quant, etc
    HTP_TYPE_Q4_0_TILED = 200,
    HTP_TYPE_Q4_1_TILED,
    HTP_TYPE_Q8_0_TILED,
    HTP_TYPE_MXFP4_TILED,

    HTP_TYPE_INVALID
};

// Constats for internal types
#define QK_Q4_0_TILED  256  // 32x32 Q4_0 tiled layout
#define QK_Q8_0_TILED  128  // 32x32 Q8_0 tiled layout
#define QK_MXFP4_TILED 256  // 32x32 MXFP4 tiled layout



// Do not reorder first 4 (used as an index)
enum htp_op_code {
    HTP_OP_MUL = 0,
    HTP_OP_ADD = 1,
    HTP_OP_SUB = 2,
    HTP_OP_DIV = 3,
    HTP_OP_MUL_MAT,
    HTP_OP_MUL_MAT_ID,
    HTP_OP_MUL_MAT_NX,
    HTP_OP_MUL_MAT_ID_NX,
    HTP_OP_MUL_MAT_ADD,
    HTP_OP_RMS_NORM,
    HTP_OP_RMS_NORM_MUL,
    HTP_OP_UNARY_SILU,
    HTP_OP_UNARY_GELU,
    HTP_OP_UNARY_SIGMOID,
    HTP_OP_UNARY_EXP,
    HTP_OP_UNARY_NEG,
    HTP_OP_UNARY_SOFTPLUS,
    HTP_OP_UNARY_TANH,
    HTP_OP_UNARY_ABS,
    HTP_OP_UNARY_LOG,
    HTP_OP_UNARY_RELU,
    HTP_OP_UNARY_STEP,
    HTP_OP_GLU_SWIGLU,
    HTP_OP_GLU_SWIGLU_OAI,
    HTP_OP_GLU_GEGLU,
    HTP_OP_GLU_GEGLU_QUICK,
    HTP_OP_SOFTMAX,
    HTP_OP_ADD_ID,
    HTP_OP_ROPE,
    HTP_OP_FLASH_ATTN_EXT,
    HTP_OP_SET_ROWS,
    HTP_OP_GET_ROWS,
    HTP_OP_SCALE,
    HTP_OP_CPY,
    HTP_OP_CPY_FENCE,
    HTP_OP_ARGSORT,
    HTP_OP_TOP_K,
    HTP_OP_SQR,
    HTP_OP_SQRT,
    HTP_OP_SUM,
    HTP_OP_SUM_ROWS,
    HTP_OP_SSM_CONV,
    HTP_OP_REPEAT,
    HTP_OP_CUMSUM,
    HTP_OP_FILL,
    HTP_OP_DIAG,
    HTP_OP_SOLVE_TRI,
    HTP_OP_L2_NORM,
    HTP_OP_GATED_DELTA_NET,
    HTP_OP_TRI,
    HTP_OP_PAD,
    HTP_OP_NORM,
    HTP_OP_CONCAT,
    HTP_OP_CLAMP,
    HTP_OP_LEAKY_RELU,
    HTP_OP_IM2COL,
    HTP_OP_FENCE,
    HTP_OP_ALLREDUCE,
    HTP_OP_ALLREDUCE_ADD,
    HTP_OP_GLU_SWIGLU_CLAMP,
    HTP_OP_MDEV_GROUP,
    HTP_OP_ROLL,
    HTP_OP_ARGMAX,
    HTP_OP_UNARY_GELU_ERF,
    HTP_OP_GLU_GEGLU_ERF,
    HTP_OP_POOL_2D,
    HTP_OP_POOL_1D,
    HTP_OP_UNARY_GELU_QUICK,
    HTP_OP_MD_CONVSTEP,     // memdec: GET_ROWS + CONCAT + SSM_CONV [+ SILU] + conv-state CPY of a GDN layer (md-gdn-ops.c)
    HTP_OP_MD_GDNPREP,      // memdec: q/k l2 norm, gate, beta of a GDN layer (md-gdn-ops.c)
    HTP_OP_MD_GNORM,        // memdec: gated output norm of a GDN layer (md-gdn-ops.c)
    HTP_OP_MD_ROWNORM,      // memdec: RMS_NORM + MUL(weight) on strided rows (md-gdn-ops.c)
    HTP_OP_MD_GATEMUL,      // memdec: a * sigmoid(g) (md-gdn-ops.c)
    HTP_OP_MD_RSSYNC,       // memdec Q35IDLE (RSPP): copy the recurrent-state shadow buffer back into the cache buffer when the
                            // current state lives in the shadow (request parity 1); src0 = shadow, dst0 = cache (whole buffers)

    HTP_OP_INVALID
};

#define HTP_OP_MAX_DIMS    4    // aka GGML_MAX_DIMS
#define HTP_OP_MAX_INPUTS  10   // aka GGML_MAX_SRCS
#define HTP_OP_MAX_OUTPUTS 4
#define HTP_OP_MAX_PARAMS  16   // aka GGML_MAX_OP_PARAMS
#define HTP_OP_MAX_KERN_PARAMS 32

#define HTP_OP_MAX_BUFS    16
#define HTP_OP_MAX_TENSORS 8192 // must stay under 64K (uint16)

#define HTP_FENCE_TIMEOUT  (1000000000ULL)
#define HTP_FENCE_SLOT_SIZE 128

#define HTP_OP_MAX_VMEM_DEFAULT (3355443200u)

#define HTP_MMAP_MAX_VMEM  (2147483648u)

enum htp_tensor_flags {
    HTP_TENSOR_WEIGHT  = (1U << 0), // Tensor buffer model weight data (not compute)
    HTP_TENSOR_REPACK  = (1U << 1), // Tensor is in repacked tiled format
    HTP_TENSOR_FENCE   = (1U << 2), // Tensor is synchronization fence (explicitly managed)
    HTP_TENSOR_MD_IN   = (1U << 8), // memdec (MDSPEC): graph input written by the host before each batch
    HTP_TENSOR_MD_OUT  = (1U << 9), // memdec (MDSPEC): graph output read by the host after the batch
    HTP_TENSOR_MD_SPLIT = (1U << 10), // memdec (MDSPLIT): repacked Q4_0 with the split tile-row layout (quants, then scales)
};

enum htp_buf_flags {
    HTP_BUF_EXTENDED = (1U << 0),
};

// Tensor descriptor
struct htp_tensor {
    uint64_t data;                 // Buffer offset in the messages, and data pointer on the NPU
    uint32_t size;                 // Data size in bytes
    uint32_t flags;                // Buffer / tensor flags
    uint32_t type;                 // Data type
    uint16_t bi;                   // Buffer index
    uint16_t ti;                   // Tensor index
    uint32_t ne[HTP_OP_MAX_DIMS];  // Number of elements
    uint32_t nb[HTP_OP_MAX_DIMS];  // Stride in bytes (see ggml.h ggml_tensor)
};

// Buffer descriptor
struct htp_buf_desc {
    uint64_t base;     // base address
    uint64_t size;     // total size
    uint32_t flags;    // HTP_BUF_*
    uint32_t fd;       // file descriptor
};

enum htp_op_flags {
    HTP_OPFLAGS_STUB  = (1U << 0),
    // memdec op fusion (decode): the host marks a pair of consecutive ops; the DSP checks the pair again
    // (md_fuse_ok) and otherwise runs both ops unfused
    HTP_OPFLAGS_MD_SKIP    = (1U << 8),  // this op is executed inside the next op (no prep, no execute)
    HTP_OPFLAGS_MD_PRENORM = (1U << 9),  // GEMV / ROPE input = RMS_NORM_MUL of the previous (skipped) op
    HTP_OPFLAGS_MD_PREGLU  = (1U << 10), // GEMV input = SWIGLU of the previous (skipped) op
    HTP_OPFLAGS_MD_PRESR   = (1U << 11), // SET_ROWS also runs the previous (skipped) SET_ROWS in the same dispatch
    HTP_OPFLAGS_MD_MASK    = (0xfU << 8),
};

// Op descriptor
struct htp_op_desc {
    uint32_t opcode;                    // GGML/HTP Op
    uint32_t flags;                     // Op flags
    int32_t  params[HTP_OP_MAX_PARAMS]; // Params for the op, e.g. epsilon of RMS norm
    int32_t  kernel_params[HTP_OP_MAX_KERN_PARAMS]; // generic blob for host-precomputed parameters
    uint16_t src[HTP_OP_MAX_INPUTS];    // Input tensors indices
    uint16_t dst[HTP_OP_MAX_OUTPUTS];   // Output tensor indices
    uint16_t pad[2];                    // padding to align to 64 bits
};

#ifndef HTP_MAX_NTHREADS
#define HTP_MAX_NTHREADS 10
#endif

#define HTP_TRACE_MAX_EVENTS 256

enum htp_profiler_mode {
    HTP_PROF_DISABLED = 0,
    HTP_PROF_BASIC    = 1,
    HTP_PROF_PMU      = 2,
    HTP_PROF_TRACE    = 3,
};

enum htp_trace_event_id {
    HTP_TRACE_EVT_DMA                 = 0,
    HTP_TRACE_EVT_L2FLUSH             = 1,
    HTP_TRACE_EVT_INIT                = 2,
    HTP_TRACE_EVT_BUFF                = 3,
    HTP_TRACE_EVT_FENCE               = 4,
    HTP_TRACE_EVT_DMA_PF              = 5,  // memdec: agent weight-stream descriptor (push .. observed done)
    HTP_TRACE_EVT_PREP_FLUSH          = 6,  // memdec: proc_op_req input flush
    HTP_TRACE_EVT_PREP_DIRTY          = 7,  // memdec: proc_op_req output dirty tracking
    HTP_TRACE_EVT_MD_TENS             = 8,  // memdec: prep_tensors of the batch
    HTP_TRACE_EVT_MD_PLAN             = 9,  // memdec: md_pf_batch_begin (plan) of the batch
    HTP_TRACE_EVT_MD_WAKE             = 10, // memdec: work-queue / hmx wakeup
    HTP_TRACE_EVT_MD_KV               = 11,
    HTP_TRACE_EVT_MD_AGBLK            = 13, // MDKVTRACE: agent ring-full entry (instant start + stop; info = inflight bytes / 128)
    HTP_TRACE_EVT_MD_SSSW             = 14, // FA phase trace (MDKVTRACE + PROFILE=3): a WAIT_SW that blocked in the FA op's table program (info = counter)
    HTP_TRACE_EVT_MD_SSHW             = 15, // a completion wait (WAIT_HW / CONSUMEW) that blocked (info = ordinal low bits)
    HTP_TRACE_EVT_MD_SSFX             = 16, // FIXUP instruction of w0 (info = item): copy of the rows written this step + wait for the copy
    HTP_TRACE_EVT_MD_FARW             = 17, // md_fa_ring_wait: both K and V items of block info (table program + mask wait)
    HTP_TRACE_EVT_MD_FARD             = 18, // md_fa_ring_done of block info (0x7fff: md_ss_seg_end at the end of the worker's FA segment)
    HTP_TRACE_EVT_MD_FAPV             = 19, // P x V kernel call inside the SFM region (info = first head)
    HTP_TRACE_EVT_MD_FASET            = 12, // Q4BMEM: decode FA op setup on the main thread (info 1 = until the K/V-mode decision, 2 = rest until the dispatch) // memdec (MD2_KVTRACE): FASH K/V block info first seen complete (start = stop)

    HTP_TRACE_EVT_HVX_COMP            = 20,
    HTP_TRACE_EVT_HVX_A_QUANT         = 21,
    HTP_TRACE_EVT_HVX_A_PREP          = 22,
    HTP_TRACE_EVT_HVX_W_DEQUANT       = 23,
    HTP_TRACE_EVT_HVX_W_PREP          = 24,
    HTP_TRACE_EVT_HVX_O_PROC          = 25,
    HTP_TRACE_EVT_HVX_FA_QK           = 26,
    HTP_TRACE_EVT_HVX_FA_SFM          = 27,
    HTP_TRACE_EVT_HVX_FA_Q_PREP       = 28,
    HTP_TRACE_EVT_HVX_FA_K_PREP       = 29,
    HTP_TRACE_EVT_HVX_FA_V_PREP       = 30,

    HTP_TRACE_EVT_HVX_GDN_PREP        = 31,
    HTP_TRACE_EVT_HVX_GDN_SOLVE       = 32,
    HTP_TRACE_EVT_HVX_GDN_V_PREP      = 33,
    HTP_TRACE_EVT_HVX_GDN_D_PREP      = 34,
    HTP_TRACE_EVT_HVX_GDN_OUT         = 35,
    HTP_TRACE_EVT_HVX_GDN_STATE       = 36,
    HTP_TRACE_EVT_HVX_GDN_REM         = 37,

    HTP_TRACE_EVT_HMX_COMP            = 40,
    HTP_TRACE_EVT_MD_SSMAC            = 41, // FA phase trace: one FIXUPR macro instruction of w0 (info = first entry)
    HTP_TRACE_EVT_MD_SSSG             = 42, // FA phase trace: the counter store of a SIGNAL instruction (info = counter), inside a macro or unfused
};

struct htp_trace_desc {
    uint32_t cycles;  // lower 32-bits of cycle counter
    uint16_t id;      // Event ID
    uint16_t info;    // bit 15: is_stop. bits 14-0: tile/chunk index or other metadata.
};

#define HTP_PROF_PMU_NCNT 8

// Profile descriptor
struct htp_prof_desc {
    uint32_t opcode;                 // GGML/HTP Op
    uint32_t usecs;                  // Number of usec
    uint32_t cycles_start;           // Start cycle counter
    uint32_t cycles_stop;            // Stop cycle counter
    uint32_t pmu[HTP_PROF_PMU_NCNT]; // PMU counters
};

// memdec flags (htp_opbatch_req.md_flags)
#define HTP_MD_XPF       (1U << 0)  // cross-op weight prefetch into the reserved VTCM region
#define HTP_MD_BENCH     (1U << 1)  // run the DMA microbenchmark once before the ops of this batch
#define HTP_MD_NOCOMP    (1U << 2)  // debug: HVX GEMV kernels stream weights but skip the dot products
#define HTP_MD_FASTDIRTY (1U << 4)  // O(n) dirty-range merge and inline flush below 64 KiB (per-op prep cost)
#define HTP_MD_XPF_DED   (1U << 3)  // dedicated agent: ops other than FLASH_ATTN_EXT run on n_threads - 1 threads
#define HTP_MD_FASTK     (1U << 6)  // md-layout activation quantizer + 2-permute Q4_0 GEMV kernel (agent path)
#define HTP_MD_PAIR      (1U << 7)  // agent-path GEMV consumers compute two tile rows per activation pass
#define HTP_MD_AGENTX    (1U << 30) // DEV2: the DMA agent thread is an extra scalar thread beyond the HVX contexts (v75): it only issues/drains DMA, never runs HVX code
#define HTP_MD_FA5       (1U << 17) // with HTP_MD_XPF_DED, FLASH_ATTN_EXT also runs on n_threads - 1 (agent stays free)
#define HTP_MD_FAUNB     (1U << 18) // agent issues without the in-flight bound once its own FLASH_ATTN_EXT job is done
#define HTP_MD_BUSYPOLL  (1U << 19) // DSP spins (no 100 us sleeps) on the request queue for 3 ms after a batch
#define HTP_MD_OPSPLIT   (1U << 20) // PAD of a few long rows split by columns over all threads
#define HTP_MD_ROWDIRTY  (1U << 21) // SET_ROWS marks only the written rows dirty; input flush only covers dirty bytes
#define HTP_MD_FASHARED  (1U << 22) // decode FLASH_ATTN_EXT reads all K/V heads once into VTCM (contiguous blocks)
#define HTP_MD_INFL16    (1U << 23) // the PF_INFLIGHT field (bits 8..15) counts 16 KiB units
#define HTP_MD_KVPF      (1U << 25) // the DMA agent copies each decode FA's K/V views into VTCM after its QKV GEMV
#define HTP_MD_SAMEBATCH (1U << 26) // host restored an identical batch (MDREUSE): the DSP may reuse its plan
#define HTP_MD_FAQ8I     (1U << 29) // decode FA on Q8_0 K/V without dequant (int8 QK vrmpy, V scales folded into a 14-bit P)
#define HTP_MD_OPPF      (1U << 24) // L2-prefetch the op descriptor array at batch start
#define HTP_MD_FAG2      (1U << 28) // decode FLASH_ATTN_EXT processes the two heads of a GQA pair in one pass
#define HTP_MD_FUSE      (1U << 27) // op fusion enabled (fuse scratch in the reserved region, MD_SKIP/MD_PRE* op flags)
#define HTP_MD_KBENCH    (1U << 16) // GEMV kernel microbenchmark (VTCM resident, no DMA) in the first batch
#define HTP_MD_OPHASH    (1U << 29) // ringbits debug (PROFILE>=1): FNV-1a hash of every op's dst bytes after the op -> htp_prof_desc.pmu[7]
#define HTP_MD_RES_WORDS 4096     // bench results: words appended after the trace area of the batch buffer (BENCH only)
#define HTP_KVL_VBMASK_WORDS 4    // md_vbmask words: one bit per KVL registry index, 256 bits (the registry has 157 rows; kvl_gen.py refuses more than 255,
                                  // the selector is uint8 index + 1; the host static_asserts kvl_ids against this width, the DSP bench dies with record 58 kind 2)

// memdec flags (htp_opbatch_req.md_flags2)
#define HTP_MD2_FABO     (1U << 0)  // FASH decode FA runs the block loop outside the head-group loop (all groups per block)
#define HTP_MD2_FA5P     (1U << 1)  // 5-thread decode FA (agent free) with the KV-head groups balanced over the threads
#define HTP_MD2_FAKV     (1U << 2)  // FASH K/V blocks + mask are issued by the DMA agent on its own (weight) chain
#define HTP_MD2_TMAX256  (1U << 3)  // (A/B only): cap the tile records in flight / unreleased at the old 256 (default MD_PF_TMAX)
#define HTP_MD2_ATTF     (1U << 4)  // q/k norm + RoPE + K/V SET_ROWS of one layer in one dispatch
#define HTP_MD2_KVTRACE  (1U << 5)  // (PROFILE=3): trace when each FASH K/V block is first seen complete
#define HTP_MD2_FABOSEQ  (1U << 7)
#define HTP_MD2_FADBG    (1U << 8)
#define HTP_MD2_FABOG2B  (1U << 10) // FABO pair = shared-K QK of the pair + the single-head SFM/PV body per head
#define HTP_MD2_FABOG2   (1U << 9)  // FABO also uses the GQA-pair body (NOT bit-identical: , xqf-gen) // debug: FABO pair blocks are cross-checked against two single-head blocks // debug: FABO code path with the original group-outer order
#define HTP_MD2_FAQK2    (1U << 6)  // single-head QK interleaves the two 32-row halves of a block (same ops per row)
#define HTP_MD2_DECT     (1U << 11) // DSP qtimer stamps of the decoder window (op 0.. last layer op) per batch
#define HTP_MD2_FAQ8     (1U << 12) // FASH/FABO decode FA on Q8_0 K/V (blocks dequantized once into a shared F16 ring)
#define HTP_MD2_FAQ8C    (1U << 13) // timing experiment: FAQ8 dequant with constant scales (WRONG results)
#define HTP_MD2_FAQ8N    (1U << 14) // timing experiment: FAQ8 without dequant (WRONG results)
#define HTP_MD2_FAQ8G    (1U << 15) // FAQ8 scales via VTCM gather + vshuff expansion (no scalar VTCM loads)
#define HTP_MD2_FABOS2   (1U << 16) // FABO GQA pair = two md_fa_bo_single bodies in one function (shared K/V loads + V shuffles)
#define HTP_MD2_FABOS3   (1U << 17) // with FABOS2, a thread's pair + single head run in one 3-head body
#define HTP_MD2_SPEC     (1U << 18) // DSP-side greedy argmax + speculative execution of the next decode step (verified)
#define HTP_MD2_NOARM    (1U << 19) // do not arm a speculative step after this batch (host resolve request)
#define HTP_MD2_XCONT    (1U << 22) // with SPEC, the DMA agent streams the next step's weights from the end of this one (no stop at batch end)
#define HTP_MD2_FASK     (1U << 23) // split-K decode FA (deterministic reduction; NOT bit-identical to the sequential softmax)
#define HTP_MD2_FWHT     (1U << 24) // Hadamard-hinted MUL_MAT (KV rotation) as an HVX fast Walsh-Hadamard transform (NOT bit-identical)
#define HTP_MD2_FWHT1    (1U << 25) // FWHT on the calling thread only (no work-queue dispatch)
#define HTP_MD2_FASKX    (1U << 26) // with FASK, the DMA agent thread takes no FA items (keeps streaming weights)
#define HTP_MD2_ATTFQ    (1U << 27) // attention prep incl. the KV rotation (q/k norm+RoPE+Hadamard, V Hadamard, K/V SET_ROWS) in one dispatch
#define HTP_MD2_FAXQK    (1U << 28) // timing experiment (WRONG results): FA pair body without QK
#define HTP_MD2_FAXPV    (1U << 29) // timing experiment (WRONG results): FA pair body without PV
#define HTP_MD2_T1D      (1U << 30) // agent weight tiles packed in VTCM (576 B) and moved by one 1D descriptor per tile-row
#define HTP_MD2_KVS      (1U << 31) // decode FA K/V blocks are issued by the DMA agent as records of its one ordered stream (FA5 + XCONT)
#define HTP_MD2_DSPINV   (1U << 21) // request buffer sent without INVALIDATE_RECIPIENT (the DSP invalidates it when it reads it), reply covers only the DSP-written part
#define HTP_MD2_SPECDBG  (1U << 20) // per-batch MDSPEC result words (match / miss reasons) in the response
// memdec flags (htp_opbatch_req.md_rsv2 bits 10..31; bits 0..7 = FASK blocks, 8..9 = T1D level)
#define HTP_MD3_MAP      (1U << 10) // 8 MiB-chunk address map (agent 2-D shape vs 1-D) of the largest buffer in the first batch
#define HTP_MD3_D2T      (1U << 11) // split tile-rows moved with a single-row 2-D-type descriptor instead of the 1-D type
#define HTP_MD3_MERGE_SH 12         // bits 12..15 = extra contiguous split ct-rows merged into one agent descriptor (0 = one per ct-row)
#define HTP_MD3_MERGE_M  (0xfU << HTP_MD3_MERGE_SH)
#define HTP_MD3_B8       (1U << 16) // DMABENCH runs the stream cases (descriptor type / size / depth / concurrent HVX load)
#define HTP_MD3_POLL_SH  17         // bits 17..19 = agent dmpoll cadence: 0 = every hook call, n = every 2^n calls
#define HTP_MD3_POLL_M   (0x7U << HTP_MD3_POLL_SH)
#define HTP_MD3_ISSUE_SH 20         // bits 20..23 = max descriptors issued per agent hook call (0 = 8)
#define HTP_MD3_ISSUE_M  (0xfU << HTP_MD3_ISSUE_SH)
#define HTP_MD3_SK2      (1U << 24) // md4 split kernel variant with 2-tile scale-pair vectors (default: one unaligned scale load per tile)
#define HTP_MD3_D2R      (1U << 25) // split tile-rows as a 2-D descriptor of 576-B rows with src = dst stride (contiguous, row-chunked)
#define HTP_MD3_D2RS_SH  26         // bits 26..29 = D2R row size index (md_d2r_rows[] in memdec.c)
#define HTP_MD3_D2RS_M   (0xfU << HTP_MD3_D2RS_SH)
#define HTP_MD3_WARM     (1U << 31) // layer-0 warm start at the batch boundary (see main.c md_warm_*)
#define HTP_MD3_SR1D     (1U << 30) // with D2R, split tile-rows in chunks the startup map found slow (2-D < 64 GB/s) go as one 1-D descriptor
#define HTP_MD_RES_DECT  (HTP_MD_RES_WORDS - 9)
// memdec F1 (htp_opbatch_req.md_pwr): extra power votes on top of the start-time DCVS v3 vote (core/bus MAX, DCVS off, sleep off, protected bus corners)
#define HTP_PWR_DDRPERF  (1U << 0)  // re-issue the DCVS v3 vote with HAP_set_ddr_perf_mode(1) (v79+)
#define HTP_PWR_BW       (1U << 1)  // explicit bus bandwidth vote (HAP_power_set_mips_bw, max_bus_bw, 100 %) on a second power client
#define HTP_PWR_LAT      (1U << 2)  // DCVS v3 vote also with set_latency = 1 us
#define HTP_PWR_CENG     (1U << 3)  // HAP_power_set_CENG_bus target/min/max MAX corner, perf mode high
#define HTP_PWR_PERF     (1U << 4)  // DCVS v3 vote with DCVS enabled in PERFORMANCE mode, min = max = target = MAX (core and bus)
#define HTP_PWR_CLK      (1U << 5)  // no vote: read the core clock (HAP_power_get_clk_Freq) after every batch -> memdec-clk log line
#define HTP_PWR_CORE(x)  (((x) >> 8) & 0xf)  // DVFS: bits 8..11 = Q6 core (= HVX) clock corner of the DCVS v3 vote (min = max = target): 0 = MAX (start-time vote)
                                             // 1..11 = HAP_dcvs_voltage_corner_t,, NOM, TURBO,, L3, L4, L5. Bus params stay MAX with
                                             // protected bus corners (DDR / bus vote untouched), HMX keeps its start-time MAX vote. A rejected vote ends the batch (code 170).
#define HTP_PWR_CORE_SH  8
#define HTP_PWR_CORE_M   (0xfU << HTP_PWR_CORE_SH)
#define HTP_PWR_OFF      (1U << 31) // remove the extra votes (restore the start-time vote)
// memdec F2 (htp_opbatch_req.md_f2)
#define HTP_F2_NOSUSP    (1U << 0)  // keep the op workers spinning across a batch boundary that is followed by an armed speculative step
#define HTP_F2_L2W       (1U << 1)
#define HTP_F2_DEFERPW   (1U << 3)  // F3: armed step follows: do not wait for the agent's pause ack (nor suspend the workers) before the
                                    // flush + response; the next step waits for it before md_pf_init (agent keeps filling meanwhile)
#define HTP_F2_HMXKEEP   (1U << 4)  // F3: armed step follows: keep the HMX unit locked (no HMX suspend + flush in the tail, no wakeup at the
                                    // start of the next step); decode uses no HMX, the per-step unlock / lock is pure overhead
#define HTP_F2_PARTAIL   (1U << 5)  // F3: tail work on the op workers: arm's embedding-row dequant split over the workers; with DEFERPW /
                                    // NOSUSP (workers still awake) the KEEPL2 ranged flush also runs multi-threaded
#define HTP_F2_MAPALL    (1U << 6)  // Q4B: with MDMAP, the startup map also covers every other buffer that holds weight bytes (2-D shape per
                                    // 8 MiB chunk; result cases 53-55 = buffer, slow bitmap, slow count / mean rates)
#define HTP_F2_SRALL     (1U << 7)  // Q4B: with MAPALL + SR1D, the per-chunk 1-D decision uses the maps of all mapped weight buffers
                                    // (default: only the weight buffer of the map; addresses in other buffers count as fast)
#define HTP_F2_KVSALL    (1U << 8)  // Q4B: MDKVS plans for up to 64 FA layers (128 K/V SET_ROWS ops; default 64 ops = 32 layers, the FAs of
                                    // later layers get no record plan and run the non-ring FA path)
#define HTP_F2_DRAINOLD  (1U << 13) // Q4B debug: cont drain without the agent servicing its DMA chain (pre-Q4B-SPEC behaviour, hangs)
#define HTP_F2_SPECMISS  (1U << 14) // Q4B debug: md_vs_arm always gives up (reason 109) -> the XCONT tiles are drained every step
#define HTP_F2_FAYIELD   (1U << 15) // 3b: decode FA with the DMA agent as an FA thread: the agent runs its issue hook at every K/V block
                                    // wait of its own FA work (yield points) and issues unbounded during the FA (keeps the weight stream fed)
#define HTP_F2_KEEPL2    (1U << 2)  // end of a step followed by an armed speculative step: clean+invalidate only the dirty ranges and the
                                    // inputs md_vs_arm patched (instead of the whole L2), so code / static data stay in L2  // after the batch-start L2 flush: op workers l2fetch the library image (text .. __end) in slices (async)
#define HTP_F2_SDCNT     (1U << 9)  // smalldma: count op-side DMAs (number, bytes), time and agent weight bytes per decode-step phase
#define HTP_F2_SDACT      (1U << 10) // smalldma: decode-GEMV activation rows (producer outputs, L2 resident) copied by HVX instead of a DMA
#define HTP_F2_SDGAM      (1U << 11) // smalldma: also the folded RMS_NORM gamma row by HVX (from L2 after the first step with KEEPL2)
#define HTP_F2_SDSH       (1U << 12) // smalldma: decode GEMVs also store their output row into the fuse area of VTCM (shadow); the next
                                     // fused GEMV (folded RMS_NORM / SWIGLU) takes that operand from VTCM instead of a small DMA
#define HTP_F2_FACOMPACT (1U << 16) // VTCM split: block-outer decode FA (FABO) places its resident K/V copy right after the q / accumulator
                                     // scratch instead of after the whole stock HVX FA layout (whose per-thread K/V / mask DMA buffers the
                                     // block-outer path does not use): ~0.5 MiB less op area per resident K/V copy -> larger weight ring
#define HTP_F2_FAQKX     (1U << 17) // FA: block-outer decode FA QK (DK 128, full 64-row blocks) with the qf32 instruction sequence of the default
                                     // body written out explicitly and fully unrolled (all 16 row groups of a block independent): same values,
                                     // more ILP. With MDFADBG the reference QK runs too and every score vector is compared bit for bit
#define HTP_F2_FAPOST2   (1U << 18) // FA: with FAQKX, the softmax + PV of two heads that share a K/V head run in one body (copy of FABOS2's)
#define HTP_F2_FAQKX4    (1U << 19) // FA: with FAQKX, the four heads of a GQA-4 group on one thread share one QK pass (md_qkx_block4)
#define HTP_F2_FAQKXU    (1U << 20) // FA: with FAQKX, the two-head QK loop unrolled by 2 (md_qkx_block2u)
#define HTP_F2_FAPVX     (1U << 21) // FA: with FAQKX, the PV of full blocks in md-qkx.c (explicit qf32, P broadcast by scalar load + vsplat, V row
                                     // shuffles shared by the 1 / 2 / 4 heads of a K/V head); softmax as in FAPOST2
#define HTP_F2_FAQKZ     (1U << 22) // FA: FAQKX rows round the first product directly (sf(m) = sf(m + 0): adding zero is exact); FADBG: 0 mismatches
#define HTP_F2_FASFM4    (1U << 23) // FA: with FAQKX4 + FAPVX, the softmax of a GQA-4 group in one four-head body (md_fa_bo_sfm4x)
// memdec (htp_opbatch_req.md_f2 bits 24..28; host env GGML_HEXAGON_MDQ35 = bit mask << 24; bits 17..23 = fa-compute)
#define HTP_F2_ACTBIG    (1U << 24) // md4 activation area of 192 KiB (K <= 4896) instead of 128 KiB (K <= 3264): FASTK for K = 3584
#define HTP_F2_GDNREC    (1U << 25) // decode GATED_DELTA_NET (in-place state row) reads its delta state from records of the agent
                                    // stream (one record per head, placed at the op's position in the stream); the op computes in place in
                                    // the ring and writes the rows back to DDR on its own chain before it releases a record
#define HTP_F2_DIRTYHI   (1U << 26) // the L2 dirty-range scans (per-op input flush / output dirty marking) stop at the highest
                                    // slot in use instead of walking all 64 slots (same ranges, same flushes)
#define HTP_F2_QFUSE     (1U << 27) // planned decode GEMVs run the activation quantization and the consumer phase in one
                                    // dispatch (spin barrier in between) instead of two work-queue dispatches
#define HTP_F2_BIGRING   (1U << 28) // the DSP accepts a reserved region up to 7/8 of VTCM (decode batches with GGML_HEXAGON_MDPFDEC)
// Q35BIG (GGML_HEXAGON_MDQ35 bit 32): md4 activation area of 384 KiB (K <= 9824) and fuse area of 80 KiB (norm / SWIGLU folds for
// K <= 10240): the fast md4 consumer and the SWIGLU fold for Qwen3.5-2B / 4B ffn_down (K = 6144 / 9216); the ring shrinks by 240 KiB vs ACTBIG
#define HTP_F2_ACTHUGE   (1U << 29)
#define HTP_F2_ORDNOREL (1U << 30) // step.ord "l2act+pub": the HVX drain only where data is PRODUCED and handed over (job end, publish, QFUSE, HMX push, GDN record stores), not at the consumer-read releases of ring / slot cells (H-REL refuted, SG4)
#define HTP_F2_L2ALL (1U << 31) // step.ord "l2all": in decode batches every same-step fresh-data UDMA read registered as such (dma_queue_push_fresh) is done by HVX copies through L2
#define HTP_MD_RES_SD    (HTP_MD_RES_WORDS - 80) // smalldma: res = 'MDSD', then 4 phases x {n, bytes, qtimer ticks, agent bytes done}
#define HTP_MD_RES_PWR   (HTP_MD_RES_WORDS - 52) // res[PWR..PWR+3] = magic 'MDPW', applied mask, rc (4 x 8 bit: ddrperf|bw|ceng|v3), clk MHz | max bus bw GB/s << 16
// memdec TAIL (htp_opbatch_req.md_tail, host env GGML_HEXAGON_MDTAIL): step boundary of the speculative decode loop
#define HTP_TAIL_TRACE   (1U << 0)  // TAIL: per-boundary checkpoints (qtimer + next-step bytes landed / issued by the agent) -> res[TAIL]
#define HTP_TAIL_FASTACK (1U << 1)  // TAIL: with DEFERPW, the next step asks the agent for an immediate pause ack (no wait for a full ring)
#define HTP_TAIL_AGENTRSP (1U << 2) // TAIL: with DEFERPW, the response (L2 flush of the logits + dspqueue_write) is sent by the DMA agent from
                                    // its idle hook (ring full / paused), off the main thread's step tail; the main thread settles it at the gate
#define HTP_TAIL_FILL0   (1U << 3)  // TAIL: a step that continues a handed-over stream issues without the in-flight cap (QCAP) until the
                                    // ring is full or its first tile is released (keeps the DRAM busy across an early pause ack)
#define HTP_TAIL_OPTRACE (1U << 4)  // TAIL: with TRACE and PROFILE=1, per-op agent bytes landed / issued (and op-chain DMA bytes with
                                    // MDF2 SDCNT) at op start / end in the op's profile words pmu[0..5] (units of 128 B, cumulative in the step)
#define HTP_MD_RES_TAIL  (HTP_MD_RES_WORDS - 148) // TAIL: res[TAIL] = 'MDTL', +1 checkpoint mask, +2..+3 abs qtimer of t0, +4.. t[NCP], then (landed KiB | issued KiB << 16)[NCP]
#define HTP_TAIL_VPROTO  (1U << 29) // TAIL: commit word V (plan step.vproto): after the last op the DSP flushes the logits, then publishes V = seq (release, flushed) in the result area; with VCHECK also a checksum of the logits
#define HTP_TAIL_VARM    (1U << 27) // TAIL: with VPROTO (plan step.varm): the DSP arms the next step into private input slots (never into host tensors), runs it ahead, resolves the host request against the armed inputs; a mismatch is fatal (stage 2)
#define HTP_TAIL_LSLOT   (1U << 26) // TAIL: with VARM (plan step.lslot): the armed step writes its logits into the L area behind the result words of the batch buffer it was armed in and runs entirely (lm_head included) before the host request arrives; V names the batch whose L area holds the committed logits (res[V+3]), 0xffffffff = the graph's logits tensor
#define HTP_TAIL_VCHECK  (1U << 28) // TAIL: with VPROTO, the DSP stores a checksum of the logits it published (res[V+1] sum, res[V+2] xor); the host compares it with the logits it reads after V
#define HTP_MD_LSLOT_NONE 0xffffffffu
#define HTP_MD_RES_V     (HTP_MD_RES_WORDS - 256) // res[V] = seq (low 32 bits) of the last committed batch, +1 sum, +2 xor of the logits words
#define HTP_TAIL_ORD     (1U << 7)  // TAIL: plan step.ord: every publish / release / job completion of an HVX thread drains the HVX queue by a data dependence (hex_hvx_drain) before its syncht, and decode-GEMV activation / folded-norm / GLU rows are read through L2 by HVX (SDACT + SDGAM) instead of UDMA; an activation row that cannot take the L2 path ends the batch with step failure 43
#define HTP_TAIL_ACTCHK  (1U << 6)  // TAIL: debug detector (plan diag.act_check): after every UDMA read of a decode-GEMV activation / folded-norm row (md_fused_act, hvx_mm_transfer_act_dma) the VTCM copy is compared with the same bytes read through L2; a mismatch ends the batch with step failure 41
#define HTP_TAIL_PUBF    (1U << 5)  // TAIL: plan step.pub_fence: syncht before every cross-thread publish of stored data (work-queue job publish, QFUSE quant->consume barrier, HMX queue push / completion); H-PUB class fix
#define HTP_TAIL_RELF    (1U << 8)  // TAIL: plan step.release_fence: every ring-cell release (MQ_SIGNAL of the Qwen step engine, SC_SIGNAL of the Llama step engine, md_pf_release_tile of the old runtime) is preceded by a syncht, i.e. the releasing thread's earlier loads (HVX tile reads) are complete before the agent may reissue the cell (H-REL class fix)
#define HTP_TAIL_CKW     (1U << 9)  // TAIL: with (plan diag.ck_weights): ck mode 6 = mode 3 plus, per GEMV op and batch, hashes of the weight tiles AS READ FROM THE RING (before and after the dot product), of the quantized activation vector in VTCM and of the tile outputs before any store
#define HTP_TAIL_DLY     (1U << 10) // TAIL: debug (plan diag.op_delay): the main thread spins 16 us before every op of a schedule-driven decode batch (timing-only control for the per-op DMA round trip of diag.ck_inputs)
#define HTP_TAIL_CKD     (1U << 11) // TAIL: with CKI (plan diag.ck_inputs_dma_only): the per-op input check does the DMA reads only (no cache-view reads, no comparison): isolates the DMA round trip from the cache reads
#define HTP_TAIL_CKI     (1U << 12) // TAIL: with (plan diag.ck_inputs): ck mode 5 = mode 3 plus, before EVERY op (after the input flush), the cache view against the DMA view of every non-weight input (first 64 KiB): a mismatch is a missed flush or a stale line (event 32)
#define HTP_TAIL_CKO     (1U << 13) // TAIL: with (plan diag.ck_ops): ck mode 4 = mode 3 plus the DMA view of EVERY op output (first 16 KiB) and one stamp per GDN input
#define HTP_TAIL_CKE     (1U << 14) // TAIL: with CK + CKL (plan diag.ck_events): events-only full-window guard: K/V / state-slot / GDN-input views and the logits stamp every batch, each batch dumped in its own response
#define HTP_TAIL_HVT     (1U << 15) // TAIL: debug (plan diag.hvx_test): checked HVX compute test, one arm per decode batch (records 182-184)
#define HTP_TAIL_BWC     (1U << 16) // TAIL: debug (plan diag.bw_check): once per process a CHECKED DMA bandwidth test (patterned DDR buffer streamed through the VTCM ring on one chain, every landed slot verified by HVX before reuse), full speed and paced to ~38 GB/s; records 178/179
#define HTP_TAIL_HKC     (1U << 17) // TAIL: debug (plan diag.hook_cost): cycle-counter stamps of the agent hook calls by segment WITHOUT any HAP_perf_get_qtimer_count (production-like cost); dumped as record 175 without MDDECT
#define HTP_TAIL_CKL     (1U << 18) // TAIL: with CK, light guard mode (plan diag.ck_light): only the GDN state slots, GDN / FA / last-op outputs and the K/V views are stamped; all batches are recorded
#define HTP_TAIL_CK      (1U << 19) // TAIL: guard mode (plan diag.ck): checksum and finiteness stamps of op outputs, GDN state slots and FA K/V views for MD_CK_STEPS batches, dumped as mdtrace chunks; a non-finite value ends the batch with reason 93
#define HTP_TAIL_PACE    (1U << 20) // TAIL: debug (plan diag.pace_replay): at the first bind of the step engine, replay the lm_head descriptors of the table with six issue patterns (flood, steady, bursts, depth-limited), DMA only, result record 174
#define HTP_TAIL_FAPAUSE (1U << 21) // TAIL: debug (plan diag.fa_pause): the step engine's agent issues no descriptor while an FA op runs (the FA's own K/V DMA runs alone)
#define HTP_TAIL_QCAP    (1U << 22) // TAIL: with STEPQ (plan stream.sched_qcap), the step engine's agent keeps at most ctx->md_qcap bytes (plan stream.qcap) in flight, as the old runtime does
#define HTP_TAIL_TRACEQ  (1U << 23) // TAIL: debug trace mode (plan key diag.trace): one decode step is recorded as compact events (md-trace.h) and dumped in result records 170/171
#define HTP_TAIL_ASSIST  (1U << 24) // TAIL: with STEPQ (plan stream.assist), the DMA agent computes landed GEMV tiles while it is blocked on a ring-release counter and the stream has credit (claim flags per item: whoever claims a tile computes it)
#define HTP_TAIL_STEPQ   (1U << 25) // TAIL: with STEP, the tables are the Qwen3.5 family (md-q35.c, plan model.arch qwen35 with stream.sched)
#define HTP_TAIL_STEPX   (1U << 30) // TAIL: with STEP, the agent continues across batches (plan stream.xcont with stream.sched): prefetches the head of the next step at the tail of this one
#define HTP_TAIL_STEP    (1U << 31) // TAIL: run the planned decode batch from the generated schedule (md-step.c, plan key stream.sched)
#define HTP_TAIL_NCP     32

// request word of the Llama-tree step options. The Llama and Qwen3.5 trees had allocated md_tail bits 5-8, 14, 21-25
// md_f2 bits 30-31 independently; at the merge into main the Qwen3.5 allocation kept md_tail / md_f2 and the Llama-only options moved here.
#define HTP_T2_FAEARLY   (1U << 0)  // with STEP (plan kernels.fa_early): rope_k and the two SET_ROWS of a layer run inside the FA job on the main thread (memdec.c FAEARLY)
#define HTP_T2_CAPOP     (1U << 1)  // op-output capture of one decode step (main.c md_cap_after_op)
#define HTP_T2_SRNOVER   (1U << 2)  // plan step.sr_verify false: the batch-end read-back check of the current-row SET_ROWS writes is skipped
#define HTP_T2_KVRAW     (1U << 3)  // plan sched.kv_order raw (ablation): the table was generated with the K/V blocks issued in raw order
#define HTP_T2_KVAFTER   (1U << 4)  // plan sched.kv_after: the table was generated with the K/V blocks behind all qkv tiles
#define HTP_T2_FACUR     (1U << 5)  // FA (plan kernels.fa_cur): the block-outer decode FA attends over the CACHED rows only and merges the current token's
                                    // K/V row as a final one-row block; no K/V fix-up copy, no SET_ROWS -> FA data dependency (was md_f2 bit 30 in the Llama tree)
#define HTP_T2_FASFEXACT (1U << 6)  // FA (plan kernels.fa_softmax=f32): the softmax of the x block bodies runs in f32 (was md_f2 bit 31 in the Llama tree)
#define HTP_T2_L2KEEP    (1U << 7)  // plan step.l2_keep: the host flags graph inputs / outputs (MD_IN / MD_OUT); the DSP keeps L2 across continued decode steps
#define HTP_T2_SYNCG_SHIFT 8        // bits 8..13: plan stream.sync_group, compared with STEP_SYNC_GROUP of the Llama table (memdec.c, reason 21)
#define HTP_T2_SROW (1U << 20) // (plan stream.srow ring, rule zero step 3): stream engine: the gamma of every RMS norm folded into a GEMV is a ring item of the agent chain (kind 3), not a side DMA of the op prologue
#define HTP_T2_FABLK (1U << 21) // (plan threads.fa_balance block): the ring-mode (KVS records) block-outer decode FA splits the K/V blocks over the FA workers (all heads each, per-head partials merged in worker order) instead of the heads
#define HTP_T2_FASF  (1U << 22) // (plan kernels.fa_mac sf): the x block bodies run QK / PV with the v79 IEEE sf-accumulate HVX instructions (md-fasf.h: K block transposed by words + vdmpyacc, PV vmpyacc); v79+ skels only, older arch = the kvl bodies
#define HTP_T2_FAQT  (1U << 23) // (plan kernels.fa_qk t16): block-split FA (HTP_T2_FABLK), head_dim 64 GQA-4 groups: QK by register-transposed 16-row K tiles (md-fasf.h mdq_qk) instead of the kvl reduction tree
#define HTP_T2_FAHMX (1U << 24) // (plan kernels.fa_hmx block): block-split FA (HTP_T2_FABLK), head_dim 64 GQA 4: QK and PV of every group as HMX tile ops (one HMX job per op serving per-worker mailboxes), softmax and the f32 accumulators on HVX
#define HTP_T2_FAHPV (1U << 25) // (plan kernels.fa_hmx pv, with HTP_T2_FAHMX): only PV of the block-split FA on HMX; QK (kvl or t16) and softmax stay on HVX
#define HTP_T2_FAKTS (1U << 26) // (plan stream.kv_tiled): the K / V records of the stream engine come from the tile-layout shadow of the KV cache (mirror, md_kvt_fd), 2 KiB aligned in the ring; the block-split HMX FA reads its tiles in place
#define HTP_T2_FAKTSV  (1U << 27) // (plan stream.kv_tiled_v): only the V records come from the tile shadow (K row-major from the cache); with kernels.fa_hmx pv
#define HTP_T2_FAHPIPE (1U << 28) // (plan kernels.fa_hmx_pipe): the HMX PV of a group runs while the worker does the next group's QK + softmax (two P / V / O tile sets)
#define HTP_T2_FAQS    (1U << 29) // (plan kernels.fa_qprep shared): the Q rows and q vectors of the block-split FA are built once, split over the workers
#define HTP_T2_FAXSEG  (1U << 30) // (plan kernels.fa_x_seg threads): the head_dim-256 x decode FA splits every KV head into one segment per FA thread (items = KV heads x threads, static round-robin) instead of threads / KV heads segments
#define HTP_T2_ARMDMA (1U << 31) // (plan step.arm_dma, rule zero): the armed step's embedding row: the lm_head tile-row of the token comes into a VTCM staging area by UDMA (op area above the input snapshot), no l2fetch / scalar reads of DDR; an unarmed step's residual row outside VTCM (the host embedding, MUL_MAT_ADD src2) is moved by UDMA into the private slot area
// (md_ebv[3] bits; md_tail2 / md_f2 / md_idle / md_tail have no free bit)
#define HTP_EBV3_L2RANGES 0x00001000u // plan step.l2_end "ranges" (env MDL2RANGES): end of a stream-engine step followed by an armed step: no whole-L2 operation; ranged clean of the
                                     // logits row when HVX stored it, ranged clean + invalidate of the unpatched host inputs (MD_IN). Valid only for a rule-zero plan (rule0_check)
#define HTP_EBV3_LOGDMA  0x00008000u // plan step.logits_dma (env MDLOGDMA): the lm_head GEMV writes its output tiles into VTCM (op area) and the row goes to the logits tensor by one
                                     // UDMA on dma[0] (popped after md_vs_wait on the armed path, after the op loop on the host path) instead of HVX stores into DDR
#define HTP_T2_FAFIX_SHIFT 16       // bits 16..18: plan sched.fa_fixup of the resident layers' FA (compared with STEP_FA_FIXUP, reason 19)
#define HTP_MD_RES_SPEC  (HTP_MD_RES_WORDS - 17) // res[SPEC..SPEC+7] = magic, state, commits, misses, timeouts, reason, token, gate wait
// MDSELFRUN log (L area of the trigger batch, written once after the window): [0] magic, [1] steps requested, [2] entries, [3] end (0 = all steps ran, 1 | reason << 8 = an arm
// failed, 2 | status << 8 = a step failed, 3 = VTCM release / kill), [4..5] reserved; then per entry: token, qtimer (low 32 bits) after the step, ticks of the step's ops.
// Entry 0 = the trigger step (committed against the host's request), entries 1..n = the self-resolved steps.
#define HTP_SR_MAGIC 0x4d445352u
#define HTP_SR_HDR   6u
#define HTP_SR_EW    3u
#define HTP_MD_MAX_BAN   15  // res[DECT..DECT+4] = magic, pre, dec, head, post (qtimer ticks)

// memdec Q35IDLE (htp_opbatch_req.md_idle, host env GGML_HEXAGON_MDIDLE): DRAM idle time of the Qwen3.5 decode step
#define HTP_IDLE_FAKVR   (1U << 0)  // decode HMX FA: K/V loaded once per op as contiguous full rows (all K/V heads) into VTCM, the
                                    // per-head passes read the resident copy (same values and arithmetic, no 2-D 512-B-row DMAs)
#define HTP_IDLE_GDNLAZY (1U << 1)  // GDN record path (HTP_F2_GDNREC): retire the per-item state write-backs without waiting (only
                                    // the completed ones after each item, the rest at the end); records are released when retired
// bit 2 and bit 3 were dropped at the merge with q4b-ring: its HTP_RING_DECKP / compact GEMV / BIG2 do the same
#define HTP_IDLE_LTOKEN  (1U << 2)  // (plan step.logits token): an armed step publishes only its greedy token (V words 1 / 2 = token / ~token); its logits are not flushed by the V commit (the lm_head consumer always stores them; the end-of-step L2 clean writes them back); the host writes -inf logits with 0 at the token
#define HTP_IDLE_NRMSPLIT (1U << 3)  // (plan qwen35.norm_split): the RMS norm folded into a GEMV runs pass 1 (sum of squares, rsqrt) on the main thread and pass 2 (x * scale * gamma, elementwise) per block in the quant tasks (bit-identical). Bit 3 was qwen35.fa_heads
#define HTP_IDLE_AGTAIL  (1U << 4)  // the DMA agent computes last-round tiles of the running GEMV (fewer tiles left than consumers) when
                                    // at least QCAP / 2 bytes are in flight on its chain (same tile kernel as the consumers)
#define HTP_IDLE_FAKVPF  (1U << 5)  // with FAKVR + MDKVPF: the HMX decode FA reads the K/V views the DMA agent copied into the reserved
                                    // region after the QKV GEMV (rows of this step's SET_ROWS re-read first); no K/V DMA in the FA
#define HTP_IDLE_KVHALF  (1U << 6)  // MDKVPF K/V area of 520 KiB (n_kv <= 256, 1 KiB rows) instead of 1 MiB + 2 KiB
#define HTP_IDLE_HMXPOLL (1U << 7)  // the HMX worker thread polls (400 x pause(255), ~50 us) before it sleeps on its futex (v79 default: sleeps at once,
                                    // so every HMX job of the decode FA waits for a futex wake-up)
#define HTP_IDLE_AGTK_SH 8           // bits 8..11: AGTAIL helps in the last k rounds (fewer than k x consumers tiles left; 0 = 1)
#define HTP_IDLE_L2PF    (1U << 12) // MD_GDNPREP / MD_GNORM / MD_ROWNORM / MD_GATEMUL: l2fetch of each thread's input rows before the loads
#define HTP_IDLE_DRCOMPACT (1U << 13) // with DIRTYHI: the L2 dirty-range table is compacted after every op prologue step (scan bound = count)
#define HTP_IDLE_GDNPF   (1U << 14) // GDN record path: l2fetch of the q / k / v rows of each thread's items at the op start
#define HTP_IDLE_XCNA    (1U << 15) // XCONT without MDSPEC: the agent streams the next step's first tiles into the ring after the step
                                    // (during the response and the host gap); used when the next request is the same batch, else drained
#define HTP_IDLE_RSPP    (1U << 16) // recurrent state ping-pong (needs the host's shadow inputs): the conv step and the GDN of a decode
                                    // step read the state from buffer P[par] and write it to P[1 - par]
                                    // par comes with the request (md_idle_rsv bit 0, the host flips it per decode step). A step that
                                    // is thrown away (speculation miss) leaves P[par] intact: rollback without a copy.
#define HTP_IDLE_MISSDBG (1U << 17) // debug: every third armed step uses a wrong token (forced speculation miss: tests the rollback)
#define HTP_IDLE_FAPREP  (1U << 19) // with FAKVR / FAKVPF: the HMX decode FA prepares the K / V tiles of every head and block in one dispatch
                                    // at the op start (instead of one K-prep and one V-prep dispatch per block and head)
#define HTP_IDLE_DMADIRTY (1U << 18) // decode conv step / GDN: DMA-only state outputs are not marked dirty (no L2 walks over them)
// memdec Q35WB (same word): the delta-state write-back of the GDN record path (HTP_F2_GDNREC) goes through the DMA agent's own
// chain instead of the consumers' chains: a consumer only marks a head computed; the agent links one VTCM -> DDR descriptor per
// head (64 KiB) behind its read stream once HTP_IDLE_WBG(x) heads in order are ready (or the last ones), and releases the
// head's record when that write has completed. Same bytes to the same destination; one chain instead of 1 + 5 (the px2 bench
// group 9 measured the two-chain read/write mix at 70-71 GB/s total, a single chain with >= 256 KiB write groups at 74.6-75.5).
#define HTP_IDLE_AGWB    (1U << 20)
// bits 21, 22 (Q35WB: exact multi-consumer split of last-round GEMV tile-rows) were tried and removed (neutral)
// bit 22 is reused: TG4 = the Qwen3.5 step engine runs the table variant generated with stream.sync_group 4 (v75 4B only; ring cells are reissued after a 4-action cushion of the consumer instead of right after the tile's own release; H-REL arm)
#define HTP_IDLE_TG4     (1U << 22)
// bit 21 is reused: memdec (cache-read rule): the Qwen3.5 step engine reads the DMA-written conv output (q / k rows of MD_GDNPREP, v rows of the GDN op) by DMA into VTCM
// never through the DSP cache (class rule: bytes written by a DMA into DDR are not read through a cache; 6.20 / 6.21)
#define HTP_IDLE_DMAIN   (1U << 21)
// memdec Q35KV (same word): the K/V blocks of every decode HMX FA (64 positions, K then V per block) are records of the DMA
// agent's single ordered stream (the KVS kind 1 plan, placed after the GEMV tiles before the FA), consumed by the HMX FA
// the resident-row layout of FAKVR (rows of this step's SET_ROWS re-read into the records first); the FA itself moves no K/V.
// Unlike MDKVPF the records live in the weight ring, so the XCONT continuation and the speculation rollback stay on.
#define HTP_IDLE_HKVS    (1U << 23)
// memdec Q35KV (host only): RSPP mirror buffer allocated at the first graph that reads the recurrent-state cache (the warm-up),
// not at the first decode step after the prompt (the 20 MB allocation + DSP mapping cost ~3-5 ms in that step)
#define HTP_IDLE_RSPRE   (1U << 29)
// memdec Q35KV (host only): the batch of a newly converted graph is saved for reuse at once (not only from its first cache hit),
// so the first decode step after the prompt already carries a plan id: the DSP keeps its plan and arms speculation there
// (the second decode step is then speculated instead of paying the host round trip)
#define HTP_IDLE_SAVE0   (1U << 30)
// memdec Q35KV (host only): with host polling off (OPPOLL=0), poll for the response anyway when the previous response did not
// arm a speculative step (the DSP then waits for this host's next request: the wake-up latency of a blocking read is on the path)
#define HTP_IDLE_APOLL   (1U << 31)
#define HTP_IDLE_WBG_SH  24          // bits 24..28: heads per write group (0 = all heads of the op)
#define HTP_IDLE_WBG(x)  (((x) >> HTP_IDLE_WBG_SH) & 31u)
// memdec (htp_opbatch_req.md_ring, host env GGML_HEXAGON_MDRING): with MDKVS, the K/V blocks of every decode FA go
// through a separate window of HTP_RING_W(x) slots (one K + V block of 64 positions each, HTP_RING_SLOT bytes) at the end of
// the reserved region instead of through the weight ring (the ring shrinks by the window). The DMA agent issues them on its
// own chain as a side stream (ahead of further weight descriptors, as soon as a slot is free), so the weight ring keeps
// prefetching weights while the FA computes. HTP_RING_CAP: while the side stream still has blocks of the FA whose QKV GEMV
// has started (HTP_RING_ALWAYS: of any FA), at most CAP x 128 KiB of weight descriptors are in flight on the agent chain (the
// K/V blocks queue behind them).
#define HTP_RING_W(x)     ((x) & 0xfu)
#define HTP_RING_CAP(x)   ((((x) >> 4) & 0x1fu) * 128u * 1024u)
#define HTP_RING_ALWAYS   (1U << 9)
// HTP_RING_DECKP (host): decode graphs of GGML_HEXAGON_MDPFDEC compute their MUL_MAT kernel parameters (and the MUL_MAT_ADD /
// NX fusion checks) with the normal op budget (same kernels / fusions as without the larger decode reserve), the other ops with
// the smaller op area; on the DSP a GEMV streamed by the agent whose stock VTCM layout does not fit the op area places its
// activation rows (quantized, raw) at the op-area base (the only op-area buffers that path uses); every other op keeps its own
// VTCM check (VTCM_TOO_SMALL).
#define HTP_RING_DECKP    (1U << 10)
// HTP_RING_BIG2 (DSP): the reserved region may take all of VTCM but 512 KiB (default cap 3/4, with HTP_F2_BIGRING 7/8)
#define HTP_RING_BIG2     (1U << 11)
#define HTP_RING_SLOT     (256u * 1024u)
// memdec (htp_opbatch_req.md_leaf, host env GGML_HEXAGON_MDLEAF): weight bytes in 4 KiB SMMU leaves pay a cold translation
// every token (each page is read once per token). HTP_LEAF_BENCH (with GGML_HEXAGON_DMABENCH=1, MDMAP, MDF2 MAPALL|SRALL): the
// first batch runs the pre-walk microbenchmark (leaf_bench.h) instead of the other bench cases.
#define HTP_LEAF_BENCH    (1U << 31)
// HTP_LEAF_ON: same-chain translation pre-walk. After each weight descriptor the DMA agent keeps a probe cursor HTP_LEAF_DIST bytes
// ahead in stream order (weights of the planned GEMVs, K/V records skipped) and pushes, for every HTP_LEAF_SEG bytes the cursor
// passes inside a slow chunk of the startup map, one 2-D descriptor of 64-B rows at HTP_LEAF_STRIDE source stride into a 4 KiB
// VTCM sink. Touching one page per 64 KiB before the stream reaches it makes the whole 64 KiB warm.
#define HTP_LEAF_ON        (1U << 0)
#define HTP_LEAF_STRIDE(x) (((x) >> 4) & 0xfu ? 1u << (12 + (((x) >> 4) & 0xfu)) : 65536u)                        // bits 4-7: log2 - 12 (0 = 64 KiB)
#define HTP_LEAF_DIST(x)   (((x) >> 8) & 0xffu ? (((x) >> 8) & 0xffu) * 262144u : 1048576u)                        // bits 8-15: x 256 KiB (0 = 1 MiB)
#define HTP_LEAF_SEG(x)    (((x) >> 16) & 0xfu ? (((x) >> 16) & 0xfu) * 131072u : 524288u)                        // bits 16-19: x 128 KiB (0 = 512 KiB)
#define HTP_LEAF_ALL       (1U << 20) // probe the fast (2 MiB-leaf) chunks too (cost of the probes where translation is free)
#define HTP_LEAF_KV        (1U << 21) // probe the K/V records of the decode FAs too (K / V views of the cache; no startup map: always)
#define HTP_LEAF_SINK      4096u
#define HTP_RING_MAXW     15

// md_kvl[HTP_KVL_SLOTS] slot plan: slot = enum kvl_op for the library ops (0..12 and 16..20, kvl.h; kernels.kvl.<op> plan keys), 13 free
// (was the kernels.gdn selector, retired: the GDN kernel is kernels.kvl.gdn = slot KVL_GDN 11), 14 = HTP_KVL_SLOT_CONV, 15 = HTP_KVL_SLOT_LMHEAD, 21..31 free
#define HTP_KVL_SLOTS 32
#define HTP_KVL_SLOT_KGDN 11     // = enum kvl_op KVL_GDN (kvl.h; _Static_assert in gated-delta-net-ops.c): kernels.kvl.gdn, read by the host / q_hvt for the A/B arm length
#define HTP_KVL_SLOT_LMHEAD 15   // md_kvl slot between the KVL ops (enum kvl_op 0..12 and 16..20)
// diag.hvx_test (md-q35.c q_hvt, one arm per decode batch, inside the batch): arm duration of the checked HVX test and of the GDN kernel A/B arm (with kernels.kvl.gdn: default vs the variant).
// The host's V-protocol wait (step.vproto) is HTP_V_WAIT_MS per batch: an arm must end well inside it (the host refuses the plan otherwise)
#define HTP_HVT_ARM_MS    30000
#define HTP_HVT_AB_ARM_MS 4000
#define HTP_V_WAIT_MS     30000
#define HTP_KVL_SLOT_CONV 14     // (plan kernels.conv): conv unit kernel, 0 = gathers (md_ssm_conv_decode_4), 1 = perm (vrdelta / vdelta, md-convperm.h); bit-identical

#define HTP_APOLL_WAITP(x) ((x) & 0xffffu)   // diag.agent_wait_pause (cycles)
#define HTP_APOLL_FAHQ   (1U << 16)   // (plan kernels.fa_qk hmx, env MDFAHQ): block-split decode FA (HTP_T2_FABLK): QK of all heads on HMX (K rows as activation tiles, block-diagonal Q^T weights, one 32-column score tile per 32 K rows), v75 + v79
#define HTP_APOLL_FAHQPV (1U << 17)   // PV (plan kernels.fa_hq_pv, env MDFAHQPV; with HTP_APOLL_FAHQ): PV of all heads on HMX (block-diagonal P activation rows, V record rows as weight tiles), acc = acc * ms + O on HVX
#define HTP_APOLL_FAHQ2P (1U << 18)   // diagnostic (env MDFAHQ2P, not a plan key): every block runs the uncentered product first and centers on its own max (isolates the stale-max centering)
#define HTP_APOLL_FAHQDG (1U << 19)   // diagnostic (env MDFAHQDG, with MDFAPH): K tiles -> qprep, QK round trip -> rel, V tiles -> merge, PV round trip -> barrier slots
#define HTP_APOLL_FAHQSFM (1U << 20)  // softmax (plan kernels.fa_hq_sfm, env MDFAHQSFM; with HTP_APOLL_FAHQPV): softmax of all heads in the product's transposed layout (md_hq_sfmT)
#define HTP_APOLL_FABAL  (1U << 21)   // (env GGML_HEXAGON_MDFABAL=1, diagnostic, default off; MEASURED no gain): block-split FA (HTP_T2_FABLK) static balance (md_fa_bk_balance)
#define HTP_APOLL_FATS   (1U << 22)   // (env GGML_HEXAGON_MDFATS=1, default off): block-split + HQ PV: the nb % n last K/V blocks split by KV group over all FA workers (md_fa_thread_bo_xb)

struct htp_opbatch_req {
    uint64_t seq;         // Sequence number
    uint32_t n_bufs;      // Number of buffers
    uint32_t n_tensors;   // Number of tensors
    uint32_t n_ops;       // Number of ops
    uint32_t n_traces;    // Number of trace descriptors per thread
    uint32_t md_flags;    // memdec: HTP_MD_* flags
    uint32_t md_pf_vtcm;  // memdec: bytes reserved at the top of VTCM for cross-op weight prefetch (0 = none)
    uint32_t md_qcap;     // memdec: agent in-flight cap in bytes at all times (0 = none)
    uint32_t md_rsv;
    uint32_t md_flags2;   // memdec: HTP_MD2_* flags
    uint32_t md_rsv2;     // memdec: bits 0..7 = HTP_MD2_FASK blocks per segment
    uint32_t md_n_ban;    // memdec (MDSPEC): tokens excluded from the DSP argmax (host logit bias -inf)
    int32_t  md_ban[HTP_MD_MAX_BAN];
    uint32_t md_pwr;      // memdec F1: HTP_PWR_* extra DSP power votes (GGML_HEXAGON_MDPWR), applied once when they change
    uint32_t md_f2;       // memdec F2: HTP_F2_* layer-0 first-use experiments (GGML_HEXAGON_MDF2)
    uint32_t md_ring;     // memdec: HTP_RING_* (GGML_HEXAGON_MDRING): K/V window outside the weight ring
    uint32_t md_ring_rsv;
    uint32_t md_tail;     // memdec TAIL: HTP_TAIL_* step-boundary trace / step-tail options (GGML_HEXAGON_MDTAIL)
    uint32_t md_tail_rsv;
    uint32_t md_idle;     // memdec Q35IDLE: HTP_IDLE_* decode idle-time options (GGML_HEXAGON_MDIDLE)
    uint32_t md_idle_rsv; // memdec Q35IDLE (RSPP): bit 0 = recurrent-state parity of this batch
    uint32_t md_leaf;     // memdec: HTP_LEAF_* (GGML_HEXAGON_MDLEAF): translation pre-walk of 4 KiB-leaf weight chunks
    uint32_t md_leaf_rsv;
    uint64_t md_vbmask[HTP_KVL_VBMASK_WORDS]; // KVL device bench (GGML_HEXAGON_MDVBENCH, with HTP_MD_BENCH): bit per registry index of the variants to bench
    uint32_t md_vbcfg;     // KVL bench: bits 0..2 shape mask (0 = all), bits 8..15 max worker threads (0 = all)
    uint32_t md_vbrsv;
    uint32_t md_ebv[4];    // MDEBVAR (effective-bound replay variants): [0] in-flight cap KiB | issue gap ns << 16, [1] boundary stall us | drain << 16, [2] small-DMA threads | period us << 8, [3] reserved
    uint8_t  md_kvl[HTP_KVL_SLOTS];   // kernel variant library (htp/kvl): registry index + 1 per op (slot = enum kvl_op), 0 = default kernel (GGML_HEXAGON_MDKVL; slot plan above)
    // md_kvl[HTP_KVL_SLOT_LMHEAD] (LM, plan key kernels.lm_head / GGML_HEXAGON_MDLMK): kernel of packed 576-B tile-rows: 0 = md4_vec_dot_q4_0_1t_c, 1 = lm p, 2 = lm p4, 3 = lm p15 (v75 only)
    uint32_t md_qtab_fp;   // (plan stream.table): FNV-1a fingerprint of the step-table file the plan names (0 = none); the file is the batch buffer with fd md_qtab_fd
    uint32_t md_qtab_fd;
    uint32_t md_qtab_bytes;
    uint32_t md_qtab_rsv;
    uint32_t md_kvt_fd;    // (plan qwen35.kv_tiled): fd of the tile-layout shadow of the KV cache buffer (0 = off); the cache buffer has fd md_kvt_cfd
    uint32_t md_kvt_cfd;
    uint32_t md_kvt_epoch; // (kv_tiled): cache epoch; a layer whose shadow was built in an older epoch is rebuilt by its next decode FA
    uint32_t md_sres;      // (plan stream.static resident, vtcm.static): bytes of the resident static area of a Qwen3.5 step table (decode batches; 0 = none): the reserve carves MDC_STAT of that size
    uint32_t md_tail2;     // MX (main): HTP_T2_* Llama-tree step options (moved out of md_tail / md_f2 at the merge)
    uint32_t md_tail2_rsv; // (agent poll word, HTP_APOLL_*): bits 0..15 = diag.agent_wait_pause cycles (pause after a failed agent wait on a worker counter, 0 = none)
    uint32_t md_selfrun;   // MDSELFRUN (declared diagnostic, GGML_HEXAGON_MDSELFRUN=<start>:<n>): on the trigger batch only, n = self-resolved decode steps after it (0 = off)
    uint32_t md_selfrun_rsv;
    // struct htp_buf_desc  bufs[];    -- dspqueue buf 0
    // struct htp_tensor    tensors[]; -- dspqueue buf 0
    // struct htp_op_desc   ops[];     -- dspqueue buf 0
};

struct htp_opbatch_rsp {
    uint64_t seq;            // Sequence number
    uint64_t cycles_start;   // Start cycle counter
    uint64_t cycles_stop;    // Stop cycle counter
    uint32_t status;         // HTP_STATUS_...
    uint32_t n_bufs;         // Number of buffers
    uint32_t n_tensors;      // Number of tensors
    uint32_t n_ops;          // Number of op profile descriptors
    uint32_t usecs;          // Number of usec
    uint32_t n_traces[HTP_MAX_NTHREADS + 1];
    uint32_t md_armed_rsp;        // memdec: 1 = the DSP armed a speculative next step after this batch
    uint32_t md_vs_rsv;
    // struct htp_prof_desc profs[];  -- dspqueue buf 0
};

#endif /* HTP_OPS_H */
