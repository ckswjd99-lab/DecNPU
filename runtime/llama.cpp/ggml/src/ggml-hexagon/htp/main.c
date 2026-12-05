#pragma clang diagnostic ignored "-Wgnu-zero-variadic-macro-arguments"
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wunused-variable"
#pragma clang diagnostic ignored "-Wunused-but-set-variable"

#include "md-hot.h"
#include <HAP_farf.h>
#include <HAP_perf.h>
#include <AEEStdErr.h>
#include <dspqueue.h>
#include <HAP_compute_res.h>
#include <HAP_etm_config.h>
#include <HAP_mem.h>
#include <HAP_power.h>
#include <HAP_ps.h>
#include <HAP_dcvs.h>
#include <qurt.h>
#include <qurt_thread.h>
#include <qurt_memory.h>
#include <remote.h>
#include <string.h>
#include <stdatomic.h>

#include "hex-utils.h"
#include "dma-queue.h"
#include "hmx-queue.h"

#define GGML_COMMON_DECL_C
#include "ggml-common.h"
#include "hex-bitmap.h"
#include "htp-ctx.h"
#include "md-diag.h"
#include "htp-ops.h"
#include "htp-tensor.h"
#include "htp_iface.h"
#include "work-queue.h"
#include "hex-profile.h"
#include "allreduce-ops.h"
#include "md-gdn-ops.h"   // memdec
#include "htp-fence.h"
#include "md-arena.h"
#include "md-trace.h"   // debug trace mode (diag.trace)
#include "kvl/kvl.h"   // md_kvl_bad
#include "md-ledger.h"  // byte ledger (diag.ledger)
static uint32_t md_ot_s[400], md_ot_e[400];   // (MDDECT): op start / end, qtimer ticks after the begin of the step (records 185 / 189) // VA
#include "hvx-base.h"   // memdec: HVX argmax
#include <math.h>

// memdec state, see md_vs_* near process_opbatch
#ifndef HTP_MM_WEIGHT_TILE_SIZE_Q4_0
#define HTP_MM_WEIGHT_TILE_SIZE_Q4_0 576   // = matmul-ops.h (32 x 32 Q4_0 tile: 512 B quants + 32 fp16 scales)
#endif
#define MD_SPEC_MAX_IN   16
#define MD_SPEC_MAX_IDX  4
#define MD_SPEC_MAX_SR   128
#define MD_SPEC_SNAP     (128 * 1024)
#define MD_SPEC_GATE_TICKS (19200ull * 20)   // 20 ms without a request: give the step up (outputs untouched)

struct md_vs_state {
    uint32_t              plan_id;          // host batch id of the private copy (0 = none)
    bool                  cls_ok;
    uint32_t              cls_fail;         // which check rejected the batch (debug)
    uint32_t              n_bufs, n_tens, n_ops, cap_tens, cap_ops;
    struct htp_buf_desc   bufs[HTP_OP_MAX_BUFS];
    struct htp_tensor *   tens;             // resolved (DSP addresses)
    struct htp_op_desc *  ops;
    struct htp_prof_desc * pds;
    struct htp_opbatch_req req;             // flags of the batch the copy belongs to
    int32_t               t_embd, t_pos, t_mask, t_lmw, t_logits;
    int32_t               t_idx[MD_SPEC_MAX_IDX];
    uint32_t              n_idx;
    uint32_t              lm_op;
    uint32_t              gate_op;          // first op that writes a host-read output (MD_OUT)
    uint32_t              n_in;
    uint16_t              in_t[MD_SPEC_MAX_IN];
    uint32_t              snap_off[MD_SPEC_MAX_IN];   // offset of input j in the snapshot (128-aligned, aligned sizes)
    bool                  patched[MD_SPEC_MAX_IN];    // input j is rewritten by md_vs_arm (embd, pos, K/V idx, mask)
    struct htp_tensor *   run;              // VARM: tensor table the armed step runs with (patched inputs point into the private slots islot[ipar], the rest to the host tensors): runtab[ipar]
    uint32_t              cap_run;
    struct htp_tensor *   runtab[2];        // VARM: the two tables, built once per host batch (md_vs_build_run); an arm only selects one and redirects the logits to the L area of its batch
    bool                  rt_valid;
    struct htp_tensor *   live;             // (MDL2Z bit 4): one tensor table the armed steps run with; only the entries that differ between runtab[0] / [1] (ldiff) are copied in at each arm
    uint32_t              cap_live, n_ldiff;
    bool                  ldiff_ok;
    uint16_t              ldiff[64];
    uint8_t *             rt_islot;         // islot the tables were built for
    uint32_t              slot_off[MD_SPEC_MAX_IN];   // offset of patched input j in a private slot (128-B aligned sizes, in input order)
    uint16_t              lview[16];        // tensors that are views of the logits (flagged host outputs inside the logits range)
    uint32_t              lview_off[16];
    uint32_t              n_lview;
    float *               ebuf;             // dequantized embedding row of the armed token (cached memory; copied to the private slot with vector stores)
    uint32_t              ebuf_cap;
    uint32_t              ipar;
    uint8_t *             lbuf;             // LSLOT: L area the next armed step writes its logits to (behind the result words of the batch buffer it is armed in)
    uint32_t              lseq;             // seq of that batch
    uint32_t              lbytes;           // bytes of the L area
    uint32_t              n_sr;
    uint16_t              sr_dst[MD_SPEC_MAX_SR];
    uint32_t              sr_row;           // max row bytes of the K/V cells
    uint8_t *             kvsave;
    uint32_t              kv_cap;
    uint8_t *             snap;
    uint32_t              snap_len, snap_cap;
    uint32_t              trow;             // bytes of one lm_head tile-row (32 output rows)
    bool                  kv_pending;       // K/V save descriptors still on the main thread's DMA queue
    // armed step
    bool                  armed;
    uint32_t              idx_new;
    int32_t               tok;
    // stats
    uint32_t              n_commit, n_miss, n_timeout, n_arm_fail, consec_miss, reason;
    uint32_t              n_miss_drop;      // misses that ended the Qwen3.5 stream (the host's step started a fresh one)
    uint32_t              gate_ticks, arm_ticks, argmax_ticks;
    uint32_t              tm[8];            // debug timers (qtimer ticks), see md_vs_res_words
    uint32_t              tt[4];            // tail split: batch_end, match, arm, suspend (ticks after md_t_ops)
    uint32_t              miss_reason, miss_off, miss_a, miss_b;
    bool                  rspp;             // Q35IDLE: the batch has recurrent-state ops with shadows (RSPP)
    uint32_t              rs_par_next;      // Q35IDLE (RSPP): parity of the armed step
    int32_t               ban[HTP_MD_MAX_BAN];   // ban list of the running batch (read by the GEMV arg-max)   // last mismatch: reason, byte offset, DSP / host word
};

#define HMX_QUEUE_CAPACITY     128
#define HMX_QUEUE_STACK_SIZE   16384
#define WORK_QUEUE_CAPACITY    16
#define WORK_QUEUE_STACK_SIZE  32768   // 16 KiB overflowed worker 0 (canary word 62, pf fail 128) on the Qwen3-0.6B block-split HMX FA plans; = ggml-hexagon.cpp MDVSTACK size
#define MAIN_THREAD_STACK_SIZE 32768

_Static_assert(WORK_QUEUE_MAX_N_THREADS >= HTP_MAX_NTHREADS,
               "work-queue thread cap must be >= HTP_MAX_NTHREADS");

struct htp_handle {
    struct htp_context * ctx;
};

volatile uint32_t hex_l2f_nosync = 0;
volatile uint32_t md_pubfence = 0;   // HTP_TAIL_PUBF (hex-ord.h)
volatile uint32_t md_ord = 0;        // HTP_TAIL_ORD (hex-ord.h)
// bounded-wait watchdog (md-diag.h MD_SPIN_DIAG): per thread, the qtimer at the first 4096-iteration tick of the current wait
MD_HOTZ
void md_wait_fatal(uint32_t site, uint32_t a) {
    FARF(ERROR, "memdec WAIT WATCHDOG site %u a 0x%x: a wait exceeded 10 s, dying with a reason instead of hanging", site, a);
    md_diag_fixed(15, 0xdead0000u | (site & 0xffffu), site, a, 0, 0);
    abort();
}
static uint32_t md_wd_tid[16];
static uint64_t md_wd_t0[16];
MD_HOTZ
void md_wait_watchdog(uint32_t cnt, uint32_t site, uint32_t a, uint32_t b, uint32_t c) {
    const uint32_t tid = (uint32_t) qurt_thread_get_id();
    uint32_t i = 0;
    for (; i < 16; i++) {
        if (md_wd_tid[i] == tid) break;
        if (md_wd_tid[i] == 0) { uint32_t z = 0; if (atomic_compare_exchange_strong((_Atomic uint32_t *) &md_wd_tid[i], &z, tid) || z == tid) break; }
    }
    if (i == 16) return;
    const uint64_t now = HAP_perf_get_qtimer_count();
    if (cnt == MD_DIAG_MASK + 1) { md_wd_t0[i] = now; return; }   // first tick of this wait
    if (now - md_wd_t0[i] > MD_WD_TICKS) {
        FARF(ERROR, "memdec WAIT WATCHDOG site %u a 0x%x b 0x%x c 0x%x after %u spins: dying with a reason instead of hanging", site, a, b, c, cnt);
        md_diag_fixed(15, 0xdead0000u | site, a, b, c, cnt);
        abort();
    }
}
volatile uint32_t md_ord_agent_tid = 0;
volatile uint32_t md_ord_norel = 0;
volatile uint32_t md_l2all = 0;   // HTP_F2_L2ALL in a decode batch (dma-queue.h dma_queue_push_fresh)
volatile uint32_t md_ord_violation = 0;
volatile uint32_t md_ord_nohvx = 0xffffffffu;   // work-queue index of the thread without an HVX context (v75 scalar agent)
volatile uint32_t md_actchk = 0;     // HTP_TAIL_ACTCHK (matmul-ops.c md_actchk_row)
volatile uint32_t md_actchk_n = 0;   // rows checked in this batch (coverage: a decode batch with the detector on and no checked row ends with step failure 42)
volatile uint32_t md_cur_opc = 0, md_vt_lo = 0, md_vt_hi = 0;
uint32_t md_l2c[64];
// OPLED (memdec.h): per batch op start / end (qtimer low 32) and whether the op ran (0 = folded / deferred / absorbed), cumulative table returned as records 236-238:
// [0] KiB of the op's records, [1] first issue - t0, [2] last completion - t0, [3] chain-busy ticks, [4] consumer record-wait ticks (sum over threads),
// [5] steps, [6] op start - t0, [7] op end - t0, [8] steps the op ran; t0 = the batch's op loop start (signed, wraps as uint32)
static uint32_t md_oled_ts[MD_OLED_N], md_oled_te[MD_OLED_N], md_oled_t0;
static uint8_t  md_oled_ran[MD_OLED_N];
static uint32_t md_oled_c[MD_OLED_N][12];   // + [9] main-thread record wait
extern uint32_t md_oled_step;
extern uint32_t md_oled_sf[2][MD_OLED_N], md_oled_sl[2][MD_OLED_N], md_oled_sb[2][MD_OLED_N], md_oled_sy[2][MD_OLED_N];
static uint32_t md_rsp_fail = 0;   // failure word of the batch being answered (pf fail code | step abort site << 16 | 0xa000000 arena bind), returned in htp_opbatch_rsp.md_vs_rsv; the host prints it on any non-OK response
volatile uint32_t md_dmpoll_or = 0, md_dmpoll_n = 0;   // 2.9 // HTP_F2_L2ALL in a decode batch (dma-queue.h dma_queue_push_fresh)
volatile uint32_t md_dma_order = 0;
volatile uint32_t * md_diag_res = NULL;
uint32_t md_diag_keep[16][8];
volatile uint32_t md_spin_yield = 0;
volatile uint32_t md_ag_fast_on = 0;   // (MDAGFAST): memdec.c agent-only pushes
volatile uint32_t md_wait_dmpoll = 0;
volatile uint32_t md_wait_np = 0;
volatile uint32_t md_wq_old = 0;
extern volatile uint32_t md_dcap_state;
static inline uint64_t htp_mmap(uint32_t fd, uint64_t size, uint32_t flags) {
#if __HVX_ARCH__ > 79
    if (flags & HTP_BUF_EXTENDED) {
        HAP_mem_req_payload_t payload;
        memset(&payload, 0, sizeof(payload));
        payload.request_id = HAP_MEM_MAP;
        payload.mmap.len   = size;
        payload.mmap.prot  = HAP_MEM_CACHE_NON_SHARED | HAP_PROT_READ;
        payload.mmap.flags = HAP_MEM_FLAGS_EXTENDED_MAP;
        payload.mmap.fd    = fd;

        if (HAP_mem_request(&payload) != 0) {
            FARF(ERROR, "extended mmap failed : fd %u size %llu", fd, (unsigned long long) size);
            return 0;
        }

        return payload.mmap.dsp_va;
    }
#else
    if (flags & HTP_BUF_EXTENDED) {
        FARF(ERROR, "extended mmap is unsupported on v%d", __HVX_ARCH__);
        return 0;
    }
#endif

    if (size > UINT32_MAX) {
        FARF(ERROR, "mmap failed : size %llu exceeds 32-bit limit", (unsigned long long) size);
        return 0;
    }

    void * va = (void *)-1;
    for (int retry = 0; retry < 2; retry++) {
#if __HVX_ARCH__ > 73
        va = HAP_mmap2(NULL, (size_t) size, HAP_PROT_READ | HAP_PROT_WRITE, 0, fd, 0);
#else
        if (size > HTP_MMAP_MAX_VMEM) {
            FARF(ERROR, "mmap failed : size %llu exceeds 2GB limit for HAP_mmap", (unsigned long long) size);
            abort();
        }
        va = HAP_mmap(NULL, (int) size, HAP_PROT_READ | HAP_PROT_WRITE, 0, fd, 0);
#endif
        if (va != (void *)-1 && va != NULL) {
            return (uint64_t) (uintptr_t) va;
        }
        if (retry == 0) {
            FARF(HIGH, "mmap failed first try (va %p fd %u size %llu), retrying...", va, fd, (unsigned long long) size);
        }
    }
    return 0;
}

static inline void htp_munmap(uint64_t va, uint64_t size, uint32_t flags) {
#if __HVX_ARCH__ > 79
    if (flags & HTP_BUF_EXTENDED) {
        HAP_mem_req_payload_t payload;
        memset(&payload, 0, sizeof(payload));
        payload.request_id   = HAP_MEM_UNMAP;
        payload.munmap.dsp_va = va;
        payload.munmap.len    = size;
        HAP_mem_request(&payload);
        return;
    }
#endif

#if __HVX_ARCH__ > 73
    HAP_munmap2((void *) (uintptr_t) va, (size_t) size);
#else
    HAP_munmap((void *) (uintptr_t) va, (int) size);
#endif
}

AEEResult htp_iface_open(const char * uri, remote_handle64 * handle) {
    (void) uri;
    struct htp_handle * h = calloc(1, sizeof(*h));
    if (h == NULL) {
        return AEE_ENOMEMORY;
    }

    *handle = (remote_handle64) h;
    return AEE_SUCCESS;
}

AEEResult htp_iface_etm(remote_handle64 handle, uint32_t enable) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h) {
        return AEE_EBADPARM;
    }

    int err = enable ? HAP_user_etm_enable() : HAP_user_etm_disable();
    if (err) {
        if (err == AEE_EVERSIONNOTSUPPORT) {
            FARF(ERROR, "API HAP_user_etm_enable/disable is not supported\n");
        } else {
            FARF(ERROR, "Error executing HAP_user_etm_enable/disable with error code : 0x%x\n", err);
        }
    }
    return err;
}

AEEResult htp_iface_profiler(remote_handle64 handle, uint32_t mode, const htp_iface_pmu_conf* pmu_conf) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h || !h->ctx) {
        return AEE_EBADPARM;
    }
    struct htp_context * ctx = h->ctx;

    if (mode == HTP_PROF_PMU) {
        const uint32_t* events = pmu_conf->events;

        // Pack 4 event IDs (low 8 bits) into each 32-bit config register
        uint32_t evtcfg = 0, evtcfg1 = 0, cfg = 0, i = 0;
        for (; i < HEX_NUM_PMU_COUNTERS/2; i++) {
            evtcfg  |= ((events[i + 0] & 0xFF) << (i * 8));
            evtcfg1 |= ((events[i + 4] & 0xFF) << (i * 8));
        }

        // For events >255 pack high 2 bits of all 8 event IDs into cfg register
        // 2 bits per counter: bits [1:0] for counter 0, [3:2] for counter 1, etc.
        for (i = 0; i < HEX_NUM_PMU_COUNTERS; i++) {
            cfg |= (((events[i] >> 8) & 3) << (i * 2));
        }

        FARF(ALWAYS, "Configuring PMU registers: evtcfg = 0x%x, evtcfg1 = 0x%x, pmucfg = 0x%x", evtcfg, evtcfg1, cfg);

        // Configure PMU registers
        qurt_pmu_set(QURT_PMUCFG,     cfg);
        qurt_pmu_set(QURT_PMUEVTCFG,  evtcfg);
        qurt_pmu_set(QURT_PMUEVTCFG1, evtcfg1);
        qurt_pmu_enable(1);
    }

    ctx->profiler = mode;

    return AEE_SUCCESS;
}

AEEResult htp_iface_close(remote_handle64 handle) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h) {
        return AEE_EBADPARM;
    }

    struct htp_context * ctx = h->ctx;
    if (ctx) {
        if (ctx->dsp_queue) {
            FARF(ERROR, "Closing handle with queue still open");
            return AEE_EITEMBUSY;
        }

        qurt_mem_cache_clean((qurt_addr_t) 0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);   // DEV2: before the mappings go away
        // release the mmaps (if any)
        for (uint32_t i=0; i<HTP_MAX_MMAPS; i++) {
            if (ctx->mmap[i].size) {
                htp_munmap(ctx->mmap[i].base, ctx->mmap[i].size, ctx->mmap[i].flags);
                ctx->mmap[i].size = 0;
                ctx->mmap[i].base = 0;
                ctx->mmap[i].fd   = -1;
                ctx->mmap[i].flags = 0;
            }
        }

        if (ctx->profiler) {
            qurt_pmu_enable(1);
        }

        if (ctx->etm) {
            HAP_user_etm_disable();
        }

        // Free the unified block (ctx is the base address of the block)
        free(ctx);
        h->ctx = NULL;
    }

    free(h);
    return AEE_SUCCESS;
}

AEEResult htp_iface_mmap(remote_handle64 handle, uint32_t fd, uint64_t size) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h || !h->ctx) {
        return AEE_EBADPARM;
    }
    struct htp_context * ctx = h->ctx;

    // See if we already have this mapping
    for (uint32_t i=0; i<HTP_MAX_MMAPS; i++) {
        struct htp_mmap *m = &ctx->mmap[i];
        if (m->fd == fd) {
            return AEE_SUCCESS;
        }
    }

    // Add new mapping
    for (uint32_t i=0; i<HTP_MAX_MMAPS; i++) {
        struct htp_mmap *m = &ctx->mmap[i];
        if (!m->size) {
            FARF(HIGH, "mmap : fd %u size %llu", fd, (unsigned long long) size);
            uint64_t va = htp_mmap(fd, size, 0);
            if (va == 0) {
                FARF(ERROR, "mmap failed : fd %u size %llu", fd, (unsigned long long) size);
                return AEE_EFAILED;
            }

            m->base   = va;
            m->fd     = fd;
            m->size   = size;
            m->flags  = 0;

            return AEE_SUCCESS;
        }
    }

    return AEE_ENOMEMORY;
}

AEEResult htp_iface_munmap(remote_handle64 handle, uint32 fd) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h || !h->ctx) {
        return AEE_EBADPARM;
    }
    struct htp_context * ctx = h->ctx;

    // DEV2: an armed speculative step waits up to 20 ms for the host's next request; if it gives up it flushes the
    // whole L2 (dirty lines of the step's outputs in the compute buffer) and DMA-writes the saved K/V rows back. The host frees the buffers meanwhile (this call):
    // the late write-back hits an unmapped IOVA = SMMU write translation fault (vendor kernel panics on the OnePlus). Make the step give up now and wait for it.
    if (atomic_load(&ctx->md_vs_busy)) {
        atomic_store(&ctx->md_unmap_req, 1u);
        const uint64_t t0 = HAP_perf_get_qtimer_count();
        while (atomic_load(&ctx->md_vs_busy) && HAP_perf_get_qtimer_count() - t0 < 19200ull * 200) hex_pause();   // <= 200 ms
        atomic_store(&ctx->md_unmap_req, 0u);
    }
    // no dirty L2 line may outlive the mapping it belongs to: a late eviction of such a line is a write to an unmapped IOVA (SMMU write translation fault)
    qurt_mem_cache_clean((qurt_addr_t) 0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);

    for (uint32_t i=0; i<HTP_MAX_MMAPS; i++) {
        struct htp_mmap *m = &ctx->mmap[i];
        if (fd < 0 || m->fd == fd) {
            FARF(HIGH, "unmmap : base 0x%llx fd %u size %llu", (unsigned long long) m->base, m->fd, (unsigned long long) m->size);
            htp_munmap(m->base, m->size, m->flags);
            m->size   = 0;
            m->base   = NULL;
            m->fd     = -1;
            m->flags  = 0;
        }
    }

    return AEE_SUCCESS;
}

static bool md_vstk;   // (GGML_HEXAGON_MDVSTACK, start n_hmx bit 16): the worker stacks live at the top of the VTCM; the VTCM is then held for the whole session
extern uint8_t * md_wq_stack_ext;   // work-queue.c
static void vtcm_acquire(struct htp_context * ctx) {
    if (!ctx->vtcm_valid) {
        int err = HAP_compute_res_acquire_cached(ctx->vtcm_rctx, 10000000u);
        if (err != 0) {
            FARF(ERROR, "ggml-hex: failed to acquire VTCM: 0x%08x", (unsigned)err);
            abort();
        }

        ctx->vtcm_needs_release = false;
        ctx->vtcm_valid = true;

        // Drop the priority to make sure we get the release callback from other GGML-HTP and QNN-HTP sessions
        HAP_compute_res_update_priority(ctx->vtcm_rctx, ctx->thread_prio + 10);
    }
}

static void vtcm_release(struct htp_context * ctx) {
    if (md_vstk) return;   // held (worker stacks)
    if (ctx->vtcm_valid) {
        ctx->vtcm_valid         = false;
        ctx->vtcm_needs_release = false;
        HAP_compute_res_release_cached(ctx->vtcm_rctx);
    }
}

static int vtcm_release_callback(unsigned int rctx, void * state) {
    struct htp_context * ctx = (struct htp_context *) state;
    if (md_vstk) return 0;   // the stacks are in the VTCM: never give it up while the session lives (another client waits until the session stops)
    ctx->vtcm_needs_release = true;
    return 0;
}

static int vtcm_alloc(struct htp_context * ctx) {
    unsigned int vtcm_size = 8 * 1024 * 1024;  // 8MB default
    HAP_compute_res_query_VTCM(0, &vtcm_size, NULL, NULL, NULL);

    compute_res_attr_t attr;
    HAP_compute_res_attr_init(&attr);
    HAP_compute_res_attr_set_serialize(&attr, 0);
    HAP_compute_res_attr_set_cache_mode(&attr, 1);
    HAP_compute_res_attr_set_vtcm_param_v2(&attr, vtcm_size, vtcm_size, vtcm_size); // single page
    HAP_compute_res_attr_set_release_callback(&attr, vtcm_release_callback, (void *) ctx);
    HAP_compute_res_attr_set_hmx_param(&attr, 1);

    // Allocate VTCM for scratch pads
    uint32_t rctx = HAP_compute_res_acquire(&attr, 1000000 /* timeout */);
    if (!rctx) {
        FARF(ERROR, "failed to allocate %zu bytes VTCM\n", ctx->vtcm_size);
        return AEE_ENOMEMORY;
    }

    void * vtcm_ptr;
    if (HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &vtcm_ptr, &vtcm_size) != 0) {
        HAP_compute_res_release(rctx);
        FARF(ERROR, "failed to allocate %zu bytes VTCM (new)\n", ctx->vtcm_size);
        return AEE_ENOMEMORY;
    }

    ctx->vtcm_base          = (uint8_t *) vtcm_ptr;
    ctx->vtcm_size          = vtcm_size;
    ctx->vtcm_size_total    = vtcm_size;
    ctx->pf_base            = NULL;
    ctx->pf_size            = 0;
    ctx->vtcm_rctx          = rctx;
    ctx->vtcm_valid         = false;
    ctx->vtcm_needs_release = false;

    return 0;
}

static void vtcm_free(struct htp_context * ctx) {
    if (ctx->vtcm_rctx) {
        HAP_compute_res_release(ctx->vtcm_rctx);
        ctx->vtcm_base = 0;
        ctx->vtcm_rctx = 0;
    }
}

static void htp_main_thread(void * context);
static void htp_packet_callback(dspqueue_t queue, int error, void * context);
static void htp_error_callback(dspqueue_t queue, int error, void * context);

AEEResult htp_iface_start(remote_handle64 handle, uint32_t sess_id, uint64_t dsp_queue_id, uint32_t n_hvx, uint32_t n_hmx, uint64_t max_vmem) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h) {
        return AEE_EBADPARM;
    }

    if (h->ctx) {
        FARF(ERROR, "Queue already open");
        return AEE_EITEMBUSY;
    }

    md_vstk = (n_hmx >> 16) & 1u; n_hmx &= 0xffffu;
    // Cache the original FastRPC thread priority, then calculate compute priority
    int fastrpc_tid  = qurt_thread_get_id();
    int fastrpc_prio = qurt_thread_get_priority(fastrpc_tid);
    int main_prio    = fastrpc_prio - 10;
    if (main_prio < 1) main_prio = 1;

    dspqueue_t dsp_queue = NULL;
    bool use_callbacks = false;

    // Import queue with NULL callbacks to avoid starting dspueue internal threads
    int err = dspqueue_import(dsp_queue_id, NULL, NULL, (void *) h, &dsp_queue);
    if (err == AEE_EBADPARM) {
        // Fallback for devices that don't support NULL callbacks
        FARF(HIGH, "dspqueue import with NULL callbacks failed, trying with callbacks");
        use_callbacks = true;
        err = dspqueue_import(dsp_queue_id, htp_packet_callback, htp_error_callback, (void *) h, &dsp_queue);
    }

    if (err) {
        FARF(ERROR, "Queue import failed with 0x%08x", (unsigned) err);
        return err;
    }

    qurt_sysenv_max_hthreads_t hw_threads;
    qurt_sysenv_get_max_hw_threads(&hw_threads);
    uint32_t hw_nhvx = (qurt_hvx_get_units() >> 8) & 0xFF;

    if (n_hvx == 0) {
        n_hvx = hw_nhvx;
    }
    if (n_hvx > hw_threads.max_hthreads) {
        n_hvx = hw_threads.max_hthreads;
    }
    if (n_hvx > HTP_MAX_NTHREADS) {
        n_hvx = HTP_MAX_NTHREADS;
    }

    // layout segments of our contiguous block

    // 1. htp_context : sits at the base (block is 4K-aligned via memalign below)
    size_t offset = sizeof(struct htp_context);

    // 2. main_stack
    size_t offset_main_stack = 0;
    size_t size_main_stack   = 0;
    if (!use_callbacks) {
        offset_main_stack = hex_align_up(offset, 4096);
        size_main_stack   = MAIN_THREAD_STACK_SIZE;
        offset = offset_main_stack + size_main_stack;
    }

    // 3. work_queue
    size_t wq_align  = work_queue_alignof();
    size_t offset_wq = hex_align_up(offset, wq_align);
    size_t size_wq   = work_queue_sizeof(n_hvx, WORK_QUEUE_CAPACITY, WORK_QUEUE_STACK_SIZE);
    offset = offset_wq + size_wq;

    // 4. dma_queue
    size_t dma_align = dma_queue_alignof();
    size_t offset_dma = hex_align_up(offset, dma_align);
    size_t size_dma = 0;
    for (uint32_t i = 0; i < n_hvx; i++) {
        size_dma  = hex_align_up(size_dma, dma_queue_alignof());
        size_dma += dma_queue_sizeof(256);
    }
    offset = offset_dma + size_dma;

    // 5. hmx_queue
    size_t offset_hmx = 0;
    size_t size_hmx = 0;
    if (n_hmx) {
        size_t hmx_align = hmx_queue_alignof();
        offset_hmx = hex_align_up(offset, hmx_align);
        size_hmx   = hmx_queue_sizeof(HMX_QUEUE_CAPACITY, HMX_QUEUE_STACK_SIZE);
        offset = offset_hmx + size_hmx;
    }

    size_t footprint = hex_align_up(offset, 128);

    void * block = memalign(4096, footprint);
    if (!block) {
        FARF(ERROR, "Unable to allocate unified block of size %zu\n", footprint);
        dspqueue_close(dsp_queue);
        return AEE_ENOMEMORY;
    }
    memset(block, 0, footprint);

    h->ctx = (struct htp_context *) block;
    struct htp_context * ctx = h->ctx;
    ctx->footprint = footprint;

    ctx->thread_id   = fastrpc_tid;
    ctx->thread_prio = main_prio;
    ctx->max_vmem    = max_vmem;
    ctx->dsp_queue   = dsp_queue;

    err = vtcm_alloc(ctx);
    if (err != AEE_SUCCESS) {
        FARF(ERROR, "Unable to allocate VTCM");
        htp_iface_stop(handle);
        return AEE_ENOMEMORY;
    }
    md_wq_stack_ext = NULL;
    if (md_vstk && n_hvx > 1) {   // the top (n_hvx - 1) x WORK_QUEUE_STACK_SIZE of the VTCM holds the worker stacks; the host subtracts the same bytes from its VTCM size
        const size_t S = hex_align_up((size_t) (n_hvx - 1) * WORK_QUEUE_STACK_SIZE, 4096);
        ctx->vtcm_size_total -= S; ctx->vtcm_size -= S;
        md_wq_stack_ext = (uint8_t *) ctx->vtcm_base + ctx->vtcm_size_total;
        FARF(ALWAYS, "memdec: worker stacks in VTCM at %p (%u bytes), VTCM for ops %u", md_wq_stack_ext, (unsigned) S, (unsigned) ctx->vtcm_size_total);
    }

    HAP_setFARFRuntimeLoggingParams(0xffff, NULL, 0);

    // Set client class
    {
        HAP_power_request_t request;
        memset(&request, 0, sizeof(HAP_power_request_t));
        request.type    = HAP_power_set_apptype;
        request.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;

        if ((err = HAP_power_set((void *) ctx, &request)) != 0) {
            htp_iface_stop(handle);
            return err;
        }
    }

    // DCVS setup
    {
        HAP_power_request_t request;
        memset(&request, 0, sizeof(request));

        request.type                              = HAP_power_set_DCVS_v3;
        request.dcvs_v3.set_dcvs_enable           = TRUE;
        request.dcvs_v3.dcvs_enable               = FALSE;
        request.dcvs_v3.set_bus_params            = TRUE;
        request.dcvs_v3.bus_params.min_corner     = HAP_DCVS_VCORNER_MAX;
        request.dcvs_v3.bus_params.max_corner     = HAP_DCVS_VCORNER_MAX;
        request.dcvs_v3.bus_params.target_corner  = HAP_DCVS_VCORNER_MAX;
        request.dcvs_v3.set_core_params           = TRUE;
        request.dcvs_v3.core_params.min_corner    = HAP_DCVS_VCORNER_MAX;
        request.dcvs_v3.core_params.max_corner    = HAP_DCVS_VCORNER_MAX;
        request.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
        request.dcvs_v3.set_sleep_disable         = TRUE;
        request.dcvs_v3.sleep_disable             = TRUE;

#if (__HEXAGON_ARCH__ >= 79)
        HAP_set_dcvs_v3_protected_bus_corners(&request, 1);
#endif
        if ((err = HAP_power_set((void *) ctx, &request)) != 0) {
            htp_iface_stop(handle);
            return err;
        }

        memset(&request, 0, sizeof(request));
        request.type         = HAP_power_set_HVX;
        request.hvx.power_up = TRUE;
        if ((err = HAP_power_set((void *) ctx, &request)) != 0) {
            htp_iface_stop(handle);
            return err;
        }
    }

#if __HVX_ARCH__ >= 75
    {
        // Power on HMX and set HMX clock
        HAP_power_request_t request;
        memset(&request, 0, sizeof(HAP_power_request_t));
        request.type = HAP_power_set_HMX_v2;
        request.hmx_v2.set_power     = TRUE;
        request.hmx_v2.power_up      = TRUE;
        request.hmx_v2.set_clock     = TRUE;
        request.hmx_v2.target_corner = HAP_DCVS_EXP_VCORNER_MAX;
        request.hmx_v2.min_corner    = HAP_DCVS_EXP_VCORNER_MAX;
        request.hmx_v2.max_corner    = HAP_DCVS_EXP_VCORNER_MAX;
        request.hmx_v2.perf_mode     = HAP_CLK_PERF_HIGH;
        FARF(ALWAYS, "Setting HMX clock\n");
        err = HAP_power_set((void *) ctx, &request);
        if (err != AEE_SUCCESS) {
            FARF(ERROR, "ggml-hex: error setting HMX clock.");
            htp_iface_stop(handle);
            return err;
        }
    }
#else
    {
        // Power on HMX
        HAP_power_request_t request;
        memset(&request, 0, sizeof(HAP_power_request_t));
        request.type         = HAP_power_set_HMX;
        request.hmx.power_up = TRUE;
        FARF(ALWAYS, "Powering HMX on\n");
        err = HAP_power_set((void *) ctx, &request);
        if (err != AEE_SUCCESS) {
            FARF(ERROR, "ggml-hex: error powering on HMX.");
            htp_iface_stop(handle);
            return err;
        }
    }
#endif

    ctx->hmx_enabled = n_hmx;
    ctx->hmx_queue   = NULL;
    if (n_hmx) {
        void * hmx_ptr = (void *) ((uintptr_t) block + offset_hmx);
        ctx->hmx_queue = hmx_queue_init(hmx_ptr, HMX_QUEUE_CAPACITY, HMX_QUEUE_STACK_SIZE, ctx->vtcm_rctx, &ctx->trace[HTP_MAX_NTHREADS]);
    }
    FARF(HIGH, "HMX %s (n_hmx=%d)", ctx->hmx_enabled ? "enabled" : "disabled", n_hmx);

    ctx->n_threads = n_hvx;
    ctx->n_threads_div = init_fastdiv_values(ctx->n_threads);
    ctx->n_threads_m1_div = init_fastdiv_values(ctx->n_threads > 1 ? ctx->n_threads - 1 : 1);

    // Initialize DMA queues
    uint8_t * dma_ptr_curr = (uint8_t *) ((uintptr_t) block + offset_dma);
    size_t size_dma_q = dma_queue_sizeof(256);

    for (int i = 0; i < ctx->n_threads; i++) {
        dma_ptr_curr = (uint8_t *) hex_align_up((uintptr_t) dma_ptr_curr, dma_queue_alignof());
        ctx->dma[i] = dma_queue_init(dma_ptr_curr, 256, &ctx->trace[i]);
        dma_ptr_curr += size_dma_q;
    }

    ctx->ddr_spad_size = 512 * 1024; // 512 KB
    ctx->ddr_spad_base = memalign(128, ctx->ddr_spad_size);

    void * wq_ptr = (void *) ((uintptr_t) block + offset_wq);
    ctx->work_queue = work_queue_init(wq_ptr, n_hvx, WORK_QUEUE_CAPACITY, WORK_QUEUE_STACK_SIZE);

    ctx->main_stack = NULL;
    ctx->main_thread = 0;
    atomic_store(&ctx->killed, false);

    if (!use_callbacks) {
        // Start main compute thread
        ctx->main_stack = (void *) ((uintptr_t) block + offset_main_stack);

        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_stack_addr(&attr, ctx->main_stack);
        qurt_thread_attr_set_stack_size(&attr, size_main_stack);
        qurt_thread_attr_set_priority(&attr, main_prio);
        qurt_thread_attr_set_name(&attr, "htp-main");

        int err_thread = qurt_thread_create(&ctx->main_thread, &attr, htp_main_thread, ctx);
        if (err_thread) {
            FARF(ERROR, "Unable to create htp main thread: %d", err_thread);
            htp_iface_stop(handle);
            return AEE_ENOMEMORY;
        }
    }

    FARF(HIGH, "session %u started: n-hvx %u vtcm-size %zu vtcm-rctx %u n-threads %u thread-id %d thread-prio %d \n",
         sess_id, hw_nhvx, ctx->vtcm_size, ctx->vtcm_rctx, ctx->n_threads, ctx->thread_id, ctx->thread_prio);

    return AEE_SUCCESS;
}

AEEResult htp_iface_stop(remote_handle64 handle) {
    struct htp_handle * h = (struct htp_handle *) handle;
    if (!h || !h->ctx) {
        return AEE_EBADPARM;
    }
    struct htp_context * ctx = h->ctx;

    if (ctx->main_thread) {
        atomic_store(&ctx->killed, true);
        int status;
        (void) qurt_thread_join(ctx->main_thread, &status);
        ctx->main_thread = 0;
    }
    // a continued stream (XCONT) is still live after the last batch: the agent may hold descriptors in flight into the ring. Release it here, while the agent
    // hook, the DMA queues and the reserve still exist (md_ss_drop waits for the agent to retire everything, bounded, and reports a timeout), instead of freeing
    // the queues under a live stream. (obJ75_t4bcw_r2: the host process did not exit after its last token; the cause is not established.)
    if (ctx->pf && md_ss.live) md_ss_drop(ctx);
    qurt_mem_cache_clean((qurt_addr_t) 0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);   // DEV2: nothing dirty may stay in L2 once the host side is gone (late eviction -> write to an unmapped IOVA)

    int err = dspqueue_close(ctx->dsp_queue); ctx->dsp_queue = NULL;
    if (err != 0) {
        FARF(ERROR, "Queue close failed with 0x%08x", (unsigned) err);
        return err;
    }

    work_queue_free(ctx->work_queue);

    if (ctx->spec) {
        free(ctx->spec->tens); free(ctx->spec->ops); free(ctx->spec->pds); free(ctx->spec->kvsave); free(ctx->spec->snap);
        free(ctx->spec);
        ctx->spec = NULL;
    }
    if (ctx->pf) {
        free(ctx->pf->aq);
        free(ctx->pf->kq);
        free(ctx->pf);
        ctx->pf = NULL;
    }

    for (int i = 0; i < ctx->n_threads; i++) {
        dma_queue_free(ctx->dma[i]);
    }

    if (ctx->hmx_queue) {
        hmx_queue_free(ctx->hmx_queue);
        ctx->hmx_queue = NULL;
    }
    ctx->hmx_enabled = false;

    vtcm_free(ctx);

    if (ctx->ddr_spad_base) {
        free(ctx->ddr_spad_base);
        ctx->ddr_spad_base = NULL;
        ctx->ddr_spad_size = 0;
    }

    free(ctx);
    h->ctx = NULL;

    return AEE_SUCCESS;
}

AEEResult htp_iface_hwinfo(remote_handle64 handle, uint32_t * n_threads, uint32_t * n_hvx, uint32_t * n_hmx, uint64_t * vtcm_size) {
    (void)handle;
    if (!n_threads || !n_hvx || !n_hmx || !vtcm_size) {
        return AEE_EBADPARM;
    }

    qurt_sysenv_max_hthreads_t hw_threads;
    qurt_sysenv_get_max_hw_threads(&hw_threads);
    uint32_t hw_nhvx = (qurt_hvx_get_units() >> 8) & 0xFF;

    uint32_t n_hvx_val = hw_nhvx;
    if (n_hvx_val > hw_threads.max_hthreads) {
        n_hvx_val = hw_threads.max_hthreads;
    }
    if (n_hvx_val > HTP_MAX_NTHREADS) {
        n_hvx_val = HTP_MAX_NTHREADS;
    }

    // for now we force n_threads == n_hvx
    *n_threads = n_hvx_val;
#if __HVX_ARCH__ < 79
    // memdec DEV2 (v75: 4 HVX contexts, more hardware threads): the hardware thread count goes in bits 16..23 of n_threads, so
    // the host can start a scalar DMA agent thread beyond the HVX contexts (v79 and later report n_hvx only, unchanged)
    {
        uint32_t ht = hw_threads.max_hthreads > HTP_MAX_NTHREADS ? HTP_MAX_NTHREADS : hw_threads.max_hthreads;
        *n_threads |= ht << 16;
    }
#endif
    *n_hvx     = n_hvx_val;
    *n_hmx     = 1;

    uint32_t vtcm_sz = 0;
    if (HAP_compute_res_query_VTCM(0, (unsigned int *)&vtcm_sz, NULL, NULL, NULL) != 0 || vtcm_sz == 0) {   // no default size is substituted: the session does not open
        FARF(ERROR, "memdec: VTCM size query failed");
        return AEE_EFAILED;
    }
    *vtcm_size = vtcm_sz;

    return AEE_SUCCESS;
}

static void htp_error_callback(dspqueue_t queue, int error, void * context) {
    // No errors expected on the DSP.
    FARF(ERROR, "Error callback: 0x%08x", (unsigned) error);
}

struct profile_data {
    uint64_t usecs;
    uint64_t cycles_start;
    uint64_t cycles_stop;
    uint32_t pmu_counters[HEX_NUM_PMU_COUNTERS];
};

static inline void profile_start(uint32_t mode, struct profile_data * d) {
    switch (mode) {
        case HTP_PROF_PMU:
            hex_get_pmu(d->pmu_counters);
            // fallthrough
        case HTP_PROF_BASIC:
        case HTP_PROF_TRACE:
            d->usecs  = HAP_perf_get_qtimer_count();
            d->cycles_start = hex_get_cycles();
            break;
        default:
            break;
    }
}

static inline void profile_stop(uint32_t mode, struct profile_data * d) {
    uint32_t pmu_counters[HEX_NUM_PMU_COUNTERS];
    switch (mode) {
        case HTP_PROF_PMU:
            hex_get_pmu(pmu_counters);
            for (int i = 0; i < HEX_NUM_PMU_COUNTERS; i++) {
                d->pmu_counters[i] = pmu_counters[i] - d->pmu_counters[i];
            }
            // fallthrough
        case HTP_PROF_BASIC:
        case HTP_PROF_TRACE:
            d->usecs  = HAP_perf_qtimer_count_to_us(HAP_perf_get_qtimer_count() - d->usecs);
            d->cycles_stop = hex_get_cycles();
            break;
        default:
            break;
    }
}

static int op_fence(struct htp_ops_context * octx) {
    struct htp_context *ctx = octx->ctx;
    struct htp_thread_trace * tr = &ctx->trace[0];
    const uint32_t seq  = (uint32_t) octx->op_params[0];
    const uint32_t mode = (uint32_t) octx->op_params[1];

    htp_trace_event_start(tr, HTP_TRACE_EVT_FENCE, (uint16_t) seq);

    const struct htp_tensor * sync = octx->src[0];
    atomic_uint * sync_fence = (atomic_uint *) (uintptr_t) sync->data;

    if (mode == 1) {
        htp_flush_dirty_ranges(ctx);

        htp_mdev_group_barrier(octx);

        if (ctx->mdev.idx == 0) {
            htp_fence_write(sync_fence, seq, octx->status);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_FENCE, (uint16_t) seq);
        FARF(HIGH, "ggml-hex: sync-signal : fence %p seq 0x%x status %d\n", sync_fence, seq, octx->status);
        return octx->status;
    }

    int status = HTP_STATUS_OK;
    uint64_t spins = 0;
    while (1) {
        uint32_t sync_seq;
        uint32_t sync_status;
        htp_fence_read(sync_fence, &sync_seq, &sync_status);
        if ((int32_t)(sync_seq - seq) >= 0) {
            if (sync_status > HTP_STATUS_OK) {
                FARF(ERROR, "ggml-hex: sync-wait peer failed with status %u : fence %p seq 0x%x\n", sync_status, sync_fence, seq);
                status = sync_status;
            }
            break;
        }
        if (++spins > HTP_FENCE_TIMEOUT) {
            FARF(ERROR, "ggml-hex: sync-wait TIMEOUT : fence %p spins %llu seq 0x%x\n", sync_fence, spins, seq);
            status = HTP_STATUS_INTERNAL_ERR;
            break;
        }
        hex_pause();
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_FENCE, (uint16_t) seq);

    FARF(HIGH, "ggml-hex: sync-done : fence %p spins %llu seq 0x%x\n", sync_fence, spins, seq);
    return status;
}

static int op_mdev_group(struct htp_ops_context * octx) {
    struct htp_context * ctx = octx->ctx;
    const struct htp_tensor * sync = octx->src[0];
    ctx->mdev.idx   = (uint16_t) octx->op_params[0];
    ctx->mdev.count = (uint16_t) sync->ne[1];
    if (ctx->mdev.count > 1) {
        ctx->mdev.count_div = init_fastdiv_values(ctx->mdev.count);
        ctx->mdev.fence_base = (uint8_t *) sync->data;
    }
    return HTP_STATUS_OK;
}

static int execute_op(struct htp_ops_context * octx) {
    switch (octx->op) {
        case HTP_OP_MDEV_GROUP:
            return op_mdev_group(octx);

        case HTP_OP_FENCE:
            return op_fence(octx);

        case HTP_OP_ALLREDUCE:
        case HTP_OP_ALLREDUCE_ADD:
            return op_allreduce(octx);

        case HTP_OP_MUL_MAT:
        case HTP_OP_MUL_MAT_ADD:
            return op_matmul(octx);

        case HTP_OP_MUL_MAT_ID:
            return op_matmul_id(octx);

        case HTP_OP_MUL_MAT_ID_NX:
            return op_matmul_id_nx(octx);

        case HTP_OP_MUL_MAT_NX:
            return op_matmul_nx(octx);

        case HTP_OP_MUL:
        case HTP_OP_ADD:
        case HTP_OP_SUB:
        case HTP_OP_DIV:
        case HTP_OP_ADD_ID:
            return op_binary(octx);

        case HTP_OP_NORM:
        case HTP_OP_RMS_NORM:
        case HTP_OP_RMS_NORM_MUL:
        case HTP_OP_SCALE:
        case HTP_OP_CLAMP:
        case HTP_OP_LEAKY_RELU:
        case HTP_OP_SQR:
        case HTP_OP_SQRT:
        case HTP_OP_UNARY_SOFTPLUS:
        case HTP_OP_UNARY_SIGMOID:
        case HTP_OP_UNARY_SILU:
        case HTP_OP_UNARY_GELU:
        case HTP_OP_UNARY_GELU_QUICK:
        case HTP_OP_UNARY_GELU_ERF:
        case HTP_OP_UNARY_NEG:
        case HTP_OP_UNARY_EXP:
        case HTP_OP_UNARY_TANH:
        case HTP_OP_UNARY_ABS:
        case HTP_OP_UNARY_LOG:
        case HTP_OP_UNARY_RELU:
        case HTP_OP_UNARY_STEP:
        case HTP_OP_L2_NORM:
            return op_unary(octx);

        case HTP_OP_GLU_SWIGLU:
        case HTP_OP_GLU_SWIGLU_OAI:
        case HTP_OP_GLU_SWIGLU_CLAMP:
        case HTP_OP_GLU_GEGLU:
        case HTP_OP_GLU_GEGLU_QUICK:
        case HTP_OP_GLU_GEGLU_ERF:
            return op_activations(octx);

        case HTP_OP_SOFTMAX:
            return op_softmax(octx);

        case HTP_OP_ROPE:
            return op_rope(octx);

        case HTP_OP_FLASH_ATTN_EXT:
            return op_flash_attn_ext(octx);

        case HTP_OP_SET_ROWS:
            return op_set_rows(octx);

        case HTP_OP_GET_ROWS:
            return op_get_rows(octx);

        case HTP_OP_SUM:
            return op_sum(octx);

        case HTP_OP_SUM_ROWS:
            return op_sum_rows(octx);

        case HTP_OP_CPY:
        case HTP_OP_CPY_FENCE:
            return op_cpy(octx);

        case HTP_OP_REPEAT:
            return op_repeat(octx);

        case HTP_OP_ARGSORT:
            return op_argsort(octx);

        case HTP_OP_TOP_K:
            return op_top_k(octx);

        case HTP_OP_ARGMAX:
            return op_argmax(octx);

        case HTP_OP_SSM_CONV:
            return op_ssm_conv(octx);

        case HTP_OP_CUMSUM:
            return op_cumsum(octx);

        case HTP_OP_FILL:
            return op_fill(octx);

        case HTP_OP_DIAG:
            return op_diag(octx);

        case HTP_OP_SOLVE_TRI:
            return op_solve_tri(octx);

        case HTP_OP_PAD:
            return op_pad(octx);

        case HTP_OP_IM2COL:
            return op_im2col(octx);

        case HTP_OP_ROLL:
            return op_roll(octx);

        case HTP_OP_POOL_2D:
            return op_pool_2d(octx);

        case HTP_OP_POOL_1D:
            return op_pool_1d(octx);

        case HTP_OP_CONCAT:
            return op_concat(octx);

        case HTP_OP_GATED_DELTA_NET:
            return op_md_gdn_delta(octx);   // memdec: in-place state read when the host dropped the GET_ROWS

        case HTP_OP_MD_CONVSTEP:
            return op_md_convstep(octx);

        case HTP_OP_MD_GDNPREP:
            return op_md_gdnprep(octx);

        case HTP_OP_MD_GNORM:
            return op_md_gnorm(octx);

        case HTP_OP_MD_ROWNORM:
            return op_md_rownorm(octx);

        case HTP_OP_MD_GATEMUL:
            return op_md_gatemul(octx);

        case HTP_OP_MD_RSSYNC:
            return op_md_rssync(octx);   // memdec Q35IDLE (RSPP)

        case HTP_OP_TRI:
            return op_unary(octx);

        case HTP_OP_INVALID:
            break;
    }

    FARF(ERROR, "Unknown Op %u", octx->op);
    return HTP_STATUS_NO_SUPPORT;
}

static inline bool reuse_buf(struct htp_context *ctx, uint32_t *m_reuse, struct htp_buf_desc *b) {
    b->base = NULL;

    for (uint32_t i=0; i<HTP_MAX_MMAPS; i++) {
        struct htp_mmap *m = ctx->mmap + i;
        if (m->size && m->fd == b->fd && m->flags == b->flags) {
            b->base   = m->base;
            *m_reuse |= (1 << i);
            return true;
        }
    }

    return false;
}

static inline void drop_mmap(struct htp_context *ctx, struct htp_mmap *m) {
    if (m->size) {
        FARF(ALWAYS, "unmap : fd %u base 0x%llx size %llu", m->fd, (unsigned long long) m->base, (unsigned long long) m->size);
        htp_munmap(m->base, m->size, m->flags);
        m->size = 0;
        m->base = 0;
        m->fd   = -1;
        m->flags = 0;
    }
}

static inline bool mmap_buf(struct htp_context *ctx, struct htp_buf_desc *b) {
    if (b->base) return true; // already mapped

    // find unused mapping
    for (uint32_t i=0; i < HTP_MAX_MMAPS; i++) {
        struct htp_mmap *m = &ctx->mmap[i];
        if (!m->size) {
            uint64_t va = htp_mmap(b->fd, b->size, b->flags);
            if (va == 0) {
                FARF(HIGH, "mmap failed (will attempt defrag) : fd %u size %llu", b->fd, (unsigned long long) b->size);
                return false;
            }

            m->base   = b->base = va;
            m->fd     = b->fd;
            m->size   = b->size;
            m->flags  = b->flags;

            FARF(ALWAYS, "mmap : fd %u base 0x%llx size %llu flags 0x%x", m->fd, (unsigned long long) m->base, (unsigned long long) m->size, m->flags);
            return true;
        }
    }

    FARF(ERROR, "mmap failed : exceeded mapping capacity limit of %u", HTP_MAX_MMAPS);
    return false;
}

static void prep_op_bufs(struct htp_context *ctx, struct htp_buf_desc *bufs, uint32_t n_bufs) {
    uint32_t m_reuse = 0; // mmap reuse mask (index from ctx->mmap array)
    uint32_t b_reuse = 0; // buf reuse count

    uint64_t m_vmem  = 0; // mapped vmem
    uint64_t e_vmem  = 0; // extra  vmem

    // See what we can reuse
    for (uint32_t i=0; i < n_bufs; i++) {
        struct htp_buf_desc *b = bufs + i;
        if (reuse_buf(ctx, &m_reuse, b)) {
            b_reuse++;
        } else if (!(b->flags & HTP_BUF_EXTENDED)) {
            e_vmem += b->size;
        }
        FARF(HIGH, "prep-buf #%u : pass0 fd %u base 0x%llx size %llu flags 0x%x", i, b->fd, (unsigned long long) b->base, (unsigned long long) b->size, b->flags);
    }

    if (b_reuse == n_bufs) return; // all bufs reuse existing mappings

    // See how much vmem we have mmaped right now
    for (uint32_t i=0; i<HTP_MAX_MMAPS; i++) {
        if (!(ctx->mmap[i].flags & HTP_BUF_EXTENDED)) {
            m_vmem += ctx->mmap[i].size;
        }
    }

    FARF(HIGH, "prep-bufs : pass1 mmap-vmem %zu extra-vmem %zu max-vmem %zu : n-bufs %u b-reuse %u",
            (size_t) m_vmem, (size_t) e_vmem, (size_t) ctx->max_vmem, n_bufs, b_reuse);

    if ((m_vmem + e_vmem) > ctx->max_vmem) {
        // Drop unused mappings
        for (uint32_t i=0; i < HTP_MAX_MMAPS; i++) {
            bool used = m_reuse & (1<<i);
            if (!used && !(ctx->mmap[i].flags & HTP_BUF_EXTENDED)) {
                drop_mmap(ctx, ctx->mmap + i);
            }
        }
    }

    // Create missing mappings (pass 1)
    bool mmap_ok = true;
    for (uint32_t i=0; i < n_bufs; i++) {
        struct htp_buf_desc *b = bufs + i;
        if (!mmap_buf(ctx, b)) {
            mmap_ok = false;
            break;
        }
        FARF(HIGH, "prep-buf #%u : pass1 fd %u base 0x%llx size %llu flags 0x%x", i, b->fd, (unsigned long long) b->base, (unsigned long long) b->size, b->flags);
    }

    if (!mmap_ok) {
        // Attempt defragmentation: drop 32-bit mappings and remap (pass 2)
        FARF(HIGH, "prep-bufs : dropping 32-bit mappings to defragment address space");
        for (uint32_t i=0; i < HTP_MAX_MMAPS; i++) {
            if (!(ctx->mmap[i].flags & HTP_BUF_EXTENDED)) {
                drop_mmap(ctx, ctx->mmap + i);
            }
        }

        for (uint32_t i=0; i < n_bufs; i++) {
            struct htp_buf_desc *b = bufs + i;
            if (!(b->flags & HTP_BUF_EXTENDED)) {
                b->base = 0;
            }
            if (!mmap_buf(ctx, b)) {
                FARF(ERROR, "prep-bufs : mmap failed after defragmentation (fd %u size %llu)", b->fd, (unsigned long long) b->size);
                abort();
            }
            FARF(HIGH, "prep-buf #%u : pass2 fd %u base 0x%llx size %llu flags 0x%x", i, b->fd, (unsigned long long) b->base, (unsigned long long) b->size, b->flags);
        }
    }
}

static void prep_tensor(struct htp_context *ctx, struct htp_buf_desc *bufs, struct htp_tensor *tens, uint32_t idx, struct htp_tensor *t) {
    uint64_t offset = t->data;
    uint32_t bi     = t->bi;

    t->data  = bufs[bi].base + offset;  // update data to the actual pointer

    FARF(HIGH, "prep-tensor #%u: bi %u offset %llu size %u data 0x%llx : %u:%u:%u:%u", idx, t->bi, (unsigned long long) offset, t->size, (unsigned long long) t->data,
        t->ne[0], t->ne[1], t->ne[2], t->ne[3]);
}

static void prep_tensors(struct htp_context *ctx, struct htp_buf_desc *bufs, struct htp_tensor *tens, uint32_t n_tens) {
    for (uint32_t i=0; i < n_tens; i++) {
        prep_tensor(ctx, bufs, tens, i, tens + i);
    }
}

static void mdev_group_init(struct htp_context * ctx, const struct htp_opbatch_req * req) {
    memset(&ctx->mdev, 0, sizeof(ctx->mdev));
    ctx->mdev.fence_seq = (uint32_t)((req->seq & 0xfffff) << 12);
}

MD_HOTZ
static int proc_op_req(struct htp_ops_context * octx, struct htp_buf_desc * bufs, uint32_t n_bufs,
                       struct htp_tensor * tens, uint32_t idx, struct htp_op_desc * op) {
    MD_TE(TE_PRQ, idx, 0);
    memcpy(octx->op_params,     op->params, sizeof(octx->op_params));
    memcpy(octx->kernel_params, op->kernel_params, sizeof(octx->kernel_params));
    octx->flags         = op->flags;
    octx->op            = op->opcode;
    md_cur_opc          = op->opcode;   // l2all census
    octx->n_threads     = octx->ctx->n_threads;
    octx->n_threads_div = octx->ctx->n_threads_div;
    octx->op_idx        = idx;
    if ((octx->ctx->md_flags & HTP_MD_XPF_DED) && octx->ctx->n_threads > 2 &&
        (op->opcode != HTP_OP_FLASH_ATTN_EXT || (octx->ctx->md_flags & HTP_MD_FA5))) {
        // memdec: dedicated DMA agent on the last thread; the host sized these ops for n_threads - 1
        octx->n_threads     = octx->ctx->n_threads - 1;
        octx->n_threads_div = octx->ctx->n_threads_m1_div;
    }

    FARF(HIGH, "proc-op #%u: opcode %u flags 0x%x", idx, octx->op, octx->flags);

    // Prep input tensors
    for (uint32_t i=0; i<HTP_OP_MAX_INPUTS; i++) {
        uint16_t src_idx = op->src[i];
        if (src_idx == 0xffff) {
            octx->src[i]     = NULL;
            continue;
        }

        struct htp_tensor *src = tens + src_idx;
        octx->src[i]     = src;

        FARF(HIGH, "prep-src #%u: data 0x%llx size %u : %u:%u:%u:%u", op->src[i], (unsigned long long) src->data, src->size,
            src->ne[0], src->ne[1], src->ne[2], src->ne[3]);
    }

    htp_trace_event_start(&octx->ctx->trace[0], HTP_TRACE_EVT_PREP_FLUSH, (uint16_t) idx);
    // memdec: the inputs of the folded (skipped) op are read by this op (one flush pass when they fit)
    const struct htp_tensor * md_pre_src[HTP_OP_MAX_INPUTS] = { 0 };
    if (octx->md_pre) {
        const struct htp_tensor * all[HTP_OP_MAX_INPUTS];
        uint32_t n_all = 0;
        bool fit = true;
        for (uint32_t i = 0; i < HTP_OP_MAX_INPUTS; i++) {
            md_pre_src[i] = htp_md_pre_src(octx, i);
        }
        for (uint32_t i = 0; i < 2 * HTP_OP_MAX_INPUTS && fit; i++) {
            const struct htp_tensor * t = i < HTP_OP_MAX_INPUTS ? octx->src[i] : md_pre_src[i - HTP_OP_MAX_INPUTS];
            if (!t) continue;
            if (n_all == HTP_OP_MAX_INPUTS) { fit = false; break; }
            all[n_all++] = t;
        }
        if (fit) {
            htp_tensor_flush_all(octx->ctx, all, n_all);
        } else {
            htp_tensor_flush_all(octx->ctx, octx->src, HTP_OP_MAX_INPUTS);
            htp_tensor_flush_all(octx->ctx, md_pre_src, HTP_OP_MAX_INPUTS);
        }
    } else {
        htp_tensor_flush_all(octx->ctx, octx->src, HTP_OP_MAX_INPUTS);
    }
    htp_trace_event_stop(&octx->ctx->trace[0], HTP_TRACE_EVT_PREP_FLUSH, (uint16_t) idx);
    MD_TE(TE_PRQ, idx, 1);

    // Prep output tensors
    for (uint32_t i = 0; i < HTP_OP_MAX_OUTPUTS; i++) {
        uint16_t dst_idx = op->dst[i];
        if (dst_idx == 0xffff) {
            octx->dsts[i]    = NULL;
            continue;
        }
        struct htp_tensor *dst = tens + dst_idx;
        octx->dsts[i]    = dst;

        FARF(HIGH, "prep-dst[%u] #%u: data 0x%llx size %u : %u:%u:%u:%u", i, dst_idx, (unsigned long long) dst->data, dst->size,
            dst->ne[0], dst->ne[1], dst->ne[2], dst->ne[3]);
    }

    // memdec (HTP_MD_ROWDIRTY): a SET_ROWS into a cache view marks only the rows it wrote, after the op
    bool md_rowdirty = (octx->ctx->md_flags & HTP_MD_ROWDIRTY) && op->opcode == HTP_OP_SET_ROWS &&
                             md_set_rows_rowdirty_ok(octx);

    // memdec (MD_PRESR): the folded SET_ROWS writes its own dst
    struct htp_ops_context md_sr_octx;
    bool md_sr_rowdirty = false;
    const bool md_presr = octx->md_pre && (op->flags & HTP_OPFLAGS_MD_PRESR);
    if (md_presr) {
        md_sr_octx = *octx;
        for (uint32_t i = 0; i < HTP_OP_MAX_INPUTS; i++) {
            md_sr_octx.src[i] = md_pre_src[i];
        }
        for (uint32_t i = 0; i < HTP_OP_MAX_OUTPUTS; i++) {
            md_sr_octx.dsts[i] = NULL;
        }
        md_sr_octx.dsts[0] = htp_md_pre_dst(octx);
        md_sr_rowdirty = (octx->ctx->md_flags & HTP_MD_ROWDIRTY) && md_set_rows_rowdirty_ok(&md_sr_octx);
    }

    htp_trace_event_start(&octx->ctx->trace[0], HTP_TRACE_EVT_PREP_DIRTY, (uint16_t) idx);
    // memdec Q35IDLE (HTP_IDLE_DMADIRTY): outputs that the op writes by DMA and that only DMAs read later (recurrent-state rows of
    // the decode conv step / GDN, the unused state rows of the GDN output) need no L2 maintenance: not marked dirty, so no op
    // prologue and no end-of-step flush walks their megabytes. The GDN's attention output (row 0, HVX stores) stays dirty.
    const struct htp_tensor * md_dl[HTP_OP_MAX_OUTPUTS];
    struct htp_tensor md_row0;
    const struct htp_tensor * const * md_dirty = octx->dsts;
    if ((octx->ctx->md_idle & HTP_IDLE_DMADIRTY) &&
        ((op->opcode == HTP_OP_GATED_DELTA_NET && octx->src[6] && octx->src[7] && octx->dsts[0] && octx->dsts[0]->ne[1] > 1) ||
         op->opcode == HTP_OP_MD_CONVSTEP)) {
        for (uint32_t i = 0; i < HTP_OP_MAX_OUTPUTS; i++) md_dl[i] = octx->dsts[i];
        if (op->opcode == HTP_OP_GATED_DELTA_NET) {
            md_row0 = *octx->dsts[0];
            md_row0.size = octx->dsts[0]->nb[1];   // one token: row 0 = attention output
            md_dl[0] = &md_row0;
        }
        md_dl[1] = NULL;   // state row in the cache (or its RSPP mirror): written and read by DMA only
        md_dirty = md_dl;
    }
    if (!md_rowdirty) {
        htp_tensor_dirty_all(octx->ctx, md_dirty, HTP_OP_MAX_OUTPUTS);
    }
    if (md_presr && !md_sr_rowdirty) {
        htp_tensor_dirty_all(octx->ctx, md_sr_octx.dsts, HTP_OP_MAX_OUTPUTS);
    }
    htp_trace_event_stop(&octx->ctx->trace[0], HTP_TRACE_EVT_PREP_DIRTY, (uint16_t) idx);
    MD_TE(TE_PRQ, idx, 2);

    htp_mdev_group_barrier(octx);

    if (__builtin_expect(md_trc.ck, 0)) md_ck_gdn_in(octx->ctx, octx->src, op->opcode, idx);
    if (__builtin_expect(octx->ctx->md_tail & HTP_TAIL_DLY, 0) && md_ss.run && md_ss.q) {   // diag.op_delay: timing-only control, 16 us (307 qtimer ticks) before every op of a schedule-driven decode batch
        const uint64_t dly0 = HAP_perf_get_qtimer_count();
        while (HAP_perf_get_qtimer_count() - dly0 < 307) hex_pause();
    }
    if (__builtin_expect(octx->ctx->md_ebv[2] == 0x444c5958u, 0) && md_ss.run) {   // (GGML_HEXAGON_MDDLYX=<us>:<cls>): timing-only delay of <us> before every op of a class
        const uint32_t dx = octx->ctx->md_ebv[1], dus = dx & 0xffffu, dcl = dx >> 16;   // cls bit 0: FLASH_ATTN_EXT, bit 1: GATED_DELTA_NET, bit 2: every op
        if ((dcl & 4u) || ((dcl & 1u) && op->opcode == HTP_OP_FLASH_ATTN_EXT) || ((dcl & 2u) && op->opcode == HTP_OP_GATED_DELTA_NET)) {
            const uint64_t dly0 = HAP_perf_get_qtimer_count(), dt = (uint64_t) dus * 192u / 10u;
            while (HAP_perf_get_qtimer_count() - dly0 < dt) hex_pause();
        }
    }
    if (__builtin_expect(md_trc.ck == 5, 0)) md_ck_in_all(octx->ctx, octx->src, idx);   // ck mode 5: every op's inputs, cache view vs DMA view   // guard mode: the GDN op's inputs, cache view vs DDR view, after the prologue
    int status = execute_op(octx);

    { extern volatile uint32_t md_fresh_chk; if (md_fresh_chk) md_rowdirty = md_sr_rowdirty = false; }   // closure batch: the K/V rows are UDMA-written and UDMA-read; no dirty marking
    if (md_rowdirty && md_sr_rowdirty) {
        md_set_rows_mark_dirty2(octx->ctx, &md_sr_octx, octx);
    } else {
        if (md_rowdirty) {
            md_set_rows_mark_dirty(octx->ctx, octx);
        }
        if (md_sr_rowdirty) {
            md_set_rows_mark_dirty(octx->ctx, &md_sr_octx);
        }
    }

    htp_ops_context_set_status(octx, status);

    octx->src0_spad.src = NULL;
    octx->src1_spad.src = NULL;
    octx->src2_spad.src = NULL;
    octx->src3_spad.src = NULL;
    octx->dst_spad.src  = NULL;

    return octx->status;
}

// L2 retention across the steps of a continued decode stream (plan stream.sched + stream.xcont). A batch of this kind ends with a write-back of all dirty lines (the host and the V protocol read DRAM) but
// without invalidating them: the code of the kernels and the small tensors of the layers stay in L2, so layer 0 of the next step does not start cold. What the DSP reads through the cache and the host
// rewrites are the graph inputs (flag HTP_TENSOR_MD_IN) and the batch buffer: they are invalidated by range at the start of the batch. Every other batch (another kind, a miss, the first step,
// a failure) starts with the full invalidate as before. The flag is true while the L2 was left in that state by the previous batch.
MD_HOTZ
static inline void md_tailq_settle(struct htp_context * ctx);   // below (armed-step section)
volatile uint32_t md_in_armed;   // a4k23: an armed step is running its ops (flash-attn-ops.c MDFACHK)
static bool md_l2_warm;
static inline bool md_l2_may_keep(const struct htp_context * ctx) {   // the batch that just ran is a decode step of the live continued stream
    return (ctx->md_tail & HTP_TAIL_STEPX) && (ctx->md_tail & HTP_TAIL_STEP) && (ctx->md_tail2 & HTP_T2_L2KEEP) && md_ss.live && ctx->md_decode && !atomic_load(&md_ss.abort_site);   // plan step.l2_keep (any step engine)
}

// the stream engine with the armed step and HTP_F2_KEEPL2 (the old speculation's keep-L2, deleted with it): the next step is armed, its inputs are
// in the private slots (VTCM), so the end-of-step flush writes the dirty lines back without invalidating the cache; a host batch still starts with the full invalidate
// (process_opbatch: l2_keep needs the live step engine). A function of its own: md_l2_may_keep is parsed by sched/tools/schedir/arena_flags_check.py.
static inline bool md_l2_may_keep_se(const struct htp_context * ctx) {
    return !(ctx->md_tail & HTP_TAIL_STEP) && (ctx->md_tail & HTP_TAIL_VARM) && (ctx->md_flags2 & HTP_MD2_XCONT) && (ctx->md_f2 & HTP_F2_KEEPL2) && ctx->md_decode && ctx->pf && !atomic_load(&ctx->pf->err);
}

// (HTP_EBV3_L2RANGES, plan step.l2_end ranges): a rule-zero step reads no tensor data through the cache (rule0_check parts 2 / 3), so a whole-L2 invalidate protects
// nothing and the whole clean only has to cover what the step stored through the cache into DDR for another reader: the logits row when HVX stored it (without
// step.logits_dma). The commit word (md_v_commit*) and the response area (dspqueue FLUSH_SENDER) have their own ranged flushes. The host-written control words: the armed
// step reads the patched ones (embedding, position, K / V index, mask) from its VTCM slots and the unpatched ones (rs_s_copy, out_ids) are DMA-compared with their snapshot
// (a difference is a miss, which invalidates all of L2); a host batch starts with the full invalidate. They are still cleaned + invalidated by range here (explicit).
// DSP-private heap lines (control state, descriptors) are not shared with the host and stay.
static inline bool md_l2_may_keep_code(const struct htp_context * ctx) {
    return !(ctx->md_tail & HTP_TAIL_STEP) && (ctx->md_tail & HTP_TAIL_VARM) && (ctx->md_flags2 & HTP_MD2_XCONT) && (ctx->md_ebv[3] & HTP_EBV3_L2RANGES) && ctx->md_decode && ctx->pf && !atomic_load(&ctx->pf->err);
}
static uint32_t md_l2code_n[2];   // steps ended with ranged maintenance only / ranges cleaned (record 255 | 2)
MD_HOTZ
static void md_l2_code_end(const struct htp_context * ctx, const struct htp_tensor * tens, uint32_t n_tens, const struct htp_tensor * Y) {
    if (Y && Y->size && !(ctx->md_ebv[3] & HTP_EBV3_LOGDMA) && !md_in_vtcm(Y->data)) { qurt_mem_cache_clean((qurt_addr_t) (uintptr_t) Y->data, (qurt_size_t) Y->size, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE); md_l2code_n[1]++; }
    for (uint32_t t = 0; t < n_tens; t++) {
        if (!(tens[t].flags & HTP_TENSOR_MD_IN) || !tens[t].size || md_in_vtcm(tens[t].data) || (tens[t].data >> 32)) continue;
        qurt_mem_cache_clean((qurt_addr_t) (uintptr_t) tens[t].data, (qurt_size_t) tens[t].size, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
        md_l2code_n[1]++;
    }
    md_l2code_n[0]++;
}

// memdec: the op loop of a batch (shared by process_opbatch and the speculative step)
struct md_loop {
    const struct htp_op_desc * md_pre;   // memdec: op skipped and folded into the next one
    const uint8_t *            md_fz;
    const uint8_t *            md_at;
    bool                       dect;
    uint32_t                   dec_last;
    uint64_t                   t_dec;
};

MD_HOTZ
static void md_loop_init(struct htp_context * ctx, struct htp_tensor * tens, const struct htp_op_desc * ops, uint32_t n_ops, struct md_loop * L) {
    L->md_pre = NULL;
    L->md_fz  = (ctx->md_flags & HTP_MD_FUSE) ? md_fuse_decide(ctx, ops, tens, n_ops) : NULL;
    L->md_at  = (L->md_fz && (ctx->md_flags2 & HTP_MD2_ATTF)) ? md_attf_decide(ctx, ops, tens, n_ops, L->md_fz) : NULL;
    // memdec (HTP_MD2_DECT): decoder window = op 0.. the op before the trailing output norm(s) + lm_head MUL_MAT
    L->dect     = (ctx->md_flags2 & HTP_MD2_DECT) != 0;
    L->dec_last = n_ops;
    L->t_dec    = 0;
    if (L->dect && n_ops >= 3 && ops[n_ops - 1].opcode == HTP_OP_MUL_MAT) {
        uint32_t j = n_ops - 2;
        while (j > 0 && (ops[j].opcode == HTP_OP_RMS_NORM || ops[j].opcode == HTP_OP_RMS_NORM_MUL || ops[j].opcode == HTP_OP_MUL)) j--;
        if (j < n_ops - 2) L->dec_last = j;
    }
}

// memdec (HTP_MD3_WARM): layer-0 warm start. The first use of every op kind in a decode step is slow (1.7B
// layer 0 norm +21 us, RoPE +28, SWIGLU +16, FA +10 ...), consistent with the op code being evicted from L2 between steps
// (lm_head output 607 KB, spec tail). Right after the lm_head of a decode batch, the op threads (not the DMA agent) l2fetch
// this library's text + rodata, one slice each, so the next step's layer 0 finds the code in L2. No data is touched.
extern char __ehdr_start[];
#define MD_WARM_BYTES (0xf4000u)   // text + rodata of libggml-htp-v79.so (readelf: .text 0x2c00 + 0xed3ac, .rodata to 0xf3e80)
// level 2: the TLB, not L2, may be what layer 0 misses (the compute buffer sits in small pages after the weights): every
// 4 KiB page of the non-weight tensors of the first ops of the batch is touched once (one load, then the line is cleaned
// and invalidated, so no cache line is left behind: buffers written by DMA never see a stale line), code pages likewise
#define MD_WARM_MAXPG 512
struct md_warm_job_ctx { uint32_t level, n_pg; uintptr_t pg[MD_WARM_MAXPG]; };
static struct md_warm_job_ctx md_warm_jc;
static void md_warm_job(unsigned int n, unsigned int i, void * data) {
    const struct md_warm_job_ctx * jc = (const struct md_warm_job_ctx *) data;
    if (jc->level & 2) {
        for (uint32_t k = i; k < jc->n_pg; k += n) {
            volatile const uint8_t * a = (volatile const uint8_t *) jc->pg[k];
            (void) *a;
            asm volatile("dccleaninva(%0)" :: "r"(a) : "memory");
        }
    }
    if (jc->level & 1) {
        const uint32_t lo = (uint32_t) (MD_WARM_BYTES * (uint64_t) i / n) & ~127u, hi = (uint32_t) (MD_WARM_BYTES * (uint64_t) (i + 1) / n);
        if (jc->level & 2) for (uint32_t o = lo & ~4095u; o < hi; o += 4096) (void) *(volatile const uint8_t *) (__ehdr_start + o);
        hex_l2fetch_block(__ehdr_start + lo, hi - lo);
    }
}
// memdec F2 (HTP_F2_L2W): the whole library image (text, rodata, data, bss) in n slices, l2fetch only (async, nothing waited for).
// Runs after the batch-start L2 flush + invalidate ('s W1 ran before the batch-end flush, which dropped what it fetched).
static void md_f2_l2w_job(unsigned int n, unsigned int i, void * data) {
    (void) data;
    const uintptr_t lo = (uintptr_t) __ehdr_start, hi = ((uintptr_t) &md_warm_jc + sizeof(md_warm_jc) + 4095) & ~(uintptr_t) 4095;   // bss end region
    if (hi <= lo || hi - lo > (4u << 20)) return;
    const uint32_t sz = (uint32_t) (hi - lo);
    const uint32_t a = (uint32_t) ((uint64_t) sz * i / n) & ~127u, b = (uint32_t) ((uint64_t) sz * (i + 1) / n);
    hex_l2fetch_block((const void *) (lo + a), b - a);
}
static inline void md_f2_l2w(struct htp_context * ctx) {
    if (!(ctx->md_f2 & HTP_F2_L2W) || ctx->n_threads < 2) return;
    work_queue_run(ctx->work_queue, md_f2_l2w_job, NULL, (ctx->md_flags & HTP_MD_XPF_DED) ? ctx->n_threads - 1 : ctx->n_threads);
}


static void md_warm_pages(struct md_warm_job_ctx * jc, const struct htp_op_desc * ops, uint32_t n_ops, const struct htp_tensor * tens) {
    jc->n_pg = 0;
    uint32_t n_nx = 0;
    for (uint32_t i = 0; i < n_ops && jc->n_pg < MD_WARM_MAXPG; i++) {
        const struct htp_op_desc * o = &ops[i];
        for (uint32_t s = 0; s < HTP_OP_MAX_INPUTS + 1; s++) {
            const uint16_t ti = s < HTP_OP_MAX_INPUTS ? o->src[s] : o->dst[0];
            if (ti == 0xffff) continue;
            const struct htp_tensor * t = &tens[ti];
            if (!t->size || t->size > (1u << 20)) continue;   // weights / KV views are DMA-only
            for (uint64_t a = t->data & ~4095ull; a < t->data + t->size && jc->n_pg < MD_WARM_MAXPG; a += 4096) {
                const uintptr_t pa = (uintptr_t) (a < t->data ? t->data : a);
                bool dup = false;
                for (uint32_t k = 0; k < jc->n_pg && !dup; k++) dup = (jc->pg[k] >> 12) == (pa >> 12);
                if (!dup) jc->pg[jc->n_pg++] = pa;
            }
        }
        if (o->opcode == HTP_OP_MUL_MAT_NX && ++n_nx == 2) break;   // layer 0 up to the gate/up GEMV
    }
}

// ringbits debug (HTP_MD_OPHASH): FNV-1a over the dst bytes [data, data + size) of an op, read from DDR after a
// clean+invalidate of the range (DMA-written outputs are seen too). Debug only: costs O(size) per op.
extern uint32_t md_fa_cmp[8];   // ringbits debug (flash-attn-ops.c)

static uint32_t md_fnv(const uint8_t * p, uint32_t n, uint32_t h) {
    uint32_t i = 0;
    if (((uintptr_t) p & 3) == 0) {
        const uint32_t * w = (const uint32_t *) p;
        for (; i + 4 <= n; i += 4) { h ^= w[i >> 2]; h *= 16777619u; }
    }
    for (; i < n; i++) { h ^= p[i]; h *= 16777619u; }
    return h;
}
// out[7] = hash of all bytes, out[0..6] = hashes of 7 equal 128-B aligned chunks (to localize a difference)
static bool md_op_hash_soft = false;   // MDOPSOFT: no cache maintenance before the read (the hash sees the HVX cache view; DMA-written outputs may show stale lines)
static void md_op_hash(const struct htp_tensor * t, uint32_t * out) {
    // DMACOH[diag]: MDOPHASH development hash of op outputs, not in production plans
    const uint8_t * p = (const uint8_t *) (uintptr_t) t->data;
    const uint32_t n = t->size;
    for (int j = 0; j < 8; j++) out[j] = 0;
    if (!p || !n) return;
    if (!md_op_hash_soft) qurt_mem_cache_clean((qurt_addr_t) p, n, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    out[7] = md_fnv(p, n, 2166136261u);
    const uint32_t c = ((n + 6) / 7 + 127) & ~127u;
    for (uint32_t j = 0; j < 7; j++) {
        const uint32_t a = j * c;
        if (a >= n) break;
        out[j] = md_fnv(p + a, (n - a < c ? n - a : c), 2166136261u);
    }
}


// ---------------------------------------------------------------------------------------------------------------
// TAIL CAPOP (host env GGML_HEXAGON_MDCAPOP): op-level capture of ONE decode step. Decode batch number MD_CAP_STEP (counted from the first decode batch of the process = decode graph g), ops from two
// before the 4th FLASH_ATTN_EXT (layer 3: q rope, SET_ROWS, FA, wo, ADD, ffn norm, gate, up, GLU, down, ADD, layer 4 qkv ...) up to the op before the 5th: after each op has completed (main thread, after the work-queue job)
// the destination bytes are hashed in two views: the HVX view (plain loads through the cache) and the DMA view (a UDMA copy of the DDR bytes into a static buffer, then invalidated and hashed). 18 words per op:
// [0] op index | opcode << 16, [1] bytes hashed, [2..9] HVX view (7 chunk hashes, total), [10..17] DMA view; plus the first 1 KB (HVX view) of the first FA output. Returned in the diagnostics buffer (res WORDS-2499 ..).
#define MD_CAP_STEP 106
#define MD_CAP_MAXOPS 24
#define MD_CAP_MAXB (64 * 1024)
volatile uint32_t md_cap_on = 0, md_cap_nb = 0, md_cap_lo = 0xffffffffu, md_cap_hi = 0, md_cap_n = 0;
static uint32_t md_cap_rec[MD_CAP_MAXOPS][18];
static uint32_t md_cap_raw[256];
static uint8_t md_cap_buf[MD_CAP_MAXB] __attribute__((aligned(128)));
MD_HOTZ
static void md_cap_view(const uint8_t * p, uint32_t n, uint32_t * out) {
    for (int j = 0; j < 8; j++) out[j] = 0;
    out[7] = md_fnv(p, n, 2166136261u);
    const uint32_t c = ((n + 6) / 7 + 127) & ~127u;
    for (uint32_t j = 0; j < 7; j++) { const uint32_t a = j * c; if (a >= n) break; out[j] = md_fnv(p + a, (n - a < c ? n - a : c), 2166136261u); }
}
static void md_cap_scan(const struct htp_op_desc * ops, uint32_t n_ops) {
    uint32_t nfa = 0, fa3 = 0xffffffffu, fa4 = 0xffffffffu;
    for (uint32_t j = 0; j < n_ops; j++) if (ops[j].opcode == HTP_OP_FLASH_ATTN_EXT) { if (nfa == 3) fa3 = j; if (nfa == 4) fa4 = j; nfa++; }
    if (fa3 == 0xffffffffu || fa4 == 0xffffffffu) { md_cap_on = 0; return; }
    md_cap_lo = fa3 >= 2 ? fa3 - 2 : 0; md_cap_hi = fa4 - 1; md_cap_n = 0;
    if (md_cap_hi - md_cap_lo + 1 > MD_CAP_MAXOPS) md_cap_hi = md_cap_lo + MD_CAP_MAXOPS - 1;
    memset(md_cap_rec, 0, sizeof(md_cap_rec)); memset(md_cap_raw, 0, sizeof(md_cap_raw));
}
static void md_cap_after_op(struct htp_context * ctx, const struct htp_tensor * tens, const struct htp_op_desc * ops, uint32_t i) {
    if (md_cap_lo == 0xffffffffu || i < md_cap_lo || i > md_cap_hi || md_cap_n >= MD_CAP_MAXOPS) return;
    if (ops[i].dst[0] == 0xffff || (ops[i].flags & HTP_OPFLAGS_MD_SKIP)) return;
    const struct htp_tensor * t = &tens[ops[i].dst[0]];
    uint32_t n = t->size; if (n > MD_CAP_MAXB) n = MD_CAP_MAXB;
    uint32_t * r = md_cap_rec[md_cap_n++];
    r[0] = i | (ops[i].opcode << 16); r[1] = n;
    // DMACOH[diag]: TAIL CAPOP development capture of one step: the HVX view of an op output (the point is to compare it with the DMA view), not in production plans
    const uint8_t * p = (const uint8_t *) (uintptr_t) t->data;
    if (!p || !n) return;
    md_cap_view(p, n, r + 2);   // HVX view (cache)
    if (ops[i].opcode == HTP_OP_FLASH_ATTN_EXT && md_cap_raw[0] == 0 && md_cap_raw[1] == 0) { const uint32_t m = n < 1024 ? n : 1024; memcpy(md_cap_raw, p, m); md_cap_raw[255] |= 0; }
    dma_queue * q = ctx->dma[0];
    if (!dma_queue_empty(q)) { r[10] = 0xdead0001u; return; }   // the main thread's queue is not idle: no DMA view
    dma_queue_push(q, dma_make_data(md_cap_buf, t->data), n, n, n, 1);
    dma_queue_pop(q);
    qurt_mem_cache_clean((qurt_addr_t) md_cap_buf, n, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
    md_cap_view(md_cap_buf, n, r + 10);   // DMA view (DDR)
}

// memdec TAIL (HTP_TAIL_TRACE): step-boundary checkpoints of the speculative decode loop (layout: HTP_MD_RES_TAIL).
// A boundary starts at the end of a step's lm_head (t0, checkpoint 0) and ends after the first ops of the next step; the
// response of that next step carries it. Per checkpoint: qtimer ticks after t0 and the bytes of next-step agent records
// landed (descriptor done) / issued since t0. Ids: 0 lm_head end, 1 pause requested, 2 match, 3 arm, 4 pause ack waited,
// 5 HMX suspend, 6 worker suspend, 7 flush, 8 response words, 9 response written, 10 next step start, 11 K/V save wait,
// 12 wakeups, 13 deferred pause ack, 14 batch_begin, 15 op 0 start, 16..23 end of ops 0..7, 24 / 25 gate wait start / end,
// 26 agent pause ack (lw = records issued since t0), 27 agent's first issue in the next step, 28 batch_begin plan-reset loop
// (duration, not a time after t0), 29 response sent by the agent (AGENTRSP), 30 main-thread output flush done (AGENTRSP).
struct md_tl_tr {
    uint64_t t0;
    uint32_t k0, kp, ki, lb, ib, mask;
    uint32_t t[HTP_TAIL_NCP], lw[HTP_TAIL_NCP];
    bool     live;
};
static struct md_tl_tr md_tl, md_tl_rep;

MD_HOTZ
static void md_tl_walk(struct htp_context * ctx) {
    struct md_pf_state * pf = ctx->pf;
    const uint32_t M = MD_PF_TMAX - 1;
    const uint32_t iss = *(volatile uint32_t *) &pf->issued;
    while (md_tl.ki != iss) {
        const struct md_pf_rec * r = &pf->rec[md_tl.ki & M];
        if (atomic_load_explicit(&r->seq, memory_order_acquire) != md_tl.ki) break;
        md_tl.ib += r->bytes; md_tl.ki++;
    }
    while (md_tl.kp != md_tl.ki) {
        const struct md_pf_rec * r = &pf->rec[md_tl.kp & M];
        const uint32_t sq = atomic_load_explicit(&r->seq, memory_order_acquire);
        if (sq == md_tl.kp) { if (!r->desc->done) break; }
        else if ((int32_t) (sq - md_tl.kp) <= 0) break;   // (sq > kp: recycled, i.e. landed and consumed)
        md_tl.lb += r->bytes; md_tl.kp++;
    }
}
static inline void md_tl_cp(struct htp_context * ctx, uint32_t id) {
    if (!md_tl.live || id >= HTP_TAIL_NCP) return;
    md_tl_walk(ctx);
    md_tl.t[id]  = (uint32_t) (HAP_perf_get_qtimer_count() - md_tl.t0);
    md_tl.lw[id] = MIN(md_tl.lb >> 10, 0xffffu) | (MIN(md_tl.ib >> 10, 0xffffu) << 16);
    md_tl.mask  |= 1u << id;
}
static inline void md_tl_at(uint32_t id, uint64_t t) {
    if (!md_tl.live) return;
    md_tl.t[id] = (uint32_t) (t - md_tl.t0); md_tl.lw[id] = 0; md_tl.mask |= 1u << id;
}
// end the open boundary (-> md_tl_rep, with the agent stamps) and open the next one at t0 = end of this lm_head
static void md_tl_begin(struct htp_context * ctx, uint64_t t0) {
    struct md_pf_state * pf = ctx->pf;
    md_tl_rep = md_tl;
    if (md_tl.live && pf) {
        if (pf->tl_paused > md_tl.t0) { md_tl_rep.t[26] = (uint32_t) (pf->tl_paused - md_tl.t0); md_tl_rep.lw[26] = pf->tl_iss_paused - md_tl.k0; md_tl_rep.mask |= 1u << 26; }
        if (pf->tl_first > md_tl.t0)  { md_tl_rep.t[27] = (uint32_t) (pf->tl_first - md_tl.t0);  md_tl_rep.lw[27] = 0; md_tl_rep.mask |= 1u << 27; }
        md_tl_rep.t[28] = pf->tl_bb; md_tl_rep.lw[28] = 0; md_tl_rep.mask |= 1u << 28;
        if (pf->tl_rsp > md_tl.t0)    { md_tl_rep.t[29] = (uint32_t) (pf->tl_rsp - md_tl.t0);    md_tl_rep.lw[29] = 0; md_tl_rep.mask |= 1u << 29; }
    }
    md_tl.live = false; md_tl.mask = 0;
    if (!(ctx->md_tail & HTP_TAIL_TRACE) || !pf || !atomic_load_explicit(&pf->active, memory_order_relaxed)) return;
    md_tl.t0 = t0;
    md_tl.k0 = md_tl.kp = md_tl.ki = pf->tile_off + pf->n_tiles_total;
    md_tl.lb = md_tl.ib = 0;
    md_tl.live = true;
    md_tl_cp(ctx, 0);
}
static void md_tl_res(uint32_t * res) {
    res[HTP_MD_RES_TAIL + 0] = 0x4d44544cu;   // 'MDTL'
    res[HTP_MD_RES_TAIL + 1] = md_tl_rep.mask;
    res[HTP_MD_RES_TAIL + 2] = (uint32_t) md_tl_rep.t0;
    res[HTP_MD_RES_TAIL + 3] = (uint32_t) (md_tl_rep.t0 >> 32);
    for (uint32_t i = 0; i < HTP_TAIL_NCP; i++) {
        res[HTP_MD_RES_TAIL + 4 + i] = md_tl_rep.t[i];
        res[HTP_MD_RES_TAIL + 4 + HTP_TAIL_NCP + i] = md_tl_rep.lw[i];
    }
}

// memdec TAIL (HTP_TAIL_OPTRACE): op-chain DMA bytes so far (smalldma counters of every thread, not reset)
static uint32_t md_tl_opdma(struct htp_context * ctx) {
    uint32_t b = 0;
    for (uint32_t t = 0; t < ctx->n_threads; t++) {
        const dma_ring * r = ctx->dma[t]->ring0;
        for (int i = 0; i < 4; i++) b += r->sd_b[i];
    }
    return b;
}

// per-op attribution of the four group counters of the readout (cfg bit 24, GGML_HEXAGON_MDL2 4th field bit 0), diagnostic only.
// The counters are core-global: an op's bucket also holds what the agent / HMX threads did while it ran. Bucket MD_L2OP_N - 1 = the ops segment before
// the first op, MD_L2OP_N - 2 = after the last op of the gated part. On v75 each read is 4 qurt_pmu_get traps (their own code / data is in the buckets).
#define MD_L2OP_N 1024
static uint32_t md_l2op_acc[MD_L2OP_N][4], md_l2op_last[4], md_l2op_cur = MD_L2OP_N - 1, md_l2op_steps;
static volatile uint32_t md_l2op_on;
static inline void md_l2op_rd(uint32_t c[4]) {
#if __HVX_ARCH__ >= 79
    asm volatile("%0 = upmucnt0" : "=r"(c[0])); asm volatile("%0 = upmucnt1" : "=r"(c[1]));
    asm volatile("%0 = upmucnt2" : "=r"(c[2])); asm volatile("%0 = upmucnt3" : "=r"(c[3]));
#else
    c[0] = qurt_pmu_get(QURT_PMUCNT0); c[1] = qurt_pmu_get(QURT_PMUCNT1); c[2] = qurt_pmu_get(QURT_PMUCNT2); c[3] = qurt_pmu_get(QURT_PMUCNT3);
#endif
}
MD_HOTZ
static __attribute__((noinline)) void md_l2op_mark(uint32_t next) {
    uint32_t c[4]; md_l2op_rd(c);
    uint32_t * a = md_l2op_acc[md_l2op_cur];
    for (int k = 0; k < 4; k++) { a[k] += c[k] - md_l2op_last[k]; md_l2op_last[k] = c[k]; }
    md_l2op_cur = next < MD_L2OP_N ? next : MD_L2OP_N - 1;
}
MD_HOTZ
static void md_run_ops(struct htp_context * ctx, struct htp_buf_desc * bufs, uint32_t n_bufs, struct htp_tensor * tens,
                       struct htp_op_desc * ops, uint32_t n_ops, struct htp_prof_desc * pds, uint32_t i_begin, uint32_t i_end,
                       struct md_loop * L) {
    struct htp_ops_context * octx = &ctx->octx;
    int op_status = HTP_STATUS_OK;
    if (md_cap_on && md_cap_lo == 0xffffffffu) md_cap_scan(ops, n_ops);   // TAIL CAPOP: window of the captured step
    const bool md_opt = md_tl.live && (ctx->md_tail & HTP_TAIL_OPTRACE) && ctx->profiler && ctx->pf;   // memdec TAIL
    const uint8_t * fe_cls = NULL;   // FAEARLY: per-op class (1 deferred into the FA op, 2 the FA op) of a schedule-driven decode batch
    if ((ctx->md_tail2 & HTP_T2_FAEARLY) && md_ss.run) {
        uint32_t fe_why = 0;
        fe_cls = md_fe_decide(ctx, ops, tens, n_ops, &fe_why);
        if (!fe_cls) { md_ss_fail(ctx, 26, fe_why, n_ops); htp_ops_context_set_status(octx, HTP_STATUS_INTERNAL_ERR); return; }   // a plan that asks for fa_early and a batch the pattern does not fit: an error with a reason
    }
    for (uint32_t i = i_begin; i < i_end; i++) {
        // a failed step ends the batch here with the failure status and record: abort_site (a wait or table check failed, no further op runs: its stream is dead) or, for a batch of
        // the schedule-driven step, any pf failure (bind lint): running the rest of its ops on the old protocol would wait for an agent that no longer streams
        if (__builtin_expect(atomic_load_explicit(&md_ss.abort_site, memory_order_relaxed) != 0, 0) ||
            (ctx->pf && (ctx->md_tail & HTP_TAIL_STEP) && atomic_load_explicit(&ctx->pf->err, memory_order_relaxed))) {
            htp_ops_context_set_status(octx, HTP_STATUS_INTERNAL_ERR);
            break;
        }
        // invariant: at every op boundary of a schedule-driven decode step, every op-side DMA queue (all but the agent's) is empty
        // every kernel pops what it pushed. A nonempty queue means an earlier op left a descriptor behind and the next pop would return the wrong entry (an
        // input consumed before its own DMA landed). Scalar loads only, no DMA, no timing change; reason 58 (a = op | queue << 16, b = depth).
        // Always on for dma[0] (the main thread's queue: 2 loads + 3 ALU per op, about 2.5k cycles = 1.2 us per 4B step = 0.003 %); the workers' queues
        // under the plan key diag.dmaq (4 more queues, about 0.015 % of a step).
        if (ctx->pf && (ctx->md_tail & HTP_TAIL_STEP) && md_ss.run) {
            const uint32_t d0 = dma_queue_depth(ctx->dma[0]);
            if (__builtin_expect(d0 != 0, 0)) md_ss_fail(ctx, 58, i, d0);
            else if (__builtin_expect(ctx->md_dmaq != 0, 0)) for (uint32_t t = 1; t < ctx->n_threads; t++) {
                if (t == ctx->pf->agent_id || !ctx->dma[t]) continue;
                const uint32_t d = dma_queue_depth(ctx->dma[t]);
                if (__builtin_expect(d != 0, 0)) { md_ss_fail(ctx, 58, i | (t << 16), d); break; }
            }
        }
        if (__builtin_expect(md_l2op_on != 0, 0)) md_l2op_mark(i);   // per-op counter attribution
        if (__builtin_expect(md_arena_hi != 0, 0)) md_arena_op(ctx, tens, i);   // pointer changes and imports of op i (before any use of its tensors, folded or not);: no call per op when no arena table is bound (md_arena_bind sets the range)
        struct profile_data prof;
        uint32_t md_o0 = 0, md_o1 = 0, md_o2 = 0;
        if (md_opt) { md_tl_walk(ctx); md_o0 = md_tl.lb >> 7; md_o1 = md_tl.ib >> 7; md_o2 = md_sd_on ? md_tl_opdma(ctx) >> 7 : 0; }

        if (__builtin_expect(md_trc.ck, 0)) md_ck_pre(ctx, tens, ops, i);   // guard mode (plan diag.ck)
        if (__builtin_expect(md_oled_on, 0) && i < MD_OLED_N) { const uint32_t t_ = (uint32_t) HAP_perf_get_qtimer_count(); if (i == 0) md_oled_t0 = t_; md_oled_ts[i] = t_; uint32_t tid_; asm volatile("%0 = ugp" : "=r"(tid_)); md_oled_mtid = tid_; }   // OPLED (ugp: per-thread register)
        MD_TE(TE_OP_S, i, 0);
        if (__builtin_expect(md_bt_on, 0)) md_bt_put((265u << 16) | (i & 0xffffu), (uint32_t) (HAP_perf_get_qtimer_count() - md_bt_t0), ops[i].opcode);   // op start (main thread)
        if (__builtin_expect(md_led_on != 0, 0)) md_led_op(tens, ops, i);   // byte ledger, op of the side-queue pushes
        if (L->dect && md_ss.run && !md_ss.q && i < 400) md_ot_s[i] = (uint32_t) (HAP_perf_get_qtimer_count() - md_ss.t_begin_q);   // op start (record 185)
        profile_start(ctx->profiler, &prof);
        if (L->dect && md_ss.run && md_ss.q) md_q_op_start(i);
        if (L->dect && i < 400) md_q.t_ops[i] = (uint32_t) HAP_perf_get_qtimer_count();

        if (ctx->md_vbcfg & 0x10000000u) {   // MDHANGMARK: progress marker in the (host-visible) profile array: op i started, not finished (flushed so a hang leaves it readable)
            pds[i].opcode = ops[i].opcode; pds[i].usecs = i + 1; pds[i].cycles_start = (uint32_t) HAP_perf_get_qtimer_count() | 1u; pds[i].cycles_stop = 0;
            qurt_mem_cache_clean((qurt_addr_t) &pds[i], sizeof(pds[i]), QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
        }

        if (ctx->pf) {
            atomic_store_explicit(&ctx->pf->cur_op, i, memory_order_release);
            if (__builtin_expect(ctx->pf->dg_on, 0)) {   // op class for the window-full attribution
                const uint32_t oc = ops[i].opcode;
                ctx->pf->cur_cls = oc == HTP_OP_FLASH_ATTN_EXT ? 2u : oc == HTP_OP_GATED_DELTA_NET ? 3u : (oc == HTP_OP_SSM_CONV || oc == HTP_OP_MD_CONVSTEP) ? 5u
                                 : (oc >= HTP_OP_MUL_MAT && oc <= HTP_OP_MUL_MAT_ADD) ? (i + 3 >= n_ops ? 4u : 1u) : 0u;
            }
        }
        if (ctx->pf && (ctx->md_flags & HTP_MD_XPF_DED)) {
            ctx->pf->agent_tasks_at_op = work_queue_hook_tasks(ctx->work_queue);
            // memdec (HTP_MD2_KVS): the FA issues no DMA on the agent's chain (K/V are agent records, mask on thread 0)
            atomic_store_explicit(&ctx->pf->shared_op, ops[i].opcode == HTP_OP_FLASH_ATTN_EXT && !(ctx->md_flags & HTP_MD_FA5) &&
                                  !(ctx->md_flags2 & HTP_MD2_KVS),
                                  memory_order_release);
        }

        if (ctx->pf && (ctx->md_tail2 & HTP_T2_SROW)) md_pf_srow_pre(ctx, tens, i);   // (stream.srow ring): this op's static rows in the ring before it (or a later op that runs it) reads them
        const struct md_pf_plan * md_gp = md_pf_plan_for_op(ctx->pf, i);
        const bool md_gemv = md_gp && md_gp->kind == 0;   // smalldma: planned GEMV (kind 1 = K/V records of an FA, KVS)
        if (md_sd_on) md_sd_phase(md_gemv ? 1 : 0);
        bool md_ran = true;   // smalldma (SDSH): the op ran (was not deferred / folded into a later op)
        if (md_ss.run && md_ss.q) md_q_attf_check(ctx, i, L->md_at ? L->md_at[i] : 0);   // option 3: the batch's ATTF decision is the table's (reason 95)
        else if (md_ss.run) md_ss_attf_check(ctx, i, L->md_at ? L->md_at[i] : 0);   // the same for the compile-time Llama table
        if (md_ss.run && md_ss.q) md_q_main_op(ctx, tens, i, !(L->md_at && L->md_at[i]) && (ops[i].flags & HTP_OPFLAGS_MD_SKIP) &&
                                               (L->md_fz ? L->md_fz[i] : md_fuse_ok(ctx, ops, tens, i, n_ops)));   // main-program markers of op i (static rows of the stream placement)
        else if (md_ss.run) md_ss_main_pre(ctx, tens, i, !(L->md_at && L->md_at[i]) && (ops[i].flags & HTP_OPFLAGS_MD_SKIP) &&
                                      (L->md_fz ? L->md_fz[i] : md_fuse_ok(ctx, ops, tens, i, n_ops)));   // (Llama table): the static rows this op's action reads (wait for their items, tensors into the ring)
        if (fe_cls && fe_cls[i] == 1) {
            // FAEARLY (plan kernels.fa_early): ROPE k / SET_ROWS K / SET_ROWS V run inside the FA job that follows (memdec.c md_fe_*)
            L->md_pre = NULL;
            op_status = HTP_STATUS_OK;
            md_ran = false;
        } else if (fe_cls && fe_cls[i] == 2) {
            L->md_pre = NULL;
            op_status = md_fe_prepare(ctx, ops, tens, i);
            if (op_status == HTP_STATUS_OK) {
                octx->md_pre = NULL;
                op_status    = proc_op_req(octx, bufs, n_bufs, tens, i, &ops[i]);
                md_fe_finish(ctx);
            }
        } else if (L->md_at && L->md_at[i] == 1) {
            // memdec (HTP_MD2_ATTF): deferred into the fused attention-prep op a few ops later
            L->md_pre = NULL;
            op_status = HTP_STATUS_OK;
            md_ran = false;
        } else if (L->md_at && L->md_at[i] == 3) {
            L->md_pre = NULL;
            op_status = md_attfq_exec(ctx, ops, tens, i);   // memdec (HTP_MD2_ATTFQ)
        } else if (L->md_at && L->md_at[i] == 2) {
            L->md_pre = NULL;
            op_status = md_attf_exec(ctx, ops, tens, i);
        } else if (L->md_at && L->md_at[i] == 4) {
            L->md_pre = NULL;
            op_status = md_attf_exec_nn(ctx, ops, tens, i);   // LLAMA: no-norm attention prep (llama arch)
        } else if (L->md_at && L->md_at[i] == 5) {
            L->md_pre = NULL;
            op_status = md_attf_exec_q35(ctx, ops, tens, i);  // option 3: Qwen3.5 attention prep (q norm is its own op)
        } else if (md_ss.run && md_ss.q && md_q_absorbed(i)) {
            // (plan fuse gdnprep / gnorm): the GDN unit of the neighbouring GDN op runs this op (bind reason 32 checked the pair); its arena pointers are the GDN op's
            op_status = HTP_STATUS_OK;
            md_ran = false;
        } else if ((ops[i].flags & HTP_OPFLAGS_MD_SKIP) && (L->md_fz ? L->md_fz[i] : md_fuse_ok(ctx, ops, tens, i, n_ops))) {
            L->md_pre = &ops[i];
            op_status = HTP_STATUS_OK;
            md_ran = false;
        } else {
            octx->md_pre = (L->md_pre && (ops[i].flags & HTP_OPFLAGS_MD_MASK & ~HTP_OPFLAGS_MD_SKIP)) ? L->md_pre : NULL;
            L->md_pre    = NULL;
            op_status    = proc_op_req(octx, bufs, n_bufs, tens, i, &ops[i]);
            octx->md_pre = NULL;
        }
        if (op_status > HTP_STATUS_OK && ctx->pf && !ctx->pf->kvw_bad_op) ctx->pf->kvw_bad_op = (i + 1) | (ops[i].opcode << 16) | ((uint32_t) op_status << 24);   // first op that returned an error, on every path of the loop; the host names it on any non-OK response

        if (md_sd_on) md_sd_phase(3);   // smalldma
        // smalldma (HTP_F2_SDSH): an op that ran and is not a planned GEMV may have written anything (shadows are stale)
        if (ctx->pf && md_ran && !md_gemv) ctx->pf->sd_tag[0] = ctx->pf->sd_tag[1] = 0;
        if (ctx->pf) {
            // SE47b: the static-row records of the ops up to this one are released as soon as an op that RAN ends (a deferred / folded op keeps its rows until the op that
            // runs it): holding them until the next GEMV deadlocked the stream when that GEMV streams more than the ring (in-order retire: tail stuck at the held cell)
            if (md_ran && (ctx->md_tail2 & HTP_T2_SROW)) md_pf_srow_restore(ctx, i);
            md_pf_op_end(ctx, i);
            if (md_ss.run) md_ss_main_sig(i, 2);
            if (md_ss.run && md_ss.q && md_ran) md_q_main_op_end(ctx, i);
            else if (md_ss.run && md_ran) md_ss_main_post(ctx, i);   // (Llama table): the tensors point to DDR again
            if (__builtin_expect(md_actchk, 0) && md_ss.run && i + 1 == n_ops && md_actchk_n == 0) md_ss_fail(ctx, 42, i, 0);
            if (__builtin_expect(md_ord_violation, 0)) { md_ord_violation = 0; if (md_ss.run) md_ss_fail(ctx, 44, i, 0); else md_pf_fail(ctx->pf, 124, i); }   // step.ord: an HVX drain was requested on the scalar agent thread (skipped, not hung): die with a reason   // plan diag.act_check: the detector must have checked rows (no silent no-op)
        }
        if (__builtin_expect(md_wq_canary_bad != 0, 0) || (i + 1 == n_ops && work_queue_canary_check(ctx->work_queue))) {   // a worker stack overflowed (canary changed): die with the reason, never silent
            const uint32_t cb = md_wq_canary_bad;
            FARF(ERROR, "memdec: worker-stack canary changed (worker %u, word %u) at op %u", (cb & 0xff) - 1, cb >> 8, i);
            if (md_ss.run) md_ss_fail(ctx, 47, i, cb); else if (ctx->pf) md_pf_fail(ctx->pf, 128, cb);
            if (op_status == HTP_STATUS_OK) op_status = HTP_STATUS_INTERNAL_ERR;
            md_wq_canary_bad = 0;
        }
        if (__builtin_expect(md_kvl_bad != 0, 0)) {   // KVL: a plan-selected kernel variant that does not resolve (kvl.h kvl_bad): die with the word, never the silent default
            const uint32_t kb = md_kvl_bad;
            FARF(ERROR, "memdec kvl: selected variant %u (op %u, shape %u) does not resolve, cause %u (1 index 2 arch 3 shape 4 call site) at op %u", (kb & 0xff) - 1, kb >> 16, (kb >> 8) & 0xf, (kb >> 12) & 0xf, i);
            if (md_ss.run) md_ss_fail(ctx, 48, i, kb); else if (ctx->pf) md_pf_fail(ctx->pf, 129, kb);
            if (op_status == HTP_STATUS_OK) op_status = HTP_STATUS_INTERNAL_ERR;
            md_kvl_bad = 0;
        }
        if (__builtin_expect(md_oled_on, 0) && i < MD_OLED_N) { md_oled_te[i] = (uint32_t) HAP_perf_get_qtimer_count(); md_oled_ran[i] = md_ran ? 1u : 0u; }   // OPLED
        if (__builtin_expect(md_bt_on, 0)) md_bt_put((266u << 16) | (i & 0xffffu), (uint32_t) (HAP_perf_get_qtimer_count() - md_bt_t0), md_ran ? 1u : 0u);   // op end (w2 = the op ran, 0 = deferred / folded)
        if (L->dect && i == L->dec_last) L->t_dec = HAP_perf_get_qtimer_count();
        if (L->dect && i < 400) md_q.t_ope[i] = (uint32_t) HAP_perf_get_qtimer_count();
        if (L->dect && md_ss.run && md_ss.q && i < 400) md_q.t_op[i] = (uint32_t) (HAP_perf_get_qtimer_count() - md_q.t_begin_q);
        else if (L->dect && md_ss.run && i < 400) md_ss.t_op[i] = (uint32_t) (HAP_perf_get_qtimer_count() - md_ss.t_begin_q);   // Llama step engine (t_op[400])
        if (L->dect && md_ss.run && !md_ss.q && i < 400) md_ot_e[i] = (uint32_t) (HAP_perf_get_qtimer_count() - md_ss.t_begin_q);   // op end (record 189, Llama step engine)
        if (md_tl.live && i < 8) md_tl_cp(ctx, 16 + i);   // memdec TAIL trace
        // memdec (HTP_MD3_WARM): after the lm_head of a decode batch
        if ((ctx->md_fask_blocks & HTP_MD3_WARM) && i + 1 == n_ops && ops[i].opcode == HTP_OP_MUL_MAT && ctx->pf &&
            md_pf_plan_for_op(ctx->pf, i) && ctx->n_threads > 2) {
            md_warm_jc.level = ctx->md_warm ? ctx->md_warm : 1;
            if (md_warm_jc.level & 2) md_warm_pages(&md_warm_jc, ops, n_ops, tens);
            work_queue_run(ctx->work_queue, md_warm_job, &md_warm_jc, (ctx->md_flags & HTP_MD_XPF_DED) ? ctx->n_threads - 1 : ctx->n_threads);
        }

        profile_stop(ctx->profiler, &prof);
        MD_TE(TE_OP_E, i, 0);
        if (__builtin_expect(md_trc.ck, 0)) md_ck_post(ctx, tens, ops, i);

        if (ctx->md_vbcfg & 0x10000000u) { pds[i].cycles_stop = (uint32_t) HAP_perf_get_qtimer_count() | 1u; qurt_mem_cache_clean((qurt_addr_t) &pds[i], sizeof(pds[i]), QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE); }

        htp_ops_context_set_status(octx, op_status);
        if (__builtin_expect(md_cap_on, 0)) md_cap_after_op(ctx, tens, ops, i);   // TAIL CAPOP

        if (ctx->profiler) {
            pds[i].opcode = ops[i].opcode;
            pds[i].usecs  = prof.usecs;
            pds[i].cycles_start = prof.cycles_start;
            pds[i].cycles_stop = prof.cycles_stop;
            for (int j = 0; j < HEX_NUM_PMU_COUNTERS; j++) {
                pds[i].pmu[j] = prof.pmu_counters[j];
            }
            if (md_opt) {   // memdec TAIL (OPTRACE)
                md_tl_walk(ctx);
                pds[i].pmu[0] = md_o0; pds[i].pmu[1] = md_o1; pds[i].pmu[2] = md_tl.lb >> 7; pds[i].pmu[3] = md_tl.ib >> 7;
                pds[i].pmu[4] = md_o2; pds[i].pmu[5] = md_sd_on ? md_tl_opdma(ctx) >> 7 : 0;
            }
            if ((ctx->md_flags & HTP_MD_OPHASH) && ops[i].dst[0] != 0xffff) {
                md_op_hash_soft = (ctx->md_vbcfg & 0x02000000u) != 0;
                md_op_hash(&tens[ops[i].dst[0]], pds[i].pmu);   // ringbits debug: dst bytes after this op
                if (ops[i].opcode == HTP_OP_FLASH_ATTN_EXT && md_fa_cmp[6]) {   // HMX FA self-check (flash-attn-ops.c)
                    for (int j = 0; j < 7; j++) pds[i].pmu[j] = md_fa_cmp[j];
                    md_fa_cmp[6] = 0;
                }
            }
        }
    }

}

// memdec: see md_vs_* below
static uint32_t md_vs_wr_prev;   // us the previous dspqueue_write of an armed step took (diagnostic, reported in record 134)
// commit word V: the logits (output of the last op) reach DRAM first (flush + syncht), then V = seq is stored with release and its own line flushed
static bool md_dr_done;   // MDFAILINJ=6 (declared diagnostic): the drift replay ran
static bool md_se_awake;  // the previous step's tail was deferred (HTP_F2_DEFERPW): workers awake, pause acknowledgement not yet taken
static inline bool md_dr_due(const struct htp_context * ctx) { return (ctx->md_inj & 0xffu) == 6 && ((ctx->md_inj >> 8) & 0xffffu) <= md_ss.nrel && !md_dr_done; }
// (hand-off, rule zero exception 2): the commit record is 16 bytes at an address that is only 4-byte aligned, so it can straddle two cache lines; the host reads the
// payload words (+1 .. +3) once it sees seq in word 0. One ranged flush of a straddling record writes two lines, not atomically: the host could see the new seq with an old
// payload line (v75, Qwen3.5-4B: step FAILURE 96, token 13 / check 0). The payload line is therefore flushed BEFORE seq is stored whenever the record straddles.
static inline void md_v_payload_first(volatile uint32_t * res) {
    const uintptr_t a = (uintptr_t) &res[HTP_MD_RES_V];
    if ((a & 63u) > 48u) { asm volatile("syncht" ::: "memory"); hex_l2flush((void *) &res[HTP_MD_RES_V + 1], 12); }
}
MD_HOTZ
static void md_v_commit_tok(struct htp_context * ctx, volatile uint32_t * res, uint64_t seq, uint32_t loc, int32_t tok) {   // (HTP_IDLE_LTOKEN): the token instead of the logits
    (void) ctx;
    if (atomic_load_explicit(&md_ss.abort_site, memory_order_acquire)) { res[HTP_MD_RES_V + 3] = HTP_MD_LSLOT_NONE; atomic_thread_fence(memory_order_release); res[HTP_MD_RES_V] = (uint32_t) seq | 0x80000000u; hex_l2flush((void *) &res[HTP_MD_RES_V], 16); return; }
    res[HTP_MD_RES_V + 1] = (uint32_t) tok; res[HTP_MD_RES_V + 2] = ~(uint32_t) tok; res[HTP_MD_RES_V + 3] = loc;
    md_v_payload_first(res);
    atomic_thread_fence(memory_order_release);
    res[HTP_MD_RES_V] = (uint32_t) seq;
    hex_l2flush((void *) &res[HTP_MD_RES_V], 16);
}
MD_HOTZ
static void md_v_commit(struct htp_context * ctx, volatile uint32_t * res, const struct htp_tensor * Y, uint64_t seq, uint32_t loc) {
    if (atomic_load_explicit(&md_ss.abort_site, memory_order_acquire)) {   // a failed step: V carries the failure flag so the host stops waiting at once and reads the response (status + record 131)
        res[HTP_MD_RES_V + 3] = HTP_MD_LSLOT_NONE;
        atomic_thread_fence(memory_order_release);
        res[HTP_MD_RES_V] = (uint32_t) seq | 0x80000000u;
        hex_l2flush((void *) &res[HTP_MD_RES_V], 16);
        return;
    }
    res[HTP_MD_RES_V + 3] = loc;
    if (Y) {
        hex_l2flush((void *) (uintptr_t) Y->data, Y->size);
        if (ctx->md_tail & HTP_TAIL_VCHECK) {
            // DMACOH[inval]: V-protocol checksum of the published logits: hex_l2flush of Y (line above) precedes the reads
            const uint32_t * w = (const uint32_t *) (uintptr_t) Y->data; uint32_t s = 0, x = 0;
            for (uint32_t i = 0; i < Y->size / 4; i++) { s += w[i]; x ^= w[i]; }
            res[HTP_MD_RES_V + 1] = s; res[HTP_MD_RES_V + 2] = x;
        }
    }
    md_v_payload_first(res);
    atomic_thread_fence(memory_order_release);
    res[HTP_MD_RES_V] = (uint32_t) seq;
    hex_l2flush((void *) &res[HTP_MD_RES_V], 16);
}

static struct md_vs_state * md_vs_state_get(struct htp_context * ctx) {
    if (!ctx->spec) {
        ctx->spec = memalign(128, sizeof(struct md_vs_state));
        if (!ctx->spec) return NULL;
        memset(ctx->spec, 0, sizeof(struct md_vs_state));
        ctx->spec->snap = memalign(128, MD_SPEC_SNAP);
        if (!ctx->spec->snap) { free(ctx->spec); ctx->spec = NULL; return NULL; }
    }
    return ctx->spec;
}
MD_HOTZ
static bool md_vs_arm(struct htp_context * ctx, const struct htp_opbatch_req * req, struct htp_buf_desc * bufs,
                        struct htp_tensor * tens, struct htp_op_desc * ops, bool from_private);
static void md_vs_res_words(struct htp_context * ctx, uint32_t * res, uint32_t state);

// memdec F1 (GGML_HEXAGON_MDPWR): extra DSP power votes. The start-time vote (htp_iface_start) stays; these are applied on top
// when the batch's md_pwr differs from the applied set. Return codes go to res[HTP_MD_RES_PWR..] (8 bit each, 0xff = not tried).
static char md_pwr_bw_client;   // second power client for the bandwidth vote (keeps the corner vote of ctx untouched)
static uint8_t md_pwr_rc8(int e) { return e == 0 ? 0 : (e == AEE_EVERSIONNOTSUPPORT ? 0xfe : (uint8_t) (0x80 | (e & 0x7f))); }
static uint32_t md_pwr_fail = 0;   // a requested power vote that the DSP rejected (no silent fallback): (170 + vote) | rc << 16; votes 0 DCVS v3, 1 DDR perf mode helper, 2 bus bandwidth, 3 CENG bus. The batch dies with it (code printed by the host).
const char md_pwr_core_tag[] __attribute__((used)) = "memdec-pwr-core-corner-v1";   // DVFS: devrun checks a build for this string before it runs a plan with HTP_PWR_CORE bits
static void md_pwr_apply(struct htp_context * ctx, uint32_t want) {
    uint32_t rc_dp = 0xff, rc_bw = 0xff, rc_ce = 0xff, rc_v3 = 0xff;
    const bool off = (want & HTP_PWR_OFF) != 0;
    if (off) want = 0;
    HAP_power_response_t pr;
    uint32_t mhz = 0, gbs = 0;
    memset(&pr, 0, sizeof(pr)); pr.type = HAP_power_get_max_bus_bw;
    uint64_t max_bw = 0;
    if (HAP_power_get(NULL, &pr) == 0) max_bw = pr.max_bus_bw;
    // DCVS v3 vote (same as htp_iface_start) + optional DDR perf mode / latency / performance-mode DCVS / lowered core corner (DVFS, HTP_PWR_CORE)
    if ((want ^ ctx->md_pwr_applied) & (HTP_PWR_DDRPERF | HTP_PWR_LAT | HTP_PWR_PERF | HTP_PWR_CORE_M) || off) {
        // DVFS: only the core params take the requested corner; the bus params stay MAX (with protected bus corners), so the DDR / bus side of the bound is unchanged
        const HAP_dcvs_voltage_corner_t cc = HTP_PWR_CORE(want) ? (HAP_dcvs_voltage_corner_t) HTP_PWR_CORE(want) : HAP_DCVS_VCORNER_MAX;
        HAP_power_request_t r;
        memset(&r, 0, sizeof(r));
        r.type                              = HAP_power_set_DCVS_v3;
        r.dcvs_v3.set_dcvs_enable           = TRUE;
        r.dcvs_v3.dcvs_enable               = (want & HTP_PWR_PERF) ? TRUE : FALSE;
        r.dcvs_v3.dcvs_option               = HAP_DCVS_V2_PERFORMANCE_MODE;
        r.dcvs_v3.set_bus_params            = TRUE;
        r.dcvs_v3.bus_params.min_corner     = HAP_DCVS_VCORNER_MAX;
        r.dcvs_v3.bus_params.max_corner     = HAP_DCVS_VCORNER_MAX;
        r.dcvs_v3.bus_params.target_corner  = HAP_DCVS_VCORNER_MAX;
        r.dcvs_v3.set_core_params           = TRUE;
        r.dcvs_v3.core_params.min_corner    = cc;
        r.dcvs_v3.core_params.max_corner    = cc;
        r.dcvs_v3.core_params.target_corner = cc;
        r.dcvs_v3.set_sleep_disable         = TRUE;
        r.dcvs_v3.sleep_disable             = TRUE;
        if (want & HTP_PWR_LAT) { r.dcvs_v3.set_latency = TRUE; r.dcvs_v3.latency = 1; }
#if (__HEXAGON_ARCH__ >= 79)
        HAP_set_dcvs_v3_protected_bus_corners(&r, 1);
        rc_dp = md_pwr_rc8(HAP_set_ddr_perf_mode(&r, (want & HTP_PWR_DDRPERF) ? 1 : 0));
#else
        // memdec DEV2: the SDK documents both helpers from v79 on; tried anyway so the log shows what this DSP supports (0xfe = no)
        (void) HAP_set_dcvs_v3_protected_bus_corners(&r, 1);
        rc_dp = md_pwr_rc8(HAP_set_ddr_perf_mode(&r, (want & HTP_PWR_DDRPERF) ? 1 : 0));
#endif
        rc_v3 = md_pwr_rc8(HAP_power_set((void *) ctx, &r));
    }
    if ((want ^ ctx->md_pwr_applied) & HTP_PWR_BW || off) {
        HAP_power_request_t r;
        memset(&r, 0, sizeof(r));
        r.type = HAP_power_set_mips_bw;
        r.mips_bw.set_bus_bw = TRUE;
        r.mips_bw.bwBytePerSec = (want & HTP_PWR_BW) ? (max_bw ? max_bw : 100ull * 1000 * 1000 * 1000) : 0;
        r.mips_bw.busbwUsagePercentage = (want & HTP_PWR_BW) ? 100 : 0;
        rc_bw = md_pwr_rc8(HAP_power_set((void *) &md_pwr_bw_client, &r));
    }
    if ((want ^ ctx->md_pwr_applied) & HTP_PWR_CENG || off) {
        HAP_power_request_t r;
        memset(&r, 0, sizeof(r));
        r.type = HAP_power_set_CENG_bus;
        const HAP_dcvs_voltage_corner_t c = (want & HTP_PWR_CENG) ? HAP_DCVS_VCORNER_MAX : HAP_DCVS_VCORNER_DISABLE;
        r.ceng_bus.target_corner = c; r.ceng_bus.min_corner = c; r.ceng_bus.max_corner = c;
        r.ceng_bus.perf_mode = HAP_CLK_PERF_HIGH;
        rc_ce = md_pwr_rc8(HAP_power_set((void *) ctx, &r));
    }
    memset(&pr, 0, sizeof(pr)); pr.type = HAP_power_get_clk_Freq;
    if (HAP_power_get(NULL, &pr) == 0) mhz = pr.clkFreqHz / 1000000u;
    gbs = (uint32_t) (max_bw / 1000000000ull);
    if (!off && !md_pwr_fail) {   // every requested vote must have been accepted
        if ((want & (HTP_PWR_DDRPERF | HTP_PWR_LAT | HTP_PWR_PERF | HTP_PWR_CORE_M)) && rc_v3 != 0 && rc_v3 != 0xff) md_pwr_fail = 170u | ((uint32_t) rc_v3 << 16);
        else if ((want & HTP_PWR_DDRPERF) && rc_dp != 0 && rc_dp != 0xff) md_pwr_fail = 171u | ((uint32_t) rc_dp << 16);
        else if ((want & HTP_PWR_BW) && rc_bw != 0 && rc_bw != 0xff) md_pwr_fail = 172u | ((uint32_t) rc_bw << 16);
        else if ((want & HTP_PWR_CENG) && rc_ce != 0 && rc_ce != 0xff) md_pwr_fail = 173u | ((uint32_t) rc_ce << 16);
        if (md_pwr_fail) FARF(ERROR, "memdec power: requested vote rejected, code %u rc 0x%x (want 0x%x)", md_pwr_fail & 0xffffu, md_pwr_fail >> 16, want);
    }
    ctx->md_pwr_applied = want | (off ? HTP_PWR_OFF : 0);
    ctx->md_pwr_rc   = rc_dp | (rc_bw << 8) | (rc_ce << 16) | (rc_v3 << 24);
    ctx->md_pwr_info = (mhz & 0xffff) | (gbs << 16);
}

// the Qwen3.5 step engine's MDDECT records (147-160: agent hook statistics and per-op end times; 161-167, 174, 175, 162: worker / conv / prologue / FA /
// post / hook-cost / pacing / per-op tile windows, trace chunks 170), appended at word w; returns the next free word. Called for a host batch and for an armed step
// (md_vs_run_inner): with step.varm almost every step is an armed one, and the production configuration must be visible to calibration and per-op reconcile.
static uint32_t md_q_dect_append(struct htp_context * ctx, uint32_t * res, uint32_t w, uint32_t n_ops) {
    (void) ctx;
            for (uint32_t c = 0; c < 24 && w + 4 < 3900; c += 3, w += 4) { res[w] = (147u << 16) | c; for (uint32_t j = 0; j < 3; j++) res[w + 1 + j] = md_q.h_cls[c + j]; }
            for (uint32_t a = 0; a < 2; a++) for (uint32_t b = 0; b < 8; b += 3, w += 4) { res[w] = (148u << 16) | (a << 8) | b; for (uint32_t j = 0; j < 3; j++) res[w + 1 + j] = b + j < 8 ? md_q.h_bin[a][b + j] : 0; }
            const uint32_t no = md_trc.state == 2 ? 0 : (n_ops < 400 ? n_ops : 400);   // while a trace is being dumped the per-op MDDECT arrays (149, 155) give their words to the trace chunks
            for (uint32_t o = 0; o < no && w + 4 < 3900; o += 3, w += 4) { res[w] = (149u << 16) | o; for (uint32_t j = 0; j < 3; j++) res[w + 1 + j] = o + j < no ? md_q.t_op[o + j] : 0; }
            for (uint32_t c = 0; c < 24 && w + 8 < 3900 && md_trc.state != 2; c++, w += 8) { res[w] = (153u << 16) | c; res[w + 1] = md_q.h_ctr[c][0]; res[w + 2] = md_q.h_ctr[c][1]; res[w + 3] = md_q.h_ctr[c][2]; res[w + 4] = (154u << 16) | c; res[w + 5] = md_q.h_ctr[c][3]; res[w + 6] = md_q.h_ctr[c][4]; res[w + 7] = md_q.h_ctr[c][6]; }
            for (uint32_t o = 0; o < no && w + 4 < 3900; o += 3, w += 4) { res[w] = (155u << 16) | o; for (uint32_t j = 0; j < 3; j++) res[w + 1 + j] = o + j < no ? md_q.credit[o + j] : 0; }
            res[w] = (156u << 16); res[w + 1] = md_q.w_busy[0]; res[w + 2] = md_q.w_busy[1]; res[w + 3] = md_q.w_busy[2]; w += 4; res[w] = (157u << 16); res[w + 1] = md_q.w_busy[3]; res[w + 2] = md_q.w_busy[4]; res[w + 3] = 0; w += 4;
            for (uint32_t c = 0; c < 24 && w + 4 < 3900; c++, w += 4) { res[w] = (151u << 16) | c; res[w + 1] = md_q.h_rs[c][0] | (md_q.h_rs[c][4] << 0 ? 0 : 0); res[w + 2] = md_q.h_rs[c][1]; res[w + 3] = md_q.h_rs[c][2]; }
            for (uint32_t c = 0; c < 24 && w + 4 < 3900; c++, w += 4) { res[w] = (152u << 16) | c; res[w + 1] = md_q.h_rs[c][3]; res[w + 2] = md_q.h_rs[c][4]; res[w + 3] = 0; }
            res[w] = (150u << 16); res[w + 1] = md_q.h_calls; res[w + 2] = md_q.n_steal; res[w + 3] = md_q.a_busy; w += 4; res[w] = (158u << 16); res[w + 1] = md_q.a_push; res[w + 2] = md_q.a_npush; res[w + 3] = md_q.st_why[0] | (md_q.st_why[1] << 16); w += 4; res[w] = (159u << 16); res[w + 1] = md_q.st_why[2]; res[w + 2] = md_q.st_why[3]; res[w + 3] = md_q.st_why[4]; w += 4; res[w] = (160u << 16); res[w + 1] = md_q.st_why[5]; res[w + 2] = 0; res[w + 3] = 0; w += 4;
            for (uint32_t k = 0; k < 5 && w + 4 < 3900; k++, w += 4) { res[w] = (161u << 16) | k; res[w + 1] = md_q.w_next[k]; res[w + 2] = md_q.w_call[k]; res[w + 3] = md_q.w_ntile[k]; }
            for (uint32_t k = 0; k < 5 && w + 4 < 3900; k++, w += 4) { res[w] = (163u << 16) | (md_q.cv_n[k] << 8) | k; res[w + 1] = md_q.cv_c[k]; res[w + 2] = md_q.cv_a[k]; res[w + 3] = md_q.cv_b[k]; }   // conv unit phases per worker (MDDECT, old and step)
            for (uint32_t k = 0; k < 5 && w + 4 < 3900; k++, w += 4) { res[w] = (222u << 16) | k; res[w + 1] = md_q.cv_s[k][0]; res[w + 2] = md_q.cv_s[k][1]; res[w + 3] = md_q.cv_s[k][2]; }   // conv thread_a split
            { extern uint32_t md_d7_cnt[8]; for (uint32_t k = 0; k < 8 && w + 4 < 3900; k += 3, w += 4) { res[w] = (226u << 16) | k; for (uint32_t j = 0; j < 3; j++) res[w + 1 + j] = k + j < 8 ? md_d7_cnt[k + j] : 0; } for (uint32_t k = 0; k < 8; k++) md_d7_cnt[k] = 0; }   // activation branches / persistent units / tail claims per batch
            w = md_trc_dump(res, w, 3900);   // trace chunks (170) of a recorded step
            if (w + 20 < 3900) {   // 164: batch prologue (commit loop, q_begin memsets, q_begin gops loop); 165: FA op (unit, total, n); 166: conv op (total, busiest worker, n); 167: post window (batch_end, rest)
                res[w] = (164u << 16); res[w + 1] = md_q.pb[0]; res[w + 2] = md_q.pb[1]; res[w + 3] = md_q.pb[2]; w += 4;
                res[w] = (165u << 16); res[w + 1] = md_q.fa_t[0]; res[w + 2] = md_q.fa_t[1]; res[w + 3] = md_q.fa_t[2]; w += 4;
                res[w] = (168u << 16); res[w + 1] = md_q.fa_t[3]; res[w + 2] = md_q.fa_t[4]; res[w + 3] = md_q.fa_t[5]; w += 4;
                res[w] = (169u << 16); res[w + 1] = md_q.fa_t[6]; res[w + 2] = md_q.fa_t[7]; res[w + 3] = md_q.fa_t[8]; w += 4;   // decode HMX FA ticks in K interleave, V interleave, softmax + D
                res[w] = (215u << 16); res[w + 1] = md_q.fa_t[9]; res[w + 2] = md_q.fa_t[10]; res[w + 3] = md_q.fa_t[11]; w += 4;   // ticks in HMX pops, Q load; block iterations
                res[w] = (199u << 16); res[w + 1] = md_q.fa_t[12]; res[w + 2] = md_q.fa_t[13]; res[w + 3] = md_q.fa_t[14]; w += 4;   // decode FA glue: prefetch pushes, HMX pushes, slopes + 1/l
                res[w] = (200u << 16); res[w + 1] = md_q.fa_t[15]; res[w + 2] = md_q.fa_t[16]; res[w + 3] = md_q.fa_t[17]; w += 4;   // decode FA O store; prefetch K/V pushes, mask pushes
                res[w] = (201u << 16); res[w + 1] = md_q.fa_t[18]; res[w + 2] = md_q.fa_t[19]; res[w + 3] = 0; w += 4;   // decode FA op setup to the main loop, after the main loop
                { extern uint64_t md_dml_rel, md_dml_lnk, md_dml_n; res[w] = (202u << 16); res[w + 1] = (uint32_t) md_dml_rel; res[w + 2] = (uint32_t) md_dml_lnk; res[w + 3] = (uint32_t) md_dml_n; w += 4; md_dml_rel = md_dml_lnk = md_dml_n = 0; }   // FA-thread descriptor release / dmlink cycles, links
                { extern uint64_t md_pfb_t[8];   // md_pf_batch_begin split (197: checks, reserve layout, plan reuse; 198: state refresh, record reset, step bind)
                  res[w] = (197u << 16); res[w + 1] = (uint32_t) (md_pfb_t[1] - md_pfb_t[0]); res[w + 2] = (uint32_t) (md_pfb_t[2] - md_pfb_t[1]); res[w + 3] = (uint32_t) (md_pfb_t[3] - md_pfb_t[2]); w += 4;
                  res[w] = (198u << 16); res[w + 1] = (uint32_t) (md_pfb_t[4] - md_pfb_t[3]); res[w + 2] = (uint32_t) (md_pfb_t[5] - md_pfb_t[4]); res[w + 3] = (uint32_t) (md_pfb_t[6] - md_pfb_t[5]); w += 4; }   // decode HMX FA: ticks waiting in its DMA pops, pops, FA ops with pops
                if (w + 16 < 3900) {   // 203 fast-path hits, full binds (cumulative), last miss mask | OR of all miss masks << 8; 204 (header low = path 1 fast / 2 full / 0 none) path-part ticks, q_begin ticks, bind total ticks
                                       // 205 jobs published during the bind, workers in the last job at bind entry, at bind exit; 206 descriptors completed during the bind, issued during the bind, in flight at bind exit
                  res[w] = (203u << 16); res[w + 1] = md_q.bs_hit; res[w + 2] = md_q.bs_full; res[w + 3] = (md_q.bs_why & 0xffu) | ((md_q.bs_whyor & 0xffu) << 8) | (md_q.bs_commit << 16); w += 4;
                  res[w] = (204u << 16) | (md_q.bs_path & 0xffffu); res[w + 1] = md_q.bs_t[0]; res[w + 2] = md_q.bs_t[1]; res[w + 3] = md_q.bs_t[2]; w += 4;
                  res[w] = (205u << 16); res[w + 1] = md_q.bs_wq[1] - md_q.bs_wq[0]; res[w + 2] = md_q.bs_wq[2]; res[w + 3] = md_q.bs_wq[3]; w += 4;
                  res[w] = (206u << 16); res[w + 1] = md_q.bs_dma[1] - md_q.bs_dma[0]; res[w + 2] = md_q.bs_dma[3] - md_q.bs_dma[2]; res[w + 3] = md_q.bs_dma[3] - md_q.bs_dma[1]; w += 4;
                  if (w + 4 < 3900) { res[w] = (220u << 16) | (md_q.bs_cal > 0xffffu ? 0xffffu : md_q.bs_cal); res[w + 1] = md_q.bs_cold; res[w + 2] = md_q.bs_dma[2] - md_q.bs_dma[0]; res[w + 3] = md_q.bs_dma[3] - md_q.bs_dma[1]; w += 4; }   // cold load, agent descriptors in flight at bind entry / exit
                  if (w + 4 < 3900) { res[w] = (219u << 16) | (md_q.bs_s[0] > 0xffffu ? 0xffffu : md_q.bs_s[0]); res[w + 1] = md_q.bs_s[1]; res[w + 2] = md_q.bs_s[2]; res[w + 3] = md_q.bs_s[3]; w += 4; } }   // fast-path split
                res[w] = (166u << 16); res[w + 1] = md_q.cvop[0]; res[w + 2] = md_q.cvop[1]; res[w + 3] = md_q.cvop[2]; w += 4;
                res[w] = (167u << 16); res[w + 1] = md_q.post_t[0]; res[w + 2] = md_q.post_t[1]; res[w + 3] = 0; w += 4;
                for (uint32_t c = 0; c < 4 && w + 12 < 3900; c++) { res[w] = (175u << 16) | (c << 4); res[w + 1] = md_q.hk_c[c][0]; res[w + 2] = md_q.hk_c[c][1]; res[w + 3] = md_q.hk_c[c][2]; w += 4;
                    res[w] = (175u << 16) | (c << 4) | 1; res[w + 1] = md_q.hk_s[c][0]; res[w + 2] = md_q.hk_s[c][1]; res[w + 3] = md_q.hk_s[c][2]; w += 4;
                    res[w] = (175u << 16) | (c << 4) | 2; res[w + 1] = md_q.hk_s[c][3]; res[w + 2] = md_q.hk_s[c][4]; res[w + 3] = md_q.hk_s[c][5]; w += 4;
                    res[w] = (175u << 16) | (c << 4) | 3; res[w + 1] = md_q.hk_c[c][3]; res[w + 2] = md_q.hk_d[c][0]; res[w + 3] = md_q.hk_d[c][1]; w += 4; }
                if (md_q.pace_done) for (uint32_t k = 0; k < 4 && w + 4 < 3900; k++, w += 4) { res[w] = (174u << 16) | k; res[w + 1] = md_q.pace_t[k * 3]; res[w + 2] = md_q.pace_t[k * 3 + 1]; res[w + 3] = md_q.pace_t[k * 3 + 2]; }   // pacing replay: 12 runs, 3 per record
                if (md_q.pace_done && w + 4 < 3900) { res[w] = (174u << 16) | 4; res[w + 1] = md_q.pace_bytes; res[w + 2] = md_q.pace_n; res[w + 3] = md_q.stamp_cost; w += 4; }
            }
            for (uint32_t o = 0; o < 40 && o < n_ops && w + 4 < 3900; o++, w += 4) {
                uint32_t f0 = 0xffffffffu, l0 = 0; bool any = false;
                for (uint32_t k = 0; k < 5; k++) if (md_q.tf[k][o]) { any = true; if ((int32_t) (md_q.tf[k][o] - f0) < 0 || f0 == 0xffffffffu) f0 = md_q.tf[k][o]; if ((int32_t) (md_q.tl[k][o] - l0) > 0 || !l0) l0 = md_q.tl[k][o]; }
                res[w] = (162u << 16) | o; res[w + 1] = any ? f0 - md_q.t_ops[o] : 0; res[w + 2] = any ? l0 - md_q.t_ops[o] : 0; res[w + 3] = md_q.t_ope[o] - md_q.t_ops[o];
            }
            {   // OB records behind 's set: 185 op starts, 194 side-queue DMA by class, 191 dry by the causing consumer (diag.dect)
                const uint32_t no2 = md_trc.state == 2 ? 0 : (n_ops < 400 ? n_ops : 400);
                for (uint32_t o = 0; o < no2 && w + 4 < 3900; o += 3, w += 4) { res[w] = (185u << 16) | o; for (uint32_t j = 0; j < 3; j++) res[w + 1 + j] = o + j < no2 ? md_q.t_ops[o + j] - (uint32_t) md_q.t_begin_q : 0; }
                for (uint32_t c = 0; c < 32 && w + 4 < 3900; c++) { if (!md_q.h_side[c]) continue; res[w] = (194u << 16) | c; res[w + 1] = md_q.h_side[c]; res[w + 2] = md_q.h_side_cnt[c]; res[w + 3] = 0; w += 4; }
                for (uint32_t c = 0; c < 33 && w + 4 < 3900; c += 3, w += 4) { res[w] = (191u << 16) | c; for (uint32_t j = 0; j < 3; j++) res[w + 1 + j] = c + j < 33 ? md_q.h_own[c + j] : 0; }
            }
    return w;
}

// per-step PMU readout of the armed decode step and a declared stress pad (host env GGML_HEXAGON_MDL2=<grp>[,<skip>[,<padKiB>]]
// -> htp_opbatch_req.md_selfrun_rsv: bits 0..3 group (0 = off), 4..11 steps skipped before counting, 12..27 pad KiB). Diagnostic only: with the word 0
// nothing below runs (one load and compare per armed step). Counters are core-global (all hardware threads). Segments of one armed step: 0 ops (start ..
// before the host wait, includes the pad walk), 1 host wait, 2 match / arm / V / end-of-step cache clean, 3 response + return to the next step (reported
// with the following step). Events: V75 / V79 PRM PMU tables (same numbers on both).
static const uint16_t md_l2p_ev[3][8] = {
    { 0, 0, 0, 0, 0, 0, 0, 0 },
    { 0x7d, 0x8c, 0x8a, 0x77, 0x40, 0x42, 0x7c, 0x8b },          // L2_DU_READ_MISS, L2_DU_STORE_MISS, L2_CASTOUT, L2_IU_MISS, AXI_READ_REQUEST, AXI_WRITE_REQUEST, L2_DU_READ_ACCESS, L2_DU_STORE_ACCESS
    { 0x76, 0x11a, 0x124, 0x118, 0x2fa, 0x3f, 0x46, 0x7f },      // L2_IU_ACCESS, HVXLD_L2_MISS, HVXST_L2_MISS, HVXLD_L2, L2_CLEAN_CASTOUT, AXI_LINE128_READ, AXI_LINE128_WRITE, L2FETCH_MISS
};
static struct {
    uint32_t cfg, grp_on, n_seen;
    uint32_t s[4][8]; uint64_t ts[4];
    uint32_t d[4][8]; uint32_t dt[4];   // deltas of the last complete step (segment 3 = the gap before this step)
    bool     have3, have_d;
    uint8_t * pad; uint32_t pad_b;
    uint32_t nd0, ni0, dnd, dni; bool have0;   // agent descriptors / tile records issued between two armed-step starts
    bool     cold;   // this step started from an invalidated L2
} md_l2p;
// diagnostic only (cfg bits 24..27 = GGML_HEXAGON_MDL2 4th field): bit 24 per-op attribution (records 265/266), bit 25 cold step
// (every 4th counted step starts with a whole-L2 flush + invalidate and an I-cache invalidate of the text: its misses = the lines the step touches, header
// bit 30), bit 26 residency probe (records 267/268): before each counted step one 128 KiB window of a fixed region list is read line by line in a scrambled
// order and the latency of every load is classed (0: <= 60, 1: <= 150, 2: <= 600, 3: > 600 core cycles); a 128 KiB physically contiguous window has one
// line per L2 set (1 MiB, 8 ways, ESTIMATE), so the probe of one window does not evict its own lines. Window k of the run = step k.
// The region list: 0 text (first 2 MiB of the RX segment), 1 RW segment (.data / .bss), 2 unified block, 3 md_pf_state, 4 agent ring, 5 kq, 6 lq,
// 7 md_vs_state, 8 snapshot, 9 tensor table, 10 op batch copy, 11 prof descs, 12 runtab 0, 13 runtab 1, 14 kvsave, 15 ebuf, 16 rest of the RX segment.
#include <dlfcn.h>
#define MD_L2Z_NREG 17
static struct { bool init; uint8_t * base; uint32_t lo[MD_L2Z_NREG], len[MD_L2Z_NREG]; uint64_t (*pa64)(uint32_t); uint32_t (*pa32)(uint32_t); } md_l2z;
static uint32_t md_l2z_out[176], md_l2z_nout, md_l2z_reg_out;   // records of the last probe; region table pending (once)
static struct htp_context * md_l2z_ctx;
static inline uint64_t md_l2z_pa(uint32_t va) { return md_l2z.pa64 ? md_l2z.pa64(va) : md_l2z.pa32 ? (uint64_t) md_l2z.pa32(va) : 0; }
MD_HOTZ
static void md_l2z_init(struct htp_context * ctx) {
    md_l2z.init = true;
    md_l2z.pa64 = (uint64_t (*)(uint32_t)) dlsym(RTLD_DEFAULT, "qurt_lookup_physaddr_64");
    md_l2z.pa32 = (uint32_t (*)(uint32_t)) dlsym(RTLD_DEFAULT, "qurt_lookup_physaddr");
    if (*(const volatile uint32_t *) (uintptr_t) __ehdr_start == 0x464c457fu) md_l2z.base = (uint8_t *) __ehdr_start;
    memset(md_l2z.lo, 0, sizeof(md_l2z.lo)); memset(md_l2z.len, 0, sizeof(md_l2z.len));
    if (md_l2z.base) {
        const uint8_t * e = md_l2z.base; const uint32_t phoff = *(const uint32_t *) (e + 28); const uint32_t phn = *(const uint16_t *) (e + 44), phs = *(const uint16_t *) (e + 42);
        uint32_t nl = 0;
        for (uint32_t i = 0; i < phn && i < 8; i++) {
            const uint32_t * ph = (const uint32_t *) (e + phoff + i * phs);
            if (ph[0] != 1) continue;   // PT_LOAD
            const uint32_t lo = (uint32_t) (uintptr_t) md_l2z.base + ph[2], len = ph[5];
            if (nl == 0) { md_l2z.lo[0] = lo; md_l2z.len[0] = len < (2u << 20) ? len : (2u << 20); if (len > (2u << 20)) { md_l2z.lo[16] = lo + (2u << 20); md_l2z.len[16] = len - (2u << 20); } }
            else if (nl == 1) { md_l2z.lo[1] = lo; md_l2z.len[1] = len; }
            nl++;
        }
    }
    md_l2z.lo[2] = (uint32_t) (uintptr_t) ctx; md_l2z.len[2] = (uint32_t) ctx->footprint;
    if (ctx->pf) {
        md_l2z.lo[3] = (uint32_t) (uintptr_t) ctx->pf; md_l2z.len[3] = sizeof(*ctx->pf);
        md_l2z.lo[4] = (uint32_t) (uintptr_t) ctx->pf->aq; md_l2z.len[4] = (uint32_t) dma_queue_sizeof(MD_PF_TMAX);
        md_l2z.lo[5] = (uint32_t) (uintptr_t) ctx->pf->kq; md_l2z.len[5] = (uint32_t) dma_queue_sizeof(64);
        md_l2z.lo[6] = (uint32_t) (uintptr_t) ctx->pf->lq; md_l2z.len[6] = (uint32_t) dma_queue_sizeof(64);
    }
    const struct md_vs_state * sp = ctx->spec;
    if (sp) {
        md_l2z.lo[7] = (uint32_t) (uintptr_t) sp; md_l2z.len[7] = sizeof(*sp);
        md_l2z.lo[8] = (uint32_t) (uintptr_t) sp->snap; md_l2z.len[8] = MD_SPEC_SNAP;
        md_l2z.lo[9] = (uint32_t) (uintptr_t) sp->tens; md_l2z.len[9] = sp->cap_tens * sizeof(struct htp_tensor);
        md_l2z.lo[10] = (uint32_t) (uintptr_t) sp->ops; md_l2z.len[10] = sp->cap_ops * sizeof(struct htp_op_desc);
        md_l2z.lo[11] = (uint32_t) (uintptr_t) sp->pds; md_l2z.len[11] = sp->cap_ops * sizeof(struct htp_prof_desc);
        md_l2z.lo[12] = (uint32_t) (uintptr_t) sp->runtab[0]; md_l2z.len[12] = sp->cap_run * sizeof(struct htp_tensor);
        md_l2z.lo[13] = (uint32_t) (uintptr_t) sp->runtab[1]; md_l2z.len[13] = sp->cap_run * sizeof(struct htp_tensor);
        md_l2z.lo[14] = (uint32_t) (uintptr_t) sp->kvsave; md_l2z.len[14] = sp->kv_cap;
        md_l2z.lo[15] = (uint32_t) (uintptr_t) sp->ebuf; md_l2z.len[15] = sp->ebuf_cap;
    }
    for (int r = 0; r < MD_L2Z_NREG; r++) if (!md_l2z.lo[r]) md_l2z.len[r] = 0;
    md_l2z_reg_out = 1;
}
static void md_l2z_probe(uint32_t k) {   // window k of the region list
    if (!md_l2z.init && md_l2z_ctx) md_l2z_init(md_l2z_ctx);
    md_l2z_nout = 0;
    uint32_t r = 0, w = k;
    for (; r < MD_L2Z_NREG; r++) { const uint32_t nw = (md_l2z.len[r] + (128u << 10) - 1) >> 17; if (w < nw) break; w -= nw; }
    if (r >= MD_L2Z_NREG) return;
    const uint32_t lo = (md_l2z.lo[r] & ~127u) + (w << 17), hi = md_l2z.lo[r] + md_l2z.len[r];
    const uint32_t nl = hi > lo ? ((hi - lo + 127) >> 7 < 1024 ? (hi - lo + 127) >> 7 : 1024) : 0;
    uint32_t cls[64], pg[32], hist[8];
    memset(cls, 0, sizeof(cls)); memset(hist, 0, sizeof(hist));
    for (uint32_t p = 0; p < 32; p++) pg[p] = (uint32_t) (md_l2z_pa(lo + (p << 12)) >> 12);
    const bool chk = md_l2z.pa64 || md_l2z.pa32;
    uint32_t c0[8], c1[8]; hex_get_pmu(c0);
    for (uint32_t idx = 0; idx < 1024; idx++) {
        const uint32_t j = (idx * 389u) & 1023u;
        if (j >= nl) continue;
        if (chk && !pg[j >> 5]) { cls[j >> 4] |= 3u << ((j & 15) * 2); continue; }   // unmapped page: class 3
        const volatile uint32_t * q = (const volatile uint32_t *) (uintptr_t) (lo + (j << 7));
        uint64_t t0, t1;
        asm volatile("%0 = c15:14" : "=r"(t0));
        const uint32_t v = *q;
        asm volatile("%0 = c15:14" : "=r"(t1) : "r"(v));
        const uint32_t lat = (uint32_t) (t1 - t0);
        const uint32_t c = lat <= 60 ? 0u : lat <= 150 ? 1u : lat <= 600 ? 2u : 3u;
        cls[j >> 4] |= c << ((j & 15) * 2);
        hist[lat <= 30 ? 0 : lat <= 60 ? 1 : lat <= 100 ? 2 : lat <= 150 ? 3 : lat <= 250 ? 4 : lat <= 600 ? 5 : lat <= 2000 ? 6 : 7]++;
    }
    hex_get_pmu(c1);
    uint32_t * o = md_l2z_out, n = 0;
    o[n++] = k | (r << 16); o[n++] = lo; o[n++] = nl | ((c1[0] - c0[0]) << 16);
    for (uint32_t i = 0; i < 64; i++) o[n++] = cls[i];
    for (uint32_t i = 0; i < 32; i++) o[n++] = pg[i];
    for (uint32_t i = 0; i < 8; i++) o[n++] = hist[i];
    md_l2z_nout = n;   // 3 + 64 + 32 + 8 = 107 words
}
volatile uint32_t md_l2_diag_on; uint32_t md_fa_vt[64][2], md_fa_vt_n;   // L2F: FA operand placement (flash-attn-ops.c), reported in records 264
static inline uint32_t md_l2p_grp(void) { const uint32_t g = md_l2p.cfg & 15u; return g < 3 ? g : 0; }
MD_HOTZ
static void md_l2p_cfg(uint32_t cfg) {
    md_l2p.cfg = cfg;
    const uint32_t g = md_l2p_grp();
    md_l2_diag_on = g ? 1u : 0u;
    if (g && g != md_l2p.grp_on) {
        uint32_t evtcfg = 0, evtcfg1 = 0, pcfg = 0;
        for (uint32_t i = 0; i < 4; i++) { evtcfg |= (uint32_t) (md_l2p_ev[g][i] & 0xff) << (i * 8); evtcfg1 |= (uint32_t) (md_l2p_ev[g][i + 4] & 0xff) << (i * 8); }
        for (uint32_t i = 0; i < 8; i++) pcfg |= (uint32_t) ((md_l2p_ev[g][i] >> 8) & 3) << (i * 2);
        qurt_pmu_set(QURT_PMUCFG, pcfg); qurt_pmu_set(QURT_PMUEVTCFG, evtcfg); qurt_pmu_set(QURT_PMUEVTCFG1, evtcfg1); qurt_pmu_enable(1);
        md_l2p.grp_on = g; md_l2p.have3 = false; md_l2p.have_d = false;
    }
    const uint32_t pb = ((cfg >> 12) & 0xfffu) * 1024u;   // 12 bits (bits 24..27 are the flags)
    if (pb != md_l2p.pad_b) {
        free(md_l2p.pad); md_l2p.pad = pb ? (uint8_t *) memalign(4096, pb) : NULL; md_l2p.pad_b = md_l2p.pad ? pb : 0;
        if (md_l2p.pad) memset(md_l2p.pad, 0, pb);
    }
}
MD_HOTZ
static inline void md_l2p_at(uint32_t k, const struct md_pf_state * pf) {
    if (!md_l2p_grp()) return;
    if (k == 1 && md_l2op_on) { md_l2op_mark(MD_L2OP_N - 2); md_l2op_on = 0; }   // close the last op
    if (k == 0) {   // probe / cold step (in the gap segment, before the step's first counter read)
        const uint32_t fl = (md_l2p.cfg >> 24) & 15u, skip = (md_l2p.cfg >> 4) & 0xffu;
        const bool counting = md_l2p.n_seen >= skip;
        const uint32_t ci = md_l2p.n_seen - skip;
        md_l2p.cold = (fl & 2u) && counting && (ci & 3u) == 3u;
        if ((fl & 4u) && counting) md_l2z_probe(ci);
        if (md_l2p.cold) {
            qurt_mem_cache_clean((qurt_addr_t) 0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
            if (md_l2z.init && md_l2z.len[0]) qurt_mem_cache_clean((qurt_addr_t) md_l2z.lo[0], md_l2z.len[0], QURT_MEM_CACHE_INVALIDATE, QURT_MEM_ICACHE);
        }
        if ((fl & 6u) && !md_l2z.init && md_l2z_ctx) md_l2z_init(md_l2z_ctx);
    }
    hex_get_pmu(md_l2p.s[k]); md_l2p.ts[k] = HAP_perf_get_qtimer_count();
    if (k == 0) {
        if (((md_l2p.cfg >> 24) & 1u) && md_l2p.n_seen >= ((md_l2p.cfg >> 4) & 0xffu) && !md_l2p.cold) { md_l2op_rd(md_l2op_last); md_l2op_cur = MD_L2OP_N - 1; md_l2op_steps++; md_l2op_on = 1; }
        md_fa_vt_n = 0;   // L2F: the FA ops of this step
        if (pf) { const uint32_t nd = pf->n_desc, ni = pf->issued; md_l2p.dnd = md_l2p.have0 ? nd - md_l2p.nd0 : 0; md_l2p.dni = md_l2p.have0 ? ni - md_l2p.ni0 : 0; md_l2p.nd0 = nd; md_l2p.ni0 = ni; md_l2p.have0 = true; }
        if (md_l2p.have3) { for (int e = 0; e < 8; e++) md_l2p.d[3][e] = md_l2p.s[0][e] - md_l2p.s[3][e]; md_l2p.dt[3] = (uint32_t) (md_l2p.ts[0] - md_l2p.ts[3]); }
        else { memset(md_l2p.d[3], 0, sizeof(md_l2p.d[3])); md_l2p.dt[3] = 0; }
        if (md_l2p.pad_b) {   // stress arm: one load + store per 128-B line of the pad (main thread), i.e. a control working set inflated by pad_b
            volatile uint32_t * p = (volatile uint32_t *) md_l2p.pad;
            for (uint32_t i = 0, n = md_l2p.pad_b / 128u; i < n; i++) p[i * 32u] = p[i * 32u] + 1u;
        }
    }
    if (k == 3) {
        for (uint32_t g = 0; g < 3; g++) { for (int e = 0; e < 8; e++) md_l2p.d[g][e] = md_l2p.s[g + 1][e] - md_l2p.s[g][e]; md_l2p.dt[g] = (uint32_t) (md_l2p.ts[g + 1] - md_l2p.ts[g]); }
        md_l2p.have_d = md_l2p.have3;   // the gap segment is known only from the second armed step on
        md_l2p.have3 = true; md_l2p.n_seen++;
    }
}
static uint32_t md_l2p_res(uint32_t * res, uint32_t w, uint32_t lim) {   // records 262: | 0 header (step index, group | skip << 8 | valid << 31, pad KiB), | 1 + seg * 3 + r: 3 of the 9 values (8 counters, ticks) of segment seg
    if (!md_l2p_grp() || w + 56 >= lim) return w;
    res[w] = 262u << 16; res[w + 1] = md_l2p.n_seen; res[w + 2] = md_l2p_grp() | (((md_l2p.cfg >> 4) & 0xffu) << 8) | (md_l2p.have_d ? 0x80000000u : 0u) | (md_l2p.cold ? 0x40000000u : 0u) | (((md_l2p.cfg >> 24) & 15u) << 16); res[w + 3] = md_l2p.pad_b / 1024u; w += 4;
    for (uint32_t g = 0; g < 4; g++) for (uint32_t r = 0; r < 3; r++, w += 4) {
        res[w] = (262u << 16) | (1u + g * 3u + r);
        for (uint32_t j = 0; j < 3; j++) { const uint32_t i = r * 3 + j; res[w + 1 + j] = i < 8 ? md_l2p.d[g][i] : md_l2p.dt[g]; }
    }
    for (uint32_t i = 0; i < md_fa_vt_n && i < 40 && w + 8 < lim; i++, w += 4) { res[w] = (264u << 16) | i; res[w + 1] = md_fa_vt[i][0]; res[w + 2] = md_fa_vt[i][1]; res[w + 3] = 0; }   // L2F
    res[w] = (262u << 16) | 13u; res[w + 1] = md_l2p.dnd; res[w + 2] = md_l2p.dni; res[w + 3] = 0; w += 4;   // agent descriptors, tile records per step
    if (((md_l2p.cfg >> 24) & 1u) && md_l2op_steps) {   // per-op sums (cumulative over md_l2op_steps counted steps), 32 ops per response in rotation + the pre-op bucket
        static uint32_t ch = 0;
        uint32_t no = md_l2z_ctx && md_l2z_ctx->spec ? md_l2z_ctx->spec->n_ops : 0; if (no > MD_L2OP_N - 2) no = MD_L2OP_N - 2;
        const uint32_t nch = (no + 31) / 32 ? (no + 31) / 32 : 1, c0 = (ch++ % nch) * 32;
        for (uint32_t j = 0; j <= 32 && w + 12 < lim; j++) {
            const uint32_t op = j == 32 ? MD_L2OP_N - 1 : c0 + j;
            if (j < 32 && op >= no) continue;
            res[w] = (265u << 16) | (op & 0xffffu); res[w + 1] = md_l2op_steps; res[w + 2] = md_l2op_acc[op][0]; res[w + 3] = md_l2op_acc[op][1]; w += 4;
            res[w] = (266u << 16) | (op & 0xffffu); res[w + 1] = no; res[w + 2] = md_l2op_acc[op][2]; res[w + 3] = md_l2op_acc[op][3]; w += 4;
        }
    }
    if (md_l2z_reg_out && w + 4 * MD_L2Z_NREG + 4 < lim) {   // region table once (268: region, va, length, pa >> 12 of the first page)
        for (uint32_t r = 0; r < MD_L2Z_NREG; r++, w += 4) { res[w] = (268u << 16) | r; res[w + 1] = md_l2z.lo[r]; res[w + 2] = md_l2z.len[r]; res[w + 3] = md_l2z.lo[r] ? (uint32_t) (md_l2z_pa(md_l2z.lo[r]) >> 12) : 0; }
        md_l2z_reg_out = 0;
    }
    if (md_l2z_nout && w + 4 * ((md_l2z_nout + 2) / 3) + 4 < lim) {   // probe window (267 | i: 3 words each)
        for (uint32_t i = 0; i < md_l2z_nout; i += 3, w += 4) { res[w] = (267u << 16) | (i / 3); for (uint32_t j = 0; j < 3; j++) res[w + 1 + j] = i + j < md_l2z_nout ? md_l2z_out[i + j] : 0; }
        md_l2z_nout = 0;
    }
    return w;
}

MD_HOTZ
static void process_opbatch(struct htp_context * ctx, const struct htp_opbatch_req * req, const struct dspqueue_buffer * dbuf) {
    dspqueue_t queue = ctx->dsp_queue;
    int err;

    const uint32_t n_bufs = req->n_bufs;
    const uint32_t n_tens = req->n_tensors;
    const uint32_t n_ops  = req->n_ops;

    const uint32_t b_size = sizeof(struct htp_buf_desc)  * n_bufs;
    const uint32_t t_size = sizeof(struct htp_tensor)    * n_tens;
    const uint32_t o_size = sizeof(struct htp_op_desc)   * n_ops;
    const uint32_t p_size = sizeof(struct htp_prof_desc) * n_ops;
    const uint32_t tr_size = (HTP_MAX_NTHREADS + 1) * req->n_traces * sizeof(struct htp_trace_desc);

    if (dbuf->size < b_size + t_size + o_size + p_size + tr_size) {
        FARF(ERROR, "invalid opbatch memory block size %u (req %u)", dbuf->size, b_size + t_size + o_size + p_size + tr_size);
        return;
    }

    FARF(HIGH, "processing opbatch #%llu: n-bufs %u n-tensors %u n-ops %u n-traces %u : m-size %u b-size %u t-size %u o-size %u", (unsigned long long) req->seq,
            n_bufs, n_tens, n_ops, req->n_traces, dbuf->size, b_size, t_size, o_size);

    if (req->md_flags2 & HTP_MD2_DSPINV) {
        // memdec: the host sent the batch without INVALIDATE_RECIPIENT (a committed speculative step never reads it)
        qurt_mem_cache_clean((qurt_addr_t) dbuf->ptr, dbuf->size, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    }

    // Setup descriptor pointers
    uint8_t * m_ptr = dbuf->ptr;
    struct htp_buf_desc* bufs = (struct htp_buf_desc*)  m_ptr; m_ptr += b_size;
    struct htp_tensor*   tens = (struct htp_tensor*)    m_ptr; m_ptr += t_size;
    struct htp_op_desc*   ops = (struct htp_op_desc*)   m_ptr; m_ptr += o_size;
    struct htp_prof_desc* pds = (struct htp_prof_desc*) m_ptr;

    const uint64_t md_t_start = HAP_perf_get_qtimer_count();

    // memdec: reserved prefetch region at the top of VTCM (host subtracts the same amount from its budget)
    if (req->md_pwr != ctx->md_pwr_applied) md_pwr_apply(ctx, req->md_pwr);   // memdec F1 (MDPWR)
    if (req->md_selfrun_rsv != md_l2p.cfg) md_l2p_cfg(req->md_selfrun_rsv);
    ctx->md_f2 = req->md_f2;   // memdec F2
    // plan step.ord: the host sets SDACT + SDGAM (activation rows through L2 by HVX) for step.ord true / "l2act" and the tail bit ORD (HVX drain) for true / "drain"
    ctx->md_ring = req->md_ring;   // memdec
    ctx->md_tail = req->md_tail;   // memdec TAIL
    ctx->md_tail2 = req->md_tail2;   // MX: HTP_T2_*
    ctx->md_apoll = req->md_tail2_rsv;   // agent poll word
    md_relfence = (ctx->md_tail & HTP_TAIL_RELF) ? 1u : 0u;   // plan step.release_fence: syncht before every ring-cell release store
    md_pubfence = (ctx->md_tail & HTP_TAIL_PUBF) ? 1u : 0u;
    md_actchk = (ctx->md_tail & HTP_TAIL_ACTCHK) ? 1u : 0u;   // plan diag.act_check
    md_actchk_n = 0;
    md_ord = (ctx->md_tail & HTP_TAIL_ORD) ? 1u : 0u;   // plan step.ord
    md_ord_norel = (req->md_f2 & HTP_F2_ORDNOREL) ? 1u : 0u;
    md_ord_nohvx = (req->md_flags & HTP_MD_AGENTX) ? ctx->n_threads - 1 : 0xffffffffu;   // plan step.ord: work-queue index of the scalar agent (from the request: ctx->md_flags is assigned further down)
    md_trc_batch_begin(ctx, n_ops);   // debug trace mode (plan diag.trace)
    ctx->md_decode = req->md_ring_rsv & 1u;
    ctx->md_sd     = (req->md_ring_rsv >> 1) & 0x1fu;
    ctx->md_popt   = (req->md_ring_rsv >> 6) & 0x1fu;   // plan options (md_qtab.opt / md_arena_tab.opt)
    ctx->md_cwb    = ((req->md_ring_rsv >> 11) & 0xffu) << 12;   // vtcm.conv_wb
    ctx->md_grb    = ((req->md_ring_rsv >> 19) & 0x1ffu) << 12;  // vtcm.gdn_rec_buf
    ctx->md_islot  = req->md_qtab_rsv;   // vtcm.islot (Qwen3.5 armed step)
    ctx->md_sres   = req->md_sres;       // vtcm.static (Qwen3.5 resident static rows)
    ctx->md_dv     = (req->md_ring_rsv >> 28) & 0xfu;            // descriptor variant
    ctx->md_arena = req->md_tail_rsv & ~4095u; ctx->md_arena_cnt = req->md_tail_rsv & 1u; ctx->md_arena_carve = (req->md_tail_rsv >> 1) & 1u;   // plan vtcm.arena (bytes), diag.arena_count (bit 0), vtcm.arena_carve_only (bit 1)
    ctx->md_arena_wit = (req->md_tail_rsv >> 2) & 1u;   // diag.udma_witness (bit 2)
    ctx->md_gamma_stress = ctx->md_decode ? (req->md_tail_rsv >> 3) & 31u : 0u;   // diag.gamma_stress (bits 3-6 repeats, bit 7 = L2 arm), decode batches only
    ctx->md_dmaq = (req->md_tail_rsv >> 8) & 1u;   // diag.dmaq: the op-boundary queue-empty check also on the worker queues
    md_led_batch_begin(ctx, n_ops, (req->md_tail_rsv >> 9) & 1u);   // diag.ledger (bit 9), decode-sized batches only
    md_l2all = ((req->md_f2 & HTP_F2_L2ALL) && ctx->md_decode) ? 1u : 0u;   // step.ord l2all: decode batches only
    md_cap_on = 0; md_cap_lo = 0xffffffffu;
    if ((req->md_tail2 & HTP_T2_CAPOP) && ctx->md_decode && ++md_cap_nb == MD_CAP_STEP) md_cap_on = 1;   // TAIL CAPOP: this batch is the captured step
    { extern volatile uint32_t md_cur_ops, md_cur_fills; md_cur_ops = 0; md_cur_fills = 0; }
    memset(md_l2c, 0, sizeof(md_l2c)); md_dmpoll_or = 0; md_dmpoll_n = 0; md_vt_lo = (uint32_t) (uintptr_t) ctx->vtcm_base; md_vt_hi = md_vt_lo + (uint32_t) ctx->vtcm_size;
    ctx->md_idle = req->md_idle;   // memdec Q35IDLE
    ctx->md_rs_par = req->md_idle_rsv & 1u;   // memdec Q35IDLE (RSPP): parity chosen by the host
    { extern volatile unsigned int md_hmx_poll_count;   // Q35IDLE (HMXPOLL): the HMX worker spins this long before sleeping
      md_hmx_poll_count = (ctx->md_idle & HTP_IDLE_HMXPOLL) ? 400u : HMX_QUEUE_POLL_COUNT; }
    ctx->md_leaf = req->md_leaf;   // memdec
    ctx->md_inj  = req->md_leaf_rsv;
    md_tl.live = false;
    md_sd_on = (ctx->md_f2 & HTP_F2_SDCNT) != 0;   // smalldma
    ctx->md_flags = req->md_flags;
    ctx->md_qcap  = req->md_qcap & 0x3fffffffu;
    ctx->md_warm  = req->md_qcap >> 30;   // memdec
    ctx->md_flags2 = req->md_flags2;
    memcpy(ctx->md_kvl, req->md_kvl, sizeof(ctx->md_kvl));   // KVL
    memcpy(ctx->md_vbmask, req->md_vbmask, sizeof(ctx->md_vbmask)); ctx->md_vbcfg = req->md_vbcfg; ctx->md_vbrsv = req->md_vbrsv; hex_l2f_nosync = (req->md_vbcfg & 0x08000000u) ? 1u : 0u; memcpy(ctx->md_ebv, req->md_ebv, sizeof(ctx->md_ebv));
    ctx->md_plan_id = req->md_rsv;
    ctx->md_fask_blocks = req->md_rsv2;   // bits 0..7 FASK blocks, 8..9 T1D level
    {
        uint32_t r = req->md_pf_vtcm & ~4095u;
        // memdec: up to 3/4 of VTCM (was 1/2); (HTP_F2_BIGRING, decode batches of GGML_HEXAGON_MDPFDEC): up to 7/8
        if (r > ((ctx->md_ring & HTP_RING_BIG2) ? ctx->vtcm_size_total - 512 * 1024 : (ctx->md_f2 & HTP_F2_BIGRING) ? ctx->vtcm_size_total / 8 * 7 : ctx->vtcm_size_total / 4 * 3)) r = 0;   // BIG2
        ctx->vtcm_size = ctx->vtcm_size_total - r;
        ctx->pf_size   = r;
        ctx->pf_base   = r ? ctx->vtcm_base + ctx->vtcm_size : NULL;
        if (!r) ctx->md_flags &= ~HTP_MD_XPF;
    }

    struct profile_data batch_prof;
    profile_start(HTP_PROF_BASIC, &batch_prof);

    memset(ctx->trace, 0, sizeof(ctx->trace));
    if (ctx->profiler == HTP_PROF_TRACE) {
        struct htp_trace_desc * trace_events = (struct htp_trace_desc *) (m_ptr + p_size);
        for (int t = 0; t <= HTP_MAX_NTHREADS; t++) {
            ctx->trace[t].events     = &trace_events[t * req->n_traces];
            ctx->trace[t].max_events = req->n_traces;
        }
    }

    // Clean cache at the start of the batch
    htp_trace_event_start(&ctx->trace[0], HTP_TRACE_EVT_L2FLUSH, 0);
    const bool l2_keep = md_l2_warm && md_ss.live && md_ss.bound && ctx->md_decode && ctx->md_plan_id != 0 && md_ss.bound_id == ctx->md_plan_id && (ctx->md_tail & HTP_TAIL_STEPX) &&
                         (ctx->md_tail2 & HTP_T2_L2KEEP);   // plan step.l2_keep: the host flagged the inputs it rewrites (MD_IN); without the plan field: full flush
    if (!l2_keep) {
        qurt_mem_cache_clean((qurt_addr_t) 0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
    }   // else: continued decode step, the L2 was left clean and warm; the host-written inputs are invalidated by range once the tensor table is resolved (below)
    md_l2_warm = false;
    hex_l2fetch_block(ctx, ctx->footprint);
    memset(ctx->dirty_ranges, 0, sizeof(ctx->dirty_ranges)); ctx->dirty_hi = 0;
    htp_trace_event_stop(&ctx->trace[0], HTP_TRACE_EVT_L2FLUSH, 0);
    const bool md_pq = (req->md_flags2 & HTP_MD2_DECT) != 0;   // MDDECT split of the batch prologue (before the step bind): stamps only, no behaviour
    uint64_t md_pt[5] = { 0 };
    if (md_pq) md_pt[0] = HAP_perf_get_qtimer_count();

    htp_trace_event_start(&ctx->trace[0], HTP_TRACE_EVT_BUFF, 0);
    prep_op_bufs(ctx, bufs, n_bufs);
    htp_trace_event_stop(&ctx->trace[0], HTP_TRACE_EVT_BUFF, 0);
    if (md_pq) md_pt[1] = HAP_perf_get_qtimer_count();
    {   // (plan stream.table): the step table the plan names, in the batch buffer with fd md_qtab_fd (loaded and verified once per fingerprint)
        extern uint32_t md_q_load_blob(const uint8_t * b, uint32_t bytes, uint32_t fp_req);
        extern void md_q_set_table(const struct md_qtab * T);
        extern const struct md_qtab * md_q_file_table(void);
        md_q_set_table(NULL);
        ctx->md_qtab_err = 0;
        if (req->md_qtab_fp) {
            const struct htp_buf_desc * tb = NULL;
            for (uint32_t i = 0; i < n_bufs; i++) if (bufs[i].fd == req->md_qtab_fd) { tb = &bufs[i]; break; }
            const uint32_t e = !tb ? 9u : tb->size < req->md_qtab_bytes ? 10u : md_q_load_blob((const uint8_t *) (uintptr_t) tb->base, req->md_qtab_bytes, req->md_qtab_fp);
            if (e) ctx->md_qtab_err = e; else md_q_set_table(md_q_file_table());
        }
        ctx->md_qtab_req = req->md_qtab_fp;
    }
    {   // (plan qwen35.kv_tiled): the KV cache buffer and its tile-layout shadow (same size), both batch buffers found by fd
        ctx->md_kvt_cbase = ctx->md_kvt_cend = 0; ctx->md_kvt_delta = 0; ctx->md_kvt_err = 0; ctx->md_kvt_epoch = req->md_kvt_epoch;
        if (req->md_kvt_fd) {
            const struct htp_buf_desc * sb = NULL, * cb = NULL;
            for (uint32_t i = 0; i < n_bufs; i++) { if (bufs[i].fd == req->md_kvt_fd) sb = &bufs[i]; if (bufs[i].fd == req->md_kvt_cfd) cb = &bufs[i]; }
            if (!sb || !cb) ctx->md_kvt_err = !sb ? 1u : 2u;
            else if (sb->size != cb->size) ctx->md_kvt_err = 3u;
            else { ctx->md_kvt_cbase = cb->base; ctx->md_kvt_cend = cb->base + cb->size; ctx->md_kvt_delta = (int64_t) sb->base - (int64_t) cb->base; }
        }
    }

    htp_trace_event_start(&ctx->trace[0], HTP_TRACE_EVT_MD_TENS, 0);
    md_arena_pre(ctx, req, tens, n_tens, ops, n_ops);   // before prep (offsets), the bind failure is reported by md_arena_bind
    const uint64_t md_pt_ar = md_pq ? HAP_perf_get_qtimer_count() : 0;   // split of 'tensors' (arena pre | prep)
    prep_tensors(ctx, bufs, tens, n_tens);
    if (l2_keep) {   // the graph inputs the host rewrote since the previous step (flag HTP_TENSOR_MD_IN, set by the host for plans with stream.sched); the L2 holds everything else of the previous step
        uint32_t n_in = 0;
        for (uint32_t i = 0; i < n_tens; i++) if (tens[i].flags & HTP_TENSOR_MD_IN) { qurt_mem_cache_clean((qurt_addr_t) (uintptr_t) tens[i].data, tens[i].size, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE); n_in++; }
        if (!n_in) md_ss_fail(ctx, 23, n_tens, 0);   // a continued step without flagged inputs: the host did not describe what it writes (error with a reason, no silent stale read)
    }
    htp_trace_event_stop(&ctx->trace[0], HTP_TRACE_EVT_MD_TENS, 0);
    if (md_pq) md_pt[2] = HAP_perf_get_qtimer_count();
    if (ctx->md_flags & HTP_MD_OPPF) {
        hex_l2fetch_block(ops, o_size);   // memdec: op descriptors are read one by one later (L2 was invalidated)
    }

    struct htp_ops_context *octx = &ctx->octx;
    memset(octx, 0, sizeof(*octx));
    octx->n_threads     = ctx->n_threads;
    octx->n_threads_div = ctx->n_threads_div;
    octx->ctx           = ctx;

    mdev_group_init(ctx, req);

    htp_trace_event_start(&ctx->trace[0], HTP_TRACE_EVT_MD_WAKE, 0);
    work_queue_wakeup(ctx->work_queue);
    if (ctx->hmx_queue && !ctx->md_hmx_awake) {
        hmx_queue_wakeup(ctx->hmx_queue);
        ctx->md_hmx_awake = true;   // memdec F3
    }
    md_f2_l2w(ctx);   // memdec F2
    htp_trace_event_stop(&ctx->trace[0], HTP_TRACE_EVT_MD_WAKE, 0);
    if (md_pq) md_pt[3] = HAP_perf_get_qtimer_count();
    md_spin_yield = (ctx->md_vbcfg & 0x00200000u) ? 1u : 0u;   // MDSPINYIELD
    md_ag_fast_on = (ctx->md_vbcfg & 0x10u) ? 1u : 0u;   // (MDAGFAST)
    md_wait_dmpoll = (ctx->md_vbcfg & 0x00100000u) ? 1u : 0u;   // MDWAITDMPOLL
    md_wait_np = (ctx->md_ebv[2] == 0 && !(ctx->md_vbrsv >> 16)) ? ((ctx->md_ebv[3] >> 16) & 3u) : 0u;   // (MDWAITNP): bits 16-17 of md_ebv[3] outside the bench / replay modes
    md_wq_old = (ctx->md_vbcfg & 0x00080000u) ? 1u : 0u;   // MDWQOLD
    md_diag_res = NULL;
    if ((ctx->md_vbcfg & 0x10000000u) && dbuf->size >= b_size + t_size + o_size + p_size + tr_size + HTP_MD_RES_WORDS * sizeof(uint32_t)) {   // MDHANGMARK: thread diagnostics table (cleared)
        volatile uint32_t * dg = (volatile uint32_t *) ((uint8_t *) pds + p_size + tr_size) + (HTP_MD_RES_WORDS - 1500);
        for (uint32_t i = 0; i < 128; i++) dg[i] = 0;
        for (uint32_t sl = 11; sl < 15; sl++) for (uint32_t w = 0; w < 8; w++) dg[sl * 8 + w] = md_diag_keep[sl][w];   // last commit/arm/miss survive the per-batch clear
        dg[120] = (uint32_t) (uintptr_t) ctx->vtcm_base; dg[121] = (uint32_t) ctx->vtcm_size; dg[122] = (uint32_t) (uintptr_t) work_queue_run;
        qurt_mem_cache_clean((qurt_addr_t) dg, 128 * 4, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
        md_diag_res = dg;
    }

    if ((((ctx->md_flags & (HTP_MD_BENCH | HTP_MD_KBENCH)) && !ctx->md_bench_done) ||
         ((ctx->md_fask_blocks & HTP_MD3_MAP) && !ctx->md_map_done)) &&   // memdec: startup map
        dbuf->size >= b_size + t_size + o_size + p_size + tr_size + HTP_MD_RES_WORDS * sizeof(uint32_t)) {
        if (ctx->md_flags & (HTP_MD_BENCH | HTP_MD_KBENCH)) { if (!(ctx->md_vbcfg & 0x20000) || ++ctx->md_eb_runs >= (((ctx->md_vbcfg >> 26) & 15u) ? ((ctx->md_vbcfg >> 26) & 15u) : 1u)) ctx->md_bench_done = true; }   // MDEBOUND: one bench per batch of the first graph (MDEBBATCHES)
        ctx->md_eb_batch = ctx->md_eb_runs;
        uint32_t * res = (uint32_t *) ((uint8_t *) pds + p_size + tr_size);
        {
            // memdec: the buffer holding most weight-tensor bytes of this batch (map / stream bench target)
            uint64_t wb[64] = { 0 };
            for (uint32_t i = 0; i < n_tens; i++) if ((tens[i].flags & HTP_TENSOR_WEIGHT) && tens[i].bi < 64) wb[tens[i].bi] += tens[i].size;
            ctx->md_wbuf = -1;
            ctx->md_wbmask = 0;
            for (uint32_t b = 0; b < n_bufs && b < 64; b++) if (wb[b]) ctx->md_wbmask |= 1ull << b;
            for (uint32_t b = 0; b < n_bufs && b < 64; b++) if (wb[b] && (ctx->md_wbuf < 0 || wb[b] > wb[ctx->md_wbuf])) ctx->md_wbuf = (int32_t) b;
        }
        ctx->md_eb_ops = ops; ctx->md_eb_tens = tens; ctx->md_eb_nops = n_ops; ctx->md_eb_ntens = n_tens;   // MDEBOUND
        md_bench_run(ctx, bufs, n_bufs, res, HTP_MD_RES_WORDS);
    }

    if (ctx->md_flags & HTP_MD_XPF) {
        htp_trace_event_start(&ctx->trace[0], HTP_TRACE_EVT_MD_PLAN, 0);
        if (md_pq) md_pt[4] = HAP_perf_get_qtimer_count();
        md_pf_init(ctx);
        md_pf_batch_begin(ctx, ops, n_ops, tens);
        htp_trace_event_stop(&ctx->trace[0], HTP_TRACE_EVT_MD_PLAN, 0);
    } else if (ctx->pf) {
        // (fix A): a non-decode batch (reserve 0: whole VTCM, stock path) of a prefetch session. md_pf_batch_begin releases a
        // continued stream explicitly (its ring is now op area) and clears the plan state; it returns before any plan work (XPF is off)
        md_pf_batch_begin(ctx, ops, n_ops, tens);
    }

    octx->status  = HTP_STATUS_OK;
    octx->md_tens = tens;
    md_arena_bind(ctx, tens);   // after the reserve layout (arena area); a failure ends the batch through pf->err
    const bool md_arena_dead = md_arena_failed() && (!ctx->pf || !(ctx->md_tail & HTP_TAIL_STEP));   // no step engine to stop on pf->err: the batch does not run
    // memdec: the lm_head consumers track the greedy token (excluded rows = host -inf biases)
    ctx->md_amax_valid = false;
    ctx->md_amax_op    = ((ctx->md_tail & HTP_TAIL_VARM) && n_ops >= 3 && ops[n_ops - 1].opcode == HTP_OP_MUL_MAT) ? (int32_t) (n_ops - 1) : -1;
    ctx->md_amax_nban  = req->md_n_ban < HTP_MD_MAX_BAN ? req->md_n_ban : HTP_MD_MAX_BAN;
    ctx->md_amax_ban   = NULL;
    if (ctx->md_amax_op >= 0 && md_vs_state_get(ctx)) {
        memcpy(ctx->spec->ban, req->md_ban, sizeof(ctx->spec->ban));
        ctx->md_amax_ban = ctx->spec->ban;
    } else {
        ctx->md_amax_op = -1;
        ctx->md_amax_nban = 0;
    }
    struct md_loop md_l;
    md_loop_init(ctx, tens, ops, n_ops, &md_l);
    const bool md_dect = md_l.dect;
    uint64_t md_t_loop0 = 0, md_t_ops = 0;
    if (md_dect) md_t_loop0 = HAP_perf_get_qtimer_count();
    MD_TE(TE_LOOP0, 0, 0);
    if (!md_dect && (ctx->md_tail & HTP_TAIL_HKC)) { memset(md_q.hk_c, 0, sizeof(md_q.hk_c)); memset(md_q.hk_s, 0, sizeof(md_q.hk_s)); memset(md_q.hk_d, 0, sizeof(md_q.hk_d)); }   // hook-cost mode without MDDECT: the counters of one batch
    if (md_dect) { memset(md_q.w_next, 0, sizeof(md_q.w_next)); memset(md_q.cv_s, 0, sizeof(md_q.cv_s)); memset(md_q.w_call, 0, sizeof(md_q.w_call)); memset(md_q.w_ntile, 0, sizeof(md_q.w_ntile)); memset(md_q.tf, 0, sizeof(md_q.tf)); memset(md_q.tl, 0, sizeof(md_q.tl)); memset(md_q.pb, 0, sizeof(md_q.pb)); memset(md_q.hk_c, 0, sizeof(md_q.hk_c)); memset(md_q.hk_s, 0, sizeof(md_q.hk_s)); memset(md_q.hk_d, 0, sizeof(md_q.hk_d)); memset(md_q.fa_t, 0, sizeof(md_q.fa_t)); memset(md_q.cvop, 0, sizeof(md_q.cvop)); memset(md_q.post_t, 0, sizeof(md_q.post_t)); memset(md_q.cv_c, 0, sizeof(md_q.cv_c)); memset(md_q.cv_a, 0, sizeof(md_q.cv_a)); memset(md_q.cv_b, 0, sizeof(md_q.cv_b)); memset(md_q.cv_n, 0, sizeof(md_q.cv_n)); }
    if (md_dect) { memset(md_ot_s, 0, sizeof(md_ot_s)); memset(md_ot_e, 0, sizeof(md_ot_e)); }
    if (md_pwr_fail) { md_rsp_fail = md_pwr_fail; if (ctx->pf) md_pf_fail(ctx->pf, md_pwr_fail & 0xffffu, md_pwr_fail >> 16); htp_ops_context_set_status(octx, HTP_STATUS_INTERNAL_ERR); }   // a rejected requested power vote ends the batch with its code 170
    else if (md_arena_dead) { FARF(ERROR, "memdec arena: bind failed (reason %u) without stream state: batch not run", md_arena_failed()); md_rsp_fail = 0xa0000000u | (md_arena_failed() & 0xffu) | ((ctx->md_flags & HTP_MD_XPF) ? 0x100u : 0u) | ((ctx->md_flags & HTP_MD_XPF_DED) ? 0x200u : 0u) | ((ctx->md_tail & HTP_TAIL_STEP) ? 0x400u : 0u) | (ctx->pf ? 0x800u : 0u) | (((uint32_t) (ctx->pf_size >> 12) & 0xfffu) << 12) | (ctx->md_decode ? 0x01000000u : 0u) /* batch state in the word */; htp_ops_context_set_status(octx, HTP_STATUS_INTERNAL_ERR); }
    else md_run_ops(ctx, bufs, n_bufs, tens, ops, n_ops, pds, 0, n_ops, &md_l);
    md_tailq_settle(ctx);   // (host step): the logits UDMA completes before the batch end (md_sr_cur_end, the response)
    if (__builtin_expect(md_dm_err != 0, 0)) { const uint32_t e = md_dm_err; md_dm_err = 0; if (ctx->pf) md_pf_fail(ctx->pf, 127, e); else htp_ops_context_set_status(octx, HTP_STATUS_INTERNAL_ERR); FARF(ERROR, "memdec: DMA engine error state 0x%x (dmpoll)", e); }   // dmpoll status
    md_arena_end(ctx, tens);   // (the table leaves the batch with its DDR addresses)
    { extern void md_sr_cur_end(struct htp_context * ctx); md_sr_cur_end(ctx); }   // after md_arena_end: the read-backs land in the dead arena by real DMA (no arena copy rule)
    const uint64_t md_t_dec = md_l.t_dec;
    if (md_dect) md_t_ops = HAP_perf_get_qtimer_count();
    MD_TE(TE_OPS_END, 0, 0);
    // may this batch be followed by an armed step (plan step.varm)?
    const bool md_may_arm = (ctx->md_tail & HTP_TAIL_VARM) && !(req->md_flags2 & HTP_MD2_NOARM) && req->n_traces == 0 && ctx->mdev.count <= 1;
    bool md_pf_failed = false;   // the failure record (md_pf_report) must not be overwritten by the statistics records below
    if (ctx->pf) {
        // stream engine (no step table): a batch that may arm its next step hands the agent's stream over (stream.xcont with step.varm)
        // the agent keeps issuing the next step's first tiles while the response goes out; kept only if the next step is armed (else drained below)
        if (md_may_arm && ctx->pf->cont && !md_ss.live && octx->status == HTP_STATUS_OK) md_pf_batch_end_cont(ctx);
        else md_pf_batch_end(ctx);
        if (atomic_load(&ctx->pf->err)) {
            md_pf_failed = true;
            md_rsp_fail = (uint32_t) atomic_load(&ctx->pf->err) | ((atomic_load(&md_ss.abort_site) & 0xffffu) << 16);
            htp_ops_context_set_status(octx, HTP_STATUS_INTERNAL_ERR);
            if (dbuf->size >= b_size + t_size + o_size + p_size + tr_size + HTP_MD_RES_WORDS * sizeof(uint32_t)) {
                md_pf_report(ctx, (uint32_t *) ((uint8_t *) pds + p_size + tr_size), HTP_MD_RES_WORDS);
            }
            atomic_store(&ctx->pf->err, 0);
        }
    }
    MD_TE(TE_POST_A, 0, 0);

    const uint64_t md_t_pe = md_dect ? HAP_perf_get_qtimer_count() : 0;   // MDDECT: after md_pf_batch_end (post window split)
    MD_TE(TE_POST_A, 0, 0);
    // memdec: greedy token of this step + inputs of the next one, before the outputs are flushed
    bool md_armed = false;
    if (md_may_arm && octx->status == HTP_STATUS_OK && !md_dr_due(ctx)) {   // MDFAILINJ=6: the batch that runs the drift replay does not arm the next step (the replay releases the stream)
        if ((ctx->md_tail & HTP_TAIL_LSLOT) && md_vs_state_get(ctx)) {   // the armed step writes its logits behind the result words of THIS batch's buffer (page aligned)
            const uint32_t pbl = hex_align_up(b_size + t_size + o_size + p_size + tr_size + HTP_MD_RES_WORDS * sizeof(uint32_t), 4096);
            ctx->spec->lbuf = NULL; ctx->spec->lbytes = 0;
            if (dbuf->size > pbl && !((uintptr_t) dbuf->ptr & 127)) { ctx->spec->lbuf = (uint8_t *) dbuf->ptr + pbl; ctx->spec->lbytes = dbuf->size - pbl; ctx->spec->lseq = (uint32_t) req->seq; }
        }
        md_armed = md_vs_arm(ctx, req, bufs, tens, ops, false);
    }
    if ((ctx->md_tail & HTP_TAIL_VPROTO) && n_ops && dbuf->size >= b_size + t_size + o_size + p_size + tr_size + HTP_MD_RES_WORDS * sizeof(uint32_t)) {
        const struct htp_op_desc * lo = &ops[n_ops - 1];
        md_v_commit(ctx, (volatile uint32_t *) ((uint8_t *) pds + p_size + tr_size), lo->dst[0] != 0xffff ? &tens[lo->dst[0]] : NULL, req->seq, HTP_MD_LSLOT_NONE);
    }
    // HTP_F2_DEFERPW again (deleted with the old speculation): an armed step follows at once, so the main thread does not wait for the agent's pause
    // acknowledgement (ring full or both steps issued) and the workers stay awake: the agent keeps filling the ring while the response goes out; the armed step takes
    // the acknowledgement at its start (FASTACK asks for it at the next hook call). md_se_awake: the workers were left awake by a deferred tail.
    const bool md_defer = md_armed && (ctx->md_f2 & HTP_F2_DEFERPW) && ctx->pf && ctx->pf->pause_wait && !md_ss.live;
    if (ctx->pf && ctx->pf->pause_wait && !md_defer) md_pf_pause_wait(ctx);              // the agent acknowledged the pause (ring full or both steps issued)
    if (ctx->pf && ctx->pf->handover && !md_armed) md_pf_cont_drain(ctx);                // no armed next step: its prefetched tiles are dropped
    md_se_awake = md_defer;
    if (md_ss.live && md_ss.bound && !md_armed && (ctx->md_inj & 0xffu) == 4 && ((ctx->md_inj >> 8) & 0xffffu) == md_ss.nrel && octx->status == HTP_STATUS_OK) md_ss_stream_replay(ctx);   // declared diagnostic (MDFAILINJ=4:<step>)
    if (md_ss.live && md_ss.bound && !md_armed && md_dr_due(ctx) && octx->status == HTP_STATUS_OK) { md_dr_done = true; md_ss_drift_replay(ctx); }   // declared diagnostic (MDFAILINJ=6:<step>, 2): once, at the first unarmed batch from <step> on
    if (ctx->hmx_queue && !(md_defer && (ctx->md_f2 & HTP_F2_HMXKEEP))) {
        hmx_queue_suspend(ctx->hmx_queue);
        hmx_queue_flush(ctx->hmx_queue);
        ctx->md_hmx_awake = false;
    }
    if (!md_defer) work_queue_suspend(ctx->work_queue);

    // Flush remaining dirty tensors at the end of the batch
    htp_trace_event_start(&ctx->trace[0], HTP_TRACE_EVT_L2FLUSH, 0);
    if ((md_l2_may_keep(ctx) || md_l2_may_keep_se(ctx)) && octx->status == HTP_STATUS_OK) {
        qurt_mem_cache_clean((qurt_addr_t) 0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);
        md_l2_warm = true;
    } else if (md_l2_may_keep_code(ctx) && octx->status == HTP_STATUS_OK) {   // (step.l2_end ranges)
        md_l2_code_end(ctx, tens, n_tens, (n_ops && ops[n_ops - 1].dst[0] != 0xffff) ? &tens[ops[n_ops - 1].dst[0]] : NULL);
        md_l2_warm = false;
    } else {
        qurt_mem_cache_clean((qurt_addr_t) 0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
        md_l2_warm = false;
    }
    htp_trace_event_stop(&ctx->trace[0], HTP_TRACE_EVT_L2FLUSH, 0);

    htp_mdev_group_barrier(octx);

    profile_stop(HTP_PROF_BASIC, &batch_prof);

    struct htp_opbatch_rsp rsp;
    memset(&rsp, 0, sizeof(rsp));
    rsp.seq          = req->seq;
    { extern volatile uint32_t md_cur_ops, md_cur_fills; if (md_cur_ops != md_cur_fills) md_ss_fail(ctx, 37, md_cur_ops, md_cur_fills); }   /* 7a: every FACUR FA op zero-filled its current cell */
    if (md_diag_res && md_cap_on && md_cap_lo != 0xffffffffu) { volatile uint32_t * c = md_diag_res - 999; c[0] = 0x43415030u; c[1] = md_cap_n; c[2] = md_cap_lo; c[3] = md_cap_hi; for (uint32_t k = 0; k < md_cap_n; k++) for (uint32_t w = 0; w < 18; w++) c[8 + k * 18 + w] = md_cap_rec[k][w]; for (uint32_t w = 0; w < 256; w++) c[440 + w] = md_cap_raw[w]; qurt_mem_cache_clean((qurt_addr_t) c, 700 * 4, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE); }   // TAIL CAPOP: records to the host
    md_l2c[30] = md_dmpoll_or; md_l2c[31] = md_dmpoll_n;   /* 2.9 */
    if (md_diag_res) { volatile uint32_t * c = md_diag_res + 140; for (uint32_t i = 0; i < 64; i++) c[i] = md_l2c[i]; qurt_mem_cache_clean((qurt_addr_t) c, 256, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE); }   // l2all census to the host (res WORDS-1360 ..)
    md_diag_res = NULL;   // MDHANGMARK diagnostics: the batch buffer goes back to the host
    rsp.status       = octx->status;
    rsp.n_bufs       = n_bufs;
    rsp.n_tensors    = n_tens;
    rsp.n_ops        = n_ops;
    rsp.usecs        = batch_prof.usecs;
    rsp.cycles_start = batch_prof.cycles_start;
    rsp.cycles_stop  = batch_prof.cycles_stop;
    rsp.md_armed_rsp      = md_armed ? 1 : 0;
    rsp.md_vs_rsv         = md_rsp_fail; md_rsp_fail = 0;

    if (ctx->profiler == HTP_PROF_TRACE) {
        for (int t = 0; t <= HTP_MAX_NTHREADS; t++) {
            rsp.n_traces[t] = ctx->trace[t].count;
        }
    }

    if ((ctx->md_flags2 & HTP_MD2_FADBG) && req->md_flags && dbuf->size >= b_size + t_size + o_size + p_size + tr_size + HTP_MD_RES_WORDS * sizeof(uint32_t)) {
        extern atomic_uint md_fa_dbg[8];
        uint32_t * res = (uint32_t *) ((uint8_t *) pds + p_size + tr_size);
        res[0] = 8; res[1] = (77u << 16) | 0; res[2] = atomic_load(&md_fa_dbg[0]); res[3] = atomic_load(&md_fa_dbg[1]); res[4] = atomic_load(&md_fa_dbg[4]);
        res[5] = (78u << 16) | 0; res[6] = atomic_load(&md_fa_dbg[2]); res[7] = atomic_load(&md_fa_dbg[3]); res[8] = atomic_load(&md_fa_dbg[5]);
        res[9] = (79u << 16) | 0; res[10] = atomic_load(&md_fa_dbg[6]); res[11] = atomic_load(&md_fa_dbg[7]); res[12] = 0;
        extern atomic_uint md_kvl_pv_dbg[4];
        res[13] = (80u << 16) | 0; res[14] = atomic_load(&md_kvl_pv_dbg[0]); res[15] = atomic_load(&md_kvl_pv_dbg[1]); res[16] = atomic_load(&md_kvl_pv_dbg[2]);   // KVL PV: calls compared, accumulators that differ from the default body bitwise, bits of the largest |diff|
        res[0] = 16;
        for (int i = 0; i < 8; i++) atomic_store(&md_fa_dbg[i], 0);
        for (int i = 0; i < 4; i++) atomic_store(&md_kvl_pv_dbg[i], 0);
    }
    if ((req->md_flags || (req->md_flags2 & HTP_MD2_DECT)) && dbuf->size >= b_size + t_size + o_size + p_size + tr_size + HTP_MD_RES_WORDS * sizeof(uint32_t)) {
        // memdec: qtimer stamps (DECT also with all other memdec flags off) (same 19.2 MHz counter as the host's cntvct) for the host round-trip breakdown
        uint32_t * res = (uint32_t *) ((uint8_t *) pds + p_size + tr_size);
        const uint64_t md_t_end = HAP_perf_get_qtimer_count();
        MD_TE(TE_END, 0, 0);
        md_trc_batch_end(ctx->pf != NULL);
        md_led_batch_end();
        if (md_dect) { md_q.post_t[0] = (uint32_t) (md_t_pe - md_t_ops); md_q.post_t[1] = (uint32_t) (md_t_end - md_t_pe); }
        if ((ctx->md_tail & HTP_TAIL_STEPX) && ctx->pf && !md_pf_failed && !atomic_load(&ctx->pf->err)) {   // continued stream statistics (record 132): step index since the fresh start, continued steps, fresh starts, explicit releases
            res[0] = 4; res[1] = (132u << 16) | (md_ss.nrel & 0xffff); res[2] = md_ss.n_cont; res[3] = md_ss.n_fresh; res[4] = md_ss.n_drop;
            if ((ctx->md_tail & HTP_TAIL_VARM) && ctx->spec) { res[0] = 8; res[5] = (133u << 16); res[6] = ctx->spec->n_commit; res[7] = ctx->spec->n_miss; res[8] = ctx->spec->reason | (ctx->spec->cls_ok ? 0u : 0x80000000u) | (ctx->spec->cls_fail << 16); }   // armed steps: committed (resolved hits), misses, arm failures
        }
        if (md_dect && md_ss.q && !md_pf_failed && md_ss.run == false && !atomic_load(&md_ss.abort_site)) res[0] = md_q_dect_append(ctx, res, res[0] + 1, n_ops) - 1;   // Qwen3.5 MDDECT records (md_q_dect_append), behind 132 / 133 (they were skipped whenever 133 was present)
        if (ctx->md_arena_cnt) res[0] = md_arena_report(ctx, res, res[0] + 1, 3900) - 1;   // records 176 / 177
        res[0] = md_led_dump(res, res[0] + 1, 3900) - 1;   // byte ledger records 186-188 (diag.ledger; nothing unless the tables are frozen)
        if (md_dect && !md_ss.q && md_ss.bound && n_ops >= 12 && n_ops <= 400) {   /* md_ss.run is already false here; bound = the step engine ran this plan (t_op stamps are valid) */   // record 154: end time (ticks after the begin of the step) of the last 12 ops of the batch, 3 per record, the low half of the first word = index of the first op
            uint32_t w = res[0] + 1;
            for (uint32_t o = n_ops - 12; o < n_ops && w + 3 < 3900; o += 3, w += 4) { res[w] = (214u << 16) | o; for (uint32_t j = 0; j < 3; j++) res[w + 1 + j] = md_ss.t_op[o + j]; }
            res[0] = w - 1;
        }
        if (md_sr_n) { uint32_t w = res[0] + 1; for (uint32_t k = 0; k < md_sr_n * 4 && w + k < 3900; k++) res[w + k] = md_sr_res[k]; res[0] = w + md_sr_n * 4 - 1; md_sr_n = 0; }   // step replay records (150 + mode)
        if (md_dect && !md_ss.q && md_ss.n_hook && !atomic_load(&md_ss.abort_site) && md_trc.state != 2) {   // (MDDECT): op START (185) and END (189) of every op of the step, us after the begin of the step (qtimer ticks), 3 per record; not while a trace is dumped (its chunks need the words)
            uint32_t w = res[0] + 1; const uint32_t no = n_ops < 400 ? n_ops : 400;
            for (uint32_t o = 0; o < no && w + 4 < 3900; o += 3, w += 4) { res[w] = (185u << 16) | o; for (uint32_t j = 0; j < 3; j++) res[w + 1 + j] = o + j < no && o + j < 400 ? md_ot_s[o + j] : 0; }
            for (uint32_t o = 0; o < no && w + 4 < 3900; o += 3, w += 4) { res[w] = (189u << 16) | o; for (uint32_t j = 0; j < 3; j++) res[w + 1 + j] = o + j < no && o + j < 400 ? md_ot_e[o + j] : 0; }
            // (MDDECT), the non-armed step path: the agent-hook records of the armed path (137 stream completion per planned op, 138 time by descriptors in flight
            // 142-144 nearly-dry time by streaming op class); the hook fills md_ss.h_bin / h_dry / t_gop on both paths, only the armed path dumped them
            { const uint32_t ng = md_ss_ngops();
              for (uint32_t k = 0; k * 3 < ng && w + 4 < 3900; k++, w += 4) { res[w] = (137u << 16) | (k * 3); for (uint32_t j = 0; j < 3; j++) res[w + 1 + j] = k * 3 + j < ng ? md_ss.t_gop[k * 3 + j] - md_ss.t_begin : 0; }
              uint32_t v[21]; for (int a = 0; a < 2; a++) for (int b = 0; b < 8; b++) v[a * 8 + b] = md_ss.h_bin[a][b];
              v[16] = md_ss.h_calls; v[17] = md_ss.h_tile_ticks; v[18] = md_ss.h_tile_n; v[19] = ctx->pf ? ctx->pf->lf_n : 0; v[20] = ctx->pf ? ctx->pf->lf_rows : 0;
              for (uint32_t r = 0; r < 7 && w + 4 < 3900; r++, w += 4) { res[w] = (138u << 16) | r; for (int j = 0; j < 3; j++) res[w + 1 + j] = v[r * 3 + j]; }
              if (w + 12 < 3900) { res[w] = (142u << 16); res[w + 1] = md_ss.h_dry[0]; res[w + 2] = md_ss.h_dry[1]; res[w + 3] = md_ss.h_dry[2]; w += 4; res[w] = (143u << 16); res[w + 1] = md_ss.h_dry[3]; res[w + 2] = md_ss.h_dry[4]; res[w + 3] = md_ss.h_dry[5]; w += 4; res[w] = (144u << 16); res[w + 1] = md_ss.h_dry[6]; res[w + 2] = res[w + 3] = 0; w += 4; }
              { extern uint32_t md_sr_dt[4]; if (w + 4 < 3900) { res[w] = (192u << 16) | (md_sr_dt[0] & 0xffff); res[w + 1] = md_sr_dt[1]; res[w + 2] = md_sr_dt[2]; res[w + 3] = md_sr_dt[3]; w += 4; } md_sr_dt[0] = md_sr_dt[1] = md_sr_dt[2] = md_sr_dt[3] = 0;
                extern uint32_t md_sr_ft[2]; if (w + 4 < 3900) { res[w] = (193u << 16); res[w + 1] = md_sr_ft[0]; res[w + 2] = md_sr_ft[1]; res[w + 3] = 0; w += 4; } md_sr_ft[0] = md_sr_ft[1] = 0; } }   // SET_ROWS split of the step (record 192)
            res[0] = w - 1;
        }
        if (!md_ss.q) res[0] = md_trc_dump(res, res[0] + 1, 3900) - 1;   // trace chunks (170 / 173) of a recorded step (diag.trace)
        res[HTP_MD_RES_WORDS - 53] = ctx->pf ? ctx->pf->kvw_bad_op : 0;   // first failed op (index + 1 | opcode << 16 | status << 24), read by the host on any non-OK response
        if (atomic_load(&md_ss.abort_site)) {   // sticky step failure (record 131: code, first/second argument, third argument), appended behind the other records; word 4 of the record 134 carries the batch duration
            const uint32_t w = res[0] + 1 <= 3900 ? res[0] + 1 : 1; res[w] = (131u << 16) | (md_ss.abort_site & 0xffff); res[w + 1] = md_ss.fail_a; res[w + 2] = md_ss.fail_b; res[w + 3] = md_ss.fail_c ? md_ss.fail_c : (uint32_t) HAP_perf_get_qtimer_count() - md_ss.t_fail; res[0] = w + 3; }   // word 3: second host word of a miss, else the ticks (19.2 MHz) from the failure to this response
        if (md_dcap_state == 2) { extern uint32_t * md_dreplay_run(struct htp_context *, uint32_t *); md_dreplay_run(ctx, res); }   // MDDREPLAY
        if (md_dect && !md_pf_failed && !atomic_load(&md_ss.abort_site)) { }   // records 161-175 / 162: written by md_q_dect_append above
        else if ((md_trc.state == 2 || (ctx->md_tail & HTP_TAIL_HKC)) && ctx->pf) {   // guard mode / hook-cost mode without MDDECT
            uint32_t w = res[0] + 1;
            w = md_trc_dump(res, w, 3900);
            if ((ctx->md_tail & HTP_TAIL_HKC) && md_ss.q) for (uint32_t c = 0; c < 4 && w + 12 < 3900; c++) {   // record 175: hook-call cost by category (same layout as under MDDECT)
                res[w] = (175u << 16) | (c << 4); res[w + 1] = md_q.hk_c[c][0]; res[w + 2] = md_q.hk_c[c][1]; res[w + 3] = md_q.hk_c[c][2]; w += 4;
                res[w] = (175u << 16) | (c << 4) | 1; res[w + 1] = md_q.hk_s[c][0]; res[w + 2] = md_q.hk_s[c][1]; res[w + 3] = md_q.hk_s[c][2]; w += 4;
                res[w] = (175u << 16) | (c << 4) | 2; res[w + 1] = md_q.hk_s[c][3]; res[w + 2] = md_q.hk_s[c][4]; res[w + 3] = md_q.hk_s[c][5]; w += 4;
                res[w] = (175u << 16) | (c << 4) | 3; res[w + 1] = md_q.hk_c[c][3]; res[w + 2] = md_q.hk_d[c][0]; res[w + 3] = md_q.hk_d[c][1]; w += 4; }
            res[0] = w - 1;
        }
        if (md_q.bw_done && !md_q.bw_sent) {   // checked bandwidth test (plan diag.bw_check): records 178 (moved MiB, elapsed us, slots) and 179 (bad slots, bad words, persistent) per phase, 180 (first bad block / byte offset)
            uint32_t w = res[0] + 1;
            for (uint32_t ph = 0; ph < 2 && w + 12 < 3900; ph++) {
                res[w] = (178u << 16) | ph; res[w + 1] = md_q.bw[ph][0]; res[w + 2] = md_q.bw[ph][1]; res[w + 3] = md_q.bw[ph][2]; w += 4;
                res[w] = (179u << 16) | ph; res[w + 1] = md_q.bw[ph][3]; res[w + 2] = md_q.bw[ph][4]; res[w + 3] = md_q.bw[ph][5]; w += 4;
                res[w] = (180u << 16) | ph; res[w + 1] = md_q.bw[ph][6]; res[w + 2] = md_q.bw[ph][7]; res[w + 3] = 0; w += 4;
                res[w] = (181u << 16) | ph; res[w + 1] = md_q.bw2[ph][0]; res[w + 2] = md_q.bw2[ph][1]; res[w + 3] = md_q.bw2[ph][2]; w += 4;
            }
            res[0] = w - 1; md_q.bw_sent = true;
        }
        if (md_q.hvt_arm && md_q.hvt_sent != ((1u << md_q.hvt_arm) - 1u) && (ctx->md_tail & HTP_TAIL_HVT)) {   // checked HVX compute test: records 182 (n_active | duty << 8 | arm << 16, seconds x 10, iterations in thousands), 183 (mismatching iterations, mismatching output words, iterations with a changed state), 184 (core clock MHz x 10, 0, 0)
            uint32_t w = res[0] + 1;
            for (uint32_t a = 0; a < md_q.hvt_arm && a < 6 && w + 12 < 3900; a++) if (!(md_q.hvt_sent & (1u << a))) {
                res[w] = (182u << 16) | (md_q.hvt[a][0] & 0xff) | ((md_q.hvt[a][1] & 0xff) << 8); res[w + 1] = md_q.hvt[a][2] | (a << 24); res[w + 2] = md_q.hvt[a][3]; res[w + 3] = md_q.hvt[a][1] >> 8; w += 4;
                res[w] = (183u << 16) | a; res[w + 1] = md_q.hvt[a][4]; res[w + 2] = md_q.hvt[a][5]; res[w + 3] = md_q.hvt[a][6]; w += 4;
                res[w] = (184u << 16) | a; res[w + 1] = md_q.hvt[a][7]; res[w + 2] = md_q.hvt[a][1]; res[w + 3] = 0; w += 4;
                md_q.hvt_sent |= 1u << a;
            }
            res[0] = w - 1;
        }
        if (md_dect) {
            res[HTP_MD_RES_DECT + 0] = md_t_dec ? 0x4d444543u : 0x4d44454eu;   // 'MDEC' (decoder window found) / 'MDEN'
            res[HTP_MD_RES_DECT + 1] = (uint32_t) (md_t_loop0 - md_t_start);
            res[HTP_MD_RES_DECT + 2] = md_t_dec ? (uint32_t) (md_t_dec - md_t_loop0) : 0;
            res[HTP_MD_RES_DECT + 3] = md_t_dec ? (uint32_t) (md_t_ops - md_t_dec) : (uint32_t) (md_t_ops - md_t_loop0);
            res[HTP_MD_RES_DECT + 4] = (uint32_t) (md_t_end - md_t_ops);
            if (md_ss.q) { res[HTP_MD_RES_WORDS - 85] = (uint32_t) (md_q.t_enter - md_t_start); res[HTP_MD_RES_WORDS - 86] = (uint32_t) (md_q.t_exit - md_q.t_enter); }
            if (md_pq && md_pt[4]) {   // prologue split: start..L2 clean | bufs | tensors (+ arena pre) | wake | diag / map | plan (md_pf_init + batch_begin up to the step bind)
                res[HTP_MD_RES_WORDS - 87] = (uint32_t) (md_pt[0] - md_t_start); res[HTP_MD_RES_WORDS - 88] = (uint32_t) (md_pt[1] - md_pt[0]);
                res[HTP_MD_RES_WORDS - 89] = (uint32_t) (md_pt[2] - md_pt[1]); res[HTP_MD_RES_WORDS - 90] = (uint32_t) (md_pt[3] - md_pt[2]);
                res[HTP_MD_RES_WORDS - 91] = (uint32_t) (md_pt[4] - md_pt[3]); res[HTP_MD_RES_WORDS - 92] = md_ss.q ? (uint32_t) (md_q.t_enter - md_pt[4]) : 0;
                res[HTP_MD_RES_WORDS - 93] = 0x4d445051u;   // 'MDPQ'
                res[HTP_MD_RES_WORDS - 94] = (uint32_t) (md_pt_ar - md_pt[1]);   // arena pre part of 'tensors'
            }   // batch prologue: before md_q_start_batch | inside it (the rest of 'pre' follows it)
            res[HTP_MD_RES_WORDS - 40] = ctx->pf ? ctx->pf->attfq_dbg : 0;   // debug (ATTFQ decide)
            if (md_ss.n_hook) {   // schedule step: [67] agent blocked-on-wait | blocked-on-ring << 16, [68] hook calls, [69] descriptors, [70..74] worker WAIT_HW ticks, [75..79] WAIT_SW ticks, [80..84] blocked WAIT_HW counts
                res[HTP_MD_RES_WORDS - 67] = md_ss.n_blocked_wait | (md_ss.n_blocked_ring << 16); res[HTP_MD_RES_WORDS - 68] = md_ss.n_hook; res[HTP_MD_RES_WORDS - 69] = md_ss.n_desc;
                for (uint32_t w = 0; w < 5; w++) { res[HTP_MD_RES_WORDS - 70 - w] = md_ss.w_hw_ticks[w]; res[HTP_MD_RES_WORDS - 75 - w] = md_ss.w_sw_ticks[w]; res[HTP_MD_RES_WORDS - 80 - w] = md_ss.w_hw_n[w]; }
            }
            res[HTP_MD_RES_WORDS - 41] = ctx->pf ? ctx->pf->attfq_n : 0;
            res[HTP_MD_RES_WORDS - 42] = ctx->pf ? ctx->pf->kvs_ring : 0;   // debug (KVS)
            res[HTP_MD_RES_WORDS - 43] = ctx->pf ? ctx->pf->kvs_fail : 0;
            res[HTP_MD_RES_WORDS - 44] = ctx->pf ? ctx->pf->n_kvs : 0;
            res[HTP_MD_RES_WORDS - 45] = ctx->pf ? ctx->pf->n_gdnrec : 0;      // debug (GDNREC)
            res[HTP_MD_RES_WORDS - 46] = ctx->pf ? ctx->pf->gdnrec_fail : 0;
            { extern uint32_t gc_cnt[12]; res[HTP_MD_RES_WORDS - 49] = gc_cnt[0]; res[HTP_MD_RES_WORDS - 50] = gc_cnt[1]; res[HTP_MD_RES_WORDS - 51] = gc_cnt[2]; res[HTP_MD_RES_WORDS - 52] = gc_cnt[4];
              res[HTP_MD_RES_WORDS - 56] = gc_cnt[5]; res[HTP_MD_RES_WORDS - 60] = gc_cnt[3]; res[HTP_MD_RES_WORDS - 61] = gc_cnt[6]; res[HTP_MD_RES_WORDS - 62] = gc_cnt[7]; { res[HTP_MD_RES_WORDS - 65] = 0x77510000u | md_wq_old; res[HTP_MD_RES_WORDS - 66] = ctx->work_queue ? work_queue_jobs(ctx->work_queue) : 0; }   // work-queue protocol marker
              res[HTP_MD_RES_WORDS - 63] = gc_cnt[9]; res[HTP_MD_RES_WORDS - 64] = gc_cnt[10];
              { extern uint32_t md_far_rec[][36], md_far_n, md_far_ord; res[HTP_MD_RES_WORDS - 2500] = md_far_n; for (uint32_t i = 0; i < md_far_n && i < 20; i++) for (uint32_t j = 0; j < 36; j++) res[HTP_MD_RES_WORDS - 2499 + i * 36 + j] = md_far_rec[i][j]; md_far_n = 0; md_far_ord = 0; }   // MDFAREC
              { extern uint32_t gc_rec[][11], gc_rec_n; res[HTP_MD_RES_WORDS - 1000] = gc_rec_n; for (uint32_t i = 0; i < gc_rec_n && i < 64; i++) for (uint32_t j = 0; j < 11; j++) res[HTP_MD_RES_WORDS - 999 + i * 11 + j] = gc_rec[i][j]; gc_rec_n = 0; } }   // MDGDNCHK
            res[HTP_MD_RES_WORDS - 55] = ctx->pf ? (ctx->pf->n_wb_ops & 0xffff) | (ctx->pf->n_wb_desc << 16) : 0;   // Q35WB debug (AGWB, cumulative)
            res[HTP_MD_RES_WORDS - 47] = ctx->pf ? (ctx->pf->kvw_n_fa | (ctx->pf->kvw_on ? ctx->pf->kvw_slots << 8 : 0) | (ctx->pf->kvw_total << 16)) : 0;   // debug
            res[HTP_MD_RES_WORDS - 48] = ctx->pf ? ctx->pf->kvw_fallback : 0;
            res[HTP_MD_RES_WORDS - 53] = ctx->pf ? ctx->pf->kvw_bad_op : 0;   // debug: first failed op (index + 1, opcode, status)
            res[HTP_MD_RES_WORDS - 54] = ctx->pf ? (ctx->pf->ring_units * MD_PF_UNIT / 1024) | ((uint32_t) (ctx->pf_size / 1024) << 16) : 0;   // debug: ring KiB | reserve KiB << 16
            res[HTP_MD_RES_WORDS - 59] = ctx->pf ? ctx->pf->lf_n : 0;      // debug: probe descriptors, rows, dropped (cumulative)
            res[HTP_MD_RES_WORDS - 58] = ctx->pf ? ctx->pf->lf_rows : 0;
            res[HTP_MD_RES_WORDS - 57] = ctx->pf ? ctx->pf->lf_skip : 0;
        }
        if (ctx->md_vbcfg & 0x00400000u)   // a4k25: MDFACHK records on every host-batch response (before: only inside the MDDECT block, so fdiag3 printed none)
        { extern uint32_t md_fa_rec[][7], md_fa_rec_n, md_fa_chk_ord; res[HTP_MD_RES_WORDS - 1300] = md_fa_rec_n; for (uint32_t i = 0; i < md_fa_rec_n && i < 40; i++) for (uint32_t j = 0; j < 7; j++) res[HTP_MD_RES_WORDS - 1299 + i * 7 + j] = md_fa_rec[i][j]; md_fa_rec_n = 0; md_fa_chk_ord = 0; }   // MDFACHK
        if (ctx->md_pwr_applied & HTP_PWR_CLK) {   // memdec F1: core clock now
            HAP_power_response_t pr;
            memset(&pr, 0, sizeof(pr)); pr.type = HAP_power_get_clk_Freq;
            if (HAP_power_get(NULL, &pr) == 0) ctx->md_pwr_info = (ctx->md_pwr_info & 0xffff0000u) | ((pr.clkFreqHz / 1000000u) & 0xffff);
        }
        if (ctx->md_pwr_applied) {   // memdec F1 'MDPW'
            res[HTP_MD_RES_PWR + 0] = 0x4d445057u;
            res[HTP_MD_RES_PWR + 1] = ctx->md_pwr_applied;
            res[HTP_MD_RES_PWR + 2] = ctx->md_pwr_rc;
            res[HTP_MD_RES_PWR + 3] = ctx->md_pwr_info;
        }
        md_sd_res(ctx, res);   // smalldma
        res[HTP_MD_RES_WORDS - 4] = (uint32_t) md_t_start;
        res[HTP_MD_RES_WORDS - 3] = (uint32_t) (md_t_start >> 32);
        res[HTP_MD_RES_WORDS - 2] = (uint32_t) md_t_end;
        res[HTP_MD_RES_WORDS - 1] = (uint32_t) (md_t_end >> 32);
    }

    struct dspqueue_buffer write_dbuf = *dbuf;
    write_dbuf.flags = DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER | DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT;
    if (req->md_flags2 & HTP_MD2_DSPINV) {
        // memdec: only the part the DSP wrote (profile / trace / result words) needs the cache maintenance
        const uint32_t skip = ctx->profiler ? (b_size + t_size + o_size) : (b_size + t_size + o_size + p_size + tr_size);
        if (skip < write_dbuf.size) {
            write_dbuf.ptr = (uint8_t *) write_dbuf.ptr + skip; write_dbuf.offset += skip; write_dbuf.size -= skip;
        }
    }

    err = dspqueue_write(queue, 0, 1, &write_dbuf, sizeof(rsp), (const uint8_t *) &rsp, DSPQUEUE_TIMEOUT_NONE);
    if (err != 0) {
        FARF(ERROR, "dspqueue_write failed: 0x%08x", (unsigned) err);
    }
}

// ---------------------------------------------------------------------------------------------------------------
// memdec: the DSP takes the greedy token of a decode step itself and runs the next step while the
// host samples and submits it. The step is only committed when the host's request for it is the same restored batch
// (MDREUSE plan id) and every host-written input (embedding row, position, K/V cell indices, mask, out ids) is byte
// for byte what the DSP used. Otherwise the K/V rows it wrote are restored and the request runs normally, so the
// results are always those of the host's own batch.
//   - outputs (logits) are written only after the host's next request has arrived (the host has read the previous ones)
//   - the embedding row comes from the repacked lm_head weight (tied embedding; a mismatch only costs speed)
// ---------------------------------------------------------------------------------------------------------------
static inline uint32_t md_t_rows(const struct htp_tensor * t) { return t->ne[1] * t->ne[2] * t->ne[3]; }

static bool md_vs_classify(struct md_vs_state * sp) {
    const uint32_t n_ops = sp->n_ops;
    struct htp_tensor * T = sp->tens;
    struct htp_op_desc * O = sp->ops;
    sp->t_embd = sp->t_pos = sp->t_mask = sp->t_lmw = sp->t_logits = -1;
    sp->n_idx = sp->n_in = sp->n_sr = 0; sp->sr_row = 0;
    if (n_ops < 3) { sp->cls_fail = 1; return false; }
    const struct htp_op_desc * lm = &O[n_ops - 1];
    if (lm->opcode != HTP_OP_MUL_MAT || lm->src[0] == 0xffff || lm->dst[0] == 0xffff) { sp->cls_fail = 2; return false; }
    const struct htp_tensor * W = &T[lm->src[0]], * Y = &T[lm->dst[0]];
    if (W->type != HTP_TYPE_Q4_0 || !(W->flags & HTP_TENSOR_REPACK) || W->ne[2] != 1 || W->ne[3] != 1 || W->ne[0] % 32) { sp->cls_fail = 3; return false; }
    if (Y->type != HTP_TYPE_F32 || !(Y->flags & HTP_TENSOR_MD_OUT) || md_t_rows(Y) != 1 || Y->ne[0] % 32 || Y->ne[0] > W->ne[1]) { sp->cls_fail = 4; return false; }
    if (Y->data & 127) { sp->cls_fail = 5; return false; }
    sp->lm_op = n_ops - 1; sp->t_lmw = lm->src[0]; sp->t_logits = lm->dst[0];
    sp->gate_op = sp->lm_op;
    for (uint32_t i = 0; i < n_ops; i++) {
        bool out = false;
        for (uint32_t d = 0; d < HTP_OP_MAX_OUTPUTS; d++) out = out || (O[i].dst[d] != 0xffff && (T[O[i].dst[d]].flags & HTP_TENSOR_MD_OUT));
        if (out) { sp->gate_op = i; break; }
    }
    // Q35IDLE: recurrent-state ops (conv step, GDN) overwrite their state: a speculative step may only run when the state
    // ping-pongs (RSPP), so that a thrown-away step leaves the state of the last step intact
    sp->rspp = false;
    for (uint32_t i = 0; i < n_ops; i++) {
        const struct htp_op_desc * o = &O[i];
        const bool conv = o->opcode == HTP_OP_MD_CONVSTEP, gdn = o->opcode == HTP_OP_GATED_DELTA_NET;
        if (!conv && !gdn && o->opcode != HTP_OP_SSM_CONV && o->opcode != HTP_OP_MD_RSSYNC) continue;
        const bool shadowed = (conv && o->src[4] != 0xffff) || (gdn && o->src[8] != 0xffff);
        if (!shadowed || !(sp->req.md_idle & HTP_IDLE_RSPP)) { sp->cls_fail = 22; return false; }
        sp->rspp = true;
    }
    for (uint32_t i = 0; i < n_ops; i++) {
        const struct htp_op_desc * o = &O[i];
        if (o->opcode == HTP_OP_SET_ROWS) {
            if (o->dst[0] == 0xffff || sp->n_sr >= MD_SPEC_MAX_SR) { sp->cls_fail = 6; return false; }
            const struct htp_tensor * d = &T[o->dst[0]];
            if (d->ne[2] != 1 || d->ne[3] != 1 || d->nb[1] > 8192) { sp->cls_fail = 7; return false; }
            sp->sr_dst[sp->n_sr++] = o->dst[0];
            if (d->nb[1] > sp->sr_row) sp->sr_row = d->nb[1];
        }
        for (uint32_t s = 0; s < HTP_OP_MAX_INPUTS; s++) {
            const uint16_t ti = o->src[s];
            if (ti == 0xffff || !(T[ti].flags & HTP_TENSOR_MD_IN)) continue;
            const struct htp_tensor * t = &T[ti];
            if (t->data & 127) { sp->cls_fail = 8; return false; }
            int role;   // 0 embd, 1 pos, 2 idx, 3 mask, 4 keep
            if (o->opcode == HTP_OP_ROPE && s == 1) role = 1;
            else if (o->opcode == HTP_OP_SET_ROWS && s == 1) role = 2;
            else if (o->opcode == HTP_OP_FLASH_ATTN_EXT && s == 3) role = 3;
            else if (o->opcode == HTP_OP_GET_ROWS && s == 1) role = 4;
            else if ((o->opcode == HTP_OP_MD_CONVSTEP && s == 1) || (o->opcode == HTP_OP_GATED_DELTA_NET && s == 7)) role = 4;   // Q35IDLE: state row index
            else if (o->opcode == HTP_OP_MUL_MAT && s == 0 && t->type == HTP_TYPE_F32 && t->ne[0] == t->ne[1]) role = 4;   // KV rotation matrix
            else if (t->type == HTP_TYPE_F32 && t->ne[0] == W->ne[0] && md_t_rows(t) == 1) role = 0;
            else { sp->cls_fail = 9; return false; }
            switch (role) {
                case 0: if (sp->t_embd >= 0 && sp->t_embd != ti) { sp->cls_fail = 10; return false; } sp->t_embd = ti; break;
                case 1: if (t->type != HTP_TYPE_I32 || (t->ne[0] != 1 && t->ne[0] != 4) || md_t_rows(t) != 1) { sp->cls_fail = 11; return false; }   // Q35IDLE: M-RoPE [p, p, p, 0]
                        if (sp->t_pos >= 0 && sp->t_pos != ti) { sp->cls_fail = 12; return false; } sp->t_pos = ti; break;
                case 2: {
                    if (t->type != HTP_TYPE_I64 || t->ne[0] != 1 || md_t_rows(t) != 1) { sp->cls_fail = 13; return false; }
                    bool seen = false;
                    for (uint32_t j = 0; j < sp->n_idx; j++) seen = seen || sp->t_idx[j] == ti;
                    if (!seen) { if (sp->n_idx >= MD_SPEC_MAX_IDX) { sp->cls_fail = 14; return false; } sp->t_idx[sp->n_idx++] = ti; }
                    break; }
                case 3: if (t->type != HTP_TYPE_F16) { sp->cls_fail = 15; return false; }
                        if (sp->t_mask >= 0 && sp->t_mask != ti) { sp->cls_fail = 16; return false; } sp->t_mask = ti; break;
                default: break;
            }
            bool seen = false;
            for (uint32_t j = 0; j < sp->n_in; j++) seen = seen || sp->in_t[j] == ti;
            if (!seen) { if (sp->n_in >= MD_SPEC_MAX_IN) { sp->cls_fail = 17; return false; } sp->in_t[sp->n_in++] = ti; }
        }
    }
    if (sp->t_embd < 0 || sp->t_pos < 0 || sp->n_idx == 0 || sp->t_mask < 0 || sp->n_sr == 0) {
        sp->cls_fail = 18 | ((sp->t_embd < 0) << 5) | ((sp->t_pos < 0) << 6) | ((sp->n_idx == 0) << 7) | ((sp->t_mask < 0) << 8) |
                       ((sp->n_sr == 0) << 9) | (sp->n_in << 10);
        return false;
    }
    uint32_t snap = 0;
    for (uint32_t j = 0; j < sp->n_in; j++) {
        const int32_t ti = sp->in_t[j];
        sp->snap_off[j] = snap;
        snap += hex_align_up(T[ti].size, 128);
        bool p = ti == sp->t_embd || ti == sp->t_pos || ti == sp->t_mask;
        for (uint32_t k = 0; k < sp->n_idx; k++) p = p || ti == sp->t_idx[k];
        sp->patched[j] = p;
    }
    if (snap > MD_SPEC_SNAP) { sp->cls_fail = 19; return false; }
    sp->snap_cap = snap;
    sp->trow = (W->ne[0] / 32) * HTP_MM_WEIGHT_TILE_SIZE_Q4_0;
    // host-read outputs never alias a tensor another op writes (the host reads them while the next step runs)
    for (uint32_t ot = 0; ot < sp->n_tens; ot++) {
        if (!(T[ot].flags & HTP_TENSOR_MD_OUT)) continue;
        const struct htp_tensor * a = &T[ot];
        for (uint32_t i = 0; i < n_ops; i++) {
            for (uint32_t d = 0; d < HTP_OP_MAX_OUTPUTS; d++) {
                const uint16_t di = O[i].dst[d];
                if (di == 0xffff || di == ot) continue;
                const struct htp_tensor * b = &T[di];
                if (a->data < b->data + b->size && b->data < a->data + hex_align_up(a->size, 128)) { sp->cls_fail = 21; return false; }
            }
        }
    }
    // inputs never alias a tensor an op of the batch writes
    for (uint32_t i = 0; i < n_ops; i++) {
        for (uint32_t d = 0; d < HTP_OP_MAX_OUTPUTS; d++) {
            const uint16_t di = O[i].dst[d];
            if (di == 0xffff) continue;
            for (uint32_t j = 0; j < sp->n_in; j++) {
                const struct htp_tensor * a = &T[sp->in_t[j]], * b = &T[di];
                if (a->data < b->data + b->size && b->data < a->data + hex_align_up(a->size, 128)) { sp->cls_fail = 20; return false; }
            }
        }
    }
    return true;
}

// argmax of x[0..n) with ties to the first index, banned indices excluded (same rule as LLAMA_MDGREEDY on the host)
static int32_t md_vs_argmax(float * x, uint32_t n, const int32_t * ban, uint32_t n_ban) {
    float saved[HTP_MD_MAX_BAN];
    for (uint32_t b = 0; b < n_ban; b++) {
        saved[b] = (ban[b] >= 0 && (uint32_t) ban[b] < n) ? x[ban[b]] : 0.0f;
        if (ban[b] >= 0 && (uint32_t) ban[b] < n) x[ban[b]] = -INFINITY;
    }
    static const int32_t lane[32] __attribute__((aligned(128))) = {
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31 };
    HVX_Vector vi = *(const HVX_Vector *) lane, vstep = Q6_V_vsplat_R(32);
    HVX_Vector vmax = hvx_vec_splat_f32(-INFINITY), vidx = vi;
    const HVX_Vector * v = (const HVX_Vector *) x;
    const uint32_t nv = n / 32;
    for (uint32_t k = 0; k < nv; k++) {
        HVX_Vector a = v[k];
        HVX_VectorPred q = Q6_Q_vcmp_gt_VsfVsf(a, vmax);   // strict: the first index of a lane's max stays
        vmax = Q6_V_vmux_QVV(q, a, vmax);
        vidx = Q6_V_vmux_QVV(q, vi, vidx);
        vi   = Q6_Vw_vadd_VwVw(vi, vstep);
    }
    HVX_VectorAlias uv, ui; uv.v = vmax; ui.v = vidx;
    float best = -INFINITY; int32_t bi = -1;
    for (int l = 0; l < 32; l++) {
        if (bi < 0 && uv.fp32[l] == -INFINITY) continue;
        if (bi < 0 || uv.fp32[l] > best || (uv.fp32[l] == best && ui.w[l] < bi)) { best = uv.fp32[l]; bi = ui.w[l]; }
    }
    for (uint32_t k = nv * 32; k < n; k++) {
        if (bi < 0 ? x[k] != -INFINITY : x[k] > best) { best = x[k]; bi = (int32_t) k; }
    }
    for (uint32_t b = n_ban; b-- > 0;) {
        if (ban[b] >= 0 && (uint32_t) ban[b] < n) x[ban[b]] = saved[b];
    }
    return bi;
}

// take the private copy of a just-processed (resolved) batch
static bool md_vs_copy(struct md_vs_state * sp, const struct htp_opbatch_req * req, const struct htp_buf_desc * bufs,
                         const struct htp_tensor * tens, const struct htp_op_desc * ops) {
    if (req->n_bufs > HTP_OP_MAX_BUFS) return false;
    if (req->n_tensors > sp->cap_tens) {
        free(sp->tens); sp->tens = memalign(128, req->n_tensors * sizeof(struct htp_tensor)); sp->cap_tens = sp->tens ? req->n_tensors : 0;
        if (!sp->tens) return false;
    }
    if (req->n_ops > sp->cap_ops) {
        free(sp->ops); free(sp->pds);
        sp->ops = memalign(128, req->n_ops * sizeof(struct htp_op_desc));
        sp->pds = memalign(128, req->n_ops * sizeof(struct htp_prof_desc));
        sp->cap_ops = (sp->ops && sp->pds) ? req->n_ops : 0;
        if (!sp->cap_ops) return false;
    }
    memcpy(sp->bufs, bufs, req->n_bufs * sizeof(struct htp_buf_desc));
    memcpy(sp->tens, tens, req->n_tensors * sizeof(struct htp_tensor));
    memcpy(sp->ops, ops, req->n_ops * sizeof(struct htp_op_desc));
    sp->n_bufs = req->n_bufs; sp->n_tens = req->n_tensors; sp->n_ops = req->n_ops;
    sp->req = *req;
    sp->cls_ok = md_vs_classify(sp);
    if (sp->cls_ok) {
        const uint32_t need = sp->n_sr * hex_align_up(sp->sr_row, 128);
        if (need > sp->kv_cap) {
            free(sp->kvsave); sp->kvsave = memalign(128, need); sp->kv_cap = sp->kvsave ? need : 0;
            if (sp->kvsave) qurt_mem_cache_clean((qurt_addr_t) sp->kvsave, need, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);
        }
        if (!sp->kvsave) sp->cls_ok = false;
    }
    return true;
}

// row r of tile kt of a repacked Q4_0 tile-row (`trow`, n_k tiles) -> 32 floats. Tiled layout: tile kt = 512 B quants + 64 B
// fp16 scales at kt * 576. Q4B: split layout (HTP_TENSOR_MD_SPLIT): all quants first (tile kt at kt * 512), then all scales
// (tile kt at n_k * 512 + kt * 64). Same arithmetic in both layouts.
#if __HVX_ARCH__ < 79
// memdec DEV2: before v79 HVX has no IEEE sf multiply; the vectorized loop below is lowered to qf32 arithmetic and its products
// differ from the host's CPU get_rows by 1 ulp (seen on v75: 0xbbe90001 vs 0xbbe90000), so a speculative step never matched.
// Scalar (not vectorized) IEEE arithmetic: (q - 8) * d is exact in f32, the same bits as the host.
__attribute__((noinline, optnone))
#else
static inline
#endif
void md_vs_embd_tile(const uint8_t * trow, uint32_t nk, bool split, uint32_t kt, uint32_t r, float * y);
#if __HVX_ARCH__ < 79
__attribute__((noinline, optnone))
#else
static inline
#endif
MD_HOTZ
void md_vs_embd_tile(const uint8_t * trow, uint32_t nk, bool split, uint32_t kt, uint32_t r, float * y) {
    const uint8_t * q  = split ? trow + (size_t) kt * 512 : trow + (size_t) kt * HTP_MM_WEIGHT_TILE_SIZE_Q4_0;
    const uint8_t * sc = split ? trow + (size_t) nk * 512 + (size_t) kt * 64 : q + 512;
    const float d = (float) ((const __fp16 *) sc)[r];
    for (uint32_t cp = 0; cp < 16; cp++) {
        const uint8_t b = q[cp * 32 + r];
        y[2 * cp + 0] = (float) ((int) (b & 15) - 8) * d;
        y[2 * cp + 1] = (float) ((int) (b >> 4) - 8) * d;
    }
}

// (plan step.arm_par): worker part of the armed step's embedding-row dequant: contiguous K-tile ranges, one per worker
struct md_embd_job { const uint8_t * erow; uint32_t nk; bool split; uint32_t r; float * y; };
MD_HOTZ
static void md_vs_embd_thread(unsigned int n, unsigned int i, void * data) {
    const struct md_embd_job * j = (const struct md_embd_job *) data;
    const uint32_t per = (j->nk + n - 1) / n, k0 = i * per, k1 = MIN(j->nk, k0 + per);
    for (uint32_t kt = k0; kt < k1; kt++) md_vs_embd_tile(j->erow, j->nk, j->split, kt, j->r, j->y + kt * 32);
}

// The greedy token of the step that just ran, from the arg-max the lm_head consumers tracked (the case of the fused path), or -1 when they did not track it.
MD_HOTZ
void md_amax_fold(struct htp_context * ctx);   // matmul-ops.c
MD_HOTZ
static int32_t md_vs_fused_tok(struct htp_context * ctx, const struct md_vs_state * sp) {
    md_amax_fold(ctx);   // the per-slot vector states of the lm_head consumers
    if (!(ctx->md_amax_valid && ctx->md_amax_op == (int32_t) sp->lm_op && !((ctx->md_vbcfg & 0x80000000u) && ctx->md_amax_bad))) return -1;
    float best = -INFINITY; int32_t tok = -1;
    for (uint32_t i = 0; i <= HTP_MAX_NTHREADS; i++) {
        const int32_t bi = ctx->md_amax_idx[i];
        if (bi < 0) continue;
        const float v = ctx->md_amax_val[i];
        if (tok < 0 || v > best || (v == best && bi < tok)) { best = v; tok = bi; }
    }
    return tok;
}

// (HTP_T2_ARMDMA, plan step.arm_dma; rule zero): the arm's lm_head tile-row (sp->trow bytes) comes into a VTCM staging area by UDMA instead of l2fetch + scalar
// reads of DDR. The area is the op area above the host-input snapshot of md_vs_match (vtcm_base + snap_cap, 2 KiB aligned): no op runs between the last op of a step and the
// arm. The hint issues the descriptor on dma[0] (only when the queue is empty, so the pop below is ours) and it is popped right after md_vs_wait, before md_vs_match / any
// other dma[0] use; the arm reads the staged row when it is the arm's token, else it moves the row itself (push + pop). Counters: record 255 (cumulative).
static struct { int32_t tok; uint8_t pend, valid; uint8_t * buf; uint32_t n_hint, n_hit, n_sync; } md_arow = { -1, 0, 0, NULL, 0, 0, 0 };
struct md_tailq_state md_tailq;   // (memdec.h)
static inline uint8_t * md_arow_buf(const struct htp_context * ctx, const struct md_vs_state * sp, uint32_t above) {   // above: bytes of the op area still in use (a pending logits UDMA)
    uint32_t off = hex_align_up(sp->snap_cap, 2048);
    if (above && hex_align_up(above, 2048) > off) off = hex_align_up(above, 2048);
    if (!sp->trow || (size_t) off + sp->trow + MD_AMAX_VTCM_OFF > ctx->vtcm_size) return NULL;   // below the arg-max state at the top of the op area (matmul-ops.c)
    return (uint8_t *) ctx->vtcm_base + off;
}
// pop every descriptor the main thread left in flight on dma[0] (push order; each must be ours), then the staged arm row is valid
static inline void md_tailq_settle(struct htp_context * ctx) {
    for (uint32_t i = 0; i < md_tailq.n; i++) {
        const dma_data got = dma_queue_pop(ctx->dma[0]);
        if ((uintptr_t) got.dst != md_tailq.dst[i]) md_ss_fail(ctx, 59, 0x9000u | i, (uint32_t) (uintptr_t) got.dst);   // a foreign descriptor ahead of ours
    }
    md_tailq.n = 0;
    if (md_arow.pend) { md_arow.pend = 0; md_arow.valid = 1; }
}

// Right after the last op, before the wait for the host request and the match (about 25 us of other work): start the fetch of the lm_head tile-row of the token into L2. The arm needs
// 16 bytes per K tile of this 36 KB row to build the embedding of the next step; fetched only in the arm it would cost about 20 us of DRAM latency. A hint only: the arm computes the
// token itself and fetches whatever it needs.
static void md_vs_token_hint(struct htp_context * ctx, const struct md_vs_state * sp) {
    const int32_t tok = md_vs_fused_tok(ctx, sp);
    if (ctx->md_tail2 & HTP_T2_ARMDMA) {   // UDMA into the VTCM staging area (popped by md_arow_settle)
        md_arow.valid = 0;
        uint8_t * buf = md_arow_buf(ctx, sp, md_tailq.n ? md_logd.bytes : 0u);   // above a logits row still on its way out of the op area
        dma_queue * q = ctx->dma[0];
        if (tok < 0 || sp->t_lmw < 0 || !buf || md_arow.pend || md_tailq.n >= MD_TAILQ_N || dma_queue_depth(q) != md_tailq.n) return;
        dma_queue_push(q, dma_make_data(buf, sp->tens[sp->t_lmw].data + (uint64_t) (tok / 32) * sp->trow), sp->trow, sp->trow, sp->trow, 1);
        md_tailq.dst[md_tailq.n++] = (uintptr_t) buf;
        md_arow.pend = 1; md_arow.tok = tok; md_arow.buf = buf; md_arow.n_hint++;
        return;
    }
    // DMACOH[w]: static lm_head weights (tile row of the next token): never written by the batch
    if (tok >= 0 && sp->t_lmw >= 0) hex_l2fetch_exact((const void *) (uintptr_t) (sp->tens[sp->t_lmw].data + (uint64_t) (tok / 32) * sp->trow), sp->trow);
}

// The tensor tables of the private input slots (VARM), built once per host batch: table p redirects every patched input (and every tensor that aliases it) into slot p of the
// private slots; the arm only copies the inputs of the finished step into the other slot, selects its table and points the logits (and their views) at the L area of its batch.
// A partial overlap of a patched input with another tensor cannot be redirected: error with a reason (the in-place patch of the old path hid this class).
static bool md_vs_build_run(struct htp_context * ctx, struct md_vs_state * sp) {
    struct md_pf_state * pf = ctx->pf;
    if (!ctx->pf) { sp->reason = 114; return false; }   // the armed step needs the private slots
    if (sp->n_tens > sp->cap_run) {
        free(sp->runtab[0]); free(sp->runtab[1]);
        sp->runtab[0] = memalign(128, sp->n_tens * sizeof(struct htp_tensor)); sp->runtab[1] = memalign(128, sp->n_tens * sizeof(struct htp_tensor)); sp->cap_run = (sp->runtab[0] && sp->runtab[1]) ? sp->n_tens : 0;
        if (!sp->cap_run) { sp->reason = 111; return false; }
    }
    uint32_t need = 0;   // the slot holds the patched inputs of the table, each 128-B aligned; its size is part of the generated layout (STEP_ISLOT_BYTES), a difference is an error
    for (uint32_t j = 0; j < sp->n_in; j++) if (sp->patched[j]) { sp->slot_off[j] = need; need += hex_align_up(sp->tens[sp->in_t[j]].size, 128); }
    // a DMA to or from DSP heap memory kills the DSP: the slots must lie in VTCM (checked here, before the first armed step, with a reason)
    if (!pf->islot || (uint8_t *) pf->islot < (uint8_t *) ctx->vtcm_base || (uint8_t *) pf->islot + pf->islot_bytes > (uint8_t *) ctx->vtcm_base + ctx->vtcm_size_total) { md_ss_fail(ctx, 20, (uint32_t) (uintptr_t) pf->islot, (uint32_t) (uintptr_t) ctx->vtcm_base); sp->reason = 116; return false; }
    if ((((uintptr_t) pf->islot | (pf->islot_bytes / 2)) & 127) || sp->tens[sp->t_embd].size % 128 || sp->tens[sp->t_embd].size > 65536) { md_ss_fail(ctx, 22, (uint32_t) (uintptr_t) pf->islot, pf->islot_bytes); sp->reason = 118; return false; }   // HVX compare and copy of the slots need 128-B alignment
    if (sp->tens[sp->t_embd].size > sp->ebuf_cap) { free(sp->ebuf); sp->ebuf = memalign(128, sp->tens[sp->t_embd].size); sp->ebuf_cap = sp->ebuf ? sp->tens[sp->t_embd].size : 0; if (!sp->ebuf) { sp->reason = 111; return false; } }
    if (2 * need != pf->islot_bytes) { md_ss_fail(ctx, 19, need, pf->islot_bytes); sp->reason = 113; return false; }
    // (guard of the Llama tree): the alias search below works on host (DDR) addresses only. A copied table that still points into VTCM (an arena address that
    // md_arena_end did not restore) would redirect step intermediates into the slots: refused (failure 97, arm reason 119)
    for (uint32_t tt = 0; tt < sp->n_tens; tt++) {
        const uintptr_t d = (uintptr_t) sp->tens[tt].data;
        if (sp->tens[tt].size && d >= (uintptr_t) ctx->vtcm_base && d < (uintptr_t) ctx->vtcm_base + ctx->vtcm_size_total) { md_ss_fail(ctx, 97, tt, (uint32_t) d); sp->reason = 119; return false; }
    }
    for (uint32_t p = 0; p < 2; p++) {
        struct htp_tensor * R = sp->runtab[p];
        memcpy(R, sp->tens, sp->n_tens * sizeof(struct htp_tensor));
        for (uint32_t j = 0; j < sp->n_in; j++) {
            if (!sp->patched[j]) continue;
            const uint32_t ti = sp->in_t[j];
            uint8_t * slot = pf->islot + (size_t) p * (pf->islot_bytes / 2) + sp->slot_off[j];
            R[ti].data = (uint64_t) (uintptr_t) slot;
            // every other table entry that aliases this input (a view, a second use of the same ggml tensor) reads the same private bytes: redirect it by offset
            const uint64_t h0 = sp->tens[ti].data, h1 = h0 + sp->tens[ti].size;
            for (uint32_t tt = 0; tt < sp->n_tens; tt++) {
                if (tt == ti || !sp->tens[tt].size || !(sp->tens[tt].data < h1 && h0 < sp->tens[tt].data + sp->tens[tt].size)) continue;
                if (sp->tens[tt].data < h0 || sp->tens[tt].data + sp->tens[tt].size > h1) { sp->reason = 112; return false; }
                R[tt].data = (uint64_t) (uintptr_t) slot + (sp->tens[tt].data - h0);
                md_ss.n_alias++;
            }
        }
    }
    // other host-read outputs: views of the logits are redirected by offset at every arm, anything else cannot be redirected (the final hidden state result_norm, 8 KiB, is flagged as an output for
    // embedding extraction; the logits plan assumes the host does not read it, so it stays in place)
    sp->n_lview = 0;
    const uint64_t y0 = sp->tens[sp->t_logits].data, y1 = y0 + sp->tens[sp->t_logits].size;
    for (uint32_t tt = 0; tt < sp->n_tens; tt++) {
        if (tt == (uint32_t) sp->t_logits || !(sp->tens[tt].flags & HTP_TENSOR_MD_OUT)) continue;
        if (sp->tens[tt].data >= y0 && sp->tens[tt].data + sp->tens[tt].size <= y1) {
            if (sp->n_lview >= 16) { sp->reason = 117; return false; }
            sp->lview[sp->n_lview] = (uint16_t) tt; sp->lview_off[sp->n_lview++] = (uint32_t) (sp->tens[tt].data - y0);
        }
    }
    sp->ldiff_ok = false; sp->n_ldiff = 0;   // entries that differ between the two tables
    if (sp->n_tens > sp->cap_live) { free(sp->live); sp->live = memalign(128, sp->n_tens * sizeof(struct htp_tensor)); sp->cap_live = sp->live ? sp->n_tens : 0; }
    if (sp->live && sp->cap_live >= sp->n_tens) {
        sp->ldiff_ok = true;
        for (uint32_t tt = 0; tt < sp->n_tens; tt++) if (memcmp(&sp->runtab[0][tt], &sp->runtab[1][tt], sizeof(struct htp_tensor))) { if (sp->n_ldiff >= 64) { sp->ldiff_ok = false; break; } sp->ldiff[sp->n_ldiff++] = (uint16_t) tt; }
        memcpy(sp->live, sp->runtab[0], sp->n_tens * sizeof(struct htp_tensor));
    }
    sp->rt_islot = pf->islot; sp->rt_valid = true;
    return true;
}

static bool md_vs_arm(struct htp_context * ctx, const struct htp_opbatch_req * req, struct htp_buf_desc * bufs,
                        struct htp_tensor * tens, struct htp_op_desc * ops, bool from_private) {
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    if (!md_vs_state_get(ctx)) return false;
    struct md_vs_state * sp = ctx->spec;
    sp->armed = false;
    if (!ctx->md_plan_id || !(ctx->md_flags & HTP_MD_XPF) || !ctx->pf) { sp->reason = 100; return false; }
    if (!from_private) {
        const bool same = sp->plan_id == ctx->md_plan_id && sp->n_ops == req->n_ops && sp->n_tens == req->n_tensors &&
                          sp->n_bufs == req->n_bufs && memcmp(sp->bufs, bufs, req->n_bufs * sizeof(struct htp_buf_desc)) == 0;
        if (!same) {
            sp->rt_valid = false;
            if (!md_vs_copy(sp, req, bufs, tens, ops)) { sp->plan_id = 0; sp->reason = 101; return false; }
            sp->plan_id = ctx->md_plan_id; sp->consec_miss = 0;
        }
    }
    if (!sp->cls_ok) { sp->reason = 102 | (sp->cls_fail << 8); return false; }
    if (sp->consec_miss >= 4 && !(ctx->md_tail & HTP_TAIL_VARM)) { sp->reason = 103; return false; }   // VARM: speculation never stops silently (a miss costs the armed step, nothing else)
    struct htp_tensor * T = sp->tens;
    const struct htp_tensor * Ysrc = &sp->tens[sp->t_logits];
    {   // private input slots: the host never sees a patch; the armed step reads I[nx], the committed step's inputs are the ones of I[nx ^ 1] (or the host tensors for a first arm)
        struct md_pf_state * pf = ctx->pf;
        if (!sp->rt_valid || sp->rt_islot != (pf ? pf->islot : NULL)) {   // once per host batch: the two tensor tables of the private slots
            if (!md_vs_build_run(ctx, sp)) return false;
        }
        const uint32_t nx = sp->ipar ^ (from_private ? 1u : 0u);
        for (uint32_t j = 0; j < sp->n_in; j++) {
            if (!sp->patched[j]) continue;
            const uint32_t ti = sp->in_t[j];
            if ((int32_t) ti == sp->t_embd) continue;   // the embedding row of the armed token is written completely below
            uint8_t * slot = pf->islot + (size_t) nx * (pf->islot_bytes / 2) + sp->slot_off[j];
            const void * src = from_private ? (const void *) (pf->islot + (size_t) (nx ^ 1u) * (pf->islot_bytes / 2) + sp->slot_off[j]) : (const void *) (uintptr_t) sp->tens[ti].data;
            memcpy(slot, src, sp->tens[ti].size);
        }
        Ysrc = from_private ? &sp->runtab[nx ^ 1u][sp->t_logits] : &sp->tens[sp->t_logits];   // the logits of the step that just finished (the host tensor, or the L area it ran ahead into)
        T = sp->runtab[nx];
        if (ctx->md_tail & HTP_TAIL_LSLOT) {
            if (!sp->lbuf || sp->lbytes < sp->tens[sp->t_logits].size) { md_ss_fail(ctx, 21, sp->lbytes, sp->tens[sp->t_logits].size); sp->reason = 115; return false; }   // no L area in this batch buffer (plan step.lslot without the host area): an error with a reason
            T[sp->t_logits].data = (uint64_t) (uintptr_t) sp->lbuf;
            for (uint32_t v = 0; v < sp->n_lview; v++) T[sp->lview[v]].data = (uint64_t) (uintptr_t) sp->lbuf + sp->lview_off[v];
        }
        sp->run = T;
        if (((md_l2p.cfg >> 31) & 1u) && sp->ldiff_ok) {   // the live table takes the entries that differ (patched inputs, their aliases) and the logits / its views of T
            struct htp_tensor * Lt = sp->live;
            for (uint32_t k = 0; k < sp->n_ldiff; k++) Lt[sp->ldiff[k]] = T[sp->ldiff[k]];
            Lt[sp->t_logits] = T[sp->t_logits];
            for (uint32_t v = 0; v < sp->n_lview; v++) Lt[sp->lview[v]] = T[sp->lview[v]];
            sp->run = Lt;
        }
        sp->ipar = nx;
    }

    md_diag(MD_DS_ARM_STAGE, 1, sp->n_commit, sp->n_miss);   // hang diagnostics: arm stage 1 (token)
    // greedy token of this step
    const struct htp_tensor * Y = Ysrc;
    const uint32_t n_ban = req->md_n_ban < HTP_MD_MAX_BAN ? req->md_n_ban : HTP_MD_MAX_BAN;
    int32_t tok = -1;
    tok = md_vs_fused_tok(ctx, sp);   // MDAMAXFIX: a tile that lost its maximum -> arg-max of the logits
    if (tok < 0 && !(ctx->md_amax_valid && ctx->md_amax_op == (int32_t) sp->lm_op && !((ctx->md_vbcfg & 0x80000000u) && ctx->md_amax_bad))) {
        if (ctx->md_ebv[3] & HTP_EBV3_LOGDMA) qurt_mem_cache_clean((qurt_addr_t) (uintptr_t) Y->data, (qurt_size_t) Y->ne[0] * 4, QURT_MEM_CACHE_FLUSH_INVALIDATE, QURT_MEM_DCACHE);   // the row came by UDMA
        tok = md_vs_argmax((float *) (uintptr_t) Y->data, Y->ne[0], req->md_ban, n_ban);
    }
    sp->argmax_ticks = (uint32_t) (HAP_perf_get_qtimer_count() - t0);
    if (tok < 0 || (uint32_t) tok >= Y->ne[0]) { sp->reason = 108; return false; }
    int32_t chk_tok = tok; uint32_t chk_flags = 0;
    md_diag(MD_DS_ARM_STAGE, 2, (uint32_t) tok, 0);   // stage 2: token chosen, prefetch
    md_diag_fixed(13, MD_DS_ARM_STAGE, 2, sp->n_commit + sp->n_miss + sp->n_timeout, (uint32_t) tok, sp->n_miss | (sp->consec_miss << 16));   // last arm decision (survives): ordinal, token, misses
    if (sp->n_idx == 0 || sp->n_idx > MD_SPEC_MAX_IDX) { sp->reason = 104; return false; }
    int64_t * vidx[MD_SPEC_MAX_IDX];
    for (uint32_t k = 0; k < MD_SPEC_MAX_IDX; k++) vidx[k] = (int64_t *) (uintptr_t) T[sp->t_idx[k < sp->n_idx ? k : 0]].data;
    const int64_t idx = *vidx[0];
    for (uint32_t k = 1; k < sp->n_idx; k++) {
        if (*vidx[k] != idx) { sp->reason = 104; return false; }
    }
    const int64_t idx_new = idx + 1;
    const struct htp_tensor * M = &T[sp->t_mask];
    if (idx < 0 || idx_new >= (int64_t) M->ne[0]) { sp->reason = 105; return false; }
    for (uint32_t j = 0; j < sp->n_sr; j++) {
        if (idx_new >= (int64_t) T[sp->sr_dst[j]].ne[1]) { sp->reason = 106; return false; }
    }
    uint16_t * m = (uint16_t *) (uintptr_t) M->data;
    if (m[idx] != 0x0000 || m[idx_new] != 0xfc00) { sp->reason = 107; return false; }

    md_diag(MD_DS_ARM_STAGE, 3, (uint32_t) tok, 0);   // stage 3: embedding row
    // its embedding row from the repacked lm_head (tied embedding; the host-written row is compared later): dequantized into cached memory, then copied to the slot with vector stores
    const struct htp_tensor * W = &T[sp->t_lmw];
    const uint32_t nk = W->ne[0] / 32;
    float * e = (float *) (uintptr_t) T[sp->t_embd].data;
    const uint32_t r = (uint32_t) tok % 32;
    const bool split = (W->flags & HTP_TENSOR_MD_SPLIT) != 0;   // Q4B: a split lm_head (MDSPLIT=2) has the quants first, then the scales
    // the lm_head tile-row of the token (its 16 quant bytes per K tile are spread over the whole row, so all of it is read): in L2 when the hint of md_vs_token_hint fetched this token
    // (VTCM would be no help: scalar reads of VTCM are slower than reads of L2 lines)
    // DMACOH[w]: static lm_head weights (tile row of the next token): never written by the batch
    const uint8_t * erow = (const uint8_t *) (uintptr_t) (W->data + (uint64_t) (tok / 32) * sp->trow);
    const bool armdma = (ctx->md_tail2 & HTP_T2_ARMDMA) != 0;
    if (armdma) {   // the row from the VTCM staging area (the hint's UDMA, or moved here); the dequant writes the slot (VTCM) directly: no cache access to DDR or the heap
        uint8_t * buf = (md_arow.valid && md_arow.tok == tok) ? md_arow.buf : md_arow_buf(ctx, sp, 0);
        if (!buf) { sp->reason = 120; return false; }
        if (!(md_arow.valid && md_arow.tok == tok)) {
            dma_queue * q = ctx->dma[0];
            if (md_arow.pend || md_tailq.n || dma_queue_depth(q) != 0) { sp->reason = 121; return false; }
            dma_queue_push(q, dma_make_data(buf, (uint64_t) (uintptr_t) erow), sp->trow, sp->trow, sp->trow, 1);
            dma_queue_pop(q);
            md_arow.n_sync++;
        } else md_arow.n_hit++;
        md_arow.valid = 0;
        erow = buf;
    } else
    hex_l2fetch_exact((const void *) erow, sp->trow);   // a different token than the hint (or none): fetched here
    float * const ey = armdma ? e : sp->ebuf;
    if ((ctx->md_f2 & HTP_F2_PARTAIL) && nk >= 2 * MD_SS_NW) {   // (plan step.arm_par): the K tiles of the row split over the op workers (awake here on both arm paths); the same scalar code per element
        struct md_embd_job ej = { erow, nk, split, r, ey };
        work_queue_run(ctx->work_queue, md_vs_embd_thread, &ej, MD_SS_NW);
    } else
    for (uint32_t kt = 0; kt < nk; kt++) md_vs_embd_tile(erow, nk, split, kt, r, ey + kt * 32);
    if (!armdma) {
        const HVX_Vector * vs = (const HVX_Vector *) sp->ebuf; HVX_Vector * vd = (HVX_Vector *) e;
        for (uint32_t i = 0; i < sp->tens[sp->t_embd].size / 128; i++) vd[i] = vs[i];
    }
    md_diag(MD_DS_ARM_STAGE, 4, 0, 0);   // stage 4: embedding done
    sp->tm[2] = (uint32_t) (HAP_perf_get_qtimer_count() - t0);
    // position, K/V cells, mask
    if (T[sp->t_pos].ne[0] == 4) {   // Q35IDLE: M-RoPE text position [p, p, p, 0] -> [p + 1, p + 1, p + 1, 0]
        int32_t * pp = (int32_t *) (uintptr_t) T[sp->t_pos].data;
        if (pp[1] != pp[0] || pp[2] != pp[0] || pp[3] != 0) { sp->reason = 110; return false; }
        pp[0] += 1; pp[1] += 1; pp[2] += 1;
    } else
    *(int32_t *) (uintptr_t) T[sp->t_pos].data += 1;
    for (uint32_t k = 0; k < sp->n_idx; k++) *vidx[k] = idx_new;
    m[idx_new] = 0x0000;
    // snapshot of every host-written input of the next step (the batch's final L2 flush writes the patches back).
    // After a committed step the other inputs were just verified equal to their snapshot: only the patched ones change.
    // (the patched inputs need no copy: their reference is the private slot of the armed step, see md_vs_ref)
    for (uint32_t j = 0; j < sp->n_in; j++) {
        if (from_private || sp->patched[j]) continue;
        const struct htp_tensor * t = &T[sp->in_t[j]];
        // DMACOH[host]: snapshot of the planned step inputs, written by the host (fastrpc cache maintenance before the batch)
        memcpy(sp->snap + sp->snap_off[j], (const void *) (uintptr_t) t->data, hex_align_up(t->size, 128));
    }
    sp->snap_len = sp->snap_cap;
    sp->idx_new  = (uint32_t) idx_new;
    md_diag(MD_DS_ARM_STAGE, 5, 0, 0);   // stage 5: K/V save
    // K/V cells the next step overwrites (saved while the response goes out; waited for at the start of the step)
    sp->tm[3] = (uint32_t) (HAP_perf_get_qtimer_count() - t0);
    sp->rs_par_next = (ctx->md_rs_par ^ (sp->rspp ? 1u : 0u)) & 1u;   // Q35IDLE RSPP: the next step reads what this one wrote
    sp->tok      = tok;
    sp->armed    = true;
    sp->reason   = 0;
    sp->arm_ticks = (uint32_t) (HAP_perf_get_qtimer_count() - t0);
    return true;
}

// save (before the step) or restore (after a rejected step) the K/V cells idx_new; wait = drain the queue
// the reference bytes of host input j for the armed step: a patched input is the private slot the armed step read (slot ipar), every other input is the snapshot of the host's own values
static inline const uint8_t * md_vs_ref(const struct htp_context * ctx, const struct md_vs_state * sp, uint32_t j) {
    return sp->patched[j] ? ctx->pf->islot + (size_t) sp->ipar * (ctx->pf->islot_bytes / 2) + sp->slot_off[j] : sp->snap + sp->snap_off[j];
}
static bool md_vs_match(struct htp_context * ctx, struct md_vs_state * sp, const struct htp_opbatch_req * req) {
    if (req->n_ops != sp->n_ops || req->n_tensors != sp->n_tens || req->n_bufs != sp->n_bufs) { sp->reason = 1; return false; }
    if (!(req->md_flags & HTP_MD_SAMEBATCH) || req->md_rsv != sp->plan_id) { sp->reason = 2; return false; }
    if ((req->md_flags | HTP_MD_SAMEBATCH) != (sp->req.md_flags | HTP_MD_SAMEBATCH) ||
        (req->md_flags2 & ~HTP_MD2_NOARM) != (sp->req.md_flags2 & ~HTP_MD2_NOARM) || req->md_pf_vtcm != sp->req.md_pf_vtcm ||
        req->md_qcap != sp->req.md_qcap || req->n_traces != sp->req.n_traces) { sp->reason = 3; return false; }
    if (sp->rspp && (req->md_idle_rsv & 1u) != sp->rs_par_next) { sp->reason = 5; return false; }   // Q35IDLE RSPP parity
    // the host-written inputs, by DMA (no stale L2 lines) into VTCM, compared with HVX against the snapshot
    if (sp->snap_cap > ctx->vtcm_size) { sp->reason = 4; return false; }
    dma_queue * q = ctx->dma[0];
    for (uint32_t j = 0; j < sp->n_in; j++) {
        const struct htp_tensor * t = &sp->tens[sp->in_t[j]];
        const uint32_t n = hex_align_up(t->size, 128);
        dma_queue_push(q, dma_make_data(ctx->vtcm_base + sp->snap_off[j], t->data), n, n, n, 1);
    }
    for (uint32_t j = 0; j < sp->n_in; j++) dma_queue_pop(q);
    for (uint32_t j = 0; j < sp->n_in; j++) {
        const struct htp_tensor * t = &sp->tens[sp->in_t[j]];
        const uint32_t nv = t->size / 128;   // exact extent: the padding after the tensor (up to the 128-B alignment) belongs to a neighbouring tensor or is unused
        const HVX_Vector * va = (const HVX_Vector *) md_vs_ref(ctx, sp, j);
        const HVX_Vector * vb = (const HVX_Vector *) (ctx->vtcm_base + sp->snap_off[j]);
        HVX_Vector acc = Q6_V_vzero();
        for (uint32_t i = 0; i < nv; i++) acc = Q6_V_vor_VV(acc, Q6_V_vxor_VV(va[i], vb[i]));
        HVX_VectorAlias u; u.v = acc;
        uint32_t any = 0;
        for (int l = 0; l < 32; l++) any |= u.w[l];
        if (!any && (t->size & 127) && memcmp(md_vs_ref(ctx, sp, j) + nv * 128, ctx->vtcm_base + sp->snap_off[j] + nv * 128, t->size & 127) != 0) any = 1;
        if (any) {
            sp->reason = 10 + j;
            const uint8_t * a8 = (const uint8_t *) va, * b8 = (const uint8_t *) vb;
            uint32_t k = 0;
            while (k < t->size && a8[k] == b8[k]) k++;
            sp->miss_off = k | (sp->in_t[j] << 16);
            k &= ~3u;
            sp->miss_a = k + 4 <= t->size ? *(const uint32_t *) (a8 + k) : a8[k];
            sp->miss_b = k + 4 <= t->size ? *(const uint32_t *) (b8 + k) : b8[k];
            return false;
        }
    }
    return true;
}

// wait for the host's next request: 1 = got one, 0 = none (timeout / release / kill), -1 = queue error
static int md_vs_wait(struct htp_context * ctx, struct htp_opbatch_req * req, struct dspqueue_buffer * dbuf) {
    const uint64_t t0 = HAP_perf_get_qtimer_count();
    while (true) {
        uint32_t n_dbufs = 1, flags = 0, r_size = sizeof(*req);
        const uint64_t t_call = HAP_perf_get_qtimer_count();
        int err = dspqueue_read_noblock(ctx->dsp_queue, &flags, 1, &n_dbufs, dbuf, r_size, &r_size, (uint8_t *) req);
        if (err == 0) {
            if (ctx->spec) ctx->spec->tm[0] = (uint32_t) (HAP_perf_get_qtimer_count() - t_call);
            if (r_size < sizeof(*req) || n_dbufs != 1) {
                FARF(ERROR, "memdec spec: invalid request : size %u n-dbufs %u", r_size, n_dbufs);
                return 0;
            }
            return 1;
        }
        if (err != AEE_EWOULDBLOCK) {
            FARF(ERROR, "memdec spec: dspqueue_read_noblock failed: 0x%08x", (unsigned) err);
            return -1;
        }
        if (ctx->vtcm_needs_release || atomic_load(&ctx->killed) || atomic_load(&ctx->md_unmap_req)) return 0;   // DEV2: give up (K/V restore + flush) before the host unmaps
        if (!(ctx->md_tail & HTP_TAIL_VARM) && HAP_perf_get_qtimer_count() - t0 > MD_SPEC_GATE_TICKS) return 0;   // VARM: the armed step waits for its request (the host may take long between tokens); only a kill / unmap ends the wait
        hex_pause();
    }
}

static void process_opbatch(struct htp_context * ctx, const struct htp_opbatch_req * req, const struct dspqueue_buffer * dbuf);

// MDSELFRUN (declared diagnostic; host env GGML_HEXAGON_MDSELFRUN=<start>:<n> -> htp_opbatch_req.md_selfrun on the trigger batch only). The pure-NPU decode loop: the trigger
// batch is matched and committed as usual, but neither V nor the response is published; the next n armed steps resolve themselves (no md_vs_wait, no md_vs_match: the armed
// inputs are the step), each one logs its token and arms the next from its own arg-max. After the n-th step nothing is armed, the log goes into the L area of the trigger
// batch and the trigger's response (V + records) is sent. Steps are otherwise unchanged (same ops, streamed bytes, on-DSP arg-max, K/V writes, end-of-step cache maintenance).
// Off (md_selfrun == 0 on every request): one load and compare per armed step.
static struct {
    uint32_t left;                  // self-resolved steps still to run (0 = no window)
    uint32_t n, n_ent, end;         // steps requested, log entries, end word (HTP_SR_* layout)
    int32_t  tok0;                  // token of the trigger step (published in V at the end)
    uint32_t * log;                 // HTP_SR_EW words per entry (DSP heap, allocated at the trigger)
    struct htp_opbatch_req req;     // the trigger request (its seq, flags, ban list) and batch buffer (L area, result words)
    struct dspqueue_buffer dbuf;
} md_sr;

// run the armed step; returns false on a queue error
static bool md_vs_run_inner(struct htp_context * ctx);
static bool md_vs_run(struct htp_context * ctx) {
    atomic_store(&ctx->md_vs_busy, 1u);
    const bool r = md_vs_run_inner(ctx);
    atomic_store(&ctx->md_vs_busy, 0u);
    return r;
}
MD_HOT(020) static bool md_vs_run_inner(struct htp_context * ctx) {
    struct md_vs_state * sp = ctx->spec;
    sp->armed = false;
    const struct htp_opbatch_req * oreq = &sp->req;
    const uint32_t n_ops = sp->n_ops, n_bufs = sp->n_bufs, n_tens = sp->n_tens;
    const bool varm = (oreq->md_tail & HTP_TAIL_VARM) != 0;
    const bool lslot = varm && (oreq->md_tail & HTP_TAIL_LSLOT) != 0;
    struct htp_tensor yc = sp->run ? sp->run[sp->t_logits] : sp->tens[sp->t_logits];   // the logits of the step being committed (where the armed step wrote them); the chained arm below redirects the table to the next L area
    const uint32_t lc = sp->lseq;
    struct htp_tensor * tens = sp->run;   // VARM: the armed inputs live in the private slots
    struct htp_op_desc * ops = sp->ops;
    struct htp_buf_desc * bufs = sp->bufs;
    struct htp_prof_desc * pds = sp->pds;

    const uint64_t md_t_start = HAP_perf_get_qtimer_count();
    md_l2z_ctx = ctx;
    md_l2p_at(0, ctx->pf);
    ctx->md_flags   = oreq->md_flags | HTP_MD_SAMEBATCH;
    ctx->md_qcap    = oreq->md_qcap & 0x3fffffffu;
    ctx->md_warm    = oreq->md_qcap >> 30;   // memdec
    ctx->md_flags2  = oreq->md_flags2 & ~HTP_MD2_NOARM;
    ctx->md_f2      = oreq->md_f2;   // memdec F2
    ctx->md_ring    = oreq->md_ring;   // memdec
    ctx->md_tail    = oreq->md_tail;   // memdec TAIL
    ctx->md_tail2   = oreq->md_tail2;  // MX: HTP_T2_*
    ctx->md_apoll   = oreq->md_tail2_rsv;   // agent poll word
    ctx->md_decode  = oreq->md_ring_rsv & 1u;
    ctx->md_sd      = (oreq->md_ring_rsv >> 1) & 0x1fu;
    ctx->md_popt    = (oreq->md_ring_rsv >> 6) & 0x1fu;
    ctx->md_cwb     = ((oreq->md_ring_rsv >> 11) & 0xffu) << 12;
    ctx->md_grb     = ((oreq->md_ring_rsv >> 19) & 0x1ffu) << 12;
    ctx->md_islot   = oreq->md_qtab_rsv;
    ctx->md_sres    = oreq->md_sres;
    ctx->md_dv      = (oreq->md_ring_rsv >> 28) & 0xfu;
    md_l2all = ((oreq->md_f2 & HTP_F2_L2ALL) && ctx->md_decode) ? 1u : 0u;   // plan step.l2all / step.ord l2all: decode batches only (the planned-step request)
    ctx->md_idle    = oreq->md_idle;   // memdec Q35IDLE
    ctx->md_rs_par  = sp->rs_par_next;   // Q35IDLE RSPP: the armed step reads the state the last step wrote
    ctx->md_leaf    = oreq->md_leaf;   // memdec
    ctx->md_inj     = oreq->md_leaf_rsv;
    md_tl_cp(ctx, 10);
    ctx->md_plan_id = sp->plan_id;
    ctx->md_fask_blocks = oreq->md_rsv2;
    {
        uint32_t r = oreq->md_pf_vtcm & ~4095u;
        if (r > ((ctx->md_ring & HTP_RING_BIG2) ? ctx->vtcm_size_total - 512 * 1024 : (ctx->md_f2 & HTP_F2_BIGRING) ? ctx->vtcm_size_total / 8 * 7 : ctx->vtcm_size_total / 4 * 3)) r = 0;   // BIG2 //
        ctx->vtcm_size = ctx->vtcm_size_total - r;
        ctx->pf_size   = r;
        ctx->pf_base   = r ? ctx->vtcm_base + ctx->vtcm_size : NULL;
        if (!r) ctx->md_flags &= ~HTP_MD_XPF;
    }
    struct profile_data batch_prof;
    profile_start(HTP_PROF_BASIC, &batch_prof);
    memset(ctx->trace, 0, sizeof(ctx->trace));
    // L2 is clean: the previous batch ended with a full flush + invalidate (this also wrote the patched inputs back)
    memset(ctx->dirty_ranges, 0, sizeof(ctx->dirty_ranges)); ctx->dirty_hi = 0;
    // (GGML_HEXAGON_MDL2Z, request word md_selfrun_rsv bits 29 / 30): the armed step's L2 is warm (keepl2 / l2_end ranges never invalidate it), so the
    // l2fetch of the whole unified block (173-200 KiB: stacks at full depth, queues) and of the op batch copy only refills lines the step does not need
    if (!((md_l2p.cfg >> 29) & 1u)) hex_l2fetch_block(ctx, ctx->footprint);
    if ((ctx->md_flags & HTP_MD_OPPF) && !((md_l2p.cfg >> 30) & 1u)) {
        hex_l2fetch_block(ops, sizeof(struct htp_op_desc) * n_ops);
    }
    const uint64_t t_kv0 = HAP_perf_get_qtimer_count();
    if (sp->kv_pending) { dma_queue_flush(ctx->dma[0]); sp->kv_pending = false; }   // K/V cells saved before they are overwritten
    sp->tm[4] = (uint32_t) (HAP_perf_get_qtimer_count() - t_kv0);
    md_tl_cp(ctx, 11);
    const uint64_t md_ap11 = HAP_perf_get_qtimer_count();   // armed-step prologue split (record 187)

    struct htp_ops_context * octx = &ctx->octx;
    memset(octx, 0, sizeof(*octx));
    octx->n_threads     = ctx->n_threads;
    octx->n_threads_div = ctx->n_threads_div;
    octx->ctx           = ctx;
    mdev_group_init(ctx, oreq);
    work_queue_wakeup(ctx->work_queue);
    if (ctx->hmx_queue && !ctx->md_hmx_awake) { hmx_queue_wakeup(ctx->hmx_queue); ctx->md_hmx_awake = true; }   // memdec F3
    md_f2_l2w(ctx);   // memdec F2 (md_f2 of the batch that armed this step)
    md_tl_cp(ctx, 12);
    const uint64_t md_ap12 = HAP_perf_get_qtimer_count();   // armed-step prologue split (record 187)
    if (ctx->pf && ctx->pf->pause_wait && (ctx->md_tail & HTP_TAIL_FASTACK)) atomic_store_explicit(&ctx->pf->ack_now, 1u, memory_order_release);
    if (ctx->pf && ctx->pf->pause_wait) md_pf_pause_wait(ctx);   // deferred pause ack of the previous step (no-op otherwise)
    md_tl_cp(ctx, 13);
    if (ctx->md_flags & HTP_MD_XPF) {
        md_pf_init(ctx);
        md_pf_batch_begin(ctx, ops, n_ops, tens);
    }
    // the arena of the armed step = the table of its host batch, imports from the private slots (md_arena_rearm); a failure ends the step like any arena bind failure
    if (ctx->pf) {
        const uintptr_t il = (uintptr_t) ctx->pf->islot, ih = il + ctx->pf->islot_bytes;
        md_arena_rearm(ctx, tens, il, ih);
        md_arena_bind(ctx, tens);
    }
    md_tl_cp(ctx, 14);
    const uint64_t md_ap14 = HAP_perf_get_qtimer_count();   // armed-step prologue split (record 187)
    octx->status  = HTP_STATUS_OK;
    octx->md_tens = tens;
    ctx->md_amax_valid = false;
    ctx->md_amax_op    = (int32_t) sp->lm_op;
    ctx->md_amax_nban  = oreq->md_n_ban < HTP_MD_MAX_BAN ? oreq->md_n_ban : HTP_MD_MAX_BAN;
    memcpy(sp->ban, oreq->md_ban, sizeof(sp->ban));
    ctx->md_amax_ban   = sp->ban;
    struct md_loop L;
    md_trc_batch_begin(ctx, n_ops);   // the armed step is a decode batch like the normal path (diag.trace / diag.ledger)
    md_led_batch_begin(ctx, n_ops, (oreq->md_tail_rsv >> 9) & 1u);   // diag.ledger = bit 9 (MDARENA word layout of the plan loader)
    md_loop_init(ctx, tens, ops, n_ops, &L);
    { const bool md_dect = L.dect;   // the per-batch MDDECT arrays of the Qwen3.5 records start empty on the armed path too (md_q_dect_append)
      if (md_dect && md_ss.q) { memset(md_q.w_next, 0, sizeof(md_q.w_next)); memset(md_q.cv_s, 0, sizeof(md_q.cv_s)); memset(md_q.w_call, 0, sizeof(md_q.w_call)); memset(md_q.w_ntile, 0, sizeof(md_q.w_ntile)); memset(md_q.tf, 0, sizeof(md_q.tf)); memset(md_q.tl, 0, sizeof(md_q.tl)); memset(md_q.pb, 0, sizeof(md_q.pb)); memset(md_q.hk_c, 0, sizeof(md_q.hk_c)); memset(md_q.hk_s, 0, sizeof(md_q.hk_s)); memset(md_q.hk_d, 0, sizeof(md_q.hk_d)); memset(md_q.fa_t, 0, sizeof(md_q.fa_t)); memset(md_q.cvop, 0, sizeof(md_q.cvop)); memset(md_q.post_t, 0, sizeof(md_q.post_t)); memset(md_q.cv_c, 0, sizeof(md_q.cv_c)); memset(md_q.cv_a, 0, sizeof(md_q.cv_a)); memset(md_q.cv_b, 0, sizeof(md_q.cv_b)); memset(md_q.cv_n, 0, sizeof(md_q.cv_n)); }
    }
    const uint64_t md_t_loop0 = HAP_perf_get_qtimer_count();
    sp->tm[5] = (uint32_t) (md_t_loop0 - md_t_start);
    md_tl_cp(ctx, 15);
    const uint32_t gate = lslot ? n_ops : sp->gate_op;   // LSLOT: the armed step writes into the L area, nothing waits for the host before lm_head
    // the logits row is part of the bytes every decode step must produce (the bound counts vocab x 4 B per step), so the armed step stores it
    // in token mode too (the HVX store path into the L area of the batch buffer, as the full-logits plans; written back by the end-of-step L2 clean). The on-DSP arg-max, LSLOT and
    // the V protocol stay; md_logits_skip (matmul-ops.c: the lm_head consumer's store skip) is never set.
    // L2R: plan step.logits_out "none" (token mode only; request word md_selfrun_rsv bit 28): the armed step keeps the logits on the NPU (no row store, no
    // logits UDMA); only the on-DSP arg-max token reaches the host. Identity runs use the full-logits twins.
    ctx->md_logits_skip = (md_l2p.cfg >> 28) & 1u && (oreq->md_idle & HTP_IDLE_LTOKEN) && (oreq->md_tail & HTP_TAIL_VPROTO) && lslot;
    md_in_armed = 1;   // a4k23: diagnostics that only make sense on the host step (MDFACHK)
    md_run_ops(ctx, bufs, n_bufs, tens, ops, n_ops, pds, 0, gate, &L);
    md_in_armed = 0;

    // gate: the outputs may be written once the host has sent its next request (it has read the last ones)
    struct htp_opbatch_req req;
    struct dspqueue_buffer dbuf;
    md_vs_token_hint(ctx, sp);
    const bool ltok = lslot && (ctx->md_idle & HTP_IDLE_LTOKEN) && (ctx->md_tail & HTP_TAIL_VPROTO);
    const int32_t ctok = ltok ? md_vs_fused_tok(ctx, sp) : -1;   // the committed step's greedy token (token mode); none = a failure with a reason, never the logits
    if (ltok && (ctok < 0 || (uint32_t) ctok >= yc.ne[0])) md_ss_fail(ctx, 96, (uint32_t) ctok, yc.ne[0]);
    ctx->md_logits_skip = false;
    md_l2p_at(1, ctx->pf);
    const uint64_t tg0 = HAP_perf_get_qtimer_count();
    const bool sr_self = md_sr.left != 0;   // MDSELFRUN: a self-resolved step (no host request; the trigger's request stands in for its flags and ban list)
    int got;
    if (__builtin_expect(sr_self, 0)) { req = md_sr.req; dbuf = md_sr.dbuf; got = 1; }
    else got = md_vs_wait(ctx, &req, &dbuf);
    md_tailq_settle(ctx);   // RZ3: the logits UDMA and the hint's UDMA are popped before any other use of dma[0] (or a VTCM release)
    md_l2p_at(2, ctx->pf);
    const uint64_t tg1 = HAP_perf_get_qtimer_count();
    sp->gate_ticks = (uint32_t) (tg1 - tg0);
    md_tl_at(24, tg0); md_tl_at(25, tg1);
    if (got > 0) {
        md_in_armed = 1;
        md_run_ops(ctx, bufs, n_bufs, tens, ops, n_ops, pds, gate, n_ops, &L);
        md_in_armed = 0;
    }
    md_tailq_settle(ctx);   // a logits UDMA of the ops after the gate
    md_arena_end(ctx, tens);   // the armed step's arena (md_arena_rearm)
    { extern void md_sr_cur_end(struct htp_context * ctx); md_sr_cur_end(ctx); }   // after md_arena_end: the read-backs land in the dead arena by real DMA (no arena copy rule)
    const uint64_t md_t_ops = HAP_perf_get_qtimer_count();
    md_tl_begin(ctx, md_t_ops);   // memdec TAIL trace: the last boundary is complete, the next one opens here
    md_trc_batch_end(ctx->pf != NULL);   // (armed step)
    md_led_batch_end();
    if (ctx->pf) {
        if (got > 0 && ctx->pf->cont && !md_ss.live && octx->status == HTP_STATUS_OK) md_pf_batch_end_cont(ctx);   // stream engine continuation (see process_opbatch)
        else md_pf_batch_end(ctx);
        md_tl_cp(ctx, 1);
        if (atomic_load(&ctx->pf->err)) {
            md_rsp_fail = (uint32_t) atomic_load(&ctx->pf->err) | ((atomic_load(&md_ss.abort_site) & 0xffffu) << 16);
            htp_ops_context_set_status(octx, HTP_STATUS_INTERNAL_ERR);
            atomic_store(&ctx->pf->err, 0);
        }
    }

    sp->tt[0] = (uint32_t) (HAP_perf_get_qtimer_count() - md_t_ops);
    const uint64_t t_ma = HAP_perf_get_qtimer_count();
    const bool match = got > 0 && (sr_self || (octx->status == HTP_STATUS_OK && md_vs_match(ctx, sp, &req)));   // MDSELFRUN: a self step is its own match (a failed one ends the window below)
    // MDSELFRUN: the trigger is a committed armed step in token mode; the last self step (or a failed one, or a VTCM release / kill) arms nothing
    const bool sr_trig = !sr_self && match && __builtin_expect(req.md_selfrun != 0, 0) && ltok;
    const bool sr_stop = sr_self && (md_sr.left <= 1 || octx->status != HTP_STATUS_OK || ctx->vtcm_needs_release || atomic_load(&ctx->killed));
    const uint64_t t_mb = HAP_perf_get_qtimer_count();
    // A request that is not the armed step (other token, or a batch of another kind such as the end-of-run batch) is a miss: the armed version is dropped (nothing was published, V stays),
    // the request runs as a normal step below (rerun); the stream is continuous (the dropped step completed its stream items).
    // The step is the host's batch: arm the following one before the outputs are flushed.
    bool armed = false;
    if (match && !(req.md_flags2 & HTP_MD2_NOARM) && !md_dr_due(ctx) && !sr_stop) {   // MDFAILINJ=6: from <step> on the armed path stops arming, so the next host batch runs unarmed and replays (process_opbatch)
        if (lslot) {
            const uint32_t pbl = hex_align_up(sizeof(struct htp_buf_desc) * n_bufs + sizeof(struct htp_tensor) * n_tens + sizeof(struct htp_op_desc) * n_ops + sizeof(struct htp_prof_desc) * n_ops + HTP_MD_RES_WORDS * sizeof(uint32_t), 4096);
            sp->lbuf = NULL; sp->lbytes = 0;
            if (dbuf.size > pbl && !((uintptr_t) dbuf.ptr & 127)) { sp->lbuf = (uint8_t *) dbuf.ptr + pbl; sp->lbytes = dbuf.size - pbl; sp->lseq = (uint32_t) req.seq; }
        }
        armed = md_vs_arm(ctx, &req, bufs, tens, ops, true);
        if (!armed) sp->n_arm_fail++;
    }
    sp->tt[2] = (uint32_t) (HAP_perf_get_qtimer_count() - md_t_ops);
    const uint64_t t_mc = HAP_perf_get_qtimer_count();
    bool sr_quiet = false;   // MDSELFRUN: no V, no response for this step
    if (__builtin_expect(sr_trig || sr_self, 0)) {
        if (sr_trig && armed) {   // window start: entry 0 = the trigger step
            const uint32_t n = req.md_selfrun;
            free(md_sr.log);
            md_sr.log = (uint32_t *) malloc((size_t) (n + 1) * HTP_SR_EW * sizeof(uint32_t));
            if (md_sr.log) { md_sr.left = n; md_sr.n = n; md_sr.n_ent = 0; md_sr.end = 0; md_sr.tok0 = ctok; md_sr.req = req; md_sr.dbuf = dbuf; sr_quiet = true; }
        }
        if (md_sr.log && (sr_quiet || sr_self)) {
            uint32_t * e = md_sr.log + (size_t) md_sr.n_ent * HTP_SR_EW;
            e[0] = (uint32_t) ctok; e[1] = (uint32_t) t_mc; e[2] = (uint32_t) (md_t_ops - md_t_start);
            md_sr.n_ent++;
        }
        if (sr_self) {
            md_sr.left--;
            if (md_sr.left && !armed) { md_sr.end = octx->status != HTP_STATUS_OK ? (2u | (octx->status << 8)) : (ctx->vtcm_needs_release || atomic_load(&ctx->killed)) ? 3u : (1u | (sp->reason << 8)); md_sr.left = 0; }
            sr_quiet = md_sr.left != 0;
        }
    }
    if (!sr_quiet && sr_self) {   // MDSELFRUN window end: the log into the trigger's L area (DRAM, the host invalidates it), then V + response of the trigger batch as usual
        const uint32_t pbl = hex_align_up(sizeof(struct htp_buf_desc) * n_bufs + sizeof(struct htp_tensor) * n_tens + sizeof(struct htp_op_desc) * n_ops + sizeof(struct htp_prof_desc) * n_ops + HTP_MD_RES_WORDS * sizeof(uint32_t), 4096);
        const uint32_t need = (HTP_SR_HDR + md_sr.n_ent * HTP_SR_EW) * sizeof(uint32_t);
        if (dbuf.size >= pbl + need) {
            uint32_t * L = (uint32_t *) ((uint8_t *) dbuf.ptr + pbl);
            L[1] = md_sr.n; L[2] = md_sr.n_ent; L[3] = md_sr.end; L[4] = 0; L[5] = 0;
            memcpy(L + HTP_SR_HDR, md_sr.log, (size_t) md_sr.n_ent * HTP_SR_EW * sizeof(uint32_t));
            L[0] = HTP_SR_MAGIC;
            hex_l2flush((void *) L, need);
        }
        free(md_sr.log); md_sr.log = NULL;
    }
    if (sr_quiet) {
        // window running: nothing is published
    } else if (sr_self) {
        const uint32_t pb = sizeof(struct htp_buf_desc) * n_bufs + sizeof(struct htp_tensor) * n_tens + sizeof(struct htp_op_desc) * n_ops + sizeof(struct htp_prof_desc) * n_ops;
        if ((ctx->md_tail & HTP_TAIL_VPROTO) && dbuf.size >= pb + HTP_MD_RES_WORDS * sizeof(uint32_t)) md_v_commit_tok(ctx, (volatile uint32_t *) ((uint8_t *) dbuf.ptr + pb), req.seq, lc, md_sr.tok0);
    } else
    if (match && (ctx->md_tail & HTP_TAIL_VPROTO) && req.md_flags) {   // resolve succeeded: commit version req.seq (V) once its logits are in DRAM
        const uint32_t pb = sizeof(struct htp_buf_desc) * n_bufs + sizeof(struct htp_tensor) * n_tens + sizeof(struct htp_op_desc) * n_ops + sizeof(struct htp_prof_desc) * n_ops;
        if (dbuf.size >= pb + HTP_MD_RES_WORDS * sizeof(uint32_t)) {
            if (ltok) md_v_commit_tok(ctx, (volatile uint32_t *) ((uint8_t *) dbuf.ptr + pb), req.seq, lc, ctok);   // token mode (no logits flush)
            else md_v_commit(ctx, (volatile uint32_t *) ((uint8_t *) dbuf.ptr + pb), lslot ? &yc : &sp->tens[sp->t_logits], req.seq, lslot ? lc : HTP_MD_LSLOT_NONE);
        }
    }
    const bool md_defer = armed && (ctx->md_f2 & HTP_F2_DEFERPW) && ctx->pf && ctx->pf->pause_wait && !md_ss.live;   // (see process_opbatch)
    if (ctx->pf && ctx->pf->pause_wait && !md_defer) md_pf_pause_wait(ctx);
    if (ctx->pf && ctx->pf->handover && !armed) md_pf_cont_drain(ctx);         // a miss or no following armed step: the prefetched tiles of the step after are dropped (a miss rewrites the K / V row they may hold)
    md_se_awake = md_defer;
    const uint64_t t_md = HAP_perf_get_qtimer_count();
    if (ctx->hmx_queue && !(md_defer && (ctx->md_f2 & HTP_F2_HMXKEEP))) {
        hmx_queue_suspend(ctx->hmx_queue);
        hmx_queue_flush(ctx->hmx_queue);
        ctx->md_hmx_awake = false;
    }
    if (!md_defer) work_queue_suspend(ctx->work_queue);
    const uint64_t t_me = HAP_perf_get_qtimer_count();
    sp->tt[3] = (uint32_t) (HAP_perf_get_qtimer_count() - md_t_ops);

    if (!match) {
        md_l2p.have3 = false; md_l2p.have_d = false; md_l2p.have0 = false;   // a miss reruns the step unarmed: no complete armed step to report
        sp->miss_reason = got > 0 ? sp->reason : 200;
        md_l2_warm = false;
        qurt_mem_cache_clean((qurt_addr_t) 0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
        if (got > 0 && ctx->pf && sp->reason >= 10) {   // an input mismatch (not a batch of another kind: that one never copied the inputs): no K/V restore, the real step must write the cell the armed step wrote (equal K/V row index), else this is an error
            for (uint32_t j = 0; j < sp->n_in; j++) for (uint32_t k = 0; k < sp->n_idx; k++) {
                if (sp->in_t[j] != sp->t_idx[k]) continue;
                int64_t rv, sv;
                memcpy(&rv, ctx->vtcm_base + sp->snap_off[j], sizeof(rv));
                memcpy(&sv, md_vs_ref(ctx, sp, j), sizeof(sv));
                if (rv != sv) md_pf_fail(ctx->pf, 30, (uint32_t) rv);
            }
        }
        if (got > 0) { sp->n_miss++; sp->consec_miss++; }
        // on the Qwen3.5 step engine the state version of a step is ver0 + its stream step index, and the agent tail of the armed step has already
        // prefetched records of the step after it from the version the armed step wrote. The host's step must read the version the armed step read: the stream is ended
        // (body retired, prefetched tail abandoned, counted in record 132) and the host's step starts a fresh stream with its own parity. Never a continued stream after a miss.
        // (the drop itself runs in md_pf_batch_begin of the host's batch, where the agent thread is awake again: md_q_can_continue is false while miss_drop is set)
        if (md_ss.q && md_ss.live) { md_q.miss_drop = 1; sp->n_miss_drop++; }
        ctx->md_t_last_batch = HAP_perf_get_qtimer_count();
        md_rsp_fail = 0;   // the armed step answers nothing on a miss; the request below carries its own word
        if (got > 0) process_opbatch(ctx, &req, &dbuf);
        return got >= 0;
    }
    sp->n_commit++;
    sp->consec_miss = 0;
    if ((md_l2_may_keep(ctx) || md_l2_may_keep_se(ctx)) && octx->status == HTP_STATUS_OK) {   // the next armed step reads its inputs from the private slots and the unpatched ones are verified equal to their snapshot: nothing to invalidate
        qurt_mem_cache_clean((qurt_addr_t) 0, 0, QURT_MEM_CACHE_FLUSH_ALL, QURT_MEM_DCACHE);
        md_l2_warm = true;
    } else if (md_l2_may_keep_code(ctx) && octx->status == HTP_STATUS_OK) {   // (step.l2_end ranges): ranged maintenance only
        md_l2_code_end(ctx, tens, n_tens, &yc);
        md_l2_warm = false;
    } else {
        qurt_mem_cache_clean((qurt_addr_t) 0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
        md_l2_warm = false;
    }
    md_l2p_at(3, ctx->pf);
    if (got > 0 && md_l2p.cfg != req.md_selfrun_rsv) md_l2p_cfg(req.md_selfrun_rsv);
    const uint64_t t_mf = HAP_perf_get_qtimer_count();
    htp_mdev_group_barrier(octx);
    profile_stop(HTP_PROF_BASIC, &batch_prof);
    if (sr_quiet) {   // MDSELFRUN: no response inside the window
        ctx->md_t_last_batch = HAP_perf_get_qtimer_count();
        return true;
    }

    struct htp_opbatch_rsp rsp;
    memset(&rsp, 0, sizeof(rsp));
    rsp.seq          = req.seq;
    rsp.status       = octx->status;
    rsp.n_bufs       = n_bufs;
    rsp.n_tensors    = n_tens;
    rsp.n_ops        = n_ops;
    rsp.usecs        = batch_prof.usecs;
    rsp.cycles_start = batch_prof.cycles_start;
    rsp.cycles_stop  = batch_prof.cycles_stop;
    rsp.md_armed_rsp      = armed ? 1 : 0;
    rsp.md_vs_rsv         = md_rsp_fail; md_rsp_fail = 0;

    const uint32_t b_size = sizeof(struct htp_buf_desc) * n_bufs, t_size = sizeof(struct htp_tensor) * n_tens;
    const uint32_t o_size = sizeof(struct htp_op_desc) * n_ops, p_size = sizeof(struct htp_prof_desc) * n_ops;
    uint8_t * pds_dst = (uint8_t *) dbuf.ptr + b_size + t_size + o_size;
    if (ctx->profiler && dbuf.size >= b_size + t_size + o_size + p_size) {
        memcpy(pds_dst, pds, p_size);
    }
    if (req.md_flags && dbuf.size >= b_size + t_size + o_size + p_size + HTP_MD_RES_WORDS * sizeof(uint32_t)) {
        uint32_t * res = (uint32_t *) (pds_dst + p_size);
        if (ctx->md_vbcfg & 0x00400000u)   // a4k26: MDFACHK records of armed steps (ordinal / range selection checks them too) on the armed response, as on a host batch
        { extern uint32_t md_fa_rec[][7], md_fa_rec_n, md_fa_chk_ord; res[HTP_MD_RES_WORDS - 1300] = md_fa_rec_n; for (uint32_t i = 0; i < md_fa_rec_n && i < 40; i++) for (uint32_t j = 0; j < 7; j++) res[HTP_MD_RES_WORDS - 1299 + i * 7 + j] = md_fa_rec[i][j]; md_fa_rec_n = 0; md_fa_chk_ord = 0; }
        const uint64_t md_t_end = HAP_perf_get_qtimer_count();
        if (!(ctx->md_tail & HTP_TAIL_STEPX) && (ctx->md_flags2 & HTP_MD2_XCONT) && ctx->pf) {   // the stream engine's continuation in the same records: handovers used, drains, tiles already issued at the last handover
            res[0] = 8; res[1] = (132u << 16) | (ctx->pf->n_hand & 0xffff); res[2] = ctx->pf->n_hand; res[3] = ctx->pf->n_drain; res[4] = ctx->pf->hand_issued;
            res[5] = (133u << 16); res[6] = sp->n_commit; res[7] = sp->n_miss; res[8] = sp->reason | (sp->cls_ok ? 0u : 0x80000000u) | (sp->cls_fail << 16);
            // record 134 (phases of the armed step, as below) and record 195: cumulative ticks the agent chain sat empty (ring / window full, nothing to issue, paused)
            res[0] = 16; res[9] = (134u << 16) | (md_vs_wr_prev > 65535u ? 65535u : md_vs_wr_prev); res[10] = (uint32_t) (tg0 - md_t_start); res[11] = (uint32_t) (tg1 - tg0); res[12] = (uint32_t) (md_t_end - tg1);
            res[13] = (195u << 16); res[14] = ctx->pf->st_ticks[1]; res[15] = ctx->pf->st_ticks[2]; res[16] = ctx->pf->st_ticks[3];
            ctx->pf->sm_on = (ctx->md_ebv[3] & 0x00100000u) != 0; if (ctx->pf->sm_on) md_sm_batches++;   // SMAP: records 260 / 261 below
            ctx->pf->dg_on = (ctx->md_ebv[3] & 0x00080000u) != 0;   // (GGML_HEXAGON_MDAGDG): records 242 / 243, cumulative
            if (ctx->pf->dg_on) { res[0] = 24; res[17] = (242u << 16); res[18] = ctx->pf->dg[0]; res[19] = ctx->pf->dg[1]; res[20] = ctx->pf->dg[2]; res[21] = (243u << 16); res[22] = ctx->pf->dg[3]; res[23] = ctx->pf->dg[4]; res[24] = ctx->pf->dg[5];
                                  res[0] = 32; res[25] = (244u << 16); res[26] = ctx->pf->wf[1]; res[27] = ctx->pf->wf[2]; res[28] = ctx->pf->wf[3]; res[29] = (245u << 16); res[30] = ctx->pf->wf[4]; res[31] = ctx->pf->wf[5]; res[32] = ctx->pf->wf[0];
                                  res[0] = 48; res[33] = (246u << 16); res[34] = ctx->pf->br_kb[1]; res[35] = ctx->pf->br_kb[2]; res[36] = ctx->pf->br_kb[3]; res[37] = (247u << 16); res[38] = ctx->pf->br_kb[4]; res[39] = ctx->pf->br_kb[5]; res[40] = ctx->pf->br_kb[0];
                                  res[41] = (248u << 16); res[42] = ctx->pf->br_tk[1]; res[43] = ctx->pf->br_tk[2]; res[44] = ctx->pf->br_tk[3]; res[45] = (249u << 16); res[46] = ctx->pf->br_tk[4]; res[47] = ctx->pf->br_tk[5]; res[48] = ctx->pf->br_tk[0];
                                  res[0] = 56; res[49] = (250u << 16); res[50] = ctx->pf->dx[0]; res[51] = ctx->pf->dx[1]; res[52] = ctx->pf->dx[2]; res[53] = (251u << 16); res[54] = ctx->pf->n_desc;   /* descriptors issued by the agent (cumulative), in place of the always-zero error count */ res[55] = ctx->pf->dx[4]; res[56] = ctx->pf->dx[3];   /* 2-D descriptors issued (cumulative) */
                                  res[0] = 64; res[57] = (252u << 16); res[58] = ctx->pf->bk_kb[0]; res[59] = ctx->pf->bk_kb[1]; res[60] = ctx->pf->bk_kb[2]; res[61] = (253u << 16); res[62] = ctx->pf->bk_tk[0]; res[63] = ctx->pf->bk_tk[1]; res[64] = ctx->pf->bk_tk[2];
                                  res[0] = 68; res[65] = (254u << 16); res[66] = ctx->pf->wbl_n; res[67] = ctx->pf->wbl_kb; res[68] = ctx->pf->wbl_tk; }
            if (md_oled_on) {   // OPLED: fold this step into the cumulative table, return it (records 236-238 | op; all ops, or every other op on alternate batches if the area is short)
                const uint32_t sp = md_oled_step & 1u, nn = n_ops < MD_OLED_N ? n_ops : MD_OLED_N;
                for (uint32_t o = 0; o < nn; o++) {
                    uint32_t * c = md_oled_c[o];
                    if (md_oled_sb[sp][o]) {
                        c[0] += md_oled_sb[sp][o] >> 10; c[1] += md_oled_sf[sp][o] - md_oled_t0; c[2] += md_oled_sl[sp][o] - md_oled_t0; c[3] += md_oled_sy[sp][o];
                        md_oled_sb[sp][o] = md_oled_sy[sp][o] = 0;
                    }
                    c[4] += __atomic_exchange_n(&md_oled_w[o], 0u, __ATOMIC_RELAXED);
                    c[9] += md_oled_wm[o]; md_oled_wm[o] = 0;
                    c[5]++; c[6] += md_oled_ts[o] - md_oled_t0; c[7] += md_oled_te[o] - md_oled_t0; c[8] += md_oled_ran[o];
                }
                // the result words HTP_MD_RES_WORDS - 2500 and up are fixed debug / handshake areas (md_far, the -1500 diagnostics area, md_fa_rec, gc_rec):
                // the ledger stays below them (a4k13 wrote 16 words x 197 ops into the -1500 area and the step's V was never published); the ops rotate
                // over k batches when they do not fit in one (each op's cumulative row carries its own step count)
                uint32_t w = res[0] + 1;
                const uint32_t lim = HTP_MD_RES_WORDS - 2500 - 8;
                const uint32_t room = lim > w ? (lim - w) / 16 : 0, kk = room ? (nn + room - 1) / room : 1;
                for (uint32_t o = md_oled_step % kk; room && o < nn && w + 16 <= lim; o += kk) {
                    const uint32_t * c = md_oled_c[o];
                    res[w] = (236u << 16) | o; res[w + 1] = c[0]; res[w + 2] = c[1]; res[w + 3] = c[2]; w += 4;
                    res[w] = (237u << 16) | o; res[w + 1] = c[3]; res[w + 2] = c[4]; res[w + 3] = c[5]; w += 4;
                    res[w] = (239u << 16) | o; res[w + 1] = c[9]; res[w + 2] = 0; res[w + 3] = 0; w += 4;   // the main thread's record wait (before 238: the host prints on 238 of op 0)
                    res[w] = (238u << 16) | o | (md_oled_ran[o] ? 0x8000u : 0u); res[w + 1] = c[6]; res[w + 2] = c[7]; res[w + 3] = c[8]; w += 4;
                }
                res[0] = w - 1;
            }
            if (ctx->pf->sm_on && md_sm_batches >= MD_SM_B0) {   // SMAP: cumulative non-zero bins, rotating when they do not fit: 260 | cause << 9 | op = ticks, events, batches; 261 | op = window-full ticks by consumer op
                static uint32_t rot = 0;
                const uint32_t lim = HTP_MD_RES_WORDS - 2500 - 8, nb = MD_OLED_N * (MD_SM_NC + 1);
                uint32_t w = res[0] + 1, k = 0;
                for (; k < nb && w + 4 <= lim; k++) {
                    const uint32_t b = (rot + k) % nb, op = b / (MD_SM_NC + 1), c = b % (MD_SM_NC + 1);
                    const uint32_t t = c < MD_SM_NC ? md_sm_t[op][c] : md_sm_ct[op];
                    if (!t) continue;
                    res[w] = c < MD_SM_NC ? ((260u << 16) | (c << 9) | op) : ((261u << 16) | op); res[w + 1] = t; res[w + 2] = c < MD_SM_NC ? md_sm_n[op][c] : 0; res[w + 3] = md_sm_batches - MD_SM_B0; w += 4;
                }
                rot = (rot + k) % nb; res[0] = w - 1;
            }
            if (__builtin_expect(ctx->md_ebv[0] >> 31, 0)) {   // (GGML_HEXAGON_MDBUFTRACE): window control at the batch end, marker 263, then the drain (records 262 / 263, 264 = summary)
                static uint32_t bt_b = 0, bt_rd = 0, bt_sum = 0;
                const uint32_t b0 = (ctx->md_ebv[0] >> 12) & 0xfffu, nbt = (ctx->md_ebv[0] >> 24) & 0x7fu;
                if (!md_bt) md_bt = (struct md_bt_ent *) malloc(MD_BT_MAX * sizeof(struct md_bt_ent));
                if (md_bt) {
                    md_bt_en = 1; md_bt_per = ((ctx->md_ebv[0] & 0xfffu) ? (ctx->md_ebv[0] & 0xfffu) : 10u) * 96u / 5u;   // us -> qtimer ticks (19.2 MHz)
                    bt_b++;
                    const uint64_t nw = HAP_perf_get_qtimer_count();
                    if (bt_b + 1 == b0) { md_bt_n = 0; bt_rd = 0; md_bt_t0 = nw; md_bt_lt = 0; md_bt_lk = 0xffffffffu; md_bt_put((263u << 16) | (bt_b & 0xffffu), 0, 0); __sync_synchronize(); md_bt_on = 1; }
                    else if (md_bt_on) { md_bt_put((263u << 16) | (bt_b & 0xffffu), (uint32_t) (nw - md_bt_t0), 0); if (bt_b + 1 >= b0 + nbt) md_bt_on = 0; }
                    if (!md_bt_on && bt_b + 1 > b0) {
                        const uint32_t lim = HTP_MD_RES_WORDS - 2500 - 8, nn = md_bt_n < MD_BT_MAX ? md_bt_n : MD_BT_MAX;
                        uint32_t w = res[0] + 1;
                        for (; bt_rd < nn && w + 4 <= lim; bt_rd++, w += 4) { const struct md_bt_ent * e = &md_bt[bt_rd]; res[w] = e->hdr; res[w + 1] = e->t; res[w + 2] = e->w2; res[w + 3] = e->w3; }
                        if (bt_rd == nn && !bt_sum && w + 4 <= lim) { res[w] = 264u << 16; res[w + 1] = md_bt_n; res[w + 2] = MD_BT_MAX; res[w + 3] = md_bt_per; w += 4; bt_sum = 1;
                            if (w + 4 <= lim) { res[w] = (267u << 16) | (ctx->pf->n_plan & 0xffffu); res[w + 1] = ctx->pf->ring_units * MD_PF_UNIT; res[w + 2] = (uint32_t) ctx->pf_size; res[w + 3] = ctx->pf->ring_units; w += 4; } }   // carved ring bytes, decode reserve bytes, ring units;: header low 16 bits = planned entries of the batch (n_plan)
                        res[0] = w - 1;
                    }
                }
            }
            if (ctx->md_tail2 & HTP_T2_ARMDMA) {   // record 255 (| 2: l2_end-ranges steps, ranges maintained, logits UDMAs | skipped << 16) (cumulative): hint UDMAs issued, arms that used the staged row, arms that moved the row themselves
                const uint32_t w = res[0] + 1;
                extern uint32_t md_embd_dma[2];
                if (w + 8 < HTP_MD_RES_WORDS - 2500) { res[w] = 255u << 16; res[w + 1] = md_arow.n_hint; res[w + 2] = md_arow.n_hit; res[w + 3] = md_arow.n_sync;
                                                         res[w + 4] = (255u << 16) | 1u; res[w + 5] = md_embd_dma[0]; res[w + 6] = md_embd_dma[1]; res[w + 7] = 0; res[0] = w + 7; }
                const uint32_t w2 = res[0] + 1;
                if (w2 + 4 < HTP_MD_RES_WORDS - 2500) { res[w2] = (255u << 16) | 2u; res[w2 + 1] = md_l2code_n[0]; res[w2 + 2] = md_l2code_n[1]; res[w2 + 3] = md_logd.n_dma | (md_logd.n_skip << 16); res[0] = w2 + 3; }
            }
            if (ctx->md_tail2 & (HTP_T2_FAKTS | HTP_T2_FAKTSV)) {   // record 234 (cumulative): shadow blocks rebuilt, their ticks (sum over workers), current-row patches
                extern uint32_t md_kts_stat[3];
                const uint32_t w = res[0] + 1;
                if (w + 4 < 3900) { res[w] = 234u << 16; res[w + 1] = md_kts_stat[0]; res[w + 2] = md_kts_stat[1]; res[w + 3] = md_kts_stat[2]; res[0] = w + 3; }
            }
            if (ctx->md_ebv[3] & 0x00040000u) {   // (GGML_HEXAGON_MDFAPH): records 230-233 | worker, cumulative phase cycles of the block-outer decode FA (flash-attn-ops.c md_faph)
                extern uint32_t md_faph[8][12];
                uint32_t w = res[0] + 1;
                for (uint32_t t = 0; t < 6; t++) for (uint32_t r = 0; r < 4 && w + 4 < 3900; r++, w += 4) { res[w] = ((230u + r) << 16) | t; res[w + 1] = md_faph[t][3 * r]; res[w + 2] = md_faph[t][3 * r + 1]; res[w + 3] = md_faph[t][3 * r + 2]; }
                res[0] = w - 1;
            }
        }
        if (ctx->md_tail & HTP_TAIL_STEPX) {   // statistics records: 132 stream, 133 armed steps
            res[0] = 8; res[1] = (132u << 16) | (md_ss.nrel & 0xffff); res[2] = md_ss.n_cont; res[3] = md_ss.n_fresh; res[4] = md_ss.n_drop;
            res[5] = (133u << 16); res[6] = sp->n_commit; res[7] = sp->n_miss; res[8] = sp->reason | (sp->cls_ok ? 0u : 0x80000000u) | (sp->cls_fail << 16);
            // record 134: phases of this armed step in qtimer ticks (19.2 MHz): ops run ahead, wait for the host request, resolve + arm + V + flush; header low 16 bits = duration of the previous dspqueue_write in us
            res[9] = (134u << 16) | (md_vs_wr_prev > 65535u ? 65535u : md_vs_wr_prev); res[10] = (uint32_t) (tg0 - md_t_start); res[11] = (uint32_t) (tg1 - tg0); res[12] = (uint32_t) (md_t_end - tg1);
            {   // record 135: schedule-engine blocking of this step: header low 16 = agent blocked on a consumer-release wait; words: sum over workers of ticks blocked on DMA completion (WAIT_HW), ticks blocked on counters (WAIT_SW), agent blocked on a full ring
                uint32_t hw = 0, sw = 0; for (uint32_t w = 0; w < MD_SS_NW; w++) { hw += md_ss.w_hw_ticks[w]; sw += md_ss.w_sw_ticks[w]; }
                res[13] = (135u << 16) | (md_ss.n_blocked_wait > 65535u ? 65535u : md_ss.n_blocked_wait); res[14] = hw; res[15] = sw; res[16] = (md_ss.n_blocked_ring & 0xffffu) | (md_ss.n_steal << 16);
                res[0] = 16;
                if (!L.dect) {   // records 196 (header low 16 = first index): the agent's chain-empty ticks by cause, cumulative (md_q_ce)
                    extern uint32_t md_q_ce[32];
                    uint32_t w = 17;
                    for (uint32_t b = 1; b <= 28; b += 3, w += 4) { res[w] = (196u << 16) | b; res[w + 1] = md_q_ce[b]; res[w + 2] = md_q_ce[b + 1]; res[w + 3] = md_q_ce[b + 2]; }
                    res[w] = (196u << 16) | 31u; res[w + 1] = md_q_ce[31]; res[w + 2] = hw; res[w + 3] = sw; w += 4;
                    { extern uint32_t md_q_cw[16]; for (uint32_t b = 0; b < 15; b += 3, w += 4) { res[w] = (240u << 16) | b; res[w + 1] = md_q_cw[b]; res[w + 2] = md_q_cw[b + 1]; res[w + 3] = md_q_cw[b + 2]; } }   // by waited counter (0-7 all classes, 8-15 while main is in rms_norm)
                    res[0] = w - 1;
                }
            }
            if (L.dect) {   // record 139 (diagnostic): the serial window between the last op and the response, ticks: batch end (pf), match | arm, V commit | suspends, full cache clean | rest (header low 16)
                const uint32_t a = (uint32_t) (t_ma - md_t_ops), b = (uint32_t) (t_mb - t_ma), c = (uint32_t) (t_mc - t_mb), d = (uint32_t) (t_md - t_mc), e = (uint32_t) (t_me - t_md), f = (uint32_t) (t_mf - t_me), g = (uint32_t) (md_t_end - t_mf);
                #define SAT16(x) ((x) > 0xffffu ? 0xffffu : (x))
                res[21] = (139u << 16) | SAT16(g); res[22] = SAT16(a) | (SAT16(b) << 16); res[23] = SAT16(c) | (SAT16(d) << 16); res[24] = SAT16(e) | (SAT16(f) << 16);
                res[0] = 24;
            }
            if (L.dect && L.t_dec) { res[17] = (136u << 16); res[18] = (uint32_t) (L.t_dec - md_t_loop0); res[19] = (uint32_t) (tg0 - L.t_dec); res[20] = (uint32_t) (md_t_loop0 - md_t_start); if (res[0] < 24) res[0] = 24; }   // record 136 (MDDECT diagnostic): layers, lm_head+tail, prologue (qtimer ticks)
            if (L.dect) {   // records 137: completion time of the stream of every planned op (qtimer ticks after the begin of the step), 3 ops per record, header low 16 = first op
                const uint32_t ng = md_ss_ngops(); uint32_t w = 25;
                for (uint32_t k = 0; k * 3 < ng && w + 4 < 3900; k++, w += 4) { res[w] = (137u << 16) | (k * 3); for (uint32_t j = 0; j < 3; j++) res[w + 1 + j] = k * 3 + j < ng ? md_ss.t_gop[k * 3 + j] - md_ss.t_begin : 0; }
                res[0] = w - 1;
                {   // records 138 (diagnostic): agent hook call statistics of this step: ticks with n descriptors in flight (8 bins, layers then lm_head), hook calls, ticks inside agent tiles, agent tiles
                    uint32_t v[21]; for (int a = 0; a < 2; a++) for (int b = 0; b < 8; b++) v[a * 8 + b] = md_ss.h_bin[a][b];
                    v[16] = md_ss.h_calls; v[17] = md_ss.h_tile_ticks; v[18] = md_ss.h_tile_n; v[19] = ctx->pf ? ctx->pf->lf_n : 0; v[20] = ctx->pf ? ctx->pf->lf_rows : 0;   // 19, 20: translation probe descriptors and rows (cumulative)
                    for (uint32_t r = 0; r < 7 && w + 4 < 3900; r++, w += 4) { res[w] = (138u << 16) | r; for (int j = 0; j < 3; j++) res[w + 1 + j] = v[r * 3 + j]; }
                    if (w + 4 < 3900) { res[w] = (140u << 16); res[w + 1] = sp->argmax_ticks; res[w + 2] = sp->tm[2] - sp->argmax_ticks; res[w + 3] = sp->tm[3] - sp->tm[2]; w += 4; res[w] = (141u << 16); res[w + 1] = sp->arm_ticks - sp->tm[3]; res[w + 2] = res[w + 3] = 0; w += 4; }
                    if (w + 4 < 3900) { res[w] = (148u << 16); res[w + 1] = md_ss.a_hook_cy; res[w + 2] = md_ss.a_hook_n; res[w + 3] = md_ss.a_push_n ? (uint32_t) ((uint64_t) md_ss.a_push_cy * 1000u / md_ss.a_push_n) : 0; w += 4; }   // 148: agent hook cycles / descriptors issued in those hooks; word 3 = push-only cycles x 1000 per descriptor
                    if (w + 4 < 3900) { uint32_t cy = 0, cn = 0; for (uint32_t q = 0; q < MD_SS_NW; q++) { cy += md_ss.w_kv_cy[q]; cn += md_ss.w_kv_n[q]; } res[w] = (149u << 16); res[w + 1] = cy; res[w + 2] = cn; res[w + 3] = 0; w += 4; }   // 149: calls that returned a K/V item of the FA (two per block and worker): core cycles, calls
                    if (w + 4 < 3900) { uint32_t cy = 0, cn = 0; for (uint32_t q = 0; q < MD_SS_NW; q++) { cy += md_ss.w_call_cy[q]; cn += md_ss.w_call_n[q]; } res[w] = (147u << 16); res[w + 1] = cy; res[w + 2] = cn; res[w + 3] = 0; w += 4; }   // md_ss_next calls without blocking: core cycles, calls (all workers)
                    if (w + 12 < 3900) { res[w] = (142u << 16); res[w + 1] = md_ss.h_dry[0]; res[w + 2] = md_ss.h_dry[1]; res[w + 3] = md_ss.h_dry[2]; w += 4; res[w] = (143u << 16); res[w + 1] = md_ss.h_dry[3]; res[w + 2] = md_ss.h_dry[4]; res[w + 3] = md_ss.h_dry[5]; w += 4; res[w] = (144u << 16); res[w + 1] = md_ss.h_dry[6]; res[w + 2] = res[w + 3] = 0; w += 4; }   // dry time by op class
                    for (uint32_t o = 0; o < 40 && w + 4 < 3900; o += 3, w += 4) { res[w] = (146u << 16) | o; for (uint32_t j = 0; j < 3; j++) res[w + 1 + j] = md_ss.t_op[o + j]; }   // end of the first 40 ops
                    for (uint32_t e = 0; e < md_ss.h_ev_n && e < 20 && w + 4 < 3900; e += 2, w += 4) { res[w] = (145u << 16) | e; res[w + 1] = md_ss.h_ev_item[e]; res[w + 2] = md_ss.h_ev_t[e]; res[w + 3] = e + 1 < md_ss.h_ev_n ? md_ss.h_ev_item[e + 1] : 0xffffffffu; }   // arm stages: argmax, embedding row, position/mask/snapshot part 1, rest (ticks)
                    res[0] = w - 1;
                }
            }
            if (L.dect && md_ss.q && !atomic_load(&md_ss.abort_site)) {   // the Qwen3.5 records and the decoder window of the armed step, as for a host batch
                res[0] = md_q_dect_append(ctx, res, res[0] + 1, n_ops) - 1;
                if (res[0] + 8 < 3900) {   // record 187: armed-step prologue (ticks): L2 fetch + K/V save drain | wakeups | md_pf_init + batch_begin (step bind fast path) + arena rearm + bind ; 188: loop init | 0 | 0
                    uint32_t w = res[0] + 1;
                    res[w] = (216u << 16); res[w + 1] = (uint32_t) (md_ap11 - md_t_start); res[w + 2] = (uint32_t) (md_ap12 - md_ap11); res[w + 3] = (uint32_t) (md_ap14 - md_ap12); w += 4;
                    res[w] = (217u << 16); res[w + 1] = (uint32_t) (md_t_loop0 - md_ap14); res[w + 2] = 0; res[w + 3] = 0; w += 4;
                    res[0] = w - 1;
                }
                res[HTP_MD_RES_DECT + 0] = L.t_dec ? 0x4d444543u : 0x4d44454eu;
                res[HTP_MD_RES_DECT + 1] = (uint32_t) (md_t_loop0 - md_t_start);
                res[HTP_MD_RES_DECT + 2] = L.t_dec ? (uint32_t) (L.t_dec - md_t_loop0) : 0;
                res[HTP_MD_RES_DECT + 3] = L.t_dec ? (uint32_t) (tg0 - L.t_dec) : (uint32_t) (tg0 - md_t_loop0);   // up to the end of the run-ahead (the host wait is record 134 word 2)
                res[HTP_MD_RES_DECT + 4] = (uint32_t) (md_t_end - tg1);
            }
        }
        if (L.dect && !atomic_load(&md_ss.abort_site)) {   // (MDDECT, armed step): op start / end of every op (records 185 / 189), as the normal path
            uint32_t w = res[0] + 1;
            const uint32_t no = n_ops < 400 ? n_ops : 400;
            if (w + 8 * ((no + 2) / 3) + 4 >= HTP_MD_RES_V) {   // the op stamps do not fit below the V words: a visible marker (record 190: ops not reported), never a partial table
                res[w] = (190u << 16) | 185u; res[w + 1] = no; res[w + 2] = w; res[w + 3] = HTP_MD_RES_V; w += 4; res[0] = w - 1;
            } else
            for (uint32_t o = 0; o < no && w + 4 < HTP_MD_RES_V; o += 3, w += 4) { res[w] = (185u << 16) | o; for (uint32_t j = 0; j < 3; j++) res[w + 1 + j] = o + j < no && o + j < 400 ? md_ot_s[o + j] : 0; }
            for (uint32_t o = 0; o < no && w + 4 < HTP_MD_RES_V; o += 3, w += 4) { res[w] = (189u << 16) | o; for (uint32_t j = 0; j < 3; j++) res[w + 1 + j] = o + j < no && o + j < 400 ? md_ot_e[o + j] : 0; }
            res[0] = w - 1;
        }
        res[0] = md_l2p_res(res, res[0] + 1, HTP_MD_RES_V) - 1;   // records 262
        res[0] = md_trc_dump(res, res[0] + 1, HTP_MD_RES_V) - 1;   // trace chunks of a recorded step (diag.trace); the armed step's V words (HTP_MD_RES_V) lie below 3900: the dumps stop there
        res[0] = md_led_dump(res, res[0] + 1, HTP_MD_RES_V) - 1;   // byte ledger records (diag.ledger)
        res[HTP_MD_RES_WORDS - 53] = ctx->pf ? ctx->pf->kvw_bad_op : 0;   // first failed op (index + 1 | opcode << 16 | status << 24), read by the host on any non-OK response
        if (atomic_load(&md_ss.abort_site)) {   // sticky step failure (record 131: code, first/second argument, third argument), appended behind the other records; word 4 of the record 134 carries the batch duration
            const uint32_t w = res[0] + 1 <= 3900 ? res[0] + 1 : 1; res[w] = (131u << 16) | (md_ss.abort_site & 0xffff); res[w + 1] = md_ss.fail_a; res[w + 2] = md_ss.fail_b; res[w + 3] = md_ss.fail_c ? md_ss.fail_c : (uint32_t) HAP_perf_get_qtimer_count() - md_ss.t_fail; res[0] = w + 3; }   // word 3: second host word of a miss, else the ticks (19.2 MHz) from the failure to this response
        res[HTP_MD_RES_WORDS - 4] = (uint32_t) md_t_start;
        res[HTP_MD_RES_WORDS - 3] = (uint32_t) (md_t_start >> 32);
        res[HTP_MD_RES_WORDS - 2] = (uint32_t) md_t_end;
        res[HTP_MD_RES_WORDS - 1] = (uint32_t) (md_t_end >> 32);
    }
    struct dspqueue_buffer write_dbuf = dbuf;
    write_dbuf.flags = DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER | DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT;
    if (lslot && (ctx->md_tail & HTP_TAIL_VPROTO)) {   // committed step: the logits in the L area are already in DRAM (V protocol, md_v_commit) and the host invalidates them itself; the message only carries the result words
        const uint32_t skip = ctx->profiler ? (b_size + t_size + o_size) : (b_size + t_size + o_size + p_size);
        const uint32_t pbl = hex_align_up(b_size + t_size + o_size + p_size + HTP_MD_RES_WORDS * sizeof(uint32_t), 4096);
        if (skip < pbl && pbl <= write_dbuf.size) {
            write_dbuf.ptr = (uint8_t *) write_dbuf.ptr + skip; write_dbuf.offset += skip; write_dbuf.size = pbl - skip;
        }
    } else
    if (req.md_flags2 & HTP_MD2_DSPINV) {
        const uint32_t skip = ctx->profiler ? (b_size + t_size + o_size) : (b_size + t_size + o_size + p_size);
        if (skip < write_dbuf.size) {
            write_dbuf.ptr = (uint8_t *) write_dbuf.ptr + skip; write_dbuf.offset += skip; write_dbuf.size -= skip;
        }
    }
    const uint64_t t_wr0 = HAP_perf_get_qtimer_count();
    int err = dspqueue_write(ctx->dsp_queue, 0, 1, &write_dbuf, sizeof(rsp), (const uint8_t *) &rsp, DSPQUEUE_TIMEOUT_NONE);
    if (err != 0) {
        FARF(ERROR, "dspqueue_write failed: 0x%08x", (unsigned) err);
    }
    ctx->md_t_last_batch = HAP_perf_get_qtimer_count();
    md_vs_wr_prev = (uint32_t) ((ctx->md_t_last_batch - t_wr0) * 10 / 192);
    return true;
}

#define DSPQUEUE_READ_TIMEOUT_USEC 5000
#define DSPQUEUE_POLL_TIMEOUT_USEC 100
#define DSPQUEUE_POLL_COUNT        100

MD_HOTZ
static void process_ops(struct htp_context * ctx) {
    dspqueue_t queue = ctx->dsp_queue;
    int err;

    uint32_t poll_count = DSPQUEUE_POLL_COUNT;

    vtcm_acquire(ctx);

    while (!ctx->vtcm_needs_release && !atomic_load(&ctx->killed)) {
        struct htp_opbatch_req req;
        uint32_t r_size = sizeof(req);

        struct dspqueue_buffer dbuf;
        uint32_t n_dbufs = 1;
        uint32_t flags   = 0;

        err = dspqueue_read_noblock(queue, &flags, n_dbufs, &n_dbufs, &dbuf, r_size, &r_size, (uint8_t *) &req);
        if (err == AEE_EWOULDBLOCK) {
            // memdec (HTP_MD_BUSYPOLL): spin instead of sleeping for 3 ms after a batch (host round trip)
            if ((ctx->md_flags & HTP_MD_BUSYPOLL) && HAP_perf_get_qtimer_count() - ctx->md_t_last_batch < 19200ull * 3) {
                hex_pause();
                continue;
            }
            if (--poll_count) {
                qurt_sleep(DSPQUEUE_POLL_TIMEOUT_USEC);
                continue;
            }
            break;
        }

        if (err != 0) {
            FARF(ERROR, "dspqueue_read_noblock failed: 0x%08x", (unsigned) err);
            break;
        }

        if (r_size < sizeof(req) || n_dbufs != 1) {
            FARF(ERROR, "invalid request : size %u n-dbufs %u", r_size, n_dbufs);
            continue;
        }

        // Reset poll count for valid requests
        poll_count = DSPQUEUE_POLL_COUNT;

        process_opbatch(ctx, &req, &dbuf);
        ctx->md_t_last_batch = HAP_perf_get_qtimer_count();
        // memdec: run armed speculative steps back to back while the host keeps confirming them
        bool md_q_ok = true;
        while (md_q_ok && ctx->spec && ctx->spec->armed && !ctx->vtcm_needs_release && !atomic_load(&ctx->killed)) {
            md_q_ok = md_vs_run(ctx);
        }
        if (ctx->spec) ctx->spec->armed = false;
        if (md_se_awake) {   // the loop ended with a deferred tail pending (killed / VTCM release): take the acknowledgement, drop the handover, then sleep
            if (ctx->pf && ctx->pf->pause_wait) md_pf_pause_wait(ctx);
            if (ctx->pf && ctx->pf->handover) md_pf_cont_drain(ctx);
            if (ctx->hmx_queue && ctx->md_hmx_awake) { hmx_queue_suspend(ctx->hmx_queue); hmx_queue_flush(ctx->hmx_queue); ctx->md_hmx_awake = false; }
            work_queue_suspend(ctx->work_queue);
            md_se_awake = false;
        }
        if (ctx->pf && ctx->pf->handover && !md_ss.live) md_pf_cont_drain(ctx);   // nothing stays in flight into VTCM when no armed step is left
        if (!md_q_ok) break;
    }

    vtcm_release(ctx);
}

static void htp_packet_callback(dspqueue_t queue, int error, void * context) {
    (void) queue;
    (void) error;
    struct htp_handle * h = (struct htp_handle *) context;
    if (h && h->ctx) {
        process_ops(h->ctx);
    }
}

static void htp_main_thread(void * context) {
    struct htp_context * ctx = (struct htp_context *) context;

    FARF(HIGH, "htp-main-thread: started");

    while (!atomic_load(&ctx->killed)) {
        uint32_t flags = 0;
        uint32_t num_buffers = 0;
        uint32_t message_length = 0;

        int err = dspqueue_peek(ctx->dsp_queue, &flags, &num_buffers, &message_length, 50000);
        if (err == 0) {
            process_ops(ctx);
        } else if (err == AEE_EWOULDBLOCK || err == AEE_EEXPIRED) {
            continue;
        } else {
            FARF(ERROR, "dspqueue_peek failed: 0x%08x", (unsigned) err);
            break;
        }
    }

    FARF(HIGH, "htp-main-thread: stopped");
}
