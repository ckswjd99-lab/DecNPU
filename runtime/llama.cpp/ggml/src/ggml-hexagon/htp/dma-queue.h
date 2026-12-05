#ifndef HTP_DMA_H
#define HTP_DMA_H

#include "md-hot.h"   // MD_HOTZ
#include <HAP_farf.h>
#include <hexagon_types.h>
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include "hex-utils.h"

#include "hex-profile.h"
#include "md-diag.h"
#include "md-arena.h"   // DMA choke point of the arena
#include "hex-ord.h"   // hex_vtcm_dma_fence (dma_queue_push_hvxsrc)
#include "md-ledger.h"   // byte ledger (diag.ledger) at the lowest push layer

// smalldma (HTP_F2_SDCNT): counts of the op-side DMAs (dma_queue_push*; the agent's stream uses dma_ring_push_* and is
// not counted) per phase of the decode step: 0 = non-GEMV op, 1 = planned GEMV before its consumer phase (activation
// prep), 2 = GEMV consumer phase, 3 = outside ops. Per ring (one ring per thread: no atomics). md_sd_on = 0 (default):
// one load per push, nothing else.
extern volatile uint32_t md_sd_on, md_sd_ph;

#ifdef __cplusplus
extern "C" {
#endif

// Define the HW descriptor structs here since the ones in HexSDK are a bit out of date
typedef struct dma_descriptor_1d_s {
    void *   next;
    uint32_t size:24;
    uint32_t desc_size:2;
    uint32_t dst_comp:1;
    uint32_t src_comp:1;
    uint32_t dst_bypass:1;
    uint32_t src_bypass:1;
    uint32_t order:1;
    uint32_t done:1;
    uint32_t src;
    uint32_t dst;
} dma_descriptor_1d;

#if __HVX_ARCH__ < 75

typedef struct dma_descriptor_2d_s {
    void *   next;
    uint32_t reserved0:24;
    uint32_t desc_size:2;
    uint32_t dst_comp:1;
    uint32_t src_comp:1;
    uint32_t dst_bypass:1;
    uint32_t src_bypass:1;
    uint32_t order:1;
    uint32_t done:1;
    uint32_t src;
    uint32_t dst;
    uint32_t desc_type:8;
    uint32_t reserved1:24;
    uint32_t row_size:16;
    uint32_t nrows:16;
    uint32_t src_stride:16;
    uint32_t dst_stride:16;
    uint32_t src_offset:16;
    uint32_t dst_offset:16;
} dma_descriptor_2d;

#else

typedef struct dma_descriptor_2d_s {
    void *   next;
    uint32_t dst_stride:24;
    uint32_t desc_size:2;
    uint32_t dst_comp:1;
    uint32_t src_comp:1;
    uint32_t dst_bypass:1;
    uint32_t src_bypass:1;
    uint32_t order:1;
    uint32_t done:1;
    uint32_t src;
    uint32_t dst;
    uint32_t desc_type:8;
#if __HVX_ARCH__ > 79
    uint32_t src_upper:8;
    uint32_t dst_upper:8;
    uint32_t allocation:2;
    uint32_t reserved0:2;
    uint32_t transform:4;
#else
    uint32_t reserved0:24;
#endif
    uint32_t row_size:24;
    uint32_t nrows_lo:8;
    uint32_t nrows_hi:8;
    uint32_t src_stride:24;
    uint32_t offset:24;
    uint32_t reserved1:8;
} dma_descriptor_2d;

#endif

#if __HVX_ARCH__ > 79
typedef uint64_t dma_addr_t;
#else
typedef uint32_t dma_addr_t;
#endif

typedef struct {
    dma_addr_t dst;
    dma_addr_t src;
} dma_data;

// Hardware descriptor field limits
#define DMA_MAX_NROWS          0xFFFFu        // 16-bit HW descriptor limit (65535)
#define DMA_MAX_SIZE_16B       0xFFFFu        // 16-bit HW descriptor limit for row_size (65535)
#define DMA_MAX_STRIDE_16B     0xFFFFu        // 16-bit HW descriptor limit for strides (65535)
#define DMA_MAX_SIZE_24B       0x00FFFFFFu    // 24-bit HW descriptor limit for row_size / 1D size (16MB - 1)
#define DMA_MAX_STRIDE_24B     0x00FFFFFFu    // 24-bit HW descriptor limit for strides (16MB - 1)
#define DMA_SAFE_CHUNK_SIZE    0x00F00000u    // ~15MB safe contiguous chunk size

#if __HVX_ARCH__ < 75
#define DMA_MAX_2D_ROW_SIZE    DMA_MAX_SIZE_16B
#define DMA_MAX_2D_STRIDE      DMA_MAX_STRIDE_16B
#else
#define DMA_MAX_2D_ROW_SIZE    DMA_MAX_SIZE_24B
#define DMA_MAX_2D_STRIDE      DMA_MAX_STRIDE_24B
#endif

#define DMA_FALLBACK_CAPACITY  16u            // descriptors in secondary fallback ring

typedef struct dma_ring_s dma_ring;
struct dma_ring_s {
    dma_descriptor_2d * desc;      // descriptor pointers
    dma_descriptor_2d * tail;      // tail pointer
    dma_data          * data;      // dst/src data
    uint32_t            push_idx;
    uint32_t            pop_idx;
    uint32_t            capacity;
    uint32_t            idx_mask;
    struct htp_thread_trace * trace;
    uint32_t            sd_n[4], sd_b[4];   // smalldma counters (HTP_F2_SDCNT)
};

static inline void md_sd_count(dma_ring * r, size_t bytes) {
    if (__builtin_expect(md_sd_on != 0, 0)) {
        const uint32_t ph = md_sd_ph & 3;
        r->sd_n[ph]++;
        r->sd_b[ph] += (uint32_t) bytes;
    }
}

typedef struct dma_queue_s dma_queue;
typedef dma_queue * dma_queue_t;

struct dma_queue_s {
    dma_ring *          ring0;     // Main descriptor ring state
    dma_ring *          ring1;     // Secondary fallback descriptor ring state
    bool                alias;     // When set, dma_queue_delete will not free the ring
};

size_t      dma_queue_sizeof(size_t capacity);
size_t      dma_queue_alignof(void);
dma_queue_t dma_queue_init(void * ptr, size_t capacity, struct htp_thread_trace * trace);
void        dma_queue_free(dma_queue_t q);

size_t      dma_queue_alias_sizeof(void);
dma_queue_t dma_queue_alias_init(void * ptr, dma_queue_t main_q);
void        dma_queue_alias_free(dma_queue_t q);

bool        dma_queue_push_fallback_2d(dma_queue * q, dma_data ddata, size_t dst_stride, size_t src_stride, size_t row_size, size_t nrows);
bool        dma_queue_push_fallback_contig(dma_queue * q, dma_data ddata, size_t total);
#if __HVX_ARCH__ < 75
bool        dma_queue_push_fallback_1d(dma_queue * q, dma_data ddata, size_t dst_stride, size_t src_stride, size_t row_size, size_t nrows);
#endif

// TODO: technically we don't need these and could use Q6_dmstart/wait/etc instead
// but those do not seem to always compiler properly.
static inline void dmstart(void * next) {
    asm volatile(" release(%0):at" : : "r"(next));
    asm volatile(" dmstart(%0)" : : "r"(next));
}

// (MDDECT diagnostic, record 202): while md_dml_on = the QuRT id of the thread running a decode HMX FA, that thread's descriptor release / dmlink cycles
extern volatile uint32_t md_dml_on;
extern uint64_t md_dml_rel, md_dml_lnk, md_dml_n;
static inline void dmlink(void * cur, void * next) {
    if (__builtin_expect(md_dml_on != 0, 0) && md_dml_on == (uint32_t) qurt_thread_get_id()) {
        const uint64_t c0 = hex_get_cycles();
        asm volatile(" release(%0):at" : : "r"(next));
        const uint64_t c1 = hex_get_cycles();
        asm volatile(" dmlink(%0, %1)" : : "r"(cur), "r"(next));
        const uint64_t c2 = hex_get_cycles();
        md_dml_rel += c1 - c0; md_dml_lnk += c2 - c1; md_dml_n++;
        return;
    }
    asm volatile(" release(%0):at" : : "r"(next));
    asm volatile(" dmlink(%0, %1)" : : "r"(cur), "r"(next));
}

extern volatile uint32_t md_dm_err;   // sticky DMA error state (dmpoll DM0 bits [1:0] = 2), the batch ends with pf failure 127
extern volatile uint32_t * md_diag_res;   // md-diag.h (the host-visible diag table; NULL unless the hang marker is on)
extern volatile uint32_t md_dmpoll_or, md_dmpoll_n;   // task 2.9: OR and count of the non-zero dmpoll status words of the batch (returned in md_l2c[30], [31])
// (item: dmpoll status interpreted): DM0 bits [1:0] are the DMA state of this thread's engine (0 idle, 1 run, 2 error). An error state is
// recorded in md_dm_err (sticky, the first one) and ends the batch with pf failure 127 (main.c / memdec.c agent hook); never a silent wait.
static inline unsigned int dmpoll(void) {
    unsigned int ret = 0;
    asm volatile(" %0 = dmpoll" : "=r"(ret) : : "memory");
    if (__builtin_expect(md_diag_res != NULL, 0) && ret != 0) { md_dmpoll_or |= ret; md_dmpoll_n++; }   // the census is reported only with the diag table (main.c: md_l2c[30], [31] go out under md_diag_res); without it no thread stores to the two globals at every poll
    if (__builtin_expect((ret & 3u) == 2u, 0) && !md_dm_err) md_dm_err = ret | 0x80000000u;
    return ret;
}

static inline unsigned int dmwait(void) {
    unsigned int ret = 0;
    asm volatile(" %0 = dmwait" : "=r"(ret) : : "memory");
    return ret;
}

static inline dma_data dma_make_data_impl(dma_addr_t dst, dma_addr_t src)
{
    dma_data d = { dst, src };
    return d;
}

#define dma_make_data(dst, src) dma_make_data_impl((dma_addr_t) (dst), (dma_addr_t) (src))

extern volatile uint32_t md_dma_order;   // MDGDNORD: descriptor 'order' bit of the next pushes (default 0)
MD_HOTZ
static inline bool dma_ring_push_single_1d(dma_ring * r, dma_data ddata, size_t size) {
#if __HVX_ARCH__ > 79
    assert(!((ddata.src | ddata.dst) >> 32) || size == 0);
#endif

    if (((r->push_idx + 1) & r->idx_mask) == r->pop_idx) {
        return false;
    }

    md_led(r, ddata.dst, ddata.src, (uint32_t) size);   // (diag.ledger)
    dma_descriptor_1d * desc = (dma_descriptor_1d *) &r->desc[r->push_idx];
    desc->src  = (uint32_t) ddata.src;
    desc->dst  = (uint32_t) ddata.dst;
    desc->size = size;

    r->data[r->push_idx] = ddata;

    htp_trace_event_start(r->trace, HTP_TRACE_EVT_DMA, r->push_idx);

    if (size) {
        desc->next       = NULL;
        desc->desc_size  = 0; // 1D mode
        desc->src_bypass = 1;
        desc->dst_bypass = 1;
        desc->order      = md_dma_order;
        desc->done       = 0;

        dmlink(r->tail, desc);
        r->tail = (dma_descriptor_2d *) desc;
    } else {
        desc->desc_size = 0;
        desc->done      = 1;
    }

    r->push_idx = (r->push_idx + 1) & r->idx_mask;
    return true;
}

MD_HOTZ
static inline bool dma_ring_push_single_2d(dma_ring * r, dma_data ddata, size_t dst_stride, size_t src_stride, size_t row_size, size_t nrows) {
#if __HVX_ARCH__ > 79
    assert(!((ddata.src | ddata.dst) >> 40) || nrows == 0);
    const uint32_t src_hi = (uint32_t) (ddata.src >> 32);
    const uint32_t dst_hi = (uint32_t) (ddata.dst >> 32);
    const bool is_ext     = (src_hi | dst_hi) != 0;
#endif

    if (((r->push_idx + 1) & r->idx_mask) == r->pop_idx) {
        return false;
    }

    md_led(r, ddata.dst, ddata.src, (uint32_t) (row_size * nrows));   // (diag.ledger)
    dma_descriptor_2d * desc = &r->desc[r->push_idx];

    desc->next           = NULL;
    desc->reserved1      = 0;
    desc->desc_size      = 1; // 2d mode
    desc->src_bypass     = 1;
    desc->dst_bypass     = 1;
    desc->src_comp       = 0;
    desc->dst_comp       = 0;
    desc->order          = md_dma_order;
    desc->done           = 0;
    desc->src_stride     = src_stride;
    desc->dst_stride     = dst_stride;
    desc->src            = (uint32_t) ddata.src;
    desc->dst            = (uint32_t) ddata.dst;
    desc->row_size       = row_size;

#if __HVX_ARCH__ < 75
    desc->reserved0      = 0;
    desc->desc_type      = 0; // 2d (16-bit) mode
    desc->nrows          = nrows;
    desc->src_offset     = 0;
    desc->dst_offset     = 0;
#else
#if __HVX_ARCH__ > 79
    desc->src_upper      = src_hi;
    desc->dst_upper      = dst_hi;
    desc->allocation     = 0;
    desc->reserved0      = 0;
    desc->transform      = 0;
    desc->desc_type      = is_ext ? 10 : 9; // 2d 40-bit or 24-bit mode
#else
    desc->reserved0      = 0;
    desc->desc_type      = 9; // 2d (24-bit) mode
#endif
    desc->nrows_lo       = (nrows & 0xff);
    desc->nrows_hi       = (nrows >> 8);
    desc->offset         = 0;
#endif

    r->data[r->push_idx] = ddata;

    htp_trace_event_start(r->trace, HTP_TRACE_EVT_DMA, r->push_idx);

    if (nrows) {
        dmlink(r->tail, desc);
        r->tail = desc;
    } else {
        desc->done = 1;
    }

    r->push_idx = (r->push_idx + 1) & r->idx_mask;
    return true;
}

#if __HVX_ARCH__ < 75
static inline bool dma_ring_push_single_contig(dma_ring * r, dma_data ddata, size_t size) {
    return dma_ring_push_single_1d(r, ddata, size);
}
#else
static inline bool dma_ring_push_single_contig(dma_ring * r, dma_data ddata, size_t size) {
    return dma_ring_push_single_2d(r, ddata, size, size, size, 1);
}
#endif

MD_HOTZ
static inline dma_data dma_ring_pop(dma_ring * r) {
    dma_data ddata = { 0 };

    if (r->push_idx == r->pop_idx) {
        return ddata;
    }

    ddata = r->data[r->pop_idx];

    volatile dma_descriptor_2d * desc = &r->desc[r->pop_idx];

    // Wait for desc to complete
    if (!desc->done) {
        // FARF(ALWAYS, "dma-poll: idx %u dst %p src %p", r->pop_idx, ddata.dst, ddata.src);
        uint32_t md_sp = 0, md_st = 0;
        while (!desc->done) {
            md_st = dmpoll();
            MD_SPIN_DIAG(md_sp, MD_DS_DMA_POP, r->pop_idx | (r->push_idx << 16), md_st, (uint32_t) (uintptr_t) desc);
        }
    }

    htp_trace_event_stop(r->trace, HTP_TRACE_EVT_DMA, r->pop_idx);

    r->pop_idx = (r->pop_idx + 1) & r->idx_mask;
    return ddata;
}

static inline dma_data dma_ring_pop_nowait(dma_ring * r) {
    dma_data ddata = { 0 };

    if (r->push_idx == r->pop_idx) {
        return ddata;
    }

    ddata = r->data[r->pop_idx];

    htp_trace_event_stop(r->trace, HTP_TRACE_EVT_DMA, r->pop_idx);

    r->pop_idx = (r->pop_idx + 1) & r->idx_mask;
    return ddata;
}

static inline bool dma_ring_empty(dma_ring * r) {
    return r->push_idx == r->pop_idx;
}

static inline void dma_ring_flush(dma_ring * r) {
    while (!dma_ring_empty(r)) {
        dma_ring_pop(r);
    }
}

static inline uint32_t dma_ring_depth(dma_ring * r) {
    return (r->push_idx - r->pop_idx) & r->idx_mask;
}

static inline uint32_t dma_ring_capacity(dma_ring * r) {
    return r->capacity;
}

// (md-arena.h): a transfer whose source or destination lies in the arena of the running decode batch is done as HVX copies by the calling thread
// and a 0-row descriptor keeps the caller's push / pop order. So no VTCM -> VTCM DMA exists on arena data; every such copy is counted per call site.
// Transfers into the arena (VTCM -> VTCM or DDR -> VTCM) and arena -> VTCM transfers are copied (no VTCM -> VTCM DMA on arena data). A transfer from the arena to DDR (the K/V cache row of SET_ROWS) stays a UDMA
// write VTCM -> DDR: an HVX copy into DDR followed by a clean would be the HVX store -> clean -> UDMA read class that -18 found failing on v75
// (the agent reads the K/V rows by UDMA); the UDMA write keeps the K/V rows in the DMA -> DMA category (DMAW) as before.
static inline bool md_arena_hit(dma_data d) {
    return __builtin_expect(md_arena_hi != 0, 0) && (md_in_arena(d.dst) || (md_in_arena(d.src) && md_in_vtcm(d.dst)));
}
MD_HOTZ
static inline bool dma_queue_push_single_1d(dma_queue * q, dma_data ddata, size_t size) {
    if (md_arena_hit(ddata)) {
        if (size) md_arena_copy((uint8_t *) (uintptr_t) ddata.dst, (const uint8_t *) (uintptr_t) ddata.src, (uint32_t) size, (uint32_t) size, (uint32_t) size, 1);
        return dma_ring_push_single_1d(q->ring0, ddata, 0);
    }
    md_sd_count(q->ring0, size);
    return dma_ring_push_single_1d(q->ring0, ddata, size);
}

// task 1.2: the one primitive for a UDMA read of VTCM bytes that this thread's HVX stores produced (op output rows written to DDR, the SET_ROWS cache row). The only ordering the bare
// descriptor has against the vector stores is the release(Rs):at inside dmlink (hex-utils.h), whose reach over the HVX store queue is not documented. Here the producer's stores are drained by DATA DEPENDENCE
// (a scalar load of the last stored word of the range, which cannot complete before the vector store to it has) and by syncht, then the descriptor is issued. Every push of HVX-written VTCM must use it; the
// unregistered plain dma_queue_push of such a source fails sched/tools/schedir/udma_registry.py (run by memdec_build.sh).
static inline void md_hvx_drain(const void * last_stored_word) {
    if (last_stored_word) (void) *(volatile const uint32_t *) last_stored_word;
    asm volatile("syncht" ::: "memory");
}
static inline bool dma_queue_push(dma_queue * q, dma_data ddata, size_t dst_stride, size_t src_stride, size_t row_size, size_t nrows);
static inline bool dma_queue_push_out(dma_queue * q, dma_data ddata, size_t dst_stride, size_t src_stride, size_t row_size, size_t nrows, const void * last_stored_word) {
    md_hvx_drain(last_stored_word);
    return dma_queue_push(q, ddata, dst_stride, src_stride, row_size, nrows);
}
static inline bool dma_queue_push_single_2d(dma_queue * q, dma_data ddata, size_t dst_stride, size_t src_stride, size_t row_size, size_t nrows) {
    if (md_arena_hit(ddata)) {
        if (nrows && row_size) md_arena_copy((uint8_t *) (uintptr_t) ddata.dst, (const uint8_t *) (uintptr_t) ddata.src, (uint32_t) dst_stride, (uint32_t) src_stride, (uint32_t) row_size, (uint32_t) nrows);
        return dma_ring_push_single_1d(q->ring0, ddata, 0);
    }
    md_sd_count(q->ring0, row_size * nrows);
    return dma_ring_push_single_2d(q->ring0, ddata, dst_stride, src_stride, row_size, nrows);
}

MD_HOTZ
static inline dma_data dma_queue_pop(dma_queue * q) {
    return dma_ring_pop(q->ring0);
}

static inline dma_data dma_queue_pop_nowait(dma_queue * q) {
    return dma_ring_pop_nowait(q->ring0);
}

static inline bool dma_queue_empty(dma_queue * q) {
    return dma_ring_empty(q->ring0);
}

MD_HOTZ
static inline void dma_queue_flush(dma_queue * q) {
    dma_ring_flush(q->ring0);
}

static inline uint32_t dma_queue_depth(dma_queue * q) {
    return dma_ring_depth(q->ring0);
}

static inline uint32_t dma_queue_capacity(dma_queue * q) {
    return dma_ring_capacity(q->ring0);
}

// step.ord "l2all": a UDMA read of data that an earlier op of the same step stored with HVX (DDR -> VTCM) becomes HVX copies through
// L2 (the producer's stores are visible there; no clean + UDMA ordering is involved). The descriptor slot is still pushed with 0 rows (done at once), so
// the caller's pop order and the returned dst / src are unchanged. Active only in decode batches of a step.ord l2all plan (md_l2all, set per batch).
extern volatile uint32_t md_l2all;
extern volatile uint32_t md_cur_opc, md_vt_lo, md_vt_hi;   // plan step.l2all census: the op being prepared, the VTCM range
extern uint32_t md_l2c[64];
MD_HOTZ
void md_l2all_copy_rows(uint8_t * dst, const uint8_t * src, size_t dst_stride, size_t src_stride, size_t row_size, size_t nrows);   // matmul-ops.c (out of line: HVX)
static inline bool dma_queue_push(dma_queue * q, dma_data ddata, size_t dst_stride, size_t src_stride, size_t row_size, size_t nrows);
// VA / item 2: the one primitive for a UDMA read of VTCM bytes that THIS thread just produced with HVX stores (fence_lint rule 4 pins the sites)
// drain by data dependence + syncht, then the descriptor. A cross-thread producer is covered by its job-end drain (work-queue.c, arena batches).
static inline bool dma_queue_push_hvxsrc(dma_queue * q, dma_data ddata, size_t dst_stride, size_t src_stride, size_t row_size, size_t nrows) {
    if (nrows) hex_vtcm_dma_fence();
    return dma_queue_push(q, ddata, dst_stride, src_stride, row_size, nrows);
}
extern volatile uint32_t md_fresh_chk;          // md-arena.c: an SD arena table is bound, step.l2all is off
void md_arena_fresh_ddr(uint64_t src);           // md-arena.c: construction error, reason 55
// the same check for a plain UDMA read of an activation row (GEMV prologue, matmul-ops.c): t = the source tensor (weights / host io are legal DDR sources)
static inline void md_act_src_chk(uint64_t src, uint32_t tflags) {
    if (__builtin_expect(md_fresh_chk != 0, 0) && !md_in_vtcm(src) && !(tflags & (1u << 0 | 1u << 8 | 1u << 9))) md_arena_fresh_ddr(src);   // HTP_TENSOR_WEIGHT / MD_IN / MD_OUT
}
static inline bool dma_queue_push_fresh(dma_queue * q, dma_data ddata, size_t dst_stride, size_t src_stride, size_t row_size, size_t nrows) {
    if (md_arena_hit(ddata)) return dma_queue_push(q, ddata, dst_stride, src_stride, row_size, nrows);   // arena: the choke point of dma_queue_push (no L2 read involved)
    if (__builtin_expect(md_fresh_chk != 0, 0) && nrows && row_size && !md_in_vtcm(ddata.src)) md_arena_fresh_ddr(ddata.src);   // closure by construction (reason 55)
    if (__builtin_expect(md_l2all != 0, 0) && nrows) {
        md_l2all_copy_rows((uint8_t *) (uintptr_t) ddata.dst, (const uint8_t *) (uintptr_t) ddata.src, dst_stride, src_stride, row_size, nrows);
        return dma_queue_push(q, ddata, dst_stride, src_stride, row_size, 0);
    }
    return dma_queue_push(q, ddata, dst_stride, src_stride, row_size, nrows);
}
MD_HOTZ
static inline bool dma_queue_push(dma_queue * q, dma_data ddata, size_t dst_stride, size_t src_stride, size_t row_size, size_t nrows) {
    if (md_arena_hit(ddata)) {
        if (nrows && row_size) md_arena_copy((uint8_t *) (uintptr_t) ddata.dst, (const uint8_t *) (uintptr_t) ddata.src, (uint32_t) dst_stride, (uint32_t) src_stride, (uint32_t) row_size, (uint32_t) nrows);
        return dma_ring_push_single_1d(q->ring0, ddata, 0);
    }
    md_sd_count(q->ring0, row_size * nrows);
    if (__builtin_expect(md_l2all != 0, 0) && nrows) {   // census: a plain UDMA read of DDR into VTCM in a decode batch of an l2all plan (per opcode, md_l2c[32 + opcode]); converted reads go through dma_queue_push_fresh and are not counted
        const uintptr_t d = (uintptr_t) ddata.dst, s = (uintptr_t) ddata.src;
        if (d >= md_vt_lo && d < md_vt_hi && !(s >= md_vt_lo && s < md_vt_hi)) __atomic_fetch_add(&md_l2c[32 + (md_cur_opc & 31)], 1u, __ATOMIC_RELAXED);
    }
    if (__builtin_expect(nrows == 0, 0)) {
        return dma_ring_push_single_1d(q->ring0, ddata, 0);
    }

    // 1. Hot path: Contiguous or single-row (80-90% of calls)
    if (nrows == 1 || !((row_size ^ src_stride) | (row_size ^ dst_stride))) {
        const size_t total = row_size * nrows;
        if (__builtin_expect(total <= DMA_MAX_SIZE_24B, 1)) {
            return dma_ring_push_single_contig(q->ring0, ddata, total);
        }
        return dma_queue_push_fallback_contig(q, ddata, total);
    }

    // 2. Hot path: Standard strided 2D (10-20% of calls)
    if (__builtin_expect(nrows <= DMA_MAX_NROWS &&
                         (row_size | src_stride | dst_stride) <= DMA_MAX_2D_ROW_SIZE, 1)) {
        return dma_ring_push_single_2d(q->ring0, ddata, dst_stride, src_stride, row_size, nrows);
    }

    // 3. Cold path: Descriptor chunking fallbacks (< 0.1%)
#if __HVX_ARCH__ < 75
    if (row_size <= DMA_MAX_SIZE_16B && (src_stride | dst_stride) <= DMA_MAX_STRIDE_16B) {
        return dma_queue_push_fallback_2d(q, ddata, dst_stride, src_stride, row_size, nrows);
    }
    return dma_queue_push_fallback_1d(q, ddata, dst_stride, src_stride, row_size, nrows);
#else
    return dma_queue_push_fallback_2d(q, ddata, dst_stride, src_stride, row_size, nrows);
#endif
}

static inline void dma_sync_read(dma_queue * dma_q, void * dst, dma_addr_t src, size_t bytes) {
    const uint32_t b = (uint32_t) bytes;
    if (b > 0) {
        dma_queue_push(dma_q, dma_make_data(dst, src), b, b, b, 1);
        dma_queue_pop(dma_q);
    }
}

static inline void dma_sync_write(dma_queue * dma_q, dma_addr_t dst, const void * src, size_t bytes) {
    const uint32_t b = (uint32_t) bytes;
    if (b > 0) {
        dma_queue_push(dma_q, dma_make_data(dst, src), b, b, b, 1);
        dma_queue_pop(dma_q);
    }
}

#define DMA_CACHE_MAX_SIZE 256U

// Fully assoc LRU cache
typedef struct {
    uint8_t *base;
    uint32_t line_size;
    uint32_t capacity;
    dma_addr_t src[DMA_CACHE_MAX_SIZE];
    uint16_t age[DMA_CACHE_MAX_SIZE];
} dma_cache_fa;

static inline void dma_cache_fa_init(dma_cache_fa *c, uint8_t *base, uint32_t line_size, uint32_t capacity)
{
    c->capacity  = (capacity > DMA_CACHE_MAX_SIZE) ? DMA_CACHE_MAX_SIZE : capacity;
    c->base      = base;
    c->line_size = line_size;

    for (unsigned i=0; i < c->capacity; i++) {
        c->src[i] = 0;
        c->age[i] = 0;
    }
}

static inline bool dma_cache_fa_push(dma_queue *q, dma_cache_fa *c, dma_addr_t src_addr, uint32_t dst_stride, uint32_t src_stride, uint32_t row_size, uint32_t nrows)
{
    uint32_t o_idx = 0;
    uint16_t o_age = 0;
    uint8_t *  dst = 0;

    for (unsigned i=0; i < c->capacity; i++) {
        if (c->src[i] == src_addr) {
            c->age[i] = 0;
            dst = c->base + (i * c->line_size); nrows = 0; // dummy dma
        } else {
            c->age[i]++;
            if (c->age[i] > o_age) { o_age = c->age[i]; o_idx = i; }
        }
    }
    if (!dst) {
        c->age[o_idx] = 0;
        c->src[o_idx] = src_addr;
        dst = c->base + o_idx * c->line_size; // normal nrows dma
        return dma_queue_push(q, dma_make_data(dst, src_addr), dst_stride, src_stride, row_size, nrows);
    }

    return dma_queue_push_single_1d(q, dma_make_data(dst, src_addr), 0);
}

// Direct mapped cache
typedef struct {
    uint8_t *base;
    uint32_t line_size;
    uint32_t capacity;
    uint32_t idx_mask;
    dma_addr_t src[DMA_CACHE_MAX_SIZE];
} dma_cache_dm;

static inline void dma_cache_dm_init(dma_cache_dm *c, uint8_t *base, uint32_t line_size, uint32_t capacity)
{
    c->capacity  = (capacity > DMA_CACHE_MAX_SIZE) ? DMA_CACHE_MAX_SIZE : capacity;
    c->idx_mask  = c->capacity - 1;
    c->base      = base;
    c->line_size = line_size;

    for (unsigned i=0; i < c->capacity; i++) {
        c->src[i] = 0;
    }
}

static inline bool dma_cache_dm_push(dma_queue *q, dma_cache_dm *c, uint32_t slot, dma_addr_t src_addr, uint32_t dst_stride, uint32_t src_stride, uint32_t row_size, uint32_t nrows)
{
    const uint32_t i = slot & c->idx_mask;
    uint8_t * dst = c->base + (i * c->line_size);

    if (c->src[i] == src_addr) {
        return dma_queue_push_single_1d(q, dma_make_data(dst, src_addr), 0); // dummy dma
    }

    c->src[i] = src_addr;
    return dma_queue_push(q, dma_make_data(dst, src_addr), dst_stride, src_stride, row_size, nrows);
}

#ifdef __cplusplus
}  // extern "C"
#endif

#endif /* HTP_DMA_H */
