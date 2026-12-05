#include "md-hot.h"   // MD_HOTZ
#include "htp-tensor.h"

#include <qurt.h>
#include <qurt_memory.h>
#include <HAP_farf.h>

#include "hex-common.h"
#include "hex-utils.h"
#include "hex-fastdiv.h"
#include "hex-profile.h"
#include "htp-ctx.h"
#include "work-queue.h"
extern volatile uint32_t md_fresh_chk;   // md-arena.c: closure batch (SD arena table bound, step.l2all off)
#include "md-arena.h"

// memdec (HTP_F2_DIRTYHI): scans over the active dirty ranges stop at ctx->dirty_hi (no active range above it).
// Every placement of a new range bumps the bound (dr_bump); merging / clearing ranges keeps it valid; a full clear resets it.
// TAIL: every loop reads the bound once (no scan loop places a range): evaluated per iteration it cost 0.6B 35 / 68 us per token
// with DIRTYHI off (main 1dd9ca2 vs fa-compute, n_kv 256 / 1024).
static inline uint32_t dr_n(const struct htp_context * ctx) {
    return ((ctx->md_f2 & HTP_F2_DIRTYHI) && ctx->dirty_hi < HTP_MAX_DIRTY_RANGES) ? ctx->dirty_hi : HTP_MAX_DIRTY_RANGES;
}
static inline void dr_bump(struct htp_context * ctx, const struct htp_dirty_range * r) {
    const uint32_t j = (uint32_t) (r - ctx->dirty_ranges);
    if (j >= ctx->dirty_hi) ctx->dirty_hi = j + 1;
}

// Q35IDLE (HTP_IDLE_DRCOMPACT, with DIRTYHI): after each op's flush pass and dirty marking, the active ranges are moved to the
// front of the table (order kept) and the scan bound becomes their count, so the scans of the next op touch no empty slots.
// The set of ranges is unchanged (the table order only decides which range an overflowing insert evicts, i.e. flushes early).
static inline void dr_compact(struct htp_context * ctx) {
    if (!(ctx->md_idle & HTP_IDLE_DRCOMPACT) || !(ctx->md_f2 & HTP_F2_DIRTYHI)) return;
    const uint32_t n = ctx->dirty_hi < HTP_MAX_DIRTY_RANGES ? ctx->dirty_hi : HTP_MAX_DIRTY_RANGES;
    uint32_t j = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (!ctx->dirty_ranges[i].start) continue;
        if (i != j) { ctx->dirty_ranges[j] = ctx->dirty_ranges[i]; ctx->dirty_ranges[i].start = 0; ctx->dirty_ranges[i].end = 0; }
        j++;
    }
    ctx->dirty_hi = j;
}

struct l2flush_range {
    uint32_t start;       // line-aligned start address
    uint32_t end;         // line-aligned end address
    uint32_t block_first; // global block index of this range's first block
    uint32_t n_blocks;    // number of HEX_L2_BLOCK_SIZE chunks (last may be partial)
};

struct l2flush_multi_task {
    struct htp_thread_trace * trace;
    struct l2flush_range      ranges[HTP_MAX_DIRTY_RANGES];
    uint32_t                  n_ranges;
    uint32_t                  total_blocks;
    uint32_t                  blocks_per_thread;
};

static void flush_all_dcache(struct htp_context * ctx) {
    struct htp_thread_trace * tr = &ctx->trace[0];
    htp_trace_event_start(tr, HTP_TRACE_EVT_L2FLUSH, 0);
    qurt_mem_cache_clean((qurt_addr_t) 0, 0, QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL, QURT_MEM_DCACHE);
    hex_l2fetch_block(ctx, ctx->footprint);
    htp_trace_event_stop(tr, HTP_TRACE_EVT_L2FLUSH, 0);
    memset(ctx->dirty_ranges, 0, sizeof(ctx->dirty_ranges));
    ctx->dirty_hi = 0;
}

static void l2flush_multi_worker(unsigned int n, unsigned int i, void * data) {
    struct l2flush_multi_task * task = (struct l2flush_multi_task *) data;
    (void) n;

    const uint32_t gb_first = i * task->blocks_per_thread;
    uint32_t       gb_last  = gb_first + task->blocks_per_thread;
    if (gb_last > task->total_blocks) {
        gb_last = task->total_blocks;
    }
    if (gb_first >= gb_last) {
        return;
    }

    struct htp_thread_trace * tr = &task->trace[i];
    htp_trace_event_start(tr, HTP_TRACE_EVT_L2FLUSH, gb_first);

    for (uint32_t r = 0; r < task->n_ranges; r++) {
        const struct l2flush_range * rg = &task->ranges[r];
        const uint32_t rb_first = rg->block_first;
        const uint32_t rb_last  = rg->block_first + rg->n_blocks;

        const uint32_t lo = gb_first > rb_first ? gb_first : rb_first;
        const uint32_t hi = gb_last  < rb_last  ? gb_last  : rb_last;
        if (lo >= hi) {
            continue;
        }

        const uint32_t s = rg->start + (lo - rb_first) * HEX_L2_BLOCK_SIZE;
        uint32_t       e = rg->start + (hi - rb_first) * HEX_L2_BLOCK_SIZE;
        if (e > rg->end) {
            e = rg->end;
        }
        hex_l2flush((void *) (uintptr_t) s, e - s);
    }

    htp_trace_event_stop(tr, HTP_TRACE_EVT_L2FLUSH, gb_first);
}

static void merge_dirty_ranges(struct htp_context * ctx) {
    for (uint32_t i = 0, n_dr_i = dr_n(ctx); i < n_dr_i; i++) {
        struct htp_dirty_range * r = &ctx->dirty_ranges[i];
        if (!r->start) continue;

        for (uint32_t j = 0, n_dr_j = dr_n(ctx); j < n_dr_j;) {
            struct htp_dirty_range * s = &ctx->dirty_ranges[j];
            if (i == j || !s->start || r->end < s->start || s->end < r->start) {
                j++;
                continue;
            }

            r->start = MIN(r->start, s->start);
            r->end   = MAX(r->end, s->end);
            s->start = 0;
            s->end   = 0;
            j = 0;
        }
    }
}

// memdec (HTP_MD_FASTDIRTY): merge only the component that contains range `k` (the table is pairwise disjoint
// before the update, so this yields the same union as merge_dirty_ranges at O(n) instead of O(n^2)).
static void merge_dirty_range_at(struct htp_context * ctx, uint32_t k) {
    struct htp_dirty_range * r = &ctx->dirty_ranges[k];
    bool changed = true;
    while (changed) {
        changed = false;
        for (uint32_t j = 0, n_dr_j = dr_n(ctx); j < n_dr_j; j++) {
            struct htp_dirty_range * s = &ctx->dirty_ranges[j];
            if (j == k || !s->start || r->end < s->start || s->end < r->start) continue;
            r->start = MIN(r->start, s->start);
            r->end   = MAX(r->end, s->end);
            s->start = 0;
            s->end   = 0;
            changed  = true;
        }
    }
}

// Q35IDLE (DRCOMPACT): the table is compact (active ranges in [0, dirty_hi), pairwise disjoint and not touching), so a range
// that touches no active range goes straight into slot dirty_hi; one that touches some extends the first and absorbs the rest
// (merge_dirty_range_at). Outputs are added one after another, each against the ranges added before: the same union as
// dirty_all_fast. Returns false (caller runs the old path) when the table could overflow.
static bool dirty_all_compact(struct htp_context * ctx, const struct htp_tensor * const * tensors, uint32_t n) {
    if (ctx->dirty_hi + n > HTP_MAX_DIRTY_RANGES) return false;
    for (uint32_t i = 0; i < n; i++) {
        const struct htp_tensor * t = tensors[i];
        if (!t || (t->flags & (HTP_TENSOR_WEIGHT | HTP_TENSOR_FENCE))) continue;
        const uint32_t t_start = t->data;
        const uint32_t t_end   = t_start + t->size;
        int first = -1;
        for (uint32_t j = 0, n_dr_j = ctx->dirty_hi; j < n_dr_j; j++) {
            struct htp_dirty_range * r = &ctx->dirty_ranges[j];
            if (!r->start) continue;
            if (r->start <= t_end && t_start <= r->end) {
                r->start = MIN(r->start, t_start);
                r->end   = MAX(r->end, t_end);
                first = (int) j;
                break;
            }
        }
        if (first >= 0) {
            merge_dirty_range_at(ctx, (uint32_t) first);
        } else {
            struct htp_dirty_range * r = &ctx->dirty_ranges[ctx->dirty_hi++];
            r->start = t_start;
            r->end   = t_end;
        }
    }
    return true;
}

static bool dirty_all_fast(struct htp_context * ctx, const struct htp_tensor * const * tensors, uint32_t n) {
    if ((ctx->md_idle & HTP_IDLE_DRCOMPACT) && (ctx->md_f2 & HTP_F2_DIRTYHI) && dirty_all_compact(ctx, tensors, n)) return true;
    const struct htp_tensor * pending[HTP_OP_MAX_OUTPUTS];
    uint32_t n_pending = 0;

    for (uint32_t i = 0; i < n; i++) {
        const struct htp_tensor * t = tensors[i];
        if (!t || (t->flags & (HTP_TENSOR_WEIGHT | HTP_TENSOR_FENCE))) {
            continue;
        }
        const uint32_t t_start = t->data;
        const uint32_t t_end   = t_start + t->size;
        int first = -1;
        for (uint32_t j = 0, n_dr_j = dr_n(ctx); j < n_dr_j; j++) {
            struct htp_dirty_range * r = &ctx->dirty_ranges[j];
            if (!r->start) continue;
            if (r->start <= t_end && t_start <= r->end) {
                if (first < 0) {
                    first    = (int) j;
                    r->start = MIN(r->start, t_start);
                    r->end   = MAX(r->end, t_end);
                }
            }
        }
        if (first >= 0) {
            merge_dirty_range_at(ctx, (uint32_t) first);
        } else {
            pending[n_pending++] = t;
        }
    }

    // place the new ranges into empty slots; if the table is full fall back to the original eviction path
    uint32_t n_empty = 0;
    for (uint32_t j = 0; j < HTP_MAX_DIRTY_RANGES; j++) {
        if (!ctx->dirty_ranges[j].start) n_empty++;
    }
    if (n_pending > n_empty) {
        return false;
    }
    for (uint32_t i = 0, j = 0; i < n_pending; i++) {
        while (ctx->dirty_ranges[j].start) j++;
        ctx->dirty_ranges[j].start = pending[i]->data;
        ctx->dirty_ranges[j].end   = pending[i]->data + pending[i]->size;
        dr_bump(ctx, &ctx->dirty_ranges[j]);
        merge_dirty_range_at(ctx, j);
    }
    return true;
}

static void htp_tensor_dirty_all_(struct htp_context * ctx, const struct htp_tensor * const * tensors, uint32_t n);
// tensors in the arena (VTCM) take no L2 maintenance: they are left out of the dirty tracking and of the flush passes
MD_HOTZ
static uint32_t md_arena_filter(const struct htp_tensor * const * in, uint32_t n, const struct htp_tensor ** out) {
    uint32_t m = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (in[i] && md_in_vtcm(in[i]->data)) { out[i] = NULL; m++; } else out[i] = in[i];   // arena tensors; SD: static rows pointed into the ring
    }
    return m;
}
MD_HOTZ
void htp_tensor_dirty_all(struct htp_context * ctx, const struct htp_tensor * const * tensors, uint32_t n) {
    if (__builtin_expect(md_fresh_chk != 0, 0)) return;   // closure batch: no DDR value is HVX-stored and read in the step, so no per-op L2 maintenance (batch end flushes all of L2)
    const struct htp_tensor * f[2 * HTP_OP_MAX_INPUTS];
    if (__builtin_expect(md_arena_hi != 0, 0) && n <= 2 * HTP_OP_MAX_INPUTS && md_arena_filter(tensors, n, f)) tensors = f;
    htp_tensor_dirty_all_(ctx, tensors, n);
    dr_compact(ctx);   // Q35IDLE
}
MD_HOTZ
static void htp_tensor_dirty_all_(struct htp_context * ctx, const struct htp_tensor * const * tensors, uint32_t n) {
    if ((ctx->md_flags & HTP_MD_FASTDIRTY) && dirty_all_fast(ctx, tensors, n)) {
        return;
    }

    const struct htp_tensor * pending[HTP_OP_MAX_OUTPUTS];
    uint32_t n_pending = 0;

    for (uint32_t i = 0; i < n; i++) {
        const struct htp_tensor * t = tensors[i];
        if (!t || (t->flags & (HTP_TENSOR_WEIGHT | HTP_TENSOR_FENCE))) {
            continue;
        }

        uint32_t t_start = t->data;
        uint32_t t_end   = t_start + t->size;

        bool merged = false;
        for (uint32_t j = 0, n_dr_j = dr_n(ctx); j < n_dr_j; j++) {
            struct htp_dirty_range * r = &ctx->dirty_ranges[j];
            if (!r->start) continue;

            if (r->start <= t_end && t_start <= r->end) {
                uint32_t new_start = (t_start < r->start) ? t_start : r->start;
                uint32_t new_end   = (t_end > r->end)     ? t_end   : r->end;
                r->start = new_start;
                r->end   = new_end;
                merged   = true;
            }
        }

        if (!merged) {
            pending[n_pending++] = t;
        }
    }

    merge_dirty_ranges(ctx);

    if (n_pending == 0) {
        return;
    }

    uint32_t empty_indices[HTP_MAX_DIRTY_RANGES];
    uint32_t active_indices[HTP_MAX_DIRTY_RANGES];
    uint32_t n_active = 0;
    uint32_t n_empty  = 0;
    for (uint32_t j = 0; j < HTP_MAX_DIRTY_RANGES; j++) {
        if (ctx->dirty_ranges[j].start) {
            active_indices[n_active++] = j;
        } else {
            empty_indices[n_empty++]   = j;
        }
    }

    if (n_pending <= n_empty) {
        for (uint32_t i = 0; i < n_pending; i++) {
            uint32_t idx = empty_indices[i];
            struct htp_dirty_range * r = &ctx->dirty_ranges[idx];
            r->start = pending[i]->data;
            r->end   = pending[i]->data + pending[i]->size;
            dr_bump(ctx, r);
        }
        merge_dirty_ranges(ctx);
        return;
    }

    uint32_t n_evict = n_pending - n_empty;
    uint32_t total_evict_size = 0;
    for (uint32_t i = 0; i < n_evict; i++) {
        uint32_t idx = active_indices[i];
        struct htp_dirty_range * r = &ctx->dirty_ranges[idx];
        total_evict_size += r->end - r->start;
    }

    if (total_evict_size > HEX_L2_FLUSH_ALL_THRESHOLD) {
        flush_all_dcache(ctx);
        for (uint32_t i = 0; i < n_pending; i++) {
            struct htp_dirty_range * r = &ctx->dirty_ranges[i];
            r->start = pending[i]->data;
            r->end   = pending[i]->data + pending[i]->size;
            dr_bump(ctx, r);
        }
        merge_dirty_ranges(ctx);
        return;
    }

    if (total_evict_size > HEX_L2_FLUSH_WQ_THRESHOLD && ctx->n_threads > 1 && n_evict <= HTP_MAX_DIRTY_RANGES) {
        struct l2flush_multi_task task;
        task.trace    = ctx->trace;
        task.n_ranges = n_evict;

        uint32_t block_acc = 0;
        for (uint32_t i = 0; i < n_evict; i++) {
            uint32_t idx = active_indices[i];
            struct htp_dirty_range * r = &ctx->dirty_ranges[idx];

            struct l2flush_range * rg = &task.ranges[i];
            rg->start = hex_align_down((size_t) r->start, HEX_L2_LINE_SIZE);
            rg->end   = hex_align_up((size_t) r->end, HEX_L2_LINE_SIZE);
            rg->block_first = block_acc;
            rg->n_blocks = (rg->end - rg->start + HEX_L2_BLOCK_SIZE - 1) / HEX_L2_BLOCK_SIZE;
            block_acc += rg->n_blocks;
        }

        task.total_blocks      = block_acc;
        task.blocks_per_thread = fastdiv(block_acc + ctx->n_threads - 1, &ctx->n_threads_div);

        work_queue_run(ctx->work_queue, l2flush_multi_worker, &task, ctx->n_threads);
    } else {
        struct htp_thread_trace * tr = &ctx->trace[0];
        htp_trace_event_start(tr, HTP_TRACE_EVT_L2FLUSH, 0);
        for (uint32_t i = 0; i < n_evict; i++) {
            uint32_t idx = active_indices[i];
            struct htp_dirty_range * r = &ctx->dirty_ranges[idx];
            uint32_t size = r->end - r->start;
            hex_l2flush((void *) (uintptr_t) r->start, size);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_L2FLUSH, 0);
    }

    for (uint32_t i = 0; i < n_evict; i++) {
        uint32_t idx = active_indices[i];
        struct htp_dirty_range * r = &ctx->dirty_ranges[idx];
        r->start = pending[i]->data;
        r->end   = pending[i]->data + pending[i]->size;
        dr_bump(ctx, r);
    }

    for (uint32_t i = 0; i < n_empty; i++) {
        uint32_t idx = empty_indices[i];
        struct htp_dirty_range * r = &ctx->dirty_ranges[idx];
        r->start = pending[n_evict + i]->data;
        r->end   = pending[n_evict + i]->data + pending[n_evict + i]->size;
        dr_bump(ctx, r);
    }

    merge_dirty_ranges(ctx);
}

static void make_tensor_clean(struct htp_context * ctx, const struct htp_tensor * t) {
    if (!t || (t->flags & (HTP_TENSOR_WEIGHT | HTP_TENSOR_FENCE))) {
        return;
    }

    uint32_t t_start = t->data;
    uint32_t t_end   = t_start + t->size;

    for (uint32_t i = 0, n_dr_i = dr_n(ctx); i < n_dr_i; i++) {
        struct htp_dirty_range * r = &ctx->dirty_ranges[i];
        if (!r->start) continue;

        if (r->start < t_end && t_start < r->end) {
            if (t_start <= r->start && r->end <= t_end) {
                r->start = 0;
                r->end   = 0;
            } else if (t_start <= r->start) {
                r->start = t_end;
            } else if (r->end <= t_end) {
                r->end = t_start;
            }
        }
    }
}

static inline bool is_tensor_dirty(struct htp_context * ctx, const struct htp_tensor * t) {
    if (!t || (t->flags & (HTP_TENSOR_WEIGHT | HTP_TENSOR_FENCE))) {
        return false;
    }

    uint32_t t_start = t->data;
    uint32_t t_end   = t_start + t->size;

    for (uint32_t i = 0, n_dr_i = dr_n(ctx); i < n_dr_i; i++) {
        struct htp_dirty_range * r = &ctx->dirty_ranges[i];
        if (!r->start) continue;

        if (r->start < t_end && t_start < r->end) {
            return true;
        }
    }
    return false;
}

MD_HOTZ
static void flush_dirty_ranges(struct htp_context * ctx, const struct htp_dirty_range * ranges, uint32_t n_ranges, uint64_t total_dirty) {
    // memdec (HTP_MD_FASTDIRTY): small flushes inline, a work-queue dispatch costs more than flushing 64 KiB
    const uint64_t wq_threshold = (ctx->md_flags & HTP_MD_FASTDIRTY) ? 64 * 1024 : HEX_L2_FLUSH_WQ_THRESHOLD;
    if (total_dirty >= wq_threshold && ctx->n_threads > 1) {
        struct l2flush_multi_task task;
        task.trace    = ctx->trace;
        task.n_ranges = n_ranges;

        uint32_t block_acc = 0;
        for (uint32_t i = 0; i < n_ranges; i++) {
            const struct htp_dirty_range * r = &ranges[i];
            struct l2flush_range * rg = &task.ranges[i];
            rg->start = hex_align_down((size_t) r->start, HEX_L2_LINE_SIZE);
            rg->end   = hex_align_up((size_t) r->end, HEX_L2_LINE_SIZE);
            rg->block_first = block_acc;
            rg->n_blocks = (rg->end - rg->start + HEX_L2_BLOCK_SIZE - 1) / HEX_L2_BLOCK_SIZE;
            block_acc += rg->n_blocks;
        }

        task.total_blocks      = block_acc;
        task.blocks_per_thread = fastdiv(block_acc + ctx->n_threads - 1, &ctx->n_threads_div);

        work_queue_run(ctx->work_queue, l2flush_multi_worker, &task, ctx->n_threads);
    } else {
        struct htp_thread_trace * tr = &ctx->trace[0];
        htp_trace_event_start(tr, HTP_TRACE_EVT_L2FLUSH, 0);
        for (uint32_t i = 0; i < n_ranges; i++) {
            const struct htp_dirty_range * r = &ranges[i];
            hex_l2flush((void *) (uintptr_t) r->start, r->end - r->start);
        }
        htp_trace_event_stop(tr, HTP_TRACE_EVT_L2FLUSH, 0);
    }
}

void htp_flush_dirty_ranges(struct htp_context * ctx) {
    struct htp_dirty_range ranges[HTP_MAX_DIRTY_RANGES];
    uint32_t n_ranges = 0;
    uint64_t total_dirty = 0;

    for (uint32_t i = 0, n_dr_i = dr_n(ctx); i < n_dr_i; i++) {
        const struct htp_dirty_range * r = &ctx->dirty_ranges[i];
        if (!r->start) {
            continue;
        }
        ranges[n_ranges++] = *r;
        total_dirty += r->end - r->start;
    }

    if (total_dirty == 0) {
        return;
    }

    if (total_dirty > HEX_L2_FLUSH_ALL_THRESHOLD) {
        flush_all_dcache(ctx);
        return;
    }

    flush_dirty_ranges(ctx, ranges, n_ranges, total_dirty);
    memset(ctx->dirty_ranges, 0, sizeof(ctx->dirty_ranges));
    ctx->dirty_hi = 0;
}

// memdec (HTP_MD_ROWDIRTY): flush only the dirty bytes of each input (intersection with the dirty ranges)
MD_HOTZ
static bool flush_all_intersect(struct htp_context * ctx, const struct htp_tensor * const * tensors, uint32_t n) {
    struct htp_dirty_range ranges[HTP_MAX_DIRTY_RANGES];
    const struct htp_tensor * dirty_tensors[HTP_OP_MAX_INPUTS];
    uint32_t n_ranges = 0, n_dirty = 0;
    uint64_t total = 0;
    for (uint32_t i = 0; i < n; i++) {
        const struct htp_tensor * t = tensors[i];
        if (!t || (t->flags & (HTP_TENSOR_WEIGHT | HTP_TENSOR_FENCE))) continue;
        const uint32_t t_start = t->data, t_end = t->data + t->size;
        bool dirty = false;
        for (uint32_t j = 0, n_dr_j = dr_n(ctx); j < n_dr_j; j++) {
            const struct htp_dirty_range * r = &ctx->dirty_ranges[j];
            if (!r->start || !(r->start < t_end && t_start < r->end)) continue;
            if (n_ranges == HTP_MAX_DIRTY_RANGES) return false;
            ranges[n_ranges].start = MAX(r->start, t_start);
            ranges[n_ranges].end   = MIN(r->end, t_end);
            total += ranges[n_ranges].end - ranges[n_ranges].start;
            n_ranges++;
            dirty = true;
        }
        if (dirty) dirty_tensors[n_dirty++] = t;
    }
    if (!n_ranges) return true;
    if (total > HEX_L2_FLUSH_ALL_THRESHOLD) {
        flush_all_dcache(ctx);
        return true;
    }
    flush_dirty_ranges(ctx, ranges, n_ranges, total);
    for (uint32_t i = 0; i < n_dirty; i++) {
        make_tensor_clean(ctx, dirty_tensors[i]);
    }
    return true;
}

static void htp_tensor_flush_all_(struct htp_context * ctx, const struct htp_tensor * const * tensors, uint32_t n);
MD_HOTZ
void htp_tensor_flush_all(struct htp_context * ctx, const struct htp_tensor * const * tensors, uint32_t n) {
    if (__builtin_expect(md_fresh_chk != 0, 0)) return;   // closure batch: no DDR value is HVX-stored and read in the step, so no per-op L2 maintenance (batch end flushes all of L2)
    const struct htp_tensor * f[2 * HTP_OP_MAX_INPUTS];
    if (__builtin_expect(md_arena_hi != 0, 0) && n <= 2 * HTP_OP_MAX_INPUTS && md_arena_filter(tensors, n, f)) tensors = f;
    htp_tensor_flush_all_(ctx, tensors, n);
    dr_compact(ctx);   // Q35IDLE
}
static void htp_tensor_flush_all_(struct htp_context * ctx, const struct htp_tensor * const * tensors, uint32_t n) {
    if ((ctx->md_flags & HTP_MD_ROWDIRTY) && flush_all_intersect(ctx, tensors, n)) {
        return;
    }
    const struct htp_tensor * dirty_tensors[HTP_OP_MAX_INPUTS];
    struct htp_dirty_range ranges[HTP_OP_MAX_INPUTS];
    uint32_t n_dirty = 0;
    uint64_t total_dirty = 0;

    for (uint32_t i = 0; i < n; i++) {
        const struct htp_tensor * t = tensors[i];
        if (is_tensor_dirty(ctx, t)) {
            dirty_tensors[n_dirty++] = t;
            ranges[n_dirty - 1].start = t->data;
            ranges[n_dirty - 1].end   = t->data + t->size;
            total_dirty += t->size;
        }
    }

    if (total_dirty == 0) {
        return;
    }

    if (total_dirty > HEX_L2_FLUSH_ALL_THRESHOLD) {
        flush_all_dcache(ctx);
        return;
    }

    flush_dirty_ranges(ctx, ranges, n_dirty, total_dirty);
    for (uint32_t i = 0; i < n_dirty; i++) {
        make_tensor_clean(ctx, dirty_tensors[i]);
    }
}
