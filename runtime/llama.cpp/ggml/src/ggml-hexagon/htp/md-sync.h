#pragma once
// Synchronization primitives of the checked-schedule runtime. Every cross-thread
// cross-domain ordering in new code goes through these. Findings behind them
//   a VTCM payload written before a release store of a token is visible after the acquire load of that token, on every thread.
//   DMA does not see cached stores and the cache does not see DMA writes: flush after a thread write that a DMA reads
//          invalidate before a thread read of data a DMA wrote (both followed by syncht).
//   dmpoll: not needed for ordinary progress (HW_ASSUMPTIONS variant 2), only to service UDMA exceptions such as TLB misses (Q4B)
//           a thread that owns a chain with outstanding descriptors should wait with md_wait_ge_dmpoll.
#include <stdint.h>
#include <stdbool.h>
#include <stdatomic.h>
#include <qurt.h>
#include "dma-queue.h"
#include "md-diag.h"

typedef atomic_uint md_tok_t;

// signal: all earlier stores (thread stores to VTCM or DRAM) are ordered before the token store.
static inline void md_signal(md_tok_t * t, uint32_t v) { atomic_store_explicit(t, v, memory_order_release); }
static inline uint32_t md_tok_peek(md_tok_t * t) { return atomic_load_explicit(t, memory_order_acquire); }

// wait until the token reaches at least v (wrap-safe signed compare); `site` names the wait in the hang table.
static inline void md_wait_ge(md_tok_t * t, uint32_t v, uint32_t site) {
    uint32_t spins = 0;
    while ((int32_t) (atomic_load_explicit(t, memory_order_acquire) - v) < 0) MD_SPIN_DIAG(spins, site, (uint32_t) (uintptr_t) t, v, 0);
}
// same, for a thread that owns a DMA chain: services UDMA exceptions of that chain while it waits (rule C11)
static inline void md_wait_ge_dmpoll(md_tok_t * t, uint32_t v, uint32_t site) {
    uint32_t spins = 0;
    while ((int32_t) (atomic_load_explicit(t, memory_order_acquire) - v) < 0) { (void) dmpoll(); MD_SPIN_DIAG(spins, site, (uint32_t) (uintptr_t) t, v, 0); }
}
// DMA done bit as a token: observe completion of one descriptor (any thread), acquire semantics for the destination data.
static inline void md_wait_desc(volatile dma_descriptor_2d * d, uint32_t site) {
    uint32_t spins = 0;
    while (!d->done) MD_SPIN_DIAG(spins, site, (uint32_t) (uintptr_t) d, 0, 0);
    atomic_thread_fence(memory_order_acquire);
}

// coherence actions on a byte range. Cross-domain edges only: thread -> DMA (flush) and DMA -> thread (invalidate).
static inline void md_flush(const void * p, size_t n) {
    qurt_mem_cache_clean((qurt_addr_t) p, (qurt_size_t) n, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
    asm volatile("syncht" ::: "memory");
}
static inline void md_invalidate(const void * p, size_t n) {
    qurt_mem_cache_clean((qurt_addr_t) p, (qurt_size_t) n, QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
    asm volatile("syncht" ::: "memory");
}

// region table (debug): every region a schedule uses is registered once; md_region_check enforces rule C2 (no overlap of live regions
// of one space) at registration, the host checker proves it before the run for planned regions.
enum { MD_SP_DRAM = 0, MD_SP_VTCM = 1 };
struct md_region { uintptr_t base; uint32_t size; uint8_t space, live; const char * name; };
#define MD_REGION_MAX 64
struct md_region_table { struct md_region r[MD_REGION_MAX]; uint32_t n; uint32_t bad; };

static inline int md_region_add(struct md_region_table * t, const char * name, uint8_t space, const void * base, uint32_t size) {
    if (t->n >= MD_REGION_MAX) { t->bad++; return -1; }
    const uintptr_t b = (uintptr_t) base;
    for (uint32_t i = 0; i < t->n; i++) {
        const struct md_region * o = &t->r[i];
        if (o->live && o->space == space && b < o->base + o->size && o->base < b + size) { t->bad++; return -2; }   // C2
    }
    t->r[t->n] = (struct md_region) { b, size, space, 1, name };
    return (int) t->n++;
}
static inline void md_region_free(struct md_region_table * t, int id) { if (id >= 0 && (uint32_t) id < t->n) t->r[id].live = 0; }
