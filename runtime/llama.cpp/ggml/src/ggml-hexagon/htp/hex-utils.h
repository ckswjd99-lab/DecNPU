#ifndef HEX_UTILS_H
#define HEX_UTILS_H

#include "md-hot.h"   // MD_HOTZ
#include <stdbool.h>
#include <stdint.h>
#include <qurt_memory.h>
#include <qurt.h>

#include "hexagon_types.h"
#include "hexagon_protos.h"

#include "hex-fastdiv.h"
#include "hex-dump.h"
#include "hex-common.h"
#include "md-arena.h"   // no cache operation on arena (VTCM) addresses

static inline uint64_t hex_get_cycles() {
    uint64_t cycles = 0;
    asm volatile(" %0 = c15:14\n" : "=r"(cycles));
    return cycles;
}

static inline uint64_t hex_get_pktcnt() {
    uint64_t pktcnt;
    asm volatile(" %0 = c19:18\n" : "=r"(pktcnt));
    return pktcnt;
}

static inline void hex_l2fetch(const void * p, uint32_t width, uint32_t stride, uint32_t height) {
    if (__builtin_expect(md_arena_hi != 0, 0) && md_in_vtcm((uintptr_t) p)) return;   // arena data is in VTCM (no L2 line to fetch); SD: so are the static rows in the ring
    const uint64_t control = Q6_P_combine_RR(stride, Q6_R_combine_RlRl(width, height));
    Q6_l2fetch_AP((void *) p, control);
}

static inline void hex_l2fetch_block(const void * addr, size_t size) {
    if (size == 0) return;
    const uint32_t width = 16384; // 16KB rows
    const uint32_t height = (size + width - 1) / width;
    hex_l2fetch(addr, width, width, height);
}

// exact-extent prefetch: never touches memory beyond [addr, addr + size) rounded to the 128-B line (hex_l2fetch_block rounds the extent UP to 16 KiB rows: for the
// last tile-row of a tensor at the end of a mapped buffer, e.g. the lm_head with LLAMA_MDHEADLAST, it reads up to ~12 KiB past the buffer end)
MD_HOTZ
static inline void hex_l2fetch_exact(const void * addr, size_t size) {
    uintptr_t a = (uintptr_t) addr & ~(uintptr_t) 127, e = ((uintptr_t) addr + size + 127) & ~(uintptr_t) 127;
    while (a < e) {
        const uint32_t w = (uint32_t) ((e - a) < 16384 ? (e - a) : 16384);
        hex_l2fetch((const void *) a, w, w, 1);
        a += w;
    }
}

#define HEX_L2_LINE_SIZE           128
#define HEX_L2_BLOCK_SIZE          (HEX_L2_LINE_SIZE * 4) // flush granularity (chunks per thread)
#define HEX_L2_FLUSH_WQ_THRESHOLD  (4 * 1024)
#define HEX_L2_FLUSH_ALL_THRESHOLD (4 * 1024 * 1024)

extern volatile uint32_t hex_l2f_nosync;   // A/B (GGML_HEXAGON_MDNOSYNC=1): skip the completion barrier
// HTP_TAIL_PUBF (plan step.pub_fence): publish fence. Every cross-thread handoff of data written by HVX / HMX / scalar stores (job publish of the work queue,
// the QFUSE quant->consume barrier, HMX queue push and completion) is preceded by a syncht, i.e. the producer's stores are complete and globally observable
// before the flag that publishes them (H-PUB; the job END side already has it, work-queue.c). Set per batch from md_tail (main.c).
static inline void hex_l2flush(void * addr, size_t size) {
    if (size == 0) return;
    if (__builtin_expect(md_arena_hi != 0, 0) && md_in_vtcm((uintptr_t) addr)) return;   // arena data is in VTCM (not cached); SD: so are the static rows in the ring
    const uint32_t s = ((uint32_t) addr) & ~(HEX_L2_LINE_SIZE - 1);
    const uint32_t e = (((uint32_t) addr) + size + HEX_L2_LINE_SIZE - 1) & ~(HEX_L2_LINE_SIZE - 1);
    for (uint32_t i = s; i < e; i += HEX_L2_LINE_SIZE) {
        Q6_dccleaninva_A((void *) i);
    }
    // completion barrier: the write-back of the dirty lines must have reached DDR before anything that reads the range by DMA (agent K/V / state records,
    // SET_ROWS V, the next op's input DMA) is started or before the flushing worker reports done; without it the DMA can read stale DDR
    // (nondeterministic "bit-exact, then a one-step jump that persists"). MDNOSYNC=1 at build time restores the old behavior for A/B.
    if (!hex_l2f_nosync) asm volatile("syncht" ::: "memory");
}

static inline void hex_pause() {
    asm volatile(" pause(#255)\n");
}

#endif /* HEX_UTILS_H */
