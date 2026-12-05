#pragma once
// MDGDNCHK: self-check of the GDN delta-state path (GGML_HEXAGON_MDGDNCHK=1, vbcfg 0x04000000).
// Per (step, layer, head) and per sample (128 B of every 4 KiB of the 64 KiB state row) three checksums:
//   W: record in VTCM after the kernel computed it (before the write-back)   -- worker thread
//   D: DDR row after the write-back completed (cache lines of the row cleaned+invalidated first)  -- agent thread
//   R: record in VTCM as read at the next step before the kernel computes   -- worker thread
// W != D: write-back lost / garbled data;  D != R: the read got stale / other data;  all equal: the corruption is in the compute.
#include <stdint.h>
#include <stdatomic.h>

#define GC_SLOTS 4096
#define GC_NS    16      // samples per head row (S_v = 128: one per 8 rows)
#define GC_SBYTES 128

struct gc_ent {
    _Atomic uint64_t key;      // DDR address of the head row (0 = free)
    uint32_t w[GC_NS], d[GC_NS];
    atomic_uint wv, dv;        // valid masks
    uint32_t layer, step;      // of the last write
};
extern struct gc_ent gc_tab[GC_SLOTS];
extern uint32_t gc_cnt[12];   // 8 inputs checked, 9 inputs stale (cached view != DDR truth), 10 first stale info (src<<24|step&0xffff), 11 spare
//      // 0 R compared, 1 R!=D, 2 W!=D, 3 R!=W (D missing), 4 D compared, 5 R unmatched, 6 first mismatch word, 7 ops checked
extern uint32_t gc_nlog;
// per-op record (MDGDNCHK): words 0 op ordinal, 1 layer (plan tile base), 2..6 hash of q k v g beta (DDR truth), 7..10 sum of the W sample hashes of heads 0-7 / 8-15 / 16-23 / 24-31
#define GC_REC_W 11
#define GC_REC_MAX 64
extern uint32_t gc_rec[GC_REC_MAX][GC_REC_W];
extern uint32_t gc_rec_n;

static inline uint32_t gc_sum(const void * p) {
    const volatile uint32_t * w = (const volatile uint32_t *) p;
    uint32_t h = 2166136261u;
    for (uint32_t i = 0; i < GC_SBYTES / 4; i++) h = (h ^ w[i]) * 16777619u;
    return h;
}
static inline struct gc_ent * gc_find(uint64_t key, int create) {
    uint32_t i = (uint32_t) ((key >> 12) * 2654435761u) >> 20;   // 12 bits
    for (uint32_t n = 0; n < 16; n++, i = (i + 1) & (GC_SLOTS - 1)) {
        uint64_t k = atomic_load_explicit(&gc_tab[i].key, memory_order_acquire);
        if (k == key) return &gc_tab[i];
        if (k == 0) {
            if (!create) return 0;
            uint64_t z = 0;
            if (atomic_compare_exchange_strong(&gc_tab[i].key, &z, key)) return &gc_tab[i];
            if (z == key) return &gc_tab[i];
        }
    }
    return 0;
}
