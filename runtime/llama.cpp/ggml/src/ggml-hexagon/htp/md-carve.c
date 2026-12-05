// layout and disjointness check of the decode reserve (md-carve.h). Plain C: compiled by the DSP build and by the host gate.
#include "md-hot.h"   // MD_HOTZ
#include "md-carve.h"

MD_HOTZ
uint32_t md_carve_check(const struct md_carve * c, uint32_t reserve, uint32_t * bad) {
    *bad = 0;
    for (uint32_t a = 0; a < MDC_N; a++) {
        if (!c->size[a]) continue;
        if ((uint64_t) c->off[a] + c->size[a] > reserve) { *bad = a | 0xff00u; return 2; }
        for (uint32_t b = a + 1; b < MDC_N; b++) {
            if (!c->size[b]) continue;
            if (c->off[a] < c->off[b] + c->size[b] && c->off[b] < c->off[a] + c->size[a]) { *bad = a | b << 8; return 2; }
        }
    }
    return 0;
}

MD_HOTZ
uint32_t md_carve_layout(struct md_carve * c, uint32_t reserve, uint32_t unit, uint32_t min_ring) {
    uint64_t other = 0;
    for (uint32_t a = 1; a < MDC_N; a++) other += c->size[a];
    if ((uint64_t) reserve < other + min_ring) return 1;
    c->ring_units = (uint32_t) ((reserve - other) / unit);
    c->size[MDC_RING] = c->ring_units * unit;
    uint32_t o = 0;
    for (uint32_t a = 0; a < MDC_N; a++) { c->off[a] = o; o += c->size[a]; }
    uint32_t bad;
    return md_carve_check(c, reserve, &bad);
}
