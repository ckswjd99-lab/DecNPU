#ifndef HTP_MD_CARVE_H
#define HTP_MD_CARVE_H
// the one layout of the decode reserve (ctx->pf_base, pf_size): every VTCM region of a streamed batch is a named region here, laid out in this order and checked
// pairwise disjoint and inside the reserve. memdec.c md_pf_batch_begin takes its pointers from it; no other code computes reserve addresses (vtcm_carve_lint.py);
// the host build gate compiles this file and runs the layout + the checker over every combination of areas (carve_check.py).
#include <stdint.h>
enum { MDC_RING, MDC_RB, MDC_SCRATCH, MDC_ACT, MDC_KV, MDC_FUSE, MDC_ISLOT, MDC_KVW, MDC_LEAF, MDC_ARENA, MDC_CWIN, MDC_CUR, MDC_STAT, MDC_N };   // MDC_CUR / MDC_STAT: Llama tables (FACUR current rows, vtcm.static)
struct md_carve {
    uint32_t size[MDC_N];   // bytes per region (in: every region but the ring; out: the ring = ring_units x unit)
    uint32_t off[MDC_N];    // out: byte offset of each region from the reserve base
    uint32_t ring_units;    // out
};
// lays the regions out (ring first, then the others in enum order) and checks the result; 0 = ok, 1 = the reserve is too small (min_ring bytes of ring), 2 = a region
// overlaps another or leaves the reserve
uint32_t md_carve_layout(struct md_carve * c, uint32_t reserve, uint32_t unit, uint32_t min_ring);
// the checker alone (also run on a layout made elsewhere): 0 = every non-empty region inside [0, reserve) and pairwise disjoint; else 2, *bad = a | b << 8
uint32_t md_carve_check(const struct md_carve * c, uint32_t reserve, uint32_t * bad);
#endif
