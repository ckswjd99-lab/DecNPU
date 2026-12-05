// cold-translation pre-walk microbenchmark (included by memdec.c).
// Enabled by GGML_HEXAGON_DMABENCH=1 GGML_HEXAGON_MDLEAF=0x80000000 (HTP_LEAF_BENCH) with the startup map of every weight buffer
// (GGML_HEXAGON_MDMAP=1, MDF2 MAPALL|SRALL): the map decides which 8 MiB chunks are 4 KiB-leaf ("slow") and which are 2 MiB-leaf.
//
// Every test streams S = 16 MiB with thread 0 (1-D descriptors of B bytes, `depth` in flight) from a range that was last read
// several hundred MiB of traffic earlier (ranges advance through the longest slow / fast run, 8 MiB apart), i.e. its translations
// are cold as in a decode step. Pre-walk modes:
//   0 = none
//   1 = second chain (thread 1): 2-D probe descriptors (prow bytes per row, npg rows, 4 KiB source stride = one row per page) kept
//       up to `dist` bytes ahead of the bulk completion point, at most pdepth probe descriptors outstanding
//   2 = the same probes on thread 0's own chain: after each bulk descriptor, the pages `dist` bytes ahead (chain order)
//   3 = probe the whole range first (thread 0, waited for), then stream it (touch time reported separately)
//   4 = warm control: the range of the previous test streamed again immediately
//   5 = core-side probe (thread 1): l2fetch of one 128-B line per page (npg pages per l2fetch), paced like mode 1
//   7 = probe the whole range first on thread 1 (waited for), then stream it on thread 0 (does another chain warm this one?)
//   8 = bulk on `npg` chains (threads 0..npg-1), descriptor k on chain k % npg (dist = 0) or contiguous parts (dist = 1)
//   6 = capacity: probe the range first (as 3), then stream `dist` bytes of other slow memory (not timed), then stream the range
// Records (4 words each): cs 110: thr = config, var = median bulk MB/s of the reps, desc = min / 10 << 16 | max / 10,
// val = probe descriptors per test; cs 111: thr = config, var = median touch ns per page (mode 3); cs 112: run info.

struct lb_job {
    struct htp_context * ctx;
    uint64_t src; uint32_t bytes, B, depth;
    uint32_t mode, dist, prow, npg, pdepth;
    uint64_t xsrc;     // mode 6: the other slow memory
    uint32_t row;      // bulk: 0 = 1-D descriptors, else 2-D type with contiguous rows of `row` bytes
    atomic_uint done, stop, go;
    uint64_t t0, t1, tp;
    _Atomic uint64_t t1x;   // mode 8: latest chain end
    uint32_t nprobe;
};
static dma_queue_t lb_tq;
static struct htp_thread_trace lb_trace;   // max_events = 0: no trace events

static uint32_t lb_pstr = 4096;   // probe source stride (one row per lb_pstr bytes)
static inline bool lb_probe(dma_ring * r, uint8_t * dst, uint64_t a, uint32_t prow, uint32_t n) {
    return dma_ring_push_single_2d(r, dma_make_data(dst, a), prow, lb_pstr, prow, n);
}

static inline bool lb_bulk(dma_ring * r, uint8_t * dst, uint64_t src, const struct lb_job * j) {
    if (!j->row) return dma_ring_push_single_1d(r, dma_make_data(dst, src), j->B);
    return dma_ring_push_single_2d(r, dma_make_data(dst, src), j->row, j->row, j->row, j->B / j->row);
}

static void lb_fn(unsigned int n, unsigned int i, void * data) {
    struct lb_job * j = data;
    uint8_t * pv = j->ctx->vtcm_base + (7u << 20);
    if (i == 1 && j->mode == 5) {
        while (!atomic_load_explicit(&j->go, memory_order_acquire)) { }
        uint64_t p = j->src & ~4095ull;
        const uint64_t end = j->src + j->bytes, step = (uint64_t) j->npg * lb_pstr;
        while (!atomic_load_explicit(&j->stop, memory_order_relaxed) && p < end) {
            const uint64_t tgt = j->src + atomic_load_explicit(&j->done, memory_order_relaxed) + j->dist;
            if (p < tgt) { hex_l2fetch((const void *) (uintptr_t) p, 128, 4096, j->npg); p += step; j->nprobe++; }
        }
        return;
    }
    if (i == 1 && j->mode == 7) {
        dma_ring * r = j->ctx->dma[1]->ring0;
        const uint64_t t = md_ticks(), step = (uint64_t) j->npg * lb_pstr;
        for (uint64_t a = j->src & ~4095ull; a < j->src + j->bytes; a += step) {
            if (dma_ring_depth(r) >= j->pdepth) dma_ring_pop(r);
            lb_probe(r, pv, a, j->prow, j->npg); j->nprobe++;
        }
        while (!dma_ring_empty(r)) dma_ring_pop(r);
        j->tp = md_ticks() - t;
        atomic_store_explicit(&j->go, 2, memory_order_release);
        return;
    }
    if (i == 1) {
        if (j->mode != 1) return;
        while (!atomic_load_explicit(&j->go, memory_order_acquire)) { }
        dma_ring * r = j->ctx->dma[1]->ring0;
        uint64_t p = j->src & ~4095ull;
        const uint64_t end = j->src + j->bytes, step = (uint64_t) j->npg * lb_pstr;
        while (!atomic_load_explicit(&j->stop, memory_order_relaxed)) {
            const uint64_t tgt = j->src + atomic_load_explicit(&j->done, memory_order_relaxed) + j->dist;
            while (p < end && p < tgt && dma_ring_depth(r) < j->pdepth) {
                lb_probe(r, pv, p, j->prow, j->npg); p += step; j->nprobe++;
            }
            while (!dma_ring_empty(r) && r->desc[r->pop_idx].done) dma_ring_pop(r);
        }
        while (!dma_ring_empty(r)) dma_ring_pop(r);
        return;
    }
    if (i != 0) return;
    dma_ring * r = j->ctx->dma[0]->ring0;
    uint8_t * vt = j->ctx->vtcm_base;
    const uint32_t slot = hex_align_up(j->B, 2048), nd = j->bytes / j->B;
    if (j->mode == 3 || j->mode == 6) {
        const uint64_t t = md_ticks(), step = (uint64_t) j->npg * lb_pstr;
        for (uint64_t a = j->src & ~4095ull; a < j->src + j->bytes; a += step) {
            if (dma_ring_depth(r) >= j->pdepth) dma_ring_pop(r);
            lb_probe(r, pv, a, j->prow, j->npg); j->nprobe++;
        }
        while (!dma_ring_empty(r)) dma_ring_pop(r);
        j->tp = md_ticks() - t;
        if (j->mode == 6) md8_stream(j->ctx->dma[0], vt, j->xsrc, j->dist, 65536, 1, 16, 0);   // other slow memory in between
    }
    if (j->mode == 7) while (atomic_load_explicit(&j->go, memory_order_acquire) != 2) { }
    dma_ring * tr = lb_tq->ring0;
    uint64_t pa = (j->src + (j->mode == 2 ? j->dist : 0)) & ~4095ull;   // mode 2: next page to touch
    const uint64_t pend = j->src + j->bytes;
    j->t0 = md_ticks();
    atomic_store_explicit(&j->go, 1, memory_order_release);
    uint32_t pushed = 0, done = 0;
    for (; pushed < j->depth && pushed < nd; pushed++) {
        lb_bulk(r, vt + pushed * slot, j->src + (uint64_t) pushed * j->B, j);
        if (j->mode == 2) {
            const uint64_t tgt = j->src + (uint64_t) (pushed + 1) * j->B + j->dist;
            if ((pushed + 1) % j->npg == 0 && pa < tgt && pa < pend && ((tr->push_idx + 1) & tr->idx_mask) != tr->pop_idx) {
                const uint64_t te = tgt < pend ? tgt : pend;
                const uint32_t np = (uint32_t) ((te - pa + lb_pstr - 1) / lb_pstr);
                tr->tail = r->tail; lb_probe(tr, pv, pa, j->prow, np); r->tail = tr->tail; pa += (uint64_t) np * lb_pstr; j->nprobe++;
            }
        }
    }
    for (uint32_t k = 0; k < nd; k++) {
        uint8_t * d = (uint8_t *) dma_ring_pop(r).dst;
        done += j->B;
        atomic_store_explicit(&j->done, done, memory_order_relaxed);
        if (j->mode == 2) while (!dma_ring_empty(tr) && tr->desc[tr->pop_idx].done) dma_ring_pop(tr);
        if (pushed < nd) {
            lb_bulk(r, d, j->src + (uint64_t) pushed * j->B, j);
            pushed++;
            if (j->mode == 2) {
                const uint64_t tgt = j->src + (uint64_t) pushed * j->B + j->dist;
                if (pushed % j->npg == 0 && pa < tgt && pa < pend && ((tr->push_idx + 1) & tr->idx_mask) != tr->pop_idx) {
                    const uint64_t te = tgt < pend ? tgt : pend;
                    const uint32_t np = (uint32_t) ((te - pa + lb_pstr - 1) / lb_pstr);
                    tr->tail = r->tail; lb_probe(tr, pv, pa, j->prow, np); r->tail = tr->tail; pa += (uint64_t) np * lb_pstr; j->nprobe++;
                }
            }
        }
    }
    j->t1 = md_ticks();
    atomic_store_explicit(&j->stop, 1, memory_order_release);
    while (!dma_ring_empty(tr)) dma_ring_pop(tr);
}

// mode 8: bulk descriptors spread over several chains
static void lb_multi_fn(unsigned int n, unsigned int i, void * data) {
    struct lb_job * j = data;
    if (i >= j->npg) return;
    atomic_fetch_add(&j->done, 1);
    if (i == 0) { while (atomic_load(&j->done) < j->npg) { } j->t0 = md_ticks(); atomic_store_explicit(&j->go, 1, memory_order_release); }
    else while (!atomic_load_explicit(&j->go, memory_order_acquire)) { }
    dma_ring * r = j->ctx->dma[i]->ring0;
    const uint32_t slot = hex_align_up(j->B, 2048), nd = j->bytes / j->B, per = nd / j->npg;
    const uint32_t dep = j->depth / j->npg ? j->depth / j->npg : 1;
    uint8_t * vt = j->ctx->vtcm_base + (size_t) i * dep * slot;
    // descriptor index of this chain's m-th descriptor
    #define LB_K(m) (j->dist ? i * per + (m) : (m) * j->npg + i)
    uint32_t pushed = 0;
    for (; pushed < dep && pushed < per; pushed++) lb_bulk(r, vt + pushed * slot, j->src + (uint64_t) LB_K(pushed) * j->B, j);
    for (uint32_t m = 0; m < per; m++) {
        uint8_t * d = (uint8_t *) dma_ring_pop(r).dst;
        if (pushed < per) { lb_bulk(r, d, j->src + (uint64_t) LB_K(pushed) * j->B, j); pushed++; }
    }
    #undef LB_K
    const uint64_t t = md_ticks();
    uint64_t prev = atomic_load(&j->t1x);
    while (t > prev && !atomic_compare_exchange_weak(&j->t1x, &prev, t)) { }
}

struct lb_cfg { uint8_t fast, mode, npg, pdepth; uint16_t prow; uint32_t dist; uint32_t B, depth, row, off, pstr; };
static const struct lb_cfg lb_cfgs[] = {
    // round 1 (session f1): second chain npg 16 / pdepth 8 at 128 KiB .. 8 MiB, 16-B rows, npg 4 / 64, same chain, pre-touch,
    // 175,104-B descriptors; round 2 (f2): one page per probe at 32-256 KiB, l2fetch probes, capacity after 16-256 MiB;
    // round 3 (f3): bulk shape (1-D 16 KiB .. 1 MiB, depth 8-60, offset, 2-D rows), capacity 128 / 512 MiB; round 4 (f4):
    // pre-touch on another chain, same-chain probes every 1 / 4 / 16 descriptors; round 5 (f5): bulk over 2-3 chains,
    // single-page probes with 4-16 outstanding; round 6 (f6): sparse probes (one row per 8-2048 KiB).
    // Round 7: the warm unit (pre-touch stride 64 KiB .. 1 MiB) and sparse probes during the stream.
    { 0, 0, 1, 8, 64, 0, 46080, 32, 0, 0, 4096 },             //  0 slow, 1-D 46,080 B, depth 32
    { 0, 4, 1, 8, 64, 0, 46080, 32, 0, 0, 4096 },             //  1 warm control
    { 1, 0, 1, 8, 64, 0, 46080, 32, 0, 0, 4096 },             //  2 fast
    { 0, 3, 16, 8, 64, 0, 46080, 32, 0, 0, 65536 },           //  3 pre-touch one page per 64 KiB, then stream (round 6: = warm)
    { 0, 3, 8, 8, 64, 0, 46080, 32, 0, 0, 131072 },           //  4 one per 128 KiB
    { 0, 3, 4, 8, 64, 0, 46080, 32, 0, 0, 262144 },           //  5 one per 256 KiB
    { 0, 3, 2, 8, 64, 0, 46080, 32, 0, 0, 524288 },           //  6 one per 512 KiB
    { 0, 3, 1, 8, 64, 0, 46080, 32, 0, 0, 1u << 20 },         //  7 one per 1 MiB
    { 0, 2, 1, 8, 64, 1u << 20, 46080, 32, 0, 0, 65536 },     //  8 same chain, one row per 64 KiB after every descriptor, 1 MiB ahead
    { 0, 2, 1, 8, 64, 1u << 20, 46080, 32, 0, 0, 131072 },    //  9 one row per 128 KiB
    { 0, 2, 1, 8, 64, 1u << 20, 46080, 32, 0, 0, 262144 },    // 10 one row per 256 KiB
    { 1, 2, 1, 8, 64, 1u << 20, 46080, 32, 0, 0, 65536 },     // 11 fast, as 8
    { 0, 2, 1, 8, 64, 4u << 20, 46080, 32, 0, 0, 65536 },     // 12 as 8, 4 MiB ahead
    { 0, 2, 1, 8, 64, 256u << 10, 46080, 32, 0, 0, 65536 },   // 13 as 8, 256 KiB ahead
    { 0, 1, 4, 4, 64, 512u << 10, 46080, 32, 0, 0, 65536 },   // 14 second chain, one row per 64 KiB, 4 rows / probe, 4 outstanding, 512 KiB
    { 0, 1, 4, 4, 64, 512u << 10, 46080, 32, 0, 0, 131072 },  // 15 one row per 128 KiB
    { 1, 1, 4, 4, 64, 512u << 10, 46080, 32, 0, 0, 65536 },   // 16 fast, as 14
    { 0, 0, 1, 8, 64, 0, 46080, 32, 0, 0, 4096 },             // 17 slow (drift control)
    // Q35BIG round 8 (Qwen3.5-4B, weights 2.4 GB, ~1.5 GB in 4 KiB leaves): is one touch per 64 KiB still the warm unit?
    { 0, 3, 16, 8, 64, 0, 46080, 32, 0, 0, 4096 },            // 18 pre-touch every 4 KiB page, then stream
    { 0, 3, 16, 8, 64, 0, 46080, 32, 0, 0, 16384 },           // 19 one per 16 KiB
    { 0, 3, 16, 8, 64, 0, 46080, 32, 0, 0, 32768 },           // 20 one per 32 KiB
    { 0, 2, 1, 8, 64, 1u << 20, 46080, 32, 0, 0, 32768 },     // 21 same chain, one row per 32 KiB, 1 MiB ahead
    { 0, 2, 1, 8, 64, 1u << 20, 46080, 32, 0, 0, 16384 },     // 22 one row per 16 KiB
    { 0, 0, 1, 8, 64, 0, 165888, 32, 0, 0, 4096 },            // 23 slow, 1-D 165,888 B (4B ffn_down tile-row)
    { 0, 2, 1, 8, 64, 1u << 20, 165888, 32, 0, 0, 65536 },    // 24 as 23 + same-chain one row per 64 KiB
};
#define LB_NC (sizeof(lb_cfgs) / sizeof(lb_cfgs[0]))
#define LB_REPS 6

static uint32_t lb_med(uint32_t * v, uint32_t n) {
    for (uint32_t a = 1; a < n; a++) { const uint32_t x = v[a]; uint32_t b = a; while (b && v[b - 1] > x) { v[b] = v[b - 1]; b--; } v[b] = x; }
    return n ? v[n / 2] : 0;
}

// longest run of chunks with md8_slow(chunk) == want over the mapped ranges
static bool lb_run(bool want, uint64_t * lo, uint64_t * len) {
    *len = 0;
    for (uint32_t k = 0; k < md8_sr_n; k++) {
        const uint32_t nc = (uint32_t) ((md8_sr_hi[k] - md8_sr_lo[k]) >> 23);
        uint32_t c0 = 0;
        for (uint32_t c = 0; c <= nc; c++) {
            const bool s = c < nc && md8_slow(md8_sr_lo[k] + ((uint64_t) c << 23));
            if (c < nc && s == want) continue;
            if ((uint64_t) (c - c0) << 23 > *len) { *len = (uint64_t) (c - c0) << 23; *lo = md8_sr_lo[k] + ((uint64_t) c0 << 23); }
            c0 = c + 1;
        }
    }
    return *len >= (64u << 20);
}

static uint32_t * leaf_bench(struct htp_context * ctx, uint32_t * w, uint32_t * end) {
    uint64_t slo = 0, sl = 0, flo = 0, fl = 0;
    const bool hs = lb_run(true, &slo, &sl), hf = lb_run(false, &flo, &fl);
    w = md_put(w, end, 112, md8_sr_n, (uint32_t) (sl >> 20), (uint32_t) (fl >> 20), (hs ? 1 : 0) | (hf ? 2 : 0));
    if (!hs || ctx->n_threads < 2) return w;
    if (!lb_tq) { void * m = memalign(dma_queue_alignof(), dma_queue_sizeof(64)); if (!m) return w; lb_tq = dma_queue_init(m, 64, &lb_trace); }
    const uint32_t S = 16u << 20, G = 24u << 20;
    uint64_t sp = 0, fp = 0, last = slo;   // next range offsets in the slow / fast runs
    static uint32_t rate[LB_NC][LB_REPS], tpp[LB_NC][LB_REPS], npr[LB_NC];
    memset(npr, 0, sizeof(npr));
    for (int k = 0; k < 4; k++) md8_stream(ctx->dma[0], ctx->vtcm_base, hf ? flo : slo, 32u << 20, 65536, 1, 16, 0);   // clock warm-up
    for (uint32_t rep = 0; rep < LB_REPS; rep++) {
        for (uint32_t c = 0; c < LB_NC; c++) {
            const struct lb_cfg * g = &lb_cfgs[c];
            uint64_t src;
            if (g->mode == 4) src = last;
            else if (g->fast && hf) { if (fp + G > fl) fp = 0; src = flo + fp; fp += G; }
            else if (g->fast) { rate[c][rep] = 0; continue; }
            else { if (sp + G > sl) sp = 0; src = slo + sp; sp += G; }
            last = src;
            uint64_t xsrc = 0;
            if (g->mode == 6) {   // the in-between memory: the next ranges of the slow run (wrapping)
                if (sp + g->dist > sl) sp = 0;
                xsrc = slo + sp; sp += g->dist + (8u << 20);
            }
            struct lb_job j;
            memset(&j, 0, sizeof(j));
            j.ctx = ctx; j.src = src + g->off; j.bytes = S / g->B * g->B;
            j.B = g->B; j.depth = g->depth; j.row = g->row;
            lb_pstr = g->pstr;
            j.mode = g->mode == 4 ? 0 : g->mode; j.dist = g->dist; j.prow = g->prow; j.npg = g->npg; j.pdepth = g->pdepth; j.xsrc = xsrc;
            if (j.mode == 8) {
                work_queue_run(ctx->work_queue, lb_multi_fn, &j, j.npg);
                rate[c][rep] = md8_mbps((uint64_t) (j.bytes / j.B / j.npg) * j.npg * j.B, atomic_load(&j.t1x) - j.t0);
            } else {
                work_queue_run(ctx->work_queue, lb_fn, &j, (j.mode == 1 || j.mode == 5 || j.mode == 7) ? 2 : 1);
                rate[c][rep] = md8_mbps(j.bytes, j.t1 - j.t0);
            }
            tpp[c][rep] = (j.mode == 3 || j.mode == 6 || j.mode == 7) ? (uint32_t) (md_ticks_to_ns(j.tp) / (j.bytes >> 12)) : 0;
            npr[c] += j.nprobe;
        }
    }
    for (uint32_t c = 0; c < LB_NC; c++) {
        uint32_t v[LB_REPS]; memcpy(v, rate[c], sizeof(v));
        const uint32_t m = lb_med(v, LB_REPS);
        w = md_put(w, end, 110, c, m, ((v[0] / 10) << 16) | (v[LB_REPS - 1] / 10), npr[c] / LB_REPS);
        if (lb_cfgs[c].mode == 3 || lb_cfgs[c].mode == 6 || lb_cfgs[c].mode == 7) { memcpy(v, tpp[c], sizeof(v)); w = md_put(w, end, 111, c, lb_med(v, LB_REPS), 0, 0); }
    }
    return w;
}
