// px2: multi-chain UDMA arbitration microbenchmark (private copy only; included by memdec.c)
// Enabled by GGML_HEXAGON_DMABENCH=1 GGML_HEXAGON_MDB8=1 GGML_HEXAGON_MDMERGE=<sel> (sel 1..15 = px2 case group; the
// MERGE field only matters for the agent, which the bench batch does not use).
// Up to three chains (threads 0, 1, 2), each with its own descriptor shape and traffic pattern:
//   kind 1 = stream (depth in flight, refill on completion), 2 = probe (one descriptor at a time, gap between),
//   3 = burst (nb descriptors pushed at once, wait for all, gap; FA-like K/V), 4 = timer (thread 0 only: no DMA,
//   stops the others after qticks)
// Thread 0 decides the window: a stream stops after `quota` bytes, a timer after `qticks`; the others stop at its signal.
// Result records (4 words): cs = 70 + group, thr = config id, var = chain 0 MB/s, desc = chain 1 MB/s, val = chain 2 MB/s
//   (stream / burst chains) or mean probe latency ns (probe chain), and for burst / probe configs a second record
//   cs = 90 + group: var = chain 0 MB/s while a burst is active, desc = mean burst (or probe) ns, val = max ns.

struct px_spec {
    uint32_t kind, type;              // kind see above; type 0 = 1-D descriptor type, 1 = 2-D type
    uint32_t row, nrows, sstr, dstr;  // 2-D geometry (1-D: size = row * nrows)
    uint32_t depth, gap, nb;          // stream depth, probe / burst gap (qtimer ticks), descriptors per burst
    uint64_t src; uint32_t span;      // DDR source region (wraps), bytes
    uint32_t vto, soff;               // VTCM offset of this chain's slots, extra source offset (alignment tests)
    uint64_t bytes, nd, lat, lmax, t_end, bb_bytes, bticks;
    // Q35WB (group 9, read/write mixing): dir 1 = VTCM -> DDR (kind 1 write stream); kind 6 = one chain with wn writes of wb
    // bytes then nr reads per group; kind 7 = paced write bursts (wn x wb bytes each time chain 0 has read `per` more bytes)
    uint32_t dir, wb, wn, nr; uint64_t per, wdst; uint32_t wspan, wvto; uint64_t wbytes;
};
struct px_job {
    struct htp_context * ctx;
    struct px_spec s[3];
    uint32_t n; uint64_t quota, qticks, t0;
    atomic_uint ready, go, stop, burst;
    atomic_uint rprog;                // Q35WB: chain 0 read progress (KiB)
};

static inline uint32_t px_bytes(const struct px_spec * s) { return s->row * s->nrows; }
static inline uint32_t px_sbytes(const struct px_spec * s) { return s->type ? s->sstr * (s->nrows - 1) + s->row : s->row * s->nrows; }
static inline uint32_t px_slot(const struct px_spec * s) {
    return hex_align_up(s->type ? s->dstr * (s->nrows - 1) + s->row : s->row * s->nrows, 128);
}
static inline uint64_t px_addr(const struct px_spec * s, uint64_t k) {
    const uint32_t bs = px_sbytes(s); const uint64_t nin = s->span / bs;
    return s->src + s->soff + (k % nin) * bs;
}
static inline bool px_push(dma_ring * r, const struct px_spec * s, uint8_t * dst, uint64_t src) {
    if (s->type == 0) return dma_ring_push_single_1d(r, dma_make_data(dst, src), s->row * s->nrows);
    return dma_ring_push_single_2d(r, dma_make_data(dst, src), s->dstr, s->sstr, s->row, s->nrows);
}

// Q35WB: VTCM -> DDR descriptor (1-D, or 2-D single row like the GDN state write-back dma_queue_push)
static inline bool px_pushw(dma_ring * r, uint32_t type, uint32_t bytes, uint64_t ddr, uint8_t * vt) {
    if (type == 0) return dma_ring_push_single_1d(r, dma_make_data(ddr, vt), bytes);
    return dma_ring_push_single_2d(r, dma_make_data(ddr, vt), bytes, bytes, bytes, 1);
}
static inline uint64_t px_waddr(const struct px_spec * s, uint64_t k) { return s->wdst + (k * s->wb) % (s->wspan / s->wb * s->wb); }

static void px_fn(unsigned int n, unsigned int i, void * data) {
    struct px_job * j = data;
    if (i >= j->n) return;
    struct px_spec * s = &j->s[i];
    atomic_fetch_add(&j->ready, 1);
    if (i == 0) {
        while (atomic_load(&j->ready) < j->n) { }
        j->t0 = md_ticks();
        atomic_store(&j->go, 1);
    } else {
        while (!atomic_load(&j->go)) { }
    }
    if (s->kind == 0) return;
    dma_ring * r = j->ctx->dma[i]->ring0;
    uint8_t * vt = j->ctx->vtcm_base + s->vto;
    const uint32_t B = px_bytes(s), slot = px_slot(s);
    uint64_t k = 0;
    if (s->kind == 4) {   // timer
        while (md_ticks() - j->t0 < j->qticks) { }
        atomic_store(&j->stop, 1);
        s->t_end = md_ticks();
        return;
    }
    if (s->kind == 1 && s->dir) {   // Q35WB: write stream (chain 0: until quota bytes; others: until stop)
        const uint8_t * vw = j->ctx->vtcm_base + s->wvto;
        for (uint32_t d = 0; d < s->depth; d++, k++) px_pushw(r, s->type, s->wb, px_waddr(s, k), (uint8_t *) vw + (k % 16) * s->wb);
        while (1) {
            dma_ring_pop(r); s->wbytes += s->wb; s->nd++;
            if (i == 0) { if (s->wbytes >= j->quota) { atomic_store(&j->stop, 1); break; } }
            else if (atomic_load_explicit(&j->stop, memory_order_relaxed)) break;
            px_pushw(r, s->type, s->wb, px_waddr(s, k), (uint8_t *) vw + (k % 16) * s->wb); k++;
        }
        s->t_end = md_ticks();
        dma_ring_flush(r);
        return;
    }
    if (s->kind == 6) {   // Q35WB: one chain, groups of wn writes then nr reads (chain 0 only; stops at quota read bytes)
        const uint8_t * vw = j->ctx->vtcm_base + s->wvto;
        const uint32_t G = s->wn + s->nr;
        uint8_t ty[256]; uint32_t ph = 0, pp = 0; uint64_t rk = 0, wk = 0;
        #define PX6_PUSH() do { if ((k % G) < s->wn) { px_pushw(r, s->type, s->wb, px_waddr(s, wk), (uint8_t *) vw + (wk % 16) * s->wb); wk++; ty[ph++ & 255] = 1; } \
                                else { px_push(r, s, vt + (rk % s->depth) * slot, px_addr(s, rk)); rk++; ty[ph++ & 255] = 0; } k++; } while (0)
        for (uint32_t d = 0; d < s->depth; d++) PX6_PUSH();
        while (1) {
            dma_ring_pop(r);
            if (ty[pp++ & 255]) s->wbytes += s->wb; else s->bytes += B;
            s->nd++;
            if (s->bytes >= j->quota) break;
            PX6_PUSH();
        }
        #undef PX6_PUSH
        while (pp != ph) { dma_ring_pop(r); if (ty[pp++ & 255]) s->wbytes += s->wb; else s->bytes += B; }
        atomic_store(&j->stop, 1);
        s->t_end = md_ticks();
        return;
    }
    if (s->kind == 7) {   // Q35WB: paced write bursts on this chain, triggered by chain 0's read progress (burst k at k * per)
        const uint8_t * vw = j->ctx->vtcm_base + s->wvto;
        uint64_t next = 0, wk = 0;
        while (!atomic_load_explicit(&j->stop, memory_order_relaxed)) {
            if ((uint64_t) atomic_load_explicit(&j->rprog, memory_order_relaxed) * 1024 < next) continue;
            uint32_t pushed = 0, popped = 0;
            for (; pushed < s->wn && pushed < s->depth; pushed++, wk++) px_pushw(r, s->type, s->wb, px_waddr(s, wk), (uint8_t *) vw + (wk % 16) * s->wb);
            while (popped < s->wn) {
                dma_ring_pop(r); popped++;
                if (pushed < s->wn) { px_pushw(r, s->type, s->wb, px_waddr(s, wk), (uint8_t *) vw + (wk % 16) * s->wb); pushed++; wk++; }
            }
            s->wbytes += (uint64_t) s->wn * s->wb; s->nd++;
            next += s->per;
        }
        s->t_end = md_ticks();
        return;
    }
    if (s->kind == 1) {
        for (uint32_t d = 0; d < s->depth; d++, k++) px_push(r, s, vt + d * slot, px_addr(s, k));
        while (1) {
            uint8_t * d = (uint8_t *) dma_ring_pop(r).dst;
            s->bytes += B; s->nd++;
            if (i == 0) atomic_store_explicit(&j->rprog, (uint32_t) (s->bytes >> 10), memory_order_relaxed);   // Q35WB
            if (i == 0 && atomic_load_explicit(&j->burst, memory_order_relaxed)) s->bb_bytes += B;
            if (i == 0) {
                if (s->bytes >= j->quota) { atomic_store(&j->stop, 1); break; }
            } else if (atomic_load_explicit(&j->stop, memory_order_relaxed)) break;
            px_push(r, s, d, px_addr(s, k)); k++;
        }
        s->t_end = md_ticks();
        dma_ring_flush(r);
        return;
    }
    if (s->kind == 5) {   // dependent scalar loads, 4,224-B stride over the span (each one an L2 miss), batches of 64
        uint64_t a = s->src; uint32_t x = 0; const uint32_t zm = s->soff;   // soff = 0 at run time (keeps the dependency)
        while (!atomic_load_explicit(&j->stop, memory_order_relaxed)) {
            const uint64_t t = md_ticks();
            for (uint32_t q = 0; q < 64; q++) {
                x = *(volatile const uint32_t *) (uintptr_t) (a + (x & zm));
                a += 4224; if (a + 4224 >= s->src + s->span) a = s->src + ((a - s->src + 128) % 4224);
            }
            s->lat += md_ticks() - t; s->nd += 64;
            { const uint64_t t2 = md_ticks(); while (md_ticks() - t2 < s->gap) { } }
        }
        s->lmax = x;
        s->t_end = md_ticks();
        return;
    }
    while (!atomic_load_explicit(&j->stop, memory_order_relaxed)) {
        { const uint64_t t = md_ticks(); while (md_ticks() - t < s->gap) { } }
        if (atomic_load_explicit(&j->stop, memory_order_relaxed)) break;
        const uint32_t nb = s->kind == 3 ? s->nb : 1;
        if (s->kind == 3) atomic_store(&j->burst, 1);
        const uint64_t t = md_ticks();
        for (uint32_t d = 0; d < nb; d++, k++) px_push(r, s, vt + d * slot, px_addr(s, k));
        for (uint32_t d = 0; d < nb; d++) dma_ring_pop(r);
        const uint64_t dt = md_ticks() - t;
        if (s->kind == 3) atomic_store(&j->burst, 0);
        s->bytes += (uint64_t) nb * B; s->nd++; s->lat += dt; if (dt > s->lmax) s->lmax = dt;
        s->bticks += dt;
    }
    s->t_end = md_ticks();
}

// shape helpers
static inline struct px_spec px_2d(uint32_t row, uint32_t nrows, uint32_t dstr) {
    struct px_spec s; memset(&s, 0, sizeof(s)); s.type = 1; s.row = row; s.nrows = nrows; s.sstr = row; s.dstr = dstr; return s;
}
static inline struct px_spec px_1d(uint32_t bytes) {
    struct px_spec s; memset(&s, 0, sizeof(s)); s.type = 0; s.row = bytes; s.nrows = 1; s.sstr = bytes; s.dstr = bytes; return s;
}
// weight-like A shapes (DDR bytes per descriptor ~18,432 = 0.6B K=1024 split tile-row)
#define PX_NA 21
static struct px_spec px_ashape(uint32_t a) {
    static const uint16_t rows[19] = { 64, 128, 192, 256, 288, 512, 576, 640, 768, 1024, 1152, 1536, 2048, 2304, 3072, 4608, 6144, 9216, 18432 };
    if (a < 19) { const uint32_t r = rows[a]; return px_2d(r, 18432 / r, r); }   // contiguous rows (640: 28 rows = 17,920 B)
    if (a == 19) return px_1d(18432);
    return px_2d(576, 32, 640);   // a == 20: agent 640-B VTCM slot shape
}

static void px_run(struct htp_context * ctx, struct px_job * j) {
    atomic_store(&j->ready, 0); atomic_store(&j->go, 0); atomic_store(&j->stop, 0); atomic_store(&j->burst, 0); atomic_store(&j->rprog, 0);
    for (uint32_t i = 0; i < 3; i++) { j->s[i].bytes = j->s[i].nd = j->s[i].lat = j->s[i].lmax = j->s[i].t_end = j->s[i].bb_bytes = j->s[i].bticks = j->s[i].wbytes = 0; }
    work_queue_run(ctx->work_queue, px_fn, j, j->n);
}
static inline uint32_t px_rate(const struct px_job * j, uint32_t i) {
    const struct px_spec * s = &j->s[i];
    if (s->kind == 0 || s->kind == 4 || !s->t_end) return 0;
    return md8_mbps(s->bytes, s->t_end - j->t0);
}
static inline uint32_t px_lat_ns(const struct px_spec * s) { return s->nd ? (uint32_t) (s->lat * 10000ull / 192ull / s->nd) : 0; }

static uint32_t * px_out(uint32_t * w, uint32_t * end, uint32_t grp, uint32_t id, const struct px_job * j) {
    uint32_t v[3];
    for (uint32_t i = 0; i < 3; i++) v[i] = (j->s[i].kind == 2) ? px_lat_ns(&j->s[i]) : px_rate(j, i);
    w = md_put(w, end, 70 + grp, id, v[0], v[1], v[2]);
    for (uint32_t i = 1; i < 3; i++) {
        const struct px_spec * s = &j->s[i];
        if (s->kind == 3) {
            const uint32_t bb = s->bticks ? md8_mbps(j->s[0].bb_bytes, s->bticks) : 0;
            w = md_put(w, end, 90 + grp, (i << 12) | id, s->kind == 3 ? bb : (uint32_t) s->nd, px_lat_ns(s), md_ticks_to_ns(s->lmax));
        }
    }
    return w;
}

static uint32_t * px2_bench(struct htp_context * ctx, const struct htp_buf_desc * bufs, uint32_t n_bufs, uint32_t * w, uint32_t * end, uint32_t sel) {
    const uint32_t bi = md8_wbuf(ctx, bufs, n_bufs);
    if (!n_bufs || bufs[bi].size < 280ull * 1024 * 1024 || ctx->n_threads < 3) return md_put(w, end, 99, ctx->n_threads, sel, (uint32_t) (bufs[bi].size >> 20), 0);
    const uint64_t b0 = (bufs[bi].base + 4095) & ~4095ull;
    for (int k = 0; k < 16; k++) md8_stream(ctx->dma[0], ctx->vtcm_base, b0, 32u << 20, 65536, 1, 16, 0);   // warm-up (512 MiB)
    const uint64_t RA = b0 + (16u << 20), RB = b0 + (128u << 20), RC = b0 + (208u << 20);
    struct px_job j;
    const uint32_t gap2us = 38, QA = 32u << 20;
    // chain templates
    struct px_spec kv2 = px_2d(131072, 1, 131072);   // FASH K/V block: dma_queue_push contiguous -> single-row 2-D type
    struct px_spec kv1 = px_1d(131072);
    #define PX_A(sp)  do { j.s[0] = (sp); j.s[0].kind = 1; j.s[0].depth = 16; j.s[0].src = RA; j.s[0].span = 96u << 20; j.s[0].vto = 0; } while (0)
    #define PX_B(sp, kd, dep) do { j.s[1] = (sp); j.s[1].kind = (kd); j.s[1].depth = (dep); j.s[1].src = RB; j.s[1].span = 64u << 20; j.s[1].vto = 1u << 20; } while (0)
    #define PX_C(sp, kd, dep) do { j.s[2] = (sp); j.s[2].kind = (kd); j.s[2].depth = (dep); j.s[2].src = RC; j.s[2].span = 16u << 20; j.s[2].vto = 7u << 20; j.s[2].gap = gap2us; } while (0)
    #define PX_T0()   do { memset(&j.s[0], 0, sizeof(j.s[0])); j.s[0].kind = 4; } while (0)
    memset(&j, 0, sizeof(j)); j.ctx = ctx;

    if (sel == 1) {   // two-chain share: A shape vs (none, K/V 2-D single row, K/V 1-D, same shape)
        for (uint32_t a = 0; a < PX_NA; a++) {
            for (uint32_t b = 0; b < 4; b++) {
                memset(&j, 0, sizeof(j)); j.ctx = ctx; j.quota = QA; j.n = b ? 2 : 1;
                PX_A(px_ashape(a));
                if (b == 1) PX_B(kv2, 1, 8);
                if (b == 2) PX_B(kv1, 1, 8);
                if (b == 3) PX_B(px_ashape(a), 1, 16);
                px_run(ctx, &j);
                w = px_out(w, end, 1, (b << 8) | a, &j);
            }
        }
    } else if (sel == 2) {   // probe latency: A shape + probe chain (2 KiB, 256 B), + K/V stream + probe 2 KiB
        static const uint32_t pz[3] = { 2048, 256, 16384 };
        for (uint32_t p = 0; p < 3; p++) {   // baselines: probe alone (timer 1 ms), probe with K/V stream only
            for (uint32_t kv = 0; kv < 2; kv++) {
                if (kv && p) continue;
                memset(&j, 0, sizeof(j)); j.ctx = ctx; j.qticks = 19200; j.n = 3;
                PX_T0(); if (kv) PX_B(kv2, 1, 8);
                PX_C(px_2d(pz[p], 1, pz[p]), 2, 1);
                px_run(ctx, &j);
                w = px_out(w, end, 2, 0x800 | (kv << 4) | p, &j);
            }
        }
        for (uint32_t a = 0; a < PX_NA; a++) {
            for (uint32_t m = 0; m < 3; m++) {   // m 0 = A + probe 2K, 1 = A + probe 256, 2 = A + K/V + probe 2K
                memset(&j, 0, sizeof(j)); j.ctx = ctx; j.quota = QA; j.n = 3;
                PX_A(px_ashape(a));
                if (m == 2) PX_B(kv2, 1, 8);
                PX_C(px_2d(m == 1 ? 256 : 2048, 1, m == 1 ? 256 : 2048), 2, 1);
                px_run(ctx, &j);
                w = px_out(w, end, 2, (m << 8) | a, &j);
            }
        }
    } else if (sel == 3) {   // alignment (source offset 0 / 64) and VTCM stride (= row / row + 64), vs K/V and vs probe
        static const uint16_t R[6] = { 256, 512, 576, 1024, 1152, 2304 };
        for (uint32_t ri = 0; ri < 6; ri++) for (uint32_t so = 0; so < 2; so++) for (uint32_t ds = 0; ds < 2; ds++) {
            for (uint32_t m = 0; m < 2; m++) {
                memset(&j, 0, sizeof(j)); j.ctx = ctx; j.quota = QA; j.n = m ? 3 : 2;
                struct px_spec a = px_2d(R[ri], 18432 / R[ri], R[ri] + (ds ? 64 : 0)); a.soff = so ? 64 : 0;
                PX_A(a);
                if (m == 0) PX_B(kv2, 1, 8);
                else PX_C(px_2d(2048, 1, 2048), 2, 1);
                px_run(ctx, &j);
                w = px_out(w, end, 3, (m << 8) | (ri << 4) | (so << 1) | ds, &j);
            }
        }
    } else if (sel == 4 || sel == 5) {   // FA-like K/V bursts (nb = 8: n_kv 256, 32: n_kv 1024) while A streams
        // B shapes: 0 2-D single row 128K, 1 1-D 128K, 2 2-D 2048-B rows, 3 2-D 1024-B rows, 4 2-D 512-B rows, 5 2-D 576-B rows (227 rows), 6 32 KiB single-row pieces
        static const uint8_t ash[4] = { 6, 19, 20, 18 };   // A: 576-row contiguous, 1-D, 576->640, single-row 18K
        const uint32_t nbv = sel == 4 ? 8 : 32;
        for (uint32_t bs = 0; bs < 7; bs++) {
            struct px_spec b = bs == 0 ? kv2 : bs == 1 ? kv1 : bs == 2 ? px_2d(2048, 64, 2048) : bs == 3 ? px_2d(1024, 128, 1024)
                             : bs == 4 ? px_2d(512, 256, 512) : bs == 5 ? px_2d(576, 227, 576) : px_2d(32768, 1, 32768);
            const uint32_t nb = bs == 6 ? nbv * 4 : nbv;
            for (uint32_t ai = 0; ai < 5; ai++) {   // ai 4 = no A (burst alone, timer 3 ms)
                memset(&j, 0, sizeof(j)); j.ctx = ctx; j.quota = 64u << 20; j.qticks = 19200 * 3; j.n = 2;
                if (ai < 4) PX_A(px_ashape(ash[ai])); else PX_T0();
                PX_B(b, 3, 1); j.s[1].nb = nb; j.s[1].gap = 19 * 40;   // 40 us between bursts
                px_run(ctx, &j);
                w = px_out(w, end, sel, (bs << 4) | ai, &j);
            }
        }
    } else if (sel == 6) {   // A depth (in-flight) x shape with K/V stream: is the share set by queue occupancy?
        static const uint8_t ash[3] = { 6, 19, 20 };
        static const uint8_t dep[5] = { 1, 2, 4, 8, 16 };
        for (uint32_t ai = 0; ai < 3; ai++) for (uint32_t di = 0; di < 5; di++) for (uint32_t bd = 0; bd < 3; bd++) {
            static const uint8_t bdep[3] = { 1, 2, 8 };
            memset(&j, 0, sizeof(j)); j.ctx = ctx; j.quota = QA; j.n = 2;
            PX_A(px_ashape(ash[ai])); j.s[0].depth = dep[di];
            PX_B(kv2, 1, bdep[bd]);
            px_run(ctx, &j);
            w = px_out(w, end, 6, (ai << 8) | (di << 4) | bd, &j);
        }
    } else if (sel == 8) {   // core L2-miss latency (dependent scalar loads, thread 1) while thread 0 streams shape a; val = ns per load
        static const uint8_t ash[10] = { 1, 3, 4, 5, 6, 8, 10, 19, 20, 13 };   // 128 256 288 512 576 768 1152 1-D 576->640 2304
        for (uint32_t rep = 0; rep < 2; rep++) {
            memset(&j, 0, sizeof(j)); j.ctx = ctx; j.qticks = 19200; j.n = 2;   // no stream: 1 ms timer
            PX_T0(); j.s[1] = px_1d(4); j.s[1].kind = 5; j.s[1].src = RC; j.s[1].span = 32u << 20; j.s[1].gap = 4; j.s[1].nrows = 1;
            px_run(ctx, &j);
            w = md_put(w, end, 78, 0x800 | rep, 0, (uint32_t) j.s[1].nd, j.s[1].nd ? (uint32_t) (j.s[1].lat * 10000ull / 192ull * 10 / j.s[1].nd) : 0);
            for (uint32_t ai = 0; ai < 10; ai++) {
                memset(&j, 0, sizeof(j)); j.ctx = ctx; j.quota = QA; j.n = 2;
                PX_A(px_ashape(ash[ai]));
                j.s[1] = px_1d(4); j.s[1].kind = 5; j.s[1].src = RC; j.s[1].span = 32u << 20; j.s[1].gap = 4; j.s[1].nrows = 1;
                px_run(ctx, &j);
                w = md_put(w, end, 78, (rep << 8) | ash[ai], px_rate(&j, 0), (uint32_t) j.s[1].nd, j.s[1].nd ? (uint32_t) (j.s[1].lat * 10000ull / 192ull * 10 / j.s[1].nd) : 0);
            }
        }
    } else if (sel == 9) {   // Q35WB: read/write mixing. Chain 0 reads the agent shape (576-B contiguous rows, 18,432 B, depth 16);
        // writes go VTCM -> DDR (DSP heap buffer). Records: cs 79 thr = config id, var = read MB/s, desc = write
        // MB/s, val = total (read + write) MB/s, all over the config window (t0 .. last chain end); cs 89 thr = id, var = window
        // ns / 100, desc = read KiB, val = write KiB. Config ids: 0x00 read alone; 0x0d write alone (d = shape / depth);
        // 0x1d read + unpaced write stream on chain 1; 0x2RB paced write bursts on chain 1; 0x3RB the same pattern on chain 0
        // alone (writes in the read chain); R = read:write ratio index (2, 14), B = burst index (16K, 64K, 256K, 1M, 4M).
        // writes go into a 16 MiB DSP heap buffer (writing into a mapped buffer of the batch would clobber its inputs)
        void * wbuf = memalign(4096, 16u << 20);
        if (!wbuf) return md_put(w, end, 99, 9, 0, 0, 0);
        const uint64_t WD = (uint64_t) (uintptr_t) wbuf;
        const uint32_t WS = 16u << 20;
        w = md_put(w, end, 88, 0, 16u << 10, WS >> 10, n_bufs);
        static const uint32_t RAT[2] = { 2, 14 };
        static const uint32_t BUR[5] = { 16384, 65536, 262144, 1u << 20, 4u << 20 };
        #define PX_W(c, kd, ty, wbb, dep) do { j.s[c].kind = (kd); j.s[c].dir = 1; j.s[c].type = (ty); j.s[c].wb = (wbb); j.s[c].depth = (dep); \
            j.s[c].wdst = WD; j.s[c].wspan = WS; j.s[c].wvto = 4u << 20; } while (0)
        for (uint32_t rep = 0; rep < 3; rep++) {
            for (uint32_t id = 0; id < 0x400; id++) {
                const uint32_t grp = id >> 8, ri = (id >> 4) & 15, bi2 = id & 15;
                memset(&j, 0, sizeof(j)); j.ctx = ctx; j.quota = QA; j.n = 1;
                if (grp == 0) {
                    if (id > 5) continue;
                    if (id == 0) { PX_A(px_ashape(6)); }
                    else {   // write alone: 1 16K 2-D d4, 2 16K 2-D d16, 3 64K 2-D d4, 4 64K 2-D d16, 5 16K 1-D d16
                        memset(&j.s[0], 0, sizeof(j.s[0]));
                        PX_W(0, 1, id == 5 ? 0 : 1, (id == 3 || id == 4) ? 65536 : 16384, (id == 2 || id == 4 || id == 5) ? 16 : 4);
                    }
                } else if (grp == 1) {
                    if (ri || bi2 > 1) continue;
                    j.n = 2; PX_A(px_ashape(6)); memset(&j.s[1], 0, sizeof(j.s[1])); PX_W(1, 1, 1, bi2 ? 65536 : 16384, 4);
                } else {
                    if (ri > 1 || bi2 > 4) continue;
                    if (ri == 0 && bi2 == 4) continue;   // 4 MiB bursts only at 1:14
                    const uint32_t Bb = BUR[bi2], wbb = Bb < 65536 ? Bb : 65536;
                    const uint64_t per = (uint64_t) Bb * RAT[ri];
                    j.quota = (uint64_t) MAX(QA, (uint32_t) (per * 4)) / 18432 * 18432;   // >= 4 periods
                    PX_A(px_ashape(6));
                    if (grp == 2) {
                        j.n = 2; memset(&j.s[1], 0, sizeof(j.s[1]));
                        PX_W(1, 7, 1, wbb, 32); j.s[1].wn = Bb / wbb; j.s[1].per = per;
                    } else {
                        j.s[0].kind = 6; j.s[0].type = 1; j.s[0].wb = wbb; j.s[0].wn = Bb / wbb; j.s[0].nr = (uint32_t) (per / 18432);
                        j.s[0].wdst = WD; j.s[0].wspan = WS; j.s[0].wvto = 4u << 20;
                        j.s[0].type = 1;   // reads keep the 2-D shape of px_ashape(6); writes 2-D single row
                    }
                }
                px_run(ctx, &j);
                uint64_t te = j.t0, rb = 0, wbt = 0;
                for (uint32_t c = 0; c < j.n; c++) { if (j.s[c].t_end > te) te = j.s[c].t_end; rb += j.s[c].bytes; wbt += j.s[c].wbytes; }
                const uint64_t dt = te - j.t0;
                w = md_put(w, end, 79, id, md8_mbps(rb, dt), md8_mbps(wbt, dt), md8_mbps(rb + wbt, dt));
                w = md_put(w, end, 89, id, (uint32_t) (dt * 100ull / 192ull), (uint32_t) (rb >> 10), (uint32_t) (wbt >> 10));
            }
        }
        #undef PX_W
        free(wbuf);
    } else if (sel == 10) {   // DEV2: aggregate of 1 / 2 / 3 identical stream chains (shape 576 -> 576, depth 16), 8 interleaved reps; id = rep << 8 | (chains - 1)
        for (uint32_t rep = 0; rep < 8; rep++) for (uint32_t nc = 1; nc <= 3; nc++) {
            memset(&j, 0, sizeof(j)); j.ctx = ctx; j.quota = QA; j.n = nc;
            PX_A(px_ashape(6));
            if (nc > 1) PX_B(px_ashape(6), 1, 16);
            if (nc > 2) PX_C(px_ashape(6), 1, 16);
            if (nc > 2) j.s[2].gap = 0;
            px_run(ctx, &j);
            w = px_out(w, end, 10, (rep << 8) | (nc - 1), &j);
        }
    } else if (sel == 7) {   // single-chain rate by shape, 8 interleaved reps; then the same with a 2 KiB probe every 2 us
        static const uint8_t ash[7] = { 5, 6, 9, 10, 19, 20, 18 };   // 512, 576, 1024, 1152 rows, 1-D, 576->640, single row
        for (uint32_t rep = 0; rep < 12; rep++) for (uint32_t ai = 0; ai < 7; ai++) {
            const uint32_t m = rep >= 8;
            memset(&j, 0, sizeof(j)); j.ctx = ctx; j.quota = QA; j.n = m ? 3 : 1;
            PX_A(px_ashape(ash[ai]));
            if (m) PX_C(px_2d(2048, 1, 2048), 2, 1);
            px_run(ctx, &j);
            w = px_out(w, end, 7, (rep << 8) | ai, &j);
        }
    }
    #undef PX_A
    #undef PX_B
    #undef PX_C
    #undef PX_T0
    return w;
}
