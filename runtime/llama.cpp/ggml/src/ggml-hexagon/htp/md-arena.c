// VTCM arena of the step-internal intermediates. Tables: md-arena-tabs.h (generated headers, sched/tools/schedir/arena.py).
#include "md-hot.h"   // MD_HOTZ
#include <HAP_farf.h>
#include <HAP_perf.h>
#include <string.h>
#include <stdatomic.h>
#include <qurt.h>
#include "htp-ctx.h"
#include "htp-ops.h"
#include "hex-utils.h"
#include "hvx-copy.h"
#include "memdec.h"
#include "md-step.h"
#include "md-arena.h"
#include "md-arena-tabs.h"
#include "work-queue.h"

volatile uintptr_t md_arena_lo, md_arena_hi;
volatile uintptr_t md_vtcm_lo, md_vtcm_hi;
volatile uint32_t md_arena_agent_tid;
volatile uint32_t md_fresh_chk;
#define MD_FR_N 16
static struct { uint32_t n, over; uint16_t bi[MD_FR_N]; uint8_t w[MD_FR_N]; uint64_t lo[MD_FR_N], hi[MD_FR_N]; } FR;   // legal DDR read spans of the bound batch // (closure by construction): 1 while an SD arena table is bound in a decode batch without step.l2all (dma-queue.h dma_queue_push_fresh)

static struct {
    const struct md_arena_tab * T;      // table of the running batch (NULL = arena off)
    const struct md_arena_tab * last;   // table of the batch that just ended (report)
    const struct md_arena_tab * bound;  // table verified for plan id bound_id (a reused batch skips the fingerprint)
    uint32_t bound_id, why, at;
    uint8_t * base;
    uint32_t cp;                        // next pointer change
    uint32_t ci;                        // next import
    uint64_t orig[MD_ARENA_MAXCHK];     // DDR address of chk[k].idx in this batch
    struct htp_context * ctx;
    // copy counters (DMA choke point): per call site (return address relative to the image), rows, bytes; read side / write side
    uint32_t site[MD_ARENA_NSITE], s_n[MD_ARENA_NSITE], s_b[MD_ARENA_NSITE], s_op[MD_ARENA_NSITE];
    uint32_t n_site, n_over;
    uint32_t chk_id; const struct md_arena_tab * chk_T;   // plan id and table whose moved-index check passed (bind skip of HTP_MD_SAMEBATCH batches)
} A;

extern char __ehdr_start[];

// UDMA witness (md-arena.h): hashes of the VTCM copies of op-prologue UDMA reads, compared at the end of the step
volatile uint32_t md_arena_wit;
#define MD_WIT_MAXOP 512
#define MD_WIT_NTH   8
static struct {
    uint32_t h[2][MD_WIT_MAXOP][MD_WIT_NTH];   // [bank][op][thread] hash; bank 0 = this step, 1 = the previous step
    uint8_t  s[2][MD_WIT_MAXOP][MD_WIT_NTH];   // site (0 = none)
    uint32_t have_prev, n_rec, n_cmp, n_steps;
} W;

static uint32_t md_wit_hash(const void * p, uint32_t n) {   // HVX sum / xor-rotate over the 128-B vectors, scalar tail; same-thread vector store -> scalar load (no fence needed)
    const HVX_UVector * v = (const HVX_UVector *) p;
    HVX_Vector a = Q6_V_vzero(), b = Q6_V_vzero();
    const uint32_t nv = n / 128;
    for (uint32_t k = 0; k < nv; k++) { const HVX_Vector x = v[k]; a = Q6_Vw_vadd_VwVw(a, x); b = Q6_V_vxor_VV(Q6_Vw_vadd_VwVw(b, b), x); }
    HVX_Vector t[2] __attribute__((aligned(128))); t[0] = a; t[1] = b;
    uint32_t sa = 0, sb = 0;
    const volatile uint32_t * w = (const volatile uint32_t *) t;
    for (uint32_t i = 0; i < 32; i++) { sa = (sa << 3 | sa >> 29) + w[i]; sb = (sb << 5 | sb >> 27) ^ w[32 + i]; }
    const volatile uint32_t * tail = (const volatile uint32_t *) ((const uint8_t *) p + nv * 128);
    for (uint32_t i = 0; i < (n & 127u) / 4; i++) sa = (sa << 3 | sa >> 29) + tail[i];
    return sa ^ (sb * 2654435761u);
}

void __attribute__((noinline)) md_wit_rec(uint32_t site, uint32_t op, uint32_t th, const void * vtcm, uint32_t bytes) {
    if (!md_arena_wit || !A.T || op >= MD_WIT_MAXOP || th >= MD_WIT_NTH || !md_in_vtcm((uintptr_t) vtcm)) { if (A.ctx && md_arena_wit && A.T) md_ss_fail(A.ctx, 56, (site << 12) | (op & 0xfff) | (th << 16) | 0x80000000u, bytes); return; }   // a witness of a non-VTCM copy or out of range: instrument error, die
    if (md_arena_agent_tid && (uint32_t) qurt_thread_get_id() == md_arena_agent_tid) { md_ss_fail(A.ctx, 56, (site << 12) | (op & 0xfff) | 0x40000000u, bytes); return; }   // never HVX on the scalar agent
    const uint32_t h = md_wit_hash(vtcm, bytes);
    W.h[0][op][th] = h; W.s[0][op][th] = (uint8_t) site;
    __atomic_fetch_add(&W.n_rec, 1, __ATOMIC_RELAXED);
}

static void md_wit_begin(void) { memset(W.s[0], 0, sizeof(W.s[0])); }   // the step's records start empty (the previous step's live in bank 1)
static void md_wit_reset(void) { memset(&W, 0, sizeof(W)); }

static void md_wit_end(struct htp_context * ctx) {   // main thread, every op joined: compare, then this step's records become the previous
    uint32_t h4 = 0, h5 = 0, n4 = 0, n5 = 0, op4 = 0, op5 = 0;
    for (uint32_t op = 0; op < MD_WIT_MAXOP; op++) for (uint32_t th = 0; th < MD_WIT_NTH; th++) {
        const uint32_t s = W.s[0][op][th];
        if (!s) continue;
        if (s == MD_WIT_HOST_UDMA) { h4 = W.h[0][op][th]; n4++; op4 = op; continue; }
        if (s == MD_WIT_HOST_L2)   { h5 = W.h[0][op][th]; n5++; op5 = op; continue; }
        if (W.have_prev && W.s[1][op][th] == s) { W.n_cmp++; if (W.h[1][op][th] != W.h[0][op][th]) { md_ss_fail(ctx, 56, (s << 12) | op | (th << 16), W.h[1][op][th] ^ W.h[0][op][th]); return; } }
    }
    if (n4 == 1 && n5 == 1) { W.n_cmp++; if (h4 != h5) { md_ss_fail(ctx, 56, (MD_WIT_HOST_UDMA << 12) | op4 | (op5 << 20), h4 ^ h5); return; } }
    else if (n4 == 0 && n5 == 1 && A.T && A.T->sd) { }   // SD item 3: the host row is imported at its first read, no UDMA copy exists
    else if (n4 | n5) { md_ss_fail(ctx, 56, 0x20000000u | (n4 << 8) | n5, 0); return; }   // the host-row pair is not one UDMA copy and one import: instrument error
    memcpy(W.h[1], W.h[0], sizeof(W.h[0])); memcpy(W.s[1], W.s[0], sizeof(W.s[0]));
    W.have_prev = 1; W.n_steps++;
}

MD_HOTZ
static uint32_t fp_tens_ops(const struct htp_tensor * tens, uint32_t n_tens, const struct htp_op_desc * ops, uint32_t n_ops) {
    // FNV-1a over 32-bit words, same order as arena.py Manifest.fingerprint
    uint32_t h = 2166136261u;
#define W(x) do { h ^= (uint32_t) (x); h *= 16777619u; } while (0)
    for (uint32_t i = 0; i < n_ops; i++) {
        const struct htp_op_desc * o = &ops[i];
        W(o->opcode); W(o->flags);
        for (uint32_t s = 0; s < HTP_OP_MAX_INPUTS; s++) W(o->src[s]);
        for (uint32_t s = 0; s < HTP_OP_MAX_OUTPUTS; s++) W(o->dst[s]);
    }
    for (uint32_t i = 0; i < n_tens; i++) {
        const struct htp_tensor * t = &tens[i];
        W(t->bi); W((uint32_t) t->data); W((uint32_t) (t->data >> 32)); W(t->size); W(t->type); W(t->flags);
        for (uint32_t d = 0; d < 4; d++) W(t->ne[d]);
        for (uint32_t d = 0; d < 4; d++) W(t->nb[d]);
    }
#undef W
    return h;
}

MD_HOTZ
static bool chk_ok(const struct md_arena_tab * T, const struct htp_tensor * tens, uint32_t n_tens, uint32_t * at) {
    for (uint32_t k = 0; k < T->n_chk; k++) {
        const struct md_arena_chk * c = &T->chk[k];
        if (c->idx >= n_tens) { *at = k; return false; }
        const struct htp_tensor * t = &tens[c->idx];
        if (t->bi != c->bi || (uint32_t) t->data != c->off || (t->data >> 32) || t->size != c->size || t->type != c->type || t->flags != c->flags ||
            memcmp(t->ne, c->ne, sizeof(c->ne)) || memcmp(t->nb, c->nb, sizeof(c->nb))) { *at = k | (c->idx << 16); return false; }
    }
    return true;
}

// debug instruments that read op tensors in DDR (the set differs between the trees; every one that exists is refused)
static inline uint32_t md_arena_tail_instruments(void) {
    uint32_t m = 0;
#ifdef HTP_TAIL_CK
    m |= HTP_TAIL_CK | HTP_TAIL_CKE | HTP_TAIL_CKL | HTP_TAIL_CKI | HTP_TAIL_CKO | HTP_TAIL_CKW;
#endif
#ifdef HTP_TAIL_ACTCHK
    m |= HTP_TAIL_ACTCHK;
#endif
#ifdef HTP_TAIL_DLY
    m |= HTP_TAIL_DLY;
#endif
    // HTP_TAIL_TRACEQ (diag.trace) is not listed: the debug trace records cycle stamps of the op loop, the worker jobs and the agent chain, it reads no op tensor (OB, md-trace.h)
#ifdef HTP_TAIL_HVT
    m |= HTP_TAIL_HVT;
#endif
    return m;
}

MD_HOTZ
uint32_t md_arena_pre(struct htp_context * ctx, const struct htp_opbatch_req * req, const struct htp_tensor * tens, uint32_t n_tens,
                      const struct htp_op_desc * ops, uint32_t n_ops) {
    A.T = NULL; A.why = 0; A.at = 0; A.cp = A.ci = 0; A.ctx = ctx;
    md_fresh_chk = 0;
    md_arena_lo = md_arena_hi = 0;
    if (!ctx->md_arena) return 0;
    if (!ctx->md_decode) return 0;   // prefill batches: arena not used (declared batch kind)
    if (!ctx->pf_size) return 0;   // a batch without the decode reserve (host graph with no MUL_MAT, e.g. a copy-only graph: md_decode_graph false, yet no multi-row MUL_MAT) is not a step of the plan: no arena (se43 word 0xa1000205 = XPF dropped, pf_size 0, at batch 2)
    if (ctx->md_arena_carve) return 0;   // carve-only control: memdec.c shrinks the ring, no table, no tensor moves
    if (!n_ops) return 0;   // the host's resolve batch of an armed step (no ops, NOARM; ggml-hexagon.cpp md_vs_resolve) moves no tensor (declared batch kind)
    uint32_t why = 0, at = 0;
    if (!(ctx->md_flags & HTP_MD_XPF) || (!(ctx->md_tail & HTP_TAIL_STEP) && !(ctx->md_flags & HTP_MD_XPF_DED))) { why = 5; at = (ctx->md_flags & 0xffffu) | ((uint32_t) (ctx->pf_size >> 12) << 16); }   // the step engine, or the stream engine with its dedicated agent;: the failure word carries md_flags (low 16) and the reserve in 4 KiB units
    else if ((ctx->md_flags & HTP_MD_OPHASH) || (ctx->md_tail & md_arena_tail_instruments()) || (ctx->md_tail2 & HTP_T2_CAPOP) ||   /* MX: the op-output capture (Llama tree) lives in md_tail2 */
             (ctx->md_vbcfg & 0x00040000u) ||                                       // MDFAREC: hashes the FA output / K / V rows through the cache (MDFACHK 0x00400000 is allowed, md_fa_fp64chk reads arena / slot operands in place and cleans only DDR ones)
             (ctx->md_vbcfg & 0x08000000u) ||                                       // MDNOSYNC: no job-end syncht
             ((ctx->md_fask_blocks & HTP_MD3_WARM) && (ctx->md_warm & 2u))) why = 6; // warm level 2: touches + cleans the pages of op tensors
    else if ((ctx->md_flags2 & HTP_MD2_SPEC) && !(ctx->md_tail & HTP_TAIL_VARM)) why = 7;   // the armed step (VARM) binds the table of its host batch (md_arena_rearm); the old speculation without it stays refused
    else if ((ctx->md_flags2 & HTP_MD2_ATTFQ) || ((ctx->md_flags2 & HTP_MD2_ATTF) && !(ctx->md_popt & 8u))) why = 9;   // option 3: ATTF on the arena only with a table generated for it (opt 8; bound below)
    const struct md_arena_tab * T = NULL;
    if (!why) {
        if (A.bound && ctx->md_plan_id != 0 && A.bound_id == ctx->md_plan_id && A.bound->n_ops == n_ops && A.bound->n_tens == n_tens && A.bound->sd == (ctx->md_sd ? 1u : 0u) && A.bound->opt == (ctx->md_popt & 0x0bu)) {
            T = A.bound;   // the host reuses the batch of this plan: the fingerprint was verified; the moved indices are checked every batch
        } else {
            const uint32_t fp = fp_tens_ops(tens, n_tens, ops, n_ops);
            for (uint32_t t = 0; t < MD_ARENA_NTABS && !T; t++) if (md_arena_tabs[t]->fp == fp && md_arena_tabs[t]->sd == (ctx->md_sd ? 1u : 0u) && md_arena_tabs[t]->opt == (ctx->md_popt & 0x0bu)) T = md_arena_tabs[t];   // and the plan options // SD: the SD plan's table (item 3) has the same fingerprint
            if (!T) { why = 1; at = fp; }
            else if (T->n_ops != n_ops || T->n_tens != n_tens) { why = 2; at = n_ops | (n_tens << 16); }
        }
    }
    if (!why && T->n_chk > MD_ARENA_MAXCHK) why = 8;
    // the host marks a batch it restored byte for byte from the saved one (HTP_MD_SAMEBATCH); its tensor descriptors are those the
    // check already accepted for this plan id, so the moved-index check runs once per plan id, not once per batch
    const bool same = (ctx->md_flags & HTP_MD_SAMEBATCH) && T && A.chk_id == ctx->md_plan_id && ctx->md_plan_id != 0 && A.chk_T == T;
    if (!why && !same && !chk_ok(T, tens, n_tens, &at)) why = 3;
    if (!why) { A.chk_id = ctx->md_plan_id; A.chk_T = T; } else { A.chk_id = 0; A.chk_T = NULL; }
    A.why = why; A.at = at;
    if (why) { A.bound = NULL; FARF(ERROR, "memdec arena: bind failed, reason %u at 0x%x", why, at); return why; }
    if (A.bound != T) md_wit_reset();   // witness history belongs to one table (plan)
    A.T = T; A.bound = T; A.bound_id = ctx->md_plan_id;
    return 0;
}

uint32_t md_arena_failed(void) { return A.why; }

MD_HOTZ
void md_arena_bind(struct htp_context * ctx, struct htp_tensor * tens) {
    struct md_pf_state * pf = ctx->pf;
    if (A.why) { if (pf) md_pf_fail(pf, 140 + A.why, A.at); A.T = NULL; return; }
    const struct md_arena_tab * T = A.T;
    if (!T) return;
    if (!pf || !pf->arena || pf->arena_bytes != T->arena_bytes) { if (pf) md_pf_fail(pf, 144, pf ? pf->arena_bytes : 0); A.T = NULL; return; }
    for (uint32_t k = 0; k < T->n_chk; k++) A.orig[k] = tens[T->chk[k].idx].data;
    A.base = pf->arena;
    A.n_site = A.n_over = 0;
    memset(A.s_n, 0, sizeof(A.s_n)); memset(A.s_b, 0, sizeof(A.s_b));
    md_vtcm_lo = (uintptr_t) ctx->vtcm_base; md_vtcm_hi = (uintptr_t) ctx->vtcm_base + ctx->vtcm_size_total;
    md_arena_lo = (uintptr_t) pf->arena; md_arena_hi = (uintptr_t) pf->arena + pf->arena_bytes;
    md_arena_wit = ctx->md_arena_wit ? 1u : 0u;
    if (md_arena_wit) md_wit_begin();
    { extern volatile uint32_t md_l2all; md_fresh_chk = (T->sd && !md_l2all) ? 1u : 0u; }   // the table holds every step-internal value (arena.py: no DDR leftover), static rows are ring items
    if (md_fresh_chk) {   // the DDR objects a decode op may legally read in place: weight buffers (never written in a step) and host io (MD_IN / MD_OUT, written by the host or by UDMA)
        FR.n = 0; FR.over = 0;
        for (uint32_t t = 0; t < T->n_tens; t++) {
            const struct htp_tensor * x = &tens[t];
            if (!(x->flags & (HTP_TENSOR_WEIGHT | HTP_TENSOR_MD_IN | HTP_TENSOR_MD_OUT)) || !x->size || md_in_vtcm(x->data)) continue;
            const uint64_t lo = x->data, hi = x->data + x->size;
            uint32_t k = 0;
            for (; k < FR.n; k++) if (FR.bi[k] == x->bi && FR.w[k] == !!(x->flags & HTP_TENSOR_WEIGHT)) break;   // weights: one span per buffer; host io: per buffer too (a few rows)
            if (k == FR.n) { if (FR.n == MD_FR_N) { FR.over = 1; continue; } FR.bi[k] = x->bi; FR.w[k] = !!(x->flags & HTP_TENSOR_WEIGHT); FR.lo[k] = lo; FR.hi[k] = hi; FR.n++; }
            else { if (lo < FR.lo[k]) FR.lo[k] = lo; if (hi > FR.hi[k]) FR.hi[k] = hi; }
        }
        if (FR.over) { md_pf_fail(pf, 158, FR.n); A.T = NULL; md_fresh_chk = 0; md_arena_lo = md_arena_hi = 0; return; }   // more weight / host-io buffers than the check holds
    }
}

// a DDR source that is a weight or a host-io tensor of the batch (legal: never HVX-stored in the step)
bool md_arena_legal_ddr(uint64_t a) {
    for (uint32_t k = 0; k < FR.n; k++) if (a >= FR.lo[k] && a < FR.hi[k]) return true;
    return false;
}

// (closure by construction of the v75 stale-UDMA-read class): in a decode batch with an SD arena table bound and without step.l2all, every
// step-internal value lives in the arena and every static row is a ring item, so a same-step fresh-data read site (dma_queue_push_fresh) never has a DDR source. One with a
// DDR source is a construction error: the step dies with reason 55 (a = call site | op << 24, b = source address). Never converted, never ignored.
void __attribute__((noinline)) md_arena_fresh_ddr(uint64_t src) {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wframe-address"
    const uint32_t ra = (uint32_t) ((uintptr_t) __builtin_return_address(1) - (uintptr_t) __ehdr_start);
#pragma clang diagnostic pop
    const uint32_t op = (A.ctx && A.ctx->pf) ? (atomic_load_explicit(&A.ctx->pf->cur_op, memory_order_relaxed) & 0xffu) : 0xffu;
    if (md_arena_legal_ddr(src)) return;
    if (A.ctx) md_ss_fail(A.ctx, 55, (ra & 0xffffffu) | (op << 24), (uint32_t) src);
}

MD_HOTZ
void md_arena_op(struct htp_context * ctx, struct htp_tensor * tens, uint32_t i) {
    const struct md_arena_tab * T = A.T;
    if (!T) return;
    // ordering of the pointer swap: this runs on the main thread between ops; work_queue_run_async (work-queue.c) returns only after every
    // worker of the previous op's job passed its job-end drain + syncht and decremented the barrier (acquire fence after the wait). Enforced here: a job
    // still in flight when a pointer is about to change is a construction error (reason 54).
    if (A.cp < T->n_ptr && T->ptr[A.cp].op == i && !work_queue_idle(ctx->work_queue)) { md_ss_fail(ctx, 54, i, 0); A.T = NULL; return; }
    while (A.cp < T->n_ptr && T->ptr[A.cp].op <= i) {
        const struct md_arena_ptr * p = &T->ptr[A.cp++];
        if (p->op != i) { md_ss_fail(ctx, 51, i, p->op); A.T = NULL; return; }   // the op loop skipped an op index: the table no longer describes the batch
        tens[T->chk[p->k].idx].data = p->aoff >= 0 ? (uint64_t) (uintptr_t) (A.base + p->aoff) : A.orig[p->k];
    }
    while (A.ci < T->n_imp && T->imp[A.ci].op == i) {
        const struct md_arena_imp * m = &T->imp[A.ci++];
        const uint64_t src = A.orig[m->k];
        if (md_in_arena(src)) { md_ss_fail(ctx, 52, i, m->k); A.T = NULL; return; }
        // host-written step input: the batch-start flush + invalidate of L2 makes the HVX read see the host's bytes
        hvx_copy_uu(A.base + m->aoff, (const uint8_t *) (uintptr_t) src, m->bytes, 1);
        if (__builtin_expect(md_arena_wit != 0, 0)) md_wit_rec(MD_WIT_HOST_L2, i, 0, A.base + m->aoff, m->bytes);   // the L2 copy of the host row
    }
}

// the armed step runs the batch of the normal step that armed it, on the private-slot tensor table. It binds the
// table that batch bound (same plan id, verified there by fingerprint and moved indices): every moved index starts from the address of that bind (md_arena_end left
// the run table at it), a patched input redirected into the private slots (islot) is imported from there. Returns 0 or a reason (no table bound for this plan: 1;
// a moved index of the run table neither at its bind address nor in the slots: 10).
MD_HOTZ
uint32_t md_arena_rearm(struct htp_context * ctx, struct htp_tensor * run, uintptr_t islot_lo, uintptr_t islot_hi) {
    A.T = NULL; A.why = 0; A.at = 0; A.cp = A.ci = 0; A.ctx = ctx;
    md_fresh_chk = 0;
    md_arena_lo = md_arena_hi = 0;
    if (!ctx->md_arena || !ctx->md_decode || ctx->md_arena_carve) return 0;
    const struct md_arena_tab * T = A.bound;
    if (!T || A.bound_id != ctx->md_plan_id || T->opt != (ctx->md_popt & 0x0bu) || T->sd != (ctx->md_sd ? 1u : 0u)) { A.why = 1; A.at = ctx->md_plan_id; return 1; }
    for (uint32_t k = 0; k < T->n_chk; k++) {
        const uint64_t d = run[T->chk[k].idx].data;
        if (!(d >= islot_lo && d < islot_hi) && (md_in_vtcm(d) || (d >> 32))) { A.why = 10; A.at = k; return 10; }   // an arena address left in the run table: md_arena_end did not restore it
    }
    A.T = T;
    return 0;
}

MD_HOTZ
void md_arena_end(struct htp_context * ctx, struct htp_tensor * tens) {
    // (fix of the Llama tree): the batch's tensor table leaves the batch with every moved index back at its bind address (DDR, or the private
    // slot of an armed step). The armed step copies this table (md_vs_copy) and finds the aliases of its patched inputs by address overlap; arena addresses left in it
    // would make step intermediates that reuse the bytes of the imported embedding row look like aliases of that row
    if (A.T && tens) for (uint32_t k = 0; k < A.T->n_chk; k++) tens[A.T->chk[k].idx].data = A.orig[k];
    if (md_arena_wit && A.T && !atomic_load_explicit(&md_ss.abort_site, memory_order_relaxed)) md_wit_end(ctx);   // compare the witnesses of a completed step
    md_arena_wit = 0;
    A.last = A.T;
    A.T = NULL;
    md_fresh_chk = 0;
    md_arena_lo = md_arena_hi = 0;
}

uint32_t md_arena_report(struct htp_context * ctx, uint32_t * res, uint32_t w, uint32_t max_words) {
    // plan diag.arena_count (request md_tail_rsv bit 0): record 176 = sites, table fingerprint, sites lost (table full), pointer changes;
    // records 177 = per site: return address offset in the skel image (low 24 bits) | op index of the last copy << 24, rows, bytes
    if (!A.last || !ctx->md_arena_cnt || w + 4 * (A.n_site + 1) >= max_words) return w;
    res[w] = (176u << 16) | A.n_site; res[w + 1] = A.last->fp; res[w + 2] = A.n_over; res[w + 3] = A.last->n_ptr; w += 4;
    for (uint32_t s = 0; s < A.n_site; s++, w += 4) { res[w] = (177u << 16) | s; res[w + 1] = A.site[s] | (A.s_op[s] << 24); res[w + 2] = A.s_n[s]; res[w + 3] = A.s_b[s]; }
    A.last = NULL;
    return w;
}

MD_HOTZ
void __attribute__((noinline)) md_arena_copy(uint8_t * dst, const uint8_t * src, uint32_t dst_stride, uint32_t src_stride, uint32_t row, uint32_t nrows) {
    // the queue primitives are out-of-line LTO clones: the site is their caller (one frame up; Hexagon keeps the frame chain)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wframe-address"
    const uint32_t ra = (uint32_t) ((uintptr_t) __builtin_return_address(1) - (uintptr_t) __ehdr_start);   // diagnostics only (site counter)
#pragma clang diagnostic pop
    if (md_arena_agent_tid && (uint32_t) qurt_thread_get_id() == md_arena_agent_tid) {   // v75: the agent has no HVX context (it would block in QuRT); never copy there
        if (A.ctx) md_ss_fail(A.ctx, 50, ra, (uint32_t) (uintptr_t) dst);
        return;
    }
    // DDR-edge rule: an arena copy never writes DDR (an HVX store into DDR read later by a UDMA is the edge OP found failing on v75
    // arena -> DDR stays a UDMA write, dma-queue.h md_arena_hit). A DDR destination here is a construction error: die with reason 53.
    const bool ddr_src = !md_in_vtcm((uintptr_t) src), ddr_dst = !md_in_vtcm((uintptr_t) dst);
    if (ddr_dst) { if (A.ctx) md_ss_fail(A.ctx, 53, ra, (uint32_t) (uintptr_t) dst); return; }
    // a DDR source (host- or UDMA-written) is cleaned + invalidated before the HVX read: the read sees DDR (UDMA data read through the cache only after an invalidate)
    if (ddr_src) for (uint32_t r = 0; r < nrows; r++) hex_l2flush((void *) (src + (size_t) r * src_stride), row);
    for (uint32_t r = 0; r < nrows; r++) hvx_copy_uu(dst + (size_t) r * dst_stride, src + (size_t) r * src_stride, row, 1);
    // counters (racy across threads by design: diagnostics only; a lost increment is possible, a wrong site is not)
    uint32_t s = 0;
    const uint32_t n = A.n_site;
    while (s < n && A.site[s] != (ra & 0xffffffu)) s++;
    if (s == n) { if (n < MD_ARENA_NSITE) { A.site[n] = ra & 0xffffffu; A.s_op[n] = 0; A.n_site = n + 1; } else { A.n_over++; return; } }
    A.s_n[s] += nrows; A.s_b[s] += row * nrows;
    if (A.ctx && A.ctx->pf) A.s_op[s] = atomic_load_explicit(&A.ctx->pf->cur_op, memory_order_relaxed) & 0xff;
}
