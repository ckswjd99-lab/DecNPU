#!/usr/bin/env python3
"""fence_lint.py: host checker of the cross-thread handoff rule of the HTP runtime.

Rule: every publish of stored data to another thread (a flag / counter / queue index whose observer then reads
data this thread stored) is preceded by a syncht on the producer side, and every release of a buffer cell is
preceded by a syncht after the releaser's last read of the cell. A fence is one of: hex_pubfence(), a syncht
asm (also behind md_relfence / hex_l2f_nosync), or hex_l2flush() (ends with syncht).

The registry below lists every known handoff site (file, anchor text of the publishing statement, which fence
kind is required, and the reason). The checker fails (exit 1) when
  - a registered anchor is missing (code moved: the registry must be updated, never silently skipped), or
  - the anchor is not preceded by a fence within WINDOW source lines of the same function, or
  - an unregistered atomic publish to a known handoff field appears (new handoff without a decision).
Sites whose data path is DMA observed by descriptor polling (PRM: polling of the DMA descriptor by the scalar
core is the documented synchronization) are listed as 'dma-poll' and need no syncht.
Usage: fence_lint.py [HTP_DIR]
"""
import os, re, sys

WINDOW = 12
FENCE = re.compile(r'hex_ord_(?:pub|rel|drain|pub_nohvx|rel_scalar)\(\)|"syncht"|hex_l2flush\(|hex_vtcm_dma_fence\(\)')
ORD = re.compile(r'hex_ord_(?:pub|rel|drain|pub_nohvx|rel_scalar)\(\)|hex_hvx_drain\(\)|hex_vtcm_dma_fence\(\)')   # step.ord rule: every pub / rel site carries the ordering helper (HVX drain + syncht under step.ord)

# (file, anchor text (may span lines), kind, reason)   kind: pub = publish of stored data, rel = release of a cell after reading it, dma-poll / init = no fence needed
SITES = [
    ('work-queue.c', 'atomic_fetch_sub_explicit(&task->barrier, 1, memory_order_release);', 'pub', 'job end: job stores visible before completion (23ed2ee)'),
    ('work-queue.c', 'struct work_queue_task_s * task = &q->queue[iw];', 'pub', 'job publish: main thread stores (fused RMS norm raw, prepared VTCM) visible to the job (PUBF)'),
    ('matmul-ops.c', 'const uint32_t a = atomic_fetch_add_explicit(&c->arrive, 1, memory_order_acq_rel) + 1;', 'pub', 'QFUSE: quantized activation blocks visible to all consumers (PUBF)'),
    ('hmx-queue.h', 'q->desc[iw] = d;', 'pub', 'HMX push: HVX-built tiles visible to the HMX job (PUBF)'),
    ('hmx-queue.c', 'atomic_fetch_add(&d->done, 1);', 'pub', 'HMX done: HMX results visible to the HVX reader (PUBF)'),
    ('md-q35.c', 'atomic_store_explicit(&md_ss.ctr[a].v, atomic_load_explicit(&md_ss.ctr[a].v, memory_order_relaxed) + 1, memory_order_release);   // one producer per counter', 'rel', 'Qwen MQ_SIGNAL ring release (RELF)'),
    ('md-step.c', 'atomic_store_explicit(&md_ss.ctr[a].v, atomic_load_explicit(&md_ss.ctr[a].v, memory_order_relaxed) + 1, memory_order_release);   // one producer per counter', 'rel', 'Llama SC_SIGNAL ring release (RELF)'),
    ('matmul-ops.c', 'atomic_store_explicit(&md_ss.ctr[p[1]].v, atomic_load_explicit(&md_ss.ctr[p[1]].v, memory_order_relaxed) + 1, memory_order_release);   // one producer per counter (inline SIGNAL)', 'rel', ' D1 rev.: Qwen MQ_SIGNAL ring release in the inline cursor md_gq_next (hex_ord_rel before it)'),
    ('md-q35.c', '            atomic_store_explicit(&md_ss.ctr[a].v, atomic_load_explicit(&md_ss.ctr[a].v, memory_order_relaxed) + 1, memory_order_release);   // one producer (main)', 'rel', 'SD main program MQ_SIGNAL in enter (hex_ord_rel before it): ring release of a static row'),
    ('md-q35.c', '        atomic_store_explicit(&md_ss.ctr[a].v, atomic_load_explicit(&md_ss.ctr[a].v, memory_order_relaxed) + 1, memory_order_release);\n        md_q.mpc += 4;', 'rel', 'SD main program MQ_SIGNAL in leave (hex_ord_rel before it): ring release of a static row'),
    ('memdec.h', 'atomic_store_explicit(&pf->rec[k & (MD_PF_TMAX - 1)].released, 1, memory_order_release);', 'rel', 'old runtime md_pf_release_tile (RELF)'),
    ('flash-attn-ops.c', 'const uint32_t n = atomic_fetch_add_explicit(&fx->md_blk_cnt[ib], 1, memory_order_acq_rel) + 1;', 'rel', 'FA K/V ring block release (RELF)'),
    ('flash-attn-ops.c', 'atomic_fetch_add_explicit(&factx->md_q8_done[ib], 1, memory_order_acq_rel);', 'rel', 'FA dequantized slot release (RELF), 2 sites'),
    ('flash-attn-ops.c', 'if (atomic_fetch_add_explicit(&x->done[kvh], 1u, memory_order_acq_rel) + 1u != x->n_seg) return;', 'pub', 'D4 x256 FA: segment partial (HVX accumulator + M / S stores) -> the merging thread of the KV head (hex_vtcm_dma_fence before it)'),
    ('gated-delta-net-ops.c', '                atomic_fetch_add_explicit(&c->plan->consumed, 1, memory_order_acq_rel);\n                atomic_fetch_or_explicit(&pf->wb_ready', 'pub', 'GDN record complete -> write-back ready (syncht in place)'),
    ('gated-delta-net-ops.c', '        atomic_fetch_add_explicit(&c->plan->consumed, 1, memory_order_acq_rel);\n    }\n    if (A && !atomic_load_explicit', 'pub', 'GDN record stores -> release and write-back DMA (syncht in place);: then the unit-end check of the absorbed parts'),
    ('gated-delta-net-ops.c', '        md_pf_release_tile(pf, c->rk0 + h);', 'dma-poll', 'md_gdnrec_done: the record cell is released after the worker popped (polled) the DMA that read it'),
    ('gated-delta-net-ops.c', '        atomic_fetch_add_explicit(&c->plan->consumed, 1, memory_order_acq_rel);\n    }\n}', 'dma-poll', 'md_gdnrec_done completion count (same DMA-polled path)'),
    ('md-step.c', '            atomic_store_explicit(&md_ss.ctr[a].v, atomic_load_explicit(&md_ss.ctr[a].v, memory_order_relaxed) + 1, memory_order_release);\n            md_ss.apc += 4;', 'dma-poll', 'Llama: the scalar agent signals after its own descriptor polls (no HVX data of its own)'),
    ('work-queue.c', 'atomic_store_explicit(&task->barrier, n, memory_order_relaxed);', 'init', 'job count init before the publish'),
    ('md-q35.c', 'atomic_store_explicit(&md_ss.completed, pre, memory_order_relaxed);', 'init', 'stream start (no consumer runs yet)'),
    ('md-step.c', 'atomic_store_explicit(&md_ss.completed, SS_N, memory_order_relaxed);', 'init', 'stream start'),
    ('md-step.c', 'atomic_store_explicit(&md_ss.completed, 0, memory_order_relaxed);', 'init', 'stream start'),
    ('md-step.c', 'atomic_store_explicit(&md_ss.completed, md_ss.popped, memory_order_release);', 'dma-poll', 'Llama agent publishes DMA completions after polling the descriptors'),
    ('md-q35.c', 'atomic_store_explicit(&md_ss.completed, md_ss.popped, memory_order_release);', 'dma-poll', 'agent publishes DMA completions after polling the descriptors'),
]
# fields whose atomic writes are cross-thread handoffs; an unregistered write to one of them is an undecided handoff
FIELDS = re.compile(r'atomic_(?:store|fetch_add|fetch_sub)(?:_explicit)?\(\s*&(?:task->barrier|c->arrive|d->done|md_ss\.ctr\[a\]\.v|fx->md_blk_cnt\[ib\]|factx->md_q8_done\[ib\]|c->plan->consumed|md_ss\.completed)\b')


# rule 2: fresh-data UDMA reads. Every file that pushes UDMA descriptors is registered with the reason why the data it reads
# by UDMA is ordered behind its producer under step.ord "l2act+pub" (or is static). The per-file site count is pinned: a new or removed site fails the
# check until the registry is reviewed. Categories:
#   OP   op kernel. Its same-step fresh-data READS (DDR written by an earlier op's HVX stores -> VTCM) are dma_queue_push_fresh sites (FRESH_FILES): HVX
#        copies through L2 under step.ord l2all. Its plain pushes are WRITES (VTCM -> DDR: OUT), static weight reads (W), reads of rows an earlier op wrote
#        by UDMA (DMAW: DMA -> DMA, completion polled before that op's job ended), or host-written inputs (HOST: fastrpc cache maintenance).
#   ACT  decode-GEMV activation rows: read through L2 by HVX under step.ord l2act (SDACT / SDGAM); the UDMA form remains only for non-planned GEMVs (OP rule).
#   W    static weights (never written by the batch).
#   REC  GDN state records: written by GDN worker HVX stores, drained + syncht before the record release (producer side), then read by the agent's UDMA.
#   KV   agent K/V rows: produced by the SET_ROWS op of the same layer (job end drain + flush) before the FA op that consumes them starts.
#   KVT qwen35.kv_tiled: the decode FA's tile shadow of the KV cache: read by UDMA only after this DSP wrote it (an earlier FA's write-back on the same in-order queue, or a rebuild drained before the op ends); the write-backs are HVXSRC (rule 4: dma_queue_push_hvxsrc).
#   DIAG benchmarks / diagnostics / primitives, not in production plans.
UDMA_FILES = {
    'binary-ops.c': (16, 'OP'), 'unary-ops.c': (10, 'OP'), 'act-ops.c': (2, 'OP; its 4 reads are dma_queue_push_fresh'), 'rope-ops.c': (4, 'OP'), 'softmax-ops.c': (10, 'OP'),
    'concat-ops.c': (10, 'OP'), 'cpy-ops.c': (6, 'OP'), 'cumsum-ops.c': (4, 'OP'), 'diag-ops.c': (2, 'OP'), 'argsort-ops.c': (4, 'OP'),
    'im2col-ops.c': (5, 'OP'), 'pad-ops.c': (8, 'OP'), 'pool-ops.c': (4, 'OP'), 'roll-ops.c': (2, 'OP'), 'get-rows-ops.c': (9, 'OP'),
    'set-rows-ops.c': (5, 'OP; the cache-row write is the one HVXSRC-class push (dma_queue_push_out, rule 4); + 3 Llama-tree current-row write / read-back pushes (1.1, 14.27: VTCM slot -> DDR and the DDR read-back into the dead arena)'), 'ssm-conv.c': (6, 'OP'), 'allreduce-ops.c': (13, 'OP'),
    'matmul-ops.c': (56, 'OP+ACT+W; + 1 in-step gamma stress (diag.gamma_stress: the same static-weight UDMA read repeated); + 1 HOST (step.arm_dma: the unarmed step\'s host embedding row, MD_IN, DDR -> private slot area, pushed and popped on dma[0] at GEMV setup); + 1 LOGITS (step.logits_dma: the lm_head output row VTCM -> logits tensor on dma[0] after the join, HVX stores drained: own fence + the workers\' job-end drain of arena batches; popped by md_tailq_settle)'), 'gated-delta-net-ops.c': (22, 'OP+REC'), 'md-gdn-ops.c': (4, 'OP (conv step: x row from the gqkv op, state rows DMA->DMA); + 2 HVXSRC (rule 4)'),
    'flash-attn-ops.c': (43, 'OP+KV+KVT; + 1 HQ-KVR (x256 HQ path with qwen35.kv records: the re-read of this step\'s SET_ROWS rows into the block\'s K / V record, KV, by its only consumer after the record landed, own chain, popped at once; as); + 3 (x256 HQ path: the mask row HOST once per thread, K / V blocks of all KV heads KV: first two blocks + the refill of each slot after its tile build, own chain, popped in push order); + 3 D4 x256 decode FA (mask row HOST, K / V blocks of the cache views KV, as the HMX FA); + 1 block-split FA fix-up re-read on the block owner (KV, same rows / ordering as the legacy fix-up: after the record landed, waited by descriptor polling); + 1 staging read of the row-major block / current row (DDR -> VTCM, owner chain, waited by descriptor polling; the tile write-back is HVXSRC); + 2 x256 records mode (the mask row HOST once per thread; the re-read of this step\'s SET_ROWS rows into the block\'s K / V record KV, by its only consumer after the record landed, own chain, popped at once)'), 'memdec.c': (36, 'W+KV+REC+DIAG (+1 Llama tree); + 2 agent-only inline pushes md_ag_push_1d / _2d (MDAGFAST: the same agent-chain weight / K/V / state records as the generic ring pushes)'), 'md-q35.c': (14, 'W+REC+DIAG+CWB'), 'md-step.c': (16, 'W+KV+DIAG (Llama step engine: weight items, FA K/V records, fix-up copies, stock replay and drift replay diagnostics; reviewed by the Llama tree udma_registry)'),
    'main.c': (4, 'DIAG; + 2 W (step.arm_dma: the lm_head tile-row of the armed token, static weights DDR -> VTCM staging on dma[0], popped before the arm reads it)'), 'md-ebound.c': (8, 'DIAG'), 'hwtest.c': (7, 'DIAG; H14 gamma UDMA stress: 5 sites'), 'md-sched.c': (2, 'DIAG'), 'leaf_bench.h': (3, 'DIAG'),
    'px2_bench.h': (4, 'DIAG'), 'dma-queue.c': (9, 'DIAG primitive'), 'dma-queue.h': (26, 'DIAG primitive + 4 ARENA 0-row descriptors after the HVX copy of the arena choke point + the pushes of dma_queue_push_hvxsrc and dma_queue_push_out'), 'dma-copy.h': (4, 'DIAG primitive'),
}
UDMA_RE = re.compile(r'dma_queue_push\(|dma_ring_push_single')
FRESH_RE = re.compile(r'dma_queue_push_fresh\(')
# converted same-step fresh-data reads (HVX copies through L2 under step.ord l2all), pinned per file
FRESH_FILES = {'act-ops.c': 4, 'unary-ops.c': 13, 'binary-ops.c': 24, 'rope-ops.c': 2, 'flash-attn-ops.c': 4, 'set-rows-ops.c': 2, 'md-gdn-ops.c': 1}

def udma_check(htp, bad):
    seen = {}
    for f in sorted(os.listdir(htp)):
        if not f.endswith(('.c', '.h')):
            continue
        txt = open(os.path.join(htp, f)).read()
        n = len(UDMA_RE.findall(txt))
        nf = len(FRESH_RE.findall(txt)) if f != 'dma-queue.h' else 0
        if f.endswith('.c') and nf != FRESH_FILES.get(f, 0):
            bad.append('%s: %d fresh-data reads (dma_queue_push_fresh), registry says %d (rule 2)' % (f, nf, FRESH_FILES.get(f, 0)))
        if n:
            seen[f] = n
    for f, n in seen.items():
        if f not in UDMA_FILES:
            bad.append('%s: %d UDMA push sites in an unregistered file: register them with their ordering reason (rule 2)' % (f, n))
        elif UDMA_FILES[f][0] != n:
            bad.append('%s: %d UDMA push sites, registry says %d: review the new / removed sites and update the registry (rule 2)' % (f, n, UDMA_FILES[f][0]))
    for f in UDMA_FILES:
        if f not in seen:
            bad.append('%s: registered for UDMA but has no push site: remove it from the registry (rule 2)' % f)


# VA rule 3 (arena, md-arena.h): no VTCM -> VTCM DMA may exist on arena data. Every queue-level push primitive of dma-queue.h starts with the arena
# choke point (md_arena_hit -> HVX copy + 0-row descriptor); direct ring pushes elsewhere carry only weights, K/V cache rows, state records, the host
# mask and VTCM-local cells (registered above by category). The anchors pin the choke point in each primitive.
ARENA_CHOKE = ['static inline bool dma_queue_push_single_1d(', 'static inline bool dma_queue_push_single_2d(', 'static inline bool dma_queue_push_fresh(',
               'static inline bool dma_queue_push(dma_queue * q, dma_data ddata, size_t dst_stride, size_t src_stride, size_t row_size, size_t nrows) {']

# VA DDR-edge rule: the mechanism at the arena choke point is pinned. (1) md_arena_hit copies only transfers into the arena or arena -> VTCM
# arena -> DDR stays a UDMA write. (2) md_arena_copy dies on a DDR destination (reason 53) and cleans + invalidates a DDR source before the HVX read.
# A change of either fails the build.
ARENA_PINS = [('dma-queue.h', 'return __builtin_expect(md_arena_hi != 0, 0) && (md_in_arena(d.dst) || (md_in_arena(d.src) && md_in_vtcm(d.dst)));'),
              ('md-arena.c', 'if (ddr_dst) { if (A.ctx) md_ss_fail(A.ctx, 53, ra, (uint32_t) (uintptr_t) dst); return; }'),
              ('md-arena.c', 'if (ddr_src) for (uint32_t r = 0; r < nrows; r++) hex_l2flush((void *) (src + (size_t) r * src_stride), row);')]

def arena_check(htp, bad):
    lines = open(os.path.join(htp, 'dma-queue.h')).read().split('\n')
    for a in ARENA_CHOKE:
        hit = [i for i, l in enumerate(lines) if l.startswith(a) and l.rstrip().endswith('{')]
        if len(hit) != 1:
            bad.append('dma-queue.h: arena rule 3: primitive %r not found once' % a); continue
        if 'md_arena_hit(' not in lines[hit[0] + 1]:
            bad.append('dma-queue.h:%d: arena rule 3: %r does not start with the arena choke point' % (hit[0] + 2, a))
    for f, anchor in ARENA_PINS:
        if open(os.path.join(htp, f)).read().count(anchor) != 1:
            bad.append('%s: arena DDR-edge pin changed or missing: %r' % (f, anchor[:90]))


# VA / item 2, rule 4: every UDMA read of VTCM bytes that the issuing thread produced with HVX stores goes through dma_queue_push_hvxsrc (drain by data
# dependence + syncht, then the descriptor) or follows hex_vtcm_dma_fence(). Reviewed sites, pinned per file (a changed count fails the build):
#   set-rows-ops.c   1 hvxsrc   the converted f16 / f32 row in dst_spad -> K/V cache row (DDR)
#   md-gdn-ops.c 3 hvxsrc conv phase B: SO (this thread's gathers) -> state row; res (this thread's HVX) -> conv output (arena dst: choke copy), twice (qwen35.conv_wb agent
#                               the result only; the window stays in its persistent VTCM slot and the unit fences (hex_vtcm_dma_fence) before its release signal, the agent's MQ_CWB
#                               UDMA reads the slot after that signal: md-q35.c site CWB)
#   gated-delta-net-ops.c 2 fences  GDN record stores (ring VTCM) -> agent write-back UDMA (other thread; the fence precedes the release signal)
# Cross-thread producers (a job's HVX stores into VTCM read by a later op's UDMA) are drained at every job end in arena batches (work-queue.c).
# Other op kernels write their HVX-produced spads by UDMA only in prefill batches or to arena destinations (choke copy, no UDMA) in decode batches.
HVXSRC_FILES = {'set-rows-ops.c': ('dma_queue_push_out(', 1),   # MX: dma_queue_push_out (Llama tree) = drain by data dependence on the last stored word + syncht, the same rule-4 primitive
                'md-gdn-ops.c': ('dma_queue_push_hvxsrc(', 3), 'gated-delta-net-ops.c': ('hex_vtcm_dma_fence()', 2)}

def hvxsrc_check(htp, bad):
    for f, (pat, n) in HVXSRC_FILES.items():
        k = open(os.path.join(htp, f)).read().count(pat)
        if k != n: bad.append('%s: %d %s sites, registry says %d (rule 4: HVX-produced VTCM read by UDMA)' % (f, k, pat, n))
    wq = open(os.path.join(htp, 'work-queue.c')).read()
    if wq.count('if (md_ord | (uint32_t) (md_arena_hi != 0)) hex_hvx_drain();') != 3: bad.append('work-queue.c: the arena job-end drain is not at all three job ends (rule 4)')


def func_start(lines, i):
    """index of the line that opens the enclosing top-level function (a line starting with '{' or ending with ') {' at column 0)"""
    for j in range(i, -1, -1):
        l = lines[j]
        if l and not l[0].isspace() and l.rstrip().endswith('{') and '(' in l:
            return j
    return 0


def main():
    htp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), '..', '..', '..', 'runtime', 'llama.cpp', 'ggml', 'src', 'ggml-hexagon', 'htp')
    bad, seen = [], set()
    for f, anchor, kind, why in SITES:
        text = open(os.path.join(htp, f)).read(); lines = text.split('\n')
        first = anchor.split('\n')[0]; n = anchor.count('\n')
        hits = [i for i, l in enumerate(lines) if first in l and '\n'.join(lines[i:i + n + 1]).find(anchor) >= 0]
        if not hits:
            bad.append('%s: anchor missing (%s): update the registry' % (f, why)); continue
        for i in hits:
            seen.add((f, i))
            if kind in ('dma-poll', 'init'):
                continue
            lo = max(func_start(lines, i), i - WINDOW)
            if not any(FENCE.search(lines[j]) for j in range(lo, i)):
                bad.append('%s:%d: %s site without a fence before it (%s)' % (f, i + 1, kind, why))
            elif not any(ORD.search(lines[j]) for j in range(lo, i)):
                bad.append('%s:%d: %s site without the step.ord helper (hex_ord_*) before it (%s)' % (f, i + 1, kind, why))
    for f in sorted(os.listdir(htp)):
        if not f.endswith(('.c', '.h')):
            continue
        for i, l in enumerate(open(os.path.join(htp, f)).read().split('\n')):
            if FIELDS.search(l) and (f, i) not in seen:
                bad.append('%s:%d: unregistered write to a handoff field: decide (pub / rel / dma-poll) and register it' % (f, i + 1))
    udma_check(htp, bad)
    arena_check(htp, bad)
    hvxsrc_check(htp, bad)
    for b in bad:
        print('fence_lint: ' + b)
    print('fence_lint: %d handoff sites, %d UDMA files checked, %d problems' % (len(SITES), len(UDMA_FILES), len(bad)))
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
