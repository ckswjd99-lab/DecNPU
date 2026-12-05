#!/usr/bin/env python3
"""udma_registry.py: per-file registry of every UDMA descriptor push site of the HTP runtime with its construction category, so that a new or removed site fails the build until
the registry is reviewed (the va-int form of fence_lint rule 2). Counted forms: dma_queue_push( = plain push, dma_queue_push_fresh( = same-step fresh-data read converted to HVX copies under step.l2all,
dma_queue_push_out( = push of VTCM bytes that this thread's HVX stores produced (drained by data dependence + syncht before the descriptor, dma-queue.h md_hvx_drain), dma_ring_push_single = ring primitive.
Categories: OP (op kernel: inputs are fresh / HOST / W sites, outputs are OUT = UDMA write of a VTCM spad, the HVX-written ones in the decode path go through push_out where the step engine runs them: SET_ROWS
is converted; the generic op output pushes are the open item 1.2b of and keep the plain form), ACT (activation rows), W (static weights), KV (agent K/V records), REC (state records), DIAG (benchmarks).
usage: udma_registry.py [HTP_DIR]   exit 1 on any mismatch."""
import os, re, sys
REG = {
 "act-ops.c": {
  "fresh": 4,
  "out": 0,
  "plain": 2,
  "ring": 0
 },
 "allreduce-ops.c": {
  "fresh": 0,
  "out": 0,
  "plain": 13,
  "ring": 0
 },
 "argsort-ops.c": {
  "fresh": 0,
  "out": 0,
  "plain": 4,
  "ring": 0
 },
 "binary-ops.c": {
  "fresh": 24,
  "out": 0,
  "plain": 16,
  "ring": 0
 },
 "concat-ops.c": {
  "fresh": 0,
  "out": 0,
  "plain": 10,
  "ring": 0
 },
 "cpy-ops.c": {
  "fresh": 0,
  "out": 0,
  "plain": 6,
  "ring": 0
 },
 "cumsum-ops.c": {
  "fresh": 0,
  "out": 0,
  "plain": 4,
  "ring": 0
 },
 "diag-ops.c": {
  "fresh": 0,
  "out": 0,
  "plain": 2,
  "ring": 0
 },
 "dma-copy.h": {
  "fresh": 0,
  "out": 0,
  "plain": 4,
  "ring": 0
 },
 "dma-queue.c": {
  "fresh": 0,
  "out": 0,
  "plain": 0,
  "ring": 9
 },
 "dma-queue.h": {
  "fresh": 1,
  "out": 2,
  "plain": 12,
  "ring": 14
 },
 "flash-attn-ops.c": {
  "fresh": 4,
  "out": 2,
  "plain": 40,
  "ring": 3
 },
 "gated-delta-net-ops.c": {
  "fresh": 0,
  "out": 0,
  "plain": 22,
  "ring": 0
 },
 "get-rows-ops.c": {
  "fresh": 0,
  "out": 0,
  "plain": 9,
  "ring": 0
 },
 "hwtest.c": {
  "fresh": 0,
  "out": 0,
  "plain": 7,
  "ring": 0
 },
 "im2col-ops.c": {
  "fresh": 0,
  "out": 0,
  "plain": 5,
  "ring": 0
 },
 "leaf_bench.h": {
  "fresh": 0,
  "out": 0,
  "plain": 0,
  "ring": 3
 },
 "main.c": {
  "fresh": 0,
  "out": 0,
  "plain": 4,
  "ring": 0
 },
 "matmul-ops.c": {
  "fresh": 0,
  "out": 0,
  "plain": 56,
  "ring": 0
 },
 "md-ebound.c": {
  "fresh": 0,
  "out": 0,
  "plain": 6,
  "ring": 2
 },
 "md-gdn-ops.c": {
  "fresh": 1,
  "out": 3,
  "plain": 4,
  "ring": 0
 },
 "md-q35.c": {
  "fresh": 0,
  "out": 0,
  "plain": 6,
  "ring": 8
 },
 "md-sched.c": {
  "fresh": 0,
  "out": 0,
  "plain": 0,
  "ring": 2
 },
 "md-step.c": {
  "fresh": 0,
  "out": 0,
  "plain": 14,
  "ring": 2
 },
 "memdec.c": {
  "fresh": 0,
  "out": 0,
  "plain": 15,
  "ring": 21
 },
 "pad-ops.c": {
  "fresh": 0,
  "out": 0,
  "plain": 8,
  "ring": 0
 },
 "pool-ops.c": {
  "fresh": 0,
  "out": 0,
  "plain": 4,
  "ring": 0
 },
 "px2_bench.h": {
  "fresh": 0,
  "out": 0,
  "plain": 0,
  "ring": 4
 },
 "roll-ops.c": {
  "fresh": 0,
  "out": 0,
  "plain": 2,
  "ring": 0
 },
 "rope-ops.c": {
  "fresh": 2,
  "out": 0,
  "plain": 4,
  "ring": 0
 },
 "set-rows-ops.c": {
  "fresh": 2,
  "out": 1,
  "plain": 4,
  "ring": 1
 },
 "softmax-ops.c": {
  "fresh": 0,
  "out": 0,
  "plain": 10,
  "ring": 0
 },
 "ssm-conv.c": {
  "fresh": 0,
  "out": 0,
  "plain": 6,
  "ring": 0
 },
 "unary-ops.c": {
  "fresh": 13,
  "out": 0,
  "plain": 10,
  "ring": 0
 }
}
# MX: the counts of dma-queue.h, flash-attn-ops.c, gated-delta-net-ops.c, hwtest.c, matmul-ops.c, md-gdn-ops.c, md-q35.c are the union of the
# Llama-tree sites (reviewed here) and the Qwen-tree sites (reviewed by fence_lint.py rule 2 / rule 4 in that tree); no site is new in the merge.

PATS = {'plain': re.compile(r'dma_queue_push\('), 'fresh': re.compile(r'dma_queue_push_fresh\('), 'out': re.compile(r'dma_queue_push_(?:out|hvxsrc)\('), 'ring': re.compile(r'dma_ring_push_single')}   # MX: 'out' includes dma_queue_push_hvxsrc (Qwen tree, VA): the same drain + syncht primitive as push_out
CAT = {
"md-q35.c": "W+REC+DIAG+CWB (Qwen3.5 step engine agent: weight items, GDN records, conv windows; reviewed by fence_lint rule 2)",
"set-rows-ops.c": "OP: reads = fresh (HVX copies under step.l2all); the cache-row WRITE is the one dma_queue_push_out (HVX-written VTCM -> UDMA, drained by data dependence + syncht); the other plain push is the zero-row sequencing descriptor;: the FACUR current row from the arena: the cache-row write is one ring push from the HVX-written slot (md_hvx_drain before it, on the worker current-row ring linked into its chain, not awaited), the extra plain push is the batch-end read-back of every written row (md_sr_cur_end)",
"flash-attn-ops.c": "OP+KV: K/V views, mask row (HOST), fix-up (legacy; +1: the same re-read by the block owner of the block-split FA), agent records;: +1 plain (row-major block / current row DDR -> VTCM staging of the owner), +1 hvxsrc (tile write-back VTCM -> shadow); D4: +3 plain = the x256 decode FA (kernels.fa x) mask row and K / V blocks of the cache views (the same sources as the HMX FA's plain pushes; row p replaced from the SET_ROWS slot);: +3 plain = the x256 HQ path: mask row, K / V of a (block, KV-head group) unit (one macro, used for the first two units and the refill of each slot after its tile build), same sources; HQ-KVR: +1 plain = the fix-up of a record block on the HQ path (rows this step's SET_ROWS wrote, DMAW source, re-read by the block's only consumer after the record landed; as the fix-up)",
"matmul-ops.c": "OP+ACT+W",
"binary-ops.c": "OP (reads fresh, writes OUT)",
"unary-ops.c": "OP (reads fresh, writes OUT)",
"rope-ops.c": "OP (reads fresh, freq factors W, writes OUT)",
"act-ops.c": "OP (reads fresh, writes OUT)"
}
htp = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'runtime/llama.cpp/ggml/src/ggml-hexagon/htp')
bad = []
seen = {}
for f in sorted(os.listdir(htp)):
    if not f.endswith(('.c', '.h')): continue
    t = open(os.path.join(htp, f), errors='replace').read()
    n = {k: len(p.findall(t)) for k, p in PATS.items()}
    if any(n.values()): seen[f] = n
for f, n in seen.items():
    if f not in REG: bad.append('%s: unregistered UDMA push file %s' % (f, n))
    elif REG[f] != n: bad.append('%s: sites %s, registry %s (review the new / removed push, update REG)' % (f, n, REG[f]))
for f in REG:
    if f not in seen: bad.append('%s: registered but has no push site any more' % f)
if seen.get('set-rows-ops.c', {}).get('out') != 1: bad.append('set-rows-ops.c: the cache-row write must be exactly one dma_queue_push_out')
print('udma_registry: %d files, %d problems' % (len(seen), len(bad)))
for b in bad: print('FAIL', b)
sys.exit(1 if bad else 0)
