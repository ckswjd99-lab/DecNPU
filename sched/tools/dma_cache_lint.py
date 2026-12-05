#!/usr/bin/env python3
"""Class rule lint: data written to DDR by UDMA must not be read through the cache without an invalidate after the DMA completed (UDMA is not coherent with the threads
). The lint cannot prove the ordering, it forces every read site of a DDR tensor / row through the cache to carry a registered classification.
usage: dma_cache_lint.py HTP_DIR [HTP_DIR ...]      exit 1 if a candidate site is untagged or a tag does not hold.
A candidate site is a line of an htp/*.c file that dereferences or copies from a DDR address given as `(uintptr_t) <expr>->data` / `q_row_ptr` / `md_cur_k|v` / `Y->data` ... through HVX or scalar loads
(hvx_copy*, memcpy, *(const T *) a, l2fetch). DMA descriptors (dma_make_data, dma_queue_*) and flushes (hex_l2flush) are not candidates.
Tag (comment on the line or within the 6 lines above): `DMACOH[kind]: reason`
  inval      the line range is cleaned+invalidated by hex_l2flush / dccleaninva within the 14 lines above the site, after the DMA completion named in the reason
  op-flush   covered by the per-op input flush of proc_op_req (htp_tensor_flush_all of the op inputs, main.c) which runs after the producing op completed
  host       the data is written by the host (CPU) and flushed by the host before the batch, not by UDMA
  sync       the producer is a thread (not UDMA) of the same core cluster, ordered by a release/acquire or op barrier
  private    the data is private to the reading thread (written by it)
  w          static weights / tables, never written by the batch
  diag       development diagnostic, not in production plans
  arena      VA: the address is in VTCM (md_in_arena, md_in_vtcm or md_gabs_vt checked within the 8 lines above): no DDR, no cache involved

WHAT THE LINT CANNOT SEE (written down exactly)
  1. Data flow through variables: a pointer stored in a local / struct field (for example `const uint8_t * p = (uintptr_t) t->data; ... hvx_copy(dst, p, n)` several statements later) is only seen at the statement
     that names a DDR expression (the DDR regex); a read through a later alias is not a candidate.
  2. Reads in kernels that receive the address as an argument (kvl library bodies, md-qkx.c md_qkx_* / md_pvx*): their callers are checked, the callee is not; a ring/VTCM source is out of scope by construction.
  3. Statements longer than 6 continuation lines, and reads hidden in macros.
  4. Ordering: a tag only states the class and, for `inval`, requires a flush within 14 lines above; that the flush is after the DMA completion, and that no store re-dirties the line, is the reviewer's claim.
  5. Candidates are by regex over htp/*.c; files outside the directories given on the command line, and generated code (kvl/), are not scanned.
  Dynamic coverage of the same class: the census counters (md_l2c, l2all) and the current-row read-back detector (md_ss_fail 35) on the device.
  (no `audit` kind: every site is classified; the construction categories are those of OP's fence_lint rule 2)"""
import re, sys, glob, os
CAND = re.compile(r'(md_fa_cur_merge\(|\(const uint16_t \*\) \(factx->md_cur_|hvx_copy\w*\s*\(|memcpy\s*\(|\*\(const [a-z0-9_ ]+\*\)\s*[a-z]\b|\*\(const volatile[^)]*\)|hex_l2fetch\w*\s*\(|hvx_quantize\w*\s*\(|mdi_quant_q\s*\(|\(const (?:float|uint16_t|uint8_t|uint32_t|int32_t) \*\)\s*\(?\s*\(?(?:const uint8_t \*\)\s*)?\(uintptr_t\))')
DDR = re.compile(r'(md_cur_[kv] \+|\(uintptr_t\)\s*\(?\s*[A-Za-z_][\w>\.\-\[\]]*->data|q_row_ptr|md_cur_[kv]|\(uintptr_t\)\s*row\b|\(uintptr_t\)\s*\(\s*(?:J->|sp->tens|W->|q->data))')
SKIP = re.compile(r'dma_make_data|dma_queue|hex_l2flush|dccleaninva|^\s*//|^\s*\*|atomic_|HAP_')
TAG = re.compile(r'DMACOH\[(inval|op-flush|host|sync|private|w|diag|arena|ring)\]:\s*(\S.*)')   # ring: a static row in the agent ring (VTCM), read only when md_ss_static_src says so
FLUSH = re.compile(r'hex_l2flush|dccleaninva|dcinva')
bad, aud, n = [], [], 0
for d in sys.argv[1:]:
    for f in sorted(glob.glob(os.path.join(d, '*.c'))):
        L = open(f, errors='replace').read().split('\n')
        # task 7b: multi-line statements. A statement whose parentheses are not balanced on its first line is joined with the following lines (up to 6) before the candidate test
        # the site is reported at its first line, the tag may sit above that line as before.
        J = []
        for i, l in enumerate(L):
            j = l; k = i
            while j.count('(') > j.count(')') and k + 1 < len(L) and k - i < 6 and not l.lstrip().startswith('//'):
                k += 1; j = j + ' ' + L[k].strip()
            J.append(j)
        for i, l in enumerate(L):
            l = J[i]
            if SKIP.search(l) or not CAND.search(l) or not DDR.search(l): continue
            n += 1
            ctx = L[max(0, i - 6):i + 1]
            m = next((TAG.search(c) for c in reversed(ctx) if TAG.search(c)), None)
            where = '%s:%d' % (os.path.relpath(f, d), i + 1)
            if not m: bad.append('%s: untagged DDR read through the cache: %s' % (where, l.strip()[:110])); continue
            kind, why = m.group(1), m.group(2)
            if kind == 'arena' and not any(('md_in_arena(' in c or 'md_in_vtcm(' in c or 'md_gabs_vt(' in c) for c in L[max(0, i - 8):i + 1]): bad.append('%s: DMACOH[arena] without an md_in_arena check in the 8 lines above' % where)
            if kind == 'ring' and not any(re.search(r'md_(?:ss_|q_)?static_src\(', c) for c in L[max(0, i - 8):i + 1]): bad.append('%s: DMACOH[ring] without an md_ss_static_src check in the 8 lines above' % where)
            if kind == 'inval' and not any(FLUSH.search(c) and not c.lstrip().startswith('//') for c in L[max(0, i - 14):i]): bad.append('%s: DMACOH[inval] without a flush in the 14 lines above' % where)
# registry (OP fence_lint rule 2): converted same-step fresh-data UDMA reads (HVX copies through L2 under step.l2all), pinned per file; the op-flush category rests on the op prologue flush
FRESH_FILES = {'act-ops.c': 4, 'unary-ops.c': 13, 'binary-ops.c': 24, 'rope-ops.c': 2, 'flash-attn-ops.c': 4, 'set-rows-ops.c': 2, 'md-gdn-ops.c': 1}   # MX: flash-attn +1, md-gdn-ops 1 = the Qwen-tree sites (fence_lint FRESH_FILES)
FRESH_RE = re.compile(r'dma_queue_push_fresh\(')
for d in sys.argv[1:]:
    for f in sorted(glob.glob(os.path.join(d, '*.c'))):
        nf = len(FRESH_RE.findall(open(f, errors='replace').read())); exp = FRESH_FILES.get(os.path.basename(f), 0)
        if nf != exp: bad.append('%s: %d dma_queue_push_fresh sites, registry says %d (review the new / removed site, update FRESH_FILES)' % (os.path.basename(f), nf, exp))
    mt = os.path.join(d, 'main.c')
    if os.path.exists(mt) and 'htp_tensor_flush_all(octx->ctx, octx->src' not in open(mt, errors='replace').read(): bad.append('main.c: the op prologue htp_tensor_flush_all is gone: the op-flush category has no backing')
print('dma_cache_lint: %d candidate sites, %d untagged/failing, %d registered for audit' % (n, len(bad), len(aud)))
for b in bad: print('FAIL', b)
for a in aud: print('AUDIT', a)
# VA rule (arena, md-arena.h; OP fence_lint rule 3): no VTCM -> VTCM DMA may exist on arena data: every queue-level push primitive of dma-queue.h starts with
# the arena choke point (md_arena_hit -> HVX copy + 0-row descriptor). Direct ring pushes elsewhere carry only weights, K/V cache rows, state records and the host mask.
for d in sys.argv[1:]:
    q = os.path.join(d, 'dma-queue.h')
    if not os.path.exists(q): continue
    L = open(q).read().split('\n')
    for a in ('static inline bool dma_queue_push_single_1d(', 'static inline bool dma_queue_push_single_2d(', 'static inline bool dma_queue_push_fresh(',
              'static inline bool dma_queue_push(dma_queue * q, dma_data ddata, size_t dst_stride, size_t src_stride, size_t row_size, size_t nrows) {'):
        hit = [i for i, l in enumerate(L) if l.startswith(a) and l.rstrip().endswith('{')]
        if len(hit) != 1: bad.append('dma-queue.h: arena rule: primitive %r not found once' % a)
        elif 'md_arena_hit(' not in L[hit[0] + 1]: bad.append('dma-queue.h:%d: arena rule: %r does not start with the arena choke point' % (hit[0] + 2, a))

# VA DDR-edge rule: the mechanism at the arena choke point is pinned. (1) md_arena_hit copies only transfers into the arena or arena -> VTCM
# arena -> DDR stays a UDMA write. (2) md_arena_copy dies on a DDR destination (reason 53) and cleans + invalidates a DDR source before the HVX read.
# A change of either fails the build.
ARENA_PINS = [('dma-queue.h', 'return __builtin_expect(md_arena_hi != 0, 0) && (md_in_arena(d.dst) || (md_in_arena(d.src) && md_in_vtcm(d.dst)));'),
              ('md-arena.c', 'if (ddr_dst) { if (A.ctx) md_ss_fail(A.ctx, 53, ra, (uint32_t) (uintptr_t) dst); return; }'),
              ('md-arena.c', 'if (ddr_src) for (uint32_t r = 0; r < nrows; r++) hex_l2flush((void *) (src + (size_t) r * src_stride), row);')]
for d in sys.argv[1:]:
    for f, anchor in ARENA_PINS:
        q = os.path.join(d, f)
        if os.path.exists(q) and open(q).read().count(anchor) != 1: bad.append('%s: arena rule: DDR-edge pin changed or missing: %r' % (f, anchor[:90]))
for b in bad:
    if 'arena rule' in b: print('FAIL', b)
sys.exit(1 if bad else 0)
