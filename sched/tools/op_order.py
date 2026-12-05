#!/usr/bin/env python3
"""Offline operator / transfer order pass for the decode stream engine.

The DSP's transfer list (htp/memdec.c md_pf_batch_begin, offline_list.py) follows the op order of the batch, which is the order the host's
graph_optimize (ggml-hexagon.cpp ggml_hexagon_graph_optimize_reorder: MUL_MAT stacking) left in llama.cpp's graph. This tool derives the
order from the batch's dependencies instead:

  1. DAG. Values are byte ranges written by one op (SSA over the manifest's address table, the input
     order only resolves which write a read sees):
       RAW   producer of every byte a read sees -> reader.
       kept WAR / WAW (the bytes cannot be renamed): writes over a state / cache object (arena.STATE_SLOTS), a weight buffer, a host
             in/out tensor (MD_IN / MD_OUT), the last op's output, an in-place write (the writer reads the bytes it overwrites), a partial
             overwrite, and writes over step-input bytes some op read: every earlier reader -> writer, earlier writer -> writer.
       dropped: an allocator reuse of a dead intermediate (whole overwrite, not in place): renamed, the re-allocation follows the new order
             (graph_optimize runs before ggml-alloc, so the host allocates in the pass's order).
       an op with no dst is chained to its neighbours (conservative).
     --strict keeps every address conflict (the order must then fit the current allocation).
  2. fold pairs: (i, i + 1) with MD_SKIP on i and MD_PRENORM / PREGLU / PRESR on i + 1 (the host's md_fuse_pass matches) are contracted into
     one node when no other path joins them; the pass keeps them adjacent by construction.
  3. cost = simulated stream stall of a two-stage flow line: stage 1 the one DMA stream (chunk of b bytes takes b / rate)
     buffer the VTCM ring (capacity R bytes, released when a chunk is consumed), stage 2 the consumers (ops in sequence; an op consumes its
     chunks as they arrive, chunk time = c_op * b_chunk / b_op; a byte-less op takes c_op). Transfer order = consumption order.
     stall(order) = period - B / rate, period = steady per-step time with the step boundary cyclic (xcont: the next step's bytes stream
     during the tail), B = bytes per step. Constraint: peak live step-internal bytes <= --vtcm-cap. Tie-break: lifetime of intermediates.
  4. scheduler (deterministic, input-order independent: only intrinsic keys): list scheduling with two choice rules, the better one by (2):
       rule   ring-state rule: ring filling (stream ahead of consumers) -> smallest c / b first; ring draining (consumers starving) -> largest c / b
              first; then the smaller increase of live bytes; then the canonical key.
       look1  one-step lookahead: the candidate whose simulated consumer finish is earliest; then live bytes; then the key.

usage: op_order.py MANIFEST [--chip v75|v79] [--ring BYTES] [--strict] [--shuffles N] [--seed S] [--json OUT] [--order OUT.txt]
"""
import sys, os, re, json, random, argparse, collections, statistics
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'schedir'))
import arena as AR   # noqa: (opcodes, STATE_SLOTS, phantom: one source with the arena generator)

OPN = AR.OPN
SKIP, PRENORM, PREGLU, PRESR = 1 << 8, 1 << 9, 1 << 10, 1 << 11
PRE = PRENORM | PREGLU | PRESR
T_WEIGHT, T_MD_IN, T_MD_OUT = 1 << 0, 1 << 8, 1 << 9
GEMV = ('HTP_OP_MUL_MAT', 'HTP_OP_MUL_MAT_ADD', 'HTP_OP_MUL_MAT_NX')

# ---------------------------------------------------------------- consumer model c_op (us), from the per-op ledger (GGML_HEXAGON_MDOPLED, opled_table.py)
# MEASURED source: medians over the ops that ran (ran = 1) of
#   v75 (OnePlus): {bo1,d1_a,d2_q35,d2_q4,d3_4q,pmu_pmu_oled_2}_*_r1.err
#   v79 (S25+): {256_0,256_3,1024_1,4096_2,4096_4}_r1.err, cl79h_o06_{0,1}_r1.err
# per-MiB rates for streamed ops (compute column / KiB), constants for the rest. v79 has no Qwen3.5 rows: those take the v75 value (INFERRED).
CMODEL = {
    'v75': dict(rate=65.7e9, mib={'HTP_OP_MUL_MAT': 13.23, 'HTP_OP_MUL_MAT_ADD': 14.98, 'HTP_OP_MUL_MAT_NX': 12.73, 'HTP_OP_FLASH_ATTN_EXT': 18.32,
                                  'HTP_OP_GATED_DELTA_NET': 52.3},
                const={'HTP_OP_ADD': 16.6, 'HTP_OP_GET_ROWS': 3.2, 'HTP_OP_GLU_SWIGLU': 17.3, 'HTP_OP_MD_CONVSTEP': 20.4, 'HTP_OP_MD_GATEMUL': 5.4,
                       'HTP_OP_MD_GDNPREP': 8.8, 'HTP_OP_MD_GNORM': 6.8, 'HTP_OP_MD_ROWNORM': 5.2, 'HTP_OP_RMS_NORM_MUL': 6.0, 'HTP_OP_ROPE': 7.0,
                       'HTP_OP_SET_ROWS': 13.2}),
    'v79': dict(rate=75.46e9, mib={'HTP_OP_MUL_MAT': 12.72, 'HTP_OP_MUL_MAT_ADD': 13.67, 'HTP_OP_MUL_MAT_NX': 9.0, 'HTP_OP_FLASH_ATTN_EXT': 15.48,
                                   'HTP_OP_GATED_DELTA_NET': 52.3},
                const={'HTP_OP_ADD': 5.1, 'HTP_OP_GET_ROWS': 1.7, 'HTP_OP_GLU_SWIGLU': 11.4, 'HTP_OP_MD_CONVSTEP': 20.4, 'HTP_OP_MD_GATEMUL': 5.4,
                       'HTP_OP_MD_GDNPREP': 8.8, 'HTP_OP_MD_GNORM': 6.8, 'HTP_OP_MD_ROWNORM': 5.2, 'HTP_OP_RMS_NORM_MUL': 9.7, 'HTP_OP_ROPE': 7.0,
                       'HTP_OP_SET_ROWS': 11.4}),
}
C_FOLDED = 0.4       # us: a folded (MD_SKIP) op inside its pair (opled 'folded' rows, both chips)
C_DEFAULT = 5.0      # us: an opcode without a ledger row (INFERRED)
CHUNK = 32 * 1024    # simulation chunk of the stream (bytes): the scale of one GEMV tile-row record (K / 32 x 576 B = 18-90 KiB); 32 vs 64 KiB moves the stall by <= 6 %
RING_FRAC = 0.93     # ring / md_pf_vtcm when the manifest has no W lines (COMPUTED from the 3 exact v75 cells of OF: 0.958 / 0.953 / 0.912)
ALIGN = 128


# ---------------------------------------------------------------- manifest
class M:
    def __init__(self, path, section=0):
        secs, cur = [], None
        for ln in open(path):
            if ln.startswith('manifest '): cur = [ln]; secs.append(cur)
            elif cur is not None and ln[:2] in ('B ', 'T ', 'O ', 'W '): cur.append(ln)
        lines = secs[section]
        self.path = path; self.bufs = {}; self.tens = []; self.ops = []; self.W = {}
        for ln in lines:
            f = ln.split()
            if f[0] == 'manifest': self.head = dict(zip(f[2::2], f[3::2]))
            elif f[0] == 'B': self.bufs[int(f[1])] = dict(size=int(f[3]), flags=int(f[5], 16))
            elif f[0] == 'T':
                self.tens.append(dict(i=int(f[1]), bi=int(f[3]), off=int(f[5]), size=int(f[7]), type=int(f[9]), flags=int(f[11], 16),
                                      ne=[int(x) for x in f[13:17]], nb=[int(x) for x in f[18:22]], name=' '.join(f[23:])))
            elif f[0] == 'O':
                k = f.index('src'); j = f.index('dst')
                self.ops.append(dict(i=int(f[1]), op=int(f[3]), flags=int(f[5], 16), src=[int(x) for x in f[k + 1:j]], dst=[int(x) for x in f[j + 1:]]))
            elif f[0] == 'W': self.W[f[1]] = int(f[2], 0)
        assert len(self.tens) == int(self.head['n_tensors']) and len(self.ops) == int(self.head['n_ops']), path
        self.n_sections = len(secs)

    def name(self, i): return OPN.get(self.ops[i]['op'], str(self.ops[i]['op']))


# ---------------------------------------------------------------- 1. the DAG
class G:
    pass


def build_dag(m, strict=False):
    ops, T = m.ops, m.tens
    n = len(ops)
    weight_bufs = {t['bi'] for t in T if t['flags'] & T_WEIGHT}
    pinned_idx = set()
    for o in ops:
        for kind, s in AR.STATE_SLOTS.get(m.name(o['i']), ()):
            arr = o[kind]
            if s < len(arr) and arr[s] >= 0: pinned_idx.add(arr[s])
    row0 = set()
    for o in ops:
        if m.name(o['i']) == 'HTP_OP_GATED_DELTA_NET' and o['dst'][0] >= 0 and len(o['dst']) > 1 and o['dst'][1] >= 0: row0.add((o['i'], o['dst'][0]))

    def pinned_t(t): return t in pinned_idx or T[t]['bi'] in weight_bufs or (T[t]['flags'] & (T_WEIGHT | T_MD_IN | T_MD_OUT))
    defs = []          # dict(op, bi, lo, hi, size, readers, pinned)
    seg = collections.defaultdict(list)     # bi -> [(lo, hi, def)]
    inreads = collections.defaultdict(list)  # bi -> [(lo, hi, op)] reads of step-input bytes
    edges = set(); why = collections.Counter()
    readers_of = collections.defaultdict(set)

    def add(a, b, w):
        if a != b and (a, b) not in edges: edges.add((a, b)); why[w] += 1
    for o in ops:
        i = o['i']
        for s, t in enumerate(o['src']):
            if t < 0 or AR.phantom(o, s): continue
            b, lo = T[t]['bi'], T[t]['off']; hi = lo + T[t]['size']
            cov = 0
            for (a0, a1, d) in seg[b]:
                if a1 > lo and a0 < hi:
                    add(defs[d]['op'], i, 'RAW'); defs[d]['readers'].add(i); cov += min(a1, hi) - max(a0, lo)
            if cov < hi - lo: inreads[b].append((lo, hi, i))
        for s, t in enumerate(o['dst']):
            if t < 0: continue
            b, lo = T[t]['bi'], T[t]['off']
            hi = lo + (T[t]['nb'][1] if (i, t) in row0 else T[t]['size'])
            pn = bool(pinned_t(t)) or i == n - 1
            d = len(defs)
            defs.append(dict(op=i, bi=b, lo=lo, hi=hi, size=hi - lo, readers=set(), pinned=pn, t=t))
            ns = []
            for (a0, a1, od) in seg[b]:
                if a1 <= lo or a0 >= hi: ns.append((a0, a1, od)); continue
                D = defs[od]
                if D['op'] != i:
                    inplace = i in D['readers']
                    partial = a0 < lo or a1 > hi
                    keep = strict or pn or D['pinned'] or inplace or partial
                    if keep:
                        add(D['op'], i, 'WAW')
                        for r in D['readers']: add(r, i, 'WAR')
                if a0 < lo: ns.append((a0, lo, od))
                if a1 > hi: ns.append((hi, a1, od))
            ns.append((lo, hi, d)); ns.sort(); seg[b] = ns
            for (a0, a1, r) in inreads[b]:
                if a1 > lo and a0 < hi: add(r, i, 'WAR-in')
        if all(t < 0 for t in o['dst']):
            if i > 0: add(i - 1, i, 'nodst')
            if i + 1 < n: add(i, i + 1, 'nodst')
    g = G(); g.n = n; g.edges = edges; g.why = why; g.defs = defs
    g.succ = [set() for _ in range(n)]; g.pred = [set() for _ in range(n)]
    for a, b in edges:
        assert a < b, (a, b)   # the input order is a topological order by construction
        g.succ[a].add(b); g.pred[b].add(a)
    return g


def descendants(g):
    d = [0] * g.n
    for i in range(g.n - 1, -1, -1):
        x = 0
        for s in g.succ[i]: x |= d[s] | (1 << s)
        d[i] = x
    return d


# ---------------------------------------------------------------- node attributes: bytes, consumer time, key
def op_bytes(m, i):
    o = m.ops[i]; T = m.tens; nm = m.name(i)
    wb = {t['bi'] for t in T if t['flags'] & T_WEIGHT}
    b = 0
    for s, t in enumerate(o['src']):
        if t >= 0 and (T[t]['flags'] & T_WEIGHT) and T[t]['bi'] in wb: b += T[t]['size']
    if nm == 'HTP_OP_FLASH_ATTN_EXT':
        for s in (1, 2):
            t = o['src'][s]
            if t >= 0: b += T[t]['ne'][1] * T[t]['nb'][1] * max(1, T[t]['ne'][3])
    if nm == 'HTP_OP_GATED_DELTA_NET' and len(o['src']) > 6 and o['src'][2] >= 0:
        v = T[o['src'][2]]; b += v['ne'][0] * v['ne'][0] * v['ne'][1] * 4   # state rows read (H x S x S x 4), plan_gdn
    return b


def op_time(m, i, chip, b, folded):
    nm = m.name(i); cm = CMODEL[chip]
    if folded: return C_FOLDED
    if nm in cm['mib']: return cm['mib'][nm] * b / 2 ** 20
    return cm['const'].get(nm, C_DEFAULT)


def op_key(m, i):
    o = m.ops[i]; T = m.tens
    tk = lambda t: (T[t]['name'], T[t]['bi'], T[t]['off'], T[t]['size']) if t >= 0 else ('', -1, -1, -1)
    return (m.name(i), tuple(tk(t) for t in o['dst']), tuple(tk(t) for t in o['src']))


def fold_pairs(m):
    return [(i, i + 1) for i in range(len(m.ops) - 1) if (m.ops[i]['flags'] & SKIP) and (m.ops[i + 1]['flags'] & PRE)]


class Cell:
    """everything order-independent about one batch"""
    def __init__(self, m, chip, ring=None, strict=False, cap=None):
        self.m = m; self.chip = chip; self.g = build_dag(m, strict); n = self.g.n
        self.rate = CMODEL[chip]['rate']
        if ring is None:
            ring = int(m.head['md_pf_vtcm']) * RING_FRAC
        self.ring = ring
        self.b = [op_bytes(m, i) for i in range(n)]
        dep = [0] * n   # longest path from a source: order-independent, first field of the key
        for i in range(n):
            for p in self.g.pred[i]: dep[i] = max(dep[i], dep[p] + 1)
        self.key = [(dep[i],) + op_key(m, i) for i in range(n)]
        assert len(set(self.key)) == n, 'two ops with the same intrinsic key'
        desc = descendants(self.g)
        self.pairs = []
        for a, c in fold_pairs(m):
            others = [s for s in self.g.succ[a] if s != c]
            if any((desc[s] >> c) & 1 or s == c for s in others): continue   # another path joins the pair: not contractible
            self.pairs.append((a, c))
        self.head_of = {a: c for a, c in self.pairs}; self.tail_of = {c: a for a, c in self.pairs}
        self.c_alone = [op_time(m, i, chip, self.b[i], False) for i in range(n)]
        self.c_fold = [op_time(m, i, chip, self.b[i], i in self.head_of) for i in range(n)]
        # step-internal values for the live-bytes term: renamed (not pinned) defs that someone reads
        self.vals = [(d['op'], -(-d['size'] // ALIGN) * ALIGN, sorted(d['readers'])) for d in self.g.defs if not d['pinned']]
        self.B = sum(self.b)
        self.cap = cap
        # contracted nodes: node = tuple of ops
        self.node_of = {}
        nodes = []
        for i in range(n):
            if i in self.tail_of: continue
            nd = (i, self.head_of[i]) if i in self.head_of else (i,)
            for x in nd: self.node_of[x] = len(nodes)
            nodes.append(nd)
        self.nodes = nodes
        self.npred = [set() for _ in nodes]; self.nsucc = [set() for _ in nodes]
        for a, c in self.g.edges:
            na, nc = self.node_of[a], self.node_of[c]
            if na != nc: self.nsucc[na].add(nc); self.npred[nc].add(na)
        self.nkey = [tuple(self.key[x] for x in nd) for nd in nodes]

    # -------- an op sequence -> executed units (fold only when the pair is adjacent and in order)
    def units(self, seq):
        out = []; k = 0
        while k < len(seq):
            i = seq[k]
            if i in self.head_of and k + 1 < len(seq) and seq[k + 1] == self.head_of[i]:
                j = seq[k + 1]; out.append((self.b[i] + self.b[j], self.c_fold[i] + self.c_alone[j])); k += 2
            else:
                out.append((self.b[i], self.c_alone[i])); k += 1
        return out

    def folds(self, seq):
        pos = {x: k for k, x in enumerate(seq)}
        return sum(1 for a, c in self.pairs if pos[c] == pos[a] + 1)

    def peak_live(self, seq):
        pos = {x: k for k, x in enumerate(seq)}
        delta = [0] * (len(seq) + 1)
        for p, sz, rd in self.vals:
            a = pos[p]
            if rd and len(rd) == 1 and p in self.head_of and rd[0] == self.head_of[p] and pos[rd[0]] == a + 1: continue   # folded pair: never materialised
            e = max([a] + [pos[r] for r in rd])
            delta[a] += sz; delta[e + 1] -= sz
        cur = pk = 0
        for x in delta[:-1]: cur += x; pk = max(pk, cur)
        return pk

    def check_topo(self, seq):
        pos = {x: k for k, x in enumerate(seq)}
        assert len(pos) == self.g.n == len(seq)
        return all(pos[a] < pos[b] for a, b in self.g.edges)


# ---------------------------------------------------------------- 3. the flow-line simulation
class Sim:
    __slots__ = ('ts', 'tc', 'ring', 'occ', 'R', 'rate')

    def __init__(self, R, rate):
        self.ts = 0.0; self.tc = 0.0; self.ring = collections.deque(); self.occ = 0.0; self.R = R; self.rate = rate / 1e6   # bytes per us

    def copy(self):
        s = Sim.__new__(Sim); s.ts = self.ts; s.tc = self.tc; s.ring = collections.deque(self.ring); s.occ = self.occ; s.R = self.R; s.rate = self.rate
        return s

    def unit(self, b, c):
        if b <= 0:
            self.tc += c; return
        n = max(1, -(-int(b) // CHUNK)); sb = b / n; sc = c / n
        ring = self.ring
        for _ in range(n):
            while ring and ring[0][0] <= self.ts: self.occ -= ring.popleft()[1]
            while self.occ + sb > self.R and ring:
                rt, rb = ring.popleft(); self.occ -= rb
                if rt > self.ts: self.ts = rt
            a = self.ts + sb / self.rate; self.ts = a
            self.tc = (a if a > self.tc else self.tc) + sc
            ring.append((self.tc, sb)); self.occ += sb


def simulate(cell, units, steps=3, xcont=True, tail=0.0):
    s = Sim(cell.ring, cell.rate); ends = []
    for k in range(steps):
        if k:
            s.tc += tail
            if not xcont: s.ts = max(s.ts, s.tc)
        for b, c in units: s.unit(b, c)
        ends.append(s.tc)
    period = ends[-1] - ends[-2] if steps > 1 else ends[0]
    bound = cell.B / s.rate
    return dict(period_us=period, bound_us=bound, stall_us=period - bound, stall_pct=100.0 * (period - bound) / bound, first_us=ends[0])


def evaluate(cell, seq, tail=0.0):
    assert cell.check_topo(seq)
    u = cell.units(seq)
    r = simulate(cell, u, xcont=True, tail=tail)
    r0 = simulate(cell, u, xcont=False, tail=tail)
    return dict(stall_us=r['stall_us'], stall_pct=r['stall_pct'], period_us=r['period_us'], bound_us=r['bound_us'], stall_cold_us=r0['stall_us'],
                folds=cell.folds(seq), pairs=len(cell.pairs), peak_live=cell.peak_live(seq))


# ---------------------------------------------------------------- 4. the scheduler
def schedule(cell, rule, node_order=None):
    """list scheduling over the contracted nodes. node_order: the order in which the nodes are presented (the input-order independence test permutes
    it); the result must not depend on it (only intrinsic keys are used)."""
    N = len(cell.nodes)
    pres = list(range(N)) if node_order is None else list(node_order)
    indeg = {v: len(cell.npred[v]) for v in pres}
    ready = [v for v in pres if indeg[v] == 0]
    sim = Sim(cell.ring, cell.rate)
    # live-bytes bookkeeping per op value
    rem = {}       # value index -> readers not yet scheduled
    vsize = {}
    prod = collections.defaultdict(list)
    readers_vals = collections.defaultdict(list)
    for k, (p, sz, rd) in enumerate(cell.vals):
        prod[p].append(k); vsize[k] = sz
        for r in rd: readers_vals[r].append(k)
    done_ops = set(); live = 0; out = []

    def unit_of(v):
        nd = cell.nodes[v]
        if len(nd) == 2: return (cell.b[nd[0]] + cell.b[nd[1]], cell.c_fold[nd[0]] + cell.c_alone[nd[1]])
        return (cell.b[nd[0]], cell.c_alone[nd[0]])

    def dlive(v):
        nd = cell.nodes[v]; s = set(nd); add = 0; free = 0
        for x in nd:
            for k in prod[x]:
                p, sz, rd = cell.vals[k]
                if rd and set(rd) <= s: continue
                add += sz
            for k in readers_vals[x]:
                p, sz, rd = cell.vals[k]
                if p in s: continue
                if all(r in done_ops or r in s for r in rd): free += sz
        return add - free, add
    while ready:
        cand = []
        for v in ready:
            dl, add = dlive(v)
            cand.append((v, dl, add))
        if cell.cap is not None:
            ok = [x for x in cand if live + x[2] <= cell.cap]
            if ok: cand = ok
        if rule == 'rule':
            filling = sim.ts < sim.tc   # stream ahead of the consumers: ring filling
            def k1(x):
                b, c = unit_of(x[0]); r = c / b if b > 0 else float('inf')
                return r if filling else -r
            best = min(cand, key=lambda x: (k1(x), x[1], cell.nkey[x[0]]))
        else:
            sc = []
            for x in cand:
                s2 = sim.copy(); b, c = unit_of(x[0]); s2.unit(b, c)
                sc.append((s2.tc, x[1], cell.nkey[x[0]], x))
            best = min(sc)[3]
        v = best[0]
        ready.remove(v)
        b, c = unit_of(v); sim.unit(b, c)
        live += best[1]
        for x in cell.nodes[v]: done_ops.add(x); out.append(x)
        for w in sorted(cell.nsucc[v], key=lambda w: cell.nkey[w]):
            indeg[w] -= 1
            if indeg[w] == 0: ready.append(w)
    assert len(out) == cell.g.n
    return out


def node_unit(cell, v):
    nd = cell.nodes[v]
    if len(nd) == 2: return (cell.b[nd[0]] + cell.b[nd[1]], cell.c_fold[nd[0]] + cell.c_alone[nd[1]])
    return (cell.b[nd[0]], cell.c_alone[nd[0]])


def local_search(cell, seq, window=8, passes=3, tail=0.0):
    """improvement phase over the contracted nodes: move one node up to `window` places (legal moves only), accept a move when the cold one-step
    finish improves by > 1 ns and the cyclic stall does not get worse. Deterministic (fixed scan order, first improvement); its input is the list
    schedule, which is input-order independent, so the result is too. Prefix states are cached: a move re-simulates only the suffix."""
    vs = []; k = 0; pos_of = {}
    for v, nd in enumerate(cell.nodes): pos_of[nd[0]] = v
    while k < len(seq): v = cell.node_of[seq[k]]; vs.append(v); k += len(cell.nodes[v])
    U = [node_unit(cell, v) for v in range(len(cell.nodes))]

    def states(order):
        st = [Sim(cell.ring, cell.rate)]
        for v in order:
            s = st[-1].copy(); s.unit(*U[v]); st.append(s)
        return st

    def tail_finish(st0, order, a):
        s = st0.copy()
        for v in order[a:]: s.unit(*U[v])
        return s.tc

    def cyc(order):
        return simulate(cell, [U[v] for v in order], tail=tail)['stall_us']
    cur_cyc = cyc(vs); n_moves = 0
    for _ in range(passes):
        improved = False
        st = states(vs); base = st[-1].tc
        p = 0
        while p < len(vs):
            v = vs[p]; best = None
            for q in range(max(0, p - window), min(len(vs), p + window + 1)):
                if q == p: continue
                if q < p and any(w in cell.npred[v] for w in vs[q:p]): continue
                if q > p and any(w in cell.nsucc[v] for w in vs[p + 1:q + 1]): continue
                o2 = vs[:p] + vs[p + 1:]; o2.insert(q, v)
                a = min(p, q)
                f = tail_finish(st[a], o2, a)
                if f < base - 1e-3 and (best is None or f < best[0]): best = (f, o2)
            if best is not None:
                c2 = cyc(best[1])
                if c2 <= cur_cyc + 1e-6:
                    vs = best[1]; cur_cyc = c2; st = states(vs); base = st[-1].tc; improved = True; n_moves += 1
            p += 1
        if not improved: break
    out = [x for v in vs for x in cell.nodes[v]]
    return out, n_moves


def best_order(cell, node_order=None, tail=0.0, ls=True):
    res = {}
    for rule in ('rule', 'look1'):
        seq = schedule(cell, rule, node_order)
        if ls: seq, _ = local_search(cell, seq, tail=tail)
        res[rule] = (evaluate(cell, seq, tail), seq)
    pick = min(res, key=lambda r: (round(res[r][0]['stall_us'], 6), res[r][0]['peak_live'], r))
    return pick, res


def random_topo(cell, rng):
    """a random valid topological order of the op-level DAG (folds kept only where the shuffle happens to leave a pair adjacent)"""
    g = cell.g; indeg = [len(p) for p in g.pred]; ready = [i for i in range(g.n) if indeg[i] == 0]; out = []
    while ready:
        k = rng.randrange(len(ready)); i = ready[k]; ready[k] = ready[-1]; ready.pop(); out.append(i)
        for s in g.succ[i]:
            indeg[s] -= 1
            if indeg[s] == 0: ready.append(s)
    return out


def random_node_topo(cell, rng):
    N = len(cell.nodes); indeg = [len(p) for p in cell.npred]; ready = [v for v in range(N) if indeg[v] == 0]; out = []
    while ready:
        k = rng.randrange(len(ready)); v = ready[k]; ready[k] = ready[-1]; ready.pop(); out.append(v)
        for w in cell.nsucc[v]:
            indeg[w] -= 1
            if indeg[w] == 0: ready.append(w)
    return out


def diff_spans(a, b, m):
    out = []; k = 0; n = len(a)
    while k < n:
        if a[k] == b[k]: k += 1; continue
        j = k
        while j < n and set(a[k:j + 1]) != set(b[k:j + 1]): j += 1
        nm = lambda x: '%d:%s(%s)' % (x, m.name(x)[7:], m.tens[m.ops[x]['dst'][0]]['name'] if m.ops[x]['dst'][0] >= 0 else '-')
        out.append((k, j, [nm(x) for x in a[k:j + 1]], [nm(x) for x in b[k:j + 1]]))
        k = j + 1
    return out


def run(path, chip, ring=None, strict=False, shuffles=20, seed=1, cap=None, tail=0.0, section=0):
    m = M(path, section)
    cell = Cell(m, chip, ring, strict, cap)
    llama = list(range(cell.g.n))
    ev_l = evaluate(cell, llama, tail)
    ls0 = {r: schedule(cell, r) for r in ('rule', 'look1')}
    pick, res = best_order(cell, tail=tail)
    ev_p, seq = res[pick]
    rng = random.Random(seed)
    sh = []; inv = True
    for k in range(shuffles):
        s = random_topo(cell, rng)
        sh.append(evaluate(cell, s, tail))
        no = random_node_topo(cell, rng)   # the same DAG presented in another valid order: both list schedules must come out identical (the local
        inv = inv and all(schedule(cell, r, no) == ls0[r] for r in ls0)   # search is a deterministic function of them, so the final order is too)
    d = diff_spans(llama, seq, m)
    st = lambda key: (min(x[key] for x in sh), statistics.median(x[key] for x in sh), max(x[key] for x in sh)) if sh else None
    return dict(path=path, chip=chip, n_ops=cell.g.n, n_nodes=len(cell.nodes), edges=len(cell.g.edges), edge_kinds=dict(cell.g.why), pairs=len(cell.pairs),
                pairs_flagged=len(fold_pairs(m)), ring=cell.ring, B=cell.B, llama=ev_l, ours=ev_p, ours_rule=pick, rule=res['rule'][0], look1=res['look1'][0],
                same=(seq == llama), diffs=d[:12], n_diffs=len(d), shuffled=dict(n=len(sh), stall_us=st('stall_us'), stall_pct=st('stall_pct'), folds=st('folds'),
                peak_live=st('peak_live'), stall_cold_us=st('stall_cold_us')), invariant=inv, order=seq)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('manifest'); ap.add_argument('--chip', default=None); ap.add_argument('--ring', type=float, default=None)
    ap.add_argument('--strict', action='store_true'); ap.add_argument('--shuffles', type=int, default=20); ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--vtcm-cap', type=int, default=None); ap.add_argument('--tail', type=float, default=0.0); ap.add_argument('--section', type=int, default=0)
    ap.add_argument('--json'); ap.add_argument('--order')
    a = ap.parse_args()
    chip = a.chip or ('v79' if 'v79' in os.path.basename(a.manifest) else 'v75')
    r = run(a.manifest, chip, a.ring, a.strict, a.shuffles, a.seed, a.vtcm_cap, a.tail, a.section)
    if a.order:
        open(a.order, 'w').write(''.join('%d\n' % x for x in r['order']))
    o = dict(r); o.pop('order')
    if a.json: json.dump(o, open(a.json, 'w'), indent=1)
    print(json.dumps(o, indent=1))


if __name__ == '__main__':
    main()
