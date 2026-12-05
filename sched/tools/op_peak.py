#!/usr/bin/env python3
"""Transfer order that minimises the PEAK occupancy of the stream buffer: the buffer is assumed unbounded while the order
is chosen (so nothing ever stalls), the objective is the smallest peak, and the buffer size is fixed afterwards from that peak and VTCM.
Method: layer by layer, exact search (depth-first with branch and bound) over the dependency-respecting orders of the layer's own units;
the cost of an order is the peak reached from the layer's first unit until the next layer begins (the units between two layers keep their
places and are part of the cost, because the last peak of a layer forms while they run). Ties: earlier finish, then the original order.
IN PRINCIPLE tool on the fine-grained graph of op_johnson.qsplit; same simulator (op_johnson.S) as the stall scheduler."""
import sys
sys.dont_write_bytecode = True
import op_order as O, op_johnson as J
INF = float('inf')


def residual(sm):
    """release profile of the bytes already in the buffer: sorted (release time, bytes) of the records not yet free at the transfer
    clock (held records: release INF). Two states over the same unit set share the transfer clock and every future arrival."""
    return sorted((e[0], e[1]) for e in sm.ring if e[0] > sm.ts)


def resid_le(ra, rb):
    """True if the residual profile ra is pointwise no higher than rb: R(x) = sum of bytes with release > x, for every x >= now"""
    pts = sorted(set([-1.0] + [r for r, _ in ra] + [r for r, _ in rb]))
    ia = ib = 0; Ra = sum(b for _, b in ra); Rb = sum(b for _, b in rb)
    for x in pts:                                    # R just after x (right-continuous step function)
        while ia < len(ra) and ra[ia][0] <= x: Ra -= ra[ia][1]; ia += 1
        while ib < len(rb) and rb[ib][0] <= x: Rb -= rb[ib][1]; ib += 1
        if Ra > Rb + 1e-3: return False
    return True


def dom(c, cand, mode):
    """c dominates cand. mode 'tp' = published rule (peak so far, consumer clock); 'exact' = also the residual release profile
    (pointwise no higher), which makes the pruning exact: future queue = residual + future arrivals - future consumption, and the
    future consumption is pointwise no smaller from an earlier-or-equal consumer clock."""
    if not (c[0] <= cand[0] + 1e-6 and c[1] <= cand[1] + 1e-9): return False
    if c[2].wb > cand[2].wb + 1e-9: return False     # write-back model: the write-back gate is a state component (0 when the model is off)
    return mode == 'tp' or resid_le(c[4], cand[4])

def solve_layer(g, s0, ids, tail, seeds, chunk=O.CHUNK, mode='tp'):
    """Minimum-peak order of one layer's units from buffer state s0 (peak counted until the units in `tail` are done).
    Dynamic programme over the sets of finished units (only dependency-closed sets occur). With an unbounded buffer the stream never
    waits, so the transfer clock after a given set is the same for every order of that set; what differs is the consumer clock tc and
    the peak so far. Per set we keep the states that are not dominated in (peak so far, tc): a state with a lower-or-equal peak and an
    earlier-or-equal consumer clock can only do better afterwards (every later release happens no later)."""
    indeg0 = {u: sum(1 for p in g.pred[u] if p in ids) for u in ids}; n = len(ids); rank = {u: r for r, u in enumerate(seeds[0])}
    st = s0.copy(); st.occmax = 0.0
    level = {frozenset(): [(0.0, st.tc, st, [], residual(st))]}; states = 0
    for _ in range(n):
        nxt = {}
        for done, lst in level.items():
            ready = [u for u in ids if u not in done and all(p in done or p not in ids for p in g.pred[u])]
            for (pk, tc, sm, order, _r) in lst:
                for u in sorted(ready, key=lambda u: rank[u]):
                    s2 = sm.copy(); J.apply(g, s2, u, chunk); states += 1
                    key = done | {u}; cand = (s2.occmax, s2.tc, s2, order + [u], residual(s2) if mode != 'tp' else None); cur = nxt.setdefault(key, [])
                    if any(dom(c, cand, mode) for c in cur): continue
                    cur[:] = [c for c in cur if not dom(cand, c, mode)]; cur.append(cand)
        level = nxt
    best = (INF, INF, None)
    for (pk, tc, sm, order, _r) in level[frozenset(ids)]:
        s2 = sm.copy()
        for u in tail: J.apply(g, s2, u, chunk)
        key = (round(s2.occmax, 3), round(s2.tc, 3))
        if key < (round(best[0], 3), round(best[1], 3)): best = (s2.occmax, s2.tc, order)
    return best[2], best[0], states


def by_names(g, base, names):
    """the base order with every layer's own units re-ordered by unit name (all layers have the same shape)"""
    seq = list(base)
    for L in g.layers:
        ids = set(L['new'].values()); pos = sorted(i for i, v in enumerate(seq) if v in ids)
        for p, v in zip(pos, sorted(ids, key=lambda v: (names.index(g.name[v]), v))): seq[p] = v
    return seq


def peak_order(g, base, chunk=O.CHUNK, layer=1, extra_seeds=(), log=None, mode='tp'):
    """Solve ONE layer exactly (layer index `layer`, entered with the steady-state buffer content of the base order) and apply the
    resulting unit-name order to every layer (the layers are identical in shape and cost)."""
    ring0 = g.ring; g.ring = INF
    try:
        ids = set(g.layers[layer]['new'].values()); owner = set(v for L in g.layers for v in L['new'].values())
        pos = [j for j, v in enumerate(base) if v in ids]; i0, last = pos[0], pos[-1]
        assert all(base[j] in ids for j in range(i0, last + 1)), 'layer units must be contiguous in the base order'
        nxt = last + 1
        while nxt < len(base) and base[nxt] not in owner: nxt += 1
        tail = list(base[last + 1:nxt])
        sim = J.S(INF, g.rate)
        for v in base: J.apply(g, sim, v, chunk)                  # one full step, then up to the layer: steady-state entry state
        for v in base[:i0]: J.apply(g, sim, v, chunk)
        name2id = {g.name[v]: v for v in ids}
        seeds = [list(base[i0:last + 1])] + [[name2id[n] for n in sd] for sd in extra_seeds]
        order, pk, leaves = solve_layer(g, sim, ids, tail, seeds, chunk, mode)
        names = [g.name[u] for u in order]
        if log is not None: log.append((pk / 2 ** 20, names, leaves))
        seq = by_names(g, base, names); assert J.check_topo(g, seq)
        return seq
    finally:
        g.ring = ring0


def peak_of(g, order, chunk=O.CHUNK):
    """steady-state peak (bytes) of an order with an unbounded buffer, and the step time (must equal the no-stall bound)"""
    ring0 = g.ring; g.ring = INF
    try: st = J.steady(g, order, chunk)
    finally: g.ring = ring0
    return st['occmax'], st['stall_us']

if __name__ == '__main__':
    if len(sys.argv) < 2: sys.exit('usage: op_peak.py MANIFEST [v75|v79]')
    chip = sys.argv[2] if len(sys.argv) > 2 else 'v79'
    m = O.M(sys.argv[1]); cell = O.Cell(m, chip)
    G = J.qsplit(cell, 'own', 2, False)
    base = J.beam(G, 4, 2, lambda v: G.key[v]); naive = J.naive_order(G, base) if hasattr(J, 'naive_order') else None
    HAND = ['GATES', 'PREP_g', 'K', 'CONV_k', 'PREP_k', 'DECAY', 'U', 'V', 'CONV_v', 'E', 'RANK1', 'Q', 'CONV_q', 'PREP_q', 'Z', 'READOUT']
    log = []; seq = peak_order(G, base, extra_seeds=(HAND,), log=log)
    for tag, o in (('stall-only scheduler', base), ('operator order', naive), ('q after Write (by hand)', by_names(G, base, HAND)), ('min-peak scheduler', seq)):
        if o is None: continue
        p, st = peak_of(G, o); print('%-24s peak %.2f MiB (unbounded buffer; stall %.1f us)' % (tag, p / 2 ** 20, st), flush=True)
    print('min-peak layer order:', ' '.join(log[0][1]), '| states expanded:', log[0][2])


# whole graph (no per-layer restriction)
def peak_order_graph(g, warm=None, chunk=O.CHUNK, log=None, max_states=4_000_000, mode='tp'):
    """The same dynamic programme over the WHOLE dependency graph of one decode step: sets of finished units of the entire step, the
    non-dominated states (peak so far, consumer clock) are carried across layers (no layer is solved in isolation, no order is copied
    from one layer to the others). `warm` = an order whose one full step fills the buffer first (steady-state entry)."""
    ring0 = g.ring; g.ring = INF
    try:
        st = J.S(INF, g.rate)
        if warm is not None:
            for v in warm: J.apply(g, st, v, chunk)
        st.occmax = 0.0; N = g.N; npred = [len(p) for p in g.pred]
        level = {frozenset(): ([(0.0, st.tc, st, None, residual(st))], [0] * N)}      # set -> (states, number of finished predecessors per unit)
        states = 0; back = {}                                            # back pointers: id(state tuple) -> (parent tuple, unit)
        for k in range(N):
            nxt = {}
            for done, (lst, cntp) in level.items():
                ready = [u for u in range(N) if u not in done and cntp[u] == npred[u]]
                for cur in lst:
                    for u in ready:
                        s2 = cur[2].copy(); J.apply(g, s2, u, chunk); states += 1
                        key = done | {u}
                        if key not in nxt:
                            c2 = list(cntp)
                            for w in g.succ[u]: c2[w] += 1
                            nxt[key] = ([], c2)
                        lst2 = nxt[key][0]; cand = (s2.occmax, s2.tc, s2, (cur, u), residual(s2) if mode != 'tp' else None)
                        if any(dom(c, cand, mode) for c in lst2): continue
                        lst2[:] = [c for c in lst2 if not dom(cand, c, mode)]; lst2.append(cand)
            level = nxt
            if log is not None and (k % 50 == 0 or k == N - 1): log.append((k + 1, len(level), sum(len(v[0]) for v in level.values()), states))
            assert states < max_states, 'state budget exceeded at unit %d: %d sets' % (k, len(level))
        best = min(level[frozenset(range(N))][0], key=lambda c: (round(c[0], 3), round(c[1], 3)))
        seq = []; cur = best
        while cur[3] is not None: seq.append(cur[3][1]); cur = cur[3][0]
        seq.reverse(); assert J.check_topo(g, seq)
        return seq, best[0], states
    finally:
        g.ring = ring0


# finite-ring stall objective, exact
def dom_ring(c, cand):
    """c dominates cand on a FINITE ring: consumer clock, transfer clock, write-back gate and the residual release profile all no later /
    no higher (the transfer clock is no longer a function of the finished set once the ring throttles the stream)"""
    s, t = c[2], cand[2]
    return (s.tc <= t.tc + 1e-9 and s.ts <= t.ts + 1e-9 and s.wb <= t.wb + 1e-9 and c[0] <= cand[0] + 1e-6 and resid_le(c[4], cand[4]))


def stall_order_graph(g, ring, warm=None, chunk=O.CHUNK, log=None, max_states=8_000_000, lex_peak=False):
    """The DP of peak_order_graph with the ring kept at `ring` bytes: objective = end of the step (consumer clock after the last unit), i.e.
    the stall at that ring; ties (or lex_peak=True: second key) = the peak occupancy. Exact pruning with dom_ring."""
    ring0 = g.ring; g.ring = ring
    try:
        st = J.S(ring, g.rate)
        if warm is not None:
            for v in warm: J.apply(g, st, v, chunk)
        st.occmax = 0.0; t0 = st.tc; N = g.N; npred = [len(p) for p in g.pred]
        level = {frozenset(): ([(0.0, st.tc, st, None, residual(st))], [0] * N)}
        states = 0
        for k in range(N):
            nxt = {}
            for done, (lst, cntp) in level.items():
                ready = [u for u in range(N) if u not in done and cntp[u] == npred[u]]
                for cur in lst:
                    for u in ready:
                        s2 = cur[2].copy(); J.apply(g, s2, u, chunk); states += 1
                        key = done | {u}
                        if key not in nxt:
                            c2 = list(cntp)
                            for w in g.succ[u]: c2[w] += 1
                            nxt[key] = ([], c2)
                        lst2 = nxt[key][0]; cand = (s2.occmax, s2.tc, s2, (cur, u), residual(s2))
                        if any(dom_ring(c, cand) for c in lst2): continue
                        lst2[:] = [c for c in lst2 if not dom_ring(cand, c)]; lst2.append(cand)
            level = nxt
            if log is not None and (k % 50 == 0 or k == N - 1): log.append((k + 1, len(level), sum(len(v[0]) for v in level.values()), states))
            assert states < max_states, 'state budget exceeded at unit %d: %d sets' % (k, len(level))
        best = min(level[frozenset(range(N))][0], key=lambda c: (round(c[1], 3), round(c[0], 3)))
        seq = []; cur = best
        while cur[3] is not None: seq.append(cur[3][1]); cur = cur[3][0]
        seq.reverse(); assert J.check_topo(g, seq)
        return seq, best[1] - t0, states
    finally:
        g.ring = ring0
