"""Checker over a generated schedule (rules C1-C6, C7 for explicit-retire chains, C11, C14, C15). It does not use the Builder's bookkeeping
it recomputes happens-before with vector clocks from the final per-thread programs (program order, signal -> wait, DMA issue -> done,
in-order completion on one chain, hardware done -> wait) and checks every access pair of the serial trace against it.

Events: an op / flush / inval / signal / wait is one event; a DMA has an issue event (program order of its thread) and an asynchronous done event.
Access model: a DMA reads its source and writes its destination at some point between issue and done.
"""
import collections
from ir import CELL, cells, DRAM, VTCM, domain


def build_hb(s):
    thr = {t: i for i, t in enumerate(sorted(s.threads))}
    T = len(thr)
    chain_thr = {}
    for t in s.chain_owner:
        chain_thr[t] = T + len(chain_thr)
    nT = T + len(chain_thr)
    ev = {}                         # (aid, 's'|'d') -> dict(th, idx)
    idx = [0] * nT
    preds = collections.defaultdict(list)
    succ = collections.defaultdict(list)
    prev_in_thread = {}
    sig = collections.defaultdict(list)     # counter -> signal events in program order (one producing thread per counter)
    dma_done = collections.defaultdict(list)    # hw counter of a chain -> done events in completion order
    last_done = {}
    errors = []

    def node(aid, k, th):
        idx[th] += 1
        ev[(aid, k)] = (th, idx[th])
        return (aid, k)

    def edge(a, b):
        preds[b].append(a); succ[a].append(b)

    for t, ids in s.threads.items():
        th = thr[t]
        prev = None
        for aid in ids:
            a = s.actions[aid]
            n = node(aid, 's', th)
            if prev is not None:
                edge(prev, n)
            prev = n
            if a.kind == 'dma':
                d = node(aid, 'd', chain_thr[t])
                edge(n, d)
                if t in last_done:
                    edge(last_done[t], d)            # one chain completes in order
                last_done[t] = d
                dma_done[a.tok].append(d)
            elif a.kind == 'signal':
                sig[a.tok].append(n)
    for t, ids in s.threads.items():
        for aid in ids:
            a = s.actions[aid]
            if a.kind != 'wait':
                continue
            n = (aid, 's')
            lst = dma_done.get(a.tok) if a.tok.startswith('hw:') else sig.get(a.tok)
            have = len(lst) if lst else 0
            if have < a.need:
                errors.append(('C6', 'wait_ge %s %d but only %d signals/completions exist (thread %s, action %d)' % (a.tok, a.need, have, t, aid)))
            else:
                edge(lst[a.need - 1], n)          # the need-th signal (counter) / completion (chain, in order) releases the wait
    # topological order + vector clocks
    indeg = {n: len(preds[n]) for n in ev}
    ready = collections.deque(n for n, d in indeg.items() if d == 0)
    vc = {}
    seen = 0
    while ready:
        n = ready.popleft(); seen += 1
        th, i = ev[n]
        v = [0] * nT
        for p in preds[n]:
            pv = vc[p]
            for k in range(nT):
                if pv[k] > v[k]:
                    v[k] = pv[k]
        v[th] = i
        vc[n] = v
        for m in succ[n]:
            indeg[m] -= 1
            if indeg[m] == 0:
                ready.append(m)
    if seen != len(ev):
        errors.append(('C6', 'wait graph has a cycle: %d of %d events ordered' % (seen, len(ev))))
    return ev, vc, errors


def rule_c7(s):
    """C7 (descriptor retirement): a chain whose descriptors are popped by an explicit action of its owner (s.meta['retire'][owner] == 'explicit': w0's fix-up chain) must pop every descriptor it pushed:
    each DMA of the chain is followed, as the next op or DMA of the owner's program, by a retire action (role 'retire') that covers the DMA's destination, and no retire action stands without its DMA.
    A chain popped by a hook (the agent) has no pop action in the IR; its pops are structural in the engine (md_ss_agent_step pops every completed descriptor on every call).
    Out of this rule: the engine's own pop loops (the end of the FA op pops md_n_desc + md_extra descriptors of ctx->dma[0], a counter, not table data) and the descriptor encoding; see the docstring of the module."""
    errs = []
    for t, mode in s.meta.get('retire', {}).items():
        if mode != 'explicit' or t not in s.threads: continue
        prog = [s.actions[i] for i in s.threads[t] if s.actions[i].kind in ('op', 'dma')]
        for i, a in enumerate(prog):
            if a.kind == 'dma':
                n = prog[i + 1] if i + 1 < len(prog) else None
                dst = a.writes[0] if a.writes else None
                if n is None or n.kind != 'op' or n.role != 'retire' or dst is None or not any(r[0] == dst[0] and r[1] <= dst[1] and dst[1] + dst[2] <= r[1] + r[2] for r in n.reads):
                    errs.append(('C7', 'descriptor of %s on chain %s is not popped: no retire action follows it' % (a.name, t)))
            elif a.role == 'retire' and not (i > 0 and prog[i - 1].kind == 'dma'):
                errs.append(('C7', 'retire action %s on chain %s has no descriptor to pop' % (a.name, t)))
    return errs


def rule_c14(s):
    """C14 (copy freshness): a consumer reads cells that the last DMA to write them filled from a source region. Every op that writes that source range between the DMA's issue and the
    consumer in the serial order makes the copy stale for the consumer, unless a later write (a fix-up DMA) has refreshed the cells, in which case that later write is the last writer. A stale
    copy is a violation. This is the rule that C1-C13 lack: they order each access pair, but the head items of a continued stream are issued by the previous step, so their source reads
    are serially before the writes (SET_ROWS of the next step) that the consuming step expects them to see."""
    acts = s.actions
    fa_cur = bool(s.meta.get('fa_cur'))
    alias = s.meta.get('alias', {})            # alias region -> the cache region it mirrors (benign-race pairs): a write to the cache makes a copy read from the alias stale
    wr = collections.defaultdict(list)       # region -> [(ser, off, size, aid)] writes by non-DMA actions
    for a in acts:
        if a.ser >= 0 and a.kind == 'op':
            for (rg, off, size) in a.writes:
                wr[rg].append((a.ser, off, size, a.id))
    last = {}                                # (region, cell) -> last writing action in the serial order
    errors, seen = [], set()
    for a in acts:                           # C15: an alias is a read-only mirror of the cache's pre-step content (the declared pair carries its repair relation: a copy read from it is repaired only by a copy read from the mirror)
        for (rg, off, size) in a.writes:
            if rg in alias and a.ser >= 0:
                errors.append(('C15', 'alias region %s (mirror of %s) is written by %s' % (rg, alias[rg], a.name)))
    for a in sorted((a for a in acts if a.ser >= 0), key=lambda x: x.ser):
        for (rg, off, size) in a.reads:
            for c in cells(off, size):
                d = last.get((rg, c))
                if d is None or acts[d].kind != 'dma' or (d, a.id) in seen:
                    continue
                seen.add((d, a.id))
                for (r2, o2, z2) in acts[d].reads:
                    # a read of an alias region is a read of the mirror's content as of the START of the consumer's step: every write to the mirror in that step before the consumer makes it stale,
                    # whatever the position of the copy; only a copy read from the mirror itself (the fix-up) can repair it. A read of a plain region is stale for the writes after the copy.
                    is_alias = r2 in alias; base = alias.get(r2, r2)
                    if fa_cur and a.name.startswith('fa b'): continue   # (backed at run time by the zero-fill count, main.c reason 37: every FACUR FA op zero-fills its current cell) FACUR: the FA block consumers ignore the cell of the current token (masked in the cached pass, merged from the cache row last): a copy that predates SET_ROWS is not stale for them
                    for (ws, wo, wz, wid) in wr.get(base, ()):
                        live = (acts[wid].step == a.step and ws < a.ser) if is_alias else (acts[d].ser < ws < a.ser)
                        if live and wo < o2 + z2 and o2 < wo + wz:
                            errors.append(('C14', 'stale copy: %s (issued at %d%s) fills cells that %s reads at %d, but %s writes %s[%d:%d] at %d: %s' % (
                                acts[d].name, acts[d].ser, ', from the alias %s' % r2 if is_alias else '', a.name, a.ser, acts[wid].name, base, max(wo, o2), min(wo + wz, o2 + z2), ws,
                                'only a copy read from %s itself repairs an alias read' % base if is_alias else 'written after the copy')))
                            break
                    else:
                        continue
                    break
        for (rg, off, size) in (a.writes[:1] if a.kind == 'dma' else a.writes):    # a DMA's data destination is its first write; the others are completion slots, not copies
            for c in cells(off, size):
                last[(rg, c)] = a.id
    return errors


def check(s, vtcm_bytes=None, verbose=0):
    ev, vc, errors = build_hb(s)
    acts = s.actions

    def hb(a, b):
        """event a happens before event b"""
        if a == b:
            return True
        th, i = ev[a]
        return vc[b][th] >= i if b in vc else False

    def start(a): return (a, 's')
    def done(a): return (a, 'd') if acts[a].kind == 'dma' else (a, 's')
    # accesses per cell in serial order
    serial = sorted((a for a in acts if a.ser >= 0), key=lambda a: a.ser)
    cell_acc = collections.defaultdict(list)    # (region, cell) -> [(ser, aid, 'R'|'W')]
    for a in serial:
        for (rg, off, size) in a.reads:
            for c in cells(off, size):
                cell_acc[(rg, c)].append((a.ser, a.id, 'R'))
        for (rg, off, size) in a.writes:
            for c in cells(off, size):
                cell_acc[(rg, c)].append((a.ser, a.id, 'W'))
    n1 = collections.Counter()
    seen_pairs = set()
    for (rg, c), lst in cell_acc.items():
        last_w = None
        readers = []
        for (ser, aid, rw) in lst:
            a = acts[aid]
            if rw == 'R':
                if last_w is not None and last_w != aid:
                    key = (last_w, aid, 'RAW')
                    if key not in seen_pairs:
                        seen_pairs.add(key)
                        # writer's data is complete at its done (or its single event); reader starts at its start event
                        if not hb(done(last_w), start(aid)):
                            errors.append(('C1', 'RAW not ordered: %s -> %s on %s' % (acts[last_w].name, a.name, rg)))
                readers.append(aid)
            else:
                for r in readers:
                    if r != aid:
                        key = (r, aid, 'WAR')
                        if key not in seen_pairs:
                            seen_pairs.add(key)
                            # the reader has finished reading (its done) before the writer may start writing (its start)
                            if not hb(done(r), start(aid)):
                                errors.append(('C2', 'WAR not ordered: reader %s -> writer %s on %s' % (acts[r].name, a.name, rg)))
                if last_w is not None and last_w != aid:
                    key = (last_w, aid, 'WAW')
                    if key not in seen_pairs:
                        seen_pairs.add(key)
                        if not hb(done(last_w), start(aid)):
                            errors.append(('C2', 'WAW not ordered: %s -> %s on %s' % (acts[last_w].name, a.name, rg)))
                last_w = aid
                readers = []
    # C3: coherence for cross-domain RAW on DRAM
    flushes = collections.defaultdict(list)
    invals = collections.defaultdict(list)
    for a in acts:
        if a.kind == 'flush':
            for (rg, off, size) in a.reads:
                flushes[rg].append((off, size, a.id))
        if a.kind == 'inval':
            for (rg, off, size) in a.reads:
                invals[rg].append((off, size, a.id))
    c3 = 0
    def tdom(thread): return 'host' if thread == 'host' else 'dsp'
    for (w, r, k) in seen_pairs:
        if k != 'RAW':
            continue
        wa, ra = acts[w], acts[r]
        dp, dc = domain(wa), domain(ra)
        for (rg, off, size) in wa.writes:
            if s.regions[rg].space != DRAM:
                continue
            for (r2, o2, z2) in ra.reads:
                if r2 != rg or o2 >= off + size or off >= o2 + z2:
                    continue
                lo, hi = max(off, o2), min(off + size, o2 + z2)
                if dp != 'dma' and dc != dp:       # the writer's cache must reach DRAM before the reader starts
                    ok = any(f_off <= lo and hi <= f_off + f_sz and tdom(acts[f].thread) == dp and hb(start(w), start(f)) and hb(start(f), start(r))
                             for (f_off, f_sz, f) in flushes[rg])
                    if not ok:
                        errors.append(('C3', 'no flush between %s write %s and %s read %s on %s[%d:%d]' % (dp, wa.name, dc, ra.name, rg, lo, hi))); c3 += 1
                if dc != 'dma' and dc != dp:       # the reader's cache must not hold an older copy
                    ok = any(i_off <= lo and hi <= i_off + i_sz and acts[i].thread == ra.thread and hb(done(w), start(i)) and hb(start(i), start(r))
                             for (i_off, i_sz, i) in invals[rg])
                    if not ok:
                        errors.append(('C3', 'no invalidate by %s reader %s after %s write %s on %s[%d:%d]' % (dc, ra.name, dp, wa.name, rg, lo, hi))); c3 += 1
    if s.meta.get('ir') != 'q35':   # C14 / C15 (copy freshness) are rules of the Llama IR (gen_step: head items of a continued stream). The Qwen3.5 IR (gen_q35) writes the conv
        # unit's join token as a write of the result scratch (cs_drain writes cvr after its cr_out copy completed), which this serial-order rule reads as a stale copy; the Qwen
        # IR is checked by C1-C6, C11, C14 (release, below) and check_state (C8v / C13). Applying copy freshness to it needs token writes separated from data writes first.
        errors += rule_c14(s)
    errors += rule_c7(s)
    # C5 capacity
    if vtcm_bytes is not None:
        tot = sum(r.size for r in s.regions.values() if r.space == VTCM)
        if tot > vtcm_bytes:
            errors.append(('C5', 'VTCM regions need %d B, %d B available' % (tot, vtcm_bytes)))
    # C11: a thread that owns a chain waits with dmpoll
    for a in acts:
        if a.kind == 'wait' and a.thread in s.chain_owner and not a.poll:
            errors.append(('C11', 'wait %s on chain owner %s does not poll' % (a.tok, a.thread)))
    # C14: a read of a ring cell after the release point that freed it (Builder.release): the agent may refill the cell under the reader
    for (aid, th, nm, rg, c, rel) in (s.meta.get('rel_viol') or [])[:50]:
        errors.append(('C14', 'read of a released ring cell: %s on %s reads %s cell %d after its release by %s' % (nm, th, rg, c, rel)))
    summary = collections.Counter(e[0] for e in errors)
    return errors, dict(summary), dict(pairs=len(seen_pairs), events=len(ev))


if __name__ == '__main__':
    import sys, json
    from gen_llama import gen
    plan = json.load(open(sys.argv[1]))
    s = gen(plan, max_layers=int(sys.argv[2]) if len(sys.argv) > 2 else None)
    errs, summ, info = check(s, plan['vtcm']['bytes'])
    print(info, summ or 'PASS')
    for e in errs[:10]:
        print(' ', e)
