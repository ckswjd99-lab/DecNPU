"""Host simulator of a schedule (deliverable d): executes the per-thread programs with random
durations, random DMA latencies and random cache evictions, and models the memory the hardware tests
established: DMA bypasses the L2 (reads DRAM, writes DRAM leaving a stale cached copy), thread stores to DRAM stay in the L2 until a flush,
thread loads fill the L2 (stale after a DMA write until an invalidate), VTCM is one copy, one DMA chain completes in order, chains are
unordered against each other. Every read is compared with the content the serial semantics promise (last write before it in the serial
trace). A missing wait, flush, invalidate or an early slot reuse shows up as a content mismatch in some seeds; a missing signal as a deadlock.
"""
import heapq, random, collections
from ir import CELL, cells, DRAM, VTCM


def expected_map(s):
    """action id -> {(region, cell): content label} for its reads: label = id of the last writer before it in the serial trace"""
    serial = sorted((a for a in s.actions if a.ser >= 0), key=lambda a: a.ser)
    lastw = {}
    exp = {}
    for a in serial:
        e = {}
        for (rg, off, size) in a.reads:
            for c in cells(off, size):
                e[(rg, c)] = lastw.get((rg, c), -1)
        exp[a.id] = e
        for (rg, off, size) in a.writes:
            for c in cells(off, size):
                lastw[(rg, c)] = a.id
    return exp


def simulate(s, seed, exp=None, evict=0.02, max_steps=5_000_000):
    rng = random.Random(seed)
    mode = seed % 3          # 0 balanced, 1 fast DMA + slow ops (slot reuse races), 2 slow DMA + fast ops (early reads)
    opk, latk = (1.0, 1.0) if mode == 0 else ((30.0, 0.05) if mode == 1 else (0.3, 25.0))
    exp = exp or expected_map(s)
    acts = s.actions
    dram = collections.defaultdict(lambda: -1)
    caches = {'dsp': {}, 'host': {}}     # per domain write-back cache: (region, cell) -> (label, dirty)
    def tdom(t): return 'host' if t == 'host' else 'dsp'
    vtcm = {}
    tokens = collections.Counter()
    waiters = collections.defaultdict(list)
    chain_last = collections.defaultdict(float)
    pc = {t: 0 for t in s.threads}
    viol = []
    q = []
    n = [0]
    t_now = [0.0]

    def push(t, kind, payload):
        n[0] += 1
        heapq.heappush(q, (t, n[0], kind, payload))

    def space(rg): return s.regions[rg].space

    def thread_read(rg, c, dm='dsp'):
        l2 = caches[dm]
        if space(rg) == VTCM:
            return vtcm.get((rg, c), None)
        if (rg, c) in l2:
            return l2[(rg, c)][0]
        v = dram[(rg, c)]
        l2[(rg, c)] = (v, False)
        return v

    def dma_read(rg, c):
        return vtcm.get((rg, c)) if space(rg) == VTCM else dram[(rg, c)]

    def check_reads(a, who):
        for (rg, c), want in exp[a.id].items():
            got = dma_read(rg, c) if who == 'dma' else thread_read(rg, c, tdom(a.thread))
            if got != want and len(viol) < 20:
                viol.append((a.id, a.name, '%s[%d]' % (rg, c), 'read content %s, expected %s' % (got, want)))

    def thread_write(rg, off, size, label, dm='dsp'):
        for c in cells(off, size):
            if space(rg) == VTCM:
                vtcm[(rg, c)] = label
            else:
                caches[dm][(rg, c)] = (label, True)

    def advance(t, now):
        push(now, 'step', t)

    def wake(tok, now):
        for t in list(waiters.get(tok, ())):
            a = acts[s.threads[t][pc[t]]]
            if tokens[tok] >= a.need:
                waiters[tok].remove(t)
                pc[t] += 1
                advance(t, now + 0.1)

    # residue of earlier steps: stale clean copies of cells this step rewrites sit in the caches (a missing invalidate shows up as a stale read)
    written = {(rg, c) for a in acts if a.ser >= 0 for (rg, off, size) in a.writes for c in cells(off, size) if space(rg) == DRAM}
    for dm in ('dsp', 'host'):
        for key in written:
            if rng.random() < 0.5:
                caches[dm][key] = (-2, False)
    for t in s.threads:
        advance(t, rng.random() * 3)
    steps = 0
    while q and steps < max_steps:
        steps += 1
        now, _, kind, p = heapq.heappop(q)
        if rng.random() < evict:              # random write-back eviction of one cached line
            l2 = caches[rng.choice(('dsp', 'host'))]
            if l2:
                k = rng.choice(list(l2.keys())) if len(l2) < 200 else rng.choice(list(l2.keys())[-200:])
                lab, dirty = l2.pop(k)
                if dirty:
                    dram[k] = lab
        if kind == 'step':
            t = p
            ids = s.threads[t]
            if pc[t] >= len(ids):
                continue
            a = acts[ids[pc[t]]]
            if a.kind == 'wait':
                if tokens[a.tok] >= a.need:
                    pc[t] += 1; advance(t, now + 0.1)
                else:
                    waiters[a.tok].append(t)
            elif a.kind == 'signal':
                tokens[a.tok] += 1
                pc[t] += 1; advance(t, now + 0.1); wake(a.tok, now)
            elif a.kind == 'flush':
                l2 = caches[tdom(a.thread)]
                for (rg, off, size) in a.reads:
                    for c in cells(off, size):
                        if (rg, c) in l2 and l2[(rg, c)][1]:
                            dram[(rg, c)] = l2[(rg, c)][0]; l2[(rg, c)] = (l2[(rg, c)][0], False)
                pc[t] += 1; advance(t, now + 0.2)
            elif a.kind == 'inval':
                l2 = caches[tdom(a.thread)]
                for (rg, off, size) in a.reads:
                    for c in cells(off, size):
                        l2.pop((rg, c), None)
                pc[t] += 1; advance(t, now + 0.2)
            elif a.kind == 'op':
                check_reads(a, 'thread')
                push(now + rng.uniform(0.5, 3.0) * a.dur * opk * (rng.random() ** 3 * 4 + 0.2 if mode == 1 else 1.0), 'opend', (t, a.id))
            elif a.kind == 'dma':
                done = max(chain_last[t], now) + rng.uniform(2, 40) * latk
                chain_last[t] = done
                rt = rng.uniform(now, done); wt = rng.uniform(now, done)
                push(rt, 'dmaread', a.id); push(wt, 'dmawrite', a.id); push(done, 'dmadone', (t, a))
                pc[t] += 1; advance(t, now + 0.3)
        elif kind == 'opend':
            t, aid = p
            a = acts[aid]
            check_reads(a, 'thread')
            for (rg, off, size) in a.writes:
                thread_write(rg, off, size, a.id, tdom(a.thread))
            pc[t] += 1; advance(t, now + 0.1)
        elif kind == 'dmaread':
            check_reads(acts[p], 'dma')
        elif kind == 'dmawrite':
            a = acts[p]
            for (rg, off, size) in a.writes:
                for c in cells(off, size):
                    if space(rg) == VTCM:
                        vtcm[(rg, c)] = a.id
                    else:
                        dram[(rg, c)] = a.id
        elif kind == 'dmadone':
            t, a = p
            tokens[a.tok] += 1; wake(a.tok, now)
    stuck = [t for t in s.threads if pc[t] < len(s.threads[t])]
    if stuck:
        viol.append((-1, 'deadlock', ','.join('%s@%d' % (t, pc[t]) for t in stuck), 'threads did not finish'))
    return viol


def run(s, seeds=20, **kw):
    exp = expected_map(s)
    bad = {}
    for sd in range(seeds):
        v = simulate(s, sd, exp, **kw)
        if v:
            bad[sd] = v[:3]
    return bad


if __name__ == '__main__':
    import sys, json
    from gen_llama import gen
    plan = json.load(open(sys.argv[1]))
    s = gen(plan, max_layers=int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    bad = run(s, seeds)
    print('seeds %d, failing %d' % (seeds, len(bad)))
    for sd, v in list(bad.items())[:3]:
        print(sd, v)
