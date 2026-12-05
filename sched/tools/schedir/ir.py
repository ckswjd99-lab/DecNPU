"""Schedule IR: regions with contents, actions, tokens, and a Builder that derives the
synchronization mechanically from a serial trace of the step.

Model.
  A region is a byte range of one space (DRAM, VTCM). Memory is tracked in 128 B cells. Every write produces new *content* (a label);
  every read names the content it expects. Actions run on named threads; each thread executes its actions in program order.
  Kinds: op (a kernel launch on a thread: reads/writes), dma (a transfer on the chain owned by its thread), flush / inval (L2 range
  maintenance), signal / wait (tokens with a count), pop (the chain owner retires a descriptor).

Builder.
  The generator calls op()/dma() in the serial order of the step. For every cell the Builder remembers the last writer and the readers
  since; from that it derives RAW (reader after writer), WAR (writer after all readers of the previous content) and WAW edges. At
  finalize() each edge between different threads becomes a token (signal after the producers, wait before the consumer, with a count
  when a content has several writers or readers), edges inside one thread are program order, and every edge that crosses a coherence
  boundary (thread store to DRAM then DMA read, DMA write to DRAM then thread read) gets a flush / invalidate. Nothing is placed by hand.
"""
from dataclasses import dataclass, field
from collections import defaultdict

CELL = 128
DRAM, VTCM = 'DRAM', 'VTCM'


@dataclass
class Region:
    name: str
    space: str
    base: int
    size: int


@dataclass
class Action:
    id: int
    kind: str                 # op | dma | flush | inval | signal | wait | pop
    thread: str
    name: str = ''
    reads: list = field(default_factory=list)    # (region, off, size)
    writes: list = field(default_factory=list)
    tok: str = ''
    need: int = 1             # wait: signals needed; signal: counts as one
    poll: bool = False        # wait: services the thread's own DMA chain while waiting
    hw: bool = False          # dma completion token is signalled by the hardware
    dur: int = 1
    step: int = 0             # index of the decode step of a multi-step trace (xcont) the action belongs to
    seg: int = 0              # segment (body or protocol group) the action belongs to; incremented by Builder.boundary
    ver: int = -1             # decode step (version of the state it produces = ver + 1) the action belongs to; -1 = not versioned
    role: str = ''            # final | dropped (body of a dropped speculative version) | ahead (agent-ahead DMA, ver = the step it is issued for) | release (bulk release of dropped ahead items); Llama IR: proto | host | retire (spec_versions.py, C7 / C8v)
    ser: int = -1             # position in the serial trace of the step (the semantics: every read sees the last write before it in this order)
    info: str = ''            # wait: name of the producer action the wait was derived from (exporter: conditional waits)
    gop: int = -1             # index of the decode-graph op the action belongs to (-1: step protocol); graph_ref.py maps the IR onto the graph with it
    unit: bool = False        # MX: a long consumer unit (FA, kvwait, GDN record, gprep, conv): under stream.sync_round 'unit' no wait is rounded up across it


class Schedule:
    def __init__(self):
        self.regions = {}
        self.actions = []
        self.threads = defaultdict(list)       # thread -> [action ids in program order]
        self.chain_owner = {}                  # chain name -> thread
        self.meta = {}

    def add(self, **kw):
        a = Action(id=len(self.actions), **kw)
        self.actions.append(a)
        self.threads[a.thread].append(a.id)
        return a


def domain(a):
    """who accesses memory through which cache: the host CPU, the DMA engine (no cache), or a DSP thread (L2)"""
    if a.kind == 'dma':
        return 'dma'
    return 'host' if a.thread == 'host' else 'dsp'


def cells(off, size):
    return range(off // CELL, (off + size + CELL - 1) // CELL)


class Builder:
    def __init__(self, threads, group=8, sync_round='group'):
        self.host_poll = False                   # plan host.oppoll: the host waits for the DSP reply by polling (True) or blocking (False); ordering is identical
        self.fam = lambda prod, cons: 'c'       # token family of a software edge: 'c' = explicit counter (the runtime executes the signal), 'j' = fork/join or message edge the runtime realizes (work_queue_run, dspqueue)
        self.release_slack = defaultdict(int)  # histogram: later producer actions awaited beyond the needed one, for software waits of DMA actions (ring-cell reissue guard; H-REL)
        if sync_round not in ('group', 'unit'): raise ValueError('stream.sync_round: group | unit (got %r)' % (sync_round,))
        self.sync_round = sync_round            # MX: 'unit' = the rounding stops before the first unit action of the producer thread (the release lands at the cell's last read)
        self.group = group                      # software waits are rounded up to the latest signal point within `group` actions of the producer thread (plan field stream.sync_group)
        self.exact_rel = frozenset()            # (plan stream.main_release exact): producer threads whose ring-cell releases a DMA waits for exactly (no sync_group rounding): the
                                                # wait lands at the cell's last read; the releasing thread drains its loads before the release store (md-q35.c q_main_sig)
        self.s = Schedule()
        self.threads = threads
        self.cell_w = {}                        # (region, cell) -> writer action id of the current content
        self.cell_r = defaultdict(list)         # (region, cell) -> reader action ids since the last write
        self.edges = defaultdict(set)           # consumer action id -> {(producer action id, kind)}
        self.order = []                         # serial order of the traced actions
        self.cur_step = 0                       # step index stamped on traced actions (multi-step traces)
        self.cur_ver = -1                       # version stamps on traced actions (see Action.ver / Action.role)
        self.cur_role = ''
        self.cur_seg = 0
        self.cur_gop = -1                       # graph op of the actions being generated
        self.visible = ()                       # DRAM region name prefixes read by later segments or by the host: a DSP write to them is flushed inside the writer's segment whether or not a reader exists in this trace
        self.rel_viol = []                      # (C14): reads of a ring cell after the release point that freed it (no new write in between)
        self.bounds = set()                     # serial positions where all knowledge is forgotten (body / protocol-group boundaries): the synchronization of every segment is self-contained, so a segment's program is valid after any predecessor (hit, drop, rerun)

    def region(self, name, space, size, base=0):
        r = Region(name, space, base, size)
        self.s.regions[name] = r
        return r

    def _trace(self, a):
        for (rg, off, size) in a.reads:
            for c in cells(off, size):
                w = self.cell_w.get((rg, c))
                if isinstance(w, tuple):        # (C14): the cell was released (its item consumed); a read before the next write reads a cell the agent may refill
                    self.rel_viol.append((a.id, a.thread, a.name, rg, c, w[1]))
                    self.cell_r[(rg, c)].append(a.id)
                    continue
                if w is None:
                    if self.s.regions[rg].space == VTCM:
                        raise ValueError('read of never-written VTCM cell %s+%d by %s' % (rg, c * CELL, a.name))
                else:
                    self.edges[a.id].add((w, 'RAW'))
                self.cell_r[(rg, c)].append(a.id)
        for (rg, off, size) in a.writes:
            for c in cells(off, size):
                for r in self.cell_r[(rg, c)]:
                    if r != a.id:
                        self.edges[a.id].add((r, 'WAR'))
                w = self.cell_w.get((rg, c))
                if isinstance(w, tuple):
                    w = w[2]
                if w is not None and w != a.id:
                    self.edges[a.id].add((w, 'WAW'))
                self.cell_w[(rg, c)] = a.id
                self.cell_r[(rg, c)] = []
        a.ser = len(self.order)
        self.order.append(a.id)

    def release(self, name, accesses):
        """ (C14): the release point of ring cells (a consumed static row: the runtime frees its cells here, md_q_main_quant_done / the c:main signal).
        Bookkeeping only (no action, no edge, so the derived synchronization and the tables do not change): a later read of a released cell before its
        next write is recorded in rel_viol and reported by check() as C14."""
        for (rg, off, size) in accesses:
            if rg != 'ring':
                continue
            for c in cells(off, size):
                w = self.cell_w.get((rg, c))
                if not isinstance(w, tuple):
                    self.cell_w[(rg, c)] = ('REL', name, w)   # the writer and the readers so far are kept: the next write's WAW / WAR edges are unchanged

    def boundary(self):
        self.bounds.add(len(self.order))
        self.cur_seg += 1

    def op(self, thread, name, reads=(), writes=(), dur=1, **kw):
        f = dict(step=self.cur_step, ver=self.cur_ver, role=self.cur_role, seg=self.cur_seg, gop=self.cur_gop); f.update(kw)   # Llama IR: explicit ver / role per action (spec_versions.py, gen_step retire)
        a = self.s.add(kind='op', thread=thread, name=name, reads=list(reads), writes=list(writes), dur=dur, **f)
        self._trace(a)
        return a

    def dma(self, thread, name, src, dst, dur=1, extra_writes=()):
        a = self.s.add(kind='dma', thread=thread, name=name, reads=[src], writes=[dst] + list(extra_writes), hw=True, dur=dur, step=self.cur_step, ver=self.cur_ver, role=self.cur_role, seg=self.cur_seg, gop=self.cur_gop)
        self.s.chain_owner.setdefault(thread, thread)
        self._trace(a)
        return a

    def external(self, region, off, size):
        """content that exists before the step (weights, caches written by earlier steps, host inputs): no producer"""
        for c in cells(off, size):
            self.cell_w.setdefault((region, c), None)

    # ---------------------------------------------------------------- derivation
    def finalize(self):
        """Derive the synchronization. One monotonic counter per producing thread (signal after every action another thread needs, wait_ge on its
        rank) and one hardware counter per DMA chain (in-order completion: wait_ge on the chain ordinal). A wait is emitted only when the waiting
        thread's knowledge (vector of 'completed up to ordinal k' per thread, merged through the waits kept so far) does not already imply the
        producer: redundant waits disappear mechanically."""
        s = self.s
        acts = s.actions
        names = sorted(s.threads)
        chains = sorted(s.chain_owner)
        tix = {t: i for i, t in enumerate(names)}
        hix = {c: len(names) + i for i, c in enumerate(chains)}
        nV = len(names) + len(chains)
        ordn = {}                                # action id -> ordinal within its thread (1-based, traced actions only)
        cnt = defaultdict(int)
        chord = {}                               # dma action id -> ordinal on its chain
        chain_items = defaultdict(list)          # chain -> dma action ids in order
        ccnt = defaultdict(int)
        for aid in self.order:
            a = acts[aid]
            cnt[a.thread] += 1
            ordn[aid] = cnt[a.thread]
            if a.kind == 'dma':
                ccnt[a.thread] += 1
                chord[aid] = ccnt[a.thread]
                chain_items[a.thread].append(aid)
        by_thread = defaultdict(list)            # thread -> traced action ids in serial order
        for aid in self.order:
            by_thread[acts[aid].thread].append(aid)
        sers = {t: [acts[i].ser for i in ids] for t, ids in by_thread.items()}
        know = {t: [0] * nV for t in names}      # per thread: ordinal of each thread / chain known complete
        snap = {}                                # action id -> knowledge after the action (for dma: of its done event under key ('d', id))
        last_done = {}                           # chain -> snapshot of the last completion
        waits_before = defaultdict(list)         # action id -> [(counter, producer thread index or hw, ordinal needed, producer action)]
        sigpts = defaultdict(set)                # (family, thread) -> {action id that signals}
        for pos, aid in enumerate(self.order):
            if pos in self.bounds:
                for t_ in know:
                    know[t_] = [0] * nV
                last_done.clear()
            a = acts[aid]
            t = a.thread
            k = know[t]
            sw = defaultdict(int)                # producer thread -> highest ordinal this action needs (earlier ones follow by program order)
            hwn = defaultdict(int)               # chain -> highest DMA ordinal whose completion this action needs
            for (prod, kind) in self.edges.get(aid, ()):
                pa = acts[prod]
                if pa.kind == 'dma':
                    hwn[pa.thread] = max(hwn[pa.thread], chord[prod])
                elif pa.thread != t:
                    sw[pa.thread] = max(sw[pa.thread], ordn[prod])
            import bisect
            for c in sorted(hwn):
                need = hwn[c]
                h = hix[c]
                if k[h] >= need:
                    continue
                dprod = chain_items[c][need - 1]
                waits_before[aid].append(('hw:' + c, h, need, dprod))
                d = snap[('d', dprod)]
                for x in range(nV):
                    if d[x] > k[x]:
                        k[x] = d[x]
            for pt in sorted(sw):
                p = tix[pt]
                need = sw[pt]
                if k[p] >= need:
                    continue
                avail = bisect.bisect_left(sers[pt], a.ser)           # producer-thread actions that precede this one in the serial trace
                tgt_ord = max(need, min(need + self.group - 1, avail))
                if self.sync_round == 'unit':   # MX: never round across a long consumer unit; the wait targets the last action before it (C14: still >= need, the cell's last read)
                    for o_ in range(need + 1, tgt_ord + 1):
                        if acts[by_thread[pt][o_ - 1]].unit:
                            tgt_ord = o_ - 1
                            break
                if acts[by_thread[pt][need - 1]].name.startswith('fork'):
                    tgt_ord = need                       # a job fork is an exact signal point: the runtime publishes the job there (no rounding to a later action)
                if a.kind == 'dma' and pt in self.exact_rel:
                    tgt_ord = need                       # the agent reissues a main-read cell right after main's own release, not at main's next action (gdnprep after the conv)
                if a.kind == 'dma':   # a ring-cell reissue (or any DMA) that waits on a consumer thread: how many LATER consumer actions it also waits for (0 = reissue right after the release of the tile's own signal point)
                    self.release_slack[tgt_ord - need] += 1
                prod = by_thread[pt][tgt_ord - 1]
                need = tgt_ord
                fam = self.fam(pt, t)
                waits_before[aid].append((fam + ':' + pt, p, need, prod))
                sigpts[(fam, pt)].add(prod)
                d = snap[prod]
                for x in range(nV):
                    if d[x] > k[x]:
                        k[x] = d[x]
            k[tix[t]] = ordn[aid]
            snap[aid] = list(k)
            if a.kind == 'dma':
                c = t
                dsn = list(k)
                if c in last_done:
                    for x in range(nV):
                        if last_done[c][x] > dsn[x]:
                            dsn[x] = last_done[c][x]
                dsn[hix[c]] = chord[aid]
                snap[('d', aid)] = dsn
                last_done[c] = dsn
        rank = {}                                # producer action id -> rank among its thread's signal points
        for (fam, t), ids in sigpts.items():
            for r, aid in enumerate(sorted(ids, key=lambda i: ordn[i]), 1):
                rank[(fam, aid)] = r
        # coherence from RAW edges across domains: dsp threads and the host each have a write-back cache, the DMA engine has none.
        # A flush may run on any thread of the writer's cache domain (the DSP L2 is shared by its threads): it is attached to the signalling
        # action X the reader waits on when X's knowledge includes the writer (flushes of one signal point coalesce); otherwise it follows the writer.
        flushed_cells = {}
        flush_after = defaultdict(list)          # writer action -> ranges (fallback placement)
        flush_at_sig = defaultdict(list)         # signalling action X -> ranges (flushed by X's thread before the signal)
        inval_before = defaultdict(list)
        for cons, es in self.edges.items():
            ca = acts[cons]
            for (prod, kind) in es:
                if kind != 'RAW':
                    continue
                pa = acts[prod]
                dp, dc = domain(pa), domain(ca)
                for (rg, off, size) in pa.writes:
                    if s.regions[rg].space != DRAM:
                        continue
                    ov = [(r2, o2, s2) for (r2, o2, s2) in ca.reads if r2 == rg and o2 < off + size and off < o2 + s2]
                    if not ov:
                        continue
                    lo = max(off, min(o for _, o, _ in ov)); hi = min(off + size, max(o + z for _, o, z in ov))
                    flo, fhi = lo, hi
                    if dp != 'dma':                       # cells of this write already flushed for an earlier reader on the same thread (program order: the flush precedes this reader too) need no second flush
                        unf = [c for c in cells(lo, hi - lo) if flushed_cells.get((rg, c, ca.thread)) != prod]
                        for c in unf:
                            flushed_cells[(rg, c, ca.thread)] = prod
                        if unf:
                            flo, fhi = max(lo, unf[0] * CELL), min(hi, (unf[-1] + 1) * CELL)
                        else:
                            flo = fhi = None
                    if dp != 'dma' and dc != dp and flo is not None:
                        placed = False
                        if dp == 'dsp':
                            for (ctr, pidx, need, X) in waits_before.get(cons, ()):
                                if not ctr.startswith('hw:') and domain(acts[X]) == 'dsp' and acts[X].seg == pa.seg and snap[X][tix[pa.thread]] >= ordn[prod]:    # the flush stays in the writer's segment (the program of a segment must not depend on the later segments that read the data)
                                    flush_at_sig[X].append((rg, flo, fhi - flo)); placed = True; break
                        if not placed:
                            flush_after[prod].append((rg, flo, fhi - flo))
                    if dc != 'dma' and dc != dp:
                        inval_before[cons].append((rg, lo, hi - lo))
        if self.visible:
            for a_ in acts:
                if a_.kind == 'op' and domain(a_) == 'dsp':
                    for (rg, off, size) in a_.writes:
                        if s.regions[rg].space == DRAM and rg.startswith(tuple(self.visible)) and size:
                            flush_after[a_.id].append((rg, off, size))
        out = []
        new_threads = defaultdict(list)
        remap = {}

        curstep = [0]
        curseg = [0]

        def emit(**kw):
            kw.setdefault('step', curstep[0])
            kw.setdefault('seg', curseg[0])
            a = Action(id=len(out), **kw)
            out.append(a)
            new_threads[a.thread].append(a.id)
            return a

        for t in list(s.threads.keys()):
            pend = []                                  # cache write-backs owed by this thread: emitted before its next signal / DMA issue / end
            def flush_pending():
                for rg in self._merge(pend):
                    emit(kind='flush', thread=t, name='flush', reads=[rg])
                pend.clear()
            lastseg = None
            for old in s.threads[t]:
                a = acts[old]
                if lastseg is not None and a.seg != lastseg:
                    flush_pending()                  # cache write-backs owed by a segment are emitted inside that segment
                lastseg = a.seg
                curstep[0] = a.step
                curseg[0] = a.seg
                for (ctr, pidx, need, prod) in waits_before.get(old, ()):
                    r = need if ctr.startswith('hw:') else rank[(ctr[0], prod)]
                    emit(kind='wait', thread=t, name='wait_ge %s %d' % (ctr, r), tok=ctr, need=r, info=acts[prod].name,
                         poll=(t in s.chain_owner) or (t == 'host' and self.host_poll))
                for rg in self._merge(inval_before.get(old, [])):
                    emit(kind='inval', thread=t, name='inval', reads=[rg])
                if a.kind == 'dma':
                    flush_pending()
                na = emit(kind=a.kind, thread=a.thread, name=a.name, reads=a.reads, writes=a.writes, hw=a.hw, dur=a.dur, ser=a.ser, step=a.step, ver=a.ver, role=a.role, seg=a.seg, gop=a.gop)
                remap[old] = na.id
                if a.kind == 'dma':
                    na.tok = 'hw:' + t
                pend.extend(flush_after.get(old, []))
                for fam in ('c', 'j'):
                    if (fam, old) in rank:
                        pend.extend(flush_at_sig.get(old, []))
                        flush_pending()
                        emit(kind='signal', thread=t, name='signal %s:%s #%d' % (fam, t, rank[(fam, old)]), tok=fam + ':' + t)
            flush_pending()
        s.actions = out
        s.threads = new_threads
        s.meta['n_counters'] = len(names) + len(chains)
        s.meta['signals'] = sum(len(v) for v in sigpts.values())
        s.meta['release_slack'] = dict(sorted(self.release_slack.items()))
        s.meta['rel_viol'] = list(self.rel_viol)   # (C14) # software waits of DMA actions: {later producer actions also awaited: count}; key 0 = reissue right after the producer's own signal point
        return s

    @staticmethod
    def _merge(rs):
        """merge ranges of one region that touch or overlap"""
        out = []
        for rg in sorted(set(rs)):
            if out and out[-1][0] == rg[0] and rg[1] <= out[-1][1] + out[-1][2]:
                e = max(out[-1][1] + out[-1][2], rg[1] + rg[2])
                out[-1] = (rg[0], out[-1][1], e - out[-1][1])
            else:
                out.append(rg)
        return out
