""": discrete-event simulator of one decode step on the cDSP machine model.

Resources: HVX threads (one process each; worker 'agent' runs the memdec DMA agent in its idle loop), one FIFO UDMA
chain per thread (descriptors issued and polled only by that thread), DRAM shared by all chains transferring at the
same time (fluid processor sharing, aggregate B(n) from DMABENCH), VTCM agent ring (128-B units, in-order retire,
wrap waste), host gap outside the batch.
Processes are generators yielding ('sleep', dt) | ('desc', d) | ('sig', s) | ('wake', ev)."""
import heapq
from collections import deque, defaultdict

INF = float('inf')


class Desc:
    __slots__ = ('nbytes', 'rem', 'ch', 't_issue', 't_elig', 't_start', 't_done', 'done', 'waiters', 'tag', 'k',
                 'region', 'slc', 'q', 'r', 'px', 'wr')

    def __init__(self, nbytes, ch, t, lat, tag, k=-1, region=None, slc=False, q=512.0, r=256.0, px=False):
        self.nbytes = nbytes; self.rem = float(nbytes); self.ch = ch; self.t_issue = t; self.t_elig = t + lat
        self.t_start = None; self.t_done = None; self.done = False; self.waiters = []; self.tag = tag; self.k = k
        self.region = region if region is not None else tag; self.slc = slc; self.q = q; self.r = r; self.px = px; self.wr = False


class Sig:
    __slots__ = ('fired', 'waiters')

    def __init__(self): self.fired = False; self.waiters = []


class Ev:
    """re-armable broadcast: waiters resume on the next notify(); ver counts notifications (no lost wake-ups)"""
    __slots__ = ('waiters', 'ver')

    def __init__(self): self.waiters = []; self.ver = 0


class Engine:
    def __init__(self, hw):
        self.hw = hw; self.t = 0.0; self.h = []; self.n = 0
        self.chains = [deque() for _ in range(hw.n_threads)]
        self.dma_t = 0.0; self.dma_ver = 0; self.rate = 0.0; self.rate_hit = 0.0; self.active = []; self.rates = {}
        self.s4 = getattr(hw, 'model', 's3') == 's4'
        self.descs = []; self.on_done = None; self.t0 = 0.0

    # ---- events / processes
    def at(self, t, fn, *a):
        self.n += 1; heapq.heappush(self.h, (t, self.n, fn, a))

    def run(self, until=INF):
        h = self.h
        while h:
            t, _, fn, a = heapq.heappop(h)
            if t > until: break
            self.t = t; fn(*a)

    def spawn(self, gen): self.at(self.t, self._step, gen, None)

    def _step(self, gen, val):
        try: cmd = gen.send(val)
        except StopIteration: return
        k = cmd[0]
        if k == 'sleep':
            self.at(self.t + cmd[1], self._step, gen, None)
        elif k == 'desc':
            d = cmd[1]
            if d.done: self._step(gen, None)
            else: d.waiters.append(gen)
        elif k == 'sig':
            s = cmd[1]
            if s.fired: self._step(gen, None)
            else: s.waiters.append(gen)
        elif k == 'wake':
            cmd[1].waiters.append(gen)
        else: raise ValueError(cmd)

    def fire(self, s):
        if s.fired: return
        s.fired = True; w = s.waiters; s.waiters = []
        for g in w: self.at(self.t, self._step, g, None)

    def notify(self, ev):
        ev.ver += 1
        w = ev.waiters; ev.waiters = []
        for g in w: self.at(self.t, self._step, g, None)

    # ---- DMA (fluid FIFO chains sharing DRAM)
    def push(self, ch, nbytes, tag, k=-1, region=None, slc=False, eff=1.0, q=512.0, r=256.0, px=False, wr=False):
        self._adv()
        d = Desc(nbytes, ch, self.t, self.hw.desc_lat, tag, k, region, slc, q, r, px and self.s4); d.wr = wr
        if eff != 1.0: d.rem = nbytes / eff          # descriptor shape moving below the calibrated rate (hw.w_eff)
        self.chains[ch].append(d); self.descs.append(d)
        self._resched(); return d

    def _adv(self):
        dt = self.t - self.dma_t
        if dt > 0 and self.active:
            for ch in self.active:
                d = self.chains[ch][0]; d.rem -= self.rates[ch] * dt
        self.dma_t = self.t

    def small(self, nbytes):
        """px2 rule 4: a small DMA of another requester costs the moving bulk stream(s) steal x its bytes (by share)"""
        if not nbytes or not self.s4: return
        self._adv()
        act = [ch for ch in self.active if self.chains[ch][0].px]
        if not act: return
        tot = sum(self.rates[ch] for ch in act) or 1.0
        for ch in act: self.chains[ch][0].rem += self.hw.steal * nbytes * self.rates[ch] / tot
        self._resched()

    def stall(self, dt):
        self._adv()
        for ch in self.active:
            d = self.chains[ch][0]
            if d.px: d.rem += dt * self.rates[ch]
        self._resched()

    def r_active(self):
        """largest 256-B request piece of the bulk streams moving now (px2 rule 2), 0 = none"""
        return max((self.chains[ch][0].r for ch in self.active if self.chains[ch][0].px), default=0.0)

    def _resched(self):
        t = self.t; chains = self.chains
        for ch in self.active:
            q = chains[ch]
            while q and q[0].t_start is not None and q[0].rem <= 1e-6:
                d = q.popleft(); d.done = True; d.t_done = t; d.rem = 0.0
                for g in d.waiters: self.at(t, self._step, g, None)
                d.waiters = []
                if self.on_done: self.on_done(d)
        act = []; nxt = INF
        for ch, q in enumerate(chains):
            if not q: continue
            d = q[0]
            if d.t_elig <= t + 1e-9:
                if d.t_start is None: d.t_start = t
                act.append(ch)
            elif d.t_elig < nxt: nxt = d.t_elig
        self.active = act
        # two shared resources: the DMA engine (cap E = 1-chain rate, processor-shared by all transferring chains) and
        # DRAM (pattern-dependent aggregate for chains that miss); re-reads of bytes fetched earlier in the same op are
        # served by the system cache: they need an engine share but no DRAM bandwidth
        n = len(act); hw = self.hw
        rates = {}
        if n and self.s4 and all(chains[ch][0].px for ch in act):
            # px2 rule 1: 512-B-quantum weighted round robin over the moving bulk chains
            agg = hw.ramp(t - self.t0) * hw.agg(n) * 1e3
            # Q35WB: a write stream on one chain next to a read stream on another (px2 bench group 9: 70.2 vs 74.76 GB/s alone)
            if n > 1 and getattr(hw, 'rw_mix', 1.0) != 1.0:
                w_ = [chains[ch][0].wr for ch in act]
                if any(w_) and not all(w_): agg *= hw.rw_mix
            qq = {ch: (chains[ch][0].q if hw.qshare else 1.0) for ch in act}; sq = sum(qq.values())
            for ch in act: rates[ch] = agg * qq[ch] / sq
        elif n:
            miss = [chains[ch][0].region for ch in act if not chains[ch][0].slc]; m = len(miss); h = n - m
            E = hw.bw(1) * 1e3
            rf = hw.ramp(t - self.t0)
            self.rate = min(E / n, rf * hw.bw_mix(m, miss) * 1e3 / m) if m else 0.0
            self.rate_hit = (E - m * self.rate) / h if h else 0.0
            for ch in act: rates[ch] = self.rate_hit if chains[ch][0].slc else self.rate
        self.rates = rates
        for ch in act:
            d = chains[ch][0]
            tt = t + d.rem / rates[ch]
            if tt < nxt: nxt = tt
        if n and t - self.t0 < hw.ramp_t: nxt = min(nxt, t + 2.0)     # re-evaluate the ramp every 2 us
        self.dma_ver += 1
        if nxt < INF: self.at(max(nxt, t), self._dma_ev, self.dma_ver)

    def _dma_ev(self, ver):
        if ver != self.dma_ver: return
        self._adv(); self._resched()


class Runtime:
    """executes a lowered program (plan.lower) on the engine; records timelines for analysis"""

    def __init__(self, hw, prog, record=True):
        self.hw = hw; self.p = prog; self.E = Engine(hw); self.rec = record
        T = hw.n_threads
        self.jobs = [deque() for _ in range(T)]; self.jobev = [Ev() for _ in range(T)]
        self.busy = defaultdict(list)          # thread -> [(t0, t1, label)]
        self.opspan = []                       # (op, t0, t1)
        self.agent_log = []                    # (t, state)
        A = prog.agent
        self.ag = A
        if A:
            self.wake = Ev(); self.E.on_done = self._on_done
            self.tiles = prog.tiles                   # list of (op_idx, ddr bytes, vtcm units, compute us)
            nt = len(self.tiles)
            self.desc = [None] * nt; self.issued_sig = [None] * nt; self.released = [False] * nt
            self.units = [0] * nt
            self.issued = 0; self.done_k = 0; self.tail = 0; self.inflight = 0; self.wbq = []
            self.ring_units = A['ring'] // hw.ring_unit; self.used = 0; self.head_unit = 0
            self.gemv_active = False; self.shared_op = False; self.tc = None; self.stop = False
            self.started = False

    # ---- helpers
    def busy_for(self, th, dt, label):
        if dt <= 0: return
        if self.rec: self.busy[th].append((self.E.t, self.E.t + dt, label))
        yield ('sleep', dt)

    def dispatch(self, threads, job):
        """run job(th) on each thread (thread 0 = caller runs inline); returns list of done signals"""
        sigs = []
        for th in threads:
            if th == 0: continue
            s = Sig(); sigs.append(s)
            self.jobs[th].append((job, s)); self.E.notify(self.jobev[th])
            if self.ag and th == self.ag['thread']: self.E.notify(self.wake)
        return sigs

    def worker(self, th):
        E = self.E
        while True:
            if self.jobs[th]:
                job, s = self.jobs[th].popleft()
                yield from job(th); E.fire(s); continue
            yield ('wake', self.jobev[th])

    # ---- DMA agent (memdec md_pf_agent_hook)
    def _on_done(self, d):
        if self.ag and d.ch == self.ag['thread']: self.E.notify(self.wake)

    def agent_loop(self, th):
        E = self.E; A = self.ag
        while not (self.stop and self.tail == self.issued):
            if self.jobs[th]:
                job, s = self.jobs[th].popleft()
                self._alog('job')
                yield from job(th); E.fire(s); continue
            v0 = self.wake.ver
            if not self.started:
                yield ('wake', self.wake); continue
            prog, cost, take = self.hook()
            yield ('sleep', cost)
            if take is not None:
                k, c = take
                self._alog('tile')
                yield from self.busy_for(th, c, 'gemv-tile(agent)')
                self.released[k] = True; self.tc['consumed'] += 1
                if self.tc['consumed'] == self.tc['n']: E.fire(self.tc['all'])
                continue
            if not prog and self.wake.ver == v0 and not self.jobs[th]:
                yield ('wake', self.wake)

    def _alog(self, s):
        if self.rec and (not self.agent_log or self.agent_log[-1][1] != s): self.agent_log.append((self.E.t, s))

    def hook(self):
        """one pass of the agent idle hook; returns (progress, time cost, tile to compute or None)"""
        hw = self.hw; A = self.ag; E = self.E
        progress = False
        while self.wbq and self.wbq[0][0].done:   # Q35WB (agwb): records of a written-back GDN state go back to the ring
            d, k0, n = self.wbq.pop(0)
            for k in range(k0, k0 + n): self.released[k] = True
            progress = True
        while self.done_k < self.issued and self.desc[self.done_k].done:
            self.inflight -= self.tiles[self.done_k][1]; self.done_k += 1; progress = True
        while self.tail < self.done_k and self.released[self.tail]:
            self.used -= self.units[self.tail]; self.tail += 1; progress = True
        if self.used == 0: self.head_unit = 0
        if self.stop:
            return progress, hw.hook_cost, None
        bounded = (not self.gemv_active) and self.shared_op
        nt = len(self.tiles); n_new = 0; blocked = self.issued == nt; why = 'all-issued' if blocked else None
        while n_new < hw.max_issue_per_call and self.issued < nt:
            k = self.issued; nb, units = self.tiles[k][1], self.tiles[k][2]
            if bounded and self.inflight and self.inflight + nb > A['shared_cap']: why = 'cap-shared'; break
            if A['qcap'] and self.inflight and self.inflight + nb > A['qcap']: why = 'qcap'; break
            if self.issued - self.tail >= A['tmax']: blocked = True; why = 'tmax'; break
            at = self.head_unit; waste = 0
            if at + units > self.ring_units: waste = self.ring_units - at; at = 0
            if self.used + waste + units > self.ring_units: blocked = True; why = 'ring-full'; break
            tk = self.tiles[k]
            d = E.push(A['thread'], nb, 'w' if tk[5] != 'kvr' else 'kv', k, region=tk[5], eff=tk[4], q=tk[6], r=tk[7], px=True)
            self.desc[k] = d; self.units[k] = waste + units; self.inflight += nb
            self.head_unit = at + units; self.used += waste + units; self.issued += 1; n_new += 1; progress = True
            s = self.issued_sig[k]
            if s: E.fire(s)
        cost = hw.hook_cost + n_new * hw.issue_cost
        if n_new: self._alog('issue')
        elif why: self._alog(why)
        if blocked and A['agent_tiles'] and self.tc is not None and self.tc['ready']:
            g = self.tc
            if g['next'] < g['n'] and g['base'] + g['next'] < self.done_k:
                k = g['base'] + g['next']; g['next'] += 1
                return True, cost, (k, self.tiles[k][3] * (1.0 if g.get('head') else hw.agent_tile_scale) + hw.agent_tile_extra)
        return progress, cost, None

    # ---- ops
    def run_main(self):
        E = self.E; p = self.p
        yield from self.busy_for(0, p.batch_head, 'batch-head')
        for op in p.ops:
            gap = p.op_gap
            if op.lat_n and self.E.s4:
                r = self.E.r_active()
                if r:
                    x = op.lat_n * (self.hw.small_lat(r) - self.hw.small_lat(self.hw.r_cal))
                    gap += x
                    # the penalty shows up 1:1 in the measured layer span (px2 2.) although the simulated layer is stream-bound
                    # with slack: the latency-bound work stalls the stream too (agent hook / record release share the same path)
                    if x > 0: self.E.stall(x)
            yield ('sleep', gap)
            if self.E.s4 and op.act_bytes: self.E.small(op.act_bytes)
            if self.ag:
                self.started = True              # agent plan is published with the first op (md_pf_batch_begin)
                self.shared_op = op.shared_with_agent
                self.E.notify(self.wake)
            t0 = E.t
            yield from getattr(self, 'op_' + op.mode)(op)
            self.opspan.append((op, t0, E.t))
        if self.ag:
            self.stop = True; self.E.notify(self.wake)
        yield from self.busy_for(0, p.batch_tail, 'batch-tail')
        self.t_end = E.t

    def _wait_all(self, sigs):
        for s in sigs: yield ('sig', s)

    def prep(self, op):
        yield from self.busy_for(0, op.prep, op.label + ':prep')
        if getattr(self.p, 'flush_all', False) and op.prep > 0:
            def fl(th):
                yield from self.busy_for(th, 0.05, 'l2flush')
            sigs = self.dispatch(range(1, self.hw.n_threads), fl)
            yield from fl(0)
            yield from self._wait_all(sigs)

    def _ring_wait(self, k):
        if k >= self.issued:
            if self.issued_sig[k] is None: self.issued_sig[k] = Sig()
            yield ('sig', self.issued_sig[k])
        d = self.desc[k]
        if not d.done: yield ('desc', d)

    def op_fixed(self, op):
        yield from self.prep(op)
        # Qwen3.5 (ms/q35.py): records of the agent stream the op consumes (GDN delta-state heads: waited for before the body,
        # released when the op ends) and op-chain bulk DMAs that run during the op (conv state / GDN write-back / FA K/V: they
        # compete with the agent stream for DRAM; the op ends when its body and, unless dma_bg_wait is False, its DMAs are done)
        rec = getattr(op, 'rec', None)
        bg = [self.E.push(x[0], x[1], 'op', region='op', px=True, q=(x[2] if len(x) > 2 else 512.0), wr=len(x) > 3 and x[3])
              for x in getattr(op, 'dma_bg', ())]
        if rec:
            for k in range(rec[0], rec[0] + rec[1]): yield from self._ring_wait(k)
        def job(th):
            if op.dma_on.get(th):
                d = self.E.push(th, op.dma_on[th], 'act', region='act'); yield ('desc', d)
            yield from self.busy_for(th, op.body, op.label)
        wa = getattr(op, 'wb_agent', None)
        grp = wa[4] if (rec and wa and len(wa) > 4 and wa[4] and wa[4] < wa[1]) else 0
        if grp:   # Q35BIG (AGWB write groups, MDIDLE bits 24..28): heads finish in order during the body; group g is written (and its
            ng = (wa[1] + grp - 1) // grp      # records released) once its heads are done: write g pushed at body start + (g + 1) / ng of the body
            def wpush(g):
                n = min(grp, wa[1] - g * grp)
                d = self.E.push(self.ag['thread'], wa[2] * n // wa[1], 'w', region='wb', eff=wa[3], px=True)
                self.wbq.append((d, wa[0] + g * grp, n)); self.E.notify(self.wake)
            for g in range(ng - 1): self.E.at(self.E.t + op.body * (g + 1) / ng, wpush, g)
        sigs = self.dispatch(op.threads, job)
        if 0 in op.threads: yield from job(0)
        yield from self._wait_all(sigs)
        if getattr(op, 'dma_bg_wait', True):
            for d in bg:
                if not d.done: yield ('desc', d)
        if grp:
            wpush(ng - 1)
        elif rec and wa:   # Q35WB (agwb): write-back on the agent's chain (in chain order behind its reads), release when done
            d = self.E.push(self.ag['thread'], wa[2], 'w', region='wb', eff=wa[3], px=True)
            self.wbq.append((d, wa[0], wa[1])); self.E.notify(self.wake)
        elif rec:
            for k in range(rec[0], rec[0] + rec[1]): self.released[k] = True
            self.E.notify(self.wake)
        yield from self.busy_for(0, op.tail, op.label + ':tail')

    def op_gemv_agent(self, op):
        E = self.E
        yield from self.prep(op)
        self.gemv_active = True
        g = dict(base=op.tile_base, n=op.n_tiles, next=0, consumed=0, ready=False, all=Sig(), head=(op.cls == 'lm_head'))
        self.tc = g
        def job(th):
            yield from self.busy_for(th, op.head, op.label + ':head')
            g['ready'] = True; E.notify(self.wake)
            while g['next'] < g['n']:
                k = g['base'] + g['next']; g['next'] += 1
                if k >= self.issued:
                    if self.issued_sig[k] is None: self.issued_sig[k] = Sig()
                    yield ('sig', self.issued_sig[k])
                d = self.desc[k]
                if not d.done: yield ('desc', d)
                yield from self.busy_for(th, self.tiles[k][3], op.label)
                self.released[k] = True; g['consumed'] += 1
                if g['consumed'] == g['n']: E.fire(g['all'])
                E.notify(self.wake)
        sigs = self.dispatch(op.threads, job)
        yield from job(0)
        yield from self._wait_all(sigs)
        yield ('sig', g['all'])
        self.gemv_active = False; self.tc = None
        E.notify(self.wake)
        yield from self.busy_for(0, op.tail, op.label + ':tail')

    def op_gemv_base(self, op):
        """stock llama.cpp: each thread streams its own row slice through its own chain, depth n_prefetch"""
        E = self.E; hw = self.hw
        yield from self.prep(op)
        def job(th):
            yield from self.busy_for(th, op.head, op.label + ':head')
            for wl in op.slices[th]:                  # per weight: list of (ddr bytes, compute us)
                q = deque(); i = 0
                while i < len(wl) and len(q) < op.depth:
                    q.append(E.push(th, wl[i][0], 'w', region=op.label, eff=wl[i][2])); i += 1
                    yield ('sleep', hw.issue_cost)
                j = 0
                while q:
                    d = q.popleft()
                    if not d.done: yield ('desc', d)
                    yield from self.busy_for(th, wl[j][1], op.label); j += 1
                    if i < len(wl):
                        q.append(E.push(th, wl[i][0], 'w', region=op.label, eff=wl[i][2])); i += 1
                        yield ('sleep', hw.issue_cost)
        sigs = self.dispatch(op.threads, job)
        yield from job(0)
        yield from self._wait_all(sigs)
        yield from self.busy_for(0, op.tail, op.label + ':tail')

    def op_fa(self, op):
        """flash attention decode: K/V blocks of 64 positions; per thread a list of head groups"""
        E = self.E; hw = self.hw; f = op.fa
        yield from self.prep(op)
        nb = f['n_blocks']
        shared = {}; fetched = set()
        if f['kv_load'] == 'shared':
            ch = f['kv_chain']
            for b in range(nb):
                shared[b] = [E.push(ch, f['blk_bytes'], 'kv', region='kv', eff=f.get('kv_eff', 1.0), q=512.0, r=256.0, px=True) for _ in range(2)]
            yield ('sleep', 2 * nb * hw.issue_cost)
        ring = f['kv_load'] == 'ring'
        nthr = sum(1 for t in op.threads if f['groups'].get(t))
        cnt = [0] * nb

        def ring_wait(k):
            if k >= self.issued:
                if self.issued_sig[k] is None: self.issued_sig[k] = Sig()
                yield ('sig', self.issued_sig[k])
            d = self.desc[k]
            if not d.done: yield ('desc', d)

        def job(th):
            groups = f['groups'].get(th, [])
            if not groups: return
            yield from self.busy_for(th, f['qprep'], 'fa:q')
            if ring:     # MDKVS: block b = records (K, V) of the agent stream; released in order when every FA thread is done with b
                for b in range(nb):
                    k = op.tile_base + 2 * b
                    yield from ring_wait(k); yield from ring_wait(k + 1)
                    for (gsize, cost) in groups:
                        yield from self.busy_for(th, cost, 'fa')
                    cnt[b] += 1
                    if cnt[b] == nthr:
                        self.released[k] = self.released[k + 1] = True; E.notify(self.wake)
            elif f['kv_load'] == 'shared':
                if f['order'] == 'block':
                    for b in range(nb):
                        for d in shared[b]:
                            if not d.done: yield ('desc', d)
                        for (gsize, cost) in groups:
                            yield from self.busy_for(th, cost, 'fa')
                else:
                    for (gsize, cost) in groups:
                        for b in range(nb):
                            for d in shared[b]:
                                if not d.done: yield ('desc', d)
                            yield from self.busy_for(th, cost, 'fa')
            else:   # per-thread K/V loads (one K + one V descriptor per loaded kv head per block), double buffered;
                    # a block another thread already fetched in this op is a system-cache hit (engine share, no DRAM)
                for (gsize, cost, kvh) in groups:
                    def issue(b):
                        ds = []
                        for h in kvh:
                            hit = (h, b) in fetched; fetched.add((h, b))
                            for _ in range(2): ds.append(E.push(th, f['head_blk_bytes'], 'kv', region='kvs', slc=hit))
                        return ds
                    pend = {0: issue(0)}
                    yield ('sleep', 2 * len(kvh) * hw.issue_cost)
                    for b in range(nb):
                        if b + 1 < nb:
                            pend[b + 1] = issue(b + 1); yield ('sleep', 2 * len(kvh) * hw.issue_cost)
                        for d in pend.pop(b):
                            if not d.done: yield ('desc', d)
                        yield from self.busy_for(th, cost, 'fa')
            yield from self.busy_for(th, f['oproc'] * f['heads'].get(th, 0), 'fa:o')
        sigs = self.dispatch(op.threads, job)
        if 0 in op.threads: yield from job(0)
        yield from self._wait_all(sigs)
        yield from self.busy_for(0, op.tail, op.label + ':tail')

    # ---- run
    def _prefill(self):
        """warm start: tiles [0, prefill) were streamed during the host gap: issued, done, holding ring space"""
        n = getattr(self.p, 'prefill', 0)
        for k in range(n):
            nb, units = self.tiles[k][1], self.tiles[k][2]
            d = Desc(nb, self.ag['thread'], 0.0, 0.0, 'w', k); d.done = True; d.t_start = d.t_done = 0.0; d.rem = 0.0; d.region = 'prefill'
            self.desc[k] = d; self.units[k] = units; self.used += units; self.head_unit += units
        self.issued = self.done_k = n

    def run(self):
        E = self.E
        if self.ag: self._prefill()
        if getattr(self.p, 'no_ramp', False): E.t0 = -1e9
        for th in range(1, self.hw.n_threads):
            if self.ag and th == self.ag['thread']: E.spawn(self.agent_loop(th))
            else: E.spawn(self.worker(th))
        E.spawn(self.run_main())
        E.run()
        return self.t_end
