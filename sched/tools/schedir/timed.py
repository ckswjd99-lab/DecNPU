"""Timed IR: critical path of a generated schedule with explicit latencies.

Each thread executes its actions in program order; an action starts when the thread is free and its dependencies hold (waits: the matching
signal / DMA completion event has happened; the wait itself costs `wait_ns` even when satisfied), and takes `op_ns`. A DMA is issued by the
agent in `issue_ns`, occupies the single in-order chain for bytes / bw + `dma_lat_ns`, and completes then (completion time = max(previous
completion, issue) + service time). A signal costs `sig_ns`. flush/invalidate cost `flush_ns` (default RUNTIME_MAINT_NS, see there). The result is the finish time of the schedule and,
for the agent, how much of its time was spent blocked in waits. usage: timed.py PLAN [layers] -- prints a table over a few cost sets.
"""
import sys, json, collections
from gen_llama import gen


WHERE = []

# Cache maintenance as the runtime executes it. ir.py places a flush / inval action after every write that a DMA or the host reads (on the
# writer's thread or at the signal the reader waits on), e.g. one per lm_head logits tile and per GEMV output tile a DMA consumer reads: 2290 (v79) / 2840 (v75)
# per worker per Qwen3.5-0.8B step. Neither step engine executes these actions: export_q35dsp (worker / main programs) and export_step drop FLUSH / INVAL
# (EXPORT_DROPPED there), and no worker unit of htp/md-q35.c or htp/md-step.c cleans a line. The runtime realizes the obligation elsewhere, on the main thread:
# (1) the reader op's prologue (main.c proc_op_req -> htp_tensor_flush_all: dccleaninva of the op's dirty inputs, inline below 64 KiB under FASTDIRTY), inside the
#     main-thread op-boundary time that record 185 measures and the calibration fits per class (calib_overlay add gap/<class>);
# (2) the logits publish (main.c md_v_commit: hex_l2flush of the logits; none in token mode), after dsp_end, inside the post / host terms.
# So an IR maintenance action costs nothing on the thread where the IR placed it; its runtime cost is in those measured main-thread terms. The former 200 ns per
# action priced work the programs never run (3.1: v79 0.8B fin IR 7587 vs device 7118 us). Gate: test_maint_pricing.py.
RUNTIME_MAINT_NS = 0


def run(s, wait_ns=50, sig_ns=50, issue_ns=70, op_ns=0, dma_lat_ns=305, bw=75e9, flush_ns=RUNTIME_MAINT_NS, hop_ns=0, c12=None, hw_hop_ns=0, use_dur=False, trace=None, dtrace=None, wtrace=None, strace=None, qcap=0):
    acts = s.actions
    t_free = {t: 0.0 for t in s.threads}
    pc = {t: 0 for t in s.threads}
    sig_time = collections.defaultdict(list)        # counter -> times of its signals (one producing thread each)
    dma_done = collections.defaultdict(list)        # chain -> completion times in order
    chain_free = collections.defaultdict(float)
    blocked = collections.defaultdict(float)
    dma_issue_time = {}
    chain_idle_before = {}
    infl, infl_b = {}, collections.defaultdict(float)   # agent chain in flight (completion, bytes) for qcap
    remaining = sum(len(v) for v in s.threads.values())
    progress = True
    while remaining and progress:
        progress = False
        for t in list(s.threads):
            ids = s.threads[t]
            while pc[t] < len(ids):
                a = acts[ids[pc[t]]]
                if a.kind == 'wait':
                    lst = dma_done.get(a.tok) if a.tok.startswith('hw:') else sig_time.get(a.tok)
                    if not lst or len(lst) < a.need:
                        break
                    ready = lst[a.need - 1] + hop_ns + (hw_hop_ns if a.tok.startswith('hw:') else 0)   # hw_hop_ns: completion published by the agent hook (step path), not polled by the consumer
                    start = max(t_free[t], ready)
                    blocked[t] += max(0.0, ready - t_free[t])
                    if c12 is not None and ready > t_free[t]:
                        if t == 'agent' and not a.tok.startswith('hw:'):
                            # C12 (agent): blocked on a consumer release. Allowed only when the chain stays busy (the ring is full of in-flight DMAs);
                            # a violation when the chain drains before the wait is over (the stall costs stream time)
                            idle = max(0.0, ready - max(chain_free['agent'], t_free[t]))
                            c12['agent_waits_blocked'] += 1
                            if idle > 0 and not dma_done.get('hw:agent') and chain_free['agent'] == 0.0:
                                c12['prologue_ns'] += idle      # before the first descriptor: step start, not a stall of a running stream
                            elif idle > 0:
                                c12['agent_violations'] += 1; c12['chain_idle_ns'] += idle; WHERE.append(('agent', round(t_free[t]), a.tok, a.need, round(idle), acts[ids[pc[t]+1]].kind if pc[t]+1 < len(ids) else ''))
                        elif a.tok.startswith('hw:'):
                            # C12 (consumer): blocked on DMA completion. Allowed when the chain is the bottleneck (it was busy until the awaited completion);
                            # a violation when the DMA was issued only after the consumer arrived while the chain sat idle
                            c12['consumer_waits_blocked'] += 1
                            if dma_issue_time.get(a.need, 0.0) > t_free[t] + 1e-6 and chain_idle_before.get(a.need, 0.0) > 0:
                                c12['consumer_violations'] += 1; WHERE.append((t, round(t_free[t]), a.tok, a.need, round(dma_issue_time.get(a.need,0)), round(chain_idle_before.get(a.need,0))))
                    if wtrace is not None: wtrace.append((a.id, t, a.tok, a.need, t_free[t], ready))   # (action, thread, token, need, arrival, ready) of every wait (stall_attrib.py)
                    t_free[t] = start + wait_ns
                elif a.kind == 'signal':
                    t_free[t] += getattr(a, 'sig', sig_ns)   # a worker SIGNAL's measured cost (stall_attrib.cp_apply), else the constant
                    sig_time[a.tok].append(t_free[t])
                    if strace is not None: strace.append((a.id, t, a.tok, len(sig_time[a.tok]), t_free[t]))   # (action, thread, token, rank, time) of every signal
                elif a.kind in ('flush', 'inval'):
                    t_free[t] += flush_ns
                elif a.kind == 'dma':
                    (rg, off, size) = a.writes[0]
                    if qcap and t == 'agent':   # in-flight byte cap of the agent chain (plan stream.qcap, md-step.c:477): an issue waits until the completions make room (never on an empty chain)
                        q_ = infl.setdefault(t, collections.deque())
                        while q_ and q_[0][0] <= t_free[t]: infl_b[t] -= q_.popleft()[1]
                        while q_ and infl_b[t] + size > qcap:
                            d0, b0 = q_.popleft(); infl_b[t] -= b0; t_free[t] = max(t_free[t], d0 + hw_hop_ns)
                    t_free[t] += issue_ns
                    # descriptors of one chain overlap their issue latency (S model, hw.py desc_lat = issue -> first byte): the descriptor becomes
                    # eligible dma_lat_ns after its issue and then occupies the in-order transfer pipe for bytes / bw
                    start = max(chain_free[t], t_free[t] + dma_lat_ns + getattr(a, 'xlat', 0.0))   # xlat = service delay behind another chain's backlog (stall_attrib.wb_backlog), default 0
                    dma_issue_time[len(dma_done[a.tok]) + 1] = t_free[t]
                    chain_idle_before[len(dma_done[a.tok]) + 1] = max(0.0, t_free[t] + dma_lat_ns - chain_free[t])
                    chain_free[t] = start + size / (bw * getattr(a, 'bwf', 1.0)) * 1e9   # bwf = the calibrated rate factor of this descriptor's form and size (calib_overlay rate[...]), default 1
                    dma_done[a.tok].append(chain_free[t])
                    if qcap and t == 'agent': infl[t].append((chain_free[t], size)); infl_b[t] += size
                    if dtrace is not None: dtrace[a.id] = (dma_issue_time[len(dma_done[a.tok])], chain_free[t], len(dma_done[a.tok]), a.tok)    # planned issue time, planned completion, ordinal on its chain
                else:
                    d_ = a.dur if (use_dur and a.kind == 'op') else op_ns
                    if trace is not None: trace[a.id] = (t_free[t], t_free[t] + d_)
                    t_free[t] += d_
                pc[t] += 1
                remaining -= 1
                progress = True
    if remaining:
        return None
    return max(max(t_free.values()), max((v[-1] for v in dma_done.values()), default=0)), dict(blocked)


def c12_report(s, **kw):
    c = collections.Counter()
    r = run(s, c12=c, **kw)
    return r, c


if __name__ == '__main__':
    plan = json.load(open(sys.argv[1]))
    s = gen(plan, max_layers=int(sys.argv[2]) if len(sys.argv) > 2 else 2, stream_only=True)
    tot = sum(a.writes[0][2] for a in s.actions if a.kind == 'dma')
    print('DMAs %d, %.1f MiB' % (sum(1 for a in s.actions if a.kind == 'dma'), tot / 2**20))
    for label, kw in [('S model (wait 50 ns, signal 50 ns)', dict()), ('wait 1 us, signal 1 us', dict(wait_ns=1000, sig_ns=1000)),
                      ('wait 5 us, signal 5 us', dict(wait_ns=5000, sig_ns=5000)), ('wait 10 us, signal 10 us', dict(wait_ns=10000, sig_ns=10000)),
                      ('hop 5 us (cross-thread wake latency)', dict(hop_ns=5000)), ('hop 20 us', dict(hop_ns=20000))]:
        r = run(s, **kw)
        if r is None:
            print('%-40s deadlock' % label); continue
        T, bl = r
        print('%-40s finish %.2f ms = %.1f GB/s; agent blocked %.2f ms' % (label, T / 1e6, tot / T, bl.get('agent', 0) / 1e6))
