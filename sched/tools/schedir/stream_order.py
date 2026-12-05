"""Stream order as a scheduler transform.

The stream order of the DMA items is not written down per op class: it is derived from the consumer start time of every item.
  1. first pass: the schedule in plain program order (every item issued where its consumer's program position puts it; an item that reads a region that an op of the step writes is issued
     behind that op, with the agent waiting for it) is run through the timed IR (timed.py, durations of the calibrated cost model); the consumer start time of an item is the start of the first
     op whose name carries its id ('#id': GEMV tile, FA block).
  2. consumer-time sort: the position of an item group in the stream is the number of other items whose consumer starts earlier ('derive_positions').
  3. legality: an item that reads a region R written by an op W of the same step (SET_ROWS on the K/V cache) must not simply be issued at its sorted position, its content would depend on W.
     The legal resolutions are enumerated by 'RESOLUTIONS': wait (issue behind W, the agent waits: program order), alias (issue at the sorted position from the pre-step alias of R and repair the
     rows W writes by a fix-up DMA after W: a benign race, the region pair is checked), pin (hoist the item to the last position whose completion the join of the op before W implies, so that W cannot
     overtake it: write-after-read; then a fix-up repairs the rows W writes). The FIFO release order of the ring needs no rule of its own: sorted by consumer start the release order is monotone,
     and a hoisted group is the only item that is released out of order (its pin is the price of 'pin').
  4. step-head prefetch limit (xcont): an item of the head, issued by the previous step, reads R before W of the step that consumes it; it is only legal if the item is repaired by a fix-up
     ('head_limit', the generator-side form of rule C14 of check.py).
"""
import re

RESOLUTIONS = {'alias': 'after', 'pin': 'last', 'wait': 'raw'}     # resolution -> sched.kv_order value
KV_ORDER_OF = {v: k for k, v in RESOLUTIONS.items()}
_cache = {}


def fa_pred(ops):
    """the op whose join precedes the writers of the FA's cache rows: the last GEMV before each FA (dependency order of the graph, no op names)"""
    last = None; out = {}
    for o in ops:
        if o.kind == 'gemv': last = o
        elif o.kind == 'fa': out[o.layer] = last
    return out


def consumer_times(s, trace):
    """item id -> start of its first consumer op (ops carry '#id' tags)"""
    ct = {}
    for a in s.actions:
        if a.kind != 'op' or a.id not in trace: continue
        for m in re.finditer(r'#(\d+)', a.name):
            i = int(m.group(1)); t0 = trace[a.id][0]
            if i not in ct or t0 < ct[i]: ct[i] = t0
    return ct


def first_pass(plan, layers=None):
    """consumer start times of the program-order schedule under the timed IR. Returns (items, ctime, n_layers)."""
    key = (plan.get('name'), plan['n_kv'], layers)
    if key in _cache: return _cache[key]
    import timed_compute as TC
    from timed import run
    import copy
    plan = copy.deepcopy(plan); sc = plan.setdefault('sched', {}); sc.pop('kv_after', None); sc['kv_order'] = 'raw'; sc.pop('kv_pos', None)   # program order: no derivation inside the first pass
    plan['n_kv'] = 256   # the sorted positions count tiles and do not depend on the window; a window whose K/V exceeds the ring is streamed (gen_step, only with kv_after), the first pass needs the plain program order
    s, ops, prog = TC.build(plan, layers, 1.0, dict(sc))
    tr = {}
    run(s, wait_ns=50, sig_ns=50, issue_ns=210, c12=None, hw_hop_ns=120, use_dur=True, trace=tr, bw=70e9)
    ct = consumer_times(s, tr)
    r = (s.meta['items'], ct)
    _cache[key] = r
    return r


def derive_positions(plan, layers=None):
    """per layer: the number of non-K/V items whose consumer starts before the layer's K/V group (the sorted position of the group in the tile sequence of the step)"""
    items, ct = first_pass(plan, layers)
    tiles = sorted(ct[i] for i in ct if not items[i]['kv'])
    kv0 = {}
    for i, it in enumerate(items):
        if it['kv'] and i in ct:
            kv0.setdefault(it['label'].split('.')[0][3:] if 'label' in it else None, ct[i])
    # K/V items of one layer: labels 'KVK<L>.<b>' / 'KVV<L>.<b>' are not stored in the item dict: group by consecutive ids instead
    groups = []; cur = []
    for i, it in enumerate(items):
        if it['kv']:
            cur.append(i)
        elif cur:
            groups.append(cur); cur = []
    if cur: groups.append(cur)
    import bisect
    return [bisect.bisect_left(tiles, min(ct[i] for i in g)) for g in groups]


def head_limit(n, hazardous, repaired):
    """number of leading items (issue order) of the step that the previous step may prefetch: the head ends at the first item k with hazardous(k) (it reads a region that an op of the step
    writes, or the alias of one) and not repaired(k) (no fix-up DMA of the step refreshes its cells after that op). The static checker enforces the same condition as rule C14."""
    for k in range(n):
        if hazardous(k) and not repaired(k): return k
    return n
