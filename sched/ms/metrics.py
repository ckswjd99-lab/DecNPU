"""Per-step / per-layer metrics of a simulated run and of a measured PROFILE=1 log (same definitions)."""
import statistics as st
from collections import defaultdict

GEMV = ('qkv', 'wo+add', 'wo', 'gate_up', 'down+add')
LAYERS = range(2, 27)


def _layer_stats(rows):
    """rows: list of (cls, layer, dur) for one step -> per-layer medians of GEMV / non-GEMV / FA"""
    by = defaultdict(lambda: [0.0, 0.0, 0.0])
    for c, L, d in rows:
        if L not in LAYERS: continue
        if c in GEMV: by[L][0] += d
        else: by[L][1] += d
        if c == 'flash_attn_ext': by[L][2] += d
    if not by: return dict(gemv=0, non=0, fa=0, layer=0)
    g = st.median(v[0] for v in by.values()); n = st.median(v[1] for v in by.values()); f = st.median(v[2] for v in by.values())
    return dict(gemv=g, non=n, fa=f, layer=g + n)


def sim_metrics(rt):
    rows = [(op.cls, op.layer, b - a) for op, a, b in rt.opspan]
    cls = defaultdict(float)
    for c, L, d in rows: cls[c] += d
    m = dict(dsp=rt.t_end, cls=dict(cls), **_layer_stats(rows))
    m.update(stream_stats(rt))
    return m


def p1_metrics(steps):
    per = []; cls = defaultdict(list); lay = []
    for s in steps:
        rows = [(o['cls'], o['layer'], o['dur']) for o in s['ops']]
        c = defaultdict(float)
        for k, L, d in rows: c[k] += d
        for k, v in c.items(): cls[k].append(v)
        lay.append(_layer_stats(rows))
    m = dict(dsp=st.median(s['usec'] for s in steps), cls={k: st.median(v) for k, v in cls.items()})
    for k in ('gemv', 'non', 'fa', 'layer'): m[k] = st.median(x[k] for x in lay)
    return m


def stream_stats(rt):
    """DRAM stream: busy time (any chain moving DRAM bytes), weight bytes delivered in GEMV vs non-GEMV windows of
    layers 2..26 (median), DMA-idle per layer"""
    ds = [d for d in rt.E.descs if d.t_done is not None]
    def uni(iv):
        u = []
        for a, b in sorted(iv):
            if u and a <= u[-1][1]: u[-1][1] = max(u[-1][1], b)
            else: u.append([a, b])
        return u
    u = uni((d.t_start, d.t_done) for d in ds)
    u2 = uni((d.t_issue, d.t_done) for d in ds)      # same definition as the PROFILE=3 parsers ([push, done])
    busy = sum(b - a for a, b in u)
    # per layer windows
    spans = defaultdict(list)
    for op, a, b in rt.opspan: spans[op.layer].append((op.cls, a, b))
    idle_l, wnon, wg = [], [], []
    import bisect
    starts = [x[0] for x in u]
    def busy_in(a, z, u=u):
        st_ = [x[0] for x in u]
        i = max(0, bisect.bisect_right(st_, a) - 1); s = 0.0
        while i < len(u) and u[i][0] < z:
            s += max(0.0, min(u[i][1], z) - max(u[i][0], a)); i += 1
        return s
    wt = sorted(((d.t_done, d.nbytes) for d in ds if d.tag == 'w'))
    tts = [x[0] for x in wt]
    def wbytes(a, z):
        return sum(x[1] for x in wt[bisect.bisect_left(tts, a):bisect.bisect_left(tts, z)])
    for L in LAYERS:
        if L not in spans: continue
        a = spans[L][0][1]; z = spans[L + 1][0][1] if L + 1 in spans else spans[L][-1][2]
        idle_l.append(((z - a) - busy_in(a, z), (z - a) - busy_in(a, z, u2)))
        g = [(x, y) for c, x, y in spans[L] if c in GEMV]
        bg = sum(wbytes(x, y) for x, y in g); ball = wbytes(a, z)
        wg.append(bg); wnon.append(ball - bg)
    out = dict(dram_busy=busy, dram_busy_frac=busy / rt.t_end if rt.t_end else 0,
               bytes=sum(d.nbytes for d in ds))
    if idle_l:
        out.update(dma_idle_layer=st.median(x[0] for x in idle_l), dma_idle_layer_pushpop=st.median(x[1] for x in idle_l),
                   w_non_MB=st.median(wnon) / 1e6, w_gemv_MB=st.median(wg) / 1e6)
    return out
