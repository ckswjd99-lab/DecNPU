"""Per-device measured variant cost table: rows {cost_key, K or shape, cycles, us, source: sim|device}.
Lookups interpolate linearly in K. Relative use: the analytic anchor (calibrated md4 tile time) is scaled by table(variant, K) / table(reference, K), so
the table supplies shape and variant dependence and the device sweep replaces sim rows by device rows without touching the DMA / stream model."""
import json, os, bisect
HERE = os.path.dirname(os.path.abspath(__file__))
REF = 'gemv.q4_0.md4'
class VTable:
    def __init__(self, arch):
        self.arch = arch; p = os.path.join(HERE, '..', 'profile', 'vtable', f'{arch}_gemv_sim.json')
        self.rows = json.load(open(p))['rows'] if os.path.exists(p) else []
        self.by = {}
        for r in self.rows: self.by.setdefault(r['cost_key'], []).append((r['K'], r['us'], r['source']))
        for k in self.by: self.by[k].sort()
    def us(self, key, K):
        pts = self.by.get(key)
        if not pts: return None
        ks = [p[0] for p in pts]
        if K <= ks[0]: return pts[0][1] * K / ks[0]
        if K >= ks[-1]: return pts[-1][1] * K / ks[-1]
        i = bisect.bisect_left(ks, K)
        if ks[i] == K: return pts[i][1]
        (k0, u0, _), (k1, u1, _) = pts[i - 1], pts[i]
        return u0 + (u1 - u0) * (K - k0) / (k1 - k0)
    def rel(self, key, K):
        a, b = self.us(key, K), self.us(REF, K)
        return a / b if (a and b) else None
    def source(self, key):
        pts = self.by.get(key); return pts[0][2] if pts else None
