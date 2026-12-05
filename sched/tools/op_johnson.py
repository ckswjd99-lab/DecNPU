#!/usr/bin/env python3
"""Johnson's rule with precedence and a finite buffer, and the IN-PRINCIPLE Q-split variant of the Qwen3.5 Gated DeltaNet layer.

Jobs = contracted DAG nodes (op_order.Cell: an op with its fold partner). Per job: a = bytes / stream rate (stage 1), b = consumer time (stage 2,
the c_i ledger medians). slow consumer: a < b (builds the ring queue); fast consumer: a >= b (drains it; surplus a - b).

Rule J (no look-ahead): among the READY jobs (all DAG predecessors scheduled) take Johnson's order
     slow jobs first by increasing a, then fast jobs by decreasing b (ties: the intrinsic key).
  Buffer check: the pick is simulated on a copy of the flow-line state (the job's chunks appended); if that adds ring-full stream wait > 1 ns
  and some other ready job adds none, the best-ranked job that adds none is taken instead; if every ready job adds wait, the pick is kept.
J2: the beam of op_beam.py (consume time) with Johnson's order as the tie-break key: W1 and W4.

Q-split (IN PRINCIPLE, no runtime / kernel exists for it): in every GDN layer
  NX(attn_qkv [q|k|v rows] + ssm_alpha + ssm_beta [+ attn_gate]) -> NX_kv (k, v rows + alpha, beta [+ gate]) and Q (the key_dim q rows)
  MD_CONVSTEP (depthwise ssm_conv over the conv_dim channels of qkv_mixed, qwen35.cpp L395-405, delta-net-base.cpp build_conv_state)
                -> CONV_kv (k, v channels) and CONV_q (q channels); bytes and time split by channel count
  MD_GDNPREP (q, k l2 norm; gate; beta) -> PREP_kv (k norm, gate, beta: 2/3 of the time) and PREP_q (q norm: 1/3)   [INFERRED split]
  GATED_DELTA_NET (md_gdn_step: pass 1 gate-scale + k-dot, pass 2 rank-1 update fused with the q-dot)
                -> UPDATE (needs k, v, gate, beta, the state rows: carries the state bytes) and READOUT (needs q and the UPDATED state)
  time split from the kernel's per-element work (gated-delta-net-ops.c gdn_step_scalar_rows_f32 and its dot8 helpers):
     pass 1 ~5 vector ops (load, gate mul, store, k mul, add), pass 2 ~6 (load, mul, add, store, q mul, add);
     UPDATE = 9 / 11 of the fused time (pass 2 without the q mul + add); READOUT = 3 / 11 (a new pass: load, q mul, add) -> total 12 / 11.
  READOUT needs the updated state in VTCM. Two readings:
     hold-ring  the state records stay in the ring until READOUT has run (FIFO ring: they block the space behind them)
     own        the state goes to its own VTCM buffer after the first state stage (plan option vtcm.gdn_rec_buf exists): the ring releases
                there and shrinks by the largest layer's state bytes (VTCM is fixed)
     own_free   as own, ring not shrunk (optimistic: spare VTCM assumed)
  ovh: True = the stage times from the per-element counts (un-fusing costs extra passes); False = rescaled to the fused time (ordering effect only).
usage: op_johnson.py MANIFEST [--chip] [--ring] [--json OUT] [--qsplit]
"""
import sys, os, json, collections, argparse, re
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import op_order as O   # noqa

INF = float('inf')


class Graph:
    """job graph: U[v] = (bytes, c), preds / succs, key, name, hold[v] = node whose finish releases v's bytes (None = own finish)"""
    def __init__(self):
        self.U = []; self.pred = []; self.succ = []; self.key = []; self.name = []; self.hold = []; self.ops = []

    def add(self, b, c, key, name, ops=()):
        self.U.append((b, c)); self.pred.append(set()); self.succ.append(set()); self.key.append(key); self.name.append(name)
        self.hold.append(None); self.ops.append(tuple(ops))
        return len(self.U) - 1

    def edge(self, a, b):
        if a != b: self.succ[a].add(b); self.pred[b].add(a)

    @property
    def N(self): return len(self.U)


def role(m, x):
    """op kind label: opcode + weight roles (blk.N. stripped)"""
    o = m.ops[x]; T = m.tens
    ws = [re.sub(r'^blk\.\d+\.', '', T[t]['name']).replace('.weight', '') for t in o['src'] if t >= 0 and (T[t]['flags'] & O.T_WEIGHT) and T[t]['size'] > 64 * 1024]
    return m.name(x)[7:] + ('(' + '+'.join(ws) + ')' if ws else '')


def from_cell(cell):
    g = Graph(); m = cell.m
    for v, nd in enumerate(cell.nodes):
        b, c = O.node_unit(cell, v)
        g.add(b, c, cell.nkey[v], '+'.join(role(m, x) for x in nd), nd)
    for v in range(len(cell.nodes)):
        for w in cell.nsucc[v]: g.edge(v, w)
    g.ring = cell.ring; g.rate = cell.rate; g.B = cell.B
    return g


# ---------------------------------------------------------------- flow line with held records
class S:
    __slots__ = ('ts', 'tc', 'ring', 'occ', 'R', 'rate', 'wait', 'occmax', 'held', 'dead', 'wb', 'cnt')

    def __init__(self, R, rate):
        self.ts = self.tc = 0.0; self.ring = collections.deque(); self.occ = 0.0; self.R = R; self.rate = rate / 1e6
        self.wait = 0.0; self.occmax = 0.0; self.held = {}; self.dead = False; self.wb = 0.0; self.cnt = True

    def copy(self):
        s = S.__new__(S); s.ts = self.ts; s.tc = self.tc; s.occ = self.occ; s.R = self.R; s.rate = self.rate; s.wait = self.wait
        s.occmax = self.occmax; s.dead = self.dead; s.wb = self.wb; s.cnt = self.cnt
        s.ring = collections.deque([list(e) for e in self.ring])
        # held entries must point into the copied deque: rebuild by identity index
        idx = {id(e): k for k, e in enumerate(self.ring)}
        s.held = {r: [s.ring[idx[id(e)]] for e in L if id(e) in idx] for r, L in self.held.items()}
        return s

    def unit(self, b, c, chunk, hold_by=None):
        if b <= 0: self.tc += c; return
        n = max(1, -(-int(b) // chunk)); sb = b / n; sc = c / n; ring = self.ring
        for _ in range(n):
            while ring and ring[0][0] <= self.ts: self.occ -= ring.popleft()[1]
            while self.occ + sb > self.R and ring:
                if ring[0][0] == INF: self.dead = True; self.wait += 1e9; ring.popleft(); break   # a held record blocks the FIFO ring: deadlock
                rt, rb = ring.popleft(); self.occ -= rb
                if rt > self.ts: self.wait += rt - self.ts; self.ts = rt
            a = self.ts + sb / self.rate; self.ts = a
            if self.cnt and self.occ + sb > self.occmax: self.occmax = self.occ + sb
            self.tc = (a if a > self.tc else self.tc) + sc
            e = [INF if hold_by is not None else self.tc, sb]
            ring.append(e); self.occ += sb
            if hold_by is not None: self.held.setdefault(hold_by, []).append(e)

    def finish(self, v):
        for e in self.held.pop(v, ()): e[0] = self.tc

    def unit_wb(self, b, c, chunk, lag):
        """ write-back model (selectable, Graph.wbw): a recurrent-state unit (GDN record path with Q35WB) whose updated state goes back to
        DDR through the SAME DMA chain, behind the reads already in flight. (1) the unit's consumer cannot start before the previous such unit's
        write-back has completed (device: the GDN op spins on pf->wb_on before it describes its own write-backs); (2) each state record leaves the
        ring only when its write-back has completed (device: the agent releases a head's record after its write); (3) the write bytes use the
        stream: the transfer clock advances by W / rate. Write of a chunk completes at max(previous write, chunk computed + lag) + bytes / rate,
        lag = the in-flight reads queued ahead of the write (calibrated)."""
        if self.wb > self.tc: self.tc = self.wb
        n = max(1, -(-int(b) // chunk)); sb = b / n; sc = c / n; ring = self.ring; w = self.tc
        for _ in range(n):
            while ring and ring[0][0] <= self.ts: self.occ -= ring.popleft()[1]
            while self.occ + sb > self.R and ring:
                rt, rb = ring.popleft(); self.occ -= rb
                if rt > self.ts: self.wait += rt - self.ts; self.ts = rt
            a = self.ts + sb / self.rate; self.ts = a
            if self.cnt and self.occ + sb > self.occmax: self.occmax = self.occ + sb
            self.tc = (a if a > self.tc else self.tc) + sc
            w = max(w, self.tc + lag) + sb / self.rate
            ring.append([w, sb]); self.occ += sb
        self.ts += b / self.rate                     # the write-back bytes share the stream
        self.wb = w


def apply(g, sim, v, chunk):
    b, c = g.U[v]
    pm = getattr(g, 'peak_mask', None)        # peak counted only while the units of this set transfer (None = every unit)
    sim.cnt = pm is None or v in pm
    wbw = getattr(g, 'wbw', None)
    if wbw and v in wbw: sim.unit_wb(b, c, chunk, g.wb_lag); return
    sim.unit(b, c, chunk, g.hold[v]); sim.finish(v)


def enable_wb(g, lag_us):
    """: switch the write-back model on for every GATED_DELTA_NET unit of g (state bytes = the unit's streamed bytes)"""
    g.wbw = {v: g.U[v][0] for v in range(g.N) if 'GATED_DELTA_NET' in g.name[v] and g.U[v][0] > 0}; g.wb_lag = lag_us
    return len(g.wbw)


def steady(g, order, chunk=O.CHUNK):
    s = S(g.ring, g.rate); ends = []; w = []
    for k in range(3):
        w0 = s.wait
        for v in order: apply(g, s, v, chunk)
        ends.append(s.tc); w.append(s.wait - w0)
    bound = g.B / s.rate; P = ends[-1] - ends[-2]
    return dict(stall_us=P - bound, stall_pct=100 * (P - bound) / bound, ring_wait_us=w[-1], occmax=s.occmax, dead=s.dead)


# ---------------------------------------------------------------- schedulers
def ab(g, v):
    b, c = g.U[v]; return b / (g.rate / 1e6), c


def jkey(g, v):
    a, b = ab(g, v)
    return (0, a, g.key[v]) if a < b else (1, -b, g.key[v])


def rule_j(g, chunk=256 * 1024, check=True):
    indeg = [len(p) for p in g.pred]; ready = [v for v in range(g.N) if indeg[v] == 0]; sim = S(g.ring, g.rate); out = []; swaps = 0
    while ready:
        ready.sort(key=lambda v: jkey(g, v))
        pick = ready[0]
        if check and len(ready) > 1:
            def w_of(v):
                s2 = sim.copy(); w0 = s2.wait; apply(g, s2, v, chunk); return s2.wait - w0
            if w_of(pick) > 1e-3:
                for v in ready[1:]:
                    if w_of(v) <= 1e-3: pick = v; swaps += 1; break
        ready.remove(pick); apply(g, sim, pick, chunk); out.append(pick)
        for w in g.succ[pick]:
            indeg[w] -= 1
            if indeg[w] == 0: ready.append(w)
    return out, swaps


def beam(g, W, D, keyf, chunk=256 * 1024):
    indeg = [len(p) for p in g.pred]; sim = S(g.ring, g.rate); seq = []; done = set()
    rd = lambda ind, dn: [v for v in range(g.N) if ind[v] == 0 and v not in dn]
    while len(seq) < g.N:
        cand = rd(indeg, done)
        if len(cand) == 1: v = cand[0]
        else:
            paths = [((0.0, 0.0), (), None, indeg, done, sim)]
            for _ in range(D):
                nxt = []
                for (sc, ks, first, ind, dn, sm) in paths:
                    c2 = rd(ind, dn)
                    if not c2: nxt.append((sc, ks, first, ind, dn, sm)); continue
                    for u in c2:
                        s2 = sm.copy(); w0 = s2.wait; apply(g, s2, u, chunk)
                        i2 = list(ind)
                        for w in g.succ[u]: i2[w] -= 1
                        nxt.append(((sc[0] + s2.wait - w0, s2.tc), ks + (keyf(u),), u if first is None else first, i2, dn | {u}, s2))
                nxt.sort(key=lambda p: (round(p[0][0], 6), round(p[0][1], 6), p[1]))
                paths = nxt[:W]
            v = paths[0][2]
        apply(g, sim, v, chunk); seq.append(v); done.add(v)
        for w in g.succ[v]: indeg[w] -= 1
    return seq


def check_topo(g, seq):
    pos = {v: k for k, v in enumerate(seq)}
    return len(pos) == g.N and all(pos[a] < pos[b] for a in range(g.N) for b in g.succ[a])


# ---------------------------------------------------------------- Q-split variant (IN PRINCIPLE)
def qsplit(cell, mode, level=1, ovh=True):
    """IN-PRINCIPLE variants of every GDN layer. level 1: Q split off (NX_kv, Q; CONV_kv, CONV_q; PREP_kv, PREP_q; UPDATE, READOUT).
    level 2: Q / K / V / gates (alpha + beta) / z separate projections, conv per projection (ssm_conv is depthwise: kernel {d_conv, conv_dim},
    one row per channel), PREP_q / PREP_k / PREP_g, and the delta rule in stages (ggml reference / md_gdn_step):
      DECAY  S *= exp(g)               needs PREP_g, the state rows (carries the state bytes)   3 vector ops / element (load, mul, store)
      U      u = S^T k                 needs K (PREP_k), DECAY                                    3 (load, mul, add)
      E      e = beta (v - u)          needs V (CONV_v), PREP_g (beta), U                         O(S) per row: 0.1
      RANK1  S += k e^T                needs PREP_k, E                                           4 (load, mul, add, store)
      READOUT o = S^T q                needs PREP_q, RANK1                                        3 (load, mul, add)
    per-element counts against the fused kernel's 11 (pass 1: 5, pass 2: 6): stage time = c_GDN x count / 11 (total 13.1 / 11).
    mode 'hold': the state records stay in the ring from the first state stage until READOUT; 'own': released at the first stage (own VTCM buffer)."""
    m = cell.m; g0 = from_cell(cell); g = Graph(); T = m.tens
    cm = O.CMODEL[cell.chip]
    gemv_c = lambda nm, b: cm['mib'][nm] * b / 2 ** 20
    node_of_op = cell.node_of
    gdn = [x for x in range(len(m.ops)) if m.name(x) == 'HTP_OP_GATED_DELTA_NET']
    has = lambda v, nm: any(m.name(y) == nm for y in cell.nodes[v])
    layers = []
    for x in gdn:
        o = m.ops[x]; vG = node_of_op[x]
        vP = [p for p in cell.npred[vG] if has(p, 'HTP_OP_MD_GDNPREP')][0]
        vC = ([p for p in cell.npred[vP] if has(p, 'HTP_OP_MD_CONVSTEP')] or [p for p in cell.npred[vG] if has(p, 'HTP_OP_MD_CONVSTEP')])[0]
        vN = [p for p in cell.npred[vC] if has(p, 'HTP_OP_MUL_MAT_NX')][0]
        q = T[o['src'][0]]; v_ = T[o['src'][2]]
        key_dim = q['ne'][0] * q['ne'][1]; value_dim = v_['ne'][0] * v_['ne'][1]; conv_dim = 2 * key_dim + value_dim
        nxop = [y for y in cell.nodes[vN] if m.name(y) == 'HTP_OP_MUL_MAT_NX'][0]
        ws = {re.sub(r'^blk\.\d+\.', '', T[t]['name']).replace('.weight', ''): T[t]['size'] for t in m.ops[nxop]['src'] if t >= 0 and (T[t]['flags'] & O.T_WEIGHT)}
        wq = ws['attn_qkv']
        assert [T[t]['ne'][1] for t in m.ops[nxop]['src'] if t >= 0 and 'attn_qkv' in T[t]['name']][0] == conv_dim
        layers.append(dict(G=vG, P=vP, C=vC, N=vN, key_dim=key_dim, value_dim=value_dim, conv_dim=conv_dim, ws=ws,
                           qbytes=wq * key_dim / conv_dim, kbytes=wq * key_dim / conv_dim, vbytes=wq * value_dim / conv_dim))
    special = {}
    for L in layers:
        for k in ('G', 'P', 'C', 'N'): special[L[k]] = L
    newid = {}
    for v in range(g0.N):
        if v not in special: newid[v] = dict(ins=[None], ext=None)
    gid = {}
    for v in range(g0.N):
        if v not in special: gid[v] = g.add(*g0.U[v], g0.key[v], g0.name[v], g0.ops[v]); newid[v] = dict(ins=[gid[v]], ext=gid[v])
    for L in layers:
        bN, cN = g0.U[L['N']]; bC, cC = g0.U[L['C']]; bP, cP = g0.U[L['P']]; bG, cG = g0.U[L['G']]
        kN, kC, kP, kG = g0.key[L['N']], g0.key[L['C']], g0.key[L['P']], g0.key[L['G']]
        cd = L['conv_dim']
        J = {}
        if level == 1:
            fq = L['key_dim'] / cd
            J['NX_kv'] = g.add(bN - L['qbytes'], cN - gemv_c('HTP_OP_MUL_MAT_NX', L['qbytes']), kN + ('kv',), 'NX_kv', g0.ops[L['N']])
            J['Q'] = g.add(L['qbytes'], gemv_c('HTP_OP_MUL_MAT_NX', L['qbytes']), kN + ('q',), 'Q')   # same GEMV kernel family: the stacked op's rate
            J['CONV_kv'] = g.add(bC * (1 - fq), cC * (1 - fq), kC + ('kv',), 'CONV_kv', g0.ops[L['C']])
            J['CONV_q'] = g.add(bC * fq, cC * fq, kC + ('q',), 'CONV_q')
            J['PREP_kv'] = g.add(bP, cP * 2 / 3, kP + ('kv',), 'PREP_kv', g0.ops[L['P']])
            J['PREP_q'] = g.add(0, cP / 3, kP + ('q',), 'PREP_q')
            fu, fr = (9 / 11, 3 / 11) if ovh else (9 / 12, 3 / 12)   # ovh False: the stage times rescaled to sum to the fused time
            J['UPDATE'] = g.add(bG, cG * fu, kG + ('up',), 'UPDATE', g0.ops[L['G']])
            J['READOUT'] = g.add(0, cG * fr, kG + ('ro',), 'READOUT')
            if mode == 'hold': g.hold[J['UPDATE']] = J['READOUT']
            L['state_bytes'] = bG
            for a_, b_ in (('NX_kv', 'CONV_kv'), ('Q', 'CONV_q'), ('CONV_kv', 'PREP_kv'), ('CONV_q', 'PREP_q'), ('PREP_kv', 'UPDATE'), ('NX_kv', 'PREP_kv'),
                           ('NX_kv', 'UPDATE'), ('CONV_kv', 'UPDATE'), ('UPDATE', 'READOUT'), ('PREP_q', 'READOUT')):
                g.edge(J[a_], J[b_])
            nx_ext = J['NX_kv']; projs = [J['NX_kv'], J['Q']]; first_state = [J['UPDATE']]
        else:
            fq = L['key_dim'] / cd; fv = L['value_dim'] / cd
            gate_b = sum(b for k, b in L['ws'].items() if k in ('ssm_alpha', 'ssm_beta'))
            z_b = L['ws'].get('attn_gate', 0)
            rate_nx = lambda b: gemv_c('HTP_OP_MUL_MAT_NX', b)
            for nm, b in (('Q', L['qbytes']), ('K', L['kbytes']), ('V', L['vbytes']), ('GATES', gate_b)):
                J[nm] = g.add(b, rate_nx(b), kN + (nm,), nm)
            if z_b: J['Z'] = g.add(z_b, rate_nx(z_b), kN + ('Z',), 'Z')
            rest = bN - sum(g.U[J[k]][0] for k in J)
            if rest > 0: g.U[J['GATES']] = (g.U[J['GATES']][0] + rest, g.U[J['GATES']][1] + rate_nx(rest))   # static rows (norm gamma) with the gates
            J['CONV_q'] = g.add(bC * fq, cC * fq, kC + ('q',), 'CONV_q'); J['CONV_k'] = g.add(bC * fq, cC * fq, kC + ('k',), 'CONV_k')
            J['CONV_v'] = g.add(bC * fv, cC * fv, kC + ('v',), 'CONV_v')
            J['PREP_q'] = g.add(0, cP / 3, kP + ('q',), 'PREP_q'); J['PREP_k'] = g.add(0, cP / 3, kP + ('k',), 'PREP_k')
            J['PREP_g'] = g.add(bP, cP / 3, kP + ('g',), 'PREP_g')
            u = cG / 11 if ovh else cG / 13.1
            J['DECAY'] = g.add(bG, 3 * u, kG + ('1d',), 'DECAY'); J['U'] = g.add(0, 3 * u, kG + ('2u',), 'U')
            J['E'] = g.add(0, 0.1 * u, kG + ('3e',), 'E'); J['RANK1'] = g.add(0, 4 * u, kG + ('4r',), 'RANK1')
            J['READOUT'] = g.add(0, 3 * u, kG + ('5o',), 'READOUT')
            if mode == 'hold': g.hold[J['DECAY']] = J['READOUT']
            L['state_bytes'] = bG
            for a_, b_ in (('Q', 'CONV_q'), ('K', 'CONV_k'), ('V', 'CONV_v'), ('CONV_q', 'PREP_q'), ('CONV_k', 'PREP_k'), ('GATES', 'PREP_g'),
                           ('PREP_g', 'DECAY'), ('DECAY', 'U'), ('PREP_k', 'U'), ('U', 'E'), ('CONV_v', 'E'), ('PREP_g', 'E'), ('E', 'RANK1'),
                           ('PREP_k', 'RANK1'), ('RANK1', 'READOUT'), ('PREP_q', 'READOUT')):
                g.edge(J[a_], J[b_])
            nx_ext = J.get('Z', J['GATES']); projs = [J[k] for k in ('Q', 'K', 'V', 'GATES', 'Z') if k in J]; first_state = [J['DECAY']]
        L['new'] = J
        newid[L['N']] = dict(ins=projs, ext=nx_ext)
        newid[L['C']] = dict(ins=[J[k] for k in J if k.startswith('CONV')], ext=[J[k] for k in J if k.startswith('CONV')])   # a non-dataflow successor (kept WAR / WAW): after every part
        newid[L['P']] = dict(ins=[J[k] for k in J if k.startswith('PREP')], ext=[J[k] for k in J if k.startswith('PREP')])
        newid[L['G']] = dict(ins=first_state, ext=J['READOUT'])
    inner = set()
    for L in layers:
        ids = (L['N'], L['C'], L['P'], L['G'])
        inner |= {(a_, b_) for a_ in ids for b_ in ids}
    for a_ in range(g0.N):
        for b_ in g0.succ[a_]:
            if (a_, b_) in inner: continue
            src = newid[a_]['ext']
            for x in (src if isinstance(src, list) else [src]):
                for y in newid[b_]['ins']: g.edge(x, y)
    g.ring = cell.ring; g.rate = cell.rate; g.B = cell.B
    if mode == 'own': g.ring = cell.ring - max(L['state_bytes'] for L in layers)   # the updated state needs its own VTCM buffer: taken from the ring
    assert abs(sum(u_[0] for u_ in g.U) - cell.B) < 1, 'bytes not conserved'
    g.layers = layers
    return g


# ---------------------------------------------------------------- per-model classification of op kinds
def classify(g):
    agg = collections.defaultdict(list)
    for v in range(g.N):
        a, b = ab(g, v); agg[g.name[v]].append((a, b))
    rows = []
    for k, L in agg.items():
        a = sum(x[0] for x in L) / len(L); b = sum(x[1] for x in L) / len(L)
        rows.append(dict(kind=k, n=len(L), a_us=a, b_us=b, surplus_us=a - b, cls='slow' if a < b else 'fast'))
    rows.sort(key=lambda r: -r['n'] * max(r['a_us'], r['b_us']))
    return rows


def layer_view(g, seq, L):
    """the chosen order inside one GDN layer, with a, b per job (for drawing)"""
    ids = set(L['new'].values())
    # include the neighbours between the first and last of these
    pos = {v: k for k, v in enumerate(seq)}
    lo = min(pos[v] for v in ids); hi = max(pos[v] for v in ids)
    lo = max(0, lo - 1); hi = min(len(seq) - 1, hi + 3)
    return [dict(job=g.name[v], a_us=round(ab(g, v)[0], 1), b_us=round(ab(g, v)[1], 1)) for v in seq[lo:hi + 1]]


def run(path, chip, ring, do_q):
    m = O.M(path); cell = O.Cell(m, chip, ring); g = from_cell(cell)
    res = dict(path=path, chip=chip, B=cell.B, ring=cell.ring)
    llama_nodes = []
    seen = set()
    for x in range(cell.g.n):
        v = cell.node_of[x]
        if v not in seen: seen.add(v); llama_nodes.append(v)

    def evals(G, tag, extra_orders=()):
        out = {}
        J, sw = rule_j(G); assert check_topo(G, J); out['J'] = dict(steady(G, J), swaps=sw); out['J']['_seq'] = J
        J0, _ = rule_j(G, check=False); out['J_nocheck'] = steady(G, J0); out['J_nocheck']['_seq'] = J0
        for W, D in ((1, 1), (4, 2)):
            s = beam(G, W, D, lambda v: G.key[v]); out['beam_ct_W%dD%d' % (W, D)] = steady(G, s); out['beam_ct_W%dD%d' % (W, D)]['_seq'] = s
            s = beam(G, W, D, lambda v: jkey(G, v)); out['J2_W%dD%d' % (W, D)] = steady(G, s); out['J2_W%dD%d' % (W, D)]['_seq'] = s
        for name, s in extra_orders: out[name] = steady(G, s); out[name]['_seq'] = s
        return out
    E = evals(g, 'op', [('llama', llama_nodes)])
    res['op'] = {k: {kk: vv for kk, vv in v.items() if kk != '_seq'} for k, v in E.items()}
    res['op_same_as_llama'] = {k: v['_seq'] == llama_nodes for k, v in E.items()}
    res['classes'] = classify(g)
    gdn_layers = [x for x in range(len(m.ops)) if m.name(x) == 'HTP_OP_GATED_DELTA_NET']
    if gdn_layers:
        x = gdn_layers[0]; vG = cell.node_of[x]
        Lv = dict(G=vG, P=list(cell.npred[vG])[0], C=vG, N=vG)
        ids = {vG} | set(cell.npred[vG])
        for k in ('J', 'beam_ct_W4D2', 'llama'):
            seq = E[k]['_seq']; pos = {v: i for i, v in enumerate(seq)}
            lo = max(0, min(pos[v] for v in ids) - 3); hi = min(len(seq) - 1, max(pos[v] for v in ids) + 3)
            res.setdefault('gdn_layer_order', {})[k] = [dict(job=g.name[v], a_us=round(ab(g, v)[0], 1), b_us=round(ab(g, v)[1], 1)) for v in seq[lo:hi + 1]]
    if do_q and gdn_layers:
        res['qsplit'] = {}
        for level in (1, 2):
            for mode in ('own', 'own_free', 'hold'):
                for ovh in (True, False):
                    G = qsplit(cell, mode, level, ovh)
                    E2 = evals(G, mode)
                    key = 'L%d_%s_%s' % (level, mode, 'ovh' if ovh else 'noovh')
                    res['qsplit'][key] = {k: {kk: vv for kk, vv in v.items() if kk != '_seq'} for k, v in E2.items()}
                    L = G.layers[0]
                    res['qsplit'][key]['layer0'] = {k: layer_view(G, E2[k]['_seq'], L) for k in ('J', 'beam_ct_W4D2', 'beam_ct_W1D1')}
                    res['qsplit'][key]['dims'] = dict(key_dim=L['key_dim'], value_dim=L['value_dim'], conv_dim=L['conv_dim'], q_bytes=L['qbytes'],
                                                      state_bytes=L['state_bytes'], ring=G.ring)
    return res


# split-worker mode (IN PRINCIPLE, second concurrent variant)
# One pool of N HVX workers (decode plans: threads.n = 6 on v79, 4 on v75, the stream agent on its own thread: threads.agent 'dedicated';
# arm N - 1 for a thread kept for scheduling). Today every op runs alone on w0 workers (main.c: one execute_op at a time, work_queue_run
# fork / join): GEMV tile rows, GDN state rows (MIN(n_threads, heads x NS)), MD_CONVSTEP, norms, ROPE over n_threads; MD_GDNPREP / GNORM /
# GATEMUL / ROWNORM over MIN(n_threads, 4). The ledger c was measured at w0. With w workers a job takes c x ((1 - p) + p x w0 / w) (Amdahl;
# p = parallel fraction, INFERRED: 0.95 GEMV / state stages / FA, 0.9 conv, 0.8 the short row ops), w <= w0.
# Allocation rule: a FAST job (a >= b) gets only the workers it needs to keep up with the stream (smallest w with c(w) <= a) when another
# independent SLOW job is ready (every predecessor placed and finished by the first half of the fast job's run, t0 + a / 2); the rest of the pool
# stays for that slow job.
# With no such slow job the fast job takes the whole pool (as today). A slow job takes min(w0, free workers) (>= 1). Workers are fixed per job
# for its lifetime (no re-allocation when a partner ends: INFERRED simplification). A job starts no earlier than the previous job of the
# sequence (start order = transfer order, single FIFO stream as in --concurrent) and when enough workers are free.
# HVX-HVX sensitivity: a job's work runs at 1 / h while another job overlaps it (h = 1.0 / 1.1 / 1.25), iterated to a fixed point.
def wpar(g, v):
    n = g.name[v]
    if 'MUL_MAT' in n or n in HMX_NAMES or n in ('DECAY', 'U', 'E', 'RANK1', 'READOUT', 'UPDATE') or 'GATED_DELTA_NET' in n or 'FLASH' in n: return 0.95, None
    if 'CONV' in n: return 0.9, None
    if n.startswith('PREP') or 'GDNPREP' in n or 'GNORM' in n or 'GATEMUL' in n or 'ROWNORM' in n: return 0.8, 4
    return 0.8, None


class SP:
    __slots__ = ('ts', 'ring', 'occ', 'R', 'rate', 'wait', 'occmax', 'fin', 'run', 'barrier', 'stepmax', 'last_start', 'N', 'N0', 'h', 'ov', 'lend_t', 'fast_t')

    def __init__(self, R, rate, N, N0, h=1.0, ov=None):
        self.ts = 0.0; self.ring = collections.deque(); self.occ = 0.0; self.R = R; self.rate = rate / 1e6; self.wait = 0.0; self.occmax = 0.0
        self.fin = {}; self.run = []; self.barrier = 0.0; self.stepmax = 0.0; self.last_start = 0.0; self.N = N; self.N0 = N0; self.h = h; self.ov = ov or {}
        self.lend_t = 0.0; self.fast_t = 0.0

    def copy(self):
        s = SP.__new__(SP)
        for k in SP.__slots__: setattr(s, k, getattr(self, k))
        s.ring = collections.deque([list(e) for e in self.ring]); s.fin = dict(self.fin); s.run = list(self.run)
        return s

    def free_at(self, t):
        return self.N - sum(w for (a, b, w) in self.run if a <= t < b)


def ctime(g, v, w, N0):
    p, cap = wpar(g, v); w0 = min(N0, cap) if cap else N0
    return g.U[v][1] * ((1 - p) + p * w0 / min(w, w0))


def sapply(g, s, v, chunk, placed, rec=None, key_step=0):
    b, c = g.U[v]; a = b / s.rate
    t0 = max([s.barrier, s.last_start] + [s.fin[p] for p in g.pred[v] if p in s.fin])
    fast = b > 0 and a >= ctime(g, v, s.N, s.N0)
    lend = False
    if fast:
        # an independent slow job ready at t0 (all predecessors placed and finished by t0)?
        for u in range(g.N):
            if u in placed or u == v or any(p not in placed for p in g.pred[u]): continue
            if max([s.barrier] + [s.fin[p] for p in g.pred[u]]) > t0 + 0.5 * a: continue   # it can use the lent workers during the first half of v's run
            bu, cu = g.U[u]
            if bu / s.rate < ctime(g, u, s.N, s.N0): lend = True; break
    if fast and lend:
        need = next((w for w in range(1, s.N + 1) if ctime(g, v, w, s.N0) <= a), s.N)
        lend = need < s.N   # nothing to lend when the fast job needs the whole pool to keep up
    elif fast:
        need = s.N
    else:
        need = 1
    cands = sorted({t0} | {e for (st, e, w) in s.run if e > t0})
    t = next((x for x in cands if s.free_at(x) >= need), max([t0] + [e for (st, e, w) in s.run]))
    w = need if fast else min(min(s.N0, wpar(g, v)[1] or s.N0), s.free_at(t))
    w = max(1, min(w, s.free_at(t)))
    cw = ctime(g, v, w, s.N0)
    hfac = s.h; ovl = s.ov.get((key_step, v), ())
    adv = (lambda t_, d: _advance(t_, d, ovl, hfac)) if (hfac != 1.0 and ovl) else (lambda t_, d: t_ + d)
    if rec is not None: rec.update(v=v, name=g.name[v], b=b, c=c, a_us=a, res='hvx', workers=None, lend=lend, stalls=[], ev=[])
    if b <= 0:
        t1 = adv(t, cw)
        if rec is not None: rec.update(s0=None, s1=None, c0=t, c1=t1)
    else:
        n = max(1, -(-int(b) // chunk)); sb = b / n; sc = cw / n; ring = s.ring; tt = t; first = None
        if rec is not None: rec['s0'] = s.ts
        for _ in range(n):
            tb = s.ts
            while ring and ring[0][0] <= s.ts: s.occ -= ring.popleft()[1]
            while s.occ + sb > s.R and ring:
                rt, rb = ring.popleft(); s.occ -= rb
                if rt > s.ts: s.wait += rt - s.ts; s.ts = rt
            if rec is not None and s.ts > tb: rec['stalls'].append((tb, s.ts))
            st0 = s.ts; arr = s.ts + sb / s.rate; s.ts = arr
            if s.occ + sb > s.occmax: s.occmax = s.occ + sb
            cs = max(tt, arr)
            if first is None: first = cs
            tt = adv(cs, sc)
            ring.append([tt, sb]); s.occ += sb
            if rec is not None: rec['ev'].append((st0, arr, tt, sb))
        t1 = tt
        if rec is not None: rec.update(s1=s.ts, c0=first if first is not None else t, c1=t1)
    s.run = [x for x in s.run if x[1] > t] + [(t, t1, w)]
    s.fin[v] = t1; s.stepmax = max(s.stepmax, t1); s.last_start = t
    if fast: s.fast_t += t1 - t; s.lend_t += (t1 - t) if lend else 0.0
    if rec is not None: rec['workers'] = [[t, t1, w]]
    return t, t1


def ssteady(g, order, N, N0, h=1.0, chunk=O.CHUNK, passes=6, want_trace=False):
    ov = {}; last = None
    for it in range(passes):
        s = SP(g.ring, g.rate, N, N0, h, ov); ends = []; iv = {}; recs = None
        for k in range(3):
            s.barrier = s.stepmax; s.fin = {}; placed = set(); recs = [] if want_trace else None
            s.lend_t = s.fast_t = 0.0
            for v in order:
                rec = {} if want_trace else None
                a_, b_ = sapply(g, s, v, chunk, placed, rec, k); placed.add(v); iv[(k, v)] = (a_, b_)
                if want_trace: recs.append(rec)
            ends.append(s.stepmax)
        bound = g.B / s.rate; P = ends[-1] - ends[-2]
        res = dict(stall_us=P - bound, occmax=s.occmax, period_us=P, step_end=ends[-1], lend_frac=(s.lend_t / s.fast_t if s.fast_t else 0.0))
        if h == 1.0 or (last is not None and abs(P - last) < 0.01): break
        last = P
        # overlap sets for the next pass: per job, the merged intervals of the other jobs of its step that intersect it
        by_step = collections.defaultdict(list)
        for (k, v), x in iv.items(): by_step[k].append((x[0], x[1], v))
        ov = {}
        for k, L in by_step.items():
            L.sort()
            for (a0, b0, v) in L:
                ov[(k, v)] = _merge([(max(a0, a1), min(b0, b1)) for (a1, b1, u) in L if u != v and a1 < b0 and b1 > a0])
    res['passes'] = it + 1
    if want_trace: res['trace'] = recs
    return res


def sbeam(g, W, D, N, N0, chunk=256 * 1024):
    indeg = [len(p) for p in g.pred]; seq = []; done = set(); s = SP(g.ring, g.rate, N, N0)
    rd = lambda ind, dn: [v for v in range(g.N) if ind[v] == 0 and v not in dn]
    while len(seq) < g.N:
        cand = rd(indeg, done)
        if len(cand) == 1: v = cand[0]
        else:
            paths = [((0.0, 0.0), (), None, indeg, done, s)]
            for _ in range(D):
                nxt = []
                for (sc, ks, first, ind, dn, sm) in paths:
                    c2 = rd(ind, dn)
                    if not c2: nxt.append((sc, ks, first, ind, dn, sm)); continue
                    for u in c2:
                        s2 = sm.copy(); w0 = s2.wait; sapply(g, s2, u, chunk, dn)
                        i2 = list(ind)
                        for w in g.succ[u]: i2[w] -= 1
                        nxt.append(((sc[0] + s2.wait - w0, s2.stepmax), ks + (g.key[u],), u if first is None else first, i2, dn | {u}, s2))
                nxt.sort(key=lambda p: (round(p[0][0], 6), round(p[0][1], 6), p[1]))
                paths = nxt[:W]
            v = paths[0][2]
        sapply(g, s, v, chunk, done); seq.append(v); done.add(v)
        for w in g.succ[v]: indeg[w] -= 1
    return seq


def run_split(path, chip, ring=None, levels=(0, 2), traces=False):
    m = O.M(path); cell = O.Cell(m, chip, ring)
    N0 = 6 if chip == 'v79' else 4
    out = dict(path=path, chip=chip, N0=N0)
    has_gdn = any(m.name(x) == 'HTP_OP_GATED_DELTA_NET' for x in range(len(m.ops)))
    tr_out = {}
    for level in levels:
        if level and not has_gdn: continue
        G = qsplit(cell, 'own', level, False) if level else from_cell(cell)
        if level: ids = set(G.layers[1]['new'].values())
        else:
            # one transformer layer: the jobs between the 2nd and 3rd attention / GDN norm (by op index) -> use the jobs of ops of the 2nd layer
            gd = [v for v in range(G.N) if 'GATED_DELTA_NET' in G.name[v] or 'FLASH_ATTN_EXT' in G.name[v]]
            ids = set()
            if len(gd) > 2:
                lo_op = min(G.ops[gd[1]]) - 8; hi_op = min(G.ops[gd[2]]) - 8
                ids = {v for v in range(G.N) if G.ops[v] and lo_op <= min(G.ops[v]) < hi_op}
        R = {}
        seqb = beam(G, 4, 2, lambda v: G.key[v])
        R['seq_beam'] = steady(G, seqb)
        if level: R['seq_naive'] = steady(G, naive_order(G, seqb))
        for N in (N0, N0 - 1):
            sb = sbeam(G, 4, 2, N, N0)
            assert check_topo(G, sb)
            for h in (1.0, 1.1, 1.25):
                for tag, seq in (('split_beam', sb), ('split_seqbeam_order', seqb)) + ((('split_naive', naive_order(G, seqb)),) if level else ()):
                    r = ssteady(G, seq, N, N0, h, want_trace=True); trc = r.pop('trace')
                    pos = [i for i, x in enumerate(trc) if x['v'] in ids]
                    if pos:
                        r['layer_us'] = max(trc[i]['c1'] for i in pos) - min(trc[i]['c0'] for i in pos)
                        lo = min(pos); hi = max(pos)
                        r['layer_jobs'] = [(trc[i]['name'], trc[i]['workers'][0][2], round(trc[i]['c0'] - trc[lo]['c0'], 1), round(trc[i]['c1'] - trc[lo]['c0'], 1), trc[i]['lend']) for i in range(lo, hi + 1)]
                        pr = []
                        for i in pos:
                            for j in pos:
                                if i < j and min(trc[i]['c1'], trc[j]['c1']) - max(trc[i]['c0'], trc[j]['c0']) > 0.5:
                                    pr.append((trc[i]['name'], trc[i]['workers'][0][2], trc[j]['name'], trc[j]['workers'][0][2], round(min(trc[i]['c1'], trc[j]['c1']) - max(trc[i]['c0'], trc[j]['c0']), 1)))
                        r['overlaps'] = pr
                    else: lo = hi = 0
                    r.update(occ_metrics(trc, min(x['c0'] for x in trc), r['step_end']))
                    key = '%s_n%d_h%d' % (tag, N, int(round(h * 100)))
                    R[key] = r
                    if traces and level == 2 and tag == 'split_beam' and h == 1.0:
                        tr_out['split_n%d' % N] = dict(units=trc, stall_us=r['stall_us'], occmax=r['occmax'], dead=False, lo=lo, hi=hi)
        out['L%d' % level] = R
    return out, tr_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('manifest'); ap.add_argument('--chip'); ap.add_argument('--ring', type=float); ap.add_argument('--json'); ap.add_argument('--qsplit', action='store_true')
    ap.add_argument('--concurrent', action='store_true'); ap.add_argument('--split', action='store_true')
    a = ap.parse_args()
    if a.split:
        chip = a.chip or ('v79' if 'v79' in os.path.basename(a.manifest) else 'v75')
        r, _ = run_split(a.manifest, chip, a.ring)
        if a.json: json.dump(r, open(a.json, 'w'), indent=1)
        for L in ('L0', 'L2'):
            for k, v in r.get(L, {}).items():
                print(L, k, {kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk in ('stall_us', 'occmax', 'layer_us', 'mean_MiB', 'std_MiB', 'lend_frac', 'passes')})
        return
    if a.concurrent:
        chip = a.chip or ('v79' if 'v79' in os.path.basename(a.manifest) else 'v75')
        r, _ = run_conc(a.manifest, chip, a.ring); r.pop('_traces', None)
        if a.json: json.dump(r, open(a.json, 'w'), indent=1)
        for k, v in r.items():
            if isinstance(v, dict): print(k, {kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk in ('stall_us', 'occmax', 'layer_us', 'peak_MiB', 'mean_MiB', 'std_MiB', 'p95_MiB', 'passes')})
        return
    chip = a.chip or ('v79' if 'v79' in os.path.basename(a.manifest) else 'v75')
    r = run(a.manifest, chip, a.ring, a.qsplit)
    if a.json: json.dump(r, open(a.json, 'w'), indent=1)
    print(json.dumps({k: r[k] for k in ('op',)}, indent=1)[:3000])



# concurrent mode: two consumer resources
# R_hmx: GEMV-type jobs (every job whose name has MUL_MAT, and the split projections Q / K / V / Z / GATES); R_hvx: every other job.
# NOTE (MEASURED, OFD75 K lines): today's decode GEMVs are HVX kernels (kernel type HVX_QUANT_ROW / BLOCK, n_hmx 0); a GEMV on HMX in decode is
# itself in principle. Their consumer times are kept (the ledger's HVX values).
# Each resource runs one job at a time; a job starts when its predecessors have finished and its resource is free; jobs on different resources
# overlap. The stream stays single and FIFO; transfer order = the order in which the scheduler STARTS the jobs (its decision sequence; the
# step's bytes are requested in that order, chunk by chunk, each chunk consumed by its job after arrival). Ring space is reclaimed in FIFO order
# (a chunk released early behind an unreleased one waits for it).
# Contention: while R_hmx is busy, an R_hvx job's work proceeds at rate 1 / f (f = 1.0 / 1.5 / 2.0; -6 measured 1.5-2.2x for VTCM
# reads / writes under HMX). The final evaluation iterates: HMX busy intervals of pass k slow the HVX jobs of pass k + 1 (6 passes).
# A step barrier: no job of step s + 1 starts before every job of step s has finished (the next token needs the logits); the stream may run ahead.
HMX_NAMES = ('Q', 'K', 'V', 'Z', 'GATES', 'NX_kv')


SINGLE = [False]   # True: one consumer resource (the sequential model, for the layer-time reference)


def res_of(g, v):
    if SINGLE[0]: return 0
    n = g.name[v]
    return 0 if ('MUL_MAT' in n or n in HMX_NAMES) else 1   # 0 = hmx, 1 = hvx


def _advance(t, work, busy, f):
    """finish time of `work` us of HVX work started at t when it runs at 1/f inside the sorted disjoint intervals `busy`"""
    if f == 1.0 or not busy: return t + work
    import bisect
    k = bisect.bisect_right(busy, (t, INF)) - 1
    if k < 0: k = 0
    while work > 1e-12:
        while k < len(busy) and busy[k][1] <= t: k += 1
        if k >= len(busy): return t + work
        b0, b1 = busy[k]
        if t < b0:
            d = min(work, b0 - t); t += d; work -= d; continue
        d = min(work * f, b1 - t); t += d; work -= d / f
    return t


def _merge(iv):
    iv = sorted(iv); out = []
    for a, b in iv:
        if out and a <= out[-1][1]: out[-1][1] = max(out[-1][1], b)
        else: out.append([a, b])
    return [tuple(x) for x in out]


class CS:
    """concurrent flow-line state"""
    __slots__ = ('ts', 'ring', 'occ', 'R', 'rate', 'wait', 'occmax', 'free', 'fin', 'busy', 'barrier', 'stepmax', 'f')

    def __init__(self, R, rate, f, busy=()):
        self.ts = 0.0; self.ring = collections.deque(); self.occ = 0.0; self.R = R; self.rate = rate / 1e6; self.wait = 0.0; self.occmax = 0.0
        self.free = [0.0, 0.0]; self.fin = {}; self.busy = list(busy); self.barrier = 0.0; self.stepmax = 0.0; self.f = f

    def copy(self):
        s = CS.__new__(CS)
        s.ts = self.ts; s.ring = collections.deque([list(e) for e in self.ring]); s.occ = self.occ; s.R = self.R; s.rate = self.rate; s.wait = self.wait
        s.occmax = self.occmax; s.free = list(self.free); s.fin = dict(self.fin); s.busy = self.busy; s.barrier = self.barrier; s.stepmax = self.stepmax; s.f = self.f
        return s


def capply(g, s, v, chunk, rec=None, busy_out=None):
    b, c = g.U[v]; r = res_of(g, v)
    t0 = max([s.free[r], s.barrier] + [s.fin[p] for p in g.pred[v] if p in s.fin])
    f = s.f if r == 1 else 1.0
    if rec is not None: rec.update(v=v, name=g.name[v], b=b, c=c, a_us=b / s.rate, res='hmx' if r == 0 else 'hvx', stalls=[], ev=[])
    if b <= 0:
        t1 = _advance(t0, c, s.busy, f)
        if rec is not None: rec.update(s0=None, s1=None, c0=t0, c1=t1)
    else:
        n = max(1, -(-int(b) // chunk)); sb = b / n; sc = c / n; ring = s.ring; t = t0; first = None
        if rec is not None: rec['s0'] = s.ts
        for _ in range(n):
            tb = s.ts
            while ring and ring[0][0] <= s.ts: s.occ -= ring.popleft()[1]
            while s.occ + sb > s.R and ring:
                rt, rb = ring.popleft(); s.occ -= rb
                if rt > s.ts: s.wait += rt - s.ts; s.ts = rt
            if rec is not None and s.ts > tb: rec['stalls'].append((tb, s.ts))
            st0 = s.ts; a = s.ts + sb / s.rate; s.ts = a
            if s.occ + sb > s.occmax: s.occmax = s.occ + sb
            cs = max(t, a)
            if first is None: first = cs
            t = _advance(cs, sc, s.busy, f)
            e = [t, sb]; ring.append(e); s.occ += sb
            if rec is not None: rec['ev'].append((st0, a, t, sb))
        t1 = t
        if rec is not None: rec.update(s1=s.ts, c0=first if first is not None else t0, c1=t1)
    s.free[r] = t1; s.fin[v] = t1; s.stepmax = max(s.stepmax, t1)
    if r == 0 and busy_out is not None: busy_out.append((t0, t1))


def csteady(g, order, f, chunk=O.CHUNK, passes=6, want_trace=False):
    busy = []; last = None
    for it in range(passes):
        s = CS(g.ring, g.rate, f, _merge(busy)); ends = []; nb = []; w = []; recs = None
        for k in range(3):
            s.barrier = s.stepmax; s.fin = {}; w0 = s.wait; recs = [] if want_trace else None
            for v in order:
                rec = {} if want_trace else None
                capply(g, s, v, chunk, rec, nb)
                if want_trace: recs.append(rec)
            ends.append(s.stepmax); w.append(s.wait - w0)
        bound = g.B / s.rate; P = ends[-1] - ends[-2]
        res = dict(stall_us=P - bound, stall_pct=100 * (P - bound) / bound, ring_wait_us=w[-1], occmax=s.occmax, period_us=P, step_end=ends[-1])
        if last is not None and abs(res['period_us'] - last) < 0.01: break
        last = res['period_us']; busy = nb
    res['passes'] = it + 1
    if want_trace: res['trace'] = recs
    return res


def cbeam(g, W, D, f, chunk=256 * 1024):
    """beam (W, D) choosing the next job to START; score = (ring-full wait, completion time = latest finish so far); contention against the
    HMX jobs already placed (the final evaluation iterates)"""
    indeg = [len(p) for p in g.pred]; seq = []; done = set(); nb = []
    s = CS(g.ring, g.rate, f)
    rd = lambda ind, dn: [v for v in range(g.N) if ind[v] == 0 and v not in dn]
    while len(seq) < g.N:
        cand = rd(indeg, done)
        if len(cand) == 1: v = cand[0]
        else:
            paths = [((0.0, 0.0), (), None, indeg, done, s)]
            for _ in range(D):
                nxt = []
                for (sc, ks, first, ind, dn, sm) in paths:
                    c2 = rd(ind, dn)
                    if not c2: nxt.append((sc, ks, first, ind, dn, sm)); continue
                    for u in c2:
                        s2 = sm.copy(); s2.busy = _merge(nb); w0 = s2.wait; capply(g, s2, u, chunk)
                        i2 = list(ind)
                        for w in g.succ[u]: i2[w] -= 1
                        nxt.append(((sc[0] + s2.wait - w0, s2.stepmax), ks + (g.key[u],), u if first is None else first, i2, dn | {u}, s2))
                nxt.sort(key=lambda p: (round(p[0][0], 6), round(p[0][1], 6), p[1]))
                paths = nxt[:W]
            v = paths[0][2]
        s.busy = _merge(nb); capply(g, s, v, chunk, None, nb); seq.append(v); done.add(v)
        for w in g.succ[v]: indeg[w] -= 1
    return seq


NAIVE_RANK = ['Q', 'K', 'V', 'GATES', 'CONV_q', 'CONV_k', 'CONV_v', 'PREP_q', 'PREP_k', 'PREP_g', 'DECAY', 'U', 'E', 'RANK1', 'READOUT', 'Z']


def naive_order(g, base):
    """'s naive: inside every GDN layer the tier order NAIVE_RANK at the layer's positions of `base`"""
    seq = list(base)
    for L in g.layers:
        ids = set(L['new'].values()); pos = sorted(i for i, v in enumerate(seq) if v in ids)
        rk = lambda v: NAIVE_RANK.index(g.name[v]) if g.name[v] in NAIVE_RANK else len(NAIVE_RANK)
        for p, v in zip(pos, sorted(ids, key=lambda v: (rk(v), v))): seq[p] = v
    return seq


def occ_metrics(recs, t0, t1, dt=1.0):
    """ring occupancy over [t0, t1) from chunk events (reserved from stream start to release): peak and mean |slope| (MiB / us)"""
    import math
    n = int((t1 - t0) / dt) + 1; d = [0.0] * (n + 1)
    for r in recs:
        for (st0, a, rel, b) in r.get('ev', ()):
            i0 = max(0, int((st0 - t0) / dt)); i1 = min(n, int((rel - t0) / dt))
            if i1 <= 0 or i0 >= n: continue
            d[i0] += b; d[max(i0, i1)] -= b
    cur = 0.0; ser = []
    for x in d[:-1]: cur += x; ser.append(cur)
    if not ser: return dict(peak_MiB=0, mean_MiB=0, std_MiB=0, p95_MiB=0)
    pk = max(ser); mu = sum(ser) / len(ser); sd = (sum((x - mu) ** 2 for x in ser) / len(ser)) ** 0.5; p95 = sorted(ser)[int(0.95 * (len(ser) - 1))]
    # (mean |slope| is not reported: every byte enters and leaves the ring once, so it is ~2 B / T for any order)
    return dict(peak_MiB=pk / 2 ** 20, mean_MiB=mu / 2 ** 20, std_MiB=sd / 2 ** 20, p95_MiB=p95 / 2 ** 20)


def run_conc(path, chip, ring=None, mode='own', level=2, ovh=False):
    m = O.M(path); cell = O.Cell(m, chip, ring); G = qsplit(cell, mode, level, ovh)
    out = dict(path=path, chip=chip, mode=mode, level=level, ovh=ovh, ring=G.ring)
    seqb = beam(G, 4, 2, lambda v: G.key[v])
    out['seq_beam'] = steady(G, seqb)
    out['seq_naive'] = steady(G, naive_order(G, seqb))
    L1 = G.layers[1]['new']; ids = set(L1.values())
    SINGLE[0] = True
    for tag, seq in (('seq_beam', seqb), ('seq_naive', naive_order(G, seqb))):
        r = csteady(G, seq, 1.0, want_trace=True); tr = r.pop('trace')
        pos = [i for i, x in enumerate(tr) if x['v'] in ids]
        out[tag]['layer_us'] = max(tr[i]['c1'] for i in pos) - min(tr[i]['c0'] for i in pos)
        out[tag].update(occ_metrics(tr, min(x['c0'] for x in tr), r['step_end'])); out[tag]['stall_us_check'] = r['stall_us']
    SINGLE[0] = False
    for f in (1.0, 1.5, 2.0):
        for tag, seq in (('conc_beam', cbeam(G, 4, 2, f)), ('conc_naive', naive_order(G, seqb)), ('conc_seqbeam_order', seqb)):
            assert check_topo(G, seq)
            r = csteady(G, seq, f, want_trace=True); tr = r.pop('trace')
            pos = [i for i, x in enumerate(tr) if x['v'] in ids]; lo, hi = min(pos), max(pos)
            r['layer_us'] = max(tr[i]['c1'] for i in pos) - min(tr[i]['c0'] for i in pos)
            st0 = min(x['c0'] for x in tr); r.update(occ_metrics(tr, st0, r['step_end']))
            # pairs that overlap inside the layer (hmx job || hvx job)
            pr = []
            for i in pos:
                for j in pos:
                    a, b = tr[i], tr[j]
                    if a['res'] == 'hmx' and b['res'] == 'hvx' and min(a['c1'], b['c1']) - max(a['c0'], b['c0']) > 0.5:
                        pr.append((a['name'], b['name'], round(min(a['c1'], b['c1']) - max(a['c0'], b['c0']), 1)))
            r['overlaps_layer1'] = pr
            r['order_layer1'] = [(tr[i]['name'], tr[i]['res'], round(tr[i]['c0'] - tr[lo]['c0'], 1), round(tr[i]['c1'] - tr[lo]['c0'], 1)) for i in range(lo, hi + 1)]
            out['%s_f%d' % (tag, int(f * 10))] = r
            if tag != 'conc_seqbeam_order': out.setdefault('_traces', {})['%s_f%d' % (tag, int(f * 10))] = dict(units=tr, lo=lo, hi=hi, stall_us=r['stall_us'], occmax=r['occmax'])
    return out, G


if __name__ == '__main__':
    main()
