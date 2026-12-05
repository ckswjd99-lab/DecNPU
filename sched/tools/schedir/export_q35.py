""": DSP tables of the Qwen3.5 decode step extracted from the generated schedule (gen_q35.py).

The generator output is a trace of segments (Builder.boundary()): bodies and protocol groups. The synchronization of every segment is self-contained (knowledge is
forgotten at every boundary), so the program of a segment does not depend on what ran before it. The tables are therefore per segment TYPE and per thread:
  pre0 / pre      host_token (+ arm)                      post   resolve + host_read
  body_fresh      a body whose first P items are issued inline (first step, rerun after a drop)      body_ahead  a body whose first P items were issued by the tail of the previous body
  body_*_last     the same without the tail (no next step)      drop_early / drop_late   drop + bulk release of the agent-ahead items
A segment type is exported once; the exporter asserts that every occurrence in the three traces (hits only, early miss, late miss) normalizes to the same program, which is the
statement that the programs are valid after every predecessor.
Normalization: state / H / I / L regions carry a slot selector (V: slot = ver & 1, V1: slot = (ver + 1) & 1), the K/V row written by SET_ROWS a position selector (row = n_past + ver),
control cells lose their instance number, counter ranks are relative to the number of signals (DMAs) of that counter (chain) issued by the segments before the segment: the
interpreter adds its own running base, which advances by the per-type totals T.
Instructions (op, a, b, c): WAIT_SW ctr rank | WAIT_J ctr rank (fork/join or message edge realized by the runtime) | WAIT_HW chain ordinal | SIGNAL ctr | SIGNAL_J ctr |
DMA dma_id | OP op_id | FLUSH range_id | INVAL range_id | END. The op table carries class and reads / writes (for the host emulation and for the checker of the DSP port);
the DSP executes OP by class (kernel call, or the new classes DRAIN, RELEASE, ARM, RESOLVE, TOKEN, READ).
usage: export_q35.py PLAN OUT.h [layers] (header + OUT.json sidecar)"""
import plan_threads as PT
import sys, os, re, json, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_q35 import gen_q35

VER_FAM = re.compile(r'^(S|CS)(\d+)\.([01])$')
IO_FAM = re.compile(r'^([HIL])([01])$')
OPC = dict(END=0, WAIT_SW=1, WAIT_J=2, WAIT_HW=3, SIGNAL=4, SIGNAL_J=5, DMA=6, OP=7, FLUSH=8, INVAL=9)
OPCLASS = ['gemv', 'gdn', 'conv', 'conv_drain', 'wb_drain', 'kvwait', 'fa', 'main_op', 'dsp_begin', 'dsp_end', 'agent_start', 'drop', 'release', 'token', 'arm', 'resolve', 'read']


def op_class(name):
    n = name.split('!')[0]
    for pre, c in (('gemv ', 'gemv'), ('gdn ', 'gdn'), ('conv ', 'conv'), ('cs_drain', 'conv_drain'), ('wb_drain', 'wb_drain'), ('kvwait', 'kvwait'), ('fa ', 'fa'),
                   ('dsp_begin', 'dsp_begin'), ('dsp_end', 'dsp_end'), ('agent_start', 'agent_start'), ('drop_release', 'release'), ('drop', 'drop'),
                   ('host_token', 'token'), ('arm', 'arm'), ('resolve', 'resolve'), ('host_read', 'read')):
        if n.startswith(pre):
            return c
    return 'main_op'


def norm_name(name):
    n = name.split('!')[0]
    if re.match(r'^(host_token|arm|drop_release|drop|resolve|host_read) \d+$', n):
        n = n.rsplit(' ', 1)[0]
    return n


class Ctx:
    def __init__(self, s):
        self.s = s
        self.kvrow = s.meta['kvrow']; self.n_past = s.meta['n_past']

    def rng(self, r, step, dma=False):
        rg, off, size = r
        p = self.n_past + step
        kv = self.kvrow
        nblk = self.s.meta['n_kv'] // 64
        blkb = 64 * kv
        clamp = lambda b: min(max(p - 64 * b, 0), 64) * kv
        if dma and (rg.startswith('Kc') or rg.startswith('Vc')) and off % blkb == 0 and size == clamp(off // blkb):
            return (rg, 'FIX', off, kv, 3)                               # K/V block DMA: the rows of block b below p
        if dma and rg == 'fakv' and off % blkb == 0 and size == clamp((off // blkb) % nblk):
            return (rg, 'FIX', off, kv, 4)
        if not dma and rg == 'fakv' and off in (0, nblk * blkb) and size == p * kv:
            return (rg, 'FIX', off, kv, 2)                               # prefix of the cached rows below p
        m = VER_FAM.match(rg)
        if m:
            sel = 'V' if int(m.group(3)) == step % 2 else 'V1'
            if (int(m.group(3)) == step % 2) == (int(m.group(3)) == (step + 1) % 2):
                raise AssertionError('slot selector ambiguous')
            return (m.group(1) + m.group(2), sel, off, size, 0)
        m = IO_FAM.match(rg)
        if m:
            return (m.group(1), 'V' if int(m.group(2)) == step % 2 else 'V1', off, size, 0)
        if rg.startswith('ctl_'):
            return (rg.rstrip('0123456789'), 'FIX', off, size, 0)
        if (rg.startswith('Kc') or rg.startswith('Vc')) and size == self.kvrow and off == (self.n_past + step) * self.kvrow:
            return (rg, 'FIX', 0, size, 1)
        return (rg, 'FIX', off, size, 0)


def seg_table(s):
    """seg id -> dict(step, threads {t: [action ids]}, kind info); counter bases per seg"""
    acts = s.actions
    segs = collections.OrderedDict()
    for t, ids in s.threads.items():
        for i in ids:
            a = acts[i]
            sg = segs.setdefault(a.seg, dict(step=a.step, threads=collections.defaultdict(list)))
            sg['threads'][t].append(i)
    # signals / dma completions per counter before each seg
    sig_seg = collections.defaultdict(list)
    for t, ids in s.threads.items():
        for i in ids:
            a = acts[i]
            if a.kind == 'signal':
                sig_seg[a.tok].append(a.seg)
            elif a.kind == 'dma':
                sig_seg['hw:' + t].append(a.seg)
    return segs, sig_seg


def classify(s, sg):
    acts = s.actions
    ops = [acts[i] for ids in sg['threads'].values() for i in ids if acts[i].kind == 'op']
    names = {norm_name(a.name) for a in ops}
    if 'dsp_begin' in names:
        role = [a.role for a in ops if a.name == 'dsp_begin'][0]
        agent_dmas = [acts[i] for i in sg['threads'].get('agent', []) if acts[i].kind == 'dma']
        fresh = any(re.search(r'#0\|', a.name) and a.role != 'ahead' for a in agent_dmas)
        last = not any(a.role == 'ahead' for a in agent_dmas)
        return 'body_%s%s' % ('fresh' if fresh else 'ahead', '_last' if last else ''), role
    if names == {'static_preload'}:
        return 'preload', ''                             # (stream.static resident): the one-time fill of region sres before the first step; the DSP does it at the fresh stream start (q_begin)
    if 'resolve' in names:
        return ('post0' if sg['step'] == 0 else 'post'), ''
    if 'host_read' in names:
        return 'post', ''                                # plain mode: the host's completion read
    if 'drop' in names:
        return 'drop', ''
    if 'host_token' in names:
        return ('pre0' if 'arm' not in names and sg['step'] == 0 else 'pre'), ''
    raise AssertionError('unclassified segment %s' % sorted(names))


def program(s, ctx, sg, sig_seg, segid, intern):
    acts = s.actions; step = sg['step']
    base = {k: sum(1 for x in v if x < segid) for k, v in sig_seg.items()}
    prog = {}
    T = collections.Counter()
    for t, ids in sg['threads'].items():
        ins = []
        for i in ids:
            a = acts[i]
            if a.kind == 'wait':
                kind = 'WAIT_HW' if a.tok.startswith('hw:') else ('WAIT_J' if a.tok.startswith('j:') else 'WAIT_SW')
                ins.append((kind, a.tok, a.need - base.get(a.tok, 0)))
            elif a.kind == 'signal':
                ins.append(('SIGNAL_J' if a.tok.startswith('j:') else 'SIGNAL', a.tok)); T[a.tok] += 1
            elif a.kind in ('flush', 'inval'):
                ins.append((a.kind.upper(), ctx.rng(a.reads[0], step)))
            elif a.kind == 'dma':
                ins.append(('DMA', (t, norm_name(a.name), ctx.rng(a.reads[0], step, True), ctx.rng(a.writes[0], step, True), tuple(ctx.rng(w, step) for w in a.writes[1:])))); T['hw:' + t] += 1
            elif a.kind == 'op':
                ins.append(('OP', (t, norm_name(a.name), tuple(ctx.rng(r, step) for r in a.reads), tuple(ctx.rng(w, step) for w in a.writes))))
            else:
                raise AssertionError(a.kind)
        prog[t] = ins
    return prog, dict(T)


def extract(s):
    """all segments of a trace -> list of (type, role, program, T, step)"""
    ctx = Ctx(s)
    segs, sig_seg = seg_table(s)
    out = []
    for segid, sg in segs.items():
        typ, role = classify(s, sg)
        prog, T = program(s, ctx, sg, sig_seg, segid, None)
        out.append((typ, role, prog, T, sg['step']))
    return out


def split_hw(ins):
    """(instructions without WAIT_HW, {position: {chain token: relative ordinal}}): hardware-completion waits before an instruction position are merged by the maximum"""
    core, waits = [], collections.defaultdict(dict)
    for x in ins:
        if x[0] in ('WAIT_HW', 'WAIT_SW', 'WAIT_J') and x[2] <= 0:      # a wait on work of an EARLIER segment
            w = waits[len(core)]
            w[(x[0], x[1])] = max(w.get((x[0], x[1]), x[2]), x[2])
        else:
            core.append(x)
    return core, waits


def merge(cur, prog):
    """merge the DMA-completion waits of two occurrences of a segment type (waits on work of earlier segments depend on which earlier segments touched the slots / the host-visible words; the union is valid after every predecessor; waits inside the segment must be identical);
    everything else must be identical"""
    for t in set(cur) | set(prog):
        c0, w0 = split_hw(cur.get(t, []))
        c1, w1 = split_hw(prog.get(t, []))
        if c0 != c1:
            return t
        for pos, d in w1.items():
            for tok, r in d.items():
                w0[pos][tok] = max(w0[pos].get(tok, r), r)
        out = []
        for i, x in enumerate(c0 + [None]):
            for (k_, tok), r in sorted(w0.get(i, {}).items()):
                out.append((k_, tok, r))
            if x is not None:
                out.append(x)
        cur[t] = out
    return None


def build_tables(plan, layers=None, nsteps=5, reduce=None, spec=True, n_past=None, fa_form='cur'):
    """tables from three traces; asserts that every occurrence of a segment type gives the same normalized program"""
    kw = dict(max_layers=layers, reduce=reduce, spec=spec, n_past=plan['n_kv'] // 2 if n_past is None else n_past, fa_form=fa_form)       # the K/V row position is a selector (n_past + ver): any n_past gives the same tables
    traces = [('hits', {}), ('early', {2: 'early', 4: 'early'}), ('late', {2: 'late', 3: 'late'})] if spec else [('plain', {})]
    types = {}
    meta = None
    s_ = None
    for name, ms in traces:
        s, ops, cfg = gen_q35(plan, nsteps=nsteps, misses=ms, **kw)
        if meta is None:
            meta = dict(nw=PT.consumers(plan), ring_units=s.meta['ring_units'], xcont_items=s.meta['xcont_items'], n_items=s.meta['n_items'], n_kv=s.meta['n_kv'],
                        n_past=s.meta['n_past'], hb=s.meta['hb'], kvrow=s.meta['kvrow'], regions={k: (r.space, r.size) for k, r in s.regions.items()},
                        layers=cfg.n_layer, items=s.meta['items'])
            meta['families'] = {}
        for k, r in s.regions.items():
            f = VER_FAM.sub(lambda m: m.group(1) + m.group(2), k) if VER_FAM.match(k) else (IO_FAM.sub(lambda m: m.group(1), k) if IO_FAM.match(k) else (k.rstrip('0123456789') if k.startswith('ctl_') else k))
            meta['families'][f] = (r.space, max(r.size, meta['families'].get(f, (r.space, 0))[1]))
        for typ, role, prog, T, step in extract(s):
            if step < 2 and typ not in ('pre0', 'post0') and not (not spec and typ == 'body_fresh'):
                continue                                     # warm-up occurrences lack the history (earlier readers / writers of the slots) of the steady state; the steady-state programs, whose waits on earlier work are conservative, are used from step 0
            key = typ if typ != 'drop' else 'drop_' + name
            if typ.startswith('body_') and name == 'late' and role == 'dropped':
                key = typ                                    # the dropped speculative body runs the same program as a committed one
            cur = types.get(key)
            if cur is None:
                types[key] = dict(prog=prog, T=T, seen=1, where=[(name, step)])
            else:
                bad = merge(cur['prog'], prog)
                if bad is not None or cur['T'] != T:
                    raise AssertionError('segment type %s differs between %s and %s (thread %s, totals %s vs %s)' % (key, cur['where'][0], (name, step), bad, cur['T'], T))
                cur['seen'] += 1; cur['where'].append((name, step))
    return meta, types


def write_header(meta, types, path, nw):
    """C header: interned tables + programs per segment type and thread"""
    rngs, dmas, ops = {}, {}, {}
    def intern(d, x):
        if x not in d:
            d[x] = len(d)
        return d[x]
    fam_id = {f: i for i, f in enumerate(sorted(meta['families']))}
    sel_id = dict(FIX=0, V=1, V1=2)
    def R(r):
        return intern(rngs, (fam_id[r[0]], sel_id[r[1]], r[2], r[3], r[4]))
    ctrs = {}
    cid = lambda tok: intern(ctrs, tok)
    chains = {}
    thr = ['main'] + ['w%d' % i for i in range(nw)] + ['agent', 'host']
    tid = {t: i for i, t in enumerate(thr)}
    flat = {}
    for key, ty in types.items():
        for t, ins in ty['prog'].items():
            out = []
            for x in ins:
                k = x[0]
                if k in ('WAIT_SW', 'WAIT_J', 'WAIT_HW'):
                    out += [OPC[k], cid(x[1]), x[2] & 0xffffffff, 0]
                elif k in ('SIGNAL', 'SIGNAL_J'):
                    out += [OPC[k], cid(x[1]), 0, 0]
                elif k in ('FLUSH', 'INVAL'):
                    out += [OPC[k], R(x[1]), 0, 0]
                elif k == 'DMA':
                    th, nm, src, dst, extra = x[1]
                    out += [OPC['DMA'], intern(dmas, (tid[th], nm, R(src), R(dst), tuple(R(e) for e in extra))), 0, 0]
                else:
                    th, nm, rd, wr = x[1]
                    out += [OPC['OP'], intern(ops, (tid[th], OPCLASS.index(op_class(nm)), nm, tuple(R(r) for r in rd), tuple(R(w) for w in wr))), 0, 0]
            out += [0, 0, 0, 0]
            flat[(key, t)] = out
    with open(path, 'w') as f:
        f.write('// generated by sched/tools/schedir/export_q35.py: do not edit\n#pragma once\n#include <stdint.h>\n')
        f.write('#define Q35_NW %d\n#define Q35_NITEMS %d\n#define Q35_P %d\n#define Q35_RING_UNITS %d\n#define Q35_NKV %d\n#define Q35_HEAD_BYTES %d\n#define Q35_KVROW %d\n' % (
            nw, meta['n_items'], meta['xcont_items'], meta['ring_units'], meta['n_kv'], meta['hb'], meta['kvrow']))
        f.write('// opcodes: %s\n// op classes: %s\n// range selector: 0 fixed, 1 slot = ver & 1, 2 slot = (ver + 1) & 1; range = {family, selector, offset, size, pos}: pos = 1 adds (n_past + ver) * size to the offset (the K/V row of SET_ROWS); pos = 2 size = (n_past + ver) * unit (prefix of cached rows), pos = 3 / 4 size = clamp(n_past + ver - 64 * b, 0, 64) * unit with b = offset / (64 * unit) (K/V block DMA source / destination, b mod blocks for the destination); unit = size field = row bytes; a zero size is a zero-length descriptor that still counts as a DMA\n' % (OPC, OPCLASS))
        f.write('// threads: %s\n// families: %s\n// counters: %s\n' % (thr, [f for f in sorted(meta['families'])], list(ctrs)))
        f.write('static const uint32_t q35_range[][5] = {%s};\n' % ','.join('{%s}' % ','.join(map(str, k)) for k in rngs))
        f.write('static const uint32_t q35_item_off[] = {%s};\nstatic const uint32_t q35_item_bytes[] = {%s};\n' % (
            ','.join(str(it['off']) for it in meta['items']), ','.join(str(it['bytes']) for it in meta['items'])))
        f.write('static const uint32_t q35_dma[][4] = {%s};   // thread, src range, dst range, first extra range (or ~0)\n' % ','.join(
            '{%d,%d,%d,%d}' % (d[0], d[2], d[3], d[4][0] if d[4] else 0xffffffff) for d in dmas))
        f.write('static const uint32_t q35_op[][2] = {%s};   // thread, class\n' % ','.join('{%d,%d}' % (o[0], o[1]) for o in ops))
        for (key, t), out in flat.items():
            f.write('static const uint32_t q35_prog_%s_%s[] = {%s};\n' % (key, t, ','.join(map(str, out))))
        f.write('// per-type totals of signals (ctr) and DMAs (chain): the interpreter base advances by them\n')
        for key, ty in types.items():
            f.write('//   %s: %s\n' % (key, {k: v for k, v in sorted(ty['T'].items())}))
    return dict(dmas=len(dmas), ops=len(ops), ranges=len(rngs), counters=list(ctrs))


if __name__ == '__main__':
    plan = json.load(open(sys.argv[1]))
    outdir = sys.argv[2]
    layers = int(sys.argv[3]) if len(sys.argv) > 3 else None
    for spec in (False, True):
        meta, types = build_tables(plan, layers, spec=spec)
        path = os.path.join(outdir, 'step_table_q35_%s.h' % ('spec' if spec else 'plain'))
        info = write_header(meta, types, path, PT.consumers(plan))
        print(path, {k: (v['seen'], sum(len(p) for p in v['prog'].values())) for k, v in types.items()}, info['dmas'], 'dma entries', info['ops'], 'op entries')
