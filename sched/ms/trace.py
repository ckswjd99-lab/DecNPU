"""Parse ggml-hexagon PROFILE=1/3 logs (llama-completion -lv 5) into compact per-step records.

Time base: DSP pcycles (low 32 bits) / batch MHz. A decode batch = OPBATCH with the modal op count that contains lm_head.
Cache: pickles under CACHE (raw logs are 3-250 MB each)."""
import re, os, gzip, pickle, statistics as st
from collections import defaultdict

CACHE = os.environ.get('MEMSCHED_CACHE', os.path.join(os.path.expanduser('~'), '.cache', 'memsched'))
LOGS = os.environ.get('MEMDEC_LOGS', '.')
OPL = re.compile(r'profile-op (.*)\|usec (\d+) cycles (\d+) start (\d+) mhz ([\d.]+)')
TRL = re.compile(r'trace-evt (\S+): thread (\d+) info (\d+) (start|stop) (\d+)')
TSL = re.compile(r'^(\d+)\.(\d+)\.(\d+)\.(\d+) ')
W32 = 1 << 32


def q_bytes(dim, typ):
    k, n = (int(x) for x in dim.split(':')[:2])
    return {'q4_0': k * n // 32 * 18, 'q6_k': k * n // 256 * 210, 'q8_0': k * n // 32 * 34}.get(typ, 0)


def classify(name, fields):
    """(class, layer, weight bytes) of one profile-op line"""
    names = fields[0].split(' -> ')[0].split(' x ')
    dims = fields[1].split(' -> ')[0].split(' x ')
    types = fields[2].split(' -> ')[0].split(' x ')
    m = re.search(r'blk\.(\d+)\.', fields[0]) or re.search(r'-(\d+)\b', fields[0])
    layer = int(m.group(1)) if m else -1
    wb = sum(q_bytes(d, t) for n_, d, t in zip(names, dims, types) if t.startswith('q') and 'weight' in n_)
    s = fields[0]
    if 'output.weight' in s and 'attn_output' not in s: c = 'lm_head'; layer = 28
    elif name == 'MUL_MAT' and s.startswith('token_embd.weight'): c = 'lm_head'; layer = 1000   # tied embeddings (llama arch)
    elif 'attn_q.weight' in s: c = 'qkv'
    elif 'attn_output.weight' in s: c = 'wo' + ('+add' if '+ADD' in name else '')
    elif 'ffn_gate.weight' in s: c = 'gate_up'
    elif 'ffn_down.weight' in s: c = 'down' + ('+add' if '+ADD' in name else '')
    elif name == 'RMS_NORM+MUL':
        c = 'qk_norm' if ('q_norm' in s or 'k_norm' in s) else ('out_norm' if 'output_norm' in s else 'rms_norm')
    else: c = name.lower()
    return c, layer, wb, dims, types


def _open(path):
    return gzip.open(path, 'rt', errors='replace') if path.endswith('.gz') else open(path, errors='replace')


def parse(path, want_trace):
    batches = []; cur = None
    with _open(path) as f:
        for line in f:
            if 'profile-op' in line:
                m = OPL.search(line)
                if not m: continue
                body, usec, cyc, start, mhz = m.groups(); parts = body.split('|')
                if parts[0] == 'OPBATCH':
                    cur = dict(n_ops=int(parts[2].split()[1]), usec=int(usec), start64=int(start), mhz=float(mhz),
                               ops=[], tr=defaultdict(list))
                    batches.append(cur)
                elif cur is not None:
                    c, layer, wb, dims, types = classify(parts[0], parts[1:])
                    cur['ops'].append(dict(op=parts[0], cls=c, layer=layer, wb=wb, cyc=int(cyc), start=int(start),
                                           names=parts[1], dims=parts[2], types=parts[3],
                                           kp=parts[5] if len(parts) > 5 else ''))
            elif want_trace and cur is not None and 'trace-evt' in line:
                m = TRL.search(line)
                if m:
                    ev, th, info, ss, cyc = m.groups()
                    cur['tr'][int(th)].append((ev, int(info), ss == 'stop', int(cyc)))
    return batches


def decode_batches(batches):
    out = [b for b in batches if b['ops'] and b['n_ops'] == len(b['ops']) and any(o['cls'] == 'lm_head' for o in b['ops'])]
    if not out: return out
    mode = st.mode([b['n_ops'] for b in out]); out = [b for b in out if b['n_ops'] == mode]
    med = st.median([b['usec'] for b in out]); return [b for b in out if b['usec'] < 2 * med]


def compact(b, with_trace):
    """times in us relative to batch start; trace events paired into intervals per thread"""
    base = b['start64'] & (W32 - 1); mhz = b['mhz']
    rel = lambda c: ((c - base) % W32) / mhz
    ops = [dict(t0=rel(o['start']), dur=o['cyc'] / mhz, cls=o['cls'], layer=o['layer'], op=o['op'], wb=o['wb'],
                kp=o['kp'], dims=o['dims'], types=o['types'], names=o['names']) for o in b['ops']]
    iv = {}
    if with_trace:
        for th, evs in b['tr'].items():
            open_ = defaultdict(list); out = []
            for ev, info, stop, cyc in evs:
                t = rel(cyc)
                if not stop: open_[(ev, info)].append(t)
                elif open_[(ev, info)]: out.append((open_[(ev, info)].pop(0), t, ev, info))
            out.sort(); iv[th] = out
    return dict(usec=b['usec'], ops=ops, iv=iv)


def load(rel_path, trace=False, max_steps=None, skip=4):
    """rel_path under LOGS (e.g. 'm5/logs/f4_M5B_p1.err'); returns list of compact decode steps"""
    key = rel_path.replace('/', '_') + ('.tr' if trace else '') + '.pkl'
    cp = os.path.join(CACHE, key)
    if os.path.exists(cp): return pickle.load(open(cp, 'rb'))
    path = os.path.join(LOGS, rel_path)
    if not os.path.exists(path) and os.path.exists(path + '.gz'): path += '.gz'
    dbs = decode_batches(parse(path, trace))
    if trace: dbs = dbs[skip:skip + (max_steps or 8)]
    steps = [compact(b, trace) for b in dbs]
    pickle.dump(steps, open(cp, 'wb'))
    return steps


def tpot(rel_path, first=32, last=127):
    """median host step interval from 'n_past = N' lines (as m0_parse tpot)"""
    t = []
    with _open(os.path.join(LOGS, rel_path)) as f:
        for line in f:
            if ' n_past = ' in line:
                m = TSL.match(line); a, b_, c, d = map(int, m.groups())
                t.append(((a * 60 + b_) * 1000 + c) * 1000 + d)
    d = [(t[i] - t[i - 1]) / 1000 for i in range(1, len(t))]
    return st.median(d[first:last + 1])
