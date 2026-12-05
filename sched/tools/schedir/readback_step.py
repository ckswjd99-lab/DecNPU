"""Table readback gate for the Llama step tables (counterpart of readback_q35.py of the Qwen tree).

The exported header (step_table*.h) holds what the DSP executes: worker and agent programs (WAIT_SW / WAIT_HW / SIGNAL / DMA / CONSUME2 / CONSUMEW / FIXUP / SEGEND words), item and planned-op tables, the
main-thread signal flags. It does not say what the actions ARE: op names, the ranges an op reads and writes, the j: (fork / join) edges, flush / invalidate, serial positions. The sidecar `<header>.rb.gz` written
by the exporter does: the full three-step IR of the generator (every action of every thread with kind, name, ranges, token, need, step, serial position, version, role) and the metadata, bound to the header
by a digest line in the header (`// rb sha256 ...`). The DSP ignores both; the sidecar is not part of the DSP build.

  header words --decode--> instruction streams (the interpreter's view: fused pairs expanded)
  sidecar      --load--->  IR of the generator
  word identity: an INDEPENDENT encoder (written from the interpreter's semantics, not from export_step.py) turns the sidecar IR of the exported step into the instruction streams it must have
      they must equal the header words, thread by thread (after expanding CONSUMEW). Differences are classified: stronger-only (extra WAIT, higher ordinal / rank on the same instruction) or not.
  table identity: item offsets / bytes / forms / planned ops / gop ends / main-signal flags / counter totals / tail position recomputed from the sidecar equal the header arrays.
  semantics: the IR is rebuilt with the DECODED fields (wait token / need, signal counter, DMA and consume item ids and their ring ranges) in place of the generator's for the exported step, and the
      static checker (C1-C15, check.py) runs on it: a difference that is not stronger-only must be a rejected schedule or the gate fails anyway ("identity"); a stronger-only difference is accepted
      only if the checker passes (no new deadlock: C6 cycle test).
  sidecar identity: if the generator IR is at hand (the exporter, or a plan), the sidecar equals it action by action (the writer of the sidecar is checked too).
Reasons: RB1 word difference, RB2 table difference, RB3 checker violation on the readback IR, RB4 sidecar differs from the generator IR, RB0 header / sidecar do not belong together or cannot be parsed.
usage: readback_step.py HEADER [PLAN [LAYERS]] (PLAN: regenerate the IR for) exit 1 on a failure
"""
import collections, dataclasses, difflib, gzip, hashlib, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ir import Schedule, Region, Action

OPC = dict(END=0, WAIT_SW=1, WAIT_HW=2, SIGNAL=3, DMA=4, CONSUME=5, DMA2D=6, CONSUME2=7, SEGEND=8, FIXUP=9, LOOP=10, WAIT_SW_FIX=11, CONSUMEW=14, FIXUPR=15)
NAME = {v: k for k, v in OPC.items()}


class Gate(Exception):
    def __init__(self, code, msg):
        super().__init__('%s: %s' % (code, msg)); self.code = code


# ---------------------------------------------------------------- sidecar
def rb_dump(s, ops_list, nw, step, path):
    """write the sidecar (gzip JSON) of schedule s and return its sha256; `ops_list` supplies the op index of the main-signal flags"""
    acts = [[a.kind, a.thread, a.name, a.reads, a.writes, a.tok, a.need, a.poll, a.hw, a.dur, a.step, a.ser, a.ver, a.role] for a in s.actions]
    doc = dict(version=1, nw=nw, step=step, regions={k: [r.space, r.base, r.size] for k, r in s.regions.items()}, threads={t: list(v) for t, v in s.threads.items()},
               chain_owner=s.chain_owner, meta=s.meta, ops=[[o.idx, o.name] for o in ops_list], actions=acts)
    raw = json.dumps(doc, separators=(',', ':'), default=list).encode()
    with gzip.GzipFile(path, 'wb', mtime=0) as f: f.write(raw)
    return hashlib.sha256(raw).hexdigest()


def rb_load(path):
    raw = gzip.open(path, 'rb').read()
    doc = json.loads(raw)
    s = Schedule()
    s.regions = {k: Region(k, v[0], v[1], v[2]) for k, v in doc['regions'].items()}
    for i, a in enumerate(doc['actions']):
        kind, thread, name, rd, wr, tok, need, poll, hw, dur, step, ser, ver, role = a
        s.actions.append(Action(id=i, kind=kind, thread=thread, name=name, reads=[tuple(r) for r in rd], writes=[tuple(w) for w in wr], tok=tok, need=need, poll=poll, hw=hw, dur=dur, step=step, ser=ser, ver=ver, role=role))
    for t, v in doc['threads'].items(): s.threads[t] = list(v)
    s.chain_owner = dict(doc['chain_owner']); s.meta = doc['meta']
    return s, doc, hashlib.sha256(raw).hexdigest()


# ---------------------------------------------------------------- header
def read_header(path):
    txt = open(path).read()
    h = {}
    for m in re.finditer(r'#define (STEP_\w+) (\d+)', txt): h[m.group(1)] = int(m.group(2))
    for m in re.finditer(r'static const (?:uint32_t|uint16_t|uint8_t) (step_\w+)\[[^\]]*\](?:\[\d+\])? = \{', txt):
        end = txt.index('};', m.end())
        h[m.group(1)] = [int(x) for x in re.findall(r'-?\d+', txt[m.end():end])]
    prog = {}
    for k, v in h.items():
        m = re.match(r'step_prog_(\d+)$', k)
        if m: prog[int(m.group(1))] = v
    h['progs'] = [prog[i] for i in sorted(prog)]
    m = re.search(r'// rb sha256 (\w+)', txt); h['rb'] = m.group(1) if m else None
    return h


def decode_stream(words, fixr=None):
    """instruction list of a program with CONSUMEW expanded into (WAIT_HW b, CONSUME2 a) and FIXUPR (e, n) expanded into the n entries step_fixr[3e ..] (the run of WAIT_HW / FIXUP / SIGNAL it stands for),
    the terminator included. `used` (a list) collects the ranges of step_fixr that were expanded."""
    out = []
    for i in range(0, len(words), 4):
        op, a, b, c = words[i:i + 4]
        if op == OPC['CONSUMEW']: out += [(OPC['WAIT_HW'], b, 0, 0), (OPC['CONSUME2'], a, 0, 0)]
        elif op == OPC['FIXUPR']:
            fixr = fixr or []
            if a < 0 or b < 0 or 3 * (a + b) > len(fixr): raise Gate('RB1', 'FIXUPR run %d+%d is outside step_fixr (%d entries)' % (a, b, len(fixr) // 3))
            for e in range(a, a + b): out.append((fixr[3 * e], fixr[3 * e + 1], fixr[3 * e + 2], 0))
        else: out.append((op, a, b, c))
    return out


# ---------------------------------------------------------------- the independent encoder
def _tag(a):
    m = re.search(r'@(\d+)', a.name)
    return int(m.group(1)) if m else None


def encode_thread(s, thread, step, ctr, ngops):
    """instruction stream the interpreter must run for `thread` in the exported step, from the IR only. Rules (the interpreter's contract):
      * a worker program is cut into one segment per planned op g; SEGEND g closes it; every worker has all SEGENDs in order (a worker without work in an op has an empty segment)
      * a wait, flush or invalidate is part of the segment of the next tagged action (the work it guards); a signal is part of the segment of the previous tagged one
      * j: tokens (fork / join, message edges) are the work queue's, hw:w0 is the fix-up handler's poll: no instruction
      * hw:agent -> WAIT_HW(ordinal = need); c:* -> WAIT_SW(counter id, need); signal c:* -> SIGNAL(counter id)
      * a consumed item is one CONSUME2 per '#id' of the op name (an FA block consumes K then V); w0's fix-up DMAs are FIXUP(item); the agent's DMAs are DMA / DMA2D(item); fixwait is a pseudo-op
    """
    acts = [s.actions[a] for a in s.threads[thread] if s.actions[a].step == step]
    agent = thread == 'agent'
    seg_of = [None] * len(acts)
    tagged = [None if agent else (_tag(a) if a.kind in ('op', 'dma') else None) for a in acts]
    nxt = None
    for i in range(len(acts) - 1, -1, -1):
        if tagged[i] is not None: nxt = tagged[i]
        seg_of[i] = nxt
    prv = None
    for i, a in enumerate(acts):
        if tagged[i] is not None: prv = tagged[i]
        if a.kind == 'signal': seg_of[i] = prv
        elif a.kind == 'op' and tagged[i] is None: seg_of[i] = prv if prv is not None else nxt
    per = []                                  # (segment or None, [instructions], source action id)
    for i, a in enumerate(acts):
        ins = []
        if a.kind == 'wait':
            if a.tok.startswith('j:') or a.tok == 'hw:w0': ins = []
            elif a.tok.startswith('hw:'): ins = [(OPC['WAIT_HW'], a.need, 0, 0)]
            else: ins = [(OPC['WAIT_SW'], ctr[a.tok], a.need, 0)]
        elif a.kind == 'signal':
            ins = [] if a.tok.startswith('j:') else [(OPC['SIGNAL'], ctr[a.tok], 0, 0)]
        elif a.kind == 'dma':
            k = int(re.search(r'#(\d+)', a.name).group(1))
            ins = [(OPC['DMA2D'] if a.name.endswith('|2d-576') else OPC['DMA'], k, 0, 0)] if agent else [(OPC['FIXUP'], k, 0, 0)]
        elif a.kind == 'op':
            if agent: ins = [(OPC['CONSUME2'], int(re.search(r'#(\d+)', a.name).group(1)), 0, 0)] if a.name.startswith('gemv ') else []
            elif a.name.startswith('fixwait'): ins = []
            else: ins = [(OPC['CONSUME2'], int(k), 0, 0) for k in re.findall(r'#(\d+)', a.name)]
        per.append((seg_of[i], ins, a.id))
    out = []; src = []; done = -1
    if not agent:
        for seg, ins, aid in per:
            if seg is not None:
                while done < seg - 1: done += 1; out.append((OPC['SEGEND'], done, 0, 0)); src.append(None)
            for x in ins: out.append(x); src.append(aid)
        while done < ngops - 1: done += 1; out.append((OPC['SEGEND'], done, 0, 0)); src.append(None)
    else:
        for seg, ins, aid in per:
            for x in ins: out.append(x); src.append(aid)
    return out, src, acts


def order_waits(ins):
    """canonical wait order before a tile (software waits first, the hardware wait last): the exporter's fusion contract, restated here"""
    out = []; i = 0
    while i < len(ins):
        j = i
        while j < len(ins) and ins[j][0] in (OPC['WAIT_SW'], OPC[''], OPC['WAIT_HW']): j += 1
        if j > i and j < len(ins) and ins[j][0] == OPC['CONSUME2']:
            run = ins[i:j]; out += [x for x in run if x[0] != OPC['WAIT_HW']] + [x for x in run if x[0] == OPC['WAIT_HW']]
        else: out += ins[i:j]
        if j < len(ins): out.append(ins[j])
        i = j + 1
    return out


def expected_programs(s, nw, step, fused):
    ctr = {('c:w%d' % i): i for i in range(nw)}; ctr['c:agent'] = nw; ctr['c:main'] = nw + 1
    ngops = len(s.meta['gops']); items = s.meta['items']; P = s.meta.get('xcont_items', 0); xc = s.meta.get('nsteps', 1) > 1
    exp = {}; tail_at = 0
    for t in ['w%d' % i for i in range(nw)] + ['agent']:
        ins, src, acts = encode_thread(s, t, step, ctr, ngops)
        if t == 'agent' and xc:
            dma_pos = [i for i, x in enumerate(ins) if x[0] in (OPC['DMA'], OPC['DMA2D'])]
            i0 = dma_pos[len(items) - P]
            posn = {a.id: q for q, a in enumerate(acts)}   # structural: positions in the thread's program order (no assumption that action ids grow along it)
            aid0 = src[i0]; j = posn[aid0]
            while j > 0 and acts[j - 1].kind in ('wait', 'inval'): j -= 1
            first = j                               # first action of the tail section: the instruction index of the first instruction made from it or later
            tail_at = next(k for k, a_ in enumerate(src) if a_ is not None and posn[a_] >= first)
            ins.append((OPC['LOOP'], 0, 0, 0))
        else:
            ins.append((OPC['END'], 0, 0, 0))
        src.append(None)
        exp[t] = (ins, src)
    return exp, tail_at, ctr


def _words_to_ins(words):
    return [tuple(words[i:i + 4]) for i in range(0, len(words), 4)]


def classify(exp_ins, got_ins):
    """difference between the expected and the decoded instruction stream: 'equal' | 'stronger' (only extra waits, or waits with a higher ordinal / rank) | 'other'"""
    if exp_ins == got_ins: return 'equal', []
    sm = difflib.SequenceMatcher(a=[(x[0], x[1]) if x[0] not in (OPC['WAIT_HW'], OPC['WAIT_SW']) else (x[0], x[1] if x[0] == OPC['WAIT_SW'] else 0) for x in exp_ins],
                                 b=[(x[0], x[1]) if x[0] not in (OPC['WAIT_HW'], OPC['WAIT_SW']) else (x[0], x[1] if x[0] == OPC['WAIT_SW'] else 0) for x in got_ins], autojunk=False)
    diffs = []; strong = True
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == 'equal':
            for a, b in zip(exp_ins[i1:i2], got_ins[j1:j2]):
                if a != b:
                    diffs.append(('changed', a, b))
                    if not (a[0] in (OPC['WAIT_HW'], OPC['WAIT_SW']) and b[0] == a[0] and (b[2] if a[0] == OPC['WAIT_SW'] else b[1]) >= (a[2] if a[0] == OPC['WAIT_SW'] else a[1])): strong = False
        else:
            for a in exp_ins[i1:i2]: diffs.append(('missing', a, None)); strong = False
            for b in got_ins[j1:j2]:
                diffs.append(('extra', None, b))
                if b[0] not in (OPC['WAIT_HW'], OPC['WAIT_SW']): strong = False
    return ('stronger' if strong else 'other'), diffs


# ---------------------------------------------------------------- readback IR from the decoded words
def apply_decoded(s, exp, got, nw, hdr, step):
    """a copy of the sidecar IR in which the exported step's DSP-visible actions carry the DECODED fields. Returns (schedule, notes)"""
    t2 = Schedule(); t2.regions = dict(s.regions); t2.actions = list(s.actions); t2.chain_owner = dict(s.chain_owner); t2.meta = dict(s.meta)
    for k, v in s.threads.items(): t2.threads[k] = list(v)
    names = ['c:w%d' % i for i in range(nw)] + ['c:agent', 'c:main']
    off, byt = hdr['step_item_off'], hdr['step_item_bytes']
    notes = []
    def ring_range(k, old):
        return ('ring', off[k] * 128, ((byt[k] + 127) // 128) * 128) if k < len(off) else old
    for t, (eins, esrc) in exp.items():
        gins = [x for x in got[t]]
        e_key = [(x[0], x[1] if x[0] not in (OPC['WAIT_HW'],) else 0) for x in eins]
        g_key = [(x[0], x[1] if x[0] not in (OPC['WAIT_HW'],) else 0) for x in gins]
        sm = difflib.SequenceMatcher(a=e_key, b=g_key, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == 'equal':
                for i, j in zip(range(i1, i2), range(j1, j2)):
                    aid = esrc[i]
                    if aid is None: continue
                    a = t2.actions[aid]; w = gins[j]
                    if w[0] == OPC['WAIT_HW']: t2.actions[aid] = dataclasses.replace(a, need=w[1])
                    elif w[0] == OPC['WAIT_SW']: t2.actions[aid] = dataclasses.replace(a, tok=names[w[1]] if w[1] < len(names) else a.tok, need=w[2])
            elif tag == 'delete':
                for i in range(i1, i2):
                    aid = esrc[i]
                    if aid is None: continue
                    notes.append('instruction %d of %s (%s) is missing' % (i, t, NAME.get(eins[i][0])))
                    for th, L in t2.threads.items():
                        if aid in L: L.remove(aid)
                    t2.actions[aid] = dataclasses.replace(t2.actions[aid], ser=-1, reads=[], writes=[])
            elif tag == 'replace' and (i2 - i1) == (j2 - j1):
                for i, j in zip(range(i1, i2), range(j1, j2)):
                    aid = esrc[i]; w = gins[j]
                    if aid is None: continue
                    a = t2.actions[aid]; e = eins[i]
                    if w[0] == e[0] and w[0] in (OPC['SIGNAL'],): t2.actions[aid] = dataclasses.replace(a, tok=names[w[1]] if w[1] < len(names) else a.tok)
                    elif w[0] == e[0] and w[0] in (OPC['DMA'], OPC['DMA2D'], OPC['FIXUP']):
                        nm = re.sub(r'#\d+', '#%d' % w[1], a.name, count=1)
                        t2.actions[aid] = dataclasses.replace(a, name=nm, writes=[ring_range(w[1], a.writes[0])] + list(a.writes[1:]))
                        notes.append('%s of %s now moves item %d (generator: %d)' % (NAME[w[0]], t, w[1], e[1]))
                    elif w[0] == e[0] == OPC['CONSUME2']:
                        # the op that consumes the item: its ring read moves to the decoded item
                        nm = a.name; ks = re.findall(r'#(\d+)', nm)
                        pos = [m for m in re.finditer(r'#\d+', nm)]
                        if pos:
                            idx = 0
                            for q, m in enumerate(pos):
                                if int(m.group()[1:]) == e[1]: idx = q; break
                            m = pos[idx]; nm = nm[:m.start()] + '#%d' % w[1] + nm[m.end():]
                            rd = list(a.reads); ri = [x for x, r in enumerate(rd) if r[0] == 'ring']
                            if idx < len(ri): rd[ri[idx]] = ring_range(w[1], rd[ri[idx]])
                            t2.actions[aid] = dataclasses.replace(a, name=nm, reads=rd)
                            notes.append('consume of %s now reads item %d (generator: %d)' % (t, w[1], e[1]))
            else:
                if tag in ('insert', 'replace'): notes.append('%d unmatched instruction(s) in %s' % (j2 - j1, t))
                if tag == 'replace':
                    for i in range(i1, i2):
                        aid = esrc[i]
                        if aid is None: continue
                        for th, L in t2.threads.items():
                            if aid in L: L.remove(aid)
                        t2.actions[aid] = dataclasses.replace(t2.actions[aid], ser=-1, reads=[], writes=[])
    return t2, notes


def ir_relation(ref, s2):
    """relation of an IR to the generator's: 'identical' | 'stronger' (same non-synchronization actions in the same order per thread, same signals, every wait of the generator present with an equal or higher
    need, only waits added) | 'other'. Differences in serial position are ignored for the stronger case only if the actions did not move."""
    def key(a): return (a.kind, a.name, tuple(map(tuple, a.reads)), tuple(map(tuple, a.writes)), a.step)
    strong = False
    for t in set(ref.threads) | set(s2.threads):
        ra = [ref.actions[i] for i in ref.threads.get(t, [])]; sa = [s2.actions[i] for i in s2.threads.get(t, [])]
        rn = [x for x in ra if x.kind not in ('wait', 'signal', 'flush', 'inval')]; sn = [x for x in sa if x.kind not in ('wait', 'signal', 'flush', 'inval')]
        if [key(x) for x in rn] != [key(x) for x in sn]: return 'other'
        if [x.tok for x in ra if x.kind == 'signal'] != [x.tok for x in sa if x.kind == 'signal']: return 'other'
        def gaps(acts):
            g = [[]]
            for x in acts:
                if x.kind == 'wait': g[-1].append((x.tok, x.need))
                elif x.kind in ('flush', 'inval', 'signal'): continue
                else: g.append([])
            return g
        gr, gs = gaps(ra), gaps(sa)
        if len(gr) != len(gs): return 'other'
        for a, b in zip(gr, gs):
            if sorted(a) == sorted(b): continue
            bd = collections.defaultdict(list)
            for tok, need in b: bd[tok].append(need)
            for tok, need in a:
                c = [n for n in bd[tok] if n >= need]
                if not c: return 'other'
                bd[tok].remove(min(c))
            strong = True
    return 'stronger' if strong else 'identical'


# ---------------------------------------------------------------- the gate
def table_arrays(s, nw, step):
    items = s.meta['items']; gops = s.meta['gops']; P = s.meta.get('xcont_items', 0); xc = s.meta.get('nsteps', 1) > 1
    pos = {i: k for k, i in enumerate(s.meta['issue_ids'])}
    gend = [max(pos[i] for i in range(g['first'], g['first'] + g['n'])) + 1 for g in gops]
    arr = dict(step_item_off=[it['off'] for it in items], step_item_bytes=[it['bytes'] for it in items], step_item_kv=[1 if it['kv'] else 0 for it in items],
               step_item_2d=[1 if it['form'] == '2d-576' else 0 for it in items], step_item_gop=[it['g'] for it in items], step_gop_end=gend,
               step_gop=[x for g in gops for x in (0 if g['kind'] == 'gemv' else 1, g['first'], g['n'], g.get('K', 0), len(g.get('nws', [])), (g['nws'][0] if g.get('nws') else 0))])
    ctrT = [0] * 8
    ctr = {('c:w%d' % i): i for i in range(nw)}; ctr['c:agent'] = nw; ctr['c:main'] = nw + 1
    if xc:
        for a in s.actions:
            if a.step == step and a.kind == 'signal' and a.tok.startswith('c:'): ctrT[ctr[a.tok]] += 1
        arr['step_ctr_t'] = ctrT
    return arr


_CACHE = {}
_EXP = {}


def readback(header, schedule=None, check_semantics=True, vtcm_bytes=None, sidecar=None, verbose=True, strict_identity=True):
    """returns dict(ok, code, reason, classes, notes). `schedule`: the generator IR for (optional)"""
    from check import check
    rb = sidecar or header + '.rb.gz'
    res = dict(ok=False, code=None, reason='', classes={}, notes=[], diffs={})
    try:
        hdr = read_header(header)
    except Exception as e:
        raise Gate('RB0', 'header unreadable: %s' % e)
    if not os.path.exists(rb): raise Gate('RB0', 'sidecar %s missing' % rb)
    key = (os.path.abspath(rb), os.path.getmtime(rb), os.path.getsize(rb))
    if key not in _CACHE: _CACHE.clear(); _CACHE[key] = rb_load(rb)
    s, doc, dig = _CACHE[key]
    if hdr['rb'] != dig: raise Gate('RB0', 'the sidecar does not belong to this header (digest %s against %s)' % (dig[:12], (hdr['rb'] or 'none')[:12]))
    nw, step = doc['nw'], doc['step']
    if vtcm_bytes is None: vtcm_bytes = (schedule.meta.get('vtcm_bytes') if schedule is not None else None) or s.meta.get('vtcm_bytes')   # the generator's capacity wins over the sidecar's
    if hdr['STEP_NW'] != nw: raise Gate('RB2', 'STEP_NW %d against %d workers of the IR' % (hdr['STEP_NW'], nw))
    # (identity of the sidecar IR with the generator's IR)
    ident = None
    if schedule is not None:
        if len(schedule.actions) != len(s.actions): ident = 'sidecar has %d actions, the generator %d' % (len(s.actions), len(schedule.actions))
        elif {t: list(v) for t, v in schedule.threads.items() if v} != {t: list(v) for t, v in s.threads.items() if v}:
            ident = 'the thread programs of the sidecar differ from the generator\'s (an action removed, added or moved)'
        elif dict(schedule.chain_owner) != dict(s.chain_owner):
            ident = 'chain owners differ'
        else:
            for a, b in zip(schedule.actions, s.actions):
                if (a.kind, a.thread, a.name, [tuple(r) for r in a.reads], [tuple(w) for w in a.writes], a.tok, a.need, a.poll, a.hw, a.dur, a.step, a.ser, a.ver, a.role) != (b.kind, b.thread, b.name, b.reads, b.writes, b.tok, b.need, b.poll, b.hw, b.dur, b.step, b.ser, b.ver, b.role):
                    ident = 'sidecar action %d (%s) differs from the generator IR (%s)' % (a.id, a.name, b.name); break
            if not ident and {k: [r.space, r.base, r.size] for k, r in schedule.regions.items()} != {k: [r.space, r.base, r.size] for k, r in s.regions.items()}:
                ident = 'the regions (space, base, size) of the sidecar differ from the generator\'s'
            if not ident and json.loads(json.dumps(schedule.meta, default=list)) != json.loads(json.dumps(s.meta, default=list)):
                ident = 'the schedule metadata of the sidecar differs from the generator\'s (%s)' % sorted(k for k in set(schedule.meta) | set(s.meta) if json.loads(json.dumps(schedule.meta.get(k), default=list)) != json.loads(json.dumps(s.meta.get(k), default=list)))[:4]
        if ident and strict_identity: raise Gate('RB4', ident)
    res['identity'] = ident
    fused = any(hdr['progs'][i][k] == OPC['CONSUMEW'] for i in range(len(hdr['progs']) - 1) for k in range(0, len(hdr['progs'][i]), 4))
    arr = table_arrays(s, nw, step)
    for k, v in arr.items():
        if hdr.get(k) != v: raise Gate('RB2', 'table %s differs from the IR (%d entries against %d)' % (k, len(hdr.get(k) or []), len(v)))
    if hdr.get('STEP_FA_CUR', 0) != s.meta.get('fa_cur', 0): raise Gate('RB2', 'STEP_FA_CUR %d against %d of the IR' % (hdr.get('STEP_FA_CUR', 0), s.meta.get('fa_cur', 0)))
    if hdr.get('STEP_FA_FIXUP', 0) != s.meta.get('fa_fixup', 0): raise Gate('RB2', 'STEP_FA_FIXUP %d against %d of the IR' % (hdr.get('STEP_FA_FIXUP', 0), s.meta.get('fa_fixup', 0)))
    if hdr.get('STEP_XCONT_P') is not None and hdr['STEP_XCONT_P'] != s.meta.get('xcont_items', 0): raise Gate('RB2', 'STEP_XCONT_P %d against %d of the IR' % (hdr['STEP_XCONT_P'], s.meta.get('xcont_items', 0)))
    for k, name in (('STEP_NITEMS', len(s.meta['items'])), ('STEP_NGOPS', len(s.meta['gops'])), ('STEP_RING_UNITS', s.meta['ring_units']), ('STEP_NKV', s.meta['n_kv'])):
        if hdr[k] != name: raise Gate('RB2', '%s = %d against %d' % (k, hdr[k], name))
    # msig flags
    name2idx = {n: i for i, n in doc['ops']}
    msig = [0] * (max(name2idx.values()) + 1)
    macts = [s.actions[a] for a in s.threads['main'] if s.actions[a].step == step]
    for i, a in enumerate(macts):
        if a.kind == 'signal' and a.tok == 'c:main' and i > 0:
            j = i - 1
            while j > 0 and macts[j].kind in ('flush', 'inval', 'wait', 'signal'): j -= 1
            pa = macts[j]; nm = pa.name[6:] if pa.name.startswith('quant ') else pa.name
            if nm in ('dsp_begin', 'dsp_stop'): continue
            msig[name2idx[nm]] |= 1 if pa.name.startswith('quant ') else 2
    if hdr.get('step_main_sig') != msig: raise Gate('RB2', 'step_main_sig differs from the main thread of the IR')
    # step_fixr: the FIXUPR runs must tile the table in order, without gaps or overlaps (an unreferenced or doubly used entry is a table defect)
    if hdr.get('step_fixr') is not None or hdr.get('STEP_NFIXR'):
        nf = hdr.get('STEP_NFIXR', 0); fx = hdr.get('step_fixr') or []
        if len(fx) != 3 * nf: raise Gate('RB2', 'step_fixr has %d words, STEP_NFIXR %d' % (len(fx), nf))
        pos = 0
        for i in range(len(hdr['progs'])):
            w = hdr['progs'][i]
            for k in range(0, len(w), 4):
                if w[k] == OPC['FIXUPR']:
                    if w[k + 1] != pos: raise Gate('RB2', 'FIXUPR runs do not tile step_fixr (run starts at %d, expected %d)' % (w[k + 1], pos))
                    pos += w[k + 2]
        if pos != nf: raise Gate('RB2', 'FIXUPR runs cover %d of %d entries of step_fixr' % (pos, nf))
    ek = (dig, nw, step)
    if ek not in _EXP: _EXP.clear(); _EXP[ek] = expected_programs(s, nw, step, fused)
    exp, tail_at, ctr = _EXP[ek]; exp = dict(exp)
    got = {}; tlist = ['w%d' % i for i in range(nw)] + ['agent']
    classes = {}; diffs = {}
    for i, t in enumerate(tlist):
        got[t] = decode_stream(hdr['progs'][i], hdr.get('step_fixr'))
        e_ins = order_waits(exp[t][0]) if (fused and t != 'agent') else exp[t][0]
        c, d = classify(e_ins, got[t]); classes[t] = c
        if d: diffs[t] = d[:4]
        exp[t] = (e_ins, _realign(exp[t], e_ins))
    if hdr.get('STEP_AGENT_TAIL') is not None and hdr['STEP_AGENT_TAIL'] != tail_at * 4: res['notes'].append('STEP_AGENT_TAIL %d against %d' % (hdr['STEP_AGENT_TAIL'], tail_at * 4)); classes['tail'] = 'other'
    res['classes'] = classes; res['diffs'] = diffs
    worst = 'equal' if all(c == 'equal' for c in classes.values()) else ('stronger' if all(c in ('equal', 'stronger') for c in classes.values()) else 'other')
    if worst == 'equal' and check_semantics and not ident:   # the words equal the encoding of the sidecar IR: the IR itself must still pass the checker (a mutant that is consistent in words and IR, e.g. a non-polling wait or an oversized region, is invisible to the word comparison)
        errs, summ, info = check(s, vtcm_bytes)
        res['checker'] = dict(summ)
        if errs:
            res.update(ok=False, code='RB3', reason='the header equals the encoding of the sidecar IR, but that IR is rejected by the checker: %s' % dict(summ), static_reject=True); return res
    if worst == 'equal':
        if ident:
            rel = ir_relation(schedule, s); res['relation'] = rel
            if check_semantics:
                errs, summ, info = check(s, vtcm_bytes); res['checker'] = dict(summ); res['static_reject'] = bool(errs)
                if rel == 'stronger' and not errs:
                    res.update(ok=True, code='STRONGER', reason='the IR differs from the generator\'s only by stronger waits and passes the checker'); return res
            res.update(ok=False, code='RB4' if not res.get('static_reject') else 'RB3', reason=ident); return res
        res.update(ok=True, code='OK', reason='header words equal the independent encoding of the IR (%d threads)' % len(tlist)); return res
    t2, notes = apply_decoded(s, exp, got, nw, hdr, step)
    res['notes'] += notes
    if check_semantics:
        errs, summ, info = check(t2, vtcm_bytes)
        res['checker'] = dict(summ)
        if errs and worst == 'stronger':
            res.update(code='RB3', reason='a stronger-only difference makes the schedule fail the checker: %s' % dict(summ)); return res
        if errs:
            res.update(code='RB1', reason='header words differ from the IR (%s) and the readback schedule is rejected by the checker: %s' % ({t: c for t, c in classes.items() if c != 'equal'}, dict(summ))); return res
    if worst == 'stronger':
        res.update(ok=True, code='STRONGER', reason='only stronger waits differ (%s); the checker passes' % ({t: c for t, c in classes.items() if c != 'equal'},)); return res
    res.update(code='RB1', reason='header words differ from the IR in %s (first: %s)' % ([t for t, c in classes.items() if c == 'other'], {t: d[0] for t, d in diffs.items()})); return res


def _realign(old, new_ins):
    """source action ids of the canonical-ordered stream (the wait reorder keeps the multiset of a run: map by kind and operands)"""
    ins, src = old
    used = [False] * len(ins); out = []
    for x in new_ins:
        for k, y in enumerate(ins):
            if not used[k] and y == x: used[k] = True; out.append(src[k]); break
        else: out.append(None)
    return out


if __name__ == '__main__':
    hdr = sys.argv[1]; sched = None
    if len(sys.argv) > 2:
        from export_step import gen_for_export
        plan = json.load(open(sys.argv[2])); sched, ops, st = gen_for_export(plan, int(sys.argv[3]) if len(sys.argv) > 3 else None)
    try:
        r = readback(hdr, sched)
    except Gate as g:
        print('READBACK FAILED', g); sys.exit(1)
    print(r['code'], r['reason'], r.get('checker') or '')
    sys.exit(0 if r['ok'] else 1)
