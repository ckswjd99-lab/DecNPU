"""Export the generated decode-step schedule (gen_step.py) as the C header htp/step_table.h for the DSP schedule runtime (htp/md-step.c).

Instruction = 4 x u32 (op, a, b, c). Programs: one per worker (w0..w4) and one for the agent. Worker programs are cut into segments, one per planned op
(GEMV or FA, in execution order), each closed by SEGEND(segment): the consumer calls of that op's job execute the instructions up to it.
  WAIT_SW(counter, rank)  WAIT_HW(ge)  SIGNAL(counter)  DMA/DMA2D(item)  CONSUME2(item)  FIXUP(item)  SEGEND(segment)  END
  (counter, rank, block) plan kernels.fa_early only: the wait of a worker for the fix-up of FA block `block` of w0 (the only thing it protects); the runtime skips it when the block holds no row of this
                                     step's SET_ROWS (the fix-up of such a block is a no-op), so the workers start their blocks while w0 still runs rope_k / SET_ROWS inside the job
Not exported (realized by the runtime, section 9e): waits and signals of the 'j' family (fork/join of work_queue_run, dspqueue messages), DRAM cache
maintenance (the op-end dirty-range flush), the waits of w0 on its own fix-up chain (inside FIXUP).
Tables: item ring offset (128 B units), bytes, descriptor form; planned ops (kind, first item id, item count, K tiles / weights). Item ids are consecutive per planned op; the stream (issue) order
can differ from the id order (the K/V blocks of the FA sit inside the qkv op of their layer, see gen_step.py): programs name items by id, WAIT_HW by issue ordinal.
"""
import sys, json, re, os, collections
from gen_step import gen_step, n_workers

OPC = dict(END=0, WAIT_SW=1, WAIT_HW=2, SIGNAL=3, DMA=4, CONSUME=5, DMA2D=6, CONSUME2=7, SEGEND=8, FIXUP=9, LOOP=10, WAIT_SW_FIX=11, CONSUMEW=14, FIXUPR=15)
# FIXUPR e, n = a run of n instructions {WAIT_HW, FIXUP, SIGNAL} of w0's program kept in the table step_fixr[3 * e ..] as (op, a, b): same semantics as the run executed one by one (fold_fixups).
# CONSUMEW a, b = the fused pair (WAIT_HW b, CONSUME2 a): a tile is one instruction. Same opcode / operand order as MQ_CONSUMEW of the Qwen3.5 engine (htp/md-q35tab.h: a = item, b = completion ordinal, c = 0).
# Only worker programs are fused, and only an adjacent pair: the wait of the pair is the wait of the consume, so the semantics are those of the two instructions in sequence.


def fa_wait_block(acts, i, t, w0, pos):
    """block index k when acts[i] (a wait of worker t on w0's counter) protects only the fix-up of FA block k and may be skipped for a block without a row; else None.
    Conditions (all derived from the trace): the next op is `fa b<k>`; w0's signal point (the wait's producer) is at or after `fixwait V k` and before `fixwait V k+1`, so the
    wait of block k+1 is not implied by it and stays (a skipped wait never removes the only protection of another block)."""
    a = acts[i]
    if a.tok != 'c:w0' or t in ('w0', 'agent'): return None
    nm = next((acts[j].name for j in range(i + 1, len(acts)) if acts[j].kind == 'op'), '')
    m = re.match(r'fa b(\d+) #(\d+) #(\d+) @(\d+)', nm)
    if not m or a.info not in pos: return None
    k, vk, g = int(m.group(1)), int(m.group(3)), int(m.group(4))
    def fixwait_pos(v):
        d = next((j for j, x in enumerate(w0) if x.kind == 'dma' and x.name.startswith('fix V') and (' #%d ' % v) in x.name and x.name.endswith('@%d' % g)), None)
        if d is None: return None
        return next((j for j in range(d + 1, len(w0)) if w0[j].kind == 'op' and w0[j].name.startswith('fixwait')), None)
    me = fixwait_pos(vk)
    if me is None or pos[a.info] < me: return None
    nxt = fixwait_pos(vk + 2)
    if nxt is not None and pos[a.info] >= nxt: return None
    return k, vk


def order_waits(ins):
    """canonical wait order before a tile: within the run of waits that directly precedes a CONSUME2 the software waits (counters: w0's fix-up counter of an FA block, the op's quant signal) come first and the
    hardware wait (completion ordinal of the DMA) last, so that the pair (WAIT_HW, CONSUME2) is adjacent and fuses. All waits of the run must hold before the consume, they have no side effect and no effect on each
    other, so the order does not change the semantics; the checker works on the IR, which does not order them. The FA blocks of the workers are (WAIT_HW, WAIT_SW, CONSUME2 K, CONSUME2 V): without this
    step only the tiles of the GEMV ops were fused and the FA unit stayed on the slow path."""
    out = []; i = 0
    while i < len(ins):
        j = i
        while j < len(ins) and ins[j][0] in (OPC['WAIT_SW'], OPC[''], OPC['WAIT_HW']): j += 1
        if j > i and j < len(ins) and ins[j][0] == OPC['CONSUME2']:
            run = ins[i:j]; out += [x for x in run if x[0] != OPC['WAIT_HW']] + [x for x in run if x[0] == OPC['WAIT_HW']]
        else:
            out += ins[i:j]
        if j < len(ins): out.append(ins[j])
        i = j + 1
    return out


def fuse_pairs(ins):
    out = []; i = 0
    while i < len(ins):
        if ins[i][0] == OPC['WAIT_HW'] and i + 1 < len(ins) and ins[i + 1][0] == OPC['CONSUME2']:
            out.append((OPC['CONSUMEW'], ins[i + 1][1], ins[i][1], 0)); i += 2
        else:
            out.append(ins[i]); i += 1
    return out


def unfuse(ins):
    out = []
    for x in ins:
        if x[0] == OPC['CONSUMEW']: out += [(OPC['WAIT_HW'], x[2], 0, 0), (OPC['CONSUME2'], x[1], 0, 0)]
        else: out.append(x)
    return out



FIXR_OPS = (OPC['WAIT_HW'], OPC['FIXUP'], OPC['SIGNAL'])


def fold_fixups(ins, runs, min_fix=2):
    """the maximal runs of {WAIT_HW, FIXUP, SIGNAL} that hold at least `min_fix` FIXUP instructions become one macro instruction (FIXUPR e, n); the run's instructions go to `runs` as (op, a, b) entries.
    The interpreter executes the run in a loop with the semantics of the instructions in sequence (every wait is still performed, a FIXUP whose block has no row of this step is skipped because its handler would return at once)."""
    out = []; i = 0
    while i < len(ins):
        j = i
        while j < len(ins) and ins[j][0] in FIXR_OPS: j += 1
        if j > i and sum(1 for x in ins[i:j] if x[0] == OPC['FIXUP']) >= min_fix:
            # a WAIT_HW that directly precedes a CONSUME2 / CONSUMEW belongs to that tile (the run ends before it)
            out.append((OPC['FIXUPR'], len(runs), j - i, 0)); runs.extend((x[0], x[1], x[2]) for x in ins[i:j]); i = j
        else:
            out.append(ins[i]); i += 1
    return out


def unfold_fixups(ins, runs):
    out = []
    for x in ins:
        if x[0] == OPC['FIXUPR']: out += [(o, a, b, 0) for (o, a, b) in runs[x[1]:x[1] + x[2]]]
        else: out.append(x)
    return out


def export_step(s, path, nw, ops_list, step=0, fuse=True, fixr=False):
    assert not any(a.name == 'fa_end' for a in s.actions), 'sched.kv_release fa_end is a host-model option and cannot be exported'
    items = s.meta['items']; gops = s.meta['gops']
    fa_early = bool(s.meta.get('fa_early'))
    w0acts = [s.actions[a] for a in s.threads['w0'] if s.actions[a].step == step]
    w0pos = {x.name: j for j, x in enumerate(w0acts)}
    n_fixwait = 0
    agent_ord = collections.defaultdict(list)   # item id -> chain ordinals of its agent DMAs in the trace (same measure as the ordinals of the WAIT_HW instructions)
    n_ag = 0
    for a_id in s.threads['agent']:
        a_ = s.actions[a_id]
        if a_.kind == 'dma':
            n_ag += 1; agent_ord[int(re.search(r'#(\d+)', a_.name).group(1))].append(n_ag)
    NI = len(items)
    xc = s.meta.get('nsteps', 1) > 1
    P = s.meta.get('xcont_items', 0)
    tail_at = 0
    ctr = {('c:w%d' % i): i for i in range(nw)}
    ctr['c:agent'] = nw
    ctr['c:main'] = nw + 1
    prog = {}
    fixruns = []
    tagre = re.compile(r'@(\d+)')
    for t in ['w%d' % i for i in range(nw)] + ['agent']:
        acts = [s.actions[a] for a in s.threads[t] if s.actions[a].step == step]
        mark = {}
        seg = []   # (s tag, instruction list)
        tags = []
        for a in acts:
            m = tagre.search(a.name) if a.kind in ('op', 'dma') and a.thread != 'agent' else None
            tags.append(int(m.group(1)) if m else None)
        # waits / flush / inval belong to the next tagged action, signals to the previous one
        cur = [None] * len(acts)
        nxt = None
        for i in range(len(acts) - 1, -1, -1):
            if tags[i] is not None: nxt = tags[i]
            cur[i] = nxt
        prv = None
        for i in range(len(acts)):
            if tags[i] is not None: prv = tags[i]
            if acts[i].kind == 'signal': cur[i] = prv
            if acts[i].kind == 'op' and tags[i] is None: cur[i] = prv if prv is not None else nxt
        ins = []
        last = -1
        def close(upto):
            nonlocal last
            while last < upto:
                last += 1
                ins.append((OPC['SEGEND'], last, 0, 0)) if t != 'agent' else None
        for i, a in enumerate(acts):
            mark[i] = len(ins)
            g = cur[i]
            if t != 'agent' and g is not None and g > last + 0:
                # close every segment before g (a worker has an empty segment for ops it has no instruction in)
                while last < g - 1:
                    last += 1
                    ins.append((OPC['SEGEND'], last, 0, 0))
            if a.kind == 'wait':
                if a.tok.startswith('j:'):
                    continue
                if a.tok.startswith('hw:'):
                    if a.tok == 'hw:w0':
                        assert t == 'w0', 'non-owner wait on the fix-up chain'
                        continue
                    ins.append((OPC['WAIT_HW'], a.need, 0, 0))
                else:
                    kb = fa_wait_block(acts, i, t, w0acts, w0pos) if fa_early else None
                    if kb is not None:
                        # c = block | hw ordinal of the block's V item << 8: when the block holds no row the runtime still waits for the K/V DMA of the block (the c:w0 wait implied it through w0's own wait)
                        lo_ = step * NI + 1   # the items of step n are issued at the ordinals [n * N + 1, (n + 1) * N] (the head of step n by the tail of step n - 1)
                        cand = [o for o in agent_ord[kb[1]] if lo_ <= o < lo_ + NI]
                        assert len(cand) == 1 and cand[0] < (1 << 23), (' of item', kb[1], cand)
                        o_ = cand[0]
                        ins.append((OPC[''], ctr[a.tok], a.need, kb[0] | (o_ << 8))); n_fixwait += 1
                    else:
                        ins.append((OPC['WAIT_SW'], ctr[a.tok], a.need, 0))
            elif a.kind == 'signal':
                if a.tok.startswith('j:'):
                    continue
                ins.append((OPC['SIGNAL'], ctr[a.tok], 0, 0))
            elif a.kind == 'dma':
                k = int(re.search(r'#(\d+)', a.name).group(1))
                if t == 'agent':
                    ins.append((OPC['DMA2D'] if a.name.endswith('|2d-576') else OPC['DMA'], k, 0, 0))
                else:
                    ins.append((OPC['FIXUP'], k, 0, 0))
            elif a.kind == 'op':
                if t == 'agent':
                    if a.name.startswith('gemv '):   # the agent as a tile consumer (same kernel, run inside the agent hook)
                        ins.append((OPC['CONSUME2'], int(re.search(r'#(\d+)', a.name).group(1)), 0, 0))
                    continue
                if a.name.startswith('fixwait'):
                    continue
                ks = [int(x) for x in re.findall(r'#(\d+)', a.name)]
                for k in ks:
                    ins.append((OPC['CONSUME2'], k, 0, 0))
        if t != 'agent':
            while last < len(gops) - 1:
                last += 1
                ins.append((OPC['SEGEND'], last, 0, 0))
        if xc and t == 'agent':
            dmas = [i for i, a in enumerate(acts) if a.kind == 'dma']
            assert len(dmas) == len(items), (len(dmas), len(items))
            i0 = dmas[len(items) - P]
            while i0 > 0 and acts[i0 - 1].kind in ('wait', 'inval'): i0 -= 1
            tail_at = mark[i0]
            ins.append((OPC['LOOP'], 0, 0, 0))
        else:
            ins.append((OPC['END'], 0, 0, 0))
        if t != 'agent' and fuse:
            norm = order_waits(ins); f = fuse_pairs(norm); assert unfuse(f) == norm; ins = f
            if fixr:
                g = fold_fixups(ins, fixruns); assert unfold_fixups(g, fixruns) == ins; ins = g
        prog[t] = ins
    # main-thread signals of the c:main counter (consumed by the agent): after the quant of a planned GEMV (flag 1) or after the end of a local op (flag 2)
    name2idx = {o.name: o.idx for o in ops_list}
    nops = max(o.idx for o in ops_list) + 1
    msig = [0] * nops
    macts = [s.actions[a] for a in s.threads['main'] if s.actions[a].step == step]
    for i, a in enumerate(macts):
        if a.kind == 'signal' and a.tok == 'c:main' and i > 0:
            j = i - 1
            while j > 0 and macts[j].kind in ('flush', 'inval', 'wait', 'signal'): j -= 1
            pa = macts[j]
            nm = pa.name[6:] if pa.name.startswith('quant ') else pa.name
            if nm in ('dsp_begin', 'dsp_stop'): continue   # begin and stop are the counter's own ranks 1 and NMSIG + 2 (non-xcont tables end with dsp_stop)
            if nm in name2idx: msig[name2idx[nm]] |= 1 if pa.name.startswith('quant ') else 2
            else: raise AssertionError('c:main signal after unmapped action %r' % pa.name)
    ctrT = [0] * 8
    if xc:
        for a in s.actions:
            if a.step == step and a.kind == 'signal' and a.tok.startswith('c:'):
                ctrT[ctr[a.tok]] += 1
        nbegin = sum(1 for a in macts if a.kind == 'signal' and a.tok == 'c:main')
        assert nbegin == ctrT[nw + 1]
        assert ctrT[nw + 1] == sum(bin(x).count('1') for x in msig) + 1, ('c:main signals per step', ctrT[nw + 1], sum(bin(x).count('1') for x in msig))
    # main-thread completion waits on the agent chain (static rows read by a main action: the folded norm in the GEMV prologue = quant, or the unfolded output norm)
    mhw = [0] * nops
    stat = s.meta.get('stat') or []
    cons_of = {}
    for (k_, nrm, cons) in stat:
        cons_of.setdefault(cons, []).append(k_)
    for i, a in enumerate(macts):
        if a.kind == 'wait' and a.tok == 'hw:agent':
            j = i + 1
            while j < len(macts) and macts[j].kind in ('wait', 'inval', 'flush'): j += 1
            pa = macts[j]
            nm = pa.name[6:] if pa.name.startswith('quant ') else pa.name
            assert nm in name2idx and name2idx[nm] in cons_of, ('main agent-chain wait before an action that reads no static row', pa.name)
            mhw[name2idx[nm]] = max(mhw[name2idx[nm]], a.need)
    for cons in cons_of:
        assert mhw[cons], ('static row of op %d without a main wait (the IR implied it by an earlier wait)' % cons)
    item_g = [it['g'] for it in items]
    order = ['w%d' % i for i in range(nw)] + ['agent']
    with open(path, 'w') as f:
        f.write('// generated by sched/tools/schedir/export_step.py: do not edit\n#pragma once\n#include <stdint.h>\n')
        f.write('#define STEP_ISLOT_BYTES %d   // both private input slots (plan step.varm), taken from the ring\n' % s.meta.get('islot_bytes', 0))
        f.write('#define STEP_CUR_BYTES %d   // FACUR current-row area (K slot, V slot, zero row: 3 x 2 KiB VTCM), taken from the ring\n' % s.meta.get('cur_bytes', 0))
        if s.meta.get('sync_group'):
            f.write('#define STEP_SYNC_GROUP %d // plan stream.sync_group the table was generated with (bind reason 21; task 2.4b)\n' % s.meta['sync_group'])
        if s.meta.get('fa_cur'):
            f.write('#define STEP_FA_CUR 1   // plan kernels.fa_cur (FACUR): the table has no K/V fix-up and no worker waits for w0; the runtime must attend over the cached rows and merge the current row (md_f2 bit 30), a plan without it is a fatal bind error (reason 20)\n')
        if fa_early:
            f.write('#define STEP_FA_EARLY 1 // plan kernels.fa_early: rope_k / set_rows run inside the FA job on w0; the workers\' waits for the fix-up of a block without a row are conditional\n')
        f.write('#define STEP_KV_AFTER %d   // plan sched.kv_after: the K/V blocks follow all qkv tile rows in the stream (a plan with another value is a fatal bind error)\n#define STEP_KV_SLOTS %d\n#define STEP_KV_RAW %d   // plan sched.kv_order raw: the K/V blocks are issued behind SET_ROWS from the live cache, no fix-up (ablation; another value is a fatal bind error)\n' % (s.meta.get('kv_after', 0), s.meta.get('kv_slots', 0), s.meta.get('kv_raw', 0)))
        f.write('#define STEP_FA_FIXUP %d   // plan sched.fa_fixup: 1 = interleave (w0 fixes block b up directly before FA block b), 0 = batch (all fix-ups of a resident layer first); another plan value is a fatal bind error (reason 19)\n' % s.meta.get('fa_fixup', 0))
        f.write('#define STEP_NW %d\n#define STEP_NITEMS %d\n#define STEP_NGOPS %d\n#define STEP_RING_UNITS %d\n#define STEP_NKV %d\n' % (
            nw, len(items), len(gops), s.meta['ring_units'], s.meta['n_kv']))
        for i, t in enumerate(order):
            f.write('static const uint32_t step_prog_%d[] = {%s};\n' % (i, ','.join(str(x) for ins in prog[t] for x in ins)))
        if fixr and fixruns:
            f.write('#define STEP_NFIXR %d   // entries of step_fixr (FIXUPR runs of w0)\nstatic const uint32_t step_fixr[] = {%s};\n' % (len(fixruns), ','.join(str(x) for e in fixruns for x in e)))
        f.write('static const uint32_t * const step_progs[] = {%s};\n' % ','.join('step_prog_%d' % i for i in range(len(order))))
        f.write('static const uint32_t step_prog_len[] = {%s};\n' % ','.join(str(len(prog[t]) * 4) for t in order))
        f.write('static const uint32_t step_item_off[] = {%s};\n' % ','.join(str(it['off']) for it in items))
        f.write('static const uint32_t step_item_bytes[] = {%s};\n' % ','.join(str(it['bytes']) for it in items))
        f.write('static const uint8_t step_item_kv[] = {%s};   // 1 = K/V block of an FA (not a weight tile row)\n' % ','.join('1' if it['kv'] else '0' for it in items))
        f.write('static const uint8_t step_item_2d[] = {%s};\n' % ','.join('1' if it['form'] == '2d-576' else '0' for it in items))
        if xc:
            f.write('#define STEP_XCONT 1\n#define STEP_XCONT_P %d\n#define STEP_AGENT_TAIL %d   // word index of the tail section (prefetch of the next step) in the agent program\nstatic const uint32_t step_ctr_t[8] = {%s};   // signals of every counter per step\n' % (P, tail_at * 4, ','.join(str(x) for x in ctrT)))
        f.write('#define STEP_NMSIG %d   // main-thread signals of the c:main counter between begin (1) and stop (STEP_NMSIG + 2)\n' % sum(bin(x).count('1') for x in msig))
        f.write('#define STEP_NOPS %d\nstatic const uint8_t step_main_sig[] = {%s};\n' % (nops, ','.join(str(x) for x in msig)))
        f.write('static const uint16_t step_item_gop[] = {%s};\n' % ','.join(str(x) for x in item_g))
        if s.meta.get('attf'):                                     # option 3: md_attf_decide code the table was generated for, per op (1 deferred RoPE, 4 the dispatch at SET_ROWS V); md_ss_attf_check dies on another decision
            at = [0] * nops
            for j, grp in s.meta['attf'].items():
                at[grp[0]] = at[grp[1]] = 1; at[j] = 4
            f.write('#define STEP_ATTF 1\nstatic const uint8_t step_attf[] = {%s};\n' % ','.join(str(x) for x in at))
        if stat:
            sp = s.meta.get('static') or {}
            f.write('#define STEP_SD %d   // SD: static rows in the stream placement (bit 0), gamma streamed (bit 1), rope factors resident (bit 4); md_ss_check compares it with the plan (md_sd)\n' % (1 | 2 | (16 if sp.get('rope_ff') == 'resident' else 0)))
            f.write('#define STEP_STATIC_BYTES %d   // SD: resident static area (vtcm.static), taken from the ring\n' % s.meta.get('static_bytes', 0))
            f.write('#define STEP_NSTAT %d\nstatic const uint32_t step_stat[][3] = {%s};   // SD: item id, norm op (its src 1 is the row), consumer op\n' % (len(stat), ','.join('{%d,%d,%d}' % x for x in stat)))
            f.write('static const uint32_t step_main_hw[] = {%s};   // SD: completion ordinal (as WAIT_HW) the main thread waits for before op i reads its static row (0 = none)\n' % ','.join(str(x) for x in mhw))
        pos = {i: k for k, i in enumerate(s.meta['issue_ids'])}   # item id -> position in the stream
        gend = [max(pos[i] for i in range(g['first'], g['first'] + g['n'])) + 1 for g in gops]
        f.write('// number of descriptors issued (counted from the begin of the step) when the last item of planned op g has been issued: its stream is complete when this many have completed\n')
        f.write('static const uint32_t step_gop_end[] = {%s};\n' % ','.join(str(x) for x in gend))
        f.write('// planned ops in execution order: kind (0 GEMV, 1 FA K/V), first item, item count, K (GEMV) / blocks (FA), weights\n')
        f.write('static const uint32_t step_gop[][6] = {%s};\n' % ','.join('{%d,%d,%d,%d,%d,%d}' % (
            0 if g['kind'] == 'gemv' else 1, g['first'], g['n'], g.get('K', 0), len(g.get('nws', [])), (g['nws'][0] if g.get('nws') else 0)) for g in gops))
    return {t: len(prog[t]) for t in order}, n_fixwait


def gate_mutant(s2, ops_list, nw, st, s_ref, workdir, check=True):
    """audit of an exporter-defect mutant for the verifier campaigns: s2 is the (mutated) IR that was exported, s_ref the generator's IR. Writes header + sidecar of s2 into workdir and returns the readback result
    (keys: ok, code, reason, identity, checker, static_reject): the checker on the readback IR is the 'static' layer, the identity with s_ref the 'identity' layer."""
    import readback_step as RB
    h = os.path.join(workdir, 'mut.h'); export_step(s2, h, nw, ops_list, st)
    dig = RB.rb_dump(s2, ops_list, nw, st, h + '.rb.gz'); open(h, 'a').write('// rb sha256 %s\n' % dig)
    return RB.readback(h, s_ref, check_semantics=check, strict_identity=False)


def gate_export(s, ops_list, nw, st, path, keep=False):
    """the export gate (readback_step.py): the written header is read back against the sidecar description of the generator IR; a failure stops the export with the reason code (RB0-RB4). keep=True leaves the sidecar
    `<path>.rb.gz` and the digest line in the header (self-describing header); otherwise the header is unchanged and the sidecar is removed after the check."""
    import readback_step as RB
    tmp = path + '.rbtmp.h'; sc = tmp + '.rb.gz'
    dig = RB.rb_dump(s, ops_list, nw, st, sc)
    open(tmp, 'w').write(open(path).read() + '// rb sha256 %s\n' % dig)
    try:
        r = RB.readback(tmp, s, check_semantics=False)
    finally:
        pass
    if not r['ok']:
        raise SystemExit('EXPORT GATE %s: %s' % (r['code'], r['reason']))
    if keep:
        os.replace(sc, path + '.rb.gz'); os.replace(tmp, path)
    else:
        os.remove(sc); os.remove(tmp)
    return r


def gen_for_export(plan, max_layers=None):
    """a plan with stream.xcont exports the steady state of a three-step trace (step 1: its head was issued by step 0, its tail prefetches step 2)"""
    xc = bool(plan['stream'].get('xcont'))
    s, ops = gen_step(plan, max_layers=max_layers, nsteps=3 if xc else 1)
    s.meta['vtcm_bytes'] = plan['vtcm']['bytes']   # capacity for rule C5 in the readback gate (taken from the generator's IR, never from the sidecar)
    return s, ops, (1 if xc else 0)


if __name__ == '__main__':
    ARGS = [a for a in sys.argv if not a.startswith('--')]
    plan = json.load(open(ARGS[1]))
    s, ops, st = gen_for_export(plan, int(ARGS[3]) if len(ARGS) > 3 else None)
    if st:   # steady-state check: steps 0 and 1 have the same signal count on every counter
        import collections
        for k in (0, 1):
            c = collections.Counter(a.tok for a in s.actions if a.step == k and a.kind == 'signal' and a.tok.startswith('c:'))
            if k == 0: c0 = c
        assert c == c0, (dict(c0), dict(c))
    print(export_step(s, ARGS[2], n_workers(plan), ops, st, fixr='--fixr' in sys.argv), s.meta['n_items'], s.meta['n_gops'])
    if '--no-gate' not in sys.argv:
        r = gate_export(s, ops, n_workers(plan), st, ARGS[2], keep='--keep-rb' in sys.argv); print('export gate:', r['code'], r['reason'])
