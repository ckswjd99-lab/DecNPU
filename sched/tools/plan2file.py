#!/usr/bin/env python3
""": memsched Plan -> plan file ("mdplan" v1 JSON) executed by the memdec runtime (GGML_HEXAGON_MDPLAN=<file>, loader
runtime/llama.cpp/ggml/src/ggml-hexagon/md-plan.cpp, which validates the plan and configures the DSP side).

  plan2file.py PRESET|plan.json --gguf G --n-kv N [-o OUT]          hand plan (ms/s3.py name, e.g. M8B, P17M8) or Plan json
  plan2file.py --schedule --gguf G --n-kv N [--late-mib M] [-o OUT] run the scheduler (knob space = + split layout
                                                                    K/V records + lm_head last), emit its plan
  options: --check  run the runtime's own loader (host-native build of md-plan.cpp) on the file and print the resolved keys
           --procs P  scheduler worker processes (default 32)

Plan -> file mapping (all decisions explicit, nothing implied by the runtime defaults):
  agent / dedicated            threads.agent off | dedicated | shared; threads.agent_thread = n-1 (the runtime's DMA agent)
  fa_threads / fa_balance      threads.fa 6 | 5, threads.fa_balance contig | gqa
  ring                         vtcm.ring (bytes); vtcm.bytes = 8 MiB (VTCM partition: ring + op area [+ resident K/V])
  dec_reserve vtcm.decode_reserve (bytes;: reserve of the decode graphs, MDPFDEC + MDRING DECKP | BIG2)
  fa_resident / kv_chain       stream.kv per-thread | fa0 | agent-chain | records
  qcap / shared_cap / agent_tiles / xcont   stream.*
  layout / wdesc / lm_desc     stream.layout tiled | split, stream.desc {lm_head, fast, slow} in 2d-tile | 2d-576 | 1d,
                               stream.regions = map when fast != slow (8 MiB-chunk map measured at startup)
  gemv_kernel / fa_kernel / fa_fallback      kernels.gemv / kernels.fa / kernels.fa_fallback
  fa_x                         kernels.fa_body x | stock (memdec FA exact ILP block bodies, MDF2 0xfe0000)
  fuse_*                       fuse [norm, glu, rope, sr, att]
  spec / warm / tail_defer     step.spec / step.warm / step.tail defer | stock (TAIL: MDF2 0x18)
  dirty_hi                     host.dirty_scan hi | full (TAIL: MDF2 0x4000000)
  host_* / ovh / placement     host.reuse/poll/greedy, host.fastdirty+rowdirty (ovh != base), host.oppf (any fusion: the fused
                               cost sets were measured with it), host.oppoll, host.alloc weights-first, host.head last
Model-dependent rules (bo2 GQA pairs, rope/att need q/k norm, MDT1D=3 tile-row <= 64 KiB) are checked by the loader against
the "model" block, which the runtime in turn checks against the loaded weights."""
import sys, os, json, argparse, subprocess, hashlib
from dataclasses import replace, asdict
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from ms import plan as P, graph as G, hw as H, sched as SC, s3, v75

MIB, KIB = 1 << 20, 1 << 10
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
RT = os.path.join(REPO, 'runtime', 'llama.cpp')
CHECK_BIN = os.path.join(os.environ.get('MDPLAN_TMP', '/tmp'), f'mdplan_check_{os.getuid()}')


def max_trow(cfg):
    return 18 * max(cfg.d_ff, cfg.d_model, cfg.n_head * cfg.head_dim)   # Q4_0 tile-row = K/32 x 576 B


def model_block(cfg):
    return dict(name=cfg.name, arch=cfg.arch, n_layer=cfg.n_layer, d_model=cfg.d_model, d_ff=cfg.d_ff, n_head=cfg.n_head,
                n_head_kv=cfg.n_head_kv, head_dim=cfg.head_dim, vocab=cfg.vocab, qk_norm=cfg.qk_norm, max_trow_bytes=max_trow(cfg))


def descs(p):
    lm = {'1d': '1d', 'split': 'split'}.get(p.lm_desc, '2d-tile')
    if p.layout == 'split':
        fast, slow = {'2d': ('2d-576', '2d-576'), '1d': ('1d', '1d'), '1d-late': ('2d-576', '1d')}[p.wdesc]
    else:
        fast, slow = {'2d': ('2d-tile', '2d-tile'), '1d': ('1d', '1d'), '1d-late': ('2d-tile', '1d')}[p.wdesc]   # 1d-late: rejected by the loader
    return dict(lm_head=lm, fast=fast, slow=slow)


def to_file(p, cfg, n_kv, pred=None, extra_meta=None):
    NT = v75.NT if V75 else 6
    notes = []
    if p.warm_start: notes.append('warm_start (simulator: ring prefill + layer-0 warm-up) has no runtime equivalent; dropped (MDXCONT covers the prefill)')
    if p.last_fuse: notes.append('last_fuse has no runtime equivalent; dropped')
    if p.layout == 'split' and p.wdesc != '1d' and p.wrow != 576:
        notes.append(f'wrow {p.wrow} (S4 validation knob): the plan-file runtime implements 576-B rows only; emitted as 2d-576')
    if p.fuse_att and not (p.fuse_rope and p.fuse_sr) and cfg.qk_norm:
        notes.append('fuse_att without rope/sr: emitted as is; the loader rejects it (MDF_ATT needs the ROPE/SR-fused ops)')
    kv = 'per-thread' if (not p.fa_resident or p.fa_kernel == 'hmx') else {'fa0': 'fa0', 'agent': 'agent-chain', 'records': 'records'}[p.kv_chain]
    d = descs(p)
    fu = [n for k, n in (('fuse_norm', 'norm'), ('fuse_glu', 'glu'), ('fuse_rope', 'rope'), ('fuse_sr', 'sr'), ('fuse_att', 'att')) if getattr(p, k)]
    f = {
        'mdplan': 1,
        'name': p.name,
        'n_kv': n_kv,
        'model': model_block(cfg),
        'threads': dict(n=NT, agent=('dedicated' if p.dedicated else 'shared') if p.agent else 'off', agent_thread=NT if p.agentx else NT - 1,
                        fa=(NT if (p.fa_threads == 6 or p.agentx) else NT - 1) if p.agent else NT, fa_balance=p.fa_balance if p.agent else 'contig',
                        **({'agentx': True} if p.agentx else {})),
        'vtcm': dict(bytes=8 * MIB, ring=p.ring if p.agent else 0, fa_scratch='compact' if p.fa_compact else 'stock',
                     **({'decode_reserve': p.dec_reserve} if p.dec_reserve else {})),
        'stream': dict(order='op', kv=kv, qcap=p.qcap if p.agent else 0, shared_cap=p.shared_cap, tmax=256,
                       agent_tiles=p.agent_tiles if p.agent else True, xcont=p.xcont, layout=p.layout, desc=d,
                       regions='map' if d['fast'] != d['slow'] else 'none',
                       **({'prewalk': dict(PREWALK)} if p.prewalk else {})),
        'kernels': dict(gemv='md4p' if (p.gemv_pair and p.gemv_kernel == 'md4') else p.gemv_kernel, fa=p.fa_kernel, fa_fallback=p.fa_fallback, fa_body='x' if p.fa_x else 'stock',
                        **({'kvl': {k: getattr(p, f) for k, f in (('fa_qk', 'kvl_fa_qk'), ('fa_pv', 'kvl_fa_pv'), ('gemv', 'kvl_gemv'), ('rmsnorm', 'kvl_rms'), ('swiglu', 'kvl_swiglu'), ('fa_qk64', 'kvl_fa_qk64'), ('fa_pv64', 'kvl_fa_pv64'), ('add', 'kvl_add')) if getattr(p, f)}} if any((p.kvl_fa_qk, p.kvl_fa_pv, p.kvl_gemv, p.kvl_rms, p.kvl_swiglu, p.kvl_fa_qk64, p.kvl_fa_pv64, p.kvl_add)) else {})),
        'fuse': fu,
        'step': dict(spec=p.spec, warm=p.warm, tail='defer' if p.tail_defer else 'stock', **({'tail_fast': True} if (p.tail_defer and n_kv <= 256) else {})),   # LLAMA: FASTACK | FILL0 measured -13 us at n_kv 256, none at 1024
        # v75: host polling on (DEV2: -1.3 ms/token); the dev2 version of this line commented out `fastdirty=...` (an inline comment before it), so the v75 plan files lacked FASTDIRTY
        'host': dict(reuse=p.host_reuse, poll=(p.host_poll and not p.spec) or bool(V75), greedy=p.host_greedy, oppoll=not p.spec or bool(V75), fastdirty=p.ovh != 'base',
                     rowdirty=p.ovh != 'base', oppf=bool(fu), alloc='weights-first' if (p.placement == 'weights-first' or p.layout == 'split') else 'default',
                     head='last' if p.placement == 'lm-last' else 'first', dirty_scan='hi' if p.dirty_hi else 'full'),
        'memsched': dict(plan=asdict(p), notes=notes, **(extra_meta or {})),
    }
    if p.sr_all or p.kvs_all or p.keepl2 or PROTO_CUR or p.tail_defer:   # Q4B: q4b-build runtime options + the current measurement standard
        f2 = (4 if p.keepl2 else 0) | (0xc0 if p.sr_all else 0) | (0x100 if p.kvs_all else 0)   # (FACOMPACT 0x10000: vtcm.fa_scratch)
        f['extra'] = {'GGML_HEXAGON_MDPWR': '1', 'GGML_HEXAGON_MDF2': hex(f2)} if PROTO_CUR else {'GGML_HEXAGON_MDF2': hex(f2)}
    if pred: f['memsched']['pred'] = pred
    return f


def loader_sources(rt=None):
    """every local file the host loader check compiles: mdplan_check.cpp and the quoted #include closure (md-plan.cpp, md-plan.h, kvl-ids.h, kvl-plan.h,
    kvl-devclass.h,...; after 9a87391d: kvl-plan.h / kvl-devclass.h were still outside the key). Sorted, so a cache key over their bytes
    is stable; a missing include is skipped (the compiler reports it)."""
    import re as _re
    rt = rt or RT
    todo, seen = [os.path.join(rt, 'tools', 'memdec', 'mdplan_check.cpp')], []
    while todo:
        f = os.path.normpath(todo.pop())
        if f in seen or not os.path.exists(f):
            continue
        seen.append(f)
        for inc in _re.findall(r'^\s*#\s*include\s+"([^"]+)"', open(f, errors='replace').read(), _re.M):
            todo.append(os.path.join(os.path.dirname(f), inc))
    return sorted(seen)


def build_check():
    src = [os.path.join(RT, 'tools', 'memdec', 'mdplan_check.cpp'), os.path.join(RT, 'ggml', 'src', 'ggml-hexagon', 'md-plan.cpp')]
    dep = loader_sources()   # (9a87391d) +: the whole compiled-in include closure counts (kvl-ids.h: a stale id table refuses new kvl ids)
    if not os.path.exists(CHECK_BIN) or any(os.path.getmtime(s) > os.path.getmtime(CHECK_BIN) for s in dep):
        subprocess.run(['g++', '-O1', '-std=c++17', '-DMD_PLAN_STANDALONE', src[0], '-o', CHECK_BIN], check=True)
    return CHECK_BIN


def check(path):
    """resolve a plan file with the runtime loader; returns (ok, env words, stderr)"""
    r = subprocess.run([build_check(), path], capture_output=True, text=True)
    return r.returncode == 0, r.stdout.split(), r.stderr


# stream.prewalk parameters: one 64-B row per 64 KiB (the warm unit of the leaf bench), probe cursor
# 1 MiB ahead (0.25-4 MiB measured equal), one probe descriptor per 768 KiB (12 rows; 128 / 256 KiB lose, 512 KiB / 1 MiB slightly),
# probes over every weight chunk incl. the map's fast ones (all: -0.07 / -0.09 ms in three sessions; not modelled)
PREWALK = dict(stride=65536, dist=1048576, seg=786432, all=True)
V75 = None          # --arch v75: compute scale k_hvx of the OnePlus 12 model (ms/v75.py) or None (S25+ model)
PROTO_CUR = False     # Q4B --proto-cur: model the current measurement standard (DDR perf mode) and emit MDPWR=1 in the plan


def load_map(path):
    """Q4B --map-json: {"boundary_mib": B, "maps": ["..S..", ...]} = global 4 KiB-leaf boundary over the concatenated weight buffers +
    the 8 MiB-chunk map of each buffer (memdec-map / memdec-mapx); scheduler input for models with several weight buffers"""
    j = json.load(open(path))
    return H.AddrMap.multi(j['boundary_mib'] * MIB, j['maps'])


def schedule(cfg, n_kv, late_mib=380.0, procs=32, log=print, amap=None, ring=False, tail=False, leaf=False, multistart=False):
    """ scheduler in the knob space; address map: weight-buffer offsets >= late_mib MiB are slow
    the multi-buffer map amap (Q4B; also enables the Q4B knobs sr_all / kvs_all / keepl2)"""
    SC.M7 = True; SC.M9 = True; SC.OBJ = s3.obj; SC.EXTRA_CAUSES = s3.host_cause; SC._W.clear(); SC._W['fa_q8'] = None
    SC.HW_KW.clear(); SC.AMAP = amap if amap is not None else H.AddrMap(late_mib * MIB if late_mib is not None else float('inf'))
    if V75: v75.install(V75); SC.AMAP = amap if amap is not None else v75.amap()
    SC.Q4B = amap is not None
    SC.RING = ring; SC.TAIL = tail or ring; SC.LEAF = leaf   # LLAMA: decode reserve / TAIL / LEAF knob spaces (Qwen3-4B adopted set)
    if PROTO_CUR and not V75: SC.HW_KW['proto_bw'] = 74.95 / 72.15
    p, T, att, traj, n_eval = SC.schedule(cfg, n_kv, start=SC.STOCK, log=log, procs=procs)
    # LLAMA: multi-start. The greedy cause-driven search stops in a local optimum when a good plan needs several coordinated moves
    # (8B n_kv 1024: g2 / per-thread K/V at 65.0 ms vs 62.6 ms from the n_kv 256 plan). Also search from the plan of the other design point.
    if multistart:
        hw0 = H.HW(**SC.HW_KW)
        alt = 1024 if n_kv <= 256 else 256
        pa, _, _, _, _ = SC.schedule(cfg, alt, start=SC.STOCK, log=lambda s: None, procs=procs)
        if SC.feasible(cfg, n_kv, pa, hw0):
            p2, T2, att2, traj2, n2 = SC.schedule(cfg, n_kv, start=pa, log=lambda s: None, procs=procs)
            if T2 < T: log('multi-start: seed from the n_kv %d plan: %.0f us -> %.0f us' % (alt, T, T2)); p, T, att, traj, n_eval = p2, T2, att2, traj2, n_eval + n2
    w = s3.predict(cfg, n_kv, p, amap=SC.AMAP, hw=H.HW(**SC.HW_KW))
    pred = dict(tpot_us=w['tpot'], dec_us=w['dec'], head_us=w['head'], bound_ms=s3.bound_ms(cfg, n_kv)[0], late_mib=late_mib,
                n_eval=n_eval, assumed=w['assumed'], sim_notes=w['notes'],
                traj=[dict(it=x['it'], cause=x.get('cause'), move=x['move'], tpot_us=x['T']) for x in traj])
    return replace(p, name=f'memsched_{cfg.name}_{n_kv}'), pred


def main():
    a = argparse.ArgumentParser()
    a.add_argument('src', nargs='?'); a.add_argument('--gguf', required=True); a.add_argument('--n-kv', type=int, required=True)
    a.add_argument('-o', '--out'); a.add_argument('--schedule', action='store_true'); a.add_argument('--late-mib', type=float, default=380.0)
    a.add_argument('--procs', type=int, default=32); a.add_argument('--check', action='store_true'); a.add_argument('--name')
    a.add_argument('--map-json'); a.add_argument('--proto-cur', action='store_true')
    a.add_argument('--arch', choices=['v79', 'v75']); a.add_argument('--k-hvx', type=float, help='v75 compute scale (default: profile/v75/v75_model.json)')
    a.add_argument('--ring', action='store_true'); a.add_argument('--tail', action='store_true'); a.add_argument('--leaf', action='store_true'); a.add_argument('--multistart', action='store_true')
    o = a.parse_args()
    global PROTO_CUR, V75
    PROTO_CUR = o.proto_cur
    if o.arch == 'v75': V75 = o.k_hvx or json.load(open(os.path.join(HERE, '..', 'profile', 'v75', 'v75_model.json')))['k_hvx']
    amap = load_map(o.map_json) if o.map_json else None
    cfg = G.cfg_from_gguf(o.gguf, os.path.basename(o.gguf).replace('.gguf', ''))
    pred = None
    if o.schedule:
        plan, pred = schedule(cfg, o.n_kv, o.late_mib, o.procs, log=lambda s: print('[memsched]', s, file=sys.stderr, flush=True), amap=amap, ring=o.ring, tail=o.tail, leaf=o.leaf, multistart=o.multistart)
    elif o.src and os.path.exists(o.src):
        plan = P.Plan(**{k: v for k, v in json.load(open(o.src)).items() if k in P.Plan.__dataclass_fields__})
    else:
        plan = replace(getattr(s3, o.src), name=o.src)
        pred = {k: v for k, v in s3.predict(cfg, o.n_kv, plan, amap=amap or H.AddrMap(o.late_mib * MIB),
                                            hw=H.HW(proto_bw=74.95 / 72.15 if PROTO_CUR else 1.0)).items() if k in ('tpot', 'dec', 'head')}
        pred = dict(tpot_us=pred['tpot'], dec_us=pred['dec'], head_us=pred['head'], late_mib=o.late_mib)
    if o.name: plan = replace(plan, name=o.name)
    f = to_file(plan, cfg, o.n_kv, pred, dict(gguf=os.path.basename(o.gguf)))
    out = o.out or os.path.join(os.getcwd(), f'{plan.name}.json')
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump(f, open(out, 'w'), indent=1)
    print(out)
    if o.check:
        ok, env, err = check(out)
        sys.stderr.write(err)
        print(' '.join(env) if ok else 'INFEASIBLE')
        sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
