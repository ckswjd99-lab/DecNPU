""" stage: the decode graph as the scheduler's input.

A graph file (`decode-graph/1`) holds the model configuration, the executed op list of one decode step (op kind, profile class, layer, weights with their
shapes and storage type, per-op metadata such as the state and own-DMA bytes), the per-op kernel options with their exactness class, and, when a batch
manifest is given, the manifest's fingerprint and op opcodes, so that a graph and the host batch it describes can be compared without a device.

The IR builder (gen_q35, later gen_ir) reads its ops only through load_graph; export_graph builds the file from the model configuration. keeps the
op list builder (sched/ms/q35.py build_decode_graph) as the producer, so the tables stay byte-identical (test_table_parity.py)."""
import json, os, sys, dataclasses
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from ms import graph as G
from ms import q35 as Q

FORMAT = 'decode-graph/1'

# kernel options per op kind and their exactness class (B bit-identical by construction, E exact math in another order, X not exact); the plan fields that
# select them are the transform parameters of section 5.2. The list is what the runtime implements today for Qwen3.5 step plans.
KERNELS = {
    'gemv': [dict(name='md4', cls='B', plan='kernels.gemv'), dict(name='md4_lm_c', cls='B', plan='kernels.lm_head=c', only='lm_head'),
             dict(name='md4_lm_p', cls='B', plan='kernels.lm_head=p', only='lm_head')],
    'fa': [dict(name='hmx', cls='B', plan='kernels.fa=hmx'), dict(name='hmx_kv_tiled', cls='B', plan='qwen35.kv_tiled')],
    'rms_norm': [dict(name='folded', cls='B', plan='fuse norm'), dict(name='norm_split', cls='B', plan='qwen35.norm_split')],
    'gdn': [dict(name='rec', cls='B', plan='qwen35.state records'), dict(name='rec_absorb', cls='B', plan='fuse gdnprep / gnorm')],
    'conv': [dict(name='unit', cls='B', plan='qwen35.conv_wb=unit'), dict(name='agent_wb', cls='B', plan='qwen35.conv_wb=agent')],
    'swiglu': [dict(name='serial', cls='B', plan='qwen35.act_huge off'), dict(name='folded', cls='B', plan='qwen35.act_huge')],
}

# host batch opcode of every op class (ggml-hexagon htp-ops.h numbering as the manifest records it): a manifest whose op list has another opcode is not this graph
OPCODE = {'rms_norm': 10, 'qk_norm': 10, 'out_norm': 10, 'gqkv': 6, 'qkv': 6, 'gate_up': 6, 'conv': 68, 'gdnprep': 69, 'gdn': 48, 'gnorm': 70, 'rownorm': 71,
          'gatemul': 72, 'sout+add': 8, 'down+add': 8, 'wo+add': 8, 'swiglu': 22, 'rope': 28, 'set_rows': 30, 'fa': 29, 'wo': 4, 'lm_head': 4, 'z': 4,
          'get_rows': 31, 'add': 1}


def export_graph(cfg, n_kv, z_sep=False, manifest=None):
    """graph dict of one decode step of the model configuration cfg (ms.q35.Q35Cfg) at n_kv positions"""
    ops = Q.build_decode_graph(cfg, n_kv, z_sep=z_sep)
    g = dict(format=FORMAT, model=dict(dataclasses.asdict(cfg), family=cfg.arch), n_kv=int(n_kv), z_sep=bool(z_sep),
             ops=[dict(idx=o.idx, name=o.name, kind=o.kind, layer=o.layer, cls=o.cls,
                       weights=[dict(name=w.name, K=w.K, N=w.N, qtype=w.qtype) for w in o.weights], meta=dict(o.meta),
                       kernels=[k for k in KERNELS.get(o.kind, []) if k.get('only') in (None, o.cls)]) for o in ops])
    if manifest:
        import arena as AR
        M = AR.Manifest(manifest)
        g['manifest'] = dict(path=os.path.relpath(manifest, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')),
                             n_ops=len(M.ops), n_tensors=len(M.tens), fingerprint='0x%08x' % M.fingerprint(),
                             opcodes=[o['op'] for o in M.ops], io_flags=sum(1 for t in M.tens if int(t.get('flags', 0)) & 0x300))
        if len(M.ops) != len(g['ops']):
            raise SystemExit('graph_io: manifest %s has %d ops, the graph %d (the host batch is not this graph)' % (manifest, len(M.ops), len(g['ops'])))
        bad = [(o['idx'], o['name'], mo['op']) for o, mo in zip(g['ops'], M.ops) if mo['op'] != OPCODE[o['cls']]]
        if bad:
            raise SystemExit('graph_io: manifest %s: %d ops have another opcode than their graph class, first %r (the host batch is not this graph)' % (manifest, len(bad), bad[:3]))
    return g


def load_graph(g):
    """(Q35Cfg, [ms.graph.Op]) from a graph dict or file path; refuses an unknown format"""
    if isinstance(g, str):
        with open(g) as f: g = json.load(f)
    if g.get('format') != FORMAT:
        raise SystemExit('graph_io: not a %s graph (format %r)' % (FORMAT, g.get('format')))
    m = {k: v for k, v in g['model'].items() if k != 'family'}
    cfg = Q.Q35Cfg(**m)
    ops = [G.Op(o['idx'], o['name'], o['kind'], o['layer'], o['cls'], weights=[G.Weight(w['name'], w['K'], w['N'], w['qtype']) for w in o['weights']],
                meta=dict(o['meta'])) for o in g['ops']]
    for i, o in enumerate(ops):
        if o.idx != i: raise SystemExit('graph_io: op %d has index %d (the op list must be in execution order)' % (i, o.idx))
    return cfg, ops


if __name__ == '__main__':   # graph_io.py PLAN.json OUT.json : export the graph of a plan (with its stream.sd_manifest when the plan has one)
    import gen_q35 as GQ
    plan = json.load(open(sys.argv[1]))
    cfg = GQ.q35_cfg(plan)
    Q._MODEL = cfg.name
    z = bool(Q.calib().get('z_sep', {}).get('nospec', False)) if cfg.ssm_heads else False   # z gather: a GDN-layer question only
    mp = (plan.get('stream') or {}).get('sd_manifest')
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..')
    g = export_graph(cfg, plan['n_kv'], z_sep=z, manifest=os.path.join(root, mp) if mp else None)
    json.dump(g, open(sys.argv[2], 'w'), indent=1)
    print('graph %s: %d ops, model %s, n_kv %d, z_sep %s%s' % (sys.argv[2], len(g['ops']), cfg.name, g['n_kv'], z, (', manifest fp ' + g['manifest']['fingerprint']) if mp else ''))
