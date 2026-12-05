"""VTCM arena for step-internal intermediates.

Input: a batch manifest (host dump GGML_HEXAGON_MDMANIFEST of the decode batch: buffers, tensor table, op list) and the arena size.
Output: an arena placement of every step-internal value, the per-op pointer table the DSP applies (index -> arena offset or its DDR address),
the list of step-internal groups that stay in DDR (each with its reason), and a C header for the DSP bind.

Model (value level; the host dedups ggml tensors by (address, shape), so one tensor index stands for several lifetimes, and views are separate
indices over the same bytes):
  op order     the batch order; inside one op every src read happens before the dst writes (an in-place op reads its input first).
  definition   one dst write of op i to the bytes [off, off + w) of its buffer (w = size; GDN_ROW0: the decode GATED_DELTA_NET with a state
               cache dst 1 writes only row 0 of dst 0, the state goes to dst 1, gated-delta-net-ops.c state_out_dma_base).
  use          a src read of op j: it uses every definition that currently covers a byte of its range; bytes covered by none are a step input.
  group        union of (definitions used by one read) and (a definition overwritten in part or whole by a later one while it is still used at or
               after that write: in-place ops, partial overwrites). A group keeps the DDR aliasing of its definitions exactly (each access at
               slot + (off - group.lo)), so views and in-place ops behave as in DDR and no arithmetic changes.
  step-internal group: every definition is written and read in this batch, no read in it includes step-input bytes, and none is a weight, a
               host input / output (MD_IN / MD_OUT, the last op's output = logits) or a state / cache object (STATE_SLOTS).
  live range   [first definition op, last use op] of a group (inclusive). Groups whose live ranges intersect never share arena bytes.
  pointer      for every op and every index it accesses: the address of the group of that access (arena) or the DDR address. Per index, the
               DSP applies only the changes, before the op runs. A folded (MD_SKIP) op's indices keep their address through the next op (checked).
A step-internal group that does not fit stays in DDR only if the plan declares it (vtcm.arena_ddr_ok: [{"name": <group name>, "why": ...}]);
otherwise the checker fails. Groups that are not step-internal are DDR by definition and listed with the reason.
usage: arena.py MANIFEST ARENA_BYTES [--plan PLAN.json] [--header OUT.h TAG] [--json OUT.json]
"""
import sys, os, re, json, hashlib, collections
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
HTP_OPS_H = os.path.join(HERE, '..', '..', '..', 'runtime', 'llama.cpp', 'ggml', 'src', 'ggml-hexagon', 'htp', 'htp-ops.h')
ALIGN = 128
TENSOR_WEIGHT, TENSOR_MD_IN, TENSOR_MD_OUT = 1 << 0, 1 << 8, 1 << 9
OPFLAGS_MD_MASK_DEFAULT = 0xff00


def opcodes(path=HTP_OPS_H):
    """enum htp_op from htp-ops.h -> {name: value}"""
    src = open(path).read()
    body = src[src.index('enum htp_op_code {'):]
    body = body[:body.index('};')]
    names, v = {}, -1
    for m in re.finditer(r'\b(HTP_OP_[A-Z0-9_]+)\s*(?:=\s*(\d+))?\s*,', body):
        v = int(m.group(2)) if m.group(2) else v + 1
        names[m.group(1)] = v
    return names


OPC = opcodes()
OPN = {v: k for k, v in OPC.items()}
# slots that hold step-external state / cache objects (src or dst index) -> never in the arena
STATE_SLOTS = {
    'HTP_OP_SET_ROWS': (('dst', 0),),
    'HTP_OP_GATED_DELTA_NET': (('dst', 1), ('src', 5), ('src', 6), ('src', 8)),
    'HTP_OP_MD_CONVSTEP': (('dst', 1), ('src', 0), ('src', 4)),
    'HTP_OP_MD_RSSYNC': (('dst', 0), ('dst', 1), ('src', 0), ('src', 1)),
    'HTP_OP_FLASH_ATTN_EXT': (('src', 1), ('src', 2), ('src', 3)),   # K / V cache views, mask (host)
}


class Manifest:
    def __init__(self, path):
        self.path = path
        self.bufs, self.tens, self.ops = {}, [], []
        for ln in open(path):
            f = ln.split()
            if not f:
                continue
            if f[0] == 'manifest':
                self.head = dict(zip(f[2::2], f[3::2]))
            elif f[0] == 'B':
                self.bufs[int(f[1])] = dict(size=int(f[3]), flags=int(f[5], 16))
            elif f[0] == 'T':
                i = int(f[1]); assert i == len(self.tens), (path, i)
                d = dict(i=i, bi=int(f[3]), off=int(f[5]), size=int(f[7]), type=int(f[9]), flags=int(f[11], 16),
                         ne=[int(x) for x in f[13:17]], nb=[int(x) for x in f[18:22]], name=' '.join(f[23:]))
                self.tens.append(d)
            elif f[0] == 'O':
                i = int(f[1]); assert i == len(self.ops), (path, i)
                k = f.index('src'); j = f.index('dst')
                self.ops.append(dict(i=i, op=int(f[3]), flags=int(f[5], 16), src=[int(x) for x in f[k + 1:j]], dst=[int(x) for x in f[j + 1:]]))
        assert len(self.tens) == int(self.head['n_tensors']) and len(self.ops) == int(self.head['n_ops']), path

    def fingerprint(self):
        """FNV-1a 32 over 32-bit words in the order the DSP hashes the batch (md-arena.c fp_tens_ops, before prep_tensors): per op opcode, flags, src[10], dst[4]
        (0xffff = none); per tensor bi, off (low, high word), size, type, flags, ne[4], nb[4]."""
        h = 2166136261
        def w(x):
            nonlocal h
            h = ((h ^ (x & 0xffffffff)) * 16777619) & 0xffffffff
        for o in self.ops:
            w(o['op']); w(o['flags'])
            for s in o['src']:
                w(s & 0xffff)
            for s in o['dst']:
                w(s & 0xffff)
        for t in self.tens:
            w(t['bi']); w(t['off'] & 0xffffffff); w(t['off'] >> 32); w(t['size']); w(t['type']); w(t['flags'])
            for x in t['ne'] + t['nb']:
                w(x)
        return h



MD_SKIP = 1 << 8
# consumer / producer slots audited for arena data: the kernel reaches the bytes only by HVX loads / stores, by the DMA choke point
# dma-queue.h (HVX copy), or through the cache helpers that skip arena addresses (hex_l2fetch / hex_l2flush / htp_tensor flush + dirty). Any other slot
# carrying an arena index is a checker failure.
WHITELIST = {
    'HTP_OP_ADD': {('src', 0), ('src', 1), ('dst', 0)},
    'HTP_OP_MUL': {('src', 0), ('src', 1), ('dst', 0)},
    'HTP_OP_FLASH_ATTN_EXT': {('src', 0), ('dst', 0)},
    'HTP_OP_GATED_DELTA_NET': {('src', 0), ('src', 1), ('src', 2), ('src', 3), ('src', 4), ('dst', 0)},
    'HTP_OP_GET_ROWS': {('src', 0), ('dst', 0)},
    'HTP_OP_GLU_SWIGLU': {('src', 0), ('src', 1), ('dst', 0)},
    'HTP_OP_MD_CONVSTEP': {('src', 2), ('dst', 0)},
    'HTP_OP_MD_GATEMUL': {('src', 0), ('src', 1), ('dst', 0)},
    'HTP_OP_MD_GDNPREP': {('src', 0), ('src', 1), ('src', 2), ('src', 5), ('dst', 0), ('dst', 1), ('dst', 2), ('dst', 3)},
    'HTP_OP_MD_GNORM': {('src', 0), ('src', 2), ('dst', 0)},
    'HTP_OP_MD_ROWNORM': {('src', 0), ('dst', 0)},
    'HTP_OP_MUL_MAT': {('src', 1), ('dst', 0)},
    'HTP_OP_MUL_MAT_ADD': {('src', 1), ('src', 2), ('dst', 0)},
    'HTP_OP_MUL_MAT_NX': {('src', 2), ('src', 3), ('src', 4), ('dst', 0), ('dst', 1), ('dst', 2), ('dst', 3)},
    'HTP_OP_RMS_NORM_MUL': {('src', 0), ('dst', 0)},
    'HTP_OP_ROPE': {('src', 0), ('dst', 0)},
    'HTP_OP_SET_ROWS': {('src', 0)},
}


# DDR edges of an arena batch (2a, reviewed per kernel): every access whose address stays in DDR must be one of these, with the mechanism and the
# ordering of the v75-safe categories. None of them is an HVX store -> clean -> UDMA read; UDMA-written DDR data is read through the cache only after an
# invalidate that follows the DMA completion. A DDR access outside this registry fails the checker (a new DDR edge needs a decision).
DDR_EDGES = {
    # static weights (never written by a batch): agent ring UDMA, or HVX through L2 (SDGAM gamma, small tables)
    **{(op, 'src', s): 'W' for op, ss in (('MUL_MAT', (0,)), ('MUL_MAT_ADD', (0,)), ('MUL_MAT_NX', (0, 1, 2, 3)), ('RMS_NORM_MUL', (1,)), ('MD_CONVSTEP', (3,)),
                                          ('MD_GDNPREP', (3, 4)), ('MD_GNORM', (1,)), ('MD_ROWNORM', (1,)), ('ROPE', (2,))) for s in ss},
    # host-written inputs (flushed by the host before the request; the DSP flush-invalidates all of L2 at batch start): any read mechanism
    **{(op, 'src', s): 'HOST' for op, ss in (('FLASH_ATTN_EXT', (3,)), ('GATED_DELTA_NET', (7,)), ('GET_ROWS', (1,)), ('MD_CONVSTEP', (1,)), ('ROPE', (1,)),
                                             ('SET_ROWS', (1,)), ('RMS_NORM_MUL', (0,)), ('MUL_MAT_ADD', (2,))) for s in ss},
    # K/V cache rows: SET_ROWS writes the row by UDMA (arena -> DDR, dma-queue.h md_arena_hit keeps it a DMA); the FA reads K/V by UDMA (agent records / own
    # chain), DMA -> DMA; the FACUR merge (Llama) reads the current row through the cache after hex_l2flush that follows the SET_ROWS completion (inval)
    ('SET_ROWS', 'dst', 0): 'DMAW', ('SET_ROWS', 'src', 2): 'DMAW', ('FLASH_ATTN_EXT', 'src', 1): 'DMAW', ('FLASH_ATTN_EXT', 'src', 2): 'DMAW',
    # GDN recurrent state: records (DDR -> ring) and write-back (ring -> DDR, the worker's HVX stores are in VTCM): DMA only
    ('GATED_DELTA_NET', 'src', 6): 'REC', ('GATED_DELTA_NET', 'src', 8): 'REC', ('GATED_DELTA_NET', 'dst', 1): 'REC',
    # conv state rows: the conv unit's own UDMA (cs_in DDR -> VTCM, cs_out VTCM -> DDR): DMA only
    ('MD_CONVSTEP', 'src', 0): 'DMAW', ('MD_CONVSTEP', 'src', 4): 'DMAW', ('MD_CONVSTEP', 'dst', 1): 'DMAW',
    # logits: GEMV HVX stores into DDR, read only by the host after the DSP's flush (V commit / batch-end flush-invalidate); no UDMA reader
    ('MUL_MAT', 'dst', 0): 'HOSTOUT',
    # with MDSPEC (armed step) the final norm result_norm is a host-readable output (MD_OUT: embedding extraction), so it stays
    # DDR. The unary RMS_NORM_MUL writes it by its own UDMA (VTCM -> DDR, unary-ops.c), the lm_head prologue reads it by UDMA or through L2 after the op prologue's
    # invalidate (DMA -> DMA, or DMA -> invalidate -> HVX); no HVX store into DDR. Allowed only for an MD_OUT tensor (checked below)
    ('RMS_NORM_MUL', 'dst', 0): 'HOSTOUT', ('MUL_MAT', 'src', 1): 'HOSTOUT',
    # (gemv.xg.* GEMV variants, kernels.kvl.gemv): md_actc, a kernel-internal scratch value (not a manifest tensor: kind 'scr'), the compact copy of the
    # md4 activation operand words in cached DDR. Written by HVX stores in the op's own quant tasks (+ syncht), read by scalar loads of the same op's tile
    # kernels after the quant -> consume barrier; never touched by UDMA (no descriptor names it), so it is not a stale_udma_after_hvx_store edge (L2SCR)
    **{(op, 'scr', 'actc'): 'L2SCR' for op in ('MUL_MAT', 'MUL_MAT_ADD', 'MUL_MAT_NX')},
}


# OB byte ledger (byte_ledger.py): the mechanism of every registered DDR edge, as a function of the plan. 'udma' = moved by UDMA (measured by the ledger, diag.ledger);
# 'hvx' = read / written by HVX or scalar loads through L2 (not visible to a DMA counter: the ledger enumerates its bytes from the manifest); 'resident' = loaded once
# per stream into VTCM (0 bytes per step). Every DDR_EDGES key must have an entry here and vice versa (arena_gen.py fails the build otherwise, edge_mech_problems),
# so a new HVX / L2 DDR access cannot enter the decode path without being enumerated by the ledger.
def _sd(plan): return isinstance((plan.get('stream') or {}).get('static'), dict)                      # SD stream placement of the static rows (stream.static)
def _arena(plan): return bool((plan.get('vtcm') or {}).get('arena'))                                 # VA arena plan: host rows imported by HVX (arena.py imports)
def _srow(plan): return (plan.get('stream') or {}).get('srow') == 'ring'                                # 47 stream.srow ring: static rows as kind-3 ring records (memdec.c SS table)
def _armdma(plan): return bool((plan.get('step') or {}).get('arm_dma'))                             # step.arm_dma: the unarmed step's host embedding row (GEMV residual) by UDMA into the private slot area
def _sdgam(plan): return 'sdgam' in str((plan.get('step') or {}).get('ord', ''))                     # step.ord sdgam: gamma rows through L2 by HVX
DDR_EDGE_MECH = {
    **{(op, 'src', s): (lambda p: 'udma') for op, ss in (('MUL_MAT', (0,)), ('MUL_MAT_ADD', (0,)), ('MUL_MAT_NX', (0, 1, 2, 3)), ('MD_CONVSTEP', (3,))) for s in ss},
    ('RMS_NORM_MUL', 'src', 1): lambda p: 'hvx' if (_sdgam(p) and not _sd(p)) else 'udma',          # fused prologue on dma[0] / unary per worker (pre-SD), agent chain item
    **{(op, 'src', s): (lambda p: 'udma' if (_sd(p) or _srow(p)) else 'hvx') for op, ss in (('MD_GDNPREP', (3, 4)), ('MD_GNORM', (1,)), ('MD_ROWNORM', (1,))) for s in ss},   # HVX through L2 (pre-SD), agent items, kind-3 ring records (stream.srow ring: the op reads the ring copy, md_pf_srow_pre)
    ('ROPE', 'src', 2): lambda p: 'resident' if _sd(p) else 'udma',                                  # rope frequency factors (Llama): dma[0] (pre-SD), resident VTCM copy
    ('FLASH_ATTN_EXT', 'src', 3): lambda p: 'udma',                                                  # mask row on ctx dma[0]
    **{(op, 'src', s): (lambda p: 'hvx') for op, ss in (('GATED_DELTA_NET', (7,)), ('GET_ROWS', (1,)), ('MD_CONVSTEP', (1,)), ('ROPE', (1,)), ('SET_ROWS', (1,))) for s in ss},   # row indices / positions: scalar loads
    ('RMS_NORM_MUL', 'src', 0): lambda p: 'hvx' if (_arena(p) and _sd(p)) else 'udma',              # host embedding row: SD-table arena import at the first read (HVX), else the fused prologue's / unary op's UDMA (stream tables have no imports)
    ('MUL_MAT_ADD', 'src', 2): lambda p: 'udma' if _armdma(p) else 'hvx',                            # GEMV residual (md_gemv_setup tc->src2, HVX loads): a DDR host row by HVX; step.arm_dma: by UDMA into the private slots
    **{k: (lambda p: 'udma') for k in (('SET_ROWS', 'dst', 0), ('SET_ROWS', 'src', 2), ('FLASH_ATTN_EXT', 'src', 1), ('FLASH_ATTN_EXT', 'src', 2),
                                         ('GATED_DELTA_NET', 'src', 6), ('GATED_DELTA_NET', 'src', 8), ('GATED_DELTA_NET', 'dst', 1),
                                         ('MD_CONVSTEP', 'src', 0), ('MD_CONVSTEP', 'src', 4), ('MD_CONVSTEP', 'dst', 1))},
    ('MUL_MAT', 'dst', 0): lambda p: 'udma' if (p.get('step') or {}).get('logits_dma') else 'hvx',   # logits: HVX stores into DDR; step.logits_dma: VTCM row -> DDR by one UDMA
    ('RMS_NORM_MUL', 'dst', 0): lambda p: 'udma',                                                    # armed step: result_norm stays in DDR (MD_OUT), written by the unary op's own UDMA
    ('MUL_MAT', 'src', 1): lambda p: 'udma',                                                         # the lm_head prologue reads result_norm by UDMA (or through L2 after the invalidate: counted as UDMA, the bytes are one row)
    **{(op, 'scr', 'actc'): (lambda p: 'hvx') for op in ('MUL_MAT', 'MUL_MAT_ADD', 'MUL_MAT_NX')},   # md_actc: HVX stores + scalar loads through L2 (64 B per k-tile; written only under a gemv.xg.* plan)
}


def edge_mech_problems():
    a, b = set(DDR_EDGES), set(DDR_EDGE_MECH)
    return ['DDR edge %s has no ledger mechanism (DDR_EDGE_MECH)' % (k,) for k in sorted(a - b)] + ['ledger mechanism for %s, which is not a DDR edge' % (k,) for k in sorted(b - a)]

def phantom(o, s):
    """a src slot whose bytes the kernel never reads: GATED_DELTA_NET src 5 when the state cache (src 6) and its row index (src 7) are present
    (md-gdn-ops.c op_md_gdn_delta replaces the descriptor by the cache row; only its nb[] is used)"""
    return OPN.get(o['op']) == 'HTP_OP_GATED_DELTA_NET' and s == 5 and len(o['src']) > 7 and o['src'][6] >= 0 and o['src'][7] >= 0


OPT_ARENA = 0x0b   # plan options that change the arena table (md_popt bits): 1 fuse gdnprep, 2 fuse gnorm, 8 fuse attf_arena


def absorb_map(M, opt):
    """: graph op -> op index at which it executes (its accesses, live ranges and pointer changes belong there). fuse gdnprep: MD_GDNPREP right before
    GATED_DELTA_NET runs in the GDN op; fuse gnorm: MD_GNORM right after it; fuse attf_arena: the ATTF group runs at its SET_ROWS V op. A requested absorption
    without its pattern is an error."""
    X = {}
    nm = [OPN.get(o['op'], '?') for o in M.ops]
    for i, n in enumerate(nm):
        if opt & 1 and n == 'HTP_OP_MD_GDNPREP':
            if i + 1 >= len(nm) or nm[i + 1] != 'HTP_OP_GATED_DELTA_NET':
                raise SystemExit('arena: fuse gdnprep: op %d is not followed by the GDN op' % i)
            X[i] = i + 1
        if opt & 2 and n == 'HTP_OP_MD_GNORM':
            if i == 0 or nm[i - 1] != 'HTP_OP_GATED_DELTA_NET':
                raise SystemExit('arena: fuse gnorm: op %d does not follow the GDN op (z gathered as its own GEMV in between?)' % i)
            X[i] = i - 1
    if opt & 8:                                   # fuse attf_arena: the ATTF group runs at its SET_ROWS V op j (md_attf_decide codes 5 / 4)
        fl = [o['flags'] for o in M.ops]
        SKIP_, PRENORM_, PRESR_, MASK_ = 1 << 8, 1 << 9, 1 << 11, 0xff00
        n_grp = 0
        for j in range(len(nm)):
            if nm[j] != 'HTP_OP_SET_ROWS' or not (fl[j] & PRESR_) or j < 4:
                continue
            if nm[j - 1] != 'HTP_OP_SET_ROWS' or not (fl[j - 1] & SKIP_):
                continue
            if (nm[j - 2] == 'HTP_OP_ROPE' and fl[j - 2] & PRENORM_ and nm[j - 3] == 'HTP_OP_RMS_NORM_MUL' and fl[j - 3] & SKIP_ and nm[j - 4] == 'HTP_OP_ROPE' and not (fl[j - 4] & MASK_)
                    and j >= 5 and nm[j - 5] == 'HTP_OP_MD_ROWNORM'):
                grp = range(j - 4, j)                 # Qwen3.5 (code 5): rope q, k_norm (folded), rope k, SET_ROWS K (folded)
            elif (nm[j - 2] == 'HTP_OP_ROPE' and fl[j - 2] & PRENORM_ and nm[j - 3] == 'HTP_OP_RMS_NORM_MUL' and fl[j - 3] & SKIP_ and nm[j - 4] == 'HTP_OP_ROPE' and fl[j - 4] & PRENORM_
                    and j >= 5 and nm[j - 5] == 'HTP_OP_RMS_NORM_MUL' and fl[j - 5] & SKIP_):
                grp = range(j - 4, j)                 # Qwen3 (code 2): q_norm folded into rope q (j - 5, not in the group, as Qwen3.5's row norm), rope q, k_norm (folded), rope k, SET_ROWS K (folded)
            elif nm[j - 2] == 'HTP_OP_ROPE' and not (fl[j - 2] & MASK_) and nm[j - 3] == 'HTP_OP_ROPE' and not (fl[j - 3] & MASK_):
                grp = range(j - 3, j)                 # llama arch (code 4): rope q, rope k, SET_ROWS K (folded)
            else:
                raise SystemExit('arena: fuse attf_arena: the SET_ROWS pair at op %d has no ATTF pattern before it' % j)
            for i in grp:
                X[i] = j
            n_grp += 1
        if not n_grp:
            raise SystemExit('arena: fuse attf_arena: no ATTF group in the batch')
    if opt & ~0xb:
        raise SystemExit('arena: plan options %#x not implemented in the arena generator' % (opt & ~0xb))
    return X


def plan_arena(manifest, cap, ddr_ok=(), first_read=False, opt=0, mut_war_union=False):
    """opt: absorbed ops execute at their absorber's index (absorb_map): their accesses, live ranges and pointer changes are those of that index.
    first_read (SD item 3, table field sd): the host step inputs that the VA rule imports (read whole, rewritten in place later: the embedding row) are imported at
    their FIRST read instead (op 0 / its fold consumer read the arena copy: one DDR read of the host row per step)"""
    M = Manifest(manifest) if isinstance(manifest, str) else manifest
    early = set()
    if first_read:
        early = {t for (_, t, _, _) in plan_arena(M, cap, ddr_ok, opt=opt, mut_war_union=mut_war_union)['imports']}
        if not any(OPN.get(o['op']) == 'HTP_OP_GATED_DELTA_NET' for o in M.ops):   # Llama manifests only (rule of the Llama tree, merged): the Qwen3.5 tables keep their committed
            # placement (the VA-baseline vabl tables would import the embedding row at op 0 instead)
            early |= {x['i'] for x in M.tens if ('model.input_embed' in x['name'] or x['name'].startswith('HTP0#embd#')) and not (x['flags'] & (TENSOR_WEIGHT | TENSOR_MD_OUT))}   # the host's embedding row (Llama: never rewritten in place, read by op 0 and the first residual)
    nops = len(M.ops)
    X = absorb_map(M, opt)
    xi = lambda i: X.get(i, i)
    state_idx = set()
    row0 = {}
    for o in M.ops:
        nm = OPN.get(o['op'], str(o['op']))
        for kind, s in STATE_SLOTS.get(nm, ()):
            arr = o[kind]
            if s < len(arr) and arr[s] >= 0:
                state_idx.add(arr[s])
        if nm == 'HTP_OP_GATED_DELTA_NET' and o['dst'][0] >= 0 and len(o['dst']) > 1 and o['dst'][1] >= 0:
            row0[(o['i'], o['dst'][0])] = 1
    weight_bufs = {t['bi'] for t in M.tens if t['flags'] & TENSOR_WEIGHT}
    T = M.tens
    # ---- definitions and uses
    defs = []                                  # dict(op, idx, bi, lo, hi, uses=[op...], bad=reason|None)
    seg = collections.defaultdict(list)        # bi -> sorted [lo, hi, def]
    par = []
    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    def union(a, b):
        a, b = find(a), find(b)
        if a != b: par[a] = b
    over = []                                  # (old def, new def): new overwrote bytes of old
    acc = {}                                   # (op, idx) -> set of defs (for reads) / def (writes)
    acc_bad = {}                               # (op, idx) -> reason the access cannot be remapped (step input bytes)
    acc_imp = {}                               # (op, idx) -> the access reads a step input whole: importable (copied into the slot before the op)
    # a folded (MD_SKIP) op does not run; its consumer op i + 1 reads the folded op's inputs itself (md_fused_act, the fused rope, the SET_ROWS pair)
    # so those inputs are live through op i + 1 and no output of op i + 1 may take their bytes. ext[i + 1] = the folded op's input indices.
    ext = {}
    for o in M.ops:
        if (o['flags'] & MD_SKIP) and o['i'] + 1 < nops:
            ext[o['i'] + 1] = [t for s, t in enumerate(o['src']) if t >= 0 and not phantom(o, s)]
    for o in M.ops:
        i = o['i']
        for s, t in list(enumerate(o['src'])) + [(None, t) for t in ext.get(i, [])]:
            if t < 0: continue
            if s is not None and phantom(o, s):
                continue
            b = T[t]['bi']; lo = T[t]['off']; hi = lo + T[t]['size']
            ds, cov = set(), 0
            for (a0, a1, d) in seg[b]:
                if a1 > lo and a0 < hi:
                    ds.add(d); cov += min(a1, hi) - max(a0, lo)
            for d in ds:
                defs[d]['uses'].append(xi(i))
                defs[d].setdefault('ruse', []).append(i)   # original op of the read (absorbed parts of one index stay distinct)
            if cov == 0 and t in early:
                # SD item 3: a step input read whole is imported at its FIRST read (the folded op's own read, or the op's), so every later read (the fused prologue of
                # op 0, the residual add) uses the one arena copy: one DDR read of the host row per step. A virtual definition at the import op stands for it.
                d = len(defs)
                defs.append(dict(op=xi(i), idx=t, bi=b, lo=lo, hi=hi, uses=[xi(i)], bad=None, imp=True))
                par.append(d)
                ns = [(a0, a1, od) for (a0, a1, od) in seg[b] if a1 <= lo or a0 >= hi] + [(lo, hi, d)]
                ns.sort(); seg[b] = ns
                ds = {d}; cov = hi - lo
            elif cov < hi - lo:
                acc_bad[(i, t)] = 'reads bytes not written in the step'
                if cov == 0 and t not in state_idx and b not in weight_bufs and not (T[t]['flags'] & TENSOR_MD_OUT):
                    acc_imp[(i, t)] = True   # a step input read whole (e.g. the host's embedding row that the first residual add overwrites in place)
            L = sorted(ds)
            for d in L[1:]:
                union(L[0], d)
            acc.setdefault((i, t), set()).update(ds)
        for s, t in enumerate(o['dst']):
            if t < 0: continue
            b = T[t]['bi']; lo = T[t]['off']
            hi = lo + (T[t]['nb'][1] if (i, t) in row0 else T[t]['size'])
            d = len(defs)
            why = None
            if b in weight_bufs: why = 'weight buffer'
            elif T[t]['flags'] & TENSOR_MD_OUT: why = 'host io'
            # step.l2_keep (MD_IN flags on the Qwen3.5 step plans): a DSP write over a host INPUT is a step value (the first residual add overwrites the host's embedding
            # row in place); the host never reads MD_IN back and rewrites it before the next step, so the write may live in the arena like the unflagged batch's
            # (whose table imports the row at that op and places the sum). The read of the host's bytes stays an import (the checker: MD_IN in the arena only as its import)
            elif t in state_idx: why = 'state / cache object'
            elif i == nops - 1: why = 'last op output (host reads it)'
            defs.append(dict(op=xi(i), idx=t, bi=b, lo=lo, hi=hi, uses=[], bad=why))
            par.append(d)
            ns = []
            for (a0, a1, od) in seg[b]:
                if a1 <= lo or a0 >= hi:
                    ns.append((a0, a1, od)); continue
                over.append((od, d))
                if a0 < lo: ns.append((a0, lo, od))
                if a1 > hi: ns.append((hi, a1, od))
            ns.append((lo, hi, d)); ns.sort()
            seg[b] = ns
            acc.setdefault((i, t), set()).add(d)
    # an overwrite inside one absorbed index by a LATER part (original op w) of bytes that an EARLIER part (original op r < w) of the
    # same index reads is a write-after-read between workers: in the fused op the parts run concurrently on different workers, so the alias that the
    # graph allocator made legal (r finished before w started) is a race. Such a pair is not unioned: the two groups get disjoint arena bytes. If the old
    # definition is also read after the index (a real in-place chain), the conflict cannot be split and the table is refused.
    wop = {d: None for d in range(len(defs))}
    for o in M.ops:
        for t in o['dst']:
            if t >= 0:
                for d in acc.get((o['i'], t), ()):
                    wop[d] = o['i']
    absorbed_war = []
    for od, nd in over:
        if not (defs[od]['uses'] and max(defs[od]['uses']) >= defs[nd]['op']):
            continue
        w = wop[nd]
        war = w is not None and any(r != w and r < w and xi(r) == xi(w) for r in defs[od].get('ruse', ())) and not mut_war_union   # mut_war_union: mutation test only (the pre-fix generator)
        if war:
            absorbed_war.append((od, nd))
            if max(defs[od]['uses']) > defs[nd]['op']:
                raise SystemExit('arena: absorbed write-after-read of %s by %s at op %d, and %s is read after it: not separable' % (
                    T[defs[od]['idx']]['name'], T[defs[nd]['idx']]['name'], defs[nd]['op'], T[defs[od]['idx']]['name']))
            continue
        union(od, nd)
    # accesses of one index at one op share one address: union all defs of that access set
    for k, ds in acc.items():
        L = sorted(ds)
        for d in L[1:]:
            union(L[0], d)
    # ---- groups
    G = collections.defaultdict(list)
    for d in range(len(defs)):
        G[find(d)].append(d)
    bad_acc_group = collections.defaultdict(list)
    for k, why in acc_bad.items():
        for d in acc[k]:
            bad_acc_group[find(d)].append((k, why))
    groups = []
    for r, ds in G.items():
        bis = {defs[d]['bi'] for d in ds}
        lo = min(defs[d]['lo'] for d in ds); hi = max(defs[d]['hi'] for d in ds)
        uses = [u for d in ds for u in defs[d]['uses']]
        s = min(defs[d]['op'] for d in ds); e = max([s] + uses)
        # the extent of every access of the group (reads may be views wider than one definition: they are covered, else acc_bad)
        reasons = sorted({defs[d]['bad'] for d in ds if defs[d]['bad']})
        imports = sorted({(defs[d]['op'], defs[d]['idx']) for d in ds if defs[d].get('imp')})   # SD item 3: imports at the first read
        if bad_acc_group.get(r):
            s0 = min(defs[d]['op'] for d in ds)
            if all(k in acc_imp and k[0] == s0 for k, _ in bad_acc_group[r]) and not imports:
                imports = sorted({k for k, _ in bad_acc_group[r]})
            else:
                reasons.append(bad_acc_group[r][0][1] + ' (op %d %s)' % (bad_acc_group[r][0][0][0], T[bad_acc_group[r][0][0][1]]['name']))
        if not uses: reasons.append('never read in the step')
        if len(bis) != 1: reasons.append('spans buffers')
        first = min(ds, key=lambda d: (defs[d]['op'], d))
        groups.append(dict(root=r, defs=sorted(ds), bi=min(bis), lo=lo, hi=hi, s=s, e=e, why=reasons, imports=imports, name='%s@%d' % (T[defs[first]['idx']]['name'], defs[first]['op'])))
    groups.sort(key=lambda g: (g['s'], g['lo']))
    gof = {}
    for gi, g in enumerate(groups):
        for d in g['defs']:
            gof[d] = gi
    # reads may extend a group's extent beyond its definitions only through step-input bytes, which already marked it bad; widen for safety
    for (i, t), ds in acc.items():
        if not ds: continue
        g = groups[gof[next(iter(ds))]]
        g['lo'] = min(g['lo'], T[t]['off'])
        g['hi'] = max(g['hi'], T[t]['off'] + (T[t]['nb'][1] if (i, t) in row0 else T[t]['size']))
    stepint = [g for g in groups if not g['why']]
    # ---- placement: best fit in start order
    live, peak = [], 0
    for g in stepint:
        size = -(-(g['hi'] - g['lo'] + (g['lo'] % ALIGN)) // ALIGN) * ALIGN
        live = [x for x in live if x[2] >= g['s']]
        live.sort()
        best, cur = None, 0
        for a, sz, e in live + [(cap, 0, 0)]:
            gap = a - cur
            if gap >= size and (best is None or gap < best[1]):
                best = (cur, gap)
            cur = max(cur, a + sz)
        if best is None:
            g['nofit'] = size; continue
        g['aoff'] = best[0]; g['asize'] = size
        live.append((best[0], size, g['e']))
        peak = max(peak, best[0] + size)
    ok = {d['name']: d['why'] for d in ddr_ok}
    left, problems = [], []
    for g in stepint:
        if 'aoff' not in g:
            left.append(dict(name=g['name'], bytes=g['hi'] - g['lo'], s=g['s'], e=g['e'], why='does not fit (%d B)' % g['nofit'], declared=g['name'] in ok))
            if g['name'] not in ok:
                problems.append('undeclared DDR leftover: group "%s" (ops %d-%d, %d B): does not fit' % (g['name'], g['s'], g['e'], g['hi'] - g['lo']))
    # ---- per-op pointer table (changes only), and the fold check
    cur = {}     # idx -> address token: ('A', aoff) or ('D',)
    ptab = []    # (op, idx, aoff or -1 for DDR)
    at = {}      # (op, idx) -> token
    for o in M.ops:
        i = o['i']
        for t in sorted({x for x in o['src'] + o['dst'] if x >= 0}):
            ds = acc.get((i, t), set())
            g = groups[gof[next(iter(ds))]] if ds else None
            tok = ('A', g['aoff'] + (g['lo'] % ALIGN) + (T[t]['off'] - g['lo'])) if (g is not None and 'aoff' in g) else ('D',)
            at[(i, t)] = tok
            if cur.get(t, ('D',)) != tok:
                ptab.append((xi(i), t, tok[1] if tok[0] == 'A' else -1))
                cur[t] = tok
    imports = []   # (op, idx, aoff, bytes): before op runs, the DSP copies the index's DDR bytes (host-written step input) into its arena address
    for g in stepint:
        if 'aoff' in g:
            for (i, t) in g['imports']:
                imports.append((i, t, at[(i, t)][1], T[t]['size']))
    imports.sort()
    ok_defs = [(defs[d]['op'], defs[d]['idx']) for g in stepint if 'aoff' not in g and g['name'] in ok for d in g['defs']]
    if sorted(ptab, key=lambda x: x[0]) != ptab:
        problems.append('pointer table not in op order (absorption)')
    problems += check(M, ptab, imports, cap, row0, ok_defs, ext, X)
    placed = [g for g in stepint if 'aoff' in g]
    return dict(absorbed_war=[(T[defs[a]['idx']]['name'], T[defs[b]['idx']]['name'], defs[b]['op']) for a, b in absorbed_war], M=M, defs=defs, groups=groups, stepint=stepint, placed=placed, left=left, peak=peak, cap=cap, problems=problems, ptab=ptab, at=at, imports=imports,
                fp=M.fingerprint(), row0=row0, sd=1 if first_read else 0, opt=opt & OPT_ARENA, absorbed=X)


def check(M, ptab, imports, cap, row0, ddr_ok_defs=(), ext=None, X=None):
    """Checker, independent of the placement code: executes the pointer table and the imports over the op list in two address spaces and requires
    that every read sees exactly the producer bytes it sees in the original DDR layout (value equivalence: no live overlap, no clobbered value, no
    missing import, right offsets), plus: arena accesses inside [0, cap); no step-external object (state / cache slot, weight, host io, last op output)
    in the arena; arena indices only in audited slots (WHITELIST); a folded op's indices keep their address through the next op; imports only at
    unfolded ops and of DDR step inputs; inside one op, arena src / dst ranges overlap only as the same tensors overlap in DDR (same displacement:
    an in-place kernel stays in place, no new aliasing); every value written and read inside the step lives in the arena unless (op, index) of its
    write is a declared DDR leftover (ddr_ok_defs). Returns the list of problems."""
    ddr_def = {}                                # def -> (op, idx) of writes that went to DDR
    ddr_used = set()
    T = M.tens; nops = len(M.ops)
    probs = []
    state_idx = set()
    for o in M.ops:
        nm = OPN.get(o['op'], str(o['op']))
        for kind, sl in STATE_SLOTS.get(nm, ()):
            if sl < len(o[kind]) and o[kind][sl] >= 0:
                state_idx.add(o[kind][sl])
    weight_bufs = {t['bi'] for t in T if t['flags'] & TENSOR_WEIGHT}
    P = collections.defaultdict(list)
    for (i, t, a) in ptab:
        P[i].append((t, a))
    I = collections.defaultdict(list)
    for (i, t, a, n) in imports:
        I[i].append((t, a, n))
    addr = {}                                   # idx -> arena offset (absent = DDR)
    imp_idx = {t for (_, t, _, _) in imports}
    ddr = collections.defaultdict(list)         # reference: the original DDR layout, bi -> [(lo, hi, def, base)] (bytes lo..hi = def bytes base + (x - lo))
    act = collections.defaultdict(list)         # what DDR holds under the table (writes of arena-addressed indices do not reach it)
    are = []                                    # arena [(lo, hi, def, base)]
    def put(segs, lo, hi, d, base):
        ns = []
        for (a0, a1, od, ob) in segs:
            if a1 <= lo or a0 >= hi: ns.append((a0, a1, od, ob)); continue
            if a0 < lo: ns.append((a0, lo, od, ob))
            if a1 > hi: ns.append((hi, a1, od, ob + (hi - a0)))
        ns.append((lo, hi, d, base)); ns.sort(key=lambda x: x[0])
        segs[:] = ns
    def get(segs, lo, hi):
        out = []
        for (a0, a1, od, ob) in segs:
            if a1 > lo and a0 < hi:
                x0, x1 = max(a0, lo), min(a1, hi)
                out.append((x0 - lo, x1 - lo, od, ob + (x0 - a0)))
        return out
    folded_addr = {}
    nd = 0
    if ext is None:   # the folded op's inputs are read by the consumer op (derived here again, independent of the placement code)
        ext = {}
        for o in M.ops:
            if (o['flags'] & MD_SKIP) and o['i'] + 1 < nops:
                ext[o['i'] + 1] = [t for sl, t in enumerate(o['src']) if t >= 0 and not phantom(o, sl)]
    X = X or {}
    applied = set()
    A_at = {}
    rdef, wdef = {}, {}                         # (op, idx) -> producer defs a read expects (original order) / def a write creates
    grp = collections.defaultdict(list)          # execution index -> accesses (kind, slot, idx, op) of every op that runs there (absorbed ops included)
    for o in M.ops:
        i = o['i']
        x_ = X.get(i, i)
        if x_ != i and any(t for (t, a, n) in I.get(i, ())):
            probs.append('import at the absorbed op %d' % i)
        if x_ not in applied:                    # the DSP applies the changes of index x_ before op x_ runs; an absorbed op does not run before it (skipped), so they hold from its first op on
            applied.add(x_)
            for (t, a) in P.get(x_, ()):
                if a >= 0: addr[t] = a
                else: addr.pop(t, None)
        for (t, a, n) in I.get(i, ()):
            if addr.get(t) != a: probs.append('import of index %d at op %d to %d, but the index is at %r' % (t, i, a, addr.get(t)))
            if (o['flags'] & MD_SKIP) and t not in o['src']: probs.append('import at the folded op %d of an index it does not read' % i)   # SD item 3: md_arena_op runs before every op index, folded or not
            if t in state_idx or T[t]['bi'] in weight_bufs: probs.append('import of a state / weight index %d' % t)
            src = get(ddr[T[t]['bi']], T[t]['off'], T[t]['off'] + n)
            if src: probs.append('import at op %d of index %d whose DDR bytes were written in the step' % (i, t))
            put(are, a, a + n, ('in', t), 0)
        if i > 0 and (M.ops[i - 1]['flags'] & MD_SKIP):
            for t, a in folded_addr.items():
                if addr.get(t) != a: probs.append('folded op %d: index %d moves at op %d' % (i - 1, t, i))
        folded_addr = {t: addr.get(t) for t in set(x for x in o['src'] + o['dst'] if x >= 0)} if o['flags'] & MD_SKIP else {}
        nm = OPN.get(o['op'], str(o['op']))
        for kind in ('src', 'dst'):
            for sl, t in enumerate(o[kind]):
                if t >= 0 and t not in addr and not (kind == 'src' and phantom(o, sl)) and (nm[7:], kind, sl) not in DDR_EDGES:
                    probs.append('op %d %s %s %d (idx %d, %s) stays in DDR but is not a registered DDR edge (DDR_EDGES)' % (i, nm, kind, sl, t, T[t]['name']))
                if t >= 0 and t not in addr and (nm[7:], kind, sl) in (('RMS_NORM_MUL', 'dst', 0), ('MUL_MAT', 'src', 1)) and not (T[t]['flags'] & TENSOR_MD_OUT):
                    probs.append('op %d %s %s %d (idx %d, %s) in DDR: allowed only for a host-readable output (MD_OUT)' % (i, nm, kind, sl, t, T[t]['name']))
                if t >= 0 and t not in addr and (nm[7:], kind, sl) == ('MUL_MAT', 'dst', 0) and i != nops - 1:
                    probs.append('op %d: a MUL_MAT output in DDR that is not the logits (HOSTOUT applies to the last op only)' % i)
        acc_ = [(kind, sl, t) for kind in ('src', 'dst') for sl, t in enumerate(o[kind]) if t >= 0 and t in addr and not (kind == 'src' and phantom(o, sl))]
        for (k_, s_, t_) in acc_:
            A_at[(i, t_)] = addr[t_]
        acc_ += [('src', 100 + k, t) for k, t in enumerate(ext.get(i, [])) if t in addr]   # the folded op's inputs, read by this op
        for (k_, s_, t_) in acc_:
            A_at[(i, t_)] = addr[t_]
        if X:
            grp[x_] += [(k_, s_, t_, i) for (k_, s_, t_) in acc_]
        for x in range(len(acc_)):
            for y in range(x + 1, len(acc_)):
                k1, s1, t1 = acc_[x]; k2, s2, t2 = acc_[y]
                if k1 == 'src' and k2 == 'src': continue
                if t1 == t2: continue
                w1 = T[t1]['nb'][1] if (k1 == 'dst' and (i, t1) in row0) else T[t1]['size']
                w2 = T[t2]['nb'][1] if (k2 == 'dst' and (i, t2) in row0) else T[t2]['size']
                a1, a2 = addr[t1], addr[t2]
                if a1 < a2 + w2 and a2 < a1 + w1:   # overlap in the arena: allowed only as the same overlap in DDR
                    same = T[t1]['bi'] == T[t2]['bi'] and (a1 - a2) == (T[t1]['off'] - T[t2]['off'])
                    if not same: probs.append('op %d: %s %d (idx %d) and %s %d (idx %d) overlap in the arena but not so in DDR' % (i, k1, s1, t1, k2, s2, t2))
        for kind in ('src', 'dst'):
            for sl, t in enumerate(o[kind]):
                if t < 0 or t not in addr: continue
                if (kind, sl) not in WHITELIST.get(nm, ()): probs.append('op %d %s %s %d carries arena index %d (%s): slot not audited' % (i, nm, kind, sl, t, T[t]['name']))
                if t in state_idx or T[t]['bi'] in weight_bufs or T[t]['flags'] & TENSOR_MD_OUT or ((T[t]['flags'] & TENSOR_MD_IN) and t not in imp_idx): probs.append('step-external index %d (%s) in the arena at op %d' % (t, T[t]['name'], i))   # SD item 3: a host input may be in the arena only as its import (a read-only copy of the host's bytes)
                if kind == 'dst' and i == nops - 1: probs.append('last op output in the arena')
        for sl, t in list(enumerate(o['src'])) + [(100 + k, t) for k, t in enumerate(ext.get(i, []))]:
            if t < 0 or (sl < 100 and phantom(o, sl)): continue
            n = T[t]['size']
            ref = get(ddr[T[t]['bi']], T[t]['off'], T[t]['off'] + n)
            if t not in addr:
                for _, _, d, _ in ref:
                    if d in ddr_def: ddr_used.add(d)
                if get(act[T[t]['bi']], T[t]['off'], T[t]['off'] + n) != ref:
                    probs.append('op %d src %d reads index %d (%s) from DDR, but its producer bytes are not there (written in the arena)' % (i, sl, t, T[t]['name']))
            else:
                a = addr[t]
                if a < 0 or a + n > cap: probs.append('op %d reads index %d outside the arena [%d, %d)' % (i, t, a, a + n)); continue
                got = get(are, a, a + n)
                # bytes of a step input (no DDR writer) must come from an import
                ref_cov = sum(x1 - x0 for x0, x1, _, _ in ref)
                if ref_cov < n:
                    if not all(isinstance(d, tuple) and d[0] == 'in' for _, _, d, _ in got) or sum(x1 - x0 for x0, x1, _, _ in got) != n:
                        probs.append('op %d reads arena index %d (%s): step-input bytes not imported' % (i, t, T[t]['name']))
                    continue
                if got != ref: probs.append('op %d src %d reads arena index %d (%s): other producer bytes than in DDR' % (i, sl, t, T[t]['name']))
            rdef.setdefault((i, t), set()).update(d for _, _, d, _ in ref)
        for sl, t in enumerate(o['dst']):
            if t < 0: continue
            w = T[t]['nb'][1] if (i, t) in row0 else T[t]['size']
            d = nd; nd += 1
            wdef[(i, t)] = d
            put(ddr[T[t]['bi']], T[t]['off'], T[t]['off'] + w, d, 0)
            if t not in addr:
                put(act[T[t]['bi']], T[t]['off'], T[t]['off'] + w, d, 0)
                if not (t in state_idx or T[t]['bi'] in weight_bufs or T[t]['flags'] & (TENSOR_MD_IN | TENSOR_MD_OUT) or i == nops - 1):
                    ddr_def[d] = (i, t)
            else:
                a = addr[t]
                if a < 0 or a + w > cap: probs.append('op %d writes index %d outside the arena' % (i, t)); continue
                put(are, a, a + w, d, 0)
    def lane(x_, ops_, i):
        # workers of a part, from the fused op's dispatch (md_attf_exec / md_attf_exec_q35, the GDN unit). ATTF at SET_ROWS V: rope q on workers
        # 0..QW-1 (several), the k chain (k_norm, rope k, SET_ROWS K) on worker QW, SET_ROWS V on QW + 1. GDN with absorbed prep / gated norm: every part on
        # every worker. Two parts are ordered only if both run on the same single worker; any other pair is concurrent.
        if OPN.get(M.ops[x_]['op']) == 'HTP_OP_SET_ROWS':
            return ('multi', 'q') if i == min(ops_) else ('single', 'v' if i == x_ else 'k')
        return ('multi', 'all')
    for x_, L_ in grp.items():                    # across the ops of one execution index (absorbed parts run concurrently on the workers), a write overlaps no other access unless as in DDR
        ops_ = {q[3] for q in L_}
        if len(ops_) < 2: continue
        for p_ in range(len(L_)):
            for q_ in range(p_ + 1, len(L_)):
                k1, s1, t1, i1 = L_[p_]; k2, s2, t2, i2 = L_[q_]
                if i1 == i2 or t1 == t2 or (k1 == 'src' and k2 == 'src'): continue
                w1 = T[t1]['nb'][1] if (k1 == 'dst' and (i1, t1) in row0) else T[t1]['size']
                w2 = T[t2]['nb'][1] if (k2 == 'dst' and (i2, t2) in row0) else T[t2]['size']
                # addresses at that index: the group's pointer state (every change of x_ applied before its first op)
                a1, a2 = A_at.get((i1, t1)), A_at.get((i2, t2))
                if a1 is None or a2 is None: continue
                if not (a1 < a2 + w2 and a2 < a1 + w1):
                    continue
                if not (T[t1]['bi'] == T[t2]['bi'] and a1 - a2 == T[t1]['off'] - T[t2]['off']):
                    probs.append('absorbed ops at index %d: op %d %s idx %d and op %d %s idx %d overlap in the arena but not so in DDR' % (x_, i1, k1, t1, i2, k2, t2))
                    continue
                # a folded op's inputs (slot >= 100) are read by the folded part itself, inside its consumer's code, on the folded part's worker
                l1, l2 = lane(x_, ops_, i1 - 1 if s1 >= 100 else i1), lane(x_, ops_, i2 - 1 if s2 >= 100 else i2)
                if l1 == l2 and l1[0] == 'single':
                    continue                     # one worker runs both parts in the original order: the value check above covers them
                # the parts of one execution index run concurrently on different workers, so the original op order does not order
                # them. An overlap that the DDR layout has too is still a race unless it is the dataflow of one value: a write of part p over bytes that
                # part q reads is allowed only if q reads exactly that write's value (q consumes p's output); two writes of different parts never overlap.
                if k1 == 'dst' and k2 == 'dst':
                    probs.append('absorbed parts at index %d: op %d and op %d write overlapping arena bytes (idx %d %s, idx %d %s): concurrent write-after-write' % (x_, i1, i2, t1, T[t1]['name'], t2, T[t2]['name']))
                    continue
                (iw, tw), (ir, tr) = ((i1, t1), (i2, t2)) if k1 == 'dst' else ((i2, t2), (i1, t1))
                if wdef.get((iw, tw)) not in rdef.get((ir, tr), ()):
                    probs.append('absorbed parts at index %d: op %d writes idx %d (%s) over arena bytes that op %d reads as another value (idx %d %s): concurrent write-after-read' % (x_, iw, tw, T[tw]['name'], ir, tr, T[tr]['name']))
    for d in sorted(ddr_used):
        if ddr_def[d] not in set(ddr_ok_defs):
            probs.append('step-internal value written by op %d (index %d, %s) lives in DDR and is not a declared leftover' % (ddr_def[d][0], ddr_def[d][1], T[ddr_def[d][1]]['name']))
    return probs


# the two real cross-worker write-after-read aliases, generated by the pre-fix rule (mut_war_union), must be rejected by check
# the fixed generator must produce a table check() accepts. Manifests relative to the repo root.
WAR_MUTATIONS = [('results/arena/manifests/v75_q4.txt', 147456, 3, 'Qwen3.5-4B fuse gdnprep+gnorm: gnorm output over q_conv / k_conv'),
                 ('results/arena/manifests/war_l3_1024_xccur_sr.txt', 147456, 8, 'Llama 3.2-3B fuse attf_arena: Kcur over Qcur')]


def war_selftest(root):
    probs, done = [], []
    for man, cap, opt, what in WAR_MUTATIONS:
        path = os.path.join(root, man)
        if not os.path.exists(path):
            probs.append('war selftest: manifest %s missing' % man); continue
        bad = [p for p in plan_arena(path, cap, (), first_read=True, opt=opt, mut_war_union=True)['problems'] if 'concurrent write-after-read' in p]
        good = plan_arena(path, cap, (), first_read=True, opt=opt)
        if not bad: probs.append('war selftest: the checker accepts the pre-fix table of %s' % what)
        if good['problems']: probs.append('war selftest: fixed table of %s has problems: %s' % (what, good['problems'][0]))
        done.append((what, len(bad)))
    return probs, done


def write_header(R, path, tag):
    M = R['M']
    with open(path, 'w') as f:
        f.write('// generated by sched/tools/schedir/arena.py: do not edit\n#pragma once\n#include <stdint.h>\n#include "md-arena.h"\n')
        f.write('// manifest %s; arena %d B, peak %d B, %d placed groups, %d pointer changes, %d DDR leftover groups (declared)\n' % (
            os.path.basename(M.path), R['cap'], R['peak'], len(R['placed']), len(R['ptab']), len(R['left'])))
        idx = sorted({t for (_, t, a) in R['ptab']})
        f.write('static const struct md_arena_chk md_arena_chk_%s[] = {   // every index the table moves: its batch descriptor must be exactly this\n' % tag)
        for t in idx:
            x = M.tens[t]
            f.write(' {%d, %d, %du, %du, %du, %d, {%d, %d, %d, %d}, {%d, %d, %d, %d}}, // %s\n' % (t, x['bi'], x['off'] & 0xffffffff, x['size'], x['type'], x['flags'],
                    x['ne'][0], x['ne'][1], x['ne'][2], x['ne'][3], x['nb'][0], x['nb'][1], x['nb'][2], x['nb'][3], x['name']))
        f.write('};\n')
        f.write('static const struct md_arena_ptr md_arena_ptr_%s[] = {   // op, k (index chk[k].idx), arena offset (-1 = its DDR address); applied in order before the op\n' % tag)
        kof = {t: k for k, t in enumerate(idx)}
        for (i, t, a) in R['ptab']:
            f.write(' {%d, %d, %d},\n' % (i, kof[t], a))
        f.write('};\n')
        f.write('static const struct md_arena_imp md_arena_imp_%s[] = {   // op, index, arena offset, bytes: host-written step input copied into the slot before the op\n' % tag)
        for (i, t, a, n) in R['imports']:
            f.write(' {%d, %d, %d, %d},   // %s\n' % (i, kof[t], a, n, M.tens[t]['name']))
        if not R['imports']:
            f.write(' {0, 0, 0, 0},\n')
        f.write('};\n')
        f.write('static const struct md_arena_tab md_arena_%s = { .name = "%s", .fp = 0x%08xu, .n_ops = %d, .n_tens = %d, .arena_bytes = %du, .peak = %du,%s\n' % (
            tag, tag, R['fp'], len(M.ops), len(M.tens), R['cap'], R['peak'], (' .sd = 1,' if R.get('sd') else '') + (' .opt = %d,' % R['opt'] if R.get('opt') else '')))
        f.write('  .n_chk = %d, .chk = md_arena_chk_%s, .n_ptr = %d, .ptr = md_arena_ptr_%s, .n_imp = %d, .imp = md_arena_imp_%s };\n' % (len(idx), tag, len(R['ptab']), tag, len(R['imports']), tag))


def report(R, verbose=False):
    M = R['M']
    print('manifest %s: %d ops, %d tensors, fingerprint 0x%08x' % (M.path, len(M.ops), len(M.tens), R['fp']))
    why = collections.Counter('; '.join(re.sub(r' \(op .*', '', w) for w in g['why']) if g['why'] else 'STEP-INTERNAL' for g in R['groups'])
    print('  groups by class:', dict(why))
    print('  step-internal groups %d, placed %d, peak %d B of %d B, pointer changes %d per step, imports %s; DDR leftovers %d' % (
        len(R['stepint']), len(R['placed']), R['peak'], R['cap'], len(R['ptab']), [(i, M.tens[t]['name'], n) for i, t, a, n in R['imports']], len(R['left'])))
    if verbose:
        for g in R['groups']:
            print('   %-40s ops %3d-%3d bytes %7d %s' % (g['name'], g['s'], g['e'], g['hi'] - g['lo'], ('arena @%d' % g['aoff']) if 'aoff' in g else ('DDR: ' + '; '.join(g['why'] or ['no fit']))))
    for l in R['left']:
        print('   leftover "%s" ops %d-%d %d B: %s%s' % (l['name'], l['s'], l['e'], l['bytes'], l['why'], '' if l['declared'] else '  [UNDECLARED]'))
    for p in R['problems']:
        print('  PROBLEM:', p)


if __name__ == '__main__':
    a = [x for x in sys.argv[1:]]
    man, cap = a[0], int(a[1], 0)
    ddr_ok = []
    if '--plan' in a:
        pl = json.load(open(a[a.index('--plan') + 1]))
        ddr_ok = pl.get('vtcm', {}).get('arena_ddr_ok', [])
    R = plan_arena(man, cap, ddr_ok)
    report(R, '-v' in a)
    if '--header' in a:
        k = a.index('--header'); write_header(R, a[k + 1], a[k + 2])
    sys.exit(1 if R['problems'] else 0)
