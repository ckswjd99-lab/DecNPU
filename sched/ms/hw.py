""" machine model of the SM8750 cDSP (Hexagon v79) as seen by one decode step.

All constants are measured (sources in calib.json / MEMDEC microbenchmarks); assumptions are marked ASSUMED."""
from dataclasses import dataclass, field


@dataclass
class HW:
    n_threads: int = 6                       # HVX contexts usable by the backend (hwinfo: threads 6)
    vtcm: int = 8 * 1024 * 1024              # one 8 MiB page; larger reservations fail
    # aggregate DRAM->VTCM bandwidth (GB/s = bytes/ns) vs number of chains moving data at the same time,
    # per-thread contiguous regions, 18 KB descriptors (DMABENCH case 1); index = n - 1
    bw_curve: tuple = (71.716, 66.219, 59.467, 56.546, 52.339, 51.363)
    bw_peak: float = 72.664                  # 1 chain, 64 KB 1-D descriptors (DMABENCH case 2): the bound's denominator
    desc_lat: float = 0.305                  # us, issue -> first byte (fit of 4 KB 0.364 us / 18 KB 0.572 us alone)
    issue_cost: float = 0.07                 # us of the issuing thread per descriptor (push + bookkeeping; from depth-2
                                             # throughput 58.8 GB/s = 2 x 18 KB / (lat + xfer + turnaround))
    agent_tile_scale: float = 1.0            # v75: effective cost of a GEMV tile computed by the DMA agent thread (hook loop, no DMA issue meanwhile) vs a worker tile
    agent_tile_extra: float = 0.0            # us per agent tile (hook re-entry, dmpoll)
    hook_cost: float = 0.05                  # ASSUMED: agent idle-hook pass without work (dmpoll + checks)
    ring_unit: int = 128                     # agent ring allocation unit (MD_PF_UNIT)
    tmax: int = 256                          # agent outstanding-tile records (MD_PF_TMAX default limit)
    max_issue_per_call: int = 8              # descriptors per hook call (md_pf_agent_hook)

    # interleaved pattern (threads read neighbouring rows of one region; DMABENCH case 1 'interleave', 18 KB)
    bw_near: tuple = (71.2, 69.3, 68.5, 63.8, 63.5, 61.7)
    # stock GEMV: 6 chains reading per-thread row slices of one weight matrix, measured in-op aggregate 54.6 GB/s
    # (PROFILE=3, qkv/gate_up, window where all 6 chains deliver; tools/calib.py slice6) vs 51.4 in DMABENCH
    bw_slice6: float = 54.6
    # per-thread FA K/V loads are 2-D descriptors of 64 rows x 256 B (stride n_head_kv*256 B); their DRAM efficiency
    # relative to the interleaved curve is FITTED on stock FA, see tools/fit_kv.py
    kv_strided_eff: float = 0.857
    # DRAM warm-up after the host gap: aggregate cap rises linearly from ramp_f0 x full at batch start to full at
    # ramp_t us (FITTED on the layer-0 excess of stock llama.cpp,; tools/fit_kv.py). Physical cause not identified
    # (candidates: DDR DCVS after the idle host gap, cold TLB after the batch-start VTCM acquire).
    ramp_f0: float = 0.65
    ramp_t: float = 300.0

    # DMA rules (measured; model='s4')
    # px2: concurrently streaming bulk chains are served by a 512-B-quantum weighted round robin
    # chain c gets B_agg(|S|) * q_c / sum(q), q = mean piece of its descriptor cut at 512-B source boundaries and row ends.
    # B_agg(1) = 72.0-72.3 (px2 group 7, 8 runs: shape-independent for 512/576/1024/1152-B rows and 1-D), B_agg(2) ~ 66
    # (64.7-68.6, any shape), B_agg(3) = 63.6; > 3 chains: old DMABENCH curve scaled to B_agg(3)
    model: str = 's4'
    rw_mix: float = 1.0               # Q35WB: aggregate factor while a write chain and a read chain move together (1.0 = none)
    qshare: bool = True               # ablation switch: False = equal shares (processor sharing) among the moving bulk chains
    b_agg: tuple = (72.15, 66.0, 63.6)
    # single-chain rate of a shape relative to B_agg(1) in 2 MiB-leaf memory (px2 group 7 / 1.1): agent 2-D 576->640 70.9, 2-D single
    # row 71.0, short rows (one sample each, +-3 GB/s): 64 B 33.5, 128 66.3, 192 65.5, 256 68.0, 288 66.1
    shape_fast: tuple = (('s1', 70.9), ('row1', 71.0), (64, 33.5), (128, 66.3), (192, 65.5), (256, 68.0), (288, 66.1))
    # pg4k / rootdiag: memory mapped by 4 KiB SMMU leaves (everything not in a 2 MiB-aligned order-9 page) costs a cold page-table
    # walk per 4 KiB page; the DMA engine hides it to a shape-dependent degree. ns per page = 4096/B_agg(1) * (fast/slow cold - 1)
    # from pg4k 4. (slow cold / fast cold): 57.6/68.8, contiguous 576 62.0/69.5, 1-D 65.8/69.3, contiguous 512 66.1/69.3
    # contiguous 640 63.9/69.1. 2 MiB leaves: no cost (cold = warm within 1.5 %).
    page_ns: tuple = (('s1', 11.1), ('c576', 6.9), ('1d', 3.05), ('c512x', 2.7), ('c640', 4.6))
    # px2 rule 2: latency of another requester's small DMA L = 0.478 us alone, 0.323 + 0.00217 r us next to a stream whose
    # 256-B request pieces average r B; the serial inter-op work of the main thread is latency bound: r = 256 vs r = 192 rows
    # add 10 us per layer (0.6B PROFILE=1 op gaps 16.1-17.6 vs 6.0-7.3 us). n_lat = 10 / (L(256) - L(192)) latency-bound
    # accesses per layer [fit on px2 0.6B]; the cost sets were measured with r = 192 streams (576-B rows), so only L(r) - L(192) is added
    small_lat0: float = 0.478
    small_lat_a: float = 0.323
    small_lat_b: float = 0.00217
    r_cal: float = 192.0
    n_lat_layer: float = 10.0 / (0.00217 * 64)
    # px2 rule 4: a small DMA of another chain costs the bulk stream ~2x its own bytes (1.5-3x, 72.2 -> 70.1-71.1 GB/s).
    # Decoder-layer windows carry such traffic (activations, outputs, records; not traced individually): the measured GEMV-window
    # stream of decode is 69.3-70.0 GB/s (6., trace s10_p3R6: gate/up 70.0, qkv 69.8, down 69.3) while the lm_head window
    # (no concurrent op) runs at B_agg(1) (MDDECT head 0.6B 87.5 MB / 1.19-1.20 ms). layer_small = small-DMA GB/s in layer windows
    # such that B_agg(1) - steal * layer_small = 69.8 [measured window rate; replaces the fitted cap_layer 69.56]
    steal: float = 2.0
    layer_small: float = (72.15 - 69.8) / 2.0

    # SCHED-FINAL calibration: the small-DMA steal above was measured under the default DDR policy
    # (window 69.8 of 72.15 GB/s); the current protocol (proto_bw != 1) measures GEMV windows at 74.0-74.5 of 74.95 GB/s -> 0.36 GB/s
    layer_small_cur: float = 0.36

    def layer_eff(self):
        ls = self.layer_small_cur if self.proto_bw != 1.0 else self.layer_small
        return 1.0 - self.steal * ls / self.b_agg[0]

    # Q4B: measurement protocol. The rates were measured under the default DDR policy (B_agg(1) 72.15); the current standard
    # (F: DDR perf mode GGML_HEXAGON_MDPWR=1 + charging stopped) gives a single-chain median of 74.95 GB/s (F 1.4). proto_bw scales
    # the bulk aggregate rates (ratios between shapes / chain counts, 4 KiB page costs in ns and compute unchanged: ASSUMED).
    proto_bw: float = 1.0
    # Q4BMEM: split-layout tile-rows as ONE 1-D descriptor deliver less in the decode-layer windows
    # than the same bytes as 576-B-row 2-D descriptors when the memory is 2 MiB-leaf (fast) (Qwen3-4B, 46-175 KB tile-rows; the startup
    # bench without concurrent ops shows no difference: 74.5 vs 74.6 GB/s). Rate multiplier of the fast bytes of such a descriptor,
    # FITTED on one same-session pair (4B n_kv 256, session t3); applied only under the current protocol (proto_bw != 1) so the
    # validation sets (old protocol) are unchanged. None = use the fitted value.
    split1d_fast: float = None
    SPLIT1D_FAST_FIT = 0.984

    # same-chain translation pre-walk (MDLEAF): the DMA agent pushes, behind its weight
    # descriptors, 2-D probes of one 64-B row per 64 KiB over the slow (4 KiB-leaf) chunks ~1 MiB ahead in stream order. Leaf bench: a
    # touch of one page per 64 KiB makes the whole 64 KiB warm (one per 128 KiB does not), the warm state survives >= 128 MiB of other
    # 4 KiB-leaf traffic, probes on another chain or in large groups stall the stream. Residual ns per slow 4 KiB page of a 1-D
    # descriptor with the pre-walk (cold-walk remainder + probe descriptors), FITTED on one same-session pair (4B n_kv 256, session t4, adopted parameters);
    # None = the fitted value.
    prewalk_page: float = None
    PREWALK_PAGE_FIT = 1.497

    def pw_page(self):
        return self.PREWALK_PAGE_FIT if self.prewalk_page is None else self.prewalk_page

    def s1d_fast(self):
        if self.split1d_fast is not None: return self.split1d_fast
        return self.SPLIT1D_FAST_FIT if self.proto_bw != 1.0 else 1.0

    def agg(self, n):
        if n <= 3: return self.b_agg[n - 1] * self.proto_bw
        return self.bw_curve[min(n, 6) - 1] * self.b_agg[2] / self.bw_curve[2] * self.proto_bw

    def small_lat(self, r):
        return self.small_lat0 if not r else self.small_lat_a + self.small_lat_b * r

    def shape_eff(self, shape):
        """single-chain rate of descriptor shape in 2 MiB-leaf memory relative to B_agg(1)"""
        d = dict(self.shape_fast)
        if shape in d: return d[shape] / self.b_agg[0]
        if isinstance(shape, int) and shape in d: return d[shape] / self.b_agg[0]
        return 1.0

    def page_cost(self, shape, prewalk=False):
        """ns per cold 4 KiB page in 4 KiB-leaf memory (pg4k); D2R rows other than 512k / 576 / 640: ASSUMED like 576.
        prewalk: 1-D descriptors with the same-chain pre-walk (the runtime probes only where SR1D puts 1-D descriptors)"""
        if prewalk and shape in ('1d', 'row1'): return self.pw_page()
        d = dict(self.page_ns)
        if shape in d: return d[shape]
        if isinstance(shape, int):
            if shape % 512 == 0: return d['c512x']
            return d.get(f'c{shape}', d['c576'])
        if shape == 'row1': return d['1d']
        return d['c576']

    def desc_eff(self, shape, slow_frac, prewalk=False):
        """effective rate multiplier (vs B_agg(1)) of one descriptor: shape x fraction of its bytes in 4 KiB-leaf memory"""
        e = self.shape_eff(shape)
        return e / (1.0 + slow_frac * self.page_cost(shape, prewalk) * 1e-3 * self.b_agg[0] * self.proto_bw * e * 1e3 / 4096)

    def bw(self, n):
        """aggregate GB/s with n chains reading distinct regions; bytes per us = GB/s * 1e3"""
        if n <= 0: return 0.0
        return self.bw_curve[min(n, len(self.bw_curve)) - 1]

    # weight-stream rate by (descriptor shape x address region), GB/s, gap17 DMABENCH C35 address map (bmap1/2 medians):
    # '2d' = agent tile-row descriptor (576-B rows, VTCM stride 640), '1d' = contiguous 64 KiB; 'early' = weight-buffer offset
    # below the late-allocation boundary, 'late' = above it. The boundary is an input (AddrMap), it moves with allocation state.
    wtab: tuple = (('2d', 'early', 69.8), ('2d', 'late', 58.95), ('1d', 'early', 71.9), ('1d', 'late', 70.25))
    # decoder-layer weight stream cap during decode (unexplained early-region residual, gap17 4. #5: GEMV windows 67.5-69 GB/s
    # with the chain never idle); FITTED on 1.7B SP early layers (tools/gap17_val.py); lm_head (no concurrent ops) uncapped
    cap_layer: float = 69.56
    use_wtab: bool = True

    # 1-D contiguous agent descriptors in decode layers: FITTED on the gap17 timing experiment x3p (MDFAQ8N, layer spans
    # early 428.9 / late 441.9 us): the bench gain (late 59 -> 70 GB/s) shows up only partly, early region does not gain
    oned_layer: tuple = (68.74, 66.64)     # (early, late) GB/s, see tools/gap17_val.py

    def w_rate(self, shape, region, lm_head=False):
        r = dict(((a, b), v) for a, b, v in self.wtab)[(shape, region)]
        if lm_head: return r
        if shape == '1d': return self.oned_layer[0 if region == 'early' else 1]
        return min(r, self.cap_layer)

    def w_eff(self, K=None, lm_head=False, shape='2d', region='early'):
        """per-descriptor efficiency multiplier relative to the 1-chain rate bw(1) used by the engine model"""
        if not self.use_wtab: return 1.0
        return min(1.0, self.w_rate(shape, region, lm_head) / self.bw(1))

    def ramp(self, t):
        return 1.0 if t >= self.ramp_t or self.ramp_t <= 0 else self.ramp_f0 + (1 - self.ramp_f0) * t / self.ramp_t

    def bw_mix(self, n, regions):
        """n chains, region tag per chain ('kv:L', 'w:<tensor>', ...): far(r) * g(n) / g(r), r = distinct regions,
        g = interleaved curve if K/V is involved, slice curve for slices of one weight matrix"""
        r = len(set(regions))
        if r == n and 'kvs' not in regions: return self.bw(n)
        if any(x.startswith('kv') for x in regions): g = lambda m: self.bw_near[min(m, 6) - 1]
        if any(x == 'kvs' for x in regions):
            return (self.bw(r) * g(n) / g(r)) * self.kv_strided_eff
        else: g = lambda m: self.bw(m) * (1 + (self.bw_slice6 / self.bw_curve[5] - 1) * (min(m, 6) - 1) / 5)
        return self.bw(r) * g(n) / g(r)


@dataclass
class Host:
    """host round trip per token (us), measured with GGML_HEXAGON_HOSTTIME / LLAMA_MDTIME (MEMDEC M2-M5 docs)"""
    rsp_to_graph: float = 203.0    # logits copy + sampling + llama graph/input prep
    enqueue: float = 171.0         # op enqueue + fusion in graph_compute; 15 with MDREUSE
    write: float = 30.0            # until dspqueue_write
    wake: float = 37.0             # write -> DSP batch start (100 us qurt_sleep polling); 17 with MDPOLL
    rsp: float = 25.0              # DSP end -> host receives

    @property
    def total(self): return self.rsp_to_graph + self.enqueue + self.write + self.wake + self.rsp


def host_model(reuse=False, poll=False, greedy=False):
    h = Host()
    if reuse: h.enqueue = 15.0
    if poll: h.wake = 17.0
    if greedy: h.rsp_to_graph = 85.0    # LLAMA_MDGREEDY: prev-rsp -> gc 200 -> 85 us
    return h


# measured host gaps per milestone (TPOT - DSP batch is not used: these are HOSTTIME sums)
HOST_MEASURED = {'M2': 466.0, 'M3': 296.0, 'M4': 275.0, 'M5': 175.0}


def pieces(row, nrows=64, cut=512, src_stride=None, start=0):
    """mean piece size (bytes) of a descriptor of nrows rows of `row` bytes (source rows `src_stride` apart, default contiguous)
    cut at multiples of `cut` in the source address and at row ends (px2 rules 1 and 2: q with cut 512, r with cut 256)"""
    st = row if src_stride is None else src_stride
    n = 0
    for i in range(nrows):
        a = start + i * st; z = a + row
        n += (z - 1) // cut - a // cut + 1
    return nrows * row / n


def shape_qr(shape):
    """(q, r) of an agent / K/V descriptor shape: 's1' = 576-B rows (VTCM stride 640), '1d' / 'row1' = one contiguous run,
    int R = 2-D of contiguous R-byte rows, 'kvt' = per-thread K/V rows of 256 B (strided source)"""
    if shape in ('1d', 'row1'): return 512.0, 256.0
    if shape == 's1': return pieces(576), pieces(576, cut=256)
    if shape == 'kvt': return 256.0, 256.0
    return pieces(shape), pieces(shape, cut=256)


@dataclass
class AddrMap:
    """address map of the weight buffer.: per 2 MiB block, whether it is mapped by 4 KiB SMMU leaves (slow) or by one 2 MiB block
    (fast) (rootdiag); input = the startup map (memdec-map chunk string, 8 MiB chunks, '.' fast / 'S' slow) or the old boundary form
    (bytes at offset >= late_from slow). kv_slow: whether the K/V buffer (allocated after the weights) is in 4 KiB leaves."""
    late_from: float = float('inf')
    blocks: tuple = None              # True = 4 KiB leaves, per 2 MiB block from offset 0
    kv_slow: bool = None
    raw: tuple = None                 # the DSP's own slow bitmap (startup map as measured), used for the MDSR1D shape decision

    BLK = 2 << 20

    @classmethod
    def from_chunks(cls, s, chunk=8 << 20, boundary=None):
        """startup map -> leaf map. The map is a bandwidth measurement right after start and marks isolated chunks in the 2 MiB
        front slow (s8_A_r1: 91 'S' chunks, boundary 208 MiB, same decoder time as s8_A_r2 with 71): the leaf map takes 4 KiB
        leaves from the map's own boundary (start of the long slow run, memdec-map 'boundary') to the end (rootdiag: the heap
        hands out order-9 pages first, so 2 MiB leaves sit at the buffer front); the raw bitmap stays the MDSR1D input."""
        per = chunk // cls.BLK
        raw = tuple(c == 'S' for c in s for _ in range(per))
        if boundary is None:
            i = len(s)
            while i > 0 and s[i - 1] == 'S': i -= 1
            bchunk = i
        else: bchunk = int(boundary * (1 << 20) // chunk)
        b = tuple(i // per >= bchunk for i in range(len(raw)))
        return cls(blocks=b, kv_slow=bool(b) and b[-1], raw=raw)

    def slow(self, off):
        if self.segs is not None: return self._seg_slow(off)
        if self.blocks is None: return off >= self.late_from
        i = int(off // self.BLK)
        return self.blocks[i] if i < len(self.blocks) else (self.blocks[-1] if self.blocks else False)

    def slow_frac(self, off, n):
        """fraction of [off, off+n) in 4 KiB-leaf memory"""
        if n <= 0: return 0.0
        if self.segs is not None:
            return sum(max(0.0, min(z, off + n) - max(a, off)) for a, z, sl in self.segs if sl) / n
        if self.blocks is None:
            return min(1.0, max(0.0, (off + n - self.late_from) / n))
        a = off; tot = 0.0
        while a < off + n:
            z = min(off + n, (a // self.BLK + 1) * self.BLK)
            if self.slow(a): tot += z - a
            a = z
        return tot / n

    def touches_slow(self, off, n, chunk=8 << 20):
        """memdec md8_slow(src) || md8_slow(src + tb - 1) on the 8 MiB-chunk bitmap (MDSR1D decision)"""
        if self.rsegs is not None: return self._raw_slow(off) or self._raw_slow(off + n - 1)
        if self.raw is not None:
            f = lambda o: self.raw[min(int(o // self.BLK), len(self.raw) - 1)] if self.raw else False
            return f(off) or f(off + n - 1)
        return self.slow(off) or self.slow(off + n - 1)

    def region(self, off):
        return 'late' if self.slow(off) else 'early'

    # ---------------------------------------------------------------- Q4B: weights split over several static buffers (<= 1 GiB each)
    # mb = (boundary, maps): boundary = offset in the concatenated weight buffers (allocation order) from which the memory is in
    # 4 KiB SMMU leaves (the heap hands out the order-9 pages first and the buffers are allocated one after the other, so one
    # boundary runs across the buffers: Qwen3-4B session 1 ~944 MiB = inside buffer 0, session 2 ~1277 MiB = 256 MiB into
    # buffer 1); maps[k] = the measured 8 MiB-chunk string of buffer k ('.' / 'S', from its base) or None if it was not mapped.
    # Use bind() with the plan's buffer layout before lookups.
    mb: tuple = None
    segs: tuple = None                # bound: ((a, z, leaf_slow), ...) over the concatenated buffers
    rsegs: tuple = None               # bound: ((a, z), ...) slow chunks the runtime's SR1D decision sees

    @classmethod
    def multi(cls, boundary, maps):
        return cls(mb=(float(boundary), tuple(maps)))

    def bind(self, bufs, wbuf=None, sr_all=False):
        """bufs = [(start, size,...)] of graph.weight_buffers; wbuf = index of the buffer the startup map covers (the one with the
        most weight bytes, first on ties; memdec main.c md_wbuf); sr_all = MDF2 SRALL (the SR1D decision uses the maps of all mapped
        buffers; otherwise addresses outside the map count as fast, memdec.c md8_slow). Single-buffer maps are returned as is."""
        if self.mb is None: return self
        bnd, maps = self.mb
        tot = sum(b[1] for b in bufs)
        if wbuf is None: wbuf = max(range(len(bufs)), key=lambda k: (bufs[k][1], -k))
        segs = ((0.0, min(bnd, tot), False), (min(bnd, tot), float(tot), True)) if bnd < tot else ((0.0, float(tot), False),)
        rs = []
        for k, b in enumerate(bufs):
            if k >= len(maps) or maps[k] is None or not (k == wbuf or sr_all): continue
            base = b[0]           # the map starts at the page-aligned buffer base (rpcmem buffers are page aligned)
            for c, ch in enumerate(maps[k]):
                if ch == 'S': rs.append((base + c * (8 << 20), base + (c + 1) * (8 << 20)))
        return AddrMap(segs=segs, rsegs=tuple(rs), kv_slow=bnd < tot)

    def _seg_slow(self, off):
        for a, z, sl in self.segs:
            if a <= off < z: return sl
        return self.segs[-1][2] if self.segs else False

    def _raw_slow(self, off):
        return any(a <= off < z for a, z in self.rsegs)
