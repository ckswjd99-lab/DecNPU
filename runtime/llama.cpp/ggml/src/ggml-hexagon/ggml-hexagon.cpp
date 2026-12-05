#define _USE_MATH_DEFINES

#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <dlfcn.h>
#include <unistd.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include <atomic>
#include <memory>
#include <chrono>
#include <mutex>
#include <thread>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <sstream>
#include <iomanip>
#include <unordered_set>
#include <unordered_map>
#include <regex>
#include <queue>
#include <deque>
#include <algorithm>
#include <array>
#include <map>
#include <cmath>
#include <initializer_list>

#ifndef M_LOG2E
#    define M_LOG2E 1.44269504088896340736
#endif

#ifdef _WIN32
#    define WIN32_LEAN_AND_MEAN
#    ifndef NOMINMAX
#       define NOMINMAX
#    endif
#    include <windows.h>
#    include <sal.h>
#else
#    include <semaphore.h>
#    include <unistd.h>
#    include <sys/prctl.h>
#endif

#pragma clang diagnostic ignored "-Wnested-anon-types"
#pragma clang diagnostic ignored "-Wlanguage-extension-token"
#pragma clang diagnostic ignored "-Wgnu-anonymous-struct"
#pragma clang diagnostic ignored "-Wmicrosoft-enum-value"

#include <AEEStdErr.h>
#include <dspqueue.h>
#include <rpcmem.h>

#define GGML_COMMON_IMPL_CPP
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-common.h"
#include "htp/kvl/kvl-ids.h"
#include "kvl-plan.h"   // plan-selectable ops
#include "ggml-hexagon.h"
#include "ggml-impl.h"
#include "ggml-quants.h"
#include "htp-opnode.h"
#include <sys/resource.h>
#include "md-plan.h"   // memdec: scheduler plan file (GGML_HEXAGON_MDPLAN)
#include "htp-ops.h"
#include "htp/matmul-ops.h"
#include "htp/binary-ops.h"
#include "htp/flash-attn-ops.h"
#include "htp/unary-ops.h"
#include "htp/get-rows-ops.h"
#include "htp/set-rows-ops.h"
#include "htp/softmax-ops.h"
#include "htp/pool-ops.h"
#include "htp/rope-ops.h"
#include "htp/ssm-conv.h"
#include "htp/gated-delta-net-ops.h"
#include "htp/argsort-ops.h"
#include "htp/concat-ops.h"
#include "htp/cpy-ops.h"
#include "htp_iface.h"
#include "htp-drv.h"

using intvec  = std::vector<int>;
using uintvec = std::vector<unsigned int>;
using u32vec  = std::vector<uint32_t>;

#define GGML_HEXAGON_MAX_SESSIONS          16

#define GGML_HEXAGON_FENCE_SLOT_SIZE       128

struct ggml_hexagon_device_config {
    int         physical_idx = 0;
    int         virtual_idx  = 0;
    int         domain_id    = 0;
    std::string domain_name;
    std::string name;

    std::vector<ggml_hexagon_device_config> mdev_group;
};

static ggml_hexagon_device_config opt_device_configs[GGML_HEXAGON_MAX_SESSIONS];

static int    opt_arch    = 0; // autodetect
static size_t opt_ndev    = 1;
static size_t opt_nhvx    = 0; // use all
static int    opt_nhmx    = 1; // when set, enable HMX; when 0, use HVX only
static size_t opt_vmem    = HTP_OP_MAX_VMEM_DEFAULT;  // max available va space for buffer mappings
static int    opt_etm     = 0;
static int    opt_verbose = 0;
static int    opt_profile = 0; // profiling mode (0-disabled, 1-basic, 2-pmu)
static bool   opt_hostbuf = false;
static bool   opt_dma64   = false;

static size_t opt_mbuf_dyn    = 512ul * 1024 * 1024;      // max dynamic (compute) buffer size
static size_t opt_mbuf_static = 1ul * 1024 * 1024 * 1024; // max static (weight/KV) buffer size
static size_t opt_mbuf_total  = 0;                        // total buffer space limit (0 = unconstrained)

static int    opt_mm_select  = 2; // 2 = HMX -> HVX -> CPU, 1 = HVX -> CPU, 0 = CPU (unsupported)
static int    opt_md_xpf     = 0; // memdec: GGML_HEXAGON_XPREFETCH (0 = off, default behaviour)
static int    opt_md_agentx  = 0;  // memdec DEV2: GGML_HEXAGON_MDAGENTX=1 (experimental, off by default: on v75 the session hangs in warm-up) scalar agent thread beyond the HVX contexts
static size_t opt_md_pf_vtcm = 0; // memdec: GGML_HEXAGON_PF_VTCM = plan vtcm.ring: decode reserve without vtcm.decode_reserve; with it, the op area VTCM - ring of the DECKP decode kernels
static size_t opt_md_pf_dec  = 0; // memdec: GGML_HEXAGON_MDPFDEC = plan vtcm.decode_reserve: reserve of the decode graphs (0 = PF_VTCM)
// (fix A): only decode graphs reserve VTCM. Every other graph (warm-up, prefill, graph reserve) runs with the whole VTCM and no
// prefetch: the stock kernel parameters (HMX FA tiling, HVX quant budgets) and the stock op path, so it is bit-identical to stock llama.cpp.
static size_t md_dec_reserve() { return opt_md_pf_dec ? opt_md_pf_dec : opt_md_pf_vtcm; }
static int    opt_md_bench   = 0; // memdec: GGML_HEXAGON_DMABENCH=1 runs the DSP DMA microbenchmark in the first batch
static int    opt_md_nocomp  = 0; // memdec: GGML_HEXAGON_NOCOMP=1 HVX GEMV streams weights without computing (debug only)
static uint32_t opt_md_flags = 0;
// (plan diag.trace): trace chunks received (records 170 / 173), events of the recorded step (header 171, word 2), header seen; md_trc_drain fetches the rest
static uint32_t md_trc_rx_chunks = 0, md_trc_rx_ne = 0;
static bool     md_trc_rx_hdr = false;
static int    opt_md_hosttime = 0; // memdec: GGML_HEXAGON_HOSTTIME=1 prints a per-batch host/DSP timeline (qtimer ticks)
static uint32_t opt_md_qcap = 0;   // memdec: GGML_HEXAGON_MDQCAP (KiB) agent in-flight cap at all times
static int    opt_md_reuse = 0;    // memdec: GGML_HEXAGON_MDREUSE=1 reuses the finished op batch of an identical cached graph
static int    opt_md_hash  = 0;    // memdec: GGML_HEXAGON_MDHASH=1 logs an FNV-1a hash of each graph's output (logits) after sync
static int    md_vs_ban_n = -1;    // memdec: tokens the DSP argmax excludes (GGML_HEXAGON_MDSPEC_BAN, read lazily)
static int32_t md_vs_ban[HTP_MD_MAX_BAN];
static uint32_t opt_md_fask = 0;
static uint32_t opt_md_t1d = 0;       // memdec: T1D level (GGML_HEXAGON_MDT1D) // memdec: blocks per split-K segment (GGML_HEXAGON_MDFASK)
static uint32_t opt_md_f2 = 0;     // memdec F2: HTP_F2_* (GGML_HEXAGON_MDF2, strtol base 0)
static uint32_t opt_md_idle = 0;   // memdec Q35IDLE: HTP_IDLE_* (GGML_HEXAGON_MDIDLE, strtol base 0)
static uint32_t opt_md_ring = 0;   // memdec: HTP_RING_* (GGML_HEXAGON_MDRING): K/V window outside the weight ring
static uint32_t opt_md_leaf = 0;   // memdec: HTP_LEAF_* (GGML_HEXAGON_MDLEAF, strtoul base 0)
// (plan stream.table): the step-table file the plan names (GGML_HEXAGON_MDQTAB path, GGML_HEXAGON_MDQTABFP its fingerprint); mapped once, attached to every batch
static std::string opt_md_qtab_path;
static uint32_t    opt_md_qtab_fp = 0, md_qt_fd = 0, md_qt_bytes = 0;
static uint32_t opt_md_cwb = 0;      // GGML_HEXAGON_MDCWB = vtcm.conv_wb in 4 KiB units (request md_ring_rsv bits 11..18)
// OPLED: HTP opcode names (the DSP op the ledger timed; fused memdec ops have no ggml op of their own)
static const char * md_htp_op_name(int op) {
    switch (op) {
        case HTP_OP_MUL: return "MUL";
        case HTP_OP_ADD: return "ADD";
        case HTP_OP_SUB: return "SUB";
        case HTP_OP_DIV: return "DIV";
        case HTP_OP_MUL_MAT: return "MUL_MAT";
        case HTP_OP_MUL_MAT_ID: return "MUL_MAT_ID";
        case HTP_OP_MUL_MAT_NX: return "MUL_MAT_NX";
        case HTP_OP_MUL_MAT_ID_NX: return "MUL_MAT_ID_NX";
        case HTP_OP_MUL_MAT_ADD: return "MUL_MAT_ADD";
        case HTP_OP_RMS_NORM: return "RMS_NORM";
        case HTP_OP_RMS_NORM_MUL: return "RMS_NORM_MUL";
        case HTP_OP_UNARY_SILU: return "UNARY_SILU";
        case HTP_OP_UNARY_GELU: return "UNARY_GELU";
        case HTP_OP_UNARY_SIGMOID: return "UNARY_SIGMOID";
        case HTP_OP_UNARY_EXP: return "UNARY_EXP";
        case HTP_OP_UNARY_NEG: return "UNARY_NEG";
        case HTP_OP_UNARY_SOFTPLUS: return "UNARY_SOFTPLUS";
        case HTP_OP_UNARY_TANH: return "UNARY_TANH";
        case HTP_OP_UNARY_ABS: return "UNARY_ABS";
        case HTP_OP_UNARY_LOG: return "UNARY_LOG";
        case HTP_OP_UNARY_RELU: return "UNARY_RELU";
        case HTP_OP_UNARY_STEP: return "UNARY_STEP";
        case HTP_OP_GLU_SWIGLU: return "GLU_SWIGLU";
        case HTP_OP_GLU_SWIGLU_OAI: return "GLU_SWIGLU_OAI";
        case HTP_OP_GLU_GEGLU: return "GLU_GEGLU";
        case HTP_OP_GLU_GEGLU_QUICK: return "GLU_GEGLU_QUICK";
        case HTP_OP_SOFTMAX: return "SOFTMAX";
        case HTP_OP_ADD_ID: return "ADD_ID";
        case HTP_OP_ROPE: return "ROPE";
        case HTP_OP_FLASH_ATTN_EXT: return "FLASH_ATTN_EXT";
        case HTP_OP_SET_ROWS: return "SET_ROWS";
        case HTP_OP_GET_ROWS: return "GET_ROWS";
        case HTP_OP_SCALE: return "SCALE";
        case HTP_OP_CPY: return "CPY";
        case HTP_OP_CPY_FENCE: return "CPY_FENCE";
        case HTP_OP_ARGSORT: return "ARGSORT";
        case HTP_OP_TOP_K: return "TOP_K";
        case HTP_OP_SQR: return "SQR";
        case HTP_OP_SQRT: return "SQRT";
        case HTP_OP_SUM: return "SUM";
        case HTP_OP_SUM_ROWS: return "SUM_ROWS";
        case HTP_OP_SSM_CONV: return "SSM_CONV";
        case HTP_OP_REPEAT: return "REPEAT";
        case HTP_OP_CUMSUM: return "CUMSUM";
        case HTP_OP_FILL: return "FILL";
        case HTP_OP_DIAG: return "DIAG";
        case HTP_OP_SOLVE_TRI: return "SOLVE_TRI";
        case HTP_OP_L2_NORM: return "L2_NORM";
        case HTP_OP_GATED_DELTA_NET: return "GATED_DELTA_NET";
        case HTP_OP_TRI: return "TRI";
        case HTP_OP_PAD: return "PAD";
        case HTP_OP_NORM: return "NORM";
        case HTP_OP_CONCAT: return "CONCAT";
        case HTP_OP_CLAMP: return "CLAMP";
        case HTP_OP_LEAKY_RELU: return "LEAKY_RELU";
        case HTP_OP_IM2COL: return "IM2COL";
        case HTP_OP_FENCE: return "FENCE";
        case HTP_OP_ALLREDUCE: return "ALLREDUCE";
        case HTP_OP_ALLREDUCE_ADD: return "ALLREDUCE_ADD";
        case HTP_OP_GLU_SWIGLU_CLAMP: return "GLU_SWIGLU_CLAMP";
        case HTP_OP_MDEV_GROUP: return "MDEV_GROUP";
        case HTP_OP_ROLL: return "ROLL";
        case HTP_OP_ARGMAX: return "ARGMAX";
        case HTP_OP_UNARY_GELU_ERF: return "UNARY_GELU_ERF";
        case HTP_OP_GLU_GEGLU_ERF: return "GLU_GEGLU_ERF";
        case HTP_OP_POOL_2D: return "POOL_2D";
        case HTP_OP_POOL_1D: return "POOL_1D";
        case HTP_OP_UNARY_GELU_QUICK: return "UNARY_GELU_QUICK";
        case HTP_OP_MD_CONVSTEP: return "MD_CONVSTEP";
        case HTP_OP_MD_GDNPREP: return "MD_GDNPREP";
        case HTP_OP_MD_GNORM: return "MD_GNORM";
        case HTP_OP_MD_ROWNORM: return "MD_ROWNORM";
        case HTP_OP_MD_GATEMUL: return "MD_GATEMUL";
        case HTP_OP_MD_RSSYNC: return "MD_RSSYNC";
        default: return "?";
    }
}
static uint32_t opt_md_kvt = 0;     // GGML_HEXAGON_MDKVT = declared shadow bytes (plan qwen35.kv_tiled + resources.kv_shadow_bytes): decode FA K/V in the HMX tile layout (mirror of the KV cache buffer)
static ggml_backend_buffer_t md_kvt_cache = nullptr, md_kvt_mirror = nullptr;   // (kv_tiled): the KV cache buffer the decode FA reads, its tile-layout shadow
static uint32_t md_kvt_epoch = 1;    // (kv_tiled): bumped on every write of the cache outside a decode step (prefill batch, host access): the DSP rebuilds a layer's shadow when its epoch differs
static uint32_t opt_md_sres = 0;    // GGML_HEXAGON_MDSRES = vtcm.static bytes of a Qwen3.5 step plan with resident static rows (request md_sres, decode batches)
static uint32_t opt_md_islot = 0;   // GGML_HEXAGON_MDISLOT = vtcm.islot bytes (Qwen3.5 armed step: both private input slots; request md_qtab_rsv, decode batches)
static uint32_t opt_md_grb = 0;      // GGML_HEXAGON_MDGRB = vtcm.gdn_rec_buf in 4 KiB units (request md_ring_rsv bits 19..27)
static uint32_t opt_md_dv = 0;       // GGML_HEXAGON_MDDV = descriptor variant of the step tables (request md_ring_rsv bits 28..31)
static uint32_t opt_md_popt = 0;     // GGML_HEXAGON_MDOPT = md_qtab.opt of the plan's step tables (plan options: fuse gdnprep / gnorm / attf_arena, qwen35.conv_wb, vtcm.gdn_rec_buf), request md_ring_rsv bits 6..10
static uint32_t opt_md_sd = 0;       // GGML_HEXAGON_MDSD = md_qtab.sd of the plan's step tables (plan stream.static), decode batches only (request md_ring_rsv bits 1..5)
static uint32_t opt_md_arena = 0;    // GGML_HEXAGON_MDARENA = arena bytes | diag.arena_count (bit 0) (plan vtcm.arena), decode batches only
static int      opt_md_tokdirect = 0;   // (plan host.token_direct, needs step.logits token): the published token goes to the sampler directly (env GGML_HEXAGON_MDTOKEN); no -inf fill, no 0.5 MB copy of the logits, no sampler scan: the host generates no DDR traffic during an armed step
static const void * md_direct_ptr = nullptr;   // host address of the logits tensor whose copy get_tensor skips (set by v_wait for the batch whose token was published)
static uint32_t opt_md_vspin = 0;   // GGML_HEXAGON_MDVSPIN (plan key host.vspin_us): spacing of the polls of V, spent in a timer spin (no sleep, no DRAM traffic between polls)
static uint32_t opt_md_vpoll = 0;   // GGML_HEXAGON_MDVPOLL (plan key host.vpoll_us): sleep between polls of the commit word V (0 = busy poll)
static uint32_t opt_md_failinj = 0;   // GGML_HEXAGON_MDFAILINJ=<class>:<step> (diagnostic, needs MDALLOWENV): class 1 worker consume, 2 fix-up of w0, 3 agent issue; step = step index since the fresh start
// MDSELFRUN (declared diagnostic, GGML_HEXAGON_MDSELFRUN=<start>:<n>, needs step.varm + step.lslot + step.logits token): the <start>-th decode batch (1-based count of the
// V-protocol decode batches of the run) carries n; the DSP commits it, runs the next n decode steps on its own (DSP arg-max, no host request, no V, no response), then answers
// the trigger with a token log in its L area. The host does not poll V for the trigger: it sleeps in dspqueue_read until the response. The trigger must be the last decode
// step of the run (llama-completion -n <start> + 1): the DSP state is n steps ahead of the host after the window, so a decode batch after it aborts the run.
// GGML_HEXAGON_MDTOKLOG=1: every token published in V is printed ("mdtok <decode#> <token>"), the reference of the self-run log.
static uint32_t opt_md_sr_start = 0, opt_md_sr_n = 0;
static uint32_t opt_md_l2 = 0;
static bool     opt_md_bt = false;   // GGML_HEXAGON_MDBUFTRACE set (records 262-266 are BT records; excludes GGML_HEXAGON_MDL2, which reuses 262 / 264)
static std::vector<std::array<uint32_t, 6>> & md_l2z_opv() { static std::vector<std::array<uint32_t, 6>> v(1024, std::array<uint32_t, 6>{ 0, 0, 0, 0, 0, 0 }); return v; }   // per-op sums (records 265 / 266)
static uint32_t opt_md_l2z = 0;   // GGML_HEXAGON_MDL2Z=<mask 0..7>: 1 no unified-block l2fetch per armed step, 2 no op-batch l2fetch per armed step, 4 one live tensor table
static bool opt_md_logout_none = false;   // L2R: plan step.logits_out none (GGML_HEXAGON_MDLOGOUT=0) // GGML_HEXAGON_MDL2=<grp 1|2>[,<skip steps>[,<pad KiB>]] -> req.md_selfrun_rsv; records 262 of the armed steps
static int      opt_md_toklog = 0;
static uint64_t md_sr_seq = 0;      // seq of the trigger batch (0 = none sent)
static uint32_t md_sr_ndec = 0;     // V-protocol decode batches sent so far
static bool     md_sr_done = false;
static int64_t  md_sr_t0_us = 0; static struct timespec md_sr_rt0; static struct rusage md_sr_ru0, md_sr_rt0u;
static uint32_t opt_md_lslot_bytes = 0;   // plan step.lslot: bytes of the L area behind the result words of every batch slot (vocab * 4, 4 KiB aligned)
static uint32_t opt_md_tail = 0;   // memdec TAIL: HTP_TAIL_* (GGML_HEXAGON_MDTAIL, strtol base 0)
static uint32_t opt_md_apoll = 0;  // GGML_HEXAGON_MDAWP = plan diag.agent_wait_pause cycles (request md_tail2_rsv bits 0..15, HTP_APOLL_*)
static uint32_t opt_md_tail2 = 0;  // MX: HTP_T2_* (Llama-tree step options, named env words only)
static uint32_t opt_md_pwr = 0;    // memdec F1: HTP_PWR_* extra DSP power votes (GGML_HEXAGON_MDPWR, strtol base 0)
static uint32_t opt_md_flags3 = 0; // memdec: HTP_MD3_* bits of htp_opbatch_req.md_rsv2 (MDMAP / MDD2T / MDMERGE / MDB8 / MDPOLLC / MDISSUE)
static int    opt_md_split = 0;    // memdec: GGML_HEXAGON_MDSPLIT=1 split Q4_0 tile-row layout (not output.weight), =2 also output.weight
static int    opt_md_alog  = 0;    // memdec: GGML_HEXAGON_MDALOG=1 logs every rpcmem (dma-buf) allocation / free in order
static int    md_alloc_late = 0;   // memdec: GGML_HEXAGON_MDALATE=1 allocates the opqueue buffer at the first batch (after the weights)
static uint64_t opt_md_vbmask[HTP_KVL_VBMASK_WORDS] = { 0 };   // KVL device bench selection (GGML_HEXAGON_MDVBENCH / MDVSET / MDVSHAPE / MDVTHR)
static_assert(sizeof(kvl_ids) / sizeof(kvl_ids[0]) <= 64 * HTP_KVL_VBMASK_WORDS, "KVL registry has more rows than md_vbmask bits (htp-ops.h HTP_KVL_VBMASK_WORDS): rows past the mask could never be benched");
static uint32_t opt_md_vbcfg = 0;
static uint32_t opt_md_agmin = 0;   // GGML_HEXAGON_MDAGMIN=<KiB>: the agent thread computes a GEMV tile (ring full) only while >= this many KiB are in flight (A/B experiment)
static uint32_t opt_md_ebv[4] = { 0, 0, 0, 0 };   // GGML_HEXAGON_MDEBVAR=infl_kib,gap_ns,stall_us,drain,small_thr,small_period_us: effective-bound replay variants
// MDGDNCHK=q: quiet recorder. The per-op records and the check counters are kept in memory (no per-batch host lines) and written once at process exit to GGML_HEXAGON_MDGCDUMP=<file>.
static bool opt_gc_quiet = false;
static std::vector<std::array<uint32_t, 11>> gc_log;
static uint32_t gc_sum_words[12];
static uint32_t md_v_wait_ms(void) {   // a4k23: GGML_HEXAGON_MDVWAIT_MS overrides the V-protocol wait per batch (diagnostic runs whose step takes longer, e.g. MDFACHK)
    static uint32_t v = 0;
    if (!v) { const char * e = getenv("GGML_HEXAGON_MDVWAIT_MS"); v = e ? (uint32_t) strtoul(e, nullptr, 0) : 0u; if (!v) v = HTP_V_WAIT_MS; }
    return v;
}
static bool opt_farec = false;   // GGML_HEXAGON_MDFAREC=1: quiet per-FA records + spec events, written at exit to MDGCDUMP
static std::vector<std::array<uint32_t, 36>> far_log;
static uint32_t spec_ev[16][6], spec_ev_n = 0;
static bool opt_armchk = false;
static uint32_t arm_ev[12][6], arm_ev_n = 0, arm_cnt = 0;
static std::vector<std::array<uint32_t, 11>> armr_log;
static void gc_dump_at_exit();
struct gc_dumper { ~gc_dumper() { gc_dump_at_exit(); } };
static gc_dumper gc_dumper_instance;
static uint32_t opt_md_hangwd = 0;   // GGML_HEXAGON_MDHANGWD=<s>: when a DSP reply is overdue by this many seconds, print the batch and the DSP progress marker (last started / finished op; also sets MDHANGMARK in the DSP)
static uint32_t opt_md_ebound = 0;   // GGML_HEXAGON_MDEBOUND=<n_kv>: DMA-only replay of one decode step (effective bound, htp/md-ebound.c)
static uint8_t  opt_md_kvl[HTP_KVL_SLOTS] = { 0 };   // kernel variant library: registry index + 1 per op (GGML_HEXAGON_MDKVL="fa_qk=<id>,fa_pv=<id>,gemv=<id>")
static uint32_t opt_md_flags2 = 0; // memdec: HTP_MD2_* (GGML_HEXAGON_MDFABO / MDFA5P / MDFAKV / MDTMAX / MDF_ATT / MDKVTRACE / MDFAQK2)
static int    opt_md_fadec = 0;    // memdec: GGML_HEXAGON_MDFADEC=1 keeps one-token decode FLASH_ATTN_EXT on the HVX kernel (prefill unchanged)
// memdec op fusion (decode, one token): GGML_HEXAGON_MDF_NORM / MDF_GLU / MDF_ROPE / MDF_SR = 1
enum {
    MD_FUSE_NORM = 1, // RMS_NORM+MUL folded into the next GEMV's activation quantization
    MD_FUSE_GLU  = 2, // SWIGLU folded into the down-projection's activation quantization
    MD_FUSE_ROPE = 4, // q_norm / k_norm (RMS_NORM+MUL) folded into the following ROPE
    MD_FUSE_SR   = 8, // the two SET_ROWS (K, V cache) in one dispatch
};
static uint32_t opt_md_fuse = 0;

static inline uint64_t md_ticks() {
#if defined(__aarch64__)
    uint64_t v; asm volatile("mrs %0, cntvct_el0" : "=r"(v)); return v; // 19.2 MHz system counter = DSP qtimer
#else
    return 0;
#endif
}
static int    opt_hmx_min_nrows = HTP_MM_HMX_MIN_NROWS; // memdec: HMX matmul only when M > this (GGML_HEXAGON_HMX_MIN_NROWS, default 4)
static int    opt_fa_select  = 2; // 2 = HMX -> HVX -> CPU, 1 = HVX -> CPU, 0 = CPU (unsupported)
static int    opt_fa_head_split = 1; // 1 = partition flash_attn by KV heads in multicore (default on), 0 = token-based (original)
static int    opt_gdn_select = 2; // 2 = HMX -> HVX, 1 = HVX, 0 = CPU (unsupported)
static int    opt_ar_select  = 2; // 2 = fused ALLREDUCE+ADD (default), 1 = unfused ALLREDUCE, 0 = fallback to CPY+FENCE
static int    opt_ar_scatter = 1; // 1 = reduce-scatter the fused ALLREDUCE+ADD (default), 0 = full reduction

// Default PMU events, if profiling with PMU (mode=2) is enabled
// See https://docs.qualcomm.com/doc/80-N2040-60/topic/pmu-events.html
//     https://docs.qualcomm.com/doc/80-N2040-61/topic/hvx-pmu-events.html
static u32vec opt_pmu_evt { 0x3, 0x111, 0x100, 0x105, 0x240, 0x256, 0x7D, 0x8C };

static int opt_opbatch  = 1280; // max number of ops in a batch
static int opt_opqueue  = 8;   // max number of pending batches
static int opt_optrace  = 0;    // trace buffer size per thread (0 means default)
static int opt_oppoll   = 0;    // polling for batch completions
static int opt_opfusion = 1;    // enable/disable op fusion

enum ggml_hexagon_fusion_flags {
    GGML_HEXAGON_FUSE_ALLREDUCE_ADD = (1 << 1), // 2
    GGML_HEXAGON_FUSE_RMS_NORM_MUL  = (1 << 2), // 4
    GGML_HEXAGON_FUSE_MUL_MAT_ADD   = (1 << 3), // 8
    GGML_HEXAGON_FUSE_MUL_MAT_NX    = (1 << 4), // 16
    GGML_HEXAGON_FUSE_MUL_MAT_ID_NX = (1 << 5), // 32
    GGML_HEXAGON_FUSE_GDN_CPY       = (1 << 6), // 64
};

static inline bool ggml_hexagon_is_fusion_enabled(int flag) {
    if (opt_opfusion <= 0) return false;
    if (opt_opfusion == 1) return true; // 1 enables all
    return (opt_opfusion & flag) != 0;
}

static std::regex* opt_opfilter = NULL; // regex of ops to not claim

#define HEX_VERBOSE(...) \
    if (opt_verbose) GGML_LOG_DEBUG(__VA_ARGS__)

static const char * status_to_str(uint32_t status) {
    switch (status) {
        case HTP_STATUS_OK:
            return "OK";
        case HTP_STATUS_NO_SUPPORT:
            return "NO-SUPPORT";
        case HTP_STATUS_INVAL_PARAMS:
            return "INVAL-PARAMS";
        case HTP_STATUS_VTCM_TOO_SMALL:
            return "VTCM-TOO-SMALL";
        case HTP_STATUS_INTERNAL_ERR:
            return "INTERNAL-ERROR";
        default:
            return "UNKNOWN";
    }
}

// ** debug helpers

static void ggml_hexagon_dump_op_exec(const std::string &sess_name, const htp_opnode & node, const uint32_t req_flags) {
    if (!opt_verbose) return;

    htp_opformat fmt(node);
    GGML_LOG_DEBUG("ggml-hex: %s execute-op %s|%s|%s|%s|%s|%s|%s|flags 0x%x\n", sess_name.c_str(),
                node.op_name().c_str(), fmt.names, fmt.dims, fmt.types, fmt.strides, fmt.buffs, fmt.kparams, req_flags);
}

static void ggml_hexagon_dump_op_supp(const std::string &sess_name, const struct ggml_tensor * op, bool supp) {
    if (!opt_verbose) return;

    htp_opformat fmt(htp_opformat(htp_opnode(HTP_OP_INVALID, const_cast<ggml_tensor*>(op))));
    GGML_LOG_DEBUG("ggml-hex: %s supports-op %s|%s|%s|%s|%s|%s|%s\n", sess_name.c_str(),
                ggml_op_desc(op), fmt.names, fmt.dims, fmt.types, fmt.strides, fmt.buffs, supp ? "yes" : "no");
}

static const char * htp_event_name(uint16_t id) {
    switch (id) {
        case HTP_TRACE_EVT_DMA:            return "DMA";
        case HTP_TRACE_EVT_DMA_PF:         return "DMA_PF";
        case HTP_TRACE_EVT_PREP_FLUSH:     return "PREP_FLUSH";
        case HTP_TRACE_EVT_PREP_DIRTY:     return "PREP_DIRTY";
        case HTP_TRACE_EVT_MD_TENS:        return "MD_TENS";
        case HTP_TRACE_EVT_MD_PLAN:        return "MD_PLAN";
        case HTP_TRACE_EVT_MD_KV:          return "MD_KV";
        case HTP_TRACE_EVT_MD_FASET:       return "MD_FASET";
        case HTP_TRACE_EVT_MD_AGBLK:       return "MD_AGBLK";
        case HTP_TRACE_EVT_MD_WAKE:        return "MD_WAKE";
        case HTP_TRACE_EVT_MD_SSSW:        return "MD_SSSW";
        case HTP_TRACE_EVT_MD_SSHW:        return "MD_SSHW";
        case HTP_TRACE_EVT_MD_SSFX:        return "MD_SSFX";
        case HTP_TRACE_EVT_MD_FARW:        return "MD_FARW";
        case HTP_TRACE_EVT_MD_FARD:        return "MD_FARD";
        case HTP_TRACE_EVT_MD_FAPV:        return "MD_FAPV";
        case HTP_TRACE_EVT_MD_SSMAC:       return "MD_SSMAC";
        case HTP_TRACE_EVT_MD_SSSG:        return "MD_SSSG";
        case HTP_TRACE_EVT_HVX_COMP:       return "HVX_COMP";
        case HTP_TRACE_EVT_HVX_A_QUANT:    return "HVX_A_QUANT";
        case HTP_TRACE_EVT_HVX_A_PREP:     return "HVX_A_PREP";
        case HTP_TRACE_EVT_HVX_W_DEQUANT:  return "HVX_W_DEQUANT";
        case HTP_TRACE_EVT_HVX_W_PREP:     return "HVX_W_PREP";
        case HTP_TRACE_EVT_HVX_O_PROC:     return "HVX_O_PROC";
        case HTP_TRACE_EVT_HVX_FA_QK:      return "HVX_QK_FA";
        case HTP_TRACE_EVT_HVX_FA_SFM:     return "HVX_SFM_FA";
        case HTP_TRACE_EVT_HVX_FA_Q_PREP:  return "HVX_Q_PREP";
        case HTP_TRACE_EVT_HVX_FA_K_PREP:  return "HVX_K_PREP";
        case HTP_TRACE_EVT_HVX_FA_V_PREP:  return "HVX_V_PREP";
        case HTP_TRACE_EVT_HVX_GDN_PREP:   return "HVX_GDN_PREP";
        case HTP_TRACE_EVT_HVX_GDN_SOLVE:  return "HVX_GDN_SOLVE";
        case HTP_TRACE_EVT_HVX_GDN_V_PREP: return "HVX_GDN_V_PREP";
        case HTP_TRACE_EVT_HVX_GDN_D_PREP: return "HVX_GDN_D_PREP";
        case HTP_TRACE_EVT_HVX_GDN_OUT:    return "HVX_GDN_OUT";
        case HTP_TRACE_EVT_HVX_GDN_STATE:  return "HVX_GDN_STATE";
        case HTP_TRACE_EVT_HVX_GDN_REM:    return "HVX_GDN_REM";
        case HTP_TRACE_EVT_HMX_COMP:       return "HMX_COMP";
        case HTP_TRACE_EVT_L2FLUSH:        return "L2FLUSH";
        case HTP_TRACE_EVT_INIT:           return "INIT";
        case HTP_TRACE_EVT_BUFF:           return "BUFF";
        case HTP_TRACE_EVT_FENCE:          return "FENCE";
        default:                           return "UNKNOWN";
    }
}

static void ggml_hexagon_dump_op_prof(const std::string &sess_name, const htp_opnode & node, const htp_prof_desc & pd) {
    if (!opt_profile) return;

    uint32_t op_usec = pd.usecs;
    uint32_t op_cycles = pd.cycles_stop - pd.cycles_start;
    const uint32_t * pmu = pd.pmu;

    char pmu_str[256] = "";
    if (opt_profile == 2) {
        static_assert(HTP_PROF_PMU_NCNT == 8, "current implementation assumes 8 PMU counters");
        snprintf(pmu_str, sizeof(pmu_str), " pmu [%u,%u,%u,%u,%u,%u,%u,%u]",
                pmu[0], pmu[1], pmu[2], pmu[3], pmu[4], pmu[5], pmu[6], pmu[7]);
    }

    htp_opformat fmt(node);
    float mhz = op_usec > 0 ? (float) op_cycles / op_usec : 0.0f;
    if (opt_md_tail & HTP_TAIL_OPTRACE) {   // memdec TAIL: agent bytes landed / issued at op start / end, op-chain DMA bytes (x 128 B)
        snprintf(pmu_str, sizeof(pmu_str), " mdtl %u %u %u %u %u %u", pmu[0], pmu[1], pmu[2], pmu[3], pmu[4], pmu[5]);
    }
    if (opt_md_flags & HTP_MD_OPHASH) {   // ringbits debug: dst hash of every op (pmu[7] from the DSP)
        snprintf(pmu_str, sizeof(pmu_str), " ophash %08x chunks %08x,%08x,%08x,%08x,%08x,%08x,%08x", pmu[7], pmu[0], pmu[1], pmu[2], pmu[3],
                 pmu[4], pmu[5], pmu[6]);
    }
    GGML_LOG_DEBUG("ggml-hex: %s profile-op %s|%s|%s|%s|%s|%s|usec %u cycles %u start %u mhz %.1f%s\n", sess_name.c_str(),
            node.op_name().c_str(), fmt.names, fmt.dims, fmt.types, fmt.strides, fmt.kparams, op_usec, op_cycles, pd.cycles_start, mhz, pmu_str);
}

static void ggml_hexagon_dump_batch_prof(const std::string & sess_name, const htp_opbatch_rsp & rsp) {
    uint64_t batch_cycles = rsp.cycles_stop - rsp.cycles_start;
    float batch_mhz = rsp.usecs > 0 ? (float) batch_cycles / rsp.usecs : 0.0f;

    char evt_str[256] = "----";
    if (opt_profile == 3) {
        snprintf(evt_str, sizeof(evt_str), "evt-cnt %u,%u,%u,%u,%u,%u,%u,%u,%u,%u,%u",
                rsp.n_traces[0], rsp.n_traces[1], rsp.n_traces[2], rsp.n_traces[3],
                rsp.n_traces[4], rsp.n_traces[5], rsp.n_traces[6], rsp.n_traces[7],
                rsp.n_traces[8], rsp.n_traces[9], rsp.n_traces[10]);
    }

    GGML_LOG_DEBUG("ggml-hex: %s profile-op OPBATCH|----|n-ops %u|%s|----|----|usec %u cycles %llu start %llu mhz %.1f\n",
                   sess_name.c_str(), rsp.n_ops, evt_str, rsp.usecs, (unsigned long long) batch_cycles, (unsigned long long) rsp.cycles_start, batch_mhz);
}

static void ggml_hexagon_dump_trace_events(const std::string & sess_name, const htp_opbatch_rsp & rsp,
                                           const htp_trace_desc * trace_events, uint32_t n_traces) {
    if (opt_profile == 3 && trace_events) {
        uint32_t valid_cnt[HTP_MAX_NTHREADS + 1] = {0};
        for (uint32_t t = 0; t <= HTP_MAX_NTHREADS; t++) {
            uint32_t count = rsp.n_traces[t];
            valid_cnt[t] = count > n_traces ? n_traces : count;
        }

        for (uint32_t t = 0; t <= HTP_MAX_NTHREADS; t++) {
            for (uint32_t idx = 0; idx < valid_cnt[t]; idx++) {
                const auto & e = trace_events[t * n_traces + idx];
                bool is_stop = (e.info & 0x8000) != 0;
                uint16_t info = e.info & 0x7FFF;
                GGML_LOG_DEBUG("ggml-hex: %s trace-evt %s: thread %u info %u %s %u\n",
                               sess_name.c_str(), htp_event_name(e.id), t, info, is_stop ? "stop" : "start", e.cycles);
            }
        }
    }
}

enum ggml_hexagon_tensor_flags {
    GGML_HEXAGON_TENSOR_REPACK    = (1 << 0),
    GGML_HEXAGON_TENSOR_WEIGHT    = (1 << 1),
    GGML_HEXAGON_TENSOR_FENCE     = (1 << 2),
    GGML_HEXAGON_TENSOR_FUSEABLE  = (1 << 3),
    GGML_HEXAGON_TENSOR_MDSPLIT   = (1 << 4),   // memdec: Q4_0 repacked in the split tile-row layout
};

static inline bool ggml_hexagon_is_repack_type(enum ggml_type type) {
    return type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 ||
           type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_NL ||
           type == GGML_TYPE_MXFP4 || type == GGML_TYPE_Q6_K ||
           type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
           type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q2_K;
}

// Size of one repacked row in the DSP tiled layout. The K-quant tiles store uncompressed scales/mins,
// so they are larger than the ggml blocks. For the other repack types the tile has the same size as the ggml blocks.
static inline size_t ggml_hexagon_tiled_row_size(enum ggml_type type, int64_t ne0) {
    if (type == GGML_TYPE_Q6_K) {
        return (size_t) (ne0 / 32) * (HTP_MM_WEIGHT_TILE_SIZE_Q6_K / 32);
    }
    if (type == GGML_TYPE_Q4_K) {
        return (size_t) (ne0 / 32) * (HTP_MM_WEIGHT_TILE_SIZE_Q4_1 / 32);
    }
    if (type == GGML_TYPE_Q5_K) {
        return (size_t) (ne0 / 32) * (HTP_MM_WEIGHT_TILE_SIZE_Q5_K / 32);
    }
    if (type == GGML_TYPE_Q3_K) {
        return (size_t) (ne0 / 32) * (HTP_MM_WEIGHT_TILE_SIZE_Q3_K / 32);
    }
    if (type == GGML_TYPE_Q2_K) {
        return (size_t) (ne0 / 32) * (HTP_MM_WEIGHT_TILE_SIZE_Q2_K / 32);
    }
    return ggml_row_size(type, ne0);
}

static inline bool ggml_hexagon_is_hmx_weight_type(enum ggml_type type) {
    return type == GGML_TYPE_F16 || type == GGML_TYPE_F32 || ggml_hexagon_is_repack_type(type);
}

struct ggml_hexagon_session;

static void ggml_hexagon_precompute_matmul_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_mm_kernel_params * kparams
);

static void ggml_hexagon_precompute_fused_matmul_add_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * src2,
    const struct ggml_tensor * dst,
    struct htp_mm_kernel_params * kparams
);

static void ggml_hexagon_precompute_unary_params(
    const struct ggml_hexagon_session * sess,
    uint32_t op,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_unary_kernel_params * kparams
);

static bool ggml_hexagon_precompute_binary_params(
    const struct ggml_hexagon_session * sess,
    uint32_t op,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_binary_kernel_params * kparams
);

static void ggml_hexagon_precompute_get_rows_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_get_rows_kernel_params * kparams
);

static void ggml_hexagon_precompute_set_rows_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_set_rows_kernel_params * kparams
);

static void ggml_hexagon_precompute_softmax_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_softmax_kernel_params * kparams
);

static void ggml_hexagon_precompute_rope_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_rope_kernel_params * kparams
);

static void ggml_hexagon_precompute_ssm_conv_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_ssm_conv_kernel_params * kparams
);

static void ggml_hexagon_precompute_gated_delta_net_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_gdn_kernel_params * kparams
);

static void ggml_hexagon_precompute_sort_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    bool is_top_k,
    struct htp_sort_kernel_params * kparams
);

static void ggml_hexagon_precompute_pool_2d_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * dst,
    struct htp_pool_2d_kernel_params * kparams,
    bool is_pool_1d
);

static bool ggml_hexagon_precompute_concat_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_concat_kernel_params * kparams
);

static bool ggml_hexagon_precompute_cpy_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_copy_kernel_params * kparams
);

static void ggml_hexagon_precompute_fused_mmnx_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * act,
    int32_t n_weights,
    struct htp_mm_kernel_params * kparams
);

static void ggml_hexagon_precompute_fused_mmidnx_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * act,
    const struct ggml_tensor * dst,
    int32_t n_weights,
    struct htp_mm_kernel_params * kparams
);

static bool ggml_hexagon_precompute_allreduce_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * dst,
    uint32_t rank,
    uint32_t n_ranks,
    bool has_add,
    bool is_row_bcast,
    bool is_shard_ok,
    struct htp_allreduce_kernel_params * kparams
);

static bool ggml_hexagon_rows_stride(const int64_t * ne, const size_t * nb, size_t * stride);
static bool ggml_hexagon_matmul_can_collapse(const struct ggml_tensor * src0, const struct ggml_tensor * src1, const struct ggml_tensor * dst);
static ggml_tensor ggml_hexagon_tensor_collapse_rows(const struct ggml_tensor * t);

static bool mm_is_hmx_eligible(const ggml_tensor * t);
static htp_op_code op_remap_to_htp(const ggml_tensor * t);
static bool is_supported_mul_mat_nx_kernel(const ggml_tensor * src0, const struct htp_mm_kernel_params * kparams);
static bool is_supported_mul_mat_id_nx_kernel(const ggml_tensor * src0, const struct htp_mm_kernel_params * kparams);
static bool is_mergeable_mul_mat(const ggml_tensor * t);
static bool is_mergeable_mul_mat_pair(const ggml_tensor * n1, const ggml_tensor * n2);
static bool is_mergeable_mul_mat_id(const ggml_tensor * t);
static bool is_mergeable_mul_mat_id_pair(const ggml_tensor * n1, const ggml_tensor * n2);

// ** backend sessions

struct ggml_hexagon_tensor_extra {
    std::vector<uint8_t> shadow_buf;
    size_t               shadow_size { 0 };
    uint32_t             flags { 0 };
    uint32_t             md_uses { 0xffffffffu }; // memdec: graph use count (0xffffffff = view / output / unknown)
};

static inline bool ggml_hexagon_tensor_is_fuseable(const struct ggml_tensor * t) {
    if (!t->extra) return false;
    auto extra = (const struct ggml_hexagon_tensor_extra *) t->extra;
    return (extra->flags & GGML_HEXAGON_TENSOR_FUSEABLE) != 0;
}

static inline bool ggml_hexagon_tensors_overlap(const struct ggml_tensor * a, const struct ggml_tensor * b) {
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t b0 = (uintptr_t) b->data;
    const uintptr_t a1 = a0 + ggml_nbytes(a);
    const uintptr_t b1 = b0 + ggml_nbytes(b);

    return a0 < b1 && b0 < a1;
}

static inline bool ggml_hexagon_can_row_partition(const struct ggml_tensor * t) {
    if (t->ne[1] > 1 && (t->nb[1] & 127) != 0) return false;
    if (t->ne[2] > 1 && (t->nb[2] & 127) != 0) return false;
    if (t->ne[3] > 1 && (t->nb[3] & 127) != 0) return false;
    return true;
}

struct htp_opnode;

struct ggml_hexagon_opbatch;
struct ggml_hexagon_opqueue;
struct ggml_hexagon_shared_buffer;
struct ggml_hexagon_fence_buffer;
struct ggml_hexagon_session;
struct ggml_backend_hexagon_device_context;

struct ggml_hexagon_mdev_group {
    uint32_t idx   = 0;
    uint32_t count = 1;
    std::vector<std::unique_ptr<ggml_hexagon_session>> sessions;
};

struct ggml_backend_hexagon_comm_context {
    std::vector<ggml_backend_t> backends;
    size_t                      n_backends = 0;
    volatile uint32_t *         fence_slots[GGML_HEXAGON_MAX_SESSIONS] = {};
    ggml_tensor                 fence_tensors[GGML_HEXAGON_MAX_SESSIONS] = {};
};

struct ggml_hexagon_event {
    ggml_hexagon_session * sess         = nullptr;
    ggml_hexagon_session * fence_sess   = nullptr;
    volatile uint32_t *    fence_slot   = nullptr;
    ggml_tensor            fence_tensor = {};
    uint32_t               seq          = 0;
};

struct ggml_hexagon_session {
    std::string      name;
    remote_handle64  handle;
    dspqueue_t       queue;
    uint32_t         session_id;
    uint32_t         domain_id;
    uint64_t         queue_id;
    int              phys_idx;
    int              virt_idx;
    bool             valid_session;
    bool             valid_handle;
    bool             valid_queue;
    bool             valid_iface;

    ggml_hexagon_opbatch* op_batch;
    ggml_hexagon_opqueue* op_queue;

    std::unordered_map<int, std::unique_ptr<ggml_hexagon_shared_buffer>> cloned_buffers;
    std::unordered_set<ggml_hexagon_session *>                           virt_peers;
    std::unordered_set<ggml_hexagon_session *>                           phys_peers;

    uint32_t n_threads   = 0;
    uint32_t n_threads_fa = 0; // memdec: FLASH_ATTN_EXT threads (= n_threads unless XPREFETCH=2 dedicates one thread to the DMA agent)
    uint32_t n_threads_dsp = 0; // memdec: HVX threads started on the DSP (n_threads + the dedicated agent)
    uint32_t n_hvx       = 0;
    uint32_t n_hmx       = 0;
    uint64_t vtcm_size   = 0;
    uint64_t vtcm_size_hw = 0; // ringbits: whole VTCM (vtcm_size + the memdec prefetch ring)
    uint64_t md_mm_vtcm = 0;   // memdec (HTP_RING_DECKP): op budget of the MUL_MAT kernel parameters of a decode graph (0 = vtcm_size)
    size_t   md_pf_cur  = 0;   // memdec: decode reserve of the graph being enqueued (batches flushed inside the graph keep it)
    size_t   max_vmem    = 0;
    uint32_t fence_seq   = 0;

    std::atomic<uint64_t> batch_req_seq{0};
    std::atomic<uint64_t> batch_rsp_seq{0};
    std::atomic<uint32_t> last_error{HTP_STATUS_OK};

    uint64_t                cached_uid = 0;
    uint64_t                md_t_gc0 = 0, md_t_gc1 = 0, md_t_w = 0, md_t_r = 0, md_t_prev_r = 0; // memdec host timeline
    uint64_t                md_t_cp[4] = { 0, 0, 0, 0 };   // memdec Q35KV (HOSTTIME=2): graph_compute checkpoints
    uint64_t                md_tl_hw = 0, md_tl_hr = 0, md_tl_hr_prev = 0;   // memdec TAIL: last request write / response reads (qtimer)
    std::vector<const ggml_tensor *> md_hash_fa; // LLAMA debug (GGML_HEXAGON_MDHASHFA=L): FA output of layer L, hashed per head
    const ggml_tensor *     md_hash_t = nullptr;  // memdec (GGML_HEXAGON_MDHASH): last node of the last graph
    uint32_t                md_hash_n = 0;
    std::vector<htp_opnode> cached_nodes;

    // memdec (GGML_HEXAGON_MDREUSE): finished op batch of the cached graph, restored instead of re-enqueueing
    struct md_saved_batch {
        bool                       valid = false;
        uint64_t                   uid   = 0;
        unsigned int               n_bufs = 0, n_tens = 0, n_ops = 0;
        size_t                     b_vmem = 0;
        std::vector<htp_buf_desc>  bufs;
        std::vector<htp_tensor>    tens;
        std::vector<htp_op_desc>   hops;
        std::vector<htp_opnode>    ops;     // swapped in and out of the op batch (no copy per step)
        std::vector<const void *>  check;   // data / buffer pointers of every node input and output, in order
        uint64_t                   n_hits = 0;
        uint32_t                   gen    = 0;   // id sent with the saved batch and with every restore of it
    } md_saved;
    uint64_t                md_n_flush = 0;
    void md_unrestore();

    // memdec: the DSP may be running the next step; host writes/reads outside these ranges resolve it first
    bool                                           md_vs_inflight = false;
    bool                                           md_last_armed = false;   // memdec Q35KV (APOLL): the last response armed a speculative step
    // memdec Q35IDLE (RSPP): recurrent-state ping-pong. The decode graph's conv steps / GDNs read the state from P[par] and write
    // it to P[1 - par] (= the llama cache buffer, = a mirror buffer allocated here); par flips after every decode graph.
    // Before any other graph or host access to a mirrored buffer with par = 1, an MD_RSSYNC batch copies back (par = 0).
    uint32_t                                       md_rs_par  = 0;      // parity of the next decode step
    uint32_t                                       md_rs_cur  = 0;      // parity of the batches being built
    bool                                           md_rs_graph = false; // the cached node list has shadowed ops
    std::unordered_map<ggml_backend_buffer_t, ggml_backend_buffer_t> md_rs_bufs;   // cache buffer -> mirror
    std::unordered_map<const ggml_tensor *, std::unique_ptr<ggml_tensor>> md_rs_tens; // cache tensor -> shadow tensor
    std::vector<std::pair<std::unique_ptr<ggml_tensor>, std::unique_ptr<ggml_tensor>>> md_rs_full; // (mirror, cache) whole buffers
    bool                                           md_rs_syncing = false;
    std::vector<std::pair<uintptr_t, size_t>>      md_vs_in, md_vs_out;
    std::vector<std::pair<uintptr_t, size_t>>      md_vs_all, md_vs_wr;   // all non-weight tensors / op outputs of the batch
    uint64_t                                       md_vs_n_resolve = 0;
    void md_vs_record(const ggml_hexagon_opbatch * b);
    void md_vs_resolve();
    void md_empty_batch();   // one empty batch (no ops, NOARM), sent and answered (md_vs_resolve, md_trc_drain)
    void md_trc_drain();     // (plan diag.trace): after the generation, empty batches until the recorded step's trace has arrived
    bool md_trc_drained = false;
    void md_vs_guard(const void * p, size_t n, bool write) {
        // a write may race the step only if it touches memory the batch reads or writes (inputs are verified by the DSP);
        // a read only if it touches memory the batch writes (the host-read outputs are written after the next request)
        if (!md_vs_inflight) return;
        const uintptr_t a = (uintptr_t) p;
        for (const auto & r : (write ? md_vs_in : md_vs_out)) {
            if (a >= r.first && a + n <= r.first + r.second) return;
        }
        bool hit = false;
        for (const auto & r : (write ? md_vs_all : md_vs_wr)) {
            if (a < r.first + r.second && r.first < a + n) { hit = true; break; }
        }
        if (!hit) return;
        if ((opt_md_flags2 & HTP_MD2_SPECDBG) && md_vs_n_resolve < 8) {
            GGML_LOG_INFO("ggml-hex: memdec-spec resolve: %s %p size %zu (in %zu out %zu ranges, first in %p+%zu)\n", write ? "write" : "read", p, n,
                          md_vs_in.size(), md_vs_out.size(), md_vs_in.empty() ? nullptr : (void *) md_vs_in[0].first,
                          md_vs_in.empty() ? (size_t) 0 : md_vs_in[0].second);
        }
        md_vs_resolve();
    }

    mutable std::unordered_set<const ggml_tensor *> needs_repack;

    ggml_hexagon_mdev_group                mdev;
    ggml_backend_dev_t                     dev       = nullptr;
    ggml_backend_hexagon_device_context *  dev_ctx   = nullptr;
    ggml_hexagon_fence_buffer *            fence_buf = nullptr;

    ggml_hexagon_session(const ggml_hexagon_device_config & config, ggml_backend_dev_t dev = nullptr, uint32_t mdev_idx = 0, uint32_t mdev_count = 0) noexcept(false);
    ~ggml_hexagon_session() noexcept(true);

    const char* c_name() const { return name.c_str(); }

    void allocate(const ggml_hexagon_device_config & config) noexcept(false);
    void release() noexcept(true);

    uint8_t * alloc_fence(uint32_t n_slots = 1);
    void      free_fence(void * ptr, uint32_t n_slots = 1);

    uint8_t *                                         mdev_fence_slot = nullptr;
    std::unordered_map<uint64_t, volatile uint32_t *> cpy_fence_slots;

    void enqueue_mdev_group();
    void enqueue_op(const htp_opnode & node);
    void enqueue_cpy(const ggml_tensor * src, ggml_tensor * dst, const ggml_tensor * sync_tensor = nullptr, uint32_t fence_seq = 0);
    void enqueue_fence(const ggml_tensor * sync_tensor, uint32_t fence_seq = 0, bool wait = true);
    void enqueue_allreduce(const ggml_tensor * dst, const std::vector<const ggml_tensor *> & src_tensors,
                           const std::vector<const ggml_tensor *> & sync_tensors, uint32_t rank, uint32_t n_ranks,
                           uint32_t fence_seq_entry = 0, uint32_t fence_seq_exit = 0);

    void start_batch();
    void flush_sync(bool all = true);
    void flush_async();
    void flush_batch(size_t min_ops = 1);
    void flush_peers();
    void flush_pending(bool all = true);

    ggml_hexagon_shared_buffer * mmap_tensor(const ggml_tensor * t);
    bool clone_buffer(const ggml_hexagon_shared_buffer*);
    void release_buffer(const ggml_hexagon_shared_buffer*);
    void unclone_buffer(const ggml_hexagon_shared_buffer*);

    void add_peer(ggml_hexagon_session * peer) {
        if (this->phys_idx == peer->phys_idx) {
            virt_peers.insert(peer);
        } else {
            phys_peers.insert(peer);
        }
    }
};

// ** backend buffers

struct ggml_backend_hexagon_device_context {
    int                        dev_id;
    ggml_hexagon_device_config config;
    ggml_backend_dev_t         dev = nullptr;

    ggml_backend_buffer_type buffer_type       = {};
    ggml_backend_buffer_type host_buffer_type  = {};
    ggml_backend_buffer_type fence_buffer_type = {};

    std::unique_ptr<ggml_hexagon_session> sess;

    ggml_backend_hexagon_device_context(int dev_id, const ggml_hexagon_device_config & config, ggml_backend_dev_t dev);
    ~ggml_backend_hexagon_device_context();

    const char * c_name() const { return config.name.c_str(); }

    ggml_hexagon_session * session() {
        if (!sess) {
            sess = std::make_unique<ggml_hexagon_session>(config, dev);
        }
        return sess.get();
    }
};

struct ggml_backend_hexagon_buffer_type_context {
    ggml_backend_hexagon_buffer_type_context(const std::string & name, ggml_backend_hexagon_device_context * dev_ctx) {
        this->dev_ctx = dev_ctx;
        this->name    = name;
    }

    ggml_backend_hexagon_device_context * dev_ctx;
    std::string                           name;
};

struct ggml_hexagon_rpcmem_block {
    uint8_t * base = nullptr;
    int       fd   = -1;
    size_t    size = 0;

    std::unordered_set<ggml_hexagon_session *> mapped_clones;

    ggml_hexagon_rpcmem_block(size_t size) {
        const uint64_t t0 = opt_md_alog ? (uint64_t) ggml_time_us() : 0;
        base = (uint8_t *) rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, size);
        if (!base) {
            throw std::runtime_error("ggml-hex: rpcmem_alloc failed");
        }
        if (const char * pz = getenv("GGML_HEXAGON_MDPOISON")) memset(base, (int) strtol(pz, nullptr, 0), size);   // debug: poison every new shared buffer (uninitialized-read hunt)
        if (opt_md_alog) {
            // memdec: allocation order (the per-process fast-page quota is consumed in this order)
            static uint32_t n_alloc = 0;
            static size_t   live = 0, total = 0;
            live += size; total += size;
            GGML_LOG_INFO("ggml-hex: memdec-alloc #%u size %.2f MiB live %.2f MiB total %.2f MiB base %p (%lld us)\n", n_alloc++,
                          size / 1048576.0, live / 1048576.0, total / 1048576.0, (void *) base, (long long) (ggml_time_us() - t0));
            md_alog_live = &live;
        }
        fd = rpcmem_to_fd(base);
        if (fd < 0) {
            rpcmem_free(base);
            throw std::runtime_error("ggml-hex: rpcmem_to_fd failed");
        }
        this->size = size;
    }

    ~ggml_hexagon_rpcmem_block() {
        if (base) {
            rpcmem_free(base);
            if (opt_md_alog && md_alog_live) {
                *md_alog_live -= size;
                GGML_LOG_INFO("ggml-hex: memdec-free size %.2f MiB live %.2f MiB base %p\n", size / 1048576.0, *md_alog_live / 1048576.0, (void *) base);
            }
        }
    }
    static inline size_t * md_alog_live = nullptr;
};

// memdec slowmem: GGML_HEXAGON_MDRESV=<MiB> reserves the weight dma-buf at backend registration, i.e. before
// llama's CPU-side allocations and model parsing. The cDSP SMMU maps only 2 MiB-aligned order-9 pages with 2 MiB leaves; the system
// heap gets them from its order-9 pool or from free order-9 blocks in buddy, and those free blocks are shared with every THP fault
// (THP=always) of this and other processes. Taking them first keeps them for the weights. From load time until the reservation
// exists, this process's THP is disabled (prctl PR_SET_THP_DISABLE) so its own heap cannot take the blocks; it is re-enabled after.
// The first rpcmem block request of >= half the reserved size that fits is served from the reservation (no copy, same buffer
// semantics); otherwise the reservation is released at that point. No root, no system setting.
static std::shared_ptr<ggml_hexagon_rpcmem_block> md_resv;
static size_t md_resv_bytes = 0;
static bool   md_resv_thp_off = false;
__attribute__((constructor)) static void md_resv_ctor() {
    const char * v = getenv("GGML_HEXAGON_MDRESV");
    if (v && atoll(v) > 0) {
        md_resv_bytes = (size_t) atoll(v) << 20;
#ifndef _WIN32
        md_resv_thp_off = prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0) == 0;
#endif
    } else if ((v = getenv("GGML_HEXAGON_MDNOTHP")) && atoi(v) > 0) {
        // ablation: THP off from load time until the first >= 64 MiB rpcmem block exists (no early reservation)
#ifndef _WIN32
        md_resv_thp_off = prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0) == 0;
#endif
    }
}
static void md_resv_thp_on() {
#ifndef _WIN32
    if (md_resv_thp_off) { prctl(PR_SET_THP_DISABLE, 0, 0, 0, 0); md_resv_thp_off = false; }
#endif
}
static void md_resv_make() {
    if (!md_resv_bytes || md_resv) return;
    const uint64_t t0 = ggml_time_us();
    try {
        md_resv = std::make_shared<ggml_hexagon_rpcmem_block>(md_resv_bytes);
    } catch (const std::exception & e) {
        GGML_LOG_WARN("ggml-hex: memdec-resv %zu MiB failed (%s)\n", md_resv_bytes >> 20, e.what());
        md_resv_bytes = 0;
    }
    md_resv_thp_on();
    if (md_resv) GGML_LOG_INFO("ggml-hex: memdec-resv reserved %zu MiB at backend registration (%lld us, THP was off until now)\n",
                               md_resv_bytes >> 20, (long long) (ggml_time_us() - t0));
}
static std::shared_ptr<ggml_hexagon_rpcmem_block> md_resv_take(size_t size) {
    if (!md_resv) {
        auto b = std::make_shared<ggml_hexagon_rpcmem_block>(size);
        if (size >= (64u << 20)) md_resv_thp_on();
        return b;
    }
    if (size <= md_resv->size && size >= md_resv->size / 2) {
        auto b = std::move(md_resv);
        GGML_LOG_INFO("ggml-hex: memdec-resv used for a %.2f MiB buffer (reserved %zu MiB)\n", size / 1048576.0, b->size >> 20);
        b->size = size;   // map / report only the requested part; the dma-buf tail stays unused
        return b;
    }
    if (size >= md_resv->size / 2) {
        GGML_LOG_WARN("ggml-hex: memdec-resv %zu MiB too small for %.2f MiB, released\n", md_resv->size >> 20, size / 1048576.0);
        md_resv.reset();
    }
    return std::make_shared<ggml_hexagon_rpcmem_block>(size);
}

struct ggml_hexagon_shared_buffer {
    ggml_hexagon_session *                     sess;
    std::shared_ptr<ggml_hexagon_rpcmem_block> mem;
    std::vector<ggml_hexagon_tensor_extra *>   tensor_extra;
    bool     mapped;
    bool     pinned;
    bool     extended;

    const char * c_name() const { return sess->c_name(); }
    uint8_t *    base()   const { return mem ? mem->base : nullptr; }
    size_t       size()   const { return mem ? mem->size : 0;  }
    int          fd()     const { return mem ? mem->fd   : -1; }

    void mmap(bool extended = false) {
        if (!this->mem)   return;
        if (this->mapped) return;

        GGML_ASSERT(!this->pinned || !extended);

        this->extended = extended;
        fastrpc_map_flags flags = this->pinned ? FASTRPC_MAP_FD : (extended ? FASTRPC_MAP_FD_DELAYED_EXTENDED : FASTRPC_MAP_FD_DELAYED);

        int err = fastrpc_mmap(sess->domain_id, fd(), (void *) base(), 0, size(), flags);
        if (err != 0) {
            GGML_LOG_ERROR("ggml-hex: %s buffer mapping failed : domain_id %d size %zu fd %d error 0x%08x\n", sess->c_name(),
                    sess->domain_id, size(), fd(), (unsigned) err);
            throw std::runtime_error("ggml-hex: fastrpc_mmap failed (see log for details)");
        }

        HEX_VERBOSE("ggml-hex: %s mapped buffer: base %p size %zu fd %d pinned %u extended %u\n",
                sess->c_name(), (void *) base(), size(), fd(), pinned, extended);

        this->mapped = true;
    }

    void unmap() {
        if (!this->mapped) return;

        // memdec / DEV2: a speculative step in flight may still write K/V rows and flush dirty lines into this buffer: resolve it (empty NOARM batch) before the mapping goes away
        if (sess->md_vs_inflight) sess->md_vs_resolve();

        if (!this->pinned && mem) {
            // HTP might still hold a reference, tell it drop it
            htp_iface_munmap(sess->handle, fd());
        }

        if (mem) {
            fastrpc_munmap(sess->domain_id, fd(), (void *) base(), size());
        }

        HEX_VERBOSE("ggml-hex: %s unmapped buffer: base %p size %zu fd %d\n", sess->c_name(),
                (void *) base(), size(), fd());

        this->mapped = false;
    }

    void alloc(size_t size) {
        if (this->mem) return;

        this->mem = md_resv_take(size);

        HEX_VERBOSE("ggml-hex: %s allocated buffer: base %p size %zu fd %d pinned %d\n", sess->c_name(),
                    (void *) base(), this->size(), fd(), (int) pinned);
        if (this->pinned) {
            mmap();
        }
    }

    void free() {
        unmap();
        // The memory is freed when the shared_ptr refcount drops to 0.
        HEX_VERBOSE("ggml-hex: %s release ref on buffer: base %p size %zu fd %d\n", sess->c_name(),
                    (void *) base(), size(), fd());
        this->mem  = nullptr;
    }

    ggml_hexagon_shared_buffer(ggml_hexagon_session * sess, size_t size, bool pinned = false) {
        this->sess     = sess;
        this->mapped   = false;
        this->pinned   = pinned;
        this->extended = false;

        // Size adjustment inside the buffer class: 4K aligned data size + 4K guard page
        size_t guard_offset = (size + 4095) & ~4095;
        size_t total_size   = guard_offset + 4096;
        if (!pinned && opt_dma64) {
            constexpr size_t extended_align = 2 * 1024 * 1024;
            total_size = (total_size + extended_align - 1) & ~(extended_align - 1);
        }

        alloc(total_size);
    }

    // Clone constructor for cross-session mapping
    ggml_hexagon_shared_buffer(ggml_hexagon_session * sess, const ggml_hexagon_shared_buffer & other) {
        this->sess   = sess;
        this->mem    = other.mem;
        this->mapped = false;
        this->pinned = other.pinned;
        this->extended = other.extended;
    }

    ~ggml_hexagon_shared_buffer() {
        free();
        for (auto * extra : tensor_extra) {
            delete extra;
        }
    }
};

struct ggml_hexagon_fence_buffer : public ggml_hexagon_shared_buffer {
    uint32_t              slot_count = 0;
    uint32_t              slot_head  = 0;
    std::vector<uint32_t> free_slots;
    ggml_backend_buffer   backend_buffer{};

    ggml_hexagon_fence_buffer(ggml_hexagon_session * sess, ggml_backend_buffer_type_t buft, size_t size)
        : ggml_hexagon_shared_buffer(sess, size, false /* pinned */),
          slot_count(size / GGML_HEXAGON_FENCE_SLOT_SIZE),
          slot_head(0) {
        backend_buffer.buft    = buft;
        backend_buffer.context = static_cast<ggml_hexagon_shared_buffer *>(this);
        backend_buffer.size    = size;
        mmap(false);
    }

    uint8_t * alloc_slot(uint32_t n_slots = 1) {
        uint8_t * ptr = nullptr;
        if (n_slots == 1 && !free_slots.empty()) {
            uint32_t slot = free_slots.back();
            free_slots.pop_back();
            ptr = base() + (size_t) slot * GGML_HEXAGON_FENCE_SLOT_SIZE;
        } else if (slot_head + n_slots <= slot_count) {
            uint32_t slot = slot_head;
            slot_head += n_slots;
            ptr = base() + (size_t) slot * GGML_HEXAGON_FENCE_SLOT_SIZE;
        }
        if (ptr) {
            memset(ptr, 0, (size_t) n_slots * GGML_HEXAGON_FENCE_SLOT_SIZE);
        }
        return ptr;
    }

    void free_slot(void * ptr, uint32_t n_slots = 1) {
        if (!ptr) return;
        uint32_t slot = ((uint8_t *) ptr - base()) / GGML_HEXAGON_FENCE_SLOT_SIZE;
        for (uint32_t i = 0; i < n_slots; i++) {
            free_slots.push_back(slot + i);
        }
    }
};

inline uint8_t * ggml_hexagon_session::alloc_fence(uint32_t n_slots) {
    uint8_t * ptr = fence_buf->alloc_slot(n_slots);
    GGML_ASSERT(ptr);
    return ptr;
}

inline void ggml_hexagon_session::free_fence(void * ptr, uint32_t n_slots) {
    if (fence_buf) {
        fence_buf->free_slot(ptr, n_slots);
    }
}

// MDDUMPEND=<dir>: post-mortem dump. At the end of the run (when the backend buffer of the K/V caches / recurrent states is freed, after the last step; nothing changes on the
// decode path) every `cache_*` tensor (K, V, GDN state, conv state of every layer) is written to <dir>/<name>.bin with a manifest (shape, strides, type), so a corrupt
// run can be diffed byte-exactly against a passing run (same teacher-forced ids).
struct md_dump_rec { std::string name; uint8_t * ptr; size_t n; int64_t ne[4]; size_t nb[4]; int type; bool done; };
static std::vector<md_dump_rec> md_dump_recs;
static std::string md_dump_dir;
static void md_dump_buffer(ggml_hexagon_shared_buffer * sbuf);
static void md_log_build_id(uint32_t arch);   // md5 of the loaded host lib, DSP skel and executable (one log line)
static void ggml_backend_hexagon_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    sbuf->sess->md_trc_drain();   // (plan diag.trace): the rest of the recorded step's trace, before the teardown
    if (!md_dump_dir.empty()) md_dump_buffer(sbuf);
    sbuf->sess->unclone_buffer(sbuf);
    delete sbuf;
}

static void * ggml_backend_hexagon_buffer_get_base(ggml_backend_buffer_t buffer) {
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    return sbuf->base();
}

static enum ggml_status ggml_backend_hexagon_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(buffer->context);
    auto sess = sbuf->sess;

    HEX_VERBOSE("ggml-hex: %s init-tensor %s : base %p data %p nbytes %zu\n", sess->c_name(),
                tensor->name, (void *) sbuf->base(), tensor->data, ggml_nbytes(tensor));

    if (!md_dump_dir.empty() && !tensor->view_src && !strncmp(tensor->name, "cache_", 6)) {
        md_dump_rec r; r.name = tensor->name; r.ptr = (uint8_t *) tensor->data; r.n = ggml_nbytes(tensor); r.type = (int) tensor->type; r.done = false;
        for (int i = 0; i < 4; i++) { r.ne[i] = tensor->ne[i]; r.nb[i] = tensor->nb[i]; }
        md_dump_recs.push_back(r);
    }
    auto extra = new ggml_hexagon_tensor_extra();
    sbuf->tensor_extra.push_back(extra);

    tensor->extra = extra;
    {   // (LLAMA_MDQGATE): a row view of a repacked weight (q / gate halves of attn_q) has the layout of its parent
        static const bool qg = getenv("LLAMA_MDQGATE") != nullptr;
        if (qg && tensor->view_src && tensor->view_src->extra && ggml_hexagon_is_repack_type(tensor->type)) {
            extra->flags |= ((const ggml_hexagon_tensor_extra *) tensor->view_src->extra)->flags;
        }
    }
    if (ggml_hexagon_is_repack_type(tensor->type)) {
        if (sess->needs_repack.count(tensor)) {
            extra->flags |= GGML_HEXAGON_TENSOR_REPACK;
            sess->needs_repack.erase(tensor);
        }
    }

    return GGML_STATUS_SUCCESS;
}

// ** Repack helpers for tiled quantized weights

static void unpack_q4_0_quants(uint8_t * qs, const block_q4_0 * x, unsigned int bi) {
    static const int qk = QK4_0;

    for (unsigned int i = 0; i < qk / 2; ++i) {
        const int x0             = (x->qs[i] & 0x0F);
        const int x1             = (x->qs[i] >> 4);
        qs[bi * qk + i + 0]      = x0;
        qs[bi * qk + i + qk / 2] = x1;
    }
}

static void pack_q4_0_quants(block_q4_0 * x, const uint8_t * qs, unsigned int bi) {
    static const int qk = QK4_0;

    for (unsigned int i = 0; i < qk / 2; ++i) {
        const uint8_t x0 = qs[bi * qk + i + 0];
        const uint8_t x1 = qs[bi * qk + i + qk / 2];
        x->qs[i]         = x0 | (x1 << 4);
    }
}

static void unpack_q4_1_quants(uint8_t * qs, const block_q4_1 * x, unsigned int bi) {
    static const int qk = QK4_1;

    for (unsigned int i = 0; i < qk / 2; ++i) {
        const int x0             = (x->qs[i] & 0x0F);
        const int x1             = (x->qs[i] >> 4);
        qs[bi * qk + i + 0]      = x0;
        qs[bi * qk + i + qk / 2] = x1;
    }
}

static void pack_q4_1_quants(block_q4_1 * x, const uint8_t * qs, unsigned int bi) {
    static const int qk = QK4_1;

    for (unsigned int i = 0; i < qk / 2; ++i) {
        const uint8_t x0 = qs[bi * qk + i + 0];
        const uint8_t x1 = qs[bi * qk + i + qk / 2];
        x->qs[i]         = x0 | (x1 << 4);
    }
}

static void unpack_mxfp4_quants(uint8_t * qs, const block_mxfp4 * x, unsigned int bi) {
    static const int qk = QK_MXFP4;

    for (unsigned int i = 0; i < qk / 2; ++i) {
        const int x0             = (x->qs[i] & 0x0F);
        const int x1             = (x->qs[i] >> 4);
        qs[bi * qk + i + 0]      = x0;
        qs[bi * qk + i + qk / 2] = x1;
    }
}

static void pack_mxfp4_quants(block_mxfp4 * x, const uint8_t * qs, unsigned int bi) {
    static const int qk = QK_MXFP4;

    for (unsigned int i = 0; i < qk / 2; ++i) {
        const uint8_t x0 = qs[bi * qk + i + 0];
        const uint8_t x1 = qs[bi * qk + i + qk / 2];
        x->qs[i]         = x0 | (x1 << 4);
    }
}

// memdec (MDSPLIT): split tile-row layout of a repacked Q4_0 tensor. Same bytes as n_k 576-B tiles, permuted
// tile-row: [n_k x 512 B quants (tile kt at kt * 512)] [n_k x 64 B fp16 scales (tile kt at n_k * 512 + kt * 64)]
static inline bool md_split_tensor(const ggml_tensor * t) {
    auto extra = (const struct ggml_hexagon_tensor_extra *) t->extra;
    return extra && (extra->flags & GGML_HEXAGON_TENSOR_MDSPLIT) && t->type == GGML_TYPE_Q4_0;
}
static void md_split_tile_row(uint8_t * row, int n_k, std::vector<uint8_t> & tmp) {
    tmp.assign(row, row + (size_t) n_k * 576);
    for (int kt = 0; kt < n_k; kt++) {
        memcpy(row + (size_t) kt * 512, tmp.data() + (size_t) kt * 576, 512);
        memcpy(row + (size_t) n_k * 512 + kt * 64, tmp.data() + (size_t) kt * 576 + 512, 64);
    }
}
static void md_unsplit_tile_row(uint8_t * dst, const uint8_t * row, int n_k) {
    for (int kt = 0; kt < n_k; kt++) {
        memcpy(dst + (size_t) kt * 576, row + (size_t) kt * 512, 512);
        memcpy(dst + (size_t) kt * 576 + 512, row + (size_t) n_k * 512 + kt * 64, 64);
    }
}

// repack q4_0 data into q4_0_tiled tensor
static void repack_q4_0_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    const block_q4_0 * src_matrix = (const block_q4_0 *) data;
    int64_t ne0 = t->ne[0];
    int64_t ne1 = t->ne[1];
    int64_t ne2 = t->ne[2];
    int64_t ne3 = t->ne[3];
    int64_t ne0_padded = hex_round_up(ne0, 32);
    int64_t ne1_padded = hex_round_up(ne1, 32);

    int n_col_tiles = ne1_padded / 32;
    int n_k_tiles = ne0_padded / 32;
    const size_t tile_size = HTP_MM_WEIGHT_TILE_SIZE_Q4_0;
    const size_t matrix_size = n_col_tiles * n_k_tiles * tile_size;
    const bool md_split = md_split_tensor(t);   // memdec (MDSPLIT)
    std::vector<uint8_t> md_tmp;

    size_t slice_size = ne1 * ggml_row_size(t->type, ne0);
    int64_t start_slice = offset / slice_size;
    int64_t end_slice = (offset + size + slice_size - 1) / slice_size;
    if (end_slice > ne2 * ne3) {
        end_slice = ne2 * ne3;
    }

    for (int64_t slice_idx = start_slice; slice_idx < end_slice; slice_idx++) {
        const block_q4_0 * src_slice = src_matrix + (slice_idx - start_slice) * (ne1 * (ne0 / 32));
        uint8_t * matrix_dst = (uint8_t *) t->data + slice_idx * matrix_size;

        for (int ct = 0; ct < n_col_tiles; ct++) {
            for (int kt = 0; kt < n_k_tiles; kt++) {
                uint8_t * tile_dst = matrix_dst + (ct * n_k_tiles + kt) * tile_size;

                uint8_t tile_quants[32][32];
                for (int row = 0; row < 32; row++) {
                    int64_t r = ct * 32 + row;
                    if (r < ne1 && kt < ne0 / 32) {
                        unpack_q4_0_quants(tile_quants[row], &src_slice[r * (ne0 / 32) + kt], 0);
                    } else {
                        memset(tile_quants[row], 8, 32);
                    }
                }

                for (int cp = 0; cp < 16; cp++) {
                    for (int row = 0; row < 32; row++) {
                        tile_dst[cp * 32 + row] = (tile_quants[row][2 * cp + 1] << 4) | tile_quants[row][2 * cp];
                    }
                }

                ggml_half * scale_dst = (ggml_half *)(tile_dst + 512);
                for (int row = 0; row < 32; row++) {
                    int64_t r = ct * 32 + row;
                    scale_dst[row] = (r < ne1 && kt < ne0 / 32) ? src_slice[r * (ne0 / 32) + kt].d : 0;
                }
            }
            if (md_split) {
                md_split_tile_row(matrix_dst + (size_t) ct * n_k_tiles * tile_size, n_k_tiles, md_tmp);   // memdec
            }
        }
    }
}

// repack q4_0_tiled tensor into q4_0 data
static void repack_tiled_q4_0(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    block_q4_0 * dst_matrix = (block_q4_0 *) data;
    int64_t ne0 = t->ne[0];
    int64_t ne1 = t->ne[1];
    int64_t ne2 = t->ne[2];
    int64_t ne3 = t->ne[3];
    int64_t ne0_padded = hex_round_up(ne0, 32);
    int64_t ne1_padded = hex_round_up(ne1, 32);

    int n_col_tiles = ne1_padded / 32;
    int n_k_tiles = ne0_padded / 32;
    const size_t tile_size = HTP_MM_WEIGHT_TILE_SIZE_Q4_0;
    const size_t matrix_size = n_col_tiles * n_k_tiles * tile_size;
    const bool md_split = md_split_tensor(t);   // memdec (MDSPLIT)
    std::vector<uint8_t> md_row(md_split ? (size_t) n_k_tiles * tile_size : 0);

    size_t slice_size = ne1 * ggml_row_size(t->type, ne0);
    size_t row_size_bytes = ggml_row_size(t->type, ne0);
    int64_t start_slice = offset / slice_size;
    int64_t end_slice = (offset + size + slice_size - 1) / slice_size;
    if (end_slice > ne2 * ne3) {
        end_slice = ne2 * ne3;
    }

    for (int64_t slice_idx = start_slice; slice_idx < end_slice; slice_idx++) {
        size_t cur_start_byte = (std::max)(offset, (size_t) slice_idx * slice_size);
        size_t cur_end_byte   = (std::min)(offset + size, (size_t) (slice_idx + 1) * slice_size);
        size_t slice_offset_start = cur_start_byte - (size_t) slice_idx * slice_size;
        size_t slice_offset_end   = cur_end_byte - (size_t) slice_idx * slice_size;

        int64_t start_row = slice_offset_start / row_size_bytes;
        int64_t end_row   = (slice_offset_end + row_size_bytes - 1) / row_size_bytes;
        end_row = (std::min)(end_row, ne1);

        int start_ct = start_row / 32;
        int end_ct   = (end_row + 31) / 32;
        end_ct = (std::min)(end_ct, n_col_tiles);

        block_q4_0 * dst_slice = dst_matrix + (cur_start_byte - offset) / sizeof(block_q4_0);
        const uint8_t * matrix_src = (const uint8_t *) t->data + slice_idx * matrix_size;

        for (int ct = start_ct; ct < end_ct; ct++) {
            if (md_split) {   // memdec (MDSPLIT): back to n_k 576-B tiles
                md_unsplit_tile_row(md_row.data(), matrix_src + (size_t) ct * n_k_tiles * tile_size, n_k_tiles);
            }
            for (int kt = 0; kt < n_k_tiles; kt++) {
                const uint8_t * tile_src = md_split ? md_row.data() + (size_t) kt * tile_size
                                                    : matrix_src + (ct * n_k_tiles + kt) * tile_size;

                uint8_t tile_quants[32][32];
                for (int cp = 0; cp < 16; cp++) {
                    for (int row = 0; row < 32; row++) {
                        uint8_t val = tile_src[cp * 32 + row];
                        tile_quants[row][2 * cp + 0] = val & 0x0F;
                        tile_quants[row][2 * cp + 1] = val >> 4;
                    }
                }

                for (int row = 0; row < 32; row++) {
                    int64_t r = ct * 32 + row;
                    if (r >= start_row && r < end_row && kt < ne0 / 32) {
                        pack_q4_0_quants(&dst_slice[(r - start_row) * (ne0 / 32) + kt], tile_quants[row], 0);
                    }
                }

                const ggml_half * scale_src = (const ggml_half *)(tile_src + 512);
                for (int row = 0; row < 32; row++) {
                    int64_t r = ct * 32 + row;
                    if (r >= start_row && r < end_row && kt < ne0 / 32) {
                        dst_slice[(r - start_row) * (ne0 / 32) + kt].d = scale_src[row];
                    }
                }
            }
        }
    }
}

// repack q4_1 data into q4_1_tiled tensor
static void repack_q4_1_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    const block_q4_1 * src_matrix = (const block_q4_1 *) data;
    int64_t ne0 = t->ne[0];
    int64_t ne1 = t->ne[1];
    int64_t ne2 = t->ne[2];
    int64_t ne3 = t->ne[3];
    int64_t ne0_padded = hex_round_up(ne0, 32);
    int64_t ne1_padded = hex_round_up(ne1, 32);

    int n_col_tiles = ne1_padded / 32;
    int n_k_tiles = ne0_padded / 32;
    const size_t tile_size = HTP_MM_WEIGHT_TILE_SIZE_Q4_1;
    const size_t matrix_size = n_col_tiles * n_k_tiles * tile_size;

    size_t slice_size = ne1 * ggml_row_size(t->type, ne0);
    int64_t start_slice = offset / slice_size;
    int64_t end_slice = (offset + size + slice_size - 1) / slice_size;
    if (end_slice > ne2 * ne3) {
        end_slice = ne2 * ne3;
    }

    for (int64_t slice_idx = start_slice; slice_idx < end_slice; slice_idx++) {
        const block_q4_1 * src_slice = src_matrix + (slice_idx - start_slice) * (ne1 * (ne0 / 32));
        uint8_t * matrix_dst = (uint8_t *) t->data + slice_idx * matrix_size;

        for (int ct = 0; ct < n_col_tiles; ct++) {
            for (int kt = 0; kt < n_k_tiles; kt++) {
                uint8_t * tile_dst = matrix_dst + (ct * n_k_tiles + kt) * tile_size;

                uint8_t tile_quants[32][32];
                for (int row = 0; row < 32; row++) {
                    int64_t r = ct * 32 + row;
                    if (r < ne1 && kt < ne0 / 32) {
                        unpack_q4_1_quants(tile_quants[row], &src_slice[r * (ne0 / 32) + kt], 0);
                    } else {
                        memset(tile_quants[row], 0, 32);
                    }
                }

                for (int cp = 0; cp < 16; cp++) {
                    for (int row = 0; row < 32; row++) {
                        tile_dst[cp * 32 + row] = (tile_quants[row][2 * cp + 1] << 4) | tile_quants[row][2 * cp];
                    }
                }

                ggml_half * scale_dst = (ggml_half *)(tile_dst + 512);
                for (int row = 0; row < 32; row++) {
                    int64_t r = ct * 32 + row;
                    if (r < ne1 && kt < ne0 / 32) {
                        scale_dst[2 * row + 0] = src_slice[r * (ne0 / 32) + kt].d;
                        scale_dst[2 * row + 1] = src_slice[r * (ne0 / 32) + kt].m;
                    } else {
                        scale_dst[2 * row + 0] = 0;
                        scale_dst[2 * row + 1] = 0;
                    }
                }
            }
        }
    }
}

// repack q4_1_tiled tensor into q4_1 data
static void repack_tiled_q4_1(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    block_q4_1 * dst_matrix = (block_q4_1 *) data;
    int64_t ne0 = t->ne[0];
    int64_t ne1 = t->ne[1];
    int64_t ne2 = t->ne[2];
    int64_t ne3 = t->ne[3];
    int64_t ne0_padded = hex_round_up(ne0, 32);
    int64_t ne1_padded = hex_round_up(ne1, 32);

    int n_col_tiles = ne1_padded / 32;
    int n_k_tiles = ne0_padded / 32;
    const size_t tile_size = HTP_MM_WEIGHT_TILE_SIZE_Q4_1;
    const size_t matrix_size = n_col_tiles * n_k_tiles * tile_size;

    size_t slice_size = ne1 * ggml_row_size(t->type, ne0);
    size_t row_size_bytes = ggml_row_size(t->type, ne0);
    int64_t start_slice = offset / slice_size;
    int64_t end_slice = (offset + size + slice_size - 1) / slice_size;
    if (end_slice > ne2 * ne3) {
        end_slice = ne2 * ne3;
    }

    for (int64_t slice_idx = start_slice; slice_idx < end_slice; slice_idx++) {
        size_t cur_start_byte = (std::max)(offset, (size_t) slice_idx * slice_size);
        size_t cur_end_byte   = (std::min)(offset + size, (size_t) (slice_idx + 1) * slice_size);
        size_t slice_offset_start = cur_start_byte - (size_t) slice_idx * slice_size;
        size_t slice_offset_end   = cur_end_byte - (size_t) slice_idx * slice_size;

        int64_t start_row = slice_offset_start / row_size_bytes;
        int64_t end_row   = (slice_offset_end + row_size_bytes - 1) / row_size_bytes;
        end_row = (std::min)(end_row, ne1);

        int start_ct = start_row / 32;
        int end_ct   = (end_row + 31) / 32;
        end_ct = (std::min)(end_ct, n_col_tiles);

        block_q4_1 * dst_slice = dst_matrix + (cur_start_byte - offset) / sizeof(block_q4_1);
        const uint8_t * matrix_src = (const uint8_t *) t->data + slice_idx * matrix_size;

        for (int ct = start_ct; ct < end_ct; ct++) {
            for (int kt = 0; kt < n_k_tiles; kt++) {
                const uint8_t * tile_src = matrix_src + (ct * n_k_tiles + kt) * tile_size;

                uint8_t tile_quants[32][32];
                for (int cp = 0; cp < 16; cp++) {
                    for (int row = 0; row < 32; row++) {
                        uint8_t val = tile_src[cp * 32 + row];
                        tile_quants[row][2 * cp + 0] = val & 0x0F;
                        tile_quants[row][2 * cp + 1] = val >> 4;
                    }
                }

                for (int row = 0; row < 32; row++) {
                    int64_t r = ct * 32 + row;
                    if (r >= start_row && r < end_row && kt < ne0 / 32) {
                        pack_q4_1_quants(&dst_slice[(r - start_row) * (ne0 / 32) + kt], tile_quants[row], 0);
                    }
                }

                const ggml_half * scale_src = (const ggml_half *)(tile_src + 512);
                for (int row = 0; row < 32; row++) {
                    int64_t r = ct * 32 + row;
                    if (r >= start_row && r < end_row && kt < ne0 / 32) {
                        dst_slice[(r - start_row) * (ne0 / 32) + kt].d = scale_src[2 * row];
                        dst_slice[(r - start_row) * (ne0 / 32) + kt].m = scale_src[2 * row + 1];
                    }
                }
            }
        }
    }
}

// repack q8_0 data into q8_0_tiled tensor
static void repack_q8_0_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    const block_q8_0 * src_matrix = (const block_q8_0 *) data;
    int64_t ne0 = t->ne[0];
    int64_t ne1 = t->ne[1];
    int64_t ne2 = t->ne[2];
    int64_t ne3 = t->ne[3];
    int64_t ne0_padded = hex_round_up(ne0, 32);
    int64_t ne1_padded = hex_round_up(ne1, 32);

    int n_col_tiles = ne1_padded / 32;
    int n_k_tiles = ne0_padded / 32;
    const size_t tile_size = HTP_MM_WEIGHT_TILE_SIZE_Q8_0;
    const size_t matrix_size = n_col_tiles * n_k_tiles * tile_size;

    size_t slice_size = ne1 * ggml_row_size(t->type, ne0);
    int64_t start_slice = offset / slice_size;
    int64_t end_slice = (offset + size + slice_size - 1) / slice_size;
    if (end_slice > ne2 * ne3) {
        end_slice = ne2 * ne3;
    }

    for (int64_t slice_idx = start_slice; slice_idx < end_slice; slice_idx++) {
        const block_q8_0 * src_slice = src_matrix + (slice_idx - start_slice) * (ne1 * (ne0 / 32));
        uint8_t * matrix_dst = (uint8_t *) t->data + slice_idx * matrix_size;

        for (int ct = 0; ct < n_col_tiles; ct++) {
            for (int kt = 0; kt < n_k_tiles; kt++) {
                uint8_t * tile_dst = matrix_dst + (ct * n_k_tiles + kt) * tile_size;

                for (int cp = 0; cp < 16; cp++) {
                    int col0 = cp * 2;
                    int col1 = col0 + 1;
                    for (int row = 0; row < 32; row++) {
                        int64_t r = ct * 32 + row;
                        const block_q8_0 * b = (r < ne1 && kt < ne0 / 32) ? &src_slice[r * (ne0 / 32) + kt] : NULL;
                        tile_dst[cp * 64 + 2 * row + 0] = b ? b->qs[col0] : 0;
                        tile_dst[cp * 64 + 2 * row + 1] = b ? b->qs[col1] : 0;
                    }
                }

                ggml_half * scale_dst = (ggml_half *)(tile_dst + 1024);
                for (int row = 0; row < 32; row++) {
                    int64_t r = ct * 32 + row;
                    scale_dst[row] = (r < ne1 && kt < ne0 / 32) ? src_slice[r * (ne0 / 32) + kt].d : 0;
                }
            }
        }
    }
}

// repack q8_0_tiled tensor into q8_0 data
static void repack_tiled_q8_0(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    block_q8_0 * dst_matrix = (block_q8_0 *) data;
    int64_t ne0 = t->ne[0];
    int64_t ne1 = t->ne[1];
    int64_t ne2 = t->ne[2];
    int64_t ne3 = t->ne[3];
    int64_t ne0_padded = hex_round_up(ne0, 32);
    int64_t ne1_padded = hex_round_up(ne1, 32);

    int n_col_tiles = ne1_padded / 32;
    int n_k_tiles = ne0_padded / 32;
    const size_t tile_size = HTP_MM_WEIGHT_TILE_SIZE_Q8_0;
    const size_t matrix_size = n_col_tiles * n_k_tiles * tile_size;

    size_t slice_size = ne1 * ggml_row_size(t->type, ne0);
    size_t row_size_bytes = ggml_row_size(t->type, ne0);
    int64_t start_slice = offset / slice_size;
    int64_t end_slice = (offset + size + slice_size - 1) / slice_size;
    if (end_slice > ne2 * ne3) {
        end_slice = ne2 * ne3;
    }

    for (int64_t slice_idx = start_slice; slice_idx < end_slice; slice_idx++) {
        size_t cur_start_byte = (std::max)(offset, (size_t) slice_idx * slice_size);
        size_t cur_end_byte   = (std::min)(offset + size, (size_t) (slice_idx + 1) * slice_size);
        size_t slice_offset_start = cur_start_byte - (size_t) slice_idx * slice_size;
        size_t slice_offset_end   = cur_end_byte - (size_t) slice_idx * slice_size;

        int64_t start_row = slice_offset_start / row_size_bytes;
        int64_t end_row   = (slice_offset_end + row_size_bytes - 1) / row_size_bytes;
        end_row = (std::min)(end_row, ne1);

        int start_ct = start_row / 32;
        int end_ct   = (end_row + 31) / 32;
        end_ct = (std::min)(end_ct, n_col_tiles);

        block_q8_0 * dst_slice = dst_matrix + (cur_start_byte - offset) / sizeof(block_q8_0);
        const uint8_t * matrix_src = (const uint8_t *) t->data + slice_idx * matrix_size;

        for (int ct = start_ct; ct < end_ct; ct++) {
            for (int kt = 0; kt < n_k_tiles; kt++) {
                const uint8_t * tile_src = matrix_src + (ct * n_k_tiles + kt) * tile_size;

                for (int cp = 0; cp < 16; cp++) {
                    int col0 = cp * 2;
                    int col1 = col0 + 1;
                    for (int row = 0; row < 32; row++) {
                        int64_t r = ct * 32 + row;
                        if (r >= start_row && r < end_row && kt < ne0 / 32) {
                            block_q8_0 & b = dst_slice[(r - start_row) * (ne0 / 32) + kt];
                            b.qs[col0] = tile_src[cp * 64 + 2 * row + 0];
                            b.qs[col1] = tile_src[cp * 64 + 2 * row + 1];
                        }
                    }
                }

                const ggml_half * scale_src = (const ggml_half *)(tile_src + 1024);
                for (int row = 0; row < 32; row++) {
                    int64_t r = ct * 32 + row;
                    if (r >= start_row && r < end_row && kt < ne0 / 32) {
                        dst_slice[(r - start_row) * (ne0 / 32) + kt].d = scale_src[row];
                    }
                }
            }
        }
    }
}

// repack mxfp4 data into mxfp4_tiled tensor
static void repack_mxfp4_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    const block_mxfp4 * src_matrix = (const block_mxfp4 *) data;
    int64_t ne0 = t->ne[0];
    int64_t ne1 = t->ne[1];
    int64_t ne2 = t->ne[2];
    int64_t ne3 = t->ne[3];
    int64_t ne0_padded = hex_round_up(ne0, 32);
    int64_t ne1_padded = hex_round_up(ne1, 32);

    int n_col_tiles = ne1_padded / 32;
    int n_k_tiles = ne0_padded / 32;
    const size_t tile_size = HTP_MM_WEIGHT_TILE_SIZE_MXFP4;
    const size_t matrix_size = n_col_tiles * n_k_tiles * tile_size;

    size_t slice_size = ne1 * ggml_row_size(t->type, ne0);
    int64_t start_slice = offset / slice_size;
    int64_t end_slice = (offset + size + slice_size - 1) / slice_size;
    if (end_slice > ne2 * ne3) {
        end_slice = ne2 * ne3;
    }

    for (int64_t slice_idx = start_slice; slice_idx < end_slice; slice_idx++) {
        const block_mxfp4 * src_slice = src_matrix + (slice_idx - start_slice) * (ne1 * (ne0 / 32));
        uint8_t * matrix_dst = (uint8_t *) t->data + slice_idx * matrix_size;

        for (int ct = 0; ct < n_col_tiles; ct++) {
            for (int kt = 0; kt < n_k_tiles; kt++) {
                uint8_t * tile_dst = matrix_dst + (ct * n_k_tiles + kt) * tile_size;

                uint8_t tile_quants[32][32];
                for (int row = 0; row < 32; row++) {
                    int64_t r = ct * 32 + row;
                    if (r < ne1 && kt < ne0 / 32) {
                        unpack_mxfp4_quants(tile_quants[row], &src_slice[r * (ne0 / 32) + kt], 0);
                    } else {
                        memset(tile_quants[row], 0, 32);
                    }
                }

                for (int cp = 0; cp < 16; cp++) {
                    for (int row = 0; row < 32; row++) {
                        tile_dst[cp * 32 + row] = (tile_quants[row][2 * cp + 1] << 4) | tile_quants[row][2 * cp];
                    }
                }

                uint8_t * scale_dst = tile_dst + 512;
                for (int row = 0; row < 32; row++) {
                    int64_t r = ct * 32 + row;
                    scale_dst[row] = (r < ne1 && kt < ne0 / 32) ? src_slice[r * (ne0 / 32) + kt].e : 0;
                }
            }
        }
    }
}

// repack mxfp4_tiled tensor into mxfp4 data
static void repack_tiled_mxfp4(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    block_mxfp4 * dst_matrix = (block_mxfp4 *) data;
    int64_t ne0 = t->ne[0];
    int64_t ne1 = t->ne[1];
    int64_t ne2 = t->ne[2];
    int64_t ne3 = t->ne[3];
    int64_t ne0_padded = hex_round_up(ne0, 32);
    int64_t ne1_padded = hex_round_up(ne1, 32);

    int n_col_tiles = ne1_padded / 32;
    int n_k_tiles = ne0_padded / 32;
    const size_t tile_size = HTP_MM_WEIGHT_TILE_SIZE_MXFP4;
    const size_t matrix_size = n_col_tiles * n_k_tiles * tile_size;

    size_t slice_size = ne1 * ggml_row_size(t->type, ne0);
    size_t row_size_bytes = ggml_row_size(t->type, ne0);
    int64_t start_slice = offset / slice_size;
    int64_t end_slice = (offset + size + slice_size - 1) / slice_size;
    if (end_slice > ne2 * ne3) {
        end_slice = ne2 * ne3;
    }

    for (int64_t slice_idx = start_slice; slice_idx < end_slice; slice_idx++) {
        size_t cur_start_byte = (std::max)(offset, (size_t) slice_idx * slice_size);
        size_t cur_end_byte   = (std::min)(offset + size, (size_t) (slice_idx + 1) * slice_size);
        size_t slice_offset_start = cur_start_byte - (size_t) slice_idx * slice_size;
        size_t slice_offset_end   = cur_end_byte - (size_t) slice_idx * slice_size;

        int64_t start_row = slice_offset_start / row_size_bytes;
        int64_t end_row   = (slice_offset_end + row_size_bytes - 1) / row_size_bytes;
        end_row = (std::min)(end_row, ne1);

        int start_ct = start_row / 32;
        int end_ct   = (end_row + 31) / 32;
        end_ct = (std::min)(end_ct, n_col_tiles);

        block_mxfp4 * dst_slice = dst_matrix + (cur_start_byte - offset) / sizeof(block_mxfp4);
        const uint8_t * matrix_src = (const uint8_t *) t->data + slice_idx * matrix_size;

        for (int ct = start_ct; ct < end_ct; ct++) {
            for (int kt = 0; kt < n_k_tiles; kt++) {
                const uint8_t * tile_src = matrix_src + (ct * n_k_tiles + kt) * tile_size;

                uint8_t tile_quants[32][32];
                for (int cp = 0; cp < 16; cp++) {
                    for (int row = 0; row < 32; row++) {
                        uint8_t val = tile_src[cp * 32 + row];
                        tile_quants[row][2 * cp + 0] = val & 0x0F;
                        tile_quants[row][2 * cp + 1] = val >> 4;
                    }
                }

                for (int row = 0; row < 32; row++) {
                    int64_t r = ct * 32 + row;
                    if (r >= start_row && r < end_row && kt < ne0 / 32) {
                        pack_mxfp4_quants(&dst_slice[(r - start_row) * (ne0 / 32) + kt], tile_quants[row], 0);
                    }
                }

                const uint8_t * scale_src = tile_src + 512;
                for (int row = 0; row < 32; row++) {
                    int64_t r = ct * 32 + row;
                    if (r >= start_row && r < end_row && kt < ne0 / 32) {
                        dst_slice[(r - start_row) * (ne0 / 32) + kt].e = scale_src[row];
                    }
                }
            }
        }
    }
}

// unsigned 6-bit value (0..63) of element e of a Q6_K block, same bit layout as dequantize_row_q6_K
static inline uint8_t q6_K_get_quant(const block_q6_K * b, int e) {
    const int c = e / 128;
    const int w = e % 128;
    const int g = w / 32;
    const int l = w % 32;
    const uint8_t * ql = b->ql + c * 64;
    const uint8_t * qh = b->qh + c * 32;
    uint8_t lo, hi;
    switch (g) {
        case 0:  lo = ql[l]      & 0xF; hi = (qh[l] >> 0) & 3; break;
        case 1:  lo = ql[l + 32] & 0xF; hi = (qh[l] >> 2) & 3; break;
        case 2:  lo = ql[l]      >> 4;  hi = (qh[l] >> 4) & 3; break;
        default: lo = ql[l + 32] >> 4;  hi = (qh[l] >> 6) & 3; break;
    }
    return (uint8_t) (lo | (hi << 4));
}

// tile layout: see HTP_MM_WEIGHT_TILE_SIZE_Q6_K in htp/matmul-ops.h
static void repack_q6_K_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0);

    const block_q6_K * src_matrix = (const block_q6_K *) data;
    int64_t ne0 = t->ne[0];
    int64_t ne1 = t->ne[1];
    int64_t ne2 = t->ne[2];
    int64_t ne3 = t->ne[3];
    int64_t ne0_padded = hex_round_up(ne0, 32);
    int64_t ne1_padded = hex_round_up(ne1, 32);

    GGML_ASSERT(ne0 % QK_K == 0);

    const int n_col_tiles = ne1_padded / 32;
    const int n_k_tiles   = ne0_padded / 32;
    const size_t tile_size   = HTP_MM_WEIGHT_TILE_SIZE_Q6_K;
    const size_t matrix_size = (size_t) n_col_tiles * n_k_tiles * tile_size;

    const int64_t sb_per_row = ne0 / QK_K;

    for (int i3 = 0; i3 < ne3; i3++) {
        for (int i2 = 0; i2 < ne2; i2++) {
            const block_q6_K * src_slice = src_matrix + (i3 * ne2 + i2) * (ne1 * sb_per_row);
            uint8_t * matrix_dst = (uint8_t *) t->data + (i3 * ne2 + i2) * matrix_size;

            memset(matrix_dst, 0, matrix_size);  // padding rows and the OR-ed nibbles below need zeroed tiles

            for (int64_t r = 0; r < ne1; r++) {
                const int ct  = (int) (r / 32);
                const int row = (int) (r % 32);
                const block_q6_K * src_row = src_slice + r * sb_per_row;

                for (int kt = 0; kt < n_k_tiles; kt++) {
                    const int kt_local = kt % 8;  // k-tile within the super-block
                    const block_q6_K * b = &src_row[kt / 8];
                    const float d = GGML_FP16_TO_FP32(b->d);

                    uint8_t * tile = matrix_dst + ((size_t) ct * n_k_tiles + kt) * tile_size;
                    uint8_t * lo_pl = tile;
                    uint8_t * hi_pl = tile + 512;
                    ggml_half * sc_pl = (ggml_half *) (tile + 768);

                    for (int lk = 0; lk < 32; lk++) {
                        const uint8_t q6 = q6_K_get_quant(b, kt_local * 32 + lk);
                        const int g   = lk >> 2;
                        const int pos = row * 4 + (lk & 3);
                        lo_pl[(g >> 1) * 128 + pos] |= (uint8_t) ((q6 & 0xF) << ((g & 1) * 4));
                        hi_pl[(g >> 2) * 128 + pos] |= (uint8_t) ((q6 >> 4) << ((g & 3) * 2));
                    }
                    for (int sub = 0; sub < 2; sub++) {
                        sc_pl[sub * 32 + row] = GGML_FP32_TO_FP16(d * (float) b->scales[kt_local * 2 + sub]);
                    }
                }
            }
        }
    }

    GGML_UNUSED(size);
}

// Reverse of repack_q6_K_tiled. Unpacks quants losslessly and normalizes sub-block scales. Read-back only.
static void repack_tiled_q6_K(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0);

    block_q6_K * dst_matrix = (block_q6_K *) data;
    int64_t ne0 = t->ne[0];
    int64_t ne1 = t->ne[1];
    int64_t ne2 = t->ne[2];
    int64_t ne3 = t->ne[3];
    int64_t ne0_padded = hex_round_up(ne0, 32);
    int64_t ne1_padded = hex_round_up(ne1, 32);

    GGML_ASSERT(ne0 % QK_K == 0);

    const int n_col_tiles = ne1_padded / 32;
    const int n_k_tiles   = ne0_padded / 32;
    const size_t tile_size   = HTP_MM_WEIGHT_TILE_SIZE_Q6_K;
    const size_t matrix_size = (size_t) n_col_tiles * n_k_tiles * tile_size;

    const int64_t sb_per_row = ne0 / QK_K;

    for (int i3 = 0; i3 < ne3; i3++) {
        for (int i2 = 0; i2 < ne2; i2++) {
            block_q6_K *    dst_slice  = dst_matrix + (i3 * ne2 + i2) * (ne1 * sb_per_row);
            const uint8_t * matrix_src = (const uint8_t *) t->data + (i3 * ne2 + i2) * matrix_size;

            for (int64_t r = 0; r < ne1; r++) {
                const int ct  = (int) (r / 32);
                const int row = (int) (r % 32);
                block_q6_K * dst_row = dst_slice + r * sb_per_row;

                for (int64_t sb = 0; sb < sb_per_row; sb++) {
                    block_q6_K * b = &dst_row[sb];
                    memset(b, 0, sizeof(block_q6_K));

                    float sub_scales[16];
                    for (int kt_local = 0; kt_local < 8; kt_local++) {
                        const int kt = sb * 8 + kt_local;
                        const uint8_t *   tile  = matrix_src + ((size_t) ct * n_k_tiles + kt) * tile_size;
                        const uint8_t *   lo_pl = tile;
                        const uint8_t *   hi_pl = tile + 512;
                        const ggml_half * sc_pl = (const ggml_half *) (tile + 768);

                        const int c = kt_local / 4;
                        const int g = kt_local % 4;
                        uint8_t * ql = b->ql + c * 64;
                        uint8_t * qh = b->qh + c * 32;

                        for (int lk = 0; lk < 32; lk++) {
                            const int g_tile = lk >> 2;
                            const int pos    = row * 4 + (lk & 3);
                            const uint8_t lo = (lo_pl[(g_tile >> 1) * 128 + pos] >> ((g_tile & 1) * 4)) & 0xF;
                            const uint8_t hi = (hi_pl[(g_tile >> 2) * 128 + pos] >> ((g_tile & 3) * 2)) & 3;

                            switch (g) {
                                case 0:
                                    ql[lk]      |= lo;
                                    qh[lk]      |= (hi << 0);
                                    break;
                                case 1:
                                    ql[lk + 32] |= lo;
                                    qh[lk]      |= (hi << 2);
                                    break;
                                case 2:
                                    ql[lk]      |= (lo << 4);
                                    qh[lk]      |= (hi << 4);
                                    break;
                                default:
                                    ql[lk + 32] |= (lo << 4);
                                    qh[lk]      |= (hi << 6);
                                    break;
                            }
                        }

                        for (int sub = 0; sub < 2; sub++) {
                            sub_scales[kt_local * 2 + sub] = GGML_FP16_TO_FP32(sc_pl[sub * 32 + row]);
                        }
                    }

                    float max_abs_scale = 0.0f;
                    for (int s = 0; s < 16; s++) {
                        float abs_scale = fabsf(sub_scales[s]);
                        if (abs_scale > max_abs_scale) {
                            max_abs_scale = abs_scale;
                        }
                    }

                    if (max_abs_scale == 0.0f) {
                        b->d = GGML_FP32_TO_FP16(0.0f);
                        memset(b->scales, 0, sizeof(b->scales));
                    } else {
                        float d_flt = max_abs_scale / 127.0f;
                        b->d = GGML_FP32_TO_FP16(d_flt);
                        float d_actual = GGML_FP16_TO_FP32(b->d);
                        float inv_d = (d_actual != 0.0f) ? (1.0f / d_actual) : 0.0f;
                        for (int s = 0; s < 16; s++) {
                            int sc = (int) roundf(sub_scales[s] * inv_d);
                            b->scales[s] = (int8_t) (std::max)(-128, (std::min)(127, sc));
                        }
                    }
                }
            }
        }
    }

    GGML_UNUSED(size);
}

// low 2 bits (0..3) of element e of a Q2_K or Q3_K block, same bit layout as dequantize_row_q2_K / q3_K
static inline uint8_t q2_3_K_get_low2(const uint8_t * qs, int e) {
    const int c = e / 128;
    const int j = (e % 128) / 32;
    const int l = e % 32;
    return (qs[c * 32 + l] >> (2 * j)) & 3;
}

// hmask bit of element e of a Q3_K block, same bit layout as dequantize_row_q3_K
static inline bool q3_K_get_hbit(const block_q3_K * b, int e) {
    const int c = e / 128;
    const int j = (e % 128) / 32;
    const int l = e % 32;
    return (b->hmask[l] >> (c * 4 + j)) & 1;
}

// signed 6-bit scale j (-32..31) of a Q3_K block, same packing as quantize_row_q3_K_ref
static inline int q3_K_get_scale(const uint8_t * scales, int j) {
    const int lo = (j < 8) ? (scales[j] & 0xF) : (scales[j - 8] >> 4);
    const int hi = (scales[8 + j % 4] >> (2 * (j / 4))) & 3;
    return (lo | (hi << 4)) - 32;
}

// read-back: find fp16 d and l[j] in [lmin, lmax] with fp16(d * l[j]) == prod[j] for all j, false if none
static bool hexagon_recover_k_scales(const ggml_half * prod, int n, int lmin, int lmax, ggml_half * d_out, int * l_out) {
    int jmax = 0;
    for (int j = 1; j < n; j++) {
        if (fabsf(GGML_FP16_TO_FP32(prod[j])) > fabsf(GGML_FP16_TO_FP32(prod[jmax]))) {
            jmax = j;
        }
    }
    const float pmax = GGML_FP16_TO_FP32(prod[jmax]);
    if (pmax == 0.0f) {
        *d_out = GGML_FP32_TO_FP16(0.0f);
        for (int j = 0; j < n; j++) {
            l_out[j] = 0;
        }
        return true;
    }

    // the quantizers put the largest scale at or near the range end, so try large |l| first
    const int lext = (std::max)(-lmin, lmax);
    for (int a = lext; a >= 1; a--) {
        for (int sign : { 1, -1 }) {
            const int lj = sign * a;
            if (lj < lmin || lj > lmax) {
                continue;
            }
            const ggml_half d0 = GGML_FP32_TO_FP16(pmax / (float) lj);
            for (int ulp : { 0, -1, 1 }) {
                ggml_half d = d0;
                uint16_t bits;
                memcpy(&bits, &d, sizeof(bits));
                bits = (uint16_t) (bits + ulp);
                memcpy(&d, &bits, sizeof(bits));

                const float df = GGML_FP16_TO_FP32(d);
                if (!std::isfinite(df) || df == 0.0f) {
                    continue;
                }
                bool ok = true;
                for (int j = 0; j < n && ok; j++) {
                    const int l = (int) roundf(GGML_FP16_TO_FP32(prod[j]) / df);
                    const ggml_half p = GGML_FP32_TO_FP16(df * (float) l);
                    ok = l >= lmin && l <= lmax && memcmp(&p, &prod[j], sizeof(p)) == 0;
                    l_out[j] = l;
                }
                if (ok) {
                    *d_out = d;
                    return true;
                }
            }
        }
    }
    return false;
}

// tile layout: see HTP_MM_WEIGHT_TILE_SIZE_Q3_K in htp/matmul-ops.h
static void repack_q3_K_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0);

    const block_q3_K * src_matrix = (const block_q3_K *) data;
    int64_t ne0 = t->ne[0];
    int64_t ne1 = t->ne[1];
    int64_t ne2 = t->ne[2];
    int64_t ne3 = t->ne[3];
    int64_t ne0_padded = hex_round_up(ne0, 32);
    int64_t ne1_padded = hex_round_up(ne1, 32);

    GGML_ASSERT(ne0 % QK_K == 0);

    const int n_col_tiles = ne1_padded / 32;
    const int n_k_tiles   = ne0_padded / 32;
    const size_t tile_size   = HTP_MM_WEIGHT_TILE_SIZE_Q3_K;
    const size_t matrix_size = (size_t) n_col_tiles * n_k_tiles * tile_size;

    const int64_t sb_per_row = ne0 / QK_K;

    for (int i3 = 0; i3 < ne3; i3++) {
        for (int i2 = 0; i2 < ne2; i2++) {
            const block_q3_K * src_slice = src_matrix + (i3 * ne2 + i2) * (ne1 * sb_per_row);
            uint8_t * matrix_dst = (uint8_t *) t->data + (i3 * ne2 + i2) * matrix_size;

            memset(matrix_dst, 0, matrix_size);  // padding rows and the OR-ed bits below need zeroed tiles

            for (int64_t r = 0; r < ne1; r++) {
                const int ct  = (int) (r / 32);
                const int row = (int) (r % 32);
                const block_q3_K * src_row = src_slice + r * sb_per_row;

                for (int kt = 0; kt < n_k_tiles; kt++) {
                    const int kt_local = kt % 8;  // k-tile within the super-block
                    const block_q3_K * b = &src_row[kt / 8];
                    const float d = GGML_FP16_TO_FP32(b->d);

                    uint8_t * tile = matrix_dst + ((size_t) ct * n_k_tiles + kt) * tile_size;
                    uint8_t * lo_pl  = tile;
                    uint8_t * neg_pl = tile + 256;
                    ggml_half * sc_pl = (ggml_half *) (tile + 384);

                    for (int lk = 0; lk < 32; lk++) {
                        const int e   = kt_local * 32 + lk;
                        const int g   = lk >> 2;
                        const int pos = row * 4 + (lk & 3);
                        lo_pl[(g >> 2) * 128 + pos] |= (uint8_t) (q2_3_K_get_low2(b->qs, e) << ((g & 3) * 2));
                        if (!q3_K_get_hbit(b, e)) {
                            neg_pl[pos] |= (uint8_t) (1 << g);
                        }
                    }
                    for (int sub = 0; sub < 2; sub++) {
                        sc_pl[sub * 32 + row] = GGML_FP32_TO_FP16(d * (float) q3_K_get_scale(b->scales, kt_local * 2 + sub));
                    }
                }
            }
        }
    }

    GGML_UNUSED(size);
}

// Reverse of repack_q3_K_tiled. Unpacks quants losslessly and normalizes sub-block scales. Read-back only.
static void repack_tiled_q3_K(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0);

    block_q3_K * dst_matrix = (block_q3_K *) data;
    int64_t ne0 = t->ne[0];
    int64_t ne1 = t->ne[1];
    int64_t ne2 = t->ne[2];
    int64_t ne3 = t->ne[3];
    int64_t ne0_padded = hex_round_up(ne0, 32);
    int64_t ne1_padded = hex_round_up(ne1, 32);

    GGML_ASSERT(ne0 % QK_K == 0);

    const int n_col_tiles = ne1_padded / 32;
    const int n_k_tiles   = ne0_padded / 32;
    const size_t tile_size   = HTP_MM_WEIGHT_TILE_SIZE_Q3_K;
    const size_t matrix_size = (size_t) n_col_tiles * n_k_tiles * tile_size;

    const int64_t sb_per_row = ne0 / QK_K;

    for (int i3 = 0; i3 < ne3; i3++) {
        for (int i2 = 0; i2 < ne2; i2++) {
            block_q3_K *    dst_slice  = dst_matrix + (i3 * ne2 + i2) * (ne1 * sb_per_row);
            const uint8_t * matrix_src = (const uint8_t *) t->data + (i3 * ne2 + i2) * matrix_size;

            for (int64_t r = 0; r < ne1; r++) {
                const int ct  = (int) (r / 32);
                const int row = (int) (r % 32);
                block_q3_K * dst_row = dst_slice + r * sb_per_row;

                for (int64_t sb = 0; sb < sb_per_row; sb++) {
                    block_q3_K * b = &dst_row[sb];
                    memset(b, 0, sizeof(block_q3_K));

                    ggml_half sub_scales[16];
                    for (int kt_local = 0; kt_local < 8; kt_local++) {
                        const int kt = sb * 8 + kt_local;
                        const uint8_t *   tile   = matrix_src + ((size_t) ct * n_k_tiles + kt) * tile_size;
                        const uint8_t *   lo_pl  = tile;
                        const uint8_t *   neg_pl = tile + 256;
                        const ggml_half * sc_pl  = (const ggml_half *) (tile + 384);

                        for (int lk = 0; lk < 32; lk++) {
                            const int e   = kt_local * 32 + lk;
                            const int g   = lk >> 2;
                            const int pos = row * 4 + (lk & 3);
                            const uint8_t lo = (lo_pl[(g >> 2) * 128 + pos] >> ((g & 3) * 2)) & 3;

                            const int c = e / 128;
                            const int j = (e % 128) / 32;
                            const int l = e % 32;
                            b->qs[c * 32 + l] |= (uint8_t) (lo << (2 * j));
                            if (!((neg_pl[pos] >> g) & 1)) {
                                b->hmask[l] |= (uint8_t) (1 << (c * 4 + j));
                            }
                        }

                        for (int sub = 0; sub < 2; sub++) {
                            sub_scales[kt_local * 2 + sub] = sc_pl[sub * 32 + row];
                        }
                    }

                    int ls[16];
                    if (!hexagon_recover_k_scales(sub_scales, 16, -32, 31, &b->d, ls)) {
                        // no exact match: same scale choice as quantize_row_q3_K_ref
                        float max_scale = 0.0f;
                        for (int s = 0; s < 16; s++) {
                            if (fabsf(GGML_FP16_TO_FP32(sub_scales[s])) > fabsf(max_scale)) {
                                max_scale = GGML_FP16_TO_FP32(sub_scales[s]);
                            }
                        }
                        b->d = GGML_FP32_TO_FP16(-max_scale / 32.0f);
                        const float d_actual = GGML_FP16_TO_FP32(b->d);
                        const float inv_d    = (d_actual != 0.0f) ? (1.0f / d_actual) : 0.0f;
                        for (int s = 0; s < 16; s++) {
                            ls[s] = (std::max)(-32, (std::min)(31, (int) roundf(GGML_FP16_TO_FP32(sub_scales[s]) * inv_d)));
                        }
                    }

                    for (int s = 0; s < 16; s++) {
                        const int l = ls[s] + 32;
                        if (s < 8) {
                            b->scales[s] = l & 0xF;
                        } else {
                            b->scales[s - 8] |= (uint8_t) ((l & 0xF) << 4);
                        }
                        b->scales[s % 4 + 8] |= (uint8_t) ((l >> 4) << (2 * (s / 4)));
                    }
                }
            }
        }
    }

    GGML_UNUSED(size);
}

// tile layout: see HTP_MM_WEIGHT_TILE_SIZE_Q2_K in htp/matmul-ops.h
static void repack_q2_K_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0);

    const block_q2_K * src_matrix = (const block_q2_K *) data;
    int64_t ne0 = t->ne[0];
    int64_t ne1 = t->ne[1];
    int64_t ne2 = t->ne[2];
    int64_t ne3 = t->ne[3];
    int64_t ne0_padded = hex_round_up(ne0, 32);
    int64_t ne1_padded = hex_round_up(ne1, 32);

    GGML_ASSERT(ne0 % QK_K == 0);

    const int n_col_tiles = ne1_padded / 32;
    const int n_k_tiles   = ne0_padded / 32;
    const size_t tile_size   = HTP_MM_WEIGHT_TILE_SIZE_Q2_K;
    const size_t matrix_size = (size_t) n_col_tiles * n_k_tiles * tile_size;

    const int64_t sb_per_row = ne0 / QK_K;

    for (int i3 = 0; i3 < ne3; i3++) {
        for (int i2 = 0; i2 < ne2; i2++) {
            const block_q2_K * src_slice = src_matrix + (i3 * ne2 + i2) * (ne1 * sb_per_row);
            uint8_t * matrix_dst = (uint8_t *) t->data + (i3 * ne2 + i2) * matrix_size;

            memset(matrix_dst, 0, matrix_size);  // padding rows and the OR-ed bits below need zeroed tiles

            for (int64_t r = 0; r < ne1; r++) {
                const int ct  = (int) (r / 32);
                const int row = (int) (r % 32);
                const block_q2_K * src_row = src_slice + r * sb_per_row;

                for (int kt = 0; kt < n_k_tiles; kt++) {
                    const int kt_local = kt % 8;  // k-tile within the super-block
                    const block_q2_K * b = &src_row[kt / 8];
                    const float d    = GGML_FP16_TO_FP32(b->d);
                    const float dmin = GGML_FP16_TO_FP32(b->dmin);

                    uint8_t * tile = matrix_dst + ((size_t) ct * n_k_tiles + kt) * tile_size;
                    uint8_t * lo_pl = tile;
                    ggml_half * sc_pl = (ggml_half *) (tile + 256);
                    ggml_half * m_pl  = (ggml_half *) (tile + 384);

                    for (int lk = 0; lk < 32; lk++) {
                        const int g   = lk >> 2;
                        const int pos = row * 4 + (lk & 3);
                        lo_pl[(g >> 2) * 128 + pos] |= (uint8_t) (q2_3_K_get_low2(b->qs, kt_local * 32 + lk) << ((g & 3) * 2));
                    }
                    for (int sub = 0; sub < 2; sub++) {
                        const uint8_t sc = b->scales[kt_local * 2 + sub];
                        sc_pl[sub * 32 + row] = GGML_FP32_TO_FP16( d    * (float) (sc & 0xF));
                        m_pl [sub * 32 + row] = GGML_FP32_TO_FP16(-dmin * (float) (sc >> 4));
                    }
                }
            }
        }
    }

    GGML_UNUSED(size);
}

// Reverse of repack_q2_K_tiled. Unpacks quants losslessly and normalizes scales/mins. Read-back only.
static void repack_tiled_q2_K(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0);

    block_q2_K * dst_matrix = (block_q2_K *) data;
    int64_t ne0 = t->ne[0];
    int64_t ne1 = t->ne[1];
    int64_t ne2 = t->ne[2];
    int64_t ne3 = t->ne[3];
    int64_t ne0_padded = hex_round_up(ne0, 32);
    int64_t ne1_padded = hex_round_up(ne1, 32);

    GGML_ASSERT(ne0 % QK_K == 0);

    const int n_col_tiles = ne1_padded / 32;
    const int n_k_tiles   = ne0_padded / 32;
    const size_t tile_size   = HTP_MM_WEIGHT_TILE_SIZE_Q2_K;
    const size_t matrix_size = (size_t) n_col_tiles * n_k_tiles * tile_size;

    const int64_t sb_per_row = ne0 / QK_K;

    for (int i3 = 0; i3 < ne3; i3++) {
        for (int i2 = 0; i2 < ne2; i2++) {
            block_q2_K *    dst_slice  = dst_matrix + (i3 * ne2 + i2) * (ne1 * sb_per_row);
            const uint8_t * matrix_src = (const uint8_t *) t->data + (i3 * ne2 + i2) * matrix_size;

            for (int64_t r = 0; r < ne1; r++) {
                const int ct  = (int) (r / 32);
                const int row = (int) (r % 32);
                block_q2_K * dst_row = dst_slice + r * sb_per_row;

                for (int64_t sb = 0; sb < sb_per_row; sb++) {
                    block_q2_K * b = &dst_row[sb];
                    memset(b, 0, sizeof(block_q2_K));

                    ggml_half sub_scales[16];
                    ggml_half sub_mins[16];
                    for (int kt_local = 0; kt_local < 8; kt_local++) {
                        const int kt = sb * 8 + kt_local;
                        const uint8_t *   tile  = matrix_src + ((size_t) ct * n_k_tiles + kt) * tile_size;
                        const uint8_t *   lo_pl = tile;
                        const ggml_half * sc_pl = (const ggml_half *) (tile + 256);
                        const ggml_half * m_pl  = (const ggml_half *) (tile + 384);

                        for (int lk = 0; lk < 32; lk++) {
                            const int e   = kt_local * 32 + lk;
                            const int g   = lk >> 2;
                            const int pos = row * 4 + (lk & 3);
                            const uint8_t lo = (lo_pl[(g >> 2) * 128 + pos] >> ((g & 3) * 2)) & 3;
                            b->qs[(e / 128) * 32 + e % 32] |= (uint8_t) (lo << (2 * ((e % 128) / 32)));
                        }

                        for (int sub = 0; sub < 2; sub++) {
                            const float D = GGML_FP16_TO_FP32(sc_pl[sub * 32 + row]);
                            const float M = GGML_FP16_TO_FP32(m_pl[sub * 32 + row]);
                            sub_scales[kt_local * 2 + sub] = GGML_FP32_TO_FP16((D > 0.0f) ? D : 0.0f);
                            sub_mins[kt_local * 2 + sub]   = GGML_FP32_TO_FP16((-M > 0.0f) ? -M : 0.0f);
                        }
                    }

                    int ls[16];
                    int lm[16];
                    ggml_half * const dd[2] = { &b->d, &b->dmin };
                    const ggml_half * const prod[2] = { sub_scales, sub_mins };
                    int * const ll[2] = { ls, lm };
                    for (int w = 0; w < 2; w++) {
                        if (hexagon_recover_k_scales(prod[w], 16, 0, 15, dd[w], ll[w])) {
                            continue;
                        }
                        float max_val = 0.0f;
                        for (int j = 0; j < 16; j++) {
                            max_val = (std::max)(max_val, GGML_FP16_TO_FP32(prod[w][j]));
                        }
                        *dd[w] = GGML_FP32_TO_FP16(max_val / 15.0f);
                        const float d_actual = GGML_FP16_TO_FP32(*dd[w]);
                        const float inv_d    = (d_actual > 0.0f) ? (1.0f / d_actual) : 0.0f;
                        for (int j = 0; j < 16; j++) {
                            ll[w][j] = (std::min)(15, (int) roundf(inv_d * GGML_FP16_TO_FP32(prod[w][j])));
                        }
                    }

                    for (int j = 0; j < 16; j++) {
                        b->scales[j] = (uint8_t) (ls[j] | (lm[j] << 4));
                    }
                }
            }
        }
    }

    GGML_UNUSED(size);
}

static inline void get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

// tile layout: see HTP_MM_WEIGHT_TILE_SIZE_Q4_1 in htp/matmul-ops.h
static void repack_q4_K_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0);

    const block_q4_K * src_matrix = (const block_q4_K *) data;
    int64_t ne0 = t->ne[0];
    int64_t ne1 = t->ne[1];
    int64_t ne2 = t->ne[2];
    int64_t ne3 = t->ne[3];
    int64_t ne0_padded = hex_round_up(ne0, 32);
    int64_t ne1_padded = hex_round_up(ne1, 32);

    GGML_ASSERT(ne0 % QK_K == 0);

    const int n_col_tiles = ne1_padded / 32;
    const int n_k_tiles   = ne0_padded / 32;
    const size_t tile_size   = HTP_MM_WEIGHT_TILE_SIZE_Q4_1;
    const size_t matrix_size = (size_t) n_col_tiles * n_k_tiles * tile_size;

    const int64_t sb_per_row = ne0 / QK_K;

    for (int i3 = 0; i3 < ne3; i3++) {
        for (int i2 = 0; i2 < ne2; i2++) {
            const block_q4_K * src_slice = src_matrix + (i3 * ne2 + i2) * (ne1 * sb_per_row);
            uint8_t * matrix_dst = (uint8_t *) t->data + (i3 * ne2 + i2) * matrix_size;

            memset(matrix_dst, 0, matrix_size);

            for (int64_t r = 0; r < ne1; r++) {
                const int ct  = (int) (r / 32);
                const int row = (int) (r % 32);
                const block_q4_K * src_row = src_slice + r * sb_per_row;

                for (int kt = 0; kt < n_k_tiles; kt++) {
                    const int kt_local = kt % 8;
                    const block_q4_K * b = &src_row[kt / 8];
                    const float d = GGML_FP16_TO_FP32(b->d);
                    const float dmin = GGML_FP16_TO_FP32(b->dmin);

                    uint8_t * tile_dst = matrix_dst + ((size_t) ct * n_k_tiles + kt) * tile_size;

                    uint8_t sc, m;
                    get_scale_min_k4(kt_local, b->scales, &sc, &m);

                    const float D = d * (float) sc;
                    const float M = -dmin * (float) m;

                    const uint8_t * qs_sub = b->qs + (kt_local / 2) * 32;
                    const int shift = (kt_local & 1) ? 4 : 0;

                    for (int cp = 0; cp < 16; cp++) {
                        const uint8_t q0 = (qs_sub[2 * cp + 0] >> shift) & 0x0F;
                        const uint8_t q1 = (qs_sub[2 * cp + 1] >> shift) & 0x0F;
                        tile_dst[cp * 32 + row] = (uint8_t) ((q1 << 4) | q0);
                    }

                    ggml_half * scale_dst = (ggml_half *) (tile_dst + 512);
                    scale_dst[2 * row + 0] = GGML_FP32_TO_FP16(D);
                    scale_dst[2 * row + 1] = GGML_FP32_TO_FP16(M);
                }
            }
        }
    }

    GGML_UNUSED(size);
}

// Reverse of repack_q4_K_tiled. Unpacks quants and normalizes scales/mins. Read-back only.
static void repack_tiled_q4_K(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0);

    block_q4_K * dst_matrix = (block_q4_K *) data;
    int64_t ne0 = t->ne[0];
    int64_t ne1 = t->ne[1];
    int64_t ne2 = t->ne[2];
    int64_t ne3 = t->ne[3];
    int64_t ne0_padded = hex_round_up(ne0, 32);
    int64_t ne1_padded = hex_round_up(ne1, 32);

    GGML_ASSERT(ne0 % QK_K == 0);

    const int n_col_tiles = ne1_padded / 32;
    const int n_k_tiles   = ne0_padded / 32;
    const size_t tile_size   = HTP_MM_WEIGHT_TILE_SIZE_Q4_1;
    const size_t matrix_size = (size_t) n_col_tiles * n_k_tiles * tile_size;

    const int64_t sb_per_row = ne0 / QK_K;

    for (int i3 = 0; i3 < ne3; i3++) {
        for (int i2 = 0; i2 < ne2; i2++) {
            block_q4_K * dst_slice = dst_matrix + (i3 * ne2 + i2) * (ne1 * sb_per_row);
            const uint8_t * matrix_src = (const uint8_t *) t->data + (i3 * ne2 + i2) * matrix_size;

            for (int64_t r = 0; r < ne1; r++) {
                const int ct  = (int) (r / 32);
                const int row = (int) (r % 32);
                block_q4_K * dst_row = dst_slice + r * sb_per_row;

                for (int64_t sb = 0; sb < sb_per_row; sb++) {
                    block_q4_K * b = &dst_row[sb];
                    memset(b, 0, sizeof(block_q4_K));

                    float sub_scales[8];
                    float sub_mins[8];

                    for (int kt_local = 0; kt_local < 8; kt_local++) {
                        const int kt = sb * 8 + kt_local;
                        const uint8_t * tile_src = matrix_src + ((size_t) ct * n_k_tiles + kt) * tile_size;
                        const ggml_half * scale_src = (const ggml_half *) (tile_src + 512);

                        uint8_t * qs_sub = b->qs + (kt_local / 2) * 32;
                        const int shift = (kt_local & 1) ? 4 : 0;

                        for (int cp = 0; cp < 16; cp++) {
                            const uint8_t val = tile_src[cp * 32 + row];
                            const uint8_t q0 = val & 0x0F;
                            const uint8_t q1 = val >> 4;
                            qs_sub[2 * cp + 0] |= (uint8_t) (q0 << shift);
                            qs_sub[2 * cp + 1] |= (uint8_t) (q1 << shift);
                        }

                        const float D = GGML_FP16_TO_FP32(scale_src[2 * row + 0]);
                        const float M = GGML_FP16_TO_FP32(scale_src[2 * row + 1]);
                        sub_scales[kt_local] = (D > 0.0f) ? D : 0.0f;
                        sub_mins[kt_local]   = (-M > 0.0f) ? -M : 0.0f;
                    }

                    float max_scale = 0.0f;
                    float max_min   = 0.0f;
                    for (int j = 0; j < 8; j++) {
                        if (sub_scales[j] > max_scale) max_scale = sub_scales[j];
                        if (sub_mins[j]   > max_min)   max_min   = sub_mins[j];
                    }

                    float inv_scale = 0.0f;
                    if (max_scale > 0.0f) {
                        b->d = GGML_FP32_TO_FP16(max_scale / 63.0f);
                        const float d_actual = GGML_FP16_TO_FP32(b->d);
                        inv_scale = (d_actual > 0.0f) ? (1.0f / d_actual) : 0.0f;
                    } else {
                        b->d = GGML_FP32_TO_FP16(0.0f);
                    }

                    float inv_min = 0.0f;
                    if (max_min > 0.0f) {
                        b->dmin = GGML_FP32_TO_FP16(max_min / 63.0f);
                        const float dmin_actual = GGML_FP16_TO_FP32(b->dmin);
                        inv_min = (dmin_actual > 0.0f) ? (1.0f / dmin_actual) : 0.0f;
                    } else {
                        b->dmin = GGML_FP32_TO_FP16(0.0f);
                    }

                    for (int j = 0; j < 8; j++) {
                        uint8_t ls = (uint8_t) roundf(inv_scale * sub_scales[j]);
                        uint8_t lm = (uint8_t) roundf(inv_min * sub_mins[j]);
                        ls = (std::min)((uint8_t) 63, ls);
                        lm = (std::min)((uint8_t) 63, lm);
                        if (j < 4) {
                            b->scales[j]     = ls;
                            b->scales[j + 4] = lm;
                        } else {
                            b->scales[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
                            b->scales[j - 4] |= ((ls >> 4) << 6);
                            b->scales[j - 0] |= ((lm >> 4) << 6);
                        }
                    }
                }
            }
        }
    }

    GGML_UNUSED(size);
}

// tile layout: see HTP_MM_WEIGHT_TILE_SIZE_Q5_K in htp/matmul-ops.h
static void repack_q5_K_tiled(ggml_tensor * t, const void * data, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0);

    const block_q5_K * src_matrix = (const block_q5_K *) data;
    int64_t ne0 = t->ne[0];
    int64_t ne1 = t->ne[1];
    int64_t ne2 = t->ne[2];
    int64_t ne3 = t->ne[3];
    int64_t ne0_padded = hex_round_up(ne0, 32);
    int64_t ne1_padded = hex_round_up(ne1, 32);

    GGML_ASSERT(ne0 % QK_K == 0);

    const int n_col_tiles = ne1_padded / 32;
    const int n_k_tiles   = ne0_padded / 32;
    const size_t tile_size   = HTP_MM_WEIGHT_TILE_SIZE_Q5_K;
    const size_t matrix_size = (size_t) n_col_tiles * n_k_tiles * tile_size;

    const int64_t sb_per_row = ne0 / QK_K;

    for (int i3 = 0; i3 < ne3; i3++) {
        for (int i2 = 0; i2 < ne2; i2++) {
            const block_q5_K * src_slice = src_matrix + (i3 * ne2 + i2) * (ne1 * sb_per_row);
            uint8_t * matrix_dst = (uint8_t *) t->data + (i3 * ne2 + i2) * matrix_size;

            memset(matrix_dst, 0, matrix_size);

            for (int64_t r = 0; r < ne1; r++) {
                const int ct  = (int) (r / 32);
                const int row = (int) (r % 32);
                const block_q5_K * src_row = src_slice + r * sb_per_row;

                for (int kt = 0; kt < n_k_tiles; kt++) {
                    const int kt_local = kt % 8;
                    const block_q5_K * b = &src_row[kt / 8];
                    const float d = GGML_FP16_TO_FP32(b->d);
                    const float dmin = GGML_FP16_TO_FP32(b->dmin);

                    uint8_t * tile_dst = matrix_dst + ((size_t) ct * n_k_tiles + kt) * tile_size;
                    uint8_t * plane    = tile_dst + 640;

                    uint8_t sc, m;
                    get_scale_min_k4(kt_local, b->scales, &sc, &m);

                    const float D = d * (float) sc;
                    const float M = -dmin * (float) m;

                    const uint8_t * qs_sub = b->qs + (kt_local / 2) * 32;
                    const int shift = (kt_local & 1) ? 4 : 0;
                    const uint8_t hbit = (uint8_t) (1 << kt_local);

                    for (int cp = 0; cp < 16; cp++) {
                        const uint8_t q0 = (qs_sub[2 * cp + 0] >> shift) & 0x0F;
                        const uint8_t q1 = (qs_sub[2 * cp + 1] >> shift) & 0x0F;
                        tile_dst[cp * 32 + row] = (uint8_t) ((q1 << 4) | q0);

                        const int i    = cp / 4;
                        const int lane = (cp % 4) * 32 + row;
                        if (b->qh[2 * cp + 0] & hbit) {
                            plane[lane] |= (uint8_t) (1 << (2 * i));
                        }
                        if (b->qh[2 * cp + 1] & hbit) {
                            plane[lane] |= (uint8_t) (1 << (2 * i + 1));
                        }
                    }

                    ggml_half * scale_dst = (ggml_half *) (tile_dst + 512);
                    scale_dst[2 * row + 0] = GGML_FP32_TO_FP16(D);
                    scale_dst[2 * row + 1] = GGML_FP32_TO_FP16(M);
                }
            }
        }
    }

    GGML_UNUSED(size);
}

// Reverse of repack_q5_K_tiled. Unpacks quants losslessly and normalizes scales/mins. Read-back only.
static void repack_tiled_q5_K(void * data, const ggml_tensor * t, size_t offset, size_t size) {
    GGML_ASSERT(offset == 0);

    block_q5_K * dst_matrix = (block_q5_K *) data;
    int64_t ne0 = t->ne[0];
    int64_t ne1 = t->ne[1];
    int64_t ne2 = t->ne[2];
    int64_t ne3 = t->ne[3];
    int64_t ne0_padded = hex_round_up(ne0, 32);
    int64_t ne1_padded = hex_round_up(ne1, 32);

    GGML_ASSERT(ne0 % QK_K == 0);

    const int n_col_tiles = ne1_padded / 32;
    const int n_k_tiles   = ne0_padded / 32;
    const size_t tile_size   = HTP_MM_WEIGHT_TILE_SIZE_Q5_K;
    const size_t matrix_size = (size_t) n_col_tiles * n_k_tiles * tile_size;

    const int64_t sb_per_row = ne0 / QK_K;

    for (int i3 = 0; i3 < ne3; i3++) {
        for (int i2 = 0; i2 < ne2; i2++) {
            block_q5_K * dst_slice = dst_matrix + (i3 * ne2 + i2) * (ne1 * sb_per_row);
            const uint8_t * matrix_src = (const uint8_t *) t->data + (i3 * ne2 + i2) * matrix_size;

            for (int64_t r = 0; r < ne1; r++) {
                const int ct  = (int) (r / 32);
                const int row = (int) (r % 32);
                block_q5_K * dst_row = dst_slice + r * sb_per_row;

                for (int64_t sb = 0; sb < sb_per_row; sb++) {
                    block_q5_K * b = &dst_row[sb];
                    memset(b, 0, sizeof(block_q5_K));

                    float sub_scales[8];
                    float sub_mins[8];

                    for (int kt_local = 0; kt_local < 8; kt_local++) {
                        const int kt = sb * 8 + kt_local;
                        const uint8_t * tile_src  = matrix_src + ((size_t) ct * n_k_tiles + kt) * tile_size;
                        const uint8_t * plane     = tile_src + 640;
                        const ggml_half * scale_src = (const ggml_half *) (tile_src + 512);

                        uint8_t * qs_sub = b->qs + (kt_local / 2) * 32;
                        const int shift = (kt_local & 1) ? 4 : 0;
                        const uint8_t hbit = (uint8_t) (1 << kt_local);

                        for (int cp = 0; cp < 16; cp++) {
                            const uint8_t val = tile_src[cp * 32 + row];
                            const uint8_t q0 = val & 0x0F;
                            const uint8_t q1 = val >> 4;
                            qs_sub[2 * cp + 0] |= (uint8_t) (q0 << shift);
                            qs_sub[2 * cp + 1] |= (uint8_t) (q1 << shift);

                            const int i    = cp / 4;
                            const int lane = (cp % 4) * 32 + row;
                            if (plane[lane] & (1 << (2 * i))) {
                                b->qh[2 * cp + 0] |= hbit;
                            }
                            if (plane[lane] & (1 << (2 * i + 1))) {
                                b->qh[2 * cp + 1] |= hbit;
                            }
                        }

                        const float D = GGML_FP16_TO_FP32(scale_src[2 * row + 0]);
                        const float M = GGML_FP16_TO_FP32(scale_src[2 * row + 1]);
                        sub_scales[kt_local] = (D > 0.0f) ? D : 0.0f;
                        sub_mins[kt_local]   = (-M > 0.0f) ? -M : 0.0f;
                    }

                    float max_scale = 0.0f;
                    float max_min   = 0.0f;
                    for (int j = 0; j < 8; j++) {
                        if (sub_scales[j] > max_scale) max_scale = sub_scales[j];
                        if (sub_mins[j]   > max_min)   max_min   = sub_mins[j];
                    }

                    float inv_scale = 0.0f;
                    if (max_scale > 0.0f) {
                        b->d = GGML_FP32_TO_FP16(max_scale / 63.0f);
                        const float d_actual = GGML_FP16_TO_FP32(b->d);
                        inv_scale = (d_actual > 0.0f) ? (1.0f / d_actual) : 0.0f;
                    } else {
                        b->d = GGML_FP32_TO_FP16(0.0f);
                    }

                    float inv_min = 0.0f;
                    if (max_min > 0.0f) {
                        b->dmin = GGML_FP32_TO_FP16(max_min / 63.0f);
                        const float dmin_actual = GGML_FP16_TO_FP32(b->dmin);
                        inv_min = (dmin_actual > 0.0f) ? (1.0f / dmin_actual) : 0.0f;
                    } else {
                        b->dmin = GGML_FP32_TO_FP16(0.0f);
                    }

                    for (int j = 0; j < 8; j++) {
                        uint8_t ls = (uint8_t) roundf(inv_scale * sub_scales[j]);
                        uint8_t lm = (uint8_t) roundf(inv_min * sub_mins[j]);
                        ls = (std::min)((uint8_t) 63, ls);
                        lm = (std::min)((uint8_t) 63, lm);
                        if (j < 4) {
                            b->scales[j]     = ls;
                            b->scales[j + 4] = lm;
                        } else {
                            b->scales[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
                            b->scales[j - 4] |= ((ls >> 4) << 6);
                            b->scales[j - 0] |= ((lm >> 4) << 6);
                        }
                    }
                }
            }
        }
    }

    GGML_UNUSED(size);
}

static void repack_tensor_tiled(ggml_tensor * tensor, const void * data, size_t size) {
    switch (tensor->type) {
        case GGML_TYPE_Q4_0:
            if (opt_md_split && tensor->extra && hex_round_up(tensor->ne[0], 32) % 64 == 0 && tensor->ne[2] * tensor->ne[3] == 1 &&
                (opt_md_split >= 2 || (strcmp(tensor->name, "output.weight") != 0 && strcmp(tensor->name, "token_embd.weight") != 0))) {
                // memdec (MDSPLIT): even n_k (128-B aligned scale pairs); the lm_head stays on the path unless =2.
                // Q4B: a tied lm_head (no output.weight in the GGUF, e.g. Qwen3-4B) is the TENSOR_DUPLICATED copy of
                // token_embd.weight; the input embedding itself stays on the CPU, so this name on the HTP is the lm_head.
                ((ggml_hexagon_tensor_extra *) tensor->extra)->flags |= GGML_HEXAGON_TENSOR_MDSPLIT;
            }
            repack_q4_0_tiled(tensor, data, 0, size);
            break;

        case GGML_TYPE_Q4_1:
            repack_q4_1_tiled(tensor, data, 0, size);
            break;

        case GGML_TYPE_Q4_K:
            repack_q4_K_tiled(tensor, data, 0, size);
            break;

        case GGML_TYPE_Q8_0:
            repack_q8_0_tiled(tensor, data, 0, size);
            break;

        case GGML_TYPE_IQ4_NL:
            repack_q4_0_tiled(tensor, data, 0, size);
            break;

        case GGML_TYPE_MXFP4:
            repack_mxfp4_tiled(tensor, data, 0, size);
            break;

        case GGML_TYPE_Q5_K:
            repack_q5_K_tiled(tensor, data, 0, size);
            break;

        case GGML_TYPE_Q6_K:
            repack_q6_K_tiled(tensor, data, 0, size);
            break;

        case GGML_TYPE_Q3_K:
            repack_q3_K_tiled(tensor, data, 0, size);
            break;

        case GGML_TYPE_Q2_K:
            repack_q2_K_tiled(tensor, data, 0, size);
            break;

        default:
            break;
    }
}

static void md_rs_host_access(ggml_hexagon_session * sess, ggml_backend_buffer_t buffer);   // memdec Q35IDLE (RSPP)

// task 2 item 6 / 1.3: host -> DSP inputs do not rest on an unverified IO-coherence property of the FastRPC mapping (cached rpcmem): every host write
// into a shared buffer is cleaned to the point of coherency (dc cvac per 64-B line + dsb) before the batch that reads it is sent.
static inline void md_host_clean(const void * p, size_t n) {
#if defined(__aarch64__)
    if (!n) return;
    uintptr_t a = (uintptr_t) p & ~(uintptr_t) 63, e = (uintptr_t) p + n;
    for (; a < e; a += 64) asm volatile("dc cvac, %0" :: "r"(a) : "memory");
    asm volatile("dsb sy" ::: "memory");
#else
    (void) p; (void) n;
#endif
}

static void ggml_backend_hexagon_buffer_set_tensor(ggml_backend_buffer_t buffer,
                                                   ggml_tensor *         tensor,
                                                   const void *          data,
                                                   size_t                offset,
                                                   size_t                size) {
    auto extra = (ggml_hexagon_tensor_extra *)  tensor->extra;
    auto sbuf  = (ggml_hexagon_shared_buffer *) buffer->context;
    auto sess  = sbuf->sess;

    if (ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        extra->flags |= GGML_HEXAGON_TENSOR_WEIGHT;
        if (ggml_hexagon_is_repack_type(tensor->type)) {
            extra->flags |= GGML_HEXAGON_TENSOR_REPACK;
        }
    }

    HEX_VERBOSE("ggml-hex: %s set-tensor %s : data %p offset %zu size %zu usage %d flags 0x%x\n",
        sess->c_name(), tensor->name, data, offset, size, (int) buffer->usage, extra->flags);
    sess->md_vs_guard((const char *) tensor->data + offset, size, true);   // memdec
    md_rs_host_access(sess, buffer);   // memdec Q35IDLE (RSPP)
    md_plan_check_tensor(tensor->name, tensor->ne[0], tensor->ne[1]);       // memdec: plan made for this model?

    if ((extra->flags & GGML_HEXAGON_TENSOR_REPACK) == 0) {
        memcpy((char *) tensor->data + offset, data, size);
        md_host_clean((const char *) tensor->data + offset, size);   // 1.3
        return;
    }

    if (offset == 0 && size == ggml_nbytes(tensor) && extra->shadow_buf.empty()) {
        repack_tensor_tiled(tensor, data, size);
        md_host_clean(tensor->data, ggml_nbytes(tensor));   // the repacked weights reach DDR before the DSP streams them
        return;
    }

    if (extra->shadow_buf.size() < ggml_nbytes(tensor)) {
        extra->shadow_buf.resize(ggml_nbytes(tensor));
    }
    memcpy(extra->shadow_buf.data() + offset, data, size);
    extra->shadow_size += size;

    if (extra->shadow_size >= ggml_nbytes(tensor)) {
        repack_tensor_tiled(tensor, extra->shadow_buf.data(), extra->shadow_buf.size());
        md_host_clean(tensor->data, ggml_nbytes(tensor));
        extra->shadow_buf.clear();
        extra->shadow_buf.shrink_to_fit();
        extra->shadow_size = 0;
    }
}

// ---------------------------------------------------------------------------------------------------------------
// GGML_HEXAGON_MDCAPN=n, GGML_HEXAGON_MDCAPOUT=file (capture method of the step-106 divergence, revised: with host.greedy the DSP chains the decode steps and graph_compute is called only a few times
// so there is no host point between the steps). The K / V cache is persistent: the row of the cell written at step g stays in DDR. At the n-th read of the logits tensor (after the last step) the host reads every
// SET_ROWS destination cache tensor (all layers, K and V) through the buffer's get_tensor and writes one FNV-1a 64 hash per cell of the rows [MDCAPR0, MDCAPR1) to the file. Nothing is read inside a step, the DSP is not involved.
static std::vector<const ggml_tensor *> md_cap_tensors;
static void md_cap_collect(ggml_cgraph * graph) {
    if (!getenv("GGML_HEXAGON_MDCAPN")) return;
    for (int i = 0; i < graph->n_nodes; i++) {
        const ggml_tensor * n = graph->nodes[i];
        if (n->op != GGML_OP_SET_ROWS) continue;
        const ggml_tensor * t = n->view_src ? n->view_src : n;
        bool have = false; for (auto * x : md_cap_tensors) if (x == t) { have = true; break; }
        if (!have) md_cap_tensors.push_back(t);
    }
}
static void md_cap_on_logits(const ggml_tensor * tensor);

static void ggml_backend_hexagon_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size);
static void md_cap_on_logits(const ggml_tensor * tensor) {
    static int cnt = 0;
    const char * ns = getenv("GGML_HEXAGON_MDCAPN"), * out = getenv("GGML_HEXAGON_MDCAPOUT");
    if (!ns || !out || strncmp(tensor->name, "result_output", 13) != 0) return;
    if (++cnt != atoi(ns)) return;
    const char * r0s = getenv("GGML_HEXAGON_MDCAPR0"), * r1s = getenv("GGML_HEXAGON_MDCAPR1");
    const size_t r0 = r0s ? (size_t) atoi(r0s) : 0, r1 = r1s ? (size_t) atoi(r1s) : 1024;
    FILE * f = fopen(out, "w");
    if (!f) { fprintf(stderr, "md-cap: fopen %s failed errno %d\n", out, errno); return; }
    fprintf(stderr, "md-cap: capture at logits read %d, %zu cache tensors, rows %zu-%zu\n", cnt, md_cap_tensors.size(), r0, r1);
    std::vector<uint8_t> buf;
    for (const ggml_tensor * t : md_cap_tensors) {
        const size_t rb = t->nb[1], nr = t->ne[1];
        if (!rb || !nr || ggml_nbytes(t) < rb * nr) continue;
        buf.resize(rb * nr);
        ggml_backend_hexagon_buffer_get_tensor(t->buffer, t, buf.data(), 0, rb * nr);
        fprintf(f, "T %s row_bytes %zu rows %zu\n", t->name, rb, nr);
        for (size_t r = r0; r < r1 && r < nr; r++) {
            uint64_t h = 1469598103934665603ull;
            const uint8_t * p = buf.data() + r * rb;
            for (size_t k = 0; k < rb; k++) { h ^= p[k]; h *= 1099511628211ull; }
            fprintf(f, "%zu %llx\n", r, (unsigned long long) h);
        }
    }
    fclose(f);
}

static void ggml_backend_hexagon_buffer_get_tensor(ggml_backend_buffer_t buffer,
                                                   const ggml_tensor *   tensor,
                                                   void *                data,
                                                   size_t                offset,
                                                   size_t                size) {
    auto extra = (ggml_hexagon_tensor_extra *)  tensor->extra;
    auto sbuf  = (ggml_hexagon_shared_buffer *) buffer->context;
    auto sess  = sbuf->sess;

    md_cap_on_logits(tensor);   // GGML_HEXAGON_MDCAPN
    HEX_VERBOSE("ggml-hex: %s get-tensor %s : data %p offset %zu size %zu usage %d flags 0x%x\n",
            sess->c_name(), tensor->name, data, offset, size, (int) buffer->usage, extra->flags);
    sess->md_vs_guard((const char *) tensor->data + offset, size, false);   // memdec
    md_rs_host_access(sess, buffer);   // memdec Q35IDLE (RSPP)

    if ((extra->flags & GGML_HEXAGON_TENSOR_REPACK) == 0) {
        if (md_direct_ptr && (const char *) tensor->data + offset == md_direct_ptr) return;   // host.token_direct: the logits of this step are not copied (the sampler has the token)
        memcpy(data, (const char *) tensor->data + offset, size);
        return;
    }

    switch (tensor->type) {
        case GGML_TYPE_Q4_0:
            GGML_ASSERT(offset == 0);
            GGML_ASSERT(offset + size <= ggml_nbytes(tensor));
            repack_tiled_q4_0(data, tensor, offset, size);
            break;

        case GGML_TYPE_Q4_1:
            GGML_ASSERT(offset == 0);
            GGML_ASSERT(offset + size <= ggml_nbytes(tensor));
            repack_tiled_q4_1(data, tensor, offset, size);
            break;

        case GGML_TYPE_Q4_K:
            GGML_ASSERT(offset == 0);
            GGML_ASSERT(offset + size <= ggml_nbytes(tensor));
            repack_tiled_q4_K(data, tensor, offset, size);
            break;

        case GGML_TYPE_Q5_K:
            GGML_ASSERT(offset == 0);
            GGML_ASSERT(offset + size <= ggml_nbytes(tensor));
            repack_tiled_q5_K(data, tensor, offset, size);
            break;

        case GGML_TYPE_Q8_0:
            GGML_ASSERT(offset == 0);
            GGML_ASSERT(offset + size <= ggml_nbytes(tensor));
            repack_tiled_q8_0(data, tensor, offset, size);
            break;

        case GGML_TYPE_IQ4_NL:
            GGML_ASSERT(offset == 0);
            GGML_ASSERT(offset + size <= ggml_nbytes(tensor));
            repack_tiled_q4_0(data, tensor, offset, size);
            break;

        case GGML_TYPE_MXFP4:
            GGML_ASSERT(offset == 0);
            GGML_ASSERT(offset + size <= ggml_nbytes(tensor));
            repack_tiled_mxfp4(data, tensor, offset, size);
            break;

        case GGML_TYPE_Q6_K:
            GGML_ASSERT(offset == 0);
            GGML_ASSERT(offset + size <= ggml_nbytes(tensor));
            repack_tiled_q6_K(data, tensor, offset, size);
            break;

        case GGML_TYPE_Q3_K:
            GGML_ASSERT(offset == 0);
            GGML_ASSERT(offset + size <= ggml_nbytes(tensor));
            repack_tiled_q3_K(data, tensor, offset, size);
            break;

        case GGML_TYPE_Q2_K:
            GGML_ASSERT(offset == 0);
            GGML_ASSERT(offset + size <= ggml_nbytes(tensor));
            repack_tiled_q2_K(data, tensor, offset, size);
            break;

        default:
            memcpy(data, (const char *) tensor->data + offset, size);
            break;
    }
}

static bool ggml_backend_hexagon_buffer_cpy_tensor(ggml_backend_buffer_t      buffer,
                                                   const struct ggml_tensor * src,
                                                   struct ggml_tensor *       dst) {
    // we might optimize this later, for now take the slow path (ie get/set_tensor)
    return false;

    GGML_UNUSED(buffer);
    GGML_UNUSED(src);
    GGML_UNUSED(dst);
}

static void ggml_backend_hexagon_buffer_set_tensor_2d(ggml_backend_buffer_t buffer,
                                                          ggml_tensor *         tensor,
                                                          const void *          data,
                                                          size_t                offset,
                                                          size_t                size,
                                                          size_t                n_copies,
                                                          size_t                stride_tensor,
                                                          size_t                stride_data) {
    auto extra = (ggml_hexagon_tensor_extra *)  tensor->extra;
    auto sbuf  = (ggml_hexagon_shared_buffer *) buffer->context;
    auto sess  = sbuf->sess;
    md_rs_host_access(sess, buffer);   // memdec Q35IDLE (RSPP)

    if (ggml_backend_buffer_get_usage(buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        extra->flags |= GGML_HEXAGON_TENSOR_WEIGHT;
        if (ggml_hexagon_is_repack_type(tensor->type)) {
            extra->flags |= GGML_HEXAGON_TENSOR_REPACK;
        }
    }

    HEX_VERBOSE("ggml-hex: %s set-tensor-2d %s : data %p offset %zu size %zu n_copies %zu stride_tensor %zu stride_data %zu usage %d flags 0x%x\n",
                sess->c_name(), tensor->name, data, offset, size, n_copies, stride_tensor, stride_data, (int) buffer->usage, extra->flags);
    if (sess->md_vs_inflight) sess->md_vs_resolve();   // memdec

    if ((extra->flags & GGML_HEXAGON_TENSOR_REPACK) == 0) {
        for (size_t i = 0; i < n_copies; i++) {
            memcpy((uint8_t *) tensor->data + offset + i * stride_tensor, (const uint8_t *) data + i * stride_data, size);
        }
        return;
    }

    if (extra->shadow_buf.size() < ggml_nbytes(tensor)) {
        extra->shadow_buf.resize(ggml_nbytes(tensor));
    }
    for (size_t i = 0; i < n_copies; i++) {
        memcpy(extra->shadow_buf.data() + offset + i * stride_tensor, (const uint8_t *) data + i * stride_data, size);
    }
    extra->shadow_size += n_copies * size;

    if (extra->shadow_size >= ggml_nbytes(tensor)) {
        repack_tensor_tiled(tensor, extra->shadow_buf.data(), extra->shadow_buf.size());
        md_host_clean(tensor->data, ggml_nbytes(tensor));
        extra->shadow_buf.clear();
        extra->shadow_buf.shrink_to_fit();
        extra->shadow_size = 0;
    }
}

static void ggml_backend_hexagon_buffer_get_tensor_2d(ggml_backend_buffer_t buffer,
                                                      const ggml_tensor *   tensor,
                                                      void *                data,
                                                      size_t                offset,
                                                      size_t                size,
                                                      size_t                n_copies,
                                                      size_t                stride_tensor,
                                                      size_t                stride_data) {
    auto extra = (ggml_hexagon_tensor_extra *)  tensor->extra;
    auto sbuf  = (ggml_hexagon_shared_buffer *) buffer->context;
    auto sess  = sbuf->sess;

    HEX_VERBOSE("ggml-hex: %s get-tensor-2d %s : data %p offset %zu size %zu n_copies %zu stride_tensor %zu stride_data %zu usage %d\n",
                sess->c_name(), tensor->name, data, offset, size, n_copies, stride_tensor, stride_data, (int) buffer->usage);
    if (sess->md_vs_inflight) sess->md_vs_resolve();   // memdec
    md_rs_host_access(sess, buffer);   // memdec Q35IDLE (RSPP)

    if ((extra->flags & GGML_HEXAGON_TENSOR_REPACK) == 0) {
        for (size_t i = 0; i < n_copies; i++) {
            memcpy((uint8_t *)data + i * stride_data, (const uint8_t *)tensor->data + offset + i * stride_tensor, size);
        }
        return;
    }

    size_t temp_size      = n_copies > 0 ? (n_copies - 1) * stride_tensor + size : 0;
    size_t slice_size     = tensor->ne[1] * ggml_row_size(tensor->type, tensor->ne[0]);
    size_t slice_offset   = offset % slice_size;
    size_t row_size_bytes = ggml_row_size(tensor->type, tensor->ne[0]);

    GGML_ASSERT((slice_offset % row_size_bytes) == 0 && "offset must be aligned to row boundary");
    GGML_ASSERT((temp_size % row_size_bytes)    == 0 && "temp_size must be a multiple of row size");
    GGML_ASSERT((slice_offset / row_size_bytes) % 32 == 0 && "offset must be aligned to tile size (32 rows)");
    GGML_ASSERT((offset + temp_size) <= ggml_nbytes(tensor));

    std::vector<uint8_t> temp_buf(temp_size);

    switch (tensor->type) {
        case GGML_TYPE_Q4_0:
            repack_tiled_q4_0(temp_buf.data(), tensor, offset, temp_size);
            break;

        case GGML_TYPE_Q4_1:
            repack_tiled_q4_1(temp_buf.data(), tensor, offset, temp_size);
            break;

        case GGML_TYPE_Q4_K:
            repack_tiled_q4_K(temp_buf.data(), tensor, offset, temp_size);
            break;

        case GGML_TYPE_Q5_K:
            repack_tiled_q5_K(temp_buf.data(), tensor, offset, temp_size);
            break;

        case GGML_TYPE_Q8_0:
            repack_tiled_q8_0(temp_buf.data(), tensor, offset, temp_size);
            break;

        case GGML_TYPE_IQ4_NL:
            repack_tiled_q4_0(temp_buf.data(), tensor, offset, temp_size);
            break;

        case GGML_TYPE_MXFP4:
            repack_tiled_mxfp4(temp_buf.data(), tensor, offset, temp_size);
            break;

        case GGML_TYPE_Q6_K:
            repack_tiled_q6_K(temp_buf.data(), tensor, offset, temp_size);
            break;

        case GGML_TYPE_Q3_K:
            repack_tiled_q3_K(temp_buf.data(), tensor, offset, temp_size);
            break;

        case GGML_TYPE_Q2_K:
            repack_tiled_q2_K(temp_buf.data(), tensor, offset, temp_size);
            break;

        default:
            memcpy(temp_buf.data(), (const uint8_t *) tensor->data + offset, temp_size);
            break;
    }

    for (size_t i = 0; i < n_copies; i++) {
        memcpy((uint8_t *) data + i * stride_data, temp_buf.data() + i * stride_tensor, size);
    }
}

static void ggml_backend_hexagon_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    auto sbuf = (ggml_hexagon_shared_buffer *) buffer->context;
    auto sess = sbuf->sess;
    HEX_VERBOSE("ggml-hex: %s clear-buff base %p size %zu\n", sess->c_name(), (void *) sbuf->base(), sbuf->size());
    if (sess->md_vs_inflight) sess->md_vs_resolve();   // memdec
    if (sess->md_rs_bufs.count(buffer)) sess->md_rs_par = 0;   // memdec Q35IDLE (RSPP): the cleared cache buffer is the state now
    memset(sbuf->base(), value, sbuf->size());
    md_host_clean(sbuf->base(), sbuf->size());   // 1.3
}

static void md_dump_buffer(ggml_hexagon_shared_buffer * sbuf) {
    if (sbuf->sess->md_vs_inflight) sbuf->sess->md_vs_resolve();   // the last speculative step (if any) is resolved before the dump
    uint8_t * lo = (uint8_t *) sbuf->base(); uint8_t * hi = lo + sbuf->size(); bool any = false;
    for (auto & r : md_dump_recs) {
        if (r.done || r.ptr < lo || r.ptr + r.n > hi) continue;
        for (uint8_t * a = (uint8_t *) ((uintptr_t) r.ptr & ~(uintptr_t) 63); a < r.ptr + r.n; a += 64) asm volatile("dc civac, %0" :: "r"(a) : "memory");   // no stale host line of what the DSP wrote
        asm volatile("dsb sy" ::: "memory");
        const std::string path = md_dump_dir + "/" + r.name + ".bin";
        if (FILE * f = fopen(path.c_str(), "wb")) { fwrite(r.ptr, 1, r.n, f); fclose(f); }
        const std::string mp = md_dump_dir + "/manifest.txt";
        if (FILE * f = fopen(mp.c_str(), "ab")) {
            fprintf(f, "%s type %d ne %lld %lld %lld %lld nb %zu %zu %zu %zu bytes %zu\n", r.name.c_str(), r.type, (long long) r.ne[0], (long long) r.ne[1], (long long) r.ne[2], (long long) r.ne[3],
                    r.nb[0], r.nb[1], r.nb[2], r.nb[3], r.n); fclose(f);
        }
        r.done = true; any = true;
    }
    if (any) GGML_LOG_INFO("ggml-hex: mddumpend: wrote the cache tensors of a buffer to %s\n", md_dump_dir.c_str());
}

static ggml_backend_buffer_i ggml_backend_hexagon_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_hexagon_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_hexagon_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_hexagon_buffer_init_tensor,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ ggml_backend_hexagon_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_hexagon_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_hexagon_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_hexagon_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_hexagon_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_hexagon_buffer_clear,
    /* .reset           = */ NULL,
};

// ** backend buffer type

static void ggml_backend_hexagon_host_buffer_set_tensor(ggml_backend_buffer_t buffer,
                                                        ggml_tensor *         tensor,
                                                        const void *          data,
                                                        size_t                offset,
                                                        size_t                size) {
    memcpy((char *) tensor->data + offset, data, size);
    GGML_UNUSED(buffer);
}

static void ggml_backend_hexagon_host_buffer_get_tensor(ggml_backend_buffer_t buffer,
                                                        const ggml_tensor *   tensor,
                                                        void *                data,
                                                        size_t                offset,
                                                        size_t                size) {
    memcpy(data, (const char *) tensor->data + offset, size);
    GGML_UNUSED(buffer);
}

static ggml_backend_buffer_i ggml_backend_hexagon_host_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_hexagon_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_hexagon_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_hexagon_buffer_init_tensor,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ ggml_backend_hexagon_host_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_hexagon_host_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_hexagon_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_hexagon_buffer_clear,
    /* .reset           = */ NULL,
};

// ** backend buffer type

static const char * ggml_backend_hexagon_buffer_type_name(ggml_backend_buffer_type_t buffer_type) {
    return static_cast<ggml_backend_hexagon_buffer_type_context *>(buffer_type->context)->name.c_str();
}

static ggml_backend_buffer_t ggml_backend_hexagon_buffer_type_alloc_buffer(
            ggml_backend_buffer_type_t buffer_type, size_t size) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_buffer_type_context *>(buffer_type->context)->dev_ctx;
    auto sess    = dev_ctx->session();
    if (sess && sess->max_vmem && size > sess->max_vmem) {
        GGML_LOG_ERROR("ggml-hex: %s buffer size %zu exceeds max_vmem %zu\n",
                       dev_ctx->c_name(), size, sess->max_vmem);
        return nullptr;
    }
    try {
        ggml_hexagon_shared_buffer * sbuf = new ggml_hexagon_shared_buffer(sess, size, false);
        return ggml_backend_buffer_init(buffer_type, ggml_backend_hexagon_buffer_interface, sbuf, size);
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s failed to allocate device buffer context: %s\n", dev_ctx->c_name(), exc.what());
        return nullptr;
    }
}

static ggml_backend_buffer_t ggml_backend_hexagon_host_buffer_type_alloc_buffer(
            ggml_backend_buffer_type_t buffer_type, size_t size) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_buffer_type_context *>(buffer_type->context)->dev_ctx;
    auto sess    = dev_ctx->session();
    if (sess && sess->max_vmem && size > sess->max_vmem) {
        GGML_LOG_ERROR("ggml-hex: %s host buffer size %zu exceeds max_vmem %zu\n",
                       dev_ctx->c_name(), size, sess->max_vmem);
        return nullptr;
    }
    try {
        ggml_hexagon_shared_buffer * sbuf = new ggml_hexagon_shared_buffer(sess, size, false);
        return ggml_backend_buffer_init(buffer_type, ggml_backend_hexagon_host_buffer_interface, sbuf, size);
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s failed to allocate host buffer context: %s\n", dev_ctx->c_name(), exc.what());
        return nullptr;
    }
}

static size_t ggml_backend_hexagon_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;  // HVX alignment
    GGML_UNUSED(buft);
}

static size_t ggml_backend_hexagon_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const struct ggml_tensor * t) {
    if (ggml_hexagon_is_repack_type(t->type)) {
        int64_t ne0 = hex_round_up(t->ne[0], 32);
        int64_t ne1 = hex_round_up(t->ne[1], 32);
        int64_t ne2 = t->ne[2];
        int64_t ne3 = t->ne[3];
        return ggml_hexagon_tiled_row_size(t->type, ne0) * ne1 * ne2 * ne3;
    }
    return ggml_nbytes(t);

    GGML_UNUSED(buft);
}

static size_t parse_size(const char * str, size_t default_unit = 1024 * 1024) {
    if (!str || str[0] == '\0') {
        return 0;
    }
    char * end = NULL;
    double val = strtod(str, &end);
    if (val < 0) {
        return 0;
    }
    if (end && *end) {
        while (*end == ' ') end++;
        if (*end == 'k' || *end == 'K') {
            return (size_t) (val * 1024);
        } else if (*end == 'm' || *end == 'M') {
            return (size_t) (val * 1024 * 1024);
        } else if (*end == 'g' || *end == 'G') {
            return (size_t) (val * 1024 * 1024 * 1024);
        }
    }
    return (size_t) (val * default_unit);
}

static size_t ggml_backend_hexagon_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    return opt_mbuf_dyn;
    GGML_UNUSED(buft);
}

static bool ggml_backend_hexagon_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return false;
    GGML_UNUSED(buft);
}

static bool ggml_backend_hexagon_host_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return true;
    GGML_UNUSED(buft);
}

struct ggml_backend_hexagon_alloc_buffer_n_plan_item {
    size_t size;
    int    first;
    int    last;
};

using ggml_backend_hexagon_alloc_buffer_n_plan_t = std::vector<ggml_backend_hexagon_alloc_buffer_n_plan_item>;

static const char * ggml_hexagon_kv_layer_suffix(const struct ggml_tensor * t) {
    if (strncmp(t->name, "cache_", 6) != 0) {
        return NULL;
    }
    const char * p = strstr(t->name, "_l");
    if (!p || !isdigit((unsigned char)p[2])) {
        return NULL;
    }
    return p;
}

struct ggml_backend_hexagon_alloc_unit {
    size_t size;
    int    first;
    int    last;
    int    layer;   // memdec MDBUFLAYER: transformer block index of a weight unit ("blk.N."), -1 = other tensors
};

// memdec MDBUFLAYER=1 (GGML_HEXAGON_MDBUFLAYER): the static weight buffers are cut at transformer-block boundaries only (all tensors of a block stay in one
// buffer) and the non-block tensors (output_norm / output) get their own buffer. A decode graph then needs the buffers of whole layers per op batch: with the
// per-batch VA budget the 8B step runs as 2 batches instead of 4 (the default 1 GiB cut straddles a layer and produces a 7-op batch).
static int md_buflayer_enabled() { static const int v = [] { const char * e = getenv("GGML_HEXAGON_MDBUFLAYER"); return e ? atoi(e) : 0; }(); return v; }
static int md_blk_index(const struct ggml_tensor * t) {
    if (strncmp(t->name, "blk.", 4) != 0 || !isdigit((unsigned char) t->name[4])) return -1;
    return atoi(t->name + 4);
}

static ggml_backend_hexagon_alloc_buffer_n_plan_t ggml_backend_hexagon_alloc_buffer_n_plan(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    ggml_backend_hexagon_alloc_buffer_n_plan_t plan;

    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    const size_t max_size  = opt_mbuf_static > 0 ? opt_mbuf_static : SIZE_MAX;

    std::vector<ggml_backend_hexagon_alloc_unit> units;

    int i = 0;
    while (i < n_tensors) {
        struct ggml_tensor * t = tensors[i];
        size_t unit_size = 0;
        int unit_first = i;
        int unit_last = i + 1;

        if (t->data == NULL && t->view_src == NULL) {
            unit_size += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), alignment);
        }

        const char * layer_suffix = ggml_hexagon_kv_layer_suffix(t);
        const int blk = md_buflayer_enabled() ? md_blk_index(t) : -1;

        while (unit_last < n_tensors) {
            struct ggml_tensor * next = tensors[unit_last];

            if (next->view_src != NULL) {
                unit_last++;
                continue;
            }

            if (blk >= 0 && md_blk_index(next) == blk) {   // MDBUFLAYER: all tensors of one block form one unit
                if (next->data == NULL) {
                    unit_size += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, next), alignment);
                }
                unit_last++;
                continue;
            }

            if (layer_suffix != NULL) {
                const char * next_suffix = ggml_hexagon_kv_layer_suffix(next);
                if (next_suffix != NULL && strcmp(layer_suffix, next_suffix) == 0) {
                    if (next->data == NULL) {
                        unit_size += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, next), alignment);
                    }
                    unit_last++;
                    continue;
                }
            }

            break;
        }

        units.push_back({ unit_size, unit_first, unit_last, blk });
        i = unit_last;
    }

    size_t cur_buf_size  = 0;
    int    cur_buf_first = 0;
    int    cur_layer_prev = -1;

    for (const auto & unit : units) {
        if (unit.size == 0) {
            continue;
        }

        const bool glob_change = md_buflayer_enabled() && cur_buf_size > 0 && ((unit.layer < 0) != (cur_layer_prev < 0));   // MDBUFLAYER: block tensors never share a buffer with the others
        if (cur_buf_size > 0 && ((cur_buf_size + unit.size) > max_size || glob_change)) {
            plan.push_back({ cur_buf_size, cur_buf_first, unit.first });
            cur_buf_size  = 0;
            cur_buf_first = unit.first;
        }

        cur_buf_size += unit.size;
        cur_layer_prev = unit.layer;
    }

    if (cur_buf_size > 0) {
        plan.push_back({ cur_buf_size, cur_buf_first, n_tensors });
    }
    if (opt_md_alog) {   // Q4B: static buffer split (max size = opt_mbuf_static): tensor range of every buffer
        for (size_t k = 0; k < plan.size(); k++) {
            const int a = plan[k].first, z = plan[k].last - 1;
            GGML_LOG_INFO("ggml-hex: memdec-bufplan buffer %zu of %zu size %.2f MiB tensors %d..%d first %s last %s\n", k, plan.size(),
                          plan[k].size / 1048576.0, a, z, a < n_tensors ? tensors[a]->name : "-", z >= 0 && z < n_tensors ? tensors[z]->name : "-");
        }
    }

    return plan;
}

static ggml_backend_buffer_t ggml_backend_hexagon_buffer_type_alloc_buffer_n(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_hexagon_alloc_buffer_n_plan_t plan = ggml_backend_hexagon_alloc_buffer_n_plan(buft, tensors, n_tensors);

    std::vector<ggml_backend_buffer_t> buffers;
    buffers.reserve(plan.size());

    for (const auto & item : plan) {
        ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, item.size);
        if (buffer == NULL) {
            GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(buft), item.size);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            return NULL;
        }

        struct ggml_tallocr tallocr = ggml_tallocr_new(buffer);

        struct ggml_tensor * t_failed = NULL;
        for (int j = item.first; j < item.last; j++) {
            struct ggml_tensor * t = tensors[j];
            if (t->data == NULL) {
                if (t->view_src == NULL) {
                    if (ggml_tallocr_alloc(&tallocr, t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                } else if (t->buffer == NULL) {
                    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                }
            } else {
                if (t->view_src != NULL && t->buffer == NULL) {
                    if (ggml_backend_view_init(t) != GGML_STATUS_SUCCESS) {
                        t_failed = t;
                        break;
                    }
                }
            }
        }
        if (t_failed != NULL) {
            GGML_LOG_ERROR("%s: failed to initialize tensor %s\n", __func__, t_failed->name);
            for (ggml_backend_buffer_t b : buffers) {
                ggml_backend_buffer_free(b);
            }
            ggml_backend_buffer_free(buffer);
            return NULL;
        }

        buffers.push_back(buffer);
    }

    if (buffers.empty()) {
        return NULL;
    }

    if (buffers.size() == 1) {
        return buffers[0];
    }

    return ggml_backend_multi_buffer_alloc_buffer(buffers.data(), buffers.size());
}

static size_t ggml_backend_hexagon_buffer_type_get_alloc_size_n(
        ggml_backend_buffer_type_t buft, struct ggml_tensor ** tensors, int n_tensors) {
    const ggml_backend_hexagon_alloc_buffer_n_plan_t plan = ggml_backend_hexagon_alloc_buffer_n_plan(buft, tensors, n_tensors);

    size_t total = 0;
    for (const auto & item : plan) {
        total += item.size;
    }
    return total;
}

static ggml_backend_buffer_type_i ggml_backend_hexagon_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_hexagon_buffer_type_name,
    /* .alloc_buffer        = */ ggml_backend_hexagon_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ ggml_backend_hexagon_buffer_type_alloc_buffer_n,
    /* .get_alignment       = */ ggml_backend_hexagon_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_hexagon_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_hexagon_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ ggml_backend_hexagon_buffer_type_get_alloc_size_n,
    /* .is_host             = */ ggml_backend_hexagon_buffer_type_is_host,
};

static ggml_backend_buffer_type_i ggml_backend_hexagon_host_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_hexagon_buffer_type_name,
    /* .alloc_buffer        = */ ggml_backend_hexagon_host_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ ggml_backend_hexagon_buffer_type_alloc_buffer_n,
    /* .get_alignment       = */ ggml_backend_hexagon_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_hexagon_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_hexagon_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ ggml_backend_hexagon_buffer_type_get_alloc_size_n,
    /* .is_host             = */ ggml_backend_hexagon_host_buffer_type_is_host,
};

ggml_backend_hexagon_device_context::ggml_backend_hexagon_device_context(int dev_id, const ggml_hexagon_device_config & config, ggml_backend_dev_t dev)
    : dev_id(dev_id), config(config), dev(dev) {
    buffer_type.device  = dev;
    buffer_type.iface   = ggml_backend_hexagon_buffer_type_interface;
    buffer_type.context = new ggml_backend_hexagon_buffer_type_context(config.name, this);

    host_buffer_type.device  = dev;
    host_buffer_type.iface   = ggml_backend_hexagon_host_buffer_type_interface;
    host_buffer_type.context = new ggml_backend_hexagon_buffer_type_context(config.name + "-HOST", this);

    fence_buffer_type.device  = dev;
    fence_buffer_type.iface   = ggml_backend_hexagon_buffer_type_interface;
    fence_buffer_type.context = new ggml_backend_hexagon_buffer_type_context(config.name + "-FENCE", this);
}

ggml_backend_hexagon_device_context::~ggml_backend_hexagon_device_context() {
    delete static_cast<ggml_backend_hexagon_buffer_type_context *>(buffer_type.context);
    delete static_cast<ggml_backend_hexagon_buffer_type_context *>(host_buffer_type.context);
    delete static_cast<ggml_backend_hexagon_buffer_type_context *>(fence_buffer_type.context);
}

static bool ggml_backend_buffer_is_hexagon(const struct ggml_backend_buffer * b) {
    return b->buft->iface.get_alignment == ggml_backend_hexagon_buffer_type_get_alignment;
}

struct ggml_hexagon_opbatch {
    ggml_hexagon_session*            sess;

    std::vector<htp_opnode>          ops;       // htp_opnode of ops

    std::vector<htp_buf_desc>        h_bufs;    // htp buffer descriptors
    std::vector<htp_tensor>          h_tens;    // htp tensor descriptors
    std::vector<htp_op_desc>         h_ops;     // htp op descriptors

    std::unordered_map<int, int>                b_map; // buffer fd   to index
    std::unordered_map<const ggml_tensor*, int> t_map; // tensor ptr  to index
    std::unordered_multimap<void*, int>         d_map; // tensor data to index

    unsigned int n_bufs;     // num buffers in the batch
    unsigned int n_tens;     // num tensors ...
    unsigned int n_ops;      // num ops ...
    size_t       b_vmem;     // sum of non-extended buffer sizes

    unsigned int n_bufs_max;
    unsigned int n_tens_max;
    unsigned int n_ops_max;
    size_t       b_vmem_max;

    bool         md_restored = false; // memdec: contents restored from a saved batch (maps not valid)
    size_t       md_pf       = 0;     // memdec: VTCM reserve of this batch (0 = PF_VTCM)
    uint32_t     md_gen      = 0;     // memdec: id of the saved batch this batch is (restored) or becomes (saved), 0 = none
    uint32_t     md_rs       = 0;     // memdec Q35IDLE (RSPP): recurrent-state parity of this batch (request md_idle_rsv)
    bool         md_multi    = false; // some MUL_MAT of the batch has more than one activation row: not a decode step (batch kind, request md_ring_rsv bit 0 = decode)
    bool         md_kvw      = false; // (kv_tiled): some op of the batch writes the KV cache buffer (SET_ROWS / CPY into it)

    void reset() {
        md_gen = 0;
        md_multi = false;
        md_kvw = false;
        md_pf  = 0;
        n_bufs = 0;
        n_tens = 0;
        n_ops  = 0;
        b_vmem = 0;

        b_map.clear();
        t_map.clear();
        d_map.clear();
        ops.resize(n_ops_max);
    }

    ggml_hexagon_opbatch(ggml_hexagon_session *sess, size_t batch_size, size_t max_vmem) {
        this->sess = sess;

        n_bufs_max = HTP_OP_MAX_BUFS;
        n_ops_max  = batch_size;
        n_tens_max = std::min<size_t>(n_ops_max + n_ops_max * HTP_OP_MAX_INPUTS, HTP_OP_MAX_TENSORS);

        b_vmem_max = max_vmem;

        ops.resize(n_ops_max);

        h_bufs.resize(n_bufs_max);
        h_tens.resize(n_tens_max);
        h_ops.resize(n_ops_max);

        b_map.reserve(n_bufs_max);
        t_map.reserve(n_tens_max);
        d_map.reserve(n_tens_max);

        GGML_LOG_INFO("ggml-hex: %s op batching: n-bufs %u n-tensors %u n-ops %u vmem %zu\n",
                sess->c_name(), n_bufs_max, n_tens_max, n_ops_max, b_vmem_max);

        reset();
    }

    bool empty() const { return n_ops == 0; }

    // add buffer and return its index
    int add_buffer(ggml_hexagon_shared_buffer * sbuf) {
        // Lookup by fd
        auto it = b_map.find(sbuf->fd());
        if (it != b_map.end()) { return it->second; }

        // Add new buffer to the batch
        GGML_ASSERT(n_bufs < HTP_OP_MAX_BUFS);
        int bi = n_bufs++;

        b_map.insert({sbuf->fd(), bi});

        htp_buf_desc &b = h_bufs[bi];
        b.base  = (uint64_t) sbuf->base();
        b.fd    = sbuf->fd();
        b.size  = sbuf->size();
        b.flags = sbuf->extended ? HTP_BUF_EXTENDED : 0;

        if (!sbuf->extended) {
            b_vmem += b.size;
        }

        HEX_VERBOSE("ggml-hex: %s add-buffer #%u : fd %d base %p size %zu : vmem %zu\n", sess->c_name(), bi, b.fd, (void*) sbuf->base(), (size_t) b.size, b_vmem);

        return bi;
    }

    bool same_shape(const htp_tensor * h, const ggml_tensor * t) const {
        auto extra = (ggml_hexagon_tensor_extra *) t->extra;

        int64_t ne0 = t->ne[0];
        int64_t ne1 = t->ne[1];
        const bool is_repack = (extra->flags & GGML_HEXAGON_TENSOR_REPACK) != 0;
        if (is_repack) {
            ne0 = hex_round_up(ne0, 32);
            ne1 = hex_round_up(ne1, 32);
        }
        int64_t nb1 = is_repack ? (int64_t) ggml_hexagon_tiled_row_size(t->type, ne0) : t->nb[1];
        int64_t nb2 = is_repack ? nb1 * ne1      : t->nb[2];
        int64_t nb3 = is_repack ? nb2 * t->ne[2] : t->nb[3];

        return (h->type == t->type) &&
               (h->ne[0] == ne0) && (h->ne[1] == ne1) && (h->ne[2] == t->ne[2]) && (h->ne[3] == t->ne[3]) &&
               (h->nb[0] == t->nb[0]) && (h->nb[1] == nb1) && (h->nb[2] == nb2) && (h->nb[3] == nb3);
    }

    // add tensor and return its index
    int add_tensor(const ggml_tensor * t) {
        auto extra = (ggml_hexagon_tensor_extra *) t->extra;
        auto sbuf  = static_cast<ggml_hexagon_shared_buffer *>(t->buffer->context);

        // First lookup by tensor data
        auto range = d_map.equal_range(t->data);
        for (auto it = range.first; it != range.second; ++it) {
            htp_tensor * h = &h_tens[it->second];
            if (same_shape(h, t)) { return it->second; }
        }

        // Lookup by tensor ptr
        auto it = t_map.find(t);
        if (it != t_map.end()) { return it->second; }

        // Add new tensor to the batch
        int ti = n_tens++;
        GGML_ASSERT(n_tens <= n_tens_max);

        t_map.insert({t,       ti});
        d_map.insert({t->data, ti});

        uint64_t t_offset = (uint8_t *) t->data - sbuf->base();
        size_t   t_size   = ggml_nbytes(t);

        htp_tensor &h = h_tens[ti];
        h.bi    = add_buffer(sbuf);
        h.ti    = ti;
        h.data  = t_offset;
        h.type  = t->type;

        const bool is_repack = (extra->flags & GGML_HEXAGON_TENSOR_REPACK) != 0;
        if (is_repack) {
            h.ne[0] = hex_round_up(t->ne[0], 32);
            h.ne[1] = hex_round_up(t->ne[1], 32);
            h.ne[2] = t->ne[2];
            h.ne[3] = t->ne[3];

            h.nb[0] = t->nb[0];
            h.nb[1] = ggml_hexagon_tiled_row_size(t->type, h.ne[0]);
            h.nb[2] = h.nb[1] * h.ne[1];
            h.nb[3] = h.nb[2] * h.ne[2];
            h.size  = h.nb[3] * h.ne[3];
            t_size  = h.size;
        } else {
            h.size  = t_size;
            h.ne[0] = t->ne[0]; h.ne[1] = t->ne[1]; h.ne[2] = t->ne[2]; h.ne[3] = t->ne[3];
            h.nb[0] = t->nb[0]; h.nb[1] = t->nb[1]; h.nb[2] = t->nb[2]; h.nb[3] = t->nb[3];
        }

        h.flags = 0;
        if ((extra->flags & GGML_HEXAGON_TENSOR_WEIGHT) != 0) {
            h.flags |= HTP_TENSOR_WEIGHT;
        }
        if ((extra->flags & GGML_HEXAGON_TENSOR_REPACK) != 0) {
            h.flags |= HTP_TENSOR_REPACK;
        }
        if ((extra->flags & GGML_HEXAGON_TENSOR_FENCE) != 0) {
            h.flags |= HTP_TENSOR_FENCE;
        }
        if ((extra->flags & GGML_HEXAGON_TENSOR_MDSPLIT) != 0) {
            h.flags |= HTP_TENSOR_MD_SPLIT;   // memdec
        }
        if ((opt_md_flags2 & HTP_MD2_SPEC) || (opt_md_tail2 & HTP_T2_L2KEEP)) {   // plan step.l2_keep: the DSP keeps L2 across continued steps and invalidates only the flagged inputs; the arena manifests record the flags
            // memdec: host-written graph inputs / host-read outputs (speculation inputs and the write/read guard)
            // inputs: graph inputs, or the scheduler's copies of other backends' tensors (leafs in a compute buffer,
            // flagged INPUT only with pipeline parallelism)
            const bool leaf_in = t->op == GGML_OP_NONE && t->view_src == nullptr && t->buffer &&
                                 ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE;
            if ((t->flags & GGML_TENSOR_FLAG_INPUT) || leaf_in) h.flags |= HTP_TENSOR_MD_IN;
            else if (t->flags & GGML_TENSOR_FLAG_OUTPUT) h.flags |= HTP_TENSOR_MD_OUT;
            static int md_dbg_n = 0;
            if ((opt_md_flags2 & HTP_MD2_SPECDBG) && (h.flags & (HTP_TENSOR_MD_IN | HTP_TENSOR_MD_OUT)) && md_dbg_n < 400) {
                md_dbg_n++;
                GGML_LOG_INFO("ggml-hex: memdec-spec tensor %s flags 0x%x type %d ne %lld:%lld data %p\n", t->name, t->flags, (int) t->type,
                              (long long) t->ne[0], (long long) t->ne[1], t->data);
            }
        }

        HEX_VERBOSE("ggml-hex: %s add-tensor #%u %s : bi %d data %p offset %zu size %zu flags 0x%x : %zu:%zu:%zu:%zu\n", sess->c_name(),
                ti, t->name, h.bi, (void*) t->data, (size_t) t_offset, t_size, h.flags,
                (size_t) h.ne[0], (size_t) h.ne[1], (size_t) h.ne[2], (size_t) h.ne[3]);

        return ti;
    }

    bool fit_op(const htp_opnode & node) const {
        if (n_ops >= n_ops_max) return false;

        // check how much extras we will need
        size_t extra_bufs = 0;
        size_t extra_vmem = 0;
        size_t extra_tens = 0;

        int seen_bufs[HTP_OP_MAX_BUFS];
        int n_seen_bufs = 0;

        auto fit_tensor = [&](const ggml_tensor *t) {
            if (!t) return;
            if (!t_map.count(t)) {
                extra_tens++;

                auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(t->buffer->context);
                int fd = sbuf->fd();
                if (!b_map.count(fd)) {
                    for (int i = 0; i < n_seen_bufs; i++) {
                        if (seen_bufs[i] == fd) return;
                    }
                    if (n_seen_bufs < HTP_OP_MAX_BUFS) {
                        seen_bufs[n_seen_bufs++] = fd;
                    }
                    if (!sbuf->extended) {
                        extra_vmem += sbuf->size();
                    }
                    extra_bufs += 1;
                }
            }
        };

        for (const auto * src : node.get_inputs()) {
            fit_tensor(src);
        }
        for (const auto * output : node.get_outputs()) {
            fit_tensor(output);
        }

        if ((extra_bufs + n_bufs) > n_bufs_max) return false;
        if ((extra_tens + n_tens) > n_tens_max) return false;
        if ((extra_vmem + b_vmem) > b_vmem_max) return false;

        return true;
    }

    // (plan qwen35.kv_tiled): the KV cache buffer is the one every FLASH_ATTN_EXT reads (K and V in the same buffer); its shadow (same size
    // same buffer type, so DSP-mapped like the cache) holds each 64-position block of each layer's K / V in the HMX tile layout at the block's own
    // byte range. An op that writes the cache outside a decode step bumps the epoch at flush (the DSP rebuilds the layers of a newer epoch).
    void md_kvt_note(const ggml_tensor * t) {
        if (t->op == GGML_OP_FLASH_ATTN_EXT && t->src[1] && t->src[2]) {
            ggml_backend_buffer_t B = t->src[1]->buffer;
            if (!B || t->src[2]->buffer != B) GGML_ABORT("memdec-kvt: K and V of %s are not in one buffer (qwen35.kv_tiled needs the KV cache in one HTP buffer)", t->name);
            if (!md_kvt_cache) {
                if (ggml_backend_buffer_get_size(B) != opt_md_kvt)
                    GGML_ABORT("memdec-kvt: KV cache buffer of %zu bytes, the plan declares resources.kv_shadow_bytes %u (devrun validate computes it per model x n_kv)", ggml_backend_buffer_get_size(B), opt_md_kvt);
                md_kvt_mirror = ggml_backend_buft_alloc_buffer(ggml_backend_buffer_get_type(B), ggml_backend_buffer_get_size(B));
                if (!md_kvt_mirror) GGML_ABORT("memdec-kvt: shadow buffer of %zu bytes not allocated", ggml_backend_buffer_get_size(B));
                md_kvt_cache = B;
                GGML_LOG_INFO("ggml-hex: %s memdec-kvt: tile-layout shadow of %zu bytes for the KV cache\n", sess->c_name(), ggml_backend_buffer_get_size(B));
            } else if (B != md_kvt_cache) {
                GGML_ABORT("memdec-kvt: %s reads K / V from a second buffer (one KV cache buffer only)", t->name);
            }
        }
        if ((opt_md_tail2 & (HTP_T2_FAKTS | HTP_T2_FAKTSV)) && md_kvt_cache && t->op != GGML_OP_SET_ROWS &&
            (t->buffer == md_kvt_cache || (t->view_src && t->view_src->buffer == md_kvt_cache)))   // plan stream.kv_tiled keeps the shadow by SET_ROWS rows + rebuilds after prefill only
            GGML_ABORT("memdec-kvt: %s (%s) writes the KV cache: context shift / sequence copy are not supported with plan stream.kv_tiled (the tile shadow would go stale)", t->name, ggml_op_name(t->op));
        if (md_kvt_cache && (t->op == GGML_OP_SET_ROWS || t->op == GGML_OP_CPY) && t->buffer == md_kvt_cache) md_kvw = true;
        if (md_kvt_cache && t->view_src && t->view_src->buffer == md_kvt_cache && (t->op == GGML_OP_SET_ROWS || t->op == GGML_OP_CPY)) md_kvw = true;
    }

    // assumes that fit_op() was called first and returned true
    void add_op(const htp_opnode & node) {
        // Add new op

        unsigned int n = n_ops++;
        GGML_ASSERT(n_ops <= n_ops_max);
        if (node.node->op == GGML_OP_MUL_MAT && node.node->src[1] && node.node->src[1]->ne[1] != 1) md_multi = true;
        if (opt_md_kvt) md_kvt_note(node.node);   // (kv_tiled)

        ops[n] = node;

        htp_op_desc &o = h_ops[n];
        memcpy(o.params,        node.node->op_params, sizeof(node.node->op_params));
        memcpy(o.kernel_params, node.kernel_params,   sizeof(o.kernel_params));
        o.opcode = node.opcode;
        o.flags  = 0;

        ggml_hexagon_dump_op_exec(sess->c_name(), ops[n], o.flags);

        auto inputs = node.get_inputs();
        for (unsigned int i=0; i < HTP_OP_MAX_INPUTS; i++) {
            o.src[i] = (i < inputs.size() && inputs[i])   ? add_tensor(inputs[i]) : 0xffff;
        }

        auto outputs = node.get_outputs();
        for (unsigned int i=0; i < HTP_OP_MAX_OUTPUTS; i++) {
            o.dst[i] = (i < outputs.size() && outputs[i]) ? add_tensor(outputs[i]) : 0xffff;
        }
    }

    void sort_buffers() {
        if (n_bufs <= 1) return;

        std::vector<int> order(n_bufs);
        for (unsigned int i = 0; i < n_bufs; i++) { order[i] = (int) i; }

        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return h_bufs[a].size > h_bufs[b].size;
        });

        bool already_sorted = true;
        for (unsigned int i = 0; i < n_bufs; i++) {
            if (order[i] != (int) i) {
                already_sorted = false;
                break;
            }
        }
        if (already_sorted) return;

        std::vector<uint16_t> remap(n_bufs);
        std::vector<htp_buf_desc> sorted_bufs(n_bufs);
        for (unsigned int new_bi = 0; new_bi < n_bufs; new_bi++) {
            int old_bi = order[new_bi];
            remap[old_bi] = (uint16_t) new_bi;
            sorted_bufs[new_bi] = h_bufs[old_bi];
        }

        for (unsigned int i = 0; i < n_bufs; i++) {
            h_bufs[i] = sorted_bufs[i];
        }

        for (unsigned int i = 0; i < n_tens; i++) {
            h_tens[i].bi = remap[h_tens[i].bi];
        }
    }

    // memdec: mark foldable pairs of consecutive ops (op k-1 MD_SKIP, op k MD_PRE*). The intermediate tensor
    // (dst of op k-1) must have exactly as many graph uses as op k reads it (no other consumer, not an output,
    // not a view), because the DSP does not write it when the pair is folded. Idempotent.
    void md_fuse_pass() {
        if (!opt_md_fuse || md_restored) return;
        for (unsigned int k = 0; k < n_ops; k++) {
            h_ops[k].flags &= ~HTP_OPFLAGS_MD_MASK;
        }
        auto refs = [](const htp_opnode & n, const ggml_tensor * t) {
            int c = 0;
            auto count = [&](const ggml_tensor * nd) {
                if (!nd) return;
                for (int i = 0; i < GGML_MAX_SRC; i++) c += (nd->src[i] == t);
            };
            count(n.node);
            for (auto * f : n.fused) count(f);
            return c;
        };
        auto uses_ok = [](const ggml_tensor * t, int n) {
            if (!t || !t->extra || n <= 0) return false;
            const auto * e = (const ggml_hexagon_tensor_extra *) t->extra;
            return e->md_uses == (uint32_t) n && !t->view_src && !(t->flags & GGML_TENSOR_FLAG_OUTPUT);
        };
        auto one_row = [](const ggml_tensor * t) { return t && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1; };
        for (unsigned int k = 1; k < n_ops; k++) {
            htp_op_desc & ha = h_ops[k - 1];
            htp_op_desc & hb = h_ops[k];
            if (ha.flags & HTP_OPFLAGS_MD_MASK) continue;   // op k-1 already consumes op k-2
            const htp_opnode & A = ops[k - 1];
            const htp_opnode & B = ops[k];
            if (!A.node || !B.node) continue;
            const ggml_tensor * X = A.dst();
            uint32_t pre = 0;
            if (A.opcode == HTP_OP_GLU_SWIGLU && getenv("GGML_HEXAGON_MDFUSEDBG")) {   // debug: why a SWIGLU does / does not fold into its consumer
                const size_t ai_ = B.opcode == HTP_OP_MUL_MAT_NX ? B.outputs.size() : 1;
                const ggml_tensor * act_ = ai_ < B.inputs.size() ? B.inputs[ai_] : nullptr;
                const auto * e_ = X && X->extra ? (const ggml_hexagon_tensor_extra *) X->extra : nullptr;
                GGML_LOG_INFO("mdfusedbg k %u A swiglu B op %d nin %zu ai %zu act==X %d one_row %d type %d refs %d md_uses %d view %d out %d glu_in %zu fuse %u\n", k, (int) B.opcode, B.inputs.size(), ai_, act_ == X, (int) one_row(X),
                              X ? (int) X->type : -1, refs(B, X), e_ ? (int) e_->md_uses : -1, X && X->view_src ? 1 : 0, X && (X->flags & GGML_TENSOR_FLAG_OUTPUT) ? 1 : 0, A.inputs.size(), (unsigned) opt_md_fuse);
            }
            const bool b_gemv = B.opcode == HTP_OP_MUL_MAT || B.opcode == HTP_OP_MUL_MAT_ADD || B.opcode == HTP_OP_MUL_MAT_NX;
            if (b_gemv && (A.opcode == HTP_OP_RMS_NORM_MUL || A.opcode == HTP_OP_GLU_SWIGLU)) {
                const size_t ai = B.opcode == HTP_OP_MUL_MAT_NX ? B.outputs.size() : 1;
                const ggml_tensor * act = ai < B.inputs.size() ? B.inputs[ai] : nullptr;
                if (act == X && one_row(X) && X->type == GGML_TYPE_F32) {
                    if (A.opcode == HTP_OP_RMS_NORM_MUL && (opt_md_fuse & MD_FUSE_NORM)) {
                        pre = HTP_OPFLAGS_MD_PRENORM;
                    } else if (A.opcode == HTP_OP_GLU_SWIGLU && (opt_md_fuse & MD_FUSE_GLU) && A.inputs.size() >= 2 && A.inputs[1]) {
                        pre = HTP_OPFLAGS_MD_PREGLU;
                    }
                    if (pre && !uses_ok(X, refs(B, X))) pre = 0;
                }
            } else if (A.opcode == HTP_OP_RMS_NORM_MUL && B.opcode == HTP_OP_ROPE && (opt_md_fuse & MD_FUSE_ROPE)) {
                if (!B.inputs.empty() && B.inputs[0] == X && X->ne[2] == 1 && X->ne[3] == 1 && uses_ok(X, refs(B, X))) {
                    pre = HTP_OPFLAGS_MD_PRENORM;
                }
            } else if (A.opcode == HTP_OP_SET_ROWS && B.opcode == HTP_OP_SET_ROWS && (opt_md_fuse & MD_FUSE_SR)) {
                if (A.src0() && B.src0() && A.src0()->ne[1] == 1 && B.src0()->ne[1] == 1) {
                    pre = HTP_OPFLAGS_MD_PRESR;   // independence is checked on the DSP (md_fuse_ok)
                }
            }
            if (pre) {
                ha.flags |= HTP_OPFLAGS_MD_SKIP;
                hb.flags |= pre;
            }
        }
    }

    void update_mdev_group(uint32_t mdev_idx) {
        if (n_ops > 0 && h_ops[0].opcode == HTP_OP_MDEV_GROUP) {
            h_ops[0].params[0] = (int32_t) mdev_idx;
        }
    }

    bool try_fuse_common(std::initializer_list<const ggml_tensor *> tensors) const {
        size_t extra_bufs = 0, extra_vmem = 0, extra_tens = 0;

        int seen_bufs[HTP_OP_MAX_BUFS];
        int n_seen_bufs = 0;

        for (const auto * t : tensors) {
            if (!t || t_map.count(t)) {
                continue;
            }
            extra_tens++;
            auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(t->buffer->context);
            int fd = sbuf->fd();
            if (!b_map.count(fd)) {
                bool found = false;
                for (int i = 0; i < n_seen_bufs; i++) {
                    if (seen_bufs[i] == fd) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    if (n_seen_bufs < HTP_OP_MAX_BUFS) {
                        seen_bufs[n_seen_bufs++] = fd;
                    }
                    if (!sbuf->extended) {
                        extra_vmem += sbuf->size();
                    }
                    extra_bufs += 1;
                }
            }
        }

        if ((extra_bufs + n_bufs) > n_bufs_max || (extra_tens + n_tens) > n_tens_max || (extra_vmem + b_vmem) > b_vmem_max) {
            return false;
        }

        return true;
    }

    bool try_fuse_common(const ggml_tensor * t1, const ggml_tensor * t2) const {
        return try_fuse_common({t1, t2});
    }

    bool try_fuse_allreduce_add(const htp_opnode & node) {
        if (n_ops == 0 || opt_ar_select != 2) return false;
        if (node.opcode != HTP_OP_ADD) return false;

        htp_opnode & last_node = ops[n_ops - 1];
        if (last_node.opcode != HTP_OP_ALLREDUCE) return false;

        auto * ar_kparams = (struct htp_allreduce_kernel_params *) last_node.kernel_params;
        const uint32_t rank    = (uint32_t) ar_kparams->rank;
        const uint32_t n_ranks = (uint32_t) ar_kparams->n_ranks;
        const ggml_tensor * ar_local = last_node.inputs[rank];
        const ggml_tensor * add_src0 = node.src0();
        const ggml_tensor * add_src1 = node.src1();
        const ggml_tensor * add_dst  = node.dst();

        if (!ggml_hexagon_tensor_is_fuseable(ar_local)) return false;

        const ggml_tensor * res_tensor;
        if (add_src0 == ar_local || add_src0->data == ar_local->data) {
            res_tensor = add_src1;
        } else if (add_src1 == ar_local || add_src1->data == ar_local->data) {
            res_tensor = add_src0;
        } else {
            return false;
        }

        if (ar_local->type != res_tensor->type) return false;

        const bool is_same_shape = (ar_local->ne[0] == res_tensor->ne[0] && ar_local->ne[1] == res_tensor->ne[1] &&
                                    ar_local->ne[2] == res_tensor->ne[2] && ar_local->ne[3] == res_tensor->ne[3]);
        const bool is_row_bcast  = !is_same_shape && (ar_local->ne[0] == res_tensor->ne[0] && res_tensor->ne[1] == 1 &&
                                                      res_tensor->ne[2] == 1 && res_tensor->ne[3] == 1);

        if (!is_same_shape && !is_row_bcast) return false;

        if (is_same_shape) {
            if (ar_local->nb[1] != res_tensor->nb[1] || ar_local->nb[2] != res_tensor->nb[2] ||
                ar_local->nb[3] != res_tensor->nb[3]) {
                return false;
            }
            if (ggml_is_contiguous(ar_local) != ggml_is_contiguous(res_tensor)) {
                return false;
            }
        }
        if (ggml_is_contiguous(ar_local) != ggml_is_contiguous(add_dst)) {
            return false;
        }

        // scatter is only valid for in-place add within max outputs
        const bool is_shard_ok = n_ranks <= HTP_OP_MAX_OUTPUTS && add_dst->data == ar_local->data;

        struct htp_allreduce_kernel_params new_kparams;
        if (!ggml_hexagon_precompute_allreduce_params(
            sess, add_dst, (uint32_t) ar_kparams->rank, (uint32_t) ar_kparams->n_ranks, true, is_row_bcast, is_shard_ok, &new_kparams
        )) {
            HEX_VERBOSE("ggml-hex: %s skip ALLREDUCE_ADD fusion: solver failed\n", sess->c_name());
            return false;
        }

        const bool scatter_ok = new_kparams.n_dsts > 1;
        new_kparams.mode = scatter_ok ? HTP_ALLREDUCE_SHARDED_FANOUT : HTP_ALLREDUCE_FULL;

        for (uint32_t r = 0; r < n_ranks; r++) {
            const ggml_tensor * ar_src = last_node.inputs[r];
            if (!ggml_hexagon_tensors_overlap(add_dst, ar_src)) {
                continue;
            }
            // in-place aliasing is safe under reduce-scatter since each rank writes disjoint shards
            if (scatter_ok && r == rank) {
                continue;
            }
            HEX_VERBOSE("ggml-hex: %s skip ALLREDUCE_ADD fusion: dst overlaps allreduce src %u\n", sess->c_name(), r);
            return false;
        }

        if (!try_fuse_common(res_tensor, add_dst)) {
            return false;
        }

        last_node.opcode = HTP_OP_ALLREDUCE_ADD;
        last_node.name   = "ALLREDUCE+ADD";
        last_node.inputs.push_back(res_tensor);
        last_node.outputs.clear();
        last_node.outputs.push_back(add_dst);
        last_node.fused.push_back(node.node);
        memcpy(last_node.kernel_params, &new_kparams, sizeof(new_kparams));

        htp_op_desc & o = h_ops[n_ops - 1];
        o.opcode = HTP_OP_ALLREDUCE_ADD;
        memcpy(o.kernel_params, &new_kparams, sizeof(new_kparams));

        o.src[2 * n_ranks] = add_tensor(res_tensor);
        if (new_kparams.mode == HTP_ALLREDUCE_SHARDED_FANOUT) {
            // fan out shard to all per-rank partial buffers
            GGML_ASSERT((uint32_t) new_kparams.n_dsts == n_ranks);
            for (uint32_t d = 0; d < n_ranks; d++) {
                GGML_ASSERT(o.src[d] != 0xffff);
                o.dst[d] = o.src[d];
            }
            for (uint32_t d = n_ranks; d < HTP_OP_MAX_OUTPUTS; d++) {
                o.dst[d] = 0xffff;
            }
        } else {
            o.dst[0] = add_tensor(add_dst);
            for (uint32_t d = 1; d < HTP_OP_MAX_OUTPUTS; d++) {
                o.dst[d] = 0xffff;
            }
        }

        HEX_VERBOSE("ggml-hex: %s fused ALLREDUCE+ADD (#%u) mode=%d n_dsts=%d\n",
                    sess->c_name(), n_ops - 1, (int) new_kparams.mode, (int) new_kparams.n_dsts);
        return true;
    }

    bool try_fuse_rms_norm_mul(const htp_opnode & node) {
        if (n_ops == 0) return false;
        if (node.opcode != HTP_OP_MUL) return false;

        htp_opnode & last_node = ops[n_ops - 1];
        if (last_node.opcode != HTP_OP_RMS_NORM) return false;

        const ggml_tensor * mul_src0 = node.src0();
        const ggml_tensor * mul_src1 = node.src1();
        const ggml_tensor * rms_out  = last_node.dst();

        if (!ggml_hexagon_tensor_is_fuseable(rms_out)) return false;

        const ggml_tensor * weight;
        if (mul_src0 == rms_out || mul_src0->data == rms_out->data) {
            weight = mul_src1;
        } else if (mul_src1 == rms_out || mul_src1->data == rms_out->data) {
            weight = mul_src0;
        } else {
            return false;
        }

        const ggml_tensor * src0 = last_node.src0();

        if (src0->ne[0] != weight->ne[0] || src0->ne[0] != node.dst()->ne[0]) {
            return false;
        }

        const bool is_row_bcast = (weight->ne[1] == 1 && weight->ne[2] == 1 && weight->ne[3] == 1);
        const bool is_same_shape = (src0->ne[0] == weight->ne[0] && src0->ne[1] == weight->ne[1] &&
                                    src0->ne[2] == weight->ne[2] && src0->ne[3] == weight->ne[3]);
        if (!is_row_bcast && !is_same_shape) return false;

        if (!ggml_are_same_shape(src0, node.dst())) {
            return false;
        }
        if (ggml_is_contiguous(src0) != ggml_is_contiguous(node.dst())) {
            return false;
        }

        struct htp_unary_kernel_params new_kparams;
        ggml_hexagon_precompute_unary_params(
            sess, HTP_OP_RMS_NORM_MUL, src0, weight, node.dst(), &new_kparams
        );

        if ((size_t) new_kparams.vtcm_size > sess->vtcm_size) {
            HEX_VERBOSE("ggml-hex: %s skip RMS_NORM_MUL fusion: VTCM needed (%d) > budget (%zu)\n",
                        sess->c_name(), new_kparams.vtcm_size, sess->vtcm_size);
            return false;
        }

        if (!try_fuse_common(weight, node.dst())) {
            return false;
        }

        last_node.opcode = HTP_OP_RMS_NORM_MUL;
        last_node.name   = "RMS_NORM+MUL";
        last_node.inputs.clear();
        last_node.inputs.push_back(src0);
        last_node.inputs.push_back(weight);
        last_node.outputs.clear();
        last_node.outputs.push_back(node.dst());
        last_node.fused.push_back(node.node);
        memcpy(last_node.kernel_params, &new_kparams, sizeof(new_kparams));

        htp_op_desc & o = h_ops[n_ops - 1];
        o.opcode = HTP_OP_RMS_NORM_MUL;
        memcpy(o.kernel_params, &new_kparams, sizeof(new_kparams));

        o.src[0] = add_tensor(src0);
        o.src[1] = add_tensor(weight);
        for (uint32_t s = 2; s < HTP_OP_MAX_INPUTS; s++) {
            o.src[s] = 0xffff;
        }
        o.dst[0] = add_tensor(node.dst());
        for (uint32_t d = 1; d < HTP_OP_MAX_OUTPUTS; d++) {
            o.dst[d] = 0xffff;
        }

        HEX_VERBOSE("ggml-hex: %s fused RMS_NORM+MUL (#%u)\n", sess->c_name(), n_ops - 1);
        return true;
    }

    bool try_fuse_mul_mat_add(const htp_opnode & node) {
        if (n_ops == 0) return false;
        if (node.opcode != HTP_OP_ADD) return false;

        htp_opnode & last_node = ops[n_ops - 1];
        if (last_node.opcode != HTP_OP_MUL_MAT) return false;

        const ggml_tensor * add_src0 = node.src0();
        const ggml_tensor * add_src1 = node.src1();
        const ggml_tensor * mm_out   = last_node.dst();

        if (!ggml_hexagon_tensor_is_fuseable(mm_out)) return false;

        const ggml_tensor * src2;
        if (add_src0 == mm_out || add_src0->data == mm_out->data) {
            src2 = add_src1;
        } else if (add_src1 == mm_out || add_src1->data == mm_out->data) {
            src2 = add_src0;
        } else {
            return false;
        }

        const ggml_tensor * src0 = last_node.src0();
        const ggml_tensor * src1 = last_node.src1();

        if (src2->type != GGML_TYPE_F32) return false;

        const struct htp_mm_kernel_params * orig_kparams = (const struct htp_mm_kernel_params *) last_node.kernel_params;
        struct htp_mm_kernel_params kparams;
        ggml_hexagon_precompute_fused_matmul_add_params(sess, src0, src1, src2, node.dst(), &kparams);
        if (kparams.kernel_type == HTP_MM_KERNEL_UNSUPPORTED) {
            return false;
        }

        if (orig_kparams->collapse != kparams.collapse) {
            return false;
        }

        const int src1_nrows = src1->ne[1] * src1->ne[2] * src1->ne[3];
        const bool can_fuse = (kparams.n_hmx > 0) || (src1_nrows == 1);
        if (!can_fuse) return false;

        if ((size_t) kparams.vtcm_size > (sess->md_mm_vtcm ? sess->md_mm_vtcm : sess->vtcm_size)) {
            HEX_VERBOSE("ggml-hex: %s skip MUL_MAT_ADD fusion: VTCM needed (%d) > budget (%zu)\n",
                        sess->c_name(), kparams.vtcm_size, sess->vtcm_size);
            return false;
        }

        if (kparams.n_hmx > 0 && orig_kparams->n_hmx > 0) {
            if (kparams.m_chunk < orig_kparams->m_chunk ||
                kparams.n_chunk < orig_kparams->n_chunk ||
                kparams.n_act_threads < orig_kparams->n_act_threads) {
                HEX_VERBOSE("ggml-hex: %s skip MUL_MAT_ADD fusion: HMX efficiency reduced (m %d->%d, n %d->%d, th %d->%d)\n",
                            sess->c_name(), orig_kparams->m_chunk, kparams.m_chunk,
                            orig_kparams->n_chunk, kparams.n_chunk,
                            orig_kparams->n_act_threads, kparams.n_act_threads);
                return false;
            }
        }

        if (!try_fuse_common(src2, node.dst())) {
            return false;
        }

        last_node.opcode = HTP_OP_MUL_MAT_ADD;
        last_node.name   = "MUL_MAT+ADD";
        last_node.inputs.clear();
        last_node.inputs.push_back(src0);
        last_node.inputs.push_back(src1);
        last_node.inputs.push_back(src2);
        last_node.outputs.clear();
        last_node.outputs.push_back(node.dst());
        last_node.fused.push_back(node.node);
        memcpy(last_node.kernel_params, &kparams, sizeof(kparams));

        htp_op_desc & o = h_ops[n_ops - 1];
        o.opcode = HTP_OP_MUL_MAT_ADD;
        memcpy(o.kernel_params, &kparams, sizeof(kparams));

        o.src[0] = add_tensor(src0);
        o.src[1] = add_tensor(src1);
        o.src[2] = add_tensor(src2);
        for (uint32_t s = 3; s < HTP_OP_MAX_INPUTS; s++) {
            o.src[s] = 0xffff;
        }
        o.dst[0] = add_tensor(node.dst());
        for (uint32_t d = 1; d < HTP_OP_MAX_OUTPUTS; d++) {
            o.dst[d] = 0xffff;
        }

        HEX_VERBOSE("ggml-hex: %s fused MUL_MAT+ADD (#%u)\n", sess->c_name(), n_ops - 1);
        return true;
    }

    bool try_fuse_mul_mat_nx(const htp_opnode & node) {
        if (n_ops == 0 || node.opcode != HTP_OP_MUL_MAT) return false;
        if (!is_mergeable_mul_mat(node.node)) return false;

        const ggml_tensor * w_in = node.src0();
        const ggml_tensor * x_in = node.src1();
        const ggml_tensor * d_in = node.dst();

        htp_opnode & last_node = ops[n_ops - 1];
        // under an explicit node order (MDORDER) GEMVs stack only if they were consecutive before the order was applied, so every order
        // of the same graph keeps the same ops (kernels, NX groups) as the unordered list
        if (node.md_oidx >= 0 && last_node.md_oidx >= 0 && node.md_oidx != last_node.md_oidx + 1) return false;

        // Case 1: last_node is already MUL_MAT_NX
        if (last_node.opcode == HTP_OP_MUL_MAT_NX) {
            const uint32_t curr_n = (uint32_t) last_node.outputs.size();
            if (curr_n >= HTP_OP_MAX_OUTPUTS || curr_n + 1 >= HTP_OP_MAX_INPUTS) {
                return false;
            }

            const ggml_tensor * w0 = last_node.inputs[0];
            const ggml_tensor * x  = last_node.inputs[curr_n];

            if (x_in != x || w_in->type != w0->type || w_in->ne[0] != w0->ne[0]) {
                return false;
            }
            if (!last_node.fused.empty() && (mm_is_hmx_eligible(last_node.fused[0]) != mm_is_hmx_eligible(node.node))) {
                return false;
            }

            const struct htp_mm_kernel_params * orig_kparams = (const struct htp_mm_kernel_params *) last_node.kernel_params;
            const bool collapse = orig_kparams->collapse && ggml_hexagon_matmul_can_collapse(w_in, x, d_in);
            if (orig_kparams->collapse && !collapse) {
                return false;
            }

            struct htp_mm_kernel_params kparams;
            if (collapse) {
                const ggml_tensor x_collapsed = ggml_hexagon_tensor_collapse_rows(x);
                ggml_hexagon_precompute_fused_mmnx_params(sess, w0, &x_collapsed, curr_n + 1, &kparams);
                kparams.collapse = 1;
            } else {
                ggml_hexagon_precompute_fused_mmnx_params(sess, w0, x, curr_n + 1, &kparams);
            }
            if (!is_supported_mul_mat_nx_kernel(w0, &kparams)) {
                return false;
            }
            if ((size_t) kparams.vtcm_size > (sess->md_mm_vtcm ? sess->md_mm_vtcm : sess->vtcm_size)) {
                HEX_VERBOSE("ggml-hex: %s skip NX fusion: VTCM needed (%d) > budget (%zu)\n",
                            sess->c_name(), kparams.vtcm_size, sess->vtcm_size);
                return false;
            }

            if (!try_fuse_common(w_in, d_in)) {
                return false;
            }

            last_node.inputs[curr_n] = w_in;
            last_node.inputs.push_back(x);
            last_node.outputs.push_back(d_in);
            last_node.fused.push_back(node.node);
            memcpy(last_node.kernel_params, &kparams, sizeof(kparams));

            htp_op_desc & o = h_ops[n_ops - 1];
            memcpy(o.kernel_params, &kparams, sizeof(kparams));

            for (uint32_t s = 0; s <= curr_n + 1; s++) {
                o.src[s] = add_tensor(last_node.inputs[s]);
            }
            for (uint32_t s = curr_n + 2; s < HTP_OP_MAX_INPUTS; s++) {
                o.src[s] = 0xffff;
            }
            for (uint32_t d = 0; d <= curr_n; d++) {
                o.dst[d] = add_tensor(last_node.outputs[d]);
            }
            for (uint32_t d = curr_n + 1; d < HTP_OP_MAX_OUTPUTS; d++) {
                o.dst[d] = 0xffff;
            }

            HEX_VERBOSE("ggml-hex: %s fused MUL_MAT_NX (N=%u, #%u)\n", sess->c_name(), curr_n + 1, n_ops - 1);
            last_node.md_oidx = node.md_oidx;
            return true;
        }

        // Case 2: last_node is single MUL_MAT
        if (last_node.opcode == HTP_OP_MUL_MAT) {
            if (!is_mergeable_mul_mat_pair(last_node.node, node.node)) {
                return false;
            }

            const ggml_tensor * w0 = last_node.src0();
            const ggml_tensor * x  = last_node.src1();
            const ggml_tensor * w1 = node.src0();
            const ggml_tensor * dst_0 = last_node.dst();
            const ggml_tensor * dst_1 = node.dst();

            const struct htp_mm_kernel_params * orig_kparams = (const struct htp_mm_kernel_params *) last_node.kernel_params;
            const bool collapse = orig_kparams->collapse && ggml_hexagon_matmul_can_collapse(w1, x, dst_1);
            if (orig_kparams->collapse && !collapse) {
                return false;
            }

            struct htp_mm_kernel_params kparams;
            if (collapse) {
                const ggml_tensor x_collapsed = ggml_hexagon_tensor_collapse_rows(x);
                ggml_hexagon_precompute_fused_mmnx_params(sess, w0, &x_collapsed, 2, &kparams);
                kparams.collapse = 1;
            } else {
                ggml_hexagon_precompute_fused_mmnx_params(sess, w0, x, 2, &kparams);
            }
            if (!is_supported_mul_mat_nx_kernel(w0, &kparams)) {
                return false;
            }
            if ((size_t) kparams.vtcm_size > (sess->md_mm_vtcm ? sess->md_mm_vtcm : sess->vtcm_size)) {
                HEX_VERBOSE("ggml-hex: %s skip NX fusion: VTCM needed (%d) > budget (%zu)\n",
                            sess->c_name(), kparams.vtcm_size, sess->vtcm_size);
                return false;
            }

            if (!try_fuse_common(w1, node.dst())) {
                return false;
            }

            last_node.opcode = HTP_OP_MUL_MAT_NX;
            last_node.name   = "MUL_MAT_NX";
            last_node.inputs.clear();
            last_node.inputs.push_back(w0);
            last_node.inputs.push_back(w1);
            last_node.inputs.push_back(x);
            last_node.outputs.clear();
            last_node.outputs.push_back(dst_0);
            last_node.outputs.push_back(dst_1);
            last_node.fused.push_back(node.node);
            memcpy(last_node.kernel_params, &kparams, sizeof(kparams));

            htp_op_desc & o = h_ops[n_ops - 1];
            o.opcode = HTP_OP_MUL_MAT_NX;
            memcpy(o.kernel_params, &kparams, sizeof(kparams));

            o.src[0] = add_tensor(w0);
            o.src[1] = add_tensor(w1);
            o.src[2] = add_tensor(x);
            for (uint32_t s = 3; s < HTP_OP_MAX_INPUTS; s++) {
                o.src[s] = 0xffff;
            }
            o.dst[0] = add_tensor(dst_0);
            o.dst[1] = add_tensor(dst_1);
            for (uint32_t d = 2; d < HTP_OP_MAX_OUTPUTS; d++) {
                o.dst[d] = 0xffff;
            }

            HEX_VERBOSE("ggml-hex: %s fused MUL_MAT_NX (N=2, #%u)\n", sess->c_name(), n_ops - 1);
            last_node.md_oidx = node.md_oidx;
            return true;
        }

        return false;
    }

    bool try_fuse_mul_mat_id_nx(const htp_opnode & node) {
        if (n_ops == 0 || node.opcode != HTP_OP_MUL_MAT_ID) return false;
        if (!is_mergeable_mul_mat_id(node.node)) return false;

        const ggml_tensor * w_in   = node.src0();
        const ggml_tensor * x_in   = node.src1();
        const ggml_tensor * ids_in = node.node->src[2];
        const ggml_tensor * d_in   = node.dst();

        htp_opnode & last_node = ops[n_ops - 1];

        // Case 1: last_node is already MUL_MAT_ID_NX
        if (last_node.opcode == HTP_OP_MUL_MAT_ID_NX) {
            const uint32_t curr_n = (uint32_t) last_node.outputs.size();
            if (curr_n >= HTP_OP_MAX_OUTPUTS || curr_n + 2 >= HTP_OP_MAX_INPUTS) {
                return false;
            }

            const ggml_tensor * w0  = last_node.inputs[0];
            const ggml_tensor * x   = last_node.inputs[curr_n];
            const ggml_tensor * ids = last_node.inputs[curr_n + 1];

            if (x_in != x || ids_in != ids || w_in->type != w0->type || w_in->ne[0] != w0->ne[0] || w_in->ne[2] != w0->ne[2]) {
                return false;
            }
            if (!last_node.fused.empty() && (mm_is_hmx_eligible(last_node.fused[0]) != mm_is_hmx_eligible(node.node))) {
                return false;
            }

            struct htp_mm_kernel_params kparams;
            ggml_hexagon_precompute_fused_mmidnx_params(sess, w0, x, d_in, curr_n + 1, &kparams);
            if (!is_supported_mul_mat_id_nx_kernel(w0, &kparams)) {
                return false;
            }
            if ((size_t) kparams.vtcm_size > (sess->md_mm_vtcm ? sess->md_mm_vtcm : sess->vtcm_size)) {
                HEX_VERBOSE("ggml-hex: %s skip ID NX fusion: VTCM needed (%d) > budget (%zu)\n",
                            sess->c_name(), kparams.vtcm_size, sess->vtcm_size);
                return false;
            }

            if (!try_fuse_common(w_in, d_in)) {
                return false;
            }

            last_node.inputs[curr_n] = w_in;
            last_node.inputs[curr_n + 1] = x;
            last_node.inputs.push_back(ids);
            last_node.outputs.push_back(d_in);
            last_node.fused.push_back(node.node);
            memcpy(last_node.kernel_params, &kparams, sizeof(kparams));

            htp_op_desc & o = h_ops[n_ops - 1];
            memcpy(o.kernel_params, &kparams, sizeof(kparams));

            for (uint32_t s = 0; s <= curr_n + 2; s++) {
                o.src[s] = add_tensor(last_node.inputs[s]);
            }
            for (uint32_t s = curr_n + 3; s < HTP_OP_MAX_INPUTS; s++) {
                o.src[s] = 0xffff;
            }
            for (uint32_t d = 0; d <= curr_n; d++) {
                o.dst[d] = add_tensor(last_node.outputs[d]);
            }
            for (uint32_t d = curr_n + 1; d < HTP_OP_MAX_OUTPUTS; d++) {
                o.dst[d] = 0xffff;
            }

            HEX_VERBOSE("ggml-hex: %s fused MUL_MAT_ID_NX (N=%u, #%u)\n", sess->c_name(), curr_n + 1, n_ops - 1);
            return true;
        }

        // Case 2: last_node is single MUL_MAT_ID
        if (last_node.opcode == HTP_OP_MUL_MAT_ID) {
            if (!is_mergeable_mul_mat_id_pair(last_node.node, node.node)) {
                return false;
            }

            const ggml_tensor * w0  = last_node.src0();
            const ggml_tensor * x   = last_node.src1();
            const ggml_tensor * ids = last_node.node->src[2];
            const ggml_tensor * w1  = node.src0();

            struct htp_mm_kernel_params kparams;
            ggml_hexagon_precompute_fused_mmidnx_params(sess, w0, x, node.dst(), 2, &kparams);
            if (!is_supported_mul_mat_id_nx_kernel(w0, &kparams)) {
                return false;
            }
            if ((size_t) kparams.vtcm_size > (sess->md_mm_vtcm ? sess->md_mm_vtcm : sess->vtcm_size)) {
                HEX_VERBOSE("ggml-hex: %s skip ID NX fusion: VTCM needed (%d) > budget (%zu)\n",
                            sess->c_name(), kparams.vtcm_size, sess->vtcm_size);
                return false;
            }

            if (!try_fuse_common(w1, node.dst())) {
                return false;
            }

            const ggml_tensor * dst_0 = last_node.dst();
            const ggml_tensor * dst_1 = node.dst();

            last_node.opcode = HTP_OP_MUL_MAT_ID_NX;
            last_node.name   = "MUL_MAT_ID_NX";
            last_node.inputs.clear();
            last_node.inputs.push_back(w0);
            last_node.inputs.push_back(w1);
            last_node.inputs.push_back(x);
            last_node.inputs.push_back(ids);
            last_node.outputs.clear();
            last_node.outputs.push_back(dst_0);
            last_node.outputs.push_back(dst_1);
            last_node.fused.push_back(node.node);
            memcpy(last_node.kernel_params, &kparams, sizeof(kparams));

            htp_op_desc & o = h_ops[n_ops - 1];
            o.opcode = HTP_OP_MUL_MAT_ID_NX;
            memcpy(o.kernel_params, &kparams, sizeof(kparams));

            o.src[0] = add_tensor(w0);
            o.src[1] = add_tensor(w1);
            o.src[2] = add_tensor(x);
            o.src[3] = add_tensor(ids);
            for (uint32_t s = 4; s < HTP_OP_MAX_INPUTS; s++) {
                o.src[s] = 0xffff;
            }
            o.dst[0] = add_tensor(dst_0);
            o.dst[1] = add_tensor(dst_1);
            for (uint32_t d = 2; d < HTP_OP_MAX_OUTPUTS; d++) {
                o.dst[d] = 0xffff;
            }

            HEX_VERBOSE("ggml-hex: %s fused MUL_MAT_ID_NX (N=2, #%u)\n", sess->c_name(), n_ops - 1);
            return true;
        }

        return false;
    }

    bool try_fuse_gdn_cpy(const htp_opnode & node) {
        if (n_ops == 0 || node.opcode != HTP_OP_CPY) return false;

        htp_opnode & last_node = ops[n_ops - 1];
        if (last_node.opcode != HTP_OP_GATED_DELTA_NET) return false;
        if (last_node.outputs.size() != 1) return false;

        const ggml_tensor * gdn_out  = last_node.dst();
        const ggml_tensor * cpy_node = node.node;
        const ggml_tensor * cpy_src  = node.src0();
        const ggml_tensor * cpy_dst  = node.dst();

        if (!cpy_src || !cpy_dst || !cpy_dst->data) return false;
        if (gdn_out->type != GGML_TYPE_F32 || cpy_src->type != GGML_TYPE_F32 || cpy_dst->type != GGML_TYPE_F32) return false;
        if ((gdn_out->flags & GGML_TENSOR_FLAG_OUTPUT) || (cpy_node->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;

        const ggml_tensor * v = last_node.node->src[2];
        if (!v) return false;

        const int64_t S_v      = v->ne[0];
        const int64_t H        = v->ne[1];
        const int64_t n_tokens = v->ne[2];
        const int64_t n_seqs   = v->ne[3];
        const int64_t K        = ggml_get_op_params_i32(last_node.node, 0);
        const size_t  tail_off = (size_t) S_v * H * n_tokens * n_seqs * sizeof(float);

        const int64_t D         = S_v * S_v * H;
        const int64_t n_written = std::min<int64_t>(n_tokens, K);

        if (cpy_src->op != GGML_OP_VIEW || (cpy_src->view_src != gdn_out && cpy_src->view_src->data != gdn_out->data) ||
            cpy_src->view_offs != tail_off || !ggml_is_contiguous(cpy_src)) {
            return false;
        }

        if (cpy_dst->ne[0] != D || cpy_dst->ne[1] != n_seqs || cpy_dst->nb[0] != sizeof(float)) {
            return false;
        }
        if (n_seqs > 1 && cpy_dst->nb[1] != (size_t) D * sizeof(float)) {
            return false;
        }
        if (n_written > 1) {
            if (cpy_dst->ne[2] != n_written || cpy_dst->nb[2] != (size_t) D * n_seqs * sizeof(float)) {
                return false;
            }
        }

        if (!try_fuse_common({cpy_dst})) {
            return false;
        }

        last_node.name += "+CPY";
        last_node.outputs.push_back(cpy_dst);
        last_node.fused.push_back(node.node);

        htp_op_desc & o = h_ops[n_ops - 1];
        o.dst[1] = add_tensor(cpy_dst);
        for (uint32_t d = 2; d < HTP_OP_MAX_OUTPUTS; d++) {
            o.dst[d] = 0xffff;
        }

        HEX_VERBOSE("ggml-hex: %s fused GATED_DELTA_NET+CPY (#%u)\n", sess->c_name(), n_ops - 1);
        return true;
    }

    bool try_fuse(const htp_opnode & node) {
        if (!opt_opfusion) return false;
        if (ggml_hexagon_is_fusion_enabled(GGML_HEXAGON_FUSE_ALLREDUCE_ADD) && try_fuse_allreduce_add(node)) return true;
        if (ggml_hexagon_is_fusion_enabled(GGML_HEXAGON_FUSE_RMS_NORM_MUL)  && try_fuse_rms_norm_mul(node))  return true;
        if (ggml_hexagon_is_fusion_enabled(GGML_HEXAGON_FUSE_MUL_MAT_ADD)   && try_fuse_mul_mat_add(node))   return true;
        if (ggml_hexagon_is_fusion_enabled(GGML_HEXAGON_FUSE_MUL_MAT_NX)    && try_fuse_mul_mat_nx(node))    return true;
        if (ggml_hexagon_is_fusion_enabled(GGML_HEXAGON_FUSE_MUL_MAT_ID_NX) && try_fuse_mul_mat_id_nx(node)) return true;
        if (ggml_hexagon_is_fusion_enabled(GGML_HEXAGON_FUSE_GDN_CPY)       && try_fuse_gdn_cpy(node))       return true;
        return false;
    }
};

struct ggml_hexagon_registry {
    ggml_hexagon_registry(ggml_backend_reg_t reg);
    ~ggml_hexagon_registry();

    ggml_backend_device devices[GGML_HEXAGON_MAX_SESSIONS];
};

// (VTCM arena): batch manifest for the generator (sched/tools/schedir/arena.py). GGML_HEXAGON_MDMANIFEST=<file>: the first decode batch
// (request md_ring_rsv bit 0) with at least GGML_HEXAGON_MDMANIFEST_MINOPS ops (default 64) is written once as text: buffers, tensors
// (index, buffer, offset inside the buffer, size, type, flags, ne, nb, ggml name), ops (index, opcode, flags, src[], dst[]). Host only; the DSP is not touched.
static void md_batch_manifest(const htp_opbatch_req & req, const ggml_hexagon_opbatch * ob, const htp_buf_desc * b, const htp_tensor * t, const htp_op_desc * o) {
    static int done = 0;
    if (done) return;
    static const char * path = getenv("GGML_HEXAGON_MDMANIFEST");
    if (!path || !(req.md_ring_rsv & 1u)) return;
    const char * mo = getenv("GGML_HEXAGON_MDMANIFEST_MINOPS");
    if (req.n_ops < (uint32_t) (mo ? atoi(mo) : 64)) return;
    static int skip = -1;   // GGML_HEXAGON_MDMANIFEST_SKIP=n: write the (n+1)-th qualifying batch (a model whose first decode-kind batch is not the steady step)
    if (skip < 0) { const char * sk = getenv("GGML_HEXAGON_MDMANIFEST_SKIP"); skip = sk ? atoi(sk) : 0; }
    if (skip > 0) { skip--; return; }
    done = 1;
    FILE * f = fopen(path, "w");
    if (!f) { GGML_LOG_ERROR("ggml-hex: manifest: cannot open %s\n", path); abort(); }
    std::vector<std::string> names(req.n_tensors);
    for (const auto & kv : ob->t_map) if (kv.second >= 0 && (uint32_t) kv.second < req.n_tensors && names[kv.second].empty()) names[kv.second] = kv.first->name;
    fprintf(f, "manifest 1 seq %llu n_bufs %u n_tensors %u n_ops %u md_flags 0x%x md_flags2 0x%x md_f2 0x%x md_tail 0x%x md_idle 0x%x md_pf_vtcm %u\n",
            (unsigned long long) req.seq, req.n_bufs, req.n_tensors, req.n_ops, req.md_flags, req.md_flags2, req.md_f2, req.md_tail, req.md_idle, req.md_pf_vtcm);
    for (uint32_t i = 0; i < req.n_bufs; i++) fprintf(f, "B %u size %llu flags 0x%x\n", i, (unsigned long long) b[i].size, b[i].flags);
    for (uint32_t i = 0; i < req.n_tensors; i++) {
        const htp_tensor & h = t[i];
        fprintf(f, "T %u bi %u off %llu size %u type %u flags 0x%x ne %u %u %u %u nb %u %u %u %u name %s\n", i, h.bi, (unsigned long long) h.data, h.size, h.type, h.flags,
                h.ne[0], h.ne[1], h.ne[2], h.ne[3], h.nb[0], h.nb[1], h.nb[2], h.nb[3], names[i].empty() ? "-" : names[i].c_str());
    }
    for (uint32_t i = 0; i < req.n_ops; i++) {
        fprintf(f, "O %u op %u flags 0x%x src", i, o[i].opcode, o[i].flags);
        for (int s = 0; s < HTP_OP_MAX_INPUTS; s++) fprintf(f, " %d", o[i].src[s] == 0xffff ? -1 : (int) o[i].src[s]);
        fprintf(f, " dst");
        for (int s = 0; s < HTP_OP_MAX_OUTPUTS; s++) fprintf(f, " %d", o[i].dst[s] == 0xffff ? -1 : (int) o[i].dst[s]);
        fprintf(f, "\n");
    }
    fclose(f);
    GGML_LOG_INFO("ggml-hex: manifest written: %s (%u ops, %u tensors)\n", path, req.n_ops, req.n_tensors);
}

struct ggml_hexagon_opqueue {
    // Shared buffer for storing batches
    ggml_hexagon_shared_buffer *shm_buf;
    ggml_hexagon_session *      md_sess = nullptr;   // memdec (MDALATE)
    size_t                      shm_blk_size;
    size_t                      depth;

    using opvec = std::vector<htp_opnode>;

    std::vector<opvec>          op_cache;       // per batch op cache
    std::vector<uint64_t>       start_usec;     // per batch start time
    std::vector<const volatile uint32_t *> v_ptr;   // per batch: commit word V (result area of the slot)
    std::vector<const void *>   v_lbase;        // per batch: L area (logits written by an armed step in this batch's buffer)
    std::vector<const void *>   v_log;          // per batch: host pointer of the output of the last op (the logits of a decode step)
    std::vector<size_t>         v_logn;
    std::vector<uint32_t>       dbg_nb, dbg_nt, dbg_no;   // per batch: n_bufs / n_tensors / n_ops (MDHANGWD progress dump)

    ggml_hexagon_opqueue(ggml_hexagon_session *sess, size_t batch_size, size_t depth) : depth(depth) {
        size_t n_bufs    = HTP_OP_MAX_BUFS;
        size_t n_ops     = batch_size;
        size_t n_tensors = n_ops * HTP_OP_MAX_OUTPUTS + n_ops * HTP_OP_MAX_INPUTS;

        size_t tr_size = 0;
        if (opt_profile == 3) {
            tr_size = (HTP_MAX_NTHREADS + 1) * opt_optrace * sizeof(htp_trace_desc);
        }

        shm_blk_size = sizeof(htp_buf_desc)  * n_bufs    +
                       sizeof(htp_tensor)    * n_tensors +
                       sizeof(htp_op_desc)   * n_ops     +
                       sizeof(htp_prof_desc) * n_ops     +
                       tr_size +
                       ((opt_md_flags || (opt_md_flags2 & HTP_MD2_DECT)) ? HTP_MD_RES_WORDS * sizeof(uint32_t) : 0) +   // memdec: DECT also with all other flags off
                       ((opt_md_tail & HTP_TAIL_LSLOT) ? opt_md_lslot_bytes + 4096 : 0);   // L area behind the result words (plan step.lslot), page aligned

        // memdec (GGML_HEXAGON_MDALATE=1): allocate the request/response buffer at the first push, i.e. after the model's
        // weight buffer, so the weights are the process's first big dma-buf allocation (fast-page quota)
        if (opt_md_tail & HTP_TAIL_LSLOT) shm_blk_size = (shm_blk_size + 4095) & ~(size_t) 4095;   // every slot page aligned (L area)
        md_sess = sess;
        shm_buf = md_alloc_late ? nullptr : new ggml_hexagon_shared_buffer(sess, shm_blk_size * depth, true /* pinned */);

        op_cache.resize(depth); v_ptr.assign(depth, nullptr); v_log.assign(depth, nullptr); v_lbase.assign(depth, nullptr); v_logn.assign(depth, 0);
        start_usec.resize(depth, 0); dbg_nb.resize(depth, 0); dbg_nt.resize(depth, 0); dbg_no.resize(depth, 0);

        if (opt_verbose) {
            GGML_LOG_INFO("ggml-hex: %s allocated opqueue : batch-size %zu depth %zu shm-size %zu shm-block-size %zu\n",
                    sess->c_name(), batch_size, depth, shm_buf ? shm_buf->size() : 0, shm_blk_size);
        }
    }

    ~ggml_hexagon_opqueue() {
        delete shm_buf;
    }

    size_t shm_size() const { return shm_buf ? shm_buf->size() : 0; }

    void capdump(uint64_t seq) {
        if (!shm_buf || !dbg_no.size()) return;
        const uint32_t slot = (uint32_t) ((seq - 1) % depth); const uint32_t no = dbg_no[slot];
        const htp_prof_desc * pds = (const htp_prof_desc *) (shm_buf->base() + (size_t) slot * shm_blk_size + sizeof(htp_buf_desc) * dbg_nb[slot] + sizeof(htp_tensor) * dbg_nt[slot] + sizeof(htp_op_desc) * no);
        const volatile uint32_t * c = (const volatile uint32_t *) ((const uint8_t *) pds + (size_t) no * sizeof(htp_prof_desc)) + (HTP_MD_RES_WORDS - 2499);
        if (c[0] != 0x43415030u) return;
        fprintf(stderr, "md-capop: batch %llu n_ops %u records %u window %u-%u\n", (unsigned long long) seq, no, (unsigned) c[1], (unsigned) c[2], (unsigned) c[3]);
        for (uint32_t k = 0; k < c[1] && k < 24; k++) {
            const volatile uint32_t * r = c + 8 + k * 18;
            fprintf(stderr, "md-capop: op %u opc %u bytes %u hvx %08x,%08x,%08x,%08x,%08x,%08x,%08x tot %08x dma %08x,%08x,%08x,%08x,%08x,%08x,%08x tot %08x\n", (unsigned) (r[0] & 0xffff), (unsigned) (r[0] >> 16), (unsigned) r[1],
                    (unsigned) r[2], (unsigned) r[3], (unsigned) r[4], (unsigned) r[5], (unsigned) r[6], (unsigned) r[7], (unsigned) r[8], (unsigned) r[9],
                    (unsigned) r[10], (unsigned) r[11], (unsigned) r[12], (unsigned) r[13], (unsigned) r[14], (unsigned) r[15], (unsigned) r[16], (unsigned) r[17]);
        }
        fprintf(stderr, "md-capop: fa-out-1k");
        for (uint32_t w = 0; w < 256; w++) fprintf(stderr, " %08x", (unsigned) c[440 + w]);
        fprintf(stderr, "\n");
    }

    // GGML_HEXAGON_MDL2CNT (with MDHANGWD for the diagnostics buffer): census of the plain UDMA DDR reads left in a decode batch of an l2all plan, per opcode (DSP: dma-queue.h md_l2c)
    void l2cnt(uint64_t seq) {
        if (!shm_buf || !dbg_no.size()) return;
        const uint32_t slot = (uint32_t) ((seq - 1) % depth); const uint32_t no = dbg_no[slot];
        const htp_prof_desc * pds = (const htp_prof_desc *) (shm_buf->base() + (size_t) slot * shm_blk_size + sizeof(htp_buf_desc) * dbg_nb[slot] + sizeof(htp_tensor) * dbg_nt[slot] + sizeof(htp_op_desc) * no);
        const volatile uint32_t * c = (const volatile uint32_t *) ((const uint8_t *) pds + (size_t) no * sizeof(htp_prof_desc)) + (HTP_MD_RES_WORDS - 1500) + 140;
        char b[512]; int n = 0; b[0] = 0; uint32_t tot = 0;
        for (uint32_t i = 32; i < 64; i++) if (c[i]) { n += snprintf(b + n, sizeof(b) - n, " opc%u=%u", i - 32, (unsigned) c[i]); tot += c[i]; }
        if (c[31]) n += snprintf(b + n, sizeof(b) - n, " DMPOLL-NONZERO or=0x%x n=%u", (unsigned) c[30], (unsigned) c[31]);   // 2.9
        static int cnt = 0;
        if (cnt++ < 12 || tot || c[31]) fprintf(stderr, "md-l2cnt: batch %llu n_ops %u plain DDR->VTCM UDMA reads:%s\n", (unsigned long long) seq, no, n ? b : " none");
    }

    // MDHANGWD: DSP progress of the batch with this seq (last op that started without finishing, last op finished), read from the profile array the DSP marks
    void progress(uint64_t seq, ggml_hexagon_session * sess) {
        if (!shm_buf || !dbg_no.size()) return;
        const uint32_t slot = (uint32_t) ((seq - 1) % depth); const uint32_t no = dbg_no[slot];
        const htp_prof_desc * pds = (const htp_prof_desc *) (shm_buf->base() + (size_t) slot * shm_blk_size + sizeof(htp_buf_desc) * dbg_nb[slot] + sizeof(htp_tensor) * dbg_nt[slot] + sizeof(htp_op_desc) * no);
        int last_start = -1, last_done = -1;
        for (uint32_t i = 0; i < no; i++) { volatile const htp_prof_desc * d = &pds[i]; if (d->cycles_start) { last_start = (int) i; if (d->cycles_stop) last_done = (int) i; } }
        GGML_LOG_ERROR("ggml-hex: %s mdhang: DSP reply for batch seq %llu overdue: n_ops %u, last started op %d%s, last finished op %d (op names: started '%s')\n", (sess ? sess->c_name() : "HTP0"), (unsigned long long) seq, no,
                       last_start, (last_start >= 0 && last_start != last_done) ? " (unfinished)" : "", last_done,
                       last_start >= 0 && (size_t) last_start < op_cache[slot].size() ? op_cache[slot][last_start].op_name().c_str() : "?");
        {   // DSP thread diagnostics (htp/md-diag.h): every unbounded wait that spun for ~2^26 iterations left a record (res words WORDS-1500 ..)
            static const char * site_name[] = { "?", "dma-pop(desc not done)", "wq-main-barrier", "wq-idle", "wq-worker-barrier", "wq-hook(agent)-barrier", "hmx-pop", "gemv-consumed", "gemv-arrive", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?", "?",
                                                "hmx-thread: entering hmx_lock", "hmx-thread: hmx_lock returned", "hmx-thread: inside job fn (a=desc idx b=data c=fn)", "hmx-thread: job fn returned", "hmx-thread: idle", "hmx-thread: futex sleep", "hmx_queue_push", "hmx_queue_pop entered (waits for done)", "wq job entered (a=ith b=n c=fn)", "wq job returned", "dequant job start (a=ith b=n_tasks c=n_tot_tiles)", "dequant task (a=task b=start c=end)", "dequant tile (a=tile b=src c=dst)", "dequant job done", "pf-wait: tile not published (a=k b=seq seen c=issued|done_k<<16)", "pf-wait: tile published, DMA not done (a=k b=desc c=issued|done_k<<16)", "pf-fail (a=code b=k c=spins)", "gemv consumer about to wait (a=k b=global tile base c=t|slot<<24)", "agent (a=issued b=done_k|tail<<16 c=used_units|active<<24|stopped<<25|paused<<26|svc<<27, d=source of the last pushed descriptor)", "spec arm stage (a=1 token, 2 prefetch, 3 embedding row, 4 embedding done, 5 K/V save; b/c: token or counts)", "arm embedding job tile (a=kt b=trow c=ith|nk<<8|n<<24)", "conv step stage (a=1 DMA push [b=state_src c=vtcm slice|channels<<24, d=c0], 2 waiting state/x DMAs [b=push_idx|pop_idx<<16 of this thread DMA ring, c=ring size, d=chain tail], 3 gathers, 4 gather sync, 5 kernel DMA, 6 conv arithmetic)" };
            const uint32_t * dg = (const uint32_t *) ((const uint8_t *) pds + (size_t) no * sizeof(htp_prof_desc)) + (HTP_MD_RES_WORDS - 1500);   // res words follow the profile array of the batch (trace size 0 unless OPTRACE)
            GGML_LOG_ERROR("ggml-hex: %s mdhang vtcm base 0x%08x size 0x%08x work_queue_run @ 0x%08x\n", (sess ? sess->c_name() : "HTP0"), dg[120], dg[121], dg[122]);
            for (uint32_t i = 0; i < 16; i++) { const volatile uint32_t * t = (const volatile uint32_t *) dg + i * 8; if (!t[0]) continue;
                GGML_LOG_ERROR("ggml-hex: mdhang thread %u tid 0x%x: waits at '%s' a 0x%08x b 0x%08x c 0x%08x (record count %u, d 0x%08x)\n", i, t[0], t[1] < 42 ? site_name[t[1]] : "?", t[2], t[3], t[4], t[6], t[7]); }
        }
    }

    // push new batch
    bool push(htp_opbatch_req& req, dspqueue_buffer& dbuf, const ggml_hexagon_opbatch* op_batch, uint64_t seq) {
        static_assert(sizeof(htp_opbatch_req) % 8 == 0, "sizeof(htp_opbatch_req) must be multiple of 8");
        static_assert(sizeof(htp_opbatch_rsp) % 8 == 0, "sizeof(htp_opbatch_rsp) must be multiple of 8");
        static_assert(sizeof(htp_buf_desc)    % 8 == 0, "sizeof(htp_buf_desc) must be multiple of 8");
        static_assert(sizeof(htp_tensor)      % 8 == 0, "sizeof(htp_tensor) must be multiple of 8");
        static_assert(sizeof(htp_op_desc)     % 8 == 0, "sizeof(htp_op_desc) must be multiple of 8");
        static_assert(sizeof(htp_prof_desc)   % 8 == 0, "sizeof(htp_prof_desc) must be multiple of 8");

        if (!shm_buf) shm_buf = new ggml_hexagon_shared_buffer(md_sess, shm_blk_size * depth, true /* pinned */);   // memdec
        if (seq - shm_buf->sess->batch_rsp_seq > depth) { return false; }

        const uint32_t slot = (uint32_t) ((seq - 1) % depth);

        req.seq       = seq;
        req.n_bufs    = op_batch->n_bufs;
        req.n_tensors = op_batch->n_tens;
        req.n_ops     = op_batch->n_ops;
        req.md_flags  = opt_md_flags | (op_batch->md_restored ? HTP_MD_SAMEBATCH : 0);
        req.md_rsv    = op_batch->md_gen;   // memdec: plan id for the DSP-side plan reuse
        req.md_pf_vtcm = (uint32_t) op_batch->md_pf;   // memdec: decode reserve of a decode-graph batch, 0 (no prefetch, stock path) for every other batch
        req.md_qcap    = opt_md_qcap;
        req.md_flags2  = opt_md_flags2;
        memcpy(req.md_kvl, opt_md_kvl, sizeof(req.md_kvl));
        memcpy(req.md_vbmask, opt_md_vbmask, sizeof(req.md_vbmask)); req.md_vbcfg = opt_md_vbcfg; req.md_vbrsv = opt_md_ebound ? opt_md_ebound : opt_md_agmin; memcpy(req.md_ebv, opt_md_ebv, sizeof(req.md_ebv));
        req.md_rsv2    = opt_md_fask | (opt_md_t1d << 8) | opt_md_flags3;   // memdec: HTP_MD3_* bits
        req.md_pwr     = opt_md_pwr;   // memdec F1
        req.md_f2      = opt_md_f2;    // memdec F2
        req.md_ring    = opt_md_ring;  // memdec
        req.md_ring_rsv = op_batch->md_multi ? 0u : (1u | (opt_md_sd << 1) | (opt_md_popt << 6) | (opt_md_cwb << 11) | (opt_md_grb << 19) | (opt_md_dv << 28));   // batch kind: bit 0 = decode step; SD: bits 1..5 = static-row placement of the step tables
        req.md_tail    = opt_md_tail;  // memdec TAIL
        req.md_tail2   = opt_md_tail2; // MX: Llama-tree step options (HTP_T2_*)
        req.md_tail2_rsv = opt_md_apoll;   // agent poll word (HTP_APOLL_*)
        req.md_idle    = opt_md_idle;  // memdec Q35IDLE
        req.md_idle_rsv = op_batch->md_rs;   // memdec Q35IDLE (RSPP)
        req.md_leaf    = opt_md_leaf;  // memdec
        req.md_leaf_rsv = opt_md_failinj;
        req.md_selfrun = 0;
        req.md_selfrun_rsv = opt_md_l2 | (opt_md_logout_none ? (1u << 28) : 0u) | (opt_md_l2z << 29);   // L2R bit 28 = step.logits_out none; bits 29..31
        if (opt_md_sr_n && (opt_md_tail & HTP_TAIL_VPROTO) && op_batch->n_ops && !op_batch->md_multi) {   // MDSELFRUN: count the decode batches; the <start>-th one triggers the window
            if (md_sr_seq) GGML_ABORT("ggml-hex: MDSELFRUN: a decode batch after the self-run window (the DSP is %u steps ahead): run with -n <start> + 1\n", opt_md_sr_n);
            if (++md_sr_ndec == opt_md_sr_start) {
                if (!(opt_md_tail & HTP_TAIL_VARM) || !(opt_md_tail & HTP_TAIL_LSLOT) || !(opt_md_idle & HTP_IDLE_LTOKEN) || (size_t) (HTP_SR_HDR + (opt_md_sr_n + 1) * HTP_SR_EW) * 4 > opt_md_lslot_bytes)
                    GGML_ABORT("ggml-hex: MDSELFRUN needs step.varm, step.lslot and step.logits token, and a log of %u entries that fits the L area (%u B)\n", opt_md_sr_n + 1, opt_md_lslot_bytes);
                req.md_selfrun = opt_md_sr_n; md_sr_seq = seq;
                md_sr_t0_us = ggml_time_us(); clock_gettime(CLOCK_REALTIME, &md_sr_rt0); getrusage(RUSAGE_SELF, &md_sr_ru0); getrusage(RUSAGE_THREAD, &md_sr_rt0u);
            }
        }
        if (md_kvt_mirror) {   // (kv_tiled)
            if (op_batch->md_kvw && op_batch->md_multi) md_kvt_epoch++;   // a prefill batch wrote the cache: the next decode FA of each layer rebuilds its shadow
            req.md_kvt_fd = (uint32_t) static_cast<ggml_hexagon_shared_buffer *>(md_kvt_mirror->context)->fd();
            req.md_kvt_cfd = (uint32_t) static_cast<ggml_hexagon_shared_buffer *>(md_kvt_cache->context)->fd();
            req.md_kvt_epoch = md_kvt_epoch;
        }
        req.md_qtab_rsv = op_batch->md_multi ? 0u : opt_md_islot;   // vtcm.islot (decode-kind batches; the DSP carves it only for decode steps)
        req.md_sres = op_batch->md_multi ? 0u : opt_md_sres;        // vtcm.static (decode-kind batches; the DSP carves it only for Qwen3.5 decode steps)
        if (md_qt_fd) { req.md_qtab_fp = opt_md_qtab_fp; req.md_qtab_fd = md_qt_fd; req.md_qtab_bytes = md_qt_bytes; }   // plan stream.table (the buffer is in this batch)
        req.md_tail_rsv = op_batch->md_multi ? 0u : opt_md_arena;   // arena of decode batches // declared diagnostic only (MDALLOWENV): inject a step failure
        if (opt_md_flags2 & HTP_MD2_SPEC) {
            if (md_vs_ban_n < 0) {
                // set by common/sampling.cpp (LLAMA_MDGREEDY) from the -inf logit biases once sampling starts
                const char * b = getenv("GGML_HEXAGON_MDSPEC_BAN");
                if (b) {
                    int n = 0;
                    for (const char * c = b; *c && n < HTP_MD_MAX_BAN;) {
                        char * e = nullptr; long v = strtol(c, &e, 10);
                        if (e == c) break;
                        md_vs_ban[n++] = (int32_t) v;
                        c = (*e == ',') ? e + 1 : e;
                    }
                    md_vs_ban_n = n;
                    GGML_LOG_INFO("ggml-hex: memdec-spec: %d banned tokens for the DSP argmax\n", n);
                }
            }
            req.md_n_ban = md_vs_ban_n > 0 ? (uint32_t) md_vs_ban_n : 0;
            for (uint32_t i = 0; i < req.md_n_ban; i++) req.md_ban[i] = md_vs_ban[i];
        }

        op_cache[slot]   = op_batch->ops;
        start_usec[slot] = ggml_time_us(); dbg_nb[slot] = req.n_bufs; dbg_nt[slot] = req.n_tensors; dbg_no[slot] = req.n_ops;

        const size_t b_size = sizeof(htp_buf_desc)  * req.n_bufs;
        const size_t t_size = sizeof(htp_tensor)    * req.n_tensors;
        const size_t o_size = sizeof(htp_op_desc)   * req.n_ops;
        const size_t p_size = sizeof(htp_prof_desc) * req.n_ops;

        size_t tr_size = 0;
        if (opt_profile == 3) {
            req.n_traces = opt_optrace;
            tr_size = (HTP_MAX_NTHREADS + 1) * req.n_traces * sizeof(htp_trace_desc);
        } else {
            req.n_traces = 0;
        }

        dbuf.ptr      = shm_buf->base() + ((size_t) slot * shm_blk_size);
        dbuf.fd       = shm_buf->fd();
        dbuf.flags    = DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER | DSPQUEUE_BUFFER_FLAG_INVALIDATE_RECIPIENT;
        if ((opt_md_flags2 & HTP_MD2_SPEC) || (opt_md_tail2 & HTP_T2_L2KEEP)) {   // plan step.l2_keep: as the input flags above
            // memdec: the DSP invalidates the batch buffer itself when it reads it (a committed speculative step does not); the reply covers only what the DSP wrote
            // (result words), not the 84 KB of descriptors it only read
            dbuf.flags     = DSPQUEUE_BUFFER_FLAG_FLUSH_SENDER;
            req.md_flags2 |= HTP_MD2_DSPINV;
        }
        dbuf.offset   = (uint8_t*) dbuf.ptr - (uint8_t*) shm_buf->base();
        dbuf.size     = b_size + t_size + o_size + p_size + tr_size;
        if (opt_md_flags || (opt_md_flags2 & HTP_MD2_DECT)) {   // memdec: DECT result words also with all other flags off
            memset((uint8_t *) dbuf.ptr + dbuf.size, 0, HTP_MD_RES_WORDS * sizeof(uint32_t));
            dbuf.size += HTP_MD_RES_WORDS * sizeof(uint32_t);
            v_ptr[slot] = nullptr;
            if ((opt_md_tail & HTP_TAIL_VPROTO) && op_batch->n_ops) {
                v_ptr[slot] = (const volatile uint32_t *) ((uint8_t *) dbuf.ptr + dbuf.size - (HTP_MD_RES_WORDS - HTP_MD_RES_V) * sizeof(uint32_t));
                v_log[slot] = nullptr; v_logn[slot] = 0;
                if (opt_md_tail & HTP_TAIL_LSLOT) v_lbase[slot] = (const uint8_t *) dbuf.ptr + ((dbuf.size + 4095) & ~(size_t) 4095);   // page aligned: the DSP writes vector stores into it
                if (op_batch->n_ops) { const auto & outs = op_batch->ops[op_batch->n_ops - 1].get_outputs(); if (!outs.empty() && outs[0]) { v_log[slot] = outs[0]->data; v_logn[slot] = ggml_nbytes(outs[0]); } }
            }
            if (opt_md_tail & HTP_TAIL_LSLOT) dbuf.size = ((dbuf.size + 4095) & ~(size_t) 4095) + opt_md_lslot_bytes;   // L area behind the result words (page aligned)
        }

        GGML_ASSERT(dbuf.size <= shm_blk_size);

        uint8_t * m_ptr = (uint8_t*) dbuf.ptr;
        uint8_t * b_ptr = m_ptr; m_ptr += b_size;
        uint8_t * t_ptr = m_ptr; m_ptr += t_size;
        uint8_t * o_ptr = m_ptr;

        memcpy(b_ptr, (void *) op_batch->h_bufs.data(), b_size);
        memcpy(t_ptr, (void *) op_batch->h_tens.data(), t_size);
        memcpy(o_ptr, (void *) op_batch->h_ops.data(),  o_size);
        md_batch_manifest(req, op_batch, (const htp_buf_desc *) b_ptr, (const htp_tensor *) t_ptr, (const htp_op_desc *) o_ptr);

        HEX_VERBOSE("ggml-hex: %s opqueue-push batch #%llu : n-bufs %u n-tensors %u n-ops %u vmem %zu : b-size %zu t-size %zu o-size %zu m-size %zu\n",
                shm_buf->sess->c_name(), (unsigned long long) req.seq, req.n_bufs, req.n_tensors, req.n_ops, op_batch->b_vmem,
                b_size, t_size, o_size, (size_t) dbuf.size);

        if (opt_verbose > 1) {
            htp_buf_desc *b = (htp_buf_desc*) b_ptr;
            for (unsigned int i=0; i < req.n_bufs; i++) {
                GGML_LOG_DEBUG("ggml-hex: %s htp-buf #%u : fd %d base %p size %zu\n", shm_buf->sess->c_name(), i,
                            b[i].fd, (void *) b[i].base, (size_t) b[i].size);
            }
            htp_tensor *t = (htp_tensor*) t_ptr;
            for (unsigned int i=0; i < req.n_tensors; i++) {
                GGML_LOG_DEBUG("ggml-hex: %s htp-tensor #%u : bi %u offset %llu size %u : %zu:%zu:%zu:%zu\n",
                            shm_buf->sess->c_name(), i, t[i].bi, (unsigned long long) t[i].data, t[i].size,
                            (size_t) t[i].ne[0], (size_t) t[i].ne[1], (size_t) t[i].ne[2], (size_t) t[i].ne[3]);
            }
        }

        return true;
    }

    // commit word V (plan step.vproto, 9j): the host acquires V (poll with a cache clean+invalidate of its line), then the logits are visible
    uint64_t v_seen = 0;
    int64_t vt_inval = 0, vt_copy = 0, vt_poll = 0, vt_n = 0;   // diagnostics: host time in the L-area read path
    bool v_ok(uint64_t seq) const { return v_seen >= seq; }
    static inline void v_inval(const void * p, size_t n) {
#if defined(__aarch64__)
        const uintptr_t s = (uintptr_t) p & ~(uintptr_t) 63, e = ((uintptr_t) p + n + 63) & ~(uintptr_t) 63;
        for (uintptr_t a = s; a < e; a += 64) asm volatile("dc civac, %0" :: "r"(a) : "memory");
        asm volatile("dsb sy" ::: "memory");
#endif
    }
    uint32_t v_ntok = 0;   // MDTOKLOG: tokens published so far
    void v_tok(uint32_t slot, uint64_t seq, uint32_t tok) {   // token mode: the published token to the sampler
        if (opt_md_toklog) fprintf(stderr, "mdtok %u %u\n", ++v_ntok, tok);
        if (opt_md_tokdirect) {   // host.token_direct: nothing is written into the logits; the sampler takes the token from the environment word, get_tensor skips the copy
            char tb[16]; snprintf(tb, sizeof tb, "%u", tok);
            setenv("GGML_HEXAGON_MDTOKEN", tb, 1);
            md_direct_ptr = v_log[slot];
            v_seen = seq;
            return;
        }
        float * lg = (float *) v_log[slot];
        for (size_t i = 0; i < v_logn[slot] / 4; i++) lg[i] = -INFINITY;
        lg[tok] = 0.0f;   // the greedy sampler (LLAMA_MDGREEDY, -inf biases only) returns tok
        v_seen = seq;
    }
    // MDSELFRUN: the response of the trigger batch (the host slept in dspqueue_read through the window): read the DSP's token log, print it with the step times, deliver the trigger's token
    void sr_finish(uint64_t seq) {
        const int64_t t1 = ggml_time_us(); struct timespec rt1; clock_gettime(CLOCK_REALTIME, &rt1); struct rusage ru1, rt1u; getrusage(RUSAGE_SELF, &ru1); getrusage(RUSAGE_THREAD, &rt1u);
        const uint32_t slot = (uint32_t) ((seq - 1) % depth);
        const uint32_t * L = (const uint32_t *) v_lbase[slot];
        if (!L) GGML_ABORT("ggml-hex: MDSELFRUN: no L area in the trigger batch\n");
        v_inval(L, HTP_SR_HDR * 4);
        if (L[0] != HTP_SR_MAGIC) GGML_ABORT("ggml-hex: MDSELFRUN: the trigger batch %llu answered without a token log (magic %08x): the window did not start (the trigger was not a committed armed step in token mode, see record 133)\n", (unsigned long long) seq, L[0]);
        const uint32_t n = L[1], ne = L[2], end = L[3];
        if (ne == 0 || (size_t) (HTP_SR_HDR + ne * HTP_SR_EW) * 4 > opt_md_lslot_bytes) GGML_ABORT("ggml-hex: MDSELFRUN: bad log header (n %u, entries %u)\n", n, ne);
        v_inval(L, (HTP_SR_HDR + ne * HTP_SR_EW) * 4);
        const uint32_t * E = L + HTP_SR_HDR;
        std::string toks; std::vector<double> dt, ops;
        for (uint32_t i = 0; i < ne; i++) {
            toks += (i ? " " : ""); toks += std::to_string(E[i * HTP_SR_EW]);
            if (i) { dt.push_back((uint32_t) (E[i * HTP_SR_EW + 1] - E[(i - 1) * HTP_SR_EW + 1]) / 19.2); ops.push_back(E[i * HTP_SR_EW + 2] / 19.2); }
        }
        auto med = [](std::vector<double> x) { if (x.empty()) return 0.0; std::sort(x.begin(), x.end()); return x.size() & 1 ? x[x.size() / 2] : 0.5 * (x[x.size() / 2 - 1] + x[x.size() / 2]); };
        double sum = 0; for (double d : dt) sum += d;
        const double cpu_ms = ((ru1.ru_utime.tv_sec - md_sr_ru0.ru_utime.tv_sec) * 1e6 + (ru1.ru_utime.tv_usec - md_sr_ru0.ru_utime.tv_usec) + (ru1.ru_stime.tv_sec - md_sr_ru0.ru_stime.tv_sec) * 1e6 + (ru1.ru_stime.tv_usec - md_sr_ru0.ru_stime.tv_usec)) / 1e3;
        fprintf(stderr, "ggml-hex: MDSELFRUN window: trigger decode #%u (batch %llu), %u steps requested, %u self steps ran, end %u (reason %u)\n", opt_md_sr_start, (unsigned long long) seq, n, ne - 1, end & 0xff, end >> 8);
        fprintf(stderr, "ggml-hex: MDSELFRUN tpot: median %.1f us, mean %.1f us, min %.1f, max %.1f over %zu steps; step ops median %.1f us; window wall %.3f ms (host send -> response), host process cpu %.1f ms in the window\n",
                med(dt), dt.empty() ? 0.0 : sum / dt.size(), dt.empty() ? 0.0 : *std::min_element(dt.begin(), dt.end()), dt.empty() ? 0.0 : *std::max_element(dt.begin(), dt.end()), dt.size(), med(ops), (t1 - md_sr_t0_us) / 1e3, cpu_ms);
        {   // the waiting thread itself (it sleeps in dspqueue_read): cpu and context switches in the window
            const double tc = ((rt1u.ru_utime.tv_sec - md_sr_rt0u.ru_utime.tv_sec) * 1e6 + (rt1u.ru_utime.tv_usec - md_sr_rt0u.ru_utime.tv_usec) + (rt1u.ru_stime.tv_sec - md_sr_rt0u.ru_stime.tv_sec) * 1e6 + (rt1u.ru_stime.tv_usec - md_sr_rt0u.ru_stime.tv_usec)) / 1e3;
            fprintf(stderr, "ggml-hex: MDSELFRUN waiting thread: cpu %.1f ms, voluntary switches %ld, involuntary %ld in the window\n", tc, rt1u.ru_nvcsw - md_sr_rt0u.ru_nvcsw, rt1u.ru_nivcsw - md_sr_rt0u.ru_nivcsw);
        }
        fprintf(stderr, "ggml-hex: MDSELFRUN realtime: send %lld.%06ld response %lld.%06ld (CLOCK_REALTIME s)\n", (long long) md_sr_rt0.tv_sec, md_sr_rt0.tv_nsec / 1000, (long long) rt1.tv_sec, rt1.tv_nsec / 1000);
        fprintf(stderr, "ggml-hex: MDSELFRUN tokens (trigger, then self steps): %s\n", toks.c_str());
        if (getenv("GGML_HEXAGON_MDSELFRUN_DT")) { std::string s; char b[32]; for (double d : dt) { snprintf(b, sizeof b, " %.1f", d); s += b; } fprintf(stderr, "ggml-hex: MDSELFRUN step us:%s\n", s.c_str()); }
        md_sr_done = true;
        if (end != 0) GGML_ABORT("ggml-hex: MDSELFRUN: the window ended early (end %u, reason %u) after %u of %u steps\n", end & 0xff, end >> 8, ne - 1, n);
        const uint32_t tok = E[0];
        if (!v_log[slot] || (size_t) tok * 4 >= v_logn[slot]) GGML_ABORT("ggml-hex: MDSELFRUN: trigger token %u out of range\n", tok);
        v_tok(slot, seq, tok);
    }
    void v_wait(uint64_t seq) {
        if (opt_md_tokdirect) { md_direct_ptr = nullptr; unsetenv("GGML_HEXAGON_MDTOKEN"); }   // a batch that publishes no token leaves the normal path
        if (v_seen >= seq) return;
        const uint32_t slot = (uint32_t) ((seq - 1) % depth);
        const volatile uint32_t * v = v_ptr[slot];
        if (!v) return;
        const uint64_t t0 = ggml_time_us();
        struct { int dummy; } _u; (void) _u;
        for (;;) {
            v_inval((const void *) v, 16);
            if ((*v & 0x7fffffffu) == (uint32_t) seq) {
                if (*v & 0x80000000u) { v_seen = seq; return; }   // failed step: the response carries the status and the failure record (cs 131); no logits to verify
                break;
            }
            if (opt_md_vspin) { const uint64_t ts = ggml_time_us(); while (ggml_time_us() - ts < opt_md_vspin) { asm volatile("yield"); } }
            if (opt_md_vpoll && ggml_time_us() - t0 > 300) std::this_thread::sleep_for(std::chrono::microseconds(opt_md_vpoll));   // the DSP needs ~10 ms per step: a hot poll of a DRAM line only competes with its DMA
            if (opt_md_hangwd && ggml_time_us() - t0 > (uint64_t) opt_md_hangwd * 1000000ull) {   // MDHANGWD also while waiting for V (armed steps have no reply to be overdue): the DSP progress marker, once per step
                static uint64_t hw_seq = ~0ull;
                if (hw_seq != seq) { hw_seq = seq; GGML_LOG_INFO("ggml-hex: V of batch %llu overdue by %u s: DSP progress marker follows\n", (unsigned long long) seq, (unsigned) opt_md_hangwd); progress(seq, nullptr); }
            }
            if (ggml_time_us() - t0 > (uint64_t) md_v_wait_ms() * 1000) { GGML_ABORT("ggml-hex: V protocol: V of batch %llu not published after %.1f ms (V=%u): the DSP did not commit the step\n", (unsigned long long) seq, (ggml_time_us() - t0) / 1e3, (unsigned) *v); }   // the response is consumed next; a response without V is an error (v_check_rsp)
        }
        if (ggml_time_us() - t0 > 2000000) GGML_LOG_INFO("ggml-hex: V protocol: V of batch %llu seen after %.1f ms\n", (unsigned long long) seq, (ggml_time_us() - t0) / 1e3);
        vt_poll += ggml_time_us() - t0;
        v_inval((const void *) v, 16);   // the payload words are read from DRAM after seq was seen there (the DSP flushes a straddling payload line before it stores seq)
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint32_t loc = v[3];   // batch whose L area holds the committed logits (an armed step that ran ahead), or none = the graph's tensor
        const void * lsrc = v_log[slot];
        if (loc != HTP_MD_LSLOT_NONE && (opt_md_idle & HTP_IDLE_LTOKEN)) {   // (plan step.logits token): the armed step published its greedy token, not its logits
            const uint32_t tok = v[1];
            if (v[2] != ~tok || !v_log[slot] || (size_t) tok * 4 >= v_logn[slot]) GGML_ABORT("ggml-hex: memdec step FAILURE code 96 arg 0x%x: V protocol (token mode): batch %llu published token %u / check %08x for %zu logits\n", tok, (unsigned long long) seq, tok, v[2], v_logn[slot] / 4);
            v_tok(slot, seq, tok);
            return;
        }
        if (loc != HTP_MD_LSLOT_NONE) {
            lsrc = v_lbase[(loc - 1) % depth];
            if (!lsrc || !v_log[slot] || v_logn[slot] > opt_md_lslot_bytes) GGML_ABORT("ggml-hex: V protocol: logits located in the L area of batch %u but none is configured / the output tensor does not fit\n", loc);
            const int64_t tc0 = ggml_time_us();
            v_inval(lsrc, v_logn[slot]);
            const int64_t tc1 = ggml_time_us();
            memcpy((void *) v_log[slot], lsrc, v_logn[slot]);   // the graph reads its logits tensor
            const int64_t tc2 = ggml_time_us();
            vt_inval += tc1 - tc0; vt_copy += tc2 - tc1; vt_n++;
            if ((vt_n & 63) == 0) GGML_LOG_INFO("ggml-hex: V read path (avg of %llu): invalidate %.0f us, copy %.0f us, V poll %.0f us\n", (unsigned long long) vt_n, (double) vt_inval / vt_n, (double) vt_copy / vt_n, (double) vt_poll / vt_n);
            lsrc = v_log[slot];
        }
        if ((opt_md_tail & HTP_TAIL_VCHECK) && v_log[slot]) {
            if (loc == HTP_MD_LSLOT_NONE) v_inval(v_log[slot], v_logn[slot]);
            const uint32_t * w = (const uint32_t *) lsrc; uint32_t s = 0, x = 0;
            for (size_t i = 0; i < v_logn[slot] / 4; i++) { s += w[i]; x ^= w[i]; }
            if (s != v[1] || x != v[2]) GGML_ABORT("ggml-hex: V protocol: logits read after V (seq %llu) differ from the logits the DSP published (sum %08x/%08x xor %08x/%08x)\n", (unsigned long long) seq, s, v[1], x, v[2]);
            if ((++v_checked & 31) == 1) GGML_LOG_INFO("ggml-hex: V protocol: %llu batches verified (logits read after V equal the published logits), %zu B\n", (unsigned long long) v_checked, v_logn[slot]);
        }
        v_seen = seq;
    }
    uint64_t v_checked = 0;
    void v_check_rsp(uint64_t seq, bool ok) {
        if (!(opt_md_tail & HTP_TAIL_VPROTO) || !ok) return;
        const uint32_t slot = (uint32_t) ((seq - 1) % depth);
        if (!v_ptr[slot]) return;   // an empty batch (no ops): the DSP publishes no V for it
        if (v_seen < seq) GGML_ABORT("ggml-hex: V protocol: response for batch %llu arrived without the commit word V (V=%u, wait ended after %d polls)\n", (unsigned long long) seq, (unsigned) *v_ptr[slot], 0);
    }

    void pop(htp_opbatch_rsp rsp, dspqueue_buffer dbuf) {
        const uint32_t slot = (uint32_t) ((rsp.seq - 1) % depth);
        dbuf.ptr = shm_buf->base() + ((size_t) slot * shm_blk_size);   // memdec: the reply may cover only part of the slot

        const size_t b_size = sizeof(htp_buf_desc)  * rsp.n_bufs;
        const size_t t_size = sizeof(htp_tensor)    * rsp.n_tensors;
        const size_t o_size = sizeof(htp_op_desc)   * rsp.n_ops;
        const size_t p_size = sizeof(htp_prof_desc) * rsp.n_ops;

        size_t tr_size = 0;
        uint32_t n_traces = 0;
        if (opt_profile == 3) {
            n_traces = opt_optrace;
            tr_size = (HTP_MAX_NTHREADS + 1) * n_traces * sizeof(htp_trace_desc);
        }

        const size_t m_size = b_size + t_size + o_size + p_size + tr_size;
        GGML_ASSERT(m_size <= shm_blk_size);

        if (rsp.status > HTP_STATUS_OK) {   // a non-OK response always names the first failed op (word HTP_MD_RES_WORDS - 53 of the result area: index + 1 | opcode << 16 | status << 24)
            const uint32_t * resf = (const uint32_t *) ((const uint8_t *) dbuf.ptr + m_size);
            const uint32_t bad = (m_size + HTP_MD_RES_WORDS * sizeof(uint32_t) <= shm_blk_size) ? resf[HTP_MD_RES_WORDS - 53] : 0;
            const uint32_t bi = (bad & 0xffff) - 1;
            if ((bad & 0xffff) && (bad >> 24) == (uint32_t) rsp.status && bi < op_cache[slot].size() && bi < rsp.n_ops) {
                htp_opformat fmt(op_cache[slot][bi]);
                GGML_LOG_ERROR("ggml-hex: batch %llu status %s: first failed op #%u of %u, opcode %u, name %s, tensors %s, dims %s, types %s\n", (unsigned long long) rsp.seq, status_to_str(rsp.status),
                               bi, rsp.n_ops, (bad >> 16) & 0xff, op_cache[slot][bi].op_name().c_str(), fmt.names, fmt.dims, fmt.types);
            } else {
                GGML_LOG_ERROR("ggml-hex: batch %llu status %s: the DSP result area names no failed op (word 0x%08x; the op failed outside the step engine's op loop, or the result area was not returned)\n",
                               (unsigned long long) rsp.seq, status_to_str(rsp.status), bad);
            }
            {   // the failure word travels in the response message itself (htp_opbatch_rsp.md_vs_rsv): present even when no result area came back
                const uint32_t fw = rsp.md_vs_rsv;
                if (fw) GGML_LOG_ERROR("ggml-hex: memdec step FAILURE code %u arg 0x%x arg2 0x0 arg3 0x0 (batch %llu, status %s, DSP failure word 0x%08x)\n",   // the declared-failure line devrun recognizes
                                       (fw & 0xa0000000u) ? 140u + (fw & 0xffu) : (fw & 0xffffu), (fw & 0xa0000000u) ? (fw >> 8) & 0x1ffffu : fw >> 16, (unsigned long long) rsp.seq, status_to_str(rsp.status), fw);
                if (fw & 0xa0000000u) GGML_LOG_ERROR("ggml-hex: batch %llu DSP failure word 0x%08x: arena bind failure, reason %u\n", (unsigned long long) rsp.seq, fw, fw & 0xffu);
                else if (fw) GGML_LOG_ERROR("ggml-hex: batch %llu DSP failure word 0x%08x: pf fail code %u (%s %u), step abort site %u\n", (unsigned long long) rsp.seq, fw, fw & 0xffffu,
                                            (fw & 0xffffu) >= 100 && (fw & 0xffffu) < 200 ? "bind reason" : "code", (fw & 0xffffu) >= 100 && (fw & 0xffffu) < 200 ? (fw & 0xffffu) - 100 : (fw & 0xffffu), fw >> 16);
                else GGML_LOG_ERROR("ggml-hex: batch %llu DSP failure word 0: no step failure was recorded (the status comes from an op or from outside the step engine)\n", (unsigned long long) rsp.seq);
            }
        }

        if (opt_md_flags) {
            const uint32_t * res = (const uint32_t *) ((const uint8_t *) dbuf.ptr + m_size);
            const uint32_t n = res[0] < HTP_MD_RES_WORDS ? res[0] : HTP_MD_RES_WORDS - 1;
            static std::vector<std::pair<uint32_t, uint32_t>> md_map;   // memdec: (2-D, 1-D) MB/s/10 per 8 MiB chunk
            static std::vector<uint32_t> md_map3;                          // memdec: D2R shape MB/s/10 per chunk
            static uint32_t md_map_mib = 0;
            static uint32_t mx_nc = 0, mx_mib = 0, mx_bits[4] = { 0, 0, 0, 0 };   // Q4B: memdec-mapx record being assembled
            if (n && getenv("GGML_HEXAGON_MDBENCHDBG")) GGML_LOG_INFO("bench-raw n %u words %08x %08x %08x %08x %08x %08x %08x %08x\n", n, res[1], res[2], res[3], res[4], res[5], res[6], res[7], res[8]);
            for (uint32_t i = 1; i + 3 <= n; i += 4) {
                const uint32_t cs = res[i] >> 16;
                // one record registry, dispatched by number only; before the numbers 150-154 / 186-188 had two meanings
                if (cs == 241) { GGML_LOG_INFO("faxp case %u: %08x %08x %08x\n", res[i] & 0xffff, res[i + 1], res[i + 2], res[i + 3]); continue; }   // stock HMX QK tile words (fax-probe.h), same line as the simulator harness prints
                if (cs == 116) { const uint32_t var = res[i + 1], ran = res[i + 2], bad = res[i + 3]; if (bad == 0xfffffffeu) GGML_ABORT("hwtest H14 not run (reason %u: 1 no norm weight row, 2/3 no weight tensor >= 16 MiB, 4 threads, 5 VTCM; row found %u): a test that did not run ends the run\n", var, ran); else { static const char * arms[4] = { "A gamma-by-UDMA full load", "B gamma-by-L2 full load", "A gamma-by-UDMA stream only", "A gamma-by-UDMA no load" }; GGML_LOG_INFO("hwtest H14 arm %u %s (%u threads): reads %u mismatching-vectors %u initial-udma-vs-l2-mismatch %u %s\n", (var >> 8) & 3, arms[(var >> 8) & 3], var & 0xff, ran, bad, var >> 16, bad ? "STALE" : "PASS"); } continue; }
                if (cs == 117) { GGML_LOG_INFO("hwtest H14 arm %u first mismatch: iteration %u vector %u (row %u B)\n", res[i + 1], res[i + 2], res[i + 3] & 0xffff, res[i + 3] >> 16); continue; }
                if (cs == 118) { GGML_LOG_INFO("hwtest H14 reference word 0x%08x read word 0x%08x, weight stream %u MiB, worker store-clean-udma iterations %u K\n", res[i + 1], res[i + 2], res[i + 3] >> 16, res[i + 3] & 0xffff); continue; }
                if (cs == 119) { GGML_LOG_INFO("bench-dispatch ebv1 0x%x ebv2 0x%x md_flags 0x%x\n", res[i + 1], res[i + 2], res[i + 3]); continue; }
                if (cs == 113) { GGML_LOG_INFO("schedtest debug: issued %u base %u push %u pop %u done-bits 0x%x dmstatus 0x%x\n", res[i + 1] & 0xffff, res[i + 1] >> 16, res[i + 2] & 0xffff, res[i + 2] >> 16, res[i + 3] & 0xff, res[i + 3] >> 8); continue; }
                if (cs >= 120 && cs <= 130) {
                    static const char * nm[] = { "md_signal", "md_wait_ge satisfied", "md_wait_ge_dmpoll satisfied", "HAP_perf_get_qtimer_count", "dmpoll", "md_flush 128 B + syncht", "md_invalidate 128 B + syncht", "syncht", "cross-thread hop (spin)", "DMA 1 KiB push+done+pop", "DMA push only (1 KiB)" };
                    const double ns = res[i + 3] / 19.2e6 * 1e9 / (double) (res[i + 2] ? res[i + 2] : 1);
                    GGML_LOG_INFO("hwtest prim %s%s: %.1f ns per op (%u ops)\n", nm[cs - 120], (cs == 128 && res[i + 1]) ? " (dmpoll wait)" : "", ns, res[i + 2]);
                    continue;
                }
                if (cs >= 182 && cs <= 184) {   // checked HVX compute test, per arm
                    static uint32_t hv[8][8];
                    const uint32_t a = (cs == 182) ? (res[i + 1] >> 24) : (res[i] & 0xff);
                    if (a < 8) {
                        if (cs == 182) { hv[a][0] = res[i] & 0xff; hv[a][1] = (res[i] >> 8) & 0xff; hv[a][2] = res[i + 1] & 0xffffffu; hv[a][3] = res[i + 2]; hv[a][7] = res[i + 3]; }
                        else if (cs == 183) { hv[a][4] = res[i + 1]; hv[a][5] = res[i + 2]; hv[a][6] = res[i + 3]; }
                        else if (hv[a][7] & 2u) { const double mhz = res[i + 1] / 10.0;   // A/B arm (kernels.kvl.gdn): cycles per head call of the default and of the selected variant
                            fprintf(stderr, "ggml-hex: mdhvt-ab arm %u: %u compute threads at %u %% duty, DMA load %s (%u GB/s): %u k iterations of %u calls per kernel; GDN head kernel default %u cycles (%.2f us), selected variant (kernels.kvl.gdn) %u cycles (%.2f us), ratio %.3f; iterations with a difference %u (references of threads differ: %u), DSP core clock %.1f MHz\n",
                                    a, hv[a][0], hv[a][1], (hv[a][7] & 1u) ? "on" : "off", hv[a][7] >> 8, hv[a][3], 4u, hv[a][5], mhz > 0 ? hv[a][5] / mhz : 0.0, hv[a][6], mhz > 0 ? hv[a][6] / mhz : 0.0,
                                    hv[a][5] ? (double) hv[a][6] / hv[a][5] : 0.0, hv[a][4] & 0x7fffffffu, (hv[a][4] >> 31) & 1u, mhz); }
                        else { fprintf(stderr, "ggml-hex: mdhvt arm %u: %u compute threads at %u %% duty, DMA load %s (%u GB/s) for %.1f s: %u k iterations (GDN kernel, 8-row groups, S_v 128), mismatching iterations %u (references of threads differ: %u), mismatching output words %u, iterations with a changed state %u, DSP core clock %.1f MHz\n", a, hv[a][0], hv[a][1], (hv[a][7] & 1u) ? "on" : "off", hv[a][7] >> 8, hv[a][2] / 10.0, hv[a][3], hv[a][4], (hv[a][4] >> 31) & 1u, hv[a][5], hv[a][6], res[i + 1] / 10.0); }
                    }
                    continue;
                }
                if (cs >= 178 && cs <= 181) {   // checked bandwidth test
                    static uint32_t bw[2][12];
                    const uint32_t ph = res[i] & 1;
                    if (cs == 178) { bw[ph][0] = res[i + 1]; bw[ph][1] = res[i + 2]; bw[ph][2] = res[i + 3]; }
                    else if (cs == 179) { bw[ph][3] = res[i + 1]; bw[ph][4] = res[i + 2]; bw[ph][5] = res[i + 3]; }
                    else if (cs == 180) { bw[ph][6] = res[i + 1]; bw[ph][7] = res[i + 2]; }
                    else { bw[ph][8] = res[i + 1]; bw[ph][9] = res[i + 2]; bw[ph][10] = res[i + 3];
                        fprintf(stderr, "ggml-hex: mdbw phase %s: moved %.1f GiB in %.2f s = %.1f GB/s, %u slots of 18432 B, mismatching slots %u (words %u, persistent %u), first bad block %d byte %u; delayed second check: late landing (first bad, second ok) %u, changed after landing (first ok, second bad) %u, both bad %u\n", ph ? "paced 38 GB/s" : "full speed", bw[ph][0] / 1024.0, bw[ph][1] / 1e6, bw[ph][1] ? bw[ph][0] * 1.048576e6 / bw[ph][1] / 1e3 : 0.0, bw[ph][2], bw[ph][3], bw[ph][4], bw[ph][5], (int) bw[ph][6], bw[ph][7], bw[ph][8], bw[ph][9], bw[ph][10]); }
                    continue;
                }
                if (cs == 169 || cs == 215 || cs == 216 || cs == 217 || (cs >= 197 && cs <= 206) || cs == 219 || cs == 220) {   // records outside the 147..175 block (decode FA phase split; armed-step prologue)
                    if (false) { }
                    else if (cs == 220) {   // one cold load at the bind entry (ticks), empty stamp pair (header low 16), agent descriptors in flight at bind entry / exit
                        static double cv[4]; static uint32_t cn = 0, cmax = 0; cv[0] += res[i] & 0xffff; cv[1] += res[i + 1]; cv[2] += res[i + 2]; cv[3] += res[i + 3]; if (res[i + 1] > cmax) cmax = res[i + 1];
                        if (++cn % 96 == 0) fprintf(stderr, "ggml-hex: step bind entry (avg of %u): one cold load %.2f us (max %.2f), empty stamp pair %.2f us; agent descriptors in flight at bind entry %.1f, at exit %.1f\n", cn, cv[1] / 19.2 / cn, cmax / 19.2, cv[0] / 19.2 / cn, cv[2] / cn, cv[3] / cn); }
                    else if (cs == 219) {   // fast-path split, ticks after the body entry (cumulative): batch-kind checks, table checks + miss mask, commit decision, before q_begin
                        static double sv[4]; static uint32_t sn = 0; sv[0] += res[i] & 0xffff; for (int q = 1; q < 4; q++) sv[q] += res[i + q];
                        if (++sn % 96 == 0) fprintf(stderr, "ggml-hex: step bind fast path (avg of %u, us after the body entry, cumulative): batch-kind checks %.1f, table checks + miss mask %.1f, commit decision %.1f, before q_begin %.1f\n", sn, sv[0] / 19.2 / sn, sv[1] / 19.2 / sn, sv[2] / 19.2 / sn, sv[3] / 19.2 / sn); }
                    else if (cs >= 203 && cs <= 206) {   // fast-path hits, path split, workers and chain during the bind (md_q_start_batch)
                        static double bv[4][3]; static uint32_t bn = 0, bp[3], bh = 0, bf = 0, bw = 0, bwo = 0, bidle = 0, bcm = 0;
                        if (cs == 203) { bh = res[i + 1]; bf = res[i + 2]; bw = res[i + 3] & 0xff; bwo = (res[i + 3] >> 8) & 0xff; bcm = res[i + 3] >> 16; }
                        else for (int j = 0; j < 3; j++) bv[cs - 203][j] += res[i + 1 + j];
                        if (cs == 204) bp[(res[i] & 0xffff) < 3 ? (res[i] & 0xffff) : 0]++;
                        if (cs == 205 && res[i + 1] == 0 && res[i + 2] == 0 && res[i + 3] == 0) bidle++;
                        if (cs == 206 && ++bn % 96 == 0) fprintf(stderr, "ggml-hex: step bind (avg of %u batches): fast-path hits %u (of them re-committing the tile bases %u), full binds %u (cumulative); paths of these batches: fast %u full %u none %u; last miss mask 0x%x, OR of all misses 0x%x (1 not bound, 2 no table, 4 plan id 0, 8 bound id != plan id, 16 n_plan != bound n_plan) | us: path part %.1f, q_begin %.1f, bind total %.1f | workers: jobs published during the bind %.2f, in the last job at entry %.2f, at exit %.2f, batches with all workers idle throughout %u | chain during the bind: completed %.1f, issued %.1f, in flight at exit %.1f descriptors\n", bn,
                            bh, bcm, bf, bp[1], bp[2], bp[0], bw, bwo, bv[1][0] / 19.2 / bn, bv[1][1] / 19.2 / bn, bv[1][2] / 19.2 / bn, bv[2][0] / bn, bv[2][1] / bn, bv[2][2] / bn, bidle, bv[3][0] / bn, bv[3][1] / bn, bv[3][2] / bn); }
                    else if (cs == 202) { static double dv[3]; static uint32_t dn = 0; for (int j = 0; j < 3; j++) dv[j] += res[i + 1 + j];   // FA-thread dmlink split (cycles)
                        if (++dn % 96 == 0) fprintf(stderr, "ggml-hex: decode FA descriptor links per step (avg of %u): %.1f links, release %.0f cycles/link, dmlink %.0f cycles/link\n", dn, dv[2] / dn, dv[2] ? dv[0] / dv[2] : 0.0, dv[2] ? dv[1] / dv[2] : 0.0); }
                    else if (cs >= 197 && cs <= 201) { static double gv[5][3]; static uint32_t gn = 0; for (int j = 0; j < 3; j++) gv[cs - 197][j] += res[i + 1 + j];   // batch_begin split (197 / 198), FA glue (199 / 200)
                        if (cs == 201 && ++gn % 96 == 0) fprintf(stderr, "ggml-hex: batch_begin split per step (avg of %u, us): checks %.1f, reserve layout %.1f, plan reuse %.1f, state refresh %.1f, record reset %.1f, step bind %.1f | decode FA glue: prefetch pushes %.1f, HMX pushes %.1f, slopes + 1/l %.1f, O store %.1f (prefetch K/V pushes %.1f, mask pushes %.1f) | decode FA op setup to the main loop %.1f, after the main loop %.1f\n", gn,
                            gv[0][0] / 19.2 / gn, gv[0][1] / 19.2 / gn, gv[0][2] / 19.2 / gn, gv[1][0] / 19.2 / gn, gv[1][1] / 19.2 / gn, gv[1][2] / 19.2 / gn, gv[2][0] / 19.2 / gn, gv[2][1] / 19.2 / gn, gv[2][2] / 19.2 / gn, gv[3][0] / 19.2 / gn, gv[3][1] / 19.2 / gn, gv[3][2] / 19.2 / gn, gv[4][0] / 19.2 / gn, gv[4][1] / 19.2 / gn); }
                    else if (cs == 216 || cs == 217) { static double pv[4]; static uint32_t pn = 0; if (cs == 216) { pv[0] += res[i + 1]; pv[1] += res[i + 2]; pv[2] += res[i + 3]; } else { pv[3] += res[i + 1];   // armed-step prologue split
                        if (++pn % 96 == 0) fprintf(stderr, "ggml-hex: armed step prologue (avg of %u, us): l2fetch + kv drain %.1f, wakeups %.1f, pf_init + batch_begin (step bind) + arena rearm + bind %.1f, loop init %.1f\n", pn, pv[0] / 19.2 / pn, pv[1] / 19.2 / pn, pv[2] / 19.2 / pn, pv[3] / 19.2 / pn); } }
                    else if (cs == 169 || cs == 215) { static double fv[6]; static uint32_t fn2 = 0; const int o = cs == 169 ? 0 : 3; for (int j = 0; j < 3; j++) fv[o + j] += res[i + 1 + j];   // decode HMX FA phase split
                        if (cs == 215 && ++fn2 % 96 == 0) fprintf(stderr, "ggml-hex: decode FA phases per step (avg of %u steps, us): K interleave %.1f, V interleave %.1f, softmax+D %.1f, HMX pops %.1f, Q load %.1f, block iterations %.1f\n", fn2, fv[0] / 19.2 / fn2, fv[1] / 19.2 / fn2, fv[2] / 19.2 / fn2, fv[3] / 19.2 / fn2, fv[4] / 19.2 / fn2, fv[5] / fn2); }
                    continue;
                }
                if ((cs >= 147 && cs <= 175) || cs == 185 || cs == 191 || cs == 194 || cs == 222 || cs == 226) {   // 222 = conv thread_a split // OB: record 185 (op starts) is handled in this block // Qwen3.5 step engine (MDDECT): dry time by op class (147), in-flight histogram (148), end time of every op (149), hooks (150); averaged over the batches, printed every 96th
                    static double q_side[32], q_sidec[32]; static double q_cls[32], q_bin[2][8], q_op[400], q_os[400], q_own[33], q_rs[32][5], q_ctr[32][8], q_cr[400], q_busy[8]; static uint32_t q_n = 0, q_nops = 0, q_hooks = 0; static uint64_t q_steal = 0, q_why[8] = { 0 }; static double q_push = 0, q_busy_a = 0; static uint64_t q_npush = 0;
                    if (cs == 147) { for (uint32_t j = 0; j < 3; j++) q_cls[(res[i] & 0xffff) + j] += res[i + 1 + j] / 19.2; }
                    else if (cs == 148) { const uint32_t a = (res[i] >> 8) & 0xff, b = res[i] & 0xff; for (uint32_t j = 0; j < 3 && b + j < 8; j++) q_bin[a][b + j] += res[i + 1 + j] / 19.2; }
                    else if (cs == 149) { const uint32_t o = res[i] & 0xffff; for (uint32_t j = 0; j < 3 && o + j < 400; j++) { q_op[o + j] += res[i + 1 + j] / 19.2; if (res[i + 1 + j] && o + j + 1 > q_nops) q_nops = o + j + 1; } }
                    else if (cs == 153) { const uint32_t c = res[i] & 0xffff; q_ctr[c][0] += res[i + 1] / 19.2; q_ctr[c][1] += res[i + 2] / 19.2; q_ctr[c][2] += res[i + 3] / 19.2; }
                    else if (cs == 154) { const uint32_t c = res[i] & 0xffff; q_ctr[c][3] += res[i + 1] / 19.2; q_ctr[c][4] += res[i + 2] / 19.2; q_ctr[c][6] += res[i + 3] / 19.2; }
                    else if (cs == 194) { const uint32_t c = res[i] & 0xffff; if (c < 32) { q_side[c] += res[i + 1] / 19.2; q_sidec[c] += res[i + 2] / 19.2; } }   // side-queue DMA time by op class
                    else if (cs == 191) { const uint32_t c = res[i] & 0xffff; for (uint32_t j = 0; j < 3 && c + j < 33; j++) q_own[c + j] += res[i + 1 + j] / 19.2; }   // dry by the causing consumer
                    else if (cs == 185) { const uint32_t o = res[i] & 0xffff; for (uint32_t j = 0; j < 3 && o + j < 400; j++) q_os[o + j] += res[i + 1 + j] / 19.2; }   // op start stamps
                    else if (cs == 155) { const uint32_t o = res[i] & 0xffff; for (uint32_t j = 0; j < 3 && o + j < 400; j++) q_cr[o + j] += (double) (int32_t) res[i + 1 + j]; }
                    else if (cs == 156) { for (uint32_t j = 0; j < 3; j++) q_busy[j] += res[i + 1 + j] / 19.2; }
                    else if (cs == 157) { for (uint32_t j = 0; j < 2; j++) q_busy[3 + j] += res[i + 1 + j] / 19.2; }
                    else if (cs == 151) { const uint32_t c = res[i] & 0xffff; q_rs[c][0] += res[i + 1] / 19.2; q_rs[c][1] += res[i + 2] / 19.2; q_rs[c][2] += res[i + 3] / 19.2; }
                    else if (cs == 152) { const uint32_t c = res[i] & 0xffff; q_rs[c][3] += res[i + 1] / 19.2; q_rs[c][4] += res[i + 2] / 19.2; }
                    else if (cs == 158) { q_push += res[i + 1] / 19.2; q_npush += res[i + 2]; q_why[0] += res[i + 3] & 0xffff; q_why[1] += res[i + 3] >> 16; }
                    else if (cs == 159) { q_why[2] += res[i + 1]; q_why[3] += res[i + 2]; q_why[4] += res[i + 3]; }
                    else if (cs == 160) { q_why[5] += res[i + 1]; }
                    else if (cs == 161) { static double wn[5], wc[5], wt[5]; static uint32_t wbatches = 0; const uint32_t k = res[i] & 0xff; wn[k] += res[i + 1] / 19.2; wc[k] += res[i + 2] / 19.2; wt[k] += res[i + 3];
                        if (k == 4 && ++wbatches % 96 == 0) { std::string e = "per worker, us/step: cursor|fetch, tile call, tiles:"; char t4[96]; for (int j = 0; j < 5; j++) { snprintf(t4, sizeof t4, " w%d %.0f|%.0f|%.0f (%.3f us per tile outside the call)", j, wn[j] / wbatches, wc[j] / wbatches, wt[j] / wbatches, wt[j] > 0 ? wn[j] / wt[j] : 0.0); e += t4; } fprintf(stderr, "ggml-hex: %s\n", e.c_str()); } }
                    else if (cs == 163) { static double cc[5], ca[5], cb[5], cn[5]; static uint32_t cbat = 0; const uint32_t k = res[i] & 0xff; cn[k] += (res[i] >> 8) & 0xff; cc[k] += res[i + 1] / 19.2; ca[k] += res[i + 2] / 19.2; cb[k] += res[i + 3] / 19.2;
                        if (k == 4 && ++cbat % 96 == 0) { std::string e = "conv unit per worker, us/step: cursor(incl. waits) | thread_a | thread_b | units:"; char t6[128]; for (int j = 0; j < 5; j++) { snprintf(t6, sizeof t6, " w%d %.1f|%.1f|%.1f|%.1f", j, cc[j] / cbat, ca[j] / cbat, cb[j] / cbat, cn[j] / cbat); e += t6; } fprintf(stderr, "ggml-hex: %s\n", e.c_str()); } }
                    else if (cs == 226) { static double d7[9]; static uint32_t d7b = 0; const uint32_t k = res[i] & 0xff; for (uint32_t j = 0; j < 3 && k + j < 8; j++) d7[k + j] += res[i + 1 + j]; if (k == 6 && ++d7b % 96 == 0) fprintf(stderr, "ggml-hex: mdgemv-d7 per batch (ops): plain x arena %.1f | copy %.1f, swiglu in place %.1f | copy %.1f; persistent units %.1f, fork-joins saved %.1f; tail tiles claimed %.1f, owner waits %.1f\n", d7[0] / d7b, d7[1] / d7b, d7[2] / d7b, d7[3] / d7b, d7[4] / d7b, d7[5] / d7b, d7[6] / d7b, d7[7] / d7b); }   // (record 226)
                    else if (cs == 222) { static double sw[5], sc[5], ss[5]; static uint32_t sbat = 0; const uint32_t k = res[i] & 0xff; if (k < 5) { sw[k] += res[i + 1] / 19.2; sc[k] += res[i + 2] / 19.2; ss[k] += res[i + 3] / 19.2; }
                        if (k == 4 && ++sbat % 96 == 0) { std::string e = "conv thread_a split per worker, us/step: input waits | window+conv | silu:"; char t7[96]; for (int j = 0; j < 5; j++) { snprintf(t7, sizeof t7, " w%d %.1f|%.1f|%.1f", j, sw[j] / sbat, sc[j] / sbat, ss[j] / sbat); e += t7; } fprintf(stderr, "ggml-hex: %s\n", e.c_str()); } }
                    else if (cs == 170) { fprintf(stderr, "ggml-hex: mdtrace %u %u %u %u\n", res[i] & 0xffff, res[i + 1], res[i + 2], res[i + 3]); md_trc_rx_chunks++; }
                    else if (cs == 174) { static uint32_t pt[12], pb = 0; static bool pdone = false; const uint32_t k = res[i] & 0xffff;
                        if (k < 4) { pt[k * 3] = res[i + 1]; pt[k * 3 + 1] = res[i + 2]; pt[k * 3 + 2] = res[i + 3]; } else { pb = res[i + 1]; if (!pdone) { pdone = true; fprintf(stderr, "ggml-hex: mdpace cycle-counter read costs %u cycles, qtimer read (HAP_perf_get_qtimer_count) %.1f cycles\n", res[i + 3] & 0xff, (res[i + 3] >> 8) / 16.0); static const char * nm[6] = { "flood", "steady 1 per 0.25 us", "bursts 4 per 1 us", "bursts 8 per 2 us", "depth-limited 28", "step-like 4 per 1.1 us" };
                            for (int r2 = 0; r2 < 2; r2++) for (int v = 0; v < 6; v++) fprintf(stderr, "ggml-hex: mdpace round %d %-24s %u descriptors %.1f MB in %.1f us = %.1f GB/s\n", r2, nm[v], res[i + 2], pb * 1024.0 / 1e6, pt[r2 * 6 + v] / 19.2, pb * 1024.0 / (pt[r2 * 6 + v] / 19.2) / 1e3); } } }
                    else if (cs == 175) { static double hk[4][12]; static uint32_t hn = 0; const uint32_t c = (res[i] >> 4) & 0xf, part = res[i] & 0xf; if (c < 4) {
                            if (part == 0) { hk[c][0] += res[i + 1]; hk[c][1] += res[i + 2]; hk[c][2] += res[i + 3]; } else if (part == 1) { hk[c][3] += res[i + 1]; hk[c][4] += res[i + 2]; hk[c][5] += res[i + 3]; }
                            else if (part == 2) { hk[c][6] += res[i + 1]; hk[c][7] += res[i + 2]; hk[c][8] += res[i + 3]; } else { hk[c][9] += res[i + 1]; hk[c][10] += res[i + 2]; hk[c][11] += res[i + 3]; if (c == 3 && ++hn % 96 == 0) {
                                static const char * cn[4] = { "issuing call in a GEMV op", "non-issuing call in a GEMV op", "issuing call elsewhere", "non-issuing call elsewhere" };
                                for (int cc = 0; cc < 4; cc++) { const double n = hk[cc][0] > 0 ? hk[cc][0] : 1; fprintf(stderr, "ggml-hex: agent hook %-28s calls/step %.0f desc/call %.2f | cycles per call: total %.0f = dmpoll %.0f + retire %.0f + diag %.0f + flags %.0f + l2fetch %.0f + program %.0f (of it pushes %.0f; per descriptor: item loads and checks before the push %.0f, bookkeeping after it %.0f)\n", cn[cc], hk[cc][0] / hn, hk[cc][1] / n, hk[cc][2] / n, hk[cc][3] / n, hk[cc][4] / n, hk[cc][5] / n, hk[cc][6] / n, hk[cc][7] / n, hk[cc][8] / n, hk[cc][9] / n, hk[cc][10] / n, hk[cc][11] / n); } } } } }
                    else if (cs == 172) { }
                    else if (cs == 168) { static double fw = 0, fp = 0, fo = 0; static uint32_t fn = 0; fw += res[i + 1]; fp += res[i + 2]; fo += res[i + 3];   // decode HMX FA DMA pops
                        if (++fn % 96 == 0) fprintf(stderr, "ggml-hex: decode FA DMA pops per step (avg of %u steps): wait %.1f us in %.1f pops over %.1f FA ops\n", fn, fw / 19.2 / fn, fp / fn, fo / fn); }
                    else if (cs == 173) { fprintf(stderr, "ggml-hex: mdtrace %u %u %u %u\n", (res[i] & 0xffff) + 65536u, res[i + 1], res[i + 2], res[i + 3]); md_trc_rx_chunks++; }
                    else if (cs == 171) { fprintf(stderr, "ggml-hex: mdtrace-header events %u recorded %u target-step %u\n", res[i + 1], res[i + 2], res[i + 3]); md_trc_rx_hdr = true; md_trc_rx_ne = res[i + 2]; }
                    else if (cs >= 164 && cs <= 167) { static double dv[4][3]; static uint32_t dn = 0; const uint32_t k = cs - 164; for (int j = 0; j < 3; j++) dv[k][j] += res[i + 1 + j];
                        if (cs == 167 && ++dn % 96 == 0) { fprintf(stderr, "ggml-hex: stamps per step (us; avg of %u steps): prologue commit-loop %.1f q_begin-memsets %.1f q_begin-gops-loop %.1f | FA op: unit(extra work_queue_run) %.1f total %.1f n %.1f | conv op: total %.1f busiest-worker %.1f n %.1f | post: after-ops..batch_end %.1f rest %.1f\n", dn,
                            dv[0][0] / 19.2 / dn, dv[0][1] / 19.2 / dn, dv[0][2] / 19.2 / dn, dv[1][0] / 19.2 / dn, dv[1][1] / 19.2 / dn, dv[1][2] / dn, dv[2][0] / 19.2 / dn, dv[2][1] / 19.2 / dn, dv[2][2] / dn, dv[3][0] / 19.2 / dn, dv[3][1] / 19.2 / dn); } }
                    else if (cs == 162) { static double of[40], ol[40], oe[40]; static uint32_t ob = 0; const uint32_t o = res[i] & 0xffff; if (o < 40) { of[o] += res[i + 1] / 19.2; ol[o] += res[i + 2] / 19.2; oe[o] += res[i + 3] / 19.2; }
                        if (o == 39 && ++ob % 96 == 0) { std::string e = "per op (first tile start / last tile end / op end, us after the op start, averaged):"; char t5[96]; for (int j = 0; j < 40; j++) if (ol[j] > 0) { snprintf(t5, sizeof t5, " %d:%.1f/%.1f/%.1f", j, of[j] / ob, ol[j] / ob, oe[j] / ob); e += t5; } fprintf(stderr, "ggml-hex: %s\n", e.c_str()); } }
                    else { q_hooks += res[i + 1]; q_steal = res[i + 2]; q_busy_a += res[i + 3] / 19.2; if (++q_n % 96 == 0) {
                        { std::string e = "agent blocked on counter c0..c4,main by class (us/step):"; char t3[96]; for (int k = 0; k < 24; k++) { double sm = 0; for (int j = 0; j < 8; j++) sm += q_ctr[k][j]; if (sm / q_n < 5) continue; snprintf(t3, sizeof t3, " %d:%.0f/%.0f/%.0f/%.0f/%.0f/%.0f", k, q_ctr[k][0] / q_n, q_ctr[k][1] / q_n, q_ctr[k][2] / q_n, q_ctr[k][3] / q_n, q_ctr[k][4] / q_n, q_ctr[k][6] / q_n); e += t3; }
                          e += " | worker busy in tile kernels us/step:"; for (int j = 0; j < 5; j++) { snprintf(t3, sizeof t3, " %.0f", q_busy[j] / q_n); e += t3; }
                          e += " | landed-ahead descriptors at op start (planned ops):"; for (int k = 0; k < 400; k++) if (q_cr[k] != 0) { snprintf(t3, sizeof t3, " %d:%.0f", k, q_cr[k] / q_n); e += t3; }   /* every planned op (lm_head lead-), was the first 60 */
                          fprintf(stderr, "ggml-hex: %s\n", e.c_str()); }
                        { std::string e = "dry us/step by class (issuing/blocked-counter/blocked-ordinal/ring-full/other):"; char t2[96]; for (int k = 0; k < 24; k++) if (q_rs[k][0] + q_rs[k][1] + q_rs[k][2] + q_rs[k][3] + q_rs[k][4] > 0) { snprintf(t2, sizeof t2, " %d:%.0f/%.0f/%.0f/%.0f/%.0f", k, q_rs[k][0] / q_n, q_rs[k][1] / q_n, q_rs[k][2] / q_n, q_rs[k][3] / q_n, q_rs[k][4] / q_n); e += t2; } fprintf(stderr, "ggml-hex: %s\n", e.c_str()); }
                        std::string a = "dry us/step by class:", b = "in-flight us/step layers:", c = "lm_head:", d = "op end us (avg):";
                        char t[48]; for (int k = 0; k < 24; k++) { snprintf(t, sizeof t, " %d:%.0f", k, q_cls[k] / q_n); a += t; }
                        for (int k = 0; k < 8; k++) { snprintf(t, sizeof t, " %.0f", q_bin[0][k] / q_n); b += t; snprintf(t, sizeof t, " %.0f", q_bin[1][k] / q_n); c += t; }
                        for (uint32_t k = 0; k < q_nops; k++) { snprintf(t, sizeof t, " %u:%.0f", k, q_op[k] / q_n); d += t; }
                        { std::string o4 = "side-queue DMA busy us/step by op class (queue-us):"; for (int k = 0; k < 32; k++) if (q_side[k] / q_n >= 0.5) { snprintf(t, sizeof t, " %d:%.0f(%.0f)", k, q_side[k] / q_n, q_sidec[k] / q_n); o4 += t; } fprintf(stderr, "ggml-hex: %s\n", o4.c_str()); }   // record 194
                        { std::string o3 = "dry us/step by causing consumer op class:"; for (int k = 0; k < 33; k++) if (q_own[k] / q_n >= 0.5) { snprintf(t, sizeof t, " %d:%.0f", k, q_own[k] / q_n); o3 += t; } fprintf(stderr, "ggml-hex: %s\n", o3.c_str()); }   // record 191 (32 = worker between jobs)
                        { std::string o2 = "op start us (avg):"; bool any = false; for (uint32_t k = 0; k < q_nops; k++) { if (q_os[k] != 0) any = true; snprintf(t, sizeof t, " %u:%.0f", k, q_os[k] / q_n); o2 += t; } if (any) fprintf(stderr, "ggml-hex: %s\n", o2.c_str()); }   // record 185
                        fprintf(stderr, "ggml-hex: q35 step engine (avg of %u steps, hooks/step %u, tiles computed by the agent %llu in total; agent hook busy %.0f us/step, in pushes %.0f us/step = %.0f ns per descriptor; steal attempts per step: no tile ctx %llu, not a GEMV %llu, plan mismatch %llu, credit<12 %llu, claimed %llu, stolen %llu)\n  %s\n  %s\n  %s\n  %s\n", q_n, q_hooks / q_n, (unsigned long long) q_steal, q_busy_a / q_n, q_push / q_n, q_push * 1000.0 / (q_npush ? q_npush : 1), (unsigned long long) (q_why[0] / q_n), (unsigned long long) (q_why[1] / q_n), (unsigned long long) (q_why[2] / q_n), (unsigned long long) (q_why[3] / q_n), (unsigned long long) (q_why[4] / q_n), (unsigned long long) (q_why[5] / q_n), a.c_str(), b.c_str(), c.c_str(), d.c_str()); } }
                    if (cs != 185) continue;   // 185 (op starts) also feeds the op start / end printer below (one record, one layout)
                }
                if (cs == 132) {   // continued stream (plan stream.xcont under stream.sched): reported when it changes and every 32nd batch
                    static uint32_t last_f = ~0u, last_d = ~0u, cnt = 0;
                    if (res[i + 2] != last_f || res[i + 3] != last_d || (++cnt & 31) == 0) GGML_LOG_INFO("ggml-hex: memdec step stream: step %u continued %u fresh starts %u explicit releases %u\n", res[i] & 0xffff, res[i + 1], res[i + 2], res[i + 3]);
                    last_f = res[i + 2]; last_d = res[i + 3];
                    continue;
                }
                if (cs == 137) {   // per-op stream completion times (us after the begin of the step), averaged; dumped once after 96 records of op 0
                    static double gt[256]; static uint32_t gn[256]; static uint32_t seen0 = 0;
                    const uint32_t g0 = res[i] & 0xffff;
                    for (int j = 0; j < 3; j++) { gt[g0 + j] += res[i + 1 + j] / 19.2; gn[g0 + j]++; }
                    if (g0 == 0 && ++seen0 == 96) { std::string s; for (int q = 0; q < 256; q++) { if (!gn[q]) continue; char b[32]; snprintf(b, sizeof b, " %d:%.0f", q, gt[q] / gn[q]); s += b; }   /* every planned op (was the first 84) */ GGML_LOG_INFO("ggml-hex: stream completion us after step begin (avg of 96):%s\n", s.c_str()); }
                    continue;
                }
                if (cs == 210) {   // declared diagnostic MDFAILINJ=4:<step>: differential replay of the step's descriptor list, median step time per variant (ticks, 19.2 MHz), list KiB, small DMAs
                    static const char * vn[] = { "list alone", "+ small 128-B DMAs (20 us)", "+ 4 HVX GEMV threads on the ring", "+ both" };
                    GGML_LOG_INFO("ggml-hex: step replay %s: %.3f ms = %.2f GB/s (%u KiB per step; small DMAs %u)\n", vn[res[i] & 3], res[i + 1] / 19.2e3, (double) res[i + 2] * 1024.0 / (res[i + 1] / 19.2e6) / 1e9, res[i + 2], res[i + 3]);
                    continue;
                }
                if (cs == 211) {   // declared diagnostic MDFAILINJ=4:<step>: the same list on k chains (k in bits 4-7 of the id, bit 0 = contiguous slices): median step time of 8 steps
                    GGML_LOG_INFO("ggml-hex: step replay k=%u chains %s: %.3f ms = %.2f GB/s (%u KiB per step)\n", (res[i] >> 4) & 15, (res[i] & 1) ? "contiguous" : "interleaved", res[i + 1] / 19.2e3, (double) res[i + 2] * 1024.0 / (res[i + 1] / 19.2e6) / 1e9, res[i + 2]);
                    continue;
                }
                if (cs == 218) {   // declared diagnostic MDFAILINJ=6:<step>: the step's list over 3 s, phase 0 back to back, phase 1 with an idle gap (us in word 3 of the window records)
                    const uint32_t ph = (res[i] >> 8) & 0xff, ix = res[i] & 0xff;
                    if (ix == 0xff) GGML_LOG_INFO("ggml-hex: drift replay phase %u: %u replays in %.3f s, %u KiB per replay\n", ph, res[i + 1], res[i + 2] / 19.2e6, res[i + 3]);
                    else if (ix < 16) GGML_LOG_INFO("ggml-hex: drift replay phase %u replay %u: %.3f ms (ends at %.3f s)\n", ph, ix, res[i + 1] / 19.2e3, res[i + 2] / 19.2e6);
                    else GGML_LOG_INFO("ggml-hex: drift replay phase %u window %u (%u ms each, gap %u us): median %.3f ms of %u replays\n", ph, ix - 16, 250u, res[i + 3], res[i + 1] / 19.2e3, res[i + 2]);
                    continue;
                }
                if (cs == 213) {   // destination control: variant (bits 8-11), chains (bits 4-7)
                    static const char * vn3[] = { "in-situ forms, ring cells (ideal)", "stock rows stride 640, ring cells (overlap)", "stock rows stride 640, own regions (no overlap)", "576-B rows stride 576, own regions", "1-D, own regions", "true 2-D 576-B rows stride 576, own regions" };
                    GGML_LOG_INFO("ggml-hex: control replay %s k=%u: %.3f ms = %.2f GB/s\n", vn3[(res[i] >> 8) & 7], (res[i] >> 4) & 15, res[i + 1] / 19.2e3, (double) res[i + 2] * 1024.0 / (res[i + 1] / 19.2e6) / 1e9);
                    continue;
                }
                if (cs == 212) {   // declared diagnostic: stock-shaped replay (shape, chains, depth class): median step time of 8 steps
                    static const char * sn[] = { "in-situ forms", "stock 576-B rows (dst stride 640)", "4-KiB rows", "1-D" };
                    GGML_LOG_INFO("ggml-hex: stock replay %s k=%u depth %s: %.3f ms = %.2f GB/s\n", sn[(res[i] >> 8) & 3], (res[i] >> 4) & 15, (res[i] & 1) ? "stock" : "200", res[i + 1] / 19.2e3, (double) res[i + 2] * 1024.0 / (res[i + 1] / 19.2e6) / 1e9);
                    continue;
                }
                if (cs == 149) {   // MDDECT: interpreter cost of the FA unit: core cycles per md_ss_next call that returned a K/V item without blocking (2112 MHz), calls per step
                    static double cyc = 0, cal = 0; static uint32_t cn = 0;
                    cyc += res[i + 1]; cal += res[i + 2]; if (++cn % 96 == 0 && cal > 0) GGML_LOG_INFO("ggml-hex: FA unit interpreter (avg of %u steps): %.0f cycles per K/V call = %.3f us, %.0f unblocked K/V calls per step\n", cn, cyc / cal, cyc / cal / 2112.0, cal / cn);
                    continue;
                }
                if (cs == 148) {   // MDDECT: cost of the agent per issued descriptor: whole hook calls that issued (cycles at 2112 MHz) and the push alone
                    static double hc = 0, hn = 0, pc = 0; static uint32_t an = 0;
                    hc += res[i + 1]; hn += res[i + 2]; pc += res[i + 3] / 1000.0; if (++an % 96 == 0 && hn > 0) GGML_LOG_INFO("ggml-hex: agent cost (avg of %u steps): %.0f cycles = %.3f us per descriptor over the hook calls that issued (%.0f descriptors per step); the push alone %.0f cycles = %.3f us\n", an, hc / hn, hc / hn / 2112.0, hn / an, pc / an, pc / an / 2112.0);
                    continue;
                }
                if (cs == 147) {   // MDDECT: the schedule interpreter's cost per tile: core cycles per md_ss_next call that did not block (2112 MHz)
                    static double cyc = 0, cal = 0; static uint32_t cn = 0;
                    cyc += res[i + 1]; cal += res[i + 2]; if (++cn % 96 == 0 && cal > 0) GGML_LOG_INFO("ggml-hex: schedule interpreter (avg of %u steps): %.0f cycles per tile call = %.3f us, %.0f unblocked tile calls per step\n", cn, cyc / cal, cyc / cal / 2112.0, cal / cn);
                    continue;
                }
                if (cs == 214 && rsp.n_ops >= 12 && rsp.n_ops <= op_cache[slot].size()) {   // MDDECT: end time (us after the begin of the step) of the last 12 ops of the batch, averaged over 96 batches, with the op names
                    static double tt[12]; static uint32_t tn = 0;
                    const uint32_t first = rsp.n_ops - 12, d = (res[i] & 0xffff) - first;
                    if (d <= 9) {
                        for (int j = 0; j < 3; j++) tt[d + j] += res[i + 1 + j];
                        if (d == 9 && ++tn == 96) {
                            std::string s; for (int q = 0; q < 12; q++) { char b[96]; snprintf(b, sizeof b, " #%u %s:%.0f", first + q, op_cache[slot][first + q].op_name().c_str(), tt[q] / 19.2 / tn); s += b; }
                            GGML_LOG_INFO("ggml-hex: tail op end us after step begin (avg of %u):%s\n", tn, s.c_str());
                        }
                    }
                    continue;
                }
                if (cs == 146) {   // MDDECT: end time (us after the begin of the step) of ops 0..39, summed over steps, printed after 96 steps
                    static double ot[48]; static uint32_t on = 0; const uint32_t o0 = res[i] & 0xffff;
                    for (int j = 0; j < 3; j++) ot[o0 + j] += res[i + 1 + j];
                    if (o0 == 39 && ++on == 96) { std::string s; for (int q = 0; q < 40; q++) { char b[24]; snprintf(b, sizeof b, " %d:%.0f", q, ot[q] / 19.2 / on); s += b; } GGML_LOG_INFO("ggml-hex: op end us after step begin (avg of 96):%s\n", s.c_str()); }
                    continue;
                }
                if (cs == 145) {   // MDDECT: edges into the nearly-dry state (first events of the step): issued item index (relative to the step), time (us) of the first of the pair, item of the second
                    static uint32_t en = 0; if (en++ < 60 && (res[i] & 0xffff) < 20) GGML_LOG_INFO("ggml-hex: dry edge %u: issued %u at %.1f us; next edge issued %d\n", res[i] & 0xffff, res[i + 1], res[i + 2] / 19.2, (int) res[i + 3]);
                    continue;
                }
                if (cs >= 142 && cs <= 144) {   // MDDECT: time with <= 3 descriptors in flight by the class of the streaming op
                    static double dv[8]; static uint32_t dn = 0;
                    if (cs == 142) { dv[0] += res[i + 1]; dv[1] += res[i + 2]; dv[2] += res[i + 3]; } else if (cs == 143) { dv[3] += res[i + 1]; dv[4] += res[i + 2]; dv[5] += res[i + 3]; }
                    else { dv[6] += res[i + 1]; if (++dn % 96 == 0) GGML_LOG_INFO("ggml-hex: chain nearly dry (<= 3 in flight) per step by streaming op (avg of %u, us): qkv+KV %.1f, FA %.1f, wo %.1f, gate_up %.1f, down %.1f, first op %.1f, lm_head %.1f\n", dn, dv[0] / 19.2 / dn, dv[1] / 19.2 / dn, dv[2] / 19.2 / dn, dv[3] / 19.2 / dn, dv[4] / 19.2 / dn, dv[5] / 19.2 / dn, dv[6] / 19.2 / dn); }
                    continue;
                }
                if (cs == 140 || cs == 141) {   // MDDECT: stages of the arm (argmax, embedding row, position/mask + first snapshot, rest), ticks
                    static double av[4]; static uint32_t an = 0;
                    if (cs == 140) { av[0] += res[i + 1]; av[1] += res[i + 2]; av[2] += res[i + 3]; } else { av[3] += res[i + 1]; if (++an % 96 == 0) GGML_LOG_INFO("ggml-hex: arm stages (avg of %u, us): argmax %.1f, embedding row %.1f, pos/idx/mask/snapshot %.1f, rest %.1f\n", an, av[0] / 19.2 / an, av[1] / 19.2 / an, av[2] / 19.2 / an, av[3] / 19.2 / an); }
                    continue;
                }
                if (cs == 139) {   // MDDECT: serial window between the last op of an armed step and its response (ticks, 19.2 MHz): batch end, match, arm, V commit, suspends, full cache clean, rest
                    static double wv[7]; static uint32_t wn = 0;
                    const uint32_t w1 = res[i + 1], w2 = res[i + 2], w3 = res[i + 3];
                    wv[0] += w1 & 0xffff; wv[1] += w1 >> 16; wv[2] += w2 & 0xffff; wv[3] += w2 >> 16; wv[4] += w3 & 0xffff; wv[5] += w3 >> 16; wv[6] += res[i] & 0xffff; wn++;
                    if (wn % 96 == 0) GGML_LOG_INFO("ggml-hex: armed step tail (avg of %u, us): batch end %.1f, match %.1f, arm %.1f, V commit %.1f, suspends %.1f, full cache clean %.1f, rest %.1f\n", wn, wv[0] / 19.2 / wn, wv[1] / 19.2 / wn, wv[2] / 19.2 / wn, wv[3] / 19.2 / wn, wv[4] / 19.2 / wn, wv[5] / 19.2 / wn, wv[6] / 19.2 / wn);
                    continue;
                }
                if (cs == 193) {   // (MDDECT): SET_ROWS kernel: the slowest worker's final flush (write completion) and 1.1 read-back, us per step
                    static double fv[2]; static uint32_t fn = 0; fv[0] += res[i + 1] / 19.2; fv[1] += res[i + 2] / 19.2;
                    if (++fn % 96 == 0) GGML_LOG_INFO("ggml-hex: set_rows kernel per step (avg of %u): final flush %.1f us, read-back detector %.1f us\n", fn, fv[0] / fn, fv[1] / fn);
                    continue;
                }
                if (cs == 192) {   // (MDDECT): SET_ROWS split per step: ops, prepare, work_queue_run (fork + kernel + join), slowest worker's kernel; printed every 96th
                    static double sv[4]; static uint32_t sn = 0;
                    sv[0] += res[i] & 0xffff; sv[1] += res[i + 1] / 19.2; sv[2] += res[i + 2] / 19.2; sv[3] += res[i + 3] / 19.2;
                    if (++sn % 96 == 0) GGML_LOG_INFO("ggml-hex: set_rows per step (avg of %u): ops %.1f, prepare %.1f us, work_queue_run %.1f us (slowest kernel %.1f us, fork+join %.1f us)\n", sn, sv[0] / sn, sv[1] / sn, sv[2] / sn, sv[3] / sn, (sv[2] - sv[3]) / sn);
                    continue;
                }
                if (cs == 138) {   // MDDECT: agent hook statistics per step (7 records of 3 values: bins layers[8], bins lm_head[8], hook calls, ticks in agent tiles, agent tiles)
                    static double hv[21]; static uint32_t hn = 0; const uint32_t r = res[i] & 0xffff;
                    for (int j = 0; j < 3; j++) hv[r * 3 + j] += res[i + 1 + j];
                    if (r == 6 && ++hn % 96 == 0) {
                        std::string s; for (int a = 0; a < 2; a++) { s += a ? " | lm_head us by in-flight [0,1,2-3,4-7,8-15,16-31,32-63,64+]:" : "layers us by in-flight [0,1,2-3,4-7,8-15,16-31,32-63,64+]:"; for (int b = 0; b < 8; b++) { char t[24]; snprintf(t, sizeof t, " %.0f", hv[a * 8 + b] / 19.2 / hn); s += t; } }
                        GGML_LOG_INFO("ggml-hex: agent hook (avg of %u): %s; hook calls %.0f, in agent tiles %.0f us for %.0f tiles, probes (cumulative at the last step) %.0f rows %.0f\n", hn, s.c_str(), hv[16] / hn, hv[17] / 19.2 / hn, hv[18] / hn, hv[19] / hn * 2.0 - hv[19] / hn, hv[20] / hn);
                    }
                    continue;
                }
                if (cs == 136) {   // MDDECT: armed step = prologue + layers + lm_head
                    static double d_l = 0, d_h = 0, d_p = 0; static uint32_t d_n = 0;
                    d_l += res[i + 1] / 19.2; d_h += res[i + 2] / 19.2; d_p += res[i + 3] / 19.2; d_n++;
                    if ((d_n & 31) == 0) GGML_LOG_INFO("ggml-hex: armed step (avg of %u): prologue %.0f us, layers %.0f us, lm_head+rest %.0f us\n", d_n, d_p / d_n, d_l / d_n, d_h / d_n);
                    continue;
                }
                if (cs == 135) {   // schedule-engine blocking per armed step (sum over the 5 workers, us): DMA completion waits, counter waits; agent: waits on releases, ring-full events
                    static double a_hw = 0, a_sw = 0, a_aw = 0, a_ar = 0, a_st = 0; static uint32_t a_n = 0;
                    a_hw += res[i + 1] / 19.2; a_sw += res[i + 2] / 19.2; a_aw += res[i] & 0xffff; a_ar += res[i + 3] & 0xffff; a_st += res[i + 3] >> 16; a_n++;
                    if ((a_n & 31) == 0) GGML_LOG_INFO("ggml-hex: step engine blocking per armed step (avg of %u): workers wait for DMA %.0f us, for counters %.0f us (sum of 5); agent blocked on releases %.0f x, ring full %.0f x, tiles stolen by the agent %.0f (cumulative per step avg)\n", a_n, a_hw / a_n, a_sw / a_n, a_aw / a_n, a_ar / a_n, a_st / a_n);
                    continue;
                }
                if (cs == 240) {   // step agent chain empty by the counter it waits for (workers 0-4, agent 5, main 6), all ops and while main is in rms_norm
                    static uint32_t c197[18], p197[18], n197 = 0;
                    const uint32_t b = res[i] & 0xffff;
                    if (b <= 12) for (int q = 0; q < 3; q++) c197[b + q] = res[i + 1 + q];
                    if (b == 12 && (++n197 & 31) == 0) {
                        char buf[512]; int o = 0; buf[0] = 0;
                        for (int q = 0; q < 15; q++) { const double us = (uint32_t) (c197[q] - p197[q]) / 19.2 / 32; p197[q] = c197[q]; if (us >= 0.5 && o < 460) o += snprintf(buf + o, sizeof(buf) - o, " %s%d %.1f", q < 8 ? "c" : "norm:c", q & 7, us); }
                        GGML_LOG_INFO("ggml-hex: step agent chain empty by waited counter (avg us per step, last 32):%s\n", buf);
                    }
                    continue;
                }
                if (cs == 196) {   // step-table agent chain empty by cause (cumulative ticks); printed as the average per step over the last 32 steps
                    static uint32_t c196[36], p196[36], n196 = 0;
                    static const char * const nm[] = { "", "rms_norm", "gqkv", "conv", "gdnprep", "gdn", "gnorm", "sout_add", "gate_up", "swiglu", "down_add", "qkv", "rownorm", "rope", "qk_norm", "set_rows", "fa", "gatemul", "wo_add", "wo", "get_rows", "add", "out_norm", "lm_head", "z", "c24", "c25", "other-op", "next-step", "own-dma", "ring-full", "cap", "wkr-dma(sum5)", "wkr-ctr(sum5)" };
                    const uint32_t b = res[i] & 0xffff;
                    if (b < 31) for (int q = 0; q < 3; q++) c196[b + q] = res[i + 1 + q];
                    else if (b == 31) { c196[31] = res[i + 1]; c196[32] += res[i + 2]; c196[33] += res[i + 3]; }   // the worker waits are per step: summed here
                    if (b == 31 && (++n196 & 31) == 0) {
                        char buf[1024]; int o = 0; double tot = 0;
                        for (int q = 1; q <= 33; q++) { const double us = (uint32_t) (c196[q] - p196[q]) / 19.2 / 32; p196[q] = c196[q]; if (q <= 31) tot += us; if (us >= 0.5 && o < 960) o += snprintf(buf + o, sizeof(buf) - o, " %s %.1f", nm[q], us); }
                        GGML_LOG_INFO("ggml-hex: step agent chain empty (avg us per step, last 32): total %.1f |%s\n", tot, buf);
                    }
                    continue;
                }
                if (opt_md_bt && cs >= 262 && cs <= 267) {   // (GGML_HEXAGON_MDBUFTRACE; MG: only with BT on, records 262 / 264 are also / L2F records; 267 = BT ring carve, also an probe record): raw samples, decoded
                    GGML_LOG_INFO("ggml-hex: buftrace %u %08x %u %08x %08x\n", cs, res[i], res[i + 1], res[i + 2], res[i + 3]);
                    if (cs == 264) { const auto & oc = op_cache[slot]; for (size_t k = 0; k < oc.size(); k++) GGML_LOG_INFO("ggml-hex: buftrace-op %zu %s %s\n", k, oc[k].node ? oc[k].node->name : "?", oc[k].node ? ggml_op_desc(oc[k].node) : "?"); }
                    continue;
                }
                if (cs == 260 || cs == 261) {   // SMAP (GGML_HEXAGON_MDSTALLMAP): agent chain-empty ticks by plan position x cause, and window-full ticks by consumer op (cumulative); printed every 32 batches
                    static std::vector<uint32_t> smt(512 * 9), smn(512 * 9);
                    static uint32_t sm_b = 0, sm_last = 0;
                    const uint32_t op = res[i] & 0x1ff, c = cs == 260 ? (res[i] >> 9) & 7 : 8;
                    smt[op * 9 + c] = res[i + 1]; smn[op * 9 + c] = res[i + 2]; sm_b = res[i + 3];
                    if (sm_b >= sm_last + 32) {
                        sm_last = sm_b;
                        static const char * const cn[9] = { "ring-space", "rec-window", "desc-ring", "fa-bound", "qcap", "kvw-cap", "gdn-sync", "nothing-to-issue", "win-full-by-consumer" };
                        auto & oc = op_cache[slot];
                        auto nm = [&](uint32_t k) { std::string x = k < oc.size() && oc[k].node ? std::string(oc[k].node->name) : std::string("?"); for (auto & ch : x) if (ch == ' ') ch = '_'; return x; };
                        double tot[9] = { 0 };
                        std::vector<std::pair<double, uint32_t>> v, vc;
                        for (uint32_t b = 0; b < smt.size(); b++) { if (!smt[b]) continue; const double us = smt[b] / 19.2 / sm_b; tot[b % 9] += us; (b % 9 == 8 ? vc : v).push_back({ us, b }); }
                        std::sort(v.rbegin(), v.rend()); std::sort(vc.rbegin(), vc.rend());
                        char buf[512]; int o2 = 0; double all = 0;
                        for (int q = 0; q < 8; q++) { all += tot[q]; if (tot[q] >= 0.05) o2 += snprintf(buf + o2, sizeof(buf) - o2, " %s %.2f", cn[q], tot[q]); }
                        GGML_LOG_INFO("ggml-hex: stallmap begin (batches %u from batch %u; us per step the agent chain sat empty: total %.2f |%s)\n", sm_b, 32u, all, buf);
                        for (size_t q = 0; q < v.size() && q < 40; q++) { const uint32_t b = v[q].second; GGML_LOG_INFO("ggml-hex: stallmap pos %u %s %s %.2f us/step %.2f ev/step\n", b / 9, nm(b / 9).c_str(), cn[b % 9], v[q].first, smn[b] / (double) sm_b); }
                        for (size_t q = 0; q < vc.size() && q < 20; q++) { const uint32_t b = vc[q].second; GGML_LOG_INFO("ggml-hex: stallmap consumer %u %s %.2f us/step (window / ring full while this op ran)\n", b / 9, nm(b / 9).c_str(), vc[q].first); }
                        GGML_LOG_INFO("ggml-hex: stallmap end\n");
                    }
                    continue;
                }
                if (cs >= 236 && cs <= 239) {   // OPLED: per-op ledger (cumulative); printed every 32 decode steps as one line per op, averages per step over the window
                    struct oled_t { uint32_t c[12]; uint32_t p[12]; bool seen; bool ran; };
                    static std::vector<oled_t> ol(512);
                    static uint32_t n236 = 0, last_print_step = 0;
                    const uint32_t o = res[i] & 0x1ff;
                    if (o < ol.size()) {
                        for (int q = 0; q < 3; q++) ol[o].c[(cs - 236) * 3 + q] = res[i + 1 + q];   // 239 -> [9..11]
                        ol[o].seen = true;
                        if (cs == 238) ol[o].ran = (res[i] & 0x8000u) != 0;
                    }
                    if (cs == 238 && o == 0 && ++n236 > 0) {
                        const uint32_t steps = ol[0].c[5];
                        if (steps - last_print_step >= 32) {
                            GGML_LOG_INFO("ggml-hex: opled begin (avg per step over the last %u steps; us; t from the op loop start; kind w=weights / kv / gdn / static via bytes)\n", steps - last_print_step);
                            GGML_LOG_INFO("ggml-hex: opled op name htp_op ran | KiB | first last busy (DMA) | start end wall wait_sum compute wait_main (consumer; compute = wall - wait_main; completions agent-observed)\n");
                            auto & oc = op_cache[slot];
                            for (uint32_t k = 0; k < ol.size(); k++) {
                                oled_t & e = ol[k];
                                if (!e.seen) continue;
                                const double n = (double) (uint32_t) (e.c[5] - e.p[5]);
                                if (n <= 0) continue;
                                const double kib = (uint32_t) (e.c[0] - e.p[0]) / n;
                                const double f = (int32_t) (e.c[1] - e.p[1]) / 19.2 / n, l = (int32_t) (e.c[2] - e.p[2]) / 19.2 / n, busy = (uint32_t) (e.c[3] - e.p[3]) / 19.2 / n;
                                const double wt = (uint32_t) (e.c[4] - e.p[4]) / 19.2 / n, st = (int32_t) (e.c[6] - e.p[6]) / 19.2 / n, en = (int32_t) (e.c[7] - e.p[7]) / 19.2 / n;
                                const double ranf = (uint32_t) (e.c[8] - e.p[8]) / n, wall = en - st;
                                std::string nm = k < oc.size() && oc[k].node ? std::string(oc[k].node->name) : std::string("?");
                                for (auto & ch : nm) if (ch == ' ') ch = '_';
                                const std::string on = k < oc.size() ? std::string(md_htp_op_name((int) oc[k].opcode)) : std::string("?");
                                const double wm = (uint32_t) (e.c[9] - e.p[9]) / 19.2 / n;
                                GGML_LOG_INFO("ggml-hex: opled %u %s %s %.2f | %.1f | %.1f %.1f %.1f | %.1f %.1f %.1f %.1f %.1f %.1f\n", k, nm.c_str(), on.c_str(), ranf, kib,
                                              kib > 0 ? f : 0.0, kib > 0 ? l : 0.0, busy, st, en, wall, wt, wall - wm, wm);
                                memcpy(e.p, e.c, sizeof(e.p));
                            }
                            GGML_LOG_INFO("ggml-hex: opled end\n");
                            last_print_step = steps;
                        }
                    }
                    continue;
                }
                if (cs == 264) {   // L2F: FA operand placement per FA op (bits = not in VTCM: 0 q 1 k 2 v 3 mask 4 dst 5 sinks 6 spad_q 7 spad_k 8 spad_v 9 spad_m 10 spad_a 11 md_sk 12 md_sv 13 md_sm)
                    static uint32_t n264 = 0;
                    if (n264++ < 80) GGML_LOG_INFO("ggml-hex: l2fa fa#%u op %u notvtcm 0x%04x mode %u (1 ring, 2 kv_buf, 0 copy/none) ring_why %u\n", res[i] & 0xffff, res[i + 2] >> 16, res[i + 1], res[i + 2] & 0xff, (res[i + 2] >> 8) & 0xff);
                    continue;
                }
                if (cs == 265 || cs == 266) {   // per-op sums of the four counters over the counted steps (DSP main.c md_l2op), printed with the 262 summary
                    static std::vector<std::array<uint32_t, 6>> & opv = md_l2z_opv();
                    const uint32_t op = res[i] & 0xffff;
                    if (op < opv.size()) { if (cs == 265) { opv[op][0] = res[i + 1]; opv[op][1] = res[i + 2]; opv[op][2] = res[i + 3]; } else { opv[op][5] = res[i + 1]; opv[op][3] = res[i + 2]; opv[op][4] = res[i + 3]; } }
                    continue;
                }
                if (cs == 268) {   // probe region table (once)
                    GGML_LOG_INFO("ggml-hex: l2zreg %u va 0x%08x len %u pa_page 0x%x\n", res[i] & 0xffff, res[i + 1], res[i + 2], res[i + 3]);
                    continue;
                }
                if (cs == 267) {   // one residency-probe window: 3 header words, 64 class words (2 bits per line), 32 page frames, 8 latency bins
                    static uint32_t pw[112]; const uint32_t sub = res[i] & 0xffff;
                    for (uint32_t j = 0; j < 3; j++) if (sub * 3 + j < 112) pw[sub * 3 + j] = res[i + 1 + j];
                    if (sub == 35) {
                        std::string cl, pg, hs; char b[16];
                        for (int j = 0; j < 64; j++) { snprintf(b, sizeof b, "%08x", pw[3 + j]); cl += b; }
                        for (int j = 0; j < 32; j++) { snprintf(b, sizeof b, "%s%x", j ? "," : "", pw[67 + j]); pg += b; }
                        for (int j = 0; j < 8; j++) { snprintf(b, sizeof b, "%s%u", j ? "," : "", pw[99 + j]); hs += b; }
                        GGML_LOG_INFO("ggml-hex: l2zwin %u reg %u va 0x%08x lines %u pmu_rdmiss %u hist %s pages %s cls %s\n", pw[0] & 0xffff, pw[0] >> 16, pw[1], pw[2] & 0xffff, pw[2] >> 16, hs.c_str(), pg.c_str(), cl.c_str());
                    }
                    continue;
                }
                if (cs == 262) {   // PMU deltas of one armed step (header | 0, then 12 records: segment g = 0 ops, 1 host wait, 2 match/arm/flush, 3 gap before the step), summary every 16 counted steps
                    static const char * l2p_seg[4] = { "ops", "wait", "tail", "gap" };
                    static const char * l2p_nm[3][9] = { { "", "", "", "", "", "", "", "", "" },
                        { "du_rd_miss", "du_st_miss", "castout", "iu_miss", "axi_rd", "axi_wr", "du_rd_acc", "du_st_acc", "us" },
                        { "iu_acc", "hvxld_miss", "hvxst_miss", "hvxld", "clean_castout", "axi_rd128", "axi_wr128", "l2fetch_miss", "us" } };
                    static uint32_t cur[4][9], hdr[3], dsc[2]; static std::vector<std::array<double, 38>> rows, crows; static uint32_t grp = 0, last_n = 0, last_c = 0;
                    const uint32_t sub = res[i] & 0xffff;
                    if (sub == 0) { hdr[0] = res[i + 1]; hdr[1] = res[i + 2]; hdr[2] = res[i + 3]; grp = hdr[1] & 15; }
                    else if (sub <= 13) {
                        if (sub <= 12) { const uint32_t g = (sub - 1) / 3, r = (sub - 1) % 3; for (uint32_t j = 0; j < 3; j++) cur[g][r * 3 + j] = res[i + 1 + j]; }
                        else { dsc[0] = res[i + 1]; dsc[1] = res[i + 2]; }
                        if (sub == 13 && (hdr[1] >> 31) && hdr[0] > ((hdr[1] >> 8) & 0xff) && grp >= 1 && grp <= 2) {
                            std::array<double, 38> a; for (int g2 = 0; g2 < 4; g2++) for (int e = 0; e < 9; e++) a[g2 * 9 + e] = e < 8 ? (double) cur[g2][e] : cur[g2][e] / 19.2; a[36] = dsc[0]; a[37] = dsc[1];
                            if (hdr[1] & 0x40000000u) {   // cold step (L2 invalidated before it): its misses are the lines the step touches
                                crows.push_back(a);
                                if (crows.size() - last_c >= 4) {
                                    last_c = crows.size();
                                    for (int g2 = 0; g2 < 5; g2++) {
                                        std::string line;
                                        for (int e = 0; e < 9; e++) {
                                            std::vector<double> v; for (auto & rw : crows) { double x = 0; if (g2 < 4) x = rw[g2 * 9 + e]; else for (int q = 0; q < 4; q++) x += rw[q * 9 + e]; v.push_back(x); }
                                            std::sort(v.begin(), v.end()); char b[96]; snprintf(b, sizeof b, " %s %.1f [%.0f %.0f]", l2p_nm[grp][e], v[v.size() / 2], v.front(), v.back()); line += b;
                                        }
                                        GGML_LOG_INFO("ggml-hex: l2pmu cold %zu %s:%s\n", crows.size(), g2 < 4 ? l2p_seg[g2] : "step", line.c_str());
                                    }
                                }
                            } else rows.push_back(a);
                            if (!(hdr[1] & 0x40000000u) && rows.size() - last_n >= 16) {
                                last_n = rows.size();
                                GGML_LOG_INFO("ggml-hex: l2pmu summary group %u steps %zu (armed, after skip %u) pad %u KiB: per step median [min max]\n", grp, rows.size(), (hdr[1] >> 8) & 0xff, hdr[2]);
                                for (int g2 = 0; g2 < 5; g2++) {   // 4 = whole step (sum of the segments)
                                    std::string line;
                                    for (int e = 0; e < 9; e++) {
                                        std::vector<double> v; for (auto & rw : rows) { double x = 0; if (g2 < 4) x = rw[g2 * 9 + e]; else for (int q = 0; q < 4; q++) x += rw[q * 9 + e]; v.push_back(x); }
                                        std::sort(v.begin(), v.end()); char b[96]; snprintf(b, sizeof b, " %s %.1f [%.0f %.0f]", l2p_nm[grp][e], v[v.size() / 2], v.front(), v.back()); line += b;
                                    }
                                    GGML_LOG_INFO("ggml-hex: l2pmu %s:%s\n", g2 < 4 ? l2p_seg[g2] : "step", line.c_str());
                                }
                                { std::vector<double> v0, v1; for (auto & rw : rows) { v0.push_back(rw[36]); v1.push_back(rw[37]); } std::sort(v0.begin(), v0.end()); std::sort(v1.begin(), v1.end());
                                  GGML_LOG_INFO("ggml-hex: l2pmu desc: agent_desc %.1f [%.0f %.0f] records %.1f [%.0f %.0f]\n", v0[v0.size() / 2], v0.front(), v0.back(), v1[v1.size() / 2], v1.front(), v1.back()); }
                                {   // ops-segment counters of each counted step in step order (warm-up, then flat)
                                    std::string l0, l3; char b[24];
                                    for (size_t q = rows.size() - 16; q < rows.size(); q++) { snprintf(b, sizeof b, " %.0f", rows[q][0] + rows[q][1]); l0 += b; snprintf(b, sizeof b, " %.0f", rows[q][3]); l3 += b; }
                                    GGML_LOG_INFO("ggml-hex: l2pmu bystep %zu..%zu ops %s+%s:%s | %s:%s\n", rows.size() - 16, rows.size() - 1, l2p_nm[grp][0], l2p_nm[grp][1], l0.c_str(), l2p_nm[grp][3], l3.c_str());
                                }
                                {   // per-op table (cumulative per-step means), ops with any count; per-opcode sums
                                    std::vector<std::array<uint32_t, 6>> & opv = md_l2z_opv();
                                    std::map<std::string, std::array<double, 5>> agg; double tot[4] = { 0, 0, 0, 0 };
                                    for (uint32_t op = 0; op < opv.size(); op++) {
                                        const auto & e = opv[op]; if (!e[0] || !(e[1] | e[2] | e[3] | e[4])) continue;
                                        const double n = e[0];
                                        std::string on = op == opv.size() - 1 ? std::string("PRE") : op == opv.size() - 2 ? std::string("POST") : op < op_cache[slot].size() ? op_cache[slot][op].op_name() : std::string("?");
                                        std::string nm = op < op_cache[slot].size() && op_cache[slot][op].node ? std::string(op_cache[slot][op].node->name) : std::string("-");
                                        for (auto & ch : nm) if (ch == ' ') ch = '_';
                                        GGML_LOG_INFO("ggml-hex: l2op %u %s %s n %u: %s %.2f %s %.2f %s %.2f %s %.2f\n", op, on.c_str(), nm.c_str(), e[0], l2p_nm[grp][0], e[1] / n, l2p_nm[grp][1], e[2] / n, l2p_nm[grp][2], e[3] / n, l2p_nm[grp][3], e[4] / n);
                                        auto & a = agg[on]; a[0] += e[1] / n; a[1] += e[2] / n; a[2] += e[3] / n; a[3] += e[4] / n; a[4] += 1;
                                        for (int q = 0; q < 4; q++) tot[q] += e[1 + q] / n;
                                    }
                                    for (auto & kv : agg) GGML_LOG_INFO("ggml-hex: l2opc %s ops %.0f: %s %.1f %s %.1f %s %.1f %s %.1f\n", kv.first.c_str(), kv.second[4], l2p_nm[grp][0], kv.second[0], l2p_nm[grp][1], kv.second[1], l2p_nm[grp][2], kv.second[2], l2p_nm[grp][3], kv.second[3]);
                                    if (tot[0] + tot[1] + tot[2] + tot[3] > 0) GGML_LOG_INFO("ggml-hex: l2opc TOTAL: %.1f %.1f %.1f %.1f\n", tot[0], tot[1], tot[2], tot[3]);
                                }
                            }
                        }
                    }
                    continue;
                }
                if (cs == 255) {   // (step.arm_dma), cumulative, printed every 64 batches: | 0 arm lm_head tile-row UDMAs; | 1 unarmed-step residual (host embedding) rows by UDMA / left on the cache path
                    static uint32_t n255 = 0;
                    if ((res[i] & 0xffff) == 0) { if ((++n255 & 63) == 1) GGML_LOG_INFO("ggml-hex: arm_dma: hint UDMAs %u, arms from the staged row %u, arms that moved the row themselves %u\n", res[i + 1], res[i + 2], res[i + 3]); }
                    else if ((res[i] & 0xffff) == 1) { if ((n255 & 63) == 1) GGML_LOG_INFO("ggml-hex: arm_dma: host-step embedding rows by UDMA %u, left on the cache path %u\n", res[i + 1], res[i + 2]); }
                    else if ((n255 & 63) == 1) GGML_LOG_INFO("ggml-hex: l2_end ranges: steps %u (ranges cleaned / invalidated %u); logits_dma UDMAs %u, lm_head ops not converted %u\n", res[i + 1], res[i + 2], res[i + 3] & 0xffff, res[i + 3] >> 16);
                    continue;
                }
                if (cs == 234) {   // tile-shadow statistics (cumulative); a rebuild is logged when it happens, the patches every 32 batches
                    static uint32_t prb = 0, prt = 0, ppa = 0, n234 = 0;
                    if (res[i + 1] != prb) GGML_LOG_INFO("ggml-hex: kv_tiled shadow rebuild: %u blocks, %.1f us (sum over FA workers; one-time after a prefill / epoch change), DMA in+out %.1f MiB\n",
                                                         res[i + 1] - prb, (uint32_t) (res[i + 2] - prt) / 19.2, (res[i + 1] - prb) * 256.0 / 1024.0);
                    if ((++n234 & 31) == 0) GGML_LOG_INFO("ggml-hex: kv_tiled current-row patches (last 32 batches): %u\n", res[i + 3] - ppa);
                    if ((n234 & 31) == 0) ppa = res[i + 3];
                    prb = res[i + 1]; prt = res[i + 2];
                    continue;
                }
                if (cs >= 230 && cs <= 233) {   // per-worker phase cycles of the block-outer decode FA (cumulative); printed per step over the last 32 batches
                    static uint32_t cph[6][12], pph[6][12]; static uint32_t nph = 0;
                    const uint32_t t = res[i] & 0xffff;
                    if (t < 6) for (int q = 0; q < 3; q++) cph[t][(cs - 230) * 3 + q] = res[i + 1 + q];
                    if (cs == 233 && t == 5 && (++nph & 31) == 0) {
                        static const char * const pn[9] = { "wait", "qk", "sfm", "pv", "rel", "barrier", "merge", "qprep", "blocks" };
                        double blk_all = 0, cmp_all = 0;
                        for (int w = 0; w < 6; w++) {
                            double d[12]; for (int q = 0; q < 12; q++) d[q] = (uint32_t) (cph[w][q] - pph[w][q]) / 32.0;
                            if (d[11] <= 0) continue;
                            const double mhz = d[10] > 0 ? d[9] / (d[10] / 19.2) : 0.0;   // core cycles per us
                            char buf[512]; int o = 0;
                            for (int q = 0; q < 8; q++) o += snprintf(buf + o, sizeof(buf) - o, " %s %.1f", pn[q], mhz > 0 ? d[q] / mhz : 0.0);
                            const double cmp = mhz > 0 ? (d[1] + d[2] + d[3]) / mhz : 0.0;
                            GGML_LOG_INFO("ggml-hex: FA phases w%d (us per step, last 32): calls %.0f blocks %.0f |%s | whole %.1f us, clock %.0f MHz | per block: qk %.3f sfm %.3f pv %.3f wait %.3f us\n",
                                          w, d[11], d[8], buf, d[10] / 19.2, mhz, d[8] > 0 && mhz > 0 ? d[1] / mhz / d[8] : 0.0, d[8] > 0 && mhz > 0 ? d[2] / mhz / d[8] : 0.0, d[8] > 0 && mhz > 0 ? d[3] / mhz / d[8] : 0.0, d[8] > 0 && mhz > 0 ? d[0] / mhz / d[8] : 0.0);
                            blk_all += d[8]; cmp_all += cmp;
                        }
                        if (blk_all > 0) GGML_LOG_INFO("ggml-hex: FA phases all workers: %.0f worker-blocks per step, qk+sfm+pv %.1f us per step = %.3f us per worker-block\n", blk_all, cmp_all, cmp_all / blk_all);
                        memcpy(pph, cph, sizeof(pph));
                    }
                    continue;
                }
                if (cs == 254) {   // state write-back latency on the agent chain (cumulative: count, KiB ahead + own, ticks push -> done)
                    static uint32_t pwb[3], n254 = 0;
                    if ((++n254 & 31) == 0) {
                        const double n = (uint32_t) (res[i + 1] - pwb[0]) / 32.0, kb = (uint32_t) (res[i + 2] - pwb[1]) / 32.0, us = (uint32_t) (res[i + 3] - pwb[2]) / 19.2 / 32;
                        GGML_LOG_INFO("ggml-hex: stream state write-backs (avg per step, last 32): %.0f descriptors, %.0f KiB queued ahead + own, %.0f us from push to done -> %.1f GB/s through the chain\n", n, kb, us, us > 0 ? kb * 1024.0 / us / 1000.0 : 0.0);
                        for (int q = 0; q < 3; q++) pwb[q] = res[i + 1 + q];
                    }
                    continue;
                }
                if (cs == 252 || cs == 253) {   // in-run DMA rate by the kind of the record at the head of the chain (cumulative KiB, ticks)
                    static uint32_t pk[6], ck[6], n252 = 0;
                    for (int q = 0; q < 3; q++) ck[(cs == 253 ? 3 : 0) + q] = res[i + 1 + q];
                    if (cs == 253 && (++n252 & 31) == 0) {
                        static const char * const kn[3] = { "weights", "K/V", "GDN state" };
                        char buf[384]; int o = 0;
                        for (int q = 0; q < 3; q++) { const double kb = (uint32_t) (ck[q] - pk[q]) / 32.0, us = (uint32_t) (ck[3 + q] - pk[3 + q]) / 19.2 / 32; o += snprintf(buf + o, sizeof(buf) - o, " %s %.0f KiB %.0f us %.1f GB/s |", kn[q], kb, us, us > 0 ? kb * 1024.0 / us / 1000.0 : 0.0); }
                        GGML_LOG_INFO("ggml-hex: stream in-run DMA rate by record kind (avg per step, last 32):%s\n", buf);
                        for (int q = 0; q < 6; q++) pk[q] = ck[q];
                    }
                    continue;
                }
                if (cs == 250 || cs == 251) {   // DMA engine state seen by the stream agent at its polls (cumulative counts)
                    static uint32_t pd[5], cd[6], n250 = 0;
                    for (int q = 0; q < 3; q++) cd[(cs == 251 ? 3 : 0) + q] = res[i + 1 + q];
                    if (cs == 251 && (++n250 & 31) == 0) {
                        GGML_LOG_INFO("ggml-hex: stream agent polls (avg per step, last 32): calls %.0f, with a record pending %.0f, engine idle with a record pending %.0f, descriptors issued %.0f, non-zero status words %.0f, of the descriptors 2-D (cumulative) %u\n",
                                      (uint32_t) (cd[0] - pd[0]) / 32.0, (uint32_t) (cd[1] - pd[1]) / 32.0, (uint32_t) (cd[2] - pd[2]) / 32.0, (uint32_t) (cd[3] - pd[3]) / 32.0, (uint32_t) (cd[4] - pd[4]) / 32.0, cd[5]);
                        for (int q = 0; q < 5; q++) pd[q] = cd[q];
                    }
                    continue;
                }
                if (cs >= 246 && cs <= 249) {   // in-run DMA rate of the stream agent by op class (cumulative KiB completed, ticks busy)
                    static uint32_t pb[12], cb[12], n246 = 0;
                    for (int q = 0; q < 3; q++) cb[(cs - 246) * 3 + q] = res[i + 1 + q];
                    if (cs == 249 && (++n246 & 31) == 0) {
                        static const char * const cn[6] = { "weights", "attention", "gdn", "lm_head", "conv", "other" };
                        char buf[512]; int o = 0;
                        for (int q = 0; q < 6; q++) { const double kb = (uint32_t) (cb[q] - pb[q]) / 32.0, us = (uint32_t) (cb[6 + q] - pb[6 + q]) / 19.2 / 32; o += snprintf(buf + o, sizeof(buf) - o, " %s %.0f KiB %.0f us %.1f GB/s |", cn[q], kb, us, us > 0 ? kb * 1024.0 / us / 1000.0 : 0.0); }
                        GGML_LOG_INFO("ggml-hex: stream in-run DMA rate by op class (avg per step, last 32):%s\n", buf);
                        for (int q = 0; q < 12; q++) pb[q] = cb[q];
                    }
                    continue;
                }
                if (cs == 244 || cs == 245) {   // window-full idle of the stream agent by op class (cumulative ticks)
                    static uint32_t pw[6], cw[6], n244 = 0;
                    for (int q = 0; q < 3; q++) cw[(cs == 245 ? 3 : 0) + q] = res[i + 1 + q];
                    if (cs == 245 && (++n244 & 31) == 0) {
                        GGML_LOG_INFO("ggml-hex: stream window-full idle by op class (avg us per step, last 32): weights %.1f attention %.1f gdn %.1f lm_head %.1f conv %.1f other %.1f\n",
                                      (uint32_t) (cw[0] - pw[0]) / 19.2 / 32, (uint32_t) (cw[1] - pw[1]) / 19.2 / 32, (uint32_t) (cw[2] - pw[2]) / 19.2 / 32, (uint32_t) (cw[3] - pw[3]) / 19.2 / 32, (uint32_t) (cw[4] - pw[4]) / 19.2 / 32, (uint32_t) (cw[5] - pw[5]) / 19.2 / 32);
                        for (int q = 0; q < 6; q++) pw[q] = cw[q];
                    }
                    continue;
                }
                if (cs == 242 || cs == 243) {   // stream agent diagnostics (cumulative): 242 = dry calls, their upper-bound ticks, agent tiles; 243 = tile ticks, tiles that ended on an empty chain, their ticks
                    static uint32_t pa[6], ca[6], n242 = 0;
                    for (int q = 0; q < 3; q++) ca[(cs == 243 ? 3 : 0) + q] = res[i + 1 + q];
                    if (cs == 243 && (++n242 & 31) == 0) {
                        GGML_LOG_INFO("ggml-hex: stream agent diag (avg per step, last 32): chain found dry %.1f times, at most %.1f us; agent tiles %.1f, %.1f us; tiles ending on a dry chain %.1f, %.1f us\n",
                                      (uint32_t) (ca[0] - pa[0]) / 32.0, (uint32_t) (ca[1] - pa[1]) / 19.2 / 32, (uint32_t) (ca[2] - pa[2]) / 32.0, (uint32_t) (ca[3] - pa[3]) / 19.2 / 32, (uint32_t) (ca[4] - pa[4]) / 32.0, (uint32_t) (ca[5] - pa[5]) / 19.2 / 32);
                        for (int q = 0; q < 6; q++) pa[q] = ca[q];
                    }
                    continue;
                }
                if (cs == 195) {   // cumulative qtimer ticks the stream agent's DMA chain sat empty; printed as the average per step over the last 32 steps
                    static uint32_t p0[3], n199 = 0;
                    if ((++n199 & 31) == 0) { GGML_LOG_INFO("ggml-hex: stream agent chain empty (avg us per step, last 32): ring/window full %.1f, nothing to issue %.1f, paused %.1f\n", (uint32_t) (res[i + 1] - p0[0]) / 19.2 / 32, (uint32_t) (res[i + 2] - p0[1]) / 19.2 / 32, (uint32_t) (res[i + 3] - p0[2]) / 19.2 / 32); for (int q = 0; q < 3; q++) p0[q] = res[i + 1 + q]; }
                    continue;
                }
                if (cs == 134) {   // phases of an armed step (qtimer ticks): ops ahead, request wait, resolve+arm+V; res[i] low 16 = previous dspqueue_write us
                    static double s_run = 0, s_gate = 0, s_post = 0, s_wr = 0; static uint32_t s_n = 0, s_gate_big = 0;
                    const double g_us = res[i + 2] / 19.2;
                    s_run += res[i + 1] / 19.2; s_post += res[i + 3] / 19.2; s_wr += res[i] & 0xffff; if (g_us > 20000.0) s_gate_big++; else s_gate += g_us; s_n++;
                    if ((s_n & 31) == 0) { GGML_LOG_INFO("ggml-hex: armed step phases (avg of %u): ops-ahead %.0f us, request wait %.0f us (%u waits > 20 ms excluded), resolve+arm+V %.0f us, dspqueue_write %.0f us\n", s_n, s_run / s_n, s_gate / (s_n - s_gate_big ? s_n - s_gate_big : 1), s_gate_big, s_post / s_n, s_wr / s_n); }
                    continue;
                }
                if (cs == 133) { static uint32_t cn = 0; if ((++cn & 31) == 1 || (res[i + 1] & 31) == 0) GGML_LOG_INFO("ggml-hex: memdec armed steps: resolved %u misses %u last arm reason 0x%x\n", res[i + 1], res[i + 2], res[i + 3]); continue; }
                if (cs >= 186 && cs <= 188) {   // (diag.ledger): byte ledger, raw records (sched/tools/schedir/byte_ledger.py)
                    fprintf(stderr, "ggml-hex: mdledger %u %u %u %u %u\n", cs, res[i] & 0xffff, res[i + 1], res[i + 2], res[i + 3]);
                    continue;
                }
                if (cs >= 170 && cs <= 173) {   // (unreachable since: the 147..175 block above prints the same layout) // OB (diag.trace): debug trace chunks (170 / 173 = chunk + 65536), header (171), padding (172)
                    if (cs == 170) { fprintf(stderr, "ggml-hex: mdtrace %u %u %u %u\n", res[i] & 0xffff, res[i + 1], res[i + 2], res[i + 3]); md_trc_rx_chunks++; }
                    else if (cs == 173) { fprintf(stderr, "ggml-hex: mdtrace %u %u %u %u\n", (res[i] & 0xffff) + 65536u, res[i + 1], res[i + 2], res[i + 3]); md_trc_rx_chunks++; }
                    else if (cs == 171) { fprintf(stderr, "ggml-hex: mdtrace-header events %u recorded %u target-step %u\n", res[i + 1], res[i + 2], res[i + 3]); md_trc_rx_hdr = true; md_trc_rx_ne = res[i + 2]; }
                    continue;
                }
                if (cs == 190) { fprintf(stderr, "ggml-hex: mdstamps-dropped record %u ops %u (no room below word %u, at %u): the per-op table of this batch is not reported\n", res[i] & 0xffff, res[i + 1], res[i + 3], res[i + 2]); continue; }   // visible truncation
                if (cs == 185 || cs == 189) {   // 185 also reaches the 147..175 block (op starts of the step engine table)   // OB (MDDECT): op start (185) / op end (189) of every op, us after the begin of the step, averaged over the decode batches, printed every 96th
                    static double os_[400], oe_[400]; static uint32_t on_ = 0, onops = 0;
                    const uint32_t o = res[i] & 0xffff;
                    for (uint32_t j = 0; j < 3 && o + j < 400; j++) { (cs == 185 ? os_ : oe_)[o + j] += res[i + 1 + j] / 19.2; if (cs == 189 && res[i + 1 + j] && o + j + 1 > onops) onops = o + j + 1; }
                    if (cs == 189 && (i + 4 > n || (res[i + 4] >> 16) != 189)) {   // last 189 record of this response: one step accumulated
                        if (++on_ % 96 == 0) {
                            std::string a = "op start us (avg):", b = "op end us (avg):"; char t[32];
                            for (uint32_t k = 0; k < onops; k++) { snprintf(t, sizeof t, " %u:%.0f", k, os_[k] / on_); a += t; snprintf(t, sizeof t, " %u:%.0f", k, oe_[k] / on_); b += t; }
                            fprintf(stderr, "ggml-hex: %s\nggml-hex: %s\n", a.c_str(), b.c_str());
                        }
                    }
                    continue;
                }
                if (cs == 176 || cs == 177) {   // (diag.arena_count): arena copies of the DMA choke point per call site (first 3 decode batches)
                    static uint32_t n176 = 0;
                    if (cs == 176) n176++;
                    if (n176 <= 3) {
                        if (cs == 176) fprintf(stderr, "md-arena: batch fp 0x%08x sites %u lost %u pointer changes %u\n", res[i + 1], res[i] & 0xffff, res[i + 2], res[i + 3]);
                        else fprintf(stderr, "md-arena: site %u ra 0x%06x op %u rows %u bytes %u\n", res[i] & 0xffff, res[i + 1] & 0xffffff, res[i + 1] >> 24, res[i + 2], res[i + 3]);
                    }
                    continue;
                }
                if (cs == 131) { GGML_LOG_ERROR("ggml-hex: memdec step FAILURE code %u arg 0x%x arg2 0x%x arg3 0x%x (%.1f ms from the failure to this response if arg3 is a duration)\n", res[i] & 0xffff, res[i + 1], res[i + 2], res[i + 3], res[i + 3] / 19200.0); continue; }
                if (cs == 114) { const uint32_t v = res[i + 3]; if (v == 0xfffffffeu) GGML_LOG_INFO("gemvtest not run (no split-layout Q4_0 GEMV with K = 2048 in the first batch, or VTCM / threads too small: vtcm %u KiB nk %u)\n", res[i + 1], res[i + 2]); else if (v >= 0x80000000u) GGML_LOG_INFO("gemvtest wait timed out at site %u\n", v & 0xffff); else GGML_LOG_INFO("gemvtest tile rows %u K %u: output mismatches vs the serial kernel %u %s\n", res[i + 1], res[i + 2] * 32, v, v ? "FAIL" : "PASS"); continue; }
                if (cs == 115) { GGML_LOG_INFO("gemvtest run %.3f ms, ring %u B, layout %u\n", res[i + 1] / 19.2e3, res[i + 2], res[i + 3]); continue; }
                if (cs >= 110 && cs <= 112) {
                    const double tt = res[i + 1] / 19.2e6;
                    if (cs == 110) { const uint32_t v = res[i + 3]; if (v >= 0x80000000u) GGML_LOG_INFO("schedtest mode %u: wait timed out at site %u\n", res[i + 1], v & 0xffff); else if (v >= 0xfffffffdu) GGML_LOG_INFO("schedtest not run (%s)\n", v == 0xfffffffeu ? "VTCM or threads too small" : "no memory"); else GGML_LOG_INFO("schedtest mode %u items %u mismatches %u %s\n", res[i + 1], res[i + 2], v, v ? "FAIL" : "PASS"); }
                    if (cs == 111) GGML_LOG_INFO("schedtest run %.3f ms, waits %u signals %u\n", tt * 1e3, res[i + 2], res[i + 3]);
                    if (cs == 112) GGML_LOG_INFO("schedtest ring %u bytes\n", res[i + 1]);
                    continue;
                }
                if (cs >= 100 && cs <= 105) {
                    const uint32_t a = res[i] & 0xffff, b = res[i + 1], c = res[i + 2], v = res[i + 3];
                    if (v >= 0xfffffffdu && v < 0x80000000u) { GGML_LOG_INFO("hwtest: not run (%s)\n", v == 0xfffffffeu ? "VTCM or threads too small" : "no memory"); continue; }
                    if (v >= 0x80000000u) { GGML_LOG_INFO("hwtest cs %u (arg %u %u): wait timed out at site %u\n", cs, b, a, v & 0xffff); continue; }
                    if (cs == 100) GGML_LOG_INFO("hwtest H1 dma-done-visible (variant 0 owner polls, 1 owner pops first, 2 owner spins WITHOUT dmpoll) consumers %u variant %u iters %u mismatches %u %s\n", a - 1, b, c, v, v ? "FAIL" : "PASS");
                    if (cs == 101) GGML_LOG_INFO("hwtest H2 vtcm-token-visible consumers %u %s iters %u mismatches %u %s\n", a - 1, b ? "hvx" : "scalar", c, v, v ? "FAIL" : "PASS");
                    if (cs == 102) GGML_LOG_INFO("hwtest H3 thread %u %s %s iters %u mismatches %u %s\n", a, (b >> 1) ? "dma-write-then-load" : "store-then-dma-read", (b & 1) ? "with-coherence-op" : "no-coherence-op (expect>0)", c, v, ((b & 1) ? v == 0 : true) ? "OK" : "FAIL");
                    if (cs == 103) GGML_LOG_INFO("hwtest H7 dma-ring capacity %u pushed-before-full %u balance %s\n", b, c, v ? "FAIL" : "PASS");
                    if (cs == 104) GGML_LOG_INFO("hwtest H6a dma-order same-chain violations %u of %u %s\n", v, c, v ? "FAIL" : "PASS");
                    if (cs == 105) GGML_LOG_INFO("hwtest H6b cross-chain: small transfer on chain B completed before the large one on chain A in %u of %u rounds\n", b, c);
                    continue;
                }
                if (cs == 90) {
                    const uint32_t R = res[i] & 0xffff, C = res[i + 1] >> 16, D = res[i + 1] & 0xffff;
                    if (res[i + 3] >= 0xfffffffeu) GGML_LOG_INFO("hmxbench gemm R %u C %u D %u: %s\n", R, C, D, res[i + 3] == 0xfffffffeu ? "does not fit VTCM" : "no HMX queue");
                    else { const double t = res[i + 3] / 19.2e6, fl = 2.0 * (R * 32.0) * (C * 32.0) * (D * 32.0) * res[i + 2]; GGML_LOG_INFO("hmxbench gemm M %u N %u K %u: %.2f us/job, %.3f TFLOP/s\n", R * 32, C * 32, D * 32, t * 1e6 / res[i + 2], fl / t / 1e12); }
                    continue;
                }
                if (cs == 91 || cs == 90) GGML_LOG_ERROR("ggml-hex: rec %u raw 0x%08x 0x%08x 0x%08x 0x%08x (pf failure diag when a step failed: 90 = err, hook calls, dm status, tiles; 91 = diag[i], diag[i+1])\n", cs, res[i], res[i + 1], res[i + 2], res[i + 3]);
                if (cs == 91) {
                    if (res[i + 3] >= 0xfffffffeu) { GGML_LOG_INFO("hmxbench dequant: does not fit VTCM\n"); continue; }
                    const double t = res[i + 3] / 19.2e6, tiles = res[i + 2]; const uint32_t T = res[i] & 0xffff;
                    GGML_LOG_INFO("hmxbench dequant q4_0s->fp16 threads %u: %.2f us per 8x64 tile block, %.1f Mtiles/s total (%.2f per thread), %.2f GB/s Q4 in, %.2f GB/s fp16 out\n", T, t * 1e6 / (tiles / 512), tiles / t / 1e6, tiles / t / 1e6 / T, tiles * 576 / t / 1e9, tiles * 2048 / t / 1e9);
                    continue;
                }
                if (cs == 56) {   // leaf (GGML_HEXAGON_MDVBENCH=fa256): head_dim-256 decode FA body, one Qwen3.5-0.8B layer from VTCM
                    const uint32_t thr = res[i] & 0xffff, w1 = res[i + 1];
                    if (res[i + 3] == 0xfffffffeu) { GGML_LOG_INFO("fa256leaf not run: VTCM too small\n"); continue; }
                    GGML_LOG_INFO("fa256leaf thr %u seg %u softmax %s kvh %u G %u us/layer %.3f maxrel %.3g\n", thr, w1 & 0xff, ((w1 >> 8) & 1) ? "f32" : "f16",
                                  (w1 >> 16) & 0xff, w1 >> 24, res[i + 2] / 307.2, res[i + 3] == 0xffffffffu ? -1.0 : res[i + 3] / 1e7);
                    continue;
                }
                if (cs == 60) {   // KVL device bench record: mdvb <id> <shape> thr <n> us <t> gbps <r>
                    const uint32_t idx = res[i + 1] & 0xffff, sh = res[i + 1] >> 16, prm = res[i + 2], thr = res[i] & 0xffff;
                    if (idx < sizeof(kvl_ids) / sizeof(kvl_ids[0])) {
                        const unsigned op = kvl_ids[idx].op;   // 0 fa_qk 1 fa_pv 2 gemv 3 rmsnorm 4 swiglu 5 add 7 fa_qk64 8 fa_pv64
                        char shp[48]; double bytes;
                        if (op == 2) { snprintf(shp, sizeof(shp), "r%u.k%u", sh + 1, prm); bytes = (double) (sh + 1) * (prm / 32) * 576; }
                        else if (op == 3 || op == 4 || op == 5) { snprintf(shp, sizeof(shp), "n%u", prm); bytes = 12.0 * prm; }
                        else if (op >= 9) { snprintf(shp, sizeof(shp), "s%u", sh); bytes = 0.0; }   // ops: shape index (kvl-check.h shapes), no byte rate
                        else { snprintf(shp, sizeof(shp), "nh%u", sh == 0 ? 1 : sh == 1 ? 2 : 4); bytes = 64.0 * ((op == 0 || op == 1) ? 256 : 128); }
                        const double us = res[i + 3] / 307.2;
                        GGML_LOG_INFO("mdvb %s %s thr %u us %.3f gbps %.2f\n", kvl_ids[idx].id, shp, thr, us, us > 0 ? bytes * thr / (us * 1000.0) : 0.0);
                    }
                    continue;
                }
                if (cs == 64) { GGML_LOG_INFO("mdebound STUCK desc %u addr 0x%llx kind %u\n", res[i + 1], (unsigned long long) res[i + 2] | ((unsigned long long) (res[i + 3] & 0xfffffff) << 32), res[i + 3] >> 28); continue; }
                if (cs == 66) { GGML_LOG_INFO("mdebound STUCK tensor flags 0x%x data_lo 0x%x size_lo %u ne0 %u\n", res[i] & 0xffff, res[i + 1], res[i + 2], res[i + 3]); continue; }
                if (cs == 67) { GGML_LOG_INFO("mdebound STUCK tensor ne1 %u data_hi %u size_hi %u\n", res[i + 1], res[i + 2], res[i + 3]); continue; }
                if (cs == 68) { GGML_LOG_INFO("mdebound first K addr 0x%x first weight 0x%x vtcm 0x%x\n", res[i + 1], res[i + 2], res[i + 3]); continue; }
                if (cs == 69) { const unsigned ckc_ = res[i] & 15; GGML_LOG_INFO("mdebound cont kind %s K %u T %u thread %u tiles %u us/tile %.3f\n", ckc_ <= 2 ? "gemv" : ckc_ == 4 ? "scalar" : "hvxload", (ckc_ == 2 || ckc_ == 5) ? 8192 : 2048, (res[i] >> 4) & 15, res[i + 1], res[i + 2], res[i + 3] / 19.2 / res[i + 2]); continue; }
                if (cs == 71) { GGML_LOG_ERROR("ggml-hex: mdebound contended replay refused (reason %u: 1 scalar threads > queue, 2 six-thread mode needs 6 HVX contexts, 3 compute threads > HVX contexts; kind %u threads %u, HVX contexts %u, queue threads %u)\n", res[i] & 0xffff, res[i + 1] >> 8, res[i + 1] & 0xff, res[i + 2], res[i + 3]); abort(); }
                if (cs == 70) { GGML_LOG_INFO("mdebound pmu part %u: %u %u %u\n", res[i] & 0xffff, res[i + 1], res[i + 2], res[i + 3]); continue; }
                if (cs == 72) { GGML_LOG_INFO("mdebound pmu mode %u part %u: %u %u %u\n", (res[i] >> 8) & 0xff, res[i] & 0xff, res[i + 1], res[i + 2], res[i + 3]); continue; }
                if (cs == 81) { const double ms = res[i + 3] / 19200.0, mib = res[i + 2] / 1024.0; GGML_LOG_INFO("mdreplay variant %u desc %u MiB %.2f ms %.3f GBps %.2f\n", res[i] & 15, res[i + 1], mib, ms, mib * 1.048576 / ms); continue; }
                if (cs == 82) { GGML_LOG_INFO("mdreplay stream: desc %u 2-D %u records(K/V,state) %u\n", res[i + 1], res[i + 2], res[i + 3]); continue; }
                if (cs == 65) { GGML_LOG_INFO("mdebound STUCK mode/rep/step 0x%x bytes %u rows %u stride %u\n", res[i] & 0xffff, res[i + 1], res[i + 2], res[i + 3]); continue; }
                if (cs == 63) { GGML_LOG_INFO("mdebound bytes batch %u tag %u cfg %u weights %.2f MiB kv %.2f MiB state %.2f MiB\n", (res[i] >> 12) & 15, (res[i] >> 8) & 15, res[i] & 0xf, res[i + 1] / 1024.0, res[i + 2] / 1024.0, res[i + 3] / 1024.0); continue; }
                if (cs == 62) {   // effective bound record: mdebound mode <0 plain | 1 pre-walk> n_kv <n> desc <n> MiB <b> ms <t> GBps <r>
                    const double ms = res[i + 3] / 19200.0, mib = res[i + 2] / 1024.0;
                    GGML_LOG_INFO("mdebound batch %u mode %u n_kv %u desc %u MiB %.2f ms %.3f GBps %.2f\n", (res[i] >> 4) & 15, res[i] & 15, (opt_md_ebound & 0xffff) > 1 ? (opt_md_ebound & 0xffff) : ((res[i] >> 8) & 0xff ? 1024u : 256u), res[i + 1], mib, ms, mib * 1.048576 / ms);
                    continue;
                }
                if (cs == 58) {   // KVL device bench died: kind 1 = result words full (w1 records dropped), 2 = registry wider than md_vbmask (w1 = rows, w2 = mask bits)
                    GGML_LOG_ERROR("ggml-hex: KVL device bench incomplete: %s (%u / %u); the bench results of this run are void\n",
                                   (res[i] & 0xffff) == 1 ? "result words full, records dropped" : "registry rows past the md_vbmask width", res[i + 1], res[i + 2]);
                    abort();
                }
                if (cs == 59) {   // device check: output lanes that differ bitwise from the default kernel on the same inputs
                    const uint32_t idx = res[i + 1] & 0xffff, sh = res[i + 1] >> 16;
                    if (idx < sizeof(kvl_ids) / sizeof(kvl_ids[0])) GGML_LOG_INFO("mdvb2 bits %s %u differ %u of %u\n", kvl_ids[idx].id, sh, res[i + 2], res[i + 3]);
                    continue;
                }
                if (cs == 61) {   // KVL device correctness record: mdvc <id> <shape> rms_ulp <variant> default <default> ok <0|1>
                    const uint32_t idx = res[i + 1] & 0xffff, sh = res[i + 1] >> 16;
                    if (idx < sizeof(kvl_ids) / sizeof(kvl_ids[0]))
                        GGML_LOG_INFO("mdvc %s %u rms_ulp %.3f default %.3f ok %u\n", kvl_ids[idx].id, sh == 0 ? 1 : sh == 1 ? 2 : 4, res[i + 2] / 1000.0, res[i + 3] / 1000.0, res[i] & 0xffff);
                    continue;
                }
                if (cs == 50) { md_map.clear(); md_map3.clear(); md_map_mib = res[i + 2]; }
                if (cs == 51) {
                    md_map.push_back({ res[i + 1] >> 16, res[i + 1] & 0xffff }); md_map3.push_back(res[i + 3] & 0xffff);
                    if (res[i + 2]) { md_map.push_back({ res[i + 2] >> 16, res[i + 2] & 0xffff }); md_map3.push_back(res[i + 3] >> 16); }
                }
                if (cs == 52 && !md_map.empty()) {
                    // boundary = first chunk after which >= 90 % of the chunks are slow (2-D shape < 64 GB/s)
                    const size_t nc = md_map.size();
                    size_t bnd = nc;
                    for (size_t c = 0; c < nc; c++) {
                        size_t ns = 0;
                        for (size_t d = c; d < nc; d++) ns += md_map[d].first < 6400;
                        if (md_map[c].first < 6400 && ns * 10 >= (nc - c) * 9) { bnd = c; break; }
                    }
                    std::vector<uint32_t> f2, s2, f1, s1, f3, s3;
                    for (size_t c = 0; c < nc; c++) {
                        (md_map[c].first < 6400 ? s2 : f2).push_back(md_map[c].first);
                        (md_map[c].first < 6400 ? s1 : f1).push_back(md_map[c].second);
                        if (c < md_map3.size()) (md_map[c].first < 6400 ? s3 : f3).push_back(md_map3[c]);
                    }
                    auto med = [](std::vector<uint32_t> v) { if (v.empty()) return 0.0; std::sort(v.begin(), v.end()); return v[v.size() / 2] / 100.0; };
                    GGML_LOG_INFO("ggml-hex: memdec-map buffer %u MiB chunks %zu slow %u boundary %zu MiB (chunk %zu) | 2-D GB/s fast %.1f slow %.1f | 1-D fast %.1f slow %.1f | 2-D 576/576 fast %.1f slow %.1f | %.1f ms\n",
                                  md_map_mib, nc, res[i] & 0xffff, bnd * 8, bnd, med(f2), med(s2), med(f1), med(s1), med(f3), med(s3), res[i + 1] / 19200.0);
                    std::string bits;
                    for (size_t c = 0; c < nc; c++) bits += md_map[c].first < 6400 ? 'S' : '.';
                    GGML_LOG_INFO("ggml-hex: memdec-map chunks %s\n", bits.c_str());
                }
                if (cs == 53) { mx_nc = res[i + 1]; mx_mib = res[i + 2]; mx_bits[0] = mx_bits[1] = mx_bits[2] = mx_bits[3] = 0; }
                if (cs == 54) { const uint32_t h = (res[i] & 0xf) ? 2 : 0; mx_bits[h] = res[i + 1]; mx_bits[h + 1] = res[i + 2]; }
                if (cs == 55) {   // Q4B (MDF2 MAPALL): map of another weight buffer
                    std::string bits;
                    for (uint32_t c = 0; c < mx_nc && c < 128; c++) bits += ((mx_bits[c >> 5] >> (c & 31)) & 1) ? 'S' : '.';
                    GGML_LOG_INFO("ggml-hex: memdec-mapx buffer %u size %u MiB chunks %u slow %u | 2-D GB/s mean fast %.1f slow %.1f | %.1f ms | %s\n",
                                  res[i] & 0xffff, mx_mib, mx_nc, res[i + 1], (res[i + 2] >> 16) / 100.0, (res[i + 2] & 0xffff) / 100.0,
                                  res[i + 3] / 19200.0, bits.c_str());
                }
                GGML_LOG_INFO("ggml-hex: memdec-bench case %u thr %u var %u desc %u : %u\n",
                              res[i] >> 16, res[i] & 0xffff, res[i + 1], res[i + 2], res[i + 3]);
            }
        }

        HEX_VERBOSE("ggml-hex: %s opqueue-pop batch #%llu : n-bufs %u n-tensors %u n-ops %u : m-size %zu b-size %zu t-size %zu o-size %zu\n",
                shm_buf->sess->c_name(), (unsigned long long) rsp.seq, rsp.n_bufs, rsp.n_tensors, rsp.n_ops,
                (size_t) dbuf.size, b_size, t_size, o_size);

        uint8_t * m_ptr = (uint8_t*) dbuf.ptr;
        uint8_t * p_ptr = m_ptr + (b_size + t_size + o_size);

        if (rsp.n_ops > 0) {
            auto & ops = op_cache[slot];
            GGML_ASSERT(rsp.n_ops <= ops.size());

            const htp_prof_desc * pd = (const htp_prof_desc *) p_ptr;
            const htp_trace_desc * trace_events = nullptr;
            if (opt_profile == 3) {
                trace_events = (const htp_trace_desc *) (p_ptr + p_size);
            }

            if (opt_profile) {
                ggml_hexagon_dump_batch_prof(shm_buf->sess->name, rsp);
            }
            if (opt_md_vbcfg & 0x00400000u) {   // a4k25: MDFACHK records outside the MDDECT block (fdiag3 printed none without MDDECT)
                const uint32_t * res = (const uint32_t *) ((const uint8_t *) dbuf.ptr + m_size);
                if ((opt_md_vbcfg & 0x00400000u) && res[HTP_MD_RES_WORDS - 1300] <= 40)
                    for (uint32_t i = 0; i < res[HTP_MD_RES_WORDS - 1300]; i++) { const uint32_t * r = &res[HTP_MD_RES_WORDS - 1299 + i * 7]; float fe, fr, fz; memcpy(&fe, &r[3], 4); memcpy(&fr, &r[4], 4); memcpy(&fz, &r[6], 4);
                        GGML_LOG_INFO("ggml-hex: facchk op %u DK %u n_kv %u n_head %u maxerr %.6g maxref %.6g rel %.4g kernel %u threads %u cp %d blk %u maxerr_zero_row %.6g rel_zero_row %.4g\n", r[0], r[1] & 0xfff, r[2] & 0xffff, r[2] >> 16, fe, fr, fr > 0 ? fe / fr : 0.0f,
                                      r[5] & 0xff, (r[5] >> 8) & 0xff, (int) (r[1] >> 12) - 1, (r[5] >> 16) & 1u, fz, fr > 0 ? fz / fr : 0.0f); }
            }
            if (opt_md_flags2 & HTP_MD2_DECT) {   // memdec: also with all other memdec flags off
                // memdec: DSP-side decoder window (qtimer 19.2 MHz)
                const uint32_t * res = (const uint32_t *) ((const uint8_t *) dbuf.ptr + m_size);
                if (opt_md_flags2 & HTP_MD2_ATTFQ) {
                    GGML_LOG_INFO("ggml-hex: memdec-attfq candidates %u last-fail %u fused %u\n", res[HTP_MD_RES_WORDS - 40] >> 16,
                                  res[HTP_MD_RES_WORDS - 40] & 0xffff, res[HTP_MD_RES_WORDS - 41]);
                }
                if (opt_md_tail & HTP_TAIL_STEP) {   // schedule step statistics of this batch (zero hook calls = batch ran the old path)
                    const uint32_t * r = res + HTP_MD_RES_WORDS;
                    if (r[-68]) GGML_LOG_INFO("ggml-hex: memdec-step agent blocked-wait %u blocked-ring %u hooks %u desc %u | worker blocked ticks hw %u %u %u %u %u sw %u %u %u %u %u | hw waits %u %u %u %u %u (19.2 MHz)\n",
                        r[-67] & 0xffff, r[-67] >> 16, r[-68], r[-69], r[-70], r[-71], r[-72], r[-73], r[-74], r[-75], r[-76], r[-77], r[-78], r[-79], r[-80], r[-81], r[-82], r[-83], r[-84]);
                }
                if ((opt_md_flags2 & HTP_MD2_KVS) || (opt_md_idle & HTP_IDLE_HKVS)) {   // memdec debug (Q35KV: HMX FA records)
                    GGML_LOG_INFO("ggml-hex: memdec-kvs ring %u fail %u reason %u plans %u\n", res[HTP_MD_RES_WORDS - 42],
                                  res[HTP_MD_RES_WORDS - 43] >> 16, res[HTP_MD_RES_WORDS - 43] & 0xffff, res[HTP_MD_RES_WORDS - 44]);
                }
                if (opt_md_ring) {   // memdec debug: FAs with K/V window plans, window slots, side blocks per batch, fallbacks
                    GGML_LOG_INFO("ggml-hex: memdec-kvw fa %u slots %u blocks %u fallback %u ring %u KiB reserve %u KiB\n", res[HTP_MD_RES_WORDS - 47] & 0xff,
                                  (res[HTP_MD_RES_WORDS - 47] >> 8) & 0xff, res[HTP_MD_RES_WORDS - 47] >> 16, res[HTP_MD_RES_WORDS - 48],
                                  res[HTP_MD_RES_WORDS - 54] & 0xffff, res[HTP_MD_RES_WORDS - 54] >> 16);
                    if (res[HTP_MD_RES_WORDS - 53]) GGML_LOG_INFO("ggml-hex: memdec-badop op %u opcode %u status %u\n", (res[HTP_MD_RES_WORDS - 53] & 0xffff) - 1,
                                                                 (res[HTP_MD_RES_WORDS - 53] >> 16) & 0xff, res[HTP_MD_RES_WORDS - 53] >> 24);
                }
                if (opt_md_leaf & HTP_LEAF_ON) {   // memdec debug (cumulative over the session)
                    GGML_LOG_INFO("ggml-hex: memdec-leaf probes %u rows %u dropped %u\n", res[HTP_MD_RES_WORDS - 59], res[HTP_MD_RES_WORDS - 58],
                                  res[HTP_MD_RES_WORDS - 57]);
                }
                if (opt_md_f2 & HTP_F2_GDNREC) {   // memdec debug
                    GGML_LOG_INFO("ggml-hex: memdec-gdnrec ops %u fail %u reason %u\n", res[HTP_MD_RES_WORDS - 45],
                                  res[HTP_MD_RES_WORDS - 46] >> 16, res[HTP_MD_RES_WORDS - 46] & 0xffff);
                    if ((res[HTP_MD_RES_WORDS - 65] >> 16) == 0x7751u) { static uint32_t wq_last = 0; if (res[HTP_MD_RES_WORDS - 66] - wq_last >= 20000 || !wq_last) { wq_last = res[HTP_MD_RES_WORDS - 66]; GGML_LOG_INFO("ggml-hex: memdec-wq protocol %s, jobs %u\n", (res[HTP_MD_RES_WORDS - 65] & 1) ? "old (MDWQOLD)" : "job-number (fix)", res[HTP_MD_RES_WORDS - 66]); } }
                    if (opt_armchk && res[HTP_MD_RES_WORDS - 1705]) { std::array<uint32_t, 11> r; for (uint32_t j = 0; j < 11; j++) r[j] = res[HTP_MD_RES_WORDS - 1705 + j]; armr_log.push_back(r); }
                    if (opt_armchk) {
                        arm_ev_n = res[HTP_MD_RES_WORDS - 1779] < 12 ? res[HTP_MD_RES_WORDS - 1779] : 12; arm_cnt = res[HTP_MD_RES_WORDS - 1778];
                        for (uint32_t i = 0; i < arm_ev_n; i++) for (uint32_t j = 0; j < 6; j++) arm_ev[i][j] = res[HTP_MD_RES_WORDS - 1777 + i * 6 + j];
                    }
                    if (opt_farec) {
                        const uint32_t nf = res[HTP_MD_RES_WORDS - 2500];
                        for (uint32_t i = 0; i < nf && i < 20; i++) { std::array<uint32_t, 36> r; for (uint32_t j = 0; j < 36; j++) r[j] = res[HTP_MD_RES_WORDS - 2499 + i * 36 + j]; far_log.push_back(r); }
                        spec_ev_n = res[HTP_MD_RES_WORDS - 1600] < 16 ? res[HTP_MD_RES_WORDS - 1600] : 16;
                        for (uint32_t i = 0; i < spec_ev_n; i++) for (uint32_t j = 0; j < 6; j++) spec_ev[i][j] = res[HTP_MD_RES_WORDS - 1599 + i * 6 + j];
                    }
                    if (opt_gc_quiet) {
                        for (uint32_t i = 0; i < res[HTP_MD_RES_WORDS - 1000] && i < 64; i++) { std::array<uint32_t, 11> r; for (uint32_t j = 0; j < 11; j++) r[j] = res[HTP_MD_RES_WORDS - 999 + i * 11 + j]; gc_log.push_back(r); }
                        const uint32_t w[12] = { res[HTP_MD_RES_WORDS - 62], res[HTP_MD_RES_WORDS - 49], res[HTP_MD_RES_WORDS - 50], res[HTP_MD_RES_WORDS - 51], res[HTP_MD_RES_WORDS - 52], res[HTP_MD_RES_WORDS - 60], res[HTP_MD_RES_WORDS - 56], res[HTP_MD_RES_WORDS - 61], res[HTP_MD_RES_WORDS - 63], res[HTP_MD_RES_WORDS - 64], 0, 0 };
                        memcpy(gc_sum_words, w, sizeof(w));
                    } else
                    if (opt_md_vbcfg & 0x04000000u) GGML_LOG_INFO("ggml-hex: mdgdnchk ops %u R %u R!=D %u W!=D %u (D %u) R!=W(noD) %u unmatched %u first 0x%08x inputs-stale %u (first 0x%08x)\n", res[HTP_MD_RES_WORDS - 62], res[HTP_MD_RES_WORDS - 49],
                                  res[HTP_MD_RES_WORDS - 50], res[HTP_MD_RES_WORDS - 51], res[HTP_MD_RES_WORDS - 52], res[HTP_MD_RES_WORDS - 60], res[HTP_MD_RES_WORDS - 56], res[HTP_MD_RES_WORDS - 61], res[HTP_MD_RES_WORDS - 63], res[HTP_MD_RES_WORDS - 64]);
                    if ((opt_md_vbcfg & 0x04000000u) && !opt_gc_quiet && res[HTP_MD_RES_WORDS - 1000] <= 64)
                        for (uint32_t i = 0; i < res[HTP_MD_RES_WORDS - 1000]; i++) { const uint32_t * r = &res[HTP_MD_RES_WORDS - 999 + i * 11];
                            GGML_LOG_INFO("ggml-hex: gcrec op %u layer %u in %08x %08x %08x %08x %08x w %08x %08x %08x %08x\n", r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10]); }
                    if (opt_md_idle & HTP_IDLE_AGWB) GGML_LOG_INFO("ggml-hex: memdec-agwb ops %u desc %u (cumulative, mod 2^16)\n",
                                  res[HTP_MD_RES_WORDS - 55] & 0xffff, res[HTP_MD_RES_WORDS - 55] >> 16);   // Q35WB debug
                }
                if (opt_md_pwr && res[HTP_MD_RES_PWR] == 0x4d445057u) {   // memdec F1: once per change of the applied set / return codes
                    static uint32_t md_pwr_last[2] = { 0, 0 };
                    if (res[HTP_MD_RES_PWR + 1] != md_pwr_last[0] || res[HTP_MD_RES_PWR + 2] != md_pwr_last[1]) {
                        md_pwr_last[0] = res[HTP_MD_RES_PWR + 1]; md_pwr_last[1] = res[HTP_MD_RES_PWR + 2];
                        const uint32_t rc = res[HTP_MD_RES_PWR + 2];
                        GGML_LOG_INFO("ggml-hex: memdec-pwr applied 0x%x rc ddrperf 0x%02x bw 0x%02x ceng 0x%02x v3 0x%02x (0 ok, fe unsupported, ff not tried)"
                                      " core %u MHz max-bus-bw %u GB/s core-corner %u\n", res[HTP_MD_RES_PWR + 1], rc & 0xff, (rc >> 8) & 0xff, (rc >> 16) & 0xff, rc >> 24,
                                      res[HTP_MD_RES_PWR + 3] & 0xffff, res[HTP_MD_RES_PWR + 3] >> 16, HTP_PWR_CORE(res[HTP_MD_RES_PWR + 1]));
                    }
                    {   // a requested vote that the DSP rejected is fatal (the DSP also ended the batch); rc 0xff = not tried
                        const uint32_t rc = res[HTP_MD_RES_PWR + 2], w = opt_md_pwr;
                        const uint32_t r3 = rc >> 24, rd = rc & 0xff, rb = (rc >> 8) & 0xff, rce = (rc >> 16) & 0xff;
                        const uint32_t code = !(w & HTP_PWR_OFF) && (w & (HTP_PWR_DDRPERF | HTP_PWR_LAT | HTP_PWR_PERF | HTP_PWR_CORE_M)) && r3 && r3 != 0xff ? 170 :
                                              !(w & HTP_PWR_OFF) && (w & HTP_PWR_DDRPERF) && rd && rd != 0xff ? 171 :
                                              !(w & HTP_PWR_OFF) && (w & HTP_PWR_BW) && rb && rb != 0xff ? 172 :
                                              !(w & HTP_PWR_OFF) && (w & HTP_PWR_CENG) && rce && rce != 0xff ? 173 : 0;
                        if (code) GGML_ABORT("memdec-pwr: requested power vote rejected by the DSP: failure %u (170 DCVS v3, 171 DDR perf mode, 172 bus bandwidth, 173 CENG bus), "
                                             "MDPWR 0x%x rc word 0x%08x; the chip's accepted bits are devices.json capabilities.pwr_mask", code, w, rc);
                    }
                    if (res[HTP_MD_RES_PWR + 1] & HTP_PWR_CLK) GGML_LOG_INFO("ggml-hex: memdec-clk core %u MHz\n", res[HTP_MD_RES_PWR + 3] & 0xffff);
                }
                if ((opt_md_f2 & HTP_F2_SDCNT) && res[HTP_MD_RES_SD] == 0x4d445344u) {   // smalldma: per phase n / bytes / us / agent bytes
                    const uint32_t * q = res + HTP_MD_RES_SD + 1;
                    GGML_LOG_INFO("ggml-hex: memdec-sd op %u %u %.1f %u | prep %u %u %.1f %u | cons %u %u %.1f %u | out %u %u %.1f %u | prepwait %.1f sh %u/%u\n",
                                  q[0], q[1], q[2] / 2112.0, q[3], q[4], q[5], q[6] / 2112.0, q[7], q[8], q[9], q[10] / 2112.0, q[11],
                                  q[12], q[13], q[14] / 2112.0, q[15], q[16] / 2112.0, q[17], q[18]);   // core cycles at 2112 MHz
                }
                if (res[HTP_MD_RES_WORDS - 93] == 0x4d445051u)   // split of before-step-bind
                    GGML_LOG_INFO("ggml-hex: memdec-dect prologue: l2clean %.1f bufs %.1f tensors %.1f (arena pre %.1f) wake %.1f diagmap %.1f plan %.1f us\n", res[HTP_MD_RES_WORDS - 87] / 19.2, res[HTP_MD_RES_WORDS - 88] / 19.2,
                                  res[HTP_MD_RES_WORDS - 89] / 19.2, res[HTP_MD_RES_WORDS - 94] / 19.2, res[HTP_MD_RES_WORDS - 90] / 19.2, res[HTP_MD_RES_WORDS - 91] / 19.2, res[HTP_MD_RES_WORDS - 92] / 19.2);
                GGML_LOG_INFO("ggml-hex: memdec-dect n-ops %u ok %d : pre %.1f dec %.1f head %.1f post %.1f us (dsp usec %u) prologue split: before-step-bind %.1f in-step-bind %.1f\n", rsp.n_ops,
                              res[HTP_MD_RES_DECT] == 0x4d444543u, res[HTP_MD_RES_DECT + 1] / 19.2, res[HTP_MD_RES_DECT + 2] / 19.2,
                              res[HTP_MD_RES_DECT + 3] / 19.2, res[HTP_MD_RES_DECT + 4] / 19.2, rsp.usecs, res[HTP_MD_RES_WORDS - 85] / 19.2, res[HTP_MD_RES_WORDS - 86] / 19.2);
            }
            if ((opt_md_flags2 & HTP_MD2_SPECDBG) && opt_md_flags) {
                // memdec: speculative-step state words (state 1 = committed speculative step, 2 = normal batch)
                const uint32_t * res = (const uint32_t *) ((const uint8_t *) dbuf.ptr + m_size);
                if (res[HTP_MD_RES_SPEC] == 0x4d445350u) {
                    GGML_LOG_INFO("ggml-hex: memdec-spec state %u armed %u commits %u miss %u timeouts %u armfail %u reason %u tok %u gate %.1f us arm %.1f us rsp-armed %u"
                                  " | last miss %u off 0x%x dsp 0x%08x host 0x%08x argmax %.1f us resolves %llu\n",
                                  res[HTP_MD_RES_SPEC + 1] & 0xff, (res[HTP_MD_RES_SPEC + 1] >> 8) & 1, res[HTP_MD_RES_SPEC + 2], res[HTP_MD_RES_SPEC + 3],
                                  res[HTP_MD_RES_SPEC + 4] & 0xffff, res[HTP_MD_RES_SPEC + 4] >> 16, res[HTP_MD_RES_SPEC + 5], res[HTP_MD_RES_SPEC + 6],
                                  res[HTP_MD_RES_SPEC + 7] / 19.2, (res[HTP_MD_RES_SPEC + 1] >> 12) / 19.2, rsp.md_armed_rsp,
                                  res[HTP_MD_RES_SPEC - 1], res[HTP_MD_RES_SPEC - 2], res[HTP_MD_RES_SPEC - 3], res[HTP_MD_RES_SPEC - 4],
                                  res[HTP_MD_RES_SPEC - 5] / 19.2, (unsigned long long) shm_buf->sess->md_vs_n_resolve);
                    GGML_LOG_INFO("ggml-hex: memdec-spec-tail end %.1f match %.1f arm %.1f suspend %.1f us\n", res[HTP_MD_RES_SPEC - 16] / 19.2,
                                  res[HTP_MD_RES_SPEC - 17] / 19.2, res[HTP_MD_RES_SPEC - 18] / 19.2, res[HTP_MD_RES_SPEC - 19] / 19.2);
                    GGML_LOG_INFO("ggml-hex: memdec-spec-xc hand %u drain %u hand-issued %u cont %u\n", res[HTP_MD_RES_SPEC - 14] & 0xffff,
                                  res[HTP_MD_RES_SPEC - 14] >> 16, res[HTP_MD_RES_SPEC - 15] & 0x7fffffff, res[HTP_MD_RES_SPEC - 15] >> 31);
                    GGML_LOG_INFO("ggml-hex: memdec-spec-tm read %.1f write %.1f arm-embd %.1f arm-snap %.1f kvsave %.1f head %.1f tail %.1f flush %.1f us\n",
                                  res[HTP_MD_RES_SPEC - 6] / 19.2, res[HTP_MD_RES_SPEC - 7] / 19.2, res[HTP_MD_RES_SPEC - 8] / 19.2, res[HTP_MD_RES_SPEC - 9] / 19.2,
                                  res[HTP_MD_RES_SPEC - 10] / 19.2, res[HTP_MD_RES_SPEC - 11] / 19.2, res[HTP_MD_RES_SPEC - 12] / 19.2, res[HTP_MD_RES_SPEC - 13] / 19.2);
                }
            }
            if ((opt_md_tail & HTP_TAIL_TRACE) && opt_md_flags) {
                // memdec TAIL: step boundary before this step (DSP checkpoints, see HTP_MD_RES_TAIL) + host stamps relative to its t0:
                // hr = host read of the previous response, hw = host write of this step's request (read by the DSP at the gate)
                auto * s = shm_buf->sess;
                const uint32_t * res = (const uint32_t *) ((const uint8_t *) dbuf.ptr + m_size);
                if (res[HTP_MD_RES_TAIL] == 0x4d44544cu && res[HTP_MD_RES_TAIL + 1]) {
                    const uint64_t t0 = res[HTP_MD_RES_TAIL + 2] | ((uint64_t) res[HTP_MD_RES_TAIL + 3] << 32);
                    std::string ts, ls;
                    char b[32];
                    for (uint32_t i = 0; i < HTP_TAIL_NCP; i++) {
                        const bool on = (res[HTP_MD_RES_TAIL + 1] >> i) & 1;
                        snprintf(b, sizeof(b), " %.2f", on ? res[HTP_MD_RES_TAIL + 4 + i] / 19.2 : -1.0); ts += b;
                        const uint32_t lw = res[HTP_MD_RES_TAIL + 4 + HTP_TAIL_NCP + i];
                        snprintf(b, sizeof(b), " %u/%u", on ? (lw & 0xffff) : 0, on ? (lw >> 16) : 0); ls += b;
                    }
                    GGML_LOG_INFO("ggml-hex: memdec-tail hr %.2f hw %.2f us | t%s | kib%s\n", (double) (int64_t) (s->md_tl_hr_prev - t0) / 19.2,
                                  (double) (int64_t) (s->md_tl_hw - t0) / 19.2, ts.c_str(), ls.c_str());
                }
            }
            if (opt_md_hosttime && opt_md_flags) {
                auto * s = shm_buf->sess;
                const uint32_t * res = (const uint32_t *) ((const uint8_t *) dbuf.ptr + m_size);
                const uint64_t ds = res[HTP_MD_RES_WORDS - 4] | ((uint64_t) res[HTP_MD_RES_WORDS - 3] << 32);
                const uint64_t de = res[HTP_MD_RES_WORDS - 2] | ((uint64_t) res[HTP_MD_RES_WORDS - 1] << 32);
                auto us = [](int64_t t) { return (double) t / 19.2; };
                GGML_LOG_DEBUG("ggml-hex: memdec-host n-ops %u : prev-rsp->gc %.1f gc %.1f gc->write %.1f write->dsp %.1f dsp %.1f dsp->rsp %.1f (dsp usec %u)\n",
                               rsp.n_ops, us((int64_t) (s->md_t_gc0 - s->md_t_prev_r)), us((int64_t) (s->md_t_gc1 - s->md_t_gc0)),
                               us((int64_t) (s->md_t_w - s->md_t_gc1)), us((int64_t) (ds - s->md_t_w)), us((int64_t) (de - ds)),
                               us((int64_t) (s->md_t_r - de)), rsp.usecs);
            }

            for (uint32_t i = 0; i < rsp.n_ops; i++) {
                if (opt_profile) {
                    ggml_hexagon_dump_op_prof(shm_buf->sess->name, ops[i], pd[i]);
                }
            }

            if (opt_profile) {
                ggml_hexagon_dump_trace_events(shm_buf->sess->name, rsp, trace_events, n_traces);
            }
        }
    }
};

void ggml_hexagon_session::flush_peers() {
    auto vpeers = std::move(virt_peers);
    virt_peers.clear();
    for (auto * peer : vpeers) {
        peer->flush_sync();
    }

    auto ppeers = std::move(phys_peers);
    phys_peers.clear();
    for (auto * peer : ppeers) {
        peer->flush_async();
    }

    for (auto & sub : this->mdev.sessions) {
        sub->flush_peers();
    }
}

void ggml_hexagon_session::flush_async() {
    flush_peers();
    flush_batch();
}

void ggml_hexagon_session::flush_pending(bool all) {
    for (auto & sub : this->mdev.sessions) {
        sub->flush_pending(all);
        if (sub->last_error > HTP_STATUS_OK) {
            this->last_error = sub->last_error.load();
        }
    }

    struct rusage ru0; getrusage(RUSAGE_THREAD, &ru0);   // diagnostic: where does a long response wait go (CPU time of this thread vs wall, context switches)
    int64_t tw0 = ggml_time_us();
    while (this->batch_rsp_seq < this->batch_req_seq) {
        struct htp_opbatch_rsp rsp;
        uint32_t               rsp_size;
        uint32_t               flags;

        struct dspqueue_buffer dbuf;
        uint32_t               n_dbufs;

        const bool sr_wait = md_sr_seq && this->batch_rsp_seq + 1 == md_sr_seq;   // MDSELFRUN: the trigger's response comes after the window; the host sleeps for it (no V poll)
        if ((opt_md_tail & HTP_TAIL_VPROTO) && !sr_wait) this->op_queue->v_wait(this->batch_rsp_seq + 1);   // acquire V (and with VCHECK verify the logits) before the response is consumed
        // Read response packet from queue
        const uint32_t timeo = (!sr_wait && (opt_oppoll || ((opt_md_idle & HTP_IDLE_APOLL) && !this->md_last_armed))) ? 0 : DSPQUEUE_TIMEOUT;   // Q35KV APOLL

        int err = dspqueue_read(this->queue, &flags, 1, &n_dbufs, &dbuf, sizeof(rsp), &rsp_size, (uint8_t *) &rsp, timeo);
        if (err == AEE_EEXPIRED || err == AEE_EWOULDBLOCK) {
            if (opt_md_hangwd) {
                static uint64_t t_w0 = 0, t_seq = 0, t_last = 0; const uint64_t now = ggml_time_us();
                if (t_seq != this->batch_rsp_seq + 1) { t_seq = this->batch_rsp_seq + 1; t_w0 = now; t_last = 0; }
                if (now - t_w0 > (uint64_t) opt_md_hangwd * 1000000ull && now - t_last > 5000000ull) { t_last = now; op_queue->progress(t_seq, this); }
            }
            continue;
        }
        if (opt_md_hosttime) { this->md_t_prev_r = this->md_t_r; this->md_t_r = md_ticks(); }
        if (opt_md_tail & HTP_TAIL_TRACE) { this->md_tl_hr_prev = this->md_tl_hr; this->md_tl_hr = md_ticks(); }

        if (err != 0) {
            GGML_ABORT("ggml-hex: dspqueue_read failed: 0x%08x\n", (unsigned) err);
        }

        // Basic sanity checks
        if (rsp_size != sizeof(rsp) || n_dbufs != 1) {
            GGML_ABORT("ggml-hex: %s dspcall : bad response : size %u dspbufs %u\n", this->c_name(), rsp_size, n_dbufs);
        }

        if (rsp.status > HTP_STATUS_OK) {
            GGML_LOG_ERROR("ggml-hex: %s dspcall : dsp-rsp %s\n", this->c_name(), status_to_str(rsp.status));
            if (opt_md_hangwd) op_queue->progress(rsp.seq, this);   // MDHANGWD: the op the DSP was in (progress marker) when it returned the error
            this->last_error = rsp.status;
            for (auto & sub : this->mdev.sessions) {
                sub->last_error = rsp.status;
            }
        }

        if (sr_wait && rsp.seq == md_sr_seq && rsp.status <= HTP_STATUS_OK) op_queue->sr_finish(rsp.seq);   // MDSELFRUN
        op_queue->v_check_rsp(rsp.seq, rsp.status <= HTP_STATUS_OK);
        if (getenv("GGML_HEXAGON_MDCAPOP")) op_queue->capdump(rsp.seq);   // op-level capture records (only the captured batch carries them)
        if (getenv("GGML_HEXAGON_MDL2CNT")) op_queue->l2cnt(rsp.seq);   // l2all census of the batch
        {
            const int64_t dtw = ggml_time_us() - tw0;
            if (dtw > 100000) {
                struct rusage ru1; getrusage(RUSAGE_THREAD, &ru1);
                const int64_t du = (ru1.ru_utime.tv_sec - ru0.ru_utime.tv_sec) * 1000000 + (ru1.ru_utime.tv_usec - ru0.ru_utime.tv_usec);
                const int64_t ds = (ru1.ru_stime.tv_sec - ru0.ru_stime.tv_sec) * 1000000 + (ru1.ru_stime.tv_usec - ru0.ru_stime.tv_usec);
                GGML_LOG_INFO("ggml-hex: slow response wait batch %llu: wall %.1f ms, thread cpu user %.1f ms sys %.1f ms, voluntary switches %ld, involuntary %ld, minor faults %ld\n", (unsigned long long) rsp.seq, dtw / 1e3, du / 1e3, ds / 1e3,
                              ru1.ru_nvcsw - ru0.ru_nvcsw, ru1.ru_nivcsw - ru0.ru_nivcsw, ru1.ru_minflt - ru0.ru_minflt);
            }
            getrusage(RUSAGE_THREAD, &ru0); tw0 = ggml_time_us();
        }
        op_queue->pop(rsp, dbuf);

        GGML_ASSERT(rsp.seq == this->batch_rsp_seq + 1);
        this->batch_rsp_seq = rsp.seq;
        if (opt_md_flags2 & HTP_MD2_SPEC) {
            // memdec: a speculative step runs on the DSP until the next request (none queued behind this one)
            this->md_vs_inflight = rsp.md_armed_rsp != 0 && rsp.seq == this->batch_req_seq;
        }
        this->md_last_armed = rsp.md_armed_rsp != 0;   // memdec Q35KV (APOLL)

        if (!all) break;
    }
}

void ggml_hexagon_session::flush_sync(bool all) {
    flush_async();
    flush_pending(all);
}

void ggml_hexagon_session::start_batch() {
    op_batch->md_rs = md_rs_cur;   // memdec Q35IDLE (RSPP)
    if (this->mdev.count > 1) {
        enqueue_mdev_group();
    }
}

void ggml_hexagon_session::flush_batch(size_t min_ops) {
    if (op_batch->n_ops < min_ops) { return; }

    op_batch->md_fuse_pass();   // memdec (no-op for a restored batch: its flags were saved)
    if (!opt_md_qtab_path.empty()) {   // (plan stream.table): map the plan's step-table file once (after the model buffers: it takes no fast-page quota ahead of them), attach it to every batch
        static ggml_hexagon_shared_buffer * qt = nullptr;
        if (!qt) {
            FILE * f = fopen(opt_md_qtab_path.c_str(), "rb");
            if (!f) { GGML_LOG_ERROR("ggml-hex: memdec-qtab: cannot open %s\n", opt_md_qtab_path.c_str()); abort(); }
            std::vector<uint8_t> v; { uint8_t buf[65536]; size_t n; while ((n = fread(buf, 1, sizeof(buf), f)) > 0) v.insert(v.end(), buf, buf + n); } fclose(f);
            uint32_t h = 0x811c9dc5u; for (size_t i = 16; i < v.size(); i++) h = (h ^ v[i]) * 0x01000193u;
            const uint32_t * w = (const uint32_t *) v.data();
            if (v.size() < 64 || w[0] != 0x4254514du || w[2] != v.size() || w[3] != h || h != opt_md_qtab_fp) {
                GGML_LOG_ERROR("ggml-hex: memdec-qtab: %s is not the plan's table (size %zu, fp file 0x%08x hash 0x%08x plan 0x%08x)\n", opt_md_qtab_path.c_str(), v.size(), v.size() >= 16 ? w[3] : 0u, h, opt_md_qtab_fp);
                abort();
            }
            qt = new ggml_hexagon_shared_buffer(this, v.size(), false);
            memcpy(qt->base(), v.data(), v.size());
            qt->mmap();
            md_qt_fd = (uint32_t) qt->fd(); md_qt_bytes = (uint32_t) v.size();
            GGML_LOG_INFO("ggml-hex: memdec-qtab %s fp 0x%08x bytes %u\n", opt_md_qtab_path.c_str(), opt_md_qtab_fp, md_qt_bytes);
        }
        op_batch->add_buffer(qt);
    }
    if (md_kvt_mirror) {   // (kv_tiled): the shadow and the cache are in every batch (the DSP finds both by fd); the cache is added for batches without an op on it
        // buffers are mapped to the DSP lazily, when a tensor of theirs is first enqueued (mmap_tensor); the shadow has no tensor, so it is mapped here
        // (an fd the DSP has no mapping for stalled the first batch before op 0: sd3o79 / sd3p79, MDHANGWD 'last started op -1')
        for (ggml_backend_buffer_t b : { md_kvt_mirror, md_kvt_cache }) {
            auto sb = static_cast<ggml_hexagon_shared_buffer *>(b->context);
            if (!sb->mapped) sb->mmap(false);
            op_batch->add_buffer(sb);
        }
    }
    op_batch->sort_buffers();

    htp_opbatch_req req {};
    dspqueue_buffer dbuf{};

    const uint64_t seq = ++this->batch_req_seq;

    op_batch->update_mdev_group(this->mdev.idx);

    if (!op_queue->push(req, dbuf, op_batch, seq)) {
        flush_pending(false);
        op_queue->push(req, dbuf, op_batch, seq);
    }

    this->md_n_flush++;
    if (opt_md_flags2 & HTP_MD2_SPEC) { md_vs_record(op_batch); }
    if (op_batch->md_restored) {
        std::swap(op_batch->ops, this->md_saved.ops); // give the saved node list back (push copied what it needs)
        op_batch->md_restored = false;
    }

    for (auto & sub : this->mdev.sessions) {
        htp_opbatch_req sub_req {};
        dspqueue_buffer sub_dbuf{};

        sub->batch_req_seq = seq;
        op_batch->update_mdev_group(sub->mdev.idx);

        if (!sub->op_queue->push(sub_req, sub_dbuf, op_batch, seq)) {
            sub->flush_pending(false);
            sub->op_queue->push(sub_req, sub_dbuf, op_batch, seq);
        }

        HEX_VERBOSE("ggml-hex: %s queue-opbatch: %p size %u\n", sub->c_name(), sub_dbuf.ptr, sub_dbuf.size);

        int err = dspqueue_write(sub->queue, 0, 1, &sub_dbuf, sizeof(sub_req), (const uint8_t*) &sub_req, DSPQUEUE_TIMEOUT);
        if (err != 0) {
            GGML_ABORT("ggml-hex: %s dspqueue_write failed: 0x%08x\n", sub->c_name(), (unsigned) err);
        }
    }

    HEX_VERBOSE("ggml-hex: %s queue-opbatch: %p size %u\n", this->c_name(), dbuf.ptr, dbuf.size);

    if (opt_md_hosttime) { this->md_t_w = md_ticks(); }
    if (opt_md_tail & HTP_TAIL_TRACE) { this->md_tl_hw = md_ticks(); }
    int err = dspqueue_write(this->queue, 0, 1, &dbuf, sizeof(req), (const uint8_t*) &req, DSPQUEUE_TIMEOUT);
    if (err != 0) {
        GGML_ABORT("ggml-hex: %s dspqueue_write failed: 0x%08x\n", this->c_name(), (unsigned) err);
    }

    op_batch->reset();
    op_batch->md_pf = md_pf_cur;   // memdec: the rest of a decode graph keeps its reserve
}

void ggml_hexagon_session::md_vs_record(const ggml_hexagon_opbatch * b) {
    md_vs_in.clear();
    md_vs_out.clear();
    md_vs_all.clear();
    md_vs_wr.clear();
    for (unsigned int i = 0; i < b->n_tens; i++) {
        const htp_tensor & h = b->h_tens[i];
        if (h.flags & HTP_TENSOR_WEIGHT) continue;
        const uintptr_t a = (uintptr_t) b->h_bufs[h.bi].base + (uintptr_t) h.data;
        md_vs_all.push_back({ a, (size_t) h.size });
        if (h.flags & HTP_TENSOR_MD_IN)  md_vs_in.push_back({ a, (size_t) h.size });
        if (h.flags & HTP_TENSOR_MD_OUT) md_vs_out.push_back({ a, (size_t) h.size });
    }
    for (unsigned int i = 0; i < b->n_ops; i++) {
        for (unsigned int d = 0; d < HTP_OP_MAX_OUTPUTS; d++) {
            const uint16_t ti = b->h_ops[i].dst[d];
            if (ti == 0xffff || ti >= b->n_tens) continue;
            const htp_tensor & h = b->h_tens[ti];
            md_vs_wr.push_back({ (uintptr_t) b->h_bufs[h.bi].base + (uintptr_t) h.data, (size_t) h.size });
        }
    }
}

void ggml_hexagon_session::md_vs_resolve() {
    // a host access outside the inputs / outputs of the last batch while the DSP may be running the next step:
    // send it something to resolve the step against (a pending batch, or an empty batch) and wait for the answer
    while (md_vs_inflight) {
        md_vs_n_resolve++;
        if (!op_batch->empty() || op_batch->md_restored) {
            flush_sync();
            continue;
        }
        md_empty_batch();
    }
}

void ggml_hexagon_session::md_empty_batch() {
    htp_opbatch_req req {};
    dspqueue_buffer dbuf {};
    const uint64_t seq = ++this->batch_req_seq;
    if (!op_queue->push(req, dbuf, op_batch, seq)) {
        flush_pending(false);
        op_queue->push(req, dbuf, op_batch, seq);
    }
    req.md_flags2 |= HTP_MD2_NOARM;
    int err = dspqueue_write(this->queue, 0, 1, &dbuf, sizeof(req), (const uint8_t *) &req, DSPQUEUE_TIMEOUT);
    if (err != 0) {
        GGML_ABORT("ggml-hex: %s dspqueue_write failed: 0x%08x\n", this->c_name(), (unsigned) err);
    }
    op_batch->reset();
    op_batch->md_pf = md_pf_cur;   // memdec
    flush_pending(true);
}

// (plan diag.trace): the recorded step's events reach the host as chunk records behind the other records of later responses (~3500 words each). A 4B step
// (~190k events = ~126k chunks) needs more responses than the 88 steps after the recorded one, so the host fetches the rest with empty batches (no ops, NOARM: the
// DSP treats them as neutral, md_q_batch_neutral; they are no decode step and never arm one). Runs once, at the first buffer release after the header arrived
// (the context teardown). A dump that stops advancing, or does not finish within the bound, dies with a reason: never a partial trace.
void ggml_hexagon_session::md_trc_drain() {
    if (!(opt_md_tail & HTP_TAIL_TRACEQ) || (opt_md_tail & HTP_TAIL_CK) || md_trc_drained || !md_trc_rx_hdr || !this->valid_iface) return;
    md_trc_drained = true;
    if (md_vs_inflight) md_vs_resolve();
    if (!op_batch->empty() || op_batch->md_restored) flush_sync();
    const uint32_t need = (2u * md_trc_rx_ne + 2u) / 3u;   // chunks of 3 words for 2 words per event, rounded up
    const uint32_t c0 = md_trc_rx_chunks;
    const uint32_t bound = (need > c0 ? (need - c0) / 400u : 0u) + 16u;   // an empty response carries ~900 chunks; 400 per batch leaves room for padding records
    uint32_t nb = 0;
    while (md_trc_rx_chunks < need) {
        if (nb >= bound) GGML_ABORT("ggml-hex: trace drain failure: %u of %u chunks after %u empty batches (bound %u); the trace is incomplete\n", md_trc_rx_chunks, need, nb, bound);
        const uint32_t before = md_trc_rx_chunks;
        md_empty_batch();
        nb++;
        if (md_trc_rx_chunks == before) GGML_ABORT("ggml-hex: trace drain failure: empty batch %u returned no chunk (%u of %u chunks); the DSP is not dumping the trace\n", nb, md_trc_rx_chunks, need);
    }
    GGML_LOG_INFO("ggml-hex: trace drain: %u empty batches after the generation, chunks %u of %u (%u before the drain)\n", nb, md_trc_rx_chunks, need, c0);
}

void ggml_hexagon_session::md_unrestore() {
    // a restored batch has no lookup maps: send it as is before anything else is added
    if (op_batch->md_restored) {
        flush_async();
    }
}

void ggml_hexagon_session::enqueue_op(const htp_opnode & node) {
    md_unrestore();
    auto clone_tensor_buffer = [this](const ggml_tensor * t) {
        auto sbuf = this->mmap_tensor(t);
        if (!sbuf) return;
        if (sbuf->sess != this) {
            this->clone_buffer(sbuf);
        }
        for (auto & sub : this->mdev.sessions) {
            sub->clone_buffer(sbuf);
        }
    };

    for (auto t : node.get_inputs()) {
        clone_tensor_buffer(t);
    }
    for (auto t : node.get_outputs()) {
        clone_tensor_buffer(t);
    }

    if (opt_opfusion && op_batch->try_fuse(node)) {
        return;
    }

    if (!op_batch->fit_op(node)) {
        flush_async();
    }

    if (op_batch->empty()) {
        start_batch();
    }

    if (!op_batch->fit_op(node)) {
        GGML_ABORT("ggml-hex: %s op does not fit into empty batch (vmem/tensor/buffer limit exceeded)\n",
                   c_name());
    }

    op_batch->add_op(node);
}

void ggml_hexagon_session::enqueue_mdev_group() {
    md_unrestore();
    htp_opnode group_node(HTP_OP_MDEV_GROUP);

    uint8_t * fence_slot = this->mdev_fence_slot;

    static ggml_hexagon_tensor_extra fence_extra { {}, 0, GGML_HEXAGON_TENSOR_FENCE };
    ggml_tensor dummy_t {};
    dummy_t.buffer       = &this->fence_buf->backend_buffer;
    dummy_t.extra        = &fence_extra;
    dummy_t.data         = (void *) fence_slot;
    dummy_t.type         = GGML_TYPE_I8;
    dummy_t.ne[0]        = HTP_FENCE_SLOT_SIZE;
    dummy_t.ne[1]        = (int64_t) this->mdev.count;
    dummy_t.ne[2]        = 1;
    dummy_t.ne[3]        = 1;
    dummy_t.nb[0]        = 1;
    dummy_t.nb[1]        = HTP_FENCE_SLOT_SIZE;
    dummy_t.nb[2]        = dummy_t.nb[1] * dummy_t.ne[1];
    dummy_t.nb[3]        = dummy_t.nb[2];
    dummy_t.op           = GGML_OP_NONE;
    dummy_t.op_params[0] = (int32_t) this->mdev.idx;

    ggml_tensor * node = group_node.add_dummy(dummy_t);
    node->src[0] = node;
    group_node.init(node);
    group_node.outputs.clear();
    group_node.name = "MDEV_GROUP";

    for (auto & sub : this->mdev.sessions) {
        sub->clone_buffer(this->fence_buf);
    }

    op_batch->add_op(group_node);
}

void ggml_hexagon_session::enqueue_cpy(const ggml_tensor * src, ggml_tensor * dst, const ggml_tensor * sync_tensor, uint32_t fence_seq) {
    md_unrestore();
    const bool with_fence = sync_tensor != nullptr;
    htp_opnode cpy_node(with_fence ? HTP_OP_CPY_FENCE : HTP_OP_CPY);

    ggml_tensor* node = cpy_node.add_dummy(*dst);
    node->op     = GGML_OP_CPY;
    node->src[0] = const_cast<ggml_tensor *>(src);
    node->src[1] = with_fence ? cpy_node.add_dummy(*sync_tensor) : nullptr;
    if (with_fence) {
        node->op_params[0] = (int32_t) fence_seq;
    }

    cpy_node.init(node);
    if (with_fence) {
        cpy_node.name = "CPY+FENCE";
    }
    const bool ok = ggml_hexagon_precompute_cpy_params(this, node, (struct htp_copy_kernel_params *) cpy_node.kernel_params);
    const auto * kparams = (const struct htp_copy_kernel_params *) cpy_node.kernel_params;
    if (ok && !with_fence && kparams->total_elems == 0) {
        return;
    }
    this->enqueue_op(cpy_node);
}

void ggml_hexagon_session::enqueue_fence(const ggml_tensor * sync_tensor, uint32_t fence_seq, bool wait) {
    md_unrestore();
    htp_opnode sync_node(HTP_OP_FENCE);

    ggml_tensor* node = sync_node.add_dummy(*sync_tensor);
    node->op           = GGML_OP_NONE;
    node->src[0]       = node;
    node->op_params[0] = (int32_t) fence_seq;
    node->op_params[1] = wait ? 0 : 1;

    sync_node.init(node);
    sync_node.name = wait ? "FENCE_WAIT" : "FENCE_SIGNAL";
    this->enqueue_op(sync_node);
}

static bool ggml_hexagon_precompute_allreduce_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * dst,
    uint32_t rank,
    uint32_t n_ranks,
    bool has_add,
    bool is_row_bcast,
    bool is_shard_ok,
    struct htp_allreduce_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));
    kparams->rank         = (int32_t) rank;
    kparams->n_ranks      = (int32_t) n_ranks;
    kparams->is_row_bcast = (has_add && is_row_bcast) ? 1 : 0;

    const uint32_t nelem     = (uint32_t) ggml_nelements(dst);
    const uint32_t elem_size = (dst->type == GGML_TYPE_F16) ? sizeof(ggml_fp16_t) : sizeof(float);
    const bool is_contiguous = ggml_is_contiguous(dst);

    const uint32_t ne0 = (uint32_t) dst->ne[0];
    const uint32_t ne1 = (uint32_t) (dst->ne[1] * dst->ne[2] * dst->ne[3]);
    kparams->ne0 = (int32_t) ne0;
    kparams->ne1 = (int32_t) ne1;

    const bool use_1d = is_contiguous && !(has_add && is_row_bcast && ne1 > 1);

    if (has_add) {
        // sharded reduce-scatter for contiguous in-place add
        if (opt_ar_scatter && is_shard_ok && use_1d && !is_row_bcast) {
            const uint32_t rank_chunk_elems = hex_round_up((nelem + n_ranks - 1) / n_ranks, 128);
            const uint32_t rank_elem_start  = (std::min)(rank * rank_chunk_elems, nelem);
            const uint32_t rank_elem_end    = (std::min)(rank_elem_start + rank_chunk_elems, nelem);
            kparams->n_dsts          = (int32_t) n_ranks;
            kparams->rank_elem_start = (int32_t) rank_elem_start;
            kparams->rank_nelem      = (int32_t) (rank_elem_end - rank_elem_start);
        } else if (use_1d) {
            kparams->n_dsts          = 1;
            kparams->rank_elem_start = 0;
            kparams->rank_nelem      = (int32_t) nelem;
        } else {
            kparams->n_dsts          = 1;
            kparams->rank_elem_start = 0;
            kparams->rank_nelem      = (int32_t) ne1;
        }
    } else {
        kparams->n_dsts = (int32_t) n_ranks;
        if (use_1d) {
            const uint32_t rank_chunk_elems = hex_round_up((nelem + n_ranks - 1) / n_ranks, 128);
            const uint32_t rank_elem_start  = (std::min)(rank * rank_chunk_elems, nelem);
            const uint32_t rank_elem_end    = (std::min)(rank_elem_start + rank_chunk_elems, nelem);
            const uint32_t rank_nelem       = rank_elem_end - rank_elem_start;
            kparams->rank_elem_start        = (int32_t) rank_elem_start;
            kparams->rank_nelem             = (int32_t) rank_nelem;
        } else {
            const uint32_t rank_chunk_rows = (ne1 + n_ranks - 1) / n_ranks;
            const uint32_t rank_r0         = (std::min)(rank * rank_chunk_rows, ne1);
            const uint32_t rank_r1         = (std::min)(rank_r0 + rank_chunk_rows, ne1);
            const uint32_t rank_nrows      = rank_r1 - rank_r0;
            kparams->rank_elem_start       = (int32_t) rank_r0;
            kparams->rank_nelem            = (int32_t) rank_nrows;
        }
    }

    kparams->mode = (kparams->n_dsts > 1) ? HTP_ALLREDUCE_SHARDED_FANOUT : HTP_ALLREDUCE_FULL;

    if (use_1d) {
        const uint32_t rank_nelem = (uint32_t) kparams->rank_nelem;
        const uint32_t n_threads  = (std::min)((uint32_t) sess->n_threads, (std::max)(1u, rank_nelem / 128));
        kparams->n_threads = n_threads;
        const size_t n_vtcm_buffers = htp_allreduce_vtcm_buffer_count(n_ranks, n_threads, has_add, is_row_bcast);

        uint32_t block_elems = 65536;
        if (block_elems > rank_nelem / n_threads && rank_nelem / n_threads > 128) {
            block_elems = hex_round_up(rank_nelem / (n_threads * 2), 128);
        }
        block_elems = (std::max)(128u, block_elems);

        kparams->block_elems          = block_elems;
        kparams->vtcm_size_per_thread = 2 * block_elems * elem_size;
        kparams->vtcm_size            = n_vtcm_buffers * kparams->vtcm_size_per_thread;

        while ((size_t) kparams->vtcm_size > sess->vtcm_size && block_elems > 128) {
            const size_t max_bytes_per_buf = sess->vtcm_size / (n_vtcm_buffers * 2);
            block_elems = (uint32_t) hex_align_down((size_t) (max_bytes_per_buf / elem_size), 128);
            if (block_elems < 128) break;
            kparams->block_elems          = block_elems;
            kparams->vtcm_size_per_thread = 2 * block_elems * elem_size;
            kparams->vtcm_size            = n_vtcm_buffers * kparams->vtcm_size_per_thread;
        }

        if (sess->vtcm_size < (size_t) kparams->vtcm_size || block_elems < 128) {
            HEX_VERBOSE("ggml-hex: %s allreduce 1D solver failed to fit VTCM (%d > %zu)\n",
                        sess->c_name(), kparams->vtcm_size, sess->vtcm_size);
            return false;
        }

        kparams->elems_per_thread = hex_round_up((rank_nelem + n_threads - 1) / n_threads, block_elems);
        kparams->kernel_type      = HTP_ALLREDUCE_KERNEL_DMA_1D;
        return true;
    } else {
        const uint32_t rank_nrows = (uint32_t) kparams->rank_nelem;
        const uint32_t n_threads  = (std::min)((uint32_t) sess->n_threads, (std::max)(1u, rank_nrows));
        kparams->n_threads = n_threads;
        const size_t n_vtcm_buffers = htp_allreduce_vtcm_buffer_count(n_ranks, n_threads, has_add, is_row_bcast);

        const uint32_t row_bytes = ne0 * elem_size;
        const uint32_t row_size_aligned = (uint32_t) hex_align_up(row_bytes, 128);
        kparams->row_size_aligned = row_size_aligned;

        const uint32_t nrows_per_thread = (rank_nrows + n_threads - 1) / n_threads;
        uint32_t block_rows = (std::min)(128u, nrows_per_thread);
        block_rows = (std::max)(1u, block_rows);
        kparams->block_elems = block_rows;

        kparams->vtcm_size_per_thread = 2 * (block_rows * row_size_aligned);
        kparams->vtcm_size            = n_vtcm_buffers * kparams->vtcm_size_per_thread;

        while ((size_t) kparams->vtcm_size > sess->vtcm_size && block_rows > 1) {
            const size_t max_rows_per_buf = sess->vtcm_size / (n_vtcm_buffers * 2 * row_size_aligned);
            block_rows = (std::max)(1u, (uint32_t) max_rows_per_buf);
            kparams->block_elems          = block_rows;
            kparams->vtcm_size_per_thread = 2 * (block_rows * row_size_aligned);
            kparams->vtcm_size            = n_vtcm_buffers * kparams->vtcm_size_per_thread;
            if (max_rows_per_buf == 0) break;
        }

        if (sess->vtcm_size < (size_t) kparams->vtcm_size || block_rows < 1) {
            HEX_VERBOSE("ggml-hex: %s allreduce 2D solver failed to fit VTCM (%d > %zu)\n",
                        sess->c_name(), kparams->vtcm_size, sess->vtcm_size);
            return false;
        }

        kparams->elems_per_thread = nrows_per_thread;
        kparams->kernel_type      = HTP_ALLREDUCE_KERNEL_DMA_2D;
        return true;
    }
}

void ggml_hexagon_session::enqueue_allreduce(
    const ggml_tensor * dst,
    const std::vector<const ggml_tensor *> & src_tensors,
    const std::vector<const ggml_tensor *> & sync_tensors,
    uint32_t rank,
    uint32_t n_ranks,
    uint32_t fence_seq_entry,
    uint32_t fence_seq_exit
) {
    md_unrestore();
    htp_opnode ar_node(HTP_OP_ALLREDUCE);

    ggml_tensor* node = ar_node.add_dummy(*dst);
    node->op           = GGML_OP_NONE;
    node->op_params[0] = (int32_t) fence_seq_entry;
    node->op_params[1] = (int32_t) fence_seq_exit;

    ar_node.init(node);

    ar_node.inputs.clear();
    for (size_t i = 0; i < src_tensors.size(); i++) {
        ar_node.inputs.push_back(src_tensors[i]);
    }
    for (size_t i = 0; i < sync_tensors.size(); i++) {
        ar_node.inputs.push_back(ar_node.add_dummy(*sync_tensors[i]));
    }

    ar_node.outputs.clear();
    for (size_t i = 0; i < src_tensors.size(); i++) {
        ar_node.outputs.push_back(src_tensors[i]);
    }

    ggml_hexagon_precompute_allreduce_params(
        this, dst, rank, n_ranks, false, false, /*is_shard_ok=*/ false,
        (struct htp_allreduce_kernel_params *) ar_node.kernel_params);

    ar_node.name = "ALLREDUCE";
    this->enqueue_op(ar_node);
}

ggml_hexagon_shared_buffer * ggml_hexagon_session::mmap_tensor(const ggml_tensor * t) {
    if (!t) return nullptr;

    auto sbuf = static_cast<ggml_hexagon_shared_buffer *>(t->buffer->context);
    if (!sbuf->mapped) {
        const bool is_weight = ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
        const bool extended  = opt_dma64 && is_weight;
        sbuf->mmap(extended);
    }
    return sbuf;
}

bool ggml_hexagon_session::clone_buffer(const ggml_hexagon_shared_buffer * sbuf)
{
    GGML_ASSERT(sbuf && sbuf->mem);
    if (sbuf->sess == this) return true;

    auto mem = sbuf->mem;
    int   fd = mem->fd;

    GGML_ASSERT(fd >= 0);

    if (this->cloned_buffers.find(fd) != this->cloned_buffers.end()) return true;

    GGML_ASSERT(sbuf->mapped);

    HEX_VERBOSE("ggml-hex: %s clone-buffer: %s base %p size %zu fd %d\n", this->name.c_str(),
                sbuf->c_name(), sbuf->base(), sbuf->size(), fd);

    auto clone = std::make_unique<ggml_hexagon_shared_buffer>(this, *sbuf);
    try {
        clone->mmap(sbuf->extended);
    } catch (const std::exception & exc) {
        GGML_LOG_ERROR("ggml-hex: %s lazy mapping of buffer context failed: %s\n", this->c_name(), exc.what());
        return false;
    }

    this->cloned_buffers[fd] = std::move(clone);
    mem->mapped_clones.insert(this);
    return true;
}

void ggml_hexagon_session::release_buffer(const ggml_hexagon_shared_buffer * sbuf) {
    GGML_ASSERT(sbuf && sbuf->mem);

    auto mem = sbuf->mem;
    int   fd = mem->fd;

    GGML_ASSERT(fd >= 0);

    auto it = this->cloned_buffers.find(fd);
    if (it != this->cloned_buffers.end()) {
        auto clone = std::move(it->second);
        this->cloned_buffers.erase(it);
    }
    mem->mapped_clones.erase(this);
}

void ggml_hexagon_session::unclone_buffer(const ggml_hexagon_shared_buffer * sbuf) {
    GGML_ASSERT(sbuf && sbuf->mem);

    auto mem = sbuf->mem;
    std::vector<ggml_hexagon_session *> sessions(mem->mapped_clones.begin(), mem->mapped_clones.end());

    for (auto * sess : sessions) {
        sess->release_buffer(sbuf);
    }
}

static size_t ggml_hexagon_measure_max_vmem(ggml_hexagon_session *sess) {
    // Allocate a bunch pinned buffers till failure.
    // This is kind of expensive but handy for figuring out exactly how much we can mmap on a specific device.
    // Typically we're going to allocate all/most of these buffers anyway for the model weights.

    std::vector<ggml_hexagon_shared_buffer *> sbufs;

    const size_t MiB = 1024 * 1024;
    const size_t GiB = MiB  * 1024;

    size_t vmem = 0;
    size_t step = 256u * MiB;

    try {
        sbufs.push_back(new ggml_hexagon_shared_buffer(sess, GiB, true)); vmem += GiB;
        sbufs.push_back(new ggml_hexagon_shared_buffer(sess, GiB, true)); vmem += GiB;
        sbufs.push_back(new ggml_hexagon_shared_buffer(sess, GiB, true)); vmem += GiB;

        while (1) {
            sbufs.push_back(new ggml_hexagon_shared_buffer(sess, step, true));
            vmem += step;
        }
    } catch (...) { }

    for (auto b : sbufs) { delete b; }

    return vmem - step; // backoff to account for overhead from internal mappings
}

void ggml_hexagon_session::allocate(const ggml_hexagon_device_config & config) noexcept(false) {
    int phys_idx = config.physical_idx;
    int virt_idx = config.virtual_idx;

    this->valid_session = false;
    this->valid_handle  = false;
    this->valid_queue   = false;
    this->valid_iface   = false;

    this->name          = config.name;
    this->phys_idx      = phys_idx;
    this->virt_idx      = virt_idx;
    this->domain_id     = config.domain_id;
    this->session_id    = 0;
    this->batch_req_seq = 0;
    this->batch_rsp_seq = 0;
    this->last_error    = HTP_STATUS_OK;

    GGML_LOG_DEBUG("ggml-hex: %s allocating new session : domain %u phys-idx %u virt-idx %u\n", this->name.c_str(), this->domain_id, phys_idx, virt_idx);

    if (config.domain_id < 0 || config.domain_name.empty()) {
        GGML_LOG_ERROR("ggml-hex: %s: invalid physical CDSP core %d\n", config.name.c_str(), config.physical_idx);
        throw std::runtime_error("ggml-hex: invalid physical CDSP core");
    }

    const std::string & dom_name = config.domain_name;

    // Create new session if virtual_idx > 0
    if (virt_idx > 0) {
        struct remote_rpc_reserve_new_session n {};
        n.domain_name_len  = dom_name.size();
        n.domain_name      = const_cast<char *>(dom_name.c_str());
        n.session_name     = const_cast<char *>(this->name.c_str());
        n.session_name_len = this->name.size();
        n.session_id       = virt_idx;

        int err = remote_session_control(FASTRPC_RESERVE_NEW_SESSION, (void *) &n, sizeof(n));
        if (err != AEE_SUCCESS) {
            GGML_LOG_ERROR("ggml-hex: %s failed to reserve new session (physical %d, virtual %d) : error 0x%x\n",
                           this->c_name(), phys_idx, virt_idx, err);
            throw std::runtime_error("ggml-hex: remote_session_control(new-sess) failed (see log for details)");
        }

        // Save the IDs
        this->session_id    = n.session_id;
        this->domain_id     = n.effective_domain_id;
        this->valid_session = true;
    } else {
        struct remote_rpc_effective_domain_id eff {};
        eff.domain_name     = const_cast<char *>(dom_name.c_str());
        eff.domain_name_len = dom_name.size();
        eff.session_id      = 0;

        int err = remote_session_control(FASTRPC_GET_EFFECTIVE_DOMAIN_ID, (void *) &eff, sizeof(eff));
        if (err == AEE_SUCCESS) {
            this->domain_id = eff.effective_domain_id;
        } else {
            GGML_LOG_DEBUG("ggml-hex: %s FASTRPC_GET_EFFECTIVE_DOMAIN_ID returned 0x%x, using domain_id %d\n",
                           this->name.c_str(), err, this->domain_id);
        }
    }

    // Enable unsigned modules
    {
        struct remote_rpc_control_unsigned_module u;
        u.domain = this->domain_id;
        u.enable = 1;
        int err  = remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE, (void *) &u, sizeof(u));
        if (err != AEE_SUCCESS) {
            GGML_LOG_ERROR("ggml-hex: %s failed to enable unsigned PD : error 0x%x\n", this->c_name(), err);
            throw std::runtime_error("ggml-hex: remote_session_control(unsign) failed (see log for details)");
        }
    }

    char session_uri[256];
    {
        char htp_uri[256];
        snprintf(htp_uri, sizeof(htp_uri), "file:///libggml-htp-v%u.so?htp_iface_skel_handle_invoke&_modver=1.0", opt_arch);

        struct remote_rpc_get_uri u = {};
        u.session_id      = this->session_id;
        u.domain_name     = const_cast<char *>(dom_name.c_str());
        u.domain_name_len = dom_name.size();
        u.module_uri      = const_cast<char *>(htp_uri);
        u.module_uri_len  = strlen(htp_uri);
        u.uri             = session_uri;
        u.uri_len         = sizeof(session_uri);

        int err = remote_session_control(FASTRPC_GET_URI, (void *) &u, sizeof(u));
        if (err != AEE_SUCCESS) {
            snprintf(session_uri, sizeof(session_uri), "%s&_dom=%s&_session=%u",
                     htp_uri, dom_name.c_str(), this->session_id);

            GGML_LOG_WARN("ggml-hex: %s failed to get URI (physical %d, virtual %d) : error 0x%x. Falling back to single session URI: %s\n",
                          this->c_name(), phys_idx, virt_idx, err, session_uri);
        }
    }

    // Open session
    int err = htp_iface_open(session_uri, &this->handle);
    if (err != AEE_SUCCESS) {
        GGML_LOG_ERROR("ggml-hex: %s failed to open session : uri %s error 0x%x\n", this->c_name(), session_uri, err);
        throw std::runtime_error("ggml-hex: failed to open session (see log for details)");
    }

    this->valid_handle = true;

    // Query HW info and resolve session options
    {
        unsigned int hw_n_threads = 0;
        unsigned int hw_n_hvx     = 0;
        unsigned int hw_n_hmx     = 0;
        unsigned long long hw_vtcm_size = 0;
        int hw_err = htp_iface_hwinfo(this->handle, &hw_n_threads, &hw_n_hvx, &hw_n_hmx, &hw_vtcm_size);
        if (hw_err == 0) {
            // memdec DEV2: before v79 the DSP reports its hardware thread count in bits 16..23 (low bits = HVX threads, as before)
            const uint32_t hw_n_hthreads = (hw_n_threads >> 16) & 0xff;
            hw_n_threads &= 0xffff;
            const uint32_t max_n_threads = (std::min)((uint32_t) HTP_MAX_NTHREADS, (uint32_t) hw_n_threads);
            this->n_threads = opt_nhvx > 0 ? (uint32_t) (std::min)(opt_nhvx, (size_t) max_n_threads) : max_n_threads;
            this->n_hvx     = this->n_threads;
            this->n_hmx     = (opt_nhmx != 0) ? (uint32_t)hw_n_hmx : 0;
            this->vtcm_size = (uint64_t)hw_vtcm_size; // memdec: whole VTCM for non-decode graphs; decode graphs subtract their reserve (graph_compute)
            this->vtcm_size_hw = (uint64_t)hw_vtcm_size;
            this->n_threads_fa = this->n_threads;
            this->n_threads_dsp = this->n_threads;
            // memdec DEV2: when the DSP has more hardware threads than HVX contexts (v75: 4 HVX), the dedicated DMA agent runs as an
            // extra scalar thread beyond them, so every HVX context computes (GGML_HEXAGON_MDAGENTX: -1 auto = on when hthreads > hvx
            // and the arch is below v79; 0 off; 1 on). v79 (6 HVX = 6 threads) never takes this path.
            const bool agentx = opt_md_xpf == 2 && opt_nhvx == 0 && hw_n_hthreads > this->n_threads && this->n_threads >= 2 &&
                                (opt_md_agentx > 0 || (opt_md_agentx < 0 && opt_arch < 79));
            if (agentx) {
                this->n_threads_dsp = this->n_threads + 1;   // op threads = all HVX contexts, + the scalar agent
                this->n_threads_fa  = this->n_threads;       // FLASH_ATTN_EXT never runs on the agent (it has no HVX context)
                opt_md_flags |= HTP_MD_FA5 | HTP_MD_AGENTX;  // DSP side: all ops incl. FA on n_threads - 1; the agent hook never runs HVX code
                GGML_LOG_INFO("ggml-hex: %s memdec: scalar DMA agent beyond the %u HVX threads (hardware threads %u), op threads %u, flash-attn threads %u\n",
                              this->c_name(), this->n_threads, hw_n_hthreads, this->n_threads, this->n_threads_fa);
            } else
            if (opt_md_xpf == 2 && this->n_threads >= 3) {
                this->n_threads -= 1; // memdec: the last HVX thread is the DMA agent; ops other than FLASH_ATTN_EXT use the rest
                if (opt_md_flags & HTP_MD_FA5) {
                    this->n_threads_fa = this->n_threads; // memdec: FLASH_ATTN_EXT also leaves the agent thread free
                }
                GGML_LOG_INFO("ggml-hex: %s memdec: dedicated DMA agent, op threads %u, flash-attn threads %u\n",
                              this->c_name(), this->n_threads, this->n_threads_fa);
            }
            GGML_LOG_INFO("ggml-hex: %s hwinfo: threads %u, hvx %u, hmx %u, vtcm %llu MB\n",
                          this->c_name(), this->n_threads, this->n_hvx, this->n_hmx,
                          (unsigned long long)(this->vtcm_size / (1024 * 1024)));
        } else {
            GGML_LOG_WARN("ggml-hex: %s failed to query hwinfo (0x%x), using defaults\n", this->c_name(), hw_err);
            const uint32_t default_n_threads = (std::min)(8u, (uint32_t) HTP_MAX_NTHREADS);
            this->n_threads = opt_nhvx > 0 ? (uint32_t) (std::min)(opt_nhvx, (size_t) HTP_MAX_NTHREADS) : default_n_threads;
            this->n_hvx     = this->n_threads;
            this->n_hmx     = (opt_nhmx != 0) ? 1 : 0;
            this->vtcm_size = 8 * 1024 * 1024;
            this->vtcm_size_hw = this->vtcm_size;
            this->n_threads_fa = this->n_threads;
            this->n_threads_dsp = this->n_threads;
        }
    }

    // Enable FastRPC QoS mode.: the structure was passed with `latency` uninitialized (enable = 1 = RPC_PM_QOS: the CPU low-power-mode control by RPC activity
    // for which the SDK header recommends 100 us). The latency is now explicit: 100 us. Plan key host.rpc_poll_us (env GGML_HEXAGON_RPCPOLL = us) selects RPC_POLL_QOS instead: the
    // CPU polls for the DSP answer for that many us after a SYNC fastrpc invocation (the header: 'enabled only for sync RPC calls'; the decode loop answers through the dspqueue).
    // A failing control call of the polling option is fatal (reason 160), never a silent fallback; the default PM QoS call keeps its warning.
    {
        struct remote_rpc_control_latency l;
        memset(&l, 0, sizeof(l));
        l.enable  = RPC_PM_QOS;
        l.latency = 100;
        uint32_t poll_us = 0;
        if (const char * rp = getenv("GGML_HEXAGON_RPCPOLL")) poll_us = (uint32_t) strtoul(rp, NULL, 0);
        if (poll_us) { l.enable = RPC_POLL_QOS; l.latency = poll_us > 10000 ? 10000 : poll_us; }

        int err = remote_handle64_control(this->handle, DSPRPC_CONTROL_LATENCY, (void *) &l, sizeof(l));
        if (err != 0) {
            if (poll_us) GGML_ABORT("ggml-hex: memdec step FAILURE code 160 arg 0x%x: host.rpc_poll_us %u: the fastrpc RPC_POLL_QOS control call failed: 0x%08x\n", poll_us, poll_us, (unsigned) err);
            GGML_LOG_WARN("ggml-hex: failed to enable fastrpc QOS mode: 0x%08x\n", (unsigned) err);
        } else {
            GGML_LOG_INFO("ggml-hex: %s fastrpc QoS: %s, latency %u us\n", this->c_name(), poll_us ? "RPC_POLL_QOS" : "RPC_PM_QOS", l.latency);
        }
    }

    md_log_build_id(opt_arch);
    GGML_LOG_INFO("ggml-hex: %s new session : session-id %d domain-id %d uri %s handle 0x%lx\n", this->c_name(),
                  this->session_id, this->domain_id, session_uri, (unsigned long) this->handle);

    const size_t req_q_size = (sizeof(htp_opbatch_req) * opt_opqueue * 2) + 1024;
    const size_t rsp_q_size = (sizeof(htp_opbatch_rsp) * opt_opqueue * 2) + 1024;

    // Now let's setup the DSP queue
    err = dspqueue_create(this->domain_id,
                          0,              // Flags
                          req_q_size,     // Request  queue size (in bytes)
                          rsp_q_size,     // Response queue size (in bytes)
                          nullptr,        // Read packet callback (we handle reads explicitly)
                          nullptr,        // Error callback (we handle errors during reads)
                          (void *) this,  // Callback context
                          &queue);
    if (err != 0) {
        GGML_LOG_ERROR("ggml-hex: %s dspqueue_create failed: 0x%08x\n", this->name.c_str(), (unsigned) err);
        throw std::runtime_error("ggml-hex: failed to create dspqueue (see log for details)");
    }

    this->valid_queue = true;

    // Export queue for use on the DSP
    err = dspqueue_export(queue, &this->queue_id);
    if (err != 0) {
        GGML_LOG_ERROR("ggml-hex: dspqueue_export failed: 0x%08x\n", (unsigned) err);
        throw std::runtime_error("ggml-hex: dspqueue export failed (see log for details)");
    }

    if (opt_etm) {
        err = htp_iface_etm(this->handle, 1);
        if (err != 0) {
            GGML_LOG_ERROR("ggml-hex: failed to enable ETM tracing: 0x%08x\n", (unsigned) err);
        }
    }

    // Allocate buffers and state for op batching
    this->op_queue = new ggml_hexagon_opqueue(this, opt_opbatch, opt_opqueue);

    this->fence_buf = new ggml_hexagon_fence_buffer(this, &dev_ctx->fence_buffer_type, 64 * 1024);
    if (this->mdev.count > 1) {
        this->mdev_fence_slot = this->alloc_fence(this->mdev.count);
    }

    if (!opt_vmem) {
        opt_vmem = ggml_hexagon_measure_max_vmem(this);
        GGML_LOG_INFO("ggml-hex: %s measured max vmem %zu\n", this->c_name(), opt_vmem);
    }
    const size_t shm_size = this->op_queue->shm_size();
    this->max_vmem = (opt_vmem > shm_size) ? (opt_vmem - shm_size) : opt_vmem;

    this->op_batch = new ggml_hexagon_opbatch(this, opt_opbatch, this->max_vmem);

    // Start dspqueue/opbatch processing
    if (getenv("GGML_HEXAGON_MDVSTACK") && atoi(getenv("GGML_HEXAGON_MDVSTACK")) && this->n_threads_dsp > 1) {   // worker stacks in the top of the VTCM (DSP start n_hmx bit 16)
        const uint64_t S = ((uint64_t) (this->n_threads_dsp - 1) * 32768 + 4095) & ~4095ull;
        this->vtcm_size -= S; this->vtcm_size_hw -= S;
        GGML_LOG_INFO("ggml-hex: worker stacks in VTCM: %llu bytes, VTCM for the graphs %llu\n", (unsigned long long) S, (unsigned long long) this->vtcm_size_hw);
    }
    err = htp_iface_start(this->handle, this->session_id, this->queue_id, this->n_threads_dsp, opt_nhmx | ((getenv("GGML_HEXAGON_MDVSTACK") && atoi(getenv("GGML_HEXAGON_MDVSTACK"))) ? (1u << 16) : 0u), this->max_vmem);
    if (err != 0) {
        GGML_LOG_ERROR("ggml-hex: %s failed to start session: 0x%08x\n", this->c_name(), (unsigned) err);
        throw std::runtime_error("ggml-hex: iface start failed (see log for details)");
    }
    this->valid_iface = true;

    if (opt_profile) {
        htp_iface_pmu_conf pmu_conf{};
        std::copy(opt_pmu_evt.begin(), opt_pmu_evt.end(), pmu_conf.events);

        err = htp_iface_profiler(this->handle, opt_profile, &pmu_conf);
        if (err != 0) {
            GGML_LOG_ERROR("ggml-hex: failed to enable profiling: 0x%08x\n", (unsigned) err);
        }
    }
}

void ggml_hexagon_session::release() noexcept(true) {
    GGML_LOG_INFO("ggml-hex: releasing session: %s\n", this->name.c_str());

    this->mdev.sessions.clear();

    int err;

    if (this->valid_iface) {
        // Stop dspqueue/opbatch processing
        err = htp_iface_stop(this->handle);
        if (err != 0) {
            GGML_ABORT("ggml-hex: htp_iface_stop failed: 0x%08x\n", (unsigned) err);
        }
    }
    this->md_vs_inflight = false;   // DEV2: the DSP is stopped; the buffers freed below must not try to resolve a step through the deleted batch / queue

    delete this->op_batch;
    delete this->op_queue;
    for (auto & it : this->cpy_fence_slots) {
        free_fence((void *) it.second, 1);
    }
    this->cpy_fence_slots.clear();

    if (this->fence_buf) {
        unclone_buffer(this->fence_buf);
        delete this->fence_buf;
        this->fence_buf = nullptr;
    }
    while (!this->cloned_buffers.empty()) {
        release_buffer(this->cloned_buffers.begin()->second.get());
    }

    if (opt_etm) {
        err = htp_iface_etm(this->handle, 0);
        if (err != 0) {
            GGML_LOG_ERROR("ggml-hex: warn : failed to disable ETM tracing: 0x%08x\n", (unsigned) err);
        }
    }

    if (opt_profile) {
        htp_iface_pmu_conf pmu_conf{};
        err = htp_iface_profiler(this->handle, 0, &pmu_conf);
        if (err != 0) {
            GGML_LOG_ERROR("ggml-hex: warn : failed to disable profiling: 0x%08x\n", (unsigned) err);
        }
    }

    if (this->valid_queue) {
        err = dspqueue_close(queue);
        if (err != 0) {
            GGML_ABORT("ggml-hex: dspqueue_close failed: 0x%08x\n", (unsigned) err);
        }
    }

    if (this->valid_handle) {
        htp_iface_close(this->handle);
    }
}

ggml_hexagon_session::ggml_hexagon_session(const ggml_hexagon_device_config & config, ggml_backend_dev_t dev, uint32_t mdev_idx, uint32_t mdev_count) noexcept(false) {
    this->dev        = dev;
    this->dev_ctx    = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    this->mdev.idx   = mdev_idx;
    this->mdev.count = mdev_count > 0 ? mdev_count : (uint32_t) (1 + config.mdev_group.size());
    op_batch         = nullptr;
    op_queue         = nullptr;
    fence_buf        = nullptr;
    fence_seq        = ((uintptr_t)this) & 0xFFFF;

    try {
        allocate(config);
        if (this->mdev.idx == 0 && !config.mdev_group.empty()) {
            for (size_t i = 0; i < config.mdev_group.size(); i++) {
                this->mdev.sessions.push_back(std::make_unique<ggml_hexagon_session>(
                    config.mdev_group[i], this->dev, (uint32_t) (i + 1), this->mdev.count));
            }
        }
    } catch (const std::exception & exc) {
        release();
        throw;
    }
}

ggml_hexagon_session::~ggml_hexagon_session() noexcept(true) {
    release();
}

// ** backend interface

// plan kernels.fa on a schedule-driven Qwen3.5 plan (md-plan.cpp puts GGML_HEXAGON_MDFAKIND = hvx | hmx): the kernel the plan names must be the kernel of every one-token decode FA op; no silent fallback
static void md_fa_kind_check(uint32_t n_tokens, bool hmx) {
    static const char * kind = getenv("GGML_HEXAGON_MDFAKIND");
    if (!kind || n_tokens != 1) return;
    if (strcmp(kind, "x") == 0) {   // every one-token decode FA op is converted for the x256 kernel before this check (ggml_hexagon_precompute_flash_attn_params)
        GGML_ABORT("ggml-hex: plan kernels.fa x selects the head_dim-256 HVX x decode FA but a one-token FA op was converted for the %s kernel (reason: shape outside the x kernel; MDFAKIND=x)", hmx ? "HMX" : "HVX");
    }
    if (strcmp(kind, hmx ? "hvx" : "hmx") == 0) {
        GGML_ABORT("ggml-hex: plan kernels.fa selects the %s decode FA but a one-token FA op was converted for the %s kernel (reason: plan key cannot be honoured; MDFAKIND=%s)", kind, hmx ? "HMX" : "HVX", kind);
    }
}

static bool ggml_hexagon_flash_attn_is_hmx_eligible(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * q,
    const struct ggml_tensor * k,
    const struct ggml_tensor * v,
    const struct ggml_tensor * sinks
) {
    if (sess->n_hmx == 0) {
        return false;
    }

    if (opt_fa_select < 2) {
        return false;
    }

    if ((k->type != GGML_TYPE_F16 && k->type != GGML_TYPE_Q8_0) ||
        (v->type != GGML_TYPE_F16 && v->type != GGML_TYPE_Q8_0)) {
        return false;
    }

    const uint32_t DK = q->ne[0];
    const uint32_t DV = v->ne[0];

    // Head dims that are not multiples of 64 are handled by internally padding to
    // DK_pad/DV_pad = round_up(.,64) and zero-filling the tail lanes.
    if (DK % 8 != 0 || DV % 8 != 0) {
        return false;
    }

    GGML_UNUSED(sinks);

    // Explicit force mode
    if (opt_fa_select > 2) {
        return true;
    }

    const uint32_t M = q->ne[1];

    // Prefill or batched decode
    if (M > 1) {
        return true;
    }

    // memdec (GGML_HEXAGON_MDFADEC): one-token decode uses the HVX kernel at any context depth
    if (opt_md_fadec) {
        return false;
    }

    // Compute-bound head dim
    if (DK >= 256) {
        return true;
    }

    const uint32_t n_head = q->ne[2];
    const uint32_t n_kv_heads = k->ne[2];
    const uint32_t G = n_kv_heads > 0 ? n_head / n_kv_heads : 1;
    const uint32_t S = k->ne[1];

    // Tile alignment for 32-row HMX tiles
    const bool is_tile_aligned = (G > 0 && (32 % G == 0));
    if (!is_tile_aligned) {
        if (sess->n_threads_fa >= 6) {
            return false;
        }
        return S >= 1024;
    }

    // Context depth crossover
    uint32_t s_cross = 512;
    if (DK <= 64) {
        s_cross = (sess->n_threads_fa >= 8) ? 2048 : ((sess->n_threads_fa >= 6) ? 768 : 512);
    } else {
        s_cross = (sess->n_threads_fa >= 8) ? 1024 : 512;
    }

    return S >= s_cross;
}

// ringbits: (Br, Bc) of the HMX flash-attention kernel (prefill; M > 1).
// Besides its own data, the output of a query row depends on two tiling choices:
//  - Bc (KV block size): where the online softmax rescales and how many positions one HMX P*V product accumulates;
//  - the row's lane in the 64-row HVX vector of the softmax, ((t - q_start) * G + g) mod 64: the row sum is read from
//    that lane of a rotate-and-add reduction (hvx_vec_reduce_sum_f32), whose association order differs per lane, so
//    it can differ by one f32 rounding, which now and then flips the fp16 row sum by 1 ulp.
// The stock search picks (Br, Bc) from the VTCM budget and the HVX thread count. memdec changes the thread count of the FA (MDFA5: the
// dedicated agent keeps its thread; v75 AGENTX: the scalar agent is an extra DSP thread) and, in decode graphs, the budget (the decode
// reserve). Non-decode graphs (prefill, warm-up) always have the whole VTCM (graph_compute), so the stock tiling (whole VTCM, all HVX
// threads of the session = n_hvx) always fits there with fewer FA threads; it is used whenever the budget choice is not numerically
// equivalent to it (same Bc and the same lane for every query row). A graph whose op budget fits no tiling equivalent to stock dies with
// the reason: a plan must not reserve VTCM that such an op needs (no silent non-stock tiling).
static bool ggml_hexagon_hmx_fa_equiv(size_t qo_len, size_t G, size_t Br1, size_t Bc1, size_t Br2, size_t Bc2) {
    if (Bc1 != Bc2) return false;
    if (Br1 == Br2) return true;
    size_t g = 64, x = G;
    while (x) { const size_t t = g % x; g = x; x = t; }
    const size_t M = 64 / g;   // tokens per lane period of the 64-row softmax vector
    for (size_t t = 0; t < qo_len; t++) {
        if ((t % Br1) % M != (t % Br2) % M) return false;
    }
    return true;
}

static int ggml_hexagon_hmx_fa_chunk(const struct ggml_hexagon_session * sess, size_t * Br_out, size_t * Bc_out, size_t G,
                                     size_t DK_pad, size_t DV_pad, size_t qo_len, size_t kv_len, bool is_q_fp32, bool has_sinks,
                                     size_t n_head) {
    const size_t n_thr        = sess->n_threads_fa;
    const bool   can_pipeline = (kv_len >= FA_MIN_KV_BLOCKS * HMX_FP16_TILE_N_COLS * 2 && n_thr >= 2);
    auto fits = [&](size_t br, size_t bc) {
        return hmx_fa_compute_vtcm_usage(G, DK_pad, DV_pad, br, bc, n_thr, can_pipeline, is_q_fp32, has_sinks, n_head) <= sess->vtcm_size;
    };
    const int ret = hmx_fa_find_chunk_size(Br_out, Bc_out, G, DK_pad, DV_pad, qo_len, kv_len, sess->vtcm_size, n_thr, is_q_fp32,
                                           has_sinks, n_head);
    if (sess->vtcm_size_hw <= sess->vtcm_size && sess->n_threads_fa == sess->n_hvx) {
        return ret;   // whole VTCM and all HVX threads: the stock choice
    }
    size_t Br0 = 0, Bc0 = 0;
    if (hmx_fa_find_chunk_size(&Br0, &Bc0, G, DK_pad, DV_pad, qo_len, kv_len, sess->vtcm_size_hw, sess->n_hvx, is_q_fp32,
                               has_sinks, n_head) != 0) {
        // stock has no HMX tiling (stock runs the HVX FA). Non-decode graphs (whole VTCM) take the stock decision; in a decode graph the
        // budget decision stands: the plan's kernels.fa selects the decode FA kernel (md_fa_kind_check dies when it is not honoured)
        return sess->vtcm_size >= sess->vtcm_size_hw ? -1 : ret;
    }
    if (ret == 0 && ggml_hexagon_hmx_fa_equiv(qo_len, G, *Br_out, *Bc_out, Br0, Bc0)) {
        return ret;
    }
    if (fits(Br0, Bc0)) {
        *Br_out = Br0; *Bc_out = Bc0;
        return 0;
    }
    const size_t br_unit = hmx_ceil_div(HMX_FP16_TILE_N_ROWS, G);
    const size_t Br_max  = qo_len >= br_unit ? hex_align_down(qo_len, br_unit) : br_unit;
    for (size_t br = Br_max; br >= br_unit; br -= br_unit) {
        if (fits(br, Bc0) && ggml_hexagon_hmx_fa_equiv(qo_len, G, br, Bc0, Br0, Bc0)) {
            *Br_out = br; *Bc_out = Bc0;
            return 0;
        }
    }
    {   // (rule: a CPU-referenced gate pass is enough): GGML_HEXAGON_MDFANEQ=1 (plan extra) accepts the budget's own tiling when no stock-equivalent one
        // fits (long contexts: the stock Bc needs most of VTCM). Numerics change (other block split of the online softmax): such a plan is judged by the cpu_relative gate.
        static const int faneq = [] { const char * v = getenv("GGML_HEXAGON_MDFANEQ"); return v && atoi(v) != 0; }();
        if (faneq && ret == 0) {
            static bool told = false;
            if (!told) { told = true; GGML_LOG_INFO("ggml-hex: %s HMX flash-attn %zux%zu: MDFANEQ: budget tiling Br %zu Bc %zu (stock Br %zu Bc %zu does not fit %llu B)\n", sess->c_name(), qo_len, kv_len, *Br_out, *Bc_out, Br0, Bc0, (unsigned long long) sess->vtcm_size); }
            return ret;
        }
    }
    GGML_ABORT("ggml-hex: %s HMX flash-attn %zux%zu (G %zu): no tiling equivalent to the stock one (Br %zu Bc %zu) fits the op budget "
               "(%llu B of %llu B, %zu FA threads): the plan reserves VTCM this graph's FA needs\n",
               sess->c_name(), qo_len, kv_len, G, Br0, Bc0, (unsigned long long) sess->vtcm_size, (unsigned long long) sess->vtcm_size_hw, n_thr);
}

static bool ggml_hexagon_precompute_flash_attn_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_fa_kernel_params * kparams
) {
    if (opt_fa_select < 1) {
        return false;
    }

    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * q    = op->src[0];
    const struct ggml_tensor * k    = op->src[1];
    const struct ggml_tensor * v    = op->src[2];
    const struct ggml_tensor * mask = op->src[3];

    const uint32_t neq0 = q->ne[0];  // head_dim (DK)
    const uint32_t neq1 = q->ne[1];  // n_tokens
    const uint32_t neq2 = q->ne[2];  // n_heads

    const uint32_t nek1 = k->ne[1];  // kv_len

    const uint32_t nev0 = v->ne[0];  // head_dim

    const uint32_t DK = neq0;
    const uint32_t DV = nev0;

    const uint32_t n_kv_heads = k->ne[2];
    const uint32_t G          = neq2 / n_kv_heads;

    float scale         = 1.0f;
    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&scale,         &op->op_params[0], sizeof(float));
    memcpy(&max_bias,      &op->op_params[1], sizeof(float));
    memcpy(&logit_softcap, &op->op_params[2], sizeof(float));

    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    kparams->scale = scale;
    kparams->max_bias = max_bias;
    kparams->logit_softcap = logit_softcap;

    kparams->head_split = (opt_fa_head_split != 0) ? 1 : 0;
    kparams->flags      = 0;
    {   // ringbits debug: GGML_HEXAGON_MDFASELF=m -> HMX FA self-check mode (with MDOPHASH, see flash-attn-ops.c)
        static const int m = [] { const char * v = getenv("GGML_HEXAGON_MDFASELF"); return v ? atoi(v) : -1; }();
        kparams->flags = m >= 0 ? (uint8_t) (0x80 | (m & 0x7f)) : 0;
    }
    kparams->G = G;

    const uint32_t n_head = q->ne[2];
    kparams->n_head_log2 = 1u << (uint32_t) std::floor(std::log2(n_head));
    kparams->m0 = std::pow(2.0f, -(max_bias) / kparams->n_head_log2);
    kparams->m1 = std::pow(2.0f, -(max_bias / 2.0f) / kparams->n_head_log2);

    // (plan kernels.fa x, GGML_HEXAGON_MDFAKIND=x): one-token decode FA at head_dim 256 on the GQA-batched HVX x kernel (htp md_fa_x256_op).
    // A one-token op outside its shape dies here with the reason (no silent fallback to HMX / stock HVX); prefill (n_tokens > 1) keeps the stock choice.
    {
        static const bool fa_x = [] { const char * k_ = getenv("GGML_HEXAGON_MDFAKIND"); return k_ && strcmp(k_, "x") == 0; }();
        if (fa_x && neq1 == 1) {
            const char * why = nullptr;
            if (DK != 256 || DV != 256) why = "head_dim is not 256";
            else if (k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16) why = "K / V not F16";
            else if (op->src[4] != nullptr) why = "attention sinks";
            else if (logit_softcap != 0.0f || max_bias != 0.0f) why = "softcap / ALiBi";
            else if (n_kv_heads == 0 || neq2 % n_kv_heads != 0 || G > 4 || G == 3 || n_kv_heads > 16) why = "GQA factor not 1 / 2 / 4 (or > 16 KV heads)";
            else if (nek1 % 64 != 0 || nek1 > 4096) why = "n_kv not a multiple of 64 (or > 4096)";
            else if (q->ne[3] != 1 || k->nb[2] != 512 || v->nb[2] != 512) why = "K / V head rows not contiguous 512 B";
            else if (mask != nullptr && (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->ne[3] != 1)) why = "mask not one broadcast F16 row";
            if (why) GGML_ABORT("ggml-hex: plan kernels.fa x: one-token FA op %s cannot run on the x256 kernel (%s); no fallback", op->name, why);
            kparams->kernel_type = HTP_FA_KERNEL_X256;
            kparams->Br = 1;
            kparams->Bc = 64;
            kparams->n_kv_blocks = nek1 / 64;
            kparams->n_threads = sess->n_threads_fa;
            struct fa_x256_layout xlay;
            uint32_t nseg = (opt_md_tail2 & HTP_T2_FAXSEG) ? sess->n_threads_fa : sess->n_threads_fa / n_kv_heads; if (nseg < 1) nseg = 1; if (nseg > nek1 / 64) nseg = nek1 / 64;   // the DSP rule (md_x256_nseg)
            fa_x256_layout_build(&xlay, nek1, sess->n_threads_fa, n_kv_heads * nseg, G);
            if (xlay.total_bytes > sess->vtcm_size) GGML_ABORT("ggml-hex: plan kernels.fa x: the x256 FA needs %zu B of VTCM, the op budget is %zu B (the plan reserves VTCM this FA needs)", xlay.total_bytes, (size_t) sess->vtcm_size);
            kparams->vtcm_size = xlay.total_bytes;
            kparams->qrows = neq2; kparams->qrows_per_thread = 0;
            return true;
        }
    }

    // Check HMX eligibility
    const struct ggml_tensor * sinks = op->src[4];
    if (ggml_hexagon_flash_attn_is_hmx_eligible(sess, q, k, v, sinks)) {
        // HMX tiles head_dim in units of 64; when DK/DV are not 64-aligned the kernel
        // operates on padded dims with zero-filled tail lanes. VTCM budget and chunk-size
        // are sized for the padded tiles.
        const uint32_t DK_pad = hex_round_up(DK, 64);
        const uint32_t DV_pad = hex_round_up(DV, 64);
        size_t Br = 0, Bc = 0;
        int ret = ggml_hexagon_hmx_fa_chunk(sess, &Br, &Bc, G, DK_pad, DV_pad, neq1, nek1, (q->type == GGML_TYPE_F32), sinks != nullptr, n_head);
        if (ret == 0) {
            kparams->kernel_type = HTP_FA_KERNEL_HMX;
            if (logit_softcap == 0.0f) {
                kparams->scale = scale * (float) M_LOG2E;
                kparams->logit_softcap = 0.0f;
            } else {
                kparams->scale = scale;
                kparams->logit_softcap = logit_softcap * (float) M_LOG2E;
            }
            kparams->Br = Br;
            kparams->Bc = Bc;
            kparams->n_kv_blocks = (nek1 + Bc - 1) / Bc;
            kparams->n_threads = (kparams->n_kv_blocks >= 3 && sess->n_threads_fa >= 2) ? sess->n_threads_fa : 1;

            kparams->u.hmx.g_br = hex_align_up(G * Br, 32);
            kparams->u.hmx.pipeline = (kparams->n_kv_blocks >= 3 && sess->n_threads_fa >= 2) ? 1 : 0;
            kparams->vtcm_size = hmx_fa_compute_vtcm_usage(G, DK_pad, DV_pad, Br, Bc, kparams->n_threads, kparams->u.hmx.pipeline != 0, (q->type == GGML_TYPE_F32), sinks != nullptr, n_head);

            const size_t row_vec_bytes = hex_align_up(Bc * sizeof(uint16_t), 256);
            kparams->u.hmx.row_buf_stride = row_vec_bytes / 128; // HVX vector is 128 bytes

            const size_t m_line_bytes = hex_align_up(Bc * sizeof(uint16_t), 128);
            kparams->u.hmx.mask_buf_row_stride = m_line_bytes / sizeof(uint16_t);
            kparams->u.hmx.mask_broadcast = (mask != nullptr && mask->ne[2] == 1) ? 1 : 0;
            kparams->u.hmx.div_G = init_fastdiv_values(G);
            if (mask) {
                kparams->src3_div2 = init_fastdiv_values(mask->ne[2]);
                kparams->src3_div3 = init_fastdiv_values(mask->ne[3]);
            }

            kparams->qrows = 0;
            kparams->qrows_per_thread = 0;
            md_fa_kind_check(neq1, true);
            return true;
        }
    }

    // Fallback to HVX
    kparams->kernel_type = HTP_FA_KERNEL_HVX;
    kparams->Br = 1;
    kparams->Bc = 64; // FLASH_ATTN_BLOCK_SIZE
    kparams->n_kv_blocks = (k->ne[1] + 64 - 1) / 64;
    kparams->n_threads = sess->n_threads_fa;

    const size_t size_q_row_padded = hex_round_up(q->ne[0] * ((q->type == GGML_TYPE_F32) ? 4 : 2), 128);
    const size_t size_k_row_padded = hex_round_up(k->ne[0] * 2, 128);
    const size_t size_v_row_padded = hex_round_up(v->ne[0] * 2, 128);

    kparams->vtcm_size = hvx_fa_compute_vtcm_usage(DK, DV, (q->type == GGML_TYPE_F32), mask != nullptr, sinks != nullptr, n_head, sess->n_threads_fa);

    kparams->u.hvx.size_q_row_padded = size_q_row_padded;
    kparams->u.hvx.size_k_row_padded = size_k_row_padded;
    kparams->u.hvx.size_v_row_padded = size_v_row_padded;
    kparams->u.hvx.src0_div21 = init_fastdiv_values(q->ne[2] * q->ne[1]);
    kparams->u.hvx.src0_div1 = init_fastdiv_values(q->ne[1]);
    kparams->broadcast_rk2 = init_fastdiv_values(q->ne[2]/k->ne[2]);
    kparams->broadcast_rk3 = init_fastdiv_values(q->ne[3]/k->ne[3]);
    kparams->broadcast_rv2 = init_fastdiv_values(q->ne[2]/v->ne[2]);
    kparams->broadcast_rv3 = init_fastdiv_values(q->ne[3]/v->ne[3]);
    if (mask) {
        kparams->src3_div2 = init_fastdiv_values(mask->ne[2]);
        kparams->src3_div3 = init_fastdiv_values(mask->ne[3]);
    }

    kparams->qrows = q->ne[1] * q->ne[2] * q->ne[3];
    kparams->qrows_per_thread = (kparams->qrows + sess->n_threads_fa - 1) / sess->n_threads_fa;

    md_fa_kind_check(neq1, false);
    return true;
}

static bool ggml_hexagon_supported_flash_attn_ext(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * src2 = op->src[2];
    const struct ggml_tensor * src3 = op->src[3];
    const struct ggml_tensor * src4 = op->src[4];
    const struct ggml_tensor * dst  = op;

    // Check for F16/Q8_0 support
    if ((src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_F32) ||
        (src1->type != GGML_TYPE_F16 && src1->type != GGML_TYPE_Q8_0) ||
        (src2->type != GGML_TYPE_F16 && src2->type != GGML_TYPE_Q8_0)) {
        return false;
    }

    if (src3 && src3->type != GGML_TYPE_F16) {  // mask
        return false;
    }

    if (src4 && src4->type != GGML_TYPE_F32) {  // sinks
        return false;
    }

    // For now we support F32 or F16 output as htp backend often converts output on the fly if needed,
    // but the op implementation writes to F16 or F32.
    // Let's assume dst can be F32 or F16.
    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16) {
        return false;
    }

    if (dst->ne[3] != 1) {
        return false;
    }

    struct htp_fa_kernel_params kparams;
    if (!ggml_hexagon_precompute_flash_attn_params(sess, op, &kparams)) {
        return false;
    }

    if ((size_t) kparams.vtcm_size > sess->vtcm_size) {
        HEX_VERBOSE("ggml-hex: skip flash_attn_ext because VTCM needed (%d) > budget (%zu)\n",
                    kparams.vtcm_size, sess->vtcm_size);
        return false;
    }

    return true;
}

static bool ggml_hexagon_supported_gated_delta_net(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    if (opt_gdn_select < 1) {
        return false;
    }

    const struct ggml_tensor * q     = op->src[0];
    const struct ggml_tensor * k     = op->src[1];
    const struct ggml_tensor * v     = op->src[2];
    const struct ggml_tensor * g     = op->src[3];
    const struct ggml_tensor * beta  = op->src[4];
    const struct ggml_tensor * state = op->src[5];
    const struct ggml_tensor * dst   = op;

    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32 || v->type != GGML_TYPE_F32 ||
        g->type != GGML_TYPE_F32 || beta->type != GGML_TYPE_F32 || state->type != GGML_TYPE_F32 ||
        dst->type != GGML_TYPE_F32) {
        return false;
    }

    if (!ggml_is_contiguous_rows(q) || !ggml_is_contiguous_rows(k) || !ggml_is_contiguous_rows(v) ||
        !ggml_is_contiguous(g) || !ggml_is_contiguous(beta) || !ggml_is_contiguous(state) ||
        !ggml_is_contiguous(dst)) {
        return false;
    }

    const int64_t S_v      = v->ne[0];
    const int64_t H        = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];
    const int64_t K        = ggml_get_op_params_i32(op, 0);

    if (S_v <= 0 || S_v > 128 || H <= 0 || n_tokens <= 0 || n_seqs <= 0) {
        return false;
    }
    if (q->ne[0] != S_v || k->ne[0] != S_v || q->ne[1] <= 0 || k->ne[1] <= 0 ||
        q->ne[2] != n_tokens || k->ne[2] != n_tokens || q->ne[3] <= 0 || k->ne[3] <= 0 ||
        (n_seqs % q->ne[3]) != 0 || (n_seqs % k->ne[3]) != 0) {
        return false;
    }
    if ((g->ne[0] != 1 && g->ne[0] != S_v) || beta->ne[0] != 1) {
        return false;
    }
    // state holds s0 only [S_v, S_v, H, n_seqs]; K is op param 0.
    if (ggml_nelements(state) != S_v * S_v * H * n_seqs) {
        return false;
    }
    if (dst->ne[0] != S_v * H || dst->ne[1] != n_tokens * n_seqs + S_v * n_seqs * K) {
        return false;
    }

    const uint32_t total_rows = (uint32_t) (H * n_seqs);
    const uint32_t n_threads  = (std::min)((uint32_t) sess->n_threads, total_rows);

    const bool can_use_hmx = (opt_gdn_select >= 2) &&
                             (sess->n_hmx > 0) &&
                             (S_v % 64 == 0) &&
                             (n_tokens >= HTP_GDN_MIN_TOKENS) &&
                             (g->ne[0] == 1) &&
                             (K == 1);

    if (can_use_hmx) {
        struct htp_gdn_hmx_vtcm_layout layout;
        uint32_t n_heads_batch = 0;
        if (!htp_gdn_hmx_solve_layout(&layout, (uint32_t) S_v, HTP_GDN_CHUNK_SIZE, total_rows, sess->vtcm_size, n_threads, true, &n_heads_batch)) {
            return false;
        }
    } else {
        struct htp_gdn_vtcm_layout layout;
        htp_gdn_vtcm_layout_build(&layout, (uint32_t) S_v, n_threads);
        if (layout.total_bytes > sess->vtcm_size) {
            return false;
        }
    }

    return true;
}

static bool ggml_hexagon_matmul_is_hmx_eligible(
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    int ne01_padded,
    bool is_matmul_id,
    bool is_batched
) {
    if (src1->type != GGML_TYPE_F32 && (src1->type != GGML_TYPE_F16 || is_matmul_id)) {
        return false;
    }

    const int ne00  = src0->ne[0];
    const int ne11  = src1->ne[1];
    const int ne12  = src1->ne[2];
    const int wtype = src0->type;

    // HMX weight tiles accept non-32-aligned N for non-matmul_id.
    if (ne01_padded % 32 != 0 && is_matmul_id) {
        return false;
    }

    // HMX supports F16, F32, and repack quantized types.
    if (!ggml_hexagon_is_hmx_weight_type((ggml_type) wtype)) {
        return false;
    }

    // HMX paths require K aligned to 32.
    if (ne00 % 32 != 0) {
        return false;
    }

    // Quantized HMX kernels only handle flat 2D matmul (or matmul_id wrapping flat 2D matmuls).
    if (!is_matmul_id && is_batched && wtype != GGML_TYPE_F16) {
        return false;
    }

    // HMX assumes contiguous row-major layout.
    if (src0->nb[0] > src0->nb[1] || src1->nb[0] > src1->nb[1]) {
        return false;
    }

    // M alignment: Use HMX when M > opt_hmx_min_nrows (default HTP_MM_HMX_MIN_NROWS = 4).
    // memdec: GGML_HEXAGON_HMX_MIN_NROWS lowers/raises the threshold (0 = HMX for every M incl. decode GEMV).
    // For MUL_MAT_ID, src1 shape is [K, n_expert_used, n_tokens, 1], so n_tokens is ne12.
    const int m = is_matmul_id ? ne12 : ne11;
    if (m <= opt_hmx_min_nrows) {
        return false;
    }

    return true;

    GGML_UNUSED(dst);
}

static bool ggml_hexagon_precompute_hmx_mm_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * act,
    const struct ggml_tensor * dst,
    int wtype,
    int ne00_padded,
    int ne01_padded,
    int ne02,
    int ne11,
    int ne12,
    int ne11_padded,
    bool is_matmul_id,
    bool is_batched,
    size_t src2_size,
    size_t vtcm_budget,
    struct htp_mm_kernel_params * kparams
) {
    const int aligned_tile_size = htp_mm_get_weight_aligned_tile_size(wtype);
    const int n_threads = (int)sess->n_threads;
    const int ne10 = act->ne[0];

    int m_for_solver = ne11;
    int m_for_solver_padded = ne11_padded;
    // matmul_id partitions by expert; regular matmul partitions M rows (ne11) across devices
    if (!is_matmul_id && sess->mdev.count > 1 && ((uint32_t) ne11 >= sess->mdev.count)) {
        // when dst is null, padded dims are used for estimate which are 128-byte aligned
        const bool dst_row_split = dst ? ggml_hexagon_can_row_partition(dst) : true;
        const bool act_row_split = ggml_hexagon_can_row_partition(act);
        if (dst_row_split && act_row_split) {
            m_for_solver = (ne11 + (int) sess->mdev.count - 1) / (int) sess->mdev.count;
            m_for_solver_padded = hex_round_up(std::max(m_for_solver, 32), 32);
        }
    }
    const bool pipeline = is_matmul_id ? false : htp_mm_hmx_pipeline(m_for_solver);

    const bool is_batched_val = is_matmul_id ? false : is_batched;
    const int group_size = (ne02 > 0 ? ne12 / ne02 : 1);

    size_t m_chunk = 0;
    size_t n_chunk = 0;
    size_t vtcm_size = 0;
    bool use_grouped = false;
    int act_threads_selected = 0;

    if (is_batched_val && wtype == GGML_TYPE_F16 && group_size > 1) {
        // Try grouped path first
        if (htp_mm_hmx_solve_batched_params(wtype, ne00_padded, ne01_padded, m_for_solver, group_size, n_threads, pipeline, src2_size, vtcm_budget, &m_chunk, &n_chunk, &act_threads_selected, &vtcm_size)) {
            use_grouped = true;
        }
    }

    if (!use_grouped) {
        // Fallback to simple 2D path (group_size = 1)
        int m_id_rows = 0;
        if (dst && is_matmul_id) {
            const int n_experts = ne02 > 0 ? ne02 : 1;
            const size_t total_expert_rows = (size_t) dst->ne[1] * dst->ne[2];
            int m_per_expert = (int) ((total_expert_rows + n_experts - 1) / n_experts);
            if (sess->mdev.count > 1 && ggml_hexagon_can_row_partition(dst)) {
                m_per_expert = (m_per_expert + (int) sess->mdev.count - 1) / (int) sess->mdev.count;
            }
            m_id_rows = hex_round_up(std::max(m_per_expert, 32), 32);
        }
        const uint32_t cost_m = is_matmul_id ? (uint32_t) m_id_rows : (uint32_t) m_for_solver;
        if (!htp_mm_hmx_solve_2d_params(wtype, ne00_padded, m_id_rows, ne01_padded, m_for_solver_padded, cost_m, n_threads, pipeline, is_matmul_id, aligned_tile_size, src2_size, vtcm_budget, &m_chunk, &n_chunk, &act_threads_selected, &vtcm_size)) {
            return false;
        }
    }

    kparams->n_hmx = 1;
    kparams->pipeline = pipeline ? 1 : 0;
    kparams->m_chunk = m_chunk;
    kparams->n_chunk = n_chunk;
    kparams->n_threads = n_threads;
    kparams->n_act_threads = act_threads_selected;
    kparams->tile_size = htp_mm_get_weight_tile_size(wtype);
    kparams->aligned_tile_size = aligned_tile_size;
    kparams->act_row_size = htp_mm_weight_has_offset(wtype) ? htp_mm_q8_1_tiled_row_size(ne10) : htp_mm_q8_0_tiled_row_size(ne10);
    kparams->vtcm_size = vtcm_size;
    kparams->vtcm_src0_size = 0;
    kparams->div_n_act_threads = init_fastdiv_values(act_threads_selected);
    kparams->div_ne00_padded   = init_fastdiv_values(ne00_padded);
    kparams->vtcm_act_size     = 0;
    kparams->vtcm_bias_size    = (int32_t) src2_size;
    kparams->vtcm_dst_size     = 0;

    if (is_batched && !is_matmul_id) {
        kparams->kernel_type = HTP_MM_KERNEL_HMX_F16_BATCHED;
    } else {
        kparams->kernel_type = HTP_MM_KERNEL_HMX_2D;
    }
    return true;

    GGML_UNUSED(src0);
}

static void ggml_hexagon_precompute_hvx_mm_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    int wtype,
    int ne02,
    int ne03,
    int ne10,
    int ne11,
    int ne12,
    int ne13,
    bool is_matmul_id,
    const size_t src2_row_size,
    size_t vtcm_budget,
    struct htp_mm_kernel_params * kparams
) {
    if (opt_mm_select < 1) {
        kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
        return;
    }

    kparams->n_hmx = 0;
    kparams->n_threads = sess->n_threads;

    GGML_UNUSED(ne02);
    GGML_UNUSED(ne03);

    const bool is_quant = (wtype != GGML_TYPE_F16 && wtype != GGML_TYPE_F32);
    const int src1_nrows = ne11 * ne12 * ne13;

    if (is_quant) {
        // Quantized HVX
        kparams->tile_size = htp_mm_get_weight_tile_size(wtype);
        kparams->aligned_tile_size = htp_mm_get_weight_aligned_tile_size(wtype);

        const bool k_align = (ne10 % 32 == 0);

        if (is_matmul_id) {
            kparams->kernel_type   = (src1_nrows < (int) sess->n_threads) ? HTP_MM_KERNEL_HVX_QUANT_BLOCK : HTP_MM_KERNEL_HVX_QUANT_ROW;
            kparams->act_row_size  = htp_mm_weight_has_offset(wtype) ? htp_mm_q8_1_tiled_row_size(ne10) : htp_mm_q8_0_tiled_row_size(ne10);

            struct htp_mm_hvx_vtcm_layout L;
            uint32_t max_prefetch = (src1_nrows > HTP_MM_HMX_MIN_NROWS) ? 2 : 16;
            uint32_t best_n_prefetch = 2;
            for (uint32_t d = max_prefetch; d >= 2; d /= 2) {
                htp_mm_hvx_vtcm_layout_build(
                    &L, kparams->kernel_type, wtype, ne10, src1_nrows, sess->n_threads,
                    0, src0->nb[1], kparams->act_row_size, 0, d, true, false
                );
                if (L.total_bytes <= vtcm_budget) {
                    best_n_prefetch = d;
                    break;
                }
            }
            if (L.total_bytes > vtcm_budget) {
                kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
                return;
            }
            kparams->n_prefetch     = best_n_prefetch;
            kparams->vtcm_size      = L.total_bytes;
            kparams->vtcm_src0_size = L.src0_bytes;
            kparams->vtcm_act_size  = L.act_bytes;
            kparams->vtcm_bias_size = 0;
            kparams->vtcm_dst_size  = L.dst_bytes;
            goto done_quant;
        } else {
            bool try_tiled = (k_align && opt_mm_select >= 1);
            if (try_tiled) {
                kparams->act_row_size = htp_mm_weight_has_offset(wtype)
                                       ? htp_mm_q8_1_tiled_row_size(ne10)
                                       : htp_mm_q8_0_tiled_row_size(ne10);
                if (src1_nrows < (int) sess->n_threads) {
                    kparams->kernel_type = HTP_MM_KERNEL_HVX_QUANT_BLOCK;
                } else {
                    kparams->kernel_type = HTP_MM_KERNEL_HVX_QUANT_ROW;
                }

                struct htp_mm_hvx_vtcm_layout L;
                uint32_t max_prefetch = (src1_nrows > HTP_MM_HMX_MIN_NROWS) ? 2 : 16;
                uint32_t best_n_prefetch = 2;
                for (uint32_t d = max_prefetch; d >= 2; d /= 2) {
                    htp_mm_hvx_vtcm_layout_build(
                        &L, kparams->kernel_type, wtype, ne10, src1_nrows, sess->n_threads,
                        dst->nb[1], src0->nb[1], src1->nb[1], src2_row_size, d, false, false
                    );
                    if (L.total_bytes <= vtcm_budget) {
                        best_n_prefetch = d;
                        break;
                    }
                }

                uint32_t m_chunk = 0;
                if (htp_mm_hvx_solve_vtcm_params(
                        kparams->kernel_type, wtype, ne10, src1_nrows, sess->n_threads,
                        dst->nb[1], src0->nb[1], src1->nb[1], src2_row_size, best_n_prefetch, vtcm_budget,
                        &L, &m_chunk)) {
                    kparams->n_prefetch     = best_n_prefetch;
                    kparams->m_chunk        = (m_chunk < (uint32_t) src1_nrows) ? m_chunk : 0;
                    kparams->vtcm_size      = L.total_bytes;
                    kparams->vtcm_src0_size = L.src0_bytes;
                    kparams->vtcm_act_size  = L.act_bytes;
                    kparams->vtcm_bias_size = L.bias_bytes;
                    kparams->vtcm_dst_size  = L.dst_bytes;
                    goto done_quant;
                }
            }

            kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
            return;
        }

    done_quant:;
    } else if (wtype == GGML_TYPE_F16) {
        // F16 HVX
        struct htp_mm_hvx_vtcm_layout L;
        uint32_t m_chunk = 0;
        if (htp_mm_hvx_solve_vtcm_params(
                HTP_MM_KERNEL_HVX_F16_F16_VTCM, wtype, ne10, src1_nrows, sess->n_threads,
                dst->nb[1], src0->nb[1], src1->nb[1], src2_row_size, 16, vtcm_budget,
                &L, &m_chunk)) {
            kparams->kernel_type = HTP_MM_KERNEL_HVX_F16_F16_VTCM;
            kparams->m_chunk = (m_chunk < (uint32_t) src1_nrows) ? m_chunk : 0;
            kparams->act_row_size = hex_round_up(ne10 * 2, 128);
            kparams->vtcm_size = L.total_bytes;
            kparams->vtcm_src0_size = L.src0_bytes;
            kparams->vtcm_act_size  = L.act_bytes;
            kparams->vtcm_bias_size = L.bias_bytes;
            kparams->vtcm_dst_size = L.dst_bytes;
            kparams->n_prefetch = 16;
            return;
        }

        kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
        return;
    } else {
        // F32 HVX
        struct htp_mm_hvx_vtcm_layout L;
        uint32_t m_chunk = 0;
        if (htp_mm_hvx_solve_vtcm_params(
                HTP_MM_KERNEL_HVX_F32_F32_VTCM, wtype, ne10, src1_nrows, sess->n_threads,
                dst->nb[1], src0->nb[1], src1->nb[1], src2_row_size, 16, vtcm_budget,
                &L, &m_chunk)) {
            kparams->kernel_type = HTP_MM_KERNEL_HVX_F32_F32_VTCM;
            kparams->m_chunk = (m_chunk < (uint32_t) src1_nrows) ? m_chunk : 0;
            kparams->act_row_size = hex_round_up(ne10 * 4, 128);
            kparams->vtcm_size = L.total_bytes;
            kparams->vtcm_src0_size = L.src0_bytes;
            kparams->vtcm_act_size  = L.act_bytes;
            kparams->vtcm_bias_size = L.bias_bytes;
            kparams->vtcm_dst_size = L.dst_bytes;
            kparams->n_prefetch = 16;
            return;
        }

        kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
        return;
    }
}

static void ggml_hexagon_precompute_matmul_params_impl(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    const size_t src2_row_size,
    const size_t src2_size,
    struct htp_mm_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];
    const int ne02 = src0->ne[2];
    const int ne03 = src0->ne[3];

    const int ne10 = src1->ne[0];
    const int ne11 = src1->ne[1];
    const int ne12 = src1->ne[2];
    const int ne13 = src1->ne[3];

    const int wtype = src0->type;
    const bool is_repack = ggml_hexagon_is_repack_type((ggml_type) wtype);
    const int ne00_padded = is_repack ? hex_round_up(ne00, 32) : ne00;
    const int ne01_padded = is_repack ? hex_round_up(ne01, 32) : ne01;
    const int ne11_padded = hex_round_up(ne11, 32);
    // VTCM has to hold whole 32-row weight tiles, so size for the rounded-up N
    // even when the tensor itself is ragged.
    const int  ne01_tiled  = hex_round_up(ne01_padded, 32);

    const bool is_matmul_id = (dst->op == GGML_OP_MUL_MAT_ID);
    const bool is_batched   = (ne02 * ne03 > 1 || ne12 * ne13 > 1);

    const size_t vtcm_budget = sess->md_mm_vtcm ? sess->md_mm_vtcm : sess->vtcm_size;   // (DECKP)

    // Check HMX eligibility and try precomputing HMX parameters
    bool hmx_enabled = (sess->n_hmx > 0) && (opt_mm_select >= 2);
    if (hmx_enabled && ggml_hexagon_matmul_is_hmx_eligible(src0, src1, dst, ne01_padded, is_matmul_id, is_batched)) {
        if (ggml_hexagon_precompute_hmx_mm_params(sess, src0, src1, dst, wtype, ne00_padded, ne01_tiled, ne02, ne11, ne12, ne11_padded, is_matmul_id, is_batched, src2_size, vtcm_budget, kparams)) {
            goto finalize;
        }
    }

    // Fallback to HVX parameter computation
    ggml_hexagon_precompute_hvx_mm_params(sess, src0, src1, dst, wtype, ne02, ne03, ne10, ne11, ne12, ne13, is_matmul_id, src2_row_size, vtcm_budget, kparams);

finalize:
    kparams->div_ne12_ne1 = init_fastdiv_values(ne12 * ne11);
    kparams->div_ne1      = init_fastdiv_values(ne11);
    kparams->div_r2       = init_fastdiv_values(ne02 > 0 ? ne12 / ne02 : 1);
    kparams->div_r3       = init_fastdiv_values(ne03 > 0 ? ne13 / ne03 : 1);
    kparams->div_ne12     = init_fastdiv_values(ne12);
}

// The rows of dims 1..3 can be walked with one stride (size-1 dims skipped); returns that stride
static bool ggml_hexagon_rows_stride(const int64_t * ne, const size_t * nb, size_t * stride) {
    size_t s = 0, next = 0;
    for (int i = 1; i < GGML_MAX_DIMS; i++) {
        if (ne[i] == 1) continue;
        if (s == 0) { s = nb[i]; next = s * ne[i]; continue; }
        if (nb[i] != next) return false;
        next *= ne[i];
    }
    *stride = s ? s : nb[1];
    return true;
}

// A 2D weight applied to a batched activation whose rows are evenly strided is the same matmul over ne11 * ne12 * ne13 rows
static bool ggml_hexagon_matmul_can_collapse(const struct ggml_tensor * src0, const struct ggml_tensor * src1, const struct ggml_tensor * dst) {
    size_t s1, sd;
    return (dst->op == GGML_OP_MUL_MAT || dst->op == GGML_OP_ADD) &&
           src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] * src1->ne[3] > 1 &&
           src1->nb[0] == ggml_type_size(src1->type) && ggml_hexagon_rows_stride(src1->ne, src1->nb, &s1) &&
           dst->nb[0] == ggml_type_size(dst->type) && ggml_hexagon_rows_stride(dst->ne, dst->nb, &sd);
}

static bool ggml_hexagon_matmul_add_can_collapse(
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * src2,
    const struct ggml_tensor * dst
) {
    if (!ggml_hexagon_matmul_can_collapse(src0, src1, dst)) {
        return false;
    }
    if (!src2) {
        return true;
    }
    const int64_t src2_nrows = src2->ne[1] * src2->ne[2] * src2->ne[3];
    if (src2_nrows == 1) {
        return true;
    }
    size_t s2;
    return src2->nb[0] == ggml_type_size(src2->type) &&
           src2->ne[0] == dst->ne[0] &&
           src2->ne[1] == dst->ne[1] &&
           src2->ne[2] == dst->ne[2] &&
           src2->ne[3] == dst->ne[3] &&
           ggml_hexagon_rows_stride(src2->ne, src2->nb, &s2);
}

static ggml_tensor ggml_hexagon_tensor_collapse_rows(const struct ggml_tensor * t) {
    size_t stride = 0;
    ggml_hexagon_rows_stride(t->ne, t->nb, &stride);
    ggml_tensor c = *t;
    c.ne[1] = t->ne[1] * t->ne[2] * t->ne[3];
    c.ne[2] = 1;
    c.ne[3] = 1;
    c.nb[1] = stride;
    c.nb[2] = c.nb[1] * c.ne[1];
    c.nb[3] = c.nb[2];
    return c;
}

static void ggml_hexagon_precompute_matmul_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_mm_kernel_params * kparams
) {
    if (ggml_hexagon_matmul_can_collapse(src0, src1, dst)) {
        const ggml_tensor src1_collapsed = ggml_hexagon_tensor_collapse_rows(src1);
        const ggml_tensor dst_collapsed  = ggml_hexagon_tensor_collapse_rows(dst);
        ggml_hexagon_precompute_matmul_params_impl(sess, src0, &src1_collapsed, &dst_collapsed, 0, 0, kparams);
        kparams->collapse = 1;
        return;
    }
    ggml_hexagon_precompute_matmul_params_impl(sess, src0, src1, dst, 0, 0, kparams);
}

static void ggml_hexagon_precompute_fused_matmul_add_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * src2,
    const struct ggml_tensor * dst,
    struct htp_mm_kernel_params * kparams
) {
    if (ggml_hexagon_matmul_add_can_collapse(src0, src1, src2, dst)) {
        const ggml_tensor src1_collapsed = ggml_hexagon_tensor_collapse_rows(src1);
        const ggml_tensor dst_collapsed  = ggml_hexagon_tensor_collapse_rows(dst);
        const ggml_tensor src2_collapsed = (src2 && (src2->ne[1] * src2->ne[2] * src2->ne[3] > 1))
                                           ? ggml_hexagon_tensor_collapse_rows(src2)
                                           : (src2 ? *src2 : ggml_tensor{});
        const struct ggml_tensor * p_src2 = src2 ? &src2_collapsed : nullptr;
        const size_t src2_size = p_src2 ? hex_round_up(ggml_nbytes(p_src2), 128) : 0;
        ggml_hexagon_precompute_matmul_params_impl(sess, src0, &src1_collapsed, &dst_collapsed, p_src2 ? p_src2->nb[1] : 0, src2_size, kparams);
        kparams->collapse = 1;
        return;
    }
    const size_t src2_size = src2 ? hex_round_up(ggml_nbytes(src2), 128) : 0;
    ggml_hexagon_precompute_matmul_params_impl(sess, src0, src1, dst, src2 ? src2->nb[1] : 0, src2_size, kparams);
}

static bool ggml_hexagon_precompute_binary_params(
    const struct ggml_hexagon_session * sess,
    uint32_t op,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_binary_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const size_t elem_size = ggml_type_size(src0->type);
    const size_t src0_row_size = src0->ne[0] * elem_size;
    const size_t src1_row_size = src1->ne[0] * elem_size;
    const size_t dst_row_size  = dst->ne[0]  * elem_size;

    const size_t src0_row_size_aligned = hex_round_up(src0_row_size, 128);
    const size_t src1_row_size_aligned = hex_round_up(src1_row_size, 128);
    const size_t dst_row_size_aligned  = hex_round_up(dst_row_size,  128);

    const bool is_add_id = op == HTP_OP_ADD_ID;
    const bool is_scalar = !is_add_id && src1->ne[0] == 1;
    const bool is_transposed = src0->nb[1] < src0_row_size || src1->nb[1] < src1_row_size || dst->nb[1] < dst_row_size;
    const bool is_row_bcast = !is_add_id && !is_scalar && !is_transposed &&
        src1->ne[0] == src0->ne[0] &&
        (src0->ne[1] > 1 || src0->ne[2] > 1 || src0->ne[3] > 1) &&
        src1->ne[1] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1;
    const bool is_same_shape = !is_add_id && !is_scalar && !is_transposed &&
        src1->ne[0] == src0->ne[0] &&
        src1->ne[1] == src0->ne[1] &&
        (src1->ne[2] == src0->ne[2] || src1->ne[2] == 1) &&
        (src1->ne[3] == src0->ne[3] || src1->ne[3] == 1);
    const bool is_complex   = !is_add_id && !is_scalar && !is_same_shape && !is_row_bcast && (src1->ne[0] == src0->ne[0]);
    const bool is_contig    = ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst);
    const bool is_scalar_broadcast = !is_add_id && (ggml_nelements(src1) == 1);

    if (!is_add_id && is_contig && (ggml_are_same_shape(src0, src1) || is_scalar_broadcast)) {
        const uint32_t total_elems = (uint32_t) ggml_nelements(src0);
        const uint32_t n_threads = sess->n_threads;
        const uint32_t max_chunk_elems = 32768 / elem_size;
        const uint32_t min_chunk_elems = 256;
        const uint32_t target_chunk_elems = hex_round_up((total_elems + (2 * n_threads) - 1) / (2 * n_threads), 32);
        const uint32_t chunk_size = (std::min)(max_chunk_elems, (std::max)(target_chunk_elems, min_chunk_elems));
        const uint32_t chunk_bytes = hex_round_up(chunk_size * elem_size, 128);

        kparams->kernel_type           = HTP_BINARY_KERNEL_CHUNKED;
        kparams->n_threads             = n_threads;
        kparams->rows_per_buffer       = 1;
        kparams->src0_row_size_aligned = src0_row_size_aligned;
        kparams->src1_row_size_aligned = is_scalar_broadcast ? 0 : src1_row_size_aligned;
        kparams->dst_row_size_aligned  = dst_row_size_aligned;
        kparams->src1_size             = 0;
        kparams->chunk_size            = chunk_size;
        kparams->chunk_bytes           = chunk_bytes;
        kparams->is_scalar             = is_scalar_broadcast ? 1 : 0;

        struct htp_binary_vtcm_layout L;
        htp_binary_vtcm_layout_build(&L, kparams, sess->vtcm_size);
        if (L.total_bytes == 0 || L.total_bytes > sess->vtcm_size) {
            return false;
        }

        kparams->vtcm_size = L.total_bytes;
        return true;
    }

    enum htp_binary_kernel_type kernel_type;
    size_t src1_size = 0;

    if (is_add_id) {
        kernel_type = HTP_BINARY_KERNEL_ADD_ID;
        src1_size = hex_round_up(src1->ne[1] * src1_row_size_aligned, 128);
    } else if (is_row_bcast) {
        kernel_type = HTP_BINARY_KERNEL_ROW_BCAST;
        src1_size = src1_row_size_aligned;
    } else if (is_scalar) {
        const bool is_scalar_static = (src1->ne[2] == 1 && src1->ne[3] == 1) &&
            (src1->ne[1] == 1 || src1->nb[1] == elem_size);
        if (is_scalar_static) {
            kernel_type = HTP_BINARY_KERNEL_SCALAR_DMA;
            src1_size = hex_round_up(src1->ne[1] * elem_size, 128);
        } else {
            kernel_type = HTP_BINARY_KERNEL_SCALAR;
        }
    } else if (is_same_shape) {
        kernel_type = HTP_BINARY_KERNEL_SAME_SHAPE;
    } else if (is_complex) {
        kernel_type = HTP_BINARY_KERNEL_COMPLEX;
    } else {
        kernel_type = HTP_BINARY_KERNEL_REPEAT;
    }

    kparams->kernel_type = kernel_type;
    kparams->n_threads = sess->n_threads;
    kparams->src0_row_size_aligned = src0_row_size_aligned;
    kparams->src1_row_size_aligned = src1_row_size_aligned;
    kparams->dst_row_size_aligned  = dst_row_size_aligned;
    kparams->src1_size             = src1_size;

    struct htp_binary_vtcm_layout L;
    htp_binary_vtcm_layout_build(&L, kparams, sess->vtcm_size);
    if (L.rows_per_buffer == 0 || L.total_bytes > sess->vtcm_size) {
        if (!is_add_id && is_contig && (ggml_are_same_shape(src0, src1) || is_scalar_broadcast)) {
            const uint32_t total_elems = (uint32_t) ggml_nelements(src0);
            const uint32_t n_threads = sess->n_threads;
            const uint32_t max_chunk_elems = 32768 / elem_size;
            const uint32_t min_chunk_elems = 256;
            const uint32_t target_chunk_elems = hex_round_up((total_elems + (2 * n_threads) - 1) / (2 * n_threads), 32);
            const uint32_t chunk_size = (std::min)(max_chunk_elems, (std::max)(target_chunk_elems, min_chunk_elems));
            const uint32_t chunk_bytes = hex_round_up(chunk_size * elem_size, 128);

            kparams->kernel_type           = HTP_BINARY_KERNEL_CHUNKED;
            kparams->n_threads             = n_threads;
            kparams->rows_per_buffer       = 1;
            kparams->src1_row_size_aligned = is_scalar_broadcast ? 0 : src1_row_size_aligned;
            kparams->src1_size             = 0;
            kparams->chunk_size            = chunk_size;
            kparams->chunk_bytes           = chunk_bytes;
            kparams->is_scalar             = is_scalar_broadcast ? 1 : 0;

            htp_binary_vtcm_layout_build(&L, kparams, sess->vtcm_size);
            if (L.total_bytes == 0 || L.total_bytes > sess->vtcm_size) {
                return false;
            }

            kparams->vtcm_size = L.total_bytes;
            return true;
        }
        return false;
    }

    kparams->rows_per_buffer = L.rows_per_buffer;
    kparams->vtcm_size       = L.total_bytes;

    return true;
}

static void ggml_hexagon_precompute_unary_params(
    const struct ggml_hexagon_session * sess,
    uint32_t op,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_unary_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const uint32_t src0_nrows = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const uint32_t n_threads  = (std::min)((uint32_t)sess->n_threads, src0_nrows);

    kparams->n_threads = n_threads;

    const size_t elem_size = ggml_type_size(src0->type);

    const size_t src0_data_row_size = src0->ne[0] * elem_size;
    const size_t dst_data_row_size  = dst->ne[0]  * ggml_type_size(dst->type);

    const size_t src0_row_size_aligned = hex_round_up(src0_data_row_size, 128);
    const size_t dst_row_size_aligned  = hex_round_up(dst_data_row_size,  128);

    kparams->src0_row_size_aligned = src0_row_size_aligned;
    kparams->dst_row_size_aligned  = dst_row_size_aligned;

    size_t src1_data_row_size = 0;
    size_t src1_row_size_aligned = 0;
    bool broadcast_weight = false;

    if (op == HTP_OP_RMS_NORM_MUL) {
        GGML_ASSERT(src1 != nullptr);
        src1_data_row_size = src1->ne[0] * ggml_type_size(src1->type);
        src1_row_size_aligned = hex_round_up(src1_data_row_size, 128);
        broadcast_weight = (src1->ne[1] * src1->ne[2] * src1->ne[3] == 1);
    }

    kparams->src1_row_size_aligned = src1_row_size_aligned;
    kparams->broadcast_weight      = broadcast_weight;

    struct htp_unary_vtcm_layout L;
    uint32_t col_tile = 0;
    uint32_t vtcm_row_per_thread = 0;

    htp_unary_vtcm_layout_build(&L, op, src0->ne[0], dst->ne[0],
                                op == HTP_OP_RMS_NORM_MUL ? src1->ne[0] : 0,
                                broadcast_weight, n_threads, sess->vtcm_size, elem_size,
                                &col_tile, &vtcm_row_per_thread);

    kparams->col_tile = col_tile;
    kparams->vtcm_row_per_thread = vtcm_row_per_thread;
    kparams->vtcm_size = L.total_bytes;

    kparams->vtcm_src0_size_per_thread = L.src0_bytes;
    kparams->vtcm_src1_size_per_thread = L.src1_bytes;
    kparams->vtcm_dst_size_per_thread  = L.dst_bytes;

    kparams->vtcm_src0_size = L.src0_bytes * n_threads;
    kparams->vtcm_src1_size = L.src1_bytes * n_threads;
    kparams->vtcm_dst_size  = L.dst_bytes * n_threads;

    kparams->block = col_tile ? 0 : ((L.src0_bytes / 2) / src0_row_size_aligned);

    const uint32_t tiles_per_row = col_tile > 0 ? (src0->ne[0] + col_tile - 1) / col_tile : 1;
    kparams->div_ne01  = init_fastdiv_values(src0->ne[1]);
    kparams->div_ne02  = init_fastdiv_values(src0->ne[2]);
    kparams->div_ne012 = init_fastdiv_values(src0->ne[1] * src0->ne[2]);
    kparams->div_tpr   = init_fastdiv_values(tiles_per_row);
}

static void ggml_hexagon_precompute_get_rows_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_get_rows_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const uint32_t ne00 = src0->ne[0];
    const uint32_t ne02 = src0->ne[2];
    const uint32_t ne03 = src0->ne[3];

    const uint32_t ne10 = src1->ne[0];
    const uint32_t ne11 = src1->ne[1];
    const uint32_t ne12 = src1->ne[2];
    const uint32_t nr = ne10 * ne11 * ne12;

    const ggml_tensor * src0_base = src0->view_src ? src0->view_src : src0;
    const auto * extra = src0_base->buffer && ggml_backend_buffer_is_hexagon(src0_base->buffer) ?
        (const ggml_hexagon_tensor_extra *) src0_base->extra : nullptr;
    const bool tiled = src0->type == GGML_TYPE_Q4_0 || (extra && (extra->flags & GGML_HEXAGON_TENSOR_REPACK) != 0) ||
                       sess->needs_repack.count(src0_base) || sess->needs_repack.count(src0);

    if (src0->type == dst->type) {
        kparams->kernel_type = HTP_GET_ROWS_KERNEL_SAMETYPE;
    } else if (tiled) {
        kparams->kernel_type = HTP_GET_ROWS_KERNEL_TILED;
    } else {
        kparams->kernel_type = HTP_GET_ROWS_KERNEL_FLAT;
    }

    const uint32_t chunks_per_row = 1;
    const uint32_t chunk_size = ne00;
    const uint32_t total_tasks = nr;

    kparams->n_threads = (std::min)((uint32_t)sess->n_threads, total_tasks);

    struct htp_get_rows_vtcm_layout vtcm_layout = {};
    while (kparams->n_threads > 0) {
        htp_get_rows_vtcm_layout_build(&vtcm_layout, kparams->kernel_type, src0->type, ne00, kparams->n_threads);
        if (vtcm_layout.total_bytes <= sess->vtcm_size) {
            break;
        }
        --kparams->n_threads;
    }

    if (kparams->n_threads == 0 && total_tasks > 0) {
        htp_get_rows_vtcm_layout_build(&vtcm_layout, kparams->kernel_type, src0->type, ne00, 1);
    }

    kparams->vtcm_size = (total_tasks == 0) ? 0 : vtcm_layout.total_bytes;
    kparams->tasks_per_thread = kparams->n_threads > 0 ? (total_tasks + kparams->n_threads - 1) / kparams->n_threads : 0;

    kparams->chunks_per_row = chunks_per_row;
    kparams->chunk_size = chunk_size;
    kparams->total_tasks = total_tasks;

    kparams->div_ne10 = ne10 > 0 ? init_fastdiv_values(ne10) : fastdiv_values{0, 0};
    kparams->div_ne10_ne11 = (ne10 * ne11) > 0 ? init_fastdiv_values(ne10 * ne11) : fastdiv_values{0, 0};
    kparams->div_chunks_per_row = chunks_per_row > 0 ? init_fastdiv_values(chunks_per_row) : fastdiv_values{0, 0};
    kparams->div_ne02 = ne02 > 0 ? init_fastdiv_values(ne02) : fastdiv_values{0, 0};
    kparams->div_ne03 = ne03 > 0 ? init_fastdiv_values(ne03) : fastdiv_values{0, 0};
}

static void ggml_hexagon_precompute_set_rows_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0, // values
    const struct ggml_tensor * src1, // indices
    const struct ggml_tensor * dst,  // destination
    struct htp_set_rows_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const uint32_t nr = src0->ne[1];

    kparams->n_threads = (std::min)((uint32_t)sess->n_threads, nr);
    kparams->tasks_per_thread = (nr + kparams->n_threads - 1) / kparams->n_threads;
    kparams->total_tasks = nr;

    kparams->div_ne11 = init_fastdiv_values(src1->ne[1]);
    kparams->div_ne12 = init_fastdiv_values(src1->ne[2]);
    kparams->div_tasks_per_thread = init_fastdiv_values(kparams->tasks_per_thread);
    kparams->div_ne02 = init_fastdiv_values(src0->ne[2]);

    struct htp_set_rows_vtcm_layout vtcm_layout;
    htp_set_rows_vtcm_layout_build(&vtcm_layout, dst->type, src0->ne[0], kparams->n_threads);
    kparams->vtcm_size = vtcm_layout.total_bytes;
}

static void ggml_hexagon_precompute_softmax_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_softmax_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];

    const uint32_t src0_nrows = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const uint32_t n_threads  = (std::min)((uint32_t) sess->n_threads, src0_nrows);

    float scale = 1.0f;
    float max_bias = 0.0f;
    memcpy(&scale,    &op->op_params[0], sizeof(float));
    memcpy(&max_bias, &op->op_params[1], sizeof(float));

    kparams->scale    = scale;
    kparams->max_bias = max_bias;

    const uint32_t n_head = src0->ne[2];
    const uint32_t n_head_log2 = 1u << (uint32_t) floor(log2(n_head));
    kparams->n_head      = n_head;
    kparams->n_head_log2 = n_head_log2;

    if (max_bias > 0.0f && n_head_log2 > 0) {
        kparams->m0 = powf(2.0f, -(max_bias) / n_head_log2);
        kparams->m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);
    } else {
        kparams->m0 = 1.0f;
        kparams->m1 = 1.0f;
    }

    kparams->use_src1 = (src1 != nullptr) ? 1 : 0;
    kparams->use_f16  = (src1 != nullptr && src1->type == GGML_TYPE_F16) ? 1 : 0;

    const uint32_t ne00 = src0->ne[0];
    const uint32_t ne10 = src1 ? src1->ne[0] : 1;

    struct htp_softmax_vtcm_layout layout;
    htp_softmax_vtcm_layout_build(&layout, ne00, ne10, kparams->use_src1 != 0, kparams->use_f16 != 0, n_threads);

    kparams->n_threads                 = n_threads;
    kparams->src0_nrows                = src0_nrows;
    kparams->src0_nrows_per_thread     = (src0_nrows + n_threads - 1) / n_threads;
    kparams->vtcm_size                 = (uint32_t) layout.total_bytes;
    kparams->vtcm_src0_size_per_thread = (uint32_t) layout.src0_bytes_per_thread;
    kparams->vtcm_src1_size_per_thread = (uint32_t) layout.src1_bytes_per_thread;
    kparams->vtcm_dst_size_per_thread  = (uint32_t) layout.dst_bytes_per_thread;
    kparams->src0_row_size_aligned     = (uint32_t) layout.src0_spad_half_size;
    kparams->src1_row_size_aligned     = (uint32_t) layout.src1_spad_half_size;
    kparams->dst_row_size_aligned      = (uint32_t) layout.dst_spad_half_size;
    kparams->src0_spad_half_size       = (uint32_t) layout.src0_spad_half_size;
    kparams->src1_spad_half_size       = (uint32_t) layout.src1_spad_half_size;
    kparams->dst_spad_half_size        = (uint32_t) layout.dst_spad_half_size;
    if (!kparams->use_src1) {
        kparams->kernel_id = HTP_SOFTMAX_KERNEL_NOMASK;
    } else if (kparams->use_f16) {
        kparams->kernel_id = HTP_SOFTMAX_KERNEL_MASK_F16;
    } else {
        kparams->kernel_id = HTP_SOFTMAX_KERNEL_MASK_F32;
    }

    if (src0->ne[1] > 0) kparams->div_ne01 = init_fastdiv_values(src0->ne[1]);
    if (src0->ne[2] > 0) kparams->div_ne02 = init_fastdiv_values(src0->ne[2]);
    const uint32_t ne12 = src1 ? src1->ne[2] : 1;
    const uint32_t ne13 = src1 ? src1->ne[3] : 1;
    if (ne12 > 0) kparams->div_ne12 = init_fastdiv_values(ne12);
    if (ne13 > 0) kparams->div_ne13 = init_fastdiv_values(ne13);
}

static void ggml_hexagon_precompute_rope_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_rope_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src2 = op->src[2];
    const struct ggml_tensor * dst  = op;

    const uint32_t src0_nrows = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const uint32_t n_threads  = (std::min)((uint32_t) sess->n_threads, src0_nrows);
    const uint32_t n_freq_factors = src2 ? (uint32_t) src2->ne[0] : 0;

    struct htp_rope_vtcm_layout layout;
    htp_rope_vtcm_layout_build(&layout, src0->ne[0], n_threads, n_freq_factors);

    kparams->n_threads              = n_threads;
    kparams->src0_nrows             = src0_nrows;
    kparams->src0_nrows_per_thread  = (src0_nrows + n_threads - 1) / n_threads;
    kparams->vtcm_size              = (uint32_t) layout.total_bytes;
    kparams->spad_per_thread        = (uint32_t) layout.bytes_per_thread;
    kparams->theta_cache_offset     = (uint32_t) layout.theta_cache_size_aligned;
    kparams->src0_row_size_aligned  = (uint32_t) layout.src0_row_size_aligned;
    kparams->freq_factors_offset    = (uint32_t) (layout.bytes_per_thread * n_threads);
    kparams->freq_factors_size      = (uint32_t) layout.freq_factors_size_aligned;

    if (src0_nrows > 0) {
        kparams->div_ne2_ne1 = init_fastdiv_values(dst->ne[2] * dst->ne[1]);
        kparams->div_ne1     = init_fastdiv_values(dst->ne[1]);
    }
}

static void ggml_hexagon_precompute_ssm_conv_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * dst,
    struct htp_ssm_conv_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const uint32_t d_conv  = (uint32_t) src1->ne[0];
    const uint32_t d_inner = (uint32_t) src0->ne[1];
    const uint32_t n_t     = (uint32_t) dst->ne[1];
    const uint32_t n_s     = (uint32_t) dst->ne[2];
    const uint32_t ncs     = (uint32_t) src0->ne[0];

    const uint32_t n_threads = (std::min)((uint32_t) sess->n_threads, (d_inner + 31) / 32);

    kparams->n_threads = n_threads;
    kparams->d_conv    = d_conv;
    kparams->d_inner   = d_inner;
    kparams->n_t       = n_t;
    kparams->n_s       = n_s;

    const uint32_t raw_rpt = (d_inner + n_threads - 1) / n_threads;
    const uint32_t d_inner_per_thread = hex_round_up(raw_rpt, 32);

    const uint32_t src1_raw_bytes = hex_round_up(d_inner_per_thread * d_conv * sizeof(float), 128) + 128;
    const uint32_t src1_T_bytes   = hex_round_up(d_conv * d_inner_per_thread * sizeof(float), 128);
    const uint32_t vtcm_src1_per_thread = src1_raw_bytes + src1_T_bytes;

    uint32_t vtcm_src0_per_thread = 0;
    uint32_t vtcm_dst_per_thread  = 0;

    if (n_t == 1) {
        kparams->d_inner_tile = d_inner_per_thread;

        const uint32_t src0_tile_raw_bytes = hex_round_up(d_inner_per_thread * d_conv * sizeof(float), 128);
        const uint32_t src0_T_bytes        = hex_round_up(d_conv * d_inner_per_thread * sizeof(float), 128);
        vtcm_src0_per_thread = 2 * src0_tile_raw_bytes + src0_T_bytes;

        const uint32_t dst_tile_bytes = hex_round_up(d_inner_per_thread * sizeof(float), 128);
        vtcm_dst_per_thread = 2 * dst_tile_bytes;
    } else {
        const size_t vtcm_budget = (sess->vtcm_size > 0 ? sess->vtcm_size / n_threads : (1024 * 1024));

        // the kernel double-buffers the raw src0 tile and the dst tile, and transposes
        // one 32-channel block at a time
        const uint32_t src0_block_T    = hex_round_up(ncs * 32 * sizeof(float), 128);
        const size_t   fixed_bytes     = vtcm_src1_per_thread + src0_block_T;
        const size_t   avail_for_tiles = vtcm_budget > fixed_bytes ? vtcm_budget - fixed_bytes : (128 * 1024);

        uint32_t target_max_tile = hex_round_up((d_inner_per_thread + 3) / 4, 32);
        target_max_tile = (std::max)(target_max_tile, 32u);
        target_max_tile = (std::min)(target_max_tile, 128u);

        uint32_t d_inner_tile = (uint32_t)(avail_for_tiles / (2 * (ncs + n_t) * sizeof(float)));
        d_inner_tile = (d_inner_tile / 32) * 32;
        if (d_inner_tile == 0) {
            d_inner_tile = 32;
        }
        if (d_inner_tile > target_max_tile) {
            d_inner_tile = target_max_tile;
        }
        if (d_inner_tile > d_inner_per_thread) {
            d_inner_tile = d_inner_per_thread;
        }
        kparams->d_inner_tile = d_inner_tile;

        const uint32_t src0_tile_raw = hex_round_up(d_inner_tile * ncs * sizeof(float), 128);
        vtcm_src0_per_thread = 2 * src0_tile_raw + src0_block_T;

        vtcm_dst_per_thread = 2 * hex_round_up(d_inner_tile * n_t * sizeof(float), 128);
    }

    kparams->vtcm_src0_size_per_thread = vtcm_src0_per_thread;
    kparams->vtcm_src1_size_per_thread = vtcm_src1_per_thread;
    kparams->vtcm_dst_size_per_thread  = vtcm_dst_per_thread;

    kparams->vtcm_src0_size = vtcm_src0_per_thread * n_threads;
    kparams->vtcm_src1_size = vtcm_src1_per_thread * n_threads;
    kparams->vtcm_dst_size  = vtcm_dst_per_thread  * n_threads;
    kparams->vtcm_size      = kparams->vtcm_src0_size + kparams->vtcm_src1_size + kparams->vtcm_dst_size;
}

static void ggml_hexagon_precompute_gated_delta_net_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_gdn_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * q     = op->src[0];
    const struct ggml_tensor * k     = op->src[1];
    const struct ggml_tensor * v     = op->src[2];
    const struct ggml_tensor * g     = op->src[3];
    const struct ggml_tensor * state = op->src[5];

    const uint32_t S_v      = (uint32_t) v->ne[0];
    const uint32_t H        = (uint32_t) v->ne[1];
    const uint32_t n_tokens = (uint32_t) v->ne[2];
    const uint32_t n_seqs   = (uint32_t) v->ne[3];
    const uint32_t K        = (uint32_t) ggml_get_op_params_i32(op, 0);

    const uint32_t rq3 = (uint32_t) (n_seqs / q->ne[3]);
    const uint32_t rk3 = (uint32_t) (n_seqs / k->ne[3]);
    const uint32_t total_rows = H * n_seqs;
    const uint32_t n_threads  = (std::min)((uint32_t) sess->n_threads, total_rows);

    const bool can_use_hmx = (opt_gdn_select >= 2) &&
                             (sess->n_hmx > 0) &&
                             (S_v % 64 == 0) &&
                             (n_tokens >= HTP_GDN_MIN_TOKENS) &&
                             (g->ne[0] == 1) &&
                             (K == 1);

    struct htp_gdn_hmx_vtcm_layout hmx_layout;
    struct htp_gdn_vtcm_layout hvx_layout;
    uint32_t n_heads_batch = 1;

    if (can_use_hmx && htp_gdn_hmx_solve_layout(&hmx_layout, S_v, HTP_GDN_CHUNK_SIZE, total_rows, sess->vtcm_size, n_threads, true, &n_heads_batch)) {
        kparams->kernel_type     = HTP_GDN_KERNEL_HMX_CHUNKED;
        kparams->pipeline        = hmx_layout.pipeline ? 1 : 0;
        kparams->chunk_size      = HTP_GDN_CHUNK_SIZE;
        kparams->n_chunks        = (n_tokens + HTP_GDN_CHUNK_SIZE - 1) / HTP_GDN_CHUNK_SIZE;
        kparams->n_heads_batch   = (uint16_t) n_heads_batch;
        kparams->vtcm_size       = (uint32_t) hmx_layout.total_bytes;
        kparams->state_aligned   = (uint32_t) hmx_layout.state_f32_bytes;
        kparams->vtcm_per_thread = (uint32_t) (hmx_layout.total_bytes / (n_threads > 0 ? n_threads : 1));
    } else {
        htp_gdn_vtcm_layout_build(&hvx_layout, S_v, n_threads);
        kparams->kernel_type     = HTP_GDN_KERNEL_HVX_RECURRENT;
        kparams->pipeline        = 0;
        kparams->n_heads_batch   = 1;
        kparams->state_aligned   = (uint32_t) hvx_layout.state_aligned;
        kparams->vtcm_per_thread = (uint32_t) hvx_layout.bytes_per_thread;
        kparams->vtcm_size       = (uint32_t) hvx_layout.total_bytes;
    }

    kparams->n_threads           = n_threads;
    kparams->S_v                 = S_v;
    kparams->H                   = H;
    kparams->n_tokens            = n_tokens;
    kparams->n_seqs              = n_seqs;
    kparams->K                   = K;
    kparams->total_rows          = total_rows;
    kparams->rows_per_thread     = (total_rows + kparams->n_threads - 1) / kparams->n_threads;
    kparams->kda                 = (g->ne[0] == S_v) ? 1 : 0;
    kparams->state_seq_stride    = (uint32_t) (state->nb[3] / sizeof(float));
    kparams->state_size_per_snap = S_v * S_v * H * n_seqs;
    kparams->scale               = 1.0f / sqrtf((float) S_v);

    if (H > 0)                  kparams->div_H         = init_fastdiv_values(H);
    if (q->ne[1] > 0)           kparams->div_q1        = init_fastdiv_values((uint32_t) q->ne[1]);
    if (k->ne[1] > 0)           kparams->div_k1        = init_fastdiv_values((uint32_t) k->ne[1]);
    if (rq3 > 0)                kparams->div_rq3       = init_fastdiv_values(rq3);
    if (rk3 > 0)                kparams->div_rk3       = init_fastdiv_values(rk3);
    if (kparams->n_threads > 0) kparams->div_n_threads = init_fastdiv_values(kparams->n_threads);
}

static void ggml_hexagon_precompute_sort_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    bool is_top_k,
    struct htp_sort_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    const uint32_t total_rows = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const uint32_t ne00       = src0->ne[0];
    const uint32_t k          = dst->ne[0];

    int32_t order = GGML_SORT_ORDER_DESC;
    if (!is_top_k) {
        order = ((const int32_t *) op->op_params)[0];
    }

    const uint32_t n_threads_max = sess->n_threads > 0 ? sess->n_threads : 4;
    const size_t vtcm_budget = sess->vtcm_size > 0 ? sess->vtcm_size : (8 * 1024 * 1024);

    struct htp_sort_vtcm_layout layout;
    bool ok = htp_sort_solve_layout(&layout, ne00, total_rows, k, n_threads_max, vtcm_budget, is_top_k);
    GGML_ASSERT(ok);

    kparams->n_threads         = (int32_t) layout.n_threads;
    kparams->total_rows        = (int32_t) total_rows;
    kparams->row_start         = 0;
    kparams->row_end           = (int32_t) total_rows;
    kparams->ne00              = (int32_t) ne00;
    kparams->k                 = (int32_t) k;
    kparams->order             = order;
    kparams->is_top_k          = is_top_k ? 1 : 0;
    kparams->use_dma           = 1;
    kparams->chunk_elems       = (int32_t) layout.chunk_elems;
    kparams->n_chunks          = (int32_t) layout.n_chunks;
    kparams->vtcm_size         = (int32_t) layout.total_bytes;
    kparams->phase1_slot_size  = (int32_t) layout.phase1_slot_size;
    kparams->merge_values_off  = (int32_t) layout.merge_values_off;
    kparams->merge_indices_off = (int32_t) layout.merge_indices_off;
    kparams->merge_elems       = (int32_t) layout.merge_elems;
    kparams->n_slots           = (int32_t) layout.n_slots;
}

static void ggml_hexagon_pool_interior_range(
    uint32_t src_x, uint32_t dst_x, uint32_t kernel_x, uint32_t stride_x, int32_t pad_x,
    uint32_t * ox_lo, uint32_t * ox_hi) {
    const uint32_t lo_raw = ((uint32_t) pad_x + stride_x - 1) / stride_x;
    *ox_lo = (lo_raw < dst_x) ? lo_raw : dst_x;

    const int32_t numer_hi = (int32_t) src_x - (int32_t) kernel_x + pad_x;
    if (numer_hi < 0) {
        *ox_hi = 0;
    } else {
        const uint32_t hi_raw = (uint32_t) numer_hi / stride_x + 1;
        *ox_hi = (hi_raw < dst_x) ? hi_raw : dst_x;
    }
    if (*ox_hi < *ox_lo) {
        *ox_hi = *ox_lo;
    }
}

static bool ggml_hexagon_pool_shape_fits(
    const struct ggml_tensor * src0,
    const struct ggml_tensor * dst
) {
    return ggml_nbytes(src0) <= UINT32_MAX - 256 && ggml_nbytes(dst) <= UINT32_MAX - 256;
}

static void ggml_hexagon_precompute_pool_2d_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * dst,
    struct htp_pool_2d_kernel_params * kparams,
    bool is_pool_1d
) {
    memset(kparams, 0, sizeof(*kparams));

    const uint32_t src_x = (uint32_t) src0->ne[0];
    const uint32_t src_y = is_pool_1d ? 1 : (uint32_t) src0->ne[1];
    const uint32_t dst_x = (uint32_t) dst->ne[0];
    const uint32_t dst_y = is_pool_1d ? 1 : (uint32_t) dst->ne[1];
    const uint32_t src_plane_bytes = src_x * src_y * sizeof(float);
    const uint32_t dst_plane_bytes = dst_x * dst_y * sizeof(float);
    const uint32_t planes = (uint32_t) (is_pool_1d
        ? (uint64_t) src0->ne[1] * (uint64_t) src0->ne[2] * (uint64_t) src0->ne[3]
        : (uint64_t) src0->ne[2] * (uint64_t) src0->ne[3]);
    const uint32_t n_threads = (std::min)((uint32_t) sess->n_threads, planes > 0 ? planes : 1);

    struct htp_pool_vtcm_layout layout;
    const bool ok = htp_pool_solve_layout(&layout, src_x, src_y, dst_x, dst_y, n_threads, sess->vtcm_size);
    GGML_ASSERT(ok);

    kparams->src_x = src_x;
    kparams->src_y = src_y;
    kparams->dst_x = dst_x;
    kparams->dst_y = dst_y;
    kparams->kernel_x = (uint32_t) ggml_get_op_params_i32(dst, 1);
    kparams->kernel_y = is_pool_1d ? 1 : (uint32_t) ggml_get_op_params_i32(dst, 2);
    kparams->stride_x = (uint32_t) ggml_get_op_params_i32(dst, is_pool_1d ? 2 : 3);
    kparams->stride_y = is_pool_1d ? 1 : (uint32_t) ggml_get_op_params_i32(dst, 4);
    kparams->pad_x = ggml_get_op_params_i32(dst, is_pool_1d ? 3 : 5);
    kparams->pad_y = is_pool_1d ? 0 : ggml_get_op_params_i32(dst, 6);
    kparams->src_plane_bytes = src_plane_bytes;
    kparams->dst_plane_bytes = dst_plane_bytes;
    kparams->src_plane_bytes_aligned = (uint32_t) layout.src_spad_half_size;
    kparams->dst_plane_bytes_aligned = (uint32_t) layout.dst_spad_half_size;
    kparams->n_threads = n_threads;
    kparams->planes = planes;
    kparams->pool_op = (uint32_t) ggml_get_op_params_i32(dst, 0);
    // Fast HVX path requires exact tiling and a supported kernel width.
    kparams->fast_path = (kparams->pad_x == 0 && kparams->pad_y == 0 &&
                           kparams->stride_x == kparams->kernel_x && kparams->stride_y == kparams->kernel_y &&
                           (kparams->kernel_x == 1 || kparams->kernel_x == 2)) ? 1 : 0;
    kparams->global_path = (kparams->pad_x == 0 && kparams->pad_y == 0 &&
                            kparams->stride_x == kparams->kernel_x &&
                            kparams->stride_y == kparams->kernel_y &&
                            kparams->kernel_x == kparams->src_x &&
                            kparams->kernel_y == kparams->src_y &&
                            kparams->dst_x == 1 && kparams->dst_y == 1) ? 1 : 0;
    kparams->block_path = (kparams->pad_x == 0 && kparams->pad_y == 0 &&
                           kparams->kernel_y == 1 && kparams->stride_y == 1 &&
                           kparams->stride_x == kparams->kernel_x &&
                           kparams->kernel_x >= 32) ? 1 : 0;
    kparams->avg_divide_count = (is_pool_1d && kparams->pool_op == GGML_OP_POOL_AVG) ? 1 : 0;
    ggml_hexagon_pool_interior_range(kparams->src_x, kparams->dst_x, kparams->kernel_x,
                                     kparams->stride_x, kparams->pad_x,
                                     &kparams->ox_lo, &kparams->ox_hi);

    const bool narrow_ok = (uint64_t) kparams->dst_x * kparams->kernel_x <= 32;
    kparams->narrow_path = (kparams->fast_path && narrow_ok) ? 1 : 0;
    kparams->inv_kernel_area = 1.0f / (float) (kparams->kernel_x * kparams->kernel_y);
}

static bool ggml_hexagon_precompute_concat_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_concat_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));
    kparams->kernel_type = HTP_CONCAT_KERNEL_UNSUPPORTED;

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    if (!src0 || !src1 || !dst) {
        return false;
    }

    int dim = ((const int32_t *) op->op_params)[0];
    if (dim < 0 || dim >= GGML_MAX_DIMS) {
        return false;
    }
    kparams->dim = dim;

    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_I32) {
        return false;
    }
    if (src0->type != dst->type || src1->type != dst->type) {
        return false;
    }

    const uint32_t type_size = ggml_type_size(dst->type);

    for (int d = 0; d < GGML_MAX_DIMS; d++) {
        const int64_t ne_d = (d == dim) ? src0->ne[d] + src1->ne[d] : src0->ne[d];
        if (dst->ne[d] != ne_d || (d != dim && src1->ne[d] != dst->ne[d])) {
            return false;
        }
    }

    const bool dma_strides_ok = (src0->nb[0] == type_size && src1->nb[0] == type_size && dst->nb[0] == type_size);

    if (dma_strides_ok) {
        kparams->kernel_type = HTP_CONCAT_KERNEL_REGULAR;
        kparams->n_threads   = 1;
        return true;
    }

    const bool is_src1_transposed = (src1->nb[0] > src1->nb[1]);
    const bool is_src0_transposed = (src0->nb[0] > src0->nb[1]);
    const bool transposed_rows_ok = (src0->nb[0] == type_size && src1->nb[1] == type_size && dst->nb[0] == type_size);

    if (dim == 0 && is_src1_transposed && !is_src0_transposed && transposed_rows_ok &&
        (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16)) {

        const uint32_t n_threads = sess->n_threads > 0 ? (uint32_t) sess->n_threads : 8;
        struct htp_concat_transposed_vtcm_layout layout;
        htp_concat_transposed_vtcm_layout_build(&layout, (uint32_t) src0->ne[0], (uint32_t) src1->ne[0], type_size, n_threads);

        if (sess->vtcm_size > 0 && layout.total_bytes > sess->vtcm_size) {
            return false;
        }

        kparams->kernel_type           = HTP_CONCAT_KERNEL_TRANSPOSED;
        kparams->n_threads             = n_threads;
        kparams->vtcm_size             = layout.total_bytes;
        kparams->spad0_size_per_thread = layout.src0_spad_size_per_thread;
        kparams->spad1_size_per_thread = layout.src1_spad_size_per_thread;
        return true;
    }

    return false;
}

static bool ggml_hexagon_precompute_cpy_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * op,
    struct htp_copy_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));
    kparams->kernel_type = HTP_COPY_KERNEL_UNSUPPORTED;

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    if (!src0 || !dst) {
        return false;
    }

    if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_I32) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_I32) {
        return false;
    }

    const int64_t nelem_src = ggml_nelements(src0);
    const int64_t nelem_dst = ggml_nelements(dst);
    if (nelem_src != nelem_dst || nelem_src < 0) {
        return false;
    }

    const uint32_t src_type_size = ggml_type_size(src0->type);
    const uint32_t dst_type_size = ggml_type_size(dst->type);

    kparams->src0_type_size = (uint8_t) src_type_size;
    kparams->dst_type_size  = (uint8_t) dst_type_size;
    kparams->total_elems    = (uint32_t) nelem_src;

    if (nelem_src == 0) {
        kparams->kernel_type = HTP_COPY_KERNEL_1D_CONTIG;
        return true;
    }

    if (nelem_src == 1) {
        if (src0->type == dst->type) {
            kparams->kernel_type = HTP_COPY_KERNEL_SCALAR;
            return true;
        }
        if ((src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_I32) ||
            (src0->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_F32) ||
            (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16) ||
            (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F32)) {
            kparams->kernel_type = HTP_COPY_KERNEL_SCALAR;
            return true;
        }
        return false;
    }

    const bool sametype = (src0->type == dst->type);

    bool same_extents = true;
    for (int d = 0; d < GGML_MAX_DIMS; d++) {
        if (src0->ne[d] != dst->ne[d]) {
            same_extents = false;
            break;
        }
    }

    const bool transposed = (src0->nb[0] > src0->nb[1])    || (dst->nb[0] > dst->nb[1]) ||
                            (src0->nb[0] != src_type_size) || (dst->nb[0] != dst_type_size) ||
                            (src0->nb[1] < (size_t) src0->ne[0] * src_type_size) || (dst->nb[1] < (size_t) dst->ne[0] * dst_type_size);
    const bool sameshape  = same_extents && !transposed;

    const bool src_is_contiguous = ggml_is_contiguous(src0);
    const bool dst_is_contiguous = ggml_is_contiguous(dst);

    if (sametype) {
        if (src_is_contiguous && dst_is_contiguous) {
            kparams->kernel_type = HTP_COPY_KERNEL_1D_CONTIG;
            return true;
        }

        if (sameshape) {
            kparams->kernel_type = HTP_COPY_KERNEL_SAMESHAPE_SAMETYPE;
            kparams->total_rows  = (uint32_t) (src0->ne[1] * src0->ne[2] * src0->ne[3]);
            return true;
        }

        kparams->kernel_type = HTP_COPY_KERNEL_RESHAPE;
        kparams->n_threads   = sess->n_threads > 0 ? (uint8_t) sess->n_threads : 4;
        kparams->u.reshape.div_ne0            = init_fastdiv_values((uint32_t) dst->ne[0]);
        kparams->u.reshape.div_ne1_ne0        = init_fastdiv_values((uint32_t) (dst->ne[1] * dst->ne[0]));
        kparams->u.reshape.div_ne2_ne1_ne0    = init_fastdiv_values((uint32_t) (dst->ne[2] * dst->ne[1] * dst->ne[0]));
        kparams->u.reshape.div_ne00           = init_fastdiv_values((uint32_t) src0->ne[0]);
        kparams->u.reshape.div_ne01_ne00      = init_fastdiv_values((uint32_t) (src0->ne[1] * src0->ne[0]));
        kparams->u.reshape.div_ne02_ne01_ne00 = init_fastdiv_values((uint32_t) (src0->ne[2] * src0->ne[1] * src0->ne[0]));
        return true;
    }

    if (!sameshape) {
        return false;
    }

    const bool valid_conversion = (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F16) ||
                                  (src0->type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F32) ||
                                  (src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_I32) ||
                                  (src0->type == GGML_TYPE_I32 && dst->type == GGML_TYPE_F32);
    if (!valid_conversion) {
        return false;
    }

    const uint32_t n_threads = sess->n_threads > 0 ? (uint32_t) sess->n_threads : 4;
    struct htp_copy_convert_vtcm_layout layout;
    htp_copy_convert_vtcm_layout_build(&layout, (uint32_t) src0->ne[0], src_type_size, dst_type_size, n_threads);

    if (sess->vtcm_size > 0 && layout.total_bytes > sess->vtcm_size) {
        return false;
    }

    kparams->kernel_type             = HTP_COPY_KERNEL_SAMESHAPE_CONVERT;
    kparams->total_rows              = (uint32_t) (src0->ne[1] * src0->ne[2] * src0->ne[3]);
    kparams->n_threads               = (uint8_t) n_threads;
    kparams->vtcm_size               = layout.total_bytes;
    kparams->u.convert.src0_buf_size = layout.src0_buf_size;
    kparams->u.convert.dst_buf_size  = layout.dst_buf_size;
    kparams->u.convert.spad0_size_per_thread = layout.spad0_size_per_thread;
    kparams->u.convert.spad1_size_per_thread = layout.spad1_size_per_thread;
    kparams->u.convert.div_ne01      = init_fastdiv_values((uint32_t) src0->ne[1]);
    kparams->u.convert.div_ne02_ne01 = init_fastdiv_values((uint32_t) (src0->ne[2] * src0->ne[1]));

    return true;
}

static void ggml_hexagon_precompute_fused_mmnx_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0, // W0
    const struct ggml_tensor * act,  // x
    int32_t n_weights,
    struct htp_mm_kernel_params * kparams
) {
    memset(kparams, 0, sizeof(*kparams));
    kparams->n_threads = sess->n_threads;

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];
    const int ne02 = src0->ne[2];
    const int ne03 = src0->ne[3];

    const int ne10 = act->ne[0];
    const int ne11 = act->ne[1];
    const int ne12 = act->ne[2];
    const int ne13 = act->ne[3];

    const int wtype = src0->type;
    const bool is_repack = ggml_hexagon_is_repack_type((ggml_type) wtype);
    const int ne00_padded = is_repack ? hex_round_up(ne00, 32) : ne00;
    const int ne01_padded = is_repack ? hex_round_up(ne01, 32) : ne01;
    const int ne11_padded = hex_round_up(ne11, 32);
    const int ne01_tiled  = hex_round_up(ne01_padded, 32);

    const size_t vtcm_budget = sess->md_mm_vtcm ? sess->md_mm_vtcm : sess->vtcm_size;   // (DECKP)
    const bool is_batched = (ne02 * ne03 > 1 || ne12 * ne13 > 1);

    bool hmx_enabled = (sess->n_hmx > 0) && (opt_mm_select >= 2);
    if (hmx_enabled && ggml_hexagon_matmul_is_hmx_eligible(src0, act, nullptr, ne01_padded, false, is_batched)) {
        if (ggml_hexagon_precompute_hmx_mm_params(sess, src0, act, nullptr, wtype, ne00_padded, ne01_tiled, ne02, ne11, ne12, ne11_padded, false, is_batched, 0, vtcm_budget, kparams)) {
            kparams->n_weights = n_weights;
            goto finalize;
        }
    }

    if (!is_repack) {
        kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
        return;
    }

    {
        const int act_nrows = ne11 * ne12 * ne13;
        const size_t act_row_size = htp_mm_weight_has_offset(wtype) ? htp_mm_q8_1_tiled_row_size(ne10) : htp_mm_q8_0_tiled_row_size(ne10);
        const size_t src0_row_size = src0->nb[1];

        uint32_t best_n_prefetch = 16;

        if (is_repack) {
            const uint32_t max_prefetch = (act_nrows > HTP_MM_HMX_MIN_NROWS) ? 2 : 16;
            best_n_prefetch = 2;
            for (uint32_t d = max_prefetch; d >= 2; d /= 2) {
                struct htp_mm_hvx_vtcm_layout L;
                htp_mm_hvx_vtcm_layout_build(
                    &L, HTP_MM_KERNEL_HVX_QUANT_ROW, wtype, ne10, act_nrows, sess->n_threads,
                    0, src0_row_size, act_row_size, 0, d, false, true
                );
                if (L.total_bytes <= sess->vtcm_size) {
                    best_n_prefetch = d;
                    break;
                }
            }
        }

        struct htp_mm_hvx_vtcm_layout L;
        bool try_tiled = (opt_mm_select >= 1);

        // Test tiled first
        htp_mm_hvx_vtcm_layout_build(
            &L, HTP_MM_KERNEL_HVX_QUANT_ROW, wtype, ne10, act_nrows, sess->n_threads,
            0, src0_row_size, act_row_size, 0, best_n_prefetch, false, true
        );

        if (try_tiled && L.total_bytes <= sess->vtcm_size) {
            kparams->kernel_type    = HTP_MM_KERNEL_HVX_QUANT_ROW;
            kparams->act_row_size   = act_row_size;
            kparams->vtcm_src0_size = L.src0_bytes;
            kparams->vtcm_act_size  = L.act_bytes;
            kparams->vtcm_bias_size = 0;
            kparams->vtcm_dst_size  = L.dst_bytes;
            kparams->vtcm_size      = L.total_bytes;
            kparams->n_prefetch     = best_n_prefetch;
            kparams->n_weights      = n_weights;
        } else {
            kparams->kernel_type = HTP_MM_KERNEL_UNSUPPORTED;
            return;
        }
    }

finalize:
    kparams->div_ne12_ne1 = init_fastdiv_values(ne12 * ne11);
    kparams->div_ne1      = init_fastdiv_values(ne11);
    kparams->div_r2       = init_fastdiv_values(ne02 > 0 ? ne12 / ne02 : 1);
    kparams->div_r3       = init_fastdiv_values(ne03 > 0 ? ne13 / ne03 : 1);
    kparams->div_ne12     = init_fastdiv_values(ne12);
}

static void ggml_hexagon_precompute_fused_mmidnx_params(
    const struct ggml_hexagon_session * sess,
    const struct ggml_tensor * src0, // W0
    const struct ggml_tensor * act,  // x
    const struct ggml_tensor * dst,  // dst0
    int32_t n_weights,
    struct htp_mm_kernel_params * kparams
) {
    ggml_hexagon_precompute_matmul_params_impl(sess, src0, act, dst, 0, 0, kparams);
    kparams->n_weights = n_weights;
}

static bool ggml_hexagon_tensor_is_host(const struct ggml_hexagon_session * sess, const struct ggml_tensor * t) {
    return t && t->buffer && ggml_backend_buft_is_host(t->buffer->buft);
    GGML_UNUSED(sess);
}

static bool ggml_hexagon_tensor_is_non_host(const struct ggml_hexagon_session * sess, const struct ggml_tensor * t) {
    return t && t->buffer && !ggml_backend_buft_is_host(t->buffer->buft);
    GGML_UNUSED(sess);
}

static bool ggml_hexagon_supported_mul_mat(const struct ggml_hexagon_session * sess, const struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    if (dst->type != GGML_TYPE_F32) {
        return false;
    }

    if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) {
        return false;
    }

    switch (src0->type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q2_K:
            if (!ggml_is_contiguous(src0) || ggml_is_permuted(src0)) {
                return false;
            }

            if (src0->ne[0] % ((src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q4_K ||
                                src0->type == GGML_TYPE_Q3_K || src0->type == GGML_TYPE_Q2_K) ? QK_K : 32)) {
                return false;
            }

            if (src1->ne[2] < src0->ne[2] || src1->ne[3] < src0->ne[3]) {
                return false;
            }
            if (src1->ne[2] % src0->ne[2] != 0 || src1->ne[3] % src0->ne[3] != 0) {
                return false;
            }

            if (!src0->buffer) {
                sess->needs_repack.insert(src0);
            }
            break;

        case GGML_TYPE_F16:
            if (src0->nb[1] < src0->nb[0]) {
                return false;
            }
            if (src1->ne[2] < src0->ne[2] || src1->ne[3] < src0->ne[3]) {
                return false;
            }
            if (src1->ne[2] % src0->ne[2] != 0 || src1->ne[3] % src0->ne[3] != 0) {
                return false;
            }
            break;

        case GGML_TYPE_F32:
            if (src1->type != GGML_TYPE_F32) {
                return false;
            }
            if (src0->nb[1] < src0->nb[0]) {
                return false;
            }
            if (src1->ne[2] < src0->ne[2] || src1->ne[3] < src0->ne[3]) {
                return false;
            }
            if (src1->ne[2] % src0->ne[2] != 0 || src1->ne[3] % src0->ne[3] != 0) {
                return false;
            }
            break;

        default:
            return false;
    }

    struct htp_mm_kernel_params kparams;
    ggml_hexagon_precompute_matmul_params(sess, src0, src1, dst, &kparams);
    if (kparams.kernel_type == HTP_MM_KERNEL_UNSUPPORTED || (size_t) kparams.vtcm_size > sess->vtcm_size) {
        HEX_VERBOSE("ggml-hex: %s supported MUL_MAT VTCM size needed (%d) > budget (%zu)\n", sess->c_name(), kparams.vtcm_size, sess->vtcm_size);
        return false;
    }

    return true;
}

static bool ggml_hexagon_supported_mul_mat_id(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * src2 = op->src[2];
    const struct ggml_tensor * dst  = op;

    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || src2->type != GGML_TYPE_I32) {
        return false;
    }

    if (ggml_get_op_params_i32(op, 3) == GGML_PREC_F32) {
        return false;
    }

    switch (src0->type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q2_K:
            if (!ggml_is_contiguous(src0) || ggml_is_permuted(src0)) {
                return false;
            }

            if (src0->ne[0] % ((src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q4_K ||
                                src0->type == GGML_TYPE_Q3_K || src0->type == GGML_TYPE_Q2_K) ? QK_K : 32)) {
                return false;
            }

            if (!src0->buffer) {
                sess->needs_repack.insert(src0);
            }
            break;

        default:
            return false;
    }

    struct htp_mm_kernel_params kparams;
    ggml_hexagon_precompute_matmul_params(sess, src0, src1, dst, &kparams);
    if (kparams.kernel_type == HTP_MM_KERNEL_UNSUPPORTED || (size_t) kparams.vtcm_size > sess->vtcm_size) {
        HEX_VERBOSE("ggml-hex: %s supported MUL_MAT_ID VTCM size needed (%d) > budget (%zu)\n", sess->c_name(), kparams.vtcm_size, sess->vtcm_size);
        return false;
    }

    return true;
}

static bool ggml_hexagon_supported_binary(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    if (src0->type == GGML_TYPE_F32) {
        if (src1->type != GGML_TYPE_F32) {
            return false;
        }
        if (dst->type != GGML_TYPE_F32) {
            return false;
        }
    }
    else if (src0->type == GGML_TYPE_F16) {
        if (src1->type != GGML_TYPE_F16) {
            return false;
        }
        if (dst->type != GGML_TYPE_F16) {
            return false;
        }
    }
    else {
        return false;
    }

    if (ggml_is_permuted(src0) || ggml_is_permuted(dst)) {
        return false;
    }
    if (!ggml_are_same_shape(src0, dst)) {
        return false;
    }
    if (!ggml_can_repeat(src1, src0) || ggml_is_permuted(src1)) {
        return false;
    }

    struct htp_binary_kernel_params kparams;
    return ggml_hexagon_precompute_binary_params(sess, op_remap_to_htp(op), src0, src1, dst, &kparams);
}

static bool ggml_hexagon_supported_add_id(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * src2 = op->src[2];
    const struct ggml_tensor * dst  = op;

    if (!src2) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || src2->type != GGML_TYPE_I32) {
        return false;
    }
    if (!ggml_are_same_shape(src0, dst)) {
        return false;
    }
    if (src1->ne[0] != src0->ne[0] || src1->ne[2] != 1 || src1->ne[3] != 1) {
        return false;
    }
    if (src2->ne[0] != src0->ne[1] || src2->ne[1] != src0->ne[2]) {
        return false;
    }
    if (src0->nb[0] != sizeof(float) || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) || src2->nb[0] != sizeof(int32_t)) {
        return false;
    }

    // REVISIT: add support for non-contiguous tensors
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }

    struct htp_binary_kernel_params kparams;
    return ggml_hexagon_precompute_binary_params(sess, HTP_OP_ADD_ID, src0, src1, dst, &kparams);
}

static bool ggml_hexagon_supported_unary(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) {
        return false;
    }
    if (dst->type != src0->type) {
        return false;
    }
    if (!ggml_is_contiguous_rows(src0)) {
        return false;
    }

    // F16 device kernels only cover this explicit whitelist (must stay in sync with
    // the is_f16 whitelist in execute_op_unary(), unary-ops.c).
    if (src0->type == GGML_TYPE_F16) {
        switch (op->op) {
            case GGML_OP_NORM:
            case GGML_OP_RMS_NORM:
            case GGML_OP_L2_NORM:
            case GGML_OP_SCALE:
            case GGML_OP_CLAMP:
            case GGML_OP_SQR:
            case GGML_OP_SQRT:
            case GGML_OP_LOG:
                break;
            case GGML_OP_UNARY:
                if (ggml_get_unary_op(op) != GGML_UNARY_OP_ABS &&
                    ggml_get_unary_op(op) != GGML_UNARY_OP_STEP) {
                    return false;
                }
                break;
            default:
                return false;
        }
    }

    if (!ggml_are_same_shape(src0, dst)) {
        return false;
    }

    // dst must be contiguous; src0 may be non-contiguous
    if (!ggml_is_contiguous(dst)) {
        return false;
    }

    return true;

    GGML_UNUSED(sess);
}

static bool ggml_hexagon_supported_sum(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32) {
        return false;
    }

    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst)) {
        return false;
    }

    return true;

    GGML_UNUSED(sess);
}

static bool ggml_hexagon_supported_sum_rows(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32) {
        return false;
    }

    // TODO: add support for non-contigiuos tensors
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst)) {
        return false;
    }

    return true;

    GGML_UNUSED(sess);
}

static bool ggml_hexagon_supported_argmax(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32) {
        return false;
    }
    if (dst->type != GGML_TYPE_I32) {
        return false;
    }

    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst)) {
        return false;
    }

    return true;

    GGML_UNUSED(sess);
}

static bool ggml_hexagon_supported_pool_2d(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const int32_t * params = op->op_params;

    if (params[0] != GGML_OP_POOL_AVG && params[0] != GGML_OP_POOL_MAX) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(op)) {
        return false;
    }
    if (!ggml_hexagon_pool_shape_fits(src0, op)) {
        return false;
    }

    const int32_t kernel_x = params[1];
    const int32_t kernel_y = params[2];
    const int32_t stride_x = params[3];
    const int32_t stride_y = params[4];
    const int32_t pad_x    = params[5];
    const int32_t pad_y    = params[6];

    // Keep invalid parameters on CPU, avoiding unsafe unsigned values in HTP.
    if (kernel_x <= 0 || kernel_y <= 0 || stride_x <= 0 || stride_y <= 0 ||
        pad_x < 0 || pad_y < 0) {
        return false;
    }

    const uint32_t planes = (uint32_t) (src0->ne[2] * src0->ne[3]);
    const uint32_t n_threads = (std::min)((uint32_t) sess->n_threads, planes > 0 ? planes : 1);

    struct htp_pool_vtcm_layout layout;
    return htp_pool_solve_layout(&layout, (uint32_t) src0->ne[0], (uint32_t) src0->ne[1],
                                 (uint32_t) op->ne[0], (uint32_t) op->ne[1],
                                 n_threads, sess->vtcm_size);
}

static bool ggml_hexagon_supported_pool_1d(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const int32_t * params = op->op_params;

    if (params[0] != GGML_OP_POOL_AVG && params[0] != GGML_OP_POOL_MAX) {
        return false;
    }
    if (src0->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(op)) {
        return false;
    }
    if (!ggml_hexagon_pool_shape_fits(src0, op)) {
        return false;
    }

    const int32_t kernel = params[1];
    const int32_t stride = params[2];
    const int32_t pad    = params[3];
    if (kernel <= 0 || stride <= 0 || pad < 0) {
        return false;
    }

    const uint32_t planes = (uint32_t) (src0->ne[1] * src0->ne[2] * src0->ne[3]);
    const uint32_t n_threads = (std::min)((uint32_t) sess->n_threads, planes > 0 ? planes : 1);

    struct htp_pool_vtcm_layout layout;
    return htp_pool_solve_layout(&layout, (uint32_t) src0->ne[0], 1, (uint32_t) op->ne[0], 1, n_threads, sess->vtcm_size);
}

static bool ggml_hexagon_supported_activations(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) {
        return false;
    }
    if (dst->type != src0->type) {
        return false;
    }

    if (!ggml_is_contiguous_1(src0)) {
        return false;
    }
    if (!ggml_is_contiguous(dst)) {
        return false;
    }

    if (src1) {
        if (src1->type != src0->type) {
            return false;
        }
        if (!ggml_are_same_shape(src0, src1)) {
            return false;
        }
        if (!ggml_is_contiguous_1(src1)) {
            return false;
        }
    }

    return true;

    GGML_UNUSED(sess);
}

static bool ggml_hexagon_supported_softmax(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * src2 = op->src[2];
    const struct ggml_tensor * dst  = op;

    if (src2) {
        return false;  // FIXME: add support for sinks
    }

    if (src0->type != GGML_TYPE_F32) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32) {
        return false;
    }

    if (src0->ne[2] > 512) {
        return false;
    }

    if (src1) {
        if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) {
            return false;
        }
        if (src0->ne[0] != src1->ne[0]) {
            return false;
        }
        if (src1->ne[1] < src0->ne[1]) {
            return false;
        }
        if (src0->ne[2] % src1->ne[2] != 0) {
            return false;
        }
        if (src0->ne[3] % src1->ne[3] != 0) {
            return false;
        }
    }

    if (src1) {
        if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
            return false;
        }
    } else {
        if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst)) {
            return false;
        }
    }

    // Reject non-HVX-aligned sizes when ne[0] > HVX_F32_LANES
    // The HVX softmax implementation has issues with tail handling for larger non-aligned sizes
    // Small sizes (ne[0] <= 32) work correctly with tail-only processing
    const int64_t ne0 = src0->ne[0];
    if (ne0 > 32 && (ne0 & (32 - 1)) != 0) {
        return false;
    }

    // HVX vector size constraints for softmax
    #define SOFTMAX_MAX_ROW_SIZE 131072  // 128K elements max for numerical precision

    // Reject very large row sizes to avoid numerical precision issues
    // Softmax accumulation over many elements can lead to precision loss
    if (ne0 > SOFTMAX_MAX_ROW_SIZE) {
        return false;
    }

    const uint32_t src0_nrows = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const uint32_t n_threads  = (std::min)((uint32_t) sess->n_threads, src0_nrows);
    struct htp_softmax_vtcm_layout layout;
    htp_softmax_vtcm_layout_build(&layout, src0->ne[0], src1 ? src1->ne[0] : 1, src1 != nullptr, src1 && src1->type == GGML_TYPE_F16, n_threads);
    if (layout.total_bytes > sess->vtcm_size) {
        return false;
    }

    return true;

    GGML_UNUSED(sess);
}

static bool ggml_hexagon_supported_set_rows(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0]; // values
    const struct ggml_tensor * src1 = op->src[1]; // indices
    const struct ggml_tensor * dst  = op->src[2] ? op->src[2] : op;

    if (dst->type == GGML_TYPE_Q8_0 && src0->ne[0] < 32) {
        return false;
    }

    if (src0->type != GGML_TYPE_F32) {
        return false;
    }

    if (src1->type != GGML_TYPE_I32 && src1->type != GGML_TYPE_I64) {
        return false;
    }

    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_Q8_0) {
        return false;
    }

    return true;

    GGML_UNUSED(sess);
}

static bool ggml_hexagon_supported_get_rows(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0]; // values
    const struct ggml_tensor * src1 = op->src[1]; // indices
    const struct ggml_tensor * dst  = op;

    if ((src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K) && src0->view_src) {
        return false;
    }

    const ggml_tensor * src0_base = src0->view_src ? src0->view_src : src0;
    bool is_repacked = false;
    if (src0_base->buffer && ggml_backend_buffer_is_hexagon(src0_base->buffer) && src0_base->extra) {
        const auto * extra = (const ggml_hexagon_tensor_extra *) src0_base->extra;
        is_repacked = (extra->flags & GGML_HEXAGON_TENSOR_REPACK) != 0;
        if (is_repacked && src0->type != GGML_TYPE_Q4_0 && src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q6_K && src0->type != GGML_TYPE_Q8_0) {
            return false;
        }
    }
    is_repacked = is_repacked || sess->needs_repack.count(src0_base) || sess->needs_repack.count(src0);

    // View offsets use the raw quantized layout and cannot address a tiled allocation.
    if (src0->view_src && is_repacked) {
        return false;
    }

    if ((src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K) && src0->buffer && ggml_backend_buffer_get_size(src0->buffer) != 0 && !is_repacked) {
        return false;
    }

    if (src0->type != dst->type && src0->ne[0] < 32) {
        return false;
    }

    if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16 &&
        src0->type != GGML_TYPE_Q4_0 && src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q6_K && src0->type != GGML_TYPE_Q8_0 && src0->type != GGML_TYPE_I32) {
        return false;
    }

    if ((src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K) && (!ggml_is_contiguous(src0) || ggml_is_permuted(src0) || src0->ne[0] % QK_K)) {
        return false;
    }

    if (src1->type != GGML_TYPE_I32 && src1->type != GGML_TYPE_I64) {
        return false;
    }

    if (src0->type == dst->type) {
        if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_I32 && src0->type != GGML_TYPE_F16) {
            return false;
        }
    } else if (src0->type == GGML_TYPE_I32) {
        return false;
    } else if (dst->type != GGML_TYPE_F32) {
        return false;
    }

    // Empty recurrent-state gathers are skipped at execution; do not split the graph for them.
    if (ggml_is_empty(op)) {
        return true;
    }

    struct htp_get_rows_kernel_params kparams;
    ggml_hexagon_precompute_get_rows_params(sess, src0, src1, dst, &kparams);
    if (kparams.n_threads == 0 || (size_t) kparams.vtcm_size > sess->vtcm_size) {
        return false;
    }

    // Tiled quantized weights have no raw fallback. Mark only accepted tensors for repacking.
    if ((src0->type == GGML_TYPE_Q4_0 || src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q6_K) && !src0->buffer) {
        sess->needs_repack.insert(src0);
    }

    return true;

    GGML_UNUSED(sess);
}

static bool ggml_hexagon_supported_argsort(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0]; // values
    const struct ggml_tensor * dst  = op;         // indices

    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_I32) {
        return false;
    }

    const uint32_t total_rows = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const uint32_t n_threads_max = sess->n_threads > 0 ? sess->n_threads : 4;
    const size_t vtcm_budget = sess->vtcm_size > 0 ? sess->vtcm_size : (8 * 1024 * 1024);

    struct htp_sort_vtcm_layout layout;
    if (!htp_sort_solve_layout(&layout, src0->ne[0], total_rows, dst->ne[0], n_threads_max, vtcm_budget, false)) {
        return false;
    }

    return true;
}

static bool ggml_hexagon_supported_top_k(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0]; // values
    const struct ggml_tensor * dst  = op;         // indices

    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_I32) {
        return false;
    }

    const uint32_t total_rows = src0->ne[1] * src0->ne[2] * src0->ne[3];
    const uint32_t n_threads_max = sess->n_threads > 0 ? sess->n_threads : 4;
    const size_t vtcm_budget = sess->vtcm_size > 0 ? sess->vtcm_size : (8 * 1024 * 1024);

    struct htp_sort_vtcm_layout layout;
    if (!htp_sort_solve_layout(&layout, src0->ne[0], total_rows, dst->ne[0], n_threads_max, vtcm_budget, true)) {
        return false;
    }

    return true;
}

static bool ggml_hexagon_supported_rope(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * src2 = op->src[2];
    const struct ggml_tensor * dst  = op;

    if (!ggml_are_same_shape(src0, dst)) {
        return false;
    }

    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_I32) {
        return false;
    }

    if (src0->ne[0] <= 0) {
        return false;
    }

    const uint32_t src0_nrows = src0->ne[1] * src0->ne[2] * src0->ne[3];
    if (src0_nrows == 0) {
        return false;
    }

    const int32_t * op_params = &op->op_params[0];
    const int n_dims = op_params[1];
    const int mode   = op_params[2];
    const int n_offs = op_params[15];

    // llama probes weight placement with a dummy rope where every param is 0 (llama-model-loader.cpp).
    // Rejecting it puts rope_freqs on the CPU, which then splits the graph at every full-attention layer.
    if (n_dims < 0 || n_dims % 2 != 0) {
        return false;
    }

    // ggml_rope_set_offset: HVX kernels need a VLEN-aligned window start (32 f32 elems)
    if (n_offs < 0 || (n_offs % 32 != 0) || (n_offs + n_dims > src0->ne[0])) {
        return false;
    }

    float freq_base;
    memcpy(&freq_base, op_params + 5, sizeof(float));
    if (freq_base < 0.0f) {
        return false;
    }

    if (mode != GGML_ROPE_TYPE_NORMAL &&
        mode != GGML_ROPE_TYPE_NEOX &&
        mode != GGML_ROPE_TYPE_MROPE &&
        mode != GGML_ROPE_TYPE_VISION &&
        mode != GGML_ROPE_TYPE_IMROPE) {
        return false;
    }

    const bool is_mrope = (mode & GGML_ROPE_TYPE_MROPE) != 0;

    // n_dims == ne0/2, so the rotation spans the full row
    if (mode == GGML_ROPE_TYPE_VISION) {
        if (n_dims != (int) (src0->ne[0] / 2) || n_offs != 0) {
            return false;
        }
    }

    if (is_mrope) {
        const int32_t * sections = op_params + 11;
        if (sections[0] <= 0 && sections[1] <= 0 && sections[2] <= 0) {
            return false;
        }
    }

    const int64_t min_pos_len = (is_mrope || mode == GGML_ROPE_TYPE_VISION) ? src0->ne[2] * 4 : src0->ne[2];
    if (src1->ne[0] < min_pos_len || !ggml_is_contiguous(src1)) {
        return false;
    }

    if (src2) {
        if (src2->type != GGML_TYPE_F32 || !ggml_is_contiguous(src2)) {
            return false;
        }
        if (src2->ne[0] < (n_dims / 2)) {
            return false;
        }
    }

    // src0/dst elements within a row must be contiguous (nb[0] == sizeof(float)).
    // nb[1] may exceed ne[0]*sizeof(float) when the tensor is a strided view of a larger one
    if (src0->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (src0->nb[1] < src0->ne[0] * sizeof(float) || dst->nb[1] < dst->ne[0] * sizeof(float)) {
        return false;
    }

    const uint32_t n_threads = (std::min)((uint32_t) sess->n_threads, src0_nrows);
    const uint32_t n_freq_factors = src2 ? (uint32_t) src2->ne[0] : 0;

    struct htp_rope_vtcm_layout layout;
    htp_rope_vtcm_layout_build(&layout, src0->ne[0], n_threads, n_freq_factors);
    if (layout.total_bytes > sess->vtcm_size) {
        return false;
    }

    return true;
}

static bool ggml_hexagon_supported_ssm_conv(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    // Only support FP32 for now
    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    // Check IO tensor shapes and dims
    if (src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[3] != 1) {
        return false; // src0 should be effectively 3D
    }

    const int d_conv  = src1->ne[0];
    const int d_inner = src0->ne[1];
    const int n_t = dst->ne[1];
    const int n_s = dst->ne[2];

    if (d_conv == 0 || d_conv > 32 || d_inner == 0) {
        return false;
    }
    if (src0->ne[0] != d_conv - 1 + n_t || src0->ne[1] != d_inner || src0->ne[2] != n_s) {
        return false;
    }
    if (src1->ne[0] != d_conv || src1->ne[1] != d_inner) {
        return false;
    }
    if (dst->ne[0] != d_inner || dst->ne[1] != n_t || dst->ne[2] != n_s) {
        return false;
    }
    if (src0->nb[0] != sizeof(float) || src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return false;
    }
    if (src0->nb[1] != src0->ne[0] * sizeof(float) || src1->nb[1] != src1->ne[0] * sizeof(float)) {
        return false;
    }

    struct htp_ssm_conv_kernel_params kparams;
    ggml_hexagon_precompute_ssm_conv_params(sess, src0, src1, dst, &kparams);
    if ((size_t) kparams.vtcm_size > sess->vtcm_size) {
        return false;
    }

    return true;
}

static bool ggml_hexagon_supported_im2col(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    const struct ggml_tensor * src1 = op->src[1];
    const struct ggml_tensor * dst  = op;

    // For now support F32->F32 and F32->F16 only.
    if (src1->type != GGML_TYPE_F32 || (dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_F32)) {
        return false;
    }

    if (!ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }

    GGML_UNUSED(sess);
    return true;
}

static bool ggml_hexagon_supported_pad(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    const int32_t lp0 = ((const int32_t *) op->op_params)[0];
    const int32_t rp0 = ((const int32_t *) op->op_params)[1];
    const int32_t circular = ((const int32_t *) op->op_params)[8];

    if (circular && (lp0 > src0->ne[0] || rp0 > src0->ne[0])) {
        return false;
    }

    return true;

    GGML_UNUSED(sess);
}

static bool ggml_hexagon_supported_cumsum(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst)) {
        return false;
    }

    return true;

    GGML_UNUSED(sess);
}

static bool ggml_hexagon_supported_diag(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    // diag only supports F32 currently
    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    // Input must have ne[1] == 1 (vector input)
    if (src0->ne[1] != 1) {
        return false;
    }

    // Output must be square in first two dimensions
    if (dst->ne[0] != dst->ne[1] || dst->ne[0] != src0->ne[0]) {
        return false;
    }

    return true;

    GGML_UNUSED(sess);
}

static bool ggml_hexagon_supported_solve_tri(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    const struct ggml_tensor * src0 = op->src[0]; // A
    const struct ggml_tensor * src1 = op->src[1]; // B
    const struct ggml_tensor * dst  = op;         // X

    if (src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    if (src0->ne[0] != src0->ne[1]) {
        return false;
    }

    if (src0->ne[1] != src1->ne[1]) {
        return false;
    }

    if (src0->ne[2] != src1->ne[2] || src0->ne[3] != src1->ne[3]) {
        return false;
    }

    if (dst->ne[0] != src1->ne[0] || dst->ne[1] != src1->ne[1] || dst->ne[2] != src1->ne[2] || dst->ne[3] != src1->ne[3]) {
        return false;
    }

    return true;

    GGML_UNUSED(sess);
}

static bool ggml_hexagon_supported_tri(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32) { return false; }
    if (dst->type  != GGML_TYPE_F32) { return false; }
    if (!ggml_are_same_shape(src0, dst)) { return false; }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(dst)) { return false; }

    return true;

    GGML_UNUSED(sess);
}

static const char * ggml_backend_hexagon_name(ggml_backend_t backend) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    return sess->c_name();
}

static void ggml_backend_hexagon_free(ggml_backend_t backend) {
    // we just need to delete the backend here
    // the sessions are allocated & freed as part of the registry
    delete backend;
}

static htp_op_code op_remap_to_htp(const ggml_tensor * t) {
    switch (t->op) {
        case GGML_OP_FLASH_ATTN_EXT:  return HTP_OP_FLASH_ATTN_EXT;
        case GGML_OP_MUL_MAT:         return HTP_OP_MUL_MAT;
        case GGML_OP_MUL_MAT_ID:      return HTP_OP_MUL_MAT_ID;
        case GGML_OP_MUL:             return HTP_OP_MUL;
        case GGML_OP_ADD:             return HTP_OP_ADD;
        case GGML_OP_ADD_ID:          return HTP_OP_ADD_ID;
        case GGML_OP_SUB:             return HTP_OP_SUB;
        case GGML_OP_DIV:             return HTP_OP_DIV;
        case GGML_OP_DUP:
        case GGML_OP_CPY:             return HTP_OP_CPY;
        case GGML_OP_CONT:            return HTP_OP_CPY;
        case GGML_OP_GET_ROWS:        return HTP_OP_GET_ROWS;
        case GGML_OP_SET_ROWS:        return HTP_OP_SET_ROWS;
        case GGML_OP_SUM:             return HTP_OP_SUM;
        case GGML_OP_SUM_ROWS:        return HTP_OP_SUM_ROWS;
        case GGML_OP_POOL_2D:         return HTP_OP_POOL_2D;
        case GGML_OP_POOL_1D:         return HTP_OP_POOL_1D;
        case GGML_OP_ARGSORT:         return HTP_OP_ARGSORT;
        case GGML_OP_TOP_K:           return HTP_OP_TOP_K;
        case GGML_OP_ARGMAX:          return HTP_OP_ARGMAX;
        case GGML_OP_NORM:            return HTP_OP_NORM;
        case GGML_OP_L2_NORM:         return HTP_OP_L2_NORM;
        case GGML_OP_RMS_NORM:        return HTP_OP_RMS_NORM;
        case GGML_OP_CONCAT:          return HTP_OP_CONCAT;
        case GGML_OP_SCALE:           return HTP_OP_SCALE;
        case GGML_OP_CLAMP:           return HTP_OP_CLAMP;
        case GGML_OP_LEAKY_RELU:      return HTP_OP_LEAKY_RELU;
        case GGML_OP_SQR:             return HTP_OP_SQR;
        case GGML_OP_SQRT:            return HTP_OP_SQRT;
        case GGML_OP_LOG:             return HTP_OP_UNARY_LOG;
        case GGML_OP_SOFT_MAX:        return HTP_OP_SOFTMAX;
        case GGML_OP_SSM_CONV:        return HTP_OP_SSM_CONV;
        case GGML_OP_GATED_DELTA_NET: return HTP_OP_GATED_DELTA_NET;
        case GGML_OP_ROPE:            return HTP_OP_ROPE;
        case GGML_OP_REPEAT:          return HTP_OP_REPEAT;
        case GGML_OP_CUMSUM:          return HTP_OP_CUMSUM;
        case GGML_OP_FILL:            return HTP_OP_FILL;
        case GGML_OP_DIAG:            return HTP_OP_DIAG;
        case GGML_OP_SOLVE_TRI:       return HTP_OP_SOLVE_TRI;
        case GGML_OP_TRI:             return HTP_OP_TRI;
        case GGML_OP_PAD:             return HTP_OP_PAD;
        case GGML_OP_IM2COL:          return HTP_OP_IM2COL;
        case GGML_OP_ROLL:            return HTP_OP_ROLL;

        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(t)) {
                case GGML_UNARY_OP_SILU:       return HTP_OP_UNARY_SILU;
                case GGML_UNARY_OP_GELU:       return HTP_OP_UNARY_GELU;
                case GGML_UNARY_OP_GELU_QUICK: return HTP_OP_UNARY_GELU_QUICK;
                case GGML_UNARY_OP_GELU_ERF:   return HTP_OP_UNARY_GELU_ERF;
                case GGML_UNARY_OP_SIGMOID:    return HTP_OP_UNARY_SIGMOID;
                case GGML_UNARY_OP_NEG:        return HTP_OP_UNARY_NEG;
                case GGML_UNARY_OP_EXP:        return HTP_OP_UNARY_EXP;
                case GGML_UNARY_OP_SOFTPLUS:   return HTP_OP_UNARY_SOFTPLUS;
                case GGML_UNARY_OP_TANH:       return HTP_OP_UNARY_TANH;
                case GGML_UNARY_OP_ABS:        return HTP_OP_UNARY_ABS;
                case GGML_UNARY_OP_RELU:       return HTP_OP_UNARY_RELU;
                case GGML_UNARY_OP_STEP:       return HTP_OP_UNARY_STEP;
            default:
                break;
            }
            break;

        case GGML_OP_GLU:
            switch (ggml_get_glu_op(t)) {
                case GGML_GLU_OP_SWIGLU:       return HTP_OP_GLU_SWIGLU;
                case GGML_GLU_OP_SWIGLU_OAI:   return HTP_OP_GLU_SWIGLU_OAI;
                case GGML_GLU_OP_SWIGLU_CLAMP: return HTP_OP_GLU_SWIGLU_CLAMP;
                case GGML_GLU_OP_GEGLU:        return HTP_OP_GLU_GEGLU;
                case GGML_GLU_OP_GEGLU_QUICK:  return HTP_OP_GLU_GEGLU_QUICK;
                case GGML_GLU_OP_GEGLU_ERF:    return HTP_OP_GLU_GEGLU_ERF;
                default: break;
            }
            break;

        default:
            GGML_ABORT("\nggml-hex: graph-compute %s is not supported\n", ggml_op_desc(t));
    }
    return HTP_OP_INVALID;
}

static inline bool op_is_compute(ggml_tensor *node)
{
    return !ggml_op_is_empty(node->op) && !ggml_is_empty(node) && (node->flags & GGML_TENSOR_FLAG_COMPUTE);
}

static bool mm_is_hmx_eligible(const ggml_tensor * t) {
    if (opt_nhmx == 0) { return false; }

    const ggml_tensor * src0 = t->src[0];
    const ggml_tensor * src1 = t->src[1];

    if (ggml_hexagon_matmul_can_collapse(src0, src1, t)) {
        const ggml_tensor src1_c = ggml_hexagon_tensor_collapse_rows(src1);
        const int wtype = src0->type;
        const bool is_repack = ggml_hexagon_is_repack_type((ggml_type) wtype);
        const int ne01_padded = is_repack ? hex_round_up(src0->ne[1], 32) : src0->ne[1];
        return ggml_hexagon_matmul_is_hmx_eligible(src0, &src1_c, t, ne01_padded, false, false);
    }

    const int wtype = src0->type;
    const bool is_repack    = ggml_hexagon_is_repack_type((ggml_type) wtype);
    const bool is_matmul_id = (t->op == GGML_OP_MUL_MAT_ID);
    const bool is_batched   = (src0->ne[2] * src0->ne[3] > 1 || src1->ne[2] * src1->ne[3] > 1);

    const int ne01_padded = is_repack ? hex_round_up(src0->ne[1], 32) : src0->ne[1];

    return ggml_hexagon_matmul_is_hmx_eligible(src0, src1, t, ne01_padded, is_matmul_id, is_batched);
}

static bool is_supported_mul_mat_nx_kernel(const ggml_tensor * src0, const struct htp_mm_kernel_params * kparams) {
    if (kparams->n_hmx) {
        return kparams->kernel_type == HTP_MM_KERNEL_HMX_2D;
    }

    if (!ggml_hexagon_is_repack_type(src0->type) || src0->type == GGML_TYPE_Q6_K) {
        return false;  // Q6_K has no fused HVX kernel
    }

    return kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW;
}

static bool is_supported_mul_mat_id_nx_kernel(const ggml_tensor * src0, const struct htp_mm_kernel_params * kparams) {
    if (kparams->n_hmx) {
        return kparams->kernel_type == HTP_MM_KERNEL_HMX_2D;
    }

    if (!ggml_hexagon_is_repack_type(src0->type)) {
        return false;
    }

    return kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW || kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK;
}

static bool is_mergeable_mul_mat(const ggml_tensor * t) {
    if (t->op != GGML_OP_MUL_MAT) return false;

    const ggml_tensor * src0 = t->src[0];
    const ggml_tensor * src1 = t->src[1];
    if (src0->ne[2] != 1 || src0->ne[3] != 1) return false;

    if (mm_is_hmx_eligible(t)) {
        return ggml_hexagon_is_hmx_weight_type(src0->type);
    }

    // HVX path requires F32 activations and repacked weights (except Q6_K)
    if (src1->type != GGML_TYPE_F32) return false;

    return ggml_hexagon_is_repack_type(src0->type) && src0->type != GGML_TYPE_Q6_K;
}

static bool is_mergeable_mul_mat_pair(const ggml_tensor * n1, const ggml_tensor * n2) {
    if (!is_mergeable_mul_mat(n1) || !is_mergeable_mul_mat(n2)) {
        return false;
    }
    if (n1->src[1] != n2->src[1]) {
        return false;
    }
    if (n1->src[0]->ne[0] != n2->src[0]->ne[0]) {
        return false;
    }
    if (n1->src[0]->type != n2->src[0]->type) {
        return false;
    }
    if (mm_is_hmx_eligible(n1) != mm_is_hmx_eligible(n2)) {
        return false;
    }
    return true;
}

static bool is_mergeable_mul_mat_id(const ggml_tensor * t) {
    if (t->op != GGML_OP_MUL_MAT_ID) return false;

    const ggml_tensor * src0 = t->src[0];
    return ggml_hexagon_is_repack_type(src0->type);
}

static bool is_mergeable_mul_mat_id_pair(const ggml_tensor * n1, const ggml_tensor * n2) {
    if (!is_mergeable_mul_mat_id(n1) || !is_mergeable_mul_mat_id(n2)) {
        return false;
    }
    if (n1->src[1] != n2->src[1]) {
        return false;
    }
    if (n1->src[2] != n2->src[2]) {
        return false;
    }
    if (n1->src[0]->ne[0] != n2->src[0]->ne[0]) {
        return false;
    }
    if (n1->src[0]->ne[2] != n2->src[0]->ne[2]) {
        return false;
    }
    if (n1->src[0]->type != n2->src[0]->type) {
        return false;
    }
    if (mm_is_hmx_eligible(n1) != mm_is_hmx_eligible(n2)) {
        return false;
    }
    return true;
}

#include "md-gdn.h"    // memdec: GDN decode-step rewrite (GGML_HEXAGON_MDGDN)

// memdec: a decode graph = every MUL_MAT has a one-row activation
static bool md_decode_graph(const ggml_cgraph * graph) {
    bool any = false;
    for (int i = 0; i < graph->n_nodes; i++) {
        const ggml_tensor * t = graph->nodes[i];
        if (t->op != GGML_OP_MUL_MAT || !t->src[1]) continue;
        if (ggml_nrows(t->src[1]) != 1) return false;
        any = true;
    }
    return any;
}

// ---- memdec Q35IDLE (HTP_IDLE_RSPP): recurrent-state ping-pong, host side --------------------------------------------
static ggml_hexagon_session * md_rs_sess = nullptr;   // session whose node list the GDN pass is building
static ggml_hexagon_tensor_extra md_rs_extra { {}, 0, 0, 0xffffffffu };

// shadow of a state cache tensor: the same bytes of a mirror buffer of the same size and type (allocated on first use)
static ggml_tensor * md_rs_shadow(const ggml_tensor * cache) {
    ggml_hexagon_session * sess = md_rs_sess;
    if (!sess || !cache || !cache->buffer || !cache->data || !cache->extra) return nullptr;
    auto it = sess->md_rs_tens.find(cache);
    if (it != sess->md_rs_tens.end()) return it->second.get();
    ggml_backend_buffer_t B = cache->buffer;
    ggml_backend_buffer_t M = nullptr;
    auto bt = sess->md_rs_bufs.find(B);
    if (bt != sess->md_rs_bufs.end()) {
        M = bt->second;
    } else {
        M = ggml_backend_buft_alloc_buffer(ggml_backend_buffer_get_type(B), ggml_backend_buffer_get_size(B));
        if (!M) return nullptr;
        ggml_backend_buffer_set_usage(M, ggml_backend_buffer_get_usage(B));
        sess->md_rs_bufs[B] = M;
        // whole-buffer tensors for MD_RSSYNC (mirror -> cache)
        auto mk = [](ggml_backend_buffer_t b) {
            auto t = std::make_unique<ggml_tensor>();
            memset(t.get(), 0, sizeof(ggml_tensor));
            t->type = GGML_TYPE_I8; t->buffer = b; t->data = ggml_backend_buffer_get_base(b); t->extra = &md_rs_extra;
            t->ne[0] = (int64_t) ggml_backend_buffer_get_size(b); t->ne[1] = t->ne[2] = t->ne[3] = 1;
            t->nb[0] = 1; t->nb[1] = t->nb[2] = t->nb[3] = (size_t) t->ne[0];
            snprintf(t->name, sizeof(t->name), "md_rs_full");
            return t;
        };
        sess->md_rs_full.emplace_back(mk(M), mk(B));
        GGML_LOG_INFO("ggml-hex: %s memdec-rspp: mirror buffer of %zu bytes for the recurrent state\n", sess->c_name(), ggml_backend_buffer_get_size(B));
    }
    auto t = std::make_unique<ggml_tensor>(*cache);
    t->buffer = M;
    t->data   = (char *) ggml_backend_buffer_get_base(M) + ((const char *) cache->data - (const char *) ggml_backend_buffer_get_base(B));
    t->view_src = nullptr; t->view_offs = 0; t->op = GGML_OP_NONE;
    for (int i = 0; i < GGML_MAX_SRC; i++) t->src[i] = nullptr;
    t->extra = &md_rs_extra;
    snprintf(t->name, sizeof(t->name), "rs_shadow");
    ggml_tensor * r = t.get();
    sess->md_rs_tens[cache] = std::move(t);
    return r;
}

#include "md-gdnhg.h"  // memdec GDNHG: head-group GDN split (GGML_HEXAGON_MDGDNHG)

// (diagnostic, default off): explicit order of the decode node list, to run an offline scheduler's transfer / execution
// order on the device with the graph, kernels and allocation unchanged.
//  GGML_HEXAGON_MDORDER_DUMP=<file>: for the first decode graph with >= 64 nodes, write "N <n>" and then one line per node of the final
//    host node list (after md_gdn_pass / md_gdnhg_pass): "<node index> <batch op index> <htp opcode> <op desc> <dst name>" (batch op index = the op of
//    the batch the node was enqueued into, relative to the batch start; nodes stacked / folded into the previous op share its index).
//  GGML_HEXAGON_MDORDER=<file>: "N <n>" then n node indices (a permutation of that list). Applied to every decode graph whose node list
//    has exactly n nodes. Graph allocation happened in the original order, so every pair of nodes whose relative order changes is checked
//    for a memory conflict (write/read, read/write, write/write on the exact byte intervals of strided views); on any conflict the order is not applied.
static int md_order_dump_state = 0;   // 0 = not yet, 1 = armed for this graph, 2 = done
static std::vector<int> md_order_perm;
static int md_order_loaded = 0;       // 0 = not tried, 1 = loaded, -1 = none / bad
// byte intervals [a, b) a tensor (or view) touches: runs of the innermost dimension when it is contiguous, else single elements
static void md_order_ivals(const ggml_tensor * t, std::vector<std::pair<uintptr_t, uintptr_t>> & iv) {
    iv.clear();
    if (!t || !t->data) return;
    const uintptr_t base = (uintptr_t) t->data;
    const size_t ts = ggml_type_size(t->type), bs = ggml_blck_size(t->type);
    const bool c0 = t->nb[0] == ts;
    const size_t run = c0 ? (size_t) (t->ne[0] / bs) * ts : ts;
    const int64_t n0 = c0 ? 1 : t->ne[0] / bs;
    const int64_t total = n0 * t->ne[1] * t->ne[2] * t->ne[3];
    if (total > 65536) { iv.emplace_back(base, base + ggml_nbytes(t)); return; }   // large: byte span (conservative)
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++)
        for (int64_t i2 = 0; i2 < t->ne[2]; i2++)
            for (int64_t i1 = 0; i1 < t->ne[1]; i1++)
                for (int64_t i0 = 0; i0 < n0; i0++) {
                    const uintptr_t a = base + i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
                    iv.emplace_back(a, a + run);
                }
    std::sort(iv.begin(), iv.end());
    size_t k = 0;
    for (size_t i = 1; i < iv.size(); i++) { if (iv[i].first <= iv[k].second) iv[k].second = std::max(iv[k].second, iv[i].second); else iv[++k] = iv[i]; }
    iv.resize(k + 1);
}
static bool md_order_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!md_gdnhg::span_overlap(a, b)) return false;
    static std::vector<std::pair<uintptr_t, uintptr_t>> ia, ib;
    md_order_ivals(a, ia); md_order_ivals(b, ib);
    size_t i = 0, j = 0;
    while (i < ia.size() && j < ib.size()) {
        if (ia[i].first < ib[j].second && ib[j].first < ia[i].second) return true;
        if (ia[i].second <= ib[j].second) i++; else j++;
    }
    return false;
}
static bool md_order_conflict(const htp_opnode & a, const htp_opnode & b) {   // as md_gdnhg::conflict, with exact strided intervals
    for (auto * o : a.get_outputs()) {
        for (auto * t : b.get_inputs())  if (md_order_overlap(o, t)) return true;
        for (auto * t : b.get_outputs()) if (md_order_overlap(o, t)) return true;
    }
    for (auto * i : a.get_inputs()) {
        for (auto * t : b.get_outputs()) if (md_order_overlap(i, t)) return true;
    }
    return false;
}
static void md_order_apply(std::vector<htp_opnode> & nodes) {
    const char * path = getenv("GGML_HEXAGON_MDORDER");
    if (!path) return;
    if (!md_order_loaded) {
        md_order_loaded = -1;
        FILE * f = fopen(path, "r");
        if (f) {
            char tag[8]; int n = 0;
            if (fscanf(f, "%7s %d", tag, &n) == 2 && !strcmp(tag, "N") && n > 0) {
                md_order_perm.resize(n);
                int k = 0;
                for (; k < n && fscanf(f, "%d", &md_order_perm[k]) == 1; k++) {}
                if (k == n) md_order_loaded = 1;
            }
            fclose(f);
        }
        GGML_LOG_INFO("ggml-hex: MDORDER: %s %s (%zu nodes)\n", path, md_order_loaded == 1 ? "loaded" : "NOT loaded", md_order_perm.size());
    }
    if (md_order_loaded != 1 || md_order_perm.size() != nodes.size()) return;
    const size_t n = nodes.size();
    std::vector<int> pos(n, -1);
    for (size_t k = 0; k < n; k++) {
        const int v = md_order_perm[k];
        if (v < 0 || (size_t) v >= n || pos[v] >= 0) { GGML_LOG_INFO("ggml-hex: MDORDER: not a permutation (entry %zu)\n", k); return; }
        pos[v] = (int) k;
    }
    size_t moved_pairs = 0, n_conf = 0;
    for (size_t a = 0; a < n; a++) {
        for (size_t b = a + 1; b < n; b++) {
            if (pos[a] < pos[b]) continue;
            moved_pairs++;
            if (md_order_conflict(nodes[a], nodes[b])) {
                n_conf++;
                if (n_conf <= 12) GGML_LOG_INFO("ggml-hex: MDORDER: conflict between node %zu (%s %s) and node %zu (%s %s)\n", a, nodes[a].name.c_str(), nodes[a].dst() ? nodes[a].dst()->name : "-", b, nodes[b].name.c_str(), nodes[b].dst() ? nodes[b].dst()->name : "-");
            }
        }
    }
    if (n_conf) { GGML_LOG_INFO("ggml-hex: MDORDER: %zu conflicting node pairs: order NOT applied\n", n_conf); md_order_loaded = -1; return; }
    std::vector<htp_opnode> out;
    out.reserve(n);
    for (size_t k = 0; k < n; k++) nodes[k].md_oidx = (int32_t) k;   // NX stacking only between nodes consecutive before the order
    for (size_t k = 0; k < n; k++) out.push_back(std::move(nodes[md_order_perm[k]]));
    nodes = std::move(out);
    static int logged_ok = 0;
    if (logged_ok++ < 2) GGML_LOG_INFO("ggml-hex: MDORDER: applied to a decode node list of %zu nodes (%zu node pairs reordered, no memory conflict)\n", n, moved_pairs);
}

// the current state is in the mirrors: queue MD_RSSYNC ops (they run with parity 1 and leave parity 0)
static void md_rs_enqueue_sync(ggml_hexagon_session * sess) {
    if (!sess->md_rs_par || sess->md_rs_full.empty()) return;
    if (!sess->op_batch->empty() && sess->op_batch->md_rs != 1) sess->flush_batch();
    sess->md_rs_cur = 1;
    sess->md_rs_syncing = true;
    for (auto & p : sess->md_rs_full) {
        htp_opnode f(HTP_OP_MD_RSSYNC, p.second.get());
        f.inputs  = { p.first.get() };
        f.outputs = { p.second.get() };
        f.name    = "MD_RSSYNC";
        sess->enqueue_op(f);
    }
    sess->md_rs_syncing = false;
    sess->md_rs_par = 0;
    sess->md_rs_cur = 0;
}

// host access to a mirrored cache buffer while the state lives in the mirror: copy it back first (synchronously)
static void md_rs_host_access(ggml_hexagon_session * sess, ggml_backend_buffer_t buffer) {
    if (buffer && buffer == md_kvt_cache) md_kvt_epoch++;   // (kv_tiled): a host access to the KV cache: the shadow is rebuilt by the next decode FA of every layer
    if (!sess || !sess->md_rs_par || !sess->md_rs_bufs.count(buffer)) return;
    if (sess->md_vs_inflight) sess->md_vs_resolve();
    md_rs_enqueue_sync(sess);
    sess->flush_sync();
}

// build identity (a run must execute the build the caller staged) --------------------------------------
// MD5 of a file (RFC 1321, public-domain style implementation): the same value `md5sum` prints on the device.
static std::string md_md5_file(const char * path) {
    FILE * f = fopen(path, "rb");
    if (!f) return "none";
    uint32_t a0 = 0x67452301, b0 = 0xefcdab89, c0 = 0x98badcfe, d0 = 0x10325476;
    static const uint32_t K[64] = { 0xd76aa478,0xe8c7b756,0x242070db,0xc1bdceee,0xf57c0faf,0x4787c62a,0xa8304613,0xfd469501,0x698098d8,0x8b44f7af,0xffff5bb1,0x895cd7be,0x6b901122,0xfd987193,0xa679438e,0x49b40821,
        0xf61e2562,0xc040b340,0x265e5a51,0xe9b6c7aa,0xd62f105d,0x02441453,0xd8a1e681,0xe7d3fbc8,0x21e1cde6,0xc33707d6,0xf4d50d87,0x455a14ed,0xa9e3e905,0xfcefa3f8,0x676f02d9,0x8d2a4c8a,
        0xfffa3942,0x8771f681,0x6d9d6122,0xfde5380c,0xa4beea44,0x4bdecfa9,0xf6bb4b60,0xbebfbc70,0x289b7ec6,0xeaa127fa,0xd4ef3085,0x04881d05,0xd9d4d039,0xe6db99e5,0x1fa27cf8,0xc4ac5665,
        0xf4292244,0x432aff97,0xab9423a7,0xfc93a039,0x655b59c3,0x8f0ccc92,0xffeff47d,0x85845dd1,0x6fa87e4f,0xfe2ce6e0,0xa3014314,0x4e0811a1,0xf7537e82,0xbd3af235,0x2ad7d2bb,0xeb86d391 };
    static const uint32_t S[64] = { 7,12,17,22,7,12,17,22,7,12,17,22,7,12,17,22,5,9,14,20,5,9,14,20,5,9,14,20,5,9,14,20,4,11,16,23,4,11,16,23,4,11,16,23,4,11,16,23,6,10,15,21,6,10,15,21,6,10,15,21,6,10,15,21 };
    uint8_t buf[64];
    uint64_t total = 0;
    auto block = [&](const uint8_t * p) {
        uint32_t M[16];
        for (int i = 0; i < 16; i++) M[i] = (uint32_t) p[4 * i] | ((uint32_t) p[4 * i + 1] << 8) | ((uint32_t) p[4 * i + 2] << 16) | ((uint32_t) p[4 * i + 3] << 24);
        uint32_t A = a0, B = b0, C = c0, D = d0;
        for (int i = 0; i < 64; i++) {
            uint32_t F, g;
            if (i < 16) { F = (B & C) | (~B & D); g = i; }
            else if (i < 32) { F = (D & B) | (~D & C); g = (5 * i + 1) & 15; }
            else if (i < 48) { F = B ^ C ^ D; g = (3 * i + 5) & 15; }
            else { F = C ^ (B | ~D); g = (7 * i) & 15; }
            F = F + A + K[i] + M[g];
            A = D; D = C; C = B; B = B + ((F << S[i]) | (F >> (32 - S[i])));
        }
        a0 += A; b0 += B; c0 += C; d0 += D;
    };
    size_t n;
    std::vector<uint8_t> chunk(1 << 20);
    std::vector<uint8_t> rest;
    while ((n = fread(chunk.data(), 1, chunk.size(), f)) > 0) {
        total += n;
        rest.insert(rest.end(), chunk.begin(), chunk.begin() + n);
        size_t full = rest.size() / 64 * 64;
        for (size_t o = 0; o < full; o += 64) block(rest.data() + o);
        rest.erase(rest.begin(), rest.begin() + full);
    }
    fclose(f);
    memset(buf, 0, sizeof(buf));
    std::vector<uint8_t> tail = rest;
    tail.push_back(0x80);
    while (tail.size() % 64 != 56) tail.push_back(0);
    const uint64_t bits = total * 8;
    for (int i = 0; i < 8; i++) tail.push_back((uint8_t) (bits >> (8 * i)));
    for (size_t o = 0; o < tail.size(); o += 64) block(tail.data() + o);
    char out[33];
    const uint32_t v[4] = { a0, b0, c0, d0 };
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) snprintf(out + 8 * i + 2 * j, 3, "%02x", (v[i] >> (8 * j)) & 0xff);
    return std::string(out, 32);
}

static void md_log_build_id(uint32_t arch) {
    static bool done = false;
    if (done) return;
    done = true;
    Dl_info di;
    std::string host = "none", dsp = "none", exe = "none";
    if (dladdr((void *) &md_log_build_id, &di) && di.dli_fname) host = md_md5_file(di.dli_fname);
    char path[4096];
    ssize_t k = readlink("/proc/self/exe", path, sizeof(path) - 1);
    if (k > 0) { path[k] = 0; exe = md_md5_file(path); }
    if (const char * ap = getenv("ADSP_LIBRARY_PATH")) {
        std::string list = ap, name = "libggml-htp-v" + std::to_string(arch) + ".so";
        size_t pos = 0;
        while (pos <= list.size()) {
            size_t e = list.find(';', pos); if (e == std::string::npos) e = list.size();
            std::string cand = list.substr(pos, e - pos) + "/" + name;
            if (access(cand.c_str(), R_OK) == 0) { dsp = md_md5_file(cand.c_str()); break; }
            pos = e + 1;
        }
    }
    GGML_LOG_INFO("ggml-hex: build-id host=%s dsp=%s exe=%s\n", host.c_str(), dsp.c_str(), exe.c_str());
}


static ggml_status ggml_backend_hexagon_graph_compute(ggml_backend_t backend, ggml_cgraph * graph) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);

    if (sess->last_error > HTP_STATUS_OK) {
        return GGML_STATUS_FAILED;
    }

    // memdec: only decode graphs reserve VTCM (vtcm.decode_reserve, else vtcm.ring); their kernel parameters (computed
    // and cached per graph, and the NX fusion checks at enqueue) use the matching smaller op budget, and their batches carry that reserve.
    // Every other graph keeps the whole VTCM and sends reserve 0: the DSP runs it without prefetch (stock path, stock kernel parameters).
    // A batch never mixes the two budgets (a pending batch of the other kind is flushed first).
    if (opt_md_xpf && sess->mdev.count > 1) {
        GGML_ABORT("ggml-hex: %s memdec prefetch (XPREFETCH) with %u HTP sessions: the decode reserve is defined for one session only\n", sess->c_name(), (unsigned) sess->mdev.count);
    }
    const bool   md_dec = opt_md_xpf && md_dec_reserve() && md_decode_graph(graph);
    const size_t md_res = md_dec ? md_dec_reserve() : 0;
    if (!sess->op_batch->empty() && sess->op_batch->md_pf != md_res) sess->flush_batch();
    struct md_vt_guard { ggml_hexagon_session * s; size_t v; ~md_vt_guard() { s->vtcm_size = v; } } md_vg { sess, sess->vtcm_size };
    struct md_mm_guard { ggml_hexagon_session * s; ~md_mm_guard() { s->md_mm_vtcm = 0; } } md_mg { sess };
    if (md_dec && (opt_md_ring & HTP_RING_DECKP)) sess->md_mm_vtcm = sess->vtcm_size_hw - opt_md_pf_vtcm;   // MUL_MAT kernels sized for VTCM - vtcm.ring
    if (md_dec) sess->vtcm_size = sess->vtcm_size_hw - md_res;
    struct md_pc_guard { ggml_hexagon_session * s; ~md_pc_guard() { s->md_pf_cur = 0; } } md_pcg { sess };
    sess->md_pf_cur = md_res; if (sess->op_batch->empty()) sess->op_batch->md_pf = md_res;

    HEX_VERBOSE("ggml-hex: %s graph-compute n_nodes %d\n", sess->c_name(), graph->n_nodes);
    if (opt_md_hosttime) { sess->md_t_gc0 = md_ticks(); }
    if (opt_md_hash && graph->n_nodes > 0) { sess->md_hash_t = graph->nodes[graph->n_nodes - 1]; }
    if (getenv("GGML_HEXAGON_MDHASHLOUT")) {   // LLAMA debug: hash of every layer output (nodes named l_out-N), logged as memdec-hfa lines (one 'head')
        sess->md_hash_fa.clear();
        for (int i = 0; i < graph->n_nodes; i++) if (!strncmp(graph->nodes[i]->name, "l_out", 5)) sess->md_hash_fa.push_back(graph->nodes[i]);
    }
    if (const char * fa_l = getenv("GGML_HEXAGON_MDHASHFA")) {   // LLAMA debug: the fa_l-th FLASH_ATTN_EXT node (fa_l = -1: all)
        int want = atoi(fa_l), k = 0; sess->md_hash_fa.clear();
        for (int i = 0; i < graph->n_nodes; i++) if (graph->nodes[i]->op == GGML_OP_FLASH_ATTN_EXT) { if (want < 0 || k == want) sess->md_hash_fa.push_back(graph->nodes[i]); k++; }
    }

    const std::vector<htp_opnode> * nodes_ptr = nullptr;
    std::vector<htp_opnode> computed_nodes;

    // Check for cache hit
    bool cache_hit = (graph->uid != 0 && sess->cached_uid == graph->uid);
    if (cache_hit) {
        nodes_ptr = &sess->cached_nodes;
    } else {
        // Tag fusable tensors in graph
        for (int i = 0; i < graph->n_nodes; i++) {
            auto * extra = (ggml_hexagon_tensor_extra *) graph->nodes[i]->extra;
            if (!extra) continue;

            extra->flags &= ~GGML_HEXAGON_TENSOR_FUSEABLE;
            {
                const ggml_tensor * t = graph->nodes[i];
                extra->md_uses = (t->view_src || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) ? 0xffffffffu
                                                                                     : (uint32_t) ggml_node_get_use_count(graph, i);
            }

            if (graph->nodes[i]->op == GGML_OP_RMS_NORM && ggml_can_fuse(graph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL })) {
                extra->flags |= GGML_HEXAGON_TENSOR_FUSEABLE;
            } else if (graph->nodes[i]->op == GGML_OP_MUL_MAT || graph->nodes[i]->op == GGML_OP_MUL_MAT_ID) {
                if ((i + 1 < graph->n_nodes && graph->nodes[i + 1]->op == GGML_OP_ADD && ggml_can_fuse(graph, i, { graph->nodes[i]->op, GGML_OP_ADD })) ||
                    ggml_node_has_n_uses(graph, i, 1)) {
                    extra->flags |= GGML_HEXAGON_TENSOR_FUSEABLE;
                }
            }
        }

        computed_nodes.reserve(graph->n_nodes);

        for (int i = 0; i < graph->n_nodes; ++i) {
            ggml_tensor * n = graph->nodes[i];
            if (!op_is_compute(n)) {
                continue;
            }

            htp_opnode node(HTP_OP_INVALID, n);
            node.opcode = op_remap_to_htp(n);
            if (node.opcode == HTP_OP_MUL_MAT || node.opcode == HTP_OP_MUL_MAT_ID) {
                ggml_hexagon_precompute_matmul_params(sess,
                    node.node->src[0], node.node->src[1], node.node,
                    (struct htp_mm_kernel_params *)node.kernel_params
                );
            } else if (node.opcode == HTP_OP_MUL || node.opcode == HTP_OP_ADD || node.opcode == HTP_OP_ADD_ID || node.opcode == HTP_OP_SUB || node.opcode == HTP_OP_DIV) {
                const ggml_tensor * src1 = node.node->src[1];
                GGML_ASSERT(ggml_hexagon_precompute_binary_params(sess,
                    node.opcode, node.node->src[0], src1, node.node,
                    (struct htp_binary_kernel_params *) node.kernel_params));
            } else if (node.opcode == HTP_OP_FLASH_ATTN_EXT) {
                ggml_hexagon_precompute_flash_attn_params(sess,
                    node.node,
                    (struct htp_fa_kernel_params *)node.kernel_params
                );
            } else if (htp_op_is_unary(node.opcode)) {
                auto inputs = node.get_inputs();
                const struct ggml_tensor * src0 = inputs[0];
                const struct ggml_tensor * src1 = inputs.size() > 1 ? inputs[1] : nullptr;
                ggml_hexagon_precompute_unary_params(sess,
                    node.opcode, src0, src1, node.dst(),
                    (struct htp_unary_kernel_params *)node.kernel_params
                );
            } else if (node.opcode == HTP_OP_GET_ROWS) {
                ggml_hexagon_precompute_get_rows_params(sess,
                    node.node->src[0], node.node->src[1], node.dst(),
                    (struct htp_get_rows_kernel_params *)node.kernel_params
                );
            } else if (node.opcode == HTP_OP_SET_ROWS) {
                ggml_hexagon_precompute_set_rows_params(sess,
                    node.node->src[0], node.node->src[1], node.dst(),
                    (struct htp_set_rows_kernel_params *)node.kernel_params
                );
            } else if (node.opcode == HTP_OP_ROPE) {
                ggml_hexagon_precompute_rope_params(sess,
                    node.node,
                    (struct htp_rope_kernel_params *)node.kernel_params
                );
            } else if (node.opcode == HTP_OP_SSM_CONV) {
                ggml_hexagon_precompute_ssm_conv_params(sess,
                    node.node->src[0], node.node->src[1], node.dst(),
                    (struct htp_ssm_conv_kernel_params *)node.kernel_params
                );
            } else if (node.opcode == HTP_OP_SOFTMAX) {
                ggml_hexagon_precompute_softmax_params(sess,
                    node.node,
                    (struct htp_softmax_kernel_params *)node.kernel_params
                );
            } else if (node.opcode == HTP_OP_GATED_DELTA_NET) {
                ggml_hexagon_precompute_gated_delta_net_params(sess,
                    node.node,
                    (struct htp_gdn_kernel_params *)node.kernel_params
                );
            } else if (node.opcode == HTP_OP_ARGSORT || node.opcode == HTP_OP_TOP_K) {
                ggml_hexagon_precompute_sort_params(sess,
                    node.node,
                    node.opcode == HTP_OP_TOP_K,
                    (struct htp_sort_kernel_params *) node.kernel_params
                );
            } else if (node.opcode == HTP_OP_POOL_2D || node.opcode == HTP_OP_POOL_1D) {
                ggml_hexagon_precompute_pool_2d_params(
                    sess, node.node->src[0], node.dst(),
                    (struct htp_pool_2d_kernel_params *)node.kernel_params,
                    node.opcode == HTP_OP_POOL_1D);
            } else if (node.opcode == HTP_OP_CONCAT) {
                ggml_hexagon_precompute_concat_params(sess,
                    node.node,
                    (struct htp_concat_kernel_params *) node.kernel_params
                );
            } else if (node.opcode == HTP_OP_CPY || node.opcode == HTP_OP_CPY_FENCE) {
                const bool ok = ggml_hexagon_precompute_cpy_params(sess,
                    node.node,
                    (struct htp_copy_kernel_params *) node.kernel_params
                );
                const auto * kparams = (const struct htp_copy_kernel_params *) node.kernel_params;
                if (ok && node.opcode == HTP_OP_CPY && kparams->total_elems == 0) {
                    continue;
                }
            }
            computed_nodes.push_back(std::move(node));
        }
        md_gdn_rmsmul = opt_opfusion && ggml_hexagon_is_fusion_enabled(GGML_HEXAGON_FUSE_RMS_NORM_MUL);
        md_rs_sess = sess;   // memdec Q35IDLE (RSPP): decode graphs only (the shadows ping-pong per decode step)
        md_rs_shadow_fn = ((opt_md_idle & HTP_IDLE_RSPP) && md_decode_graph(graph)) ? md_rs_shadow : nullptr;
        if ((opt_md_idle & HTP_IDLE_RSPP) && (opt_md_idle & HTP_IDLE_RSPRE) && !md_rs_shadow_fn && sess->md_rs_bufs.empty()) {
            // memdec Q35KV (RSPRE): allocate the mirror of the state cache buffer now (first graph with a GDN state read)
            for (int i = 0; i < graph->n_nodes; i++) {
                const ggml_tensor * n = graph->nodes[i];
                if (n->op != GGML_OP_GATED_DELTA_NET || !n->src[5]) continue;
                const ggml_tensor * g = n->src[5];
                while (g && (g->op == GGML_OP_RESHAPE || g->op == GGML_OP_VIEW)) g = g->src[0];
                if (g && g->op == GGML_OP_GET_ROWS && g->src[0] && ggml_backend_buffer_is_hexagon(g->src[0]->buffer)) {
                    // map it to the DSP now too (mmap_tensor maps lazily at the first batch that references the buffer)
                    if (md_rs_shadow(g->src[0]) && !sess->md_rs_full.empty()) sess->mmap_tensor(sess->md_rs_full.back().first.get());
                    break;
                }
            }
        }
        if (opt_md_hosttime > 1) sess->md_t_cp[0] = md_ticks();   // Q35KV: nodes converted (kernel parameters)
        md_gdn_pass(computed_nodes, graph);   // memdec (no-op unless GGML_HEXAGON_MDGDN)
        md_gdnhg_pass(sess, computed_nodes);   // memdec GDNHG: head-group GDN split (no-op unless GGML_HEXAGON_MDGDNHG)
        if (md_decode_graph(graph)) {   // explicit node order / node list dump (diagnostic, default off)
            md_order_apply(computed_nodes);
            if (md_order_dump_state == 0 && computed_nodes.size() >= 64 && getenv("GGML_HEXAGON_MDORDER_DUMP")) md_order_dump_state = 1;
        }
        if (opt_md_hosttime > 1) sess->md_t_cp[1] = md_ticks();
        md_rs_shadow_fn = nullptr;
        {
            bool rs = false;
            for (const auto & n : computed_nodes) {
                for (auto * t : n.get_inputs()) rs = rs || (t && t->extra == &md_rs_extra);
            }
            sess->md_rs_graph = rs;
        }

        if (graph->uid != 0) {
            sess->cached_uid   = graph->uid;
            sess->cached_nodes = std::move(computed_nodes);
            nodes_ptr = &sess->cached_nodes;
        } else {
            nodes_ptr = &computed_nodes;
        }
    }

    // memdec Q35IDLE (RSPP): a decode step runs with the current parity (flipped below); any other graph first gets the state
    // back into the cache buffer
    const bool md_rs_step = (opt_md_idle & HTP_IDLE_RSPP) && sess->md_rs_graph;
    if (opt_md_idle & HTP_IDLE_RSPP) {
        if (!md_rs_step) {
            md_rs_enqueue_sync(sess);
        } else {
            if (!sess->op_batch->empty() && sess->op_batch->md_rs != sess->md_rs_par) sess->flush_batch();
            sess->md_rs_cur = sess->md_rs_par;
            if (sess->op_batch->empty()) sess->op_batch->md_rs = sess->md_rs_par;
        }
    }
    struct md_rs_flip { ggml_hexagon_session * s; bool on; ~md_rs_flip() { if (on) { s->md_rs_par ^= 1u; s->md_rs_cur = s->md_rs_par; } } } md_rf { sess, md_rs_step };

    // memdec: pointers that must be unchanged for a saved batch to be reused
    auto md_collect = [](const std::vector<htp_opnode> & nodes, std::vector<const void *> & out) {
        out.clear();
        for (const auto & node : nodes) {
            for (auto t : node.get_inputs())  { out.push_back(t ? t->data : nullptr); out.push_back(t ? (const void *) t->buffer : nullptr); }
            for (auto t : node.get_outputs()) { out.push_back(t ? t->data : nullptr); out.push_back(t ? (const void *) t->buffer : nullptr); }
        }
    };
    auto & mds = sess->md_saved;
    if (opt_md_reuse && cache_hit && mds.valid && mds.uid == graph->uid && sess->mdev.count <= 1 &&
        sess->op_batch->empty() && !sess->op_batch->md_restored) {
        bool same = true;
        size_t k = 0;
        for (const auto & node : *nodes_ptr) {
            for (auto t : node.get_inputs()) {
                same = same && k + 1 < mds.check.size() && mds.check[k] == (t ? t->data : nullptr) && mds.check[k + 1] == (t ? (const void *) t->buffer : nullptr);
                k += 2;
            }
            for (auto t : node.get_outputs()) {
                same = same && k + 1 < mds.check.size() && mds.check[k] == (t ? t->data : nullptr) && mds.check[k + 1] == (t ? (const void *) t->buffer : nullptr);
                k += 2;
            }
            if (!same) break;
        }
        if (same && k == mds.check.size()) {
            auto * b = sess->op_batch;
            std::copy(mds.bufs.begin(), mds.bufs.end(), b->h_bufs.begin());
            std::copy(mds.tens.begin(), mds.tens.end(), b->h_tens.begin());
            std::copy(mds.hops.begin(), mds.hops.end(), b->h_ops.begin());
            b->n_bufs = mds.n_bufs; b->n_tens = mds.n_tens; b->n_ops = mds.n_ops; b->b_vmem = mds.b_vmem;
            std::swap(b->ops, mds.ops);
            b->md_restored = true;
            b->md_gen      = mds.gen;
            b->md_rs       = sess->md_rs_cur;   // memdec Q35IDLE (RSPP)
            b->md_pf       = md_res;   // memdec
            mds.n_hits++;
            if (opt_md_hosttime) { sess->md_t_gc1 = md_ticks(); }
            return sess->last_error > HTP_STATUS_OK ? GGML_STATUS_FAILED : GGML_STATUS_SUCCESS;
        }
        mds.valid = false;
    }
    const bool     md_start_empty = sess->op_batch->empty() && !sess->op_batch->md_restored;
    const uint64_t md_flush0      = sess->md_n_flush;

    // Queue and execute
    if (opt_md_hosttime > 1) sess->md_t_cp[2] = md_ticks();
    if (md_order_dump_state == 1) {   // node -> batch op map of this decode graph
        md_order_dump_state = 2;
        FILE * f = fopen(getenv("GGML_HEXAGON_MDORDER_DUMP"), "w");
        const unsigned int op0 = sess->op_batch->n_ops;
        if (f) fprintf(f, "N %zu op0 %u\n", nodes_ptr->size(), op0);
        size_t k = 0;
        for (const auto & node : *nodes_ptr) {
            sess->enqueue_op(node);
            if (f) fprintf(f, "%zu %d %d %s %s\n", k, (int) sess->op_batch->n_ops - 1 - (int) op0, (int) node.opcode, node.name.c_str(), node.dst() ? node.dst()->name : "-");
            k++;
        }
        if (f) fclose(f);
        GGML_LOG_INFO("ggml-hex: MDORDER_DUMP: %zu nodes written (batch op base %u)\n", nodes_ptr->size(), op0);
    } else
    for (const auto & node : *nodes_ptr) {
        sess->enqueue_op(node);
    }
    sess->op_batch->md_pf = md_res;   // memdec
    if (opt_md_hosttime > 1) sess->md_t_cp[3] = md_ticks();

    sess->op_batch->md_fuse_pass();   // memdec: before the batch may be saved for reuse
    if (opt_md_reuse) {
        auto * b = sess->op_batch;
        const bool md_save0 = (opt_md_idle & HTP_IDLE_SAVE0) && !cache_hit && nodes_ptr == &sess->cached_nodes && md_decode_graph(graph);   // memdec Q35KV (SAVE0): decode graphs
        if (graph->uid != 0 && (cache_hit || md_save0) && md_start_empty && sess->md_n_flush == md_flush0 && sess->mdev.count <= 1 && !b->empty()) {
            if (!(mds.valid && mds.uid == graph->uid)) {
                mds.bufs.assign(b->h_bufs.begin(), b->h_bufs.begin() + b->n_bufs);
                mds.tens.assign(b->h_tens.begin(), b->h_tens.begin() + b->n_tens);
                mds.hops.assign(b->h_ops.begin(), b->h_ops.begin() + b->n_ops);
                mds.ops = b->ops;
                mds.n_bufs = b->n_bufs; mds.n_tens = b->n_tens; mds.n_ops = b->n_ops; mds.b_vmem = b->b_vmem;
                md_collect(*nodes_ptr, mds.check);
                mds.uid   = graph->uid;
                mds.valid = true;
                mds.gen   = (mds.gen + 1) ? mds.gen + 1 : 1;
                b->md_gen = mds.gen;   // the DSP keeps the plan of this batch under this id
            }
        } else {
            mds.valid = false;
        }
    }
    if (opt_md_hosttime) { sess->md_t_gc1 = md_ticks(); }
    if (opt_md_hosttime > 1 && !cache_hit) {   // memdec Q35KV: where a first conversion spends its time
        auto us = [](int64_t t) { return (double) t / 19.2; };
        GGML_LOG_DEBUG("ggml-hex: memdec-gc n-nodes %d : convert %.1f gdn-pass %.1f to-enqueue %.1f enqueue %.1f fuse+save %.1f us\n", graph->n_nodes,
                       us((int64_t) (sess->md_t_cp[0] - sess->md_t_gc0)), us((int64_t) (sess->md_t_cp[1] - sess->md_t_cp[0])),
                       us((int64_t) (sess->md_t_cp[2] - sess->md_t_cp[1])), us((int64_t) (sess->md_t_cp[3] - sess->md_t_cp[2])),
                       us((int64_t) (sess->md_t_gc1 - sess->md_t_cp[3])));
    }

    if (sess->last_error > HTP_STATUS_OK) {
        return GGML_STATUS_FAILED;
    }

    md_cap_collect(graph);   // GGML_HEXAGON_MDCAPN: remember the K/V cache tensors for the capture after the last step

    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_hexagon_synchronize(ggml_backend_t backend) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);

    HEX_VERBOSE("ggml-hex: %s synchronize\n", sess->c_name());

    // Wait until all pending ops complete
    sess->flush_sync();
    if (sess->last_error > HTP_STATUS_OK) {
        GGML_ABORT("ggml-hex: %s synchronize failed : dsp-error %s\n", sess->c_name(), status_to_str(sess->last_error));
    }
    for (const ggml_tensor * t : sess->md_hash_fa) {   // LLAMA debug: per-head FNV-1a of the FA output (ne[0] = head dim, ne[1] = heads)
        if (!t->buffer) continue;
        std::vector<uint8_t> tmp(ggml_nbytes(t)); ggml_backend_tensor_get(t, tmp.data(), 0, tmp.size());
        const size_t hb = (size_t) t->ne[0] * ggml_type_size(t->type); std::string line;
        for (int64_t h = 0; h < t->ne[1]; h++) { uint64_t x = 1469598103934665603ull; for (size_t c = 0; c < hb; c++) x = (x ^ tmp[(size_t) h * hb + c]) * 1099511628211ull;
            char b[24]; snprintf(b, sizeof b, " %04x", (unsigned) (x & 0xffff)); line += b; }
        GGML_LOG_INFO("memdec-hfa %u %s%s\n", sess->md_hash_n, t->name, line.c_str());
    }
    sess->md_hash_fa.clear();
    if (opt_md_hash && sess->md_hash_t && sess->md_hash_t->buffer) {
        // memdec: bit-exactness check of whole forward passes (compare the hash sequence of two runs)
        const ggml_tensor * t = sess->md_hash_t;
        std::vector<uint8_t> tmp(ggml_nbytes(t));
        ggml_backend_tensor_get(t, tmp.data(), 0, tmp.size());
        uint64_t h = 1469598103934665603ull;
        for (uint8_t c : tmp) { h = (h ^ c) * 1099511628211ull; }
        GGML_LOG_INFO("memdec-hash %u %s %zu %016llx\n", sess->md_hash_n++, t->name, tmp.size(), (unsigned long long) h);
        sess->md_hash_t = nullptr;
    }
}

enum ggml_hexagon_mem_range_type {
    HEXAGON_MEM_RANGE_TYPE_SRC,
    HEXAGON_MEM_RANGE_TYPE_DST,
};

struct ggml_hexagon_mem_range {
    uint64_t pb;
    uint64_t p0;
    uint64_t p1;
    ggml_hexagon_mem_range_type pt;
};

struct ggml_hexagon_mem_ranges {
    std::vector<ggml_hexagon_mem_range> ranges;

    void reset() {
        ranges.clear();
    }

    void add(const ggml_hexagon_mem_range & mr) {
        ranges.push_back(mr);
    }

    bool check(const ggml_hexagon_mem_range & mr) const {
        for (const auto & cmp : ranges) {
            if (mr.pb != cmp.pb) {
                continue;
            }
            if (mr.pt == HEXAGON_MEM_RANGE_TYPE_SRC && cmp.pt == HEXAGON_MEM_RANGE_TYPE_SRC) {
                continue;
            }
            if (mr.p0 < cmp.p1 && mr.p1 > cmp.p0) {
                return false;
            }
        }
        return true;
    }
};

static ggml_hexagon_mem_range ggml_hexagon_mem_range_from_tensor(const ggml_tensor * tensor, ggml_hexagon_mem_range_type pt) {
    const ggml_tensor * base = tensor->view_src ? tensor->view_src : tensor;
    ggml_hexagon_mem_range mr;
    if (tensor->buffer) {
        mr = {
            /*.pb =*/ (uint64_t) tensor->buffer,
            /*.p0 =*/ (uint64_t) tensor->data,
            /*.p1 =*/ (uint64_t) tensor->data + ggml_backend_buft_get_alloc_size(tensor->buffer->buft, tensor),
            /*.pt =*/ pt,
        };
    } else {
        mr = {
            /*.pb =*/ (uint64_t) base,
            /*.p0 =*/ 0,
            /*.p1 =*/ 1024,
            /*.pt =*/ pt,
        };
    }
    return mr;
}

static void ggml_hexagon_mem_ranges_add_node(ggml_hexagon_mem_ranges & mrs, const htp_opnode & node) {
    if (node.is_empty()) return;

    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (node.node->src[i]) {
            mrs.add(ggml_hexagon_mem_range_from_tensor(node.node->src[i], HEXAGON_MEM_RANGE_TYPE_SRC));
        }
    }
    for (const auto * fused : node.fused) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (fused->src[i]) {
                mrs.add(ggml_hexagon_mem_range_from_tensor(fused->src[i], HEXAGON_MEM_RANGE_TYPE_SRC));
            }
        }
    }
    mrs.add(ggml_hexagon_mem_range_from_tensor(node.dst(), HEXAGON_MEM_RANGE_TYPE_DST));
}

static bool ggml_hexagon_mem_ranges_check_node(const ggml_hexagon_mem_ranges & mrs, const htp_opnode & node) {
    if (node.is_empty()) return true;

    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (node.node->src[i]) {
            if (!mrs.check(ggml_hexagon_mem_range_from_tensor(node.node->src[i], HEXAGON_MEM_RANGE_TYPE_SRC))) {
                return false;
            }
        }
    }
    for (const auto * fused : node.fused) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (fused->src[i]) {
                if (!mrs.check(ggml_hexagon_mem_range_from_tensor(fused->src[i], HEXAGON_MEM_RANGE_TYPE_SRC))) {
                    return false;
                }
            }
        }
    }
    return mrs.check(ggml_hexagon_mem_range_from_tensor(node.dst(), HEXAGON_MEM_RANGE_TYPE_DST));
}

static std::vector<int> ggml_hexagon_graph_optimize_reorder(const std::vector<htp_opnode> & nodes) {
    const int n = nodes.size();

    std::vector<int> res;
    res.reserve(n);

    std::vector<bool> used(n, false);

    ggml_hexagon_mem_ranges mrs;

    // The main goal here is to stack the MUL_MAT ops with the same src1 input.
    // This allows us to reuse dynamically quantized src1 in VTCM.

    for (int i0 = 0; i0 < n; i0++) {
        if (used[i0]) {
            continue;
        }

        const auto & node0 = nodes[i0];

        if (!node0.stackable()) {
            res.push_back(i0);
            used[i0] = true;
            continue;
        }

        // that many nodes forward to search for stackable nodes that can reuse VTCM
        constexpr int N_FORWARD = 16;

        std::vector<int> stack;
        stack.push_back(i0);

        mrs.reset();

        for (int i1 = i0 + 1; i1 < i0 + N_FORWARD && i1 < n; i1++) {
            if (used[i1]) {
                continue;
            }

            const auto & node1 = nodes[i1];

            if (node1.stackable() && node1.same_input(node0) && ggml_hexagon_mem_ranges_check_node(mrs, node1)) {
                stack.push_back(i1);
            } else {
                ggml_hexagon_mem_ranges_add_node(mrs, node1);
            }
        }

        for (int idx : stack) {
            res.push_back(idx);
            used[idx] = true;
        }
    }

    return res;
}

// (attention-layer split; GGML_HEXAGON_MDASPLIT=1, default off): in every decode attention layer, move the q projection
// (the MUL_MAT of blk.N.attn_q.weight) and every node between it and the layer's FLASH_ATTN_EXT that depends on it (q norm, RoPE q, views,
// the gate view of Qwen3.5) to just before that FLASH_ATTN_EXT, keeping their order. Effect: k and v stay adjacent and stack into one
// MUL_MAT_NX of two, the k path and the cache writes run before q, and q (a fast consumer) drains the stream backlog those slow ops build
// (sched/tools/attn_split.py variant dev_kvq). The attention RMS norm then has three, so md_fuse_pass leaves it unfolded.
// Dataflow-only move: graph_optimize runs before ggml-alloc, nodes left in place never read a moved node (they are not its descendants).
// Decode graphs only (FA with one query row).
// Mode 2: the moved block goes right after the FIRST of two cache writes (SET_ROWS K) instead of after both (Llama, sr fold off:
// min-peak order of attn_split.py: k path, SET_ROWS K, q, SET_ROWS V, q path, FA).
static int ggml_hexagon_asplit_sink_q(const std::vector<htp_opnode> & nodes, std::vector<int> & order, int mode) {
    auto produce = [](const htp_opnode & n, std::unordered_set<const ggml_tensor *> & s) {
        s.insert(n.node);
        for (auto * f : n.fused) s.insert(f);
    };
    auto reads = [](const htp_opnode & n, const std::unordered_set<const ggml_tensor *> & s) {
        auto chk = [&](const ggml_tensor * t) {
            for (int i = 0; i < GGML_MAX_SRC; i++) {
                for (const ggml_tensor * x = t->src[i]; x; x = x->view_src) {
                    if (s.count(x)) return true;
                }
            }
            for (const ggml_tensor * x = t->view_src; x; x = x->view_src) {
                if (s.count(x)) return true;
            }
            return false;
        };
        if (chk(n.node)) return true;
        for (auto * f : n.fused) if (chk(f)) return true;
        return false;
    };
    int n_moved = 0;
    for (size_t pf = 0; pf < order.size(); pf++) {
        const ggml_tensor * F = nodes[order[pf]].node;
        if (F->op != GGML_OP_FLASH_ATTN_EXT || !F->src[0] || F->src[0]->ne[1] != 1) continue;
        int pq = -1;
        for (int p = (int) pf - 1; p >= 0 && p >= (int) pf - 96; p--) {
            const ggml_tensor * N = nodes[order[p]].node;
            if (N->op == GGML_OP_FLASH_ATTN_EXT) break;
            if (N->op == GGML_OP_MUL_MAT && N->src[0] && strstr(N->src[0]->name, "attn_q.weight")) { pq = p; break; }
        }
        if (pq < 0) continue;
        std::unordered_set<const ggml_tensor *> prod;
        produce(nodes[order[pq]], prod);
        std::vector<int> moved { order[pq] }, kept;
        for (size_t p = pq + 1; p < pf; p++) {
            const htp_opnode & N = nodes[order[p]];
            if (reads(N, prod)) { moved.push_back(order[p]); produce(N, prod); }
            else kept.push_back(order[p]);
        }
        if (kept.empty()) continue;
        size_t cut = kept.size();   // moved block inserted before kept[cut]
        if (mode == 2) {
            std::vector<size_t> sr;
            for (size_t i = 0; i < kept.size(); i++) if (nodes[kept[i]].node->op == GGML_OP_SET_ROWS) sr.push_back(i);
            if (sr.size() >= 2) cut = sr[0] + 1;
        }
        size_t k = pq;
        for (size_t i = 0; i < cut; i++) order[k++] = kept[i];
        for (int x : moved) order[k++] = x;
        for (size_t i = cut; i < kept.size(); i++) order[k++] = kept[i];
        n_moved++;
    }
    return n_moved;
}

// (GGML_HEXAGON_MDASPLIT bit 4): in every decode GDN layer of Qwen3.5, move the z projection (the MUL_MAT of blk.N.attn_gate.weight
// stacked today with attn_qkv into one MUL_MAT_NX) and its view chain to just before its first compute consumer (the gated norm), i.e.
// after the conv / prep / state update. z is a fast consumer; the state update is the slow one (sched/tools/gdn_zsplit.py).
// Dataflow-only move as above; decode graphs only (the graph holds a decode FLASH_ATTN_EXT or the z MUL_MAT has one column).
static bool ggml_hexagon_is_view_op(enum ggml_op op) {
    return op == GGML_OP_RESHAPE || op == GGML_OP_VIEW || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

static int ggml_hexagon_asplit_sink_z(const std::vector<htp_opnode> & nodes, std::vector<int> & order) {
    auto produce = [](const htp_opnode & n, std::unordered_set<const ggml_tensor *> & s) {
        s.insert(n.node);
        for (auto * f : n.fused) s.insert(f);
    };
    auto reads = [](const htp_opnode & n, const std::unordered_set<const ggml_tensor *> & s) {
        auto chk = [&](const ggml_tensor * t) {
            for (int i = 0; i < GGML_MAX_SRC; i++) {
                for (const ggml_tensor * x = t->src[i]; x; x = x->view_src) if (s.count(x)) return true;
            }
            for (const ggml_tensor * x = t->view_src; x; x = x->view_src) if (s.count(x)) return true;
            return false;
        };
        if (chk(n.node)) return true;
        for (auto * f : n.fused) if (chk(f)) return true;
        return false;
    };
    int n_moved = 0;
    for (size_t pz = 0; pz < order.size(); pz++) {
        const ggml_tensor * Z = nodes[order[pz]].node;
        if (Z->op != GGML_OP_MUL_MAT || !Z->src[0] || !(strstr(Z->src[0]->name, "attn_gate.weight") || strstr(Z->src[0]->name, "attn_qgate.wrows")) || !Z->src[1] || Z->src[1]->ne[1] != 1) continue;
        std::unordered_set<const ggml_tensor *> prod;
        produce(nodes[order[pz]], prod);
        std::vector<int> moved { order[pz] }, kept;
        size_t pc = pz + 1;
        for (; pc < order.size() && pc < pz + 160; pc++) {
            const htp_opnode & N = nodes[order[pc]];
            if (!reads(N, prod)) { kept.push_back(order[pc]); continue; }
            if (ggml_hexagon_is_view_op(N.node->op) && N.fused.empty()) { moved.push_back(order[pc]); produce(N, prod); continue; }
            break;   // first compute consumer
        }
        if (pc >= order.size() || pc >= pz + 160 || kept.empty()) continue;
        size_t k = pz;
        for (int x : kept)  order[k++] = x;
        for (int x : moved) order[k++] = x;
        pz = k - 1;
        n_moved++;
    }
    return n_moved;
}

// (GGML_HEXAGON_MDZHOIST=1, diagnostic, default off): in every decode GDN layer move the z projection (MUL_MAT of attn_gate.weight
// one column) from after the layer's GATED_DELTA_NET to just before it, before graph allocation. With the head-group split (MDGDNHG) an
// offline order (MDORDER) may then place z between the group delta-net ops: allocated before the GDN op, z cannot alias the GDN inputs.
// Dataflow-only move: z reads only the attention norm output, produced before the GDN op; nothing between the GDN op and z reads z.
static int ggml_hexagon_zhoist(const std::vector<htp_opnode> & nodes, std::vector<int> & order) {
    int n_moved = 0;
    for (size_t pz = 0; pz < order.size(); pz++) {
        const ggml_tensor * Z = nodes[order[pz]].node;
        if (Z->op != GGML_OP_MUL_MAT || !Z->src[0] || !strstr(Z->src[0]->name, "attn_gate.weight") || !Z->src[1] || Z->src[1]->ne[1] != 1) continue;
        int pg = -1;
        for (int p = (int) pz - 1; p >= 0 && p >= (int) pz - 32; p--) {
            if (nodes[order[p]].node->op == GGML_OP_GATED_DELTA_NET) { pg = p; break; }
        }
        if (pg < 0) continue;
        bool ok = true;   // z's sources must not be produced in (pg, pz)
        for (int p = pg; p < (int) pz && ok; p++) {
            const htp_opnode & N = nodes[order[p]];
            for (int i = 0; i < GGML_MAX_SRC && ok; i++) {
                for (const ggml_tensor * x = Z->src[i]; x; x = x->view_src) {
                    if (x == N.node) ok = false;
                    for (auto * f : N.fused) if (x == f) ok = false;
                }
            }
        }
        if (!ok) continue;
        const int z = order[pz];
        for (int p = (int) pz; p > pg; p--) order[p] = order[p - 1];
        order[pg] = z;
        n_moved++;
    }
    return n_moved;
}

static void ggml_backend_hexagon_graph_optimize(ggml_backend_t backend, ggml_cgraph * gf, ggml_backend_graph_optimize_params * params) {
    GGML_UNUSED(params);

    // memdec GDNHG (GGML_HEXAGON_MDGDNHG >= 2, md-gdnhg.h): the head-group split runs the later groups' GEMV slices and conv steps after
    // the first group's delta-net op, so the attention norm output and the attn_qkv output must stay allocated until the
    // GATED_DELTA_NET node of their layer (allocation dependencies; decode GDN layers only)
    {
        static const int hg = [] { const char * e = getenv("GGML_HEXAGON_MDGDNHG"); return e ? atoi(e) : 0; }();
        if (hg >= 2 && params && params->add_alloc_dep) {
            auto base = [](ggml_tensor * t) { while (t && t->view_src) t = t->view_src; return t; };
            int n_dep = 0;
            for (int i = 0; i < gf->n_nodes; i++) {
                ggml_tensor * D = gf->nodes[i];
                if (D->op != GGML_OP_GATED_DELTA_NET || !D->src[2] || D->src[2]->ne[2] != 1) continue;
                ggml_tensor * S = base(D->src[2]);
                if (S && S->op == GGML_OP_UNARY) S = S->src[0];
                if (!S || S->op != GGML_OP_SSM_CONV || !S->src[0] || S->src[0]->op != GGML_OP_CONCAT) continue;
                ggml_tensor * Mq = base(S->src[0]->src[1]);
                if (!Mq || Mq->op != GGML_OP_MUL_MAT || !Mq->src[1]) continue;
                params->add_alloc_dep(params->user_data, Mq, D);
                params->add_alloc_dep(params->user_data, Mq->src[1], D);
                n_dep++;
            }
            static int logged = 0;
            if (n_dep && logged++ < 2) GGML_LOG_INFO("ggml-hex: memdec-gdnhg: attn_qkv output and its activation kept allocated up to the GDN op in %d layers\n", n_dep);
        }
    }
    // (GGML_HEXAGON_MDZDEP=1, diagnostic, default off): keep every source of a decode GDN op allocated up to the layer's z projection
    // (the MUL_MAT of attn_gate.weight that follows it), so z's output cannot reuse their memory and an offline order (MDORDER) may run z
    // between the head-group delta-net ops. Allocation only: node order and fusion unchanged.
    {
        static const int zd = [] { const char * e = getenv("GGML_HEXAGON_MDZDEP"); return e ? atoi(e) : 0; }();
        if (zd && params && params->add_alloc_dep) {
            auto base = [](ggml_tensor * t) { while (t && t->view_src) t = t->view_src; return t; };
            int n_dep = 0;
            for (int i = 0; i < gf->n_nodes; i++) {
                ggml_tensor * D = gf->nodes[i];
                if (D->op != GGML_OP_GATED_DELTA_NET || !D->src[2] || D->src[2]->ne[2] != 1) continue;
                ggml_tensor * Z = nullptr;
                for (int j = i + 1; j < gf->n_nodes && j < i + 48; j++) {
                    ggml_tensor * N = gf->nodes[j];
                    if (N->op == GGML_OP_GATED_DELTA_NET) break;
                    if (N->op == GGML_OP_MUL_MAT && N->src[0] && strstr(N->src[0]->name, "attn_gate.weight")) { Z = N; break; }
                }
                if (!Z) continue;
                for (int k = 0; k < GGML_MAX_SRC; k++) {
                    ggml_tensor * S = base(D->src[k]);
                    if (S && !(S->flags & GGML_TENSOR_FLAG_PARAM) && S->buffer == nullptr) params->add_alloc_dep(params->user_data, S, Z);
                }
                n_dep++;
            }
            static int logged = 0;
            if (n_dep && logged++ < 2) GGML_LOG_INFO("ggml-hex: MDZDEP: GDN sources kept allocated up to the z projection in %d layers\n", n_dep);
        }
    }

    const int n = gf->n_nodes;

    constexpr int MAX_FUSE = 16;

    enum ggml_op ops[MAX_FUSE];

    std::vector<htp_opnode> nodes;
    nodes.reserve(gf->n_nodes);

    // Pack nodes for reordering
    for (int i = 0; i < n; i++) {
        htp_opnode node(HTP_OP_INVALID, gf->nodes[i]);

        // fuse only ops that start with these operations
        // can be expanded when needed
        if (node.op() == GGML_OP_ADD ||
            node.op() == GGML_OP_NORM ||
            node.op() == GGML_OP_RMS_NORM) {
            ops[0] = node.op();

            int f = i + 1;
            while (f < n && f < i + MAX_FUSE) {
                // conservatively allow fusing only these ops
                // can be expanded when needed
                if (gf->nodes[f]->op != GGML_OP_ADD &&
                    gf->nodes[f]->op != GGML_OP_MUL &&
                    gf->nodes[f]->op != GGML_OP_NORM &&
                    gf->nodes[f]->op != GGML_OP_RMS_NORM) {
                    break;
                }
                ops[f - i] = gf->nodes[f]->op;
                f++;
            }

            f -= i;
            for (; f > 1; f--) {
                if (ggml_can_fuse(gf, i, ops, f)) {
                    break;
                }
            }

            // add the fused tensors into the node info so we can unfuse them later
            for (int k = 1; k < f; k++) {
                ++i;

                // the .dst() becomes the last fused tensor
                node.add_fused(gf->nodes[i]);
            }
        }

        nodes.push_back(std::move(node));
    }

    auto order = ggml_hexagon_graph_optimize_reorder(nodes);

    {   // GGML_HEXAGON_MDASPLIT bits 0-1 = attention mode (ggml_hexagon_asplit_sink_q), bit 2 = GDN z (ggml_hexagon_asplit_sink_z)
        static const int asplit = [] { const char * v = getenv("GGML_HEXAGON_MDASPLIT"); return v ? atoi(v) : 0; }();
        if (asplit & 3) {   // 1: q after both cache writes, 2: q between SET_ROWS K and V
            const int nm = ggml_hexagon_asplit_sink_q(nodes, order, asplit & 3);
            static int logged = 0;
            if (nm && logged < 2) { logged++; GGML_LOG_INFO("ggml-hex: MDASPLIT: q projection moved after the k path / cache writes in %d attention layers (graph of %d nodes)\n", nm, n); }
        }
        if (asplit & 4) {
            const int nz = ggml_hexagon_asplit_sink_z(nodes, order);
            static int logged_z = 0;
            if (nz && logged_z < 2) { logged_z++; GGML_LOG_INFO("ggml-hex: MDASPLIT: z projection moved after the state update in %d GDN layers (graph of %d nodes)\n", nz, n); }
        }
    }
    {   // GGML_HEXAGON_MDZHOIST
        static const int zh = [] { const char * v = getenv("GGML_HEXAGON_MDZHOIST"); return v ? atoi(v) : 0; }();
        if (zh) {
            const int nz = ggml_hexagon_zhoist(nodes, order);
            static int logged = 0;
            if (nz && logged < 2) { logged++; GGML_LOG_INFO("ggml-hex: MDZHOIST: z projection moved before the GDN op in %d layers (graph of %d nodes)\n", nz, n); }
        }
    }

    // unfuse
    {
        int j = 0;
        for (const auto i : order) {
            const auto & node = nodes[i];

            gf->nodes[j++] = node.node;

            for (auto * fused : node.fused) {
                gf->nodes[j++] = fused;
            }
        }
    }

    GGML_UNUSED(backend);
}

static uint64_t ggml_hexagon_session_key(const ggml_hexagon_session * sess) {
    return ((uint64_t) (uint32_t) sess->phys_idx << 32) | (uint32_t) sess->virt_idx;
}

static bool ggml_hexagon_cpy_tensor_async_phys(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    auto sess_src = static_cast<ggml_hexagon_session *>(backend_src->context);
    auto sess_dst = static_cast<ggml_hexagon_session *>(backend_dst->context);

    sess_src->mmap_tensor(src);
    auto sbuf_dst = sess_dst->mmap_tensor(dst);

    if (!sess_src->clone_buffer(sbuf_dst)) { return false; }

    const uint64_t src_key = ggml_hexagon_session_key(sess_src);
    auto & fence_slot = sess_dst->cpy_fence_slots[src_key];
    if (!fence_slot) {
        fence_slot = (volatile uint32_t *) sess_dst->alloc_fence(1);
    }

    if (!sess_src->clone_buffer(sess_dst->fence_buf)) { return false; }

    if (++sess_dst->fence_seq == 0) sess_dst->fence_seq = 1;
    uint32_t fence_seq = sess_dst->fence_seq;

    HEX_VERBOSE("ggml-hex: %s cpy-tensor-async %s -> %s size %zu : seq 0x%x\n",
                sess_dst->name.c_str(), src->name, dst->name, ggml_nbytes(src), fence_seq);

    // dummy fence extra (must be static)
    static ggml_hexagon_tensor_extra fence_extra { {}, 0, GGML_HEXAGON_TENSOR_FENCE };

    ggml_tensor fence_tensor {};
    fence_tensor.buffer = &sess_dst->fence_buf->backend_buffer;
    fence_tensor.extra  = &fence_extra;
    fence_tensor.data   = (void *) fence_slot;
    fence_tensor.type   = GGML_TYPE_I32;
    fence_tensor.ne[0]  = 1;
    fence_tensor.ne[1]  = 1;
    fence_tensor.ne[2]  = 1;
    fence_tensor.ne[3]  = 1;
    fence_tensor.nb[0]  = sizeof(int32_t);
    fence_tensor.nb[1]  = sizeof(int32_t);
    fence_tensor.nb[2]  = sizeof(int32_t);
    fence_tensor.nb[3]  = sizeof(int32_t);
    fence_tensor.op     = GGML_OP_NONE;

    sess_src->enqueue_cpy(src, dst, &fence_tensor, fence_seq);
    sess_dst->enqueue_fence(&fence_tensor, fence_seq, /* wait = */ true);

    sess_dst->add_peer(sess_src);

    return true;
}

static bool ggml_hexagon_cpy_tensor_async_virt(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    auto sess_src = static_cast<ggml_hexagon_session *>(backend_src->context);
    auto sess_dst = static_cast<ggml_hexagon_session *>(backend_dst->context);

    auto sbuf_src = sess_src->mmap_tensor(src);
    sess_dst->mmap_tensor(dst);

    if (!sess_dst->clone_buffer(sbuf_src)) { return false; }

    HEX_VERBOSE("ggml-hex: %s cpy-tensor-async %s -> %s size %zu\n",
                sess_dst->name.c_str(), src->name, dst->name, ggml_nbytes(src));

    sess_dst->enqueue_cpy(src, dst);
    sess_dst->add_peer(sess_src);

    return true;
}

static bool ggml_backend_hexagon_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    if (!ggml_backend_is_hexagon(backend_src) || !ggml_backend_is_hexagon(backend_dst)) {
        return false;
    }

    // FIXME: ggml-meta needs to call init_tensor on auxiliary tensors
    if (!dst->extra) {
        ggml_backend_buffer_init_tensor(dst->buffer, dst);
    }

    auto * dst_extra = static_cast<ggml_hexagon_tensor_extra *>(dst->extra);
    const auto * src_extra = static_cast<const ggml_hexagon_tensor_extra *>(src->extra);
    dst_extra->flags = src_extra->flags & ~GGML_HEXAGON_TENSOR_FUSEABLE;

    auto sess_src = static_cast<ggml_hexagon_session *>(backend_src->context);
    auto sess_dst = static_cast<ggml_hexagon_session *>(backend_dst->context);

    if (sess_src == sess_dst) {
        HEX_VERBOSE("ggml-hex: %s cpy-tensor-async %s -> %s size %zu\n", sess_dst->name.c_str(), src->name, dst->name, ggml_nbytes(src));
        sess_src->enqueue_cpy(src, dst);
        return true;
    }

    if (sess_src->phys_idx != sess_dst->phys_idx)
        return ggml_hexagon_cpy_tensor_async_phys(backend_src, backend_dst, src, dst);

    return ggml_hexagon_cpy_tensor_async_virt(backend_src, backend_dst, src, dst);
}

static ggml_backend_event_t ggml_backend_hexagon_device_event_new(ggml_backend_dev_t dev) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    auto sess    = dev_ctx->session();

    ggml_hexagon_event * hex_event = new ggml_hexagon_event();
    hex_event->fence_sess = sess;
    hex_event->sess       = sess;
    hex_event->fence_slot = (volatile uint32_t *) sess->alloc_fence(1);

    static ggml_hexagon_tensor_extra fence_extra { {}, 0, GGML_HEXAGON_TENSOR_FENCE };
    hex_event->fence_tensor.buffer = &sess->fence_buf->backend_buffer;
    hex_event->fence_tensor.extra  = &fence_extra;
    hex_event->fence_tensor.data   = (void *) hex_event->fence_slot;
    hex_event->fence_tensor.type   = GGML_TYPE_I32;
    hex_event->fence_tensor.ne[0]  = 1;
    hex_event->fence_tensor.ne[1]  = 1;
    hex_event->fence_tensor.ne[2]  = 1;
    hex_event->fence_tensor.ne[3]  = 1;
    hex_event->fence_tensor.nb[0]  = sizeof(int32_t);
    hex_event->fence_tensor.nb[1]  = sizeof(int32_t);
    hex_event->fence_tensor.nb[2]  = sizeof(int32_t);
    hex_event->fence_tensor.nb[3]  = sizeof(int32_t);
    hex_event->fence_tensor.op     = GGML_OP_NONE;

    HEX_VERBOSE("ggml-hex: %s event-new : event %p fence %p\n", ggml_backend_dev_name(dev), (void *)hex_event, (void *)hex_event->fence_slot);

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ hex_event,
    };
}

static void ggml_hexagon_event_synchronize(ggml_backend_dev_t dev, ggml_hexagon_event * hex_event) {
    if (hex_event->seq == 0) {
        return;
    }

    HEX_VERBOSE("ggml-hex: %s event-synchronize : event %p seq 0x%x fence %p\n",
                ggml_backend_dev_name(dev), (void *)hex_event, hex_event->seq, (void *)hex_event->fence_slot);

    auto * fence = reinterpret_cast<const volatile std::atomic<uint32_t> *>(hex_event->fence_slot);

    if ((int32_t)(fence[0].load(std::memory_order_relaxed) - hex_event->seq) < 0) {
        hex_event->sess->flush_async();
    }

    while (true) {
        if ((int32_t)(fence[0].load(std::memory_order_acquire) - hex_event->seq) >= 0) {
            uint32_t status = fence[1].load(std::memory_order_acquire);
            if (status > HTP_STATUS_OK) {
                GGML_ABORT("ggml-hex: %s event-synchronize failed : dsp-error %s\n",
                           hex_event->sess->c_name(), status_to_str(status));
            }
            break;
        }
        std::this_thread::yield();
    }
}

static void ggml_backend_hexagon_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    auto * hex_event = static_cast<ggml_hexagon_event *>(event->context);
    ggml_hexagon_event_synchronize(dev, hex_event);
    HEX_VERBOSE("ggml-hex: %s event-free : event %p\n", ggml_backend_dev_name(dev), (void *)hex_event);
    hex_event->fence_sess->free_fence((void *) hex_event->fence_slot, 1);
    delete hex_event;
    delete event;
}

static void ggml_backend_hexagon_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    auto * hex_event = static_cast<ggml_hexagon_event *>(event->context);
    ggml_hexagon_event_synchronize(dev, hex_event);
}

static void ggml_backend_hexagon_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    auto hex_event = static_cast<ggml_hexagon_event *>(event->context);

    if (++sess->fence_seq == 0) sess->fence_seq = 1;
    hex_event->sess = sess;
    hex_event->seq  = sess->fence_seq;

    sess->enqueue_fence(&hex_event->fence_tensor, hex_event->seq, /* wait = */ false);

    HEX_VERBOSE("ggml-hex: %s event-record : event %p seq 0x%x fence %p\n",
                sess->c_name(), (void *)hex_event, hex_event->seq, (void *)hex_event->fence_slot);
}

static void ggml_backend_hexagon_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    auto hex_event = static_cast<ggml_hexagon_event *>(event->context);

    if (hex_event->seq == 0) {
        return;
    }

    HEX_VERBOSE("ggml-hex: %s event-wait : event %p seq 0x%x fence %p\n",
                sess->c_name(), (void *)hex_event, hex_event->seq, (void *)hex_event->fence_slot);

    // same physical NPU runs sequentially in FIFO order
    if (sess->phys_idx == hex_event->sess->phys_idx) {
        if (sess != hex_event->sess) {
            sess->add_peer(hex_event->sess);
        }
        return;
    }

    sess->clone_buffer(hex_event->fence_sess->fence_buf);
    sess->add_peer(hex_event->sess);
    sess->enqueue_fence(&hex_event->fence_tensor, hex_event->seq, /* wait = */ true);
}

static void ggml_backend_hexagon_set_tensor_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    HEX_VERBOSE("ggml-hex: %s set-tensor-async %s : data %p offset %zu size %zu usage %d\n",
                sess->c_name(), tensor->name, data, offset, size, tensor->buffer ? (int) tensor->buffer->usage : -1);
    ggml_backend_tensor_set(tensor, data, offset, size);
}

static void ggml_backend_hexagon_get_tensor_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    HEX_VERBOSE("ggml-hex: %s get-tensor-async %s : data %p offset %zu size %zu usage %d\n",
                sess->c_name(), tensor->name, data, offset, size, tensor->buffer ? (int) tensor->buffer->usage : -1);
    sess->flush_sync();
    if (sess->last_error > HTP_STATUS_OK) {
        GGML_ABORT("ggml-hex: %s get-tensor-async failed : dsp-error %s\n", sess->c_name(), status_to_str(sess->last_error));
    }
    ggml_backend_tensor_get(tensor, data, offset, size);
}

static void ggml_backend_hexagon_set_tensor_2d_async(ggml_backend_t backend,
                                                     struct ggml_tensor * tensor,
                                                     const void * data,
                                                     size_t offset,
                                                     size_t size,
                                                     size_t n_copies,
                                                     size_t stride_tensor,
                                                     size_t stride_data) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    HEX_VERBOSE("ggml-hex: %s set-tensor-2d-async %s : data %p offset %zu size %zu n_copies %zu stride_tensor %zu stride_data %zu usage %d\n",
                sess->c_name(), tensor->name, data, offset, size, n_copies, stride_tensor, stride_data, tensor->buffer ? (int) tensor->buffer->usage : -1);
    ggml_backend_tensor_set_2d(tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

static void ggml_backend_hexagon_get_tensor_2d_async(ggml_backend_t backend,
                                                     const struct ggml_tensor * tensor,
                                                     void * data,
                                                     size_t offset,
                                                     size_t size,
                                                     size_t n_copies,
                                                     size_t stride_tensor,
                                                     size_t stride_data) {
    auto sess = static_cast<ggml_hexagon_session *>(backend->context);
    HEX_VERBOSE("ggml-hex: %s get-tensor-2d-async %s : data %p offset %zu size %zu n_copies %zu stride_tensor %zu stride_data %zu usage %d\n",
                sess->c_name(), tensor->name, data, offset, size, n_copies, stride_tensor, stride_data, tensor->buffer ? (int) tensor->buffer->usage : -1);
    sess->flush_sync();
    if (sess->last_error > HTP_STATUS_OK) {
        GGML_ABORT("ggml-hex: %s get-tensor-2d-async failed : dsp-error %s\n", sess->c_name(), status_to_str(sess->last_error));
    }
    ggml_backend_tensor_get_2d(tensor, data, offset, size, n_copies, stride_tensor, stride_data);
}

static struct ggml_backend_i hexagon_backend_i = {
    /* .get_name                = */ ggml_backend_hexagon_name,
    /* .free                    = */ ggml_backend_hexagon_free,
    /* .set_tensor_async        = */ ggml_backend_hexagon_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_hexagon_get_tensor_async,
    /* .set_tensor_2d_async     = */ ggml_backend_hexagon_set_tensor_2d_async,
    /* .get_tensor_2d_async     = */ ggml_backend_hexagon_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_hexagon_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_hexagon_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_hexagon_graph_compute,
    /* .event_record            = */ ggml_backend_hexagon_event_record,
    /* .event_wait              = */ ggml_backend_hexagon_event_wait,
    /* .graph_optimize          = */ ggml_backend_hexagon_graph_optimize,
};

static ggml_guid_t ggml_backend_hexagon_guid() {
    static ggml_guid guid = { 0x7b, 0x57, 0xdc, 0xaf, 0xde, 0x12, 0x1d, 0x49,
                              0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11 };
    return &guid;
}

bool ggml_backend_is_hexagon(ggml_backend_t backend) {
    return backend && backend->iface.get_name == ggml_backend_hexagon_name;
}

// device interface

static ggml_backend_t ggml_backend_hexagon_device_init(ggml_backend_dev_t dev, const char * params) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    auto sess    = dev_ctx->session();

    return new ggml_backend{
        /* .guid      = */ ggml_backend_hexagon_guid(),
        /* .interface = */ hexagon_backend_i,
        /* .device    = */ dev,
        /* .context   = */ sess,
    };

    GGML_UNUSED(params);
}

static const char * ggml_backend_hexagon_device_get_name(ggml_backend_dev_t dev) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    return dev_ctx->c_name();

    GGML_UNUSED(dev);
}

static const char * ggml_backend_hexagon_device_get_description(ggml_backend_dev_t dev) {
    return "Hexagon";
    GGML_UNUSED(dev);
}

static void ggml_backend_hexagon_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    *free  = opt_mbuf_total;
    *total = opt_mbuf_total;

    GGML_UNUSED(dev);
}

static enum ggml_backend_dev_type ggml_backend_hexagon_device_get_type(ggml_backend_dev_t dev) {
    return GGML_BACKEND_DEVICE_TYPE_GPU;

    GGML_UNUSED(dev);
}

static void ggml_backend_hexagon_device_get_props(ggml_backend_dev_t dev, struct ggml_backend_dev_props * props) {
    props->name        = ggml_backend_hexagon_device_get_name(dev);
    props->description = ggml_backend_hexagon_device_get_description(dev);
    props->type        = ggml_backend_hexagon_device_get_type(dev);
    ggml_backend_hexagon_device_get_memory(dev, &props->memory_free, &props->memory_total);
    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ false,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ true,
        /* .mmap_support          = */ false,
    };
}

static ggml_backend_buffer_type_t ggml_backend_hexagon_device_get_buffer_type(ggml_backend_dev_t dev) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    return &dev_ctx->buffer_type;
}

static ggml_backend_buffer_type_t ggml_backend_hexagon_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    if (!opt_hostbuf) {
        return NULL;
    }
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    return &dev_ctx->host_buffer_type;
}

static bool ggml_hexagon_supported_cpy(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    struct htp_copy_kernel_params kparams;
    return ggml_hexagon_precompute_cpy_params(sess, op, &kparams);
}

static bool ggml_hexagon_supported_cont(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    struct htp_copy_kernel_params kparams;
    return ggml_hexagon_precompute_cpy_params(sess, op, &kparams);
}

static bool ggml_hexagon_supported_repeat(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    GGML_UNUSED(sess);
    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    // Support f32 and f16
    if (src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) return false;

    // src and dst must be the same type
    if (src0->type != dst->type) return false;

    // dst dims must be multiples of src dims
    if (dst->ne[0] % src0->ne[0] != 0) return false;
    if (dst->ne[1] % src0->ne[1] != 0) return false;
    if (dst->ne[2] % src0->ne[2] != 0) return false;
    if (dst->ne[3] % src0->ne[3] != 0) return false;

    // require contiguous tensors (no transposition)
    if (ggml_is_transposed(src0) || ggml_is_transposed(dst)) return false;

    return true;
}

static bool ggml_hexagon_supported_concat(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    struct htp_concat_kernel_params kparams;
    return ggml_hexagon_precompute_concat_params(sess, op, &kparams);
}

static bool ggml_hexagon_supported_fill(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    const struct ggml_tensor * dst = op;

    if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16) {
        return false;
    }

    return true;
    GGML_UNUSED(sess);
}

static bool ggml_hexagon_supported_roll(const struct ggml_hexagon_session * sess, const struct ggml_tensor * op) {
    GGML_UNUSED(sess);

    const struct ggml_tensor * src0 = op->src[0];
    const struct ggml_tensor * dst  = op;

    if (src0->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    if (!ggml_are_same_shape(src0, dst)) {
        return false;
    }

    if (src0->nb[0] != ggml_type_size(src0->type) || dst->nb[0] != ggml_type_size(dst->type)) {
        return false;
    }

    if (!ggml_is_contiguous(dst)) {
        return false;
    }

    return true;
}

static bool ggml_backend_hexagon_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    auto sess    = dev_ctx->session();

    // reject ops that match the filter
    if (opt_opfilter && std::regex_match(ggml_op_desc(op), *opt_opfilter)) {
        return false;
    }

    bool supp = false;
    switch (op->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            supp = true;
            break;

        case GGML_OP_MUL:
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_DIV:
            supp = ggml_hexagon_supported_binary(sess, op);
            break;

        case GGML_OP_MUL_MAT:
            supp = ggml_hexagon_supported_mul_mat(sess, op);
            break;

        case GGML_OP_MUL_MAT_ID:
            supp = ggml_hexagon_supported_mul_mat_id(sess, op);
            break;

        case GGML_OP_ADD_ID:
            supp = ggml_hexagon_supported_add_id(sess, op);
            break;

        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_SCALE:
        case GGML_OP_CLAMP:
        case GGML_OP_LEAKY_RELU:
            supp = ggml_hexagon_supported_unary(sess, op);
            break;

        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
            supp = ggml_hexagon_supported_unary(sess, op);
            break;

        case GGML_OP_SUM:
            supp = ggml_hexagon_supported_sum(sess, op);
            break;

        case GGML_OP_SUM_ROWS:
            supp = ggml_hexagon_supported_sum_rows(sess, op);
            break;

        case GGML_OP_ARGMAX:
            supp = ggml_hexagon_supported_argmax(sess, op);
            break;

        case GGML_OP_POOL_2D:
            supp = ggml_hexagon_supported_pool_2d(sess, op);
            break;

        case GGML_OP_POOL_1D:
            supp = ggml_hexagon_supported_pool_1d(sess, op);
            break;

        case GGML_OP_SOFT_MAX:
            supp = ggml_hexagon_supported_softmax(sess, op);
            break;

        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_STEP:
                    supp = ggml_hexagon_supported_unary(sess, op);
                    break;
                default:
                    supp = false;
                    break;
            }
            break;

        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_GEGLU_ERF:
                    supp = ggml_hexagon_supported_activations(sess, op);
                    break;
                default:
                    supp = false;
                    break;
            }
            break;

        case GGML_OP_ROPE:
            supp = ggml_hexagon_supported_rope(sess, op);
            break;

        case GGML_OP_FLASH_ATTN_EXT:
            supp = ggml_hexagon_supported_flash_attn_ext(sess, op);
            break;

        case GGML_OP_SET_ROWS:
            supp = ggml_hexagon_supported_set_rows(sess, op);
            break;

        case GGML_OP_GET_ROWS:
            supp = ggml_hexagon_supported_get_rows(sess, op);
            break;

        case GGML_OP_DUP:
        case GGML_OP_CPY:
            supp = ggml_hexagon_supported_cpy(sess, op);
            break;

        case GGML_OP_CONT:
            supp = ggml_hexagon_supported_cont(sess, op);
            break;

        case GGML_OP_REPEAT:
            supp = ggml_hexagon_supported_repeat(sess, op);
            break;

        case GGML_OP_ARGSORT:
            supp = ggml_hexagon_supported_argsort(sess, op);
            break;

        case GGML_OP_TOP_K:
            supp = ggml_hexagon_supported_top_k(sess, op);
            break;

        case GGML_OP_SSM_CONV:
            supp = ggml_hexagon_supported_ssm_conv(sess, op);
            break;

        case GGML_OP_IM2COL:
            supp = ggml_hexagon_supported_im2col(sess, op);
            break;

        case GGML_OP_GATED_DELTA_NET:
            supp = ggml_hexagon_supported_gated_delta_net(sess, op);
            break;

        case GGML_OP_CUMSUM:
            supp = ggml_hexagon_supported_cumsum(sess, op);
            break;

        case GGML_OP_CONCAT:
            supp = ggml_hexagon_supported_concat(sess, op);
            break;

        case GGML_OP_FILL:
            supp = ggml_hexagon_supported_fill(sess, op);
            break;

        case GGML_OP_DIAG:
            supp = ggml_hexagon_supported_diag(sess, op);
            break;

        case GGML_OP_SOLVE_TRI:
            supp = ggml_hexagon_supported_solve_tri(sess, op);
            break;

        case GGML_OP_TRI:
            supp = ggml_hexagon_supported_tri(sess, op);
            break;

        case GGML_OP_PAD:
            supp = ggml_hexagon_supported_pad(sess, op);
            break;

        case GGML_OP_ROLL:
            supp = ggml_hexagon_supported_roll(sess, op);
            break;

        default:
            break;
    }

    ggml_hexagon_dump_op_supp(sess->name, op, supp);
    return supp;
}

static bool ggml_backend_hexagon_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);

    bool supp = (buft == &dev_ctx->host_buffer_type) || (buft == &dev_ctx->buffer_type);

    HEX_VERBOSE("ggml-hex: %s device-supports-buft %s %s\n", dev_ctx->c_name(), ggml_backend_buft_name(buft), supp ? "yes" : "no");
    return supp;
}

static const struct ggml_backend_device_i ggml_backend_hexagon_device_i = {
    /* .get_name             = */ ggml_backend_hexagon_device_get_name,
    /* .get_description      = */ ggml_backend_hexagon_device_get_description,
    /* .get_memory           = */ ggml_backend_hexagon_device_get_memory,
    /* .get_type             = */ ggml_backend_hexagon_device_get_type,
    /* .get_props            = */ ggml_backend_hexagon_device_get_props,
    /* .init_backend         = */ ggml_backend_hexagon_device_init,
    /* .get_buffer_type      = */ ggml_backend_hexagon_device_get_buffer_type,
    /* .get_host_buffer_type = */ ggml_backend_hexagon_device_get_host_buffer_type,
    /* .buffer_from_host_ptr = */ NULL,  // ggml_backend_hexagon_device_buffer_from_ptr,
    /* .supports_op          = */ ggml_backend_hexagon_device_supports_op,
    /* .supports_buft        = */ ggml_backend_hexagon_device_supports_buft,
    /* .offload_op           = */ NULL,  // ggml_backend_hexagon_device_offload_op,
    /* .event_new            = */ ggml_backend_hexagon_device_event_new,
    /* .event_free           = */ ggml_backend_hexagon_device_event_free,
    /* .event_synchronize    = */ ggml_backend_hexagon_device_event_synchronize,
};

//** backend registry

ggml_hexagon_registry::ggml_hexagon_registry(ggml_backend_reg_t reg) {
    GGML_LOG_INFO("ggml-hex: Hexagon backend (experimental) : allocating new registry : ndev %zu\n", opt_ndev);

    GGML_LOG_INFO("ggml-hex: Hexagon Arch version v%d, DMA64 %s\n", opt_arch, opt_dma64 ? "enabled" : "disabled");

    // Create devices
    for (size_t i = 0; i < opt_ndev; i++) {
        const auto & cfg = opt_device_configs[i];
        if (cfg.mdev_group.empty()) {
            GGML_LOG_INFO("ggml-hex: device %zu: %s (phys=%d, virt=%d, domain=%s:%d)\n",
                          i, cfg.name.c_str(), cfg.physical_idx, cfg.virtual_idx, cfg.domain_name.c_str(), cfg.domain_id);
        } else {
            std::string peers_str;
            for (const auto & p : cfg.mdev_group) {
                if (!peers_str.empty()) peers_str += ", ";
                peers_str += p.name + " (phys=" + std::to_string(p.physical_idx) + ")";
            }
            GGML_LOG_INFO("ggml-hex: device %zu: %s (phys=%d, virt=%d, domain=%s:%d) [mdev peers: %s]\n",
                          i, cfg.name.c_str(), cfg.physical_idx, cfg.virtual_idx, cfg.domain_name.c_str(), cfg.domain_id, peers_str.c_str());
        }
        devices[i].iface   = ggml_backend_hexagon_device_i;
        devices[i].reg     = reg;
        devices[i].context = new ggml_backend_hexagon_device_context(i, opt_device_configs[i], &devices[i]);
    }

}

ggml_hexagon_registry::~ggml_hexagon_registry() {
    GGML_LOG_INFO("ggml-hex: releasing registry\n");

    // Release devices
    for (size_t i = 0; i < opt_ndev; i++) {
        auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(devices[i].context);
        delete dev_ctx;
    }
}

static const char * ggml_backend_hexagon_reg_get_name(ggml_backend_reg_t reg) {
    return "HTP";
    GGML_UNUSED(reg);
}

static size_t ggml_backend_hexagon_reg_get_device_count(ggml_backend_reg_t reg) {
    return opt_ndev;
    GGML_UNUSED(reg);
}

static ggml_backend_dev_t ggml_backend_hexagon_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    auto hreg = static_cast<ggml_hexagon_registry *>(reg->context);

    if (index >= opt_ndev || !hreg->devices[index].context) {
        return nullptr;
    }

    return &hreg->devices[index];
}

// ** communication context for tensor-split allreduce

static void * ggml_backend_hexagon_comm_init(ggml_backend_t * backends, size_t n_backends) {
    if (n_backends < 2 || n_backends > 4) {
        return nullptr;
    }

    for (size_t i = 0; i < n_backends; ++i) {
        if (!ggml_backend_is_hexagon(backends[i])) {
            return nullptr;
        }
    }

    for (size_t i = 0; i < n_backends; i++) {
        auto sess_i = static_cast<ggml_hexagon_session *>(backends[i]->context);
        for (size_t j = i + 1; j < n_backends; j++) {
            auto sess_j = static_cast<ggml_hexagon_session *>(backends[j]->context);
            if (sess_i->phys_idx == sess_j->phys_idx) {
                return nullptr;
            }
        }
    }

    auto * ctx = new ggml_backend_hexagon_comm_context();
    ctx->backends.assign(backends, backends + n_backends);
    ctx->n_backends = n_backends;

    static ggml_hexagon_tensor_extra fence_extra { {}, 0, GGML_HEXAGON_TENSOR_FENCE };
    for (size_t i = 0; i < n_backends; i++) {
        auto sess_i = static_cast<ggml_hexagon_session *>(backends[i]->context);
        ctx->fence_slots[i] = (volatile uint32_t *) sess_i->alloc_fence(1);
        ctx->fence_tensors[i] = {};
        ctx->fence_tensors[i].buffer = &sess_i->fence_buf->backend_buffer;
        ctx->fence_tensors[i].extra  = &fence_extra;
        ctx->fence_tensors[i].data   = (void *) ctx->fence_slots[i];
        ctx->fence_tensors[i].type   = GGML_TYPE_I32;
        ctx->fence_tensors[i].ne[0]  = 4;
        ctx->fence_tensors[i].ne[1]  = 1;
        ctx->fence_tensors[i].ne[2]  = 1;
        ctx->fence_tensors[i].ne[3]  = 1;
        ctx->fence_tensors[i].nb[0]  = sizeof(int32_t);
        ctx->fence_tensors[i].nb[1]  = sizeof(int32_t);
        ctx->fence_tensors[i].nb[2]  = sizeof(int32_t);
        ctx->fence_tensors[i].nb[3]  = sizeof(int32_t);
        ctx->fence_tensors[i].op     = GGML_OP_NONE;
    }

    return ctx;
}

static void ggml_backend_hexagon_comm_free(void * comm_ctx_v) {
    if (!comm_ctx_v) return;
    auto * ctx = static_cast<ggml_backend_hexagon_comm_context *>(comm_ctx_v);
    for (size_t i = 0; i < ctx->n_backends; i++) {
        auto sess_i = static_cast<ggml_hexagon_session *>(ctx->backends[i]->context);
        sess_i->free_fence((void *) ctx->fence_slots[i], 1);
    }
    delete ctx;
}

static bool ggml_backend_hexagon_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
    if (opt_ar_select == 0 || !comm_ctx_v) return false;
    auto * comm_ctx = static_cast<ggml_backend_hexagon_comm_context *>(comm_ctx_v);
    const size_t n_backends = comm_ctx->n_backends;

    if (n_backends < 2 || n_backends > 4) return false;

    for (size_t i = 0; i < n_backends; i++) {
        auto sess_i = static_cast<ggml_hexagon_session *>(comm_ctx->backends[i]->context);
        for (size_t j = i + 1; j < n_backends; j++) {
            auto sess_j = static_cast<ggml_hexagon_session *>(comm_ctx->backends[j]->context);
            if (sess_i->phys_idx == sess_j->phys_idx) {
                return false;
            }
        }
    }

    for (size_t i = 0; i < n_backends; i++) {
        if (!tensors[i] || !tensors[i]->buffer || !ggml_backend_buffer_is_hexagon(tensors[i]->buffer)) {
            return false;
        }
        if (tensors[i]->type != tensors[0]->type) {
            return false;
        }
        if (!ggml_is_contiguous(tensors[i])) {
            return false;
        }
        if (ggml_nelements(tensors[i]) != ggml_nelements(tensors[0])) {
            return false;
        }
    }

    if (tensors[0]->type != GGML_TYPE_F16 && tensors[0]->type != GGML_TYPE_F32) {
        return false;
    }

    for (size_t r = 0; r < n_backends; r++) {
        auto sess = static_cast<ggml_hexagon_session *>(comm_ctx->backends[r]->context);
        struct htp_allreduce_kernel_params kparams;
        if (!ggml_hexagon_precompute_allreduce_params(sess, tensors[r], (uint32_t) r, (uint32_t) n_backends, false, false, /*is_shard_ok=*/ false, &kparams)) {
            return false;
        }
    }

    uint32_t max_seq = static_cast<ggml_hexagon_session *>(comm_ctx->backends[0]->context)->fence_seq;
    for (size_t i = 1; i < n_backends; i++) {
        auto sess_i = static_cast<ggml_hexagon_session *>(comm_ctx->backends[i]->context);
        if ((int32_t)(sess_i->fence_seq - max_seq) > 0) {
            max_seq = sess_i->fence_seq;
        }
    }
    if (++max_seq == 0) max_seq = 1;
    uint32_t fence_seq_entry = max_seq;
    if (++max_seq == 0) max_seq = 1;
    uint32_t fence_seq_exit  = max_seq;

    for (size_t i = 0; i < n_backends; i++) {
        auto sess_i = static_cast<ggml_hexagon_session *>(comm_ctx->backends[i]->context);
        sess_i->fence_seq = max_seq;
    }

    std::vector<const ggml_tensor *> data_tensors(n_backends);
    std::vector<const ggml_tensor *> sync_tensors(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        data_tensors[i] = tensors[i];
        sync_tensors[i] = &comm_ctx->fence_tensors[i];
    }

    for (size_t r = 0; r < n_backends; r++) {
        auto sess = static_cast<ggml_hexagon_session *>(comm_ctx->backends[r]->context);
        sess->enqueue_allreduce(tensors[r], data_tensors, sync_tensors, (uint32_t) r, (uint32_t) n_backends, fence_seq_entry, fence_seq_exit);
        for (size_t j = 0; j < n_backends; j++) {
            if (r != j) {
                sess->add_peer(static_cast<ggml_hexagon_session *>(comm_ctx->backends[j]->context));
            }
        }
    }

    return true;
}

static ggml_backend_buffer_type_t ggml_backend_hexagon_split_buffer_type(int main_device, const float * tensor_split) {
    GGML_UNUSED(tensor_split);
    auto reg = ggml_backend_hexagon_reg();
    auto dev = ggml_backend_reg_dev_get(reg, main_device);
    if (!dev) {
        dev = ggml_backend_reg_dev_get(reg, 0);
    }
    if (!dev) return nullptr;
    auto dev_ctx = static_cast<ggml_backend_hexagon_device_context *>(dev->context);
    return &dev_ctx->buffer_type;
}

static void * ggml_backend_hexagon_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_split_buffer_type") == 0) {
        return (void *) ggml_backend_hexagon_split_buffer_type;
    }
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *) ggml_backend_hexagon_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *) ggml_backend_hexagon_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *) ggml_backend_hexagon_comm_allreduce_tensor;
    }
    return NULL;
}

template<typename T> std::vector<T> str_to_vec(const char* str) {
    std::stringstream ss(str);
    std::vector<T> v;
    std::string    t;

    while (std::getline(ss, t, ',')) {
        v.push_back(std::stoul(t, nullptr, 0));
    }

    return v;
}

template<typename T, int BASE=10> std::string vec_to_str(std::vector<T> v) {
    std::stringstream ss;
    ss << std::setbase(BASE) << std::showbase;
    for (auto i : v) { ss << i << ','; }
    auto str = ss.str(); str.pop_back(); // drop last comma
    return str;
}

static void ggml_hexagon_resolve_device_domain(ggml_hexagon_device_config & cfg, bool discovery_supported, const std::unordered_map<int, fastrpc_domain> & cdsp_map) {
    if (discovery_supported) {
        auto it = cdsp_map.find(cfg.physical_idx);
        if (it != cdsp_map.end()) {
            cfg.domain_id   = it->second.id;
            cfg.domain_name = it->second.name;
        } else {
            GGML_LOG_ERROR("ggml-hex: physical CDSP core %d not found on device (%zu CDSP core(s) available)\n",
                           cfg.physical_idx, cdsp_map.size());
            cfg.domain_id   = -1;
            cfg.domain_name = "";
        }
    } else {
        switch (cfg.physical_idx) {
            case 0:
                cfg.domain_id   = 3;
                cfg.domain_name = CDSP_DOMAIN_NAME;
                break;
            case 1:
                cfg.domain_id   = 4;
                cfg.domain_name = "cdsp1";
                break;
            default:
                GGML_LOG_ERROR("ggml-hex: physical CDSP core %d not supported without dynamic discovery\n",
                               cfg.physical_idx);
                cfg.domain_id   = -1;
                cfg.domain_name = "";
                break;
        }
    }
    for (auto & sub_cfg : cfg.mdev_group) {
        ggml_hexagon_resolve_device_domain(sub_cfg, discovery_supported, cdsp_map);
    }
}

// Enumerate NPU (aka CDSP) domains via FASTRPC_GET_DOMAINS if supported,
// and populate domain_id and domain_name for all configured devices.
static void ggml_hexagon_discover_devices() {
    std::unordered_map<int, fastrpc_domain> cdsp_map;
    bool discovery_supported = false;

    system_req_payload domain_info = {};
    domain_info.id              = FASTRPC_GET_DOMAINS;
    domain_info.sys.domains     = nullptr;
    domain_info.sys.max_domains = 0;
    domain_info.sys.flags       = DOMAINS_LIST_FLAGS_SET_TYPE(0, FASTRPC_NSP);

    int err = remote_system_request(&domain_info);
    if (err == AEE_SUCCESS && domain_info.sys.num_domains > 0) {
        std::vector<fastrpc_domain> domains(domain_info.sys.num_domains);
        domain_info.sys.domains     = domains.data();
        domain_info.sys.max_domains = (int) domains.size();

        err = remote_system_request(&domain_info);
        if (err == AEE_SUCCESS) {
            discovery_supported = true;
            const int n_domains = std::min(domain_info.sys.num_domains, (int) domains.size());
            for (int i = 0; i < n_domains; i++) {
                GGML_LOG_INFO("ggml-hex: FASTRPC_GET_DOMAINS[%d]: type %d id %d name '%s' status %d instance-id %d\n",
                              i, (int) domains[i].type, domains[i].id, domains[i].name, domains[i].status, domains[i].instance_id);
                if (domains[i].type != FASTRPC_NSP) {
                    GGML_LOG_DEBUG("ggml-hex:   skipping non-CDSP domain (type=%d)\n", (int) domains[i].type);
                    continue;
                }
                if (!domains[i].status) {
                    GGML_LOG_WARN("ggml-hex:   skipping CDSP domain id=%d (status=down)\n", domains[i].id);
                    continue;
                }
                cdsp_map[domains[i].instance_id] = domains[i];
                GGML_LOG_INFO("ggml-hex: using CDSP domain: instance-id %d id %d name '%s'\n",
                              domains[i].instance_id, domains[i].id, domains[i].name);
            }
        } else {
            GGML_LOG_WARN("ggml-hex: FASTRPC_GET_DOMAINS fetch failed (0x%x), using static CDSP domains\n", (unsigned) err);
        }
    } else if (err != AEE_SUCCESS) {
        GGML_LOG_DEBUG("ggml-hex: FASTRPC_GET_DOMAINS query failed (0x%x), using static CDSP domains\n", (unsigned) err);
    }

    // Populate domain IDs and names for all configured devices
    for (size_t i = 0; i < opt_ndev; i++) {
        ggml_hexagon_resolve_device_domain(opt_device_configs[i], discovery_supported, cdsp_map);
    }
}

static void ggml_hexagon_init(ggml_backend_reg * reg) {
    // Basic sanity checks to make sure definitions match
    static_assert((unsigned int) HTP_TYPE_Q4_0 == (unsigned int) GGML_TYPE_Q4_0,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q4_1 == (unsigned int) GGML_TYPE_Q4_1,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q8_0 == (unsigned int) GGML_TYPE_Q8_0,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_MXFP4 == (unsigned int) GGML_TYPE_MXFP4,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_IQ4_NL == (unsigned int) GGML_TYPE_IQ4_NL,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q4_K == (unsigned int) GGML_TYPE_Q4_K,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q5_K == (unsigned int) GGML_TYPE_Q5_K,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q6_K == (unsigned int) GGML_TYPE_Q6_K,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q3_K == (unsigned int) GGML_TYPE_Q3_K,
                  "please update hexagon_type to match ggml_type");
    static_assert((unsigned int) HTP_TYPE_Q2_K == (unsigned int) GGML_TYPE_Q2_K,
                  "please update hexagon_type to match ggml_type");

    md_plan_init();   // memdec: resolve GGML_HEXAGON_MDPLAN into the config keys below (explicit env keys win)

    const char * str_verbose  = getenv("GGML_HEXAGON_VERBOSE");
    const char * str_opbatch  = getenv("GGML_HEXAGON_OPBATCH");
    const char * str_opqueue  = getenv("GGML_HEXAGON_OPQUEUE");
    const char * str_oppoll   = getenv("GGML_HEXAGON_OPPOLL");
    const char * str_opfusion = getenv("GGML_HEXAGON_OPFUSION");
    const char * str_opfilter = getenv("GGML_HEXAGON_OPFILTER");
    const char * str_profile  = getenv("GGML_HEXAGON_PROFILE");
    const char * str_etm      = getenv("GGML_HEXAGON_ETM");
    const char * str_nhvx     = getenv("GGML_HEXAGON_NHVX");
    const char * str_nhmx     = getenv("GGML_HEXAGON_NHMX");
    const char * str_mm_select = getenv("GGML_HEXAGON_MM_SELECT");
    const char * str_hmx_min_nrows = getenv("GGML_HEXAGON_HMX_MIN_NROWS");
    const char * str_md_xpf    = getenv("GGML_HEXAGON_XPREFETCH");
    const char * str_md_pfvtcm = getenv("GGML_HEXAGON_PF_VTCM");
    const char * str_md_bench  = getenv("GGML_HEXAGON_DMABENCH");
    const char * str_md_nocomp = getenv("GGML_HEXAGON_NOCOMP");
    const char * str_md_infl   = getenv("GGML_HEXAGON_PF_INFLIGHT");
    const char * str_md_fastd  = getenv("GGML_HEXAGON_FASTDIRTY");
    const char * str_md_htime  = getenv("GGML_HEXAGON_HOSTTIME");
    const char * str_fa_select = getenv("GGML_HEXAGON_FA_SELECT");
    const char * str_fa_head_split = getenv("GGML_HEXAGON_FA_HEAD_SPLIT");
    const char * str_gdn_select = getenv("GGML_HEXAGON_GDN_SELECT");
    const char * str_ar_select = getenv("GGML_HEXAGON_AR_SELECT");
    const char * str_ar_scatter = getenv("GGML_HEXAGON_AR_SCATTER");
    const char * str_ndev     = getenv("GGML_HEXAGON_NDEV");
    const char * str_arch     = getenv("GGML_HEXAGON_ARCH");
    const char * str_vmem     = getenv("GGML_HEXAGON_VMEM");
    const char * str_mbuf     = getenv("GGML_HEXAGON_MBUF");
    const char * str_optrace  = getenv("GGML_HEXAGON_OPTRACE");
    const char * str_hostbuf  = getenv("GGML_HEXAGON_HOSTBUF");
    const char * str_dma64    = getenv("GGML_HEXAGON_DMA64");

    // Init Arch first since it affects other defaults
    if (!str_arch) {
        int err = htpdrv_get_arch(CDSP_DOMAIN_ID, &opt_arch);
        if (err != 0) {
            GGML_LOG_ERROR("ggml-hex: failed to query HTP version (err %d) defaulting to v73\n", err);
            opt_arch = 73;
        } else {
            if (opt_arch < 73) {
                GGML_LOG_WARN("ggml-hex: Hexagon arch v%d is under supported range, capping at v73\n", opt_arch);
                opt_arch = 73;
            } else if (opt_arch > 81) {
                GGML_LOG_WARN("ggml-hex: Hexagon arch v%d is over supported range, capping at v81\n", opt_arch);
                opt_arch = 81;
            }
        }
    } else {
        if (str_arch[0] == 'v' || str_arch[0] == 'V') {
            str_arch++;
        }
        opt_arch = strtoul(str_arch, NULL, 0);
    }

    size_t MiB = 1024 * 1024;

    // Update vmem default
    opt_vmem  = opt_arch >= 75 ? HTP_OP_MAX_VMEM_DEFAULT : 3000 * MiB;
    opt_dma64 = opt_arch > 79 && (!str_dma64 || atoi(str_dma64) != 0);

    auto RE_ICASE = std::regex_constants::icase;

    opt_opfilter  = str_opfilter ? new std::regex(str_opfilter, RE_ICASE) : NULL;
    opt_verbose   = str_verbose  ? atoi(str_verbose)                      : 0;
    opt_opbatch   = str_opbatch  ? strtoul(str_opbatch, NULL, 0)          : opt_opbatch;
    opt_opqueue   = str_opqueue  ? strtoul(str_opqueue, NULL, 0)          : opt_opqueue;
    opt_optrace   = str_optrace  ? strtoul(str_optrace, NULL, 0)          : (opt_opbatch * 256);
    opt_oppoll    = str_oppoll   ? strtoul(str_oppoll,  NULL, 0)          : opt_oppoll;
    // memdec DEV2: arch-adaptive default: before v79 (OnePlus 12, v75) the host wake-up from a blocking dspqueue read costs more than
    // it saves, so completion polling is on unless GGML_HEXAGON_OPPOLL says otherwise (v79 unchanged)
    if (!str_oppoll && opt_arch > 0 && opt_arch < 79) opt_oppoll = 1;
    opt_opfusion  = str_opfusion ? atoi(str_opfusion)                     : opt_opfusion;
    opt_profile   = str_profile  ? atoi(str_profile)                      : 0;
    opt_etm       = str_etm      ? atoi(str_etm)                          : 0;
    opt_nhvx      = str_nhvx     ? strtoul(str_nhvx, NULL, 0)             : opt_nhvx;
    opt_nhmx      = str_nhmx     ? atoi(str_nhmx)                         : opt_nhmx;
    opt_mm_select = str_mm_select ? atoi(str_mm_select)                   : opt_mm_select;
    opt_hmx_min_nrows = str_hmx_min_nrows ? atoi(str_hmx_min_nrows)     : opt_hmx_min_nrows;
    if (opt_hmx_min_nrows < 0) { opt_hmx_min_nrows = 0; }
    if (str_hmx_min_nrows) {
        GGML_LOG_INFO("ggml-hex: memdec: HMX matmul threshold M > %d (GGML_HEXAGON_HMX_MIN_NROWS)\n", opt_hmx_min_nrows);
    }
    opt_md_xpf    = str_md_xpf    ? atoi(str_md_xpf)    : 0;
    if (const char * v = getenv("GGML_HEXAGON_MDAGENTX")) opt_md_agentx = atoi(v);   // memdec DEV2
    opt_md_bench  = str_md_bench  ? atoi(str_md_bench)  : 0;
    opt_md_nocomp = str_md_nocomp ? atoi(str_md_nocomp) : 0;
    opt_md_pf_vtcm = opt_md_xpf ? (str_md_pfvtcm ? strtoul(str_md_pfvtcm, NULL, 0) : 2u * 1024 * 1024) : 0;
    opt_md_pf_vtcm &= ~(size_t) 4095;
    if (const char * v = getenv("GGML_HEXAGON_MDPFDEC")) opt_md_pf_dec = opt_md_xpf ? (strtoul(v, NULL, 0) & ~(size_t) 4095) : 0;   // memdec
    opt_md_flags  = (opt_md_xpf ? HTP_MD_XPF : 0) | ((opt_md_xpf == 2) ? HTP_MD_XPF_DED : 0) |
                    ((opt_md_bench & 1) ? HTP_MD_BENCH : 0) | ((opt_md_bench & 2) ? HTP_MD_KBENCH : 0) |
                    (opt_md_nocomp ? HTP_MD_NOCOMP : 0);
    {
        // memdec: GGML_HEXAGON_MDKERN=1 fast Q4_0 GEMV kernel on the agent path, =2 also two tile rows per pass
        const char * str_md_kern = getenv("GGML_HEXAGON_MDKERN");
        const int k = str_md_kern ? atoi(str_md_kern) : 0;
        if (k >= 1) opt_md_flags |= HTP_MD_FASTK;
        if (k >= 2) opt_md_flags |= HTP_MD_PAIR;
        // memdec: GGML_HEXAGON_MDFA5=1 (XPREFETCH=2 only) runs FLASH_ATTN_EXT on n_threads - 1 as well
        const char * str_md_fa5 = getenv("GGML_HEXAGON_MDFA5");
        if (str_md_fa5 && atoi(str_md_fa5) && opt_md_xpf == 2) opt_md_flags |= HTP_MD_FA5;
        const char * str_md_osplit = getenv("GGML_HEXAGON_MDOPSPLIT");
        if (str_md_osplit && atoi(str_md_osplit)) opt_md_flags |= HTP_MD_OPSPLIT;
        const char * str_md_kvpf = getenv("GGML_HEXAGON_MDKVPF");
        if (str_md_kvpf && atoi(str_md_kvpf)) opt_md_flags |= HTP_MD_KVPF | HTP_MD_FASHARED;
        if (const char * qt = getenv("GGML_HEXAGON_MDQTAB")) {   // plan stream.table
            opt_md_qtab_path = qt;
            const char * qf = getenv("GGML_HEXAGON_MDQTABFP");
            opt_md_qtab_fp = qf ? (uint32_t) strtoul(qf, nullptr, 0) : 0;
            if (!opt_md_qtab_fp) { GGML_LOG_ERROR("ggml-hex: memdec-qtab: GGML_HEXAGON_MDQTAB without GGML_HEXAGON_MDQTABFP\n"); abort(); }
        }
        const char * str_md_qcap = getenv("GGML_HEXAGON_MDQCAP");   // KiB
        opt_md_qcap = str_md_qcap ? (uint32_t) atoi(str_md_qcap) * 1024u : 0;
        const char * str_md_ophash = getenv("GGML_HEXAGON_MDOPHASH");   // ringbits debug (needs GGML_HEXAGON_PROFILE=1)
        if (str_md_ophash && atoi(str_md_ophash)) opt_md_flags |= HTP_MD_OPHASH;
        const char * str_md_fash = getenv("GGML_HEXAGON_MDFASH");
        if (str_md_fash && atoi(str_md_fash)) opt_md_flags |= HTP_MD_FASHARED;
        const char * str_md_rowd = getenv("GGML_HEXAGON_MDROWDIRTY");
        if (str_md_rowd && atoi(str_md_rowd)) opt_md_flags |= HTP_MD_ROWDIRTY;
        const char * str_md_poll = getenv("GGML_HEXAGON_MDPOLL");
        if (str_md_poll ? atoi(str_md_poll) != 0 : (opt_arch > 0 && opt_arch < 79)) opt_md_flags |= HTP_MD_BUSYPOLL;   // DEV2: v75 default on
        const char * str_md_reuse = getenv("GGML_HEXAGON_MDREUSE");
        opt_md_reuse = str_md_reuse ? atoi(str_md_reuse) : 0;
        const char * str_md_faunb = getenv("GGML_HEXAGON_MDFAUNB");
        if (str_md_faunb && atoi(str_md_faunb)) opt_md_flags |= HTP_MD_FAUNB;
        // memdec: op fusion, one env flag per fusion
        const char * str_mdf_norm = getenv("GGML_HEXAGON_MDF_NORM");
        const char * str_mdf_glu  = getenv("GGML_HEXAGON_MDF_GLU");
        const char * str_mdf_rope = getenv("GGML_HEXAGON_MDF_ROPE");
        const char * str_mdf_sr   = getenv("GGML_HEXAGON_MDF_SR");
        const char * str_md_gdn = getenv("GGML_HEXAGON_MDGDN");   // memdec (md-gdn.h)
        opt_md_gdn = str_md_gdn ? (uint32_t) atoi(str_md_gdn) : 0;
        const char * str_md_hash = getenv("GGML_HEXAGON_MDHASH");
        opt_md_hash = str_md_hash ? atoi(str_md_hash) : 0;
        const char * str_md_fag2 = getenv("GGML_HEXAGON_MDFAG2");
        if (str_md_fag2 && atoi(str_md_fag2)) opt_md_flags |= HTP_MD_FAG2;
        const char * str_md_oppf = getenv("GGML_HEXAGON_MDOPPF");
        if (str_md_oppf && atoi(str_md_oppf)) opt_md_flags |= HTP_MD_OPPF;
        // memdec (all default off)
        auto md_env = [](const char * n) { const char * v = getenv(n); return v && atoi(v); };
        if (md_env("GGML_HEXAGON_MDFABO"))   opt_md_flags2 |= HTP_MD2_FABO;
        if (md_env("GGML_HEXAGON_MDFA5P") && opt_md_xpf == 2) { opt_md_flags2 |= HTP_MD2_FA5P; opt_md_flags |= HTP_MD_FA5; }
        if (md_env("GGML_HEXAGON_MDFAKV"))   opt_md_flags2 |= HTP_MD2_FAKV;
        if (md_env("GGML_HEXAGON_MDTMAX256")) opt_md_flags2 |= HTP_MD2_TMAX256;   // A/B only (GGML_HEXAGON_MDTMAX is gone: the full record window is the default)
        if (md_env("GGML_HEXAGON_MDF_ATT"))  opt_md_flags2 |= HTP_MD2_ATTF;
        if (md_env("GGML_HEXAGON_MDKVTRACE")) opt_md_flags2 |= HTP_MD2_KVTRACE;
        if (md_env("GGML_HEXAGON_MDFAQK2"))  opt_md_flags2 |= HTP_MD2_FAQK2;
        if (md_env("GGML_HEXAGON_MDFABOSEQ")) opt_md_flags2 |= HTP_MD2_FABOSEQ;
        if (md_env("GGML_HEXAGON_MDFADBG"))  opt_md_flags2 |= HTP_MD2_FADBG;
        if (md_env("GGML_HEXAGON_MDFABOG2")) opt_md_flags2 |= HTP_MD2_FABOG2;
        if (md_env("GGML_HEXAGON_MDFABOG2B")) opt_md_flags2 |= HTP_MD2_FABOG2B;
        // memdec (default off)
        if (md_env("GGML_HEXAGON_MDDECT"))   opt_md_flags2 |= HTP_MD2_DECT;
        if (const char * v = getenv("GGML_HEXAGON_MDPWR")) opt_md_pwr = (uint32_t) strtoul(v, nullptr, 0);   // memdec F1
        if (const char * v = getenv("GGML_HEXAGON_MDF2"))  opt_md_f2  = (uint32_t) strtoul(v, nullptr, 0);   // memdec F2
        if (const char * v = getenv("GGML_HEXAGON_MDRING")) opt_md_ring = (uint32_t) strtoul(v, nullptr, 0);   // memdec
        if (const char * v = getenv("GGML_HEXAGON_MDTAIL")) opt_md_tail = (uint32_t) strtoul(v, nullptr, 0);  // memdec TAIL
        if (opt_md_idle & HTP_IDLE_LTOKEN) setenv("GGML_HEXAGON_LTOKEN_ON", "1", 1);   // (step.logits token): the sampler refuses finite logit biases (the host logits carry only the token)
        if (md_env("GGML_HEXAGON_MDSRNOVER")) opt_md_tail2 |= HTP_T2_SRNOVER;   // plan key step.sr_verify false
        if (md_env("GGML_HEXAGON_MDFACUR")) opt_md_tail2 |= HTP_T2_FACUR;   // plan key kernels.fa_cur on (was MDF2 bit 30 in the Llama tree)
        if (md_env("GGML_HEXAGON_MDFASFX")) opt_md_tail2 |= HTP_T2_FASFEXACT;   // plan key kernels.fa_softmax f32 (was MDF2 bit 31 in the Llama tree)
        if (md_env("GGML_HEXAGON_MDFABLK")) opt_md_tail2 |= HTP_T2_FABLK;   // plan threads.fa_balance block (ring-mode decode FA split by K/V block)
        if (md_env("GGML_HEXAGON_MDFASF")) opt_md_tail2 |= HTP_T2_FASF;   // plan kernels.fa_mac sf (v79 sf-accumulate QK / PV block bodies)
        if (md_env("GGML_HEXAGON_MDFAQT")) opt_md_tail2 |= HTP_T2_FAQT;   // plan kernels.fa_qk t16
        if (md_env("GGML_HEXAGON_MDFAHQ")) opt_md_apoll |= HTP_APOLL_FAHQ;   // plan kernels.fa_qk hmx (request md_tail2_rsv bit 16)
        if (md_env("GGML_HEXAGON_MDFAHQPV")) opt_md_apoll |= HTP_APOLL_FAHQPV;   // PV: plan kernels.fa_hq_pv (bit 17)
        if (md_env("GGML_HEXAGON_MDFAHQSFM")) opt_md_apoll |= HTP_APOLL_FAHQSFM;   // softmax: plan kernels.fa_hq_sfm (bit 20)
        if (md_env("GGML_HEXAGON_MDFAHQ2P")) opt_md_apoll |= HTP_APOLL_FAHQ2P;   // diagnostic: two products per block (bit 18)
        if (md_env("GGML_HEXAGON_MDFAHQDG")) opt_md_apoll |= HTP_APOLL_FAHQDG;   // diagnostic: FAPH sub-phases (bit 19)
        if (const char * fb = getenv("GGML_HEXAGON_MDFABAL")) {   // block-split FA static balance (HTP_APOLL_FABAL, bit 21; MEASURED no gain, text changes)
            if (atoi(fb) != 1) { GGML_LOG_ERROR("ggml-hex: GGML_HEXAGON_MDFABAL=%s: expected 1\n", fb); abort(); }
            opt_md_apoll |= HTP_APOLL_FABAL;
            GGML_LOG_WARN("ggml-hex: MDFABAL=1: block-split FA balance (remainder blocks to the last workers, merge heads weighted)\n");
        }
        if (const char * ft = getenv("GGML_HEXAGON_MDFATS")) {   // block-split tail split by KV group (HTP_APOLL_FATS, bit 22)
            if (atoi(ft) != 1) { GGML_LOG_ERROR("ggml-hex: GGML_HEXAGON_MDFATS=%s: expected 1\n", ft); abort(); }
            opt_md_apoll |= HTP_APOLL_FATS;
            GGML_LOG_WARN("ggml-hex: MDFATS=1: block-split: the nb %% n last K/V blocks split by KV group over the FA workers\n");
        }
        if (md_env("GGML_HEXAGON_MDFAHMX")) opt_md_tail2 |= HTP_T2_FAHMX;   // plan kernels.fa_hmx block
        if (md_env("GGML_HEXAGON_MDFAHPV")) opt_md_tail2 |= HTP_T2_FAHMX | HTP_T2_FAHPV;   // plan kernels.fa_hmx pv
        if (md_env("GGML_HEXAGON_MDFAKTS")) opt_md_tail2 |= HTP_T2_FAKTS;   // plan stream.kv_tiled (stream-engine K / V records from the tile shadow; needs MDKVT)
        if (md_env("GGML_HEXAGON_MDFAKTSV")) opt_md_tail2 |= HTP_T2_FAKTSV;   // plan stream.kv_tiled_v
        if (md_env("GGML_HEXAGON_MDFAHPIPE")) opt_md_tail2 |= HTP_T2_FAHPIPE;   // plan kernels.fa_hmx_pipe
        if (md_env("GGML_HEXAGON_MDFAQS")) opt_md_tail2 |= HTP_T2_FAQS;   // plan kernels.fa_qprep shared
        if (md_env("GGML_HEXAGON_MDFAXSEG")) opt_md_tail2 |= HTP_T2_FAXSEG;   // plan kernels.fa_x_seg threads
        if (md_env("GGML_HEXAGON_MDARMDMA")) opt_md_tail2 |= HTP_T2_ARMDMA;   // plan step.arm_dma
        if (md_env("GGML_HEXAGON_MDVPROTO")) opt_md_tail |= HTP_TAIL_VPROTO;   // plan key step.vproto
        if (md_env("GGML_HEXAGON_MDL2ALL")) { opt_md_f2 |= HTP_F2_L2ALL | HTP_F2_SDACT | HTP_F2_SDGAM; }   // plan key step.l2all: fresh-data reads through L2 (+ the activation rows by HVX)
        if (md_env("GGML_HEXAGON_MDLSLOT")) { opt_md_tail |= HTP_TAIL_LSLOT; if (const char * lb = getenv("GGML_HEXAGON_MDLSLOT_BYTES")) opt_md_lslot_bytes = (uint32_t) strtoul(lb, nullptr, 0); }   // plan key step.lslot
        if (const char * ar = getenv("GGML_HEXAGON_MDARENA")) opt_md_arena = (uint32_t) strtoul(ar, NULL, 0);
        if (const char * sd = getenv("GGML_HEXAGON_MDSD")) opt_md_sd = (uint32_t) strtoul(sd, NULL, 0) & 0x1fu;
        if (const char * po = getenv("GGML_HEXAGON_MDOPT")) opt_md_popt = (uint32_t) strtoul(po, NULL, 0) & 0x1fu;
        if (const char * cw = getenv("GGML_HEXAGON_MDCWB")) opt_md_cwb = (uint32_t) strtoul(cw, NULL, 0) & 0xffu;
        if (const char * dv = getenv("GGML_HEXAGON_MDDV")) opt_md_dv = (uint32_t) strtoul(dv, NULL, 0) & 0xfu;
        if (const char * is = getenv("GGML_HEXAGON_MDISLOT")) opt_md_islot = (uint32_t) strtoul(is, NULL, 0);
        if (const char * sr = getenv("GGML_HEXAGON_MDSRES")) opt_md_sres = (uint32_t) strtoul(sr, NULL, 0);   // plan vtcm.static (Qwen3.5 resident static rows)
        if (const char * kt = getenv("GGML_HEXAGON_MDKVT")) opt_md_kvt = (uint32_t) strtoul(kt, NULL, 0);   // plan qwen35.kv_tiled (declared shadow bytes) // plan vtcm.islot
        if (const char * gr = getenv("GGML_HEXAGON_MDGRB")) opt_md_grb = (uint32_t) strtoul(gr, NULL, 0) & 0x1ffu;
        if (const char * fi = getenv("GGML_HEXAGON_MDFAILINJ")) { unsigned c = 0, s = 0; sscanf(fi, "%u:%u", &c, &s); opt_md_failinj = (c & 0xff) | ((s & 0xffff) << 8); }
        if (const char * lo = getenv("GGML_HEXAGON_MDLOGOUT")) opt_md_logout_none = atoi(lo) == 0;   // L2R
        if (const char * lz = getenv("GGML_HEXAGON_MDL2Z")) { opt_md_l2z = (uint32_t) strtoul(lz, NULL, 0) & 7u;   // bit 4 (value 4): one live tensor table for the armed steps
 GGML_LOG_INFO("ggml-hex: switches 0x%x\n", opt_md_l2z); }
        if (const char * l2 = getenv("GGML_HEXAGON_MDL2")) {
            unsigned g = 0, k = 0, pk = 0, zf = 0; const int n = sscanf(l2, "%u,%u,%u,%u", &g, &k, &pk, &zf);
            if (n < 1 || g < 1 || g > 2 || k > 255 || pk > 4095 || zf > 15) { GGML_LOG_ERROR("ggml-hex: GGML_HEXAGON_MDL2=%s: expected <grp 1|2>[,<skip 0..255>[,<pad KiB 0..4095>[,<flags 0..15: 1 per-op, 2 cold step, 4 residency probe>]]]\n", l2); abort(); }
            opt_md_l2 = g | (k << 4) | (pk << 12) | (zf << 24);
            GGML_LOG_INFO("ggml-hex: PMU readout group %u, skip %u armed steps, stress pad %u KiB, flags %u\n", g, k, pk, zf);
        }
        if (const char * sr = getenv("GGML_HEXAGON_MDSELFRUN")) { unsigned a = 0, b = 0; if (sscanf(sr, "%u:%u", &a, &b) == 2 && a >= 2 && b >= 1 && b <= 65535) { opt_md_sr_start = a; opt_md_sr_n = b; } else { GGML_LOG_ERROR("ggml-hex: GGML_HEXAGON_MDSELFRUN=%s: expected <start>=2..:<n>=1..65535\n", sr); abort(); } }
        if (const char * tl = getenv("GGML_HEXAGON_MDTOKLOG")) opt_md_toklog = atoi(tl);
        if (const char * vp = getenv("GGML_HEXAGON_MDVPOLL")) opt_md_vpoll = (uint32_t) atoi(vp);
        if (const char * vp = getenv("GGML_HEXAGON_MDVSPIN")) opt_md_vspin = (uint32_t) atoi(vp);
        if (md_env("GGML_HEXAGON_MDTOKDIRECT")) opt_md_tokdirect = 1;   // plan key host.token_direct   // plan key host.vpoll_us
        if (md_env("GGML_HEXAGON_MDKVAFTER")) opt_md_tail2 |= HTP_T2_KVAFTER;   // plan sched.kv_after
        if (const char * fv = getenv("GGML_HEXAGON_MDFAFIXV")) opt_md_tail2 |= ((uint32_t) strtoul(fv, nullptr, 0) & 7u) << HTP_T2_FAFIX_SHIFT;   // plan sched.fa_fixup (K + 1)
        if (md_env("GGML_HEXAGON_MDKVRAW")) opt_md_tail2 |= HTP_T2_KVRAW;   // plan sched.kv_order raw
        if (md_env("GGML_HEXAGON_MDVARM")) opt_md_tail |= HTP_TAIL_VARM;       // plan key step.varm
        if (md_env("GGML_HEXAGON_MDVCHECK")) opt_md_tail |= HTP_TAIL_VCHECK;   // plan key step.vcheck
        if (md_env("GGML_HEXAGON_MDSTEPX")) opt_md_tail |= HTP_TAIL_STEPX;   // plan key stream.xcont under stream.sched
        if (md_env("GGML_HEXAGON_MDHVT")) opt_md_tail |= HTP_TAIL_HVT;   // plan key diag.hvx_test
        if (md_env("GGML_HEXAGON_MDBW")) opt_md_tail |= HTP_TAIL_BWC;   // plan key diag.bw_check
        if (md_env("GGML_HEXAGON_MDHKC")) opt_md_tail |= HTP_TAIL_HKC;   // plan key diag.hook_cost
        if (const char * aw = getenv("GGML_HEXAGON_MDAWP")) { const unsigned long v = strtoul(aw, NULL, 0); if (v < 1 || v > 0xffffu) { GGML_LOG_ERROR("ggml-hex: GGML_HEXAGON_MDAWP=%s: diag.agent_wait_pause takes 1..65535 cycles\n", aw); abort(); } opt_md_apoll = (opt_md_apoll & ~0xffffu) | (uint32_t) v; }   // plan key diag.agent_wait_pause
        if (md_env("GGML_HEXAGON_MDRELF")) opt_md_tail |= HTP_TAIL_RELF;   // plan key step.release_fence
        if (md_env("GGML_HEXAGON_MDPUBF")) opt_md_tail |= HTP_TAIL_PUBF;   // plan key step.pub_fence
        if (md_env("GGML_HEXAGON_MDACTCHK")) opt_md_tail |= HTP_TAIL_ACTCHK;   // plan key diag.act_check
        if (const char * v = getenv("GGML_HEXAGON_MDORD")) {   // plan key step.ord: 1 = drain + L2 activation rows, 2 = drain only, 3 = L2 activation rows only
            const int m = atoi(v);
            if (m == 1 || m == 2 || m == 4) opt_md_tail |= HTP_TAIL_ORD;
            if (m == 1 || m == 3 || m == 4) opt_md_f2 |= HTP_F2_SDACT | HTP_F2_SDGAM;
            if (m == 4) opt_md_f2 |= HTP_F2_ORDNOREL;   // "l2act+pub": drains only at producers / handovers
            if (m == 5) opt_md_f2 |= HTP_F2_SDACT | HTP_F2_SDGAM | HTP_F2_L2ALL;   // "l2all": activation rows + every registered fresh-data read through L2, no drains
            if (m == 6) opt_md_f2 |= HTP_F2_SDGAM;   // "sdgam": the folded-norm gamma rows through L2 by HVX, nothing else
            if (m < 1 || m > 6) { fprintf(stderr, "ggml-hex: GGML_HEXAGON_MDORD=%s is not 1..6\n", v); abort(); }
        }
        if (md_env("GGML_HEXAGON_MDCKW")) opt_md_tail |= HTP_TAIL_CKW;   // plan key diag.ck_weights (with diag.ck_events)
        if (md_env("GGML_HEXAGON_MDDLY")) opt_md_tail |= HTP_TAIL_DLY;   // plan key diag.op_delay
        if (md_env("GGML_HEXAGON_MDCKD")) opt_md_tail |= HTP_TAIL_CKD;   // plan key diag.ck_inputs_dma_only (with diag.ck_inputs)
        if (md_env("GGML_HEXAGON_MDCKI")) opt_md_tail |= HTP_TAIL_CKI;   // plan key diag.ck_inputs (with diag.ck_events)
        if (md_env("GGML_HEXAGON_MDCKO")) opt_md_tail |= HTP_TAIL_CKO;   // plan key diag.ck_ops (with diag.ck_events)
        if (md_env("GGML_HEXAGON_MDCKE")) opt_md_tail |= HTP_TAIL_CKE;   // plan key diag.ck_events (with diag.ck, diag.ck_light)
        if (md_env("GGML_HEXAGON_MDCKL")) opt_md_tail |= HTP_TAIL_CKL;   // plan key diag.ck_light (with diag.ck)
        if (md_env("GGML_HEXAGON_MDCK")) { opt_md_tail |= HTP_TAIL_CK; GGML_LOG_WARN("ggml-hex: GUARD MODE ON (plan diag.ck): checksum stamps of the first %d batches are dumped as mdtrace lines; timings of this run are perturbed\n", 80); }   // plan key diag.ck
        if (md_env("GGML_HEXAGON_MDPACE")) opt_md_tail |= HTP_TAIL_PACE;   // plan key diag.pace_replay (debug)
        if (md_env("GGML_HEXAGON_MDFAPAUSE")) opt_md_tail |= HTP_TAIL_FAPAUSE;   // plan key diag.fa_pause (debug)
        if (md_env("GGML_HEXAGON_MDSTEPQCAP")) opt_md_tail |= HTP_TAIL_QCAP;   // plan key stream.sched_qcap (the step engine honours stream.qcap)
        if (md_env("GGML_HEXAGON_MDTRACEQ")) { opt_md_tail |= HTP_TAIL_TRACEQ; GGML_LOG_WARN("ggml-hex: DEBUG TRACE MODE ON (plan diag.trace): one decode step is recorded and dumped as mdtrace lines; timings of this run are perturbed\n"); }   // plan key diag.trace
        if (md_env("GGML_HEXAGON_MDASSIST")) opt_md_tail |= HTP_TAIL_ASSIST;   // plan key stream.assist (Qwen3.5 step engine)
        if (md_env("GGML_HEXAGON_MDSTEPQ")) opt_md_tail |= HTP_TAIL_STEPQ;   // the runtime-loaded step engine md-q35.c (plan stream.table;: any model)
        if (md_env("GGML_HEXAGON_MDL2KEEP")) opt_md_tail2 |= HTP_T2_L2KEEP;
        if (md_env("GGML_HEXAGON_MDSROW")) opt_md_tail2 |= HTP_T2_SROW;   // plan stream.srow ring // plan step.l2_keep
        if (md_env("GGML_HEXAGON_MDFAEARLY")) opt_md_tail2 |= HTP_T2_FAEARLY;   // plan key kernels.fa_early
        if (md_env("GGML_HEXAGON_MDSTEP")) opt_md_tail |= HTP_TAIL_STEP;   // schedule-driven decode step (plan key stream.sched)
        if (const char * v = getenv("GGML_HEXAGON_MDIDLE")) opt_md_idle = (uint32_t) strtoul(v, nullptr, 0);  // memdec Q35IDLE
        if (opt_md_idle & HTP_IDLE_LTOKEN) setenv("GGML_HEXAGON_LTOKEN_ON", "1", 1);   // (step.logits token): the sampler refuses finite logit biases (the host logits carry only the token)
        if (const char * v = getenv("GGML_HEXAGON_MDLEAF")) opt_md_leaf = (uint32_t) strtoul(v, nullptr, 0);  // memdec
        if (const char * ev = getenv("GGML_HEXAGON_MDEBVAR")) { unsigned a[9] = { 0, 0, 0, 0, 0, 0, 0, 0, 0 }; sscanf(ev, "%u,%u,%u,%u,%u,%u,%u,%u,%u", &a[0], &a[1], &a[2], &a[3], &a[4], &a[5], &a[6], &a[7], &a[8]); opt_md_ebv[3] = a[6] | (a[7] << 16) | (a[8] << 17); opt_md_ebv[0] = a[0] | (a[1] << 16); opt_md_ebv[1] = a[2] | (a[3] << 16); opt_md_ebv[2] = a[4] | (a[5] << 8); }
        if (const char * sg = getenv("GGML_HEXAGON_MDSYNCG")) opt_md_tail2 |= ((uint32_t) strtoul(sg, nullptr, 0) & 63u) << HTP_T2_SYNCG_SHIFT;   // plan stream.sync_group
        if (getenv("GGML_HEXAGON_MDCAPOP")) { opt_md_tail2 |= HTP_T2_CAPOP; opt_md_vbcfg |= 0x10000000u; }   // op-level capture of decode step 106 (htp/main.c md_cap_after_op)
        if (getenv("GGML_HEXAGON_MDL2CNT")) opt_md_vbcfg |= 0x10000000u;   // l2all census: the diagnostics buffer of the batch
        if (const char * hw = getenv("GGML_HEXAGON_MDHANGWD")) { opt_md_hangwd = (uint32_t) atoi(hw); if (opt_md_hangwd) opt_md_vbcfg |= 0x10000000u; }
        if (const char * dx = getenv("GGML_HEXAGON_MDDLYX")) { unsigned us = 0, cl = 0; if (sscanf(dx, "%u:%u", &us, &cl) == 2 && us <= 0xffff && cl <= 7) { opt_md_ebv[2] = 0x444c5958u; opt_md_ebv[1] = us | (cl << 16); GGML_LOG_WARN("ggml-hex: MDDLYX: %u us before every op of class mask %u (1 attention, 2 GDN, 4 all): timing only\n", us, cl); } }   // consumer-delay sweep against the stream buffer depth
        if (const char * wn = getenv("GGML_HEXAGON_MDWAITNP")) opt_md_ebv[3] |= ((uint32_t) atoi(wn) & 3u) << 16;   // consumer tile waits without dmpoll (1 pause, 2 bare spin)
        if (getenv("GGML_HEXAGON_MDSTALLMAP")) opt_md_ebv[3] |= 0x00100000u;
        if (const char * bt = getenv("GGML_HEXAGON_MDBUFTRACE")) {   // stream buffer state time series (records 262-264) = <period_us>,<first armed batch>,<batches>; md_ebv[0] (only the ebound bench / MDFACHKPOS use it)
            if (opt_md_l2) { GGML_LOG_ERROR("ggml-hex: MDBUFTRACE and MDL2 both use records 262 / 264: set only one\n"); abort(); }
            opt_md_bt = true;
            unsigned per = 10, b0 = 33, nb = 4; sscanf(bt, "%u,%u,%u", &per, &b0, &nb);
            if (opt_md_ebv[0] || getenv("GGML_HEXAGON_MDFACHKPOS") || getenv("GGML_HEXAGON_MDEBVAR")) { GGML_LOG_ERROR("ggml-hex: MDBUFTRACE shares md_ebv[0] with MDEBVAR / MDFACHKPOS\n"); abort(); }
            if (per < 1 || per > 4095 || b0 < 2 || b0 > 4095 || nb < 1 || nb > 127) { GGML_LOG_ERROR("ggml-hex: MDBUFTRACE=%s out of range\n", bt); abort(); }
            opt_md_ebv[0] = 0x80000000u | (nb << 24) | (b0 << 12) | per;
            GGML_LOG_WARN("ggml-hex: MDBUFTRACE: buffer state every %u us (and on op / block changes), armed batches %u..%u, lines 'ggml-hex: buftrace'\n", per, b0, b0 + nb - 1);
        }   // SMAP: stall map of the stream agent (records 260 / 261), printed at exit
        if (getenv("GGML_HEXAGON_MDAGDG")) opt_md_ebv[3] |= 0x00080000u;   // stream agent diagnostics (records 242 / 243)
        if (getenv("GGML_HEXAGON_MDFAPH")) opt_md_ebv[3] |= 0x00040000u;   // per-worker phase cycles of the block-outer decode FA (records 230-233)
        if (getenv("GGML_HEXAGON_MDOPLED")) opt_md_ebv[3] |= 0x00004000u;   // OPLED: per-op ledger of the decode step (records 236-238)
        if (getenv("GGML_HEXAGON_MDL2RANGES")) opt_md_ebv[3] |= HTP_EBV3_L2RANGES;   // plan step.l2_end ranges
        if (getenv("GGML_HEXAGON_MDLOGDMA")) opt_md_ebv[3] |= HTP_EBV3_LOGDMA;   // plan step.logits_dma
        if (getenv("GGML_HEXAGON_MDBKMSC")) opt_md_ebv[3] |= 0x00002000u;   // DIAG: block-split FA merge in scalar fp64 (isolates the HVX merge arithmetic)
        if (getenv("GGML_HEXAGON_MDNULLC")) { opt_md_ebv[3] |= 0x80000000u; GGML_LOG_WARN("ggml-hex: MDNULLC: GEMV tiles are released without being computed (plan replay with infinitely fast consumers): timing only, the output is INVALID\n"); }
        if (getenv("GGML_HEXAGON_MDOPSOFT")) opt_md_vbcfg |= 0x02000000u;   // with MDOPHASH=1 + PROFILE=1: per-op output hash without cache maintenance (less perturbation)
        if (const char * dr = getenv("GGML_HEXAGON_MDDREPLAY")) opt_md_ebv[3] |= (1u << 30) | ((uint32_t) (atoi(dr) & 0x3ff) << 20);   // capture the agent stream of the k-th decode batch and replay it on the DSP (run with MDXCONT=0 MDSPEC=0)
        if (const char * dd = getenv("GGML_HEXAGON_MDDUMPEND")) md_dump_dir = dd;   // post-mortem dump directory (see md_dump_buffer)
        if (getenv("GGML_HEXAGON_MDGDNORD")) opt_md_vbcfg |= 0x00800000u;    // GDN state record reads / write-backs: DMA descriptor order bit
        if (getenv("GGML_HEXAGON_MDWAITDMPOLL")) opt_md_vbcfg |= 0x00100000u;   // main-thread waits (work-queue barrier, HMX pop) keep servicing its DMA chain with dmpoll
        if (const char * sc = getenv("GGML_HEXAGON_SCHEDTEST")) { opt_md_ebv[2] = 0x53434844u; opt_md_ebv[1] = (uint32_t) atoi(sc); opt_md_flags |= HTP_MD_KBENCH; }   // schedule interpreter test (htp/md-sched.c)
        if (const char * hn = getenv("GGML_HEXAGON_HWTEST_N")) opt_md_ebv[3] |= (uint32_t) atoi(hn) & 0xfffu;   // millions of reads per arm
        if (const char * hw = getenv("GGML_HEXAGON_HWTEST")) { opt_md_ebv[2] = 0x48575354u; opt_md_ebv[1] = (uint32_t) atoi(hw) > 1 ? (uint32_t) atoi(hw) : 0; opt_md_flags |= HTP_MD_KBENCH; }   // hardware assumption microtests in the first batch (htp/hwtest.c)
        if (getenv("GGML_HEXAGON_HMXBENCH")) { opt_md_ebv[2] = 0x484d5842u; opt_md_flags |= HTP_MD_KBENCH; }   // HMX GEMM / HVX dequant microbenchmarks in the first batch (KBENCH gating, replaced by md_hmxbench_run)
        if (const char * fl = getenv("GGML_HEXAGON_MDFARECL")) { opt_md_vbcfg |= 0x00040000u; opt_farec = true; opt_md_ebv[1] = 0x46410000u | ((uint32_t) atoi(fl) & 0xffffu); }   // light: only the nth decode FA of each batch (default 2 = third = layer 11 of Qwen3.5), output hash only
        if (const char * cr = getenv("GGML_HEXAGON_MDCHKRING")) { if (atoi(cr)) opt_md_vbcfg |= 0x00004000u; if (atoi(cr) == 2) opt_md_vbcfg |= 0x00002000u; }   // run-time ring invariant checks (htp/memdec.c)
        if (getenv("GGML_HEXAGON_MDFAREC")) { opt_md_vbcfg |= 0x00040000u; opt_farec = true; }   // quiet per-FA hash records and spec miss log (written to MDGCDUMP at exit)
        if (getenv("GGML_HEXAGON_MDAMAXCHK")) { opt_md_vbcfg |= 0x00010000u; opt_armchk = true; }   // quiet arm self-check: token used vs arg-max of the final logits, embedding row dequantized twice (written to MDGCDUMP at exit)
        if (getenv("GGML_HEXAGON_MDAMAXFIX")) opt_md_vbcfg |= 0x80000000u;    // fused arg-max of the lm_head tiles: sync before the scalar scan, fall back to the logits when a tile loses its maximum
        if (getenv("GGML_HEXAGON_MDMISSRESET")) opt_md_vbcfg |= 0x00008000u;  // after a spec miss: no plan reuse, K/V window slots invalidated, full L2 flush before the rerun
        if (getenv("GGML_HEXAGON_MDWQOLD")) opt_md_vbcfg |= 0x00080000u;   // previous work-queue protocol (A/B)
        if (getenv("GGML_HEXAGON_MDSPINYIELD")) opt_md_vbcfg |= 0x00200000u;
        if (md_env("GGML_HEXAGON_MDAGFAST")) opt_md_vbcfg |= 0x10u;   // stream agent issue loop with agent-only inline pushes when no diagnostic is on (md_vbcfg bit 4; bits 0-2 / 3 are the KVL bench's) // spinning waiters yield their hardware thread periodically (starvation test)
        if (const char * fc = getenv("GGML_HEXAGON_MDFACHK")) {   // fp64 reference of every single-token flash attention (per-op error records)
            opt_md_vbcfg |= 0x00400000u;
            // a4k23: MDFACHK=0x1NN checks only the decode FA of ordinal NN in each host batch (MDFACHK=1: all); armed (speculative) steps never check (main.c md_in_armed)
            const uint32_t fv = (uint32_t) strtoul(fc, nullptr, 0);
            if (fv >= 0x100u) { if (getenv("GGML_HEXAGON_MDFARECL")) { GGML_LOG_ERROR("ggml-hex: MDFACHK=0x1NN and MDFARECL share md_ebv[1]\n"); abort(); } opt_md_ebv[1] = 0x46430000u | (fv & 0xffu); }
            if (fv >= 0x10000u) opt_md_ebv[1] = 0x46440000u | (fv & 0xffffu);   // a4k26: MDFACHK=0x1HHLL checks FA ordinals LL..HH (armed steps too)
            if (const char * fp = getenv("GGML_HEXAGON_MDFACHKPOS")) { unsigned lo = 0, hi = 0; if (sscanf(fp, "%u:%u", &lo, &hi) == 2 && lo <= hi && hi < 65536) opt_md_ebv[0] = lo | (hi << 16); }   // a4k26: positions lo..hi only (md_ebv[0]; only the ebound bench reads it otherwise)
        }
        if (const char * gq = getenv("GGML_HEXAGON_MDGDNCHK")) { opt_md_vbcfg |= 0x04000000u; opt_gc_quiet = gq[0] == 'q'; }    // GDN state path self-check: checksums W (VTCM, before write-back) / D (DDR after write-back) / R (VTCM, read at the next step)
        if (getenv("GGML_HEXAGON_MDGDNSYNC")) opt_md_vbcfg |= 0x01000000u;
        if (getenv("GGML_HEXAGON_MDPERTHREAD")) { opt_md_vbcfg |= 0x00000080u; GGML_LOG_WARN("ggml-hex: MDPERTHREAD: GEMV weights loaded by the consumer threads (per-thread DMA, static slices); the agent keeps only the other records\n"); }   // ladder rung Rpt
        if (getenv("GGML_HEXAGON_MDOPSCOPE")) { opt_md_vbcfg |= 0x00000040u; GGML_LOG_WARN("ggml-hex: MDOPSCOPE: operator-scoped transfers (the agent issues an op's descriptors only while that op runs)\n"); }   // ladder rung Rop // GDN state reads wait for all write-backs of the chain
        if (getenv("GGML_HEXAGON_MDNOSYNC")) {   // A/B: no completion barrier after the L2 flushes (the old behavior). task 2 item 7: diagnostic only
            if (!(getenv("GGML_HEXAGON_MDALLOWENV") && atoi(getenv("GGML_HEXAGON_MDALLOWENV")))) { GGML_LOG_ERROR("ggml-hex: GGML_HEXAGON_MDNOSYNC removes every job-end syncht: diagnostic runs only (set GGML_HEXAGON_MDALLOWENV=1)\n"); abort(); }
            opt_md_vbcfg |= 0x08000000u;
        }
        if (getenv("GGML_HEXAGON_MDADDB")) opt_md_vbcfg |= 0x40000000u;   // A/B: residual add once per row after the last tile
        if (getenv("GGML_HEXAGON_MDADDPF")) opt_md_vbcfg |= 0x20000000u;  // A/B: l2fetch of the residual row at op start
        if (const char * v = getenv("GGML_HEXAGON_MDAGMIN")) opt_md_agmin = (uint32_t) atoi(v);
        if (const char * v = getenv("GGML_HEXAGON_MDQ35")) opt_md_f2 |= ((uint32_t) strtoul(v, nullptr, 0) & 0x3fu) << 24;   // memdec (md_f2 bits 24..28), Q35BIG bit 32 -> 29
        if (md_env("GGML_HEXAGON_MDFAQ8"))   opt_md_flags2 |= HTP_MD2_FAQ8;
        if (md_env("GGML_HEXAGON_MDFAQ8I"))  opt_md_flags  |= HTP_MD_FAQ8I;
        if (md_env("GGML_HEXAGON_MDFAQ8G"))  opt_md_flags2 |= HTP_MD2_FAQ8G;
        if (md_env("GGML_HEXAGON_MDFABOS2")) opt_md_flags2 |= HTP_MD2_FABOS2;
        // kernel variant library: GGML_HEXAGON_MDKVL="<op>=<variant id>,..." (ops: fa_qk fa_pv gemv rmsnorm swiglu add); unknown ids abort
        if (const char * eb = getenv("GGML_HEXAGON_MDEBOUND")) {   // effective bound bench: needs the startup map of every weight buffer (coverage) and the first-batch bench hook
            opt_md_ebound = (uint32_t) atoi(eb); if (opt_md_ebound > 0) { opt_md_flags |= HTP_MD_BENCH; opt_md_flags3 |= HTP_MD3_MAP; opt_md_f2 |= HTP_F2_MAPALL; opt_md_vbcfg |= 0x20000; if (const char * sk = getenv("GGML_HEXAGON_MDEBSKIP")) opt_md_vbcfg |= ((uint32_t) atoi(sk) & 31u) << 18; if (const char * st = getenv("GGML_HEXAGON_MDEBSTART")) opt_md_vbcfg |= (((uint32_t) atoi(st) / 16u) & 15u) << 22; if (const char * ct = getenv("GGML_HEXAGON_MDEBCONT")) { unsigned ck = 0, cth = 0; if (sscanf(ct, "%u:%u", &ck, &cth) != 2 || (ck != 2048 && ck != 8192) || cth < 1 || cth > 6 || (strchr(ct, 'L') && strchr(ct, 'S'))) { GGML_LOG_ERROR("ggml-hex: GGML_HEXAGON_MDEBCONT=%s: expected <K 2048|8192>:<threads 1..6>[r][v][L|S]\n", ct); abort(); }
                const unsigned ckc = strchr(ct, 'S') ? 4u : strchr(ct, 'L') ? (ck == 2048 ? 3u : 5u) : (ck == 2048 ? 1u : 2u);   // L = HVX VTCM loads only, S = scalar ALU only, else the GEMV tile
                opt_md_vbcfg |= (ckc << 8) | (cth << 11) | (strchr(ct, 'r') ? 1u << 14 : 0u) | (strchr(ct, 'v') ? 1u << 15 : 0u); }   // <K>:<T>[r][v]: r = operands in the DMA ring, v = gemv.a1.k4.shr.p   // contended replay: <K>:<GEMV threads>
            if (const char * nb = getenv("GGML_HEXAGON_MDEBBATCHES")) opt_md_vbcfg |= ((uint32_t) atoi(nb) & 15u) << 26; }
        }
        if (const char * vb = getenv("GGML_HEXAGON_MDVBENCH")) {   // KVL device bench: group = fa_qk fa_pv fa_qk64 fa_pv64 fa gemv rmsnorm swiglu add fixed all
            const std::string grp = vb;
            if (grp == "fa256") { opt_md_vbcfg |= 0x8u; opt_md_vbmask[0] |= 1ull; }   // leaf: the head_dim-256 decode FA body (records cs 56), not a registry variant
            std::vector<std::string> set;
            if (const char * vs = getenv("GGML_HEXAGON_MDVSET")) { std::string t = vs; size_t p = 0; while (p < t.size()) { size_t e = t.find(',', p); if (e == std::string::npos) e = t.size(); set.push_back(t.substr(p, e - p)); p = e + 1; } }
            for (size_t i = 0; grp != "fa256" && i < sizeof(kvl_ids) / sizeof(kvl_ids[0]); i++) {
                const std::string on = kvl_op_names[kvl_ids[i].op];
                bool in = grp == "all" || grp == on || (grp == "fa" && on.rfind("fa_", 0) == 0) || (grp == "fixed" && (on == "rmsnorm" || on == "swiglu" || on == "add")) ||
                          (grp == "kvl2" && kvl_ids[i].op >= 9);   // fa_qk256 fa_pv256 gdn conv silu rownorm rmsso gnorm gatemul
                if (in && !set.empty()) { in = false; for (auto & x : set) if (x == kvl_ids[i].id) in = true; }
                if (in) opt_md_vbmask[i >> 6] |= 1ull << (i & 63);
            }
            { uint64_t any = 0; for (uint64_t m : opt_md_vbmask) any |= m; if (!any) { GGML_LOG_ERROR("GGML_HEXAGON_MDVBENCH=%s: no variant selected\n", vb); abort(); } }
            if (const char * sh = getenv("GGML_HEXAGON_MDVSHAPE")) for (const char * c = sh; *c; c++) if (*c >= '0' && *c <= '2') opt_md_vbcfg |= 1u << (*c - '0');   // shape indices 0,1,2 (nh 1/2/4, r 1/2)
            if (const char * vc = getenv("GGML_HEXAGON_MDVCHECK")) if (atoi(vc)) opt_md_vbcfg |= 0x10000;   // fp64 correctness check instead of the timing
            if (const char * th = getenv("GGML_HEXAGON_MDVTHR")) opt_md_vbcfg |= (uint32_t) (atoi(th) & 0xff) << 8;
            opt_md_flags |= HTP_MD_BENCH;
        }
        if (const char * kvl = getenv("GGML_HEXAGON_MDKVL")) {
            std::string spec = kvl;
            size_t pos = 0;
            while (pos < spec.size()) {
                size_t e = spec.find(',', pos); if (e == std::string::npos) e = spec.size();
                const std::string item = spec.substr(pos, e - pos); pos = e + 1;
                const size_t eq = item.find('='); if (eq == std::string::npos) continue;
                const std::string opn = item.substr(0, eq), vid = item.substr(eq + 1);
                const int op = kvl_plan_op_of(opn.c_str());   // gdn / conv / silu (slots 11 / 12 / 16); the plan loader checks their device class
                const int found = op < 0 ? -1 : kvl_id_index(vid.c_str(), op);
                if (op < 0 || found < 0 || op >= HTP_KVL_SLOTS) { GGML_LOG_ERROR("GGML_HEXAGON_MDKVL: unknown op/variant '%s'\n", item.c_str()); abort(); }
                opt_md_kvl[op] = (uint8_t) (found + 1);
            }
        }
        if (md_env("GGML_HEXAGON_MDFABOS3")) opt_md_flags2 |= HTP_MD2_FABOS3;
        if (md_env("GGML_HEXAGON_MDFAQ8C"))  opt_md_flags2 |= HTP_MD2_FAQ8C;   // timing experiment, wrong results
        if (md_env("GGML_HEXAGON_MDFAQ8N"))  opt_md_flags2 |= HTP_MD2_FAQ8N;   // timing experiment, wrong results
        // memdec (default off): GGML_HEXAGON_MDSPEC=1 speculative next decode step on the DSP (verified), 2 = + debug words
        {
            const char * v = getenv("GGML_HEXAGON_MDSPEC");
            const int sp = v ? atoi(v) : 0;
            if (sp >= 1) { opt_md_flags2 |= HTP_MD2_SPEC; setenv("GGML_SCHED_PIN_INPUTS", "1", 0); }
            if (sp >= 2) opt_md_flags2 |= HTP_MD2_SPECDBG;
            // GGML_HEXAGON_MDXCONT=1 (with MDSPEC): the DMA agent streams the next step's weights across the batch boundary
            if (sp >= 1 && md_env("GGML_HEXAGON_MDXCONT")) opt_md_flags2 |= HTP_MD2_XCONT;
        }
        if (md_env("GGML_HEXAGON_MDFWHT")) opt_md_flags2 |= HTP_MD2_FWHT;   // memdec (bit-changing)
        if (md_env("GGML_HEXAGON_MDFWHT1")) opt_md_flags2 |= HTP_MD2_FWHT1;
        if (md_env("GGML_HEXAGON_MDFASKX")) opt_md_flags2 |= HTP_MD2_FASKX;
        if (md_env("GGML_HEXAGON_MDATTFQ")) opt_md_flags2 |= HTP_MD2_ATTFQ;
        {
            // memdec: GGML_HEXAGON_MDT1D=1 lm_head tiles packed + 1D descriptors, =2 all GEMVs (unaligned loads), =3 all (valign)
            const char * v = getenv("GGML_HEXAGON_MDT1D");
            const int lv = v ? atoi(v) : 0;
            if (lv > 0) { opt_md_flags2 |= HTP_MD2_T1D; opt_md_t1d = (uint32_t) (lv > 3 ? 3 : lv); }
        }
        if (const char * lk = getenv("GGML_HEXAGON_MDLMK")) {
            // (plan key kernels.lm_head): kernel of the packed 576-B tile-rows (lm_head under MDT1D): 0 = md4_vec_dot_q4_0_1t_c, 1 = p, 2 = p4, 3 = p15 (GEMV-75, v75 only)
            // (htp/lm/lm-kern.c, bit-identical)
            const int v = atoi(lk);
            if (v < 0 || v > 3 || (lk[0] < '0' || lk[0] > '3') || lk[1]) { GGML_LOG_ERROR("GGML_HEXAGON_MDLMK: '%s' is not 0, 1, 2 or 3\n", lk); abort(); }
            if (v && !(opt_md_flags2 & HTP_MD2_T1D)) { GGML_LOG_ERROR("GGML_HEXAGON_MDLMK=%d selects the packed tile-row kernel, but MDT1D is off: lm_head is not packed, the kernel would never run\n", v); abort(); }
            opt_md_kvl[HTP_KVL_SLOT_LMHEAD] = (uint8_t) v;
        }
        if (getenv("GGML_HEXAGON_MDGDNK")) { GGML_LOG_ERROR("GGML_HEXAGON_MDGDNK is retired: the GDN decode kernel is kernels.kvl.gdn (GGML_HEXAGON_MDKVL gdn=<id>)\n"); abort(); }
        if ((opt_md_tail & HTP_TAIL_HVT) && (opt_md_tail & HTP_TAIL_VPROTO)) {   // an hvx_test arm runs inside a decode batch; it must end well inside the host's V wait (no larger limit as a workaround)
            const uint32_t arm_ms = opt_md_kvl[HTP_KVL_SLOT_KGDN] != 0 ? HTP_HVT_AB_ARM_MS : HTP_HVT_ARM_MS;   // kernels.kvl.gdn turns the arms into the default-vs-variant A/B
            if (2 * arm_ms > HTP_V_WAIT_MS) { GGML_LOG_ERROR("ggml-hex: diag.hvx_test arms of %u ms do not fit the V-protocol wait of %u ms per batch (step.vproto): select kernels.kvl.gdn (A/B arms of %u ms) or use a plan without step.vproto\n", arm_ms, (unsigned) HTP_V_WAIT_MS, (unsigned) HTP_HVT_AB_ARM_MS); abort(); }
        }
        if (const char * ck = getenv("GGML_HEXAGON_MDCONVK")) {   // (plan key kernels.conv): conv unit kernel 0 = gathers, 1 = perm (bit-identical)
            if ((ck[0] != '0' && ck[0] != '1') || ck[1]) { GGML_LOG_ERROR("GGML_HEXAGON_MDCONVK: '%s' is not 0 or 1\n", ck); abort(); }
            opt_md_kvl[HTP_KVL_SLOT_CONV] = (uint8_t) (ck[0] - '0');
        }
        {
            // memdec
            const char * v;
            opt_md_split = (v = getenv("GGML_HEXAGON_MDSPLIT")) ? atoi(v) : 0;
            opt_md_alog  = md_env("GGML_HEXAGON_MDALOG");
            md_alloc_late = md_env("GGML_HEXAGON_MDALATE");
            if (md_env("GGML_HEXAGON_MDMAP")) opt_md_flags3 |= HTP_MD3_MAP;
            if (md_env("GGML_HEXAGON_MDD2T")) opt_md_flags3 |= HTP_MD3_D2T;
            if (md_env("GGML_HEXAGON_MDB8"))  opt_md_flags3 |= HTP_MD3_B8;
            if (md_env("GGML_HEXAGON_MDSK2")) opt_md_flags3 |= HTP_MD3_SK2;
    if ((opt_md_flags3 & HTP_MD3_SK2) && (opt_md_flags & HTP_MD_PAIR) && opt_md_split) GGML_ABORT("ggml-hex: memdec step FAILURE code 180 arg 0x0: MDSK2 with the pair GEMV (MDKERN=2 / md4p) on the split layout (MDSPLIT) calls the 640-B layout kernel on split data: wrong results\n");
            if (md_env("GGML_HEXAGON_MDSR1D")) opt_md_flags3 |= HTP_MD3_SR1D;
            if ((v = getenv("GGML_HEXAGON_MDD2R")) && atoi(v) > 0) {
                // =n: split tile-rows as 2-D descriptors of contiguous rows: n = 1..13 -> 576 1152 2304 4608 9216 288 192 128 256 512 64 96 144 B
                opt_md_flags3 |= HTP_MD3_D2R | (((uint32_t) std::clamp(atoi(v) - 1, 0, 12) << HTP_MD3_D2RS_SH) & HTP_MD3_D2RS_M);
            }
            if ((v = getenv("GGML_HEXAGON_MDMERGE")))  opt_md_flags3 |= ((uint32_t) std::clamp(atoi(v), 0, 15) << HTP_MD3_MERGE_SH) & HTP_MD3_MERGE_M;
            if ((v = getenv("GGML_HEXAGON_MDPOLLC")))  opt_md_flags3 |= ((uint32_t) std::clamp(atoi(v), 0, 7) << HTP_MD3_POLL_SH) & HTP_MD3_POLL_M;
            if ((v = getenv("GGML_HEXAGON_MDISSUE")))  opt_md_flags3 |= ((uint32_t) std::clamp(atoi(v), 0, 15) << HTP_MD3_ISSUE_SH) & HTP_MD3_ISSUE_M;
            // memdec: K/V blocks as records of the agent stream (needs MDFA5), layer-0 warm start
            if (md_env("GGML_HEXAGON_MDKVS"))  opt_md_flags2 |= HTP_MD2_KVS;
            if ((v = getenv("GGML_HEXAGON_MDWARM")) && atoi(v) > 0) {   // =1 code l2fetch, =2 page touch, =3 both
                opt_md_flags3 |= HTP_MD3_WARM;
                opt_md_qcap = (opt_md_qcap & 0x3fffffffu) | ((uint32_t) (atoi(v) & 3) << 30);
            }
            if (opt_md_split || opt_md_alog || opt_md_flags3) {
                GGML_LOG_INFO("ggml-hex: memdec M8: split %d alog %d flags3 0x%x\n", opt_md_split, opt_md_alog, opt_md_flags3);
            }
        }
        if (md_env("GGML_HEXAGON_MDFAXQK")) opt_md_flags2 |= HTP_MD2_FAXQK;   // timing experiment, wrong results
        if (md_env("GGML_HEXAGON_MDFAXPV")) opt_md_flags2 |= HTP_MD2_FAXPV;   // timing experiment, wrong results
        {
            // memdec: GGML_HEXAGON_MDFASK=N split-K decode FA with N 64-position blocks per segment (bit-changing)
            const char * v = getenv("GGML_HEXAGON_MDFASK");
            const int nb = v ? atoi(v) : 0;
            if (nb > 0) { opt_md_flags2 |= HTP_MD2_FASK; opt_md_fask = (uint32_t) (nb > 255 ? 255 : nb); }
        }
        opt_md_fadec = md_env("GGML_HEXAGON_MDFADEC");
        if (opt_md_flags2 || opt_md_fadec) {
            GGML_LOG_INFO("ggml-hex: memdec M5: flags2 0x%x fadec %d\n", opt_md_flags2, opt_md_fadec);
        }
        opt_md_fuse = ((str_mdf_norm && atoi(str_mdf_norm)) ? MD_FUSE_NORM : 0) |
                      ((str_mdf_glu  && atoi(str_mdf_glu))  ? MD_FUSE_GLU  : 0) |
                      ((str_mdf_rope && atoi(str_mdf_rope)) ? MD_FUSE_ROPE : 0) |
                      ((str_mdf_sr   && atoi(str_mdf_sr))   ? MD_FUSE_SR   : 0);
        if (opt_md_fuse) {
            opt_md_flags |= HTP_MD_FUSE;
            GGML_LOG_INFO("ggml-hex: memdec: op fusion mask 0x%x (norm %d glu %d rope %d set_rows %d)\n", opt_md_fuse,
                          !!(opt_md_fuse & MD_FUSE_NORM), !!(opt_md_fuse & MD_FUSE_GLU), !!(opt_md_fuse & MD_FUSE_ROPE),
                          !!(opt_md_fuse & MD_FUSE_SR));
        }
    }
    opt_md_hosttime = str_md_htime ? atoi(str_md_htime) : 0;
    if (opt_md_hosttime) {
        opt_md_flags |= (1U << 5); // DSP writes qtimer stamps into the memdec result area (no other effect)
    }
    if (str_md_fastd && atoi(str_md_fastd)) {
        opt_md_flags |= HTP_MD_FASTDIRTY;
    }
    if (str_md_infl) {
        opt_md_flags |= ((uint32_t) atoi(str_md_infl) & 0xff) << 8; // agent: max outstanding descriptors outside GEMVs
    }
    {
        // memdec: GGML_HEXAGON_PF_INFLIGHT16=N -> in-flight bound N x 16 KiB (up to 4 MiB) while a shared op runs
        const char * s16 = getenv("GGML_HEXAGON_PF_INFLIGHT16");
        if (s16 && atoi(s16) > 0) {
            opt_md_flags = (opt_md_flags & ~(0xffu << 8)) | (((uint32_t) atoi(s16) & 0xff) << 8) | HTP_MD_INFL16;
        }
    }
    if (opt_md_flags) {
        GGML_LOG_INFO("ggml-hex: memdec: xprefetch %d pf-vtcm %zu dmabench %d nocomp %d flags 0x%x\n",
                      opt_md_xpf, opt_md_pf_vtcm, opt_md_bench, opt_md_nocomp, opt_md_flags);
    }
    opt_fa_select = str_fa_select ? atoi(str_fa_select)                   : opt_fa_select;
    opt_fa_head_split = str_fa_head_split ? atoi(str_fa_head_split)       : opt_fa_head_split;
    opt_gdn_select    = str_gdn_select    ? atoi(str_gdn_select)          : opt_gdn_select;
    opt_ar_select     = str_ar_select     ? atoi(str_ar_select)           : opt_ar_select;
    opt_ar_scatter    = str_ar_scatter    ? atoi(str_ar_scatter)          : opt_ar_scatter;

    if (str_mbuf) {
        const char * p = str_mbuf;
        for (int idx = 0; idx < 3 && p && *p; idx++) {
            while (*p == ' ') p++;
            const char * comma = strchr(p, ',');
            size_t len = comma ? (size_t)(comma - p) : strlen(p);
            while (len > 0 && p[len - 1] == ' ') len--;
            if (len > 0) {
                std::string token(p, len);
                if (idx == 0) opt_mbuf_dyn    = parse_size(token.c_str());
                if (idx == 1) opt_mbuf_static = parse_size(token.c_str());
                if (idx == 2) opt_mbuf_total  = parse_size(token.c_str());
            }
            if (!comma) break;
            p = comma + 1;
        }
    }
    opt_vmem    = str_vmem    ? parse_size(str_vmem)   : opt_vmem;
    opt_hostbuf = str_hostbuf ? atoi(str_hostbuf) != 0 : opt_hostbuf;

    // Parse device configuration
    const char * str_devices  = getenv("GGML_HEXAGON_DEVICES");
    if (!str_devices && str_ndev && str_ndev[0] != '\0') {
        GGML_LOG_WARN("DEPRECATED: GGML_HEXAGON_NDEV is deprecated. use GGML_HEXAGON_DEVICES instead\n");
        str_devices = str_ndev;
    }

    if (str_devices && str_devices[0] != '\0') {
        bool is_single_number = true;
        for (int i = 0; str_devices[i] != '\0'; i++) {
            if (!isdigit((unsigned char)str_devices[i])) {
                is_single_number = false;
                break;
            }
        }
        if (is_single_number) {
            int n = atoi(str_devices);
            if (n < 1) n = 1;
            if (n > GGML_HEXAGON_MAX_SESSIONS) n = GGML_HEXAGON_MAX_SESSIONS;
            opt_ndev = n;
            for (size_t i = 0; i < opt_ndev; i++) {
                opt_device_configs[i].physical_idx = 0;
                opt_device_configs[i].virtual_idx  = (int)i;
                opt_device_configs[i].name         = "HTP" + std::to_string(i);
                opt_device_configs[i].mdev_group.clear();
            }
        } else {
            std::string s_devices(str_devices);
            std::vector<std::string> items;
            std::string curr_item;
            int bracket_depth = 0;
            for (char ch : s_devices) {
                if (ch == '[') {
                    bracket_depth++;
                    curr_item += ch;
                } else if (ch == ']') {
                    if (bracket_depth > 0) bracket_depth--;
                    curr_item += ch;
                } else if (ch == ',' && bracket_depth == 0) {
                    size_t s = curr_item.find_first_not_of(" \t\r\n");
                    size_t e = curr_item.find_last_not_of(" \t\r\n");
                    if (s != std::string::npos) {
                        items.push_back(curr_item.substr(s, e - s + 1));
                    }
                    curr_item.clear();
                } else {
                    curr_item += ch;
                }
            }
            size_t s = curr_item.find_first_not_of(" \t\r\n");
            size_t e = curr_item.find_last_not_of(" \t\r\n");
            if (s != std::string::npos) {
                items.push_back(curr_item.substr(s, e - s + 1));
            }

            opt_ndev = 0;
            for (const auto & item : items) {
                size_t b_open  = item.find('[');
                size_t b_close = item.rfind(']');

                if (b_open != std::string::npos && b_close != std::string::npos && b_close > b_open) {
                    // Grouped / composite syntax: Name[phys_spec:virt] or Name[phys_spec]
                    std::string dev_name = item.substr(0, b_open);
                    std::string content  = item.substr(b_open + 1, b_close - b_open - 1);

                    int virt = 0;
                    std::string phys_spec = content;
                    size_t colon_pos = content.find(':');
                    if (colon_pos != std::string::npos) {
                        phys_spec = content.substr(0, colon_pos);
                        try {
                            virt = std::stoi(content.substr(colon_pos + 1));
                        } catch (...) {
                            virt = 0;
                        }
                    } else {
                        size_t dev_colon = dev_name.find(':');
                        if (dev_colon != std::string::npos) {
                            try {
                                virt = std::stoi(dev_name.substr(dev_colon + 1));
                            } catch (...) {
                                virt = 0;
                            }
                        }
                    }

                    // Parse physical indices from phys_spec (e.g. 0-1, 0,1, 0-3, etc.)
                    std::vector<int> phys_list;
                    std::stringstream pss(phys_spec);
                    std::string p_part;
                    while (std::getline(pss, p_part, ',')) {
                        size_t ps = p_part.find_first_not_of(" \t\r\n");
                        size_t pe = p_part.find_last_not_of(" \t\r\n");
                        if (ps == std::string::npos) continue;
                        p_part = p_part.substr(ps, pe - ps + 1);

                        size_t dash_pos = p_part.find('-');
                        if (dash_pos != std::string::npos) {
                            try {
                                int p_start = std::stoi(p_part.substr(0, dash_pos));
                                int p_end   = std::stoi(p_part.substr(dash_pos + 1));
                                for (int p = p_start; p <= p_end; p++) {
                                    if (std::find(phys_list.begin(), phys_list.end(), p) == phys_list.end()) {
                                        phys_list.push_back(p);
                                    }
                                }
                            } catch (...) {
                                GGML_LOG_WARN("ggml-hex: failed to parse physical range in '%s'\n", p_part.c_str());
                            }
                        } else {
                            try {
                                int p = std::stoi(p_part);
                                if (std::find(phys_list.begin(), phys_list.end(), p) == phys_list.end()) {
                                    phys_list.push_back(p);
                                }
                            } catch (...) {
                                GGML_LOG_WARN("ggml-hex: failed to parse physical index in '%s'\n", p_part.c_str());
                            }
                        }
                    }

                    if (phys_list.empty()) {
                        phys_list.push_back(0);
                    }

                    if (opt_ndev < GGML_HEXAGON_MAX_SESSIONS) {
                        auto & cfg = opt_device_configs[opt_ndev];
                        cfg.name         = dev_name;
                        cfg.physical_idx = phys_list[0];
                        cfg.virtual_idx  = virt;
                        cfg.mdev_group.clear();

                        for (size_t k = 1; k < phys_list.size(); k++) {
                            ggml_hexagon_device_config sub_cfg;
                            sub_cfg.physical_idx = phys_list[k];
                            sub_cfg.virtual_idx  = virt;
                            sub_cfg.name         = "HTP" + std::to_string(phys_list[k]) + ":" + std::to_string(virt);
                            cfg.mdev_group.push_back(sub_cfg);
                        }
                        opt_ndev++;
                    } else {
                        GGML_LOG_WARN("ggml-hex: max sessions limit reached (%d), ignoring device %s\n", GGML_HEXAGON_MAX_SESSIONS, item.c_str());
                    }
                } else if (item.rfind("HTP", 0) == 0) {
                    std::string rest = item.substr(3);
                    size_t colon_pos = rest.find(':');
                    int phys = 0;
                    int virt = 0;
                    try {
                        if (colon_pos == std::string::npos) {
                            phys = std::stoi(rest);
                            virt = 0;
                        } else {
                            phys = std::stoi(rest.substr(0, colon_pos));
                            virt = std::stoi(rest.substr(colon_pos + 1));
                        }
                    } catch (...) {
                        GGML_LOG_WARN("ggml-hex: failed to parse device index in '%s'\n", item.c_str());
                        continue;
                    }

                    if (opt_ndev < GGML_HEXAGON_MAX_SESSIONS) {
                        opt_device_configs[opt_ndev].physical_idx = phys;
                        opt_device_configs[opt_ndev].virtual_idx  = virt;
                        opt_device_configs[opt_ndev].name         = colon_pos == std::string::npos
                            ? "HTP" + std::to_string(phys)
                            : "HTP" + std::to_string(phys) + ":" + std::to_string(virt);
                        opt_device_configs[opt_ndev].mdev_group.clear();
                        opt_ndev++;
                    } else {
                        GGML_LOG_WARN("ggml-hex: max sessions limit reached (%d), ignoring device %s\n", GGML_HEXAGON_MAX_SESSIONS, item.c_str());
                    }
                } else {
                    GGML_LOG_WARN("ggml-hex: invalid device name format '%s', must start with HTP\n", item.c_str());
                }
            }
        }
    } else {
        opt_ndev = 1;
        opt_device_configs[0].physical_idx = 0;
        opt_device_configs[0].virtual_idx  = 0;
        opt_device_configs[0].name         = "HTP0";
        opt_device_configs[0].mdev_group.clear();
    }

#if defined(__ANDROID__)
    if (opt_arch < 75) {
        opt_ndev = 1;
        GGML_LOG_WARN("ggml-hex: forcing ndev to 1 for SoCs archs lower than v75.\n");
    }
#endif

    // Resolve domain info for all configured devices
    ggml_hexagon_discover_devices();

    if (str_profile) {
        opt_pmu_evt = [&]() -> std::vector<uint32_t> {
            auto v  = str_to_vec<uint32_t>(str_profile);
            switch (v.size()) {
                case 1:  opt_profile = v[0]; return opt_pmu_evt; // mode with default pmu events
                case 8:  opt_profile = 2;    return v;           // mode with custom  pmu events
                default: opt_profile = 0;    return {};          // garbage input
            }}();
        if (opt_profile == 1) opt_pmu_evt = {};
        GGML_LOG_INFO("ggml-hex: Profiling mode %u : pmu-evt [ %s ]\n", opt_profile,
                vec_to_str<uint32_t, 16>(opt_pmu_evt).c_str());
    }

    reg->context = new ggml_hexagon_registry(reg);
}

static const struct ggml_backend_reg_i ggml_backend_hexagon_reg_i = {
    /* .get_name         = */ ggml_backend_hexagon_reg_get_name,
    /* .get_device_count = */ ggml_backend_hexagon_reg_get_device_count,
    /* .get_device       = */ ggml_backend_hexagon_reg_get_device,
    /* .get_proc_address = */ ggml_backend_hexagon_get_proc_address,
};

ggml_backend_reg_t ggml_backend_hexagon_reg(void) {
    static bool initialized = false;

    static ggml_backend_reg reg = { /* .api_version = */ GGML_BACKEND_API_VERSION,
                                    /* .iface       = */ ggml_backend_hexagon_reg_i,
                                    /* .context     = */ NULL };

    {
        static std::mutex           mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            auto nErr = htpdrv_init();
            if (nErr != AEE_SUCCESS) {
                return NULL;
            }

            ggml_hexagon_init(&reg);
            md_resv_make();   // memdec slowmem: GGML_HEXAGON_MDRESV
        }

        initialized = true;
    }

    return &reg;
}

GGML_BACKEND_DL_IMPL(ggml_backend_hexagon_reg)

static void gc_dump_at_exit() {
    const char * p = getenv("GGML_HEXAGON_MDGCDUMP");
    if ((!opt_gc_quiet && !opt_farec && !opt_armchk) || !p || !*p) return;
    FILE * fp = fopen(p, "w");
    if (!fp) return;
    for (const auto & r : far_log) {
        fprintf(fp, "farec n %u op %u nkv %u heads %u out %08x K", r[0], r[1], r[2] & 0xffff, r[2] >> 16, r[3]);
        for (int b = 0; b < 16; b++) fprintf(fp, " %08x", r[4 + b]);
        fprintf(fp, " V");
        for (int b = 0; b < 16; b++) fprintf(fp, " %08x", r[20 + b]);
        fprintf(fp, "\n");
    }
    for (uint32_t i = 0; i < spec_ev_n; i++) fprintf(fp, "specev kind %u step %u reason %u spec_tok %u off %u a %u b %u\n", spec_ev[i][0], spec_ev[i][1], spec_ev[i][2] & 0xfff, spec_ev[i][2] >> 12, spec_ev[i][3], spec_ev[i][4], spec_ev[i][5]);
    for (const auto & r : armr_log) { float v1, v2; memcpy(&v1, &r[5], 4); memcpy(&v2, &r[7], 4);
        fprintf(fp, "armlog ordinal %u step %u hashArm %08x top1 %d %.6f top2 %d %.6f stale_tiles %u first_stale 0x%08x hashFinal %08x%s\n", r[1], r[2], r[3], (int) r[4], v1, (int) r[6], v2, r[8], r[9], r[10], r[3] != r[10] ? " CHANGED" : ""); }
    if (opt_armchk) { fprintf(fp, "armchk arms %u bad_events %u\n", arm_cnt, arm_ev_n); for (uint32_t i = 0; i < arm_ev_n; i++) fprintf(fp, "armchk step %u tok_used %u tok_logits %u flags 0x%x(1 fused, 2 amax_bad, 4 embedding differs) e0 %08x e2_0 %08x\n", arm_ev[i][0], arm_ev[i][1], arm_ev[i][2], arm_ev[i][3], arm_ev[i][4], arm_ev[i][5]); }
    if (!opt_gc_quiet) { fclose(fp); return; }
    fprintf(fp, "mdgdnchk ops %u R %u R!=D %u W!=D %u (D %u) R!=W(noD) %u unmatched %u first 0x%08x inputs-stale %u (first 0x%08x)\n", gc_sum_words[0], gc_sum_words[1], gc_sum_words[2], gc_sum_words[3], gc_sum_words[4], gc_sum_words[5], gc_sum_words[6], gc_sum_words[7], gc_sum_words[8], gc_sum_words[9]);
    for (const auto & r : gc_log) fprintf(fp, "gcrec op %u layer %u in %08x %08x %08x %08x %08x w %08x %08x %08x %08x\n", r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10]);
    fclose(fp);
}
