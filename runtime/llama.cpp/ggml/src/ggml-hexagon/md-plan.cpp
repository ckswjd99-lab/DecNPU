// memdec: scheduler plan file loader (see md-plan.h). Format "mdplan" v1, emitted by memsched (sched/tools/plan2file.py)
//
// {
//   "mdplan": 1, "name": "...", "n_kv": 256,
//   "model":   {"name", "arch", "n_layer", "d_model", "d_ff", "n_head", "n_head_kv", "head_dim", "vocab", "qk_norm", "max_trow_bytes"},
//   "threads": {"n": 6 (v79) | 4 (v75), "consumers": 5 (v79) | 4 (v75 with agentx), "agent": "dedicated" | "shared" | "off", "agent_thread": 5, "fa": 6 | 5, "fa_balance": "contig" | "gqa" | "block"},
//   "vtcm":    {"bytes": 8388608, "ring": <bytes>, "fa_scratch": "stock" | "compact", "decode_reserve": <bytes>},
//              (VTCM split: compact = MDF2 0x10000 FACOMPACT;: decode_reserve = reserve of the decode graphs, MDPFDEC + MDRING
//               DECKP | BIG2, op area >= 512 KiB; ring = the decode reserve without decode_reserve, with it the op area VTCM - ring of the
//               DECKP decode kernels. Only decode graphs reserve VTCM: warm-up / prefill run with the whole VTCM and the stock path, so the
//               reserve never changes their kernel parameters)
//   "stream":  {"order": "op", "kv": "per-thread" | "fa0" | "agent-chain" | "records", "qcap": <bytes>, "shared_cap": <bytes>,
//               "tmax": 256 | 512, "agent_tiles": true, "xcont": bool, "layout": "tiled" | "split",
//               "desc": {"lm_head": "2d-tile" | "1d" | "split", "fast": "2d-tile" | "2d-576" | "1d", "slow": ...}, "regions": "none" | "map",
//               "prewalk": {"stride": <bytes>, "dist": <bytes>, "seg": <bytes>, "all": bool}},
//              (same-chain translation pre-walk of the slow chunks, GGML_HEXAGON_MDLEAF; absent = off)
//   "kernels": {"gemv": "base" | "md4", "fa": "base" | "g2" | "bo" | "bo2" | "hmx" | "x", "fa_fallback": "base" | "g2", (x:, Qwen3.5 head_dim-256 HVX decode FA, class E)
//               "fa_body": "stock" | "x", "fa_cur": "off" | "on", "fa_early": bool, "fa_softmax": "f16" | "f32", "fa_mac": "qf32" | "sf", "fa_qk": "kvl" | "t16" | "hmx", "fa_hmx": "off" | "block" | "pv"},   (fa_cur: attend over the cached rows, merge the current token's row last; MDF2 bit 30)   (x = memdec FA exact ILP block bodies, MDF2 0xfe0000; bo/bo2, head_dim 128 or 64)
//               "kvl": {"fa_qk"|"fa_pv"|"gemv"|"rmsnorm"|"swiglu": "<kernel variant library id>"}  (htp/kvl registry, GGML_HEXAGON_MDKVL; default = existing kernel)
//                      (kvl-plan.h): "gdn" | "conv" | "silu": {"id": "<id>", "class": "B" | "E"} (the device-checked class of the variant on the plan's chip)
//               "lm_head": "c" | "p" | "p4" | "p15"  (LM: kernel of the packed lm_head tile-rows; GGML_HEXAGON_MDLMK; c = md4_vec_dot_q4_0_1t_c, bit-identical;
//                                                    p15 = GEMV-75 modulo-scheduled p, v75 only: another chip fails the step with reason 160)
//   "fuse":    ["norm", "glu", "rope", "sr", "att"],
//   "step":    {"spec": bool, "warm": 0..3, "tail": "stock" | "defer"},   (TAIL: defer = MDF2 0x18 DEFERPW | HMXKEEP; spec + xcont)
//   "host":    {"reuse", "poll", "greedy", "oppoll", "fastdirty", "rowdirty", "oppf": bool, "alloc": "default" | "weights-first",
//               "head": "first" | "last", "dirty_scan": "full" | "hi"},   (TAIL: hi = MDF2 0x4000000 DIRTYHI)
//   "qwen35":  {"gdn_ops": <MDGDN mask>, "state": "records" | "op-dma", "act_big", "qfuse", "ping_pong", "hmx_poll", "l2pf",
//               "dr_compact", "dma_dirty": bool, "state_wb": "consumers" | "agent", "wb_group": heads (0 = all),
//               "kv": "op" | "records", "rs_prealloc", "save_first", "poll_unarmed", "act_huge": bool}   (Q35KV: MDIDLE 0x800000 HKVS, host-only bits;
//               Q35BIG act_huge = MDQ35 bit 32: md4 activation area 384 KiB + fuse area 80 KiB;
//               0x20000000 RSPRE (needs ping_pong), 0x40000000 SAVE0 (needs step.spec), 0x80000000 APOLL (needs host.oppoll false))
//               (Qwen3.5 / qwen35 arch: MDGDN, MDQ35 bits 1 / 2 / 8, MDIDLE bits; with it
//               host.dirty_scan hi = MDQ35 bit 4, vtcm.decode_kparams "reduced" = MDQ35 bit 16 BIGRING, step.keepl2 = MDF2 0x4,
//               step.tail_fast = MDTAIL 0xa; model.n_layer = GGUF block_count, model.decode_layers = layers run in decode)
//   "extra":   {"GGML_HEXAGON_...": "value"},      (experiment pass-through, logged)
//   "memsched": {...}                               (provenance: scheduler plan, prediction; not interpreted)
// }
//
// Stream semantics: the DMA agent (thread n-1) issues every GEMV weight tile-row in op order through its one chain into the
// VTCM ring; "kv" says who moves the decode-FA K/V (per-thread strided loads, FA thread 0 into a resident copy, the agent
// chain ahead of the next tiles, or records of the agent's ordered stream at the FA position). "desc" is the descriptor shape
// per tile range: lm_head, tile-rows in fast chunks, tile-rows in slow chunks (the 8 MiB-chunk map is measured at startup:
// regions "map"). The runtime decides everything per batch from these words; per-op thread masks beyond the agent/FA split
// are not executable yet and therefore not part of v1.
#include "md-plan.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <unistd.h>

#include "../../../vendor/nlohmann/json.hpp"
#include "htp/kvl/kvl-ids.h"
#include "kvl-plan.h"   // plan-selectable ops, device classes (gdn / conv / silu)

#ifdef MD_PLAN_STANDALONE
#    define MDP_INFO(...) fprintf(stderr, __VA_ARGS__)
#    define MDP_WARN(...) fprintf(stderr, __VA_ARGS__)
#    define MDP_ERR(...)  fprintf(stderr, __VA_ARGS__)
#    define MDP_ABORT(msg) do { fprintf(stderr, "%s\n", msg); abort(); } while (0)
#else
#    include "ggml-impl.h"
#    define MDP_INFO(...) GGML_LOG_INFO(__VA_ARGS__)
#    define MDP_WARN(...) GGML_LOG_WARN(__VA_ARGS__)
#    define MDP_ERR(...)  GGML_LOG_ERROR(__VA_ARGS__)
#    define MDP_ABORT(msg) GGML_ABORT("%s", msg)
#endif

using json = nlohmann::json;

namespace {

const char * G = "GGML_HEXAGON_";
constexpr int64_t KIB = 1024, MIB = 1024 * 1024;
constexpr int64_t OP_MIN   = 2 * MIB;     // largest decode op layout with weights in the ring (memdec)
// VTCM split: op-area bytes of the resident K/V copy (flash-attn-ops.c: off + kb + vb + mb <= vtcm_size): K + V + the FA scratch
// (stock HVX FA layout per thread: q 4 KiB, K / V 2 x 16 KiB each, mask 16 KiB, acc 4 KiB; compact: q + acc only) + the mask row
static int64_t kv_resident_bytes(int64_t n_kv, int64_t n_head_kv, int64_t head_dim, int64_t fa_thr, bool compact) {
    const int64_t q_acc = 2 * 8 * 512 * fa_thr;
    const int64_t scratch = compact ? q_acc : q_acc + 2 * 2 * 64 * 256 * fa_thr + 128 * 128 * fa_thr;
    return 2 * n_kv * n_head_kv * head_dim * 2 + scratch + (n_kv * 2 + 128 + 127) / 128 * 128;
}
constexpr int64_t T1D3_MAX_ROW = 65536;   // MDT1D=3 wrong output above (S3-lite 3.3)

struct ctx_t {
    md_plan_result * r;
    std::string      where;
    void err(const std::string & s) { r->errors.push_back(s); }
    void warn(const std::string & s) { r->warnings.push_back(s); }
};

// strict accessors: unknown keys are errors (catches typos), types are checked
void check_keys(ctx_t & c, const json & o, const char * sec, std::initializer_list<const char *> allowed) {
    if (!o.is_object()) { c.err(std::string(sec) + ": not an object"); return; }
    std::set<std::string> a(allowed.begin(), allowed.end());
    for (auto it = o.begin(); it != o.end(); ++it)
        if (!a.count(it.key())) c.err(std::string(sec) + ": unknown key '" + it.key() + "'");
}
const json & sub(const json & o, const char * k) { static const json E = json::object(); return o.contains(k) ? o.at(k) : E; }
std::string gs(ctx_t & c, const json & o, const char * sec, const char * k, const char * def, std::initializer_list<const char *> dom) {
    std::string v = def;
    if (o.contains(k)) { if (!o.at(k).is_string()) { c.err(std::string(sec) + "." + k + ": not a string"); return def; } v = o.at(k).get<std::string>(); }
    for (auto d : dom) if (v == d) return v;
    std::string m = std::string(sec) + "." + k + ": '" + v + "' not one of {";
    for (auto d : dom) m += std::string(d) + " ";
    c.err(m + "}"); return def;
}
int64_t gi(ctx_t & c, const json & o, const char * sec, const char * k, int64_t def) {
    if (!o.contains(k)) return def;
    if (!o.at(k).is_number_integer()) { c.err(std::string(sec) + "." + k + ": not an integer"); return def; }
    return o.at(k).get<int64_t>();
}
bool gb(ctx_t & c, const json & o, const char * sec, const char * k, bool def) {
    if (!o.contains(k)) return def;
    if (!o.at(k).is_boolean()) { c.err(std::string(sec) + "." + k + ": not a bool"); return def; }
    return o.at(k).get<bool>();
}

// plan key kernels.variants (sched/variants/registry.json ids): {"gemv": "gemv.md4p", "fa": "fa.bo2.x", "<op>": "kvl.<library id>"}; expanded into the
// older kernels keys (gemv / fa / fa_body) and kernels.kvl before the normal parse, so both spellings give the same words
static void expand_variants(ctx_t & c, json & K) {
    if (!K.contains("variants")) return;
    if (!K["variants"].is_object()) { c.err("kernels.variants: not an object"); return; }
    for (auto it = K["variants"].begin(); it != K["variants"].end(); ++it) {
        const std::string v = it.value().is_string() ? it.value().get<std::string>() : "";
        if (v.rfind("gemv.", 0) == 0) K["gemv"] = v.substr(5);
        else if (v.rfind("fa.", 0) == 0) {
            std::string r = v.substr(3);
            if (r.size() > 2 && r.compare(r.size() - 2, 2, ".x") == 0) { K["fa_body"] = "x"; r = r.substr(0, r.size() - 2); }
            K["fa"] = r;
        } else if (v.rfind("kvl.", 0) == 0) {
            const std::string id = v.substr(4);
            int op = -1; for (size_t i = 0; i < sizeof(kvl_ids) / sizeof(kvl_ids[0]); i++) if (id == kvl_ids[i].id) op = kvl_ids[i].op;
            if (op < 0) c.err("kernels.variants." + it.key() + ": unknown kernel variant library id '" + id + "'");
            else K["kvl"][kvl_op_names[op]] = id;
        } else c.err("kernels.variants." + it.key() + ": '" + v + "' is selected by other plan keys (fuse / threads), not by kernels.variants yet");
    }
    K.erase("variants");
}

uint32_t fnv1a(const std::string & s) { uint32_t h = 2166136261u; for (unsigned char ch : s) { h ^= ch; h *= 16777619u; } return h; }

}  // namespace

// The DSP silently turns prefetch off when the decode reserve exceeds its cap (main.c, md_pf vtcm limit) or does not hold the areas the
// features need (memdec.c md_pf_batch_begin). Both are plan errors here, so the runtime never runs a plan different from the one predicted.
void md_plan_reserve_check(const std::vector<std::pair<std::string, std::string>> & keys, int64_t vtcm, std::vector<std::string> & errs) {
    std::map<std::string, uint64_t> k;
    for (auto & kv : keys) k[kv.first] = strtoull(kv.second.c_str(), nullptr, 0);
    auto o = [&](const char * n) { auto it = k.find(std::string(G) + n); return it == k.end() ? (uint64_t) 0 : it->second; };
    const int64_t r = (int64_t) ((o("MDPFDEC") ? o("MDPFDEC") : o("PF_VTCM")) & ~4095ull);
    if (!o("XPREFETCH") || !r) return;
    const uint64_t f2 = (o("MDF2") | ((o("MDQ35") & 0x3full) << 24)) & 0xffffffffull;
    const bool big2 = (o("MDRING") & (1u << 11)) != 0, bigring = (f2 & (1u << 28)) != 0;
    const int64_t cap = big2 ? vtcm - 512 * 1024 : (bigring ? vtcm / 8 * 7 : vtcm / 4 * 3);
    if (r > cap) { errs.push_back("decode reserve " + std::to_string(r) + " B exceeds the DSP cap " + std::to_string(cap) + " B (prefetch would be turned off silently)"); return; }
    const bool ded = o("XPREFETCH") == 2, fash = o("MDFASH") || o("MDKVPF");
    const int64_t act = o("MDKERN") >= 1 ? ((f2 & (1u << 29)) ? 384 : (f2 & (1u << 24)) ? 192 : 128) * 1024 : 0;
    int64_t kv = (o("MDKVPF") && fash) ? ((o("MDIDLE") & (1u << 6)) ? 512 * 1024 + 8192 : 1024 * 1024 + 2048) : 0;
    const int64_t fuse = (o("MDF_NORM") || o("MDF_GLU") || o("MDF_ROPE") || o("MDF_SR")) ? ((f2 & (1u << 29)) ? 80 : 32) * 1024 : 0;
    const int64_t kvw = (o("MDKVS") && ded && fash && !kv && !o("MDFAKV")) ? (int64_t) (o("MDRING") & 0xf) * 256 * 1024 : 0;
    const int64_t leaf = (o("MDLEAF") & 1) ? 4096 : 0;
    const int64_t fixed = 8 * 256 + act + kv + fuse + kvw + leaf;
    if (r < fixed + 512 * 1024) errs.push_back("decode reserve " + std::to_string(r) + " B is smaller than the feature areas " + std::to_string(fixed) + " B + 512 KiB ring minimum (prefetch would be turned off silently)");
}

bool md_plan_resolve(const char * path, md_plan_result & r) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { r.errors.push_back(std::string("cannot open ") + path); return false; }
    std::stringstream ss; ss << f.rdbuf(); const std::string txt = ss.str();
    r.id = fnv1a(txt);
    json j;
    try { j = json::parse(txt); } catch (const std::exception & e) { r.errors.push_back(std::string("JSON parse error: ") + e.what()); return false; }
    ctx_t c{ &r, "" };
    check_keys(c, j, "plan", { "mdplan", "name", "n_kv", "model", "threads", "vtcm", "stream", "kernels", "fuse", "step", "host", "qwen35", "extra", "memsched", "sched", "diag" });
    if (gi(c, j, "plan", "mdplan", 0) != 1) c.err("plan.mdplan: version must be 1");
    r.name = j.contains("name") && j["name"].is_string() ? j["name"].get<std::string>() : std::string("?");
    const int64_t n_kv = gi(c, j, "plan", "n_kv", 0);
    if (n_kv <= 0) c.err("plan.n_kv: missing (design point of the VTCM partition)");

    // ---- model block
    const json & M = sub(j, "model");
    check_keys(c, M, "model", { "name", "arch", "n_layer", "decode_layers", "d_model", "d_ff", "n_head", "n_head_kv", "head_dim", "vocab", "qk_norm", "max_trow_bytes" });
    const std::string arch = M.contains("arch") && M["arch"].is_string() ? M["arch"].get<std::string>() : std::string("qwen3");
    (void) arch;   // model.arch is informational; the engine and the GDN rules follow the plan content (qeng, gdn below)
    r.n_layer = gi(c, M, "model", "n_layer", 0); r.d_model = gi(c, M, "model", "d_model", 0); r.d_ff = gi(c, M, "model", "d_ff", 0);
    const int64_t n_head = gi(c, M, "model", "n_head", 0), n_head_kv = gi(c, M, "model", "n_head_kv", 0), head_dim = gi(c, M, "model", "head_dim", 0);
    r.vocab = gi(c, M, "model", "vocab", 0); r.n_q = n_head * head_dim; r.n_kv_dim = n_head_kv * head_dim;
    const bool qk_norm = gb(c, M, "model", "qk_norm", true);
    const int64_t max_trow = gi(c, M, "model", "max_trow_bytes", 0);
    if (!r.n_layer || !r.d_model || !r.d_ff || !n_head || !n_head_kv || !head_dim || !r.vocab || !max_trow) c.err("model: incomplete fingerprint");

    // ---- threads / VTCM / stream
    const json & T = sub(j, "threads");
    check_keys(c, T, "threads", { "n", "agent", "agent_thread", "fa", "fa_balance", "agentx", "consumers" });
    const int64_t n_thr = gi(c, T, "threads", "n", 6);
    const std::string agent = gs(c, T, "threads", "agent", "off", { "off", "dedicated", "shared" });
    const int64_t agent_th = gi(c, T, "threads", "agent_thread", n_thr - 1);
    const int64_t fa_thr = gi(c, T, "threads", "fa", n_thr);
    const std::string fa_bal = gs(c, T, "threads", "fa_balance", "contig", { "contig", "gqa", "block" });   // block = ring-mode FA split by K/V block (MDFABLK, HTP_T2_FABLK)
    const bool A = agent != "off", DED = agent == "dedicated";
    // agentx (v75): the DMA agent is a 5th, HVX-less scalar thread beyond the n HVX threads (GGML_HEXAGON_MDAGENTX=1): every HVX thread computes, the agent only issues / drains DMA
    const bool AX = gb(c, T, "threads", "agentx", false);
    // consumers: compute workers of the generated schedule = n - (agentx ? 0 : 1) (v79: 5 of 6 HVX contexts, the agent is the 6th; v75: all 4, the agent is the scalar 5th thread).
    // The generators (sched/tools/schedir/plan_threads.py) read this number; the runtime checks ctx->n_threads - 1 == consumers at bind (md-q35.c q_select, reason 4).
    if (T.contains("consumers")) {
        const int64_t cons = gi(c, T, "threads", "consumers", 0);
        if (cons != n_thr - (AX ? 0 : 1)) c.err("threads.consumers: " + std::to_string(n_thr - (AX ? 0 : 1)) + " (= n - (agentx ? 0 : 1)), got " + std::to_string(cons));
    }
    if (AX && !(A && DED && n_thr == 4)) c.err("threads.agentx needs the dedicated agent on the 4-HVX-thread v75 (n = 4)");
    if (n_thr != 6 && n_thr != 4) c.err("threads.n: 6 HVX threads (v79) or 4 (v75, OnePlus 12) (got " + std::to_string(n_thr) + ")");   // DEV2: v75 has 4 HVX contexts; threads.n must match the device (the runtime itself takes the count from hwinfo)
    if (A && agent_th != (AX ? n_thr : n_thr - 1)) c.err("threads.agent_thread: the DMA agent is thread n-1 in the runtime");
    if (fa_thr != n_thr && fa_thr != n_thr - 1) c.err("threads.fa: n or n-1 (agent free during FA)");
    if (fa_thr == n_thr - 1 && !DED) c.err("threads.fa=5 needs the dedicated agent (MDFA5/MDFA5P require XPREFETCH=2)");
    if (fa_bal == "gqa" && fa_thr == n_thr && !AX) c.err("threads.fa_balance=gqa only with fa=5 (MDFA5P)");
    if (fa_bal == "block" && !(DED && ((!AX && fa_thr == n_thr - 1) || (AX && fa_thr == n_thr)))) c.err("threads.fa_balance=block needs the dedicated agent outside the FA threads (v79: fa = n-1; v75 agentx: fa = n, the scalar agent is the extra thread)");

    const json & V = sub(j, "vtcm");
    check_keys(c, V, "vtcm", { "bytes", "ring", "fa_scratch", "decode_reserve", "decode_kparams", "arena", "arena_ddr_ok", "arena_carve_only", "conv_wb", "gdn_rec_buf", "islot", "static" });
    const int64_t arena = gi(c, V, "vtcm", "arena", 0);   // arena of the step-internal intermediates (bytes, taken from the ring; the table generator uses the same value; arena_ddr_ok is read by the generator only)
    // Q35IDLE: decode MUL_MAT kernel parameters with the normal op budget (DECKP, MDRING 0x400) or with the reduced decode op area
    // (BIGRING path: the decode GEMVs keep their own reduced layouts; bit-identical reference of Qwen3.5)
    const std::string dec_kp = gs(c, V, "vtcm", "decode_kparams", "deckp", { "deckp", "reduced" });
    const int64_t dec_res = gi(c, V, "vtcm", "decode_reserve", 0);
    const int64_t vtcm = gi(c, V, "vtcm", "bytes", 8 * MIB), ring = gi(c, V, "vtcm", "ring", 0);
    const bool fa_compact = gs(c, V, "vtcm", "fa_scratch", "stock", { "stock", "compact" }) == "compact";

    const json & S = sub(j, "stream");
    check_keys(c, S, "stream", { "order", "kv", "qcap", "shared_cap", "tmax", "agent_tiles", "xcont", "sched", "assist", "sync_group", "sync_round", "main_release", "graph", "sched_qcap", "layout", "desc", "regions", "prewalk", "buf_layer", "buf_mib", "act_huge", "static", "static_rows", "sd_manifest", "table", "merge", "issue", "poll_cadence", "d2t", "agent_min_kib", "agent_unbounded", "srow", "kv_tiled", "kv_tiled_v", "kv_shadow_bytes" });
    gs(c, S, "stream", "order", "op", { "op" });
    const std::string kv = gs(c, S, "stream", "kv", "per-thread", { "per-thread", "fa0", "agent-chain", "records" });
    const int64_t qcap = gi(c, S, "stream", "qcap", 0), shcap = gi(c, S, "stream", "shared_cap", 80 * KIB), tmax = gi(c, S, "stream", "tmax", 256);
    const int64_t sync_group = gi(c, S, "stream", "sync_group", 8);   // generator input of the schedule tables (sched/tools/schedir): software waits round up to a signal point within this many actions of the producer
    if (sync_group < 1 || sync_group > 64) c.err("stream.sync_group must be 1..64");
    const bool agent_tiles = gb(c, S, "stream", "agent_tiles", true), xcont = gb(c, S, "stream", "xcont", false), sched = gb(c, S, "stream", "sched", false);
    const std::string layout = gs(c, S, "stream", "layout", "tiled", { "tiled", "split" });
    // (rule zero step 3): stream.srow ring = the gammas of the norms folded into GEMVs are ring items of the agent chain (stream engine only)
    const bool srow_ring = gs(c, S, "stream", "srow", "side", { "side", "ring" }) == "ring";
    const bool s_kts = gb(c, S, "stream", "kv_tiled", false);
    const bool s_ktsv = gb(c, S, "stream", "kv_tiled_v", false);   // only V from the tile shadow (with kernels.fa_hmx pv) // K / V records from the tile-layout shadow of the KV cache (MDKVT bytes + MDFAKTS)
    const int64_t s_kts_bytes = gi(c, S, "stream", "kv_shadow_bytes", 0);
    if (srow_ring && sched) c.err("stream.srow is a stream-engine key (the step engine has stream.static)");
    const json & D = sub(S, "desc");
    check_keys(c, D, "stream.desc", { "lm_head", "fast", "slow", "cls" });   // stream.desc.cls {op class: 1d | 2d-576} = generator input (descriptor form of the step tables; the weight layout is unchanged)
    const std::string d_lm = gs(c, D, "stream.desc", "lm_head", "2d-tile", { "2d-tile", "1d", "split" });   // "split" = lm_head in the split tile-row layout (MDSPLIT=2): one contiguous 1-D descriptor per tile-row of any size
    const std::string d_f  = gs(c, D, "stream.desc", "fast", "2d-tile", { "2d-tile", "2d-576", "1d" });
    const std::string d_s  = gs(c, D, "stream.desc", "slow", d_f.c_str(), { "2d-tile", "2d-576", "1d" });
    const std::string regions = gs(c, S, "stream", "regions", "none", { "none", "map" });
    // stream.prewalk {stride, dist, seg} (absent = off)
    const bool pw = S.contains("prewalk");
    int64_t pw_stride = 0, pw_dist = 0, pw_seg = 0;
    bool pw_all = false;
    if (pw) {
        const json & PW = S["prewalk"];
        if (!PW.is_object()) c.err("stream.prewalk: not an object");
        else {
            check_keys(c, PW, "stream.prewalk", { "stride", "dist", "seg", "all" });
            pw_all = gb(c, PW, "stream.prewalk", "all", false);   // HTP_LEAF_ALL: the map's fast chunks too
            pw_stride = gi(c, PW, "stream.prewalk", "stride", 65536); pw_dist = gi(c, PW, "stream.prewalk", "dist", MIB);
            pw_seg = gi(c, PW, "stream.prewalk", "seg", 512 * KIB);
        }
    }

    json K = sub(j, "kernels");
    expand_variants(c, K);
    check_keys(c, K, "kernels", { "gemv", "fa", "fa_fallback", "fa_body", "kvl", "variants", "lm_head", "fa_cur", "fa_early", "fa_softmax", "fa_mac", "fa_qk", "fa_hq_pv", "fa_hq_sfm", "fa_hmx", "fa_hmx_pipe", "fa_qprep", "fa_x_seg", "conv", "gdn", "gemv_slow_k" });
    if (K.contains("gdn")) c.err("kernels.gdn is retired: the GDN decode kernel is kernels.kvl.gdn {\"id\": <registry id>, \"class\": \"B\" | \"E\"} (rows1p / rows2pa are the registry points gdn.r4.p1.* / gdn.r4.p2.p.a.x)");
    const std::string kgv = gs(c, K, "kernels", "gemv", "base", { "base", "md4", "md4p" });   // md4p: md4 + two tile-rows per activation pass (MDKERN=2, split layout)
    const bool kpair = kgv == "md4p";
    if (kpair && layout != "split") c.err("kernels.gemv md4p (two tile-rows per pass) needs the split layout");
    const std::string kg = kpair ? std::string("md4") : kgv;
    const std::string kf = gs(c, K, "kernels", "fa", "base", { "base", "g2", "bo", "bo2", "hmx", "x" });
    const std::string kfb = gs(c, K, "kernels", "fa_fallback", "base", { "base", "g2" });
    // memdec FA: exact ILP block bodies of the block-outer FA (MDF2 0xfe0000 = FAQKX | FAPOST2 | FAQKX4 | FAQKXU | FAPVX | FAQKZ | FASFM4)
    const bool fa_x = gs(c, K, "kernels", "fa_body", "stock", { "stock", "x" }) == "x";
    const bool fa_early = gb(c, K, "kernels", "fa_early", false);   // HTP_T2_FAEARLY: rope_k + the two SET_ROWS of a layer run inside the FA job on the main thread (= worker 0)
    const bool fa_sfx = gs(c, K, "kernels", "fa_softmax", "f16", { "f16", "f32" }) == "f32";   // HTP_T2_FASFEXACT: softmax of the x block bodies in f32
    const bool fa_sf = gs(c, K, "kernels", "fa_mac", "qf32", { "qf32", "sf" }) == "sf";   // QK / PV block bodies on the v79 sf-accumulate instructions (HTP_T2_FASF)
    const std::string fa_qkm = gs(c, K, "kernels", "fa_qk", "kvl", { "kvl", "t16", "hmx" });
    const bool fa_qt = fa_qkm == "t16";   // transposed-tile QK of the block-split FA (HTP_T2_FAQT)
    const bool fa_hq = fa_qkm == "hmx";   // QK of all heads of the block-split FA on HMX (HTP_APOLL_FAHQ)
    const bool fa_hqpv = gb(c, K, "kernels", "fa_hq_pv", false);   // PV: PV of all heads on HMX too (HTP_APOLL_FAHQPV)
    const bool fa_hqsfm = gb(c, K, "kernels", "fa_hq_sfm", false);   // softmax in the transposed layout (HTP_APOLL_FAHQSFM)
    const std::string fa_hxm = gs(c, K, "kernels", "fa_hmx", "off", { "off", "block", "pv" });   // HX2: QK + PV (block) or PV only (pv) of the block-split FA on HMX
    const bool fa_hx = fa_hxm != "off";
    const bool fa_hpipe = gb(c, K, "kernels", "fa_hmx_pipe", false);
    const bool fa_qs = gs(c, K, "kernels", "fa_qprep", "worker", { "worker", "shared" }) == "shared";
    const bool fa_xseg = gs(c, K, "kernels", "fa_x_seg", "auto", { "auto", "threads" }) == "threads";   // segments of the x decode FA = FA threads per KV head
    const bool fa_cur = gs(c, K, "kernels", "fa_cur", "off", { "off", "on" }) == "on";   // FACUR (MDF2 bit 30): cached rows + current-token row merged last

    // kernel variant library (htp/kvl): "kvl": {"fa_qk": "<id>", "fa_pv": "<id>", "gemv": "<id>", "rmsnorm": ..., "swiglu": ..., "add": ...}; ids from the registry
    std::string kvl_word;
    struct kvl2s { int op; std::string id, cls; };
    std::vector<kvl2s> kvl2_sel;   // selections (gdn / conv / silu), checked once threads / stream / kernels.conv are known
    if (K.contains("kvl")) {
        if (!K["kvl"].is_object()) c.err("kernels.kvl: not an object");
        else for (auto it = K["kvl"].begin(); it != K["kvl"].end(); ++it) {
            const int op = kvl_plan_op_of(it.key().c_str());
            std::string vid = it.value().is_string() ? it.value().get<std::string>() : "";
            if (op >= 0 && kvl_classed_op(op)) {   // {"id", "class"}; the device class is checked against the chip below (needs threads.n)
                const json & V2 = it.value();
                if (!V2.is_object() || !V2.contains("id") || !V2["id"].is_string() || !V2.contains("class") || !V2["class"].is_string() || V2.size() != 2) {
                    c.err("kernels.kvl." + it.key() + ": must be {\"id\": \"<registry id>\", \"class\": \"B\" | \"E\"} (the variant's device-checked exactness class on this chip)"); continue;
                }
                vid = V2["id"].get<std::string>();
                kvl2_sel.push_back({ op, vid, V2["class"].get<std::string>() });
            }
            if (op < 0 || kvl_id_index(vid.c_str(), op) < 0) { c.err("kernels.kvl." + it.key() + ": unknown op or variant id '" + vid + "'"); continue; }
            if ((op == 9 || op == 10) && kf != "x") { c.err("kernels.kvl." + it.key() + " replaces a block body of the head_dim-256 x decode FA: needs kernels.fa x"); continue; }
            if ((op <= 1 || op == 7 || op == 8) && !fa_x) { c.err("kernels.kvl." + it.key() + " needs kernels.fa_body=x (the library replaces the exact block bodies of the block-outer FA)"); continue; }
            if (op == 2 && !(kg == "md4" && layout == "split")) { c.err("kernels.kvl.gemv needs kernels.gemv md4/md4p and the split layout (the variants read split tile-rows)"); continue; }
            kvl_word += (kvl_word.empty() ? "" : ",") + it.key() + "=" + vid;
        }
    }

    std::set<std::string> fu;
    if (j.contains("fuse")) {
        if (!j["fuse"].is_array()) c.err("fuse: not an array");
        else for (auto & x : j["fuse"]) {
            const std::string s = x.is_string() ? x.get<std::string>() : "";
            if (s != "norm" && s != "glu" && s != "rope" && s != "sr" && s != "att" && s != "gdnprep" && s != "gnorm" && s != "attf_arena") c.err("fuse: unknown fusion '" + s + "'");
            else fu.insert(s);
        }
    }
    const json & ST = sub(j, "step");
    check_keys(c, ST, "step", { "spec", "warm", "tail", "keepl2", "tail_fast", "vproto", "vcheck", "varm", "lslot", "release_fence", "pub_fence", "ord", "arm_par", "logits", "l2all", "sr_verify", "l2_keep", "arm_dma", "l2_end", "logits_dma", "logits_out" });
    const bool st_keepl2 = gb(c, ST, "step", "keepl2", false), st_fast = gb(c, ST, "step", "tail_fast", false);   // Q35IDLE
    const bool spec = gb(c, ST, "step", "spec", false);
    if (spec) c.err("step.spec was removed with the old speculation path (M4 stage 4): use step.varm (needs stream.sched, stream.xcont, step.vproto)");
    const bool arm_par = gb(c, ST, "step", "arm_par", false);
    const bool arm_dma = gb(c, ST, "step", "arm_dma", false);   // (rule zero): the arm's lm_head tile-row by UDMA into VTCM (HTP_T2_ARMDMA), no l2fetch / cache reads of DDR
    const bool l2_ranges = gs(c, ST, "step", "l2_end", "full", { "full", "ranges" }) == "ranges";   // end of step without a whole-L2 operation (ranged clean / invalidate only)
    const bool logits_dma = gb(c, ST, "step", "logits_dma", false); // the lm_head output row goes from VTCM to DDR by UDMA
    const bool st_ltok = gs(c, ST, "step", "logits", "full", { "full", "token" }) == "token";   // armed steps publish only the greedy token (HTP_IDLE_LTOKEN); identity / accuracy runs need "full" // the armed step's embedding-row dequant split over the op workers (MDF2 0x20 PARTAIL; same scalar code per element)
    const bool l2all = gb(c, ST, "step", "l2all", false);   // plan step.l2all: same-step fresh-data UDMA reads become HVX copies through L2 (needs stream.sched)
    const bool lslot = gb(c, ST, "step", "lslot", false);   // logits double slot: the armed step runs completely before the host request (needs varm)
    const bool varm = gb(c, ST, "step", "varm", false);   // the DSP arms the next step into private input slots and resolves the host request against it (stage 2 of: no miss handling, a miss is fatal)
    const bool vproto = gb(c, ST, "step", "vproto", false), vcheck = gb(c, ST, "step", "vcheck", false);   // commit word V protocol; vcheck = DSP checksum of the published logits, compared by the host
    const int64_t warm = gi(c, ST, "step", "warm", 0);
    const std::string st_tail = gs(c, ST, "step", "tail", "stock", { "stock", "defer" });   // TAIL
    const json & H = sub(j, "host");
    check_keys(c, H, "host", { "reuse", "poll", "greedy", "oppoll", "fastdirty", "rowdirty", "oppf", "alloc", "head", "dirty_scan", "rpc_poll_us", "vpoll_us", "vspin_us", "waitdmpoll", "token_direct" });
    const std::string h_dscan = gs(c, H, "host", "dirty_scan", "full", { "full", "hi" });   // TAIL
    const bool h_reuse = gb(c, H, "host", "reuse", false), h_poll = gb(c, H, "host", "poll", false), h_greedy = gb(c, H, "host", "greedy", false);
    const bool h_oppoll = gb(c, H, "host", "oppoll", false), h_fd = gb(c, H, "host", "fastdirty", false), h_rd = gb(c, H, "host", "rowdirty", false);
    const int64_t h_rpcpoll = gi(c, H, "host", "rpc_poll_us", 0);   // FastRPC polling QoS (RPC_POLL_QOS): after a call the CPU polls for the DSP answer for this many us (expected DSP time of the call, 1..10000); 0 = off (explicit PM QoS 100 us). The control call failing is fatal (reason 160).
    if (h_rpcpoll < 0 || h_rpcpoll > 10000) c.err("host.rpc_poll_us: 0 (off) or 1..10000 us");
    const bool h_oppf = gb(c, H, "host", "oppf", !fu.empty());
    const int64_t h_vpoll = gi(c, H, "host", "vpoll_us", 0);   // host wait for the commit word V: 0 = busy poll, > 0 = sleep this many us between polls (no DRAM traffic of the host core while the DSP streams)
    const std::string h_alloc = gs(c, H, "host", "alloc", "default", { "default", "weights-first" });
    const std::string h_head = gs(c, H, "host", "head", "first", { "first", "last" });
    const json & Q = sub(j, "qwen35");   // memdec Q35IDLE
    check_keys(c, Q, "qwen35", { "gdn_ops", "state", "act_big", "qfuse", "ping_pong", "hmx_poll", "l2pf", "dr_compact", "dma_dirty",
                                 "state_wb", "wb_group", "kv", "rs_prealloc", "save_first", "poll_unarmed", "act_huge", "dma_in", "conv_wb", "fa_heads", "norm_split", "kv_tiled", "kv_shadow_bytes", "conv_state" });   // conv_state: generator input (worker | stream: state slices as agent-chain items); the table carries it
    const bool has_q = j.contains("qwen35");
    const int64_t q_gdn = gi(c, Q, "qwen35", "gdn_ops", 0);
    // the plan content decides, never the family. gdn: the model has GDN / conv layers (qwen35.gdn_ops = the GDN op mask of its batch; the DSP bind
    // checks every op class of the step table against the batch, bind reason 14). qeng: the decode step runs the runtime-loaded step table the plan names (md-q35.c);
    // a stream.sched plan without stream.table runs the compiled Llama table (md-step.c, retired).
    const bool gdn = q_gdn != 0;
    const bool qeng = sched && S.contains("table");
    if (!gdn) for (const char * k : { "state", "ping_pong", "state_wb", "wb_group", "rs_prealloc", "save_first", "dma_in", "conv_wb", "l2pf", "conv_state" })
        if (Q.contains(k)) c.err(std::string("qwen35.") + k + " describes the GDN / conv layers: the plan declares none (qwen35.gdn_ops 0)");
    const bool l2keep = gb(c, ST, "step", "l2_keep", sched && !qeng);   // (54b14066): L2 retention across continued steps; the compiled Llama tables were built with it (their arena manifests carry the host's MD_IN / MD_OUT flags)
    if (l2keep && !sched) c.err("step.l2_keep needs stream.sched (the host flags the inputs of the step batches; the DSP keeps L2 only between continued steps, stream.xcont)");
    if (!l2keep && sched && !qeng) c.err("step.l2_keep false: the compiled Llama tables (md-step.c) always keep L2 (their arena manifests carry the input flags)");
    const bool q_rec = gs(c, Q, "qwen35", "state", "op-dma", { "records", "op-dma" }) == "records";
    const bool q_acthuge = gb(c, Q, "qwen35", "act_huge", false);   // memdec Q35BIG: MDQ35 bit 32 (md_f2 bit 29)
    const bool q_actbig = gb(c, Q, "qwen35", "act_big", false), q_qfuse = gb(c, Q, "qwen35", "qfuse", false), q_pp = gb(c, Q, "qwen35", "ping_pong", false);
    const uint32_t q_idle = (gb(c, Q, "qwen35", "hmx_poll", false) ? 0x80u : 0u) | (gb(c, Q, "qwen35", "l2pf", false) ? 0x1000u : 0u) |
                            (gb(c, Q, "qwen35", "dr_compact", false) ? 0x2000u : 0u) | (q_pp ? 0x10000u : 0u) | (gb(c, Q, "qwen35", "dma_dirty", false) ? 0x40000u : 0u) |
                            // memdec Q35WB: delta-state write-back on the agent's chain (MDIDLE 0x100000), heads per write group (bits 24..28)
                            (gs(c, Q, "qwen35", "state_wb", "consumers", { "consumers", "agent" }) == "agent" ? 0x100000u : 0u) |
                            ((uint32_t) (gi(c, Q, "qwen35", "wb_group", 0) & 31) << 24) |
                            // memdec Q35KV: HMX FA K/V records (0x800000), first-step host options (0x20000000 / 0x40000000 / 0x80000000)
                            (gs(c, Q, "qwen35", "kv", "op", { "op", "records" }) == "records" ? 0x800000u : 0u) |
                            (gb(c, Q, "qwen35", "rs_prealloc", false) ? 0x20000000u : 0u) | (gb(c, Q, "qwen35", "save_first", false) ? 0x40000000u : 0u) |
                            (gb(c, Q, "qwen35", "poll_unarmed", false) ? 0x80000000u : 0u) |
                            // memdec (cache-read rule): the conv output (q / k / v rows of the GDN layers, written by DMA) is read by DMA into VTCM, never through the cache
                            (gb(c, Q, "qwen35", "dma_in", false) ? 0x200000u : 0u) |
                            // memdec TG4: the step engine uses the table variant generated with stream.sync_group 4 (v75 4B; the runtime has no other variant and the bind fails without it)
                            ((qeng && sync_group == 4) ? 0x400000u : 0u) |
                            (st_ltok ? 0x4u : 0u) |   // HTP_IDLE_LTOKEN
                            (gb(c, Q, "qwen35", "norm_split", false) ? 0x8u : 0u);   // HTP_IDLE_NRMSPLIT (folded RMS norm: pass 2 in the quant tasks)
    const bool q_fah = gb(c, Q, "qwen35", "fa_heads", false);
    const bool q_kvt = gb(c, Q, "qwen35", "kv_tiled", false);   // decode FA K / V from a tile-layout shadow of the KV cache (MDKVT = declared shadow bytes)
    const int64_t q_kvt_bytes = gi(c, Q, "qwen35", "kv_shadow_bytes", 0);
    if (gdn && !has_q) c.err("qwen35: a model with GDN layers needs the section");
    if (gdn && spec && !q_pp) c.err("step.spec on qwen35 needs qwen35.ping_pong (the runtime refuses speculation over recurrent-state ops otherwise)");
    if (st_fast && st_tail != "defer") c.err("step.tail_fast (FASTACK | FILL0) needs step.tail defer");
    // the rule "step.tail defer on qwen35 needs step.keepl2" (Q35IDLE: the measured configuration was MDF2 0x1c) is dropped. KEEPL2 only chooses the end-of-step
    // L2 action (clean vs clean + invalidate, main.c md_l2_may_keep_se); DEFERPW / HMXKEEP do not read it. Rule zero turns keepl2 off (no cross-step L2 reuse).
    if (dec_kp == "reduced" && !gdn) c.err("vtcm.decode_kparams reduced: the decode reserve path (qwen35 only)");
    if (q_rec && !A) c.err("qwen35.state records needs the DMA agent");
    if ((q_idle & 0x100000u) && !q_rec) c.err("qwen35.state_wb agent needs qwen35.state records");   // memdec Q35WB
    if ((q_idle & 0x200000u) && !sched) c.err("qwen35.dma_in is implemented for the schedule-driven step engine only (stream.sched): the GDN op of the dynamic runtime still reads the conv output through the cache");
    if ((q_idle & 0x8u) && !(qeng && kgv.rfind("md4", 0) == 0 && fu.count("norm"))) c.err("qwen35.norm_split needs kernels.gemv md4 / md4p (the fast-K quant tasks take pass 2) and fuse norm (a folded norm to split)");
    if (kf == "x" && !((qeng || gdn) && head_dim == 256 && n_head_kv > 0 && n_head % n_head_kv == 0 && (n_head / n_head_kv == 1 || n_head / n_head_kv == 2 || n_head / n_head_kv == 4)))
        c.err("kernels.fa x (D4: GQA-batched HVX decode FA, head_dim 256) needs a Qwen3.5 plan, head_dim 256 and GQA factor 1 / 2 / 4");
    if (q_kvt && !(qeng && kf == "hmx")) c.err("qwen35.kv_tiled needs a qwen35 step plan (stream.sched) with kernels.fa hmx (it changes the decode HMX FA's K / V source)");
    if (q_kvt && (q_kvt_bytes <= 0 || q_kvt_bytes > 0x7fffffff)) c.err("qwen35.kv_tiled needs qwen35.kv_shadow_bytes: the declared host allocation of the shadow (= the KV cache buffer: FA layers x n_ctx x KV heads x head dim x 2 (K, V) x 2 bytes); devrun validate computes it per model x n_kv");
    if (!q_kvt && q_kvt_bytes) c.err("qwen35.kv_shadow_bytes without qwen35.kv_tiled");
    if (q_fah) c.err("qwen35.fa_heads is retired: its output differs deterministically from the stock decode FA on v79 (0.8B / 2B / 4B, top-1 0.63..0.74, sd3m79) and it gave no TPOT gain (0.8B -19 us, 2B +15 us): FA time is not synchronisation");
    if ((q_idle & 0x1000u) && V.contains("arena")) c.err("qwen35.l2pf is superseded by vtcm.arena: the input rows it l2fetches (MD_GDNPREP / MD_GNORM / MD_ROWNORM / MD_GATEMUL) are arena values in VTCM; the fetch has no effect on the data and only costs instructions");
    if ((q_idle & 0x200000u) && V.contains("arena")) c.err("qwen35.dma_in is superseded by vtcm.arena: with the arena bound, the q / k rows of MD_GDNPREP and the v rows of the GDN op are already VTCM (every one is a moved index of the arena table), so dma_in only adds a VTCM -> VTCM staging copy (an HVX copy under the arena's copy rule) and its wait on the main thread");
    if ((q_idle & 0x200000u) && (q_gdn != 503 || !q_rec)) c.err("qwen35.dma_in needs qwen35.gdn_ops 503 and state records (MD_CONVSTEP, MD_GDNPREP and the GDN record op)");
    if ((q_idle & 0x20000000u) && !q_pp) c.err("qwen35.rs_prealloc needs qwen35.ping_pong (the mirror it allocates)");   // memdec Q35KV
    if ((q_idle & 0x40000000u) && !spec) c.err("qwen35.save_first needs step.spec (it only arms the first decode step)");
    if ((q_idle & 0x80000000u) && gb(c, H, "host", "oppoll", false)) c.err("qwen35.poll_unarmed: host.oppoll already polls every response");

    // ---- feasibility rules (each one = a silent drop / wrong result / VTCM overflow in the runtime)
    const bool res = kv == "fa0" || kv == "agent-chain" || kv == "records";
    if (!A) {
        if (ring) c.err("vtcm.ring set without the DMA agent");
        if (qcap || kv == "agent-chain" || kv == "records" || xcont || spec || layout != "tiled" || d_lm != "2d-tile" || d_f != "2d-tile" || d_s != "2d-tile" || kg == "md4" || warm)
            c.err("agent off: qcap / kv agent-chain|records / xcont / spec / split layout / 1-D or 576-B descriptors / md4 / warm need the DMA agent");
    } else {
        if (ring <= 0 || ring % 4096) c.err("vtcm.ring: positive multiple of 4 KiB (PF_VTCM)");
        if (ring + OP_MIN > vtcm) c.err("vtcm: ring " + std::to_string(ring) + " + op area 2 MiB > VTCM " + std::to_string(vtcm));
        if (!agent_tiles && !AX) c.err("stream.agent_tiles=false: the runtime agent always computes ready tiles (no switch; only threads.agentx runs without)");
        if (AX && agent_tiles) c.err("threads.agentx: the HVX-less agent never computes tiles (stream.agent_tiles must be false)");
    }
    if (dec_res) {   // decode reserve (DECKP: decode MUL_MAT kernels sized for the session op area; planned GEMVs only)
        if (!(A && DED)) c.err("vtcm.decode_reserve needs the dedicated DMA agent (every decode GEMV streamed by the agent)");
        if (dec_res <= ring || dec_res % (64 * KIB)) c.err("vtcm.decode_reserve: multiple of 64 KiB above vtcm.ring");
        if (dec_res > vtcm - 512 * KIB) c.err("vtcm.decode_reserve: the decode op area must keep >= 512 KiB (measured; the DSP accepts <= VTCM - 512 KiB)");
        if (dec_kp == "reduced" && vtcm - dec_res < 1536 * KIB)   // v79 0.8B p1a_mr_l2 at reserve 7 MiB died at bind (pf fail 123, reason 23) on the lm_head GEMV (op 292)
            c.err("vtcm.decode_kparams reduced: the decode op area VTCM - decode_reserve must keep >= 1.5 MiB (measured R95: 1 MiB -> bind failure 123, the lm_head GEMV has no streamable kernel)");   // reduced kparams size the decode GEMVs for VTCM - reserve
        if (res && kv != "records" && n_kv > 0 && dec_res + kv_resident_bytes(n_kv, n_head_kv, head_dim, fa_thr, fa_compact) > vtcm)
            c.err("vtcm.decode_reserve: the resident K/V copy does not fit the decode op area (use kv=records)");
    }
    if (qcap % KIB) c.err("stream.qcap: multiple of 1 KiB (MDQCAP is in KiB)");
    if (shcap % (16 * KIB) || shcap <= 0 || shcap > 4 * MIB) c.err("stream.shared_cap: multiple of 16 KiB, <= 4 MiB (PF_INFLIGHT16)");
    if (tmax != 256 && tmax != 512) c.err("stream.tmax: 256 or 512 (legacy key, inert: the runtime always uses the full record window)");
    if (res && n_kv > 0 && kv != "records") {
        const int64_t kv_res = kv_resident_bytes(n_kv, n_head_kv, head_dim, fa_thr, fa_compact);
        if ((A ? ring : 0) + std::max(OP_MIN, kv_res) > vtcm)
            c.err("stream.kv=" + kv + ": resident K/V " + std::to_string(kv_res) + " B at n_kv " + std::to_string(n_kv) + " does not fit next to ring " +
                  std::to_string(ring) + " B (runtime would fall back to per-thread K/V; shrink the ring or use kv=records)");
    }
    if (fa_compact && !((kf == "bo" || kf == "bo2") && (kv == "fa0" || kv == "agent-chain") && fa_bal == "contig"))
        c.err("vtcm.fa_scratch=compact (FACOMPACT) applies to the resident K/V of the block-outer FA (bo/bo2, kv fa0|agent-chain, fa_balance contig)");
    if (kv == "agent-chain" && !DED) c.err("stream.kv=agent-chain (MDFAKV) needs the dedicated agent");
    if (kv == "agent-chain" && xcont) c.err("stream.kv=agent-chain disables XCONT in the runtime (pf->cont requires !FAKV)");
    if (kv == "records" && !(DED && (kf == "bo" || kf == "bo2"))) c.err("stream.kv=records (MDKVS) needs the dedicated agent and the block-outer FA (bo/bo2)");
    if ((kf == "bo" || kf == "bo2") && !res) c.err("kernels.fa=" + kf + " needs the resident (FASH) K/V layout (kv fa0/agent-chain/records)");
    if (kf == "bo2" && !(head_dim == 128 && n_head_kv > 0 && n_head == 2 * n_head_kv)) c.err("kernels.fa=bo2 (FABOS2) needs head_dim 128 GQA pairs (runtime would run bo)");
    if (fa_x && !(kf == "bo" || kf == "bo2")) c.err("kernels.fa_body=x (FA exact ILP bodies) replaces the block bodies of the block-outer FA (bo/bo2)");
    if (fa_cur && !(fa_x && kv == "records")) c.err("kernels.fa_cur=on needs kernels.fa_body=x and stream.kv=records (the ring paths whose fix-up it replaces)");
    if (fa_cur && (kf != "bo" || fa_bal == "block")) c.err("kernels.fa_cur=on runs in the head-split block-outer FA only: needs kernels.fa bo (not bo2: FABOS2 has no current-row merge) and threads.fa_balance contig / gqa (the DSP returns NO-SUPPORT otherwise)");
    if (fa_early && !(sched && kf == "bo" && fa_x && kv == "records" && !qk_norm && n_thr == 6 && fa_thr == 5))
        c.err("kernels.fa_early needs stream.sched, kernels.fa=bo, fa_body=x, stream.kv=records, a model without q/k norm (rope_q, rope_k, set_rows_k, set_rows_v, fa) and threads.n 6 with fa 5 (main = worker 0 is one of the five FA workers)");
    if (fa_sfx && !fa_x && kf != "x") c.err("kernels.fa_softmax=f32 replaces the softmax of the exact block bodies: needs kernels.fa_body=x (or kernels.fa x)");
    if (fa_sf && !fa_x) c.err("kernels.fa_mac=sf replaces the QK / PV of the exact block bodies: needs kernels.fa_body=x");
    if (fa_qt && !fa_x) c.err("kernels.fa_qk=t16 replaces the QK of the exact block bodies: needs kernels.fa_body=x");
    if (fa_hq && !fa_x && kf != "x") c.err("kernels.fa_qk=hmx replaces the QK of the exact block bodies: needs kernels.fa_body=x (or kernels.fa x: the x256 HQ path)");
    if (fa_hq && fa_bal != "block" && kf != "x") c.err("kernels.fa_qk=hmx is a mode of the block-split FA: needs threads.fa_balance block");
    // kernels.fa x + fa_qk hmx = the head_dim-256 decode FA with QK / softmax / PV of all heads per 64-row block on HMX (flash-attn-ops.c md_x256_hq_job)
    // only the full form (fa_hq_pv + fa_hq_sfm), per-thread K / V DMA (qwen35.kv op) or agent K / V records (qwen35.kv records), at most 32 query heads, an even head count; VTCM fit = the DSP layout (reason 46 / 11)
    if (kf == "x" && fa_hq) {
        if (!fa_hqsfm) c.err("kernels.fa x with fa_qk hmx: the x256 HQ path needs kernels.fa_hq_sfm true (fa_hq_pv true = PV on HMX, false = PV on HVX)");
        // HQ-KVR: qwen35.kv records are accepted here (the K / V blocks are agent records consumed block b by consumer b % T; flash-attn-ops.c md_x256_hq_job)
        if (n_head > 32 || n_head % 2 || n_head_kv > 4 || (n_head_kv > 2 && n_head_kv % 2)) c.err("kernels.fa x with fa_qk hmx: needs an even head count <= 32 and 1, 2 or 4 KV heads (units of <= 2 KV heads per block)");
        if (n_kv > 0 && n_head_kv > 0 && fa_thr > 0) {
            auto rup = [](size_t x, size_t a) { return (x + a - 1) / a * a; };
            const size_t gk = n_head_kv >= 2 ? 2 : 1, nt = (size_t) fa_thr, blk = (size_t) 64 * gk * 512, nk = gk * 8;   // = flash-attn-ops.c x256 HQ setup: units of (block, <= 2 KV heads)
            const bool hq_rec = gs(c, Q, "qwen35", "kv", "op", { "op", "records" }) == "records";   // HQ-KVR: no per-thread K / V slots (= flash-attn-ops.c)
            const size_t off_t = rup((hq_rec ? 0 : 4 * blk) + rup((size_t) n_kv * 2, 128) + (size_t) n_head * 512, 2048);
            const size_t stride = rup(off_t + ((size_t) n_head_kv * 8 + 2 * nk + 3 + 2 * gk + 8) * 2048 + 8192 + (16 + 8) * 128, 2048);
            const size_t need = nt * stride + (size_t) n_head_kv * nt * (n_head / n_head_kv) * (256 * 4 + 128);
            const size_t op_area = (size_t) (vtcm - dec_res);
            if (need > op_area) c.err("kernels.fa x with fa_qk hmx: the x256 HQ areas need " + std::to_string(need >> 10) + " KiB of the op area, vtcm.bytes - vtcm.decode_reserve = " + std::to_string(op_area >> 10) + " KiB (the DSP would fail the step, reason 46 / 11)");
        }
    }
    if (fa_hq && fa_hx) c.err("kernels.fa_qk=hmx excludes kernels.fa_hmx (one HMX job per FA op)");
    if (fa_hqpv && !fa_hq) c.err("kernels.fa_hq_pv needs kernels.fa_qk hmx");
    if (fa_hqsfm && !fa_hqpv && kf != "x") c.err("kernels.fa_hq_sfm needs kernels.fa_hq_pv (P goes from the transposed softmax straight into the PV tiles; kernels.fa x: fa_hq_pv false = PV on HVX)");
    if (fa_hx && !fa_x) c.err("kernels.fa_hmx=block replaces the block bodies of the block-outer FA: needs kernels.fa_body=x");
    if (fa_cur && sched && j.contains("sched") && j["sched"].is_object() && j["sched"].contains("fa_fixup") && j["sched"].value("fa_fixup", std::string("batch")) != "batch") c.err("kernels.fa_cur has no fix-up: sched.fa_fixup must be batch (default) with it");
    if (fa_early && fa_cur) c.err("kernels.fa_early and kernels.fa_cur are separate levers (the FACUR merge needs the SET_ROWS row before the FA ends)");
    if (fa_cur && head_dim != 128 && head_dim != 64) c.err("kernels.fa_cur=on covers head_dim 128 and 64 (x bodies)");
    if (fa_x && head_dim != 128 && head_dim != 64) c.err("kernels.fa_body=x covers head_dim 128 and 64 only (runtime would run the default bodies)");
    if (kf == "hmx" && n_kv < 512 && !(qeng || gdn)) c.err("kernels.fa=hmx: llama.cpp uses HMX FA only for n_kv >= 512");   // qwen35: head_dim 256 HMX FA at any n_kv
    if (kf == "hmx" && res) c.err("kernels.fa=hmx with a resident K/V stream");
    if (kf == "x" && res) c.err("kernels.fa=x reads the K / V cache views itself (per-thread DMA): no resident K/V stream (stream.kv per-thread)");
    // LLAMA: models without q/k norm (llama arch) fuse the attention prep with the no-norm pattern (RoPE q, RoPE k, SET_ROWS K / V;
    // md_attf_decide code 4): att needs sr there; rope (the q/k norm fold) does not exist
    if (qk_norm && fu.count("att") && !(fu.count("rope") && fu.count("sr"))) c.err("fuse att needs rope and sr (md_attf_decide matches the ROPE/SR-fused ops only)");
    if (!qk_norm && fu.count("att") && !fu.count("sr")) c.err("fuse att (no-norm pattern) needs sr (md_attf_decide matches the SR-fused SET_ROWS pair)");
    if (fu.count("rope") && !qk_norm) c.err("fuse rope folds the q/k norm ops (model has none)");
    if (spec && !(DED && h_reuse && h_greedy)) c.err("step.spec (MDSPEC) needs the dedicated agent, host.reuse and host.greedy");
    if (vproto && ((!sched && !(varm && xcont)) || spec)) c.err("step.vproto needs stream.sched (or the stream engine with step.varm and stream.xcont) and step.spec off (the old speculation path is replaced by the V protocol for this plan)");
    if (varm && (!vproto || !xcont || spec)) c.err("step.varm needs step.vproto, stream.xcont and step.spec off (it replaces the old speculation)");
    if (lslot && !varm) c.err("step.lslot needs step.varm");
    if (arm_par && !varm) c.err("step.arm_par needs step.varm (it splits the arm's embedding-row dequant)");
    if (arm_dma && !varm) c.err("step.arm_dma needs step.varm (it moves the arm's lm_head tile-row by UDMA)");
    if (l2_ranges && (!varm || !xcont || st_keepl2)) c.err("step.l2_end ranges needs step.varm and stream.xcont (the end of a step followed by an armed step) and excludes step.keepl2");
    if (logits_dma && !V.contains("arena")) c.err("step.logits_dma needs vtcm.arena (the workers' job-end HVX drain orders their VTCM tile stores before the UDMA reads them)");
    if (st_ltok && !(varm && lslot && vproto)) c.err("step.logits token needs step.varm, step.lslot and step.vproto (the token of an armed step travels in the commit word V)");
    if (st_ltok && vcheck) c.err("step.logits token: step.vcheck checks the published logits, which this mode does not publish");
    if (vcheck && !vproto) c.err("step.vcheck needs step.vproto");
    if (xcont && !spec && !sched && !varm) c.err("stream.xcont needs step.varm (the stream engine's continuation with the armed step) or stream.sched (the generated schedule prefetches the head of the next step)");
    if (sched && (spec || (kv != "records" && !qeng) || layout != "split" || (!agent_tiles && !AX) || d_f != "2d-576")) c.err("stream.sched (schedule-driven decode step) needs step.spec off, kv records (Qwen3.5: the K/V views are loaded by the FA op, qwen35.kv op), split layout, agent_tiles and fast descriptors 2d-576");
    if (sched && AX && j.contains("sched") && j["sched"].contains("agent_share") && !j["sched"]["agent_share"].empty()) c.err("sched.agent_share with threads.agentx: the HVX-less agent consumes no tiles");
    std::string qt_path, qt_fp;   // plan stream.table (emitted below)
    int64_t q_islot = 0;          // vtcm.islot (emitted below)
    if (sched && gdn && !S.contains("table")) c.err("stream.sched with GDN layers needs stream.table (only the runtime-loaded step engine runs GDN / conv ops)");
    if (qeng) {   // runtime-loaded step tables: every key the tables assume is a lint error here, not a run-time surprise
        // the plan names its step table; the runtime loads exactly that file (fingerprint), never a compiled table chosen by a key
        if (!S.contains("table") || !S["table"].is_object() || !S["table"].contains("tag") || !S["table"].contains("fp") || !S["table"]["tag"].is_string() || !S["table"]["fp"].is_string())
            c.err("stream.sched on qwen35 needs stream.table {tag, fp, header}: the step-table file (<tag>_<fp>.qtab next to the plan, written by qtab_blob.py from the header) and its fingerprint");
        else {
            std::string dir = path; const size_t sl = dir.rfind('/'); dir = sl == std::string::npos ? std::string(".") : dir.substr(0, sl);
            qt_path = dir + "/" + S["table"]["tag"].get<std::string>() + "_" + S["table"]["fp"].get<std::string>() + ".qtab";   // devrun stages it under this name next to the plan
            qt_fp = S["table"]["fp"].get<std::string>();
        }
        if (!(A && DED) || !xcont || (q_idle & 0x800000u) || !(n_thr == 6 || (AX && n_thr == 4)))
            c.err("stream.table needs the dedicated agent, stream.xcont, qwen35.kv op, 6 threads (v79) or 4 + threads.agentx (v75)");
        if (gdn && (!q_rec || !q_pp || !(q_idle & 0x100000u) || q_gdn != 503))
            c.err("stream.table with GDN layers needs qwen35 state records + ping_pong + state_wb agent + gdn_ops 503");
        // the armed step of the Qwen3.5 step engine: the private input slots are a region of the reserve that the generator took from the ring
        // the plan states their bytes (vtcm.islot = 2 x the patched inputs, the generator checks the value), the DSP dies when the batch needs another size (failure 19)
        const int64_t isb = V.contains("islot") ? V["islot"].get<int64_t>() : 0;
        if (varm && (isb <= 0 || isb % 256 || isb > 262144)) c.err("step.varm on qwen35 needs vtcm.islot: bytes of both private input slots (2 x the 128-B aligned patched inputs: embedding row, inp_pos, k / v idx, kq mask; the generator states the exact size)");
        if (!varm && isb) c.err("vtcm.islot needs step.varm (no other user of the private input slots on qwen35)");
        if (varm && !(h_reuse && h_greedy)) c.err("step.varm on qwen35 needs host.reuse (the armed step binds the batch by plan id) and host.greedy (the DSP's arg-max is the host's token rule)");
        if (varm && isb > 0) q_islot = isb;
    } else if (varm && !sched) {   // the stream engine with the armed step: the plan states the private input slots as the Qwen3.5 step plans do (failure 19 on another size)
        const int64_t isb = V.contains("islot") ? V["islot"].get<int64_t>() : 0;
        if (isb <= 0 || isb % 256 || isb > 262144) c.err("step.varm without stream.sched needs vtcm.islot: bytes of both private input slots (2 x the 128-B aligned patched inputs)");
        else q_islot = isb;
    } else if (V.contains("islot")) c.err("vtcm.islot is a qwen35 step-plan key (the Llama tables take the slots from the generated layout, STEP_ISLOT_BYTES)");
    if (j.contains("sched") && !sched) c.err("top-level \"sched\" (generator inputs: tile_cost_scale, agent_lag, agent_tiles) needs stream.sched");
    if (sched && (kg != "md4" || (kf != "bo" && !(qeng && (kf == "hmx" || kf == "base" || kf == "x"))))) c.err("stream.sched needs kernels.gemv md4 and kernels.fa bo (Qwen3.5: hmx, x, or base = the stock HVX decode FA as a structural test arm) (the schedule consumers run exactly these kernels; no kernel fallback)");
    if (warm < 0 || warm > 3) c.err("step.warm: 0..3");
    if (st_tail == "defer" && !(spec && xcont)) c.err("step.tail defer needs step.spec and stream.xcont (the agent keeps the next step's stream)");
    if (warm && !DED) c.err("step.warm needs the dedicated agent (warm job runs on the op threads)");
    // descriptor shapes per range
    const bool any1d = d_lm == "1d" || d_f == "1d" || d_s == "1d";
    if (d_lm == "split" && layout != "split") c.err("stream.desc lm_head split needs layout split (MDSPLIT=2)");
    if (d_lm == "split" && kg != "md4") c.err("stream.desc lm_head split needs kernels.gemv=md4 (the split tile-row is read by the md4 kernel)");
    if (layout == "tiled") {
        if (d_f == "2d-576" || d_s == "2d-576") c.err("stream.desc 2d-576 needs layout split (MDD2R works on split tile-rows)");
        if (d_f != d_s) c.err("stream.desc: per-region shapes need layout split (MDSR1D)");
        if (any1d && kg != "md4") c.err("1-D descriptors on the tiled layout (MDT1D) need kernels.gemv=md4 (pf->t1d requires MDKERN)");
        if (d_f == "1d" && d_lm != "1d") c.err("stream.desc: all-GEMV 1-D (MDT1D=3) also packs lm_head (set lm_head 1d)");
        if (d_f == "1d" && max_trow > T1D3_MAX_ROW) c.err("stream.desc 1d on the tiled layout: wrong output for tile-rows > 64 KiB (model max " + std::to_string(max_trow) + " B)");
    } else {
        if (d_f == "2d-tile" || d_s == "2d-tile") c.err("stream.desc 2d-tile: split tile-rows are contiguous (use 2d-576 or 1d)");
        if (d_f == "1d" && d_s == "2d-576") c.err("stream.desc fast 1d + slow 2d-576 is not executable (SR1D only switches slow chunks to 1-D)");
        if (d_lm == "1d" && kg != "md4") c.err("lm_head 1d (MDT1D=1) needs kernels.gemv=md4");
    }
    if (d_f != d_s && regions != "map") c.err("stream.desc fast != slow needs regions=map (startup 8 MiB-chunk map)");
    if (pw) {   // the probes follow the startup map (slow chunks) and run on the dedicated agent's chain
        if (!(A && DED)) c.err("stream.prewalk needs the dedicated DMA agent");
        if (regions != "map" || layout != "split") c.err("stream.prewalk needs layout split and regions map (the probes cover the slow chunks of the map)");
        if (pw_stride < 4 * KIB || pw_stride > 64 * KIB || (pw_stride & (pw_stride - 1))) c.err("stream.prewalk.stride: power of 2, 4..64 KiB (one touch per 64 KiB warms 64 KiB)");
        if (pw_dist < 256 * KIB || pw_dist > 255 * 256 * KIB || pw_dist % (256 * KIB)) c.err("stream.prewalk.dist: multiple of 256 KiB, 0.25..63.75 MiB");
        if (pw_seg < 128 * KIB || pw_seg > 15 * 128 * KIB || pw_seg % (128 * KIB)) c.err("stream.prewalk.seg: multiple of 128 KiB, 128 KiB..1.875 MiB");
        if (pw_stride && pw_seg / pw_stride > 64) c.err("stream.prewalk: seg / stride rows per probe must be <= 64 (4 KiB sink)");
    }

    // ---- lowering to the runtime config keys (fixed order)
    auto put = [&](const std::string & k, const std::string & v) { r.keys.emplace_back(k, v); };
    auto g = [&](const char * k) { return std::string(G) + k; };
    if (q_islot > 0) put(g("MDISLOT"), std::to_string(q_islot));
    if (q_kvt) put(g("MDKVT"), std::to_string(q_kvt_bytes));   // (qwen35.kv_tiled)
    if (!qt_path.empty()) { put(g("MDQTAB"), qt_path); put(g("MDQTABFP"), qt_fp); }   // the step-table file of the plan and its fingerprint
    if (A) {
        put(g("XPREFETCH"), DED ? "2" : "1");
        put(g("PF_VTCM"), std::to_string(ring));
        if (qcap) put(g("MDQCAP"), std::to_string(qcap / KIB));
        if (shcap != 80 * KIB) put(g("PF_INFLIGHT16"), std::to_string(shcap / (16 * KIB)));
        if (kv == "agent-chain") put(g("MDFAKV"), "1");
        if (AX) { put(g("MDAGENTX"), "1"); if (fa_bal == "gqa") put(g("MDFA5P"), "1"); if (fa_bal == "block") put(g("MDFABLK"), "1"); }   // block split on the v75 agentx layout (all HVX threads run the FA)
        else if (T.contains("agentx") && !gb(c, T, "threads", "agentx", false) && A && DED) put(g("MDAGENTX"), "0");   // explicit "agentx": false = the agent is an HVX context also on v75 (host auto-detection off): experiment C of the v75 integrity study   // the runtime forces FA onto the HVX threads (HTP_MD_FA5) itself
        else if (fa_thr == n_thr - 1) put(g(fa_bal == "gqa" ? "MDFA5P" : "MDFA5"), "1");
        if (fa_bal == "block" && !AX) put(g("MDFABLK"), "1");   // HTP_T2_FABLK (md_tail2 bit 21); the FA threads stay MDFA5
        (void) tmax;   // inert (A/B: env GGML_HEXAGON_MDTMAX256)
        if (srow_ring) put(g("MDSROW"), "1");
        if (dec_res) {   // HTP_RING_DECKP (0x400) | HTP_RING_BIG2 (0x800, reserve above 3/4 of VTCM); Q35IDLE: reduced = MDQ35 BIGRING
            put(g("MDPFDEC"), std::to_string(dec_res));
            if (dec_kp == "deckp") put(g("MDRING"), dec_res > vtcm / 4 * 3 ? "0xc00" : "0x400");
        }
        const bool led = j.contains("diag") && j["diag"].is_object() && j["diag"].value("ledger", false);   // byte ledger (md-ledger.h), request md_tail_rsv bit 9
        if (led) fprintf(stderr, "ggml-hex: plan %s: diag.ledger is ON (UDMA byte ledger: not a performance run)\n", j.value("name", std::string("?")).c_str());
        if (led && !arena) put(g("MDARENA"), "512");
        if (arena) {   // (md-arena.h): decode batches of the step engine only
            if (arena % 4096 || arena > 1024 * KIB) c.err("vtcm.arena: multiple of 4096 bytes, at most 1 MiB");
            // (rule zero on the stream path): the arena of the step-internal values is engine-independent on the DSP (md-arena.c runs in the generic op loop), so a stream plan may
            // state it too; the table is generated from the stream batch's own manifest (arena_spec.json). stream.static / gdn_rec_buf / fuse gdnprep stay step-engine keys.
            if (!dec_res) c.err("vtcm.arena needs vtcm.decode_reserve (the arena is carved from the decode ring)");
            const bool cnt = j.contains("diag") && j["diag"].is_object() && j["diag"].value("arena_count", false);
            const bool wit = j.contains("diag") && j["diag"].is_object() && j["diag"].value("udma_witness", false);   // witness hashes of the op-prologue UDMA reads (md-arena.h)
            const bool carve = gb(c, V, "vtcm", "arena_carve_only", false);   // measurement control: the ring shrinks by the arena, no tensor is moved (stream effect of the carve-out alone)
            if (wit && carve) c.err("diag.udma_witness needs a moving arena (not vtcm.arena_carve_only)");
            const int gs = j.contains("diag") && j["diag"].is_object() ? j["diag"].value("gamma_stress", 0) : 0;   // in-step gamma read stress, repeats per folded prologue (1..15)
            const bool gsl2 = j.contains("diag") && j["diag"].is_object() && j["diag"].value("gamma_stress_l2", false);
            if (gs < 0 || gs > 15) c.err("diag.gamma_stress: 1..15 repeats");
            if (gsl2 && !gs) c.err("diag.gamma_stress_l2 needs diag.gamma_stress");
            const bool dmaq = j.contains("diag") && j["diag"].is_object() && j["diag"].value("dmaq", false);   // queue-empty check on the worker queues too
            put(g("MDARENA"), std::to_string(arena | (cnt ? 1 : 0) | (carve ? 2 : 0) | (wit ? 4 : 0) | (gs << 3) | (gsl2 ? 128 : 0) | (dmaq ? 256 : 0) | (led ? 512 : 0)));
            // (code 141 at short prompts): the arena table is generated for the decode graph of n_kv = context size (K/V views and mask of the whole
            // window). llama.cpp pads n_kv to the used cells (256 steps), so a prompt shorter than context - 256 gave decode graphs of n_kv 256 / 512 / 768 whose
            // fingerprint matches no table (md_arena_bind reason 1 = failure word 141). A plan with an arena therefore always runs the whole-window rule.
            put("LLAMA_MDKVFULL", "1");
        }
        if (S.contains("static") && qeng) {   // placement of the static rows per class; the generator built the step tables with it (md_qtab.sd must equal this word)
            const json & ST = S["static"];
            if (!ST.is_object()) c.err("stream.static: object {class: stream | resident}");
            static const char * cls[] = { "gamma", "conv_k", "gdnp", "rope_ff" };
            uint32_t sd = 1;
            int nres = 0;
            for (auto it = ST.begin(); ST.is_object() && it != ST.end(); ++it) {
                int k = -1;
                for (int q = 0; q < 4; q++) if (it.key() == cls[q]) k = q;
                if (k < 0 || !it.value().is_string() || (it.value() != "stream" && it.value() != "resident")) c.err("stream.static: unknown class or placement '" + it.key() + "'");
                else if (it.value() == "resident" && k == 1) c.err("stream.static: conv_k resident does not fit VTCM next to the ring (the generator refuses it too)");
                else if (it.value() == "resident") nres++;
            }
            for (int q = 0; q < 4; q++) if (!ST.is_object() || !ST.contains(cls[q]) || ST[cls[q]] == "stream") sd |= 2u << q;
            if (S.contains("static_rows")) {   // per-row overrides {"<op>.<slot>": stream | resident} (generator input; the generator refuses rows that are not static rows of the graph)
                const json & SR = S["static_rows"];
                if (!SR.is_object()) c.err("stream.static_rows: object {\"<op index>.<slot>\": stream | resident}");
                for (auto it = SR.begin(); SR.is_object() && it != SR.end(); ++it) {
                    unsigned a = 0, b = 0; char tail = 0;
                    if (sscanf(it.key().c_str(), "%u.%u%c", &a, &b, &tail) != 2 || !it.value().is_string() || (it.value() != "stream" && it.value() != "resident")) c.err("stream.static_rows: bad entry '" + it.key() + "'");
                    else if (it.value() == "resident") nres++;
                }
            }
            // resident classes: their rows are copied once per stream into the reserve's resident area (MDC_STAT) of vtcm.static bytes; the generator states the exact
            // size (the ring shrinks by it) and the DSP bind compares it with the table (reason 39)
            const int64_t stb = gi(c, V, "vtcm", "static", 0);
            if ((stb > 0 && !nres) || stb < 0 || stb % 128 || stb > 1024 * KIB) c.err("vtcm.static: bytes of the resident static rows (128-B aligned each, <= 1 MiB; the generator states the exact size, 0 when the graph has no row of a resident class), only with stream.static resident");
            if (stb > 0) put(g("MDSRES"), std::to_string(stb));
            if (!sched || (gdn && !arena)) c.err("stream.static needs stream.sched, and vtcm.arena with GDN layers (the GDN units' absorbed rows rely on the arena batch's VTCM rules)");
            if (!S.contains("sd_manifest")) c.err("stream.static needs stream.sd_manifest (generator input)");
            put(g("MDSD"), std::to_string(sd));
        }
        if (S.contains("static_rows") && !(S.contains("static") && qeng)) c.err("stream.static_rows needs a qwen35 step plan with stream.static (the class defaults; S1)");
        if (!S.contains("static") && qeng && V.contains("static")) c.err("vtcm.static on a qwen35 step plan needs stream.static with a resident class (S1)");
        if (S.contains("static") && !qeng) {   // MX: the Llama tree's encoding (STEP_SD of the compiled table) // SD: gammas stream, rope factors resident; the step table of the build was generated with it (STEP_SD, bind reason 34)
            const json & ST = S["static"];
            if (!ST.is_object()) c.err("stream.static: object {class: stream | resident}");
            uint32_t sd = 1 | 2;
            for (auto it = ST.begin(); ST.is_object() && it != ST.end(); ++it) {
                if (it.key() == "gamma" && it.value() == "stream") continue;
                if (it.key() == "rope_ff" && it.value() == "resident") { sd |= 16; continue; }
                c.err("stream.static: supported are gamma = stream, rope_ff = resident (got '" + it.key() + "')");
            }
            const int64_t stb = gi(c, V, "vtcm", "static", 0);
            if (((sd & 16) != 0) != (stb > 0) || stb % 4096) c.err("vtcm.static: a multiple of 4096 bytes exactly when a class is resident");
            if (!sched) c.err("stream.static needs stream.sched");
            put(g("MDSD"), std::to_string(sd));
        }
        {   // plan options: the generator built the step / arena tables with them; md_qtab.opt / md_arena_tab.opt must equal this word (bind)
            const std::string cwb = Q.contains("conv_wb") && Q["conv_wb"].is_string() ? Q["conv_wb"].get<std::string>() : std::string("unit");
            if (cwb != "unit" && cwb != "agent") c.err("qwen35.conv_wb: unit | agent");
            const int64_t cwbytes = V.contains("conv_wb") ? V["conv_wb"].get<int64_t>() : 0;
            if ((cwb == "agent") != (cwbytes > 0) || cwbytes % 4096 || cwbytes > 255 * 4096) c.err("qwen35.conv_wb agent needs vtcm.conv_wb (bytes, multiple of 4096, <= 1020 KiB; the generator states the exact size) and vice versa");
            if (cwb == "agent" && (!gdn || !qeng || !arena || !S.contains("static"))) c.err("qwen35.conv_wb agent needs a qwen35 step plan with vtcm.arena and stream.static");
            if (cwbytes > 0) put(g("MDCWB"), std::to_string(cwbytes / 4096));
            const int64_t rbytes = V.contains("gdn_rec_buf") ? V["gdn_rec_buf"].get<int64_t>() : 0;
            if (rbytes < 0 || rbytes % 4096 || rbytes > 511 * 4096) c.err("vtcm.gdn_rec_buf: bytes, multiple of 4096, <= 2044 KiB (the generator states the exact size)");
            if (rbytes > 0 && ((!gdn && kv != "records") || !qeng || !arena || !S.contains("static"))) c.err("vtcm.gdn_rec_buf needs a qwen35 step plan with vtcm.arena and stream.static, and GDN layers or stream.kv records (KVBUF)");
            if (rbytes > 0) put(g("MDGRB"), std::to_string(rbytes / 4096));
            uint32_t po = (fu.count("gdnprep") ? 1u : 0u) | (fu.count("gnorm") ? 2u : 0u) | (cwb == "agent" ? 4u : 0u) | (fu.count("attf_arena") ? 8u : 0u) | (rbytes > 0 ? 16u : 0u);
            if ((po & 3u) && (!gdn || !qeng || !arena || !S.contains("static"))) c.err("fuse gdnprep / gnorm need a qwen35 step plan with vtcm.arena and stream.static (the GDN unit reads the absorbed rows in VTCM, the SD main program marks them)");
            if (po) put(g("MDOPT"), std::to_string(po));
            // descriptor variant (gen_q35.desc_variant): max sched.item_merge k (<= 7; 1 = none) | 8 if some stream.desc.cls class is 1d
            uint32_t dv = 0;
            if (j.contains("sched") && j["sched"].is_object() && j["sched"].contains("item_merge")) {
                const json & IM = j["sched"]["item_merge"];
                if (!IM.is_object()) c.err("sched.item_merge: object {op class: k}");
                else for (auto it = IM.begin(); it != IM.end(); ++it) {
                    if (!it.value().is_number_integer() || it.value().get<int>() < 1 || it.value().get<int>() > 7) c.err("sched.item_merge." + it.key() + ": k in 1..7");
                    else if ((uint32_t) it.value().get<int>() > dv) dv = (uint32_t) it.value().get<int>();
                }
                if (dv == 1) dv = 0;
            }
            if (D.contains("cls")) {
                const json & DC = D["cls"];
                if (!DC.is_object()) c.err("stream.desc.cls: object {op class: 1d | 2d-576}");
                else for (auto it = DC.begin(); it != DC.end(); ++it) {
                    if (!it.value().is_string() || (it.value() != "1d" && it.value() != "2d-576")) c.err("stream.desc.cls." + it.key() + ": 1d | 2d-576");
                    else if (it.value() == "1d") dv |= 8u;
                }
            }
            if (dv && !qeng) c.err("stream.desc.cls / sched.item_merge need a qwen35 step plan (generator inputs of its step tables)");
            if (dv) put(g("MDDV"), std::to_string(dv));
        }
    }
    if (h_fd) put(g("FASTDIRTY"), "1");
    if (h_rd) put(g("MDROWDIRTY"), "1");
    if (h_reuse) put(g("MDREUSE"), "1");
    if (h_poll) put(g("MDPOLL"), "1");
    if (h_oppoll) put(g("OPPOLL"), "1");
    if (h_rpcpoll > 0) put(g("RPCPOLL"), std::to_string(h_rpcpoll));
    if (!h_poll && (spec || varm)) put(g("MDPOLL"), "0");     // host polling off is measured with both words explicit (Q35IDLE, 3.2, MAINCHK presets); sched-final: dense plans too
    if (!h_oppoll && spec) put(g("OPPOLL"), "0");
    if ((gdn || qeng) && !spec && !h_poll) put(g("MDPOLL"), "0");
    if ((gdn || qeng) && !spec && !h_oppoll) put(g("OPPOLL"), "0");
    if (kg == "md4") put(g("MDKERN"), kpair ? "2" : "1");
    if (!kvl_word.empty()) put(g("MDKVL"), kvl_word);
    // stream.buf_layer: static weight buffers cut at transformer-block boundaries (MDBUFLAYER); stream.buf_mib: max static buffer size (MBUF static)
    // (13:2x, final config = all-on + buf_layer + armed step): buf_layer with vtcm.arena is accepted; the arena table of its batch (manifest captured with
    // buf_layer) must be compiled in, else the DSP dies at the arena bind with reason 141 (no table for the batch fingerprint), never a silent run without the arena
    if (gb(c, S, "stream", "buf_layer", false)) put(g("MDBUFLAYER"), "1");
    if (gi(c, S, "stream", "buf_mib", 0) > 0) put(g("MBUF"), "512M," + std::to_string(gi(c, S, "stream", "buf_mib", 0)) + "M");
    if (kf != "hmx" && (A || n_kv >= 512)) put(g("MDFADEC"), "1");
    if (qeng) put(g("MDFAKIND"), kf == "hmx" ? "hmx" : kf == "x" ? "x" : "hvx");
    else if (kf == "x") put(g("MDFAKIND"), "x");   // a stream-engine plan with kernels.fa x runs the x256 decode FA too (before: the key was not passed to the host outside stream.sched) // the host aborts when a one-token decode FA op is converted for the other kernel (no silent fallback)
    if (kf == "g2" || kfb == "g2") put(g("MDFAG2"), "1");
    if (res) put(g("MDFASH"), "1");
    if (kf == "bo" || kf == "bo2") { put(g("MDFABO"), "1"); put(g("MDFAQK2"), "1"); }
    if (kf == "bo2") put(g("MDFABOS2"), "1");
    if (kv == "records") put(g("MDKVS"), "1");
    static const std::pair<const char *, const char *> FU[] = { { "norm", "MDF_NORM" }, { "glu", "MDF_GLU" }, { "rope", "MDF_ROPE" }, { "sr", "MDF_SR" }, { "att", "MDF_ATT" } };
    for (auto & p : FU) if (fu.count(p.first)) put(g(p.second), "1");
    if (fu.count("attf_arena")) {   // option 3: the ATTF dispatch (MDF_ATT) on the arena; the step / arena tables carry option bit 8 (MDOPT, emitted with the plan options)
        if (fu.count("att")) c.err("fuse attf_arena replaces att (the arena-aware form); list one of them");
        if (qk_norm && !(fu.count("rope") && fu.count("sr"))) c.err("fuse attf_arena needs rope and sr (md_attf_decide matches the ROPE/SR-fused ops only)");
        if (!qk_norm && !fu.count("sr")) c.err("fuse attf_arena needs sr (md_attf_decide matches the SR-fused SET_ROWS pair)");
        if (!V.contains("arena")) c.err("fuse attf_arena needs vtcm.arena (without an arena the key is fuse att)");
        put(g("MDF_ATT"), "1");
    }
    if (h_oppf) put(g("MDOPPF"), "1");
    if (h_vpoll > 0) put(g("MDVPOLL"), std::to_string(h_vpoll));
    { const int64_t h_vspin = gi(c, H, "host", "vspin_us", 0);   // timer spin between polls of V (no sleep, no DRAM traffic between polls)
      if (h_vspin > 0) put(g("MDVSPIN"), std::to_string(h_vspin)); }
    { const bool lo_none = gs(c, ST, "step", "logits_out", "step", { "step", "none" }) == "none";   // L2R: logits kept on the NPU (token mode only)
      if (lo_none && !st_ltok) c.err("step.logits_out none needs step.logits token (the host takes the on-NPU arg-max token)");
      if (lo_none) put(g("MDLOGOUT"), "0"); }
    if (h_greedy) put("LLAMA_MDGREEDY", "1");
    if (spec || varm) put(g("MDSPEC"), "1");
    if (varm) put(g("MDVARM"), "1");
    if (!gb(c, ST, "step", "sr_verify", true)) put(g("MDSRNOVER"), "1");   // step.sr_verify false: no batch-end read-back check of the SET_ROWS current-row writes (control / diagnostic knob; identity runs run with it on)
    if (j.contains("sched") && j["sched"].is_object() && j["sched"].value("kv_after", false)) put(g("MDKVAFTER"), "1");
    if (j.contains("sched") && j["sched"].is_object() && j["sched"].contains("fa_fixup")) {   // placement of w0's fix-ups of a resident layer: batch (default) | interleave (compile-time property of the table, bind reason 19)
        const std::string fx = j["sched"].value("fa_fixup", std::string());
        int v = -1;
        if (fx == "batch") v = 0; else if (fx == "interleave") v = 1;
        else if (fx.rfind("lookahead:", 0) == 0) { const int k = atoi(fx.c_str() + 10); if (k >= 0 && k <= 6) v = k + 1; }
        if (v < 0) c.err("sched.fa_fixup: batch | interleave | lookahead:K (K 0..6)");
        else if (v > 0) put(g("MDFAFIXV"), std::to_string(v));
    }
    if (j.contains("sched") && j["sched"].is_object() && j["sched"].contains("kv_order")) {   // ablation key: after = kv_after, last = K/V before the last qkv tile, raw = K/V behind SET_ROWS from the live cache
        const std::string ko = j["sched"].value("kv_order", std::string());
        const bool ka = j["sched"].value("kv_after", false);
        if (ko != "after" && ko != "last" && ko != "raw") c.err("sched.kv_order: after | last | raw");
        if ((ko == "after") != ka) c.err("sched.kv_order disagrees with sched.kv_after");
        if (ko == "raw") put(g("MDKVRAW"), "1");
    }
    if (arm_dma) put(g("MDARMDMA"), "1");   // HTP_T2_ARMDMA
    if (l2_ranges) put(g("MDL2RANGES"), "1");   // HTP_EBV3_L2RANGES
    if (logits_dma) put(g("MDLOGDMA"), "1");   // HTP_EBV3_LOGDMA
    if (lslot) { put(g("MDLSLOT"), "1"); put(g("MDLSLOT_BYTES"), std::to_string(((r.vocab * 4 + 4095) / 4096) * 4096)); }
    if (xcont && !sched) put(g("MDXCONT"), "1");
    if (vproto) put(g("MDVPROTO"), "1");
    // (directive: behaviour is selected by plan fields, environment variables stay for diagnostics): the stream knobs that existed only as environment variables.
    // All exact (descriptor form / issue schedule of the DMA agent, not arithmetic); unset = unchanged. Ranges are those of the DSP bit fields.
    {
        const int64_t s_merge = gi(c, S, "stream", "merge", 0), s_issue = gi(c, S, "stream", "issue", 0), s_pollc = gi(c, S, "stream", "poll_cadence", 0), s_agmin = gi(c, S, "stream", "agent_min_kib", 0);
        if (s_merge < 0 || s_merge > 15) c.err("stream.merge: 0..15 (extra contiguous split ct-rows merged into one agent descriptor)");
        if (s_issue < 0 || s_issue > 15) c.err("stream.issue: 0..15 (descriptors issued per agent hook call; 0 = 8)");
        if (s_pollc < 0 || s_pollc > 7) c.err("stream.poll_cadence: 0..7 (agent dmpoll every 2^n hook calls)");
        if (s_agmin < 0) c.err("stream.agent_min_kib: >= 0");
        if (s_merge) put(g("MDMERGE"), std::to_string(s_merge));
        if (s_issue) put(g("MDISSUE"), std::to_string(s_issue));
        if (s_pollc) put(g("MDPOLLC"), std::to_string(s_pollc));
        if (s_agmin) put(g("MDAGMIN"), std::to_string(s_agmin));
        if (gb(c, S, "stream", "d2t", false)) put(g("MDD2T"), "1");
        if (gb(c, S, "stream", "agent_unbounded", false)) put(g("MDFAUNB"), "1");
        if (gb(c, H, "host", "waitdmpoll", false)) put(g("MDWAITDMPOLL"), "1");
        if (gb(c, H, "host", "token_direct", false)) { if (!st_ltok) c.err("host.token_direct needs step.logits token"); put(g("MDTOKDIRECT"), "1"); }
    }
    {   // MX: stream.sync_round = generator input of the Qwen3.5 step tables (group: waits rounded within sync_group; unit: never across a long consumer unit); host-side only
        const std::string sr = S.contains("sync_round") && S["sync_round"].is_string() ? S["sync_round"].get<std::string>() : std::string("group");
        if (sr != "group" && sr != "unit") c.err("stream.sync_round: group | unit");
        if (S.contains("sync_round") && !qeng) c.err("stream.sync_round is a generator input of the Qwen3.5 step tables (needs stream.sched on qwen35)");
        const std::string mr = S.contains("main_release") && S["main_release"].is_string() ? S["main_release"].get<std::string>() : std::string("group");   // generator input (agent waits on main's releases not rounded); host-side only
        if (mr != "group" && mr != "exact") c.err("stream.main_release: group | exact");
        if (S.contains("main_release") && !qeng) c.err("stream.main_release is a generator input of the Qwen3.5 step tables (needs stream.sched on qwen35)");
    }
    if (sched && !qeng) put(g("MDSYNCG"), std::to_string(sync_group));   // 2.4b: bound against STEP_SYNC_GROUP of the table (htp/memdec.c reason 21; Llama tables only: a Qwen3.5 table carries its own sync in the table)
    if (l2all) { if (!sched) c.err("step.l2all needs stream.sched"); else put(g("MDL2ALL"), "1"); }
    if (vcheck) put(g("MDVCHECK"), "1");
    if (xcont && sched) put(g("MDSTEPX"), "1");   // HTP_TAIL_STEPX (md_tail bit 30)
    if (qeng) put(g("MDSTEPQ"), "1");   // the runtime-loaded step engine (md-q35.c)
    // task 2 item 4 (Qwen tree): keys the step engine does not honour are reported as inert, never silently accepted as if they ran
    if (qeng && qcap && !gb(c, S, "stream", "sched_qcap", false)) fprintf(stderr, "ggml-hex: memdec-plan note: stream.qcap = %lld is INERT under stream.sched without stream.sched_qcap (the step engine issues uncapped)\n", (long long) qcap);
    if (sched && (S.contains("tmax") || S.contains("shared_cap"))) fprintf(stderr, "ggml-hex: memdec-plan note: stream.tmax / stream.shared_cap are INERT under stream.sched (old-runtime hook only)\n");
    if (gb(c, S, "stream", "sched_qcap", false)) { if (!qeng) c.err("stream.sched_qcap needs stream.sched on qwen35"); else put(g("MDSTEPQCAP"), "1"); }   // HTP_TAIL_QCAP: the step engine honours stream.qcap
    if (j.contains("diag") && j["diag"].is_object() && !j["diag"].value("trace", false) && j["diag"].value("dect", false)) { put(g("MDDECT"), "1"); if (j["diag"].value("pace_replay", false)) put(g("MDPACE"), "1"); fprintf(stderr, "ggml-hex: plan %s: diag.dect is ON (MDDECT counters: not a performance run)\n", j.value("name", std::string("?")).c_str()); }
    if (j.contains("diag") && j["diag"].is_object() && j["diag"].value("hvx_test", false)) { if (!qeng) c.err("diag.hvx_test needs stream.sched on qwen35"); else put(g("MDHVT"), "1"); }
    if (j.contains("diag") && j["diag"].is_object() && j["diag"].value("hvx_test", false) && V.contains("arena")) c.err("diag.hvx_test with vtcm.arena: the arena bind refuses the harness as an instrument (md-arena.c why 6 = pf fail 146 at the first decode batch, R14): use a plan without the arena (q35v75_08_256_step_hvt_ab)");   // checked HVX compute test
    if (gb(c, ST, "step", "release_fence", false)) { if (!sched) c.err("step.release_fence needs stream.sched"); else put(g("MDRELF"), "1"); }   // syncht before every ring-cell release (both step engines)
    if (j.contains("diag") && j["diag"].is_object() && j["diag"].value("act_check", false)) { if (!qeng) c.err("diag.act_check needs stream.sched on qwen35"); else put(g("MDACTCHK"), "1"); }   // activation-row UDMA detector (HTP_TAIL_ACTCHK)
    if (j.contains("step") && j["step"].is_object() && j["step"].contains("ord")) {   // true = drain + L2 activation rows, "drain", "l2act", false = off
        const auto & o = j["step"]["ord"];
        const char * m = o.is_boolean() ? (o.get<bool>() ? "1" : nullptr) : (o.is_string() && o.get<std::string>() == "drain") ? "2" : (o.is_string() && o.get<std::string>() == "l2act") ? "3" : (o.is_string() && o.get<std::string>() == "l2act+pub") ? "4" : (o.is_string() && o.get<std::string>() == "l2all") ? "5" : (o.is_string() && o.get<std::string>() == "sdgam") ? "6" : "x";   // "sdgam": only the folded-norm gamma rows through L2 by HVX (the arena build's remaining op-prologue UDMA read)
        if (m && std::string(m) == "x") c.err("step.ord must be true, false, \"drain\", \"l2act\", \"l2act+pub\", \"l2all\" or \"sdgam\"");
        else if (m && !sched) c.err("step.ord needs stream.sched");
        else if (m) put(g("MDORD"), m);
    }   // handoff ordering by construction
    if (gb(c, ST, "step", "pub_fence", false)) { if (!sched) c.err("step.pub_fence needs stream.sched"); else put(g("MDPUBF"), "1"); }   // syncht before every cross-thread publish (HTP_TAIL_PUBF, H-PUB)
    if (j.contains("diag") && j["diag"].is_object() && j["diag"].value("op_delay", false)) { if (!qeng) c.err("diag.op_delay needs stream.sched on qwen35"); else put(g("MDDLY"), "1"); }   // timing-only control: 16 us before every op
    if (j.contains("diag") && j["diag"].is_object() && j["diag"].value("bw_check", false)) { if (!qeng) c.err("diag.bw_check needs stream.sched on qwen35"); else put(g("MDBW"), "1"); }   // checked DMA bandwidth test
    if (j.contains("diag") && j["diag"].is_object() && j["diag"].value("hook_cost", false)) { if (!qeng) c.err("diag.hook_cost needs stream.sched on qwen35"); else put(g("MDHKC"), "1"); }   // agent hook stamps without qtimer reads
    if (j.contains("diag") && j["diag"].is_object() && j["diag"].contains("agent_wait_pause")) {   // pause (cycles) after a failed agent wait on a worker counter (timing only)
        const json & v = j["diag"]["agent_wait_pause"];
        if (!v.is_number_integer() || v.get<long long>() < 1 || v.get<long long>() > 65535) c.err("diag.agent_wait_pause: integer 1..65535 cycles");
        else if (!qeng) c.err("diag.agent_wait_pause needs stream.sched on qwen35");
        else { put(g("MDAWP"), std::to_string(v.get<long long>())); fprintf(stderr, "ggml-hex: plan %s: diag.agent_wait_pause is ON (%lld cycles after a failed worker-counter wait: diagnostic run)\n", j.value("name", std::string("?")).c_str(), v.get<long long>()); }
    }
    if (j.contains("diag") && j["diag"].is_object() && j["diag"].value("ck", false)) { if (!qeng) c.err("diag.ck needs stream.sched on qwen35"); else { put(g("MDCK"), "1"); if (j["diag"].value("ck_light", false)) put(g("MDCKL"), "1"); if (j["diag"].value("ck_events", false)) { if (!j["diag"].value("ck_light", false)) c.err("diag.ck_events needs diag.ck_light"); else put(g("MDCKE"), "1"); } if (j["diag"].value("ck_weights", false)) { if (!j["diag"].value("ck_events", false)) c.err("diag.ck_weights needs diag.ck_events"); else put(g("MDCKW"), "1"); } if (j["diag"].value("ck_inputs", false)) { if (!j["diag"].value("ck_events", false)) c.err("diag.ck_inputs needs diag.ck_events"); else put(g("MDCKI"), "1"); } if (j["diag"].value("ck_inputs_dma_only", false)) { if (!j["diag"].value("ck_inputs", false)) c.err("diag.ck_inputs_dma_only needs diag.ck_inputs"); else put(g("MDCKD"), "1"); } if (j["diag"].value("ck_ops", false)) { if (!j["diag"].value("ck_events", false)) c.err("diag.ck_ops needs diag.ck_events"); else put(g("MDCKO"), "1"); } } }   // guard mode: checksum stamps (HTP_TAIL_CK)
    if (j.contains("diag") && j["diag"].is_object() && j["diag"].value("trace", false)) { if (!sched) c.err("diag.trace needs stream.sched (the trace records the step engine)"); put(g("MDTRACEQ"), "1"); put(g("MDDECT"), "1"); if (j["diag"].value("fa_pause", false)) put(g("MDFAPAUSE"), "1"); if (j["diag"].value("pace_replay", false)) put(g("MDPACE"), "1"); fprintf(stderr, "ggml-hex: plan %s: diag.trace is ON (debug trace mode: not a performance run)\n", j.value("name", std::string("?")).c_str()); }
    if (gb(c, S, "stream", "assist", false)) { if (!qeng) c.err("stream.assist (agent assist, HTP_TAIL_ASSIST) needs stream.sched on qwen35"); else if (AX) c.err("stream.assist: the v75 agent (threads.agentx) is a scalar thread without HVX; it cannot take HVX work (the step bind refuses it: reason 8)"); else put(g("MDASSIST"), "1"); }   // HTP_TAIL_STEPQ (md_tail bit 25): the Qwen3.5 tables
    if (fa_early) put(g("MDFAEARLY"), "1");   // HTP_T2_FAEARLY (md_tail2 bit 0)
    if (sched) put(g("MDSTEP"), "1");   // HTP_TAIL_STEP (md_tail bit 31): the planned decode batch runs from the generated schedule
    {   // kernels.lm_head = kernel of the packed 576-B tile-rows (lm_head with stream.desc lm_head 1d; every GEMV with fast 1d): c (default) | p | p4, all bit-identical (htp/lm/lm-kern.c)
        const std::string klm = gs(c, K, "kernels", "lm_head", "c", { "c", "p", "p4", "p15" });
        if (klm != "c") {
            if (d_lm != "1d") c.err("kernels.lm_head " + klm + " needs the packed lm_head (stream.desc lm_head 1d): otherwise the kernel never runs");
            else if (kg != "md4") c.err("kernels.lm_head " + klm + " needs kernels.gemv=md4 (the md4 activation layout)");
            else put(g("MDLMK"), klm == "p" ? "1" : klm == "p4" ? "2" : "3");
        }
    }
    {   // kernels.conv = kernel of the Qwen3.5 conv unit: gather (default, md_ssm_conv_decode_4 on a gathered window) | perm (vrdelta / vdelta, md-convperm.h); bit-identical
        const std::string kcv = gs(c, K, "kernels", "conv", "gather", { "gather", "perm" });
        if (kcv == "perm") { if (!qeng) c.err("kernels.conv perm needs stream.sched on qwen35 (the conv unit of the step engine)"); else put(g("MDCONVK"), "1"); }
        // kernels.kvl.gdn / conv / silu. Only a variant that passed the device check on this chip (threads.n 6 = v79, 4 = v75) is selectable, and the plan
        // states its class there (B bit-identical / E exact math, kvl-devclass.h). The call sites are the step engine's GDN / conv units (and the one-token GDN paths).
        const int chip = n_thr == 6 ? 79 : 75;
        for (const auto & s2 : kvl2_sel) {
            const std::string key = std::string("kernels.kvl.") + kvl_op_names[s2.op];
            const char cl = kvl_devclass_of(s2.id.c_str(), chip);
            // kernels.kvl.gdn is also legal on the stream engine (the record path tg_rec of gated-delta-net-ops.c resolves md_kvl[KVL_GDN] itself; an unresolved
            // selection dies with pf fail 129, no silent default). conv / silu variants exist only as units of the step engine.
            if (!qeng && s2.op != 11) c.err(key + " needs stream.sched + stream.table on qwen35 (the conv / silu units of the step engine)");
            else if (!cl) c.err(key + ": " + s2.id + " has no passed device check on v" + std::to_string(chip) + " (kvl-devclass.h): not selectable there");
            else if (s2.cls != std::string(1, cl)) c.err(key + ": " + s2.id + " is class " + std::string(1, cl) + " on v" + std::to_string(chip) + " (device check), the plan says '" + s2.cls + "'");
            else if (s2.op == 12 && kcv == "perm") c.err(key + " selects the conv-step kernel of the gathers form; kernels.conv perm computes the conv inside its permutation blocks (no such call)");
        }
    }
    if (layout == "tiled") {
        if (d_f == "1d") put(g("MDT1D"), "3");
        else if (d_lm == "1d") put(g("MDT1D"), "1");
    } else {
        if (d_lm == "1d") put(g("MDT1D"), "1");
        put(g("MDSPLIT"), d_lm == "split" ? "2" : "1");   // 2 = output.weight / token_embd.weight split too
        if (d_f == "2d-576") put(g("MDD2R"), "1");
        if (d_f == "2d-576" && d_s == "1d") put(g("MDSR1D"), "1");
    }
    if (regions == "map") put(g("MDMAP"), "1");
    if (pw && pw_stride) {   // HTP_LEAF_ON | log2(stride) - 12 << 4 | dist / 256 KiB << 8 | seg / 128 KiB << 16 | ALL << 20
        int lg = 0; while ((1LL << lg) < pw_stride) lg++;
        char b[32]; snprintf(b, sizeof(b), "0x%x", (unsigned) (1u | ((unsigned) (lg - 12) << 4) | ((unsigned) (pw_dist / (256 * KIB)) << 8) | ((unsigned) (pw_seg / (128 * KIB)) << 16) | (pw_all ? 0x100000u : 0u)));
        put(g("MDLEAF"), b);
    }
    if (h_alloc == "weights-first") put(g("MDALATE"), "1");
    if (h_head == "last") put("LLAMA_MDHEADLAST", "1");
    if (warm) put(g("MDWARM"), std::to_string(warm));
    // VTCM split (FACOMPACT, bit 16) and memdec FA (0xfe0000) share MDF2 (merged with an "extra" MDF2 below)
    // TAIL: step.tail defer (0x18) and host.dirty_scan hi (0x4000000) too
    const uint32_t f2 = (fa_compact ? 0x10000u : 0u) | (fa_x ? 0xfe0000u : 0u) | (st_tail == "defer" ? 0x18u : 0u) |
                        (h_dscan == "hi" ? 0x4000000u : 0u) | (st_keepl2 ? 0x4u : 0u) |   // DIRTYHI (= MDQ35 bit 4 before: the same md_f2 bit 26)
                        // stream.regions map = the startup 8 MiB-chunk map of EVERY weight buffer (MAPALL 0x40) and the per-chunk 1-D decision over all of them
                        // (SRALL 0x80). Without these bits only the first buffer was mapped, and the slow chunks of the others ran 2-D (62 vs 73.5 GB/s), against desc.slow = 1d
                        (regions == "map" ? 0xc0u : 0u) | (arm_par ? 0x20u : 0u);
    if (fa_cur) put(g("MDFACUR"), "1");   // HTP_T2_FACUR (md_tail2; MDF2 bit 30 in the Llama tree before the merge)
    if (fa_sfx) put(g("MDFASFX"), "1");   // HTP_T2_FASFEXACT (md_tail2; MDF2 bit 31 before the merge)
    if (fa_sf) put(g("MDFASF"), "1");   // HTP_T2_FASF (md_tail2 bit 22)
    // a4k27: host mirror of the DSP fit rule of the block-split decode FA (htp/flash-attn-ops.c: md_bk areas behind the mask row, then the md_hx tile areas
    // 2 KiB aligned): a plan whose op area (vtcm.bytes - vtcm.decode_reserve) cannot hold them is refused here; the DSP fails such a step with reason 102
    // (before a4k27 it silently ran the head split / the HVX bodies: ring sweep 7.25 MiB reserve, +0.43 ms and other text)
    // a4k28: the static preconditions of the block split (flash-attn-ops.c FABLK selection); the DSP fails a step whose runtime ones do not hold (reason 103)
    if (fa_bal == "block" && !qeng) {
        if (kv != "records") c.err("threads.fa_balance block needs stream.kv records (the split runs on the agent's K/V block records)");
        if (!fa_x) c.err("threads.fa_balance block needs kernels.fa_body x (the x block bodies, MDF2 FAQKX)");
        if (fa_cur) c.err("threads.fa_balance block excludes kernels.fa_cur (FACUR)");
        if (sched) c.err("threads.fa_balance block is a stream-engine split (no stream.sched)");
        if (kf == "bo2") c.err("threads.fa_balance block excludes kernels.fa bo2 (FABOS2)");
        if (n_head > 32) c.err("threads.fa_balance block: at most 32 query heads per worker table (MD_FABLK_ROWS), the model has " + std::to_string(n_head));
        if (head_dim > 128 || head_dim % 32) c.err("threads.fa_balance block: head_dim must be a multiple of 32 and <= 128 (" + std::to_string(head_dim) + ")");
        if (n_kv > 0 && (n_kv + 63) / 64 < fa_thr) c.err("threads.fa_balance block: " + std::to_string((n_kv + 63) / 64) + " K/V blocks of 64 at n_kv " + std::to_string(n_kv) + " < threads.fa " + std::to_string(fa_thr) + " (every worker owns >= 1 block; the DSP would fail the step, reason 103)");
    }
    // a4k28: qwen35.kv records on the HMX decode FA need its K/V block Bc = 64 (the record block). The host's stock (Br, Bc) search caps Bc at kv / 3 (64-aligned), so from
    // n_kv 384 on it picks a larger Bc whenever VTCM allows; the FA would then load K / V itself next to the drained records (twice the K / V bytes). The DSP fails such a step (104).
    if (qeng || gdn) {
        if (gs(c, Q, "qwen35", "kv", "op", { "op", "records" }) == "records" && kf == "hmx" && n_kv >= 384)
            c.err("qwen35.kv records with kernels.fa hmx needs n_kv < 384 (Bc = 64 = the record block; at n_kv " + std::to_string(n_kv) + " the HMX FA picks Bc > 64 and would load K / V twice): use kernels.fa x");
    }
    // a4k28: kernels.gemv md4 runs the fast-K activation path only for K <= the md4 activation area (128 KiB: K <= 3264; act_big 192 KiB: 4896; act_huge 384 KiB: 9824).
    // A larger K (FFN down at d_ff) takes the slower path. Reported (warning) unless the plan states kernels.gemv_slow_k true; not a refusal: it is the configuration of
    // every timed plan of those models (same bytes, other quant path).
    if (kg.rfind("md4", 0) == 0) {
        const bool ah = gb(c, Q, "qwen35", "act_huge", false) || gb(c, S, "stream", "act_huge", false), ab = gb(c, Q, "qwen35", "act_big", false);
        const int64_t act = ah ? 384 * 1024 : ab ? 192 * 1024 : 128 * 1024, kmax = (act / 1280) * 32;
        const int64_t kk = std::max(r.d_model, r.d_ff);
        if (kk > kmax && !gb(c, K, "kernels", "gemv_slow_k", false))
            c.warn("kernels.gemv md4: K " + std::to_string(kk) + " > " + std::to_string(kmax) + " (md4 activation area " + std::to_string(act >> 10) + " KiB): those GEMVs run the slow (non fast-K) path; state kernels.gemv_slow_k true, or act_huge");
    }
    if (fa_bal == "block" && !qeng && n_kv > 0 && head_dim > 0 && n_head > 0 && n_head_kv > 0 && fa_thr > 0) {
        auto rup = [](size_t x, size_t a) { return (x + a - 1) / a * a; };
        const size_t nt = (size_t) fa_thr, DK = (size_t) head_dim, NQ = (size_t) n_head;
        // = htp/flash-attn-ops.h hvx_fa_vtcm_layout_build(DK, DK, q f32, mask, no sinks, n_head, nt).total_bytes (FA_HVX_G_MAX 8, FA_HVX_BLOCK_SIZE 64, HVX_FA_DMA_CACHE_SIZE 128)
        const size_t fl_total = nt * (rup(DK * 4, 128) * 8 + 2 * rup(DK * 2, 128) * 64 + 2 * rup(DK * 2, 128) * 64 + rup(64 * 2, 128) * 128 + rup(DK * 4, 128) * 8);
        const size_t op_area = (size_t) (vtcm - dec_res);
        const size_t off = rup(fl_total, 128), mb = rup((size_t) n_kv * 2 + 128, 128);
        const size_t sqp = rup(DK * 4, 128), sacc = rup(DK * 4, 128);
        const bool qtk = DK == 64 || DK == 128;   // QT at head_dim 64 and 128
        const size_t qvb = (size_t) 16 * 128 * (DK / 64);
        const bool qsn = fa_qs && fa_qt && qtk;
        const size_t qtb = (fa_qt && qtk && !qsn) ? qvb : 0, qsb = qsn ? rup(NQ * (sqp + qvb), 128) : 0;
        const size_t stride = rup(NQ * (sqp + sacc + 3 * 128 + qtb), 128);
        const size_t bk_end = off + mb + nt * stride + qsb;
        if (fa_hq && bk_end <= op_area) {   // = flash-attn-ops.c md_hq setup: per worker 3 nk + 3 tiles + 64 score vectors, 2 KiB aligned; nk = KV heads x head_dim / 32
            const size_t nk = (size_t) n_head_kv * DK / 32, hqs = (3 * nk + 3 + (fa_hqpv ? 2 * (size_t) n_head_kv + DK / 32 : 0)) * 2048 + 8192;
            const size_t need = rup(bk_end, 2048) + nt * hqs;
            if (need > op_area) c.err("kernels.fa_qk hmx: the HMX tile areas of the block-split FA need " + std::to_string(need >> 10) + " KiB of the op area, vtcm.bytes - vtcm.decode_reserve = " + std::to_string(op_area >> 10) + " KiB (the DSP would fail the step, reason 102)");
            if (n_head % n_head_kv || n_head / n_head_kv > 8 || (DK != 64 && DK != 128)) c.err("kernels.fa_qk hmx: needs head_dim 64 / 128 and n_head / n_head_kv <= 8 (one GQA group per KV head)");
            if (fa_hqpv && n_head % 2) c.err("kernels.fa_hq_pv: needs an even head count (P activation rows in head pairs)");
        }
        if (bk_end > op_area) c.err("threads.fa_balance block: the block-split FA areas need " + std::to_string(bk_end >> 10) + " KiB of the op area, vtcm.bytes - vtcm.decode_reserve = " + std::to_string(op_area >> 10) + " KiB (the DSP would fail the step, reason 102)");
        else if (fa_hx) {
            const size_t ngq = NQ / 4, hxb = rup(bk_end, 2048);
            const bool hpv_ = fa_hxm == "pv";
            const size_t hxs2 = hpv_ ? (size_t) 8 * 2048 * (fa_hpipe ? 2 : 1) : (size_t) (2 * ngq + 15) * 2048;
            const size_t hxs3 = hxs2 + ((s_kts || s_ktsv) ? (size_t) 64 * n_head_kv * DK * 2 : 0);
            const size_t need = hxb + nt * hxs3 + 512;
            if (need > op_area) c.err("kernels.fa_hmx " + fa_hxm + ": the HMX tile areas of the block-split FA need " + std::to_string(need >> 10) + " KiB of the op area, vtcm.bytes - vtcm.decode_reserve = " + std::to_string(op_area >> 10) + " KiB (the DSP would fail the step, reason 102)");
        }
    }
    if (fa_hq) put(g("MDFAHQ"), "1");   // HTP_APOLL_FAHQ (request md_tail2_rsv bit 16)
    if (fa_hqpv) put(g("MDFAHQPV"), "1");   // PV: HTP_APOLL_FAHQPV (bit 17)
    if (fa_hqsfm) put(g("MDFAHQSFM"), "1");   // softmax: HTP_APOLL_FAHQSFM (bit 20)
    if (fa_qt) put(g("MDFAQT"), "1");   // HTP_T2_FAQT (md_tail2 bit 23); effective with threads.fa_balance block, head_dim 64 (GQA 4) or 128
    if (fa_hx) put(g(fa_hxm == "pv" ? "MDFAHPV" : "MDFAHMX"), "1");   // HTP_T2_FAHMX (md_tail2 bit 24), pv: + HTP_T2_FAHPV (bit 25); effective with threads.fa_balance block (head_dim 64, GQA 4)
    if (fa_hpipe) { if (fa_hxm != "pv") c.err("kernels.fa_hmx_pipe needs kernels.fa_hmx pv"); put(g("MDFAHPIPE"), "1"); }   // HTP_T2_FAHPIPE (bit 28)
    if (fa_xseg) { if (kf != "x") c.err("kernels.fa_x_seg threads needs kernels.fa x"); put(g("MDFAXSEG"), "1"); }   // HTP_T2_FAXSEG (bit 30)
    if (fa_qs) { if (!fa_qt) c.err("kernels.fa_qprep shared needs kernels.fa_qk t16 (the q vectors it shares)"); put(g("MDFAQS"), "1"); }   // HTP_T2_FAQS (bit 29)
    if (s_ktsv) {
        if (s_kts) c.err("stream.kv_tiled and stream.kv_tiled_v are exclusive");
        if (!(fa_bal == "block" && fa_hxm == "pv" && kv == "records")) c.err("stream.kv_tiled_v needs threads.fa_balance block, kernels.fa_hmx pv and stream.kv records");
        if (!fa_qs) c.err("stream.kv_tiled_v needs kernels.fa_qprep shared: the per-worker q areas + the 64-row staging block per worker do not fit a 1 MiB op area next to the HMX tiles (hx3r _rz_ktsv: DSP reason 96 / 0x21)");
        if (s_kts_bytes <= 0 || s_kts_bytes > 0x7fffffff) c.err("stream.kv_tiled_v needs stream.kv_shadow_bytes = the KV cache buffer size");
        put(g("MDKVT"), std::to_string(s_kts_bytes)); put(g("MDFAKTSV"), "1");
    }
    if (s_kts) {
        if (!(fa_bal == "block" && fa_hxm == "block" && kv == "records")) c.err("stream.kv_tiled needs threads.fa_balance block, kernels.fa_hmx block and stream.kv records (only the block-split HMX FA reads tile records)");
        if (s_kts_bytes <= 0 || s_kts_bytes > 0x7fffffff) c.err("stream.kv_tiled needs stream.kv_shadow_bytes = the KV cache buffer size (layers x n_ctx x KV heads x head dim x 2 (K, V) x 2 bytes, + the buffer's padding)");
        put(g("MDKVT"), std::to_string(s_kts_bytes)); put(g("MDFAKTS"), "1");
    } else if (s_kts_bytes && !s_ktsv) c.err("stream.kv_shadow_bytes without stream.kv_tiled / kv_tiled_v");
    if (f2) { char b[32]; snprintf(b, sizeof(b), "0x%x", f2); put(g("MDF2"), b); }
    {   // one encoding for every model (the words follow the plan keys; before they were keyed on model.arch)
        // act_huge: md4 activation area 384 KiB + fuse area 80 KiB (md_f2 bit 29); stream.act_huge and qwen35.act_huge are the same field
        const bool s_ah = gb(c, S, "stream", "act_huge", false);
        if (S.contains("act_huge") && Q.contains("act_huge") && s_ah != q_acthuge) c.err("stream.act_huge and qwen35.act_huge are one field (MDQ35 bit 32): they differ");
        if (q_gdn) put(g("MDGDN"), std::to_string(q_gdn));
        const uint32_t m = (q_actbig ? 1u : 0u) | (q_rec ? 2u : 0u) | (q_qfuse ? 8u : 0u) |
                           (dec_res && dec_kp == "reduced" && dec_res > vtcm / 4 * 3 ? 16u : 0u) | ((q_acthuge || s_ah) ? 32u : 0u);
        if (m) put(g("MDQ35"), std::to_string(m));
        if (q_idle) { char b[32]; snprintf(b, sizeof(b), "0x%x", q_idle); put(g("MDIDLE"), b); }
    }
    if (l2keep) put(g("MDL2KEEP"), "1");   // HTP_T2_L2KEEP: the host flags inputs / outputs (MD_IN / MD_OUT), the DSP keeps L2 across continued steps
    if (st_fast) put(g("MDTAIL"), "0xa");   // FASTACK | FILL0 (TAIL 0: -13 us at n_kv 256 with the deferred tail; dense plans too)
    if (j.contains("extra") && j["extra"].is_object() && j["extra"].contains(G + std::string("MDSK2")) && kgv == "md4p" && layout == "split") {   // reason 180 (the number asked for)
        const json & v_ = j["extra"][G + std::string("MDSK2")];
        const std::string sv_ = v_.is_string() ? v_.get<std::string>() : v_.dump();
        if (sv_ != "0" && sv_ != "" && sv_ != "false") c.err("reason 180: MDSK2 with kernels.gemv md4p on the split layout calls md4_vec_dot_q4_0_2t (the 640-B layout kernel) on split data and gives wrong results");
    }
    if (j.contains("extra")) {
        if (!j["extra"].is_object()) c.err("extra: not an object");
        else for (auto it = j["extra"].begin(); it != j["extra"].end(); ++it) {
            const std::string k = it.key();
            if (k.rfind(G, 0) != 0 && k.rfind("LLAMA_MD", 0) != 0) { c.err("extra: key '" + k + "' is not a runtime config key"); continue; }
            std::string v = it.value().is_string() ? it.value().get<std::string>() : it.value().dump();
            bool dup = false;
            for (auto & kv2 : r.keys) if (kv2.first == k) {
                if (k == g("MDF2")) { char b[32]; snprintf(b, sizeof(b), "0x%lx", strtoul(kv2.second.c_str(), nullptr, 0) | strtoul(v.c_str(), nullptr, 0)); v = b; }
                kv2.second = v; dup = true;
            }
            if (!dup) put(k, v);
            c.warn("extra key " + k + "=" + v + " (outside the plan schema)");
        }
    }
    if (l2keep && qeng) {   // (l2_keep review, S1_notes; Qwen3.5 runtime-loaded tables only: the compiled Llama tables keep L2 by default with step.ord / l2all / SDACT, validated in (54b14066: l3acc2, forced-miss 15 / 15)): with the L2 kept across continued steps, a UDMA-written DDR row (the MD_OUT result_norm, fresh-data rows) read through L2
        // in a later step would hit a line cached in an earlier one. SDACT (decode-GEMV activation rows by HVX through L2: step.ord true / l2act / l2act+pub / l2all, step.l2all,
        // or md_f2 bit 10 in extra) and L2ALL (md_f2 bit 31: every fresh-data read through L2) do exactly that; the step engine has no invalidate for those rows
        uint64_t f2v = 0; std::string ordv; bool l2a = false;
        for (auto & kv : r.keys) {
            if (kv.first == g("MDF2")) f2v = strtoull(kv.second.c_str(), nullptr, 0);
            if (kv.first == g("MDORD")) ordv = kv.second;
            if (kv.first == g("MDL2ALL") && kv.second != "0") l2a = true;
        }
        const bool sdact = l2a || ordv == "1" || ordv == "3" || ordv == "4" || ordv == "5" || (f2v & ((1ull << 10) | (1ull << 31)));
        if (sdact) c.err("step.l2_keep with an L2 read of UDMA-written rows (step.l2all, step.ord true / l2act / l2act+pub / l2all, or md_f2 SDACT bit 10 / L2ALL bit 31): a row written by UDMA in one step would be read through a line kept from an earlier step (no range invalidate covers it)");
    }
    if (kv == "records" && !qeng) {   // the DSP plans K/V records (memdec.c md_pf_plan_kv) only for the FAs of the first 64 K/V SET_ROWS ops (32 layers)
        // unless MDF2 bit 8 (HTP_F2_KVSALL); the FAs of later layers silently run without records (generic FA; a block split fails 103). Diagnostic only.
        uint64_t f2k = 0;
        for (auto & kv2 : r.keys) if (kv2.first == g("MDF2")) f2k = strtoull(kv2.second.c_str(), nullptr, 0);
        const int64_t dl = M.contains("decode_layers") ? gi(c, M, "model", "decode_layers", r.n_layer) : r.n_layer;
        if (2 * dl > 64 && !(f2k & 0x100))
            c.warn("stream.kv records: " + std::to_string(dl) + " FA layers = " + std::to_string(2 * dl) + " K/V SET_ROWS > 64: without MDF2 0x100 (KVSALL) the FAs of layers 33.." +
                   std::to_string(dl) + " get no K/V records and run the generic FA (silent fallback; block split: failure 103)");
    }
    md_plan_reserve_check(r.keys, vtcm, r.errors);
    return true;
}

void md_plan_lint(const std::vector<std::pair<std::string, std::string>> & keys, std::vector<std::string> & w) {
    std::map<std::string, int> on;
    for (auto & kv : keys) on[kv.first] = atoi(kv.second.c_str());
    auto o = [&](const char * k) { auto it = on.find(std::string(G) + k); return it == on.end() ? 0 : it->second; };
    const int xpf = o("XPREFETCH");
    if (o("MDF_ATT") && !(o("MDF_ROPE") && o("MDF_SR"))) w.push_back("MDF_ATT without MDF_ROPE+MDF_SR does nothing");
    if (o("MDT1D") && !o("MDKERN")) w.push_back("MDT1D without MDKERN=1 is silently off");
    if (o("MDT1D") && o("MDKERN") >= 2) w.push_back("MDT1D with MDKERN=2 (PAIR) is silently off");
    if ((o("MDFA5") || o("MDFA5P")) && xpf != 2) w.push_back("MDFA5/MDFA5P need XPREFETCH=2 (ignored)");
    if (o("MDXCONT") && !o("MDSPEC")) w.push_back("MDXCONT without MDSPEC is ignored");
    if (o("MDXCONT") && o("MDFAKV")) w.push_back("MDXCONT is disabled by MDFAKV");
    if (o("MDFAKV") && !(xpf == 2 && o("MDFASH"))) w.push_back("MDFAKV needs XPREFETCH=2 and MDFASH");
    if (o("MDKVS") && !(xpf == 2 && o("MDFASH") && o("MDFABO"))) w.push_back("MDKVS needs XPREFETCH=2, MDFASH and MDFABO (ring mode off)");
    if (o("MDKVS") && o("MDFAKV")) w.push_back("MDKVS is off with MDFAKV");
    if (o("MDFABO") && !o("MDFASH")) w.push_back("MDFABO without MDFASH falls back to the per-thread FA");
    if (o("MDD2R") && !o("MDSPLIT")) w.push_back("MDD2R without MDSPLIT does nothing (tiled layout)");
    if (o("MDSR1D") && !(o("MDD2R") && o("MDMAP"))) w.push_back("MDSR1D needs MDD2R and MDMAP (no slow-chunk map otherwise)");
    if (o("MDSPEC") && !(xpf == 2 && o("MDREUSE"))) w.push_back("MDSPEC needs XPREFETCH=2 and MDREUSE");
    if (o("MDSPEC") && !on.count("LLAMA_MDGREEDY")) w.push_back("MDSPEC without LLAMA_MDGREEDY: no DSP arg-max consumer");
    if (o("MDQCAP") && !xpf) w.push_back("MDQCAP without the DMA agent");
}

// ---------------------------------------------------------------- runtime side
static md_plan_result * g_plan = nullptr;
static std::vector<std::string> g_log;      // init-time lines, logged again at model load (backend registration runs before
static bool g_logged = false;               // the application installs its log callback)
#define MDP_NOTE(...) do { char b_[4096]; snprintf(b_, sizeof(b_), __VA_ARGS__); g_log.emplace_back(b_); MDP_INFO("%s", b_); } while (0)

int md_plan_init(void) {
    const char * path = getenv("GGML_HEXAGON_MDPLAN");
    if (!path || !*path) path = getenv("MDPLAN");
    if (!path || !*path) {
        if (const char * l = getenv("MDPLAN_LINT"); l && atoi(l)) {   // lint a hand env set without a plan
            std::vector<std::pair<std::string, std::string>> keys; std::vector<std::string> w;
            for (char ** e = environ; *e; e++) { const char * eq = strchr(*e, '='); if (eq) keys.emplace_back(std::string(*e, eq - *e), eq + 1); }
            md_plan_lint(keys, w);
            for (auto & s : w) MDP_WARN("ggml-hex: memdec-plan lint: %s\n", s.c_str());
        }
        return 0;
    }
    auto * r = new md_plan_result();
    md_plan_resolve(path, *r);
    // a plan runs exactly as written: lint findings (flags accepted but silently ignored) are errors; "extra key" notes are plan content
    const bool allow_env = getenv("GGML_HEXAGON_MDALLOWENV") && atoi(getenv("GGML_HEXAGON_MDALLOWENV"));   // diagnostic runs only
    for (auto & s : r->warnings) {
        if (s.rfind("extra key ", 0) == 0 || allow_env) { MDP_NOTE("ggml-hex: memdec-plan warning: %s\n", s.c_str()); continue; }
        r->errors.push_back("lint: " + s);
    }
    if (!r->errors.empty()) {
        for (auto & s : r->errors) { MDP_ERR("ggml-hex: memdec-plan INFEASIBLE: %s\n", s.c_str()); fprintf(stderr, "ggml-hex: memdec-plan INFEASIBLE: %s\n", s.c_str()); }
        MDP_ABORT("memdec-plan: plan is not executable by this runtime (see the INFEASIBLE lines)");
    }
    std::string applied, over;
    int n_over = 0;
    for (auto & kv : r->keys) {
        const char * cur = getenv(kv.first.c_str());
        if (cur) { n_over++; over += " " + kv.first + "=" + cur + "(plan " + kv.second + ")"; continue; }
        setenv(kv.first.c_str(), kv.second.c_str(), 0);
        applied += " " + kv.first.substr(kv.first.rfind(G, 0) == 0 ? strlen(G) : 0) + "=" + kv.second;
    }
    if (n_over && !allow_env) {
        // an env value equal to the plan value is harmless; a different value means the run is not the plan that was predicted
        std::string bad;
        for (auto & kv : r->keys) { const char * cur = getenv(kv.first.c_str()); if (cur && kv.second != cur) bad += " " + kv.first + "=" + cur + "(plan " + kv.second + ")"; }
        if (!bad.empty()) {
            MDP_ERR("ggml-hex: memdec-plan: env overrides plan keys:%s (set GGML_HEXAGON_MDALLOWENV=1 for a diagnostic run)\n", bad.c_str());
            fprintf(stderr, "ggml-hex: memdec-plan: env overrides plan keys:%s\n", bad.c_str());
            MDP_ABORT("memdec-plan: the environment changes the plan (see the env overrides line)");
        }
    }
    MDP_NOTE("ggml-hex: memdec-plan %s name %s id %08x: %zu keys, %d overridden by env%s\n", path, r->name.c_str(), r->id, r->keys.size(), n_over, allow_env ? " (MDALLOWENV: diagnostic run)" : "");
    MDP_NOTE("ggml-hex: memdec-plan keys:%s\n", applied.c_str());
    if (n_over) MDP_NOTE("ggml-hex: memdec-plan env overrides:%s\n", over.c_str());
    {
        std::vector<std::pair<std::string, std::string>> keys; std::vector<std::string> w;
        for (char ** e = environ; *e; e++) { const char * eq = strchr(*e, '='); if (eq) keys.emplace_back(std::string(*e, eq - *e), eq + 1); }
        md_plan_lint(keys, w);
        for (auto & s : w) MDP_NOTE("ggml-hex: memdec-plan lint (effective config incl. overrides): %s\n", s.c_str());
    }
    {   // the complete effective configuration, once, sorted: what the run actually used
        std::map<std::string, std::string> eff;
        for (char ** e = environ; *e; e++) { const char * eq = strchr(*e, '='); if (eq && (!strncmp(*e, G, strlen(G)) || !strncmp(*e, "LLAMA_MD", 8))) eff[std::string(*e, eq - *e)] = eq + 1; }
        std::string line;
        for (auto & kv : eff) line += " " + kv.first + "=" + kv.second;
        MDP_NOTE("ggml-hex: memdec-config effective (%zu keys):%s\n", eff.size(), line.c_str());
    }
    g_plan = r;
    return 1;
}

void md_plan_check_tensor(const char * name, int64_t ne0, int64_t ne1) {
    if (!g_plan || !name) return;
    if (!g_logged) { g_logged = true; for (auto & l : g_log) MDP_INFO("%s", l.c_str()); }
    const md_plan_result & p = *g_plan;
    int64_t want0 = -1, want1 = -1;
    if (!strcmp(name, "blk.0.attn_q.weight"))        { want0 = p.d_model; want1 = p.n_q; }
    else if (!strcmp(name, "blk.0.attn_k.weight"))   { want0 = p.d_model; want1 = p.n_kv_dim; }
    else if (!strcmp(name, "blk.0.ffn_down.weight")) { want0 = p.d_ff;    want1 = p.d_model; }
    else if (!strcmp(name, "output.weight") || !strcmp(name, "token_embd.weight")) { want0 = p.d_model; want1 = p.vocab; }
    else if (!strncmp(name, "blk.", 4)) {
        const int64_t b = atoll(name + 4);
        if (b >= p.n_layer) want0 = -2;
    }
    if (want0 == -1) return;
    if (want0 == -2 || ne0 != want0 || ne1 != want1) {
        MDP_ERR("ggml-hex: memdec-plan: tensor %s [%lld, %lld] does not match the plan's model (want [%lld, %lld], n_layer %lld)\n", name,
                (long long) ne0, (long long) ne1, (long long) want0, (long long) want1, (long long) p.n_layer);
        MDP_ABORT("memdec-plan: the plan was made for another model");
    }
}
