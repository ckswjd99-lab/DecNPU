// memdec: host-side rewrite of the decode node list of the Qwen3.5 gated-delta-net (GDN) layers.
// Included once by ggml-hexagon.cpp (right before ggml_backend_hexagon_graph_compute). GGML_HEXAGON_MDGDN bits (default 0 = off):
//   1  conv step: GET_ROWS(conv cache) + CONCAT + CPY(new window -> cache) + SSM_CONV -> one HTP_OP_MD_CONVSTEP
//   2  also fold the SILU that consumes the SSM_CONV output into the conv step (needs bit 1)
//   4  in-place delta-net state: drop GET_ROWS(state cache); GATED_DELTA_NET reads the source cell row directly
//   8  log the decision per GDN layer (return code = the failed check)
//  16  row-split delta-net decode: every head in GGML_HEXAGON_MDGDN_NS (default 4) row ranges as separate work items
//  32  HTP_OP_MD_GDNPREP: q/k l2 norm (RMS_NORM + SCALE), gate (ADD + SOFTPLUS + MUL), beta (SIGMOID) in one op
//  64  HTP_OP_MD_GNORM: gated output norm (RMS_NORM+MUL, SILU, MUL) in one op
// 128  attention layers: q norm (RMS_NORM + MUL on the strided q view) and output gate (CONT + SIGMOID + MUL) in one op each
// 256 GEMV gather: MUL_MATs that read the same activation as an earlier MUL_MAT of the layer (Qwen3.5 GDN layer: z =
//      attn_gate and ssm_alpha / ssm_beta read attn_norm like attn_qkv) are moved right behind it, so the batch builder fuses them
//      into one MUL_MAT_NX (up to 4 weights): one dispatch instead of three, each weight's output computed as before
// Every rewrite is exact (same arithmetic, see htp/md-gdn-ops.c) and is only applied when the tensors involved have
// no other consumers and when moving the reads/writes to the new op position cannot touch a live tensor.
#pragma once

#include <algorithm>
#include <cstring>
#include <unordered_map>
#include <vector>

#include "htp/md-gdn-ops.h"
#include "htp/gated-delta-net-ops.h"

static uint32_t opt_md_gdn = 0;
// memdec Q35IDLE (RSPP): shadow tensor of a recurrent-state cache tensor (same layout in a mirror buffer), set by
// ggml-hexagon.cpp when GGML_HEXAGON_MDIDLE has HTP_IDLE_RSPP; nullptr = no shadows
static ggml_tensor * (*md_rs_shadow_fn)(const ggml_tensor * cache) = nullptr;
static bool     md_gdn_rmsmul = false;   // the stock RMS_NORM+MUL fusion is on (set by ggml-hexagon.cpp before the pass)

namespace md_gdn {

static inline bool overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) return false;
    const uintptr_t a0 = (uintptr_t) a->data, a1 = a0 + ggml_nbytes(a);
    const uintptr_t b0 = (uintptr_t) b->data, b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

static inline bool is_view(const ggml_tensor * t) {
    return t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW);
}

static inline const ggml_tensor * unview(const ggml_tensor * t) {
    while (is_view(t)) t = t->src[0];
    return t;
}

struct pass {
    std::vector<htp_opnode> &                         nodes;
    std::unordered_map<const ggml_tensor *, int>      uses;   // consumers that read at least one element
    std::unordered_map<const ggml_tensor *, size_t>   pos;    // index in nodes
    std::vector<char>                                 drop;

    pass(std::vector<htp_opnode> & n, const ggml_cgraph * g) : nodes(n), drop(n.size(), 0) {
        for (int i = 0; i < g->n_nodes; i++) {
            const ggml_tensor * t = g->nodes[i];
            if (ggml_nelements(t) == 0) continue;   // zero-size views / copies (e.g. build_rs states_extra) read nothing
            for (int s = 0; s < GGML_MAX_SRC; s++) {
                if (t->src[s]) uses[t->src[s]]++;
            }
        }
        for (size_t k = 0; k < nodes.size(); k++) pos[nodes[k].node] = k;
    }

    int n_uses(const ggml_tensor * t) const {
        auto it = uses.find(t);
        return it == uses.end() ? 0 : it->second;
    }

    // t = view chain (offset 0) of root; every link and root have exactly one consumer; root not an output
    bool single_chain(const ggml_tensor * t, const ggml_tensor * root) const {
        if (!t || !root || t->data != root->data || (root->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;
        while (t != root) {
            if (!is_view(t) || n_uses(t) != 1 || t->data != root->data) return false;
            t = t->src[0];
        }
        return n_uses(root) == 1;
    }

    const ggml_tensor * find_consumer(const ggml_tensor * src, ggml_op op, int s = 0) const {
        for (const auto & n : nodes) {
            if (n.node && n.node->op == op && n.node->src[s] == src) return n.node;
        }
        return nullptr;
    }

    // no node in (k0, k1) except the dropped ones reads or writes memory overlapping t
    bool untouched(size_t k0, size_t k1, const ggml_tensor * t, std::initializer_list<const ggml_tensor *> skip) const {
        for (size_t j = k0 + 1; j < k1; j++) {
            const htp_opnode & n = nodes[j];
            bool sk = drop[j] != 0;
            for (auto * s : skip) sk = sk || n.node == s;
            if (sk) continue;
            for (auto * i : n.get_inputs())  if (overlap(i, t)) return false;
            for (auto * o : n.get_outputs()) if (overlap(o, t)) return false;
        }
        return true;
    }

    int conv_step(size_t k) {
        const ggml_tensor * C = nodes[k].node;
        if (C->type != GGML_TYPE_F32 || C->ne[0] != 4 || C->ne[2] != 1 || C->ne[3] != 1) return 1;
        const int64_t       nch = C->ne[1];
        const ggml_tensor * cs  = C->src[0];
        const ggml_tensor * xt  = C->src[1];
        if (!cs || !xt || cs->ne[0] != 3 || cs->ne[1] != nch || xt->type != GGML_TYPE_F32 || xt->ne[0] != 1 ||
            xt->ne[1] != nch || xt->nb[1] != sizeof(float) || (nch % 32) != 0) return 2;
        const ggml_tensor * G = unview(cs);
        if (!G || G->op != GGML_OP_GET_ROWS || G->type != GGML_TYPE_F32 || G->ne[1] != 1 || !single_chain(cs, G)) return 3;
        const ggml_tensor * cache = G->src[0];
        const ggml_tensor * sidx  = G->src[1];
        if (!cache || !sidx || cache->type != GGML_TYPE_F32 || sidx->type != GGML_TYPE_I32 || cache->ne[0] != 3 * nch ||
            !ggml_is_contiguous(cache)) return 4;

        // consumers of C: SSM_CONV and the view conv_state_last (read by the cache-update CPY)
        const ggml_tensor * S = find_consumer(C, GGML_OP_SSM_CONV);
        if (!S || n_uses(C) != 2 || (C->flags & GGML_TENSOR_FLAG_OUTPUT)) return 5;
        const ggml_tensor * P = nullptr;
        for (const auto & n : nodes) {
            const ggml_tensor * t = n.node;
            if (t && t->op == GGML_OP_CPY && t->src[0] && t->src[0]->op == GGML_OP_VIEW && t->src[0]->src[0] == C) { P = t; break; }
        }
        if (!P) return 6;
        const ggml_tensor * V   = P->src[0];
        const ggml_tensor * dst = P->src[1];
        if (n_uses(V) != 1 || V->view_offs != sizeof(float) || V->ne[0] != 3 || V->ne[1] != nch || V->ne[2] != 1 ||
            !dst || dst->type != GGML_TYPE_F32 || dst->ne[0] != 3 * nch || ggml_nelements(dst) != 3 * nch ||
            !ggml_is_contiguous(dst) || unview(dst) != unview(cache)) return 7;
        const ggml_tensor * W = S->src[1];
        if (!W || W->type != GGML_TYPE_F32 || W->ne[0] != 4 || W->ne[1] != nch || !ggml_is_contiguous(W) ||
            S->type != GGML_TYPE_F32 || ggml_nelements(S) != nch || !ggml_is_contiguous(S)) return 8;

        const ggml_tensor * out = S;
        const ggml_tensor * L   = nullptr;
        if (opt_md_gdn & 2) {
            L = find_consumer(S, GGML_OP_UNARY);
            if (L && ggml_get_unary_op(L) == GGML_UNARY_OP_SILU && n_uses(S) == 1 && !(S->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                L->type == GGML_TYPE_F32 && ggml_is_contiguous(L) && ggml_nelements(L) == nch && pos.count(L)) {
                out = L;
            } else {
                L = nullptr;
            }
        }
        if (!pos.count(G) || !pos.count(P) || !pos.count(S)) return 9;
        const size_t kG = pos.at(G), kP = pos.at(P), kS = pos.at(S), kO = pos.at(out);
        if (!(kG < k && k < kP && kP < kS && kS <= kO)) return 10;
        // the fused op runs at k: its output must not clobber anything read or written in (k, kO), nor the cache / weights
        // (it may alias x: the DSP op reads all inputs before it writes);
        // the cache row it reads (from kG) and writes (from kP) must not be touched in between
        if (overlap(out, cache) || overlap(out, W) || overlap(out, sidx)) return 11;
        if (!untouched(k, kO, out, { P, S, L })) return 12;
        if (!untouched(kG, k, cache, { G }) || !untouched(k, kP, cache, { P })) return 13;

        htp_opnode f(HTP_OP_MD_CONVSTEP, const_cast<ggml_tensor *>(C));
        f.inputs  = { cache, sidx, xt, W };
        if (md_rs_shadow_fn) {   // Q35IDLE RSPP
            ggml_tensor * sh = md_rs_shadow_fn(cache);
            if (sh) f.inputs.push_back(sh);
        }
        f.outputs = { out, P };
        f.fused   = { const_cast<ggml_tensor *>(G), const_cast<ggml_tensor *>(P), const_cast<ggml_tensor *>(S) };
        if (L) f.fused.push_back(const_cast<ggml_tensor *>(L));
        f.name    = L ? "MD_CONVSTEP+SILU" : "MD_CONVSTEP";
        auto * kp = (struct htp_md_convstep_params *) f.kernel_params;
        kp->flags  = L ? HTP_MD_CONVSTEP_SILU : 0;
        kp->n_ch   = (uint32_t) nch;
        kp->d_conv = 4;
        nodes[k]   = std::move(f);
        drop[kG] = drop[kP] = drop[kS] = 1;
        if (L) drop[kO] = 1;
        return 0;
    }

    int delta_inplace(size_t k) {
        const ggml_tensor * N = nodes[k].node;
        const ggml_tensor * v = N->src[2];
        const ggml_tensor * s = N->src[5];
        if (!v || !s || v->ne[2] != 1 || v->ne[3] != 1 || ggml_get_op_params_i32(N, 0) != 1) return 14;
        const ggml_tensor * G = unview(s);
        if (!G || G->op != GGML_OP_GET_ROWS || G->type != GGML_TYPE_F32 || G->ne[1] != 1 || !single_chain(s, G) ||
            !ggml_is_contiguous(s)) return 15;
        const ggml_tensor * cache = G->src[0];
        const ggml_tensor * sidx  = G->src[1];
        if (!cache || !sidx || cache->type != GGML_TYPE_F32 || sidx->type != GGML_TYPE_I32 || !ggml_is_contiguous(cache) ||
            cache->ne[0] != ggml_nelements(s) || cache->nb[1] != s->nb[3] || !pos.count(G)) return 16;
        const size_t kG = pos.at(G);
        if (kG >= k || !untouched(kG, k, cache, { G })) return 17;
        if (nodes[k].inputs.size() > 6) return 18;
        nodes[k].inputs.resize(8, nullptr);
        nodes[k].inputs[6] = cache;
        nodes[k].inputs[7] = sidx;
        if (md_rs_shadow_fn) {   // Q35IDLE RSPP
            ggml_tensor * sh = md_rs_shadow_fn(cache);
            if (sh) nodes[k].inputs.push_back(sh);
        }
        nodes[k].name += "+IP";
        drop[kG] = 1;
        return 0;
    }


    // fuse the nodes `set` (all in nodes, not dropped) into f placed at the position of the last one; no node executed in
    // between may overwrite an input of f after the set first read it, nor touch an output of f (f reads its inputs and
    // writes its outputs later than the original nodes did)
    // inplace: (output, input) pairs where the output may share the memory of the input (the allocator made the last
    // element-wise op in place; f reads that input before it writes the output)
    int fuse_at_last(htp_opnode && f, std::initializer_list<const ggml_tensor *> set,
                     std::initializer_list<std::pair<const ggml_tensor *, const ggml_tensor *>> inplace = {},
                     std::initializer_list<const ggml_tensor *> late_ok = {}) {
        // late_ok: outputs that may share memory with any input in late_ok as well (the DSP op reads those inputs on the
        // thread that writes these outputs, before it writes them)
        auto in_late = [&](const ggml_tensor * t) { for (auto * x : late_ok) if (x == t) return true; return false; };
        auto same_as_input = [&](const ggml_tensor * o) {
            for (auto & p : inplace) {
                if (p.first == o && o->data == p.second->data && ggml_nbytes(o) == ggml_nbytes(p.second)) return true;
            }
            return false;
        };
        size_t k0 = SIZE_MAX, k1 = 0;
        for (auto * t : set) {
            if (!t || !pos.count(t) || drop[pos.at(t)]) return 50;
            k0 = std::min(k0, pos.at(t)); k1 = std::max(k1, pos.at(t));
        }
        // first original read of every input of f by a node of the set: from there on, nobody may overwrite it
        std::vector<size_t> rd(f.inputs.size(), SIZE_MAX);
        for (auto * t : set) {
            for (int s = 0; s < GGML_MAX_SRC; s++) {
                if (!t->src[s]) continue;
                for (size_t i = 0; i < f.inputs.size(); i++) {
                    if (t->src[s] == f.inputs[i] || overlap(t->src[s], f.inputs[i])) rd[i] = std::min(rd[i], pos.at(t));
                }
            }
        }
        for (size_t j = k0 + 1; j < k1; j++) {
            const htp_opnode & n = nodes[j];
            bool in_set = drop[j] != 0;
            for (auto * t : set) in_set = in_set || n.node == t;
            if (in_set) continue;
            for (auto * o : n.get_outputs()) {
                for (size_t i = 0; i < f.inputs.size(); i++) if (j > rd[i] && overlap(o, f.inputs[i])) return 51;
            }
            for (size_t oi = 0; oi < f.outputs.size(); oi++) {
                const ggml_tensor * o = f.outputs[oi];
                if (same_as_input(o)) continue;   // its memory is the input's: covered by the input check above
                if (o == nodes[k1].node) continue;  // written by the last node of the set: same time as before
                for (auto * i : n.get_inputs())  if (overlap(o, i)) return 520 + (int) oi;
                for (auto * x : n.get_outputs()) if (overlap(o, x)) {
                    if (opt_md_gdn & 8) GGML_LOG_INFO("ggml-hex: memdec-gdn output %s overlaps %s of %s\n", o->name, x->name, n.name.c_str());
                    return 530 + (int) oi;
                }
            }
        }
        for (auto * o : f.outputs) {
            for (auto * i : f.inputs) if (overlap(o, i) && !(same_as_input(o) && o->data == i->data) && !(in_late(o) && in_late(i))) return 54;
        }
        for (auto * t : set) drop[pos.at(t)] = 1;
        drop[k1] = 0;
        nodes[k1] = std::move(f);
        return 0;
    }

    static bool is_unary(const ggml_tensor * t, ggml_unary_op u) { return t && t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == u; }
    static bool f32c(const ggml_tensor * t) { return t && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t); }

    int gdn_prep(size_t k) {
        const ggml_tensor * N = nodes[k].node;
        if (!N->src[2] || N->src[2]->ne[2] != 1 || N->src[2]->ne[3] != 1) return 30;
        const ggml_tensor * qS = N->src[0], * kS = N->src[1];
        if (!qS || !kS || qS->op != GGML_OP_SCALE || kS->op != GGML_OP_SCALE || n_uses(qS) != 1 || n_uses(kS) != 1) return 31;
        const ggml_tensor * qR = qS->src[0], * kR = kS->src[0];
        if (!qR || !kR || qR->op != GGML_OP_RMS_NORM || kR->op != GGML_OP_RMS_NORM || n_uses(qR) != 1 || n_uses(kR) != 1) return 32;
        const ggml_tensor * qv = qR->src[0], * kv = kR->src[0];
        const int64_t S = qv->ne[0], H = qv->ne[1];
        if (qv->type != GGML_TYPE_F32 || kv->type != GGML_TYPE_F32 || kv->ne[0] != S || kv->ne[1] != H || qv->ne[2] != 1 || kv->ne[2] != 1 ||
            qv->nb[0] != 4 || kv->nb[0] != 4 || (S % 32) || S > 512 || H > 128 || !f32c(qS) || !f32c(kS) || qS->ne[1] != H) return 33;
        // Q35BIG: the gate / beta vectors have one value per v head (Hv = v->ne[1]); q / k have Hk = H rows (Qwen3.5-4B: Hk 16,
        // Hv 32; the GDN op broadcasts q / k heads). Before, Hv != Hk refused the fusion (reason 34).
        const int64_t Hv = N->src[2]->ne[1];
        if (Hv < H || Hv > 128 || (Hv % H)) return 39;
        const ggml_tensor * Mg = unview(N->src[3]);
        if (!Mg || Mg->op != GGML_OP_MUL || !single_chain(N->src[3], Mg) || !f32c(Mg) || ggml_nelements(Mg) != Hv) return 34;
        const ggml_tensor * SP = Mg->src[0], * av = Mg->src[1];
        if (!is_unary(SP, GGML_UNARY_OP_SOFTPLUS) || n_uses(SP) != 1 || !f32c(av) || ggml_nelements(av) != Hv || !f32c(SP)) return 35;
        const ggml_tensor * AD = SP->src[0];
        if (!AD || AD->op != GGML_OP_ADD || n_uses(AD) != 1 || !f32c(AD) || !f32c(AD->src[0]) || !f32c(AD->src[1]) ||
            ggml_nelements(AD->src[0]) != Hv || ggml_nelements(AD->src[1]) != Hv) return 36;
        const ggml_tensor * Sg = N->src[4];
        if (!is_unary(Sg, GGML_UNARY_OP_SIGMOID) || n_uses(Sg) != 1 || !f32c(Sg) || !f32c(Sg->src[0]) || ggml_nelements(Sg) != Hv) return 37;
        if ((qS->flags | kS->flags | Mg->flags | Sg->flags) & GGML_TENSOR_FLAG_OUTPUT) return 38;

        htp_opnode f(HTP_OP_MD_GDNPREP, const_cast<ggml_tensor *>(Sg));
        f.inputs  = { qv, kv, AD->src[0], AD->src[1], av, Sg->src[0] };
        f.outputs = { qS, kS, Mg, Sg };
        f.name    = "MD_GDNPREP";
        auto * kp = (struct htp_md_gdnprep_params *) f.kernel_params;
        memcpy(&kp->eps_q,   &qR->op_params[0], 4); memcpy(&kp->scale_q, &qS->op_params[0], 4); memcpy(&kp->bias_q, &qS->op_params[1], 4);
        memcpy(&kp->eps_k,   &kR->op_params[0], 4); memcpy(&kp->scale_k, &kS->op_params[0], 4); memcpy(&kp->bias_k, &kS->op_params[1], 4);
        return fuse_at_last(std::move(f), { qR, qS, kR, kS, AD, SP, Mg, Sg }, { { Sg, Sg->src[0] } },
                            { Mg, Sg, AD->src[0], AD->src[1], av, Sg->src[0] });
    }

    int gnorm(size_t k) {
        const ggml_tensor * Mf = nodes[k].node;   // MUL(rms_norm(o) * w, silu(z))
        if (!md_gdn_rmsmul || !f32c(Mf)) return 40;
        const ggml_tensor * Mw = Mf->src[0], * Lz = Mf->src[1];
        if (!Mw || Mw->op != GGML_OP_MUL || n_uses(Mw) != 1 || !is_unary(Lz, GGML_UNARY_OP_SILU) || n_uses(Lz) != 1) return 41;
        const ggml_tensor * RN = Mw->src[0], * w = Mw->src[1], * z = Lz->src[0];
        if (!RN || RN->op != GGML_OP_RMS_NORM || n_uses(RN) != 1 || !f32c(w) || w->ne[1] != 1 || !ggml_hexagon_tensor_is_fuseable(RN)) return 42;
        const ggml_tensor * o = RN->src[0];
        const int64_t S = o->ne[0], H = o->ne[1];
        if (o->type != GGML_TYPE_F32 || o->nb[0] != 4 || o->ne[2] != 1 || o->ne[3] != 1 || w->ne[0] != S || (S % 32) || S > 512 ||
            !z || z->type != GGML_TYPE_F32 || z->ne[0] != S || z->ne[1] != H || z->nb[0] != 4 || Mf->ne[0] != S || Mf->ne[1] != H ||
            !f32c(Mw) || !f32c(Lz) || Mw->ne[0] != S || Lz->ne[0] != S) return 43;
        htp_opnode f(HTP_OP_MD_GNORM, const_cast<ggml_tensor *>(Mf));
        f.inputs  = { o, w, z };
        f.outputs = { Mf };
        f.name    = "MD_GNORM";
        auto * kp = (struct htp_md_gnorm_params *) f.kernel_params;
        memcpy(&kp->eps, &RN->op_params[0], 4);
        return fuse_at_last(std::move(f), { RN, Mw, Lz, Mf });
    }

    int att_qnorm(size_t k) {   // MUL(RMS_NORM(x strided), w) with w a broadcast row
        const ggml_tensor * M = nodes[k].node;
        const ggml_tensor * RN = M->src[0], * w = M->src[1];
        if (!RN || RN->op != GGML_OP_RMS_NORM || n_uses(RN) != 1 || (RN->flags & GGML_TENSOR_FLAG_OUTPUT) || !f32c(w) || !f32c(M)) return 60;
        const ggml_tensor * x = RN->src[0];
        const int64_t S = x->ne[0], R = x->ne[1];
        if (x->type != GGML_TYPE_F32 || x->nb[0] != 4 || x->ne[2] != 1 || x->ne[3] != 1 || w->ne[0] != S || ggml_nelements(w) != S ||
            M->ne[0] != S || M->ne[1] != R || (S % 32) || S > 512 || !f32c(RN)) return 61;
        if (md_gdn_rmsmul && ggml_is_contiguous(x)) return 62;   // the stock RMS_NORM+MUL fusion applies (other numerics)
        htp_opnode f(HTP_OP_MD_ROWNORM, const_cast<ggml_tensor *>(M));
        f.inputs  = { x, w };
        f.outputs = { M };
        f.name    = "MD_ROWNORM";
        auto * kp = (struct htp_md_rownorm_params *) f.kernel_params;
        memcpy(&kp->eps, &RN->op_params[0], 4);
        return fuse_at_last(std::move(f), { RN, M });
    }

    int att_gate(size_t k) {   // MUL(a, SIGMOID(CONT(g strided)))
        const ggml_tensor * M = nodes[k].node;
        const ggml_tensor * a = M->src[0], * Sg = M->src[1];
        if (!is_unary(Sg, GGML_UNARY_OP_SIGMOID) || n_uses(Sg) != 1 || !f32c(Sg) || !f32c(a) || !f32c(M)) return 70;
        const ggml_tensor * CT = Sg->src[0];
        if (!CT || CT->op != GGML_OP_CONT || n_uses(CT) != 1 || !f32c(CT)) return 71;
        const ggml_tensor * g = CT->src[0];
        const int64_t S = g->ne[0], R = g->ne[1];
        if (g->type != GGML_TYPE_F32 || g->nb[0] != 4 || g->ne[2] != 1 || g->ne[3] != 1 || (S % 32) || S > 512 ||
            ggml_nelements(a) != S * R || ggml_nelements(M) != S * R || ggml_nelements(Sg) != S * R) return 72;
        if ((CT->flags | Sg->flags) & GGML_TENSOR_FLAG_OUTPUT) return 73;
        htp_opnode f(HTP_OP_MD_GATEMUL, const_cast<ggml_tensor *>(M));
        f.inputs  = { a, g };
        f.outputs = { M };
        f.name    = "MD_GATEMUL";
        auto * kp = (struct htp_md_gatemul_params *) f.kernel_params;
        kp->S = (uint32_t) S; kp->R = (uint32_t) R;
        kp->nb_a = (uint32_t) (S * 4); kp->nb_g = (uint32_t) g->nb[1]; kp->nb_o = (uint32_t) (S * 4);
        return fuse_at_last(std::move(f), { CT, Sg, M });
    }

    // (bit 256): move the later MUL_MATs on the activation of nodes[k] right behind it (at most 3, within 48 nodes).
    // A moved node B (original position kB) now runs at k + 1 + i: nothing in (k, kB) may write its activation or weight, nor read
    // or write the memory of its output (B writes it earlier than before).
    int gemv_gather(size_t k) {
        const ggml_tensor * A = nodes[k].node;
        if (!A || nodes[k].opcode != HTP_OP_MUL_MAT || !is_mergeable_mul_mat(A)) return 80;
        std::vector<size_t> mv;
        // Q35BIG: the window counts the live nodes only (48); dropped nodes of earlier fusions no longer use it up (Qwen3.5-4B:
        // the z GEMV sat more than 48 raw nodes behind attn_qkv and stayed after the GDN op)
        size_t live = 0;
        for (size_t j = k + 1; j < nodes.size() && live < 48 && mv.size() < 3; j++) {
            if (drop[j]) continue;
            live++;
            if (nodes[j].opcode != HTP_OP_MUL_MAT) continue;
            const ggml_tensor * B = nodes[j].node;
            if (!B || !is_mergeable_mul_mat_pair(A, B) || (B->flags & GGML_TENSOR_FLAG_OUTPUT)) continue;
            {   // (GGML_HEXAGON_MDASPLIT bits 0-1): the q projection was moved after the k path on purpose (graph_optimize): do not gather it back
                static const int asplit = [] { const char * v = getenv("GGML_HEXAGON_MDASPLIT"); return v ? atoi(v) : 0; }();
                if ((asplit & 3) && B->src[0] && strstr(B->src[0]->name, "attn_q.weight")) continue;
                if ((asplit & 4) && B->src[0] && (strstr(B->src[0]->name, "attn_gate.weight") || strstr(B->src[0]->name, "attn_qgate.wrows"))) continue;
            }
            bool ok = true;
            for (size_t i = k + 1; i < j && ok; i++) {
                if (drop[i]) continue;
                bool moved = false;
                for (size_t m : mv) moved = moved || m == i;
                if (moved) continue;
                const htp_opnode & n = nodes[i];
                for (auto * o : n.get_outputs()) ok = ok && !overlap(o, B->src[1]) && !overlap(o, B->src[0]) && !overlap(o, B);
                for (auto * x : n.get_inputs())  ok = ok && !overlap(x, B);
                if (!ok && (opt_md_gdn & 8)) GGML_LOG_INFO("ggml-hex: memdec-gdn gemv gather at node %zu: %s blocked by node %zu %s\n", k, B->name, i, n.name.c_str());
            }
            if (!ok) continue;
            mv.push_back(j);
        }
        if (mv.empty()) return 81;
        if (mv.size() == 1 && mv[0] == k + 1) return 82;   // already adjacent
        // Q35KV: reorder only (k, last moved] (same order as a full rebuild: the moved nodes right behind k, then the others of
        // the range in their order); the nodes outside the range keep their positions (a full rebuild per gather cost ~2 ms per
        // first conversion of the decode graph)
        const size_t last = mv.back();
        std::vector<htp_opnode> seg; std::vector<char> sd;
        seg.reserve(last - k); sd.reserve(last - k);
        for (size_t m : mv) { seg.push_back(std::move(nodes[m])); sd.push_back(0); }
        size_t mi = 0;
        for (size_t i = k + 1; i <= last; i++) {
            if (mi < mv.size() && mv[mi] == i) { mi++; continue; }
            seg.push_back(std::move(nodes[i])); sd.push_back(drop[i]);
        }
        for (size_t i = 0; i < seg.size(); i++) {
            nodes[k + 1 + i] = std::move(seg[i]); drop[k + 1 + i] = sd[i];
            pos[nodes[k + 1 + i].node] = k + 1 + i;
        }
        return 0;
    }

    void run() {
        for (size_t k = 0; k < nodes.size(); k++) {
            if ((opt_md_gdn & 1) && nodes[k].opcode == HTP_OP_CONCAT) {
                const int r = conv_step(k);
                if (opt_md_gdn & 8) GGML_LOG_INFO("ggml-hex: memdec-gdn conv step at node %zu: %s (%d)\n", k, r ? "not fused" : "fused", r);
            }
        }
        for (size_t k = 0; k < nodes.size(); k++) {
            if ((opt_md_gdn & 16) && !drop[k] && nodes[k].opcode == HTP_OP_GATED_DELTA_NET && nodes[k].node->src[2] &&
                nodes[k].node->src[2]->ne[2] == 1) {
                auto * kp = (struct htp_gdn_kernel_params *) nodes[k].kernel_params;
                const char * e = getenv("GGML_HEXAGON_MDGDN_NS");
                if (kp->kernel_type == HTP_GDN_KERNEL_HVX_RECURRENT) kp->n_heads_batch = (uint16_t) (e ? atoi(e) : 4);
            }
            if ((opt_md_gdn & 4) && !drop[k] && nodes[k].opcode == HTP_OP_GATED_DELTA_NET) {
                const int r = delta_inplace(k);
                if (opt_md_gdn & 8) GGML_LOG_INFO("ggml-hex: memdec-gdn delta state at node %zu: %s (%d)\n", k, r ? "copied" : "in place", r);
            }
        }
        for (size_t k = 0; k < nodes.size(); k++) {
            if ((opt_md_gdn & 32) && !drop[k] && nodes[k].opcode == HTP_OP_GATED_DELTA_NET) {
                const int r = gdn_prep(k);
                if (opt_md_gdn & 8) GGML_LOG_INFO("ggml-hex: memdec-gdn prep at node %zu: %s (%d)\n", k, r ? "not fused" : "fused", r);
            }
        }
        for (size_t k = 0; k < nodes.size(); k++) {
            if ((opt_md_gdn & 64) && !drop[k] && nodes[k].opcode == HTP_OP_MUL && nodes[k].node->src[1] &&
                is_unary(nodes[k].node->src[1], GGML_UNARY_OP_SILU) && nodes[k].node->src[1]->ne[1] > 1) {
                const int r = gnorm(k);
                if (opt_md_gdn & 8) GGML_LOG_INFO("ggml-hex: memdec-gdn gated norm at node %zu: %s (%d)\n", k, r ? "not fused" : "fused", r);
            }
        }
        for (size_t k = 0; k < nodes.size(); k++) {
            if (!(opt_md_gdn & 128) || drop[k] || nodes[k].opcode != HTP_OP_MUL || !nodes[k].node->src[0] || !nodes[k].node->src[1]) continue;
            const ggml_tensor * M = nodes[k].node;
            int r = -1;
            if (M->src[0]->op == GGML_OP_RMS_NORM && M->src[1]->ne[1] == 1) r = att_qnorm(k);
            else if (is_unary(M->src[1], GGML_UNARY_OP_SIGMOID) && M->src[1]->src[0] && M->src[1]->src[0]->op == GGML_OP_CONT) r = att_gate(k);
            if (r >= 0 && (opt_md_gdn & 8)) GGML_LOG_INFO("ggml-hex: memdec-gdn attention row op at node %zu: %s (%d)\n", k, r ? "not fused" : "fused", r);
        }
        for (size_t k = 0; k < nodes.size(); k++) {
            if (!(opt_md_gdn & 256) || drop[k] || nodes[k].opcode != HTP_OP_MUL_MAT) continue;
            const int r = gemv_gather(k);
            if ((opt_md_gdn & 8) && r != 80 && r != 81) GGML_LOG_INFO("ggml-hex: memdec-gdn gemv gather at node %zu: %s (%d)\n", k, r ? "kept" : "moved", r);
        }
        size_t w = 0;
        for (size_t k = 0; k < nodes.size(); k++) {
            if (drop[k]) continue;
            if (w != k) nodes[w] = std::move(nodes[k]);
            w++;
        }
        nodes.resize(w);
    }
};

} // namespace md_gdn

static void md_gdn_pass(std::vector<htp_opnode> & nodes, const ggml_cgraph * graph) {
    if (!opt_md_gdn) return;
    md_gdn::pass p(nodes, graph);
    p.run();
}

