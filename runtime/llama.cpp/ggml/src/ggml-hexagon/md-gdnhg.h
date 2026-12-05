// memdec GDNHG (,; -approved option (c) "head-group GDN split"): GGML_HEXAGON_MDGDNHG=G (2 or 4; unset / 0 = off).
// Host-side rewrite of the decode node list of every Qwen3.5 gated-delta-net layer, run right after md_gdn_pass (needs its rewrites:
// MDGDN bits 1 conv step, 4 in-place state, 32 prep; the state CPY is fused here). The v heads are cut into G groups of Hg = Hv / G
// heads; group g runs as its own slice of the projection, conv step and delta-net op, and the groups are interleaved:
//   qkv_0 [+ z_0] (+ alpha, beta) -> conv_0 -> prep -> GDN_0 -> qkv_1 [+ z_1] -> conv_1 -> GDN_1 -> ... -> (gated norm, ssm_out unchanged)
// so that the GEMV slices of the later groups run (and drain the weight stream) between the slow state updates.
//  * channel / row ranges: the conv channels (= attn_qkv rows) are [q (nk heads) | k (nk heads) | v (Hv heads)]; the delta-net kernel
//    maps v head h to q / k head h % nk. Group 0 = all of q and k + the v channels of heads [0, Hg) (the l2-norm prep op needs all
//    q / k, it stays whole and runs after conv_0); group g >= 1 = the v channels of heads [g Hg, (g+1) Hg). z rows = v heads.
//  * every slice is a view (dummy ggml_tensor owned by its node) of the original tensors: weight row ranges (tile-rows of 32),
//    activation / conv cache / state cache channel or head ranges. The kernels are the existing ones on smaller shapes: the same
//    per-row / per-head arithmetic (GEMV rows, conv channels and delta-net heads are independent), so the outputs are those of the
//    unsplit ops, except that the attention RMS norm is no longer folded into the first GEMV (its output has readers in every
//    group): it runs as its own RMS_NORM_MUL op (stock numerics of that op).
//  * dataflow: graph allocation happened in the original order, so the rewrite checks every pair of ops whose order changed
//    (memory ranges of the slices; read/write, write/read, write/write) and leaves the layer unsplit on any overlap.
// The DSP side needs one change: md_pf_plan_gdn's "nothing before the op writes into the state cache" test is exact for a
// head-range view (strided rows) instead of the byte span (memdec.c).
#pragma once

static int opt_md_gdnhg = -1;   // GGML_HEXAGON_MDGDNHG

namespace md_gdnhg {

static inline bool span_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) return false;
    const uintptr_t a0 = (uintptr_t) a->data, a1 = a0 + ggml_nbytes(a);
    const uintptr_t b0 = (uintptr_t) b->data, b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

// a's writes vs b's reads / writes, a's reads vs b's writes
static bool conflict(const htp_opnode & a, const htp_opnode & b) {
    for (auto * o : a.get_outputs()) {
        for (auto * t : b.get_inputs())  if (span_overlap(o, t)) return true;
        for (auto * t : b.get_outputs()) if (span_overlap(o, t)) return true;
    }
    for (auto * i : a.get_inputs()) {
        for (auto * t : b.get_outputs()) if (span_overlap(i, t)) return true;
    }
    return false;
}

// view of base at byte offset off with new extents (strides kept), owned by n
static ggml_tensor * view(htp_opnode & n, const ggml_tensor * base, size_t off, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
    ggml_tensor * t = n.add_dummy(*base);
    t->data = (char *) base->data + off;
    t->ne[0] = ne0; t->ne[1] = ne1; t->ne[2] = ne2; t->ne[3] = ne3;
    if (base->view_src) { t->view_offs = base->view_offs + off; }
    else if (off) { t->view_src = const_cast<ggml_tensor *>(base); t->view_offs = off; }
    return t;
}

// rows [r0, r0 + nr) of the GEMV M (weight rows = output elements)
static bool gemv_rows(ggml_hexagon_session * sess, const htp_opnode & orig, int64_t r0, int64_t nr, htp_opnode & out) {
    const ggml_tensor * M = orig.node;
    const ggml_tensor * W = M->src[0], * X = M->src[1];
    if (!W || !X || M->type != GGML_TYPE_F32 || M->nb[0] != 4 || M->ne[1] != 1 || M->ne[2] != 1 || M->ne[3] != 1 ||
        W->ne[2] != 1 || W->ne[3] != 1 || (r0 % 32) || (nr % 32) || r0 + nr > W->ne[1] || !W->extra) return false;
    const auto * we = (const ggml_hexagon_tensor_extra *) W->extra;
    const bool rep = (we->flags & GGML_HEXAGON_TENSOR_REPACK) != 0;
    const size_t rb = rep ? ggml_hexagon_tiled_row_size(W->type, hex_round_up(W->ne[0], 32)) : W->nb[1];
    out = htp_opnode(HTP_OP_MUL_MAT, nullptr);
    ggml_tensor * Wv = view(out, W, (size_t) r0 * rb, W->ne[0], nr, 1, 1);
    ggml_tensor * Mv = view(out, M, (size_t) r0 * 4, nr, 1, 1, 1);
    Mv->src[0] = Wv;
    out.init(Mv);
    ggml_hexagon_precompute_matmul_params(sess, Wv, X, Mv, (struct htp_mm_kernel_params *) out.kernel_params);
    return true;
}

struct layer {
    size_t kQ = SIZE_MAX, kZ = SIZE_MAX, kC = SIZE_MAX, kR = SIZE_MAX, kD = SIZE_MAX, kP = SIZE_MAX;
};

static int split_layer(ggml_hexagon_session * sess, std::vector<htp_opnode> & nodes, size_t kD, int G, std::vector<htp_opnode> & seq,
                       std::vector<size_t> & rank, size_t & k_first, size_t & k_last) {
    const htp_opnode & D = nodes[kD];
    if (D.inputs.size() < 8 || D.outputs.size() != 1 || kD + 1 >= nodes.size()) return 1;
    const ggml_tensor * q = D.inputs[0], * k = D.inputs[1], * v = D.inputs[2], * g = D.inputs[3], * b = D.inputs[4], * s = D.inputs[5];
    const ggml_tensor * cache = D.inputs[6], * sidx = D.inputs[7], * sh = D.inputs.size() > 8 ? D.inputs[8] : nullptr;
    const ggml_tensor * N = D.outputs[0];
    if (!q || !k || !v || !g || !b || !s || !cache || !sidx) return 2;
    const int64_t Sv = v->ne[0], Hv = v->ne[1], Sk = q->ne[0], nk = q->ne[1];
    if (v->ne[2] != 1 || v->ne[3] != 1 || k->ne[1] != nk || k->ne[0] != Sk || Hv % G || nk <= 0) return 3;
    const int64_t Hg = Hv / G;
    if (!(Hg % nk == 0 || nk % Hg == 0) || (Hg * Sv) % 32) return 4;
    if (v->nb[1] != (size_t) Sv * 4 || q->nb[1] != (size_t) Sk * 4 || k->nb[1] != (size_t) Sk * 4 || g->ne[0] != 1 || b->ne[0] != 1 ||
        g->ne[1] != Hv || b->ne[1] != Hv || s->ne[0] != Sv || s->ne[1] != Sv || s->ne[2] != Hv || s->ne[3] != 1 ||
        cache->ne[0] != Sv * Sv * Hv || N->ne[0] != Sv * Hv || N->type != GGML_TYPE_F32) return 5;
    // the state CPY right behind (stock GATED_DELTA_NET+CPY fusion pattern, see try_fuse_gdn_cpy)
    const size_t kP = kD + 1;
    const htp_opnode & P = nodes[kP];
    if (P.opcode != HTP_OP_CPY || !P.node) return 6;
    const ggml_tensor * cs = P.src0(), * cd = P.dst();
    const size_t tail = (size_t) Sv * Hv * sizeof(float);
    if (!cs || !cd || cs->op != GGML_OP_VIEW || (cs->view_src != N && (!cs->view_src || cs->view_src->data != N->data)) || cs->view_offs != tail ||
        !ggml_is_contiguous(cs) || cd->type != GGML_TYPE_F32 || cd->ne[0] != Sv * Sv * Hv || cd->ne[1] != 1 || cd->nb[0] != 4 || !cd->data) return 7;
    // prep (producer of q) and conv step (producer of v), qkv GEMV (writer of the conv input), z GEMV (optional)
    layer L; L.kD = kD; L.kP = kP;
    for (size_t j = kD; j-- > 0 && j + 200 > kD;) {
        const htp_opnode & n = nodes[j];
        if (n.opcode == HTP_OP_GATED_DELTA_NET) break;
        if (L.kR == SIZE_MAX && n.opcode == HTP_OP_MD_GDNPREP && n.outputs.size() == 4 && n.outputs[0] == q && n.outputs[1] == k) L.kR = j;
        else if (L.kC == SIZE_MAX && n.opcode == HTP_OP_MD_CONVSTEP && n.outputs.size() == 2 && n.outputs[0] && (const char *) v->data >= (const char *) n.outputs[0]->data &&
                 (const char *) v->data < (const char *) n.outputs[0]->data + ggml_nbytes(n.outputs[0])) L.kC = j;
    }
    if (L.kR == SIZE_MAX || L.kC == SIZE_MAX || !(L.kC < L.kR)) return 8;
    const htp_opnode & C = nodes[L.kC];
    const auto * ckp = (const struct htp_md_convstep_params *) C.kernel_params;
    const int64_t nch = ckp->n_ch;
    if (C.inputs.size() < 4 || nch != 2 * nk * Sk + Hv * Sv) return 9;
    const ggml_tensor * ccache = C.inputs[0], * csidx = C.inputs[1], * x = C.inputs[2], * cw = C.inputs[3];
    const ggml_tensor * csh = C.inputs.size() > 4 ? C.inputs[4] : nullptr;
    const ggml_tensor * cout = C.outputs[0], * cst = C.outputs[1];
    if (!ccache || !csidx || !x || !cw || !cout || !cst || x->nb[1] != 4 || x->ne[1] != nch || cw->ne[0] != 4 || cw->ne[1] != nch ||
        cout->ne[0] != nch || ccache->ne[0] != 3 * nch || cst->ne[0] != 3 * nch) return 10;
    // conv output layout: q at 0, k at nk Sk, v at 2 nk Sk (the prep reads q / k there, the GDN op reads v there)
    const htp_opnode & R = nodes[L.kR];
    if (R.inputs.size() < 2 || !R.inputs[0] || !R.inputs[1] || (const char *) R.inputs[0]->data != (const char *) cout->data ||
        (const char *) R.inputs[1]->data != (const char *) cout->data + nk * Sk * 4 || (const char *) v->data != (const char *) cout->data + 2 * nk * Sk * 4) return 11;
    for (size_t j = L.kC; j-- > 0 && j + 200 > L.kC;) {
        const htp_opnode & n = nodes[j];
        if (n.opcode == HTP_OP_GATED_DELTA_NET) break;
        if (n.opcode == HTP_OP_MUL_MAT && n.node && n.node->data == x->data && ggml_nelements(n.node) == nch) { L.kQ = j; break; }
    }
    if (L.kQ == SIZE_MAX) return 12;
    const ggml_tensor * X = nodes[L.kQ].node->src[1];
    static const bool noz = getenv("GGML_HEXAGON_MDGDNHG_NOZ") != nullptr;   // leave z whole and in place (diagnostic, default off)
    for (size_t j = L.kQ + 1; j < kD && !noz; j++) {
        const htp_opnode & n = nodes[j];
        if (n.opcode == HTP_OP_MUL_MAT && n.node && n.node->src[0] && n.node->src[1] == X && strstr(n.node->src[0]->name, "attn_gate.weight") &&
            ggml_nelements(n.node) == Hv * Sv) { L.kZ = j; break; }
    }

    // build the new sequence of [kQ, kP]
    const int64_t C0 = 2 * nk * Sk + Hg * Sv;   // channels of group 0
    auto ch0 = [&](int gi) -> int64_t { return gi == 0 ? 0 : C0 + (int64_t) (gi - 1) * Hg * Sv; };
    auto chn = [&](int gi) -> int64_t { return gi == 0 ? C0 : Hg * Sv; };
    std::vector<htp_opnode> qkv(G), z(G), conv(G), gdn(G);
    for (int gi = 0; gi < G; gi++) {
        if (!gemv_rows(sess, nodes[L.kQ], ch0(gi), chn(gi), qkv[gi])) return 13;
        if (L.kZ != SIZE_MAX && !gemv_rows(sess, nodes[L.kZ], (int64_t) gi * Hg * Sv, Hg * Sv, z[gi])) return 14;
        // conv step on channels [c0, c0 + cn)
        {
            const int64_t c0 = ch0(gi), cn = chn(gi);
            htp_opnode f = C;
            f.node = f.add_dummy(*C.node);
            f.inputs[0] = view(f, ccache, (size_t) c0 * 12, 3 * cn, ccache->ne[1], ccache->ne[2], ccache->ne[3]);
            f.inputs[2] = view(f, x, (size_t) c0 * 4, x->ne[0], cn, x->ne[2], x->ne[3]);
            f.inputs[3] = view(f, cw, (size_t) c0 * 16, 4, cn, cw->ne[2], cw->ne[3]);
            if (csh) f.inputs[4] = view(f, csh, (size_t) c0 * 12, 3 * cn, csh->ne[1], csh->ne[2], csh->ne[3]);
            f.outputs[0] = view(f, cout, (size_t) c0 * 4, cn, cout->ne[1], cout->ne[2], cout->ne[3]);
            f.outputs[1] = view(f, cst, (size_t) c0 * 12, 3 * cn, cst->ne[1], cst->ne[2], cst->ne[3]);
            ((struct htp_md_convstep_params *) f.kernel_params)->n_ch = (uint32_t) cn;
            f.name += "+HG";
            conv[gi] = std::move(f);
        }
        // delta-net op on v heads [h0, h0 + Hg)
        {
            const int64_t h0 = (int64_t) gi * Hg, nq = std::min(Hg, nk), hq = h0 % nk;
            htp_opnode f = D;
            ggml_tensor * Nd = f.add_dummy(*D.node);
            f.node = Nd;
            f.inputs[0] = view(f, q, (size_t) hq * q->nb[1], Sk, nq, 1, 1);
            f.inputs[1] = view(f, k, (size_t) hq * k->nb[1], Sk, nq, 1, 1);
            f.inputs[2] = view(f, v, (size_t) h0 * v->nb[1], Sv, Hg, 1, 1);
            f.inputs[3] = view(f, g, (size_t) h0 * g->nb[1], 1, Hg, g->ne[2], g->ne[3]);
            f.inputs[4] = view(f, b, (size_t) h0 * b->nb[1], 1, Hg, b->ne[2], b->ne[3]);
            f.inputs[5] = view(f, s, (size_t) h0 * s->nb[2], Sv, Sv, Hg, 1);
            f.inputs[6] = view(f, cache, (size_t) h0 * Sv * Sv * 4, Sv * Sv * Hg, cache->ne[1], cache->ne[2], cache->ne[3]);
            if (sh) f.inputs[8] = view(f, sh, (size_t) h0 * Sv * Sv * 4, Sv * Sv * Hg, sh->ne[1], sh->ne[2], sh->ne[3]);
            ggml_tensor * Nv = view(f, N, (size_t) h0 * Sv * 4, Sv * Hg, N->ne[1], N->ne[2], N->ne[3]);
            f.outputs = { Nv, view(f, cd, (size_t) h0 * Sv * Sv * 4, Sv * Sv * Hg, cd->ne[1], cd->ne[2], cd->ne[3]) };
            for (int i = 0; i < 6; i++) Nd->src[i] = const_cast<ggml_tensor *>(f.inputs[i]);
            Nd->data = Nv->data; Nd->ne[0] = Nv->ne[0];
            auto * kp = (struct htp_gdn_kernel_params *) f.kernel_params;
            const auto * kp0 = (const struct htp_gdn_kernel_params *) D.kernel_params;
            const uint16_t ns0 = kp0->n_heads_batch;
            ggml_hexagon_precompute_gated_delta_net_params(sess, Nd, kp);
            if (kp->kernel_type == HTP_GDN_KERNEL_HVX_RECURRENT && kp0->kernel_type == HTP_GDN_KERNEL_HVX_RECURRENT) kp->n_heads_batch = ns0;   // MDGDN bit 16 (row split)
            f.name += "+CPY+HG";
            gdn[gi] = std::move(f);
        }
    }
    // new order; rank = the position of the original op
    k_first = L.kQ; k_last = kP;
    seq.clear(); rank.clear();
    auto push = [&](const htp_opnode & n, size_t r) { seq.push_back(n); rank.push_back(r); };
    for (size_t j = L.kQ; j <= kD; j++) {
        if (j == L.kQ) { push(qkv[0], j); if (L.kZ != SIZE_MAX) push(z[0], L.kZ); continue; }
        if (j == L.kZ) continue;
        if (j == L.kC) { push(conv[0], j); continue; }
        if (j == kD)   { push(gdn[0], j); continue; }
        push(nodes[j], j);
    }
    for (int gi = 1; gi < G; gi++) {
        push(qkv[gi], L.kQ);
        if (L.kZ != SIZE_MAX) push(z[gi], L.kZ);
        push(conv[gi], L.kC);
        push(gdn[gi], kD);
    }
    // dataflow check of every pair whose order changed
    for (size_t i = 0; i < seq.size(); i++) {
        for (size_t j = i + 1; j < seq.size(); j++) {
            if (rank[i] > rank[j] && conflict(seq[i], seq[j])) {
                static int nc = 0;
                if (nc++ < 4) GGML_LOG_INFO("ggml-hex: memdec-gdnhg conflict %s (orig %zu) before %s (orig %zu)\n", seq[i].name.c_str(), rank[i], seq[j].name.c_str(), rank[j]);
                return 20;
            }
        }
    }
    // the attention norm output now has readers in every group: never fold it into the first GEMV (md_fuse_pass)
    if (X && X->extra) ((ggml_hexagon_tensor_extra *) X->extra)->md_uses = 0xffffffffu;
    return 0;
}

} // namespace md_gdnhg

static void md_gdnhg_pass(ggml_hexagon_session * sess, std::vector<htp_opnode> & nodes) {
    if (opt_md_gdnhg < 0) { const char * e = getenv("GGML_HEXAGON_MDGDNHG"); opt_md_gdnhg = e ? atoi(e) : 0; }
    const int G = opt_md_gdnhg;
    if (G < 2 || G > 8) return;
    std::vector<htp_opnode> out;
    out.reserve(nodes.size() + 64);
    int n_gdn = 0, n_split = 0, first_fail = 0;
    size_t k = 0;
    std::vector<htp_opnode> seq; std::vector<size_t> rank;
    // pass 1: find the layers; nodes are consumed in order
    std::vector<std::pair<size_t, size_t>> spans;   // [k_first, k_last] of split layers
    std::vector<std::vector<htp_opnode>> seqs;
    for (size_t j = 0; j < nodes.size(); j++) {
        if (nodes[j].opcode != HTP_OP_GATED_DELTA_NET || !nodes[j].node || !nodes[j].node->src[2] || nodes[j].node->src[2]->ne[2] != 1) continue;
        n_gdn++;
        size_t a = 0, b = 0;
        const int r = md_gdnhg::split_layer(sess, nodes, j, G, seq, rank, a, b);
        if ((opt_md_gdn & 8) || getenv("GGML_HEXAGON_MDGDNHG_LOG")) GGML_LOG_INFO("ggml-hex: memdec-gdnhg layer at node %zu: %s (%d)\n", j, r ? "not split" : "split", r);
        static int dumped = 0;
        if (r && !dumped++) {   // the node window of the first layer left unsplit (diagnostic, once per process)
            for (size_t w = j >= 14 ? j - 14 : 0; w < nodes.size() && w <= j + 2; w++)
                GGML_LOG_INFO("ggml-hex: memdec-gdnhg   node %zu op %d %s in %zu out %zu\n", w, (int) nodes[w].opcode, nodes[w].name.c_str(), nodes[w].inputs.size(), nodes[w].outputs.size());
        }
        if (r) { if (!first_fail) first_fail = r; continue; }
        if (!spans.empty() && a <= spans.back().second) { if (!first_fail) first_fail = 30; continue; }
        spans.emplace_back(a, b);
        seqs.push_back(std::move(seq));
        seq.clear();
        n_split++;
    }
    if (!n_split) {
        static int logged0 = 0;
        if (n_gdn && logged0++ < 2) GGML_LOG_INFO("ggml-hex: memdec-gdnhg: G=%d, no GDN layer split (%d decode GDN ops, first reason %d)\n", G, n_gdn, first_fail);
        return;
    }
    size_t si = 0;
    for (k = 0; k < nodes.size(); k++) {
        if (si < spans.size() && k == spans[si].first) {
            for (auto & n : seqs[si]) out.push_back(std::move(n));
            k = spans[si].second;
            si++;
            continue;
        }
        out.push_back(std::move(nodes[k]));
    }
    nodes = std::move(out);
    static int logged = 0;
    if (logged++ < 2) GGML_LOG_INFO("ggml-hex: memdec-gdnhg: G=%d, %d of %d decode GDN layers split into head groups (first reason %d)\n", G, n_split, n_gdn, first_fail);
}
