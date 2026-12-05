// table-side bind checks of the Qwen3.5 step tables (md-q35-bindchk.h). Plain C over struct md_qtab only: the DSP and the host build compile this same file.
#include "md-q35-bindchk.h"

static uint32_t popc(uint32_t x) { uint32_t n = 0; while (x) { n += x & 1u; x >>= 1; } return n; }

uint32_t md_qtab_check(const struct md_qtab * T, uint32_t nw, uint32_t * at) {
    *at = 0;
    const uint8_t * mk = T->main_mk;
    // 30: static-row gops: consumer = the op, the next one, or (fuse attf_arena) idx + 3 (k_norm) / idx + 5 (Qwen3 q_norm) at an ATTF dispatch; their items are static rows
    for (uint32_t g = 0; g < T->n_gops; g++) {
        const uint32_t * G = T->gops[g];
        if (G[0] != MQ_GOP_STAT) continue;
        if (!(T->sd & 1u) || !mk || G[1] >= T->n_ops) { *at = g; return 30; }
        const int ok = G[4] == G[1] || G[4] == G[1] + 1 || ((T->opt & 8u) && (G[4] == G[1] + 3 || G[4] == G[1] + 5) && G[4] < T->n_ops && (mk[G[4]] & MQ_MK_ATTF));   // + 5: Qwen3's folded q_norm (before rope_q) read by the ATTF dispatch
        if (!ok) { *at = g | 0x40000u; return 30; }
        for (uint32_t j = 0; j < G[3]; j++) if (G[2] + j >= T->n_items || T->item_kind[G[2] + j] != MQ_ITEM_ST) { *at = g | 0x10000u; return 30; }
    }
    // 32: absorbed ops (fuse gdnprep / gnorm) next to the GDN op that declares them; with the ATTF groups they are every MK_ABS op of main_mk
    uint32_t nabs = 0, nmk = 0, nattf = 0;
    for (uint32_t i = 0; mk && i < T->n_ops; i++) { if (mk[i] & MQ_MK_ABS) nmk++; if (mk[i] & MQ_MK_ATTF) nattf++; }
    for (uint32_t g = 0; g < T->n_gops; g++) {
        const uint32_t * G = T->gops[g];
        if (G[0] != MQ_GOP_GDN || !G[4]) continue;
        const uint32_t m = G[4], gi = G[1];
        if ((m & ~3u) || ((m & 1u) && !(T->opt & 1u)) || ((m & 2u) && !(T->opt & 2u)) || !(T->sd & 1u) || !mk) { *at = g; return 32; }
        if ((m & 1u) && (gi == 0 || T->op_cls[gi - 1] != MQC_GDNPREP || !(mk[gi - 1] & MQ_MK_ABS))) { *at = g | 0x10000u; return 32; }
        if ((m & 2u) && (gi + 1 >= T->n_ops || T->op_cls[gi + 1] != MQC_GNORM || !(mk[gi + 1] & MQ_MK_ABS))) { *at = g | 0x40000u; return 32; }
        nabs += popc(m);
    }
    if (nabs + 4u * nattf != nmk) { *at = nabs | nmk << 16 | 0x80000000u; return 32; }
    // 95 (table side): an ATTF dispatch at SET_ROWS V after rope q, k_norm, rope k, SET_ROWS K (all MK_ABS), only in an attf_arena table
    for (uint32_t i = 0; mk && i < T->n_ops; i++) {
        if (!(mk[i] & MQ_MK_ATTF)) continue;
        static const uint8_t want[5] = { MQC_ROPE, MQC_QK_NORM, MQC_ROPE, MQC_SET_ROWS, MQC_SET_ROWS };
        if (!(T->opt & 8u) || i < 4) { *at = i; return 95; }
        for (uint32_t j = 0; j < 5; j++) if (T->op_cls[i - 4 + j] != want[j] || (j < 4 && !(mk[i - 4 + j] & MQ_MK_ABS))) { *at = i | 0x10000u; return 95; }
    }
    // 33 (table side): persistent conv windows (qwen35.conv_wb agent)
    if (T->opt & 4u) { if (!T->cwb || 2u * nw * T->cw > T->cwb || (T->cw & 127u)) { *at = T->cwb; return 33; } }
    else if (T->cwb) { *at = 0x80000000u | T->cwb; return 33; }
    // 34 (table side): GDN record double buffer behind the ring; every other item inside the ring
    if (((T->opt & 16u) != 0) != (T->grb != 0)) { *at = T->grb; return 34; }
    for (uint32_t k = 0; k < T->n_items; k++) {
        const uint32_t o = T->item_off[k], u = (T->item_bytes[k] + 127u) / 128u;
        const int rec = T->item_kind[k] == MQ_ITEM_REC;
        const int kvb = (T->opt & 16u) && T->item_kind[k] == MQ_ITEM_KV;   // KVBUF: K / V records may land in the record buffer (graphs with K / V records and vtcm.gdn_rec_buf)
        if (kvb ? (o + u > T->ring_units + T->grb / 128u) : ((T->opt & 16u) && rec ? (o < T->ring_units || o + u > T->ring_units + T->grb / 128u) : (o + u > T->ring_units))) { *at = k | 0x80000000u; return 34; }
    }
    // 38 (table side): K / V records (plan stream.kv records). An FA gop with G[3] > 0 owns the items G[2] .. G[2] + G[3] - 1: kind KV, item_pos = j, one block size,
    // 1-D, K / V pairs (G[3] even); every KV item belongs to such a gop
    uint32_t nkv = 0, nkvg = 0;
    for (uint32_t k = 0; k < T->n_items; k++) nkv += T->item_kind[k] == MQ_ITEM_KV;
    for (uint32_t g = 0; g < T->n_gops; g++) {
        const uint32_t * G = T->gops[g];
        if (G[0] != MQ_GOP_FA || !G[3]) continue;
        if ((G[3] & 1u) || G[2] + G[3] > T->n_items || G[1] >= T->n_ops || T->op_cls[G[1]] != MQC_FA) { *at = g; return 38; }
        for (uint32_t j = 0; j < G[3]; j++) {
            const uint32_t k = G[2] + j;
            if (T->item_kind[k] != MQ_ITEM_KV || T->item_pos[k] != j || T->item_gop[k] != g || T->item_bytes[k] != T->item_bytes[G[2]] || T->item_2d[k]) { *at = g | 0x10000u; return 38; }
        }
        nkvg += G[3];
    }
    if (nkv != nkvg) { *at = nkv | 0x80000000u; return 38; }
    // 39 (table side, stream.static resident / static_rows): resident classes among gamma, gdnp, rope_ff (conv_k never); every resident row is a static slot of its op's class
    // (gamma: slot 1 of a norm, gdnp: slots 3 / 4 of MD_GDNPREP, rope_ff: slot 2 of ROPE) of a resident class, 64-B multiple, packed 128-B aligned in order (sum = sres);
    // the main program reads each row exactly once (MQ_RES), in an action of its op, the next one or (attf_arena) idx + 3, and the op is MK_STAT (its fold is checked)
    if (T->rcls || T->n_res || T->sres) {
        if (!(T->sd & 1u) || (T->rcls & ~0x1au) || !mk || !T->main_prog) { *at = T->rcls | T->sd << 8; return 39; }   // a class may be mixed (in sd and rcls: stream.static_rows)
        if ((T->n_res != 0) != (T->res != 0) || T->n_res > 512) { *at = T->n_res | 0x80000000u; return 39; }
        uint32_t o = 0;
        for (uint32_t r = 0; r < T->n_res; r++) {
            const uint32_t op = T->res[r][0], sl = T->res[r][1], off = T->res[r][2], nb = T->res[r][3];
            if (op >= T->n_ops || off != o || !nb || (nb & 63u) || !(mk[op] & MQ_MK_STAT)) { *at = r | 0x10000u; return 39; }
            const uint32_t c = T->op_cls[op];
            const uint32_t cls = ((c == MQC_RMS_NORM || c == MQC_QK_NORM || c == MQC_OUT_NORM || c == MQC_ROWNORM || c == MQC_GNORM) && sl == 1) ? 2u :
                                 (c == MQC_GDNPREP && (sl == 3 || sl == 4)) ? 8u : (c == MQC_ROPE && sl == 2) ? 16u : 0u;
            if (!cls || !(T->rcls & cls)) { *at = r | 0x20000u; return 39; }
            o += (nb + 127u) & ~127u;
        }
        if (o != T->sres) { *at = o | 0x40000000u; return 39; }
        uint32_t rd[512] = { 0 };
        uint32_t cons;   // the action an MQ_RES belongs to: the marker that follows it
        for (uint32_t pc = 0; pc + 4 <= T->main_len; pc += 4) {
            if (T->main_prog[pc] != MQ_RES) continue;
            const uint32_t a = T->main_prog[pc + 1];
            if (a >= T->n_res) { *at = pc | 0x80000u; return 39; }
            uint32_t q = pc + 4;
            while (q + 4 <= T->main_len && (T->main_prog[q] == MQ_RES || T->main_prog[q] == MQ_CONSUME || T->main_prog[q] == MQ_WAIT_HW)) q += 4;
            if (q + 4 > T->main_len || T->main_prog[q] != MQ_MARK) { *at = pc | 0x100000u; return 39; }
            cons = T->main_prog[q + 1] & 0xffffu;
            const uint32_t op = T->res[a][0];
            if (!(cons == op || cons == op + 1 || ((T->opt & 8u) && cons == op + 3))) { *at = a | 0x200000u; return 39; }
            rd[a]++;
        }
        for (uint32_t r = 0; r < T->n_res; r++) if (rd[r] != 1) { *at = r | 0x400000u; return 39; }
    } else if (T->res) { *at = 0x80000000u; return 39; }
    // 35 (table side): a weight-item MQ_DMA with b > 0 moves items a .. a + b by one descriptor: consecutive ring offsets, one form, packed bytes = the sum
    // (b of a state record is its version selector). The DDR side (sources contiguous) is checked by the DSP bind on its item sources.
    const uint32_t * AP = T->progs[nw];
    for (uint32_t pc = 0; pc + 4 <= T->prog_len[nw]; pc += 4) {
        if (AP[pc] != MQ_DMA || !AP[pc + 2] || AP[pc + 1] >= T->n_items || T->item_kind[AP[pc + 1]] != MQ_ITEM_W) continue;
        const uint32_t a = AP[pc + 1], n = AP[pc + 2] + 1, pk = AP[pc + 3];
        if (a + n > T->n_items) { *at = pc; return 35; }
        uint32_t tb = 0;
        for (uint32_t j = 0; j < n; j++) {
            const uint32_t k = a + j;
            if (T->item_kind[k] != MQ_ITEM_W || T->item_off[k] != T->item_off[a] + (tb + 127u) / 128u || T->item_2d[k] != T->item_2d[a]) { *at = pc | 0x80000000u; return 35; }
            tb += T->item_bytes[k];
        }
        if ((((pk >> 16) & 0xfffu) << 6) != tb) { *at = pc | 0x40000000u; return 35; }
    }
    return 0;
}
