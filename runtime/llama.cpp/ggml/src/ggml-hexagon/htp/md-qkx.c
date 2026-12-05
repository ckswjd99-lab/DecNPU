// memdec FA (HTP_F2_FAQKX): decode-FA QK of one full 64-row K block for DK == 128, bit-identical to the default body.
//
// The HTP library is built with -flto -mllvm -enable-xqf-gen=true: the IEEE sf HVX operations of the FA kernels are lowered to
// qf32 instruction sequences, and where a qf32 -> sf rounding is kept depends on the surrounding code. The default decode-FA QK
// (md_dot_f16_f16_aa_rx32x2 inside md_fa_bo_single, read from the disassembly of that build) executes, per K row r and head q:
//   m = vmpy.qf32(k_r[0..63].hf, q[0..63].hf);    lo = sf(m.lo + 0.sf);  hi = sf(m.hi + 0.sf)
//   m = vmpy.qf32(k_r[64..127].hf, q[64..127].hf); lo = sf(m.lo + lo.sf); hi = sf(m.hi + hi.sf);   row_r = sf(lo.sf + hi.sf)
// per 4 rows (hvx_vec_reduce_sum_f32x4 as lowered): p = vshuff(row1, row0, 4); s01 = sf(p.lo.sf + p.hi.sf) (rows 2, 3 likewise);
//   p = vshuff(s23, s01, 8); u = p.lo.sf + p.hi.sf (qf32); then three times u = u.qf32 + vror(sf(u), 64 / 32 / 16 B).sf; t = sf(u)
// per block: lanes 4j..4j+3 of the scores come from group j via vmux(vsetq(4j)), score = sf(vmpy.qf32(scale.sf, sums.sf)).
// The reference runs one 4-row group per half at a time (a loop over the two 64-lane halves of a row whose accumulators are
// loop-carried, then a serial reduction tail). This file writes the same instructions explicitly with the two 64-lane halves of a
// row unrolled, so the rows and the groups of one loop iteration are independent and their dependency chains overlap (the loop
// over the 8 group pairs is not unrolled: full unrolling spills, the frame grows to 12 KB and overflows the 16 KB worker stack). It is compiled without LTO and without xqf-gen (htp/CMakeLists.txt), so the
// explicit qf32 instructions and every sf rounding stay exactly as written (with xqf-gen, or with the default QFP optimizer pass
// (-mllvm -disable-qfp-opt turns it off for this file), the compiler folds a rounding into the
// next qf32 add, which changes the bits; an empty asm barrier keeps it but splits every packet).
#include "md-hot.h"   // MD_HOTZ
#include <stddef.h>
#include <stdint.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>

#define QSF(a)       Q6_Vsf_equals_Vqf32(a)
#define QADD_QS(a, b) Q6_Vqf32_vadd_Vqf32Vsf(a, b)
#define QADD_SS(a, b) Q6_Vqf32_vadd_VsfVsf(a, b)

static inline __attribute__((always_inline)) HVX_Vector qkx_row(const uint8_t * restrict x, HVX_Vector q0, HVX_Vector q1, HVX_Vector z) {
    const HVX_Vector * restrict vx = (const HVX_Vector *) x;
    HVX_VectorPair m = Q6_Wqf32_vmpy_VhfVhf(vx[0], q0);
    HVX_Vector lo = QSF(QADD_QS(Q6_V_lo_W(m), z));
    HVX_Vector hi = QSF(QADD_QS(Q6_V_hi_W(m), z));
    m  = Q6_Wqf32_vmpy_VhfVhf(vx[1], q1);
    lo = QSF(QADD_QS(Q6_V_lo_W(m), lo));
    hi = QSF(QADD_QS(Q6_V_hi_W(m), hi));
    return QSF(QADD_SS(lo, hi));
}

static inline __attribute__((always_inline)) HVX_Vector qkx_red4(HVX_Vector r0, HVX_Vector r1, HVX_Vector r2, HVX_Vector r3) {
    const HVX_VectorPair p01 = Q6_W_vshuff_VVR(r1, r0, 4);
    const HVX_VectorPair p23 = Q6_W_vshuff_VVR(r3, r2, 4);
    const HVX_Vector s01 = QSF(QADD_SS(Q6_V_lo_W(p01), Q6_V_hi_W(p01)));
    const HVX_Vector s23 = QSF(QADD_SS(Q6_V_lo_W(p23), Q6_V_hi_W(p23)));
    const HVX_VectorPair p = Q6_W_vshuff_VVR(s23, s01, 8);
    HVX_Vector u = QADD_SS(Q6_V_lo_W(p), Q6_V_hi_W(p));
    u = QADD_QS(u, Q6_V_vror_VR(QSF(u), 64));
    u = QADD_QS(u, Q6_V_vror_VR(QSF(u), 32));
    u = QADD_QS(u, Q6_V_vror_VR(QSF(u), 16));
    return QSF(u);
}

// FA (HTP_F2_FAQKZ): the first product of a row converted directly (sf(m) instead of sf(m + 0.sf)). Same bits because the qf32 add of
// zero is exact and the rounding to sf depends on the value alone (the only representable difference, -0 vs +0 of an all-zero partial
// product, cannot change any later value); MDFADBG: every score vector bit-identical to the reference, MDHASH identical.
static inline __attribute__((always_inline)) HVX_Vector qkx_row_z(const uint8_t * restrict x, HVX_Vector q0, HVX_Vector q1) {
    const HVX_Vector * restrict vx = (const HVX_Vector *) x;
    HVX_VectorPair m = Q6_Wqf32_vmpy_VhfVhf(vx[0], q0);
    HVX_Vector lo = QSF(Q6_V_lo_W(m));
    HVX_Vector hi = QSF(Q6_V_hi_W(m));
    m  = Q6_Wqf32_vmpy_VhfVhf(vx[1], q1);
    lo = QSF(QADD_QS(Q6_V_lo_W(m), lo));
    hi = QSF(QADD_QS(Q6_V_hi_W(m), hi));
    return QSF(QADD_SS(lo, hi));
}
static inline __attribute__((always_inline)) HVX_Vector qkx_grp_z(const uint8_t * restrict x, size_t k_rs, HVX_Vector q0, HVX_Vector q1, HVX_Vector z) {
    const HVX_Vector r0 = qkx_row_z(x, q0, q1);
    const HVX_Vector r1 = qkx_row_z(x + k_rs, q0, q1);
    const HVX_Vector r2 = qkx_row_z(x + 2 * k_rs, q0, q1);
    const HVX_Vector r3 = qkx_row_z(x + 3 * k_rs, q0, q1);
    (void) z;
    return qkx_red4(r0, r1, r2, r3);
}

static inline __attribute__((always_inline)) HVX_Vector qkx_grp(const uint8_t * restrict x, size_t k_rs, HVX_Vector q0, HVX_Vector q1, HVX_Vector z) {
    const HVX_Vector r0 = qkx_row(x, q0, q1, z);
    const HVX_Vector r1 = qkx_row(x + k_rs, q0, q1, z);
    const HVX_Vector r2 = qkx_row(x + 2 * k_rs, q0, q1, z);
    const HVX_Vector r3 = qkx_row(x + 3 * k_rs, q0, q1, z);
    return qkx_red4(r0, r1, r2, r3);
}

static inline __attribute__((always_inline)) HVX_Vector qkx_splat_f32(float s) {
    union { float f; int32_t i; } u = { .f = s };
    return Q6_V_vsplat_R(u.i);
}

// one head: out[0] = scores of rows 0..31, out[1] = rows 32..63 (sf)
void md_qkx_block(const uint8_t * restrict q, const uint8_t * restrict k_base, size_t k_rs, float scale, HVX_Vector * out) {
    const HVX_Vector q0 = ((const HVX_Vector *) q)[0], q1 = ((const HVX_Vector *) q)[1];
    const HVX_Vector z = Q6_V_vzero();
    HVX_Vector sa = Q6_V_vzero(), sb = Q6_V_vzero();
#pragma unroll 1
    for (uint32_t j = 0; j < 32; j += 4) {
        const HVX_Vector ta = qkx_grp(k_base + j * k_rs, k_rs, q0, q1, z);
        const HVX_Vector tb = qkx_grp(k_base + (32 + j) * k_rs, k_rs, q0, q1, z);
        const HVX_VectorPred pred = Q6_Q_vsetq_R(j * 4);
        sa = Q6_V_vmux_QVV(pred, sa, ta);
        sb = Q6_V_vmux_QVV(pred, sb, tb);
    }
    const HVX_Vector vs = qkx_splat_f32(scale);
    out[0] = QSF(Q6_Vqf32_vmpy_VsfVsf(vs, sa));
    out[1] = QSF(Q6_Vqf32_vmpy_VsfVsf(vs, sb));
}

// two heads of one K/V head (K rows loaded once): out[0..1] = head a, out[2..3] = head b
void md_qkx_block2(const uint8_t * restrict qa, const uint8_t * restrict qb, const uint8_t * restrict k_base, size_t k_rs, float scale,
                   HVX_Vector * out) {
    const HVX_Vector qa0 = ((const HVX_Vector *) qa)[0], qa1 = ((const HVX_Vector *) qa)[1];
    const HVX_Vector qb0 = ((const HVX_Vector *) qb)[0], qb1 = ((const HVX_Vector *) qb)[1];
    const HVX_Vector z = Q6_V_vzero();
    HVX_Vector sa = Q6_V_vzero(), sb = Q6_V_vzero(), sc = Q6_V_vzero(), sd = Q6_V_vzero();
#pragma unroll 1
    for (uint32_t j = 0; j < 32; j += 4) {
        const HVX_Vector ta = qkx_grp(k_base + j * k_rs, k_rs, qa0, qa1, z);
        const HVX_Vector tc = qkx_grp(k_base + j * k_rs, k_rs, qb0, qb1, z);
        const HVX_Vector tb = qkx_grp(k_base + (32 + j) * k_rs, k_rs, qa0, qa1, z);
        const HVX_Vector td = qkx_grp(k_base + (32 + j) * k_rs, k_rs, qb0, qb1, z);
        const HVX_VectorPred pred = Q6_Q_vsetq_R(j * 4);
        sa = Q6_V_vmux_QVV(pred, sa, ta);
        sb = Q6_V_vmux_QVV(pred, sb, tb);
        sc = Q6_V_vmux_QVV(pred, sc, tc);
        sd = Q6_V_vmux_QVV(pred, sd, td);
    }
    const HVX_Vector vs = qkx_splat_f32(scale);
    out[0] = QSF(Q6_Vqf32_vmpy_VsfVsf(vs, sa));
    out[1] = QSF(Q6_Vqf32_vmpy_VsfVsf(vs, sb));
    out[2] = QSF(Q6_Vqf32_vmpy_VsfVsf(vs, sc));
    out[3] = QSF(Q6_Vqf32_vmpy_VsfVsf(vs, sd));
}

// variant of md_qkx_block2 with the loop over the 8 group pairs unrolled by 2 (8 independent groups per iteration)
void md_qkx_block2u(const uint8_t * restrict qa, const uint8_t * restrict qb, const uint8_t * restrict k_base, size_t k_rs, float scale,
                    HVX_Vector * out) {
    const HVX_Vector qa0 = ((const HVX_Vector *) qa)[0], qa1 = ((const HVX_Vector *) qa)[1];
    const HVX_Vector qb0 = ((const HVX_Vector *) qb)[0], qb1 = ((const HVX_Vector *) qb)[1];
    const HVX_Vector z = Q6_V_vzero();
    HVX_Vector sa = Q6_V_vzero(), sb = Q6_V_vzero(), sc = Q6_V_vzero(), sd = Q6_V_vzero();
#pragma unroll 2
    for (uint32_t j = 0; j < 32; j += 4) {
        const HVX_Vector ta = qkx_grp(k_base + j * k_rs, k_rs, qa0, qa1, z);
        const HVX_Vector tc = qkx_grp(k_base + j * k_rs, k_rs, qb0, qb1, z);
        const HVX_Vector tb = qkx_grp(k_base + (32 + j) * k_rs, k_rs, qa0, qa1, z);
        const HVX_Vector td = qkx_grp(k_base + (32 + j) * k_rs, k_rs, qb0, qb1, z);
        const HVX_VectorPred pred = Q6_Q_vsetq_R(j * 4);
        sa = Q6_V_vmux_QVV(pred, sa, ta);
        sb = Q6_V_vmux_QVV(pred, sb, tb);
        sc = Q6_V_vmux_QVV(pred, sc, tc);
        sd = Q6_V_vmux_QVV(pred, sd, td);
    }
    const HVX_Vector vs = qkx_splat_f32(scale);
    out[0] = QSF(Q6_Vqf32_vmpy_VsfVsf(vs, sa));
    out[1] = QSF(Q6_Vqf32_vmpy_VsfVsf(vs, sb));
    out[2] = QSF(Q6_Vqf32_vmpy_VsfVsf(vs, sc));
    out[3] = QSF(Q6_Vqf32_vmpy_VsfVsf(vs, sd));
}

// four heads of one K/V head (GQA 4, K rows loaded once): out[2h], out[2h + 1] = head h
void md_qkx_block4(const uint8_t * const * q, const uint8_t * restrict k_base, size_t k_rs, float scale, HVX_Vector * out) {
    const HVX_Vector a0 = ((const HVX_Vector *) q[0])[0], a1 = ((const HVX_Vector *) q[0])[1];
    const HVX_Vector b0 = ((const HVX_Vector *) q[1])[0], b1 = ((const HVX_Vector *) q[1])[1];
    const HVX_Vector c0 = ((const HVX_Vector *) q[2])[0], c1 = ((const HVX_Vector *) q[2])[1];
    const HVX_Vector d0 = ((const HVX_Vector *) q[3])[0], d1 = ((const HVX_Vector *) q[3])[1];
    const HVX_Vector z = Q6_V_vzero();
    HVX_Vector s[8];
    for (int i = 0; i < 8; i++) s[i] = Q6_V_vzero();
#pragma unroll 1
    for (uint32_t j = 0; j < 32; j += 4) {
        const uint8_t * xa = k_base + j * k_rs, * xb = k_base + (32 + j) * k_rs;
        const HVX_Vector t0 = qkx_grp(xa, k_rs, a0, a1, z), t1 = qkx_grp(xb, k_rs, a0, a1, z);
        const HVX_Vector t2 = qkx_grp(xa, k_rs, b0, b1, z), t3 = qkx_grp(xb, k_rs, b0, b1, z);
        const HVX_Vector t4 = qkx_grp(xa, k_rs, c0, c1, z), t5 = qkx_grp(xb, k_rs, c0, c1, z);
        const HVX_Vector t6 = qkx_grp(xa, k_rs, d0, d1, z), t7 = qkx_grp(xb, k_rs, d0, d1, z);
        const HVX_VectorPred pred = Q6_Q_vsetq_R(j * 4);
        s[0] = Q6_V_vmux_QVV(pred, s[0], t0); s[1] = Q6_V_vmux_QVV(pred, s[1], t1);
        s[2] = Q6_V_vmux_QVV(pred, s[2], t2); s[3] = Q6_V_vmux_QVV(pred, s[3], t3);
        s[4] = Q6_V_vmux_QVV(pred, s[4], t4); s[5] = Q6_V_vmux_QVV(pred, s[5], t5);
        s[6] = Q6_V_vmux_QVV(pred, s[6], t6); s[7] = Q6_V_vmux_QVV(pred, s[7], t7);
    }
    const HVX_Vector vs = qkx_splat_f32(scale);
    for (int i = 0; i < 8; i++) out[i] = QSF(Q6_Vqf32_vmpy_VsfVsf(vs, s[i]));
}

// ---------------------------------------------------------------------------------------------------------------
// memdec FA (HTP_F2_FAPVX): decode-FA PV of one full 64-position V block for DV == 128, bit-identical to the default body.
// Per head and position pair (j, j + 1) the default body (DV == 128 loop of md_fa_bo_single / md_fa_bo_single2 as lowered by
// xqf-gen) executes, for each of the four f32 accumulator vectors a (lanes 0..31 / 32..63 of output dims 0..63, then 64..127):
//   m = vmpy.qf32(vshuff.h(V_j[half]).hf, splat(P_j).hf); n = vmpy.qf32(vshuff.h(V_j+1[half]).hf, splat(P_j+1).hf)
//   a = sf((m.part + a.sf) + n.part)            (the two mpyacc of a position pair share one rounding)
// after the rescale a = sf(vmpy.qf32(a.sf, ms.sf)) at the start of the block. splat(P_j) = P_j broadcast to all 64 lanes; the
// reference forms it with vror + vdelta (two permutes per position and head), here it is a scalar load of P_j + vsplat (P is
// stored once per block), and the V row shuffles are shared by all heads of the K/V head (nh = 1, 2, 4).
static inline __attribute__((always_inline)) HVX_Vector pvx_bc(const uint16_t * p, uint32_t j) {
    const uint32_t h = p[j];
    return Q6_V_vsplat_R(h | (h << 16));
}

static inline __attribute__((always_inline)) void pvx_n(const uint32_t nh, const uint8_t * restrict v_base, size_t v_rs,
                                                        const HVX_Vector * P, const HVX_Vector * ms, float * const * vkq) {
    HVX_Vector pb[4][1] __attribute__((aligned(128)));
    HVX_Vector a[4][4];
#pragma unroll
    for (uint32_t h = 0; h < nh; h++) {
        pb[h][0] = P[h];
        const HVX_Vector * acc = (const HVX_Vector *) vkq[h];
        // reference rescale order: vkq0 = combine(hi * ms, lo * ms) -> lo and hi vectors of the two pairs
#pragma unroll
        for (uint32_t i = 0; i < 4; i++) a[h][i] = QSF(Q6_Vqf32_vmpy_VsfVsf(acc[i], ms[h]));
    }
#pragma unroll 1
    for (uint32_t j = 0; j < 64; j += 2) {
        const HVX_Vector * vx0 = (const HVX_Vector *) (v_base + (size_t) j * v_rs);
        const HVX_Vector * vx1 = (const HVX_Vector *) (v_base + (size_t) (j + 1) * v_rs);
        const HVX_Vector x00 = Q6_Vh_vshuff_Vh(vx0[0]);
        const HVX_Vector x01 = Q6_Vh_vshuff_Vh(vx0[1]);
        const HVX_Vector x10 = Q6_Vh_vshuff_Vh(vx1[0]);
        const HVX_Vector x11 = Q6_Vh_vshuff_Vh(vx1[1]);
    #pragma unroll
    for (uint32_t h = 0; h < nh; h++) {
            const HVX_Vector S0 = pvx_bc((const uint16_t *) pb[h], j);
            const HVX_Vector S1 = pvx_bc((const uint16_t *) pb[h], j + 1);
            const HVX_VectorPair m0 = Q6_Wqf32_vmpy_VhfVhf(x00, S0), n0 = Q6_Wqf32_vmpy_VhfVhf(x10, S1);
            const HVX_VectorPair m1 = Q6_Wqf32_vmpy_VhfVhf(x01, S0), n1 = Q6_Wqf32_vmpy_VhfVhf(x11, S1);
            a[h][0] = QSF(Q6_Vqf32_vadd_Vqf32Vqf32(QADD_QS(Q6_V_lo_W(m0), a[h][0]), Q6_V_lo_W(n0)));
            a[h][1] = QSF(Q6_Vqf32_vadd_Vqf32Vqf32(QADD_QS(Q6_V_hi_W(m0), a[h][1]), Q6_V_hi_W(n0)));
            a[h][2] = QSF(Q6_Vqf32_vadd_Vqf32Vqf32(QADD_QS(Q6_V_lo_W(m1), a[h][2]), Q6_V_lo_W(n1)));
            a[h][3] = QSF(Q6_Vqf32_vadd_Vqf32Vqf32(QADD_QS(Q6_V_hi_W(m1), a[h][3]), Q6_V_hi_W(n1)));
        }
    }
#pragma unroll
    for (uint32_t h = 0; h < nh; h++) {
        HVX_Vector * acc = (HVX_Vector *) vkq[h];
#pragma unroll
        for (uint32_t i = 0; i < 4; i++) acc[i] = a[h][i];
    }
}

MD_HOTZ
void md_pvx1(const uint8_t * v_base, size_t v_rs, const HVX_Vector * P, const HVX_Vector * ms, float * const * vkq) { pvx_n(1, v_base, v_rs, P, ms, vkq); }
MD_HOTZ
void md_pvx2(const uint8_t * v_base, size_t v_rs, const HVX_Vector * P, const HVX_Vector * ms, float * const * vkq) { pvx_n(2, v_base, v_rs, P, ms, vkq); }
MD_HOTZ
void md_pvx4(const uint8_t * v_base, size_t v_rs, const HVX_Vector * P, const HVX_Vector * ms, float * const * vkq) { pvx_n(4, v_base, v_rs, P, ms, vkq); }

MD_HOTZ
void md_qkx_block_z(const uint8_t * restrict q, const uint8_t * restrict k_base, size_t k_rs, float scale, HVX_Vector * out) {
    const HVX_Vector q0 = ((const HVX_Vector *) q)[0], q1 = ((const HVX_Vector *) q)[1];
    const HVX_Vector z = Q6_V_vzero();
    HVX_Vector sa = Q6_V_vzero(), sb = Q6_V_vzero();
#pragma unroll 1
    for (uint32_t j = 0; j < 32; j += 4) {
        const HVX_Vector ta = qkx_grp_z(k_base + j * k_rs, k_rs, q0, q1, z);
        const HVX_Vector tb = qkx_grp_z(k_base + (32 + j) * k_rs, k_rs, q0, q1, z);
        const HVX_VectorPred pred = Q6_Q_vsetq_R(j * 4);
        sa = Q6_V_vmux_QVV(pred, sa, ta);
        sb = Q6_V_vmux_QVV(pred, sb, tb);
    }
    const HVX_Vector vs = qkx_splat_f32(scale);
    out[0] = QSF(Q6_Vqf32_vmpy_VsfVsf(vs, sa));
    out[1] = QSF(Q6_Vqf32_vmpy_VsfVsf(vs, sb));
}

MD_HOTZ
void md_qkx_block2u_z(const uint8_t * restrict qa, const uint8_t * restrict qb, const uint8_t * restrict k_base, size_t k_rs, float scale,
                    HVX_Vector * out) {
    const HVX_Vector qa0 = ((const HVX_Vector *) qa)[0], qa1 = ((const HVX_Vector *) qa)[1];
    const HVX_Vector qb0 = ((const HVX_Vector *) qb)[0], qb1 = ((const HVX_Vector *) qb)[1];
    const HVX_Vector z = Q6_V_vzero();
    HVX_Vector sa = Q6_V_vzero(), sb = Q6_V_vzero(), sc = Q6_V_vzero(), sd = Q6_V_vzero();
#pragma unroll 2
    for (uint32_t j = 0; j < 32; j += 4) {
        const HVX_Vector ta = qkx_grp_z(k_base + j * k_rs, k_rs, qa0, qa1, z);
        const HVX_Vector tc = qkx_grp_z(k_base + j * k_rs, k_rs, qb0, qb1, z);
        const HVX_Vector tb = qkx_grp_z(k_base + (32 + j) * k_rs, k_rs, qa0, qa1, z);
        const HVX_Vector td = qkx_grp_z(k_base + (32 + j) * k_rs, k_rs, qb0, qb1, z);
        const HVX_VectorPred pred = Q6_Q_vsetq_R(j * 4);
        sa = Q6_V_vmux_QVV(pred, sa, ta);
        sb = Q6_V_vmux_QVV(pred, sb, tb);
        sc = Q6_V_vmux_QVV(pred, sc, tc);
        sd = Q6_V_vmux_QVV(pred, sd, td);
    }
    const HVX_Vector vs = qkx_splat_f32(scale);
    out[0] = QSF(Q6_Vqf32_vmpy_VsfVsf(vs, sa));
    out[1] = QSF(Q6_Vqf32_vmpy_VsfVsf(vs, sb));
    out[2] = QSF(Q6_Vqf32_vmpy_VsfVsf(vs, sc));
    out[3] = QSF(Q6_Vqf32_vmpy_VsfVsf(vs, sd));
}

void md_qkx_block4_z(const uint8_t * const * q, const uint8_t * restrict k_base, size_t k_rs, float scale, HVX_Vector * out) {
    const HVX_Vector a0 = ((const HVX_Vector *) q[0])[0], a1 = ((const HVX_Vector *) q[0])[1];
    const HVX_Vector b0 = ((const HVX_Vector *) q[1])[0], b1 = ((const HVX_Vector *) q[1])[1];
    const HVX_Vector c0 = ((const HVX_Vector *) q[2])[0], c1 = ((const HVX_Vector *) q[2])[1];
    const HVX_Vector d0 = ((const HVX_Vector *) q[3])[0], d1 = ((const HVX_Vector *) q[3])[1];
    const HVX_Vector z = Q6_V_vzero();
    HVX_Vector s[8];
    for (int i = 0; i < 8; i++) s[i] = Q6_V_vzero();
#pragma unroll 1
    for (uint32_t j = 0; j < 32; j += 4) {
        const uint8_t * xa = k_base + j * k_rs, * xb = k_base + (32 + j) * k_rs;
        const HVX_Vector t0 = qkx_grp_z(xa, k_rs, a0, a1, z), t1 = qkx_grp_z(xb, k_rs, a0, a1, z);
        const HVX_Vector t2 = qkx_grp_z(xa, k_rs, b0, b1, z), t3 = qkx_grp_z(xb, k_rs, b0, b1, z);
        const HVX_Vector t4 = qkx_grp_z(xa, k_rs, c0, c1, z), t5 = qkx_grp_z(xb, k_rs, c0, c1, z);
        const HVX_Vector t6 = qkx_grp_z(xa, k_rs, d0, d1, z), t7 = qkx_grp_z(xb, k_rs, d0, d1, z);
        const HVX_VectorPred pred = Q6_Q_vsetq_R(j * 4);
        s[0] = Q6_V_vmux_QVV(pred, s[0], t0); s[1] = Q6_V_vmux_QVV(pred, s[1], t1);
        s[2] = Q6_V_vmux_QVV(pred, s[2], t2); s[3] = Q6_V_vmux_QVV(pred, s[3], t3);
        s[4] = Q6_V_vmux_QVV(pred, s[4], t4); s[5] = Q6_V_vmux_QVV(pred, s[5], t5);
        s[6] = Q6_V_vmux_QVV(pred, s[6], t6); s[7] = Q6_V_vmux_QVV(pred, s[7], t7);
    }
    const HVX_Vector vs = qkx_splat_f32(scale);
    for (int i = 0; i < 8; i++) out[i] = QSF(Q6_Vqf32_vmpy_VsfVsf(vs, s[i]));
}

// ---------------------------------------------------------------------------------------------------------------
// LLAMA (HTP_F2_FAQKX at DK == DV == 64, Llama-3.2-1B): the same exact bodies for one HVX vector per K / V row. The default QK
// (hvx_dot_f16_f16_aa_rx4 with nvec = 1, nloe = 0) is the DK 128 sequence without the second product:
//   m = vmpy.qf32(k_r[0..63].hf, q[0..63].hf); lo = sf(m.lo + 0.sf); hi = sf(m.hi + 0.sf); row_r = sf(lo.sf + hi.sf)
// (z form: sf(m.lo), sf(m.hi), same bits as FAQKZ), then the same 4-row reduction and scale. The default PV (DV == 64 loop of
// md_fa_bo_single) is the DV 128 loop with the first accumulator pair only. MDFADBG checks every score vector against the default QK.
static inline __attribute__((always_inline)) HVX_Vector qkx_row64(const uint8_t * restrict x, HVX_Vector q0, HVX_Vector z) {
    const HVX_VectorPair m = Q6_Wqf32_vmpy_VhfVhf(*(const HVX_Vector *) x, q0);
    const HVX_Vector lo = QSF(QADD_QS(Q6_V_lo_W(m), z));
    const HVX_Vector hi = QSF(QADD_QS(Q6_V_hi_W(m), z));
    return QSF(QADD_SS(lo, hi));
}
static inline __attribute__((always_inline)) HVX_Vector qkx_row64_z(const uint8_t * restrict x, HVX_Vector q0) {
    const HVX_VectorPair m = Q6_Wqf32_vmpy_VhfVhf(*(const HVX_Vector *) x, q0);
    return QSF(QADD_SS(QSF(Q6_V_lo_W(m)), QSF(Q6_V_hi_W(m))));
}
static inline __attribute__((always_inline)) HVX_Vector qkx_grp64(const uint8_t * restrict x, size_t k_rs, HVX_Vector q0, HVX_Vector z, int zf) {
    if (zf) return qkx_red4(qkx_row64_z(x, q0), qkx_row64_z(x + k_rs, q0), qkx_row64_z(x + 2 * k_rs, q0), qkx_row64_z(x + 3 * k_rs, q0));
    return qkx_red4(qkx_row64(x, q0, z), qkx_row64(x + k_rs, q0, z), qkx_row64(x + 2 * k_rs, q0, z), qkx_row64(x + 3 * k_rs, q0, z));
}
// nh heads (1, 2, 4) of one K/V head, K rows loaded once: out[2h], out[2h + 1] = scores of rows 0..31 / 32..63 of head h
static inline __attribute__((always_inline)) void qkx64_n(const uint32_t nh, const int zf, const uint8_t * const * q, const uint8_t * restrict k_base,
                                                          size_t k_rs, float scale, HVX_Vector * out) {
    HVX_Vector qv[4], s[8];
    const HVX_Vector z = Q6_V_vzero();
#pragma unroll
    for (uint32_t h = 0; h < nh; h++) { qv[h] = ((const HVX_Vector *) q[h])[0]; s[2 * h] = Q6_V_vzero(); s[2 * h + 1] = Q6_V_vzero(); }
#pragma unroll 1
    for (uint32_t j = 0; j < 32; j += 4) {
        const uint8_t * xa = k_base + j * k_rs, * xb = k_base + (32 + j) * k_rs;
        const HVX_VectorPred pred = Q6_Q_vsetq_R(j * 4);
#pragma unroll
        for (uint32_t h = 0; h < nh; h++) {
            const HVX_Vector ta = qkx_grp64(xa, k_rs, qv[h], z, zf), tb = qkx_grp64(xb, k_rs, qv[h], z, zf);
            s[2 * h] = Q6_V_vmux_QVV(pred, s[2 * h], ta);
            s[2 * h + 1] = Q6_V_vmux_QVV(pred, s[2 * h + 1], tb);
        }
    }
    const HVX_Vector vs = qkx_splat_f32(scale);
#pragma unroll
    for (uint32_t i = 0; i < 2 * nh; i++) out[i] = QSF(Q6_Vqf32_vmpy_VsfVsf(vs, s[i]));
}
MD_HOTZ
void md_qkx64_block(const uint8_t * q, const uint8_t * k_base, size_t k_rs, float scale, int zf, HVX_Vector * out) {
    const uint8_t * qs[1] = { q };
    if (zf) qkx64_n(1, 1, qs, k_base, k_rs, scale, out); else qkx64_n(1, 0, qs, k_base, k_rs, scale, out);
}
void md_qkx64_block2(const uint8_t * qa, const uint8_t * qb, const uint8_t * k_base, size_t k_rs, float scale, int zf, HVX_Vector * out) {
    const uint8_t * qs[2] = { qa, qb };
    HVX_Vector o[4];
    if (zf) qkx64_n(2, 1, qs, k_base, k_rs, scale, o); else qkx64_n(2, 0, qs, k_base, k_rs, scale, o);
    out[0] = o[0]; out[1] = o[1]; out[2] = o[2]; out[3] = o[3];
}
void md_qkx64_block4(const uint8_t * const * q, const uint8_t * k_base, size_t k_rs, float scale, int zf, HVX_Vector * out) {
    if (zf) qkx64_n(4, 1, q, k_base, k_rs, scale, out); else qkx64_n(4, 0, q, k_base, k_rs, scale, out);
}

static inline __attribute__((always_inline)) void pvx64_n(const uint32_t nh, const uint8_t * restrict v_base, size_t v_rs,
                                                          const HVX_Vector * P, const HVX_Vector * ms, float * const * vkq) {
    HVX_Vector pb[4][1] __attribute__((aligned(128)));
    HVX_Vector a[4][2];
#pragma unroll
    for (uint32_t h = 0; h < nh; h++) {
        pb[h][0] = P[h];
        const HVX_Vector * acc = (const HVX_Vector *) vkq[h];
#pragma unroll
        for (uint32_t i = 0; i < 2; i++) a[h][i] = QSF(Q6_Vqf32_vmpy_VsfVsf(acc[i], ms[h]));
    }
#pragma unroll 1
    for (uint32_t j = 0; j < 64; j += 2) {
        const HVX_Vector x00 = Q6_Vh_vshuff_Vh(*(const HVX_Vector *) (v_base + (size_t) j * v_rs));
        const HVX_Vector x10 = Q6_Vh_vshuff_Vh(*(const HVX_Vector *) (v_base + (size_t) (j + 1) * v_rs));
#pragma unroll
        for (uint32_t h = 0; h < nh; h++) {
            const HVX_Vector S0 = pvx_bc((const uint16_t *) pb[h], j);
            const HVX_Vector S1 = pvx_bc((const uint16_t *) pb[h], j + 1);
            const HVX_VectorPair m0 = Q6_Wqf32_vmpy_VhfVhf(x00, S0), n0 = Q6_Wqf32_vmpy_VhfVhf(x10, S1);
            a[h][0] = QSF(Q6_Vqf32_vadd_Vqf32Vqf32(QADD_QS(Q6_V_lo_W(m0), a[h][0]), Q6_V_lo_W(n0)));
            a[h][1] = QSF(Q6_Vqf32_vadd_Vqf32Vqf32(QADD_QS(Q6_V_hi_W(m0), a[h][1]), Q6_V_hi_W(n0)));
        }
    }
#pragma unroll
    for (uint32_t h = 0; h < nh; h++) {
        HVX_Vector * acc = (HVX_Vector *) vkq[h];
        acc[0] = a[h][0]; acc[1] = a[h][1];
    }
}
void md_pvx64_1(const uint8_t * v_base, size_t v_rs, const HVX_Vector * P, const HVX_Vector * ms, float * const * vkq) { pvx64_n(1, v_base, v_rs, P, ms, vkq); }
void md_pvx64_2(const uint8_t * v_base, size_t v_rs, const HVX_Vector * P, const HVX_Vector * ms, float * const * vkq) { pvx64_n(2, v_base, v_rs, P, ms, vkq); }
void md_pvx64_4(const uint8_t * v_base, size_t v_rs, const HVX_Vector * P, const HVX_Vector * ms, float * const * vkq) { pvx64_n(4, v_base, v_rs, P, ms, vkq); }

// ---------------------------------------------------------------------------------------------------------------
// (kernels.fa x, Qwen3.5 head_dim 256): decode-FA QK of one full 64-row K block for DK == 256, nh heads (1, 2, 4) of one K/V head, K rows
// loaded once per row group. Class E (exact math, not the reduction order of any other FA body): per K row r and head q the four 64-lane products
//   m_i = vmpy.qf32(k_r[64 i .. 64 i + 63].hf, q[64 i .. 64 i + 63].hf), i = 0..3
// are summed per half (lo / hi lanes) as lo = sf(m_0.lo); lo = sf(m_i.lo + lo.sf) for i = 1..3 (hi likewise), row_r = sf(lo.sf + hi.sf);
// then the DK 128 bodies' 4-row reduction (qkx_red4), lane placement (vmux by vsetq(4j)) and scale (sf(vmpy.qf32(scale.sf, sums.sf))).
// Every product is exact in qf32 (hf x hf); the only roundings are the sf conversions written here.
static inline __attribute__((always_inline)) HVX_Vector qkx_row256(const uint8_t * restrict x, const HVX_Vector * restrict q) {
    const HVX_Vector * restrict vx = (const HVX_Vector *) x;
    HVX_VectorPair m = Q6_Wqf32_vmpy_VhfVhf(vx[0], q[0]);
    HVX_Vector lo = QSF(Q6_V_lo_W(m));
    HVX_Vector hi = QSF(Q6_V_hi_W(m));
#pragma unroll
    for (int i = 1; i < 4; i++) {
        m  = Q6_Wqf32_vmpy_VhfVhf(vx[i], q[i]);
        lo = QSF(QADD_QS(Q6_V_lo_W(m), lo));
        hi = QSF(QADD_QS(Q6_V_hi_W(m), hi));
    }
    return QSF(QADD_SS(lo, hi));
}
static inline __attribute__((always_inline)) HVX_Vector qkx_grp256(const uint8_t * restrict x, size_t k_rs, const HVX_Vector * restrict q) {
    return qkx_red4(qkx_row256(x, q), qkx_row256(x + k_rs, q), qkx_row256(x + 2 * k_rs, q), qkx_row256(x + 3 * k_rs, q));
}
// out[0], out[1] = scores (sf) of rows 0..31 / 32..63 of one head; q = 128-byte aligned f16 Q row of 256 elements.
// One head per call (noinline), the multi-head entries call it per head (K rows re-read per head from VTCM):
//  with all heads of a pass unrolled the compiler spilled to a 9 KB frame, which with the caller's frame overflowed the 16 KB worker stack (hang / V timeout)
//  - a per-head loop inside one function (nh = 4, not unrolled) was miscompiled for v79 (hexagon-sim, toolchain 19.0.07, -disable-qfp-opt): lanes 4j+1 of rows 32..63
//    garbage in every head, while nh = 1 and v75 were exact. The single-head body is exact on both (max abs err ~1e-7 vs fp64).
static __attribute__((noinline)) void qkx256_one(const uint8_t * restrict q, const uint8_t * restrict k_base, size_t k_rs, float scale, HVX_Vector * out) {
    const HVX_Vector * qp = (const HVX_Vector *) q;
    const HVX_Vector qh[4] = { qp[0], qp[1], qp[2], qp[3] };
    HVX_Vector sa = Q6_V_vzero(), sb = Q6_V_vzero();
#pragma unroll 1
    for (uint32_t j = 0; j < 32; j += 4) {
        const HVX_Vector ta = qkx_grp256(k_base + j * k_rs, k_rs, qh), tb = qkx_grp256(k_base + (32 + j) * k_rs, k_rs, qh);
        const HVX_VectorPred pred = Q6_Q_vsetq_R(j * 4);
        sa = Q6_V_vmux_QVV(pred, sa, ta);
        sb = Q6_V_vmux_QVV(pred, sb, tb);
    }
    const HVX_Vector vs = qkx_splat_f32(scale);
    out[0] = QSF(Q6_Vqf32_vmpy_VsfVsf(vs, sa));
    out[1] = QSF(Q6_Vqf32_vmpy_VsfVsf(vs, sb));
}
void md_qkx256_block1(const uint8_t * const * q, const uint8_t * k_base, size_t k_rs, float scale, HVX_Vector * out) { qkx256_one(q[0], k_base, k_rs, scale, out); }
void md_qkx256_block2(const uint8_t * const * q, const uint8_t * k_base, size_t k_rs, float scale, HVX_Vector * out) { for (uint32_t h = 0; h < 2; h++) qkx256_one(q[h], k_base, k_rs, scale, out + 2 * h); }
void md_qkx256_block4(const uint8_t * const * q, const uint8_t * k_base, size_t k_rs, float scale, HVX_Vector * out) { for (uint32_t h = 0; h < 4; h++) qkx256_one(q[h], k_base, k_rs, scale, out + 2 * h); }
