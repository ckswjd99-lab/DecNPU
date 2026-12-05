// Kernel variant library (KVL): exact-math HVX kernel variants generated from parameterized templates (kvl_gen.py), one C source
// per op family, compiled ahead of time for every Hexagon arch. Every variant has a stable ID and a registry entry; the runtime
// (or a plan key "kvl": {"fa_qk": "<id>", ...}) selects a variant by ID. The default (ID "<op>.default") is the existing kernel.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>

enum kvl_op { KVL_FA_QK = 0, KVL_FA_PV, KVL_GEMV_Q4_0, KVL_RMSNORM, KVL_SWIGLU, KVL_ADD, KVL_ROPE_SETROWS, KVL_FA_QK64, KVL_FA_PV64,
              KVL_FA_QK256 = 9, KVL_FA_PV256 = 10, KVL_GDN = 11, KVL_CONV = 12,   // md_kvl slot = enum value (the non-library slots 13..15: htp-ops.h)
              KVL_SILU = 16, KVL_ROWNORM = 17, KVL_RMSSO = 18, KVL_GNORM = 19, KVL_GATEMUL = 20,   // numbered past the non-library slots 13..15
              KVL_N_OPS = 21 };
#ifndef KVL_N_PLAN_OPS
#define KVL_N_PLAN_OPS 11   // ops a plan key kernels.kvl.<op> may select (wired call sites): 0..8 + fa_qk256 / fa_pv256; gdn / conv (11, 12) after wires them
#endif

// signatures (one per op family; the head count / row count is part of the variant)
typedef void (*kvl_fa_qk_fn)(const uint8_t * const * q, const uint8_t * k_base, size_t k_rs, float scale, HVX_Vector * out);
typedef void (*kvl_fa_pv_fn)(const uint8_t * v_base, size_t v_rs, const HVX_Vector * P, const HVX_Vector * ms, float * const * vkq);
typedef void (*kvl_gemv_fn)(uint32_t n, float * s, const void * vx0, const void * vx1, const void * vy, uint32_t valid_rows);   // split-layout tile-rows; r = 1 ignores vx1; s[32 i + lane]
typedef void (*kvl_rms_fn)(const float * x, const float * w, float * y, uint32_t n, float eps);   // y = x * rsqrt(mean(x^2) + eps) * w
typedef void (*kvl_swiglu_fn)(const float * gate, const float * up, float * dst, uint32_t n);
typedef void (*kvl_add_fn)(const float * a, const float * b, float * dst, uint32_t n);
// (fa_qk256 / fa_pv256 use the kvl_fa_qk_fn / kvl_fa_pv_fn signatures with DK = DV = 256; gatemul uses kvl_add_fn: dst = a * sigmoid(g); rownorm uses kvl_rms_fn)
typedef void (*kvl_gdn_fn)(float * s, float * o, const float * q, const float * k, const float * v, const float * g, float beta, float scale, uint32_t nr);   // S_v 128, nr % 8 == 0
typedef void (*kvl_conv_fn)(const float * x, const float * w, float * out, uint32_t n_ch);   // [4, n_ch] window and kernel per channel (tap-interleaved), n_ch % 128 == 0
typedef void (*kvl_silu_fn)(float * out, const float * x, uint32_t n);
typedef void (*kvl_rmsso_fn)(const float * x, float * y, uint32_t n, float eps, float scale, float offset);
typedef void (*kvl_gnorm_fn)(const float * x, const float * w, const float * z, float * y, uint32_t n, float eps);

#define KVL_ARCH_ANY   0
struct kvl_variant {
    const char * id;        // stable ID, e.g. "fa_qk.red_t.cv_q.il1"
    uint8_t      op;        // enum kvl_op
    uint8_t      min_arch;  // lowest Hexagon arch (68, 73, 75, 79, ...); 0 = any
    uint8_t      max_arch;  // highest arch the variant is valid on; 0 = any
    uint8_t      is_default;
    const char * axes;      // "red=t,cv=q,il=1"
    const void * fn[3];     // kvl_*_fn per shape: fa nh = 1, 2, 4; gemv tile-rows r = 1, 2; fixed ops: fn[0] only (NULL = shape not covered: use the default)
};
extern const struct kvl_variant kvl_registry[];
extern const unsigned kvl_registry_n;
const struct kvl_variant * kvl_find(const char * id);   // NULL if unknown

// selection by plan: sel = registry index + 1; sel 0 = the call site's default kernel. A plan-selected id (sel != 0) that does not resolve is never replaced by
// the default silently: kvl_bad() records the first such selection in md_kvl_bad (op loop: step failure 48 / pf fail 129 at the end of that op, with the word) and
// returns NULL, so the op finishes on the default and the batch then dies with the reason. Causes: 1 index outside the registry, 2 not valid on this skel's arch
// (min / max arch), 3 shape not covered (NULL entry: not generated, or excluded on this arch by the simulator / device check), 4 the call site's precondition
// for the variant does not hold (layout, alignment, head dim).
#define KVL_WHY_INDEX 1
#define KVL_WHY_ARCH  2
#define KVL_WHY_SHAPE 3
#define KVL_WHY_SITE  4
extern volatile uint32_t md_kvl_bad;   // 0 = none; else sel | shape << 8 | cause << 12 | op << 16 (op: enum kvl_op, 0xff if the index is outside the registry)
static inline void kvl_bad(uint8_t sel, int shape, uint32_t why) {
    if (md_kvl_bad) return;
    const uint32_t op = (sel && sel <= kvl_registry_n) ? kvl_registry[sel - 1].op : 0xffu;
    md_kvl_bad = (uint32_t) sel | ((uint32_t) shape & 0xfu) << 8 | (why & 0xfu) << 12 | op << 16;
}
#ifdef __HVX_ARCH__
// non-flagging probe (benches only): the entry of (sel, shape) on this arch, NULL if there is none
static inline const void * kvl_sel_probe(uint8_t sel, int shape) {
    if (!sel || sel > kvl_registry_n) return 0;
    const struct kvl_variant * v = &kvl_registry[sel - 1];
    if ((v->min_arch && __HVX_ARCH__ < v->min_arch) || (v->max_arch && __HVX_ARCH__ > v->max_arch)) return 0;
    return v->fn[shape];
}
static inline const void * kvl_sel_fn(uint8_t sel, int shape) {
    if (!sel) return 0;   // the default kernel (no plan selection)
    if (sel > kvl_registry_n) { kvl_bad(sel, shape, KVL_WHY_INDEX); return 0; }
    const struct kvl_variant * v = &kvl_registry[sel - 1];
    if ((v->min_arch && __HVX_ARCH__ < v->min_arch) || (v->max_arch && __HVX_ARCH__ > v->max_arch)) { kvl_bad(sel, shape, KVL_WHY_ARCH); return 0; }
    if (!v->fn[shape]) { kvl_bad(sel, shape, KVL_WHY_SHAPE); return 0; }
    return v->fn[shape];
}
// call sites with a precondition for the variant (usable = false: the selection cannot run here, which is a failure when a variant was selected)
static inline const void * kvl_sel_req(uint8_t sel, int shape, int usable) {
    if (sel && !usable) { kvl_bad(sel, shape, KVL_WHY_SITE); return 0; }
    return kvl_sel_fn(sel, shape);
}
#endif
