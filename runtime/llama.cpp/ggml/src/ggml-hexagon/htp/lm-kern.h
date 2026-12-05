// lm_head consumer kernels (lm/lm-kern.c, compiled as its own object without LTO / xqf-gen and with the QFP optimizer off).
// Packed Q4_0 tile-row (576-B k-tiles at a 576-byte stride) x md4 activation layout; bit-identical to md4_vec_dot_q4_0_1t_c as the production build
// executes it (see lm/lm-kern.c). Selected per plan by kernels.lm_head (md_lmk: 0 = md4_vec_dot_q4_0_1t_c, 1 = p, 2 = p4, 3 = p15).
#ifndef HTP_LM_KERN_H
#define HTP_LM_KERN_H
#include "md-hot.h"   // MD_HOTZ
#include <stdint.h>
#include <hexagon_types.h>
void lm_vec_dot_q4_0_1t_p(uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows);    // 2 k-tiles per step
void lm_vec_dot_q4_0_1t_p4(uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows);   // 4 k-tiles per step
#if __HVX_ARCH__ == 75
void lm_vec_dot_q4_0_1t_p15(uint32_t n, float * restrict s, const void * restrict vx, const void * restrict vy, uint32_t valid_rows);  // GEMV-75: p as a modulo-scheduled pair loop (v75 only)
#endif
#endif
