// probe: the stock HMX QK tile product (fp16 tiles, DK 256, bias-scaled fp16 store) on fixed inputs, shared by the hexagon-sim harness
// and the on-device hardware test (hwtest.c, GGML_HEXAGON_HWTEST=8192). Each case reports three words
// FNV-1a of the 2048-byte output tile | bits of ST[0], ST[1] | bits of ST[517], ST[1023]. The simulator and the phone must print the same words.
#pragma once
#include <stdint.h>
#include <string.h>
#include <stdatomic.h>
#include "hvx-utils.h"
#include "hmx-utils.h"
#include "hmx-fa-kernels.h"
#define FAXP_DK 256
#define FAXP_CASES 10
struct faxp { __fp16 * qt, * kt, * st; uint8_t * sc; atomic_uint done; };
static void faxp_job(void * data) {   // HMX only (runs on the HMX thread on the device)
    struct faxp * p = (struct faxp *) data;
    asm volatile(HMX_SET_BIAS("%0") :: "r"((unsigned int) p->sc));
    hmx_fa_qk_dot_tile(p->qt, p->kt, p->st, FAXP_DK / 32);
    atomic_store(&p->done, 1);
}
static void faxp_job_empty(void * data) { atomic_store(&((struct faxp *) data)->done, 1); }   // stage 2: the HMX thread runs a job, no HMX instruction
static inline float faxp_rnd(uint32_t * rs) { *rs = *rs * 1664525u + 1013904223u; return ((int32_t) *rs >> 8) * (1.0f / 8388608.0f); }
// Q, K: 32 rows x 256 fp16 each (128-B aligned scratch outside the tiles); HVX: call on a thread that owns HVX
static inline void faxp_prep(struct faxp * p, __fp16 * Q, __fp16 * K, uint32_t c) {
    __fp16 * sc = (__fp16 *) p->sc;
    memset(sc, 0, 256);
    if (c < 4) {
        memset(Q, 0, 32 * FAXP_DK * 2); memset(K, 0, 32 * FAXP_DK * 2);
        for (int i = 0; i < 32; i++) { Q[i * FAXP_DK] = (__fp16) 3; K[i * FAXP_DK] = (__fp16) 1; }
        for (int i = 0; i < 64; i++) sc[i] = c == 0 ? (__fp16) 1 : c == 1 ? ((i & 1) ? (__fp16) 0 : (__fp16) 1) : c == 2 ? ((i & 1) ? (__fp16) 10 : (__fp16) 2) : (__fp16) 0.0625f;
    } else {
        uint32_t rs = 12345u + c;
        const uint32_t t = c - 4;
        const float amp = t % 3 == 0 ? 1.0f : t % 3 == 1 ? 8.0f : 0.05f;
        for (int i = 0; i < 32; i++) for (int d = 0; d < FAXP_DK; d++) { Q[i * FAXP_DK + d] = (__fp16) (faxp_rnd(&rs) * 2); K[i * FAXP_DK + d] = (__fp16) (faxp_rnd(&rs) * amp * (1 + (d % 7 == 0) * 6)); }
        for (int i = 0; i < 64; i++) sc[i] = t < 3 ? (__fp16) 1 : (__fp16) 0.0625f;   // the stock set-up: the scale splat over the first 128 bytes
    }
    hmx_interleave_cols_to_tiles(p->qt, Q, 32, FAXP_DK, FAXP_DK, 1, 0, 32);
    hmx_interleave_rows_to_tiles(p->kt, K, 32, FAXP_DK, FAXP_DK, 0, 32);
    memset(p->st, 0, 2048);
    atomic_store(&p->done, 0);
}
static inline void faxp_report(const struct faxp * p, uint32_t * o) {
    const uint8_t * b = (const uint8_t *) p->st; const uint16_t * h = (const uint16_t *) p->st;
    uint32_t f = 2166136261u; for (int i = 0; i < 2048; i++) { f ^= b[i]; f *= 16777619u; }
    o[0] = f; o[1] = h[0] | ((uint32_t) h[1] << 16); o[2] = h[517] | ((uint32_t) h[1023] << 16);
}
