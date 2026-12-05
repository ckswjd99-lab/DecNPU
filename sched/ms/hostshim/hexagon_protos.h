#pragma once
static inline HVX_Vector Q6_V_vsplat_R(uint32_t x) { HVX_Vector v; for (int i = 0; i < 128; i++) v.b[i] = (uint8_t) (x >> (8 * (i & 3))); return v; }
