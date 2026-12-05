// the headers the GEMV / fixed kernels of memdec-kern.h need (matmul-ops.c includes them in this order)
#pragma once
#include <math.h>
#include <string.h>
#include "../hvx-utils.h"
#include "../hvx-arith.h"
#include "../hvx-reduce.h"
#define QK_Q8_0_TILED 128   // htp-ops.h
static const uint8_t __attribute__((aligned(128))) kvalues_iq4nl_lut[128] = { 0 };   // only used by the IQ4/MXFP4 kernels of the header, never called here
static const uint8_t __attribute__((aligned(128))) kvalues_mxfp4_lut[128] = { 0 };
static const uint8_t __attribute__((aligned(128))) expand_x32_e8m0[128] = { 0 };
#include "../hvx-mm-kernels-tiled.h"
#include "../memdec-kern.h"
