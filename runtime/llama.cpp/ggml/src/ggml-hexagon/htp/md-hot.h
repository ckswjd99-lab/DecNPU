#ifndef MD_HOT_H
#define MD_HOT_H
// HOT (layout-hot): the functions of the decode hot loops (stream agent, DMA issue, worker / HMX queues, GEMV and lm_head consumers, GDN) live in
// their own text sections ".text.hot.md.<NNN>". hexagon-link puts .text.hot* input sections at the start of .text, and the skel links with
// --sort-section=name, so they sit there in NNN order behind a 4 KiB aligned anchor: their addresses (and I-cache sets) no longer move when
// unrelated code grows. Measured cause (Edge, Qwen3.5-0.8B@256): 12.9 KB of dead code elsewhere doubled the I-cache demand misses of the
// lm_head phase (PMU 0x12: 5.0k -> 10.5k per op) and cost +0.03 ms per step.
#define MD_HOT(n)    __attribute__((section(".text.hot.md." #n)))
#define MD_HOT_ANCHOR __attribute__((section(".text.hot.md.000"), aligned(4096), used, noinline))
// the functions with lines resident in L2 after a decode step (line residency probe, Qwen3-0.6B@256 on v75 + v79, >= 3 lines)
// go into one section right behind the HOT block, so the per-step code is one contiguous range (set spread uniform, no hot lines between cold code)
// CL (merge into main): build-time opt-, default OFF so the default build keeps the main text layout. Enable with the environment
// variable GGML_HEXAGON_MD_HOTZ_LAYOUT set at CMake configure time of the HTP skel (htp/CMakeLists.txt defines MD_HOTZ_LAYOUT=1).
#ifdef MD_HOTZ_LAYOUT
#define MD_HOTZ      __attribute__((section(".text.hot.md.900")))
#else
#define MD_HOTZ
#endif
#endif
