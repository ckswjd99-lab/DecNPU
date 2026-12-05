#pragma once
#include <stdint.h>
typedef uintptr_t qurt_addr_t;
#define QURT_MEM_CACHE_FLUSH 0
#define QURT_MEM_CACHE_INVALIDATE 1
#define QURT_MEM_CACHE_FLUSH_INVALIDATE 2
#define QURT_MEM_DCACHE 0
static inline int qurt_mem_cache_clean(qurt_addr_t a, uint32_t n, int op, int t) { (void) a; (void) n; (void) op; (void) t; return 0; }
