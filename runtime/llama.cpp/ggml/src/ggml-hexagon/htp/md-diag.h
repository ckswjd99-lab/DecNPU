#pragma once
// MDHANGMARK thread diagnostics: an unbounded wait that spins for ~2^26 iterations records (thread, site, three values) in a host-visible table of the
// batch buffer (response words, WORDS-1500 ..), so a hang dump can say which thread waits on what. Off (md_diag_res == NULL) unless the hang marker is on.
#include "md-hot.h"   // MD_HOTZ
#include <stdint.h>
#include <stdatomic.h>
#include <qurt.h>
#include <qurt_hvx.h>
#include <HAP_perf.h>

extern volatile uint32_t * md_diag_res;   // 16 slots x 8 words: tid, site, a, b, c, qtimer, count, 0

enum { MD_DS_DMA_POP = 1, MD_DS_WQ_MAIN = 2, MD_DS_WQ_IDLE = 3, MD_DS_WQ_BARRIER = 4, MD_DS_WQ_HOOK = 5, MD_DS_HMX_POP = 6, MD_DS_GEMV_CONS = 7, MD_DS_GEMV_ARR = 8, MD_DS_WQ_WORKER_JOB = 9,
       MD_DS_HMXL_ENTER = 20, MD_DS_HMXL_EXIT = 21, MD_DS_HMXF_ENTER = 22, MD_DS_HMXF_EXIT = 23, MD_DS_HMXT_IDLE = 24, MD_DS_HMXT_FUTEX = 25, MD_DS_HMXPUSH = 26, MD_DS_HMXPOP_ENTER = 27,
       MD_DS_WQJ_ENTER = 28, MD_DS_WQJ_EXIT = 29, MD_DS_DQ_START = 30, MD_DS_DQ_TASK = 31, MD_DS_DQ_TILE = 32, MD_DS_DQ_DONE = 33,
       MD_DS_PFW_SEQ = 34, MD_DS_PFW_DESC = 35, MD_DS_PF_FAIL = 36, MD_DS_GEMV_TILE = 37, MD_DS_AGENT = 38, MD_DS_ARM_STAGE = 39, MD_DS_EMBD_TILE = 40, MD_DS_CONV = 41, MD_DS_Q_WSW = 42, MD_DS_Q_WHW = 43, MD_DS_Q_AGENT = 44 };

extern volatile uint32_t md_spin_yield;   // MDSPINYIELD: long-spinning waiters give their hardware thread back (qurt_sleep 20 us) so a preempted sibling can run
#define MD_SPIN_YIELD(cnt) do { if (__builtin_expect(md_spin_yield != 0, 0) && (((cnt) & 0x3fffu) == 0x3fffu)) qurt_sleep(20); } while (0)
extern volatile uint32_t md_wq_old;   // MDWQOLD: the previous work-queue protocol (idx_read / idx_write, jobs run for every seqn change)
extern volatile uint32_t md_wait_np;   // (GGML_HEXAGON_MDWAITNP, A/B): consumer tile waits of the stream engine without dmpoll: 1 = pause(#4) per spin, 2 = bare spin on the done bit (the consumers do not own the agent chain; not for plans whose agent computes tiles)
extern volatile uint32_t md_wait_dmpoll;   // MDWAITDMPOLL: waiters that own DMA chains (main thread at the work-queue barrier / HMX pop) keep executing dmpoll so a chain stopped on a UDMA exception (TLB miss) is serviced
#define MD_WAIT_DMPOLL() do { if (__builtin_expect(md_wait_dmpoll != 0, 0)) { asm volatile(" r0 = dmpoll" ::: "r0", "memory"); } } while (0)
#define MD_DIAG_MASK 0xfffu
// Bounded-wait watchdog: every spin wait that uses MD_SPIN_DIAG checks, every 4096 iterations, how long this wait has been
// running; beyond MD_WD_TICKS (10 s of qtimer, 19.2 MHz) the DSP dies with a reason (FARF "memdec WAIT WATCHDOG site .." + abort, the host sees a DSP
// error instead of a silent hang). Idle waits of the work queue / HMX worker between jobs (sites WQ_IDLE, HMXT_IDLE) are legitimate and not bounded.
#define MD_WD_TICKS (19200000ull * 10)
void md_wait_watchdog(uint32_t cnt, uint32_t site, uint32_t a, uint32_t b, uint32_t c);
void md_wait_fatal(uint32_t site, uint32_t a);
// the same bound for waits that do not use MD_SPIN_DIAG: t0 is a local of the wait (0 at the start), site = file base + source line
#define MD_WD(t0, site, a) do { const uint64_t md_wd_n_ = HAP_perf_get_qtimer_count(); if (!(t0)) (t0) = md_wd_n_; else if (md_wd_n_ - (t0) > MD_WD_TICKS) md_wait_fatal((site), (a)); } while (0)
#define MD_SPIN_DIAG(cnt, site, a, b, c) do { MD_SPIN_YIELD(cnt); if (__builtin_expect(((++(cnt)) & MD_DIAG_MASK) == 0, 0)) { md_diag((site), (a), (b), (c)); if ((site) != MD_DS_WQ_IDLE && (site) != MD_DS_HMXT_IDLE) md_wait_watchdog((cnt), (site), (a), (b), (c)); } } while (0)

static inline void md_diag4(uint32_t site, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    volatile uint32_t * t = md_diag_res;
    if (!t) return;
    const uint32_t tid = (uint32_t) qurt_thread_get_id();
    uint32_t i = 0;
    for (; i < 16; i++) {
        uint32_t cur = t[i * 8];
        if (cur == tid) break;
        if (cur == 0) { uint32_t z = 0; if (atomic_compare_exchange_strong((_Atomic uint32_t *) &t[i * 8], &z, tid)) break; if (z == tid) break; }
    }
    if (i == 16) return;
    volatile uint32_t * s = &t[i * 8];
    s[1] = site; s[2] = a; s[3] = b; s[4] = c; s[5] = (uint32_t) HAP_perf_get_qtimer_count(); s[6]++; s[7] = d;
    qurt_mem_cache_clean((qurt_addr_t) s, 32, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
}
MD_HOTZ
static inline void md_diag(uint32_t site, uint32_t a, uint32_t b, uint32_t c) { md_diag4(site, a, b, c, 0); }
// fixed table slot (not tied to a thread): the last value written survives until the host dumps the table at a hang
extern uint32_t md_diag_keep[16][8];   // DSP-side shadow: the table is cleared at every batch, the fixed slots are copied back
MD_HOTZ
static inline void md_diag_fixed(uint32_t slot, uint32_t site, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    volatile uint32_t * t = md_diag_res;
    if (slot >= 16) return;
    { uint32_t * k = md_diag_keep[slot]; k[0] = 0x41000000u | slot; k[1] = site; k[2] = a; k[3] = b; k[4] = c; k[5] = (uint32_t) HAP_perf_get_qtimer_count(); k[6]++; k[7] = d; }
    if (!t) return;
    volatile uint32_t * s = &t[slot * 8];
    s[0] = 0x41000000u | slot; s[1] = site; s[2] = a; s[3] = b; s[4] = c; s[5] = (uint32_t) HAP_perf_get_qtimer_count(); s[6]++; s[7] = d;
    qurt_mem_cache_clean((qurt_addr_t) s, 32, QURT_MEM_CACHE_FLUSH, QURT_MEM_DCACHE);
}
