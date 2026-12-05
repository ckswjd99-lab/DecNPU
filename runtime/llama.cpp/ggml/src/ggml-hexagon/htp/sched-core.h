#pragma once
// Schedule interpreter core: executes the per-thread programs exported by sched/tools/schedir/export.py.
// The core is the same code on the DSP (md-sched.c, real DMA queue) and on the host (sched/tools/schedir/host_interp.c, emulated DMA engine);
// everything hardware-specific goes through struct sc_env. Instruction = 4 x u32 (op, a, b, c).
#include <stdint.h>
#include <stdbool.h>
#include <stdatomic.h>

enum { SC_END = 0, SC_WAIT_SW = 1, SC_WAIT_HW = 2, SC_SIGNAL = 3, SC_DMA = 4, SC_CONSUME = 5, SC_DMA2D = 6, SC_CONSUME2 = 7 };   // SC_CONSUME2: the consumer calls the kernel hook with the item index   // SC_DMA: 1-D descriptor, SC_DMA2D: 2-D descriptor with 576 B rows
#define SC_MAX_THREADS 8

struct sc_env {
    uint8_t * ring;                       // ring memory (VTCM)
    const uint8_t * src;                  // source memory (DRAM)
    uint32_t nthreads, verify, agent_only;   // agent_only: probe mode, only the agent program runs and it skips its waits (pure DMA issue rate)
    atomic_uint ctr[SC_MAX_THREADS];      // software counters, one producing thread each
    atomic_uint issued;                   // DMAs pushed by the agent (counts from 1)
    atomic_uint completed;                // DMAs completed, published by the chain owner (the only reader of the descriptor ring): consumers never poll descriptors
    atomic_uint bad[SC_MAX_THREADS];
    atomic_uint abort_site;               // 0x80000000 | site after a bounded wait ran out
    uint32_t nwait[SC_MAX_THREADS], nsig[SC_MAX_THREADS];
    void * user;                          // adapter state
    // adapter hooks
    bool (*dma_push)(void * user, uint32_t thread, uint8_t * dst, const uint8_t * src, uint32_t bytes, uint32_t row);   // row 0: 1-D descriptor, else 2-D with rows of `row` bytes; false: the chain's ring is full
    uint32_t (*retire)(void * user, uint32_t thread);      // agent: retire completed descriptors, returns the number of DMAs completed so far (in-order completion)
    void (*pause)(void * user);                            // spin backoff
    void (*consume)(void * user, uint32_t thread, uint32_t ring_off, uint32_t bytes, uint32_t item);   // real kernel on the ring slot of an item
    void (*delay)(void * user, uint32_t thread);           // host test hook: random delay in the middle of a consume (exposes early slot reuse); NULL on the DSP
    void (*poll)(void * user, uint32_t thread);            // agent: service the chain while waiting (dmpoll)
    uint64_t (*now)(void * user);                          // ticks
    uint64_t timeout_ticks;
};

static inline bool sc_timeout(struct sc_env * e, uint64_t * t0, uint32_t site) {
    const uint64_t n = e->now(e->user);
    if (!*t0) { *t0 = n; return atomic_load(&e->abort_site) != 0; }
    if (n - *t0 > e->timeout_ticks) { atomic_store(&e->abort_site, 0x80000000u | site); return true; }
    return atomic_load(&e->abort_site) != 0;
}

static inline void sc_run_thread(struct sc_env * e, uint32_t ti, const uint32_t * prog, uint32_t nwords) {
    const uint32_t * pc = prog, * end = prog + nwords;
    const bool agent = ti == e->nthreads - 1;
    if (e->agent_only && !agent) return;
    uint32_t bad = 0;
    while (pc < end) {
        const uint32_t op = pc[0], a = pc[1], b = pc[2], c = pc[3];
        pc += 4;
        if (op == SC_END) break;
        if (e->agent_only && (op == SC_WAIT_SW || op == SC_WAIT_HW)) continue;
        if (op == SC_WAIT_SW) {
            uint64_t t0 = 0;
            while ((int32_t) (atomic_load_explicit(&e->ctr[a], memory_order_acquire) - b) < 0) {
                if (agent) { e->poll(e->user, ti); atomic_store_explicit(&e->completed, e->retire(e->user, ti), memory_order_release); }
                else e->pause(e->user);
                if (sc_timeout(e, &t0, 100 + ti)) goto out;
            }
            e->nwait[ti]++;
        } else if (op == SC_WAIT_HW) {
            uint64_t t0 = 0;   // the completion counter replaces issued + done bit: the owner publishes it after retiring descriptors
            while (atomic_load_explicit(&e->completed, memory_order_acquire) < a) {
                if (agent) { e->poll(e->user, ti); atomic_store_explicit(&e->completed, e->retire(e->user, ti), memory_order_release); }   // the owner itself waits on its chain: it must retire to see the completion
                else e->pause(e->user);
                if (sc_timeout(e, &t0, 300 + ti)) goto out;
            }
            e->nwait[ti]++;
        } else if (op == SC_SIGNAL) {
            atomic_store_explicit(&e->ctr[a], atomic_load_explicit(&e->ctr[a], memory_order_relaxed) + 1, memory_order_release);   // one producer per counter
            e->nsig[ti]++;
        } else if (op == SC_DMA || op == SC_DMA2D) {
            uint64_t t0 = 0;
            while (!e->dma_push(e->user, ti, e->ring + b, e->src + a, c, op == SC_DMA2D ? 576u : 0u)) {
                e->poll(e->user, ti);   // a full ring may hold a stalled descriptor: only the owner's poll resolves it
                atomic_store_explicit(&e->completed, e->retire(e->user, ti), memory_order_release);
                if (sc_timeout(e, &t0, 400)) goto out;
            }
            atomic_store_explicit(&e->issued, atomic_load_explicit(&e->issued, memory_order_relaxed) + 1, memory_order_relaxed);
            atomic_store_explicit(&e->completed, e->retire(e->user, ti), memory_order_release);
        } else if (op == SC_CONSUME2) {
            e->consume(e->user, ti, a, b, c);
        } else if (op == SC_CONSUME) {
            const volatile uint32_t * x = (const volatile uint32_t *) (e->ring + a);
            const uint32_t nw = b / 4;
            if (e->verify == 2) { /* DMA flow only: no consumer work */ }
            else if (e->verify) {
                const uint32_t * y = (const uint32_t *) (e->src + c);
                for (uint32_t i = 0; i < nw; i++) { bad += x[i] != y[i]; if (e->delay && (i & 1023) == 1023) e->delay(e->user, ti); }
            } else {
                uint32_t s = 0;
                for (uint32_t i = 0; i < nw; i += 32) s += x[i];
                bad += (s == 0x12345678u);
            }
        }
    }
    if (agent) {   // the chain owner keeps servicing its chain until every issued DMA completed (a stalled descriptor needs the owner's poll)
        uint64_t t0 = 0;
        const uint32_t n = atomic_load(&e->issued);
        while (n && atomic_load(&e->completed) < n) { e->poll(e->user, ti); atomic_store_explicit(&e->completed, e->retire(e->user, ti), memory_order_release); if (sc_timeout(e, &t0, 500)) break; }
    }
out:
    atomic_store(&e->bad[ti], bad);
}
