#ifndef HEX_ORD_H
#define HEX_ORD_H
// (plan step.ord, HTP_TAIL_ORD): handoff ordering by construction.
// syncht waits for memory transactions that are outstanding; a vector store still queued in the HVX coprocessor has not issued and is not covered.
// hex_hvx_drain() creates a true data dependence of the scalar core on a NEW vector store: a VMEM store to an aligned stack slot followed by a scalar load of
// the same bytes (same-thread store -> load, ordered by the architecture). The HVX queue executes in order, so every earlier vector memory operation of this
// thread has executed when the load returns; the following syncht then waits for them to be complete and globally observable. Only on threads that own an HVX
// context (the v75 scalar agent thread must never call it: an HVX instruction there faults, which is fatal, not silent).
#include "md-hot.h"   // MD_HOTZ
#include <stdint.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <qurt_thread.h>
extern volatile uint32_t md_ord, md_pubfence, md_relfence;
extern volatile uint32_t md_ord_norel;        // HTP_F2_ORDNOREL: no drain at consumer-read releases
extern volatile uint32_t md_ord_agent_tid;    // qurt thread id of the v75 scalar agent (no HVX context), 0 = none
extern volatile uint32_t md_ord_violation;    // step.ord: an HVX drain was requested on the scalar agent thread (not executed): the batch ends with step failure 44
// The vector instructions live ONLY in this out-of-line function: inlined, the compiler hoisted the vsplat + vector store into the prologue of the calling
// function (work_queue_thread), so every work-queue thread, including the v75 scalar agent, executed HVX at its start (the agent then waits for an HVX unit: hang).
MD_HOTZ
static __attribute__((noinline)) void hex_hvx_drain_impl(void) {
    HVX_Vector slot __attribute__((aligned(128)));
    *(volatile HVX_Vector *) &slot = Q6_V_vsplat_R(0x5a5a5a5a);
    (void) *(volatile uint32_t *) &slot;
}
MD_HOTZ
static inline void hex_hvx_drain(void) {
    if (__builtin_expect(md_ord_agent_tid != 0, 0) && (uint32_t) qurt_thread_get_id() == md_ord_agent_tid) {   // never execute HVX on the scalar agent: QuRT would block it for an HVX unit (hang); record and die at the batch end
        md_ord_violation = 1;
        return;
    }
    hex_hvx_drain_impl();
}
// publish of data this thread stored (HVX thread): drain + syncht under step.ord, syncht under step.pub_fence
static inline void hex_ord_pub(void) {
    if (__builtin_expect(md_ord != 0, 0)) { hex_hvx_drain(); asm volatile("syncht" ::: "memory"); }
    else if (__builtin_expect(md_pubfence != 0, 0)) asm volatile("syncht" ::: "memory");
}
// release of a cell this thread read (HVX thread): drain + syncht under step.ord, syncht under step.release_fence
static inline void hex_ord_rel(void) {
    if (__builtin_expect(md_ord != 0 && md_ord_norel == 0, 0)) { hex_hvx_drain(); asm volatile("syncht" ::: "memory"); }
    else if (__builtin_expect(md_relfence != 0, 0)) asm volatile("syncht" ::: "memory");
}
// publish on a thread without HVX work (HMX worker): syncht only
static inline void hex_ord_pub_nohvx(void) {
    if (__builtin_expect((md_ord | md_pubfence) != 0, 0)) asm volatile("syncht" ::: "memory");
}
// release / publish on the scalar agent thread (its reads are DMA completions polled by the scalar core): syncht only, never HVX
static inline void hex_ord_rel_scalar(void) {
    if (__builtin_expect((md_ord | md_relfence) != 0, 0)) asm volatile("syncht" ::: "memory");
}
// VA / item 2: HVX stores into VTCM followed by a UDMA read of that VTCM (same thread): the stores have executed (data dependence) and are complete
// (syncht) before the descriptor is issued. Unconditional (not a plan option). Never on the scalar agent (hex_hvx_drain records a violation instead).
static inline void hex_vtcm_dma_fence(void) {
    hex_hvx_drain();
    asm volatile("syncht" ::: "memory");
}
// drain only (before a syncht that is already unconditional)
static inline void hex_ord_drain(void) {
    if (__builtin_expect(md_ord != 0, 0)) hex_hvx_drain();
}
#endif
