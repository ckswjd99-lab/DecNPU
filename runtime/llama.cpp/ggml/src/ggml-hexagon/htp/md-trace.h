// memdec debug trace mode (plan key diag.trace, md_tail bit HTP_TAIL_TRACEQ): one decode step is recorded as compact events with the core cycle counter (c15:14), the buffer is
// handed to the host in chunks of result records (170) by the batches that follow. Events are 2 words: [t cycles] [kind | arg << 8 | id << 16].
#pragma once
#include <stdatomic.h>
#include <stdint.h>
#include "hex-utils.h"

#define MD_TRC_CAP     320000u   // events (8 B each, 2.6 MB of .bss); 4B n_kv 256: ~110k events per step before the OB WAIT / AGB events, which overflowed 150k
#define MD_CK_STEPS_L  100u      // light guard mode: batches recorded (about 60 stamps per batch)
#define MD_CK_STEPS_E  400u      // events-only full-window guard mode (HTP_TAIL_CKE): batches recorded, each dumped in its own response
#define MD_CK_STEPS    80u       // guard mode (HTP_TAIL_CK): batches recorded before the dump (about 430 stamps = 860 words per decode batch)
#define MD_TRC_TARGET  40u       // the 40th decode-sized batch is recorded (steady state: the stream has been continued for dozens of steps)

enum {
    TE_BATCH = 1,   // handler entry (id 0)
    TE_QT,          // qtimer low 32 bits (calibration of the cycle counter), arg 0 = batch start, 1 = end
    TE_LOOP0,       // op loop begins
    TE_OP_S, TE_OP_E,   // id = graph op, main thread
    TE_OPS_END,     // op loop ended
    TE_POST_A,      // after md_pf_batch_end
    TE_END,         // before the result records are written
    TE_JOB_S, TE_JOB_E,   // worker job of a table op (GEMV / conv / FA unit / GDN): id = graph op, arg = worker
    TE_UNIT_E,      // SEGEND of the worker's unit: id = graph op, arg = worker
    TE_BLK,         // blocked cycles of the unit (t field holds the cycles): id = graph op, arg = worker
    TE_ISS,         // descriptor issued by the agent: id = ordinal (low 16 bits), arg 1 = write-back
    TE_DONE,        // descriptor completion seen by the agent: id = ordinal (low 16 bits)
    TE_PB,          // batch prologue stamp of the step engine: id = 0 enter, 1 commit loop done, 2 q_begin enter, 3 memsets done, 4 gops loop done, 5 exit
    TE_FORK,        // planned GEMV op: main thread is about to start the work-queue job (after prep and md_gemv_setup): id = graph op
    TE_WK,          // worker enters the job (quantization of the activation first): id = graph op, arg = worker
    TE_QB,          // worker passed the barrier after the quantization, enters the tile consumer: id = graph op, arg = worker
    TE_TILE,        // worker 1 only: per tile, arg 0 before the cursor, 1 after the cursor, 2 after the tile call; id = graph op
    TE_PRQ,         // proc_op_req stages (main thread): id = graph op, arg 0 entry, 1 after the input flush, 2 after the output dirty marking (before execute_op)
    TE_STEAL,       // agent computes a claimed tile: id = item, arg 0 start / 1 end
    TE_FAPH,        // FA op phases: id = graph op, arg = phase << 4 | worker: 0 worker enters the job, 2 after md_fa_sh_prologue, 3 after the body, 1 job returns; main thread (worker 7): 0x70 op entry, 0x71 before the job, 0x72 after the job, 0x73 op end
    TE_FAPH2,       // FA phases of the HMX path: id = graph op, arg = phase << 5 | edge << 3 | worker (phase 0 k interleave, 1 v interleave, 2 q load, 3 store, 4 softmax, 5 all-prep; edge 0 main before / 1 after the job, 2 worker enters / 3 leaves)
    TE_CK,          // guard mode (plan diag.ck): t field = checksum, arg = class (1 op output, 2 GDN state slot read by the op (sampled, after an invalidate), 3 FA K rows below the newest valid position (per head), 4 the same for V, 6 K rows from the first masked position on, 7 the same for V, 5 batch marker (value = batch counter)) | 0x80 when a non-finite float was found, id = graph op
    TE_WAIT,        // (diag.trace): a wait that blocked, emitted at its begin and (arg | 0x80) at its end: id = counter or completion ordinal (low 16 bits), arg = thread (0..6, 7 = main) | type << 4
                    //   (type 1 = consumer waits for an agent-chain completion (CONSUMEW), 2 = WAIT_SW on a counter, 3 = WAIT_HW on an ordinal, 4 = main-program WAIT_HW (SD static rows))
    TE_AGB,         // (diag.trace): the agent returned from a hook call blocked (emitted when (reason, pc) changes): arg = reason (1 counter wait, 2 ordinal wait, 3 descriptor ring full, 5 in-flight cap, 6 FA pause)
                    //   id = index of the agent-program instruction it blocks at (apc / 4, low 16 bits); the block ends at the next ISS or AGB (reason 0 = unblocked without an issue)
};

struct md_trc { atomic_uint n; atomic_bool live; uint32_t enabled, state, steps, dump_w; uint32_t blk[8]; uint32_t ck, nops, ckc[3]; };   // ckc: cycles spent in the stamps of the batch (GDN pre, FA pre, post)   // ck: guard mode records checksum stamps of every batch (MD_CK_STEPS batches), then dumps   // state: 0 idle, 1 recording, 2 dumping, 3 done
extern struct md_trc md_trc;
extern uint32_t md_trc_buf[2 * MD_TRC_CAP];

static inline void md_te(uint32_t kind, uint32_t id, uint32_t arg, uint32_t t) {
    const uint32_t i = atomic_fetch_add_explicit(&md_trc.n, 1, memory_order_relaxed);
    if (i < MD_TRC_CAP) { md_trc_buf[2 * i] = t; md_trc_buf[2 * i + 1] = kind | ((arg & 0xff) << 8) | (id << 16); }
}
#define MD_TE(kind, id, arg) do { if (__builtin_expect(atomic_load_explicit(&md_trc.live, memory_order_relaxed), 0)) md_te((kind), (id), (arg), (uint32_t) hex_get_cycles()); } while (0)
#define MD_TRC_LIVE() (__builtin_expect(atomic_load_explicit(&md_trc.live, memory_order_relaxed), 0))

struct htp_context; struct htp_tensor; struct htp_op_desc;
void     md_trc_batch_begin(struct htp_context * ctx, uint32_t n_ops);   // arms the recording at the TARGET-th decode-sized batch (n_ops >= 200)
void     md_trc_batch_end(bool dumpable);                                         // stops the recording, starts the dump
uint32_t md_trc_dump(uint32_t * res, uint32_t w, uint32_t wmax);          // appends chunk records (170) and the header (171); returns the new word index

// guard mode (plan diag.ck, md_tail bit HTP_TAIL_CK): checksum + finiteness stamps of op outputs, the recurrent state slot read by every GDN op and the K/V views read by every FA op, one stamp per event
// self-checks of the GDN state records (light and full guard mode): the consumer samples the ring-resident record (VTCM) when it starts and when it ends the op; the main thread samples the DDR slot the record
// was read from (same positions). A mismatch is reported as an event: class 12 (0x80) ring copy != DDR slot (arg: head in the value), 13 ring checksum, 14 DDR checksum; class 15 (0x80) the DDR slot read now != the record the
// consumer left in the ring at the end of the previous step (write-back lost or altered), 16 ring-end checksum, 17 DDR checksum; class 18 (0x80) an input tensor of the GDN op changed during the op, 19 input checksum (src 0..4).
extern volatile uint32_t md_ck_rank, md_ck_on, md_gdn_mm, md_gdn_st, md_gdn_n;   // GDN kernel check (HVX store -> scalar load): scalar read of delta[i] != the lane of the vector just stored (mm), of which equal to the previous group's lane (st), checks (n)
extern uint32_t md_ck_ring_pre[64], md_ck_ring_end[64][64];
uint32_t md_ck_rec_sample(const void * rec, uint32_t bytes);
void md_ck_pre(struct htp_context * ctx, const struct htp_tensor * tens, const struct htp_op_desc * ops, uint32_t i);    // before op i
extern uint32_t md_ckw_wlo[512], md_ckw_whi[512], md_ckw_olo[512], md_ckw_ohi[512], md_ckw_n[512], md_ckw_chg[512];   // ck mode 6: per GEMV op sums of the mixed tile hashes (weights as read from the ring, outputs before the store), tile count, tiles whose ring bytes changed during the dot product
uint64_t md_ckw_pre(const uint8_t * tile, uint32_t bytes);
void md_ckw_done(uint32_t op, uint32_t t, uint64_t wpre, const uint8_t * tile, uint32_t bytes, const float * tmp, uint32_t valid, const uint8_t * act, uint32_t act_bytes);
void md_ck_in_all(struct htp_context * ctx, const struct htp_tensor * const * src, uint32_t i);   // mode 5: cache view vs DMA view of all inputs of op i
void md_ck_gdn_in(struct htp_context * ctx, const struct htp_tensor * const * src, uint32_t opcode, uint32_t i);   // after the op prologue, before the consumers start
void md_ck_post(struct htp_context * ctx, const struct htp_tensor * tens, const struct htp_op_desc * ops, uint32_t i);   // after op i
extern uint32_t md_ck_got[48], md_ck_exp[48];   // guard coverage: stamps / events recorded per class in this batch, and the number the hooks decided were due (compared at the last op: a missing instrument ends the batch)
static inline void md_ck_te(uint32_t arg, uint32_t id, uint32_t v) {   // single writer (the main thread)
    if ((arg & 0x7fu) < 48u) md_ck_got[arg & 0x7fu]++;
    const uint32_t i = atomic_load_explicit(&md_trc.n, memory_order_relaxed);
    if (i < MD_TRC_CAP) { md_trc_buf[2 * i] = v; md_trc_buf[2 * i + 1] = TE_CK | ((arg & 0xff) << 8) | (id << 16); }
    atomic_store_explicit(&md_trc.n, i + 1, memory_order_relaxed);
}
