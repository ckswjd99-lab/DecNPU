#ifndef HTP_MD_STEP_H
#define HTP_MD_STEP_H
// Schedule-driven decode step: the weight / K-V stream of one decode batch is executed from the tables generated
// sched/tools/schedir (export_step.py -> step_table.h): the agent runs its program (DMA issue, waits on the consumers' release counters), every worker runs its
// own program segment by segment (one segment per planned op: waits on the DMA completion counter, consumes items, signals releases). Nothing here knows records,
// publish flags or release flags. Enabled by HTP_TAIL_STEP (plan key stream.sched); the old record protocol is not used for a batch that runs in this mode.
#include <stdint.h>
#include <stdbool.h>
#include <stdatomic.h>

struct htp_context;
#define MD_SS_MAXITEMS 65536   // items of one step (Llama-3.2-3B: 28,424; Qwen3.5-4B: 44,177; md_q_bind refuses a table beyond it)
#if __HVX_ARCH__ == 75
#define MD_SS_NW 4   // v75: 4 HVX contexts consume, the DMA agent is the extra scalar thread (threads.agentx); static-asserted against the table in md-step.c
#else
#define MD_SS_NW 5   // v79: 6 HVX contexts = 5 workers + the agent (static-asserted against the table in md-step.c)
#endif

#include "htp-ops.h"   // HTP_TAIL_STEP

struct md_ss_ctr { atomic_uint v; uint32_t pad[31]; };

extern volatile uint8_t md_ss_tron[8];   // FA phase trace gate (md-step.c)
struct md_ss {
    volatile bool run;                      // a batch runs in schedule mode (agent steps its program, consumers use the cursors)
    bool          bound;                    // tables bound to the plan of the current batch layout
    volatile bool live;                     // xcont: the agent's stream program is running (between steps it prefetches the head of the next step and parks at the begin wait)
    atomic_uint   drop_req, dropped;        // explicit release of a stream whose continuation will not come (md_ss_drop)
    uint32_t      nrel;                     // steps since the fresh start (workers: counter shifts nrel * step_ctr_t, ordinals nrel * STEP_NITEMS)
    int32_t       anrel;                    // the agent's own step index (-1 while it runs the synthetic tail of a fresh start)
    uint32_t      n_cont, n_fresh, n_drop, n_alias;  // statistics: continued steps, fresh starts, explicit releases
    uint32_t      bound_id;                 // host batch id the sources were bound for
    uint64_t      src_hash;                 // task 2.5: hash of the weight / K/V source addresses the items were bound to; recomputed at every bind of the same plan id
    uint8_t *     ring;                     // VTCM ring base (pf->ring)
    uint32_t      agent;                    // agent thread id
    struct md_ss_ctr ctr[8];                // counters: workers 0..4, agent 5, main 6 (begin = 1, stop = 2)
    uint8_t       pad_c[128];
    atomic_uint   completed;                // DMAs completed (published by the agent, the owner of the chain)
    uint32_t      fail_a, fail_b, fail_c, fail_d;           // arguments of the first failure (reported to the host in every response while abort_site is set)
    atomic_uint   abort_site;               // nonzero after a bounded wait ran out or a table check failed
    atomic_uint   done;                     // the agent reached the end of its program
    volatile uint32_t fa_fixmask;           // plan kernels.fa_early: bit b = block b of the running FA holds a row of this step's SET_ROWS (set by the FA op before its job; of other blocks is skipped)
    uint8_t       pad_a[128];
    uint32_t      issued, popped, apc;      // agent private (own cache lines: workers never read them)
    uint32_t      inflight_b, qcap, n_blocked_cap;   // task 2.4a: item bytes issued and not yet popped; stream.qcap (0 = off); issues deferred by the cap
    uint16_t      iss_item[4096];           // item id of the issue with sequence number n (n & 4095), to subtract its bytes at the pop
    uint8_t       pad_b[128];
    uint32_t      wpc[8], wseg[8];          // worker cursors (word index into the program, segments passed)
    uint8_t       pad_d[128];
    uint32_t      n_items;
    // static rows in the stream placement, consumed by main-thread actions
    uint16_t      st_tidx[MD_SS_MAXITEMS];        // static row item -> tensor index (bound)
    uint16_t      st_item[512];                   // consumer op -> static row item + 1 (0 = none)
    uint16_t      st_nrm[512];                    // consumer op -> its norm op
    uint32_t      st_fold;                        // last op the runtime folded (0xffffffff = none)
    uint32_t      msw_idx; uint64_t msw_orig; bool msw_on; struct htp_tensor * msw_tens;   // the tensor pointed into the ring for the running action
    uint32_t      n_mcons;
    uint32_t      t_gop[128];               // qtimer (low 32 bit) at which the DMA of the last item of planned op g completed in the running step (diagnostic)
    uint32_t      gop_cur;                  // next planned op whose completion time is awaited (agent)
    uint32_t      t_begin;                  // qtimer at the begin of the running step
    uint32_t      t_fail;                   // qtimer (low 32 bit) at the first failure of the step
    atomic_uint   inj_fired;                // declared diagnostic: the injected failure fired (once per fresh start)
    uint64_t      h_last;                   // MDDECT: qtimer at the previous agent hook call (0 = none yet in this step)
    uint32_t      h_bin[2][8];              // MDDECT: ticks spent with n descriptors in flight (issued - popped: 0, 1, 2-3, 4-7, 8-15, 16-31, 32-63, 64+), [0] layers, [1] lm_head
    uint64_t      t_begin_q;
    uint32_t      t_op[400];                // MDDECT: qtimer ticks after the begin of the step at the end of op i (first 400 ops;: was 64, the tail ops of the 341-op 3B step were not recorded)
    uint32_t      h_ev_item[32], h_ev_t[32], h_ev_n; bool h_low;   // MDDECT: edges into the nearly-dry state: issued count and time since the begin of the step
    uint32_t      h_dry[8];                 // MDDECT: ticks with <= 3 descriptors in flight by the class of the streaming op (gop % 5: qkv+K/V, FA, wo, gate_up, down), 5 = first op, 6 = lm_head
    uint32_t      h_calls, h_tile_ticks, h_tile_n;   // MDDECT: agent hook calls, ticks inside agent tile consumes, number of tiles
    uint32_t      n_steal;                  // tiles computed by the agent as a dynamic sixth consumer (statistics)
    const struct md_qtab * q;               // Qwen3.5 table of the running stream (md-q35.c); NULL: the compile-time Llama table (md-step.c)
    uint64_t      src[MD_SS_MAXITEMS];             // DSP address of the source of every item (bound)
    uint8_t       form[MD_SS_MAXITEMS];            // 1 = 2-D descriptor with 576-B rows, 0 = 1-D
    void        (*fixup)(struct htp_context * ctx, uint32_t item, void * arg);   // FA: re-read the rows this step's SET_ROWS wrote into the K/V block of `item`
    void *        fixup_arg;
    bool        (*fixup_need)(struct htp_context * ctx, uint32_t item, void * arg);   // FA: does the block of `item` hold rows of this step to re-read (FIXUPR skips the handler call when not)
    // stats
    uint32_t      n_desc, n_hook, n_blocked_wait, n_blocked_ring;
    uint32_t      a_hook_cy, a_hook_n, a_push_cy, a_push_n;   // MDDECT: agent hook calls that issued >= 1 descriptor: core cycles and descriptors issued; cycles and count of the descriptor pushes alone (record 148)
    uint32_t      w_kv_cy[8], w_kv_n[8];       // MDDECT: the same for the calls that returned a K/V item of the FA (two per block and worker; record 149)
    uint32_t      w_call_cy[8], w_call_n[8];   // MDDECT: core cycles and number of the md_ss_next calls that returned a tile without blocking (per worker)
    uint32_t      w_hw_ticks[8], w_sw_ticks[8], w_hw_n[8], w_sw_n[8];   // per worker: qtimer ticks spent blocked in WAIT_HW (DMA completion) / WAIT_SW (counters), and how many waits blocked
};
extern struct md_ss md_ss;

// Qwen3.5 engine (md-q35.c)
struct md_qtab;
#define MD_Q_CONV 0x40000000u                   // md_ss_next return: a conv unit (low bits = unit); items are < 65536
#define MD_Q_GPREP 0x20000000u                  // md_ss_next return in a GDN unit: the absorbed prep (low 16 bits = first static item + 1, 0 = tensors; bits 16..23 = item count)
#define MD_Q_GNP   0x10000000u                  // the absorbed gated norm (low 16 bits = gamma item + 1, bits 16..23 = item count)
#define MD_Q_MAXRES 512                         // resident static rows of one table (Qwen3.5-0.8B: 115)
// option 1 (plan fuse gdnprep / gnorm): per GDN planned op, the absorbed ops' tensors and parameters, bound at the table bind
struct md_qabs {
    uint16_t gdn_op, prep_op, gn_op;            // graph ops (0xffff = not absorbed)
    uint16_t t_q, t_k, t_al, t_dt, t_a, t_be;   // MD_GDNPREP src 0..5
    uint16_t t_gin, t_gw, t_z, t_gout;          // MD_GNORM src 0, 1, 2, dst 0
    uint8_t  mask;                              // 1 prep, 2 gated norm
    float    eps_q, scale_q, bias_q, eps_k, scale_k, bias_k, eps_g;
};
struct md_q {
    struct { uint32_t v; uint32_t pad[31]; } comp_c[8];   // MX (fix A): per worker, the last md_ss.completed value md_q_next_run read (own 128-B line each; reset at the stream start)
    uint32_t ver0;                              // version of the first step of the stream: its state slot is ver0 & 1 (host parity at the fresh start)
    uint64_t sb[512][2];                        // GDN planned op -> DSP address of the state row of slot 0 (cache) and slot 1 (shadow), as seen at the start of the stream
    uint32_t n_plan_bound;                      // planned ops of the batch the tables were bound to
    uint64_t t_enter, t_exit;                   // MDDECT: qtimer at the entry / exit of md_q_start_batch (batch prologue split)
    // (step bind, MDDECT records 203-206): fast-path hits / full binds of md_q_start_batch (cumulative), the miss mask of the last full bind and the OR over all of them
    // (1 not bound, 2 no table, 4 plan id 0, 8 bound id != plan id, 16 n_plan != n_plan_bound); per batch: path (1 fast, 2 full), ticks of the path part / q_begin / total;
    // workers during the bind: jobs published at entry / exit, barrier of the last job at entry / exit (> 0 = a job still runs); chain: completed / issued at entry / exit
    uint32_t bs_hit, bs_full, bs_why, bs_whyor, bs_path, bs_t[3], bs_wq[4], bs_dma[4];
    uint32_t bs_cold, bs_cal;                     // (record 220): ticks of one load of a line nobody touches (cold after the batch-end L2 clean); ticks of an empty stamp pair
    uint32_t bs_s[4];                             // ticks after bs_t0 at: the batch-kind checks (q_hvt, decode, n_ops), the table checks + miss mask, the commit decision, before q_begin
    uint32_t tb_gen, tb_ok, bs_commit;            // pf->plan_gen at the last commit of the table's tile bases, valid; fast-path batches that had to commit again (cumulative)
    uint32_t steal_hi, stamp_cost;
    uint32_t hk_c[4][4], hk_s[4][6], hk_d[4][2], hk_np, hk_ps, hk_pre, hk_post;   // debug: hook-call cost by category and segment (cycles), see md_q_agent_step
    uint32_t bw[2][8], bw2[2][4]; bool bw_done, bw_sent;
    uint32_t hvt[8][8], hvt_arm, hvt_sent;   // checked HVX compute test: result of every arm   // checked bandwidth test results per phase: moved MiB, elapsed us, slots, bad slots, bad words, persistent bad slots, first bad block, first bad word offset
    uint32_t pace_t[16], pace_bytes, pace_n; bool pace_done;   // debug: pacing replay of the lm_head list: qtimer ticks per run (2 x 6 variants), bytes, descriptors
    uint32_t inflight, qcap, ifb[4096];       // bytes issued and not yet completed, the cap (0 = none), bytes of every issued descriptor by ordinal & 4095
    uint16_t plan_of_gop[512], gdn_g[512]; uint32_t n_gdn_g;   // plan_of_gop: planned op of the table -> index into pf->plan; gdn_g: the GDN planned ops of the bound table                  // planned op of the table -> index into pf->plan
    // MDDECT diagnostics (reported as records 147-150): end time of every op (ticks after the begin of the step), time with <= 3 descriptors in flight by op class, time-weighted histogram of the descriptors in flight
    atomic_uint claim[65536]; atomic_uint claims; uint32_t stamp, steal_op, n_steal, awp; bool assist;   // agent assist (HTP_TAIL_ASSIST): per-item claim stamps, claims of the running op, tiles computed by the agent
    uint32_t st_why[8];   // MDDECT: calls of the steal attempt by outcome: 0 no tile context, 1 op is not a planned GEMV, 2 plan mismatch, 3 credit < 12, 4 all candidates claimed, 5 stolen
    uint32_t a_busy, a_push, a_npush, a_retire;   // MDDECT: ticks inside the agent hook, inside the descriptor pushes, pushes, ticks in the retire loop
    uint32_t pb[4], fa_t[20], cvop[3], post_t[2], cv_snap[3][8];   // MDDECT stamps: batch prologue (commit loop, q_begin memsets, q_begin gops loop, bind total), FA op (unit, total, n;: [3] ticks the decode HMX FA waits in its K / V / mask DMA pops, [4] pops, [5] HMX FA ops, [6] K interleave, [7] V interleave, [8] softmax + D, [9] HMX pops, [10] Q load ticks, [11] block iterations, [12] K/V/mask prefetch pushes, [13] HMX pushes, [14] slopes + 1/l build, [15] O store, [16] K/V descriptor pushes of the prefetches, [17] mask pushes of the prefetches, [18] op setup to the main loop, [19] after the main loop to the op return), conv op (total, max worker busy, n), post (batch_end, rest)
    uint32_t cv_s[8][3];                        // (MDDECT, record 222): conv thread_a split per worker: input waits (DMA pops / state copy), window + conv arithmetic, SiLU
    uint32_t cv_c[8], cv_a[8], cv_b[8], cv_n[8];   // MDDECT: conv unit per worker: ticks in the cursor (incl. the waits), thread_a, thread_b, units
    uint32_t w_next[8], w_call[8], w_ntile[8], tf[5][400], tl[5][400], t_ops[400], t_ope[400];   // MDDECT (old and new path): ticks of the worker in the cursor / fetch (next), in the tile call, tiles; first tile start and last tile end per worker and op; op start and end (low 32 bits of the qtimer)
    uint32_t t_op[400], h_cls[32], h_bin[2][8], h_calls;
    uint64_t h_last, t_begin_q;
    uint32_t h_ctr[32][8], h_wait_ctr, w_busy[8], credit[400];   // ticks blocked on counter c by class; busy ticks of worker w inside tile kernels; landed-ahead descriptors of the planned op at its start (signed)
    uint16_t gop_of_op[400];
    uint32_t h_rs[32][5], h_reason, h_low;
    // main-thread program of the static rows in the stream placement, conv-kernel items
    uint32_t mpc;                               // main program cursor (words)
    uint32_t mfold;                             // graph op folded into the next one whose markers are pending (0xffffffff = none)
    uint32_t qleft;                             // planned GEMV whose quant marker was left (md_q_main_quant_done), checked at its op end
    struct htp_tensor * mtens;                  // tensor table of the running batch (pointer swaps of the consumed static rows)
    uint32_t msw_n, msw_idx[8]; uint64_t msw_orig[8];   // tensors pointed into the ring for the running main action, their DDR addresses
    uint32_t ck_item[8];                        // conv-kernel item + 1 of the running conv unit per worker (0 = the worker chain reads the kernel)
    uint32_t cs_item[8];                        // (qwen35.conv_state stream): conv-state item + 1 of the running conv unit per worker (0 = the unit's own DMA reads the state)
    uint64_t cs_row[512][2];                    // conv planned op -> state row of slot 0 (cache) / slot 1 (shadow) seen at the bind of this batch (agent source of its state items)
    uint16_t cs_g[512]; uint32_t n_cs_g;        // the conv planned ops that stream their state
    uint32_t cs_stride[512];                    // bytes between the state slices of a conv planned op (= the first slice; the last one may be shorter, v79: 5 workers)
    uint32_t n_mcons, n_ckcons;                 // statistics: static rows consumed by main actions / kernel slices by conv units (per batch)
    uint16_t st_tidx[65536];                    // static row item -> tensor index (bound)
    struct md_qabs abs[64]; uint8_t abs_of_gop[512];   // absorbed ops of the GDN planned ops (abs_of_gop = index + 1, 0 = none)
    uint32_t n_abs_run;
    uint32_t lf_first;                                      // (Qwen pre-walk): first weight item of the bound table: the probe cursor restarts there every step
    uint32_t miss_drop;                         // the armed step just missed: the next batch does not continue the stream (md_q_can_continue false, md_q_drop clears it)
    uint32_t bound_fp, fp_ok, n_adopt, n_merge_1d;          // fingerprint of the bound batch (ops + the tensors they reference), valid; batches of another host id adopted by it

    uint16_t res_tidx[MD_Q_MAXRES];             // (stream.static resident): resident static row -> tensor index (bound); the tensor points into the resident area for its action
    uint64_t res_src[MD_Q_MAXRES];              // DDR source of every resident row (bound); the fresh stream start copies them into the area when its key changed
    uint8_t * sres;                             // resident area of the bound table (pf->stat, MDC_STAT) or NULL
    uint64_t res_key;                           // key of the bound rows (table, sources); the area holds them while md_sd_static_valid / base / src say so
    uint32_t n_res_loads;                       // fills of the resident area (statistics)
    uint64_t cw_row[512][2];                    // option 2: conv planned op -> its conv-state row of slot 0 / slot 1 (set by the conv op before its fork; read by the agent's MQ_CWB)
    uint8_t  cw_par[512];                       // conv planned op -> parity of its persistent window (conv ordinal & 1)                         // statistics: absorbed parts executed (per batch)
    struct htp_context * ctx_fail;              // context for failures raised from kernels (md_q_static_src)   // ticks with <= 3 descriptors in flight by op class and by what the agent did at its last hook call: 0 issued, 1 blocked on a counter (ring cell reuse), 2 blocked on a completion ordinal, 3 ring full, 4 other
    volatile uint16_t w_op[8];                  // (MDDECT): graph op whose job worker w is running (0xffff = between jobs), for the causing-consumer split of the dry time
    uint32_t h_side[32], h_side_cnt[32];          // (MDDECT): ticks during which another queue (a worker's own DMA queue) has a descriptor not yet done, by the op class on main; and that time summed over the busy queues
    uint32_t h_own[33];                         // (MDDECT): ticks with <= 3 descriptors in flight while the agent waits for worker w's ring release, by the op class worker w runs (32 = between jobs) // ticks with <= 3 descriptors in flight by op class and by what the agent did at its last hook call: 0 issued, 1 blocked on a counter (ring cell reuse), 2 blocked on a completion ordinal, 3 ring full, 4 other
};
extern struct md_q md_q;
extern volatile uint32_t md_wop_on;   // MDDECT on for this batch (the workers record their running op); off = one load per job start / end
#define MD_WOP(op, th) do { if (__builtin_expect(md_wop_on != 0, 0)) md_q.w_op[(th) & 7] = (uint16_t) (op); } while (0)
struct md_pf_state; struct htp_op_desc; struct htp_tensor;
int32_t  md_q_next(struct htp_context * ctx, uint32_t th);
int32_t  md_q_next_run(struct htp_context * ctx, uint32_t th, uint32_t * rem, int32_t * st);
void     md_q_agent_step(struct htp_context * ctx);
int      md_q_start_batch(struct htp_context * ctx, struct md_pf_state * pf, const struct htp_op_desc * ops, uint32_t n_ops, const struct htp_tensor * tens);
void     md_q_finish(struct htp_context * ctx);
void     md_q_drop(struct htp_context * ctx);
bool     md_q_can_continue(struct htp_context * ctx);
bool     md_q_batch_neutral(const struct htp_op_desc * ops, uint32_t n_ops);
void     md_q_main_op(struct htp_context * ctx, struct htp_tensor * tens, uint32_t i, bool folded);   // main loop, before op i (folded ops too)
void     md_q_main_op_end(struct htp_context * ctx, uint32_t i);                                       // main loop, after op i ran
void     md_q_main_quant_done(struct htp_context * ctx, uint32_t op);                                   // planned GEMV, main thread, after its prologue (folded norm computed), before the fork
const uint8_t * md_q_conv_state(struct htp_context * ctx, uint32_t op, uint32_t th, uint32_t bytes, uint64_t src);   // the ring slice of the conv state (NULL: own DMA; (void *) 1: mismatch)
const uint8_t * md_q_conv_kernel(uint32_t th, uint32_t bytes);                                          // the ring slice of the running conv unit of worker th (NULL: worker-chain kernel)
void     md_q_fa_unit(struct htp_context * ctx);
bool     md_q_fa_records(uint32_t op);   // part 2: the planned FA op reads K / V records (its threads run its unit)
uint8_t * md_q_item_ptr(uint32_t k);
uint32_t md_q_conv_worker(uint32_t unit);
uint32_t md_q_item_pos(uint32_t k);
uint32_t md_q_nitems(void);
void md_q_op_start(uint32_t i);
uint32_t md_q_ngops(void);
bool md_q_absorbed(uint32_t i);
bool md_q_adopt(struct htp_context * ctx, const struct htp_op_desc * ops, uint32_t n_ops, const struct htp_tensor * tens);   // continue the stream across a host batch id change
void md_q_attf_check(struct htp_context * ctx, uint32_t i, uint32_t code);   // option 3
int  md_q_cwb_bind(struct htp_context * ctx, uint32_t conv_op, uint64_t row0, uint64_t row1, uint32_t win_bytes, uint8_t ** cwin, uint32_t * cw);   // option 2 (0 ok; else failed) // graph op i is run by a GDN unit (the op loop skips it); a batch op the table does not absorb returns false
const struct md_qabs * md_q_abs_of_op(uint32_t gdn_op);
bool md_gabs_prep(struct htp_context * ctx, const struct md_qabs * A, uint32_t ith, uint32_t code, uint32_t Hv);   // md-gdn-ops.c
bool md_gabs_qk(struct htp_context * ctx, const struct md_qabs * A, uint32_t ith, uint32_t iq1, uint32_t ik1, const float ** qo, const float ** ko);
bool md_gabs_gnorm(struct htp_context * ctx, const struct md_qabs * A, uint32_t ith, uint32_t code, const uint8_t * rows, uint32_t nr);
const float * md_gabs_gate(struct htp_context * ctx, uint32_t ith);
void md_gabs_gb(struct htp_context * ctx, uint32_t ith, uint32_t i);   // gate / beta of head i, computed when the record of head i is consumed
const float * md_gabs_beta(struct htp_context * ctx, uint32_t ith);   // the absorbed ops of the running GDN op (NULL: none)

static inline bool md_ss_running(void) { return md_ss.run; }
uint8_t * md_ss_item_ptr(uint32_t k);
int32_t md_ss_next_run(struct htp_context * ctx, uint32_t th, uint32_t * rem, int32_t * st);   // GEMV consumer: as md_ss_next, and *rem further tiles at item stride *st follow (step tables, runs)
int32_t md_ss_next(struct htp_context * ctx, uint32_t th);      // run the program of worker th up to the next consumed item (returned) or the end of the segment (-1)
void md_ss_set_fixup_need(bool (*fn)(struct htp_context *, uint32_t, void *));
void md_ss_seg_end(struct htp_context * ctx, uint32_t th);      // run to the end of the segment; an item before it is a table mismatch
void md_ss_begin(struct htp_context * ctx);                     // main: batch start (counters reset, begin signalled)
void md_ss_finish(struct htp_context * ctx);                    // main: end of the step (no xcont: stop signalled, wait for the agent's end; xcont: the stream goes on)
void md_ss_drop(struct htp_context * ctx);                      // main: explicit release of the continued stream (a batch of another kind follows): the agent retires everything it issued and parks
bool md_ss_can_continue(struct htp_context * ctx);              // main: the batch continues the live stream (declared decode step of the bound plan)
bool md_ss_inject_fixq(struct htp_context * ctx, uint32_t item);   // declared diagnostic MDFAILINJ=5:<step>: fires reason 16 inside the FIXUP handler
void md_ss_agent_step(struct htp_context * ctx);                // agent hook body
void md_ss_main_sig(uint32_t op_idx, uint32_t flag);
void md_ss_attf_check(struct htp_context * ctx, uint32_t i, uint32_t code);   // option 3 (reason 95)
void md_ss_main_pre(struct htp_context * ctx, struct htp_tensor * tens, uint32_t i, bool folded);   // main loop, before op i (folded ops too)
void md_ss_main_post(struct htp_context * ctx, uint32_t i);                                          // main loop, after op i ran // main: signal of the c:main counter after the quant of a planned GEMV (flag 1) / after the end of op op_idx (flag 2), as the table says
bool md_gemv_agent_consume(struct htp_context * ctx, uint32_t gop, uint32_t item);   // matmul-ops.c: the agent computes tile `item` of planned op `gop` (schedule mode)
void md_ss_stream_replay(struct htp_context * ctx);
void md_ss_drift_replay(struct htp_context * ctx);           // declared diagnostic: rate of the step's list over 3 s, back to back and with host-sized gaps (class 6 of MDFAILINJ)          // declared diagnostic: differential replay of the step's descriptor list (class 4 of MDFAILINJ)
extern uint32_t md_sr_res[240], md_sr_n;
void md_ss_set_fixup(void (*fn)(struct htp_context *, uint32_t, void *), void * arg);
uint32_t md_ss_nitems(void);
uint32_t md_ss_ngops(void);
void md_ss_stamp(uint32_t slot);   // MDDECT diagnostic: overwrite op-end slot `slot` (record 146, ops 0..63) with the time since the begin of the step (the fa_early timeline probes)
void md_ss_fail(struct htp_context * ctx, uint32_t code, uint32_t a, uint32_t b);   // first failure wins: logged, md_pf_fail, the batch result is an error
#endif
