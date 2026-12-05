#ifndef HTP_MEMDEC_H
#define HTP_MEMDEC_H

// memdec: DMA microbenchmark and the cross-op weight streaming agent (GGML_HEXAGON_XPREFETCH=1).
//
// Design
// - One HVX worker thread (the last one, `agent_id`) becomes a DMA agent. It streams the weight tile-rows of all
//   decode GEMVs of the batch (MUL_MAT, MUL_MAT+ADD, MUL_MAT_NX with a 1-row activation and a repacked weight),
//   in op order, through ONE -DMA chain into a ring in the reserved VTCM region at the top of VTCM.
//   A single chain streams at ~71 GB/s on v79 where six per-thread chains reach only ~52 GB/s.
// - The agent runs from the work-queue idle hook, so it streams whenever its thread has no job: during a GEMV
//   (GEMV jobs use the other threads only) and between the jobs of the weight-free ops in between, i.e. it
//   prefetches the next GEMV's weights across op boundaries. While an op that runs on the agent's thread is active
//   (all non-GEMV ops with XPREFETCH=1, only FLASH_ATTN_EXT with XPREFETCH=2) it keeps at most `inflight` bytes
//   outstanding, because that op's own DMAs share the (in-order) DMA chain of the thread.
// - XPREFETCH=2 (dedicated): the host sizes all ops except FLASH_ATTN_EXT for n_threads - 1, so the agent's chain is
//   free; when the agent cannot issue (ring full / all issued) it also computes tiles of the running GEMV.
// - GEMV consumer threads take tiles dynamically (p->next_t), wait on the descriptor done bit, compute exactly the
//   same per-tile dot product as the per-thread kernels, and release the slot.

#include "md-hot.h"   // MD_HOTZ
#include "hex-ord.h"
#include <stdint.h>
#include <stdbool.h>
#include <stdatomic.h>

#include "dma-queue.h"

#include "htp-ops.h"
#include "md-step.h"

struct htp_context;
struct htp_ops_context;
struct htp_buf_desc;
struct htp_op_desc;
struct htp_tensor;

// Run the DMA microbenchmark (main thread, workers awake). res[0] = number of result words that follow.
void md_bench_run(struct htp_context * ctx, const struct htp_buf_desc * bufs, uint32_t n_bufs, uint32_t * res, uint32_t max_words);
uint32_t * md_kbench_run(struct htp_context * ctx, uint32_t * w, uint32_t * end); // GEMV kernel bench (matmul-ops.c)

#define MD_PF_MAX_W      4      // weights per planned op (NX)
#define MD_PF_MAX_PLAN   1024   // planned ops per batch (: was 512; Qwen3.5-4B with MDGDNHG=4 + MDQGATE + static-row records (MDSROW) needs ~600: the overflow (code 122/127) stopped the agent and hung the step)
#define MD_PF_MAX_OPS    2048   // op index map size
#define MD_PF_TMAX       512    // tile records (power of 2) = agent descriptor queue capacity; pf->tmax = MD_PF_TMAX by default
                                // 256 only with HTP_MD2_TMAX256 (A/B). 1024 (int6) cost +85 us/step on v75 Qwen3.5-0.8B@1024 at the binary level
                                // (LC lc11: int6 + MDTMAX256 = int6), so the array stays at the int5 size; int5 t512 twins: no TPOT change, no cost
#define MD_CUR_ROW       2048   // bytes of one current-row slot (K or V row of all KV heads, f16)
#define MD_PF_UNIT       128    // VTCM ring allocation unit (bytes)
#define MD_PF_SCRATCH    (8 * 256)      // per-thread dot-product scratch after the ring
#define MD_PF_ACT_BYTES  (128 * 1024)   // (HTP_MD_FASTK): md4-layout activation area after the scratch
#define MD_PF_FUSE_BYTES (32 * 1024)    // (HTP_MD_FUSE): folded-op operands (norm gamma / SWIGLU up + sigmoid tmp)
#define MD_PF_ACT_HUGE   (384 * 1024)   // Q35BIG (HTP_F2_ACTHUGE): md4 activation area for K up to 9824 (Qwen3.5-4B ffn_down K = 9216)
#define MD_PF_FUSE_HUGE  (80 * 1024)    // Q35BIG (HTP_F2_ACTHUGE): fuse area for folds with K up to 10240
#define MD_PF_ACT_BIG    (192 * 1024)   // (HTP_F2_ACTBIG): md4 activation area for K up to 4896 (Qwen3.5 ffn_down K = 3584)

struct md_pf_plan {
    uint32_t op_idx;
    uint32_t tile_base;                 // global tile index of the first tile of this op
    uint32_t n_tiles;                   // sum over weights of ct-rows
    uint32_t n_w;
    uint32_t n_k_tiles;                 // K / 32 (same for all weights of the op)
    uint32_t tile_size;                 // DDR bytes per 32x32 tile
    uint32_t aligned_tile_size;         // VTCM bytes per tile
    uint32_t units;                     // ring units per tile-row
    uint32_t layout;                    // VTCM tile-row layout: 0 = 640-B tiles, 1 = packed 576-B tiles (T1D), 2 = split (MDSPLIT)
                                        // 3 = K/V blocks of a decode FA (HTP_MD2_KVS), see kind
    uint32_t kind;                      // 0 = GEMV weight tile-rows, 1 = K/V blocks of the FA op op_idx (HTP_MD2_KVS)
                                        // 2 = delta-state heads of the GATED_DELTA_NET op op_idx (HTP_F2_GDNREC), record h = head h
                                        // of the source state row (kv_src[0] + h * tile_size)
                                        // 3 = one static row (the gamma of the norm folded into GEMV op_idx, w_data[0], tile_size bytes, one record)
    uint32_t kv_nb1, kv_rows;           // (kind 1): K/V row bytes (all heads of a position), n_kv; records K0, V0, K1, V1,...
    uint64_t kv_src[2];                 // (kind 1): K view, V view (DSP addresses)
    uint32_t kvs;                       // (kind 1): index of the SET_ROWS record in md_pf_state.kvs
    uint64_t gdn_cache, gdn_sidx;       // (kind 2): state cache base, rs_s_copy (row index) tensor (DSP addresses)
    uint32_t gdn_nb1;                   // (kind 2): cache row bytes
    uint64_t gdn_shadow;                // Q35IDLE (RSPP, kind 2): shadow of the state cache (0 = none); kv_src[1] = its row
    uint32_t gdn_ipar;                  // Q35IDLE (RSPP, kind 2): parity the records of the current step were issued with
    uint32_t n_ct[MD_PF_MAX_W];         // ct-rows per weight
    uint64_t w_data[MD_PF_MAX_W];       // DSP addresses of the weights
    uint32_t d2r_q;                     // 2-D D2R rows of one ct-row descriptor (tile_size * n_k_tiles / d2r_row; 0 = not a multiple)
    uint32_t self;                      // MDPERTHREAD (md_vbcfg bit 7): GEMV weights loaded by the consumer threads themselves (not in the agent stream)
    atomic_uint consumed;               // tiles consumed by the GEMV jobs of this op
    atomic_uint next_t;                 // next tile to hand out (dynamic assignment)
};

// what a tile consumer needs (copied by the main thread, so the agent never touches a stack mmctx)
struct md_tile_ctx {
    const struct md_pf_plan * plan;
    const uint8_t * act;                // quantized activation in VTCM
    float *         dst[MD_PF_MAX_W];
    uint32_t        ne1[MD_PF_MAX_W];
    const float *   src2;               // residual (MUL_MAT_ADD) or NULL
    bool            nocomp;
    bool            fastk;              // md-layout activation + md_vec_dot_q4_0_* kernels
    bool            pair;               // consumers take two tiles per activation pass
    bool            addb;               // MDADDB: tiles store their output, the residual add runs once over the whole row after the last tile
    bool            amax;               // track the arg-max of the outputs (lm_head of a decode step)
    float *         sh[MD_PF_MAX_W];    // smalldma (HTP_F2_SDSH): VTCM shadow of dst[w] (NULL = none)
};


struct md_pf_rec {
    atomic_uint  seq;                   // global tile index this record currently holds (published last)
    atomic_uint  released;              // set by the consumer after its dot product
    uint8_t *    ptr;                   // VTCM address of the tile-row
    volatile dma_descriptor_2d * desc;  // descriptor (agent ring) whose done bit marks arrival
    uint32_t     units;                 // ring units incl. wrap waste
    uint32_t     bytes;                 // DDR bytes of the transfer
    uint32_t     dpop;                  // agent-ring descriptors retired with this record (0 inside a merged group)
    uint32_t     tinfo;                 // trace info of this record's DMA_PF start / stop events
    uint32_t     kind;                  // plan kind of the record (0 weights, 1 K/V block, 2 GDN state head): diagnostics only
    uint16_t     op, spar;              // OPLED (GGML_HEXAGON_MDOPLED): op index of the record's plan, parity of the step it belongs to
    uint32_t     t_iss;                 // OPLED: qtimer (low 32) at issue
};

// (HTP_MD_KVPF): K/V views of one decode FLASH_ATTN_EXT, copied by the agent once the op before it is passed
#define MD_KV_MAX       64
#define MD_KVS_MAX_BLOCKS 64   // 64-row K/V blocks of one decode FA in ring / schedule mode (n_kv <= 4096); was 16 (n_kv <= 1024). A larger window is a bind error (md_ss_check reason 18), never a silent fall-back
#define MD_KV_MAX_SR    4
#define MD_PF_KV_BYTES  (1024 * 1024 + 2048)   // K + V views + mask row (n_kv <= 256 with 2 KiB rows)
#define MD_PF_KV_HALF   (512 * 1024 + 8192)    // Q35IDLE (HTP_IDLE_KVHALF): n_kv <= 256 with 1 KiB rows
struct md_kv_item {
    uint32_t     fa_op;
    uint32_t     trigger;               // issue once the op index passed this (the GEMV before the FA)
    uint64_t     k_src, v_src;          // view starts (DSP addresses)
    uint32_t     k_bytes, v_bytes;      // n_kv * nb1
    volatile dma_descriptor_2d * kd;    // agent descriptors (valid when state == 1)
    volatile dma_descriptor_2d * vd;
    atomic_uint  state;                 // 0 = pending, 1 = issued by the agent, 2 = taken over by the FA op
    uint32_t     n_sr;                  // SET_ROWS ops of the batch before the FA that write into the views
    uint16_t     sr_i0[MD_KV_MAX_SR];          // SET_ROWS source / index / destination tensors: ENTRIES OF THE TENSOR TABLE of the running batch (rule: a plan item never stores a copy of a tensor descriptor)
    uint16_t     sr_i1[MD_KV_MAX_SR];          // SET_ROWS index tensor: ENTRY OF THE TENSOR TABLE of the running batch (never a copy of the descriptor: an armed step runs with a table whose inputs live elsewhere)
    uint16_t     sr_id[MD_KV_MAX_SR];
};

struct md_pf_state {
    // set up by the main thread per batch
    struct md_pf_plan plan[MD_PF_MAX_PLAN];
    int16_t      plan_of_op[MD_PF_MAX_OPS];
    int16_t      srow_of_op[MD_PF_MAX_OPS];
    uint32_t     srow_vk;                     // next plan entry whose static-row record (kind 3) is verified consumed (at the op end of the next GEMV after it)
    int16_t      sg_first[MD_PF_MAX_OPS];     // first plan entry of the generic static-row records of op i (kind 3, kvs = tensor index), -1 = none
    uint8_t      sg_n[MD_PF_MAX_OPS];         // their count
    struct { struct htp_tensor * t; uint64_t orig; uint32_t k; uint16_t pl; } sgp[64];   // tensors pointed into the ring, not yet restored / released
    uint32_t     sgp_n;
    uint32_t     n_plan;
    uint32_t n_self;   // MDPERTHREAD: GEMV entries at plan (consumer self-load)
    uint32_t self_vb;      // MDPERTHREAD: largest VTCM tile-row of the self-load GEMVs (bytes, 2 KiB aligned)
    uint32_t self_slot;    // MDPERTHREAD: per-thread area (2 tile-rows) at self_base + ith * self_slot, carved off the end of the ring
    uint8_t * self_base;
    uint32_t     n_tiles_total;
    uint32_t     tile_off;              // (HTP_MD2_XCONT): global index of tile 0 of the running batch (0 otherwise)
    uint32_t     issue_end;             // global index the agent issues up to (exclusive)
    bool         cont;                  // the agent continues into the next step's plan (same batch again)
    atomic_uint  pause_req;             // main asks the agent to leave its state alone (batch boundary)
    atomic_uint  paused;                // agent acknowledges pause_req
    bool         handover;              // the issued next-step tiles stay for the next batch_begin (reuse)
    bool         pause_wait;            // pause requested, acknowledgement not yet waited for
    atomic_uint  svc;                   // Q4B: main waits for the agent's descriptors (cont drain): the agent services its DMA chain
    uint32_t     n_svc_wake;            // Q4B debug: drains that had to wake the suspended work queue
    size_t       hand_pf_size;          // reserved region size / md_flags of the batch that handed over
    uint32_t     hand_flags;
    uint32_t     bk_kb[4], bk_tk[4], bk_prev;   // (MDAGDG): KiB completed and busy ticks by the KIND of the record at the head of the chain (0 weights, 1 K/V, 2 GDN state); [3] = state write-backs (KiB only)
    uint32_t     dx[6];   // (MDAGDG): agent hook calls, calls with a record pending (issued, not done), of those: DM0 state idle / error-or-other at the poll, polls with a non-zero status word, OR of the status words
    uint64_t     br_t; uint32_t br_prev, br_kb[6], br_tk[6];   // (MDAGDG): per op class, KiB of agent records completed and ticks the chain was busy (between two consecutive calls that both leave it busy) = in-run DMA rate by class
    uint64_t     wf_t; uint32_t wf_prev, cur_cls, wf[6];   // (MDAGDG): ticks the chain sat empty with the ring / window full, by the class of the op the main thread runs: 0 other, 1 weights, 2 attention, 3 GDN, 4 lm_head (last 3 ops), 5 conv
    uint64_t     sm_t0; uint32_t sm_on, sm_kind, sm_pos, sm_cause, sm_con;   // SMAP (GGML_HEXAGON_MDSTALLMAP): the last agent call left the chain empty: since sm_t0, at plan position sm_pos (op of the next record), cause sm_cause, consumer op sm_con
    uint64_t     dg_t_busy; uint32_t dg_on, dg_busy, dg[6];   // (GGML_HEXAGON_MDAGDG): [0] calls that found the chain empty with tiles to issue, [1] ticks from the last call that left it busy to that call (upper bound of the unseen idle), [2] agent tiles, [3] their ticks, [4] tiles after which the chain was empty, [5] ticks of those tiles
    uint64_t     st_t0; uint32_t st_kind, st_ticks[4];   // qtimer ticks the agent chain sat empty: [1] ring / tile window full (consumers behind), [2] nothing left to issue, [3] paused at the step boundary
    uint32_t     n_hand, n_drain, hand_issued;   // debug: handovers used / dropped, tiles already issued at the last handover
    uint32_t     agent_id;              // worker id of the agent (= n_threads - 1)
    uint32_t     n_consumers;           // GEMV jobs (= agent_id)
    uint32_t     inflight;              // max outstanding bytes (KiB units in md_flags) while no GEMV runs
    uint8_t *    ring;                  // VTCM ring base (reserved region)
    uint8_t *    md_act;                // md4 activation area (NULL unless HTP_MD_FASTK)
    uint32_t     act_bytes;             // size of md_act (MD_PF_ACT_BYTES, MD_PF_ACT_BIG with HTP_F2_ACTBIG)
    uint32_t     n_gdnrec, gdnrec_fail; // debug: GDN ops of the batch that consumed records / (count << 16 | last reason)
    uint8_t *    islot;                 // private input slots I[0] I[1] (VTCM)
    uint32_t     islot_bytes;           // both slots
    // FACUR current-row copy: the SET_ROWS workers keep the f16 row they write to the cache (K and V, <= MD_CUR_ROW bytes each) in two VTCM slots (the unused private
    // input slots of a plan without step.varm); the FACUR merge reads the row from there, never from DDR through the cache. cur_key[s] = the cache tensor's data address the slot belongs to.
    uint8_t *    cur_buf;
    uint32_t     cur_bytes;             // size of the current-row area (2 slots + 1 zero row)
    struct htp_tensor * bind_tens;      // tensor table of the batch being bound (md_tens is assigned after md_pf_batch_begin)
    const struct htp_op_desc * bind_ops; uint32_t bind_nops;   // op list of the batch being bound (static-row sources, rope factors)
    uint8_t *    stat;                  // resident static area (vtcm.static: the rope frequency factors), NULL when the batch carves none
    uint32_t     stat_bytes;
    uint64_t     cur_key[2];
    uint32_t     cur_len[2];
    uint32_t     cur_ctr;
    // the current row's DDR cache write goes out from its slot without a wait, on a software ring per worker linked into that worker's HW chain
    // (like the probes on the agent chain); cur_pend[s] = the ring holding slot s's write (popped before the slot is rewritten and at batch end). Every written row is
    // checked at batch end: DDR read back, hash compared with the hash of the slot bytes it was written from (reason 35, the 1.1 detector off the FA path)
    dma_queue_t  cq[HTP_MAX_NTHREADS];
    dma_ring *   cur_pend[2];
    uint32_t     cur_chk_n, cur_chk_len[128], cur_chk_h[128];
    uint64_t     cur_chk_dst[128];
    uint8_t *    arena;                 // VTCM arena of the step-internal intermediates (NULL = off), taken from the ring
    uint32_t     arena_bytes;
    uint8_t *    cwin;                  // option 2: persistent conv windows [parity][worker] (NULL = off), taken from the ring
    uint32_t     cwin_bytes;
    uint32_t     grb_bytes;
    uint8_t *    scratch;               // per-thread scratch behind the ring (and behind the record buffer) // option 4: GDN record double buffer right behind the ring (0 = off)
    uint8_t *    md_fuse;               // fuse scratch (NULL unless HTP_MD_FUSE)
    uint8_t      fuse_ok[MD_PF_MAX_OPS];  // md_fuse_ok per op of the batch the decisions were made for
    uint8_t      attf[MD_PF_MAX_OPS];     // (HTP_MD2_ATTF): 1 = deferred into a later fused op, 2 = runs the fused op
    uint32_t     attf_id, attf_n_ops;     // host batch id / op count of attf (0 = not reusable)
    uint32_t     attfq_dbg, attfq_n;      // debug: (candidates << 16 | last failed check), patterns fused
    uint32_t     fuse_id;               // host batch id of fuse_ok (0 = not reusable)
    uint32_t     fuse_n_ops;
    uint32_t     ring_units;
    dma_queue_t  aq;                    // agent descriptor ring (its own software ring on the agent's HW chain)
    struct htp_thread_trace * trace;    // agent thread trace

    atomic_uint  active;                // batch has a plan, agent may run
    atomic_uint  stop;                  // main asks the agent to retire everything
    atomic_uint  stopped;               // agent acknowledges stop
    atomic_uint  gemv_active;           // a planned GEMV is running (unbounded issue)
    atomic_uint  shared_op;             // the running op may use the agent's thread (bounded issue)
    atomic_uint  tc_ready;              // tc describes the running GEMV, the agent may take tiles
    uint32_t     agent_tasks_at_op;     // (HTP_MD_FAUNB): work_queue_hook_tasks snapshot at the start of the op
    struct md_tile_ctx tc;

    // agent private
    uint32_t     inflight_bytes;        // bytes issued but not yet observed done
    uint32_t     issued;                // next global tile index to issue
    uint32_t     done_k;                // next tile whose completion has not been observed
    uint32_t     tail;                  // oldest unreleased tile
    uint32_t     head_unit;
    uint32_t     used_units;
    uint32_t     cur_p, cur_w, cur_ct;  // issue cursor

    struct md_pf_rec rec[MD_PF_TMAX];

    // KV prefetch
    struct md_kv_item kv[MD_KV_MAX];
    int16_t      kv_of_op[MD_PF_MAX_OPS];
    uint32_t     n_kv, kv_next;
    uint8_t *    kv_buf;                // K view, then V view, then mask row (VTCM, inside the reserved region)
    uint32_t     kv_cap;                // Q35IDLE: bytes of kv_buf (MD_PF_KV_BYTES or MD_PF_KV_HALF)
    dma_queue_t  kq;                    // agent ring for the K/V copies (same HW chain as aq)
    atomic_uint  cur_op;                // op index the main thread is running
    uint32_t     qcap;                  // in-flight cap (bytes) at all times, 0 = none
    bool         plan_ok;               // (HTP_MD_SAMEBATCH): the plan of the last batch can be reused
    uint32_t     plan_n_ops;
    uint32_t     plan_id;               // host id of the batch the plan was built for (0 = not reusable)
    uint32_t     plan_gen;              // count of plan rebuilds (the rebuild writes every tile_base; the SAMEBATCH reuse leaves them as committed)

    // (HTP_MD2_KVS): K/V blocks of every decode FA are records of the agent stream, placed after the tiles of the
    // GEMV before the FA (QKV); kvs[] keeps the SET_ROWS ops that write into each view (the FA re-reads those rows)
    bool         kvs_on;
    uint32_t     n_kvs;
    uint32_t     kvs_blocks_over;       // blocks of the first decode FA whose window exceeds MD_KVS_MAX_BLOCKS (0 = none): the schedule bind refuses it with its own reason
    uint32_t     kvs_ring, kvs_fail;    // debug: FAs of the batch in ring mode / (count << 16 | last reason)
    uint32_t     iss_step, oled_prev;   // OPLED: step counter of the records the agent issues (+1 at the XCONT wrap), qtimer of the last completion it saw
    uint32_t     kts_vonly;             // only the V records come from the shadow
    int64_t      kts_delta;             // shadow - cache (0 = K / V records from the cache); kind-1 records 2 KiB aligned when set
    struct md_kv_item kvs[MD_KV_MAX];

    // (HTP_RING_*, ctx->md_ring): K/V blocks of the decode FAs in a window of kvw_slots slots at the end of the reserved
    // region (not in the weight ring). Side blocks are numbered globally over the batches (FA-major, one K + V block of 64
    // positions each); block s lives in slot s % kvw_slots. The agent issues them on its chain (kq ring) as soon as a slot is
    // free; the FA releases them in order (kvw_rel = released side blocks). The FAs are not in plan[] (no weight-stream tiles).
    bool         kvw_on;
    uint32_t     kvw_slots;
    uint32_t     kvw_cap;               // weight in-flight cap (bytes) while the side stream feeds a running / next FA (0 = none)
    bool         kvw_always;            // cap whenever side blocks are left (else from the planned GEMV before that FA)
    uint8_t *    kvw_buf;
    uint32_t     kvw_n_fa, kvw_total;   // FAs with a window plan in the batch, their side blocks
    uint32_t     kvw_fallback;          // debug: FAs that did not consume their side blocks (op_end released them)
    uint32_t     kvw_bad_op;            // debug: first op of the session that returned an error (index + 1 | opcode << 16 | status << 24)
    struct md_pf_plan kvw_plan[MD_KV_MAX];   // kind 1 plans (K/V views, fix-up item kvs) of the window FAs
    uint32_t     kvw_blk0[MD_KV_MAX + 1];    // first side block of FA f relative to the batch base (kvw_blk0[n_fa] = total)
    uint32_t     kvw_trig[MD_KV_MAX];        // op index of the planned GEMV before FA f (cap start)
    int8_t       kvw_of_op[MD_PF_MAX_OPS];
    uint32_t     kvw_base;              // global index of side block 0 of the running batch
    uint32_t     kvw_issued;            // agent: next side block to issue (global)
    uint32_t     kvw_fa_cur;            // agent: FA of kvw_issued
    atomic_uint  kvw_rel;               // side blocks released (global count; the FA, or op_end for an FA that fell back)
    struct {
        atomic_uint seq;                // global side block this slot holds (published after its descriptors)
        volatile dma_descriptor_2d * kd;
        volatile dma_descriptor_2d * vd;
    } kvw_slot[HTP_RING_MAXW];
    struct { uint32_t pos; uint32_t tinfo; volatile dma_descriptor_2d * d; } kvw_tq[64];   // KVTRACE: side descriptors in
    uint32_t     kvw_tq_h, kvw_tq_t;    // chain order (pos = weight records pushed before), for DMA_PF stop events in completion order

    // (HTP_MD2_FAKV): FA context whose K/V blocks the agent should issue (0 = none)
    atomic_uintptr_t fakv_fx;
    uint32_t     iss_par;               // Q35IDLE (RSPP): recurrent-state parity of the step the agent issues (flips at the XCONT wrap)
    uint32_t     agtail_min;            // Q35IDLE (HTP_IDLE_AGTAIL): in-flight bytes the agent needs before it computes a last-round tile
    uint32_t     tmax;                  // max tile records issued and unreleased (MD_PF_TMAX; 256 with HTP_MD2_TMAX256)
    uint32_t     chk_ring;              // MDCHKRING (vbcfg 0x4000): 1 = run-time checks of the ring invariants (C2 no overlap of unreleased tiles, C4 release of the tile that was waited), 2 = also inject one overlap
    bool         t1d;                   // (HTP_MD2_T1D): tiles packed at 576 bytes in VTCM, 1D tile-row descriptors
    uint32_t     t1d_level;             // 1 = lm_head only, 2 = all planned GEMVs (unaligned loads), 3 = all (valign)
    uint32_t     merge;                 // extra contiguous split ct-rows per descriptor (HTP_MD3_MERGE)
    uint32_t     d2r_row;               // D2R row bytes (576 << HTP_MD3_D2RS)
    uint32_t     d2t;                   // split tile-rows with the 2-D descriptor type (1 = one row, HTP_MD3_D2T; 2 = 576-B rows, HTP_MD3_D2R)
    uint32_t     poll_mask;             // dmpoll only when (n_hook_calls & poll_mask) == 0
    uint32_t     issue_max;             // descriptors per hook call
    uint32_t     n_desc;                // stats: descriptors issued (vs tiles)

    // smalldma (HTP_F2_SDSH): VTCM shadows in the fuse area: slot 0 = md_fuse + n floats (the PRENORM x / SWIGLU gate slot),
    // slot 1 = md_fuse + 0 (the SWIGLU up slot). Valid while sd_tag != 0 (DDR address of the tensor the slot mirrors).
    uint64_t     sd_tag[2], sd_pend[2];
    uint32_t     sd_n[2], sd_pn[2];
    uint32_t     sd_hits, sd_miss;

    // TAIL (HTP_TAIL_TRACE): agent-side step-boundary stamps (qtimer)
    bool         tl_on;
    uint64_t     tl_paused;             // agent acknowledged the pause (ring full or both steps issued)
    uint32_t     tl_iss_paused;         // pf->issued at the acknowledgement
    uint64_t     tl_first;              // first descriptor issued after the next batch_begin (0 = none yet)
    uint32_t     tl_bb;                 // ticks of batch_begin's plan reset loop (reuse path)
    atomic_uint  ack_now;               // TAIL (HTP_TAIL_FASTACK): acknowledge the pause at the next hook call
    bool         fill0;                 // TAIL (HTP_TAIL_FILL0): uncapped issue at the start of a continued step
    uint32_t     fill0_k;               // TAIL: first record of the step (fill0 ends once it is retired)
    atomic_uint  rsp_state;             // TAIL (HTP_TAIL_AGENTRSP): 0 none, 1 pending, 2 running, 3 sent
    void       (*rsp_fn)(struct htp_context * ctx);
    uint64_t     tl_rsp;                // TAIL trace: qtimer when the agent finished the response

    // (HTP_LEAF_ON, ctx->md_leaf): translation pre-walk of the 4 KiB-leaf (slow) weight chunks on the agent chain
    bool         lf_on, lf_all, lf_kv;
    dma_queue_t  lq;                    // probe descriptors (own software ring on the agent's HW chain, like kq)
    uint8_t *    lf_sink;               // VTCM sink of the probe rows (HTP_LEAF_SINK bytes after the other reserved areas)
    uint32_t     lf_stride, lf_dist, lf_seg;
    uint32_t     lf_p, lf_w;            // probe cursor: plan entry, weight of that entry
    uint64_t     lf_off;                // byte offset of the cursor in that weight
    uint64_t     lf_next;               // next probe row address (keeps the stride phase across segments of one weight)
    int64_t      lf_lead;               // weight bytes the probe cursor is ahead of the issue cursor
    uint32_t     lf_n, lf_rows, lf_skip;   // stats: probe descriptors, rows, probes dropped (probe ring full)

    // stats / debug
    uint32_t     n_hook_calls;
    uint32_t     dm_status;
    atomic_uint  err;
    uint32_t     diag[24];   // 16..23 = the plan entry of the failing record and the agent's issue state
    // Q35WB (appended so the layout of every earlier field stays as on main)
    // Q35WB (HTP_IDLE_AGWB): delta-state write-backs of the running GDN op, issued by the agent on its chain (kq ring)
    atomic_uint  wb_on;                 // main: 1 = wb_* describe a GDN op (set after the fields); agent: 0 once every head is written
    atomic_uint  wb_ready;              // consumers: bit h = all items of head h computed
    uint32_t     wb_rk0, wb_n, wb_bytes, wb_group;   // record of head 0, heads, bytes per head, heads per write group
    uint64_t     wb_dst;                // DDR address of head 0's destination row
    uint32_t     wb_next, wb_done;      // agent: next head to issue / next head whose write is outstanding
    volatile dma_descriptor_2d * wb_d[64];
    uint64_t     wbl_t0[64]; uint32_t wbl_kb0[64], wbl_tk, wbl_kb, wbl_n;   // (MDAGDG): state write-back latency: ticks from the push of a write-back descriptor to its done bit, and the KiB that were ahead of it on the chain plus its own (rate = KiB / ticks; compare with the read rate)
    uint32_t     n_wb_ops, n_wb_desc;   // debug: GDN ops / write descriptors of the agent
    uint32_t     fuse_bytes;            // Q35BIG: size of md_fuse (MD_PF_FUSE_BYTES, MD_PF_FUSE_HUGE with HTP_F2_ACTHUGE)
};

void md_pf_report(struct htp_context * ctx, uint32_t * res, uint32_t max_words); // debug words after an error
int  md_pf_init(struct htp_context * ctx);                   // once per session (allocates state + agent ring)
void md_pf_batch_begin(struct htp_context * ctx, const struct htp_op_desc * ops, uint32_t n_ops, const struct htp_tensor * tens);
void md_pf_batch_end(struct htp_context * ctx);
void md_pf_op_end(struct htp_context * ctx, uint32_t op_idx); // drains tiles the op did not consume (error paths)
void md_pf_abort_from(struct htp_context * ctx, uint32_t op_idx); // ops from op_idx on are skipped: stop + release
void md_pf_batch_end_cont(struct htp_context * ctx);         // (XCONT): pause the agent, keep its next-step tiles
void md_pf_cont_drain(struct htp_context * ctx);             // (XCONT): drop the next-step tiles (wait for their DMA)
void md_pf_pause_wait(struct htp_context * ctx);             // (XCONT): wait for the agent's pause acknowledgement
void md_pf_try_rsp(struct htp_context * ctx);                // TAIL (HTP_TAIL_AGENTRSP): run a pending response job
void md_pf_agent_hook(void * arg);
int  md_ss_start_batch(struct htp_context * ctx, struct md_pf_state * pf);   // memdec.c: bind the generated tables to the plan and start the schedule

void md_fa_agent_issue(void * factx);                        // flash-attn-ops.c
bool md_gemv_agent_tile(struct htp_context * ctx);           // matmul-ops.c
bool md_gemv_agent_tail(struct htp_context * ctx);           // matmul-ops.c (Q35IDLE AGTAIL)

static inline struct md_kv_item * md_kv_for_op(struct md_pf_state * pf, uint32_t op_idx) {
    if (!pf || !atomic_load_explicit(&pf->active, memory_order_relaxed) || op_idx >= MD_PF_MAX_OPS || !pf->n_kv) return NULL;
    int16_t i = pf->kv_of_op[op_idx];
    return i < 0 ? NULL : &pf->kv[i];
}

// planned op lookup (NULL if not planned)
static inline struct md_pf_plan * md_pf_plan_for_op(struct md_pf_state * pf, uint32_t op_idx) {
    if (!pf || !atomic_load_explicit(&pf->active, memory_order_relaxed) || op_idx >= MD_PF_MAX_OPS) return NULL;
    int16_t p = pf->plan_of_op[op_idx];
    return p < 0 ? NULL : &pf->plan[p];
}

void md_pf_fail(struct md_pf_state * pf, uint32_t code, uint32_t k);
void md_pf_srow_pre(struct htp_context * ctx, struct htp_tensor * tens, uint32_t op_idx);   // wait for op op_idx's static-row records, point its tensors into the ring
void md_pf_srow_restore(struct htp_context * ctx, uint32_t upto_op);                        // tensors of records planned at ops <= upto_op back to DDR, records released
int  md_pf_srow_ring(uint64_t a);                                                            // 1 = a lies in the stream ring of a stream.srow batch (read in place)
// descriptors the main thread leaves in flight on dma[0] past an op (the lm_head logits UDMA, the arm's lm_head-row hint), in push order; main.c md_tailq_settle pops them
#define MD_TAILQ_N 4
#ifndef MD_AMAX_VTCM_OFF
#define MD_AMAX_VTCM_OFF 4096u   // matmul-ops.c: the lm_head arg-max state occupies the top 4 KiB of the op area
#endif
struct md_tailq_state { uint32_t n; uintptr_t dst[MD_TAILQ_N]; };
extern struct md_tailq_state md_tailq;   // main.c
struct md_logd_state { bool on; float * ddr; float * vt; uint32_t bytes; uint32_t n_dma, n_skip; };
extern struct md_logd_state md_logd;     // matmul-ops.c (step.logits_dma)
// the static-row record (kind 3) of GEMV op op_idx (NULL if none)
static inline struct md_pf_plan * md_pf_srow_for_op(struct md_pf_state * pf, uint32_t op_idx) {
    if (!pf || !atomic_load_explicit(&pf->active, memory_order_relaxed) || op_idx >= MD_PF_MAX_OPS) return NULL;
    int16_t p = pf->srow_of_op[op_idx];
    return p < 0 ? NULL : &pf->plan[p];
}
// can op i (flagged MD_SKIP) be folded into op i + 1 (flagged MD_PRE*)? false -> run both unfused
bool md_fuse_ok(struct htp_context * ctx, const struct htp_op_desc * ops, const struct htp_tensor * tens, uint32_t i, uint32_t n_ops);
bool md_set_rows_rowdirty_ok(const struct htp_ops_context * octx);                 // HTP_MD_ROWDIRTY
void md_set_rows_mark_dirty(struct htp_context * ctx, const struct htp_ops_context * octx);
void md_set_rows_mark_dirty2(struct htp_context * ctx, const struct htp_ops_context * a, const struct htp_ops_context * b);
// per-op fold decisions for this batch (NULL if there is no prefetch state); reuses the last batch's decisions
// when the host restored the identical batch (same plan id)
const uint8_t * md_fuse_decide(struct htp_context * ctx, const struct htp_op_desc * ops, const struct htp_tensor * tens, uint32_t n_ops);
// (HTP_MD2_ATTF): q_norm+RoPE(q), k_norm+RoPE(k), SET_ROWS(K), SET_ROWS(V) of a layer in one dispatch
const uint8_t * md_attf_decide(struct htp_context * ctx, const struct htp_op_desc * ops, const struct htp_tensor * tens, uint32_t n_ops,
                               const uint8_t * fz);
int md_attf_exec(struct htp_context * ctx, const struct htp_op_desc * ops, const struct htp_tensor * tens, uint32_t j);
int md_attf_exec_q35(struct htp_context * ctx, const struct htp_op_desc * ops, const struct htp_tensor * tens, uint32_t j);   // option 3 (Qwen3.5 ATTF, code 5)
int md_attf_exec_nn(struct htp_context * ctx, const struct htp_op_desc * ops, const struct htp_tensor * tens, uint32_t j);   // LLAMA (no-norm ATTF)
// FAEARLY (HTP_T2_FAEARLY): ROPE k / SET_ROWS K / V deferred into the FA op that follows and run by the main thread inside the FA job
struct md_fe_state;
const uint8_t * md_fe_decide(struct htp_context * ctx, const struct htp_op_desc * ops, const struct htp_tensor * tens, uint32_t n_ops, uint32_t * why);
int  md_fe_prepare(struct htp_context * ctx, const struct htp_op_desc * ops, const struct htp_tensor * tens, uint32_t f);
void md_fe_run(struct md_fe_state * S, unsigned int nth);
size_t md_fe_bytes(const struct md_fe_state * S);
void md_fe_finish(struct htp_context * ctx);
int md_attfq_exec(struct htp_context * ctx, const struct htp_op_desc * ops, const struct htp_tensor * tens, uint32_t j); // (ATTFQ)

// consumer side: wait for global tile k, return its VTCM address (NULL after a ~50 ms timeout or an earlier error)
// the stream engine's wait alone (the caller knows the batch is not schedule-driven and no diagnostic table is on): seq published, then the descriptor done
// DMA-idle accounting of the stream agent (state changes only: one qtimer read per change, none while the state holds)
static inline void md_ag_st(struct md_pf_state * pf, uint32_t kind) {
    if (__builtin_expect(kind == pf->st_kind, 1)) return;
    const uint64_t now = HAP_perf_get_qtimer_count();
    pf->st_ticks[pf->st_kind & 3] += (uint32_t) (now - pf->st_t0);
    pf->st_t0 = now; pf->st_kind = kind;
}
// OPLED (GGML_HEXAGON_MDOPLED, md_ebv[3] bit 14, decode batches of the stream engine; diagnostic, default off): per-op ledger of one decode step.
// Agent side (memdec.c): bytes, first issue, last completion and chain-busy ticks of each op's records, by step parity; consumer side (here and main.c):
// ticks the consumers waited for a record that was not there yet (sum over threads, by the op the main thread runs), op start / end; main.c folds a step
// into the cumulative table at the batch end and returns it as records 236-238.
#define MD_OLED_N 512
// SMAP (GGML_HEXAGON_MDSTALLMAP, md_ebv[3] bit 20; diagnostic, default off): ticks / events the agent chain sat EMPTY, by the op of the next record
// to issue (plan position) and by the reason the agent could not issue it; window-full time also by the op the consumers run. Decode batches >= MD_SM_B0 only.
#define MD_SM_NC 8   // 0 ring space, 1 record window (tmax), 2 descriptor ring full, 3 FA in-flight bound, 4 qcap, 5 kvw cap, 6 GDN sync, 7 nothing to issue / boundary
#define MD_SM_B0 32
extern uint32_t md_sm_t[MD_OLED_N][MD_SM_NC], md_sm_n[MD_OLED_N][MD_SM_NC], md_sm_ct[MD_OLED_N];
extern volatile uint32_t md_sm_batches;
// (GGML_HEXAGON_MDBUFTRACE=<period_us>,<first batch>,<batches>; md_ebv[0] bit 31; diagnostic, default off): time series of the stream buffer state.
// The agent stores one sample per hook call when <period_us> passed since the last one, the consumer op changed, or the blocked / chain-empty state changed,
// during armed decode batches b0 .. b0 + nb - 1 (counted like SMAP); main adds a marker at each batch end. After the window the buffer drains as records
// 262 (sample) / 263 (marker) of 4 words, a few hundred per batch. Sample words: hdr = 262 << 16 | cur_op (9 b) | cause << 9 (SMAP code, 3 b) | blocked << 12
// | chain empty << 13; w1 = qtimer ticks since the window start; w2 = ring units used (bytes / 128) << 16 | bytes in flight / 128; w3 = KiB issued (mod 65536) << 16
// | KiB retired (mod 65536), both cumulative (retired = record released by its consumers and its ring space freed; the ring frees in order).
// Main thread: 265 | op = op start (w2 = opcode), 266 | op = op end (w2 = 1 ran, 0 deferred / folded); the host prints the op names after record 264; 267 = carved ring bytes, decode reserve bytes, ring units.
#define MD_BT_MAX 49152
struct md_bt_ent { uint32_t hdr, t, w2, w3; };
extern struct md_bt_ent * md_bt;
extern volatile uint32_t md_bt_en, md_bt_on, md_bt_n;
extern uint32_t md_bt_per, md_bt_lt, md_bt_lk;
extern uint64_t md_bt_t0, md_bt_iss, md_bt_ret;
static inline void md_bt_put(uint32_t hdr, uint32_t t, uint32_t w2) {
    const uint32_t k = __atomic_fetch_add((uint32_t *) &md_bt_n, 1u, __ATOMIC_RELAXED);
    if (k < MD_BT_MAX) { struct md_bt_ent * e = &md_bt[k]; e->hdr = hdr; e->t = t; e->w2 = w2; e->w3 = ((uint32_t) (md_bt_iss >> 10) << 16) | ((uint32_t) (md_bt_ret >> 10) & 0xffffu); }
    else md_bt_on = 0;
}
extern volatile uint32_t md_oled_on;
extern uint32_t md_oled_w[MD_OLED_N], md_oled_wm[MD_OLED_N];   // waits summed over threads / of the main thread alone
extern volatile uint32_t md_oled_mtid;   // hardware thread id of the main thread (set at each op start)
static inline uint64_t md_oled_wt0(struct md_pf_state * pf, uint32_t k) {   // 0 = the record is there (no stall to time), else the qtimer at the start of the wait
    if (__builtin_expect(!md_oled_on, 1)) return 0;
    const struct md_pf_rec * r = &pf->rec[k & (MD_PF_TMAX - 1)];
    if (atomic_load_explicit(&r->seq, memory_order_acquire) == k && r->desc->done) return 0;
    return HAP_perf_get_qtimer_count();
}
static inline void md_oled_wt1(struct md_pf_state * pf, uint64_t t0) {
    if (__builtin_expect(t0 != 0, 0)) {
        const uint32_t op = atomic_load_explicit(&pf->cur_op, memory_order_relaxed);
        if (op < MD_OLED_N) {
            const uint32_t dt = (uint32_t) (HAP_perf_get_qtimer_count() - t0);
            uint32_t tid; asm volatile("%0 = ugp" : "=r"(tid));   // the thread-local pointer (register; htid is a system register)
            __atomic_fetch_add(&md_oled_w[op], dt, __ATOMIC_RELAXED);
            if (tid == md_oled_mtid) md_oled_wm[op] += dt;   // only the main thread writes this one
        }
    }
}
static inline uint8_t * md_pf_wait_tile_stream(struct md_pf_state * pf, uint32_t k) {
    const uint64_t ol0 = md_oled_wt0(pf, k);   // OPLED
    struct md_pf_rec * r = &pf->rec[k & (MD_PF_TMAX - 1)];
    uint32_t spins = 0;
    while (atomic_load_explicit(&r->seq, memory_order_acquire) != k) {
        if ((++spins & 0xfffff) == 0 && (atomic_load_explicit(&pf->err, memory_order_relaxed) || spins > (64u << 20))) { md_pf_fail(pf, 1, k); return NULL; }
    }
    volatile dma_descriptor_2d * d = r->desc;
    const uint32_t np = md_wait_np;
    while (!d->done) {
        if (__builtin_expect(np != 0, 0)) { if (np == 1) asm volatile(" pause(#4)\n"); else if (np == 3) asm volatile(" pause(#16)\n"); } else dmpoll();
        if ((++spins & 0xfffff) == 0 && (atomic_load_explicit(&pf->err, memory_order_relaxed) || spins > (64u << 20))) { md_pf_fail(pf, 2, k); return NULL; }
    }
    md_oled_wt1(pf, ol0);
    return r->ptr;
}
MD_HOTZ
static inline uint8_t * md_pf_wait_tile(struct md_pf_state * pf, uint32_t k) {
    if (__builtin_expect(md_ss.run, 0)) return md_ss_item_ptr(k);   // schedule mode: the consumer cursor already waited for the DMA completion (md-step.c)
    const uint64_t ol0 = md_oled_wt0(pf, k);   // OPLED
    struct md_pf_rec * r = &pf->rec[k & (MD_PF_TMAX - 1)];
    uint32_t spins = 0;
    while (atomic_load_explicit(&r->seq, memory_order_acquire) != k) {
        if (__builtin_expect(md_wait_np == 3u, 0)) asm volatile(" pause(#16)\n");   // (MDWAITNP=3): the waiter frees its issue slots for the agent (v75: one core, 6 threads)
        if ((++spins & 0xfffff) == 0) md_diag(MD_DS_PFW_SEQ, k, atomic_load_explicit(&r->seq, memory_order_relaxed), pf->issued | (pf->done_k << 16));   // hang diagnostics: waiting for the agent to publish tile k
        if ((spins & 0xfffff) == 0 && (atomic_load_explicit(&pf->err, memory_order_relaxed) || spins > (64u << 20))) {
            md_diag(MD_DS_PF_FAIL, 1, k, spins);
            md_pf_fail(pf, 1, k); return NULL;
        }
    }
    volatile dma_descriptor_2d * d = r->desc;
    const uint32_t np = md_wait_np;
    while (!d->done) {
        if (__builtin_expect(np != 0, 0)) { if (np == 1) asm volatile(" pause(#4)\n"); else if (np == 3) asm volatile(" pause(#16)\n"); } else dmpoll(); // np 3 = pause(#16), no dmpoll; services UDMA exceptions (e.g. TLB misses) when the waiter owns the chain (agent thread)
        if ((++spins & 0xfffff) == 0) md_diag(MD_DS_PFW_DESC, k, (uint32_t) (uintptr_t) d, pf->issued | (pf->done_k << 16));   // published but its DMA has not completed
        if ((spins & 0xfffff) == 0 && (atomic_load_explicit(&pf->err, memory_order_relaxed) || spins > (64u << 20))) {
            md_diag(MD_DS_PF_FAIL, 2, k, spins);
            md_pf_fail(pf, 2, k); return NULL;
        }
    }
    md_oled_wt1(pf, ol0);
    return r->ptr;
}

extern volatile uint32_t md_relfence;   // HTP_TAIL_RELF: syncht before every ring-cell release store (set per batch from md_tail)
static inline void md_pf_release_tile_agent(struct md_pf_state * pf, uint32_t k) {   // agent thread (scalar on v75): no HVX drain
    if (__builtin_expect(md_ss.run, 0)) return;
    hex_ord_rel_scalar();
    if (__builtin_expect(pf->chk_ring != 0, 0) && atomic_load_explicit(&pf->rec[k & (MD_PF_TMAX - 1)].seq, memory_order_acquire) != k) md_pf_fail(pf, 21, k);
    atomic_store_explicit(&pf->rec[k & (MD_PF_TMAX - 1)].released, 1, memory_order_release);
}
static inline void md_pf_release_tile(struct md_pf_state * pf, uint32_t k) {
    if (__builtin_expect(md_ss.run, 0)) return;   // schedule mode: the release is the SIGNAL instruction of the consumer's program
    hex_ord_rel();   // plan step.release_fence / step.ord
    if (__builtin_expect(pf->chk_ring != 0, 0) && atomic_load_explicit(&pf->rec[k & (MD_PF_TMAX - 1)].seq, memory_order_acquire) != k) md_pf_fail(pf, 21, k);
    atomic_store_explicit(&pf->rec[k & (MD_PF_TMAX - 1)].released, 1, memory_order_release);
}

// smalldma (HTP_F2_SDCNT): phase bookkeeping (main thread) and result words
extern uint32_t md_sd_wb[4], md_sd_wait;   // md_sd_wait: core cycles the GEMV prep waits for its op-side DMAs
void md_sd_phase(uint32_t ph);
void md_sd_res(struct htp_context * ctx, uint32_t * res);

#endif /* HTP_MEMDEC_H */
