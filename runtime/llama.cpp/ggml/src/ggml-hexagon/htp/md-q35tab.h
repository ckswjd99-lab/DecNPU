#ifndef HTP_MD_Q35TAB_H
#define HTP_MD_Q35TAB_H
// Table of the non-speculative Qwen3.5 decode step for the DSP step engine (md-q35.c). Generated per (model, n_kv, chip) by sched/tools/schedir/export_q35dsp.py
// Programs are arrays of 4 x u32 instructions (op, a, b, c).
#include <stdint.h>

enum {
    MQ_END = 0, MQ_WAIT_SW = 1,   // a = counter, b = rank (relative to the segment: the engine adds (step + 1) * ctr_t[a])
    MQ_WAIT_HW = 2,               // a = completion ordinal of the agent chain (relative; + (step + 1) * n_dma)
    MQ_SIGNAL = 3,                // a = counter
    MQ_DMA = 4,                   // agent: a = item, b = state version offset (records: slot of step + b), c = packed descriptor fields (DMAPACK1): bits 0-15 ring offset (128-B units), 16-27 bytes / 64, 28 kind, 31 marker
    MQ_CONSUME = 7,               // worker: a = item (GEMV tile / GDN head record)
    MQ_SEGEND = 8,                // worker: a = graph op index, b = unit index (end of the unit of one planned op)
    MQ_LOOP = 10,                 // agent: the program of the next step follows
    MQ_CONV = 11,                 // worker: a = conv unit (struct row of conv[]): the conv step of one worker (five DMAs on its own chain, kernel, drain)
    MQ_WB = 12,                   // agent: a = record item, b = state version offset of the destination slot
    MQ_CONSUMEW = 14,             // worker: wait for the completion ordinal b (as MQ_WAIT_HW), then consume item a: the pair that precedes every tile, fused so that a tile costs one instruction
    MQ_GPREP = 16,                // worker (GDN unit, plan fuse gdnprep): a = first static item + 1 of the absorbed MD_GDNPREP (0: its tables are read from the tensors), b = item count: gate / beta of all heads into the worker's scratch; the q / k rows follow per record
    MQ_GNP = 17,                  // worker (GDN unit, plan fuse gnorm): a = gamma item + 1 of the absorbed MD_GNORM (0: the tensor), b = item count: gated norm of the rows of the records this worker consumed in the unit
    MQ_RES = 19,                  // main program (stream.static resident): a = resident static row (index into res[]): the action reads it in place in the resident area (MDC_STAT): the op's tensor points there until the action is left; no ring cell, no counter
    MQ_CWB = 18,                  // agent (qwen35.conv_wb agent): a = conv unit, b = state version offset: DMA of the unit's persistent window (parity of its conv op) to its conv-state slice of that slot
    MQ_MARK = 15                  // SD main program: a = marker of a main-thread action (graph op | 0 op / 1 quant << 16; 0xfffe embed, 0xffff dsp_end)
};
// static rows in the stream placement. Main program (table main_prog): MQ_WAIT_HW (agent ordinal), MQ_CONSUME (static row item: the op's tensor points into the
// ring for the action), MQ_SIGNAL (c:main release), MQ_MARK. The op loop runs enter(m) = everything up to marker m at the action's start, leave(m) = the signals after it at its end.
#define MQ_MK_OP    1u      // main_mk[op]: the op has a main-program marker
#define MQ_MK_QUANT 2u      // its planned GEMV has a quant marker
#define MQ_MK_FOLD  4u      // the generator's manifest folds the op into the next one (checked against the batch for MQ_MK_STAT ops)
#define MQ_MK_STAT  8u
#define MQ_MK_ABS   16u
#define MQ_MK_ATTF  32u     // option 3 (plan fuse attf_arena): the op (SET_ROWS V) runs the ATTF dispatch of its group; the four ops before it are MQ_MK_ABS // the op is absorbed by the GDN unit of the neighbouring GDN op (plan fuse gdnprep / gnorm): the op loop skips it // the op reads static rows: its fold decides which action consumes them (a different fold at run time is fatal); for other ops the runtime fold places the markers
#define MQ_MARK_EMBED 0xfffeu
#define MQ_MARK_END   0xffffu

#define MQ_ITEM_W   0
#define MQ_ITEM_REC 1
#define MQ_ITEM_CK  2      // conv-kernel slice of worker item_pos (read in the ring by the conv unit)
#define MQ_ITEM_ST  3      // static row of op slot item_pos (read in the ring by the main-thread action of the consumer op)
#define MQ_ITEM_CS  5      // (qwen35.conv_state stream): conv-state slice of worker item_pos, versioned source (packed kind 1): md_q.sb[gop][slot] + item_pos * item_bytes, read in the ring by the conv unit
#define MQ_ITEM_KV  4      // part 2 (plan stream.kv records): K / V block of the FA gop (item_pos = 2 * block + 0 K / 1 V), read in the ring by every FA worker
#define MQ_GOP_GEMV 0
#define MQ_GOP_CONV 1
#define MQ_GOP_GDN  2
#define MQ_GOP_FA   3      // G[3] = 0: the FA kernel loads its K / V itself, the unit holds counters (main thread drains it); G[3] > 0: K / V records G[2] .. G[2] + G[3] - 1, the FA threads run the unit
#define MQ_GOP_STAT 4      // static rows of graph op G[1]: G[4] = consumer op, G[5] = slot mask
// op classes of the decode graph (index into the exporter's CLS list)
enum { MQC_RMS_NORM, MQC_GQKV, MQC_CONV, MQC_GDNPREP, MQC_GDN, MQC_GNORM, MQC_SOUT_ADD, MQC_GATE_UP, MQC_SWIGLU, MQC_DOWN_ADD, MQC_QKV, MQC_ROWNORM, MQC_ROPE, MQC_QK_NORM,
       MQC_SET_ROWS, MQC_FA, MQC_GATEMUL, MQC_WO_ADD, MQC_WO, MQC_GET_ROWS, MQC_ADD, MQC_OUT_NORM, MQC_LM_HEAD, MQC_Z };

struct md_qtab {
    const char * name;
    uint32_t chip, n_ops, n_kv, d_model, d_ff, vocab, n_layer, conv_ch, ssm_inner, ssm_heads;
    uint32_t n_items, n_dma, ring_units, xcont_p, hb, agent_tail, n_gops, n_conv;   // agent_tail: word index of the tail section (prefetch of the next step) in the agent program
    uint32_t ctr_t[8];                              // signals per step of every counter (workers 0..4, main = 6)
    uint32_t sync_group;                            // task 2 item 8: stream.sync_group the table was generated with (0 = an older header without the field)
    const uint32_t * const * progs;                 // 5 worker programs, then the agent program
    const uint32_t * prog_len;                      // words
    const uint32_t * item_off;                      // ring offset in units of 128 B
    const uint32_t * item_bytes;
    const uint8_t *  item_2d, * item_kind, * item_claim;          // 1 = 2-D descriptor with 576-B rows; MQ_ITEM_*
    const uint16_t * item_pos, * item_gop;          // tile index within the op (GEMV) / head (record); planned op
    const uint32_t (*gops)[8];                      // planned ops: kind, graph op, first item, n items, K, n weights, ct of weight 0, op class
    const uint8_t *  op_cls;                        // class of every graph op
    const uint32_t (*conv)[3];                      // conv units: planned op, worker, layer
    const int32_t *  item_ord;                      // DMA ordinal (count after the issue, relative to the segment; the prefetched head of a step is negative) of every item: diagnostics
    uint32_t         sd;                            // 0 = legacy side reads of static rows; bit 0 = main program present, bits 1..4 = streamed classes (gamma, conv_k, gdnp, rope_ff)
    const uint32_t * main_prog;                     // main-thread program (4 x u32 instructions)
    uint32_t         main_len;                      // words
    const uint8_t *  main_mk;                       // MQ_MK_* per graph op
    uint32_t         grb;                           // option 4 (vtcm.gdn_rec_buf): bytes of the GDN record double buffer behind the ring (record items: ring offsets >= ring_units)
    uint32_t         cwb, cw;                       // option 2 (qwen35.conv_wb agent): bytes of the persistent conv-window area (reserve carve), stride of one window [parity][worker]
    uint32_t         dv;                            // descriptor variant (max item_merge k | 8 = some class 1-D); = request md_ring_rsv bits 28..31
    uint32_t         xcont_d;                       // item merge: descriptors of the tail section (0 = one per item, = xcont_p)
    uint32_t         rcls;                          // classes in the resident placement (sd bit positions: 2 gamma, 4 conv_k, 8 gdnp, 16 rope_ff)
    uint32_t         n_res;                         // resident static rows
    uint32_t         sres;                          // bytes of the resident area (each row 128-B aligned) = the request's carve MDC_STAT (plan vtcm.static)
    const uint32_t (*res)[4];                       // per resident row: graph op, src slot, byte offset in the resident area, bytes (copied once per stream from the op's weight tensor)
    uint32_t         opt;                           // plan options of the tables (md_opt bits: 1 fuse gdnprep, 2 fuse gnorm, 4 qwen35.conv_wb agent, 8 fuse attf_arena, 16 vtcm.gdn_rec_buf); = request md_ring_rsv bits 6..10
};
#endif
