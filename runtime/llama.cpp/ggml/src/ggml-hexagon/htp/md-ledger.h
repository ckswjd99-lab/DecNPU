// OB byte ledger (plan key diag.ledger, off by default): every UDMA descriptor pushed in a decode-sized batch is counted at the lowest push layer (the 1-D and 2-D ring pushes of dma-queue.h),
// keyed by (ring, op, slot, direction, item kind). One table per ring: every ring has a single pushing thread (ctx->dma[t] by thread t, the agent ring by the agent), so no atomics.
//   ring  = index of the ring in the registry filled at the batch begin (ctx->dma[t]->ring0 -> t; the agent ring is ctx->dma[agent])
//   op    = graph op of the push: the running op (pf->cur_op, set by the op loop) for the side queues, the op of the item for agent-chain items (md_led_aop, set by the agent)
//   slot  = tensor of the op whose bytes hold the DDR side of the transfer: 0..4 src, 5..6 dst, 8..14 the same for the op before (folded into this one), 15 none of them
//   dir   = 0 read (DDR -> VTCM), 1 write (VTCM -> DDR), 2 VTCM -> VTCM, 3 DDR -> DDR
//   kind  = the agent-chain item kind (MQ_ITEM_*) + 1, 0 for side queues
// After MD_LED_N decode batches the tables freeze and are dumped in chunks (records 186 / 187) by the batches that follow. Format: docs/memdec/.
// Off: md_led_on is 0; every push pays one load and a not-taken branch.
#pragma once
#include <stdint.h>

#define MD_LED_N     64u     // decode step periods counted (after one warm-up batch)
#ifndef MD_LED_MIN_OPS
#define MD_LED_MIN_OPS 100u  // decode-sized batch (Llama 1B: 197 ops; the declared batch kind md_decode decides)
#endif
#define MD_LED_CAP   1024u   // entries per ring (open addressing)
#define MD_LED_RINGS 8u

extern volatile uint32_t md_led_on;   // counting armed in this batch
extern volatile uint32_t md_led_aop;  // agent: op | kind << 16 of the item being pushed (agent thread only)
void md_led_count(const void * ring, uint64_t dst, uint64_t src, uint32_t bytes);

static inline void md_led(const void * ring, uint64_t dst, uint64_t src, uint32_t bytes) {
    if (__builtin_expect(md_led_on != 0, 0) && bytes) md_led_count(ring, dst, src, bytes);
}

struct htp_context; struct htp_tensor; struct htp_op_desc;
void     md_led_batch_begin(struct htp_context * ctx, uint32_t n_ops, uint32_t enabled);
void     md_led_op(const struct htp_tensor * tens, const struct htp_op_desc * ops, uint32_t i);   // op loop: op i starts (tensors of op i and i - 1)
void     md_led_batch_end(void);
uint32_t md_led_dump(uint32_t * res, uint32_t w, uint32_t wmax);   // appends chunk records; returns the new word index
