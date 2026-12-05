#ifndef HTP_MD_Q35_BINDCHK_H
#define HTP_MD_Q35_BINDCHK_H
// the table side of the Qwen3.5 step-table bind (no batch, no tensors, no DSP state): one implementation, called by the DSP bind (md-q35.c md_q_start_batch)
// and by the host build gate (sched/tools/schedir/qtab_bindchk.py compiles this file with every generated table). Returns 0 or the bind reason; *at = detail.
#include <stdint.h>
#include "md-q35tab.h"
uint32_t md_qtab_check(const struct md_qtab * T, uint32_t nw, uint32_t * at);
#endif
