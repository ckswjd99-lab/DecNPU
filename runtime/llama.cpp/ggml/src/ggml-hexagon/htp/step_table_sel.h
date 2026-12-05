#pragma once
// The generated decode-step table is a function of (plan, chip): the worker count (HVX contexts minus the agent), the ring size and the stream form are compile-time constants of the
// table. v75 (OnePlus 12) has 4 HVX contexts and a scalar agent thread, so its tables have 4 workers and are generated from the v75 plan (sched/tools/schedir/v75_plans.py, export_step.py) into step_table_v75.h;
// every other chip keeps the v79 table (6 HVX contexts, 5 workers). A table that does not fit the plan of the session is fatal at bind time (md_ss_check reasons 4..9), never ignored.
#if __HVX_ARCH__ == 75
#include "step_table_v75.h"
#else
#include "step_table.h"
#endif
