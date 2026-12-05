#ifndef HTP_WORK_QUEUE_H
#define HTP_WORK_QUEUE_H

#include "md-hot.h"   // MD_HOTZ
#include <stdbool.h>
#include <stdint.h>
#include <stddef.h>

typedef void (*work_queue_func_t)(unsigned int n, unsigned int i, void *);
typedef void (*work_queue_hook_t)(void *);

struct work_queue_s;
typedef struct work_queue_s * work_queue_t;

#define WORK_QUEUE_MAX_N_THREADS      10

size_t       work_queue_sizeof(uint32_t n_threads, uint32_t capacity, uint32_t stack_size);
size_t       work_queue_alignof(void);
work_queue_t work_queue_init(void * ptr, uint32_t n_threads, uint32_t capacity, uint32_t stack_size);
void         work_queue_free(work_queue_t q);

void work_queue_wakeup(work_queue_t q);
void work_queue_suspend(work_queue_t q);
bool work_queue_resume(work_queue_t q);   // Q4B: wake a suspended queue; true if it was suspended
// memdec: worker `id` calls hook(arg) whenever it would otherwise pause (no task for it). hook = NULL disables.
void work_queue_set_hook(work_queue_t q, unsigned int id, work_queue_hook_t hook, void * arg);
// memdec: number of tasks the hook worker has completed so far (read by the hook worker itself or as a snapshot)
unsigned int work_queue_hook_tasks(work_queue_t q);
unsigned int work_queue_jobs(work_queue_t q);   // jobs published so far (job-number protocol)
unsigned int work_queue_busy(work_queue_t q);   // (MDDECT): workers still inside the last published job (its barrier; 0 = all workers between jobs)

bool work_queue_run_async(work_queue_t q, work_queue_func_t func, void * data, unsigned int n);
bool work_queue_idle(work_queue_t q);
uint32_t work_queue_canary_check(work_queue_t q);   // worker-stack canaries intact? 0 = yes, else (worker + 1) | word << 8
extern volatile uint32_t md_wq_canary_bad;   // no published job is unjoined

MD_HOTZ
static inline bool work_queue_run(work_queue_t q, work_queue_func_t func, void * data, unsigned int n) {
    if (n <= 1) {
        func(n, 0, data);
        return true;
    }
    return work_queue_run_async(q, func, data, n);
}

// Legacy compatibility
typedef work_queue_func_t     worker_callback_t;
#define worker_pool_run_func  work_queue_run
#define worker_pool           work_queue

#endif  // #ifndef HTP_WORK_QUEUE_H
