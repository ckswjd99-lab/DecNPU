#include "md-hot.h"
#include "work-queue.h"
#include "md-diag.h"
#include "hex-utils.h"
#include "hex-ord.h"
#include "md-arena.h"
// worker-stack canary. A 1 KiB pattern 256 B above the bottom of every worker stack (stacks grow down; the lowest 256 B are left
// to QuRT); 16 sampled words are compared at every job end (all builds: ~20 loads), all 256 words by the main thread at every batch end
// (work_queue_canary_check). A changed word sets md_wq_canary_bad = (worker + 1) | word << 8 (first one); main.c turns it into step failure 47 / pf fail 128.
#define WQ_CANARY_OFF   256
#define WQ_CANARY_WORDS 256
volatile uint32_t md_wq_canary_bad = 0;
static inline uint32_t wq_canary_word(uint32_t w, uint32_t k) { return 0x5A17C0DEu ^ (w << 24) ^ (k * 0x9E3779B9u); }
static inline uint32_t * wq_canary(void * stack) { return (uint32_t *) ((uint8_t *) stack + WQ_CANARY_OFF); }
static inline void wq_canary_sample(void * stack, uint32_t w) {
    const uint32_t * c = wq_canary(stack);
    for (uint32_t k = 0; k < WQ_CANARY_WORDS; k += 16) {
        if (__builtin_expect(c[k] != wq_canary_word(w, k), 0)) { if (!md_wq_canary_bad) md_wq_canary_bad = (w + 1) | (k << 8); return; }
    }
}
extern volatile uint32_t md_ord_nohvx;   // work-queue index of the thread without an HVX context (v75 scalar agent), 0xffffffff = none

#include <qurt.h>
#include <qurt_hvx.h>

#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "HAP_farf.h"

#define LOWEST_USABLE_QURT_PRIO (254)

// internal structure kept in thread-local storage per instance of work queue
typedef struct {
    work_queue_t  queue;
    unsigned int  id;
} worker_context_t;

struct work_queue_task_s {
    work_queue_func_t func;
    void *            data;
    unsigned int      n_threads;
    atomic_uint       barrier;
    atomic_uint       gen;        // job number + 1 (monotonic): a worker only runs the slot of the job it is waiting for (stale-slot guard)
};

// internal structure kept in thread-local storage per instance of work queue
struct work_queue_s {
    atomic_uint        seqn;      // seqno used to detect new jobs
    atomic_uint        wcnt;      // number of published jobs (monotonic; slot = wcnt & mask), written by the producer only
    atomic_uint        idx_read;  // Updated by producer (pop/reclaim)
    atomic_uint        idx_write; // Updated by producer (push)
    uint32_t           idx_mask;
    uint32_t           capacity;

    qurt_thread_t      thread[WORK_QUEUE_MAX_N_THREADS];   // thread ID's of the workers
    worker_context_t   context[WORK_QUEUE_MAX_N_THREADS];  // worker contexts
    void *             stack[WORK_QUEUE_MAX_N_THREADS];    // thread stack pointers
    unsigned int       n_threads;                          // total threads (workers + main)
    unsigned int       n_workers;                          // number of active threads (just workers)

    atomic_uint        active;                             // workers are polling/active
    work_queue_hook_t  hook;                               // memdec: idle hook (run by one worker instead of pausing)
    void *             hook_arg;
    unsigned int       hook_id;
    atomic_uint        hook_tasks;                         // memdec: tasks completed by the hook worker
    atomic_bool        killed;                             // threads need to exit
    bool               external_mem;                       // memory owned externally

    struct work_queue_task_s queue[] __attribute__((aligned(HEX_L2_LINE_SIZE)));
};

MD_HOT(040) static void work_queue_thread(void * context) {
    worker_context_t * me = (worker_context_t *) context;
    work_queue_t       q  = me->queue;

    FARF(HIGH, "work-queue: thread %u started", me->id);

    unsigned int prev_seqn = 0;
    uint32_t md_idle_sp = 0;
    unsigned int my_cnt = 0;   // jobs this worker has handled (ran or skipped), in publication order

    while (!atomic_load_explicit(&q->killed, memory_order_relaxed)) {
        unsigned int seqn = atomic_load_explicit(&q->seqn, memory_order_acquire);
        if (!md_wq_old) {
            // job-number protocol: every job is handled exactly once, in order, only when its slot carries that job's number. The previous scheme
            // (idx_read / idx_write read with relaxed loads, jobs run for every seqn change) lets a late worker see the next job's slot before its
            // seqn is published and run it again afterwards: the barrier then hits zero early and the other workers read a dead stack frame.
            unsigned int wc = atomic_load_explicit(&q->wcnt, memory_order_acquire);
            if (my_cnt == wc) {
                prev_seqn = seqn;
                if (atomic_load_explicit(&q->active, memory_order_relaxed)) {
                    work_queue_hook_t hook = q->hook;
                    if (hook && me->id == q->hook_id) {
                        hook(q->hook_arg);
                    } else {
                        hex_pause();
                        MD_SPIN_DIAG(md_idle_sp, MD_DS_WQ_IDLE, me->id, seqn, prev_seqn);
                    }
                } else {
                    qurt_futex_wait(&q->active, 0);
                }
                continue;
            }
            while (my_cnt != wc) {
                const unsigned int g = my_cnt;
                struct work_queue_task_s * task = &q->queue[g & q->idx_mask];
                work_queue_func_t func = task->func; void * data = task->data; unsigned int n = task->n_threads;
                atomic_thread_fence(memory_order_acquire);
                if (atomic_load_explicit(&task->gen, memory_order_acquire) != g + 1 || atomic_load_explicit(&q->wcnt, memory_order_acquire) - g > q->idx_mask) {
                    my_cnt = g + 1;   // the slot was reused by a newer job (only a job this worker did not take part in can be left behind)
                    continue;
                }
                unsigned int i = me->id;
                if (i < n) {
                    md_diag4(MD_DS_WQJ_ENTER, i | ((g & q->idx_mask) << 8) | (n << 16), (uint32_t) (uintptr_t) data, (uint32_t) (uintptr_t) func, atomic_load_explicit(&task->barrier, memory_order_relaxed) | (g << 16));
                    func(n, i, data);
                    md_diag(MD_DS_WQJ_EXIT, i, n, (uint32_t) (uintptr_t) func);
                    if (__builtin_expect(md_diag_res != NULL, 0)) wq_canary_sample(q->stack[i - 1], i - 1);   // job end (only with the diag table; every step still ends with the full check of all stacks, work_queue_canary_check)
                    if (i == q->hook_id) {
                        atomic_fetch_add_explicit(&q->hook_tasks, 1, memory_order_relaxed);
                    }
                    if (i == md_ord_nohvx) { if (!md_ord_agent_tid) md_ord_agent_tid = (uint32_t) qurt_thread_get_id(); } else if (md_ord | (uint32_t) (md_arena_hi != 0)) hex_hvx_drain();   // plan step.ord; VA: arena batches always (a later op may UDMA-read this job's VTCM stores)
                    if (!hex_l2f_nosync) asm volatile("syncht" ::: "memory");
                    atomic_fetch_sub_explicit(&task->barrier, 1, memory_order_release);
                } else {
                    work_queue_hook_t hook = q->hook;
                    uint32_t md_sp = 0;
                    if (hook && i == q->hook_id) {
                        while (atomic_load_explicit(&task->barrier, memory_order_relaxed) > 0 && atomic_load_explicit(&task->gen, memory_order_relaxed) == g + 1) {
                            hook(q->hook_arg);
                            MD_SPIN_DIAG(md_sp, MD_DS_WQ_HOOK, me->id, atomic_load_explicit(&task->barrier, memory_order_relaxed), n);
                        }
                    } else {
                        while (atomic_load_explicit(&task->barrier, memory_order_relaxed) > 0 && atomic_load_explicit(&task->gen, memory_order_relaxed) == g + 1) {
                            hex_pause();
                            MD_SPIN_DIAG(md_sp, MD_DS_WQ_BARRIER, me->id, atomic_load_explicit(&task->barrier, memory_order_relaxed), n);
                        }
                    }
                }
                my_cnt = g + 1;
                wc = atomic_load_explicit(&q->wcnt, memory_order_acquire);
            }
            prev_seqn = atomic_load_explicit(&q->seqn, memory_order_acquire);
            continue;
        }
        if (seqn == prev_seqn) {
            if (atomic_load_explicit(&q->active, memory_order_relaxed)) {
                work_queue_hook_t hook = q->hook;
                if (hook && me->id == q->hook_id) {
                    hook(q->hook_arg);
                } else {
                    hex_pause();
                    MD_SPIN_DIAG(md_idle_sp, MD_DS_WQ_IDLE, me->id, seqn, prev_seqn);
                }
            } else {
                qurt_futex_wait(&q->active, 0);
            }
            continue;
        }

        prev_seqn = seqn;

        // Process all active tasks in the queue
        unsigned int ir = atomic_load_explicit(&q->idx_read, memory_order_relaxed);
        unsigned int iw = atomic_load_explicit(&q->idx_write, memory_order_relaxed);

        while (ir != iw) {
            struct work_queue_task_s * task = &q->queue[ir];

            unsigned int n = task->n_threads;
            unsigned int i = me->id;
            if (i < n) {
                md_diag4(MD_DS_WQJ_ENTER, i | (ir << 8) | (n << 16), (uint32_t) (uintptr_t) task->data, (uint32_t) (uintptr_t) task->func, atomic_load_explicit(&task->barrier, memory_order_relaxed) | (seqn << 16));
                task->func(n, i, task->data);
                md_diag(MD_DS_WQJ_EXIT, i, n, (uint32_t) (uintptr_t) task->func);
                if (__builtin_expect(md_diag_res != NULL, 0)) wq_canary_sample(q->stack[i - 1], i - 1);
                if (i == q->hook_id) {
                    atomic_fetch_add_explicit(&q->hook_tasks, 1, memory_order_relaxed);
                }

                // the job's stores must be visible to the other threads before the completion is signaled (a consumer that flushes or DMA-reads the output right after
                // the barrier otherwise races the still-draining stores: per-op hash traces read the output differently twice inside one op)
                if (i == md_ord_nohvx) { if (!md_ord_agent_tid) md_ord_agent_tid = (uint32_t) qurt_thread_get_id(); } else if (md_ord | (uint32_t) (md_arena_hi != 0)) hex_hvx_drain();   // plan step.ord; VA: arena batches always: the job's queued vector stores have executed (not on the scalar agent thread)
                if (!hex_l2f_nosync) asm volatile("syncht" ::: "memory");
                atomic_fetch_sub_explicit(&task->barrier, 1, memory_order_release);
            } else {
                work_queue_hook_t hook = q->hook;
                if (hook && i == q->hook_id) {
                    uint32_t md_sp = 0;
                    while (atomic_load_explicit(&task->barrier, memory_order_relaxed) > 0) {
                        hook(q->hook_arg);
                        MD_SPIN_DIAG(md_sp, MD_DS_WQ_HOOK, me->id, atomic_load_explicit(&task->barrier, memory_order_relaxed), n);
                    }
                } else {
                    uint32_t md_sp = 0;
                    while (atomic_load_explicit(&task->barrier, memory_order_relaxed) > 0) {
                        hex_pause();
                        MD_SPIN_DIAG(md_sp, MD_DS_WQ_BARRIER, me->id, atomic_load_explicit(&task->barrier, memory_order_relaxed), n);
                    }
                }
            }

            ir = (ir + 1) & q->idx_mask;
        }
        my_cnt = atomic_load_explicit(&q->wcnt, memory_order_acquire);   // keep the job-number protocol in step when the mode is switched at a batch boundary
    }

    FARF(HIGH, "work-queue: thread %u stopped", me->id);
}

MD_HOT(041) bool work_queue_run_async(work_queue_t q, work_queue_func_t func, void * data, unsigned int n) {
    if (n > q->n_threads) {
        FARF(ERROR, "work-queue: invalid number of jobs %u for n-threads %u", n, q->n_threads);
        return false;
    }

    unsigned int ir = atomic_load_explicit(&q->idx_read,  memory_order_relaxed);
    unsigned int iw = atomic_load_explicit(&q->idx_write, memory_order_relaxed);

    if (((iw + 1) & q->idx_mask) == ir) {
        FARF(ERROR, "work-queue-push: queue is full\n");
        return false;
    }

    hex_ord_pub();   // plan step.pub_fence / step.ord: the main thread's stores that the job reads (e.g. the fused RMS norm into vtcm_act_raw) are complete before the job is published
    struct work_queue_task_s * task = &q->queue[iw];
    task->func      = func;
    task->data      = data;
    task->n_threads = n;
    atomic_store_explicit(&task->barrier, n, memory_order_relaxed);
    const unsigned int gjob = atomic_load_explicit(&q->wcnt, memory_order_relaxed);
    atomic_store_explicit(&task->gen, gjob + 1, memory_order_release);   // the fields above are visible before a worker can match the job number

    atomic_store_explicit(&q->idx_write, (iw + 1) & q->idx_mask, memory_order_relaxed);
    atomic_store_explicit(&q->wcnt, gjob + 1, memory_order_release);

    // publish job to workers (already awake and polling)
    atomic_fetch_add_explicit(&q->seqn, 1, memory_order_release);

    // main thread runs job #0
    md_diag4(MD_DS_WQJ_ENTER, 0 | (iw << 8) | (n << 16), (uint32_t) (uintptr_t) data, (uint32_t) (uintptr_t) func, atomic_load_explicit(&task->barrier, memory_order_relaxed) | (atomic_load_explicit(&q->seqn, memory_order_relaxed) << 16));
    func(n, 0, data);
    md_diag(MD_DS_WQJ_EXIT, 0, n, (uint32_t) (uintptr_t) func);

    if (md_ord | (uint32_t) (md_arena_hi != 0)) hex_hvx_drain();   // plan step.ord; VA: arena batches (main thread: HVX context)
    if (!hex_l2f_nosync) asm volatile("syncht" ::: "memory");   // same: the main thread's own job stores before the completion count
    atomic_fetch_sub_explicit(&task->barrier, 1, memory_order_release);

    uint32_t md_sp = 0;
    while (atomic_load_explicit(&task->barrier, memory_order_relaxed) > 0) {
        hex_pause();
        MD_WAIT_DMPOLL();
        MD_SPIN_DIAG(md_sp, MD_DS_WQ_MAIN, atomic_load_explicit(&task->barrier, memory_order_relaxed), task->n_threads, (uint32_t) (uintptr_t) func);
    }

    atomic_thread_fence(memory_order_acquire);

    atomic_store_explicit(&q->idx_read, (ir + 1) & q->idx_mask, memory_order_relaxed);

    return true;
}

// full canary check of every worker stack (main thread, batch end); returns md_wq_canary_bad (0 = intact)
MD_HOTZ
uint32_t work_queue_canary_check(work_queue_t q) {
    for (uint32_t w = 0; w < q->n_workers && !md_wq_canary_bad; w++) {
        const uint32_t * c = wq_canary(q->stack[w]);
        for (uint32_t k = 0; k < WQ_CANARY_WORDS; k++) if (c[k] != wq_canary_word(w, k)) { md_wq_canary_bad = (w + 1) | (k << 8); break; }
    }
    return md_wq_canary_bad;
}

// no job of this queue is in flight (every published job was joined by work_queue_run_async: idx_read caught up with idx_write)
bool work_queue_idle(work_queue_t q) {
    return atomic_load_explicit(&q->idx_read, memory_order_acquire) == atomic_load_explicit(&q->idx_write, memory_order_acquire);
}

size_t work_queue_sizeof(uint32_t n_threads, uint32_t capacity, uint32_t stack_size) {
    capacity = hex_ceil_pow2(capacity);
    uint32_t n_workers = n_threads > 1 ? n_threads - 1 : 0;
    size_t size_stacks = stack_size * n_workers;
    size_t size_q = hex_align_up(sizeof(struct work_queue_s) + capacity * sizeof(struct work_queue_task_s), HEX_L2_LINE_SIZE);
    return size_stacks + size_q;
}

size_t work_queue_alignof(void) {
    return 4096;
}

uint8_t * md_wq_stack_ext = NULL;   // (GGML_HEXAGON_MDVSTACK): worker stacks at this address (VTCM) instead of the block
work_queue_t work_queue_init(void * ptr, uint32_t n_threads, uint32_t capacity, uint32_t stack_size) {
    capacity = hex_ceil_pow2(capacity);
    uint32_t n_workers = n_threads > 1 ? n_threads - 1 : 0;
    unsigned char * mem_blob = (unsigned char *) ptr;

    work_queue_t q = (work_queue_t) (mem_blob + stack_size * n_workers);
    memset(q, 0, sizeof(struct work_queue_s) + capacity * sizeof(struct work_queue_task_s));

    q->n_threads = n_threads;
    q->n_workers = n_workers;
    q->external_mem = true;
    q->capacity = capacity;

    for (unsigned int i = 0; i < n_workers; i++) {
        q->stack[i]  = md_wq_stack_ext ? md_wq_stack_ext + (size_t) i * stack_size : mem_blob; mem_blob += stack_size;
        for (uint32_t k = 0; k < WQ_CANARY_WORDS; k++) wq_canary(q->stack[i])[k] = wq_canary_word(i, k);   // stack canary (before the thread starts)
        q->thread[i] = 0;
        q->context[i].id    = i + 1;
        q->context[i].queue = q;
    }

    atomic_init(&q->idx_read,  0);
    atomic_init(&q->idx_write, 0);
    atomic_init(&q->seqn,      0);
    atomic_init(&q->wcnt,      0);
    atomic_init(&q->active,    0);
    q->idx_mask  = capacity - 1;
    q->killed    = 0;
    for (int i = 0; i < (int) capacity; i++) {
        atomic_init(&q->queue[i].barrier, 0);
        atomic_init(&q->queue[i].gen, 0);
        q->queue[i].func      = NULL;
        q->queue[i].data      = NULL;
        q->queue[i].n_threads = 0;
    }

    // launch the workers
    qurt_thread_attr_t attr;
    qurt_thread_attr_init(&attr);

    for (unsigned int i = 0; i < n_workers; i++) {
        qurt_thread_attr_set_stack_addr(&attr, q->stack[i]);
        qurt_thread_attr_set_stack_size(&attr, stack_size);

        char thread_name[32];
        snprintf(thread_name, sizeof(thread_name), "work-queue:%u", i);
        qurt_thread_attr_set_name(&attr, thread_name);

        // set up priority - by default, match the creating thread's prio
        int prio = qurt_thread_get_priority(qurt_thread_get_id());
        if (prio < 1) {
            prio = 1;
        }
        if (prio > LOWEST_USABLE_QURT_PRIO) {
            prio = LOWEST_USABLE_QURT_PRIO;
        }

        qurt_thread_attr_set_priority(&attr, prio);

        int err = qurt_thread_create(&q->thread[i], &attr, work_queue_thread, (void *) &q->context[i]);
        if (err) {
            FARF(ERROR, "Could not launch worker threads!");
            work_queue_free(q);
            return NULL;
        }
    }

    return q;
}

void work_queue_free(work_queue_t q) {
    if (!q) { return; }

    atomic_store_explicit(&q->killed,   1, memory_order_relaxed);
    atomic_store_explicit(&q->active,   1, memory_order_release);
    atomic_fetch_add_explicit(&q->seqn, 1, memory_order_release);
    qurt_futex_wake(&q->active, q->n_workers);

    for (unsigned int i = 0; i < q->n_workers; i++) {
        if (q->thread[i]) {
            int status;
            (void) qurt_thread_join(q->thread[i], &status);
        }
    }
}

MD_HOTZ
void work_queue_wakeup(work_queue_t q) {
    if (!atomic_load_explicit(&q->active, memory_order_relaxed)) {
        atomic_store_explicit(&q->active, 1, memory_order_release);
        qurt_futex_wake(&q->active, q->n_workers);
    }
}

void work_queue_set_hook(work_queue_t q, unsigned int id, work_queue_hook_t hook, void * arg) {
    q->hook_arg = arg;
    q->hook_id  = id;
    atomic_thread_fence(memory_order_release);
    q->hook     = hook;
}

unsigned int work_queue_jobs(work_queue_t q) {
    return atomic_load_explicit(&q->wcnt, memory_order_relaxed);
}

unsigned int work_queue_busy(work_queue_t q) {
    const unsigned int wc = atomic_load_explicit(&q->wcnt, memory_order_acquire);
    if (!wc) return 0;
    struct work_queue_task_s * task = &q->queue[(wc - 1) & q->idx_mask];
    if (atomic_load_explicit(&task->gen, memory_order_acquire) != wc) return 0;
    return atomic_load_explicit(&task->barrier, memory_order_acquire);
}

unsigned int work_queue_hook_tasks(work_queue_t q) {
    return atomic_load_explicit(&q->hook_tasks, memory_order_relaxed);
}

MD_HOTZ
bool work_queue_resume(work_queue_t q) {
    if (atomic_load_explicit(&q->active, memory_order_relaxed)) return false;
    work_queue_wakeup(q);
    return true;
}

void work_queue_suspend(work_queue_t q) {
    atomic_store_explicit(&q->active, 0, memory_order_release);
}
