"""Build gate: the table side of the Qwen3.5 step-table bind, the DSP's own code (htp/md-q35-bindchk.c), compiled for the host and run over every step table that
md-q35.c compiles , plus mutations the checker must reject. One implementation: the DSP bind calls the same md_qtab_check (it replaces sim_q35dsp's Python copy).
usage: qtab_bindchk.py HTP_DIR [HEADER ...]   (with headers: those tables instead of the compiled-in ones, e.g. the runtime-loaded tables of
the mutations run where a table has something to mutate, without the coverage requirement)"""
import sys, os, re, subprocess, tempfile
htp = os.path.abspath(sys.argv[1])
src = open(os.path.join(htp, 'md-q35.c')).read()
given = [os.path.abspath(h) for h in sys.argv[2:]]
hdrs = given or sorted(set(re.findall(r'#include "(q35_table_\w+\.h)"', src)))
tags = [re.search(r'md_qtab md_qtab_(\w+)', open(h if given else os.path.join(htp, h)).read()).group(1) for h in hdrs]
c = ['#include <stdio.h>', '#include <stdlib.h>', '#include <string.h>', '#include "md-q35-bindchk.c"']
c += ['#include "%s"' % h for h in hdrs]
c += ['#define COVER %d' % (0 if given else 1)]
c += ['static const struct md_qtab * const T_[] = {%s};' % ', '.join('&md_qtab_%s' % t for t in tags),
      'static const char * const N_[] = {%s};' % ', '.join('"%s"' % h for h in hdrs),
      r'''
static int mut(const struct md_qtab * T, uint32_t nw, int kind) {   // 1 = caught (the checker returns a reason), 0 = missed, -1 = the table has nothing to mutate
    struct md_qtab M = *T; uint32_t at = 0, r;
    if (kind == 35) {   // packed bytes of the first merged weight descriptor one 64-B unit too large
        const uint32_t * A = T->progs[nw]; uint32_t n = T->prog_len[nw], pc;
        for (pc = 0; pc + 4 <= n; pc += 4) if (A[pc] == MQ_DMA && A[pc + 2] && A[pc + 1] < T->n_items && T->item_kind[A[pc + 1]] == MQ_ITEM_W) break;
        if (pc + 4 > n) return -1;
        uint32_t * B = malloc(n * 4); memcpy(B, A, n * 4); B[pc + 3] += 1u << 16;
        const uint32_t * P[8]; for (uint32_t i = 0; i <= nw; i++) P[i] = T->progs[i]; P[nw] = B; M.progs = P;
        r = md_qtab_check(&M, nw, &at); free(B); return r == 35;
    }
    if (kind == 32) {   // one absorbed op (GDN or ATTF group) loses its MK_ABS bit
        if (!T->main_mk) return -1;
        uint32_t i; for (i = 0; i < T->n_ops && !(T->main_mk[i] & MQ_MK_ABS); i++) {}
        if (i == T->n_ops) return -1;
        uint8_t * K = malloc(T->n_ops); memcpy(K, T->main_mk, T->n_ops); K[i] &= (uint8_t) ~MQ_MK_ABS; M.main_mk = K;
        r = md_qtab_check(&M, nw, &at); free(K); return r != 0;
    }
    if (kind == 34) {   // the first record item moved into the ring (record buffer tables) / past the ring (others)
        uint32_t k; for (k = 0; k < T->n_items && T->item_kind[k] != MQ_ITEM_REC; k++) {}
        if (k == T->n_items) return -1;
        uint32_t * O = malloc(T->n_items * 4); memcpy(O, T->item_off, T->n_items * 4); O[k] = T->grb ? 0 : T->ring_units; M.item_off = O;
        r = md_qtab_check(&M, nw, &at); free(O); return r == 34;
    }
    if (kind == 38) {   // K / V records (stream.kv records): the second record of the first FA record gop becomes a weight item
        uint32_t g; for (g = 0; g < T->n_gops && !(T->gops[g][0] == MQ_GOP_FA && T->gops[g][3] > 1); g++) {}
        if (g == T->n_gops) return -1;
        uint8_t * K = malloc(T->n_items); memcpy(K, T->item_kind, T->n_items); K[T->gops[g][2] + 1] = MQ_ITEM_W; M.item_kind = K;
        r = md_qtab_check(&M, nw, &at); free(K); return r == 38 || (T->grb && r == 34);   /* KVBUF: a K / V record in the record buffer turned weight item is refused by rule 34 (a weight item outside the ring) first */
    }
    if (kind == 39) {   // S1 resident static rows: the last row's offset moves by one 128-B unit (rows no longer packed: the sum differs from sres)
        if (!T->n_res) return -1;
        uint32_t (*R)[4] = malloc(T->n_res * 16); memcpy(R, T->res, T->n_res * 16); R[T->n_res - 1][2] += 128; M.res = (const uint32_t (*)[4]) R;
        r = md_qtab_check(&M, nw, &at); free(R); return r == 39;
    }
    return -1;
}
int main(void) {
    int bad = 0, seen[5] = {0, 0, 0, 0, 0};
    const int kinds[5] = {35, 32, 34, 38, 39};   // 38: only tables with K / V records, 39: only tables with resident static rows (the compiled tables have none: not part of the coverage rule)
    for (unsigned t = 0; t < sizeof(T_) / sizeof(T_[0]); t++) {
        const uint32_t nw = T_[t]->chip == 75 ? 4 : 5; uint32_t at = 0;
        const uint32_t r = md_qtab_check(T_[t], nw, &at);
        if (r) { printf("qtab_bindchk: %s: bind reason %u at 0x%x\n", N_[t], r, at); bad++; }
        for (int q = 0; q < 5; q++) {
            const int m = mut(T_[t], nw, kinds[q]);
            if (m == 0) { printf("qtab_bindchk: %s: mutation %d not caught\n", N_[t], kinds[q]); bad++; }
            if (m == 1) seen[q]++;
        }
    }
    for (int q = 0; q < 3; q++) if (!seen[q] && COVER) { printf("qtab_bindchk: no table exercised mutation %d\n", kinds[q]); bad++; }
    printf("qtab_bindchk: %u tables, %d problems (mutations caught: 35 x%d, 32 x%d, 34 x%d, 38 x%d, 39 x%d)\n", (unsigned) (sizeof(T_) / sizeof(T_[0])), bad, seen[0], seen[1], seen[2], seen[3], seen[4]);
    return bad ? 1 : 0;
}''']
d = tempfile.mkdtemp()
import atexit as _ax, shutil as _sh; _ax.register(_sh.rmtree, d, True)   # the temporary directory goes with the process
open(os.path.join(d, 'qtab_bindchk.c'), 'w').write('\n'.join(c) + '\n')
r = subprocess.run(['cc', '-O0', '-w', '-I', htp, '-o', os.path.join(d, 'qtab_bindchk'), os.path.join(d, 'qtab_bindchk.c')], capture_output=True, text=True)
if r.returncode:
    print(r.stderr[-3000:]); sys.exit(1)
r = subprocess.run([os.path.join(d, 'qtab_bindchk')], capture_output=True, text=True)
print(r.stdout.strip())
sys.exit(r.returncode)
