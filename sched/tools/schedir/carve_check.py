"""Build gate: the decode-reserve layout (htp/md-carve.c, the DSP's own code) compiled for the host and run over every subset of areas with the sizes the plans
use; every layout must be inside the reserve and pairwise disjoint, and the checker must reject an overlap and a region past the reserve (mutations).
usage: carve_check.py HTP_DIR"""
import sys, os, subprocess, tempfile
htp = os.path.abspath(sys.argv[1])
drv = r'''
#include <stdio.h>
#include "md-carve.c"
int main(void) {
    // sizes per region (bytes): the largest any plan carves (rb 640 KiB, scratch 2 KiB, act 384 KiB, kv 512 KiB, fuse 80 KiB, islot 21 KiB, kvw 1 MiB, leaf 4 KiB, arena 1 MiB, cwin 200 KiB)
    const uint32_t S[MDC_N] = { 0, 655360, 2048, 393216, 524288, 81920, 21248, 1048576, 4096, 1048576, 200704, 6144, 8192 };   // MDC_CUR, MDC_STAT: Llama FACUR rows, vtcm.static
    const uint32_t R[3] = { 6815744, 7340032, 6291456 };
    unsigned n = 0, bad = 0, small = 0;
    for (unsigned r = 0; r < 3; r++) for (unsigned m = 0; m < (1u << (MDC_N - 1)); m++) {
        struct md_carve c = { { 0 }, { 0 }, 0 };
        for (unsigned a = 1; a < MDC_N; a++) if (m & (1u << (a - 1))) c.size[a] = S[a];
        const uint32_t v = md_carve_layout(&c, R[r], 128, 512 * 1024);
        n++;
        if (v == 1) { small++; continue; }
        uint32_t b;
        if (v || md_carve_check(&c, R[r], &b)) { printf("carve_check: reserve %u mask 0x%x: layout fails (%u)\n", R[r], m, v); bad++; }
        if (c.size[MDC_RB] && c.off[MDC_RB] != c.ring_units * 128) { printf("carve_check: record buffer not right behind the ring\n"); bad++; }
        // mutations: shift one region onto its neighbour, and one past the reserve: the checker must reject both
        for (unsigned a = 1; a < MDC_N; a++) {
            if (!c.size[a]) continue;
            struct md_carve x = c; x.off[a] -= 64;
            if (!md_carve_check(&x, R[r], &b)) { printf("carve_check: overlap of region %u not caught\n", a); bad++; }
            x = c; x.off[a] = R[r] - c.size[a] + 128;
            if (!md_carve_check(&x, R[r], &b)) { printf("carve_check: region %u past the reserve not caught\n", a); bad++; }
            break;
        }
    }
    printf("carve_check: %u layouts (%u too small for the ring), %u problems\n", n, small, bad);
    return bad ? 1 : 0;
}
'''
d = tempfile.mkdtemp()
import atexit as _ax, shutil as _sh; _ax.register(_sh.rmtree, d, True)   # the temporary directory goes with the process
open(os.path.join(d, 'carve_check.c'), 'w').write(drv)
r = subprocess.run(['cc', '-O1', '-w', '-I', htp, '-o', os.path.join(d, 'cc'), os.path.join(d, 'carve_check.c')], capture_output=True, text=True)
if r.returncode:
    print(r.stderr[-2000:]); sys.exit(1)
r = subprocess.run([os.path.join(d, 'cc')], capture_output=True, text=True)
print(r.stdout.strip()[-2000:]); sys.exit(r.returncode)
