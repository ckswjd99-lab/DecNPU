"""Build gate: no code computes a decode-reserve address itself. Every region of the reserve is a named region of md-carve.c (laid out once, checked disjoint)
take the pointer the carve set (pf->scratch, pf->md_act, pf->arena,...). Fails on: arithmetic past the ring (ring / pf_base +... ring_units), and pf_base +...
outside the registered sites. A self-test re-inserts the address computation that caused the option-4 corruption (matmul-ops.c tmp rows) and must fail.
usage: vtcm_carve_lint.py HTP_DIR"""
import sys, os, re, glob
PAST_RING = re.compile(r'(pf_base|->ring|md_ss\.ring)\s*\+[^;]*ring_units')
PF_BASE = re.compile(r'pf_base\s*\+')
ALLOW = {   # (file, substring of the line): why
    ('memdec.c', 'MDC_PTR(r)'): 'the carve itself (md_carve_layout offsets)',
    ('hwtest.c', 'ctx->pf_base + ctx->pf_size'): 'hardware test: top of the reserve as a bound, no region inside it',
}
def scan(files):
    bad = []
    for f in files:
        b = os.path.basename(f)
        if b in ('md-carve.c',):
            continue
        for n, ln in enumerate(open(f, errors='replace'), 1):
            code = ln.split('//')[0]
            if PAST_RING.search(code) or PF_BASE.search(code):
                if not any(b == af and s in ln for (af, s) in ALLOW):
                    bad.append('%s:%d: reserve address computed outside the carve: %s' % (b, n, ln.strip()[:140]))
    return bad
htp = sys.argv[1]
files = sorted(glob.glob(os.path.join(htp, '*.c')) + glob.glob(os.path.join(htp, '*.h')))
bad = scan(files)
# self-test: the option-4 bug must be caught
import tempfile
d = tempfile.mkdtemp(); t = os.path.join(d, 'matmul-ops.c')
import atexit as _ax, shutil as _sh; _ax.register(_sh.rmtree, d, True)   # the temporary directory goes with the process
open(t, 'w').write('    float * tmp = (float *) (pf->ring + (size_t) pf->ring_units * MD_PF_UNIT + 256 * slot);\n')
if not scan([t]):
    bad.append('self-test: the ring + ring_units address of the option-4 bug is not caught')
for x in bad:
    print('vtcm_carve_lint:', x)
print('vtcm_carve_lint: %d files, %d problems' % (len(files), len(bad)))
sys.exit(1 if bad else 0)
