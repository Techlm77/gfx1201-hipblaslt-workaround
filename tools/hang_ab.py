#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""hang_ab.py: one hipBLASLt GEMM shape in a tight PyTorch loop, for A/B runs of single kernels (PyTorch + ROCm 7.2).

    python3 -I hang_ab.py --case 9279 --rows 100 --expect MT128x128x32 --allow-stock --evict copyonly --seconds 600
    python3 -I hang_ab.py --case 9279 --rows 100 --expect MT128x128x32 --allow-stock --evict svmfree --seconds 600
These are the two forced-hang runs of the README (stock tables; HIPBLASLT_TENSILE_LIBPATH unset). On an affected kernel
they can hang the GPU, and the desktop with it if the display is on this card: save your work first.

--case 9279    bf16 torch.mm(x[rows,5120], W[4096,5120].T, out=y[:, :4096]), y [rows,8192]   (TheRock#9279 reproducer shape)
--case 17314   bf16 torch.mm(A.t(), B), A [73728,256], B [73728,128]                          (rocm-libraries#17314 shape)
--case mm      generic: --m --n --k, C[m,n] = A[m,k] @ B[k,n]  (use --ta / --tb to make A or B a transposed view)
--dtype bf16|fp16, --rows a,b,c (9279 only; one is drawn per GEMM), --queue N GEMMs queued between two syncs (default 20),
--check        bit-compare every result with the first result for the same inputs (forces a sync per GEMM),
--expect REGEX the launched kernel name must match (read once with torch.profiler); the run aborts before the loop if not,
--allow-stock  permit a run on any tables (without it, HIPBLASLT_TENSILE_LIBPATH must be a directory that pins one
               solution, with an mkpin-manifest.json; the tool that makes those is not in this repo).
Heartbeat: one line 'unix_time gemms events' to $HB_FILE (default ./heartbeat.txt) after every sync: if it stops
changing while the run should be going, the GPU has stopped (look for MES lines in the kernel log).
Exit 0 = ran the full time, 4 = wrong kernel / not verifiable, 5 = wrong values seen (with --check, still runs to the end)."""
import argparse, json, os, random, re, sys, time
ap = argparse.ArgumentParser()
ap.add_argument('--case', choices=('9279', '17314', 'mm'), required=True)
ap.add_argument('--rows', default='100'); ap.add_argument('--m', type=int); ap.add_argument('--n', type=int); ap.add_argument('--k', type=int)
ap.add_argument('--ta', action='store_true'); ap.add_argument('--tb', action='store_true')
ap.add_argument('--dtype', choices=('bf16', 'fp16'), default='bf16'); ap.add_argument('--seconds', type=float, default=600)
ap.add_argument('--queue', type=int, default=20); ap.add_argument('--check', action='store_true')
ap.add_argument('--expect'); ap.add_argument('--allow-stock', action='store_true'); ap.add_argument('--seed', type=int, default=7)
ap.add_argument('--evict', choices=('none', 'register', 'svmfree', 'copyonly'), default='none')   # 2026-12-24
ap.add_argument('--evict-ms', type=float, default=20); ap.add_argument('--evict-mib', type=int, default=4)
a = ap.parse_args()
lib = os.environ.get('HIPBLASLT_TENSILE_LIBPATH')
man = None
if lib and os.path.exists(os.path.join(lib, 'mkpin-manifest.json')):
    man = json.load(open(os.path.join(lib, 'mkpin-manifest.json')))
    print(f"pinned library: {lib}\n  table {man['table']}\n  solution {man['pinned_index']} code object {man['code_object']}", flush=True)
elif not a.allow_stock:
    sys.exit('HIPBLASLT_TENSILE_LIBPATH is not a pinned directory (no mkpin-manifest.json); pass --allow-stock to run on any tables')
os.environ.pop('TORCH_BLAS_PREFER_HIPBLASLT', None)
import torch
dev = torch.device('cuda:0'); dt = {'bf16': torch.bfloat16, 'fp16': torch.float16}[a.dtype]
p = torch.cuda.get_device_properties(dev)
print(f'torch {torch.__version__}, HIP {torch.version.hip}, {p.name}, case {a.case}, {a.dtype}, queue {a.queue}, check {a.check}', flush=True)
torch.manual_seed(a.seed); rnd = random.Random(a.seed)
jobs = []          # (label, callable returning the result tensor)
if a.case == '9279':
    w = torch.randn(4096, 5120, device=dev, dtype=dt) * 0.02
    for r in [int(x) for x in a.rows.split(',')]:
        x = torch.randn(r, 5120, device=dev, dtype=dt); y = torch.empty(r, 8192, device=dev, dtype=dt)
        jobs.append((f'rows{r}', (lambda x=x, y=y: torch.mm(x, w.t(), out=y[:, :4096]))))
elif a.case == '17314':
    A = torch.randn(73728, 256, device=dev, dtype=dt); B = torch.randn(73728, 128, device=dev, dtype=dt)
    out = torch.empty(256, 128, device=dev, dtype=dt)
    jobs.append(('nt', lambda: torch.mm(A.t(), B, out=out)))
else:
    A = torch.randn((a.k, a.m) if a.ta else (a.m, a.k), device=dev, dtype=dt); B = torch.randn((a.n, a.k) if a.tb else (a.k, a.n), device=dev, dtype=dt)
    out = torch.empty(a.m, a.n, device=dev, dtype=dt)
    jobs.append(('mm', lambda: torch.mm(A.t() if a.ta else A, B.t() if a.tb else B, out=out)))
torch.cuda.synchronize()
# which kernel does this really launch? (one GEMM per job, names from the profiler's device events)
names = set()
try:
    from torch.profiler import ProfilerActivity, profile
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        for _, f in jobs: f()
        torch.cuda.synchronize()
    names = {e.name for e in prof.events() if e.device_type.name == 'CUDA' and 'Cijk' in e.name}
except Exception as e:
    print(f'profiler unavailable: {e}', flush=True)
for n in sorted(names): print('KERNEL ' + n, flush=True)
if a.expect:
    if not names or not all(re.search(a.expect, n) for n in names):
        print(f'ABORT: launched kernel(s) do not all match --expect {a.expect!r} (or none was recorded)', flush=True); sys.exit(4)
if man and names and not any(man['kernelName'] in n or n in man['kernelName'] for n in names):
    print('ABORT: the pinned kernel is not the one launched (its predicates reject this problem?)', flush=True); sys.exit(4)
refs = {}
if a.check:
    for lab, f in jobs: refs[lab] = f().contiguous().clone().view(torch.int16)
    torch.cuda.synchronize()
    for lab in refs:   # same seed, same inputs: two arms with the same arithmetic must print the same number
        print(f'REF {lab} checksum {int(refs[lab].to(torch.int64).sum().item())} xor {int(torch.bitwise_xor(refs[lab].view(-1)[0::2], refs[lab].view(-1)[1::2]).to(torch.int64).sum().item()) if refs[lab].numel() % 2 == 0 else 0}', flush=True)
# --evict (2026-12-24): a second thread makes KFD evict and restore this process's queues while the GEMMs run.
#   register  as in TheRock#9279's script: hipHostRegister a buffer once, then every --evict-ms drop its pages
#             (MADV_DONTNEED) and touch them again, so the MMU notifier fires on a GPU-registered range.
#   svmfree   what a PyTorch training job does: every --evict-ms mmap a fresh --evict-mib MiB pageable buffer,
#             copy it to the GPU (ROCclr pins pageable copies over 1 MiB; on ROCm 7.2 libhsakmt registers them
#             through the SVM API and never unregisters), then munmap it (the SVM notifier evicts the queues).
#   copyonly  control for svmfree: the same copy every --evict-ms from ONE pageable buffer that is never unmapped.
import ctypes, threading
libc = ctypes.CDLL('libc.so.6', use_errno=True)
libc.mmap.restype = ctypes.c_void_p; libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]; libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
evst = {'n': 0, 'stop': False, 'err': None}
def evicted_ms():
    base = f'/sys/class/kfd/kfd/proc/{os.getpid()}'; tot = 0
    try:
        for d in os.listdir(base):
            if d.startswith('stats_'): tot = max(tot, int(open(f'{base}/{d}/evicted_ms').read().strip() or 0))
    except OSError: pass
    return tot
def evictor():
    nb = a.evict_mib << 20; side = torch.cuda.Stream(dev); dst = torch.empty(nb, dtype=torch.uint8, device=dev)
    try:
        if a.evict in ('register', 'copyonly'):
            addr = libc.mmap(None, nb, 3, 0x22, -1, 0)   # PROT_READ|WRITE, MAP_PRIVATE|ANONYMOUS
            ctypes.memset(addr, 1, nb)
        if a.evict == 'register':
            rc = torch.cuda.cudart().cudaHostRegister(addr, nb, 0)
            if int(rc) != 0: raise RuntimeError(f'hipHostRegister failed: {rc}')
        if a.evict == 'copyonly':
            ctypes.memset(addr, 1, nb); cbuf = (ctypes.c_uint8 * nb).from_address(addr)
        while not evst['stop']:
            time.sleep(a.evict_ms / 1000)
            if a.evict == 'register':
                libc.madvise(addr, nb, 4); ctypes.memset(addr, 1, nb)   # MADV_DONTNEED, then touch every page
            elif a.evict == 'copyonly':
                with torch.cuda.stream(side):
                    dst.copy_(torch.frombuffer(cbuf, dtype=torch.uint8))
                side.synchronize()
            else:
                addr = libc.mmap(None, nb, 3, 0x22, -1, 0); ctypes.memset(addr, 1, nb)
                buf = (ctypes.c_uint8 * nb).from_address(addr)
                with torch.cuda.stream(side):
                    dst.copy_(torch.frombuffer(buf, dtype=torch.uint8))
                side.synchronize(); del buf
                libc.munmap(addr, nb)
            evst['n'] += 1
    except Exception as e:
        evst['err'] = repr(e)
if a.evict != 'none':
    ev0 = evicted_ms(); threading.Thread(target=evictor, name='evictor', daemon=True).start()
    print(f'evictor: {a.evict}, every {a.evict_ms} ms, {a.evict_mib} MiB; KFD evicted_ms at start {ev0}', flush=True)
hb = os.environ.get('HB_FILE', 'heartbeat.txt'); done = events = 0; t0 = time.monotonic(); last = t0
def beat():
    with open(hb, 'w') as fh: fh.write(f'{time.time():.3f} {done} {events}\n')
beat()
while time.monotonic() - t0 < a.seconds:
    if a.check:
        lab, f = jobs[rnd.randrange(len(jobs))]; r = f()
        rb = r.contiguous().view(torch.int16)
        if not torch.equal(rb, refs[lab]):
            events += 1
            bad = (rb != refs[lab]).nonzero()[:8].tolist()
            print(f'WRONG gemm {done} {lab}: {len(bad)}+ elements differ, first at {bad}', flush=True)
        done += 1
        if done % a.queue: continue
    else:
        for _ in range(a.queue): jobs[rnd.randrange(len(jobs))][1]()
        torch.cuda.synchronize(); done += a.queue
    beat()
    if time.monotonic() - last > 30:
        last = time.monotonic(); print(f'  {done} GEMMs, {events} wrong-value events, {last - t0:.0f} s' + (f", evictor {evst['n']} rounds, evicted_ms {evicted_ms()}" + (f", ERROR {evst['err']}" if evst['err'] else '') if a.evict != 'none' else ''), flush=True)
evst['stop'] = True
torch.cuda.synchronize(); beat()
if a.evict != 'none': print(f"evictor: {evst['n']} rounds, KFD evicted_ms {evicted_ms()}, error {evst['err']}", flush=True)
print(f'DONE no hang: {done} GEMMs in {time.monotonic() - t0:.0f} s, {events} wrong-value events', flush=True)
sys.exit(5 if events else 0)
