#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""check_wrong_results.py: does this GPU + ROCm + hipBLASLt give the same bf16 matmul result every time?

    python check_wrong_results.py                 # the installed library
    HIPBLASLT_TENSILE_LIBPATH=<patched directory> python check_wrong_results.py

It repeats a few bf16 matrix products of the sizes from ROCm/TheRock#9279 and compares every result, bit for bit, with
the first one. The inputs never change, so every difference is a wrong result. It needs only PyTorch, and no copies
between host and GPU run during the test.

It stops at the 5th wrong result, or after --seconds (default 60). WARNING: on affected systems the same kernel can
also hang the GPU, and a reboot may be needed. Save your work first.
Exit code: 0 = no wrong result seen, 5 = wrong results. "None seen" is not proof that a system is safe."""
import argparse, sys, time
import torch

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--seconds', type=float, default=60); ap.add_argument('--stop-after', type=int, default=5)
a = ap.parse_args()
dev = torch.device('cuda:0'); torch.manual_seed(7)
print(f'torch {torch.__version__}, HIP {torch.version.hip}, {torch.cuda.get_device_name(dev)}', flush=True)
w = torch.randn(4096, 5120, device=dev, dtype=torch.bfloat16) * 0.02
jobs = []
for rows in range(95, 104):
    x = torch.randn(rows, 5120, device=dev, dtype=torch.bfloat16); y = torch.empty(rows, 8192, device=dev, dtype=torch.bfloat16)
    jobs.append((rows, x, y))

def run(job):
    _, x, y = job
    torch.mm(x, w.t(), out=y[:, :4096])
    return y[:, :4096].contiguous().view(torch.int16)      # compare the bits, so NaN is handled too

ref = [run(j).clone() for j in jobs]
n = wrong = 0; t0 = time.monotonic(); last = t0
while time.monotonic() - t0 < a.seconds and wrong < a.stop_after:
    for j, r in zip(jobs, ref):
        got = run(j); n += 1
        if torch.equal(got, r): continue
        wrong += 1; ne = got != r
        err = (got.view(torch.bfloat16).double() - r.view(torch.bfloat16).double()).abs()[ne].max().item()
        print(f'WRONG: product {n} ({j[0]}x5120 by 5120x4096): {int(ne.sum())} of {ne.numel()} values differ, '
              f'in {int(ne.any(0).sum())} column(s); largest error {err:.3g}', flush=True)
        if wrong >= a.stop_after: break
    if time.monotonic() - last > 10: last = time.monotonic(); print(f'  {n} products, {wrong} wrong', flush=True)
print(f'{"WRONG RESULTS" if wrong else "No wrong result seen"}: {wrong} of {n} products in {time.monotonic() - t0:.1f} s')
sys.exit(5 if wrong else 0)
