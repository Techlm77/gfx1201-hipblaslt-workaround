#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""torch_sweep: PyTorch matrix work of random sizes for a while (the forward, input-gradient and weight-gradient
GEMMs of linear layers, and batched matmuls; bf16, fp16 and fp32), so check_kernels.sh can list which GEMM kernels
PyTorch's hipBLASLt really picks on this GPU.

Every input is allocated with 1 MiB of spare room after it. On ROCm 7.2 some stock "direct-to-VGPR" kernels (DTVA1 /
DTVB1 in the name) read a little past the end of their input; when an input ends exactly at an allocation edge that
is a "Memory access fault by GPU ... Page not present" (a separate bug from the hang, patched tables or not). The
spare room keeps this tool about kernel selection. TORCH_SWEEP_EDGE=1 leaves it out.

    python3 torch_sweep.py 60      # 60 seconds
"""
import math
import os
import random
import sys
import time

import torch

PAD = (1 << 20) // 2   # 1 MiB of 16-bit elements


def main():
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0
    verbose = os.environ.get('TORCH_SWEEP_VERBOSE') == '1'   # print and sync each step
    pad = 0 if os.environ.get('TORCH_SWEEP_EDGE') == '1' else PAD
    dev = torch.device('cuda')
    print(f'torch_sweep: {torch.cuda.get_device_name(0)}, torch {torch.__version__}, HIP {torch.version.hip}, '
          f'BLAS {torch.backends.cuda.preferred_blas_library()}', flush=True)

    def tensor(shape, dt):
        n = math.prod(shape)
        return torch.empty(n + pad, device=dev, dtype=dt)[:n].view(shape).normal_()

    rng = random.Random(12345)
    size = lambda lo, hi: int(2 ** rng.uniform(math.log2(lo), math.log2(hi)))
    n = 0
    t0 = time.time()
    while time.time() - t0 < seconds:
        dt = rng.choice([torch.bfloat16, torch.float16, torch.float32])
        if rng.random() < 0.6:   # linear layer: y = x W^T (+ b), dX = g W, dW = g^T x
            rows, fin, fout = size(8, 16384), size(64, 8192), size(64, 8192)
            if rows * max(fin, fout) > (1 << 26) or fin * fout > (1 << 26):
                continue
            x, w, g = tensor((rows, fin), dt), tensor((fout, fin), dt), tensor((rows, fout), dt)
            b = tensor((fout,), dt) if rng.random() < 0.5 else None
            if verbose:
                print(f'step {n} linear {dt} rows={rows} in={fin} out={fout} bias={b is not None}', flush=True)
            torch.nn.functional.linear(x, w, b)
            g @ w
            g.t() @ x
        else:                     # batched matmul (attention-like)
            batch, m, k, nn = size(1, 64), size(16, 2048), size(16, 512), size(16, 2048)
            if batch * max(m * k, k * nn, m * nn) > (1 << 26):
                continue
            if verbose:
                print(f'step {n} bmm {dt} batch={batch} m={m} k={k} n={nn}', flush=True)
            torch.bmm(tensor((batch, m, k), dt), tensor((batch, k, nn), dt))
        if verbose:
            torch.cuda.synchronize()
        n += 1
    torch.cuda.synchronize()
    print(f'torch_sweep: {n} random matrix workloads in {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
