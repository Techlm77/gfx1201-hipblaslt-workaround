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
Exit code: 0 = no wrong result seen, 5 = wrong results. "None seen" is not proof that a system is safe.

At the start it prints the torch and hipBLASLt in use (and HIPBLASLT_TENSILE_LIBPATH if set), so results from
different libraries can be told apart.

The product, in PyTorch terms, is out = x @ w.T, as in a linear layer. M, N, K always mean an M x N output and an
inner size K: x is M x K (M rows of K inputs), w is N x K (N outputs), both row-major, and out is written into the
first N columns of an M x 2N buffer, so its rows are 2N values apart. hipBLASLt gets it as a column-major "TN" GEMM
with m = N, n = M, k = K, lda = ldb = K, ldc = 2N. The default sizes: M = 95 to 103 (one product each), N = 4096,
K = 5120. The inputs are random with a fixed seed: x ~ N(0, 1), w ~ N(0, 1) x 0.02.

Other tests:
  --shape M,N,K      repeat one fixed product of this size instead (same layout), e.g. --shape 100,4096,5120
  --dtype fp16       fp16 instead of bf16 (with any test)
  --fresh-process N  start N new Python processes one after another, --pause-ms apart (default 5 ms). Each one makes
                     the same inputs, computes the product once (without --shape: each default size once) and writes
                     the output; every output is compared bit for bit with the first process's, and the result is
                     "W wrong of N". --seconds and --stop-after do not apply. A process that takes more than 5
                     minutes ends the test (the GPU may have hung). Exit code 1 if a process failed or hung and no
                     wrong result was seen.
  --preset KIND      llm, image, video, audio, training or all: realistic sizes for that kind of work (listed with
                     their sources in this file), each repeated for --seconds (default 5) as above, with one table row
                     per size. Forward products use the layout above. "training" adds the two backward products
                     autograd makes for each layer, with plain M x N outputs: dy @ w (input gradient, a column-major
                     "NN" GEMM) and dy.T @ x (weight gradient, "NT"). A preset takes about a minute, "all" about 5
                     minutes."""
import argparse, ctypes, hashlib, json, os, subprocess, sys, tempfile, time
import torch

DTYPES = {'bf16': torch.bfloat16, 'fp16': torch.float16}
CHILD_TIMEOUT = 300   # seconds: a --fresh-process process that takes longer counts as hung
FWD, DGRAD, WGRAD = 'x@w.T', 'dy@w', 'dy.T@x'

# --preset sizes: (M, N, K, layout, what), an M x N output with inner size K. The model sizes come from the public
# config.json files on Hugging Face named below (or from the model's code where the config leaves them out). The
# token counts are examples.
PRESETS = {
    # LLM linear layers and LM heads, at a 512-token prompt and at decode (one token, or 32 sequences at once).
    # meta-llama/Meta-Llama-3-8B: hidden_size 4096, intermediate_size 14336, 32 heads and 8 KV heads of 128 (so k/v
    # are 1024 wide), vocab_size 128256. meta-llama/Meta-Llama-3-70B: hidden_size 8192, intermediate_size 28672.
    # Qwen/Qwen3-8B: hidden_size 4096, intermediate_size 12288, vocab_size 151936.
    'llm': [
        (512, 4096, 4096, FWD, 'Llama-3-8B q_proj / o_proj, 512-token prompt'),
        (512, 1024, 4096, FWD, 'Llama-3-8B k_proj / v_proj, prompt'),
        (512, 14336, 4096, FWD, 'Llama-3-8B gate_proj / up_proj, prompt'),
        (512, 4096, 14336, FWD, 'Llama-3-8B down_proj, prompt'),
        (1, 14336, 4096, FWD, 'Llama-3-8B gate_proj / up_proj, decode'),
        (32, 4096, 14336, FWD, 'Llama-3-8B down_proj, decode of 32 sequences'),
        (1, 128256, 4096, FWD, 'Llama-3-8B LM head, decode'),
        (512, 12288, 4096, FWD, 'Qwen3-8B gate_proj / up_proj, prompt'),
        (1, 151936, 4096, FWD, 'Qwen3-8B LM head, decode'),
        (512, 8192, 8192, FWD, 'Llama-3-70B q_proj / o_proj, prompt'),
        (512, 28672, 8192, FWD, 'Llama-3-70B gate_proj / up_proj, prompt'),
    ],
    # Image generation at 1024 x 1024.
    # black-forest-labs/FLUX.1-dev transformer: 24 heads of 128 (3072 wide), joint_attention_dim 4096 (T5 text, up to
    # 512 tokens); MLP ratio 4 (12288) in the diffusers code; 64 x 64 = 4096 image tokens (VAE / 8, then 2 x 2
    # patches). Its single-stream blocks see 4096 + 512 tokens and project 3072 + 12288 = 15360 back to 3072.
    # Qwen/Qwen-Image transformer: also 24 heads of 128; joint_attention_dim 3584 (256 text tokens is an example).
    # stabilityai/stable-diffusion-xl-base-1.0 unet: block_out_channels 640 and 1280 (64 x 64 and 32 x 32 latent
    # tokens), cross_attention_dim 2048 (77 text tokens), GEGLU feed-forward (1280 -> 2 x 5120, 5120 -> 1280).
    'image': [
        (4096, 3072, 3072, FWD, 'FLUX.1 attention q/k/v/out, 4096 image tokens'),
        (4096, 12288, 3072, FWD, 'FLUX.1 MLP in'),
        (4096, 3072, 12288, FWD, 'FLUX.1 MLP out'),
        (4608, 12288, 3072, FWD, 'FLUX.1 single-stream MLP in, 4096 + 512 tokens'),
        (4608, 3072, 15360, FWD, 'FLUX.1 single-stream output'),
        (512, 3072, 4096, FWD, 'FLUX.1 text input, 512 T5 tokens'),
        (256, 3072, 3584, FWD, 'Qwen-Image text input, 256 tokens'),
        (4096, 640, 640, FWD, 'SDXL attention, 640 channels, 64 x 64 latents'),
        (1024, 1280, 1280, FWD, 'SDXL attention, 1280 channels, 32 x 32 latents'),
        (77, 1280, 2048, FWD, 'SDXL cross-attention k/v, 77 text tokens'),
        (1024, 10240, 1280, FWD, 'SDXL GEGLU in, 1280 channels'),
        (1024, 1280, 5120, FWD, 'SDXL feed-forward out, 1280 channels'),
    ],
    # Video generation. Wan-AI/Wan2.1-T2V-14B and Wan-AI/Wan2.1-T2V-1.3B: dim 5120 / 1536, ffn_dim 13824 / 8960,
    # text_len 512. From the Wan2.1 code: text_dim 4096 (umT5), patches of 1 x 2 x 2 over a VAE that divides time by 4
    # and space by 8, so 81 frames are 21 x 30 x 52 = 32,760 tokens at 832 x 480 and 21 x 45 x 80 = 75,600 at 1280 x 720.
    'video': [
        (32760, 5120, 5120, FWD, 'Wan2.1-14B self-attention, 480p, 81 frames'),
        (32760, 13824, 5120, FWD, 'Wan2.1-14B feed-forward in, 480p'),
        (32760, 5120, 13824, FWD, 'Wan2.1-14B feed-forward out, 480p'),
        (75600, 5120, 5120, FWD, 'Wan2.1-14B self-attention, 720p, 81 frames'),
        (512, 5120, 4096, FWD, 'Wan2.1-14B text embedding, 512 tokens'),
        (512, 5120, 5120, FWD, 'Wan2.1-14B cross-attention k/v'),
        (32760, 1536, 1536, FWD, 'Wan2.1-1.3B self-attention, 480p'),
        (32760, 8960, 1536, FWD, 'Wan2.1-1.3B feed-forward in, 480p'),
        (32760, 1536, 8960, FWD, 'Wan2.1-1.3B feed-forward out, 480p'),
    ],
    # Audio. openai/whisper-large-v3: d_model 1280, encoder_ffn_dim and decoder_ffn_dim 5120, vocab_size 51866,
    # max_source_positions 1500 (30 s of audio). parler-tts/parler-tts-mini-v1 (text to speech): decoder hidden_size
    # 1024, ffn_dim 4096, vocab_size 1088 for each of its 9 codebooks.
    'audio': [
        (1500, 1280, 1280, FWD, 'Whisper large-v3 encoder attention, 30 s'),
        (1500, 5120, 1280, FWD, 'Whisper large-v3 encoder MLP in'),
        (1500, 1280, 5120, FWD, 'Whisper large-v3 encoder MLP out'),
        (1, 5120, 1280, FWD, 'Whisper large-v3 decoder MLP in, one token'),
        (1, 51866, 1280, FWD, 'Whisper large-v3 vocabulary output, one token'),
        (1, 1024, 1024, FWD, 'Parler-TTS Mini attention, one step'),
        (1, 4096, 1024, FWD, 'Parler-TTS Mini MLP in, one step'),
        (1, 1024, 4096, FWD, 'Parler-TTS Mini MLP out, one step'),
        (1, 1088, 1024, FWD, 'Parler-TTS Mini head of one codebook'),
    ],
    # Training: Llama-3-8B layers (sizes as in "llm") at 4096 tokens a step, each forward product followed by the two
    # backward products autograd makes for it: the input gradient dy @ w and the weight gradient dy.T @ x.
    'training': [
        (4096, 14336, 4096, FWD, 'Llama-3-8B gate_proj / up_proj, forward'),
        (4096, 4096, 14336, DGRAD, 'gate_proj / up_proj, input gradient'),
        (14336, 4096, 4096, WGRAD, 'gate_proj / up_proj, weight gradient'),
        (4096, 4096, 14336, FWD, 'Llama-3-8B down_proj, forward'),
        (4096, 14336, 4096, DGRAD, 'down_proj, input gradient'),
        (4096, 14336, 4096, WGRAD, 'down_proj, weight gradient'),
        (4096, 1024, 4096, FWD, 'Llama-3-8B k_proj / v_proj, forward'),
        (4096, 4096, 1024, DGRAD, 'k_proj / v_proj, input gradient'),
        (1024, 4096, 4096, WGRAD, 'k_proj / v_proj, weight gradient'),
        (4096, 128256, 4096, FWD, 'Llama-3-8B LM head, forward'),
        (4096, 4096, 128256, DGRAD, 'LM head, input gradient'),
        (128256, 4096, 4096, WGRAD, 'LM head, weight gradient'),
    ],
}


def preset_sizes(kind):
    """The sizes of one preset; "all" is every preset, each size once."""
    if kind != 'all':
        return PRESETS[kind]
    seen, out = set(), []
    for e in (e for v in PRESETS.values() for e in v):
        if e[:4] not in seen:
            seen.add(e[:4]); out.append(e)
    return out


def shape_arg(s):
    try:
        m, n, k = (int(v) for v in s.split(','))
    except ValueError:
        raise argparse.ArgumentTypeError(f'{s!r}: expected M,N,K, e.g. 100,4096,5120') from None
    if min(m, n, k) < 1:
        raise argparse.ArgumentTypeError(f'{s!r}: M, N and K must be at least 1')
    return m, n, k


LAYOUTS = {"fwd": FWD, "dgrad": DGRAD, "wgrad": WGRAD}


def sizes(shape, layout="fwd"):
    """(M, N, K, layout) of the default test, or of --shape (with --layout)."""
    return [(*shape, LAYOUTS[layout])] if shape else [(rows, 4096, 5120, FWD) for rows in range(95, 104)]


def make_jobs(dev, dtype, todo):
    """Fixed inputs (seed 7) and an output for each (M, N, K, layout). Forward products with the same N, K share w."""
    torch.manual_seed(7)
    ws, jobs = {}, []
    for m, n, k, layout in todo:
        if layout == FWD:       # x (M x K) @ w.T, w is N x K; out = the first N columns of an M x 2N buffer
            if (n, k) not in ws:
                ws[n, k] = torch.randn(n, k, device=dev, dtype=dtype) * 0.02
            x = torch.randn(m, k, device=dev, dtype=dtype); y = torch.empty(m, 2 * n, device=dev, dtype=dtype)
            a, b, out = x, ws[n, k].t(), y[:, :n]
        elif layout == DGRAD:   # input gradient: dy (M x K) @ w (K x N)
            a = torch.randn(m, k, device=dev, dtype=dtype) * 0.02; b = torch.randn(k, n, device=dev, dtype=dtype) * 0.02
            out = torch.empty(m, n, device=dev, dtype=dtype)
        else:                   # weight gradient: dy.T (dy is K x M) @ x (K x N)
            a = (torch.randn(k, m, device=dev, dtype=dtype) * 0.02).t(); b = torch.randn(k, n, device=dev, dtype=dtype)
            out = torch.empty(m, n, device=dev, dtype=dtype)
        jobs.append((f'{m}x{k} by {k}x{n}', a, b, out))
    return jobs


def run(job):
    _, a, b, out = job
    torch.mm(a, b, out=out)
    return out.contiguous().view(torch.int16)      # compare the bits, so NaN is handled too


def differ(got, ref, dtype):
    ne = got != ref
    err = (got.view(dtype).double() - ref.view(dtype).double()).abs()[ne].max().item()
    return f'{int(ne.sum())} of {ne.numel()} values differ, in {int(ne.any(0).sum())} column(s); largest error {err:.3g}'


def repeat(jobs, seconds, stop_after, dtype):
    """The test: repeat the products and compare every result bit for bit with the first one."""
    ref = [run(j).clone() for j in jobs]
    n = wrong = 0; t0 = time.monotonic(); last = t0
    while time.monotonic() - t0 < seconds and wrong < stop_after:
        for j, r in zip(jobs, ref):
            got = run(j); n += 1
            if torch.equal(got, r): continue
            wrong += 1
            print(f'WRONG: product {n} ({j[0]}): {differ(got, r, dtype)}', flush=True)
            if wrong >= stop_after: break
        if time.monotonic() - last > 10: last = time.monotonic(); print(f'  {n} products, {wrong} wrong', flush=True)
    return n, wrong, t0


def hipblaslt_line():
    """The hipBLASLt this process has loaded (from /proc/self/maps), its kernel folder, and the override if set."""
    so = None
    try:
        with open('/proc/self/maps') as f:
            for line in f:
                p = line.split(None, 5)
                if len(p) == 6 and os.path.basename(p[5].strip()).startswith('libhipblaslt') and '.so' in p[5]:
                    so = p[5].strip(); break
    except OSError:
        pass
    s = (f'hipBLASLt {so}, kernel library {os.path.join(os.path.dirname(so), "hipblaslt", "library")}' if so
         else 'hipBLASLt: not loaded in this process')
    lp = os.environ.get('HIPBLASLT_TENSILE_LIBPATH')
    return s + (f', HIPBLASLT_TENSILE_LIBPATH={lp}' if lp else '')


def product_line(a):
    if a.shape:
        m, n, k = a.shape
        if a.layout == 'dgrad':
            return f'One {a.dtype} product: out ({m} x {n}) = dy ({m} x {k}) @ w ({k} x {n})'
        if a.layout == 'wgrad':
            return f'One {a.dtype} product: out ({m} x {n}) = dy.T (dy is {k} x {m}) @ x ({k} x {n})'
        return f'One {a.dtype} product: out ({m} x {n}) = x ({m} x {k}) @ w ({n} x {k}).T, in {n} of {2 * n} columns'
    return f'{a.dtype}, the default sizes (M = 95 to 103, N = 4096, K = 5120)'


def child(a):
    """One --fresh-process run: make the inputs, compute once, write the output bits to a file."""
    dev = torch.device('cuda:0')
    jobs = make_jobs(dev, DTYPES[a.dtype], sizes(a.shape, a.layout))
    out = torch.cat([run(j).flatten() for j in jobs]).cpu()
    inputs = [int(t.view(torch.int16).sum()) for j in jobs for t in j[1:3]]   # to check that all had the same inputs
    with open(a.child, 'wb') as f:
        f.write(ctypes.string_at(out.data_ptr(), out.numel() * out.element_size()))
    print('RESULT ' + json.dumps({'device': torch.cuda.get_device_name(dev), 'inputs': inputs}), flush=True)
    return 0


def fresh(a):
    """--fresh-process: the product once in each of N new processes, every output compared with the first one."""
    print(f'torch {torch.__version__}, HIP {torch.version.hip}', flush=True)     # this process does not use the GPU
    print(hipblaslt_line(), flush=True)
    print(product_line(a), flush=True)
    print(f'{a.fresh_process} new processes, {a.pause_ms:g} ms apart; each computes '
          f'{"the product" if a.shape else "each size"} once, and every output is compared bit for bit with the first',
          flush=True)
    dtype = DTYPES[a.dtype]
    parts = [(f'{m}x{k} by {k}x{n}', m, n) for m, n, k, _ in sizes(a.shape, a.layout)]
    ref = ref_t = ref_inputs = None; n = wrong = status = 0; t0 = last = time.monotonic()
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'out.bin')
        cmd = [sys.executable, os.path.abspath(__file__), '--dtype', a.dtype, '--child', path]
        if a.shape:
            cmd += ['--shape', ','.join(map(str, a.shape)), '--layout', a.layout]
        for i in range(1, a.fresh_process + 1):
            if i > 1:
                time.sleep(a.pause_ms / 1000)
            if os.path.exists(path):
                os.remove(path)
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                out, err = p.communicate(timeout=CHILD_TIMEOUT)
            except subprocess.TimeoutExpired:
                p.kill()
                print(f'process {i} did not finish in {CHILD_TIMEOUT} s: the GPU may have hung (see the kernel log)',
                      flush=True)
                status = 1; break
            res = [line[7:] for line in out.splitlines() if line.startswith('RESULT ')]
            data = None
            if os.path.exists(path):
                with open(path, 'rb') as f:
                    data = f.read()
            if p.returncode or not res or data is None or (ref is not None and len(data) != len(ref)):
                print(f'process {i} failed (exit code {p.returncode}):', flush=True)
                for line in err.strip().splitlines()[-5:]:
                    print('  ' + line, flush=True)
                status = 1; break
            info = json.loads(res[-1])
            if ref is None:
                ref, ref_inputs = data, info['inputs']
                ref_t = torch.frombuffer(bytearray(data), dtype=torch.int16)
                print(f'  process 1 on {info["device"]}: output sha256 {hashlib.sha256(data).hexdigest()[:16]}',
                      flush=True)
            elif info['inputs'] != ref_inputs:
                print(f'process {i} made other inputs than process 1, so this test does not work here', flush=True)
                status = 1; break
            elif data != ref:
                wrong += 1; got = torch.frombuffer(bytearray(data), dtype=torch.int16); off = 0
                for label, m, cols in parts:
                    g, r = got[off:off + m * cols].view(m, cols), ref_t[off:off + m * cols].view(m, cols)
                    off += m * cols
                    if not torch.equal(g, r):
                        print(f'WRONG: process {i} ({label}): {differ(g, r, dtype)}', flush=True)
            n += 1
            if time.monotonic() - last > 10:
                last = time.monotonic(); print(f'  {n} processes, {wrong} wrong', flush=True)
    if n > 2 and wrong > (n - 1) / 2:
        print('Most outputs differ from the first one, so the first one may be the wrong one.', flush=True)
    verdict = 'WRONG RESULTS' if wrong else 'Stopped early' if status else 'No wrong result seen'
    print(f'{verdict}: {wrong} wrong of {n} processes in {time.monotonic() - t0:.1f} s')
    return 5 if wrong else status


def preset(a, dev, dtype):
    """--preset: each size of one kind of work repeated for a few seconds, with one table row for it."""
    todo = preset_sizes(a.preset); secs = 5 if a.seconds is None else a.seconds
    print(f'Preset {a.preset}: {len(todo)} sizes, {a.dtype}, {secs:g} s each (an M x N output, inner size K)', flush=True)
    print(f'  {"M,N,K":<17} {"layout":<7} {"products":>9} {"wrong":>6}  what', flush=True)
    total = bad = 0; t0 = time.monotonic()
    for m, n, k, layout, what in todo:
        shape = f'{m},{n},{k}'
        try:
            p, w, _ = repeat(make_jobs(dev, dtype, [(m, n, k, layout)]), secs, a.stop_after, dtype)
        except torch.cuda.OutOfMemoryError:
            p = None
        torch.cuda.empty_cache()
        if p is None:
            print(f'  {shape:<17} {layout:<7} skipped, not enough GPU memory  ({what})', flush=True)
            continue
        total += p; bad += w
        print(f'  {shape:<17} {layout:<7} {p:>9,} {w:>6}  {what}', flush=True)
    print(f'{"WRONG RESULTS" if bad else "No wrong result seen"}: {bad} of {total:,} products in '
          f'{time.monotonic() - t0:.1f} s')
    return 5 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--seconds', type=float, help='how long to repeat (default 60; with --preset, per size, default 5)')
    ap.add_argument('--stop-after', type=int, default=5,
                    help='stop at this many wrong results (default 5; with --preset, per size)')
    ap.add_argument('--shape', type=shape_arg, metavar='M,N,K', help='repeat one fixed product of this size')
    ap.add_argument('--dtype', choices=sorted(DTYPES), default='bf16', help='bf16 (default) or fp16')
    ap.add_argument('--layout', choices=list(LAYOUTS), default='fwd',
                    help='with --shape: fwd = x @ w.T (a linear layer, default), dgrad = dy @ w (its input gradient), '
                         'wgrad = dy.T @ x (its weight gradient)')
    ap.add_argument('--fresh-process', type=int, metavar='N', help='compute the product once in each of N new processes')
    ap.add_argument('--pause-ms', type=float, default=5, help='pause between two --fresh-process launches (default 5)')
    ap.add_argument('--preset', choices=list(PRESETS) + ['all'], help='realistic sizes for one kind of work')
    ap.add_argument('--child', metavar='FILE', help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.preset and (a.shape or a.fresh_process is not None):
        ap.error('--preset cannot be combined with --shape or --fresh-process')
    if a.fresh_process is not None and a.fresh_process < 1:
        ap.error('--fresh-process needs at least 1 process')
    if a.pause_ms < 0:
        ap.error('--pause-ms cannot be negative')
    if a.child:
        return child(a)
    if a.fresh_process:
        return fresh(a)
    dev = torch.device('cuda:0'); dtype = DTYPES[a.dtype]
    print(f'torch {torch.__version__}, HIP {torch.version.hip}, {torch.cuda.get_device_name(dev)}', flush=True)
    print(hipblaslt_line(), flush=True)
    if a.preset:
        return preset(a, dev, dtype)
    if a.shape or a.dtype != 'bf16':
        print(product_line(a), flush=True)
    n, wrong, t0 = repeat(make_jobs(dev, dtype, sizes(a.shape, a.layout)), 60 if a.seconds is None else a.seconds,
                          a.stop_after, dtype)
    print(f'{"WRONG RESULTS" if wrong else "No wrong result seen"}: {wrong} of {n} products in {time.monotonic() - t0:.1f} s')
    return 5 if wrong else 0


if __name__ == '__main__':
    sys.exit(main())
