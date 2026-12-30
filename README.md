# gfx1201 hipBLASLt hang workaround (Radeon AI PRO R9700, RX 9070, RX 9070 XT)

**Unofficial.** Not made or endorsed by AMD. It changes nothing in your ROCm or PyTorch install, and undoing it is
unsetting one environment variable.

## The problem

On gfx1201 cards (Radeon AI PRO R9700, RX 9070, RX 9070 XT), long GPU compute jobs on Linux can hang the GPU. The
program stops making progress, and after a while the kernel log shows lines like these:

```
amdgpu 0000:03:00.0: MES(0) failed to respond to msg=REMOVE_QUEUE
amdgpu 0000:03:00.0: failed to remove queue from MES, doorbell=0x...
amdgpu 0000:03:00.0: MES(0) failed to respond to msg=SUSPEND
amdgpu 0000:03:00.0: failed to suspend all gangs
amdgpu 0000:03:00.0: MES might be in unrecoverable state, issue a GPU reset
amdgpu 0000:03:00.0: GPU mode1 reset
amdgpu 0000:03:00.0: VRAM is lost due to GPU reset!
```

The log can instead end with `[drm] device wedged, but no recovery needed`, with the card stuck until a reboot: see
"If the GPU hangs anyway" below.

Public reports trace this to a few hipBLASLt GEMM kernel families that the library picks for gfx1201:

| Kernel family | Upstream report |
|---|---|
| `MT128x128x32` | [ROCm/rocm-libraries#18474](https://github.com/ROCm/rocm-libraries/issues/18474) (wrong results and hangs, with the reproducer; first reported in [ROCm/TheRock#9279](https://github.com/ROCm/TheRock/issues/9279), which is now about PCIe AtomicOps on Intel Rocket Lake hosts) |
| `MT32x32x128` | [ROCm/rocm-libraries#17314](https://github.com/ROCm/rocm-libraries/issues/17314) |
| `MT16x32x256` | [ROCm/rocm-libraries#18224](https://github.com/ROCm/rocm-libraries/issues/18224) (hangs on one multi-GPU host; its reporter now suspects one faulty card, and no wrong results have been shown) |

They are still selected in the newest libraries checked here. Table entries that pick them:

| Library | MT128x128x32 | MT32x32x128 | MT16x32x256 |
|---|---|---|---|
| hipBLASLt in the PyTorch 2.11 ROCm 7.2 wheel | 18,034 | 4,587 | 0 |
| hipBLASLt from ROCm 10.0 (AMD's Python wheels, as used by PyTorch 2.15) | 139,341 | 8,163 | 3,986 |
| hipBLASLt from ROCm 10.2 (Arch Linux packages) | 139,175 | 8,145 | 3,959 |
| hipBLASLt from AMD's ROCm 10.4 nightly of 25 Dec 2026 (Python wheels) | 81,482 | 3,129 | 3,722 |

Anything that ends up in hipBLASLt can hit them: PyTorch (training and inference), and libraries that use rocBLAS,
which hands many gfx1201 GEMMs to hipBLASLt.

AMD's official workaround (`TORCH_BLAS_PREFER_HIPBLASLT=0` and `ROCBLAS_USE_HIPBLASLT=0`, so that rocBLAS's own
kernels do the work) also stopped the hang in a 10-hour test here, but the same training job ran about **4× slower**.

**On PyTorch 2.11 and older those two variables are not enough.** Those versions only act on
`TORCH_BLAS_PREFER_HIPBLASLT=1` and ignore `0` (fixed in 2.12). With only a gfx1201 card visible, PyTorch 2.11 still ran
hipBLASLt kernels with both variables set. The 10-hour test above also switched the library in Python, which works:

```python
torch.backends.cuda.preferred_blas_library("cublas")   # means rocBLAS on ROCm; also set ROCBLAS_USE_HIPBLASLT=0
```

`ROCBLAS_USE_HIPBLASLT=0` is needed as well: without it rocBLAS passed every GEMM in the test back to hipBLASLt.
Which kernels ran for the same bf16 products (HIP kernel log, 25 Dec 2026):

| Settings, one R9700 visible | PyTorch 2.11.0+rocm7.2 | PyTorch 2.15.0+rocm10.0 |
|---|---|---|
| both variables `=0` | hipBLASLt | rocBLAS |
| `preferred_blas_library("cublas")` only | hipBLASLt (through rocBLAS) | not tested |
| `preferred_blas_library("cublas")` and `ROCBLAS_USE_HIPBLASLT=0` | rocBLAS | rocBLAS |

### Wrong results, not only hangs

On the test card here, the `MT128x128x32` kernel ([rocm-libraries#18474](https://github.com/ROCm/rocm-libraries/issues/18474)) also **silently returns wrong results**, and does so
long before it hangs. The same bf16 matrix product, on the same inputs, repeated and compared bit for bit
(PyTorch 2.11.0+rocm7.2, 24 Dec 2026):

| Kernel selection | Products | Wrong |
|---|---|---|
| Stock tables (`MT128x128x32`), one 20 s run | 14,780 | 41, then the GPU hung |
| Patched tables, one 60 s run | 418,181 | 0 |

Most wrong products differ in one output column by a small amount, but a few held values from 1e24 up to 1e34. Wrong
values together with hangs were first reported for `MT32x32x128` in
[rocm-libraries#17314](https://github.com/ROCm/rocm-libraries/issues/17314).

`check_wrong_results.py` tests your own system, usually within seconds. It now has results from two gfx1201 cards,
each with the hipBLASLt bundled in PyTorch's ROCm 7.2 wheels (the same 18,034 / 4,587 / 0 hang-prone table entries):

| Card | Tables | Result |
|---|---|---|
| Radeon AI PRO R9700 (here), PyTorch 2.11.0+rocm7.2, kernel 7.3.9 | stock | 5 wrong in 0.3 to 0.4 s, three runs out of three |
| | patched | 0 wrong in 138,033 |
| RX 9070 XT ([another user](https://github.com/ROCm/TheRock/issues/9279#issuecomment-8062371265)), PyTorch 2.14.1+rocm7.2, kernel 7.3.9 | stock | 5 wrong in 48 products (1.2 s); the next two runs hung the GPU with the same `MES ... REMOVE_QUEUE` / `SUSPEND` / `device wedged` messages, and it needed a reboot |
| | patched | 0 wrong in 352,809 (60 s), no hang |

So it is not one board: the same library gives wrong results and hangs on both cards, and the patched tables
stopped both on both. **It can hang the GPU on an affected system**, so save your work first:

```bash
python3 check_wrong_results.py                                                               # stock
HIPBLASLT_TENSILE_LIBPATH=~/hipblaslt-gfx1201-patched python3 check_wrong_results.py          # patched
```

**It depends strongly on the matrix size.** The high rate above needs this exact weight size (4096 × 5120) *and* an input
length that keeps changing (95 to 103 rows): 31 of 6,066 products were wrong. With one fixed length it was 5 of 77,891.
Neighbouring sizes with changing lengths gave 0 of 48,033 (3 seconds each), but an earlier 4096 × 4096 run had 1 wrong of
24,111, and an earlier fixed-length run (4096 × 5120, 100 rows) hung the GPU: rarer is not the same as safe. A clean result for one workload says
little about another, and the high rate above is a worst case, not what every program will see.

Other ways to run it (`--help` explains the layout):

- `--shape M,N,K` repeats one fixed product instead: an M × N output with inner size K, as in a linear layer (the
  input is M × K, the weight N × K). The default run uses M = 95 to 103, N = 4096, K = 5120, so
  `--shape 100,4096,5120` is the fixed-length case above. `--dtype fp16` switches to fp16.
- `--fresh-process N` starts N new processes one after another, 5 ms apart (`--pause-ms`). Each one computes the
  product once, and every output is compared bit for bit with the first: the method of the Unsloth report below.
  `--shape 512,1024,151936 --layout dgrad --fresh-process 1000` uses their size as an LM head's input gradient
  (`dy @ w`), the layout that gave wrong results here through `MT128x128x32` (see "What has been tested"); their
  program's layout is not stated. `--layout` (`fwd`, `dgrad`, `wgrad`) picks which product `--shape` repeats.
- `--preset llm` (or `image`, `video`, `audio`, `training`, `all`) repeats 9 to 12 sizes from public models of that
  kind, 5 seconds each, and prints one row per size. The sizes and their sources are listed in the script.

At the start it prints the torch and hipBLASLt it uses (and `HIPBLASLT_TENSILE_LIBPATH` if set), so results from
different libraries can be told apart.

### What about LLMs?

Tested on the same card, PyTorch 2.11.0+rocm7.2, bf16, the same prompts repeated and compared bit for bit:

| Model and tables | Passes | Changed | Prompt tokens/s | Generated tokens/s |
|---|---|---|---|---|
| Qwen3-8B, stock | 159 | 0 | 4,442 | 23.8 |
| Qwen3-8B, patched | 135 | 0 | 3,763 | 23.9 |
| Qwen3-14B, stock | 129, and 5,528 in a 10-minute run | 0 | 2,771 | 14.3 |
| Qwen3-14B, patched | 111 | 0 | 2,364 | 14.8 |

- On the stock tables both models ran the `MT128x128x32` kernel for most of their matrix products, and **no error or hang
  was seen**. The runs were short, with one prompt at a time, so this does not show that LLM serving is safe: others
  report hangs with vLLM.
- **The patch has a cost:** prompt processing was about 15 % slower than stock with both models. Generation speed was
  about the same.
- **llama.cpp with quantised models did not use hipBLASLt at all** here (Qwen3-0.6B Q8_0 and Qwen3-8B Q4_K_M, ROCm
  10.2), so this bug and this patch do not apply to those two. The same held for image reading: llama.cpp v1.2.0 with
  a quantised Qwen4-35B-A3B and its BF16 vision encoder (`--mmproj`), a long text prompt and a picture, ran no
  hipBLASLt kernel at all, only llama.cpp's own kernels and three rocBLAS kernels, none from the three families
  (ROCm 10.2, 26 Dec 2026). Ollama 0.40.26 (ollama-rocm) with qwen3:8b ran no hipBLASLt kernel either. Fully
  unquantised (F16 / BF16) LLM weights were not tested in these two.

### What we know about the cause

**So far** (details in
[this comment](https://github.com/ROCm/TheRock/issues/9279#issuecomment-8043889359)): it is sensitive to timing inside the
kernel's main loop. All of these are test builds of that one kernel, on one card:

| Version of the kernel | Wrong results | 10-minute hang test |
|---|---|---|
| Unchanged | 45 of 18,498 | not run (hung within 21 to 195 s in the same setup) |
| Four local-memory waits in the main loop made complete | 3 of 274,358 | no hang |
| A short pause before four local-memory loads | 0 of 184,705 | no hang |
| The register hazard waits from [rocm-libraries#16097](https://github.com/ROCm/rocm-libraries/pull/16097) | 32 of 8,478 | not run (hung in a 20 s check) |

Why the timing matters is not known. These test kernels are not part of this repository: the patched tables avoid the
kernel altogether, which is faster than the pause and needs no modified GPU code.

If you trained or computed something on the stock tables with one of these kernels, its results may contain such
errors. `check_kernels.sh` (below) shows which kernels a workload uses.

### ROCm 10.0: no wrong results found here

With PyTorch 2.15.0+rocm10.0 (AMD's ROCm 10.0 wheels, HIP 7.15) and its **unchanged** tables, on the same R9700
(kernel 7.3.11, 30 Dec 2026), no wrong result and no hang came up in about 20 minutes of tests (numbers in
[What has been tested](#what-has-been-tested)):

- At the default size, ROCm 10.0 no longer picks `MT128x128x32`; it runs an `MT64x64x64` kernel there.
- At Unsloth's size it still runs `MT128x128x32`, and gave 0 wrong in 123,954 products, where the 7.2 wheel gave 5
  wrong in its first 123 the same morning.
- ROCm 10.0's build of that kernel has the same main loop as the 7.2 build plus seven gfx12 hazard waits
  (`s_wait_alu depctr_vm_vsrc(0)` or `depctr_va_vdst(0)`, and `s_delay_alu`). The closest 10.0 relative of the
  #18474 kernel is the same: its main loop only gains 46 such waits, one before every global load, some of which
  overwrite registers a shared-memory store read one to three instructions earlier. These waits may not be the
  reason: on 24 Dec, an `s_wait_alu` with every counter at 0 before each memory instruction in the main loop of
  the 7.2 kernel from #18474 still gave wrong results (5 in 2,320). Why the 10.0 build is clean is not known.

What this does not show: it is one card, a few sizes and short runs. The 10.0 tables still pick the three families
(139,341, 8,163 and 3,986 entries), and Confuzedstuff reported GPU hangs with ROCm 10.2's own hipBLASLt on RX 9070 XT
cards, with the kernel in flight not identified
([report](https://github.com/ROCm/TheRock/issues/9279#issuecomment-7677054330)). The patched tables work with
ROCm 10.0 too (`hipblaslt_patch.py` finds the wheel's library by itself); their speed cost there has not been
measured.

## What this does

`hipblaslt_patch.py` makes a **copy** of hipBLASLt's gfx1201 kernel-selection tables in which no entry selects a
kernel from those families. Each such entry is pointed at the nearest entry (by problem size) in the same table whose
kernel accepts the same problems. Newer libraries also have short lists of candidate kernels that hipBLASLt ranks for
each problem; a hang-prone kernel is taken out of such a list when another kernel in it accepts the same problems.
Every other file is a symlink to your installed library. You then point hipBLASLt at the copy with
`HIPBLASLT_TENSILE_LIBPATH`.

The hang-prone kernels are still in the library; they just never get picked. The replacements are tuned kernels
from the same tables. The cost against stock depends on the workload (about 15 % on LLM prompt processing, see above); our training job ran about 4× faster than on the
rocBLAS route.

## Use

Needs Python 3.9+ with `numpy` and `msgpack` (`python3 -m pip install numpy msgpack`).

```bash
git clone https://github.com/Techlm77/gfx1201-hipblaslt-workaround
cd gfx1201-hipblaslt-workaround

# 1. Is your install affected? (reads the tables, changes nothing)
python3 hipblaslt_patch.py --scan

# 2. Make the patched copy (seconds; 10-130 MB of rewritten tables, the rest are symlinks)
python3 hipblaslt_patch.py --out ~/hipblaslt-gfx1201-patched

# 3. Use it: set this before starting your program (or put it in your launcher / shell profile)
export HIPBLASLT_TENSILE_LIBPATH=~/hipblaslt-gfx1201-patched
```

`--scan` also counts the gfx12 `s_wait_alu` instructions in the library's small `extop_gfx1200.co` and
`extop_gfx1201.co` files. That is how Unsloth (see the reports below) tells builds that include
[rocm-libraries#16097](https://github.com/ROCm/rocm-libraries/pull/16097) (gfx12 register hazard waits, merged
24 Nov 2026) from older ones. It only dates the build: it is **not** a sign that the hangs or wrong results are fixed.
The 10.4 nightly in the table above has them; the other libraries there have none. The marker says nothing about
the matrix kernels themselves: ROCm 10.0's `extop` files have no such waits, yet its build of the `MT128x128x32`
kernel at Unsloth's size carries 505 `s_wait_alu`, where the 7.2 build of the same kernel has none (see
[ROCm 10.0](#rocm-100-no-wrong-results-found-here) below).

Which library gets patched:

- **PyTorch from pip** (ROCm wheels bring their own hipBLASLt): run the script with the same Python that runs your
  PyTorch, or pass `--stock .../site-packages/torch/lib/hipblaslt/library`. Some wheels (PyTorch with ROCm 10.0,
  AMD's own ROCm 7.10+ builds) take it from AMD's `rocm` wheels instead, in
  `site-packages/_rocm_sdk_libraries*/lib/hipblaslt/library`; the script finds that one too.
- **System ROCm** (`/opt/rocm`): found automatically when no PyTorch is installed, or pass
  `--stock /opt/rocm/lib/hipblaslt/library`. Newer ROCm releases keep one folder per GPU and compress the tables
  (`.dat.zlib`); the script handles both layouts.
- **Containers**: add `--copy` to copy the unchanged files instead of symlinking them, then mount or bake the folder
  in and set the variable inside the container.

`HIPBLASLT_TENSILE_LIBPATH` is read once per process by hipBLASLt itself, so it works for any program on top of it.
Programs that run with elevated rights (set-uid, file capabilities) ignore it, by hipBLASLt's own security rule.

**After every ROCm or PyTorch update, rebuild the copy.** The patched tables must match the installed library:

```bash
python3 hipblaslt_patch.py --verify ~/hipblaslt-gfx1201-patched   # says REBUILD NEEDED when they no longer match
```

**Undo:** `unset HIPBLASLT_TENSILE_LIBPATH` (and delete the folder).

## Using it with your setup

The variable has to be in the environment of the program that loads hipBLASLt when that program starts, and the copy
has to be built from the same hipBLASLt that the program loads. `check_wrong_results.py` prints which one PyTorch
loads. Setting the variable from inside a program that is already running was not tested.

- **A plain PyTorch script:** `export` the variable before starting it, or put it in front of the command:
  `HIPBLASLT_TENSILE_LIBPATH=~/hipblaslt-gfx1201-patched python3 your_script.py`. Build the copy with the same
  Python. Tested here (the PyTorch runs under "What has been tested").
- **ComfyUI:** on Linux with PyTorch from pip, ComfyUI uses the hipBLASLt bundled in that PyTorch wheel, so build the
  copy with the Python of ComfyUI's own environment (for example `venv/bin/python hipblaslt_patch.py --out ...` in
  its folder). Then start it with the variable in front (`HIPBLASLT_TENSILE_LIBPATH=... python main.py`), or put
  both in a small launch script. Tested here with a Qwen-Image 2.1 workflow (see "What has been tested").
- **Stable Diffusion WebUI-style launchers:** add `export HIPBLASLT_TENSILE_LIBPATH=...` to `webui-user.sh`, which
  `webui.sh` reads at start, and build the copy with the Python in the WebUI's `venv`. Not tested here.
- **vLLM:** set it in the environment of `vllm serve`, and build the copy from the PyTorch that vLLM runs on (inside
  its container, if it runs in one). Not tested here; others report hangs with vLLM.
- **Docker:** a container usually has its own PyTorch or ROCm, not the host's, so build the copy inside it, with its
  Python and `--copy`, into a mounted folder, and pass the variable with `-e`, for example
  `docker run -v ~/hipblaslt-patched:/opt/hipblaslt-patched -e HIPBLASLT_TENSILE_LIBPATH=/opt/hipblaslt-patched ...`
  (and once, inside it: `python3 hipblaslt_patch.py --copy --out /opt/hipblaslt-patched`). Not tested here.
- **systemd services:** add `Environment=HIPBLASLT_TENSILE_LIBPATH=/full/path/to/hipblaslt-gfx1201-patched` to the
  `[Service]` section (`systemctl edit <service>`) and restart the service. systemd does not expand `~`, so give
  the full path. Not tested here.
- **llama.cpp and Ollama:** in our test, llama.cpp with quantised models did not use hipBLASLt at all (Qwen3-0.6B
  Q8_0 and Qwen3-8B Q4_K_M, ROCm 10.2), and neither did a BF16 vision encoder reading a picture (llama.cpp v1.2.0),
  so the variable changes nothing there. That was with ROCm 10.2's rocBLAS: other ROCm versions can route rocBLAS
  work to hipBLASLt (PyTorch's 7.2 rocBLAS did here), so check yours. Fully F16 / BF16 LLM weights and Ollama were
  not tested. `check_kernels.sh` (below) shows whether a program uses hipBLASLt.

To check sizes like those of your kind of work, run `python3 check_wrong_results.py --preset <kind>` (`llm`,
`image`, `video`, `audio`, `training` or `all`), once without the variable and once with it. It can hang the GPU on
an affected system, so save your work first.

## Check it with your own workload

`check_kernels.sh` runs any command with the HIP runtime's kernel log on and lists the hipBLASLt kernels it launched:

```bash
export HIPBLASLT_TENSILE_LIBPATH=~/hipblaslt-gfx1201-patched
./check_kernels.sh 120 -- python3 your_script.py --your-args
```

`PASS` means hipBLASLt ran and picked nothing from the hang-prone families. The log slows the program down a lot,
so this is a check, not a way to run. Without the patch the same command shows whether your workload uses those
kernels at all, but then it also runs them, so keep that run short.

Two ready-made workloads are in `tools/`:

- `tools/torch_sweep.py SECONDS`: PyTorch matrix work of random sizes (linear layers forward and backward, batched
  matmuls; bf16, fp16, fp32).
- `tools/gemm_sweep.cpp`: the same idea against the system ROCm's hipBLASLt, without PyTorch
  (`hipcc -O2 -o gemm_sweep tools/gemm_sweep.cpp -lhipblaslt`, then `./gemm_sweep 60`).

The forced-hang reproducer from "What has been tested" is `tools/hang_ab.py`: one GEMM shape in a tight PyTorch loop,
with a second thread that makes the kernel driver evict and restore the process's GPU queues. **Save your work first:**
on an affected kernel it can hang the GPU, and the desktop with it if the display is on this card. The two runs that
hung on Linux 7.3.9 and not on 7.3.11, on the stock tables (`HIPBLASLT_TENSILE_LIBPATH` unset):

```bash
python3 -I tools/hang_ab.py --case 9279 --rows 100 --expect MT128x128x32 --allow-stock --evict copyonly --seconds 600
python3 -I tools/hang_ab.py --case 9279 --rows 100 --expect MT128x128x32 --allow-stock --evict svmfree --seconds 600
```

`--expect` stops the run before the loop if hipBLASLt picks another kernel for that shape on your install. A run
that does not hang ends with `DONE no hang: N GEMMs in 600 s`; a hang stops `heartbeat.txt` from changing and puts MES
lines in the kernel log (`journalctl -k`). With the patched tables that kernel is never chosen, so `--expect` stops
the run; use `check_wrong_results.py` for the patched side. `--check` compares every result with the first.

## What has been tested

On one Radeon AI PRO R9700 (32 GB), Arch Linux, kernel 7.3.9, linux-firmware 20261124 (MES firmware 0x97):

| Test | Library | Result |
|---|---|---|
| PyTorch bf16 training, one job, 24 hours | PyTorch 2.11.0+rocm7.2, patched | no hang, no amdgpu errors; about 4× the speed of the rocBLAS route |
| A long PyTorch inference job (about 40 minutes of full GPU load) | the same | no hang |
| Random-size PyTorch sweep, 55,399 workloads | the same | 1,453 different hipBLASLt kernels, none from the hang-prone families |
| Random-size hipBLASLt sweeps, 147,665 and 74,387 GEMMs | ROCm 10.2 (Arch), patched | about 2,000 different kernels, none from the hang-prone families, no errors |
| Real programs: image, video, speech, transcription, LLMs | stock and patched, see [the table below](#real-programs-stock-and-patched) | on the patched tables no program ran a kernel from the three families; no hang, no GPU error |
| Unsloth's product (see the reports below) as `dy @ w`: `--shape 512,1024,151936 --layout dgrad` | PyTorch 2.11.0+rocm7.2 | stock: 5 wrong in 54 products (0.4 s); patched: 0 in 47,324 (2 minutes); the other order and `x @ w.T`: 0 wrong on both |
| `--preset all`: 53 sizes from public LLM, image, video, audio and training models, 5 s each | the same | 0 wrong on both, stock (914,442 products) and patched (912,632): the wrong results stay specific to some sizes |
| ROCm 10.0 (PyTorch 2.15.0+rocm10.0 wheels, kernel 7.3.11, 30 Dec 2026): the default run (95 to 103 rows, 4096 × 5120) | stock and patched | stock picks an `MT64x64x64` kernel here, not one of the three families: 0 wrong in 1,940,310 products (5 minutes); patched: 0 in 385,866 (60 s) |
| ROCm 10.0: Unsloth's size, `--shape 512,1024,151936 --layout dgrad` | stock | still runs `MT128x128x32`: 0 wrong in 123,954 products (5 minutes) and in 300 fresh processes; the 7.2 wheel on the same card the same morning: 5 wrong in its first 123 products (0.6 s) |
| ROCm 10.0: five sizes from `--preset all` that run `MT128x128x32` there (FLUX.1 text input, Wan2.1-1.3B feed-forward, three Llama-3-8B training products) | stock | 0 wrong, 20 s each; the 7.2 wheel also gave 0 at these sizes, so they do not tell the two apart |
| ROCm 10.0: `--preset all` under `check_kernels.sh` | patched | 23 different kernels, none from the hang-prone families; 0 wrong in 102,818 products |

Before the patch, the same training job hung after 5 minutes to 2 hours, three times, on kernel 7.3.6.
**Caveat:** on kernel 7.3.9 the same job has since run 9½ hours on the *stock* tables (2.5 h and 7 h) without a
hang, with the display moved to the integrated GPU. At the earlier rate that would be unlikely by chance, so
something changed with the kernel update or the display move, and on this PC this job no longer shows what the
patch does. Others still report the hang on 7.3.8; see also the report from others below.

**Linux 7.3.11 (26 Dec 2026): the forced hang still happens.** The `MT128x128x32` kernel from #9279 in a tight loop
with a 4 MiB pageable host-to-GPU copy every 20 ms hung 3 times out of 3 on 7.3.9 (after 25, 37 and 196 s). On 7.3.11
two such runs came through 10 minutes each without a hang, but the next one, with `tools/hang_ab.py` as published here,
hung after 36 s (387,520 products) with the same GPU status as the hangs on 7.3.9 (`GRBM_STATUS 0xa840782c`) and no
amdgpu or MES line in the kernel log while it sat there. So the driver changes in 7.3.10 and 7.3.11 (userptr, SVM,
TBA/TMA and MES fixes, all also in 7.4) do not remove it; the two clean runs were luck. Nor do they make it recoverable:
when the stuck process was killed, MES did not answer `REMOVE_QUEUE` or `SUSPEND`, the driver logged "device wedged, but
no recovery needed", yet the card stayed busy and unusable until a reboot. On Linux 7.4.0 two RX 9070 XT hung and
wedged the same way, the one that drives a display included; that card recovered once, through a full reset set off by
a desktop program's graphics timeout, not by the hang (see "Reports from others"). **The wrong results did not
change either:** the stock tables still gave 5 wrong products in 0.3 s, and the patched tables none. The patch is still
needed, for the hangs and for correct results.

Not tested here: running the 10.4-nightly tables on a GPU (they are built and checked), the RX 9070,
and long runs on ROCm 10.2 (the RX 9070 XT has a
result from another user: see below). If you try it, please open an issue with what you ran and whether it held, so
this list can grow.

### Real programs, stock and patched

Each program ran twice: once on the stock tables and once on the patched copy, with the same input and seed, under
`check_kernels.sh` (which lists every hipBLASLt kernel the program launches). The two outputs were then compared.
Linux 7.3.11 and PyTorch 2.11.0+rocm7.2 unless noted (26 Dec 2026).

| Program | Stock: kernels from the three families | Patched | Stock against patched output |
|---|---|---|---|
| ComfyUI, image: Qwen-Image 2.1 (INT8 weights), 1024 × 1024, 35 steps (kernel 7.3.9, PyTorch 2.14.1+rocm7.2, ComfyUI's own) | 2 (`MT128x128x32`) | 0 | the same picture (average pixel difference 0.09 of 255); patched about 8 % slower (56 s against 52 s) |
| ComfyUI 0.44.0, video: Wan 2.2 TI2V 5B (fp16), 640 × 352, 33 frames, 15 steps (PyTorch 2.14.1+rocm7.2) | 6 (`MT128x128x32`, mostly fp16) | 0 | the same scene with different fine detail (frames differ by 13 to 15 of 255 on average); patched about 30 % slower (32 s against 24 to 26 s) |
| Text to speech: Maya1, Qwen3-TTS VoiceDesign | 3 each | 0 | different audio, the same words |
| Text to speech: VoxCPM2 voice design | 2 | 0 | bit-identical audio |
| Text to speech: Dia2-2B, Chatterbox-Turbo, Irodori-TTS v5 Small (Japanese) | 0 | 0 | bit-identical audio |
| Speech recognition: Whisper large-v3 and large-v3-turbo, Parakeet TDT 0.6B v3, Canary 1B v2, Qwen3-ASR 1.7B, Cohere Transcribe 2.0, a 4-second English clip | 2 or 3 each | 0 | the same text from each model |
| llama.cpp v1.2.0: quantised LLMs and a BF16 vision encoder (ROCm 10.2) | no hipBLASLt kernel at all | | not affected |
| Ollama 0.40.26 (ollama-rocm, system ROCm 10.2): qwen3:8b, a 2,024-token prompt | no hipBLASLt kernel at all | | not affected |

- **No GPU error or hang in any of these runs.** Each was one short run, so this shows which programs reach the
  three families, not how often they hang. Most of the PyTorch programs here did reach them.
- **Different output is not proof of a wrong result.** A different kernel adds the same numbers in a different
  order. A video model refines its frames over many steps, and a speech model that samples can pick a different
  sound after a tiny change, so small differences grow. Run again on the same tables, each video came out
  bit-identical, so the difference comes from the kernels, not from chance. The other way round, a program can run
  the bad kernels and still give the same output, as VoxCPM2 did: the wrong results appear only at some sizes.
- Every voice was transcribed again with Whisper: the stock and patched files said the same sentence. The speech
  runs were timed with the kernel log on, so their times are not compared here.

### Reports from others

- **Forced hang and wrong results on 2× RX 9070 XT (gfx1201), kernel 7.4.0** (7.4.0-5-cachyos, MES `0x97`, PyTorch
  2.14.1+rocm7.2), reported by Confuzedstuff
  ([TheRock#9279](https://github.com/ROCm/TheRock/issues/9279#issuecomment-8093401351)): `tools/hang_ab.py` on the stock
  tables hung with both evictors on both cards (`copyonly` after about 20,200 and 160 products, `svmfree` after about
  2,120). Both cards wedged through the same per-queue reset as the R9700 here (`failed to wait on hqd deactivate`,
  `device wedged, but no recovery needed`, the same MES status codes `0x81000301` and `0x81000602`; [kernel
  lines](https://github.com/ROCm/TheRock/issues/10783#issuecomment-8106898002)) and needed a reboot. The card that
  drives a display recovered once, through a MODE1 reset set off by a desktop program's graphics-ring timeout, not by
  the hang. The teardown failure is tracked in [TheRock#10783](https://github.com/ROCm/TheRock/issues/10783).
  `check_wrong_results.py` on the stock tables gave wrong products, one of them NaN, and then hung; with the patched
  tables, 0 wrong in 303,255 products and no hang. So Linux 7.4 fixes neither problem.
- **`check_wrong_results.py` on an RX 9070 XT (gfx1201)**, kernel 7.3.9, PyTorch 2.14.1+rocm7.2, reported by
  Confuzedstuff ([TheRock#9279](https://github.com/ROCm/TheRock/issues/9279#issuecomment-8062371265)): with the stock tables, 5 wrong
  results in 1.2 s, then two runs that hung the GPU with the same messages as here (reboot needed); with the patched
  tables, 0 wrong in 352,809 products and no hang. The wrong values were all with 95 to 97 rows, as here.
- **LLM inference server, 3× RX 9070 XT (gfx1201)**, kernel 7.3.9, ROCm 10.2 plus a ROCm 7.x library bundle, reported
  by Confuzedstuff ([TheRock#9279](https://github.com/ROCm/TheRock/issues/9279#issuecomment-8029849741)): no kernel from the three
  families was launched, and there were 0 hangs through very long prompts and a request-cancellation soak, at about
  1.8× the speed of their non-hipBLASLt fallback. **But** in two production rollouts, under real traffic, their
  engine produced bursts of non-finite (NaN / inf) outputs, and they rolled back. The cause is not found: it did not
  happen on a single test card, and their engine has open reports of its own about non-finite outputs on gfx1201.
  If you serve models with this, check your outputs for non-finite values before you rely on it, and keep a way
  back. (In the 24-hour patched training run here, every loss and gradient was finite.)

  The wrong results described above do not explain this report, because these kernels were not launched there.
- **Unsloth, Radeon AI PRO R9700**
  ([unslothai/unsloth#26586](https://github.com/unslothai/unsloth/pull/26586), merged 25 Dec 2026): on Linux, Unsloth
  Studio no longer lets an older system ROCm replace the hipBLASLt it ships with its llama.cpp for RX 9000 cards.
  Their test: the same program and the same bf16 product (1024 × 512, inner size 151,936), started again and again
  after a 5 ms pause, compared bit for bit. It gave 106 wrong of 23,025 with ROCm 7.13, 0 of 25,836 with ROCm 7.10
  and 0 of 26,151 with the ROCm that ships with their llama.cpp. They did not see a wrong product inside llama.cpp
  itself. They tell the newer builds apart by the waits from
  [rocm-libraries#16097](https://github.com/ROCm/rocm-libraries/pull/16097) and say the waits are not a proven cure.
  In our own test, the `MT128x128x32` kernel rebuilt with those waits changed nothing: about the same rate of wrong
  results, and it still hung ([details](https://github.com/ROCm/TheRock/issues/9279#issuecomment-8043008294)).
  Their size tested here (see "What has been tested"): as `dy @ w`, the layout of an LM head's input gradient, the
  stock 7.2 library gave 5 wrong results in 0.4 s through `MT128x128x32`, and the patched tables 0 in 47,324.
  Their follow-up ([30 Dec](https://github.com/unslothai/unsloth/pull/26586#issuecomment-8210689074)): since
  unsloth-zoo 2026.12.14 and Unsloth Studio v0.1.943-beta, training and image generation on these cards use changed
  tables without these kernels when PyTorch has a ROCm older than 7.14. Their llama.cpp bundle does reach
  `MT128x128x32` (through rocBLAS, for 16-bit products such as an F16 picture encoder); they found no wrong value
  there. With ROCm 10.0's unchanged tables, their size gave no wrong result here (see
  [ROCm 10.0](#rocm-100-no-wrong-results-found-here)).

## Known limits

- **One table entry has no safe replacement**, in every library in the table above: an FP8 × FP8 → BF8 GEMM with
  bias, near M = 4096, N = 832, K = 4096. The build output names it; ordinary fp32 / fp16 / bf16 work is fully
  covered.
- **Only these three kernel families.** If a different kernel turns out to hang, this does not cover it.
- **Only the default pick.** The patch changes which kernel hipBLASLt *selects* for a problem. Tools that time
  many candidate kernels per size (hipBLASLt tuning tools, PyTorch's TunableOp) may still try the hang-prone
  ones, so keep them off (`PYTORCH_TUNABLEOP_ENABLED=0`, the default) while using this. On the TheRock
  10.3.0a20261116 nightly there is a second trap for such tools: `getAllAlgos` for an fp32-output TN GEMM on gfx1201
  also lists 57 fp8 / int8 algorithms that `matmulIsAlgoSupported` rejects but `hipblasLtMatmul` runs, with wrong
  results ([ROCm/rocm-libraries#16080](https://github.com/ROCm/rocm-libraries/issues/16080); not in ROCm 10.1.0).
- **A separate bug the patch does not change:** on the PyTorch 2.11 / ROCm 7.2 library some stock "direct-to-VGPR"
  kernels (`DTVA1` / `DTVB1` in the name), seen in fp16 weight-gradient GEMMs (a bf16 / fp32 run faulted the same
  way), read slightly past the end of their input. When an input happens to end exactly at a GPU allocation edge, the program dies with
  `Memory access fault by GPU node-1 ... Reason: Page not present or supervisor privilege` and a `[gfxhub] page fault`
  in the kernel log. That is a crash, not a hang, and the stock tables pick the same kernels. The same over-read is
  traced in [ROCm/legacy-rocm-build#6413](https://github.com/ROCm/legacy-rocm-build/issues/6413): `global_load_tr` in
  direct-to-VGPR kernels with a transposed layout reads up to one load past the end, and faults only when that address
  is not mapped. [ROCm/rocm-libraries#8909](https://github.com/ROCm/rocm-libraries/pull/8909) bounds that load (merged
  August 2026); the fault is still reported there on ROCm 7.2.4 and 7.14.
- **Another wrong-results bug, not these kernels:** on gfx12, a GEMM whose launch grid needs more than 65,536 tiles in
  y or z (for example more than 2^19 = 524,288 rows with a small N) silently leaves part of the output unwritten, in
  rocBLAS and hipBLASLt alike ([ROCm/TheRock#9270](https://github.com/ROCm/TheRock/issues/9270),
  [ROCm/rocm-libraries#14983](https://github.com/ROCm/rocm-libraries/issues/14983)).
  [ROCm/rocm-libraries#2681](https://github.com/ROCm/rocm-libraries/pull/2681) fixed it in hipBLASLt's development
  branch (merged December 2025); a backport to ROCm 7.2
  ([#15172](https://github.com/ROCm/rocm-libraries/pull/15172)) was closed without being merged, and #14983, which
  covers the other libraries too, is still open (26 December 2026). The patch here does not change it, and
  `check_wrong_results.py` does not test it.

## If the GPU hangs anyway

Without the patch, or with a kernel family it does not cover, a hang ends in one of two ways:

- **The driver resets the card.** The log ends with `GPU mode1 reset` or `GPU reset(1) succeeded!`, as in "The
  problem" above. The program that hung is gone and the card's memory is lost, but the next program runs normally. In
  the reports here this happened only when something else set off the full reset, such as a desktop program's
  graphics timeout on the same card; the hang's own clean-up never did.
- **The card stays wedged.** While the program is stuck, the kernel logs nothing. When it is stopped, MES does not take
  its queue off the GPU (`MES(0) failed to respond to msg=REMOVE_QUEUE`, then `SUSPEND`; on kernels with the proposed
  MES patches it says `rejected` instead), the driver's reset of that one queue fails (`failed to wait on hqd
  deactivate`), and it logs `[drm] device wedged, but no recovery needed`. No full reset follows: the GPU stays at
  100 % busy and every new GPU program hangs too. Seen with and without a display on the card: the R9700 here (no
  display) on 7.3.9, 7.3.11 and AMD's development branch (amd-staging-drm-next, December 2026) with and without a
  proposed amdkfd fix, and two RX 9070 XT on 7.4.0, one of them driving a display. Without a fix, only a reboot or
  a forced reset (below) brings the card back.

Why the card stays wedged: when a queue cannot be dequeued, the driver resets that queue's compute pipe and, since
Linux 7.3 (commit `913c0d83be57`, "drm/amdgpu/mes12: enable compute MMIO pipe reset"), counts that as success. But a
memory request of the hung queue stays stuck in the shader pipeline (`GRBM_STATUS 0xa840782c`: `TA_BUSY`, `SPI_BUSY`,
`CP_BUSY`, with no wave and no process left), so every later queue hangs behind it. Before 7.3 the same failure fell
through to a full GPU reset.

What helps:

- **Use the patched tables.** They keep hipBLASLt off the kernels that start these hangs.
- **Save or checkpoint long jobs often**, and watch for progress stopping (a step counter or heartbeat file that
  stops changing): a wedged card raises no error by itself.
- **On a wedged card, force a full reset of that card**, or reboot; don't start more GPU programs on it, they only
  hang as well. `sudo bash tools/gpu_reset.sh` lists your AMD cards and their PCI addresses, and `sudo bash
  tools/gpu_reset.sh 0000:03:00.0` resets that one card through the driver's `amdgpu_gpu_recover` switch (debugfs,
  root only). Here it brought a wedged R9700 back in 2 s on 7.3.11, after which it ran normally. Everything on that
  card is lost, and a forced reset can fail and need a reboot, so save your work first.
- **A driver fix is on the amd-gfx list:**
  [drm/amdgpu: escalate if shader stays busy after a compute pipe reset](https://lore.kernel.org/all/20261228-fix3-staging-v4-1-ae207a570009@proton.me/)
  ([`kernel/`](kernel/)). When a queue reset has to fall back to a pipe reset, it checks, once all hung queues have
  been reset, that the shader pipeline goes idle; if it does not, the driver does the full reset itself. On 7.3.11
  with the fix (`kernel/7.3-backport.diff`), 16 forced hangs out of 16 recovered by themselves (MODE1 reset, then
  normal work), where the same kernel without it stays wedged. 10 of them were with the current version (v4),
  including runs with a monitor on the card, with the whole desktop drawn by it, and with the card passed through
  to a QEMU/KVM guest. Someone else confirmed it on RX 9070 XT cards with Linux 7.4.0, with this reproducer and with
  a real workload ([comment](https://github.com/ROCm/TheRock/issues/10783#issuecomment-8117913371)), and then tested v4
  on the same cards and replied on the list with a Tested-by
  ([reply](https://lore.kernel.org/all/179845624951.233190.15748263176274343785@iiconfuzedstuff/)). Until it is
  merged, it means building your own kernel. Discussion in
  [ROCm/TheRock#10783](https://github.com/ROCm/TheRock/issues/10783).

## Host freezes with MoE weights in host RAM (a general tip)

If you keep part of a model in host RAM (for example a MoE model's experts, offloaded) and the machine freezes during
long prompts, see [ROCm/TheRock#9861](https://github.com/ROCm/TheRock/issues/9861). A commenter on an R9700 traced it
to Linux moving GPU-registered host memory (transparent huge page compaction), which makes KFD stop the GPU's queues
each time. Setting THP defrag to `never`, khugepaged defrag to 0, `numa_balancing` to 0 and
`compaction_proactiveness` to 0 took those stops during a prompt from 3 to 0, with no speed cost, and the freezes
stopped. This is a different path from the forced hang above, which ran with no such queue stops at all.

## Host memory growth (a related, general tip)

If a long job's process memory (not GPU memory) keeps growing for hours, check how many different matrix sizes it
uses. hipBLASLt keeps host memory for every new GEMM problem it is asked about, for the life of the process:
7.9 KB per problem with the hipBLASLt in the PyTorch ROCm 7.2 wheel and 18.3 KB with ROCm 10.2. Destroying the
handle does not give it back. The memory sits in TensileLite's solution cache (`CachingLibrary`), which has no size
limit; this is reported upstream with a small reproducer in
[ROCm/rocm-libraries#18411](https://github.com/ROCm/rocm-libraries/issues/18411). Two fixes are proposed:
[#18420](https://github.com/ROCm/rocm-libraries/pull/18420) stops each problem being stored twice (half the growth
on ROCm 10.2), and [#18425](https://github.com/ROCm/rocm-libraries/pull/18425) puts a size limit on the cache. Neither is merged
yet (25 December 2026).

Tested together here on ROCm 10.2, 20,000 different GEMM problems on an R9700:

| hipBLASLt 10.2 | Host memory kept per new problem | Process memory at the end |
|---|---|---|
| unchanged | 18,304 B | 639 MB |
| #18420 | 9,136 B | 464 MB |
| #18420 + #18425 | 0 B once 4,096 problems are cached | 327 MB |

The selected kernels were identical in all 8,401 comparisons. The cost: a program that keeps cycling through more than
4,096 different problems spends about 6 microseconds per lookup instead of 4. `TENSILE_MAX_CACHE_SIZE` changes the limit.

[`patches/hipblaslt-10.2-cache-limit.patch`](patches/hipblaslt-10.2-cache-limit.patch) is that combination, for people
who build hipBLASLt themselves from the `therock-10.2` source of ROCm/rocm-libraries (`git apply` in its top folder).
It changes two headers of the host library `libtensilelite-host.so` and no GPU kernel. The cache limit is
[@nandhakumar-manikandasamy](https://github.com/nandhakumar-manikandasamy)'s work from #18425. It matches the code #18425 has since 25 December
(comments aside). The patch does not fix the hangs or the
wrong results; `hipblaslt_patch.py` is for those, and does not touch the cache.

One framework-level shape can make several GEMM problems (the forward GEMM and the two backward GEMMs, for
example), so the cost per shape can be higher: about 30 KB in our job. A program whose sizes change every step
(variable-length batches, for example) keeps meeting new shapes. In our training job that added about 1.8 GB per
hour.

The fix is to round the changing dimensions to a few fixed sizes, for example padding the time dimension of each
batch up to one of a handful of lengths:

```python
import math

def bucket(n, per_octave=8, minimum=8):
    """Round n up to one of `per_octave` steps per doubling (at least `minimum`)."""
    step = max(minimum, 2 ** max(0, n.bit_length() - 1) // per_octave)
    return math.ceil(n / step) * step

# e.g. pad a batch of sequences to bucket(longest) instead of to longest
```

With 8 steps per doubling, the padding costs about 6 % on average. In our job it held the process memory flat for
3 hours, where before it grew about 1.8 GB per hour, for about 5 % of speed.

## How this was made

This workaround, its tools and this README were made with AI assistance. Claude (Anthropic) did the investigation,
the code and the writing together with the maintainer. Since 26 December 2026 the bulk reading for research, such as
going through dozens of GitHub threads and web pages, is done locally by
[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) (Qwen team, Alibaba), running on an R9700, and Claude
checks what it found against the sources before anything is written here. The related bugs under "Known limits" were found that way. Test results
come from runs on real hardware: ours, unless the text names someone else's report.

## Files

| File | What it is |
|---|---|
| `hipblaslt_patch.py` | builds, scans and verifies the patched copy |
| `check_wrong_results.py` | repeats a bf16 matmul and reports results that change |
| `check_kernels.sh` | lists the hipBLASLt kernels any command launches |
| `tools/torch_sweep.py` | random-size PyTorch GEMM workload |
| `tools/gemm_sweep.cpp` | random-size hipBLASLt GEMM workload without PyTorch |
| `tools/hang_ab.py` | the forced-hang reproducer (one kernel in a loop, queues evicted alongside) |
| `tools/gpu_reset.sh` | forces a full reset of one wedged amdgpu card (root) |
| `kernel/` | the driver fix as sent to amd-gfx, and a plain diff for Linux 7.3.x |

MIT licence. Use at your own risk: this edits which kernel hipBLASLt chooses, not the kernels themselves.
