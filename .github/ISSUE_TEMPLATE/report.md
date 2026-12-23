---
name: Test report
about: Tell us whether the workaround held on your card and workload
title: "Report: <card> / <ROCm or PyTorch version> / <workload>"
---

**Card:** (R9700 / RX 9070 / RX 9070 XT, VRAM)
**OS and kernel:** (e.g. Ubuntu 24.04, 6.17)
**linux-firmware / MES version:** (`sudo cat /sys/kernel/debug/dri/*/amdgpu_firmware_info | grep MES`, if you know it)
**Library patched:** (PyTorch wheel version, or system ROCm version)
**`python3 hipblaslt_patch.py --scan` output:**

**Workload:** (training / LLM inference / image generation / other; framework and precision)
**How long it ran with the patch:**
**Result:** (held / still hung / other error)

**`./check_kernels.sh` result for your workload (PASS / FAIL / UNCLEAR):**

**Kernel log lines if it still hung** (`journalctl -k | grep -iE 'MES|queue|reset'`):
