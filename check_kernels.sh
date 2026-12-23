#!/bin/bash
# SPDX-License-Identifier: MIT
# check_kernels.sh: run any program for a while with the HIP runtime's kernel log on, and list the hipBLASLt GEMM
# kernels it launched, counting those from the hang-prone gfx1201 families (MT128x128x32, MT32x32x128, MT16x32x256).
#
#   ./check_kernels.sh 120 -- python3 my_training.py --my-args     # at most 120 seconds
#   ./check_kernels.sh 60 -- python3 tools/torch_sweep.py 50
#
# Run it with HIPBLASLT_TENSILE_LIBPATH set to your patched copy: PASS means hipBLASLt ran and picked none of the
# hang-prone kernels. (Without the patch it shows whether your workload uses them, but then it also runs them, which
# is the hang risk: keep such a run short.) The kernel log slows the program down a lot; that is expected.
set -u
if [ $# -lt 3 ] || [ "$2" != "--" ]; then
    echo "usage: $0 SECONDS -- COMMAND [ARGS...]" >&2; exit 2
fi
secs=$1; shift 2
log=$(mktemp -t check_kernels.XXXXXX)
echo "HIPBLASLT_TENSILE_LIBPATH=${HIPBLASLT_TENSILE_LIBPATH:-<not set: stock tables>}"
echo "running for at most ${secs} s: $*"
AMD_LOG_LEVEL=3 timeout -s INT -k 30 "$secs" "$@" 2>&1 \
  | awk '/ShaderName/ { n = $0; sub(/.*ShaderName *: */, "", n); sub(/[ ,].*/, "", n)
                        if (!(n in seen)) { seen[n] = 1; print "KERNEL " n; fflush() }; next }
         !/^:[0-9]:/ { print "OUT " $0; fflush() }' > "$log"
rc=${PIPESTATUS[0]}
grep '^OUT ' "$log" | tail -n 5 | cut -c5-
lt=$(grep '^KERNEL ' "$log" | grep -c 'UserArgs')
bad=$(grep '^KERNEL ' "$log" | grep 'UserArgs' | grep -cE '_MT(128x128x32|32x32x128|16x32x256)_')
echo
echo "exit $rc; distinct hipBLASLt kernels: $lt; from the hang-prone families: $bad"
if [ "$bad" -gt 0 ]; then
    grep '^KERNEL ' "$log" | grep 'UserArgs' | grep -E '_MT(128x128x32|32x32x128|16x32x256)_' | cut -c8-120 | head -5
    echo "FAIL: hang-prone kernels ran (is HIPBLASLT_TENSILE_LIBPATH set to a patched copy for this hipBLASLt?)"
    rm -f "$log"; exit 1
elif [ "$lt" -eq 0 ]; then
    echo "UNCLEAR: no hipBLASLt kernel ran (the program uses another library, or it ended before its first GEMM)"
    rm -f "$log"; exit 3
fi
echo "PASS: hipBLASLt ran $lt different kernels, none from the hang-prone families"
rm -f "$log"
