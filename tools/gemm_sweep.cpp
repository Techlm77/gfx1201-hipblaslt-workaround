// SPDX-License-Identifier: MIT
// gemm_sweep: run many hipBLASLt GEMMs of random sizes (bf16 / fp16, both transposes), the way frameworks call it
// (top-1 heuristic algorithm), so check_kernels.sh can list which kernels hipBLASLt really picks on this GPU.
// No PyTorch needed: it links the system ROCm's hipBLASLt.
//
//   hipcc -O2 -o gemm_sweep gemm_sweep.cpp -lhipblaslt
//   ./gemm_sweep 60              # 60 seconds of random GEMMs
//   ./gemm_sweep 0 4096 4096 4096  # one size, a few times
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK_HIP(x)                                                                         \
    do {                                                                                     \
        hipError_t e_ = (x);                                                                 \
        if (e_ != hipSuccess) {                                                              \
            std::fprintf(stderr, "HIP error %s at %s:%d\n", hipGetErrorString(e_), __FILE__, \
                         __LINE__);                                                          \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)
#define CHECK_LT(x)                                                                              \
    do {                                                                                         \
        hipblasStatus_t s_ = (x);                                                                \
        if (s_ != HIPBLAS_STATUS_SUCCESS) {                                                      \
            std::fprintf(stderr, "hipBLASLt error %d at %s:%d\n", (int)s_, __FILE__, __LINE__); \
            return false;                                                                        \
        }                                                                                        \
    } while (0)

static const size_t MAX_ELEMS = size_t(1) << 26;  // 64 Mi elements per matrix (128 MiB in 16-bit)

static void *bufA, *bufB, *bufC, *work;
static const size_t WORK_BYTES = size_t(64) << 20;

static bool gemm(hipblasLtHandle_t h, hipDataType t, bool ta, bool tb, int64_t m, int64_t n, int64_t k,
                 int reps)
{
    hipblasLtMatmulDesc_t desc;
    hipblasLtMatrixLayout_t la, lb, lc;
    hipblasLtMatmulPreference_t pref;
    hipblasOperation_t opa = ta ? HIPBLAS_OP_T : HIPBLAS_OP_N, opb = tb ? HIPBLAS_OP_T : HIPBLAS_OP_N;
    CHECK_LT(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
    CHECK_LT(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opa, sizeof(opa)));
    CHECK_LT(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opb, sizeof(opb)));
    // column-major: A is m x k (k x m if transposed), B is k x n (n x k if transposed), C/D is m x n
    CHECK_LT(hipblasLtMatrixLayoutCreate(&la, t, ta ? k : m, ta ? m : k, ta ? k : m));
    CHECK_LT(hipblasLtMatrixLayoutCreate(&lb, t, tb ? n : k, tb ? k : n, tb ? n : k));
    CHECK_LT(hipblasLtMatrixLayoutCreate(&lc, t, m, n, m));
    CHECK_LT(hipblasLtMatmulPreferenceCreate(&pref));
    uint64_t wb = WORK_BYTES;
    CHECK_LT(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wb,
                                                   sizeof(wb)));
    hipblasLtMatmulHeuristicResult_t res[1];
    int found = 0;
    CHECK_LT(hipblasLtMatmulAlgoGetHeuristic(h, desc, la, lb, lc, lc, pref, 1, res, &found));
    float alpha = 1.0f, beta = 0.0f;
    bool ok = found > 0;
    for (int r = 0; ok && r < reps; ++r)
        ok = hipblasLtMatmul(h, desc, &alpha, bufA, la, bufB, lb, &beta, bufC, lc, bufC, lc, &res[0].algo,
                             work, WORK_BYTES, nullptr) == HIPBLAS_STATUS_SUCCESS;
    hipblasLtMatmulPreferenceDestroy(pref);
    hipblasLtMatrixLayoutDestroy(la);
    hipblasLtMatrixLayoutDestroy(lb);
    hipblasLtMatrixLayoutDestroy(lc);
    hipblasLtMatmulDescDestroy(desc);
    return ok;
}

int main(int argc, char **argv)
{
    double seconds = argc > 1 ? std::atof(argv[1]) : 60.0;
    hipDeviceProp_t prop;
    CHECK_HIP(hipGetDeviceProperties(&prop, 0));
    std::printf("gemm_sweep: %s (%s)\n", prop.name, prop.gcnArchName);
    CHECK_HIP(hipMalloc(&bufA, MAX_ELEMS * 2));
    CHECK_HIP(hipMalloc(&bufB, MAX_ELEMS * 2));
    CHECK_HIP(hipMalloc(&bufC, MAX_ELEMS * 2));
    CHECK_HIP(hipMalloc(&work, WORK_BYTES));
    CHECK_HIP(hipMemset(bufA, 0, MAX_ELEMS * 2));  // zeros: valid numbers, sizes are what matter here
    CHECK_HIP(hipMemset(bufB, 0, MAX_ELEMS * 2));
    hipblasLtHandle_t h;
    if (hipblasLtCreate(&h) != HIPBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "hipblasLtCreate failed\n");
        return 1;
    }
    long done = 0, failed = 0;
    if (argc > 4) {  // one size
        int64_t m = std::atoll(argv[2]), n = std::atoll(argv[3]), k = std::atoll(argv[4]);
        if ((size_t)(m * k) > MAX_ELEMS || (size_t)(k * n) > MAX_ELEMS || (size_t)(m * n) > MAX_ELEMS) {
            std::fprintf(stderr, "too big for this tool's buffers\n");
            return 1;
        }
        for (hipDataType t : {HIP_R_16BF, HIP_R_16F})
            for (int ta = 0; ta < 2; ++ta)
                for (int tb = 0; tb < 2; ++tb) {
                    bool ok = gemm(h, t, ta, tb, m, n, k, 5);
                    ++done;
                    failed += !ok;
                }
    } else {
        std::mt19937_64 rng(12345);
        std::uniform_real_distribution<double> lg(6.0, 13.0);   // 64 .. 8192
        std::uniform_real_distribution<double> lgk(6.0, 16.0);  // K up to 65536 (weight gradients)
        auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds) {
            int64_t m = int64_t(std::pow(2.0, lg(rng))), n = int64_t(std::pow(2.0, lg(rng)));
            int64_t k = int64_t(std::pow(2.0, lgk(rng)));
            if (rng() % 2) m = (m + 63) / 64 * 64;  // half the sizes round, half ragged
            if (rng() % 2) n = (n + 63) / 64 * 64;
            if (rng() % 2) k = (k + 127) / 128 * 128;
            if ((size_t)(m * k) > MAX_ELEMS || (size_t)(k * n) > MAX_ELEMS || (size_t)(m * n) > MAX_ELEMS)
                continue;
            hipDataType t = (rng() % 2) ? HIP_R_16BF : HIP_R_16F;
            bool ok = gemm(h, t, rng() % 2, rng() % 2, m, n, k, 2);
            ++done;
            failed += !ok;
        }
    }
    CHECK_HIP(hipDeviceSynchronize());
    std::printf("gemm_sweep: %ld GEMM problems run, %ld without an algorithm or with an error\n", done, failed);
    hipblasLtDestroy(h);
    return 0;
}
