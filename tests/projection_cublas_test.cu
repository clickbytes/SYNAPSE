// Optional fixed cuBLAS correctness fixture; no timing or profiling.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <cublas_v2.h>

static bool cuda_ok(cudaError_t s, const char* op) {
    if (s == cudaSuccess) return true;
    std::fprintf(stderr, "%s: %s\n", op, cudaGetErrorString(s));
    return false;
}
static bool blas_ok(cublasStatus_t s, const char* op) {
    if (s == CUBLAS_STATUS_SUCCESS) return true;
    std::fprintf(stderr, "%s: cuBLAS status %d\n", op, static_cast<int>(s));
    return false;
}

int main() {
    const float w[6] = {1.000030517578125f, 2, -1, 3, 2, -1};
    const float x[6] = {1, 1, 0, 2, -1, 1};
    const float expected[4] = {0.000030517578125f, 5, 5.00006103515625f, 0};
    const float alpha = 1, beta = 0;
    float host_w[6] = {}, host_x[6] = {}, y1[2] = {}, y2[4] = {};
    float *dw = nullptr, *dx = nullptr, *dy = nullptr;
    cublasHandle_t handle = nullptr;
    cudaDeviceProp prop{};
    char bus[32] = {};
    bool ok = cuda_ok(cudaSetDevice(0), "select device") &&
              cuda_ok(cudaGetDeviceProperties(&prop, 0), "device properties") &&
              cuda_ok(cudaDeviceGetPCIBusId(bus, sizeof(bus), 0), "PCI identity");
    if (ok) ok = cuda_ok(cudaMalloc(&dw, sizeof(w)), "allocate W");
    if (ok) ok = cuda_ok(cudaMalloc(&dx, sizeof(x)), "allocate X");
    if (ok) ok = cuda_ok(cudaMalloc(&dy, sizeof(expected)), "allocate Y");
    if (ok) ok = cuda_ok(cudaMemcpy(dw, w, sizeof(w), cudaMemcpyHostToDevice), "upload W");
    if (ok) ok = cuda_ok(cudaMemcpy(dx, x, sizeof(x), cudaMemcpyHostToDevice), "upload X");
    if (ok) ok = cuda_ok(cudaMemcpy(host_w, dw, sizeof(w), cudaMemcpyDeviceToHost), "verify W");
    if (ok) ok = cuda_ok(cudaMemcpy(host_x, dx, sizeof(x), cudaMemcpyDeviceToHost), "verify X");
    if (ok && (std::memcmp(w, host_w, sizeof(w)) || std::memcmp(x, host_x, sizeof(x)))) {
        std::fputs("input bytes mismatch\n", stderr);
        ok = false;
    }
    if (ok) ok = blas_ok(cublasCreate(&handle), "create handle");
    if (ok) ok = blas_ok(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH), "set pedantic math");
    if (ok) ok = cuda_ok(cudaMemset(dy, 0xa5, sizeof(expected)), "initialize SGEMV output");
    if (ok) ok = blas_ok(cublasSgemv(handle, CUBLAS_OP_N, 2, 3, &alpha, dw, 2, dx, 1, &beta, dy, 1), "SGEMV");
    if (ok) ok = cuda_ok(cudaDeviceSynchronize(), "synchronize SGEMV");
    if (ok) ok = cuda_ok(cudaMemcpy(y1, dy, sizeof(y1), cudaMemcpyDeviceToHost), "download SGEMV");
    if (ok && std::memcmp(y1, expected, sizeof(y1))) {
        std::fputs("SGEMV mismatch\n", stderr);
        ok = false;
    }
    if (ok) ok = cuda_ok(cudaMemset(dy, 0xa5, sizeof(expected)), "initialize SGEMM output");
    if (ok) ok = blas_ok(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, 2, 2, 3, &alpha, dw, 2, dx, 3, &beta, dy, 2), "SGEMM");
    if (ok) ok = cuda_ok(cudaDeviceSynchronize(), "synchronize SGEMM");
    if (ok) ok = cuda_ok(cudaMemcpy(y2, dy, sizeof(y2), cudaMemcpyDeviceToHost), "download SGEMM");
    if (ok && std::memcmp(y2, expected, sizeof(y2))) {
        std::fputs("SGEMM mismatch\n", stderr);
        ok = false;
    }
    if (handle && !blas_ok(cublasDestroy(handle), "destroy handle")) ok = false;
    if (dy && !cuda_ok(cudaFree(dy), "free Y")) ok = false;
    if (dx && !cuda_ok(cudaFree(dx), "free X")) ok = false;
    if (dw && !cuda_ok(cudaFree(dw), "free W")) ok = false;
    if (!ok) return 1;
    std::printf("cuBLAS projection fixture passed: %s, PCI %s, SM %d.%d\n", prop.name, bus, prop.major, prop.minor);
    return 0;
}
