#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>
#include "memory_cuda_chase_once.cu"

#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)
#define CUDA_OK(x) REQUIRE((x) == cudaSuccess)
#define BLAS_OK(x) REQUIRE((x) == CUBLAS_STATUS_SUCCESS)
using Word = std::uint64_t;
constexpr int bytes = 64 << 20;
constexpr int hops = 65537;
constexpr int n = 2048;
constexpr int launches = 128;

__global__ void stream_copy(const Word* src, Word* dst) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    dst[i] = src[i];
}

__global__ void tick(Word* counter) { ++*counter; }

template<class Prepare, class Run, class Check>
void measure(const char* op, int useful, long long flops, int links, int batch,
             Prepare prepare, Run run, Check check) {
    cudaEvent_t start, stop;
    CUDA_OK(cudaEventCreate(&start));
    CUDA_OK(cudaEventCreate(&stop));
    using Clock = std::chrono::steady_clock;
    for (int i = 0; i <= 9; ++i) {
        prepare(i);
        CUDA_OK(cudaDeviceSynchronize());
        const auto begin = Clock::now();
        CUDA_OK(cudaEventRecord(start));
        run();
        CUDA_OK(cudaEventRecord(stop));
        CUDA_OK(cudaEventSynchronize(stop));
        const double wall = std::chrono::duration<double, std::milli>(Clock::now()-begin).count();
        CUDA_OK(cudaGetLastError());
        float ms;
        CUDA_OK(cudaEventElapsedTime(&ms, start, stop));
        REQUIRE(std::isfinite(ms) && ms > 0);
        check();
        if (!i) continue;
        std::printf("{\"op\":\"%s\",\"sample\":%d,\"ms\":%.9g,\"host_ms\":%.9g,"
                    "\"useful_bytes\":%d,\"flops\":%lld,\"hops\":%d,\"batch\":%d,"
                    "\"checked\":true}\n", op, i, ms/batch, wall/batch, useful, flops, links, batch);
        std::fflush(stdout);
    }
    CUDA_OK(cudaEventDestroy(start));
    CUDA_OK(cudaEventDestroy(stop));
}

int main() {
    Word *a, *b, *host, *out;
    CUDA_OK(cudaMalloc(&a, bytes));
    CUDA_OK(cudaMalloc(&b, bytes));
    CUDA_OK(cudaMallocHost(&host, bytes));
    CUDA_OK(cudaMallocHost(&out, bytes));
    for (int size : {256 << 10, bytes}) {
        const int count = size / sizeof(Word);
        std::vector<Word> order(count);
        std::iota(order.begin(), order.end(), Word(0));
        std::mt19937_64 rng(42);
        for (int i = count - 1; i > 0; --i) std::swap(order[i], order[rng() % (i+1)]);
        for (int i = 0; i < count; ++i) host[order[i]] = order[(i+1)%count];
        CUDA_OK(cudaMemcpy(a, host, size, cudaMemcpyHostToDevice));
        Word first, expected;
        measure(size == bytes ? "chase_64MiB" : "chase_256KiB", hops*sizeof(Word), 0, hops, 1,
            [&](int i) {
                first = order[i*hops % count];
                expected = order[(i+1)*hops % count];
                CUDA_OK(cudaMemset(b, 255, sizeof(Word)));
            },
            [&] { synapse_cuda_chase_once<<<1,1>>>(a, first, hops, b); },
            [&] {
                CUDA_OK(cudaMemcpy(out, b, sizeof(Word), cudaMemcpyDeviceToHost));
                REQUIRE(*out == expected);
            });
    }
    auto clear = [&](int) { CUDA_OK(cudaMemset(b, 255, bytes)); };
    auto verify = [&] { REQUIRE(std::memcmp(host, out, bytes) == 0); };
    auto readback = [&] {
        CUDA_OK(cudaMemcpy(out, b, bytes, cudaMemcpyDeviceToHost));
        verify();
    };
    measure("d2d", bytes*2, 0, 0, 1, clear,
        [&] { stream_copy<<<bytes/sizeof(Word)/256,256>>>(a,b); }, readback);
    measure("h2d", bytes, 0, 0, 1, clear,
        [&] { CUDA_OK(cudaMemcpyAsync(b, host, bytes, cudaMemcpyHostToDevice)); }, readback);
    measure("d2h", bytes, 0, 0, 1,
        [&](int) { std::memset(out, 255, bytes); },
        [&] { CUDA_OK(cudaMemcpyAsync(out, a, bytes, cudaMemcpyDeviceToHost)); }, verify);
    measure("launch", 0, 0, 0, launches,
        [&](int) { CUDA_OK(cudaMemset(b, 0, sizeof(Word))); },
        [&] { for (int i = 0; i < launches; ++i) tick<<<1,1>>>(b); },
        [&] {
            CUDA_OK(cudaMemcpy(out, b, sizeof(Word), cudaMemcpyDeviceToHost));
            REQUIRE(*out == launches);
        });

    cublasHandle_t handle;
    BLAS_OK(cublasCreate(&handle));
    BLAS_OK(cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH));
    float *left = reinterpret_cast<float*>(a), *right = left + n*n;
    float *product = reinterpret_cast<float*>(b), *inputs = reinterpret_cast<float*>(host);
    float *results = reinterpret_cast<float*>(out);
    constexpr int matrix = n*n*sizeof(float);
    // Column-major outer product with a known, exact integer sum at every cell.
    for (int i = 0; i < n*n; ++i) {
        inputs[i] = 1 + i%n%7;
        inputs[n*n+i] = 1 + (i/n)%11;
    }
    CUDA_OK(cudaMemcpy(left, inputs, 2*matrix, cudaMemcpyHostToDevice));
    const float alpha = 1, beta = 0;
    measure("sgemm", 3*matrix, 2LL*n*n*n, 0, 1,
        [&](int) { CUDA_OK(cudaMemset(product, 255, matrix)); },
        [&] {
            BLAS_OK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n,n,n, &alpha,
                                left,n, right,n, &beta, product,n));
        },
        [&] {
            CUDA_OK(cudaMemcpy(results, product, matrix, cudaMemcpyDeviceToHost));
            for (int i = 0; i < n*n; ++i)
                REQUIRE(results[i] == n*(1 + i%n%7)*(1 + (i/n)%11));
        });
    BLAS_OK(cublasDestroy(handle));
    CUDA_OK(cudaFree(a));
    CUDA_OK(cudaFree(b));
    CUDA_OK(cudaFreeHost(host));
    CUDA_OK(cudaFreeHost(out));
}
