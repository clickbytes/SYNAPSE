// Bounded exploratory GEMM/stream probe; event envelopes do not establish overlap.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr std::size_t kWords = 64u * 1024u * 1024u / 4u;
constexpr unsigned kComputeCount = 24u * 128u, kRounds = 200000u;
__global__ void recurrence_kernel(std::uint32_t * out, std::uint32_t rounds) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    std::uint32_t value = i + 1u;
    for (std::uint32_t j = 0; j < rounds; ++j) value = value * 1664525u + 1013904223u;
    out[i] = value;
}
void affine_power(std::uint32_t rounds, std::uint32_t & mul, std::uint32_t & add) {
    std::uint32_t a = 1664525u, b = 1013904223u;
    mul = 1u; add = 0u;
    while (rounds) {
        if (rounds & 1u) { add = a * add + b; mul = a * mul; }
        b = a * b + b; a = a * a; rounds >>= 1;
    }
}
struct Mode { const char * name; bool gemm, stream, serial, gemm_first; };
const Mode modes[] = {{"gemm",true,false,false,true},{"stream",false,true,false,false},
    {"serial_cm",true,true,true,true},{"serial_mc",true,true,true,false},
    {"common_cm",true,true,false,true},{"common_mc",true,true,false,false}};
void check(cudaError_t v, const char * op) {
    if (v != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(v));
}
void checkblas(cublasStatus_t v, const char * op) {
    if (v != CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(op) + ": cuBLAS error " + std::to_string(v));
}
__global__ void stream_kernel(const std::uint32_t * in, std::uint32_t * out, std::size_t count) {
    std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    for (; i < count; i += gridDim.x * blockDim.x) out[i] = (in[i] ^ 0x5a5a5a5au) + static_cast<std::uint32_t>(i) * 17u;
}
struct Resources {
    float * a = nullptr, * b = nullptr, * c = nullptr;
    std::uint32_t * input = nullptr, * output = nullptr;
    cudaStream_t control = nullptr, gemm = nullptr, stream = nullptr;
    cudaEvent_t start = nullptr, gd = nullptr, sd = nullptr, stop = nullptr;
    cublasHandle_t handle = nullptr;
    int blas_version = 0;
    ~Resources() {
        if (handle) cublasDestroy(handle);
        if (stop) cudaEventDestroy(stop); if (sd) cudaEventDestroy(sd);
        if (gd) cudaEventDestroy(gd); if (start) cudaEventDestroy(start);
        if (stream) cudaStreamDestroy(stream); if (gemm) cudaStreamDestroy(gemm);
        if (control) cudaStreamDestroy(control);
        if (output) cudaFree(output); if (input) cudaFree(input);
        if (c) cudaFree(c); if (b) cudaFree(b); if (a) cudaFree(a);
    }
};
void trial(Resources & r, const Mode & mode, int n, int block, unsigned iteration, unsigned order,
           bool warmup, bool other, const char * route, const char * pci, const cudaDeviceProp & prop,
           int runtime, int driver, const char * loading, const std::vector<std::uint32_t> & input,
           std::vector<std::uint32_t> & stream_result, std::vector<float> & gemm_result,
           std::vector<std::uint32_t> & recurrence_result, const char * compute_kernel) {
    const bool recurrence = compute_kernel && std::strcmp(compute_kernel, "recurrence") == 0;
    const std::size_t matrix_bytes = static_cast<std::size_t>(n) * n * sizeof(float);
    check(cudaMemsetAsync(r.c, 0xa5, matrix_bytes, r.control), "reset GEMM output");
    check(cudaMemsetAsync(r.output, 0xa5, kWords * 4, r.control), "reset stream output");
    check(cudaStreamSynchronize(r.control), "finish resets");
    cudaStream_t gs = other ? r.stream : r.gemm;
    cudaStream_t ss = mode.serial ? gs : r.stream;
    const auto host_start = std::chrono::steady_clock::now();
    check(cudaEventRecord(r.start, r.control), "start event");
    check(cudaStreamWaitEvent(r.gemm, r.start, 0), "GEMM release");
    check(cudaStreamWaitEvent(r.stream, r.start, 0), "stream release");
    auto gemm = [&]() {
        const float alpha = 1.0f, beta = 0.0f;
        checkblas(cublasSetStream(r.handle, gs), "set GEMM stream");
        if (recurrence) {
            recurrence_kernel<<<24, 128, 0, gs>>>(reinterpret_cast<std::uint32_t *>(r.c), kRounds);
            check(cudaGetLastError(), "recurrence launch");
        } else {
            checkblas(cublasSgemm(r.handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &alpha, r.a, n, r.b, n, &beta, r.c, n), "SGEMM");
        }
        check(cudaEventRecord(r.gd, gs), "GEMM completion");
    };
    auto stream = [&]() {
        stream_kernel<<<96, 256, 0, ss>>>(r.input, r.output, kWords);
        check(cudaGetLastError(), "stream kernel");
        check(cudaEventRecord(r.sd, ss), "stream completion");
    };
    if (mode.gemm_first) { if (mode.gemm) gemm(); if (mode.stream) stream(); }
    else { if (mode.stream) stream(); if (mode.gemm) gemm(); }
    if (mode.gemm) check(cudaStreamWaitEvent(r.control, r.gd, 0), "control GEMM wait");
    if (mode.stream) check(cudaStreamWaitEvent(r.control, r.sd, 0), "control stream wait");
    check(cudaEventRecord(r.stop, r.control), "stop event");
    check(cudaEventSynchronize(r.stop), "stop sync");
    const auto host_end = std::chrono::steady_clock::now();
    float elapsed = 0, gt = 0, st = 0;
    check(cudaEventElapsedTime(&elapsed, r.start, r.stop), "envelope");
    if (mode.gemm) check(cudaEventElapsedTime(&gt, r.start, r.gd), "GEMM completion time");
    if (mode.stream) check(cudaEventElapsedTime(&st, r.start, r.sd), "stream completion time");
    bool correct = true; std::uint64_t gsum = 0, ssum = 0;
    if (mode.gemm) {
        if (recurrence) {
            check(cudaMemcpy(recurrence_result.data(), r.c, kComputeCount * sizeof(std::uint32_t), cudaMemcpyDeviceToHost), "download recurrence");
            std::uint32_t mul, add; affine_power(kRounds, mul, add);
            for (unsigned i = 0; i < kComputeCount; ++i) {
                gsum += recurrence_result[i];
                if (recurrence_result[i] != mul * (i + 1u) + add) correct = false;
            }
        } else {
            check(cudaMemcpy(gemm_result.data(), r.c, matrix_bytes, cudaMemcpyDeviceToHost), "download GEMM");
            for (int col = 0; col < n; ++col) for (int row = 0; row < n; ++row) {
                // A(row,k)=row%4+1, B(k,col)=col%4+1; every sum is exact FP32.
                const float expected = static_cast<float>(n * (row % 4 + 1) * (col % 4 + 1));
                const float value = gemm_result[static_cast<std::size_t>(col) * n + row];
                if (value != expected) correct = false;
                if (value == expected) gsum += static_cast<std::uint64_t>(expected);
            }
        }
    }
    if (mode.stream) {
        check(cudaMemcpy(stream_result.data(), r.output, kWords * 4, cudaMemcpyDeviceToHost), "download stream");
        for (std::size_t i = 0; i < kWords; ++i) {
            const auto value = stream_result[i]; ssum += value;
            if (value != ((input[i] ^ 0x5a5a5a5au) + static_cast<std::uint32_t>(i) * 17u)) correct = false;
        }
    }
    const auto host_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(host_end - host_start).count();
    std::printf("{\"schema\":\"synapse-phase-gemm-probe/0.1\",\"mode\":\"%s\",\"n\":%d,\"prime_route\":\"%s\",\"block\":%d,\"iteration\":%u,\"order_index\":%u,\"warmup\":%s,\"device_ordinal\":0,\"pci\":\"%s\",\"sm\":\"%d.%d\",\"runtime_version\":%d,\"driver_version\":%d,\"module_loading\":\"%s\",\"cublas_version\":%d,\"memory_words\":%llu,\"host_ns\":%lld,\"device_envelope_ms\":%.9g,",
        mode.name,n,route,block,iteration,order,warmup?"true":"false",pci,prop.major,prop.minor,runtime,driver,loading,r.blas_version,
        static_cast<unsigned long long>(kWords),static_cast<long long>(host_ns),elapsed);
    if (compute_kernel) std::printf("\"compute_kernel\":\"%s\",", compute_kernel);
    if (mode.gemm) std::printf("\"gemm_completion_ms\":%.9g,\"gemm_checksum\":\"%llu\",",gt,static_cast<unsigned long long>(gsum));
    else std::printf("\"gemm_completion_ms\":null,\"gemm_checksum\":null,");
    if (mode.stream) std::printf("\"stream_completion_ms\":%.9g,\"stream_checksum\":\"%llu\",",st,static_cast<unsigned long long>(ssum));
    else std::printf("\"stream_completion_ms\":null,\"stream_checksum\":null,");
    std::printf("\"correct\":%s}\n",correct?"true":"false"); std::fflush(stdout);
    if (!correct) throw std::runtime_error("output mismatch");
}
} // namespace

int main(int argc, char ** argv) {
    int n = 0, block = -1;
    const char * route = nullptr;
    const char * compute_kernel = nullptr;
    const char * primer_kernel = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--n") == 0 && i + 1 < argc &&
            (std::strcmp(argv[i+1],"512") == 0 || std::strcmp(argv[i+1],"1024") == 0))
            n = std::strcmp(argv[++i],"512") == 0 ? 512 : 1024;
        else if (std::strcmp(argv[i],"--prime-route") == 0 && i + 1 < argc &&
                 (std::strcmp(argv[i+1],"own") == 0 || std::strcmp(argv[i+1],"other") == 0)) route = argv[++i];
        else if (std::strcmp(argv[i],"--block") == 0 && i + 1 < argc && std::strlen(argv[i+1]) == 1 &&
                 argv[i+1][0] >= '0' && argv[i+1][0] <= '3') block = argv[++i][0] - '0';
        else if (std::strcmp(argv[i],"--compute-kernel") == 0 && !compute_kernel && i + 1 < argc &&
                 (std::strcmp(argv[i+1],"gemm") == 0 || std::strcmp(argv[i+1],"recurrence") == 0))
            compute_kernel = argv[++i];
        else if (std::strcmp(argv[i],"--primer-kernel") == 0 && !primer_kernel && i + 1 < argc &&
                 (std::strcmp(argv[i+1],"gemm") == 0 || std::strcmp(argv[i+1],"recurrence") == 0))
            primer_kernel = argv[++i];
        else {
            std::fprintf(stderr,"usage: phase_gemm_probe --n 512|1024 --prime-route own|other --block 0|1|2|3"
                                " [--compute-kernel gemm|recurrence [--primer-kernel gemm|recurrence]]\n");
            return 2;
        }
    }
    if (!n || !route || block < 0 || (primer_kernel && !compute_kernel)) {
        std::fprintf(stderr,"missing required options\n");
        return 2;
    }
    try {
        Resources r; check(cudaSetDevice(0), "select device");
        cudaDeviceProp prop{}; char pci[32]{}; int runtime=0, driver=0; CUmoduleLoadingMode policy{};
        check(cudaGetDeviceProperties(&prop,0),"device properties"); check(cudaDeviceGetPCIBusId(pci,sizeof(pci),0),"PCI");
        check(cudaRuntimeGetVersion(&runtime),"runtime"); check(cudaDriverGetVersion(&driver),"driver");
        if (cuModuleGetLoadingMode(&policy) != CUDA_SUCCESS || (policy != CU_MODULE_LAZY_LOADING && policy != CU_MODULE_EAGER_LOADING))
            throw std::runtime_error("module loading unavailable");
        const char * loading = policy == CU_MODULE_LAZY_LOADING ? "LAZY" : "EAGER";
        const std::size_t count = static_cast<std::size_t>(n)*n, bytes = count*sizeof(float);
        check(cudaMalloc(&r.a,bytes),"allocate A"); check(cudaMalloc(&r.b,bytes),"allocate B"); check(cudaMalloc(&r.c,bytes),"allocate C");
        check(cudaMalloc(&r.input,kWords*4),"allocate input"); check(cudaMalloc(&r.output,kWords*4),"allocate output");
        check(cudaStreamCreateWithFlags(&r.control,cudaStreamNonBlocking),"control stream");
        check(cudaStreamCreateWithFlags(&r.gemm,cudaStreamNonBlocking),"GEMM stream");
        check(cudaStreamCreateWithFlags(&r.stream,cudaStreamNonBlocking),"stream worker");
        check(cudaEventCreate(&r.start),"start event"); check(cudaEventCreate(&r.gd),"GEMM event");
        check(cudaEventCreate(&r.sd),"stream event"); check(cudaEventCreate(&r.stop),"stop event");
        checkblas(cublasCreate(&r.handle),"cuBLAS create"); checkblas(cublasSetMathMode(r.handle,CUBLAS_DEFAULT_MATH),"FP32 math mode");
        checkblas(cublasGetVersion(r.handle, &r.blas_version), "cuBLAS version");
        std::vector<float> a(count), b(count), result(count);
        std::vector<std::uint32_t> recurrence_result(kComputeCount);
        for (int col=0; col<n; ++col) for (int row=0; row<n; ++row) {
            a[static_cast<std::size_t>(col)*n+row] = static_cast<float>(row%4+1);
            b[static_cast<std::size_t>(col)*n+row] = static_cast<float>(col%4+1);
        }
        std::vector<std::uint32_t> input(kWords), output(kWords);
        for (std::size_t i=0; i<kWords; ++i) input[i]=static_cast<std::uint32_t>(i)*31u+7u;
        check(cudaMemcpyAsync(r.a,a.data(),bytes,cudaMemcpyHostToDevice,r.control),"upload A");
        check(cudaMemcpyAsync(r.b,b.data(),bytes,cudaMemcpyHostToDevice,r.control),"upload B");
        check(cudaMemcpyAsync(r.input,input.data(),kWords*4,cudaMemcpyHostToDevice,r.control),"upload stream input");
        check(cudaStreamSynchronize(r.control),"complete uploads");
        trial(r, modes[0], n, block, 0, 0, true, std::strcmp(route,"other")==0, route, pci, prop,
              runtime, driver, loading, input, output, result, recurrence_result,
              primer_kernel ? primer_kernel : compute_kernel);
        for (unsigned round=0; round<7; ++round) for (unsigned j=0; j<6; ++j) {
            unsigned rotated=(j+(block>=2?3:0))%6; unsigned index=block%2==0?rotated:5-rotated;
            trial(r,modes[index],n,block,round+1,j+1,round<2,false,route,pci,prop,runtime,driver,loading,input,output,result,recurrence_result,compute_kernel);
        }
    } catch (const std::exception & exc) { std::fprintf(stderr,"phase_gemm_probe: %s\n",exc.what()); return 1; }
    return 0;
}
