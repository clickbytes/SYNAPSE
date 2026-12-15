// Read-only CUDA metadata inventory. Runtime queries may initialize CUDA state.
#include <cuda_runtime.h>
#include <cstdio>

static void json_string(const char* s) {
    std::putchar('"');
    for (const unsigned char* p = reinterpret_cast<const unsigned char*>(s); *p; ++p) {
        if (*p == '"' || *p == '\\') std::printf("\\%c", *p);
        else if (*p < 0x20) std::printf("\\u%04x", static_cast<unsigned>(*p));
        else std::putchar(*p);
    }
    std::putchar('"');
}

static int fail(const char* operation, cudaError_t error, int device = -1) {
    std::printf("{\"schema\":\"synapse-cuda-inventory/0.1\",\"status\":\"error\",\"operation\":");
    json_string(operation);
    if (device >= 0) std::printf(",\"device_index\":%d", device);
    std::printf(",\"error_code\":%d,\"error\":", static_cast<int>(error));
    json_string(cudaGetErrorString(error));
    std::printf("}\n");
    return 1;
}

int main() {
    int count = 0, driver = 0, runtime = 0;
    cudaError_t error = cudaDriverGetVersion(&driver);
    if (error != cudaSuccess) return fail("cudaDriverGetVersion", error);
    error = cudaRuntimeGetVersion(&runtime);
    if (error != cudaSuccess) return fail("cudaRuntimeGetVersion", error);
    error = cudaGetDeviceCount(&count);
    if (error != cudaSuccess) return fail("cudaGetDeviceCount", error);
    // Collect first so an error never produces incomplete JSON.
    constexpr int max_devices = 64;
    if (count < 0 || count > max_devices) {
        std::printf("{\"schema\":\"synapse-cuda-inventory/0.1\",\"status\":\"error\","
                    "\"operation\":\"device_count\",\"error\":\"device count outside inventory limit\"}\n");
        return 1;
    }
    cudaDeviceProp properties[max_devices]{};
    for (int i = 0; i < count; ++i) {
        error = cudaGetDeviceProperties(&properties[i], i);
        if (error != cudaSuccess) return fail("cudaGetDeviceProperties", error, i);
    }
    std::printf("{\"schema\":\"synapse-cuda-inventory/0.1\",\"status\":\"ok\",\"driver_cuda_version\":%d,"
                "\"runtime_version\":%d,\"compile_cudart_version\":%d,\"device_count\":%d,\"devices\":[",
                driver, runtime, CUDART_VERSION, count);
    for (int i = 0; i < count; ++i) {
        const auto& p = properties[i];
        if (i) std::putchar(',');
        std::printf("{\"index\":%d,\"name\":", i);
        json_string(p.name);
        std::printf(",\"compute_major\":%d,\"compute_minor\":%d,\"global_memory_bytes\":%llu,\"l2_cache_bytes\":%d,\"multiprocessor_count\":%d,\"pci_domain\":%d,\"pci_bus\":%d,\"pci_device\":%d}",
                    p.major, p.minor, static_cast<unsigned long long>(p.totalGlobalMem), p.l2CacheSize,
                    p.multiProcessorCount, p.pciDomainID, p.pciBusID, p.pciDeviceID);
    }
    std::printf("]}\n");
    return 0;
}
