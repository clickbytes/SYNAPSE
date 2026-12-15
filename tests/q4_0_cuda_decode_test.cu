// Optional fixed input check for the pinned GGML CUDA helper. No timing APIs.
#include <cstdint>
#include <cstdio>
#include <cstring>

#include <cuda_runtime.h>

#include "dequantize.cuh"

namespace {

constexpr int kPackedValues = 16;
constexpr std::uint8_t kPackedBlock[18] = {
    0x00, 0x3c, 0xf0, 0x79, 0xa8, 0x1f, 0x88, 0x88, 0x88,
    0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88
};
constexpr float kExpected[32] = {
    -8, 1, 0, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    7, -1, 2, -7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
};
static_assert(sizeof(block_q4_0) == sizeof(kPackedBlock));

__global__ void decode_block(const void* block, float* output) {
    const unsigned int packed_index = threadIdx.x;
    float2 pair;
    dequantize_q4_0(block, 0, packed_index, pair);
    output[packed_index] = pair.x;
    output[packed_index + kPackedValues] = pair.y;
}

bool check(cudaError_t status, const char* operation) {
    if (status == cudaSuccess) return true;
    std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(status));
    return false;
}

bool check_decode(void* block, float* output) {
    float actual[32];
    if (!check(cudaMemcpy(block, kPackedBlock, sizeof(kPackedBlock), cudaMemcpyHostToDevice), "upload block")
        || !check(cudaMemset(output, 0xa5, sizeof(actual)), "initialize output")) return false;
    decode_block<<<1, kPackedValues>>>(block, output);
    if (!check(cudaGetLastError(), "launch decode")
        || !check(cudaDeviceSynchronize(), "complete decode")
        || !check(cudaMemcpy(actual, output, sizeof(actual), cudaMemcpyDeviceToHost), "download output")) return false;
    if (std::memcmp(actual, kExpected, sizeof(kExpected)) != 0) {
        std::fputs("Q4_0 decoded output mismatch\n", stderr);
        return false;
    }
    return true;
}

}  // namespace

int main() {
    cudaDeviceProp properties{};
    char pci_bus_id[32]{};
    if (!check(cudaSetDevice(0), "select device")
        || !check(cudaGetDeviceProperties(&properties, 0), "inspect device")
        || !check(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), 0), "identify PCI device")) return 1;

    void* block = nullptr;
    float* output = nullptr;
    if (!check(cudaMalloc(&block, sizeof(kPackedBlock)), "allocate block")) return 1;
    const bool output_allocated = check(cudaMalloc(&output, sizeof(kExpected)), "allocate output");
    const bool values_match = output_allocated && check_decode(block, output);
    const bool output_released = !output_allocated || check(cudaFree(output), "release output");
    const bool block_released = check(cudaFree(block), "release block");
    if (!values_match || !output_released || !block_released) return 1;

    std::printf("Q4_0 CUDA decode passed on %s (PCI %s, SM %d.%d)\n",
                properties.name, pci_bus_id, properties.major, properties.minor);
    return 0;
}
