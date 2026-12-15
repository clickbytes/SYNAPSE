/* Optional tiny check against the pinned external ggml source; no timing. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "ggml-quants.h"

int main(void) {
    const float input[32] = {
        -8.0f, 0.5f, -0.5f, 7.5f, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        8.0f, -1.5f, 1.5f, -7.5f, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    };
    const float expected[32] = {
        -8.0f, 1.0f, 0.0f, 7.0f, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
        7.0f, -1.0f, 2.0f, -7.0f, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
    };
    const uint8_t expected_block[18] = {
        0x00, 0x3c, 0xf0, 0x79, 0xa8, 0x1f, 0x88, 0x88, 0x88,
        0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88, 0x88
    };
    block_q4_0 block;
    float output[32];
    if (sizeof(block) != sizeof(expected_block)) return 1;
    quantize_row_q4_0_ref(input, &block, 32);
    if (memcmp(&block, expected_block, sizeof(block)) != 0) {
        fputs("Q4_0 packed bytes mismatch\n", stderr);
        return 1;
    }
    dequantize_row_q4_0(&block, output, 32);
    if (memcmp(output, expected, sizeof(output)) != 0) {
        fputs("Q4_0 decoded FP32 bytes mismatch\n", stderr);
        return 1;
    }
    puts("Q4_0 reference fixture passed");
    return 0;
}
