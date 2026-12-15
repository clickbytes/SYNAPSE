/* Optional pinned GGML CPU attention fixture; no timer or model. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "ggml.h"
#include "ggml-cpu.h"

int main(void) {
    struct ggml_init_params params = { 1024 * 1024, NULL, false };
    struct ggml_context * ctx = ggml_init(params);
    if (!ctx) return 1;
    /* GGML layouts: q [D,Q,H], k/v [D,KV,HKV], mask [KV,Q]. */
    struct ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 1, 4);
    struct ggml_tensor * k = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 4, 2);
    struct ggml_tensor * v = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 4, 2);
    struct ggml_tensor * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 4, 1);
    const float query[4] = {0, 0, 0, 0};
    const float keys[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    /* Fixture position-major values reordered into GGML head-major layout. */
    const float values[8] = {0, 3, 6, 999, 3, 6, 9, -999};
    const uint16_t mask_bits[4] = {0, 0, 0, 0xfc00};
    const float expected[4] = {3, 3, 6, 6};
    memcpy(q->data, query, sizeof(query));
    memcpy(k->data, keys, sizeof(keys));
    memcpy(v->data, values, sizeof(values));
    memcpy(mask->data, mask_bits, sizeof(mask_bits));
    struct ggml_tensor * out = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f, 0.0f, 0.0f);
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    if (ggml_graph_compute_with_ctx(ctx, graph, 1) != GGML_STATUS_SUCCESS) {
        fputs("GGML CPU compute failed\n", stderr);
        ggml_free(ctx);
        return 1;
    }
    const float * actual = (const float *) out->data;
    for (int i = 0; i < 4; ++i) {
        if (!isfinite(actual[i]) || fabsf(actual[i] - expected[i]) > 1e-5f) {
            fprintf(stderr, "attention mismatch at head %d: %.9g\n", i, actual[i]);
            ggml_free(ctx);
            return 1;
        }
    }
    /* Removing the mask must make both sentinel values affect the result. */
    ((uint16_t *) mask->data)[3] = 0;
    if (ggml_graph_compute_with_ctx(ctx, graph, 1) != GGML_STATUS_SUCCESS ||
        !isfinite(actual[0]) || !isfinite(actual[2]) ||
        fabsf(actual[0] - 252.0f) > 1e-5f || fabsf(actual[2] + 245.25f) > 1e-5f) {
        fputs("mask ablation mismatch\n", stderr);
        ggml_free(ctx);
        return 1;
    }
    ggml_free(ctx);
    puts("GGML CPU attention fixture and mask ablation passed");
    return 0;
}
