// Windows, pinned llama.cpp. One sequence, teacher-forced continuation.
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#include <llama.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#pragma comment(lib, "psapi.lib")

using Clock = std::chrono::steady_clock;
static double since(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

int main(int argc, char **argv) try {
    if (argc != 6) throw std::runtime_error("model cpu|gpu context reps logits_file");
    const std::string backend = argv[2];
    const bool gpu = backend == "gpu";
    const int n = std::stoi(argv[3]), reps = std::stoi(argv[4]);
    if ((!gpu && backend != "cpu") || n < 128 || n > 1536 || n % 128 || reps < 0)
        throw std::runtime_error("invalid arguments");
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(argv[5], std::ios::binary);
    const auto init = Clock::now();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = gpu ? -1 : 0;
    ggml_backend_dev_t none[] = {nullptr};
    if (!gpu) mp.devices = none;
    const auto start = Clock::now();
    auto *model = llama_model_load_from_file(argv[1], mp);
    const double load = since(start);
    if (!model) throw std::runtime_error("model load failed");
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    char desc[256] = {};
    llama_model_desc(model, desc, sizeof(desc));
    fprintf(stderr, "%s vocab=%d layers=%d bytes=%llu requested_gpu_layers=%d\n",
            desc, vocab, llama_model_n_layer(model),
            (unsigned long long)llama_model_size(model), mp.n_gpu_layers);
    if (vocab <= 1996) throw std::runtime_error("invalid vocabulary");
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = 6;
    cp.type_k = cp.type_v = GGML_TYPE_F16;
    cp.offload_kqv = cp.op_offload = gpu;
    auto *ctx = llama_init_from_model(model, cp);
    if (!ctx) throw std::runtime_error("context creation failed");
    auto batch = llama_batch_init(512, 0, 1);
    fprintf(stderr, "init_including_load_ms=%.6f kv=f16/f16 offload_kqv=%d\n",
            since(init), int(cp.offload_kqv));
    std::vector<llama_token> submitted(n+32);
    auto step = [&](int pos, int count, bool output) {
        batch.n_tokens = count;
        for (int j = 0; j < count; ++j) {
            batch.pos[j] = pos + j;
            batch.token[j] = 1000 + (pos + j) % 997;
            batch.n_seq_id[j] = 1;
            batch.seq_id[j][0] = 0;
            batch.logits[j] = output && j == count - 1;
        }
        std::copy_n(batch.token, count, submitted.begin()+pos);
        const auto t = Clock::now();
        const int rc = llama_decode(ctx, batch);
        llama_synchronize(ctx);
        const double ms = since(t);
        if (rc) throw std::runtime_error("decode failed at " + std::to_string(pos)
                                         + " code " + std::to_string(rc));
        return ms;
    };
    auto save = [&]() {
        static_assert(sizeof(float) == 4);
        auto *row = llama_get_logits_ith(ctx, -1);
        if (!row) throw std::runtime_error("missing logits");
        out.write(reinterpret_cast<const char *>(row), sizeof(float) * vocab);
        out.flush();
    };
    for (int trial = -1; trial < reps; ++trial) {
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_synchronize(ctx);
        double pp = 0, tg[32];
        for (int i = 0; i < n; i += 512) {
            const int count = std::min(n - i, 512);
            pp += step(i, count, i + count == n);
        }
        if (trial < 0) save();
        for (int j = 0; j < 32; ++j) tg[j] = step(n + j, 1, true);
        if (trial < 0) { save(); out.close(); }
        std::fprintf(stderr, "submitted %d", trial);
        for (auto id : submitted) std::fprintf(stderr, " %d", int(id));
        std::fprintf(stderr, "\n");
        PROCESS_MEMORY_COUNTERS ram{};
        if (!GetProcessMemoryInfo(GetCurrentProcess(), &ram, sizeof(ram)))
            throw std::runtime_error("working set unavailable");
        printf(R"({"trial":%d,"context":%d,"backend":"%s","load_ms":%.6f,"peak_bytes":%llu,"prefill_ms":%.6f,"decode_ms":[)",
               trial, n, backend.c_str(), load, (unsigned long long)ram.PeakWorkingSetSize, pp);
        for (int j = 0; j < 32; ++j) printf("%s%.6f", j ? "," : "", tg[j]);
        puts("]}");
        fflush(stdout);
    }
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
