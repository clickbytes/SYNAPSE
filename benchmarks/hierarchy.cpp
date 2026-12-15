// Windows, g++ -O3 -march=native -fopenmp hierarchy.cpp -o hierarchy.exe
#include "memory_cpu_affinity.h"
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>

using Word = std::uint64_t;
using Clock = std::chrono::steady_clock;
constexpr int hops = 65537;
constexpr int MiB = 1 << 20;

static void check(bool valid, const char* message) {
    if (!valid) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

static void verify(int cpu) {
    check(synapse_affinity::verify(0, cpu), "CPU placement changed");
}

static void pin(int cpu) {
    check(synapse_affinity::set(0, cpu), "could not set CPU affinity");
    verify(cpu);
}

static long long elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
}

static void emit(const char* op, int bytes, int threads, int cpu, int sample,
                 long long ns, int useful, int links, Word checksum) {
    check(ns > 0, "timer resolution insufficient");
    if (!sample) return;
    std::printf("{\"op\":\"%s\",\"bytes\":%d,\"threads\":%d,\"cpu\":%d,"
                "\"sample\":%d,\"ns\":%lld,\"useful_bytes\":%d,\"hops\":%d,"
                "\"checksum\":%llu}\n", op, bytes, threads, cpu, sample, ns,
                useful, links, static_cast<unsigned long long>(checksum));
    std::fflush(stdout);
}

// Keep repeated scans distinct while allowing vectorization within each scan.
static Word scan(const Word* p, int count) {
    asm volatile("" ::: "memory");
    Word sum = 0;
    for (int i = 0; i < count; ++i) sum += p[i];
    return sum;
}

static void hierarchy(int cpu, int bytes) {
    const int count = bytes / sizeof(Word);
    const int passes = std::max(1, 4*MiB/bytes);
    std::vector<Word> next(count), order(count);
    std::iota(order.begin(), order.end(), Word(0));
    std::mt19937_64 rng(42);
    for (int i = count-1; i > 0; --i) std::swap(order[i], order[rng()%(i+1)]);
    for (int i = 0; i < count; ++i) next[order[i]] = order[(i+1)%count];
    const Word expected = Word(count)*(count-1)/2*passes;
    for (int sample = 0; sample <= 9; ++sample) {
        verify(cpu);
        Word sum = 0;
        const auto start = Clock::now();
        for (int i = 0; i < passes; ++i) sum += scan(next.data(), count);
        const auto ns = elapsed(start);
        verify(cpu);
        check(sum == expected, "sequential checksum mismatch");
        emit("read", bytes, 1, cpu, sample, ns, bytes*passes, 0, sum);
    }
    for (int sample = 0; sample <= 9; ++sample) {
        Word index = order[(sample*hops)%count];
        verify(cpu);
        const auto start = Clock::now();
        for (int i = 0; i < hops; ++i) index = next[index];
        const auto ns = elapsed(start);
        verify(cpu);
        check(index == order[((sample+1)*hops)%count], "chain terminal mismatch");
        emit("chase", bytes, 1, cpu, sample, ns, hops*sizeof(Word), hops, index);
    }
}

static void scaling(int threads) {
    constexpr int bytes = 64*MiB;
    constexpr int count = bytes/sizeof(Word);
    std::vector<Word> data(count);
    std::iota(data.begin(), data.end(), Word(1));
    Clock::time_point start;
    long long ns = 0;
    Word sums[6] = {};
    #pragma omp parallel num_threads(threads)
    {
        check(omp_get_num_threads() == threads, "incorrect team size");
        const int id = omp_get_thread_num();
        const int cpu = 2*id;
        pin(cpu);
        const int begin = count*id/threads, end = count*(id+1)/threads;
        for (int sample = 0; sample <= 9; ++sample) {
            verify(cpu);
            #pragma omp barrier
            // Time the release and completion barriers, excluding team creation.
            #pragma omp master
            { start = Clock::now(); }
            #pragma omp barrier
            sums[id] = scan(data.data()+begin, end-begin);
            #pragma omp barrier
            #pragma omp master
            { ns = elapsed(start); }
            #pragma omp barrier
            verify(cpu);
            #pragma omp barrier
            #pragma omp master
            {
                const Word sum = std::accumulate(sums, sums+threads, Word(0));
                check(sum == Word(count)*(count+1)/2, "team checksum mismatch");
                emit("scale", bytes, threads, 0, sample, ns, bytes, 0, sum);
            }
        }
    }
}

int main() {
    for (int cpu : {2, 12}) {
        pin(cpu);
        for (int size = 4096; size <= 256*MiB; size *= 2) hierarchy(cpu, size);
    }
    omp_set_dynamic(0);
    for (int threads : {1, 2, 4, 6}) scaling(threads);
}
