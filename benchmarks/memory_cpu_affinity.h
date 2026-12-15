#ifndef SYNAPSE_MEMORY_CPU_AFFINITY_H
#define SYNAPSE_MEMORY_CPU_AFFINITY_H

#include <cstdint>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#endif

namespace synapse_affinity {
inline bool set(std::uint64_t group, std::uint64_t cpu) {
#if defined(_WIN32)
    if (group > 65535 || cpu >= sizeof(KAFFINITY) * 8) return false;
    GROUP_AFFINITY desired{};
    desired.Group = static_cast<WORD>(group);
    desired.Mask = KAFFINITY(1) << cpu;
    return SetThreadGroupAffinity(GetCurrentThread(), &desired, nullptr) != 0;
#elif defined(__linux__)
    if (group != 0 || cpu >= CPU_SETSIZE) return false;
    cpu_set_t desired;
    CPU_ZERO(&desired);
    CPU_SET(static_cast<int>(cpu), &desired);
    return sched_setaffinity(0, sizeof(desired), &desired) == 0;
#else
    (void)group; (void)cpu; return false;
#endif
}
inline bool verify(std::uint64_t group, std::uint64_t cpu) {
#if defined(_WIN32)
    if (group > 65535 || cpu >= sizeof(KAFFINITY) * 8) return false;
    GROUP_AFFINITY actual{};
    PROCESSOR_NUMBER current{};
    if (!GetThreadGroupAffinity(GetCurrentThread(), &actual)) return false;
    GetCurrentProcessorNumberEx(&current);
    return actual.Group == group && actual.Mask == (KAFFINITY(1) << cpu) && current.Group == group && current.Number == cpu;
#elif defined(__linux__)
    if (group != 0 || cpu >= CPU_SETSIZE) return false;
    cpu_set_t actual;
    CPU_ZERO(&actual);
    return sched_getaffinity(0, sizeof(actual), &actual) == 0 && CPU_COUNT(&actual) == 1 &&
           CPU_ISSET(static_cast<int>(cpu), &actual) && sched_getcpu() == static_cast<int>(cpu);
#else
    (void)group; (void)cpu; return false;
#endif
}
}
#endif
