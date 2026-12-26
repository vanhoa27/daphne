#pragma once

// How many threads can have a core of their own.

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <omp.h>
#include <sched.h>
#include <vector>

#include "../core/tuning.hpp"

namespace gemm_tuned {

// The core that a logical CPU belongs to, named after its first one. If the system does not
// tell, every CPU counts as a core.
inline int coreOf(int cpu) {
    // Zero is not known yet. Reading what the system says takes 25 us per CPU.
    static std::atomic<int> known[CPU_SETSIZE] = {};
    if (const int core = known[cpu].load(std::memory_order_relaxed))
        return core - 1;
    char path[96], siblings[256] = "";
    std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
    if (std::FILE *file = std::fopen(path, "r")) {
        if (!std::fgets(siblings, sizeof(siblings), file))
            siblings[0] = 0;
        std::fclose(file);
    }
    // Such as 0,24 or 0-1.
    int first = -1;
    for (const char *at = siblings;;) {
        char *end;
        const long from = std::strtol(at, &end, 10);
        if (end == at)
            break;
        const long to = *end == '-' ? std::strtol(end + 1, &end, 10) : from;
        if (first < 0)
            first = int(from);
        for (long sibling = std::max(from, 0L); sibling <= std::min(to, long(CPU_SETSIZE) - 1); ++sibling)
            known[sibling].store(first + 1, std::memory_order_relaxed);
        if (*end != ',')
            break;
        at = end + 1;
    }
    if (first < 0)
        known[cpu].store((first = cpu) + 1, std::memory_order_relaxed);
    return first;
}

class CoreSet {
    cpu_set_t cores;
    size_t distinct = 0;

  public:
    CoreSet() { CPU_ZERO(&cores); }
    // Returns whether its core was not in the set yet.
    bool add(int cpu) {
        const int core = cpu < CPU_SETSIZE ? coreOf(cpu) : 0;
        const bool isNew = !CPU_ISSET(core, &cores);
        CPU_SET(core, &cores);
        distinct += isNew;
        return isNew;
    }
    size_t count() const { return distinct; }
};

inline size_t countCores() {
    CoreSet all;
    if (const int places = omp_get_num_places()) {
        // Bound threads take the places in order. If two of the first ones share a core, fewer
        // threads would still do so.
        CoreSet first;
        int inARow = 0;
        for (int place = 0; place < places; ++place) {
            std::vector<int> cpus(omp_get_place_num_procs(place));
            omp_get_place_proc_ids(place, cpus.data());
            for (const int cpu : cpus)
                all.add(cpu);
            if (!cpus.empty() && first.add(cpus[0]) && inARow == place)
                ++inARow;
        }
        return size_t(inARow) >= std::min(size_t(places), all.count()) ? all.count() : size_t(places);
    }
    // Others go where the calling thread may go.
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed))
        return SIZE_MAX;
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
        if (CPU_ISSET(cpu, &allowed))
            all.add(cpu);
    return all.count();
}

// How many threads can be started here without two of them on one core. Two hyperthreads
// compete for the multipliers and the caches: with 48 threads on 24 cores, which is what
// OpenMP does by default, double at 4096 takes 1.8 times as long as with 24.
//
// Asks once per thread, since each may be allowed to use other cores. That takes a few
// microseconds, and half a millisecond for the first one.
inline size_t coresAvailable() {
    static const size_t INSTEAD = explore("GEMM_CORES", 0);
    if (INSTEAD)
        return INSTEAD;
    static thread_local const size_t cores = std::max(countCores(), size_t(1));
    return cores;
}

} // namespace gemm_tuned
