#pragma once

#include <cstddef>
#include <cstdlib>

namespace gemm_tuned {

// Cache blocking: kc inner products and nc columns of B per block.
struct Blocking {
    size_t kc, nc;
};

#ifdef GEMM_TUNED_EXPLORE
// Only the programs in explore/ read these, to scan parameters without a
// rebuild.
inline size_t explore(const char *name, size_t fallback) {
    const char *value = std::getenv(name);
    return value ? std::strtoull(value, nullptr, 10) : fallback;
}
#else
constexpr size_t explore(const char *, size_t fallback) { return fallback; }
#endif

// Products per cycle that the kernels reach.
template <typename T>
constexpr double PRODUCTS_PER_CYCLE = std::is_same_v<T, float>    ? 28.2
                                      : std::is_same_v<T, double> ? 13.9
                                      : sizeof(T) == 1            ? 58.5
                                      : sizeof(T) == 4            ? 12.8
                                                                  : 5.24;

} // namespace gemm_tuned
