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

} // namespace gemm_tuned
