#pragma once

#include <cstdlib>
#include <string_view>

namespace gemm_tuned {

// The library is compiled for AVX2 and carries its AVX-512 code in functions of
// their own, so the CPU decides at run time. GEMM_TUNED_ISA=avx2 forces the
// path of a CPU without AVX-512, which could otherwise not be tested on one
// that has it. __builtin_cpu_supports also checks that the OS saves the
// 512-bit registers.
inline bool useAvx512() {
    static const bool use = [] {
        const char *isa = std::getenv("GEMM_TUNED_ISA");
        if (isa && std::string_view(isa) == "avx2")
            return false;
        return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl") &&
               __builtin_cpu_supports("bmi2");
    }();
    return use;
}

} // namespace gemm_tuned
