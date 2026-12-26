# Tuned GEMM

The tuned kernel, sorted into folders. Only `gemm.cpp` is compiled, everything
else is included from it. `NOTES.md` is the log of the tuning run: what worked,
what did not, and the measurements. It names files without their folder.

| Folder | What is in it |
|---|---|
| `core/` | one multiplication, and choosing the method for its shape |
| `threads/` | dividing the work, sharing rows between threads |
| `memory/` | buffers on huge pages, packing, prefetching |
| `simd/` | the vector types, and one header per instruction set that includes the kernels |
| `float/` | float and double |
| `integer/` | 32 and 64 bits (Winograd's inner product, Strassen), 8 bits |
| `shapes/` | small products, few rows, few columns, wide results |
| `explore/` | the benchmarks, tests and scripts of the tuning run |

`simd/avx2.hpp` and `simd/avx512.hpp` include the same kernel sources, each in
its own namespace. That compiles them once per instruction set, and
`core/isa.hpp` chooses at run time. So most files in `float/`, `integer/` and
`shapes/` do not stand alone.

To follow the main path for floats: `core/problem.hpp`, `float/blocked_fp.hpp`,
`float/fp_tile_avx512.hpp`, `memory/copy.hpp`, `simd/simd_avx512.hpp`,
`simd/avx512.hpp`, `core/gemm_core.hpp`.
