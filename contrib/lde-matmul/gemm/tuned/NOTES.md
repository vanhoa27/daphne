# Tuning notes

Search log of the tuned GEMM kernel. Machine: 2 x Xeon Gold 6126 (Skylake-SP,
12 cores each), L1d 32 KiB, L2 1 MiB, L3 19.25 MiB per socket, GCC 14.3.
Started Thu Dec 24 17:32 CET 2026, 36 hours.

"p/c" is products per core cycle, which does not depend on the turbo bin. One
product is one multiply-add, 2 flops in G/s.

## Limits (explore/limits.cpp, one core)

| inner step | p/c | note |
|---|---|---|
| f32 FMA, AVX-512 | 31.9 | 190-198 G/s at 3.0-3.1 GHz |
| f32 FMA, AVX2 | 16.0 | |
| i8 vpmaddubsw + vpaddw | 60-64 | modulo 256, saturates for full-range operands |
| i32 vpmulld + vpaddd | 10.7 | vpmulld is 2 uops |
| i32 Winograd inner product | 12.8 | one multiplication for two products |
| i64 vpmullq + vpaddq | 3.8 | vpmullq is 3 uops |
| i64 Winograd inner product | 5.3 | |

| bytes per cycle | load | store | copy | a = b + c | streaming store |
|---|---|---|---|---|---|
| L1 | 117 | 55 | 49 | 33 | 2 |
| L2 | 53 | 20 | 15 | 11 | 2 |
| L3 | 7.8 | 7.7 | 4 | 2.6 | 2 |
| DRAM, 2 MiB pages | 3.7 | 2.9 | 1.6 | 1.1 | 2.1 |
| DRAM, 4 KiB pages | 3.4 | 2.1 | 1.5 | 1.1 | 2.1 |

- L3 is only twice as fast as DRAM, and 7 times slower than L2. What counts is
  how often data crosses the L2 border.
- Streaming stores are no faster than normal ones to DRAM: not worth trying.

## Judge

| commit | 1 core | 24 cores | AVX2 | change |
|---|---|---|---|---|
| 85ef266e | 0.991 | 0.995 | 1.002 | untouched copy of v1 |
