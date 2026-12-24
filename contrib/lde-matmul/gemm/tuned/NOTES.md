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
| 1ad9a5a9 | 4.555 | | | first AVX-512 engines for all types |

Since 18:00 on Dec 24 the AVX2 path only has to be correct (Van Hoa), so its
score is not tuned.

## What worked

- **B is packed along its rows, not panel by panel** (`copy.hpp`). Reading a
  2048 x 2048 double B into L2 blocks: 1.2 bytes per cycle panel by panel, 2.6
  along the rows with the next two rows prefetched. A panel takes a few lines
  from each row and then jumps to another page, so the hardware prefetcher
  never starts. double 64x2048x2048: 4.5 -> 8.1 p/c.
- **6 x 4 vectors as the float tile**, not the usual 14 x 2. It reads an element
  of A once for 64 columns instead of twice, and 6 rows fit the 8 ways of an L1
  set even if the row skip is a multiple of 4 KiB. A never needs a packed copy.
  float 2048x64x2048: 17 -> 29 p/c, 2048: 23 -> 26.7. At 1000, where rows do not
  collide, 9 x 3 is 1-2% better; not worth a second code path so far.
- **A transposed once per depth block** instead of once per block of B. double
  TN at 1000: 10.5 -> 12.7 p/c.
- **Unrolling the depth loop by 2**: bare kernel 29.4 -> 30.1 p/c. 4 and 8 are
  no better than 1.
- **Packing B for the integer kernels.** They are slow enough that reading B in
  place looked free, but the caller's rows start 16 bytes off a cache line and
  every load is split. int32 at 1000: 7.5 -> 10.3 p/c.
- **The integer row step in assembly.** GCC reorders integer vector arithmetic,
  then spills. int32: 12.1 -> 12.7 of 12.8 p/c in the bare kernel.

## What did not work

- Packing B inside the kernel, while the first rows of A use it (code not kept,
  numbers from Dec 24 18:10): float 64x2048x2048 13.9 -> 15.1 p/c, double 4.6 ->
  5.5, others unchanged. Packing along the rows beats it by far (18.7 and 8.1).
- Prefetching the next block of B down its columns, one line per kernel step
  (same experiment): no gain within noise. A new page per prefetch is as slow
  for the prefetch as for the load.
- Prefetching C one or more tiles ahead: no gain, double loses up to 12%. The
  hardware follows the rows of C already.
- Prefetching packed B into L1, 4 to 32 steps ahead: no gain. Out-of-order
  execution hides the L2 latency.
- Streaming stores: 2 bytes per cycle at every size, slower than normal stores.

## Open questions

- int64 stays at 4.8 instead of 5.33 p/c above 2.4 GHz as soon as the kernel
  loads anything; without loads it reaches 5.33 at 3.2 GHz. Below 2.4 GHz it
  reaches 5.3 with loads too. No throttling shows in core_power.throttle.
