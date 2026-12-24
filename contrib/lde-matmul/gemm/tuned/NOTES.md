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

With many cores busy, 512-bit code clocks lower (explore/allcore.cpp):

| cores | 1 | 4 | 8 | 12 | 24 |
|---|---|---|---|---|---|
| GHz, 512-bit | 2.3-3.4 | 2.4-3.0 | 2.2-2.3 | 2.3 | 2.2 |
| GHz, 256-bit FMA | 3.1 | 3.0 | 2.6 | 2.7 | 2.8 |

- 24 cores peak at 3365 G/s for float (512-bit) against 2120 (256-bit), and at
  569 G/s for the int64 Winograd step.
- Memory of node 0, where all operands of the benchmark live: 90 GB/s for the 12
  cores next to it, 34 GB/s for the other 12.

## Judge

| commit | 1 core | 24 cores | AVX2 | change |
|---|---|---|---|---|
| 85ef266e | 0.991 | 0.995 | 1.002 | untouched copy of v1 |
| 1ad9a5a9 | 4.555 | | | first AVX-512 engines for all types |
| 44e5e166 | 5.139 / 4.998 full | 6.394 | 1.562 | memory work: packing order, 6 x 4 tile, fetching ahead. **best/01** |
| 721c0ce3 | 5.161 full | 6.529 | 1.638 | Strassen for int32 and int64, thread grid. **best/02** |
| 2204dbd1 | 5.430 | | | int8 range check, row kernels |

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

- **Fetching the next rows of A and C while computing** (`ahead.hpp`), a list of
  lines the kernel prefetches at an even pace. Shapes with small N or K gain
  10-17% for int32, int64 and double; large squares 0-4%.
- **Strassen for int32 and int64**, two levels flattened into 49 products. Sums
  of A are formed row by row in L1, sums of B while packing. It gains far less
  than the 30% of the operation count: 7-17% for int64, 3-6% for int32. The
  kernel is as fast as before, but each block of A, B and C is touched 2.9 times
  per product and lives in L3.
- **A shuffle for the parity repair of int8**: 16-entry tables looked up for 64
  rows at once, instead of 256-entry tables looked up row by row. Full-range
  data at 256: 208 -> 287 G/s, at 1000: 279 -> 321.

- **Computing the transposed product.** C = AB is C^T = B^T A^T, which turns TT
  into NN and moves the expensive transpose from a large operand to a small one
  or to C. `Problem::cheaperTransposed` estimates which side is cheaper. double
  NT at 64x1500x1500: 7.0 -> 12.7 p/c, TN at 1500x64x1500: 7.0 -> 8.6; int64 and
  int8 10-40%. Squares: no difference.
- **The thread grid follows an estimate**: whole vectors per tile, and packing B
  counts more than reading A. 2048 columns over 6 threads left 341 each, a third
  of a vector wasted in each row. 24 cores: float 2.0 -> 2.6 T/s, int8 3.7-4.4 ->
  5.4 (at 4096).
- **Strassen only with up to 8 threads.** With 24, two levels cost up to 20%: too
  little L3 per thread for the extra traffic.
- **A stream kernel for few rows** (`few_rows.hpp`) that holds 22-24 rows by one
  vector of B in registers and never packs. Up to 16 rows for floats, 8 for
  int32, 24 for int64: up to 80% faster than packing at one row, 0-30% at 16.
- **One kernel call per row of tiles**, not per tile: 2-7% for 64 inner indices.
- **int8 checks the range of A per tile**, not per block in a pass of its own:
  +8.5% at 2048x64x2048.

## What did not work

- For few rows (64 x 2048 x 2048, float): fetching the next block of B during the
  current one (explore/01), reading B in place out of L2 (explore/02), packing
  panels of B into L1 (explore/03). Each is limited by something else, see the
  commit messages. It does pay for the slower integer kernels. Computing the
  first rows of C while packing B is no better (explore/05): streaming from
  memory already uses up the lines in flight.
- Strassen inside the packed panels instead of on blocks (explore/04): at any
  size, but slower than none. The kernel's runs become too short, and combining
  49 results costs 9% of the time.
- Aligning C to cache lines, and streaming stores for shapes with few inner
  indices (explore/06). Alignment: +3% for double, nothing else. Streaming:
  double 12.0 -> 7.9 p/c.
- One kernel call per row of tiles for int32 and int64: -9%, the compiler then
  keeps the accumulators in memory. `explore/spills.sh` finds that.
- Searching 1000 random instruction orders for the int64 kernel: every order has
  the same two speeds, 4.8 and 5.15 p/c, and switches between them every few ms.
- Cutting columns between threads at cache lines of C, against false sharing:
  int8 -15%, one thread gets an extra tile.
- Streaming A out of L2 with a panel of B in L1, the classic way around: +3% at
  1000 columns, -5 to -12% at 2048, where rows of C collide.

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
