# Tuning notes

## Summary

The final code is best/14. The judge measures **5.6 to 5.7 times the speed of v1 on one core and 7.96
times on 24**. (5.56 and 5.69 are the same code for one core, on a more and a less restless machine.)
Against the fastest of the other libraries, floats are 4 to 12% faster and integers 5 to 78 times. The
exception is double on 24 threads, 4 to 6% behind MKL.

| products per cycle, one core | limit of the kernel | 16 | 100 | 256 | 1000 | 2048 | 4096 | 64x2048x2048 | 2048x64x2048 | 2048x2048x64 |
|---|---|---|---|---|---|---|---|---|---|---|
| float | 31.9 | 15.1 | 24.4 | 28.5 | 28.8 | 27.9 | 28.3 | 22.0 | 29.0 | 27.7 |
| double | 16.0 | 8.6 | 12.6 | 13.6 | 13.6 | 13.4 | 13.6 | 9.4 | 13.5 | 13.4 |
| int8 | 62 | 6.9 | 35.9 | 55.1 | 59.5 | 66.7 | 67.1 | 50.4 | 53.6 | 48.3 |
| int32 | 12.8 | 6.6 | 9.8 | 11.8 | 12.7 | 13.5 | 13.9 | 10.4 | 11.7 | 11.2 |
| int64 | 5.3 | 3.2 | 4.4 | 4.9 | 5.3 | 5.6 | 5.8 | 4.1 | 4.9 | 4.6 |

Integers get past that limit at 2048 because Strassen's algorithm saves multiplications.

| ms on 24 threads, calls in a row / each after a pause | 500 | 1000 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|
| float | 0.19 / 0.35 | 0.70 / 1.1 | 6.3 / 8.1 | 47 / 53 | 370 / 381 |
| double | 0.25 / 0.50 | 1.6 / 2.2 | 12.8 / 17.9 | 101 / 108 | 807 / 814 |
| int8 | 0.08 / 0.30 | 0.36 / 0.76 | 2.8 / 3.8 | 22 / 28 | 162 / 170 |
| int32 | 0.25 / 0.55 | 1.6 / 2.6 | 14.3 / 20.2 | 102 / 110 | 785 / 792 |
| int64 | 0.65 / 1.0 | 4.0 / 5.3 | 32 / 40 | 236 / 243 | 1801 / 1811 |

**What brought the most**

1. Kernels close to the limit of the CPU. Floats: tiles of 6 rows x 4 vectors in assembly. int32 and
   int64: Winograd's inner product, one multiplication for two products. int8: vpmaddubsw, which
   saturates, and a cheap repair for that.
2. Data in L2 before the kernel needs it: B is packed along its rows, and the next rows of A and C
   are fetched at an even pace during the computation.
3. Strassen's algorithm for integers, where all threads divide each of the smaller products. Floats
   cannot use it, it would break the error bound that the tests check.
4. Ways without packing for few rows, few columns, few inner indices and small products, and a table
   of the fastest one, measured on thousands of random shapes.
5. Threads that share the rows of C, so that nobody waits for a core that is still slow.

**What is still weak**

- Few rows with a large B, limited by memory: 58% of the limit for double at 64x2048x2048.
- int8 up to 100, below 60% of the limit.
- Flat products on 24 threads: double 1000x1000x80 reaches 70 to 80% of MKL.
- 10 inner indices or fewer, and small sides: OpenBLAS is 10 to 37% faster on one core.

**What I would do differently**

- Time random shapes, all transposes and the other libraries from the first day on. I looked at cubes
  without transposes for 30 hours, and did not see that a transposed A was up to 50% slower on 24
  threads. The surveys that show such things take two minutes each.
- Try an idea instead of estimating that it is not worth it. I put off Strassen for int8 and sharing
  rows for a day each. They gained 16% on one core and up to 40% on 24 after a pause.
- Never believe a fit before it has seen other shapes. Two estimates for the threads looked 3 to 8%
  better on the timings they were fitted to, and gained nothing on new ones.
- Never measure while something else of mine is running. It misled me several times.

**Where to start reading**: `gemm_core.hpp` (the way of a product), `threads.hpp` and `share.hpp` (how
threads divide it), `choose.hpp` (which driver computes a tile). Then the drivers: `blocked_fp.hpp`,
`winograd.hpp` and `int8_avx512.hpp` pack, `direct.hpp`, `wide.hpp`, `few_rows.hpp` and
`few_columns.hpp` do not, `strassen.hpp` is on top. `explore/check.sh` tests correctness in less than
a minute (longer with an argument), `explore/regress.sh` compares the speed of two versions. Dead ends
have the tags explore/01 to explore/14.

## About these notes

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
| | | | | *from here on integers cover their full range (Van Hoa, Dec 24 20:00), so older scores do not compare* |
| 3d6522e6 | 4.922 full | 6.377 | 1.667 | the version from before, new reference |
| 1c37e32d | 5.319 | | | int8 for full-range values, int64 loop |
| 3744e38a | 5.355 full | 6.898 | 1.692 | float tile in assembly, B in place for few rows. **best/03** |
| 712a63cd | 5.427 full | 6.920 | 1.711 | dot products for few columns, integers in place for few rows. **best/04**, but int32 NN is 17% too slow from 200 rows on, fixed right after |
| b6517374 | 5.384 full | 6.912 | 1.691 | cheaper copies of transposed operands, number of threads by estimate |
| a4ede57e | 5.402 full | 7.083 | 1.681 | even prefetches, table of drivers, small and flat products. **best/05** |
| 0985793b | 5.539 full | 6.838 | 1.716 | whole cache lines of C, small products in assembly, tall tiles. **best/06** |
| 363a606c | 5.544 full | 7.284 | 1.699 | threads: cheaper first calls, better grids for small products, cuts at cache lines, A copied at 64 KiB. **best/07** |
| 11cc8d4f | 5.500 full | 7.314 | 1.723 | direct driver fetches B ahead, new driver table. v1 itself ran 2% slow. **best/08** |
| 9392716b | 5.584 full | 7.876 | 1.683 | Strassen for int8 and with all threads together, threads share rows. **best/09** |
| 729e4cfc | 5.523 full | 7.899 | 1.653 | threads copy transposed operands together, which the judge does not see. v1 ran 1 to 3% slow. **best/10** |
| bc7334dd | 5.629 full | 7.916 | 1.680 | C^T for cubes with both operands transposed, larger blocks of copied rows, findings of a review. **best/11** |
| c3574744 | 5.610 full | 7.935 | 1.689 | better choices for transposed operands and for a long K, which the judge hardly sees. **best/12** |
| cc0082bf | 5.693 full | 7.958 | 1.683 | a transposed A is copied by all threads only where that is faster. One core as before, the rest of that gain is scatter. **best/13** |
| ab8c95ce | 5.563 full | 7.963 | 1.716 | longer pieces of B for few rows with threads. One core has the same code and takes the same cycles as best/13, but the clock was lower. **best/14** |

The one-core scores of b6517374 and a4ede57e suffer from a lower clock. Counted in cycles, best/05 is
3.0% faster than best/04 on the judge's own shapes: int32 8.0%, double 3.9%, float 2.8%,
int8 0.8%, int64 0.1%. What it gains most are shapes the judge does not have. The number
for 24 cores scatters: single cases by 20%, the score by a few percent. best/05 and best/06
are equally fast there if they run in turns (12 cases, 5 rounds: 0.99 by the medians, 1.03 by
the best runs).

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
- **Strassen with all threads together**, and one driver for all integers, since Dec 25 21:00. See
  "Strassen" below.
- **Strassen for int8** (`strassen_bytes.hpp`), since Dec 25 18:30. I had put it off as worth 3 to
  6%, by estimating the traffic. It is 16% at 2048, 57.4 -> 66.7 p/c, more than the kernel
  reaches alone: one level from 960 on, two from 1440, blocks of up to 1250 rows. With 2 to 12
  threads 6 to 13%, if each has a large enough tile, with 24 nothing. Sums of B are formed 8 rows
  at a time and packed out of L1, sums of A 48 rows at a time.
- **int8 for full-range values** (`int8_avx512.hpp`). vpmaddubsw saturates, so B
  is split into 7 bits and a flag, and 128 * parity(lowBits(A) * flags) is added
  at the end. That repair costs 3% now, 14% in the first version. What made the
  difference: splitting while packing instead of in a second pass, and byte
  shuffles with tables built from A, so that the sums of a panel stay in
  registers over the whole depth. One shuffle does 64 columns x 8 rows x 4 inner
  indices per cycle. Full range at 1000: 51.9 -> 57.8 p/c, 64x2048x2048: 39 -> 50.
- **The int64 loop with loads and sums moved apart** (`winograd_loop_avx512.hpp`):
  4.76 -> 5.25 p/c at 1000, see "The two speeds of int64" below.
- **The float tile in assembly** (`fp_tile_avx512.hpp`): the compiler copies sums
  between registers on the ports that the multiply-adds need. The kernel alone
  went from 28.1 to 29.5 p/c (float) and from 13.8 to 14.3 (double).
- **B read in place for 10 to 100 rows** (`wide.hpp`), see "Few rows" below. Up to 80%
  faster than packing for floats, up to 25% for integers.
- **No prefetch lists when all operands fit L2**: +31% at 32, +14% at 64 (float).

- **Computing the transposed product.** C = AB is C^T = B^T A^T, which turns TT
  into NN and moves the expensive transpose from a large operand to a small one
  or to C. `Problem::cheaperTransposed` estimates which side is cheaper. double
  NT at 64x1500x1500: 7.0 -> 12.7 p/c, TN at 1500x64x1500: 7.0 -> 8.6; int64 and
  int8 10-40%. For squares with both transposed, the estimate was an exact tie and took the usual
  way. The other one is 1 to 5% faster since its pieces may have 4200 rows and columns instead of
  1024 (Dec 26), but not for int8, and not if rows of C are a multiple of 4 KiB apart.
- **Counting wasted columns when choosing the transposed product** (Dec 26). Kernels compute whole
  vectors of columns. If B is transposed and there are few rows, C^T looked cheaper because less is
  copied, but 50 rows are 50 columns there, and the kernel computes 64. For int8 this and packing
  bytes 64 x 16 at a time: 50x662x175 33.7 -> 41.3 p/c, 65x247x191 31.6 -> 42.4, int32 the same shape
  8.5 -> 10.1. A survey of random shapes with all transposes had shown these cases at half to two
  thirds of the speed of NN. In a profile it was the kernel that took longer, not the copies.
- **No dot products for floats if A and B do not fit L2** (Dec 26). With B transposed and few rows
  or columns, they save transposing. The estimate for that had only seen sides of up to 400. Double
  134x20x3785 did 5.0 p/c that way, and 10.1 with B packed. On random shapes with 4 to 300 rows and
  columns and 300 to 4000 inner indices: double +23%, float +6 to 9%. Both rules for dot products
  are in `dots.hpp` now, because the choice of the transposed product needs them as well.
- **Dot products in blocks of rows** (Dec 26). They take up to 8 columns at a time. With 9, all of A
  was read twice, from memory if it is large. Now 256 KiB of rows stay in L2 for all columns: float
  1409x9x3814 6.6 -> 8.9 p/c, 3000x9x700 9.2 -> 11.2, int8 1409x24x3814 34.4 -> 37.7.
- **Large transposed copies are fetched for writing first**: every store goes to another row, which
  no prefetcher follows. 5.3 -> 3.3 cycles per element for 8 bytes at 1000. Copies that stay in L2
  lose 7%.
- **The thread grid follows an estimate**: whole vectors per tile, and packing B
  counts more than reading A. 2048 columns over 6 threads left 341 each, a third
  of a vector wasted in each row. 24 cores: float 2.0 -> 2.6 T/s, int8 3.7-4.4 ->
  5.4 (at 4096).
- **Strassen only with up to 8 threads.** With 24, two levels cost up to 20%: too
  little L3 per thread for the extra traffic. (Until I cut the whole matrices instead of the
  tile of each thread, see "Strassen".)
- **A stream kernel for few rows** (`few_rows.hpp`) that holds 22-24 rows by one
  vector of B in registers and never packs. Up to 16 rows for floats, 8 for
  int32, 24 for int64: up to 80% faster than packing at one row, 0-30% at 16.
- **One kernel call per row of tiles**, not per tile: 2-7% for 64 inner indices.
- **int8 checks the range of A per tile**, not per block in a pass of its own:
  +8.5% at 2048x64x2048.

- **Prefetches at an even pace** (`RowsAhead`). The next rows of A and C were fetched
  during the first two of seven tiles, which kept 11 of the 12 L1 fill buffers busy.
  Spread over all seven, the kernel is 5% faster at 3000 (float). It must cost nothing:
  a list of addresses with gaps, updated per row of tiles, took 3% of the time. Now the
  list holds offsets and only two base pointers move. 24 cores, 4096: float 2658 -> 2863
  G/s, double 1265 -> 1352.
- **A direct driver for small products and few rows** (`direct.hpp`) that prepares
  nothing: 1.4 to 1.7 times as fast on average for sides up to 300, 2 to 3 times below
  16. See "Small products".
- **Dot products** for a narrow C, and for small shapes if B is transposed
  (`few_columns.hpp`). 1500x1x1500: int32 0.5 -> 1.9 p/c, int8 1.8 -> 6.7.
- **Streaming flat products** in one pass over C, 16 to 24 rows at a time: int32
  3000x3000x4 1.9 -> 3.6 p/c, 1000x1000x8 6.4 -> 9.3. Before, the driver took all rows
  at once, and the hardware prefetcher follows only 32.
- **A table of the fastest driver**, see "Choosing a driver".
- **The number of threads by estimated time**, not one per 250000 products: n = 80 to 160
  gains 1.2 to 2.2 times with 24 threads allowed.
- **Deeper blocks of B if it is narrow**: 64x64x2000 int8 43.9 -> 48.0, int32 9.5 -> 10.5.
- **Transposed operands are copied 16 rows at a time**, with prefetches. A whole panel at
  once were more streams than the prefetcher follows. float TT +5 to 9%.
- **A transposed A is read in place** for up to 48 inner indices or few columns: +12 to
  22% up to 64. For more, see explore/11.
- **int8 depths that are not a multiple of 4**: a memcpy of variable length is a call, and
  the compiler saved all sums around it. 257: 45.3 -> 49.3, 64x64x67: 28.0 -> 34.4.
- **Fewer divisions**. A 64-bit division takes 40 cycles, and there was one per row of
  tiles: 8% of the time at 32 (float).
- **Dividing the inner indices among threads, too**, if C is small and K large. Each group
  of threads adds up its own copy of C. See "Threads".
- **Tiles of 24 sums for narrow ones** (`fp_tall_avx512.hpp`, also in `wide.hpp`). A tile
  of 6 x 2 vectors issues 27 micro-operations for 6 cycles of arithmetic, more than the 4
  per cycle that the CPU can. 24 x 1, 12 x 2 and 8 x 3 spread the overhead over more
  multiply-adds: 5 to 11% for few rows or columns.
- **Fetching each row of B into L1 two rows ahead** in the driver for few rows, although it
  is in L2. See "Rows in the same L1 set".
- **Fetching the start of the next block of rows** at the end of a strip: up to 14% for B
  with 200 to 400 columns. The prefetches ran past the end of the rows before.
- **Writing whole cache lines of C.** See "Alignment".
- **Copying A if its rows are close to a multiple of 64 KiB apart**, in blocks of up to 2048
  rows (1024 at first, 1 to 4% slower at 8192 on 24 threads, because B is packed again for each). They fall into the same sets of L2 then, where the packed block of B takes most ways
  already. 1000 x 1000 x 8192 double 11.2 -> 13.0 p/c, x 16384 float 22.8 -> 26.6. It pays
  within 512 bytes of the multiple and from 200 columns on. 8192 double on 24 threads: 1.13
  -> 1.30 T/s.
- **Tiles in assembly for small products** (`fp_direct_avx512.hpp`), +5 to 8% for random
  shapes with sides up to 400. Scalar additions compete with multiply-adds for ports.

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
- Prefetching packed B into L1 gained nothing in the compiled float kernel. In the
  assembly one it is worth 1 to 2%.
- Streaming stores: 2 bytes per cycle at every size, slower than normal stores. With threads they
  could help flat products, where nearly all time goes into loading and storing C: 2525x5648x27
  double gets a speedup of only 4 on 24 threads. But 24 threads on two sockets write 114 MiB in 2.9
  ms either way. Only 12 threads next to the memory gain, 2.6 -> 1.6 ms, and the kernel does not know
  where C is.
- The whole integer tile in assembly (explore/08): +0.6%, so the start and end of a tile
  are not where the time goes.
- Forming Strassen's sums of B in between, with the kernel fetching them (explore/09). A
  line that the kernel prefetches costs it about 10 cycles, waiting for it later 14.
  Hiding the traffic hardly helps, only less traffic would.
- Copying the rows of A for each float tile (explore/10), against conflicts at 2048: a
  tile has six rows, and L1 has eight ways.
- (At 64 KiB it does pay, there the rows also share a set of L2: "What worked".)
- Copying A for double when its rows are a multiple of 16 or 32 KiB apart: 1 to 2% faster at 2048 and
  4096, but up to 12% slower with 250 to 1000 columns.
- Reading a transposed A in place at any size (explore/11): 4 to 10% slower. Each step is
  on another page, and the first TLB has 64 entries.
- Prefetching only every second or third line and leaving the rest to the hardware. The
  L2 streamer leaves gaps, and the pair prefetcher ignores software prefetches.
- An even pace of prefetches for the integer kernels: they load too little to care.
- Copying strips of B that collide in L1, before or during a tile (explore/12).
- Private memory for the columns of C that a team computes, against threads that take lines
  from each other (explore/14): +2 to 7% if several passes over C are needed, -20% if not.
- Transposing with 128-bit lanes inserted from memory, which takes half of the shuffles.
  20 to 25% slower: the traffic from L2 is the limit, and it reads every line four times.
- Loading B without masks in the stream driver. A masked load takes a slot of port 0 or 5,
  but these ports are idle with few rows, and the compiler then spills 22 pointers.
- Prefetching the destination while packing: -5 to -8% of the packing time, 0.3% in total.
- Other block sizes for floats on one core. KC of 320 to 480 and 512 to 832 KiB for B are within 1%.

## The two speeds of int64

The int64 loop ran at 4.7 or 5.15 p/c of 5.33 and changed between them every 10 to
100 ms. Each core does that on its own, at any clock. Sorting 50 us windows by
speed and counting events in each (per 1000 products):

| | slow | fast |
|---|---|---|
| uops on port 0 / 5 | 181 / 196 | 188 / 190 |
| cycles with only one busy port | 27 | 3 |
| L1 misses, mispredicted branches, empty issue slots, clears | same | same |

So the scheduler gives port 5 more work than port 0, and port 0 runs dry. It is not
the order of the instructions (1000 random orders: the same two speeds), not their
alignment or grouping (no-ops that fill every issue group: the same), and nothing
between two calls ends it (lfence, cpuid, system calls, sleeping, bursts on one
port). But the same arithmetic without loads runs at 99% of the limit in both
states. The chain load (8 cycles), add, multiply (15), add is about as long as what
fits the scheduler, ten groups of six uops. Shortening it at both ends helps: A
broadcast one row ahead, B reloaded right after its last use, each product added
one group late. 5.2 p/c, and hardly any difference between the states
(explore/winograd_loops.py). int32 has a shorter chain and never had the problem.

What the persistent state is, I do not know. My guess is an offset in the counters
that the port assignment is based on.

## Few rows

64 x 2048 x 2048 took the longest. An element of B is used 64 times, so loading and
packing it takes a third of the time or more, and nothing is computed meanwhile.
With B stored the other way round there is no such problem: 12.5 p/c for double
even when B is 72 MB, against 8. So loading *can* overlap with computing.

explore/counters.cpp shows the difference. A line that the core prefetches from
memory occupies one of its 12 L1 fill buffers for the whole latency, some 270
cycles, and the kernel needs these buffers for its loads from L2. The hardware
prefetcher of L2 does not use them, but follows only 32 streams, each within one
page. Reading along long rows suits it, blocks of 100 short rows do not.

What works is to compute C^T = B^T A^T with 32 rows of B at a time, in place, moving
along the rows (`wide.hpp`). 24 rows are as good, 48 much worse. If the rows are a
multiple of 4 KiB apart they share an L1 set, and most of the gain is lost.

### Rows in the same L1 set

At row skips of 4 KiB, this was still 15 to 25% slower than at neighbouring sizes. All 48
rows of a block share one set with 8 ways, so a line is gone when the next tile needs its
other half. Counters: twice as many L1 misses, no more L2 misses. An L2 hit takes 14
cycles, and the core sees some 30 cycles ahead, so why would that hurt? Because the front
end issues 3.3 of at most 4 micro-operations per cycle. After every hiccup it takes 100
cycles until the scheduler is full again, and until then each miss costs time.

So the cure is to ask earlier: a prefetch into L1 two rows ahead, +5 to 16%. Copying B to
where it does not collide only moves the same wait into the copy.

What does not work: prefetching whole blocks ahead (explore/01), B in place with a deep
block (02), panels in L1 (03), computing while packing (05), copying the next strip
inside the kernel (07, 12), and copying strips to L1 just before use.

## Alignment

Large blocks from malloc start 16 bytes behind a page, so every 64-byte vector along the
rows of B or C touches two lines. In L1 that is nearly free. But a line whose other half
is needed later may have to come from L2 twice, and worse if rows collide. Aligned
operands (`bench --offset=0`) show what there is to gain, products per cycle:

| | 64 | 1000x1000x16 | 2000x2000x8 | 2000x2000x48 | 1000 |
|---|---|---|---|---|---|
| float, 16 bytes behind / aligned | 24.7 / 27.1 | 17.6 / 20.5 | 10.0 / 12.8 | 26.3 / 28.6 | 1% |
| double | 10.5 / 13.5 | 9.1 / 10.8 | 4.1 / 4.7 | 12.4 / 13.5 | 2% |

Integers gain less, int8 nothing. Drivers now let the first vector end at a line of C.
That takes one more vector per row, so it needs either enough columns or few inner indices.

I found this late, because the benchmark hid it: malloc takes later blocks from the heap,
with an offset that depends on all shapes before. This is also why drivers that work in
place varied by 5 to 7% between processes. In an earlier test (explore/06), alignment
seemed to gain nothing for the same reason.

## Small products

16 x 16 x 16 took 950 cycles for float, where the multiply-adds take 128. Now it takes
330. What the time went into, and what helped:

- Copying and packing. The direct driver leaves both out.
- Divisions, see above.
- `Problem` passed by value: 60 cycles per call. The fields are written one by one and
  read back as a vector, so store forwarding fails.
- A 1 x 1 x 1 product needs 114 cycles now, 296 before.

Depth of blocks: the columns of B that one tile uses have to stay in L1 for the next
rows of tiles, 100 inner indices of 192 bytes. At 200 without blocks the direct kernel
reaches 0.77 of the packed one, with blocks 0.95.

Later, tiles in assembly for floats. At 48, ports 0 and 5 were busy for 88% of the time,
but 13% of that were the compiler's pointer additions and masked loads. What matters at
these sizes:

- One pointer for up to nine rows of A, with skips of 1, 2, 3, 4, 5, 7 and 8 rows.
- A multiply-add with an indexed operand from memory is two micro-operations. With a
  single vector per row that doubles the count, so there the compiler's tiles are better.
- A 32 KiB buffer on the stack costs 13 cycles per call, even if it is not used.
- Tiny products fit a single tile. Going there directly saves a third: 8 x 8 x 8 double
  146 -> 113 cycles, 10 x 10 x 10 float 217 -> 143.

### Reading B in place

MKL was up to 1.4 times as fast for few rows with a long B, for example 15x1768x75 float. The
direct driver reads B from L2 there for every row of tiles, and the core does not get far
enough ahead by itself. What helped, in products per cycle:

- Fetching rows of B into L1 four steps ahead: float 8x1000x200 15.2 -> 23.7, int64 1.4 -> 3.3.
  With B in L1 it costs 1 to 4%, so there are two sets of tiles.
- Then nothing has to stay in L1 any more. Blocks are up to ten times deeper, a fifth of L2,
  and copying strips only pays if rows of B collide.
- Strips of two vectors for 9 to 12, 17 to 20 and 33 or 34 rows, if they do not stay in L1
  anyway: tiles have up to 12 rows then, and B is loaded less often. 12x1000x1000 float 15.6 ->
  19.6. The best width depends on nothing else: time relative to three vectors, float / double:

  | rows | 7, 8 | 9, 10 | 11, 12 | 13 to 16 | 17 to 20 | 21 to 32 | 33 to 36 |
  |---|---|---|---|---|---|---|---|
  | 2 vectors | 1.14 / 1.14 | 0.81 / 0.81 | 0.88 / 0.87 | 1.12 / 1.12 | 0.94 / 0.97 | 1.01 / 1.04 | 0.97 / 0.98 |
  | 4 vectors | 1.22 / 1.25 | 0.97 / 0.97 | 0.98 / 0.98 | 1.08 / 1.07 | 1.01 / 1.00 | 1.03 / 1.03 | 1.00 / 0.98 |

## Small integers

The score uses integers from the full range, but real ones are often small. Van Hoa allowed a
faster path if it costs full-range data nothing noticeable (Dec 24). `short_integers.hpp`
multiplies 32 pairs of 16-bit numbers at once. Before that it looks at all elements of both
operands. That ends at the first that does not fit, one of the first 16 for random data.

| p/c on one core, values 0 to 100 | 64 | 100 | 500 | 1000 | 2048 | 64x2048x2048 |
|---|---|---|---|---|---|---|
| int32 before / now | 9.6 / 18.9 | 9.8 / 21.2 | 12.0 / 26.4 | 12.8 / 27.2 | 13.2 / 26.7 | 10.4 / 17.5 |
| int64 | 4.4 / 15.5 | 4.5 / 18.0 | 5.1 / 23.3 | 5.3 / 21.7 | 5.4 / 22.9 | 4.2 / 9.8 |

Full-range data: -0.4% on average, up to -3% at 16 x 16 x 16. int64 also needs the largest
magnitudes of A and B to be small enough for sums of 32 products in 32 bits, 8191 each for
example. If one large element comes at the very end, looking costs 3% at 1000, 15% for 64 rows.

## Choosing a driver

Five drivers compute a tile (`enum Driver` in choose.hpp). For few rows no simple rule was
good. What decides is where B comes from, whether its rows are long enough for the
hardware prefetcher, whether they collide in L1, and whether the rows of C fill whole
vectors. `fastest.hpp` is a table for that, measured on 4000 random shapes per type.

| up to 128 rows, speed relative to the fastest driver | float | double | int32 | int64 |
|---|---|---|---|---|
| rules before | 0.949 | 0.957 | 0.957 | 0.967 |
| table | 0.983 | 0.982 | 0.990 | 0.992 |

At the end (Dec 26) I timed the choice against all drivers, on both sides of the product, for 70
random shapes per type and transpose with sides of 4 to 4000. It reaches 0.96 to 0.99 of the best one,
which includes some luck of the best of ten timings: the stream driver seemed 10% faster for floats
with 7 to 10 inner indices, but on 340 more shapes it was not. What is left are integers with 17
columns and few inner indices, where C^T would be 20 to 30% faster even if nothing is transposed.

What I learned about measuring:

- Compare on **random shapes**. A table from a grid of round numbers lost 2% for double
  on random ones: 22 or 44 inner indices suit a driver that 23 do not.
- Compare the **whole thing with the version before**, not only drivers with each other.
  The 60 cycles above were invisible in the second kind of comparison.
- Drivers that read operands in place vary by 5 to 7% between two processes, mostly with
  the alignment of the operands (see above), and with the physical pages they get.
- The judge measures wall time. Two runs of the same code differ by up to 15% in a case
  when others use the machine, because the clock changes. Cycles do not.
- An idle core starts at 1 GHz and takes some 10 ms to reach 2.3. Short runs on 24 threads
  measure that. In threadcounters.cpp, even one system call per counter kept the clock down.

## Memory traffic on 24 threads

All operands are on node 0, whose memory delivers about 68 GB/s to 24 threads. Floats move
64 GB/s. Uncore counters for double at 4096: 4.3 GB read and 2.9 GB written per call, but C
accounts for only 1.5 GB of the writes. The rest should be the directory in memory: a line
that the other socket reads costs a write as well. If many threads share the rows of A,
they find them in L3: 2.2 GB read with one row of 24 threads. The grid of threads takes
that into account, but speed hardly depends on it, 0 to 4%.

## Threads

The grid of threads (rows x columns x parts of the inner indices) comes from an estimate in
`estimateGrid`: arithmetic, plus a cost per byte of A, B and C that a thread touches, plus a
fixed cost per thread. The costs are fitted to forced grids on some 230 shapes per type
(explore/griddata.py, explore/grids.py). It reaches 92 to 99% of the best grid.

**Threads that share rows of C steal lines from each other.** The hardware prefetcher runs
up to 20 lines past the last column of a thread, into the columns of its neighbour. That
one has to fetch its own lines back before it can write them, and these requests occupy the
L1 fill buffers that the kernel needs. 200 x 200 x 200 float took 26 us with 3 x 8 threads,
17 us with 24 x 1. The estimate has a cost per line for that now: +18% for float and +4 to
12% for the others on random shapes of up to 5e8 products. If C were private to each thread,
large cubes would still gain 7 to 12% (float), but I found no way to get there: other orders
of the columns lose as many lines (explore/13), and asking for ownership early uses the same
buffers.

Cutting the columns at lines of C, so that no line belongs to two threads, gains 0 to 8%
for floats. It is only done if no thread gets an additional vector, which would cost more.

**Few rows need long pieces of B** (Dec 26, 4:20). The estimate gave each thread its own columns, and
44x1578x1445 double became 24 pieces of 66 columns. The hardware prefetcher starts again in every
piece, so 8 columns of threads times 3 parts of the inner indices take half the time. 800 cycles per
piece from memory, for up to 300 rows, bring the choice from 0.948 to 0.958 of the best grid on 40
random shapes that the fit had not seen. On 30 to 46 more, double gains 5% on 24 threads and 3% on 12, float
1 and 5%, integers 0 to 4%, single shapes up to 60%. After a pause it is 2% with a lot of scatter.

My first attempts looked better and were wrong. They were fitted to 18 shapes, and to timings that went
through all grids in turns. In real calls that follow each other, B stays in the L2 of the same thread.
On fresh shapes nothing was left of 8%. So: time the second of two equal calls, and never believe a
fit before it has seen other shapes.

- Parts of the inner indices: with 40 random shapes on 24 threads, float +17%, double +18%,
  int8 +11%, int32 +9%, int64 +7%. Cubes do not use it.
- Drivers that go over C several times slowed down to a quarter with neighbours in the same
  rows: float 64x64x3000. The lines at the borders of the tiles move between the caches each
  time. Such a tile is computed in private memory now.
- I suspected that neighbours work on the same lines at the same time, and let every other
  column of threads go upwards. No difference, it was the number of passes.
- At 4096 all threads finish within 3%. At 2048 the last one takes 6 to 12% longer, a
  different one each time. I wrote here that sharing work dynamically would cost more than
  that. That was a guess, and wrong, see the next section.

## Sharing rows

I had looked for the loss on 24 threads in the memory traffic for a day. Counters say that
misses in L3 stall the cores for 0.5% of the time, with 1 thread as with 24. What does grow
is the time that threads wait at the end. In calls that follow each other that is little. In a
call after a pause it is a lot: idle cores start at 1 GHz and speed up within some 10 ms, each
in its own way, and everybody waits for the slowest. That is what the judge measures from 4096
on, and what happens in a program that does something else between two products.

| 24 threads, 30 ms of other work before each call | 500 | 1000 | 2048 | 4096 |
|---|---|---|---|---|
| time that threads are busy, float / double / int8 | 57 / 60 / 48% | 65 / 68 / 65% | 72 / 72 / 70% | 88 / 95 / 83% |

`share.hpp` lets the threads that pack the same blocks of B share the rows of C. Each one
starts with its own rows and takes some from slower ones when it is done. In the end they help
other teams. A row must not be computed for the second block of inner indices before the first
is finished, so there is a counter per chunk of rows. `explore/sharing.cpp` tests that with the
thread sanitizer.

| ms after a pause, before -> now | 500 | 1000 | 2048 | 4096 |
|---|---|---|---|---|
| float | 0.38 -> 0.38 | 1.49 -> 1.17 | 11.1 -> 7.6 | 60 -> 52 |
| double | 0.52 -> 0.50 | 2.74 -> 2.07 | 24.2 -> 18.1 | 115 -> 110 |
| int8 | 0.27 -> 0.28 | 0.90 -> 0.75 | 5.2 -> 4.0 | 34 -> 30 |
| int32 | 0.65 -> 0.53 | 3.4 -> 2.5 | 24.4 -> 19.2 | 120 -> 114 |
| int64 | 1.21 -> 1.00 | 8.2 -> 4.9 | 44 -> 40.5 | 270 -> 268 |

Ten random shapes of 3e8 to 1e10 products each: +18 to 42% for NN, +17 to 30% for TN, -4 to +29%
for NT. Calls without a pause take as long as before, within 2% on average (int8 TN: 4% longer).

The first version gained all that, but calls without a pause got slower: int8 at 500 from 58 to
88 us. Each step below was needed to get that back, and most of my explanations on the way were
wrong. The tools that helped were time stamps per thread, counting what threads do, and
switching off one part at a time.

- **Many readers of one cache line queue up.** 24 threads that look at the state of all others
  at the end of a product take 15 us, although each reads just 24 words. The last thread to
  finish pays most, and everybody waits for it. Now a thread asks two others, and counters tell
  it if there is anything left at all.
- **128 bytes apart, not 64.** The L2 prefetcher always fetches pairs of lines, so two threads
  with a line each in one pair still take them from each other. int32 1019x4917x49: 521 -> 497 us.
- **No common object in the inner loops**, even if nobody writes to it. Reading the pointers and
  row skips from one that all threads use cost 8% for int32 at 1688x195x488. A copy per thread
  costs nothing. I do not know what made those lines slow.
- **An atomic operation waits for all pending stores.** With C on its way from memory that takes
  1 to 4 us. So a thread takes a sixth of its remaining rows at a time instead of one chunk.
- **Nobody takes the last chunk of a thread at work.** Those rows are in its cache, and moving
  them costs time in this call and in the next one.
- Below 40 us per thread, parts are fixed.

It also helps if someone else uses a core: during one such run, fixed parts took 687 us and
shared rows 482 (int32 1019x4917x49).

Sharing rows made float results depend on timing, which I noticed only when a reviewer pointed at
it (Dec 26). For some shapes every thread computes its rows without packing, and helpers that came
before a late thread packed them. That adds up inner indices in other blocks, so the last bits
differ. `explore/repeat.cpp` delays random threads: 125 of 1140 products came out different. Now the
threads of a team and their helpers all make the same choice for floats, and none of 6412 do.
Integers are exact, there helpers still take what they can.

The guard pages found a bug that only this could trigger: the list of prefetches kept its first
size, which was always the largest as long as all threads started at the first block.

## Strassen

At first every thread used Strassen's algorithm for its own tile. That triples the traffic of all
operands per level, and on 24 threads it lost. Now the whole matrices are cut into blocks, and all
threads divide each of the 7 or 49 products like an ordinary one. A thread has the same rows and
columns of every block, so nobody waits between products, and rows are still shared.

A team adds up a product in memory of its own, and only the sum goes to the blocks of C. So C is
loaded and stored 12/7 times per product, however deep the blocks are. Tiles have to do that for
every block of 500 inner indices. This turned out to be better on one core, too, so there is only
one driver now, for all types and any number of threads.

| ms, before -> now | 2048 | 4096 | 8192 |
|---|---|---|---|
| int32, 24 threads | 13.8 -> 14.4 | 108 -> 102 | 865 -> 783 |
| int64 | 32.7 -> 32.4 | 258 -> 241 | 2089 -> 1798 |
| int8 | 2.8 -> 2.8 | 23.1 -> 22.1 | 184 -> 162 |
| int32, 8 threads | 36.8 -> 35.8 | 289 -> 279 | 2193 -> 2015 |
| int64 | 96 -> 83 | 716 -> 615 | 5832 -> 4737 |

Each level saves 12.5% of the multiplications. On 24 threads, half of that goes into sums: at 4096
they take 8 to 10% of the time, packing before took 2 to 3%. How large that part is depends on the
rows per thread (sums of B), the columns of a strip (sums of A) and the depth of a block (C). An
estimate with one constant for each chooses the number of levels and the grid of threads. The
constants are fitted on one core, 400 random shapes per type, where the choice reaches 99.7% of the
best one. For 8 to 24 threads the same ones are good enough: 2 to 7% faster than without Strassen on
average over random shapes, of 4 to 7% with the best grid for each.

What helped on the way:

- Shallow and wide blocks of B: 300 inner indices instead of 500, if the sums stay in the memory of
  the team anyway. Sums of A are formed once per strip. int64 at 4096 on one core: 5.40 -> 5.78 p/c.
- Where a block reaches past the end of the matrix, only the last panel is copied. Copying whole
  blocks took 1 to 3% at such sizes.
- Every thread of a team starts packing at another row, and finds in the caches of its neighbours
  what they have loaded: about 1%.

## Transposed operands and threads

Until midnight of Dec 26 I had timed threads only with NN. With 24, TN was up to 50% slower. Every
thread transposed the rows of A that it needed, and the threads next to each other in the grid need
the same ones, so each row was transposed 3 to 8 times. Now all threads copy the operand together
first, and what follows is an NN product, which shares rows and uses Strassen's algorithm. If both
operands are transposed, they compute C^T instead and copy that.

| 24 threads, ms, before -> now | 1000 | 2048 | 4096 | 1500x3000x5000 |
|---|---|---|---|---|
| float TN | 1.22 -> 0.87 | 9.2 -> 7.0 | 53.6 -> 50.0 | 18.2 -> 17.3 |
| the same after a pause | 1.83 -> 1.37 | 14.6 -> 8.6 | 60.7 -> 54.4 | 20.2 -> 22.6 |
| double TN | 2.28 -> 1.92 | 16.3 -> 14.0 | 109 -> 110 | 42.4 -> 35.9 |
| after a pause | 2.99 -> 2.58 | 24.5 -> 20.1 | 118 -> 117 | 48.3 -> 39.9 |
| int64 TN | 4.78 -> 4.32 | 36.1 -> 33.8 | 274 -> 243 | 95 -> 89 |
| int8 TN | 0.40 -> 0.40 | 3.42 -> 3.05 | 24.7 -> 23.0 | 8.9 -> 8.4 |
| int64 TT | 4.1 -> 5.5 | 35.0 -> 34.1 | 262 -> 242 | 91 -> 88 |

Where threads still copy their own rows of A^T, they take a short piece out of every stored row. The
copy fetched 512 bytes ahead along the row, which belongs to the next thread. Now it fetches the same
columns 8 or 16 rows further: double 2167x127x2364 2.24 -> 1.83 ms, 285x1533x960 0.91 -> 0.84.

For those shapes, the estimate for the grid knows since Dec 26, 3:00, that every thread copies the
rows of a transposed A it needs, and packs a transposed B more slowly: 0.8 and 0.3 cycles per byte,
fitted to 10000 timings. TN reached 0.93 of the best grid before and 0.96 with it, NT 0.94 and 0.95.
On fresh shapes TN and NT gain 2% on average, 122x79x3675 on 8 threads 2 to 3 times.

It does not pay off below 2 MiB of A, for less than 500 rows or columns, with fewer than 4 threads,
or if A is larger than B and C: there are few columns to divide then, and since the two changes above,
threads that copy their own rows are 8 to 14% faster (float 4000x600x2000 4.56 -> 3.92 ms). My first version copied A whenever it was transposed, which made 3703x35x4815 take 2 to 4
times as long. Cubes did not show that, random shapes did. A transposed B alone needs no copy, it
is packed as fast as any other. Only Strassen's algorithm needs it by rows.

## Other libraries

On Dec 26, 3:00, I compared random shapes with the better of MKL and OpenBLAS (AVX-512) in
gemm_bench. This is the average speed relative to that, and the number of shapes where a library is
more than 3% faster:

| | shapes | float NN | NT | TN | TT | double NN | NT | TN | TT |
|---|---|---|---|---|---|---|---|---|---|
| 1 thread, sides 8 to 2000 | 60 | 1.08, 12 | 1.30, 5 | 1.09, 17 | 1.23, 4 | 1.02, 19 | 1.24, 4 | 1.03, 21 | 1.18, 10 |
| 1 thread, 60 to 4000 | 36 | 1.09, 4 | 1.14, 0 | 1.08, 6 | 1.13, 4 | 1.11, 1 | 1.16, 3 | 1.13, 2 | 1.16, 6 |
| 8 threads, 60 to 5000 | 36 | 1.10, 6 | 1.33, 2 | 1.06, 11 | 1.33, 3 | 1.13, 3 | 1.19, 0 | 1.08, 8 | 1.19, 2 |
| 24 threads, 60 to 6000 | 40 | 1.18, 4 | 1.44, 2 | 1.08, 12 | 1.33, 6 | 1.14, 6 | 1.14, 5 | 1.06, 16 | 1.14, 9 |

It loses to MKL with about 1000 x 1000 x 80 on 24 threads (0.7 to 0.8), and to OpenBLAS with 9 inner
indices (0.73 to 0.9). For double 968x1071x81, 24 rows of threads would take 0.15 instead of 0.20 ms,
as fast as MKL, but 0.62 instead of 0.46 after a pause, so I left that. This was measured before
best/14, which only changes few rows.

### MKL and double

The recorded times of the judge show MKL ahead for large double products with threads. Measured in
turns, it is 2 to 5% faster at 4096 with 4 to 8 threads and 5 to 9% with 24, while one core is 5%
slower than here. (Float is ahead of MKL everywhere, 56 against 63 ms at 4096.) Counters say that
the kernel does 13.4 products per cycle with 8 threads as with one, but 12.3 with 24. Packing B
takes 6.4% of the time there instead of 2%, and the kernel is 3% slower, probably because lines from
the memory of the other socket occupy the fill buffers for longer.

- Packed blocks of 768 instead of 640 KiB with more than 8 threads: 1.5 to 3% for large products.
- Copying A like MKL does: no gain.
- Packing in a different order per thread, as for Strassen: no gain.
- A new estimate for the grid of threads, with strips and depths of blocks as the drivers cut them,
  fitted to 45000 timings: 3 to 7% for large float cubes with 2 or 3 rows of threads, but 0.3% on
  450 random shapes, and losses of 10% for some with few rows. Not worth it. A perfect choice would
  gain 4%, half of which is within the scatter of the timings.
- One row of threads is fastest on a quiet machine, but if other programs use some cores, a team of
  one cannot pass on its rows: double at 8192 1460 instead of 1110 ms.

## Hyperthreads

Without OMP_NUM_THREADS, OpenMP starts 48 threads on the 24 cores of this machine, and two of
them compete for the multipliers and the L2 of each core. So `cores.hpp` counts the cores that
the calling thread may use, and a product takes no more threads than that.

| default number of threads, ms | 1000 | 2048 | 4096 |
|---|---|---|---|
| float | 0.75 -> 0.70 | 9.2 -> 6.4 | 52 -> 48 |
| double | 2.9 -> 1.7 | 14.9 -> 14.5 | 176 -> 112 |
| int64 | 4.8 -> 4.1 | 39.6 -> 33.0 | 298 -> 261 |

The judge sets the number of threads and never sees this. The first product with threads takes
0.6 ms longer, for asking the system which hyperthreads belong together.

## First calls

Until noon of Dec 25 I only measured repeated calls. A first call on 24 threads took 25 to 40
ms longer, whatever its size: int8 at 4096 60 instead of 23 ms. The judge times some large
products once, and so does everybody who multiplies only once.

Every buffer had its own mapping, two to five per thread. Mapping memory, trimming it and
asking for huge pages all need a lock of the process for writing. A page fault holds it for
reading while the kernel clears the page, up to 1 ms for a huge one on a core that just woke
up at 1 GHz. So 24 threads went through one by one.

| 24 threads, first touch of 2 MiB each | ms |
|---|---|
| each maps its own memory and asks for huge pages | 21 |
| the same, small pages | 3.6 |
| one mapping for all, made before | 1.0 |
| the same, and a thread_local object with a destructor | 11 |
| the same, and a pthread key instead | 1.0 |

Now `memory.hpp` reserves address space for all threads once, and all buffers of a thread come
from its slice. First calls in ms, before and after:

| | 1000 | 2048 | 4096 |
|---|---|---|---|
| double, first of the process | 29 to 36 -> 5.6 | 54 to 58 -> 25 | 145 to 151 -> 115 to 120 |
| float | 30 to 35 -> 1.3 | 46 to 49 -> 13 | 92 to 94 -> 60 to 77 |
| int8 | 31 to 35 -> 0.6 | 36 to 39 -> 3.4 to 5.3 | 57 to 62 -> 36 to 38 |
| int32 | 23 -> 2.8 | 45 to 51 -> 24 to 26 | 131 to 139 -> 119 to 127 |

What is left at 2048 is mostly the clock, see below. `explore/run.sh memory first 2048` shows
these times, `memory` alone is a stress test.

## Threads and the clock

A single call on 24 cores after a pause is 10 to 25% slower than one in a row of
calls, float at 4096: 52 -> 65 ms. Each thread needs the same number of cycles, but
waking cores start at a low clock and take some 10 ms to raise it. gemm_bench
checks the result with one thread between the runs, so the judge's times at 4096
and 8192 include that. The kernel cannot change it. `bench --cold` and `threads ...
cold` in explore/ imitate it.

## Bugs found on the way

- Inside another parallel region OpenMP grants one thread, and the tiles of all others
  were left out. Wrong from the first version on, the fuzzer had not tried it.
- best/04 read B in place for int32 at any height, 17% too slow. I had compared up to 100
  rows only. Since then, explore/regress.sh runs before every commit.

- The word that threads share per part had 24 bits for steps. 2^24 of them take sides beyond 100000,
  but then all threads would have waited forever. A reviewer found it. It has 30 bits now.

## Open questions

- What keeps the int64 loop in one of its two states for 10 to 100 ms?
