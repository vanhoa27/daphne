// Stress test of share.hpp: teams of threads with random delays "compute" rows. Every row
// has to be computed once in every step, and only after the step before is finished for it.
//
//   ./run.sh sharing [seconds] [seed]
//   GEMM_EXPLORE_FLAGS=-fsanitize=thread ./run.sh sharing 20
//
// The rows are plain numbers, so the thread sanitizer finds any that two threads touch
// without synchronization. It does not understand OpenMP, hence the threads of its own.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>

#include "threads/share.hpp"

using namespace gemm_tuned;

namespace {

struct Shape {
    size_t rows, members, teams, blockRows, stepsPerBlock, products, unit;
    // One in so many rows, waits and starts is slow.
    unsigned slow;
    // Of all members, how many compute their rows in some other way.
    unsigned keepers;
};

struct Rng {
    uint64_t state;
    unsigned operator()(unsigned below) {
        state = state * 6364136223846793005u + 1442695040888963407u;
        return unsigned(state >> 33) % below;
    }
};

void delay(Rng &random, unsigned slow) {
    if (random(slow) == 0)
        for (unsigned n = random(2000); n; --n)
            _mm_pause();
}

// How often each row was computed. Written without any synchronization of its own.
using Counts = std::vector<unsigned>;

void compute(const Shape &shape, RowShare &share, Counts &counts, Rng &random, std::atomic<bool> &wrong) {
    const size_t blocks = divUp(share.mostRows(), shape.blockRows);
    share.plan<double>(shape.blockRows, shape.stepsPerBlock, shape.products, shape.unit);
    size_t step = 0;
    for (size_t block = 0; block < blocks; ++block)
        for (size_t inner = 0; inner < shape.stepsPerBlock; ++inner, ++step) {
            if (!share.worthPacking(step))
                continue;
            while (const Rows rows = share.take(step)) {
                for (size_t i = rows.begin; i < rows.end; ++i) {
                    if (counts[i] != inner)
                        wrong = true;
                    delay(random, shape.slow);
                    counts[i] = unsigned(inner + 1);
                }
                share.finish(rows);
            }
        }
}

bool test(const Shape &shape, unsigned seed) {
    const size_t bytes = RowTeam::bytesFor(shape.rows, shape.members);
    std::vector<char> memory(shape.teams * bytes + APART);
    char *state = memory.data();
    state += -reinterpret_cast<uintptr_t>(state) % APART;
    Counter open;
    const auto rowsOf = [&](size_t team) { return RowTeam(shape.rows, shape.members, state + team * bytes, open); };
    for (size_t team = 0; team < shape.teams; ++team)
        rowsOf(team).start();
    std::vector<Counts> counts(shape.teams, Counts(shape.rows, 0));
    std::atomic<bool> wrong = false;

    const auto work = [&](size_t me) {
        Rng random{seed * 1000003u + me};
        delay(random, 2);
        const size_t mine = me / shape.members, member = me % shape.members;
        RowTeam rows = rowsOf(mine);
        RowShare share(rows, member);
        if (share.firstRow() < share.lastRow()) {
            if (random(100) < shape.keepers && share.keep())
                for (size_t i = share.firstRow(); i < share.lastRow(); ++i)
                    counts[mine][i] += shape.stepsPerBlock;
            else
                compute(shape, share, counts[mine], random, wrong);
        }
        size_t looks = 0;
        for (size_t x = mine; open.value.load(std::memory_order_acquire); ++x) {
            const size_t team = x % shape.teams;
            RowTeam others = rowsOf(team);
            if (others.isOpen()) {
                RowShare helper(others, shape.members);
                compute(shape, helper, counts[team], random, wrong);
            }
            waitABit(looks);
        }
    };
    std::vector<std::thread> threads;
    for (size_t t = 0; t < shape.teams * shape.members; ++t)
        threads.emplace_back(work, t);
    for (auto &thread : threads)
        thread.join();

    for (const Counts &team : counts)
        for (const unsigned count : team)
            wrong = wrong || count != shape.stepsPerBlock;
    return !wrong;
}

} // namespace

int main(int argc, char **argv) {
    const double seconds = argc > 1 ? std::atof(argv[1]) : 10;
    const unsigned seed = argc > 2 ? unsigned(std::atoi(argv[2])) : 1;
    std::mt19937 rng(seed);
    const auto upTo = [&](unsigned most) { return 1 + rng() % most; };
    const auto start = std::chrono::steady_clock::now();
    size_t cases = 0, failed = 0;
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < seconds) {
        Shape shape{};
        shape.rows = rng() % 4 ? upTo(400) : upTo(30);
        shape.members = upTo(6);
        shape.teams = upTo(3);
        // As the drivers do it, all blocks but the last have the same size.
        const size_t most = divUp(shape.rows, shape.members);
        shape.blockRows = evenPart(most, rng() % 2 ? most : 12 + rng() % 60);
        shape.stepsPerBlock = upTo(7);
        shape.products = rng() % 2 ? 10000000 : 20000;
        shape.unit = rng() % 2 ? 12 : 24;
        shape.slow = rng() % 2 ? 50 : 5000;
        shape.keepers = rng() % 3 ? 0 : 30;
        ++cases;
        if (!test(shape, seed + unsigned(cases))) {
            ++failed;
            std::printf("wrong: %zu rows, %zu members, %zu teams, blocks of %zu, %zu steps, %zu products, unit %zu, "
                        "keepers %u\n",
                        shape.rows, shape.members, shape.teams, shape.blockRows, shape.stepsPerBlock, shape.products,
                        shape.unit, shape.keepers);
        }
    }
    std::printf("%zu cases, %zu wrong\n", cases, failed);
    return failed != 0;
}
