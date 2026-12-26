// Hardware events of the kernel alone, without the setup around it, for one case.
//
//   PIN=11 ./run.sh counters f64 NN 64x3000x3000 [calls]
//
// One event per run, since the counters would be multiplexed otherwise. The codes
// are those of Skylake-SP. GEMM_EVENTS="name=hex code,..." counts others.

#include <asm/unistd.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <linux/perf_event.h>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <sys/ioctl.h>
#include <unistd.h>
#include <vector>

#include "core/gemm_core.hpp"

namespace {

struct Event {
    const char *name;
    uint64_t code; // event | umask << 8 | cmask << 24
};
constexpr Event EVENTS[] = {
    {"cycles", 0x3C},
    {"instructions", 0xC0},
    {"uops on port 0", 0x01A1},
    {"uops on port 5", 0x20A1},
    {"uops from the uop cache", 0x0879},
    {"uops from the legacy decoder", 0x0479},
    {"slots the front end left empty", 0x019C},
    {"stalls, no uop executed", 0x040004A3},
    {"  while a load misses L1", 0x0C000CA3},
    {"  while a load misses L2", 0x050005A3},
    {"  while a load misses L3", 0x060006A3},
    {"cycles with all fill buffers in use", 0x0248},
    {"cycles stalled by a full store buffer", 0x08A2},
    {"cycles stalled by a full scheduler", 0x01A2},
    {"loads that hit L1", 0x01D1},
    {"loads that hit a fill buffer", 0x40D1},
    {"loads that hit L2", 0x02D1},
    {"loads that hit L3", 0x04D1},
    {"loads that miss L3", 0x20D1},
    {"loads across two lines", 0x41D0},
    {"loads blocked by 4K aliasing", 0x0107},
    {"lines into L1", 0x0151},
    {"lines into L2", 0x1FF1},
    {"lines out of L2, modified", 0x02F2},
    {"lines out of L2, never used", 0x04F2},
    {"prefetches that miss L2", 0x3824},
    {"data reads that leave L2", 0x08B0},
    {"loads that miss the L1 TLB", 0x2008},
    {"cycles with a page walk for loads", 0x01001008},
};

template <typename T> int run(const std::string &trans, size_t M, size_t N, size_t K, int calls) {
    std::unique_ptr<T[]> a(new T[M * K]), b(new T[K * N]), c(new T[M * N]);
    std::mt19937_64 rng(1);
    for (size_t i = 0; i < M * K; ++i)
        a[i] = std::is_floating_point_v<T> ? T(rng() % 101) : T(rng());
    for (size_t i = 0; i < K * N; ++i)
        b[i] = std::is_floating_point_v<T> ? T(rng() % 101) : T(rng());
    std::memset(static_cast<void *>(c.get()), 0, M * N * sizeof(T));
    const bool ta = trans[0] == 'T', tb = trans[1] == 'T';
    const gemm_tuned::Problem<T> problem{M, N, K, a.get(), ta ? M : K, ta, b.get(), tb ? K : N, tb, c.get(), N};
    omp_set_num_threads(1);
    gemm_tuned::run(problem);
    const double products = double(M) * N * K * calls;
    std::printf("%-40s%14s%16s\n", "", "per 1000", "per line of");
    std::printf("%-40s%14s%16s\n", "", "products", "A and B");
    double cycles = 0;
    std::vector<Event> events(std::begin(EVENTS), std::end(EVENTS));
    std::vector<std::string> names;
    if (const char *list = std::getenv("GEMM_EVENTS")) {
        events.resize(1);
        names.reserve(100);
        std::stringstream in(list);
        for (std::string item; std::getline(in, item, ',');) {
            names.push_back(item.substr(0, item.find('=')));
            events.push_back({names.back().c_str(), std::stoull(item.substr(item.find('=') + 1), nullptr, 16)});
        }
    }
    for (const Event &event : events) {
        perf_event_attr attr{};
        attr.type = PERF_TYPE_RAW;
        attr.size = sizeof attr;
        attr.config = event.code;
        attr.disabled = 1;
        attr.exclude_kernel = 1;
        const int fd = static_cast<int>(syscall(__NR_perf_event_open, &attr, 0, -1, -1, 0));
        ioctl(fd, PERF_EVENT_IOC_ENABLE, 0);
        for (int i = 0; i < calls; ++i)
            gemm_tuned::run(problem);
        ioctl(fd, PERF_EVENT_IOC_DISABLE, 0);
        uint64_t count = 0;
        if (read(fd, &count, sizeof count) != sizeof count)
            return 1;
        close(fd);
        const double lines = (double(M) * K + double(K) * N) * sizeof(T) / 64 * calls;
        std::printf("%-40s%14.3f%16.3f\n", event.name, count / products * 1000, count / lines);
        if (&event == events.data())
            cycles = double(count);
    }
    std::printf("%.2f products per cycle\n", products / cycles);
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    size_t M, N, K;
    if (argc < 4 || std::sscanf(argv[3], "%zux%zux%zu", &M, &N, &K) != 3)
        return 1;
    const std::string type = argv[1], trans = argv[2];
    const int calls = argc > 4 ? std::atoi(argv[4]) : int(1 + 2e9 / (double(M) * N * K));
    if (type == "f32")
        return run<float>(trans, M, N, K, calls);
    if (type == "f64")
        return run<double>(trans, M, N, K, calls);
    if (type == "i8")
        return run<int8_t>(trans, M, N, K, calls);
    if (type == "i32")
        return run<int32_t>(trans, M, N, K, calls);
    if (type == "i64")
        return run<int64_t>(trans, M, N, K, calls);
    return 1;
}
