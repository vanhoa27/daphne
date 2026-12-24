#!/usr/bin/env python3
"""Times variants of the inner loop of the Winograd kernel, which differ in the
tile and in when things are loaded and accumulated.

  ./winograd_loops.py [q|d] [inner indices] [KiB of packed B]     default: q 240 512

"early 1" broadcasts A one row before its use and reloads B right after its last
use, "delay 1" adds a product to its sum one group late. "now" is the loop from
before that. Each variant is timed in 1200 short windows, spread over the whole
run: the plain int64 loop has two speeds and stays at one of them for 10 to 100
ms, so the best time says little about the usual one. PIN selects the core.

What the two speeds are not, checked with the counters of counters.cpp: cache
misses, the clock, instruction supply, branch prediction, other cores. In the slow
one, port 5 gets 7% more of the work than port 0, which then idles.
"""
import io, math, os, subprocess, sys
from contextlib import redirect_stdout

def body(mr, nv, early, reload_b, el='q', delay=0):
    sz=8 if el=='q' else 4
    n=mr*nv; acc=lambda i,v:f'%%zmm{i*nv+v}'; od=lambda v:f'%%zmm{n+v}'; ev=lambda v:f'%%zmm{n+nv+v}'
    first=n+2*nv; pairs=early+1; X=lambda i:f'%%zmm{first+2*(i%pairs)}'; Y=lambda i:f'%%zmm{first+2*(i%pairs)+1}'
    t=f'%%zmm{first+2*pairs}'; P=lambda g:f'%%zmm{first+2*pairs+1+g%(delay+1)}'
    assert first+2*pairs+2+delay<=32
    lcm=lambda a,b:a*b//math.gcd(a,b)
    unroll=lcm(lcm(mr,pairs)//mr, lcm(n,delay+1)//n)
    base=['%[a]','%[a3]','%[a6]']
    def addr(i,off):
        b,k=divmod(i,3); return f'{off}({base[b]})' if k==0 else f'{off}({base[b]},%[r],{k})'
    L=[]; pre=[]; post=[]
    def bc(i,it,out): out+= [f'vpbroadcast{el} {addr(i,it*2*sz)}, {X(it*mr+i)}', f'vpbroadcast{el} {addr(i,it*2*sz+sz)}, {Y(it*mr+i)}']
    def lb(v,it,out): out+= [f'vmovdqu64 {it*2*nv*64+v*64}(%[b]), {ev(v)}', f'vmovdqu64 {it*2*nv*64+(nv+v)*64}(%[b]), {od(v)}']
    if reload_b: [lb(v,0,pre) for v in range(nv)]
    for e in range(early): bc(e%mr, e//mr, pre)
    # products still waiting before the first round belong to nobody: zero
    for d in range(delay): pre.append(f'vpxord {P(-1-d)}, {P(-1-d)}, {P(-1-d)}')
    def accumulate(g,out): i,v=divmod(g%n,nv); out.append(f'vpadd{el} {P(g)}, {acc(i,v)}, {acc(i,v)}')
    for it in range(unroll):
        if not reload_b: [lb(v,it,L) for v in range(nv)]
        L += [f'mov {8*it*2}(%[h]), %[p]','prefetcht1 (%[p])',f'mov {8*it*2+8}(%[h]), %[p]','prefetcht1 (%[p])']
        for i in range(mr):
            g=it*mr+i; tgt=g+early; bc(tgt%mr, tgt//mr, L)
            for v in range(nv):
                x,y=X(g),Y(g); k=g*nv+v
                # the register of this product still holds the one from delay+1 groups ago, which is accumulated by now
                L += [f'vpadd{el} {x}, {od(v)}, {P(k)}', f'vpadd{el} {y}, {ev(v)}, {t}']
                if reload_b and i==mr-1: lb(v,it+1,L)
                L.append(f'vpmull{el} {t}, {P(k)}, {P(k)}')
                accumulate(k-delay,L)
    total=unroll*n
    for d in range(delay): accumulate(total-delay+d,post)
    L += [f'add ${unroll*2*sz}, {b}' for b in base[:(mr+2)//3]] + [f'add ${unroll*2*nv*64}, %[b]', f'add ${16*unroll}, %[h]', 'dec %[n]', 'jnz 1b']
    return pre, L, post, unroll
def fn(name,mr,nv,early,rb,el,delay):
    pre,L,post,u=body(mr,nv,early,rb,el,delay); q=lambda ls:'\n'.join(f'"{l}\\n\\t"' for l in ls); n=mr*nv
    zero=''.join(f'"vpxord %%zmm{r},%%zmm{r},%%zmm{r}\\n\\t"' for r in range(n)); store=''.join(f'"vpaddq {r*64}(%[c]), %%zmm{r}, %%zmm{r}\\n\\tvmovdqu64 %%zmm{r}, {r*64}(%[c])\\n\\t"' for r in range(n))
    return f'''__attribute__((noinline,aligned(64))) static void {name}(size_t n, const char *a, size_t r, const char *b, const char *const *h, char *c) {{ n /= {u}; const char *a3 = a + 3 * r, *a6 = a + 6 * r; const char *p;
 asm volatile({zero} {q(pre)} ".p2align 6\\n1:\\n\\t" {q(L+post)} {store} : [n]"+r"(n),[a]"+r"(a),[a3]"+r"(a3),[a6]"+r"(a6),[b]"+r"(b),[h]"+r"(h),[p]"=&r"(p) : [r]"r"(r),[c]"r"(c) : "memory","cc",{', '.join(f'"zmm{r}"' for r in range(32))}); }}'''

el = sys.argv[1] if len(sys.argv) > 1 else "q"
V = [("5x4 now", 5, 4, 0, 0, 0)]
for mr, nv in ((4, 4), (6, 3), (5, 3), (7, 2), (8, 2)):
    for early in (1, 2, 3):
        for delay in range(0, 5):
            if mr * nv + 2 * nv + 2 * (early + 1) + 2 + delay <= 32:
                V.append((f"{mr}x{nv} early {early} delay {delay}", mr, nv, early, 1, delay))
source = io.StringIO()
with redirect_stdout(source):
    print('#include <algorithm>\n#include <asm/unistd.h>\n#include <cstdint>\n#include <cstdio>\n#include <cstdlib>\n#include <linux/perf_event.h>\n#include <sys/ioctl.h>\n#include <unistd.h>\n#include <vector>\n')
    for k,(nm,mr,nv,e,rb,d) in enumerate(V): print(fn(f'k{k}',mr,nv,e,rb,el,d))
    print('struct { const char *name; void (*f)(size_t,const char*,size_t,const char*,const char*const*,char*); int tile; int nv; int unroll; } T[]={'+','.join(f'{{"{nm}",k{k},{mr*nv},{nv},{body(mr,nv,e,rb,el,d)[3]}}}' for k,(nm,mr,nv,e,rb,d) in enumerate(V))+'};')
    W=8 if el=='q' else 16
    print('''
static int open_raw(uint64_t code, int group, uint32_t type = PERF_TYPE_RAW) { perf_event_attr a{}; a.type = type; a.size = sizeof a; a.config = code; a.read_format = PERF_FORMAT_GROUP; a.disabled = group < 0; a.exclude_kernel = 1; return (int)syscall(__NR_perf_event_open, &a, 0, -1, group, 0); }
int main(int argc, char **argv) {
    const size_t kc = argc > 1 ? atoi(argv[1]) : 60, blockB = argc > 2 ? atoi(argv[2]) << 10 : 0; // B: that many KiB, else one panel
    char *mem = (char *)aligned_alloc(2 << 20, 8 << 20); for (size_t i = 0; i < (8 << 20); ++i) mem[i] = rand();
    char *a = mem, *b = mem + (1 << 20), *c = mem + (512 << 10); std::vector<const char *> h(kc + 80, a);
    const int lead = open_raw(PERF_COUNT_HW_CPU_CYCLES, -1, PERF_TYPE_HARDWARE); open_raw(0x01A1, lead); open_raw(0x20A1, lead); ioctl(lead, PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP);
    const size_t nt = sizeof(T) / sizeof(T[0]); std::vector<std::vector<double>> r(nt); std::vector<double> s0(nt), s5(nt), pr(nt); const size_t row = (kc * '''+str(64//W)+''' + 64) / 64 * 64 + 64;
    for (int w = 0; w < 1200; ++w) for (size_t k = 0; k < nt; ++k) { const size_t kc = argc > 1 ? atoi(argv[1]) / (2 * T[k].unroll) * (2 * T[k].unroll) : 60; const size_t panel = kc * T[k].nv * 64, panels = std::max<size_t>(1, blockB / panel); const int calls = std::max<int>(panels, 20000 / (kc * T[k].tile) + 1);
        for (int i = 0; i < (blockB ? int(panels) : 1); ++i) T[k].f(kc / 2, a, row, b + i * panel, h.data(), c);
        uint64_t x[4], y[4]; if (read(lead, x, 32) < 0) return 1; for (int i = 0; i < calls; ++i) T[k].f(kc / 2, a, row, b + i % panels * panel, h.data(), c); if (read(lead, y, 32) < 0) return 1;
        const double p = double(calls) * kc * T[k].tile * '''+str(W)+'''; r[k].push_back(p / (y[1] - x[1])); pr[k] += p; s0[k] += y[2] - x[2]; s5[k] += y[3] - x[3]; }
    printf("%-26s%8s%8s%8s%8s%9s%9s\\n", "", "10%", "median", "90%", "mean", "p0", "p5");
    for (size_t k = 0; k < nt; ++k) { double inv = 0; for (double x : r[k]) inv += 1 / x; std::sort(r[k].begin(), r[k].end()); const size_t n = r[k].size(); printf("%-26s%8.2f%8.2f%8.2f%8.2f%9.2f%9.2f\\n", T[k].name, r[k][n / 10], r[k][n / 2], r[k][n * 9 / 10], n / inv, s0[k] / pr[k] * 1000, s5[k] / pr[k] * 1000); }
}''')

out = os.environ.get("GEMM_EXPLORE_OUT", f"/tmp/gemm-explore-{os.environ['USER']}")
os.makedirs(out, exist_ok=True)
with open(f"{out}/winograd_loops.cpp", "w") as f:
    f.write(source.getvalue())
subprocess.run(["g++", "-O2", "-w", "-mavx512f", "-mavx512dq", "-mavx512bw", "-o", f"{out}/winograd_loops", f"{out}/winograd_loops.cpp"], check=True)
subprocess.run(["taskset", "-c", os.environ.get("PIN", "11"), f"{out}/winograd_loops", *(sys.argv[2:] or ["240", "512"])], check=True)
