# Todo's  

- [ ] create a initial extension setup for `gemm`, `gemv`, `syrk`
- [ ] Use [Fast-MMM-on-CPU](https://siboehm.com/articles/22/Fast-MMM-on-CPU) or
[mmul](https://coffeebeforearch.github.io/2020/06/23/mmul.html) to implement
basic and generic matmul.
- [ ] write a script to call kernels as extensions, call them through the
daphneDSL, and test them for correctness (we could be using plain daphneDSL or
call daphne through python for that; perhaps using python for asserts could be
good)

I think it makes sense to specify our initial kernel implementations as
extensions [^1]. This would mean that we compile them seperately from the
daphne runtime as a shared library; they are linked at runtime only when we
need them.

NOTE: 

- currently I put the path under `$DAPHNE_ROOT/scripts/wise25_kernel_lde` but
we can easily change that 
- At `$DAPHNE_ROOT/src/runtime/local/kernels/experimental/gemv/` we can find an
example of how a kernel extension can be written
- AFAIK our advisor told us that we should aim to support `gemm`, `gemv` and
`syrk`; meaning each of these should have their own implementation for
efficiency 

[^1]: https://daphne-eu.github.io/daphne/Extensions/
