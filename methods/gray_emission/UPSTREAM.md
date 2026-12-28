# Reuse gas emission across gray clouds in ExoJAX

Try the nonnegative `cloud_top=True` factorization beside
[`rtrun_emis_pureabs_ibased`](https://github.com/HajimeKawahara/exojax/blob/f034fc9024267261d75c6d11c503eafc3c9f0280/src/exojax/rt/rtransfer.py).
Expose the shared gas basis and its matching cloud weights together.
Reuse needs the same source, gas depths and rays across columns, pure
absorption and a dark lower boundary. Leave cloud physics to the caller.

Using the [six-column fixture](test_gray.py) at [9c68896](https://github.com/HajimeKawahara/exodepot/tree/9c688960f6b3c6147cecdfca2aa171ff7eec0321),
compare the product with a `vmap` of the ExoJAX solver on gas plus gray
depths. On JAX 0.10.0 CPU float64 the maximum absolute flux difference
was below 3e−16. Gradients of summed flux with respect to sources, gas
and gray depths agreed within 2e−15. Both resolved the thin slab.

In a CPU trial with 32 layers, 512 frequencies and four rays, rebuilding
both factors took longer than direct transfer for one column and less
time for 4, 16 and 64 columns. These were medians of nine synchronized
JIT calls after two warmups on one host. Before choosing an API, measure
peak memory and the crossover on larger grids and GPU, including reverse
mode. Keep the direct solver for independent columns.
