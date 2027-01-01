# Distillation of gray cloud emission

[ExoJAX PR #863](https://github.com/HajimeKawahara/exojax/pull/863) merged
the nonnegative `cloud_top=True` factorization in
[`exojax.rt.gray`](https://github.com/HajimeKawahara/exojax/blob/a285542ec89aeccf37e393c2f62b35262500869c/src/exojax/rt/gray.py) alongside
[`rtrun_emis_pureabs_ibased`](https://github.com/HajimeKawahara/exojax/blob/f034fc9024267261d75c6d11c503eafc3c9f0280/src/exojax/rt/rtransfer.py).
Use `cloud_weights(gray, mu) @ emission_basis(gas, source, mu, w)`.
The merged basis takes gas depths first. The source-jump variant stays here.
Reuse needs the same source, gas depths and rays across columns, pure
absorption and a dark lower boundary. Leave cloud physics to the caller.

Using the [six-column fixture](../test_gray.py) at [9c68896](https://github.com/HajimeKawahara/exodepot/tree/9c688960f6b3c6147cecdfca2aa171ff7eec0321),
compare the product with a `vmap` of the ExoJAX solver on gas plus gray
depths. On JAX 0.10.0 CPU float64 the maximum absolute flux difference
was below 3e−16. Gradients of summed flux with respect to sources, gas
and gray depths agreed within 2e−15. Both resolved the thin slab.

In a CPU trial with 32 layers, 512 frequencies and four rays, rebuilding
both factors took longer than direct transfer for one column and less
time for 4, 16 and 64 columns. These were medians of nine synchronized
JIT calls after two warmups on one host.

## Transfer check

On the same six columns, the proposed functions reproduced the
[original nonnegative product](https://github.com/HajimeKawahara/exodepot/blob/0d9d9a3eeb49c56fbc55f86c9c033b0b33c9286d/methods/gray_emission/gray.py)
exactly on CPU with JAX 0.10.0 in float64. The maximum absolute difference
from the bottom-up recurrence was below 4e−16. Gradients of summed flux
agreed with direct transfer within 3e−15. The [upstream tests](https://github.com/HajimeKawahara/exojax/blob/180fb66e74163cf6dac3b3417e20d1c8be265d8a/tests/unittests/rt/test_gray.py)
also check a nonuniform flux weighting and thin slabs in both precisions.

At 32 layers, 2048 wavenumbers and four rays, peak process RSS including
JIT compilation was 997 MiB for direct transfer with gradients and 338 MiB
for both factors with gradients at 64 columns. At one column it was 303
and 319 MiB respectively. Each run used a fresh Linux process on eight
Xeon w3-2435 cores. Check the crossover and device memory on GPU before
considering automatic selection.

## Merge check

At [d223d65](https://github.com/HajimeKawahara/exodepot/tree/d223d65045dfaa3f39aa5f35bd44ab045ba8e1d2)
with JAX 0.10.0 on CPU in float64, the merged product and the local
cloud-top form agreed within 2e−16 in flux and 2e−15 in summed-flux
gradients for sources, gas and clouds on the six columns. The merged
thin slab recovered 0, 2e−20 and 4e−20. Both local tests passed.
