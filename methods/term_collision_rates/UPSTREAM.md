# Optional LS splitting in ExoGibbs

Offer [`split_excitation`](rates.py) for ordered, noninterleaved terms.
Each initial sublevel gets the same total. Use destination degeneracies
for the split and [reverse](../thermal_reverse/) each pair at its own
energy gap. Internal transitions need separate input.

The [O I check](../collision_coverage/uses/oxygen.md) recovers the input
totals and LTE limit. Splitting excitation coefficients and splitting
effective collision strengths give different rates at finite level
separation. Keep the split opt-in. Distinguish a fallback from a table
entry, including a reported zero. Version any change of source and keep
the original choice reproducible.

Next, compare with independently resolved J rates and test the driven
populations. Recheck term totals if only part of a block is replaced.
