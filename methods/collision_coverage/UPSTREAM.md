# Collision table checks for ExoGibbs

Use [`coverage`](pairs.py) before a statistical equilibrium solve, once
per source and collider. The input is a request mask and table metadata.
Keep this NumPy check outside the differentiated calculation. Report
unlisted and out-of-range pairs separately before filling either.

The [O I audit](uses/oxygen.md) found all three 777 nm pairs missing
from an electron table even though the model supplies fallback rates.
The [tests](test_pairs.py) also preserve an explicit zero.

For O I, ExoGibbs could maintain a versioned electron collision dataset
alongside its [gas source decisions](https://github.com/HajimeKawahara/exogibbs/blob/f839b668bf4bc00614a13ed17f2c871f98b47e51/mceg/decisions/gas_v3.yaml).
Pin the LS table and keep J-level mappings and fallback choices separate.
Start at the tabulated temperatures. Record selections with their scope
and evidence as in the [777 nm example](uses/oxygen_selection.yaml).
The reader should enforce these conditions without a runtime MCEG import.

Next, compare the masks with the rows used by a real table reader at
each endpoint. Track estimates separately. Assess the effect of missing
rates on a chosen observable before assigning priorities.

Inspect the comparison with MCEG 0.3.2 from the exodepot root.
Changing just the recorded temperature from 5,000 K to 6,000 K in a
copy invalidated the decision basis. The original record passes with
physical accuracy still unknown.

```sh
mceg check methods/collision_coverage/uses/oxygen_selection.yaml --decision triplet_trial --root .
```
