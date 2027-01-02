# Collision table checks for ExoGibbs

Use [`coverage`](pairs.py) before a statistical equilibrium solve, once
per source and collider. The input is a request mask and table metadata.
Keep this NumPy check outside the differentiated calculation. Report
unlisted and out-of-range pairs separately before filling either.

The [O I audit](uses/oxygen.md) found all three 777 nm pairs missing
from an electron table even though the model supplies fallback rates.
The [tests](test_pairs.py) also preserve an explicit zero.

Next, compare the masks with the rows used by a real table reader at
each endpoint. Track estimates separately. Assess the effect of missing
rates on a chosen observable before assigning priorities.
