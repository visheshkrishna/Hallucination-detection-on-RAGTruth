"""Step 4: is the difference between two models real, or luck?

Bootstrap: redraw the test set 1,000 times and measure the gap between the two
models each time. Answers written about the same source are related, so we
redraw whole sources, not single answers. If the middle 95% of the gaps
includes zero, the result is not conclusive.

Run:  python step4_is_it_real.py response_only with_context
"""
import sys
import numpy as np, pandas as pd
from sklearn.metrics import f1_score
from step2_word_models import within_task

a, b = sys.argv[1:3]
p = pd.read_csv("results/predictions.csv")
truth, pa, pb, task = (p[c].to_numpy() for c in ["truth", a, b, "task"])
sources = [np.array(g) for g in p.groupby("source_id").indices.values()]
measures = {
    "macro_f1": lambda y, i: f1_score(truth[i], y[i], average="macro"),
    "within_task": lambda y, i: within_task(truth[i], y[i], task[i]),
}
rng, everything = np.random.default_rng(0), np.arange(len(p))
draws = [np.concatenate([sources[j] for j in rng.integers(0, len(sources), len(sources))])
         for _ in range(1000)]
print(f"{b} minus {a}")
for name, f in measures.items():
    low, high = np.percentile([f(pb, i) - f(pa, i) for i in draws], [2.5, 97.5])
    print(f"  {name:12s} {f(pb, everything) - f(pa, everything):+.3f}   95% range {low:+.3f} to {high:+.3f}  ",
          "not conclusive" if low <= 0 <= high else "conclusive at the 95% level")
