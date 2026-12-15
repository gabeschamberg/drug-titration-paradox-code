"""Separate the two differences between settings B and D.

Setting D differs from setting B in the policy (integral instead of
proportional) and in having no dose variation unrelated to the patient. Two
sets of 100 parameterizations change one of these at a time:

  1. the proportional policy of setting B with that variation removed
     (deterministic, not integral);
  2. the integral controller of setting D with that variation added
     (integral, not deterministic).

Usage:  python scripts/run_determinism_check.py
"""
import numpy as np

import run_parameter_grid as g

N_PAR = 100


def classify(v):
    return "negative" if v < 0 else ("within 10%" if 0.9 <= v < 1.1 else "biased")


def summarize(title, rows):
    print(title)
    for name in g.ESTIMATORS:
        values = [r[name] for r in rows]
        if values[0] is None:
            print(f"  {name:8s} not estimable")
            continue
        groups = [classify(v) for v in values]
        print(f"  {name:8s} median {np.median(values):5.2f}   "
              f"negative {groups.count('negative'):3d}   biased {groups.count('biased'):3d}   "
              f"within 10% {groups.count('within 10%'):3d}")


def main():
    rng = np.random.default_rng(777)
    rows = []
    for _ in range(N_PAR):
        p = g.draw_parameters("B", rng)
        p["sd_eps"] = 0.0
        rows.append(g.estimate(g.simulate("B", p, rng)))
    summarize("Proportional policy of setting B, deterministic", rows)

    rng = np.random.default_rng(888)
    rows = []
    for _ in range(N_PAR):
        p = g.draw_parameters("D", rng)
        p["sd_eps"] = float(rng.uniform(*g.RANGES["sd_eps"]))
        rows.append(g.estimate(g.simulate("D", p, rng)))
    summarize("Integral controller of setting D, with dose variation", rows)


if __name__ == "__main__":
    main()
