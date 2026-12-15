"""Print the numbers reported in the paper from the saved simulation results.

Usage:  python scripts/summarize_results.py [results/parameter_grid.json]

Settings A to C are the three settings of Figure 4 and Table S2. Setting D,
the deterministic integral controller, is reported in the supplement only.
"""
import json
import sys

import numpy as np

MAIN = ["A", "B", "C"]
NAMES = {"pooled": "Pooled", "within": "Within-patient",
         "history": "History-adjusted", "iv": "Instrumental variable"}
# Analyses that leave a backdoor path open in each setting.
OPEN = {"A": ["pooled"], "B": ["pooled", "within"], "C": ["pooled", "within", "history"]}


def classes(v):
    """Counts of negative, expected sign but more than 10% off, within 10%."""
    v = np.asarray(v)
    ok = (v >= 0.9) & (v < 1.1)
    return int((v < 0).sum()), int(((v >= 0) & ~ok).sum()), int(ok.sum())


def column(rows, key):
    return np.array([r[key] for r in rows], dtype=float)


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "results/parameter_grid.json"
    with open(path) as f:
        saved = json.load(f)
    res = saved["results"]
    print(f"{path}: target redrawn with probability {saved['p_target']} per decision point\n")

    print("Estimates by setting and analysis: median (2.5th to 97.5th percentile), "
          "then datasets negative / biased / within 10%")
    for s in res:
        for key, name in NAMES.items():
            if res[s][0][key] is None:
                print(f"  {s}  {name:22s} not estimable")
                continue
            v = column(res[s], key)
            lo, hi = np.percentile(v, [2.5, 97.5])
            neg, bias, ok = classes(v)
            print(f"  {s}  {name:22s} {np.median(v):5.2f} ({lo:5.2f} to {hi:5.2f})   "
                  f"{neg:3d} / {bias:3d} / {ok:3d}")

    open_values = np.concatenate([column(res[s], k) for s in MAIN for k in OPEN[s]])
    neg, bias, ok = classes(open_values)
    n = len(open_values)
    print(f"\nAnalyses that leave a path open (settings A to C, {n} estimates): "
          f"{neg} negative ({100 * neg / n:.0f}%), {bias} biased ({100 * bias / n:.0f}%), "
          f"{ok} within 10% ({100 * ok / n:.0f}%)")

    blocked = np.concatenate([column(res[s], k) for s in MAIN for k in NAMES
                              if k != "iv" and k not in OPEN[s]])
    print(f"Analyses that block every open path: {classes(blocked)[2]} of {len(blocked)} within 10%, "
          f"largest error {np.abs(blocked - 1).max():.3f}")
    for s, k in [("A", "within"), ("A", "history"), ("B", "history")]:
        print(f"  largest error, setting {s}, {NAMES[k].lower()}: "
              f"{np.abs(column(res[s], k) - 1).max():.3f}")

    pooled = np.concatenate([column(res[s], "pooled") for s in MAIN])
    print(f"Pooled regression negative in {int((pooled < 0).sum())} of {len(pooled)} datasets; "
          f"{int((pooled < -2.5).sum())} estimates below -2.5")

    rows = [r for s in MAIN for r in res[s]]
    corr = column(rows, "corr")
    print(f"Dose-effect correlation across settings A to C: {corr.min():.2f} to {corr.max():.2f}")

    if saved["p_target"] > 0:
        iv = column(rows, "iv")
        within10 = (iv >= 0.9) & (iv < 1.1)
        print(f"\nInstrumental variable within 10% in {int(within10.sum())} of {len(iv)} datasets; "
              f"others: {', '.join(f'{x:.2f}' for x in iv[~within10])}")
        sd_T = np.array([r["params"]["sd_T"] for r in rows])
        for lo, hi in [(0.5, 1.0), (1.0, 1.5), (1.5, 2.0)]:
            m = (sd_T >= lo) & (sd_T < hi)
            a, b = np.percentile(iv[m], [2.5, 97.5])
            print(f"  SD of target draws {lo} to {hi}: {a:.2f} to {b:.2f}, "
                  f"largest error {np.abs(iv[m] - 1).max():.2f}")
        iv_pooled = column(rows, "iv_pooled")
        print(f"Ratio without removing patient means within 10% in "
              f"{classes(iv_pooled)[2]} of {len(iv_pooled)} datasets")


if __name__ == "__main__":
    main()
