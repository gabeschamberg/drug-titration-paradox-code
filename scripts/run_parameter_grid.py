"""Simulation study for the drug titration paradox paper.

Four titration settings, each simulated under many randomly drawn
parameterizations, and four estimators of the dose-effect slope applied to
every simulated dataset. The true slope is beta = 1 throughout.

Settings
  A  fixed differences in sensitivity only                    (path 1)
  B  A plus a persistent disturbance                          (paths 1, 2)
  C  B plus a titrator who acts on unrecorded information     (paths 1, 2, 3)
  D  B under a deterministic controller                       (paths 1, 2; positivity)

In every setting the effect target is redrawn independently of the patient at
a random 10% of decision points, so the instrumental-variable estimator is
available throughout.

Estimators
  pooled            least-squares slope of Y on D, all patients pooled
  within-patient    slope of Y on D with patient fixed effects
  history-adjusted  coefficient on D_n in the regression of Y_n on
                    (1, D_n, D_{n-1}, Y_{n-1}, T_n)
  instrument        Cov(T, Y) / Cov(T, D), computed from deviations of T, D and
                    Y from each patient's means, which removes the patient's
                    sensitivity from the error (the pooled ratio is also
                    consistent but less precise, and is saved as iv_pooled)

Usage:  python scripts/run_parameter_grid.py [n_parameterizations] [output.json] [p_target]

Setting p_target to 0 holds every patient's target fixed at its mean, which is
the usual situation in published reports of the paradox. The instrument is
then unavailable.
"""
import json
import sys

import numpy as np

BETA = 1.0
N_PAT = 1000      # patients per simulated dataset
N_STEP = 210      # decision points per patient
BURN = 10         # decision points discarded
P_TARGET = 0.10   # probability that the target is redrawn at a decision point
T_MEAN = 5.0
D0 = 3.0

SETTINGS = ["A", "B", "C", "D"]
ESTIMATORS = ["pooled", "within", "history", "iv"]

# Uniform ranges from which each parameterization is drawn.
RANGES = {
    "sd_S":   (0.5, 4.0),    # spread of patient sensitivity
    "sd_e":   (0.2, 1.0),    # measurement error
    "sd_T":   (0.5, 2.0),    # spread of exogenous target changes
    "k_prop": (0.2, 0.9),    # gain of the proportional policy (A to C)
    "sd_eps": (0.1, 0.6),    # dose variation unrelated to the patient (A to C)
    "rho":    (0.5, 0.95),   # persistence of the disturbance (B to D)
    "sd_nu":  (0.2, 1.0),    # innovation of the disturbance (B to D)
    "lam":    (0.1, 1.0),    # anticipation of the disturbance (C)
    "k_int":  (0.1, 1.0),    # gain of the integral controller (D)
}


def draw_parameters(setting, rng):
    p = {name: float(rng.uniform(*RANGES[name])) for name in ("sd_S", "sd_e", "sd_T")}
    if setting in "ABC":
        p["k"] = float(rng.uniform(*RANGES["k_prop"]))
        p["sd_eps"] = float(rng.uniform(*RANGES["sd_eps"]))
    else:
        p["k"] = float(rng.uniform(*RANGES["k_int"]))
        p["sd_eps"] = 0.0
    if setting in "BCD":
        p["rho"] = float(rng.uniform(*RANGES["rho"]))
        p["sd_nu"] = float(rng.uniform(*RANGES["sd_nu"]))
    else:
        p["rho"], p["sd_nu"] = 0.0, 0.0
    p["lam"] = float(rng.uniform(*RANGES["lam"])) if setting == "C" else 0.0
    return p


def simulate(setting, p, rng, p_target=P_TARGET):
    """Return arrays (patients x kept decision points) of D, Y, T, D_prev, Y_prev."""
    S = rng.normal(0.0, p["sd_S"], N_PAT)
    # stationary start for the disturbance
    if p["sd_nu"] > 0:
        U = rng.normal(0.0, p["sd_nu"] / np.sqrt(1 - p["rho"] ** 2), N_PAT)
    else:
        U = np.zeros(N_PAT)
    if p_target > 0:
        T = T_MEAN + rng.normal(0.0, p["sd_T"], N_PAT)
    else:
        T = np.full(N_PAT, T_MEAN)
    D_prev = np.full(N_PAT, D0)
    Y_prev = BETA * D_prev + S + U + rng.normal(0.0, p["sd_e"], N_PAT)

    keep = N_STEP - BURN
    out = {name: np.empty((N_PAT, keep)) for name in ("D", "Y", "T", "Dp", "Yp")}
    for n in range(N_STEP):
        if p["sd_nu"] > 0:
            U = p["rho"] * U + rng.normal(0.0, p["sd_nu"], N_PAT)
        redraw = rng.random(N_PAT) < p_target
        T = np.where(redraw, T_MEAN + rng.normal(0.0, p["sd_T"], N_PAT), T)
        if setting == "D":      # integral controller, deterministic unless sd_eps > 0
            eps = rng.normal(0.0, p["sd_eps"], N_PAT) if p["sd_eps"] > 0 else 0.0
            D = D_prev + p["k"] * (T - Y_prev) + eps
        else:                   # proportional policy with patient-unrelated variation
            eps = rng.normal(0.0, p["sd_eps"], N_PAT)
            D = D0 + p["k"] * (T - Y_prev) + eps - p["lam"] * U
        Y = BETA * D + S + U + rng.normal(0.0, p["sd_e"], N_PAT)
        if n >= BURN:
            j = n - BURN
            out["D"][:, j], out["Y"][:, j], out["T"][:, j] = D, Y, T
            out["Dp"][:, j], out["Yp"][:, j] = D_prev, Y_prev
        D_prev, Y_prev = D, Y
    return out


def estimate(sim):
    D, Y, T = sim["D"], sim["Y"], sim["T"]
    d, y, t = D.ravel(), Y.ravel(), T.ravel()
    res = {}
    cov = np.cov(d, y)
    res["pooled"] = cov[0, 1] / cov[0, 0]
    res["corr"] = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1])
    Dw = D - D.mean(axis=1, keepdims=True)
    Yw = Y - Y.mean(axis=1, keepdims=True)
    res["within"] = float((Dw * Yw).sum() / (Dw * Dw).sum())
    cols = [np.ones_like(d), d, sim["Dp"].ravel(), sim["Yp"].ravel()]
    fixed_target = t.std() == 0
    if not fixed_target:
        cols.append(t)
    X = np.column_stack(cols)
    # the dose must keep variation that the other regressors do not explain
    others = np.delete(X, 1, axis=1)
    resid = d - others @ np.linalg.lstsq(others, d, rcond=None)[0]
    if resid.std() < 1e-8 * d.std():
        res["history"] = None           # positivity violated: not estimable
    else:
        res["history"] = float(np.linalg.lstsq(X, y, rcond=None)[0][1])
    if fixed_target:
        res["iv"] = res["iv_pooled"] = None
    else:
        Tw = T - T.mean(axis=1, keepdims=True)
        res["iv"] = float((Tw * Yw).sum() / (Tw * Dw).sum())
        res["iv_pooled"] = float(np.cov(t, y)[0, 1] / np.cov(t, d)[0, 1])
    res["rmsd"] = float(np.sqrt(np.mean((Y - T) ** 2)))
    return {k: (None if v is None else float(v)) for k, v in res.items()}


def main():
    n_par = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    path = sys.argv[2] if len(sys.argv) > 2 else "results/parameter_grid.json"
    p_target = float(sys.argv[3]) if len(sys.argv) > 3 else P_TARGET
    results = {}
    for s_idx, setting in enumerate(SETTINGS):
        rng = np.random.default_rng(20261213 + s_idx)
        rows = []
        for _ in range(n_par):
            p = draw_parameters(setting, rng)
            est = estimate(simulate(setting, p, rng, p_target))
            rows.append({"params": p, **est})
        results[setting] = rows
    with open(path, "w") as f:
        json.dump({"beta": BETA, "n_patients": N_PAT, "n_decisions": N_STEP - BURN,
                   "p_target": p_target, "ranges": RANGES, "results": results}, f)
    print("wrote", path)


if __name__ == "__main__":
    main()
