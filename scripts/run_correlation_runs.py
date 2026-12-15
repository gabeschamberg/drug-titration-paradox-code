"""Dose-effect correlation against control performance.

Fixed configurations with a fixed target of 5, 200 patients, 60 decision
points (first 10 discarded), 100 simulated trials each. Reports the median
and 2.5th-97.5th percentiles of the dose-effect correlation and the median
root-mean-square deviation of the effect from its target.
"""
import numpy as np

BETA, T, D0 = 1.0, 5.0, 3.0
N_PAT, N_STEP, BURN, N_TRIAL = 200, 60, 10, 100


def run(policy, k, sd_S, sd_e, rho=0.0, sd_nu=0.0, sd_eps=0.0, sd_T=0.0, seed=0,
        first=None):
    """first=m keeps the first m decision points instead of the steady state."""
    rng = np.random.default_rng(seed)
    corr, rmsd = [], []
    for _ in range(N_TRIAL):
        S = rng.normal(0, sd_S, N_PAT)
        U = np.zeros(N_PAT)
        Ti = T + rng.normal(0, sd_T, N_PAT) if sd_T > 0 else np.full(N_PAT, T)
        Dp = np.full(N_PAT, D0)
        Yp = BETA * Dp + S + rng.normal(0, sd_e, N_PAT)
        Ds, Ys = [], []
        for n in range(N_STEP):
            if sd_nu > 0:
                U = rho * U + rng.normal(0, sd_nu, N_PAT)
            if policy == "integral":
                D = Dp + k * (Ti - Yp)
            else:
                D = D0 + k * (Ti - Yp) + rng.normal(0, sd_eps, N_PAT)
            Y = BETA * D + S + U + rng.normal(0, sd_e, N_PAT)
            if (first is None and n >= BURN) or (first is not None and n < first):
                Ds.append(D); Ys.append(Y)
            Dp, Yp = D, Y
        D, Y = np.array(Ds).T, np.array(Ys).T
        corr.append(np.corrcoef(D.ravel(), Y.ravel())[0, 1])
        rmsd.append(np.sqrt(np.mean((Y - Ti[:, None]) ** 2)))
    q = np.percentile(corr, [2.5, 50, 97.5])
    return q[1], q[0], q[2], float(np.median(rmsd))


if __name__ == "__main__":
    fmt = "{:58s} r = {:5.2f} ({:5.2f} to {:5.2f})   deviation = {:.3f}"
    for sd_S in (0.5, 1, 2, 4):
        print(fmt.format(f"proportional k=0.5, SD of S = {sd_S}",
                         *run("proportional", 0.5, sd_S, 0.5, sd_eps=0.3, seed=1)))
    print(fmt.format("near-perfect integral control (k=0.9, SD of e 0.01)",
                     *run("integral", 0.9, 2, 0.01, seed=2)))
    print(fmt.format("gradual integral control with disturbance (k=0.3)",
                     *run("integral", 0.3, 2, 0.5, rho=0.9, sd_nu=0.5, seed=3)))
    print(fmt.format("over-correcting integral control (k=1.5), first 11",
                     *run("integral", 1.5, 2, 0.5, seed=5, first=11)))
    print(fmt.format("over-correcting integral control (k=1.5), steady state",
                     *run("integral", 1.5, 2, 0.5, seed=5)))
    print(fmt.format("proportional k=0.5, targets differ between patients",
                     *run("proportional", 0.5, 2, 0.5, sd_eps=0.3, sd_T=2.5, seed=4)))
