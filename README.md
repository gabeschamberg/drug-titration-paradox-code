# When can titration data identify the dose–response relationship?

Simulation code for *When can titration data identify the dose–response relationship? A causal account of the drug titration paradox* (Schamberg and Varghese, in preparation).

The simulations use a linear dose–effect model with a true slope of 1 and ask which analyses of titration data recover it. No clinical data are used.

## Setup

The scripts need Python 3.10 or later and NumPy.

```bash
conda env create -f environment.yml
conda activate dtp-sim
```

`pip install numpy` in any recent Python environment works as well.

## Reproduce the results

Run the commands from the top of the repository. Each takes under a minute.

```bash
python scripts/run_parameter_grid.py                                                  # writes results/parameter_grid.json
python scripts/run_parameter_grid.py 200 results/parameter_grid_fixed_target.json 0   # the same with every target fixed
python scripts/summarize_results.py                                                   # prints the numbers in the paper
python scripts/summarize_results.py results/parameter_grid_fixed_target.json
python scripts/run_correlation_runs.py
python scripts/run_determinism_check.py
```

The two files in `results/` are the output of the first two commands, so the summaries can be printed without rerunning the simulations. Seeds are fixed. The saved results were generated with NumPy 2.5 on Python 3.13.

## What each script gives

| Script | Output | Where it appears in the paper |
| --- | --- | --- |
| `run_parameter_grid.py` | `results/parameter_grid.json`: four estimates of the slope for each of 200 random parameterizations per setting | Figure 4 and Table S2 (settings A to C); the deterministic integral controller in the supplement (setting D) |
| `run_parameter_grid.py 200 <file> 0` | `results/parameter_grid_fixed_target.json` | The fixed-target results in the supplement |
| `summarize_results.py` | Printed medians, percentiles and counts from a results file | Every number quoted from the two files above |
| `run_correlation_runs.py` | Printed dose–effect correlations and deviations from target | "Dose–effect correlation and control performance" in the supplement |
| `run_determinism_check.py` | Printed estimates under two further policies | The deterministic proportional policy in the supplement. The second block, an integral controller with added dose variation, is a check that the paper does not report |

## Settings

| Setting | What it adds | Confounding paths |
| --- | --- | --- |
| A | Fixed differences in sensitivity between patients | 1 |
| B | A persistent disturbance | 1 and 2 |
| C | A titrator who acts on information that is not recorded | 1, 2 and 3 |
| D | Setting B under a deterministic integral controller | 1 and 2, with positivity violated |

In every setting the effect target is redrawn independently of the patient at a random 10% of decision points, which is what makes the instrumental-variable estimate available. Parameter ranges are at the top of `run_parameter_grid.py` and in Table S1 of the paper.

## License

MIT. See `LICENSE`.
