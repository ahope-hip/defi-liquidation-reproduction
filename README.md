# Debt thresholds and collateral addition

This repository reproduces the numerical results and five English figures for the manuscript *Debt thresholds and the value of collateral addition in cash-constrained DeFi lending*.

The calculations use the model equations and parameters in the manuscript. The included arrays are generated from those equations. The analysis runs locally using the supplied inputs.

## Reproduce the results

Use CPython 3.12. Run the following commands from the repository root on macOS or Linux.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r reproduction/requirements.txt
python -B reproduction/code/reproduce.py --skip-latex
```

The command regenerates the datasets in `reproduction/data/`, checks the reference values and price-band conditions, and writes the five vector PDFs to `figures/`.

## Files

| File | Role |
| --- | --- |
| `reproduction/parameters.json` | Protocol parameters, numerical settings, and the representative account. |
| `reproduction/code/model.py` | Scalar calculations for expected costs, policy value bounds, thresholds, and the price-band extension. |
| `reproduction/code/generate_data.py` | Generates the numerical result table and the arrays used by the five figures. |
| `reproduction/code/verify.py` | Checks numerical results, plotted curves and grids, and the G1–G4 price-band conditions. |
| `reproduction/code/plot_figures.py` | Draws the five English figures from the generated arrays. |
| `reproduction/code/reproduce.py` | Runs generation, verification, and drawing in order. Use the `--skip-latex` mode for this repository. |
| `reproduction/data/` | Frozen figure arrays, numerical results, and reference values for verification. |

To check the supplied research files on macOS before regenerating them, run `shasum -a 256 -c SHA256SUMS.txt` from the repository root.
