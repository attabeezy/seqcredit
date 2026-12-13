# seqcredit: recovery study

Code, results and paper for "Do credit models and explanations recover known risk signal in simulated
mobile-money data?", built on the frozen `seqcredit-default-v2` generator in `src/scripts/experiment_v2.py`.

All records are simulated alternative mobile-money transaction data, not observed or anonymized customer data.
Every number and figure in `results/REPORT.md` is produced by the scripts in `seqcredit/`.

## Layout

```text
seqcredit/              analysis scripts s01-s07, common.py, models.py
results/                REPORT.md, tables, metrics, attributions, figures, runs notebook
paper/                  LaTeX source, bibliography, generated tables and figures, paper.pdf
src/scripts/            frozen generator: experiment_v2.py, contract_checks.py (imported unchanged)
src/configs/            experiment_design.json (contract), accepted_dataset.json (acceptance record)
docs/calibration/       category_mapping.json, ledger.json (frozen calibration inputs)
data/                   yara_telecel_dump.csv.gz (accepted dataset, kept local, not in Git)
```

## Run

```
uv sync                                   # or: pip install -r requirements.txt (Python 3.13)
uv run python seqcredit/s01_reproduce.py       # rebuild z and amounts from the seeded streams; exact-match check
uv run python seqcredit/s02_ceilings.py        # oracle and observable Bayes ceilings, posterior checks
uv run python seqcredit/s03_models.py static   # logistic + LightGBM, base and augmented features, controls
uv run python seqcredit/s03_models.py seeds    # GRU seeds 0-4 (~8 min each on 2 CPU cores)
uv run python seqcredit/s03_models.py controls # GRU balanced, order-shuffled and permuted-label controls
uv run python seqcredit/s04_explain.py static  # coefficients, permutation importance, TreeSHAP
uv run python seqcredit/s04_explain.py gru     # integrated gradients and channel ablation, GRU seeds 0-4
uv run python seqcredit/s05_grid.py static     # 11 regenerated settings: ceilings, logistic, LightGBM
uv run python seqcredit/s05_grid.py gru        # GRU at risk_beta 0.5 and 1.5
uv run python seqcredit/s06_bootstrap.py main  # paired bootstrap, 1,000 draws -> metrics_main.csv
uv run python seqcredit/s06_bootstrap.py grid  # -> metrics_grid.csv
uv run python seqcredit/s07_figures.py         # fig1-3
```

Outputs go to `results/` and intermediate arrays, predictions and fitted models to `.cache/`. Override with
`SEQCREDIT_OUT`, `SEQCREDIT_CACHE` and `SEQCREDIT_REPO` (the folder holding `src/` and `data/`).
Run steps one at a time: on a 2-core machine, two jobs at once slow the GRU by an order of magnitude.

## What each script checks or produces

- `common.py`: paths, the generator import, z and amount regeneration via the generator's `stream()`, the exact
  Gaussian posterior of z from per-borrower sums (`posterior_z`), Gauss-Hermite expectation of the
  default probability (`expected_sigmoid`), feature groups (amount signal, precision proxy, pure null).
- `models.py`: logistic (C tuned on validation AP), LightGBM (early stopping on the contract's inner split),
  GRU (contract settings: 64 units, lr 5e-4, batch 64, patience 5, cap 20), within-borrower order shuffle.
- Primary fits are unweighted so predicted probabilities can be compared with the ceiling; `balanced`
  rows reproduce the contract's class-weight policy as a secondary analysis.
- Splits, preprocessing and padding are the generator module's own `partitions()`, `preprocess()`, `sequence_batch()`.

## Determinism

Generator seed 42; split seed 42; bootstrap seed 42; LightGBM and GRU seeds 0-4. GRU results can differ
in the last digits across CPU types and thread counts.

## Paper

`cd paper && latexmk -pdf paper.tex`. See `paper/README.md`.
