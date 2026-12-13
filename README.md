# seqcredit

**Do credit models and explanations recover known risk signal in simulated mobile-money data?**

A seeded generator gives each of 25,625 simulated borrowers a latent risk score that reaches their transaction
history only through the level and trend of amounts. Because the latent score can be rebuilt exactly, every
model can be measured against two known ceilings: an oracle that sees the risk, and the best prediction the
observed history allows.

| Finding | Evidence |
|---|---|
| Standard static features miss the trend | Logistic and LightGBM reach AUC 0.63 against a ceiling of 0.69 |
| Adding level and slope features almost closes the gap | AUC 0.67–0.68 |
| A GRU on raw sequences finds the trend unaided | AUC 0.685, within bootstrap error of the ceiling |
| Explanations credit features known to be irrelevant | 13–28% of attribution from TreeSHAP, coefficients and gradients |

Full write-up: [`docs/REPORT.md`](docs/REPORT.md) · Paper: [`docs/paper/paper.pdf`](docs/paper/paper.pdf)

All records are simulated mobile-money transactions, not observed or anonymized customer data.

## Layout

```text
src/
  scripts/        pipeline s00–s07, common.py, models.py, frozen generator
  configs/        experiment contract, dataset acceptance record
  calibration/    category mapping, calibration ledger
results/          tables, metrics, attributions, figures
docs/
  REPORT.md       analysis report
  paper/          LaTeX source, table bodies, paper.pdf
data/             generated dataset (local, not in Git)
```

## Run

```bash
uv sync
uv run python src/scripts/s00_generate.py
uv run python src/scripts/s01_reproduce.py
# ... through s07 (table below)
cd docs/paper && latexmk -pdf paper.tex
```

| Step | Command | Produces |
|---|---|---|
| s00 | `s00_generate.py` | `data/yara_telecel_dump.csv.gz`, checked against the accepted SHA-256 |
| s01 | `s01_reproduce.py` | exact rebuild of latent risk and amounts |
| s02 | `s02_ceilings.py` | oracle and observable Bayes ceilings |
| s03 | `s03_models.py static \| seeds \| controls` | logistic, LightGBM, GRU fits and controls |
| s04 | `s04_explain.py static \| gru` | coefficients, permutation, TreeSHAP, integrated gradients, ablation |
| s05 | `s05_grid.py static \| gru` | sensitivity grid over 11 regenerated settings |
| s06 | `s06_bootstrap.py main \| grid` | paired bootstrap metrics and contrasts |
| s07 | `s07_figures.py` | figures 1–3 |

Run steps one at a time; GRU steps take about 8 minutes per seed on 2 CPU cores. Outputs go to `results/`,
intermediates to `.cache/` (override with `SEQCREDIT_OUT`, `SEQCREDIT_CACHE`, `SEQCREDIT_REPO`).

## Notes

- **Frozen inputs.** `experiment_v2.py`, `contract_checks.py`, the contract and the calibration files are
  imported unchanged and verified against `src/configs/accepted_dataset.json`. The records name the calibration
  folder by its original path, `docs/calibration/`; `common.relocate()` maps it to `src/calibration/`.
- **Determinism.** Generator, split and bootstrap seed 42; LightGBM and GRU seeds 0–4. GRU results can differ in
  the last digits across CPUs and thread counts.
- **Paper.** Table bodies (`docs/paper/table_*.tex`) are generated from the result CSVs; figures are read from
  `results/`. The data partner appears as `\partnername`; replace the title-page author and email placeholders
  before posting.

## License

MIT
