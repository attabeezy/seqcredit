# seqcredit

**Do credit models and explanations recover known risk signal in mobile-money histories calibrated from Telecel data?**

A seeded generator, calibrated from Telecel data, gives each of 25,625 borrowers a latent risk score that reaches their transaction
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

All records are calibrated from Telecel data; none is an individual Telecel customer record.

## Layout

```text
seqcredit/
├── src/
│   ├── pipeline/          the study, one step per file
│   │   ├── generate.py    build the dataset
│   │   ├── reproduce.py   rebuild latent risk
│   │   ├── bound.py       compute ceilings
│   │   ├── train.py       fit models
│   │   ├── explain.py     score attributions
│   │   ├── sweep.py       run sensitivity grid
│   │   ├── bootstrap.py   estimate uncertainty
│   │   ├── plot.py        draw figures, write table bodies
│   │   ├── common.py      shared helpers
│   │   └── models.py      model definitions
│   ├── generator/         frozen generator (experiment_v2.py, contract_checks.py)
│   ├── configs/           experiment contract, dataset acceptance record
│   └── calibration/       category mapping, calibration ledger
├── results/               metrics, contrasts, attributions (CSV)
│   └── figures/           figures 1–3
├── docs/
│   ├── REPORT.md          analysis report
│   └── paper/             LaTeX source, table bodies, paper.pdf
└── data/                  dataset calibrated from Telecel data (local, not in Git)
```

## Run

Run each step from the repository root, in this order:

```bash
uv sync
uv run python src/pipeline/generate.py              # data/yara_telecel_dump.csv.gz, checked against accepted SHA-256
uv run python src/pipeline/reproduce.py             # exact rebuild of latent risk and amounts
uv run python src/pipeline/bound.py                 # oracle and observable Bayes ceilings
uv run python src/pipeline/train.py static          # logistic and LightGBM
uv run python src/pipeline/train.py seeds           # GRU, seeds 0–4
uv run python src/pipeline/train.py controls        # balanced, order-shuffled, permuted-label controls
uv run python src/pipeline/explain.py static        # coefficients, permutation, TreeSHAP
uv run python src/pipeline/explain.py gru           # integrated gradients, channel ablation
uv run python src/pipeline/sweep.py static          # sensitivity grid, 11 regenerated settings
uv run python src/pipeline/sweep.py gru             # GRU on the grid
uv run python src/pipeline/bootstrap.py main        # paired bootstrap metrics and contrasts
uv run python src/pipeline/bootstrap.py grid
uv run python src/pipeline/plot.py                  # results/figures/, docs/paper/table_*.tex
cd docs/paper && latexmk -pdf paper.tex             # paper.pdf
```

Run steps one at a time; GRU steps take about 8 minutes per seed on 2 CPU cores. Outputs go to `results/`,
intermediates to `.cache/` (override with `SEQCREDIT_OUT`, `SEQCREDIT_CACHE`, `SEQCREDIT_REPO`).

## Notes

- **Frozen inputs.** `experiment_v2.py`, `contract_checks.py`, the contract and the calibration files are
  imported unchanged and verified against `src/configs/accepted_dataset.json`. The records use the original paths
  (`docs/calibration/`, `src/scripts/`); `common.relocate()` maps them to the current folders.
- **Determinism.** Generator, split and bootstrap seed 42; LightGBM and GRU seeds 0–4. GRU results can differ in
  the last digits across CPUs and thread counts.
- **Paper.** Table bodies (`docs/paper/table_*.tex`) are generated from the result CSVs; figures are read from
  `results/figures/`. The data partner appears as `\partnername` (Telecel Ghana); replace the title-page author and email placeholders
  before posting.

## License

MIT
