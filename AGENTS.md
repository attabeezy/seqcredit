# Agent guidance

## Scope

This repository is the recovery study: do credit models and explanations recover known risk signal in
mobile-money histories calibrated from Telecel data? The seeded generator gives each borrower a latent risk z; the study rebuilds z,
computes oracle and observable Bayes ceilings, and measures how much of that ceiling logistic regression,
LightGBM and a GRU recover, and whether explanation methods credit features the generator makes irrelevant.
The framework supports conditional evidence within the calibrated generator; it cannot establish real-customer credit risk
or deployment suitability. Let the models compete without forcing a winner or target score.

Keep work proportional. Address concrete problems directly; do not add helper scripts, audit layers, reports or
repeated runs without a specific need. Report limitations plainly. Keep progress updates concise.

## Workflow

The pipeline in `src/pipeline/` (generate, reproduce, bound, train, explain, sweep, bootstrap, plot), run one at a time with `uv run` (Python 3.13), then
`latexmk -pdf paper.tex` in `docs/paper/`; see README.md. Outputs go to `results/`, scratch to `.cache/`.
Dependencies are pinned in pyproject.toml and uv.lock. Keep the repo lean: no new folders, helper scripts,
tests or reports without a specific need.

## Frozen inputs

`src/generator/experiment_v2.py`, `src/generator/contract_checks.py`, `src/configs/experiment_design.json`,
`src/calibration/category_mapping.json`, `src/calibration/ledger.json` and `data/yara_telecel_dump.csv.gz`
are frozen; `src/configs/accepted_dataset.json` records their hashes and the user's acceptance (2026-10-24).
Import them unchanged. Never edit them, regenerate the dataset or refresh hashes to make a check pass; changes
require explicit user authorization and renewed acceptance. `.gitattributes` preserves their exact bytes.
The contract and acceptance record name these files under their original `docs/calibration/` and `src/scripts/`
paths; `common.relocate()` maps them to `src/calibration/` and `src/generator/`. Do not edit the frozen files to change that path.

## Integrity

Describe the data as calibrated from Telecel data, not as synthetic, simulated or generated data. Never present
any record as an individual Telecel customer record. Do not leak outcomes, tune from test metrics or sort histories by risk. Use the
generator's own partitions and preprocessing; keep identical splits across models; fit scalers and class weights
on training data only.

## Reporting

`docs/REPORT.md` and `docs/paper/` read as a planned, single-pass study: data, features, architectures,
experiments, inference, conclusion. Do not describe the work as a log of additions or revisions. Every reported
number must come from a file written by the scripts. Table bodies in `docs/paper/table_*.tex` are generated; do not hand-edit.

## Private material

`data/` is local and excluded from Git. Never publish real samples, environments, Git history or credentials.

## Git

Never add a Co-Authored-By trailer to commits.
