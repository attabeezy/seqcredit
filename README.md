# YARA label-efficiency project (starter)

Starter code and notes for a study of data-efficient learning on bank transaction histories: how many labelled defaults and how much unlabeled data does a pretrained sequence model need before it beats a carefully tuned conventional model, and are its probabilities trustworthy. Plain-language version in docs/plain-summary.md. If you are using Claude Code, it will read CLAUDE.md automatically.

## Quick start

    pip install -r requirements.txt
    bash scripts/smoke_test.sh            # one shard, 1 to 2 minutes, downloads about 165 MB
    rm -rf data/features results          # clear the smoke-test outputs
    python src/01_build_features.py       # all 50 shards, roughly 15 minutes
    python src/02_run_baselines.py --split random
    python src/02_run_baselines.py --split time
    python src/03_summarize_baselines.py

The runs are resumable. Interrupt them any time and start again with the same command.

## Layout

    CLAUDE.md                    project brief for Claude Code
    docs/plain-summary.md        the idea, the gap, the design, verified numbers
    docs/telecel-archive.md      what was learned from the dropped synthetic dataset
    docs/release-considerations.md   licence, privacy, naming and what could be released
    config/columns.json          column profile written by 00_profile_columns.py
    data/alfa_open_summary.csv.gz    app_id, product, flag, history length for all 963,811 histories
    src/                         scripts and modules
    scripts/smoke_test.sh        end-to-end check on one shard

## Extras

The folder .claude/skills holds a project skill with the study's rigor rules. The folder tools holds check_refs.py, a standard-library script that checks DOIs against Crossref (python tools/check_refs.py docs/plain-summary.md).

## Data

mllab/alfa_ct on Hugging Face, licence tag cc-by-4.0, described on its card as Alfa Bank clients' card transactions for default prediction. The larger repo dllllb/alfa-scoring-trx links to the Alfa Battle 2.0 competition page, but the mllab card does not say so. Cite the dataset page and keep the attribution. See CLAUDE.md for verified facts and open questions.

## Status

Scripts tested on one shard only. The full build and the baseline grid have not been run.
