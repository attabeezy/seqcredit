---
name: seqcredit-rigor
description: Rules for the YARA label-efficiency study on Alfa transaction histories. Use when running or reporting baselines, splits, pretraining comparisons, calibration, or any number that may go into the paper or a model card.
---

# Rigor rules for the label-efficiency study

This project asks at what number of labelled defaults, and at what size of unlabeled pretraining pool, pretraining beats a carefully tuned conventional model, and whether its probabilities can be trusted. A null result is a legitimate answer. Everything below exists so that whichever answer comes out can be defended.

## Comparisons

The conventional baseline and every pretrained model get the same label budget, the same labelled draw, the same inner cross-validation, and the same number of tuning trials at each budget. If trials are reduced at large budgets for time, the trials column in the results file records it, and the reduction applies to every method. Never give the pretrained model a larger tuning search than the baseline.

At each budget there are several random draws of the labelled subset. Report the mean and the spread across draws, not a single draw. Differences between methods on the test set are judged with the paired bootstrap in src/metrics.py, because the test AUC standard error is about 0.004 and gaps below about 0.01 are not safely detectable.

## Splits

The test set is never used to choose anything: not a hyperparameter, not an epoch count, not a feature set, not which model to report. Tuning and early stopping use the inner folds of the labelled subset only. If a result tempts a change to the protocol after looking at test numbers, stop and record that the change was made after seeing the test set, or discard the change.

Pretraining uses unlabeled histories only. The pretraining pool must never contain a history from the validation or test sets, and its size is varied on a grid (about 1,000 to 960,000) so the pool-size effect is measured, not assumed. Keep the random split and the ID-ordered split as separate experiments. The ID-ordered split is a drift proxy, and whether ID order is calendar time is unconfirmed, so call it ID order in the text, not time.

## Numbers

Quote only numbers that a script in this repository produced, and say which file they came from. Do not quote the smoke-test numbers from shard 0. Do not round in a direction that helps a conclusion. When a model is called better, the claim carries the budget, the metric, the interval, and the number of draws.

Calibration is reported alongside discrimination: Brier score, expected calibration error, and mean predicted over observed rate. A method with higher AUC and a worse mean predicted over observed rate is not simply better, and the text should say so.

## Citations

Mark any paper cited without reading its methods and results as "(not read in full)". Run tools/check_refs.py over the reference list before it goes into a draft, and open any retraction or correction notice it reports before using a number from that paper. The Alfa Battle competition paper reports a 4 percent default rate, while the open file here gives 2.76 percent, so do not mix the two.

## Release

Nothing trained on the larger Alfa repository is released until its licence is settled, since it states none. The open subset is tagged CC-BY-4.0 by the uploader, which is not confirmed against the original rights holder. Naming and credit lines need YARA's approval. See docs/release-considerations.md.

## Style for written content

Clean prose, minimal formatting, concise and specific wording, no emojis, no em dashes.
