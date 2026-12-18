# Data-efficient ML for default prediction: plain summary and project reference

Last updated 18 December 2026. This file is a reference for the project. Numbers marked as computed were produced in this workspace from the downloaded data. Everything else is stated with its source.

## The idea in plain words

Lenders want to predict who will fail to repay a loan, using a person's transaction history. The difficulty is that the answer, who actually defaulted, is slow and expensive to get. You have to wait for loans to come due, and defaults are rare, about 2.8 percent in the Alfa data. Transaction histories without an outcome attached are plentiful, since a bank holds millions of them. Data-efficient ML asks how to get a good predictor from very few labelled defaults by also using all the unlabeled histories.

The popular idea is the foundation-model approach. You first train a model on unlabeled histories so it learns what normal and unusual spending looks like, much as a language model learns from raw text. Then you teach it the default question using only a small set of labelled cases. Think of someone who reads widely for years and then needs only a few practice questions to pass the exam, against someone who starts from nothing and needs a thousand.

## The gap

The papers claiming this works have gaps. They mostly use enormous pools of data, they rarely show how performance changes as labels shrink, and they rarely check that the predicted probabilities are honest, for example that a stated 5 percent risk really defaults about 5 percent of the time. They also often compare against a weak, lazily tuned baseline. Our own Telecel test showed why that matters. One simple hand-built feature came close to the best possible score, while a standard model on crude summaries did much worse.

I did not find a study that gives label-budget and pool-size curves for default prediction from event sequences together with calibration. That is a finding of my search, not proof that none exists.

## The research question

At what number of labelled defaults, and at what size of unlabeled pretraining pool, does pretraining actually beat a carefully tuned conventional model, and are its probabilities trustworthy?

Either outcome is useful. If pretraining wins only above certain data sizes, the paper maps where it is worth the cost. If a tuned simple model matches it, that is a strong finding for lenders with little data. Mobile-money lenders in places like Ghana are exactly that case.

## Decisions made

The Telecel synthetic dataset is dropped from this paper. It stays available as a separate controlled-study piece and as a private pipeline check, but it is not reported here, because a reviewer can fairly say that a synthetic benchmark where only the amount level and trend carry signal says nothing about real behaviour. Only the category mix and the default rate of Telecel were anchored to real Telecel Cash aggregates. Everything else was a scenario assumption.

The paper uses real data only. Alfa is the main experiment. Home Credit and Amex are replications. MBD is optional and only for an unlabeled pool, since it has no default label.

## What we know about the Alfa data

All of this was computed here from the downloaded files (repo mllab/alfa_ct on Hugging Face).

The open set holds 963,811 labelled histories, 26,577 defaults (a rate of 2.76 percent) and 270,450,065 transactions in total. Its licence tag is cc-by-4.0 and the repo is not gated. Every application ID, flag and product agrees with the training labels of the larger repo (dllllb/alfa-scoring-trx), so this open set is the labelled competition training data. An earlier figure of about 131 thousand histories came from the viewer's partial preview and was wrong.

Products run 0 to 4 and default rates differ a lot by product: 7.06 percent for product 2 against 1.98 to 3.21 percent for the others. The model will need product as an input. The median history has 177 transactions, the minimum is 6, the 95th percentile is 891 and the maximum is 9,580.

The larger repo has 443,594,890 transaction rows by its card, a labelled training part of the same 963,811 applications and a test part of 502,716 applications with no labels. Its card states no licence. Its unlabeled test histories could extend the pretraining pool, but not until the licence question is settled.

Application ID tracks something that changes over time. The default rate rises from 2.4 percent in the lowest tenth of IDs to 3.4 percent in the ninth tenth, mean history length rises from 243 to 317 transactions, and the share of product 2 falls from 12.6 to 5.4 percent. I have not confirmed that ID order is real time, so the paper should say "ID order" unless that is confirmed.

## The three risks and how we handle them

First, dependence on one dataset. Alfa carries the headline result, and Home Credit and Amex replicate it, so the paper does not rest on a single source. Home Credit and Amex have not been checked or downloaded yet. Both are weaker sequence cases than Alfa: Home Credit is installment and cash records, and Amex is monthly statements.

Second, noisy comparisons. With a stratified 60/20/20 split, the test set holds about 5,316 defaults and the AUC standard error is about 0.004 (Hanley-McNeil formula, computed). A gap of about 0.01 between methods becomes detectable. The small label budgets still get repeated random draws, at least 20 each, with bands shown, because the label subsample is the main source of variance. The main comparisons are named before running anything, such as pretrained encoder against tuned boosting at each label budget.

Third, no known ceiling on real data. The claim is therefore relative. The boosted baseline gets the same tuning budget as the neural models and a rich feature set, including recency windows and trends. Label efficiency is reported as the fraction of each method's own full-label score reached at n labels, which needs no external ceiling. Each learning curve gets a shuffled-sequence control and a label-permutation control. Calibration (Brier score and reliability) is reported beside AUC.

## Planned design

Label budgets run from tens of defaults up to about 13,500. With the 60/20/20 split, the train part holds 15,946 defaults, the validation part 5,315 and the test part 5,316, and the fit part holds 13,554 once 2,392 are set aside for early stopping. The pretraining pool runs from 1,000 to about 960,000 unlabeled histories. The main split is random and stratified. A second, time-ordered split by application ID trains on low IDs and tests on high IDs, to check that the pretraining gain survives drift.

Work order: strong baselines on Alfa first, then the pretrained encoder, then the label-by-pool grid, then the time-ordered split, then calibration, then Home Credit and Amex.

## Open items

Home Credit and Amex details and size on Kaggle are not yet verified. The licence of the larger Alfa repo is unstated. Whether application ID order reflects real time is unconfirmed. GPU work needs Kaggle, since this workspace has 2 CPU cores and no GPU.

## Literature behind the gap

CoLES, contrastive pretraining on event sequences: https://doi.org/10.48550/arXiv.2002.08232 (not read in full).

nuFormer, a transaction foundation model: https://doi.org/10.48550/arXiv.2507.23267 (not read in full).

PRAGMA, a transaction foundation model: https://doi.org/10.48550/arXiv.2604.08649 (not read in full).

Open Banking foundation model, trained on 10 million accounts with no label-efficiency curve and no calibration check: https://doi.org/10.48550/arXiv.2511.12154 (read through an automatic summary of the full text, so check exact numbers against the paper).

TRIDENT-Seq, 24.5 million unlabeled histories, with a wallet task that had only 732 training positives: https://doi.org/10.48550/arXiv.2610.37365 (read through an automatic summary).

Review of tabular foundation models for credit risk, which found a systematic underprediction of default rates by TabPFN-3 across 14 datasets: https://doi.org/10.48550/arXiv.2605.18147 (read through an automatic summary).

Zaytsev and coauthors, on designing an attack-defense game to test the robustness of financial transaction models through a competition. The DOI resolves to this paper (checked with tools/check_refs.py), but I have not read it, so I have not confirmed it describes the same data as the open file used here, whose default rate is 2.76 percent. Do not quote its figures for this data: https://doi.org/10.48550/arXiv.2308.11406 (not read in full)
