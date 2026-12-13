# Do credit models and explanations recover known risk signal in mobile-money histories calibrated from Telecel data?

Analysis report for the YARA `seqcredit-default-v2` dataset (`yara_telecel_dump.csv.gz`, 25,625 borrowers calibrated from Telecel data, 3,921,503 events).
Every number below comes from a file written by the pipeline in `src/pipeline/`; the file, in `results/`, is named beside each result.

## Summary

The generator gives every borrower one latent risk score z, which reaches the transaction history only through the level and the 90-day trend of transaction amounts. Because the generator is seeded, we rebuilt z exactly and computed two ceilings: an oracle that knows z, and the best predictor possible from the observed history (an exact Bayesian posterior). Three findings:

1. **The contract's static features miss the trend.** Logistic regression and LightGBM on the 18 contract features close about 70% of the gap between chance and the observable ceiling (test AUC 0.631 and 0.634 against a ceiling of 0.690). Adding a per-borrower level and slope of log amount closes 91% to 94% and raises AUC by 0.042 to 0.046, with paired bootstrap intervals well clear of zero.
2. **A GRU on raw sequences finds the trend without help** (AUC 0.685, 5 seeds). Its shortfall from the ceiling, 0.006 (interval -0.002 to 0.014), is not resolved at this test size; the interval rules out a shortfall larger than 0.014.
3. **Explanation methods give real credit to features the generator makes irrelevant.** Methods that read a model's internals (TreeSHAP, coefficients, integrated gradients) assign 13% to 28% of attribution to direction and category features that carry no information about default. Performance-based methods (permutation importance, ablation) assign 2% to 5% for logistic regression and the GRU, but 16% to 17% for LightGBM, with large spread across seeds.

## Data and generator

- Reproduction check (`reproduction_check.json`): regenerating every borrower from the repo's seeded streams matched all event counts, all 3.9M amounts (largest absolute difference 0.0) and all direction flags. The 104-entry category mapping was recovered in order from the seeded uniforms (`mapping_reconstructed.json`). The grid row at beta 1.0, sigma 1.0 and the calibrated rate regenerates the main setting with it; its oracle, ceiling and logistic AUCs equal the main study's to three decimals (`metrics_grid.csv`).
- Labels follow `contract_checks.derive_label`: 8,723 repaid on time, 15,856 repaid late with a penalty, 1,046 never repaid (4.08%). The primary target is no repayment. Lateness is drawn independently of z, so it carries no signal.
- Splits are the repo's `partitions()` (60/20/20, stratified on the three-class label, seed 42); the test set has 5,125 borrowers and 210 defaults.
- Feature groups for scoring explanations: **amount signal** (every amount-based feature, and level and slope when added); **precision proxy** (event count, mean gap, counterparty count, and in sequences gap and relative day), which are independent of z but set how much evidence the amounts carry, so a Bayes-optimal rule may use them; **pure null** (incoming share and category shares, and in sequences direction and category one-hots), independent of z, of the amounts and of the outcome.

## Methods

- **Oracle:** sigmoid(intercept + beta z) with the generator's intercept (-3.589) and beta (1.0).
- **Observable ceiling:** log amount = log median + L + T t + noise, with L = 0.25 z + N(0, 0.25^2) and T = 0.45 z + N(0, 0.35^2). Given a borrower's amounts the posterior of z is exactly Gaussian; the ceiling averages the oracle probability over that posterior (Gauss-Hermite quadrature). Clipping and rounding of amounts are ignored; the checks below show that this is harmless. Check (`ceilings.json`): regressing true z on the posterior mean gives slope 1.003, the standardized error has variance 0.997, and both stay near 1 in every quartile of activity. Mean predicted default rate 0.0411 against 0.0408 observed.
- **Models:** logistic regression (C chosen on validation average precision), LightGBM (early stopping on the repo's inner split, seeds 0 to 4), GRU with the contract's settings (64 units, learning rate 0.0005, batch 64, patience 5, at most 20 epochs, seeds 0 to 4) on the repo's `preprocess()` output. Primary fits are unweighted so probabilities can be compared with the ceiling; balanced class weights (the contract policy) are reported as a secondary analysis.
- **Controls** (contract `evaluation.controls`): training labels permuted; event order shuffled within each borrower for the GRU.
- **Explanations** on the test set: absolute standardized coefficients; permutation importance (drop in average precision, 20 repeats); TreeSHAP; integrated gradients per input channel for the GRU (all 210 test defaults plus 790 other test borrowers, zero baseline, 32 steps); channel mean-ablation for the GRU. Each model's attributions are normalized to sum to 1 (negative importance set to 0). Reference: the same methods on models fit to permuted labels.
- **Sensitivity grid:** the repo's `generate()` at seed 42 for risk effect beta 0.5, 1.0, 1.5 by amount noise sigma 0.5, 1.0, 1.5 at the archived default rate, plus 2% and 8% default rates at beta 1.0. Logistic and LightGBM (seed 0) everywhere; GRU (seed 0) at beta 0.5 and 1.5.
- **Uncertainty:** paired borrower bootstrap on locked test predictions, 1,000 draws, seed 42, the same draws for every model; no single-class draws occurred. "Gap closed" is (AUC - 0.5) / (ceiling AUC - 0.5), and in AP (AP - test default rate) / (ceiling AP - test default rate). Intervals describe test-set sampling within one dataset, not variation across regenerated datasets.

## Results

### Main dataset

| Model | Seeds | ROC-AUC (95% interval) | Average precision (95% interval) | Brier | Log loss | Gap closed, AUC | Gap closed, AP |
|---|---|---|---|---|---|---|---|
| Oracle (true z) | 1 | 0.743 (0.705 to 0.777) | 0.143 (0.109 to 0.189) | 0.0374 | 0.154 | 1.27 | 1.68 |
| Observable Bayes ceiling | 1 | 0.690 (0.653 to 0.728) | 0.102 (0.080 to 0.139) | 0.0384 | 0.161 | 1.00 | 1.00 |
| Logistic, contract features | 1 | 0.631 (0.590 to 0.672) | 0.086 (0.066 to 0.118) | 0.0388 | 0.166 | 0.69 | 0.73 |
| LightGBM, contract features | 5 | 0.634 (0.595 to 0.672) | 0.074 (0.059 to 0.101) | 0.0390 | 0.167 | 0.70 | 0.55 |
| Logistic, + level and slope | 1 | 0.674 (0.634 to 0.712) | 0.098 (0.077 to 0.132) | 0.0385 | 0.163 | 0.91 | 0.93 |
| LightGBM, + level and slope | 5 | 0.680 (0.643 to 0.714) | 0.095 (0.073 to 0.127) | 0.0385 | 0.163 | 0.94 | 0.88 |
| GRU, raw sequences | 5 | 0.685 (0.646 to 0.721) | 0.099 (0.077 to 0.133) | 0.0384 | 0.162 | 0.97 | 0.95 |
| GRU, event order shuffled | 1 | 0.661 (0.624 to 0.701) | 0.089 (0.069 to 0.124) | 0.0387 | 0.165 | 0.85 | 0.79 |
| Logistic, permuted labels | 1 | 0.535 (0.496 to 0.575) | 0.044 (0.037 to 0.053) | 0.0393 | 0.171 | 0.18 | 0.05 |
| LightGBM, permuted labels | 1 | 0.475 (0.434 to 0.511) | 0.038 (0.032 to 0.048) | 0.0393 | 0.171 | -0.13 | -0.05 |
| GRU, permuted labels | 1 | 0.539 (0.497 to 0.578) | 0.054 (0.043 to 0.073) | 0.0393 | 0.171 | 0.20 | 0.21 |

`metrics_main.csv`

The full table, with balanced-weight fits, is `metrics_main.csv`. Balanced weights barely change AUC for logistic regression and the GRU, but they wreck calibration (Brier 0.197 to 0.224 against 0.038 to 0.039) and cut LightGBM's AUC (0.557 on contract features, 0.619 with level and slope), which is why the primary fits are unweighted.

![Gap closed by model](../results/figures/fig2_gap_closed.png)

Figure 2. Share of the AUC gap between chance and the observable ceiling closed by each model on the main test set (5,125 borrowers, 210 defaults). LightGBM and the GRU average 5 seeds. Bars: 95% paired bootstrap intervals.

### Paired contrasts

| Contrast | ROC-AUC difference (95% interval) | Average precision difference (95% interval) |
|---|---|---|
| lr_aug - lr_base | 0.042 (0.026 to 0.057) | 0.013 (0.007 to 0.019) |
| lgb_aug - lgb_base | 0.046 (0.024 to 0.065) | 0.020 (0.010 to 0.032) |
| gru - lgb_base | 0.051 (0.025 to 0.077) | 0.025 (0.008 to 0.044) |
| gru - lgb_aug | 0.005 (-0.011 to 0.021) | 0.004 (-0.013 to 0.021) |
| gru - lr_aug | 0.011 (-0.004 to 0.025) | 0.001 (-0.015 to 0.013) |
| ceiling - gru | 0.006 (-0.002 to 0.014) | 0.003 (-0.005 to 0.014) |
| ceiling - lgb_aug | 0.011 (-0.001 to 0.023) | 0.007 (-0.007 to 0.024) |
| gru - gru_ordershuffle | 0.024 (0.006 to 0.042) | 0.010 (-0.010 to 0.027) |

`contrasts_main.csv`

Adding level and slope helps both static models by clear margins. Once they have it, neither the GRU nor the ceiling is distinguishable from them at this test size. Shuffling event order costs the GRU 0.024 AUC (0.006 to 0.042) but does not erase the trend, because each event keeps its own day stamp; the contract's order-shuffle control therefore tests order, not timing.

### Sensitivity grid

![Performance against the ceilings](../results/figures/fig1_ceiling_by_signal.png)

Figure 1. Test ROC-AUC across risk effect size beta (left, sigma 1.0) and transaction amount noise sigma (right, beta 1.0), archived default rate. Dashed: oracle and observable ceiling. Static models are seed 0; the GRU is seed 0 at beta 0.5 and 1.5 and the 5-seed mean at beta 1.0. Bars: 95% paired bootstrap intervals over 5,125 test borrowers.

| Risk effect β | Amount noise σ | Default rate | Logistic, contract | LightGBM, contract | Logistic, + level and slope | LightGBM, + level and slope | GRU |
|---|---|---|---|---|---|---|---|
| 0.5 | 0.5 | 0.041 | 0.76 | 0.45 | 0.83 | 0.84 |  |
| 0.5 | 1.0 | 0.041 | 0.54 | 0.40 | 0.76 | 0.62 | 0.98 |
| 0.5 | 1.5 | 0.041 | 0.56 | -0.08 | 0.72 | 0.60 |  |
| 1.0 | 0.5 | 0.041 | 0.73 | 0.77 | 0.95 | 0.95 |  |
| 1.0 | 1.0 | 0.020 | 0.65 | 0.73 | 0.91 | 0.86 |  |
| 1.0 | 1.0 | 0.041 | 0.69 | 0.73 | 0.91 | 0.95 |  |
| 1.0 | 1.0 | 0.078 | 0.75 | 0.72 | 0.95 | 0.96 |  |
| 1.0 | 1.5 | 0.041 | 0.62 | 0.71 | 0.94 | 0.95 |  |
| 1.5 | 0.5 | 0.041 | 0.88 | 0.85 | 1.00 | 0.96 |  |
| 1.5 | 1.0 | 0.041 | 0.86 | 0.81 | 0.99 | 0.97 | 0.88 |
| 1.5 | 1.5 | 0.041 | 0.81 | 0.75 | 0.96 | 0.93 |  |

`metrics_grid.csv` (AUC gap closed; full metrics with intervals in the same file)

The pattern holds in all 11 settings: level and slope raise the AUC of both static models in every setting (by 0.006 to 0.059 for logistic regression and 0.019 to 0.057 for LightGBM). At beta 0.5 and sigma 1.5, LightGBM on contract features falls to chance (AUC 0.493). Transaction amount noise moves the ceiling little, since borrower-level noise in level and trend dominates. The single GRU run at beta 1.5 closed 0.88 of the gap, below both augmented static models; one seed cannot say whether that is typical.

### Explanations

![Attribution shares](../results/figures/fig3_attribution_nulls.png)

Figure 3. Share of total attribution given to amount signal, precision proxies and pure nulls, per model and method, averaged over model seeds where several were fitted (text: pure-null share, mean ± sd over seeds). Top four rows: the same methods on models fit to permuted labels, where all attribution is spurious.

Per-feature and per-seed values are in `attribution_static.csv` and `attribution_gru.csv`. With no signal at all (permuted labels), the internals-based methods give pure nulls 52% to 65%; on the real models they give 13% to 28%, below the no-signal level but far from zero. TreeSHAP on LightGBM is the most generous to nulls (24% and 28%), and its value is stable across seeds (sd 1 to 2 points), so the credit is systematic, not seed noise. LightGBM permutation importance is unstable on the contract features (16% ± 16% across seeds). For the GRU, integrated gradients gives relative day 13% and gap 8% (precision proxies) while ablation gives relative day 0% (replacing it with its mean lowers AP in none of the five seeds): replacing day stamps with their mean leaves order intact, so the model can still read the trend.

## Limits

- Everything here is about this dataset calibrated from Telecel data. Results do not estimate how models or explanations behave on individual Telecel borrowers.
- With 210 test defaults, intervals on single-model AUC are about ±0.04; only paired contrasts separate models.
- The ceiling ignores clipping and rounding of amounts; the posterior checks show no sign that this matters.
- Grid static models and grid GRU runs use one seed each.
- Attribution "truth" is defined at the level of feature groups. Precision proxies can be legitimately useful, so only the pure-null share is scored as error.

## Reproducing

Code: `src/pipeline/` (see README.md). It imports the frozen `experiment_v2.py`, `contract_checks.py` and `experiment_design.json` unchanged. Computation runs on 2 CPU threads (contract `execution.cpu_threads`), almost all of it GRU training. `plot.py` writes the figures and the paper's table bodies (`docs/paper/table_*.tex`) from the result files. GRU results may differ in the last digits on other CPUs and thread counts.

## Data source

The data are calibrated from Telecel data. The outcome mix (6,170 non-repayers, 92,392 late and 51,105 on-time repayers of 149,667) is an archived cohort from the YARA partnership with Telecel, and the category shares and raw transaction labels come from Telecel's transaction catalogue. Everything else is a design choice of the generator's contract: the windows, transaction counts and timing, the amount distribution, directions, counterparties, and the whole risk mechanism (beta, the level and trend loadings and their noise). The calibration makes the outcome rates and transaction mix realistic, not the link between behaviour and risk.
