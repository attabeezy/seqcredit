# Behavioral Representations for Credit Risk Prediction: A Synthetic Mobile-Money Benchmark

**Authors:** (draft)

## Abstract

Mobile-money platforms generate dense, timestamped transaction histories for
customers who often lack conventional credit records. In this empirical study,
we build a reproducible framework for credit-risk prediction from synthetic
mobile-money transaction data in a controlled setting. The framework freezes a
single accepted dataset, derives labels and borrower splits deterministically,
and compares grounded static, temporal, and (where feasible) relational
representations on identical borrower partitions. We evaluate logistic
regression, LightGBM, GRU, LSTM, TCN, Transformer, Random Forest, XGBoost,
CatBoost, and SVM-RBF models using average precision as the primary metric,
with ROC-AUC, Brier score, log loss, and ECE as supporting metrics. A
consolidated feature dictionary improves the linear baseline from 0.0811 to
0.1014 AP, while GRU reaches 0.0978 AP and 0.6787 ROC-AUC. Temporal-order
shuffle reduces GRU performance to 0.0620 AP, supporting a role for
payload--chronology association in this simulator. Calibration brings Brier
scores to roughly 0.038--0.039 across models. All findings are conditional on
the accepted simulator and fitted models; they are not evidence of real-customer
performance or deployment readiness.

## 1. Introduction

In many markets, borrowers have thin or no conventional credit files, yet they
leave rich digital traces through mobile money. These traces are irregular,
multivariate event streams: amounts, directions, categories, and counterparties
recorded at uneven timestamps. The practical question is whether such
histories can support fair, reproducible credit-risk prediction, and which
representations make best use of them.

This paper is an empirical study. We do not propose a new architecture or claim
a universally best model. Instead, we build a controlled benchmark: one accepted
synthetic dataset, one fixed experimental design, shared borrower splits, and
preprocessing learned only from inner-training borrowers. Models compete on the
same inputs; no model is tuned from test metrics and no winner is required.

Our contributions are:
1. A reproducible data-to-results pipeline for mobile-money credit-risk
   prediction, with frozen inputs and byte-verified data.
2. A consolidated, literature-grounded feature dictionary that replaces
   redundant aggregates with a smaller set of pre-index features.
3. A fair comparison of static, recurrent, convolutional, attention-based, and
   classic models on identical borrower partitions.
4. A clear reporting of limitations, including a non-clean negative control and
   the exclusion of a graph neural network.

## 2. Related Work

Credit scoring from alternative data has attracted sustained interest,
especially where conventional bureau records are sparse. Logistic regression
and tree ensembles remain strong tabular baselines, while recurrent networks
can learn from ordered events. Recent work shows that behavioral traces can
predict repayment even without traditional credit history, but comparative
evidence depends heavily on data context and outcome definition.

We take structural inspiration from comparative studies that state a practical
question, document data preparation, compare meaningful approaches fairly, and
let conclusions follow evidence. We do not adopt another study's data regime,
model set, or deployment claims.

## 3. Data and Experimental Design

The accepted sample is synthetic mobile-money data: 25,625 borrowers,
3,921,503 event rows, and 3,855,443 background events. Each borrower has one
designated index loan. Histories cover the 90 days strictly before the index;
the primary label is absence of simulated principal or interest repayment
during the following 60 days. Labels are derived from realized lifecycle events,
not copied from simulator-private state.

Borrower activity is heterogeneous by design: counts follow a shifted
Gamma-Poisson distribution with expected mean 150, independent of risk and
outcome. All eligible pre-index events are retained; there is no sequence cap.
Sequences are packed with offsets and lengths, then right-padded within each
batch with explicit masks.

Borrowers are stratified on the realized three-class label into
train/validation/test sizes 15,375 / 5,125 / 5,125. An additional stratified
inner split leaves 13,068 borrowers for fitting and 2,307 for early stopping.
Scalers and class weights are fitted only on inner-fit borrowers. Test data
contain 210 nonrepayments (4.0976%).

The dataset, parameters, and generator sources are frozen. Normal loading and
training reject changed bytes. This keeps the comparison from drifting with
accidental edits.

## 4. Feature Engineering

The original representation used 18 aggregate features. We consolidate them
into a smaller, literature-grounded dictionary. Retained families include
recency, frequency, monetary level, velocity, stability, transaction rhythm,
payment discipline, and liquidity stress. Redundant aggregates are removed
rather than appended. Every retained feature maps to source events, window,
transformation, aggregation direction, and rationale.

Forbidden inputs include borrower, loan, and event identifiers, labels, latent
risk, archetypes, future events, and index-loan amount. All features come from
pre-index events only.

A graph neural network was considered but excluded: counterparty pools are
synthetic and local to each borrower, with no cross-borrower network. Building
a relational graph would require an implausible construction, so no GNN result
is reported.

## 5. Models

We compare distinct representational hypotheses rather than collecting
architectures without purpose:

- Static: logistic regression and LightGBM ask whether aggregates suffice and
  whether nonlinear interactions help.
- Gated sequence: GRU and LSTM ask whether learned recurrent memory improves on
  static summaries.
- Causal convolution: TCN asks whether a finite receptive field captures
  temporal patterns without recurrence.
- Attention: Transformer asks whether content-dependent attention adds value.
- Classic static: Random Forest, XGBoost, CatBoost, and SVM (RBF) provide
  additional tabular baselines.

Fixed settings and identical partitions are used throughout. Preprocessing,
class weights, early stopping, and calibration are fitted without test data.

## 6. Results

Average precision is primary; ROC-AUC is secondary. Brier score, log loss, and
ECE evaluate probability quality separately.

### 6.1 Consolidated-feature comparison

| Model | ROC-AUC | Average precision | Brier | ECE |
|---|---:|---:|---:|---:|
| Logistic regression | 0.6737 | 0.1014 | 0.0385 | 0.0028 |
| GRU | 0.6787 | 0.0978 | 0.0384 | 0.0024 |
| LightGBM | 0.6301 | 0.0767 | 0.0389 | 0.0019 |

Consolidated features improve the linear baseline substantially (AP 0.1014
versus 0.0811 for the original representation). GRU remains close on ranking
and has the best ROC-AUC.

### 6.2 Expanded temporal models

| Model | ROC-AUC | Average precision | Brier |
|---|---:|---:|---:|
| GRU | 0.6787 | 0.0978 | 0.1538 |
| Transformer | 0.6762 | 0.0960 | 0.1168 |
| LSTM | 0.6728 | 0.0944 | 0.1364 |
| TCN | 0.6624 | 0.0780 | 0.1360 |

GRU retains the strongest ranking among temporal models. Transformer is close;
LSTM and TCN do not improve on GRU.

### 6.3 Classic static models

| Model | ROC-AUC | Average precision | Brier |
|---|---:|---:|---:|
| CatBoost | 0.6701 | 0.0926 | 0.6686 |
| Random Forest | 0.6187 | 0.0590 | 0.0399 |
| XGBoost | 0.5942 | 0.0633 | 0.3939 |
| SVM (RBF) | 0.5336 | 0.0452 | 0.0393 |

CatBoost approaches the temporal models on ranking but has poor probability
calibration. Random Forest and SVM are well calibrated but weaker on ranking.

### 6.4 Temporal-order shuffle

Shuffling payload columns across each borrower's fixed timestamps disrupts
ranking for temporal models while leaving static models unchanged:

| Model | Original AUC | Shuffled AUC | Original AP | Shuffled AP |
|---|---:|---:|---:|---:|
| GRU | 0.6787 | 0.6246 | 0.0978 | 0.0620 |
| Transformer | 0.6762 | 0.6362 | 0.0960 | 0.0723 |
| LSTM | 0.6728 | 0.6208 | 0.0944 | 0.0628 |
| TCN | 0.6624 | 0.6403 | 0.0780 | 0.0698 |

This supports a contribution from payload--chronology association in this
simulation.

### 6.5 Calibration

Validation-fitted sigmoid calibration substantially corrects probability
scale: test Brier falls to roughly 0.038--0.039 for the base models, with ECE
around 0.002. Ranking metrics are preserved. Calibration does not resolve the
negative-control concern and does not validate the assumed data distribution.

## 7. Limitations

- The label-permutation control is not clean: logistic regression and GRU
  remain above chance after permutation, and early stopping still uses genuine
  labels for some models.
- The GRU-versus-logistic-regression AP difference is not established by the
  paired interval.
- The test set has already been inspected, so expanded-model results are
  exploratory.
- The GNN was excluded for lack of a cross-borrower network.
- All findings are conditional on the accepted simulator, fitted models, and
  single sample; they are not evidence of real-customer performance or
  deployment readiness.

## 8. Conclusion

For this accepted simulated population, consolidated features improve the
linear baseline to match or exceed recurrent models on average precision,
while GRU retains the best ROC-AUC and temporal-order sensitivity. Calibration
corrects probability scale across models. The comparison is fair and
reproducible, but it remains a controlled simulation study with stated
limitations, not a validated lending system. Any further diagnostic work
should be treated as a separate scope decision. All of the code, data contract,
and results are available for reproduction. The framework is intended as a starting point for future work on
alternative-data credit-risk prediction, not as a finished product. Because
the data are synthetic, all performance claims are internal to the simulator.

## References

(placeholder references; to be filled from the experiment plan and sample
paper's bibliography)