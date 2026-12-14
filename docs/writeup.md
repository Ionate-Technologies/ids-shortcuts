# Do intrusion-detection models learn attacks, or dataset shortcuts?

*A reproducible case study on CIC-IDS2017.* Devaansh Pathak, Chirag Kalra (Ionate
Technologies), December 2026. Text and figures: [CC-BY-4.0](../LICENSE-docs). Code:
[Apache-2.0](../LICENSE).

## Summary

Five model families (XGBoost, MLP, 1D-CNN, FT-Transformer and a benign-only autoencoder)
were trained on the corrected CIC-IDS2017 release under the same leakage-safe pipeline.
Each was run with 3 seeds and tested under three splits.

- **On the usual random split every supervised model is perfect.** Binary macro-F1 and
  PR-AUC are 1.000 for all four.
- **On a temporal split (train Mon–Wed, test Thu–Fri) binary macro-F1 falls to
  0.48–0.65.** That is a drop of 0.35–0.52. XGBoost (0.481) lands next to the
  stratified dummy (0.472).
- **Removing the suspected artefact features does not move the random-split score.**
  Binary stays at 1.000. Multiclass drops by 0.02–0.09. On a random split the models
  don't *need* the shortcut features, because other features separate the classes just
  as well. The random split itself is the larger problem.
- **Counterfactuals show what the temporal models rely on.** Swapping only four
  suspected shortcut features (ports and initial TCP window sizes) for benign values
  turns 88% of the attacks XGBoost catches on Thu–Fri into "benign". Nearly all of
  that comes from one feature, `Init_Win_bytes_backward`.
- **The benign-only autoencoder is the exception.** It scores higher on the temporal
  split (0.956) than on the random one (0.894). It never learns attack classes, so it
  has none to over-fit.
- **Attribution shows why the random split is easy and what transfers.** On the random
  split, many features are each enough on their own: a depth-3 tree on any one of ten
  packet-length features scores 0.91–0.93 macro-F1, and 21 features reach 0.8. On Thu–Fri, the models lean on packet-length
  statistics and on the shortcut candidates (`Destination Port` is the #2 SHAP feature
  for the three neural models). Yet a depth-3 tree on `RST Flag Count` alone reaches
  0.90 macro-F1, more than any trained model.

Every number below comes from [`results/results.csv`](../results/results.csv) (through
[`results/tables/`](../results/tables/)) or from [`results/attribution/`](../results/attribution/).
Each row there records the git SHA and config hash that produced it.
[docs/reproduce.md](reproduce.md) rebuilds all of them.

## 1. Question and design

High CIC-IDS2017 scores are routinely reported. Earlier work questioned the dataset
itself (flow-construction and labelling errors; Engelen et al. 2021, Liu et al. 2022)
and the evaluation (random splits that leak near-duplicate flows; artefact features such
as TTL and window sizes). See [related work](related_work.md). We ask a narrower question:
**how much of the headline score survives an honest split, and which features carry
what doesn't?**

| Setup | Train | Test | Purpose |
|---|---|---|---|
| `random` | stratified 80% of flows | 20% | the usual, optimistic number |
| `temporal` | Monday–Wednesday | Thursday–Friday | later traffic, partly new attack types |
| `shortcut_removal` | same rows as `random` | same rows as `random` | without `Source Port`, `Destination Port`, `Init_Win_bytes_forward`, `Init_Win_bytes_backward` |

**Controls, identical for every model:**
- Identifiers (flow ID, IPs, timestamp) are dropped.
- Exact duplicate flows are removed *before* splitting.
- Validation data is carved from train.
- Imputation and scaling are fit on train only.
- Every model runs with seeds 0, 1 and 2.
- Hyper-parameters are each model's defaults: the HPO budget is zero trials, the same for all.

**Metrics:** macro-F1, PR-AUC, FPR at 95% recall and ECE. Accuracy is logged but never reported.

**Label mode under `temporal`.** Web attacks, infiltration, botnet, PortScan and DDoS
occur only on Thursday and Friday. So `temporal` is binary (benign vs attack). Its
test set contains attack *types* the model has never seen, which is the realistic case.

**Data.** We use the corrected release (DistriNet CNS2022), not the original UNB one.
Its known errors would otherwise mix label noise into the shortcut question. Details
and dedup statistics are in [docs/data.md](data.md).

## 2. Headline: the random-to-honest gap

Binary, mean ± std over 3 seeds ([`gap_macro_f1.md`](../results/tables/gap_macro_f1.md),
[`gap_pr_auc.md`](../results/tables/gap_pr_auc.md)):

| Model | macro-F1 random | temporal | shortcut_removal | PR-AUC random | temporal |
|---|---|---|---|---|---|
| XGBoost | 1.000 ± 0.000 | 0.481 ± 0.069 | 1.000 ± 0.000 | 1.000 | 0.953 ± 0.003 |
| MLP | 1.000 ± 0.000 | 0.648 ± 0.001 | 1.000 ± 0.000 | 1.000 | 0.581 ± 0.007 |
| 1D-CNN | 1.000 ± 0.000 | 0.596 ± 0.016 | 1.000 ± 0.000 | 1.000 | 0.626 ± 0.023 |
| FT-Transformer | 1.000 ± 0.000 | 0.642 ± 0.004 | 1.000 ± 0.000 | 1.000 | 0.626 ± 0.128 |
| Autoencoder (benign-only) | 0.894 ± 0.006 | 0.956 ± 0.002 | 0.869 ± 0.014 | 0.854 | 0.945 ± 0.006 |
| Dummy (stratified) | 0.500 ± 0.001 | 0.472 ± 0.000 | 0.500 ± 0.001 | 0.241 | 0.360 |

![macro-F1 gap, binary](../results/figures/gap_macro_f1_cicids2017_binary.png)

Three things stand out.

1. **The temporal gap is large for every supervised model (0.35–0.52 macro-F1).** The
   random split's 1.000 says nothing about Thursday–Friday traffic.
2. **XGBoost's ranking survives, its decision threshold doesn't.** Its temporal PR-AUC
   is 0.953, yet its macro-F1 is at dummy level. Its scores still order most attacks above
   benign flows, but a threshold that fits Mon–Wed misses most Thu–Fri attacks. The
   neural models lose the ranking too (PR-AUC 0.58–0.63).
3. **Shortcut removal does not hurt on the random split** (binary gap ≤ 0.0002;
   multiclass 0.020 for XGBoost, 0.064–0.091 for the neural models; see
   [`gap_macro_f1.md`](../results/tables/gap_macro_f1.md)). The random split is easy
   with or without the artefact features: in an i.i.d. split of the same days, the
   remaining flow statistics identify the attack runs as well. So shortcut removal
   alone can't certify a model. It has to be combined with a split that moves in time.

## 3. What the temporal models rely on: counterfactual tests

For each trained model we replaced only the four shortcut-candidate features of every
test row with values from a train row and re-scored without refitting. Under
`swap_class`, attacks get a benign donor's values and benign flows get an attack donor's.
All four features come from the same donor row. The numbers are means over 3 seeds × 3
donor draws ([`counterfactual.csv`](../results/attribution/counterfactual.csv),
`feature == "__all_shortcuts__"`).

| Model, split | flip rate | caught attacks now "benign" | Δ macro-F1 | Δ PR-AUC |
|---|---|---|---|---|
| XGBoost, temporal | 0.035 | **0.883** | −0.074 | **−0.437** |
| FT-Transformer, temporal | 0.035 | 0.241 | −0.057 | −0.049 |
| 1D-CNN, temporal | 0.049 | 0.314 | −0.007 | +0.214 |
| MLP, temporal | 0.063 | 0.085 | +0.072 | +0.257 |
| XGBoost, random multiclass | 0.047 | 0.137 | **−0.375** | −0.029 |
| FT-Transformer, random multiclass | 0.025 | 0.017 | −0.158 | −0.004 |
| XGBoost, random binary | 0.033 | 0.114 | −0.047 | −0.016 |

![counterfactual](../results/figures/counterfactual_cicids2017.png)

- **XGBoost on Thu–Fri is a shortcut detector.** It flags few attacks, so its overall
  flip rate is small. But 88% of the attacks it does catch are caught only through these
  four features, and swapping them alone costs 0.44 PR-AUC. Taken one at a time,
  `Init_Win_bytes_backward` accounts for almost all of it (0.863 of caught attacks,
  −0.420 PR-AUC). `Destination Port` accounts for 0.259, and `Source Port` for almost
  nothing (0.010).
- **Two of the neural models are hurt *by* the shortcuts on Thu–Fri.** Replacing the
  shortcut features with train values *raises* the 1D-CNN's and the MLP's temporal
  PR-AUC by 0.21–0.26 (the FT-Transformer's falls by 0.05). What they learned about ports and window sizes on Mon–Wed
  actively misleads them later.
- **In multiclass, a few flips are expensive.** Only 1.5–5% of predictions change, yet
  macro-F1 drops by 0.10–0.38. Macro-F1 weights every class equally, so this suggests
  the flips are concentrated in classes with few test rows, which depend on ports and
  window sizes.
- **The autoencoder flips for a different reason.** On the random split, swapping
  flips 34% of its predictions, almost all benign → attack (0.461). A benign flow with
  an attack's window size looks anomalous. That is anomaly sensitivity, not shortcut use.

## 4. Which features carry the decision: attribution

Methods, all validated on the synthetic dataset with a planted shortcut before being run
on CIC-IDS2017 (`tests/test_attribution.py`, `tests/test_counterfactual.py`):

- **Permutation importance:** macro-F1 drop when one test column is shuffled
  (50,000-row test subsample, 3 repeats).
- **SHAP:** mean |SHAP|. TreeExplainer for XGBoost (2,000 test rows); permutation
  explainer with a 100-row train background for the neural models (500 rows).
- **Single-feature probes:** a depth-3 decision tree trained on one feature at a time.
  Its test macro-F1 shows how much one feature can do alone on each split.

Permutation and SHAP use the seed-0 run of each model
([`permutation.csv`](../results/attribution/permutation.csv),
[`shap.csv`](../results/attribution/shap.csv)). Probes use all seeds
([`probe.csv`](../results/attribution/probe.csv)). Ranks below are by the overall
(`__all__`) importance on the binary task, out of 84 features.

**Random split: no single feature is needed, and many are enough.** Shuffling any one
column costs XGBoost at most 0.004 macro-F1, and the supervised neural models at most
0.06. The benign-only autoencoder is the exception: shuffling `Protocol` costs it 0.30.
Each of the ten best single features, all packet-length statistics, reaches 0.91–0.93
macro-F1 alone, and 21 of the 84 features reach 0.8. That redundancy is why dropping the
four shortcut candidates (`shortcut_removal`) changes nothing on this split.

![single-feature probes](../results/figures/top_single_feature_probe_cicids2017.png)

**Temporal split: what the models use.**

| Model | Top features by permutation (macro-F1 drop) | Shortcut candidates by SHAP rank |
|---|---|---|
| XGBoost | Total Length of Bwd Packets 0.097, Bwd Packet Length Std 0.096, Packet Length Std 0.093 | `Init_Win_bytes_backward` #2, `Destination Port` #3 |
| MLP | Packet Length Variance 0.184, Destination Port 0.044 | `Destination Port` #2 |
| 1D-CNN | Bwd Packet Length Std 0.161, Bwd Packet Length Mean 0.093 | `Destination Port` #2, `Init_Win_bytes_forward` #5 |
| FT-Transformer | Packet Length Variance 0.201, Fwd PSH Flags 0.153 | `Destination Port` #2 |
| Autoencoder | Bwd Packets/s 0.130, Protocol 0.093 | `Destination Port` #4 |

![permutation importance, temporal](../results/figures/top_permutation_cicids2017_temporal.png)

Every supervised model ranks at least one shortcut candidate in its top three by SHAP
on Thu–Fri. This agrees with the counterfactual tests in §3, where swapping those features alone
undoes 88% of the attacks XGBoost catches on Thu–Fri.

**A feature that does transfer, and is under-used.** On Thu–Fri a depth-3 tree on
`RST Flag Count` alone reaches 0.90 macro-F1 (PR-AUC 0.805), above every trained model.
The probe's scores agree across seeds to three decimals: on this split, only the
validation carve-out depends on the seed. In the data, the RST flag is set in 9–10% of
benign flows on both halves of the week, in 96% of Mon–Wed DoS flows, and in more than 99% of Thu–Fri PortScan and DDoS
flows. So "RST means attack" is learnable from the training days and holds on the test
days. The trained models rank `RST Flag Count` only #4 (FT-Transformer) to #24
(XGBoost) by SHAP on this split; their top features are packet-length statistics and
the shortcut candidates instead.

We read this as a warning about the benchmark rather than a recommended detector. The
Thu–Fri attack mix is dominated by scans and floods whose TCP behaviour is easy to
spot, and a one-feature rule would be trivial to evade. It does show that the temporal
drop isn't because the test attacks are unlearnable from Mon–Wed features.

## 5. Limitations

- **One dataset.** The cross-dataset test (CIC-IDS2017 → UNSW-NB15) was planned as a
  stretch goal and dropped. We don't claim these effects transfer to other captures.
- **No hyper-parameter search.** Every model uses defaults (zero HPO trials, equal
  for all). Tuned models could score differently on the honest splits, though tuning on
  a Mon–Wed validation set can't see Thu–Fri either.
- **`shortcut_removal` keeps the random split's rows.** Removing four features
  re-creates 34,315 cross-split duplicates. We kept the rows identical to `random` so
  the two are paired, which makes its gap a lower bound ([docs/data.md](data.md)).
- **The Thu–Fri test set is one particular attack mix.** About 78% of its attack flows
  are PortScan and DDoS, plus infiltration, botnet and web attacks; none of these types
  occur on Mon–Wed. The temporal gap measures transfer to *these* attacks, and a
  different week or capture could give a smaller or larger gap.
- **Temporal is binary only.** Several attack classes exist only on Thu–Fri, so a
  multiclass temporal score would compare different class sets.
- **Shortcut candidates are chosen a priori** (ports and initial window sizes from the
  literature). Attribution checks them but can't prove nothing else is a shortcut.
- **MLPs were not saved, so attribution uses a refit.** Refitting on a GPU landed within
  0.018 macro-F1 of the logged runs (CPU refits can be much further off); both scores
  are recorded in the attribution files.
- **Attribution covers seed 0** (permutation, SHAP), on subsamples of the test set.
  Counterfactuals and probes cover all seeds.

## References

See [docs/related_work.md](related_work.md) and [docs/data.md](data.md#licence--citation)
for full citations, including the dataset papers: Sharafaldin et al. (ICISSP 2018),
Engelen et al. (2021) and Liu et al. (2022).
