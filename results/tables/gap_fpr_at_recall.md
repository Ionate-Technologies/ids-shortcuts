### fpr_at_recall: random vs honest splits (mean ± std over seeds)

| dataset | label_mode | model | random | temporal | shortcut_removal | gap_temporal | gap_shortcut_removal |
|---|---|---|---|---|---|---|---|
| cicids2017 | binary | dummy_majority | 1.000 ± 0.000 (n=3) | 1.000 ± 0.000 (n=3) | 1.000 ± 0.000 (n=3) | 0.0 | 0.0 |
| cicids2017 | binary | dummy_stratified | 1.000 ± 0.000 (n=3) | 1.000 ± 0.000 (n=3) | 1.000 ± 0.000 (n=3) | 0.0 | 0.0 |
| cicids2017 | binary | xgb | 0.000 ± 0.000 (n=3) | 0.135 ± 0.065 (n=3) | 0.000 ± 0.000 (n=3) | -0.1345 | -0.0 |
| cicids2017 | multiclass | dummy_majority | 1.000 ± 0.000 (n=3) | – | 1.000 ± 0.000 (n=3) |  | 0.0 |
| cicids2017 | multiclass | dummy_stratified | 1.000 ± 0.000 (n=3) | – | 1.000 ± 0.000 (n=3) |  | 0.0 |
| cicids2017 | multiclass | xgb | 0.000 ± 0.000 (n=3) | – | 0.000 ± 0.000 (n=3) |  | -0.0 |
| synthetic | binary | xgb | 0.716 ± 0.010 (n=3) | 0.924 ± 0.014 (n=3) | 0.899 ± 0.008 (n=3) | -0.2082 | -0.1834 |
| synthetic | multiclass | xgb | 0.770 ± 0.069 (n=3) | 0.933 ± 0.003 (n=3) | 0.916 ± 0.039 (n=3) | -0.1628 | -0.1462 |
