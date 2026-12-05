### pr_auc: random vs honest splits (mean ± std over seeds)

| dataset | label_mode | model | random | temporal | shortcut_removal | gap_temporal | gap_shortcut_removal |
|---|---|---|---|---|---|---|---|
| cicids2017 | binary | dummy_majority | 0.241 ± 0.000 (n=3) | 0.360 ± 0.000 (n=3) | 0.241 ± 0.000 (n=3) | -0.1186 | 0.0 |
| cicids2017 | binary | dummy_stratified | 0.241 ± 0.000 (n=3) | 0.360 ± 0.000 (n=3) | 0.241 ± 0.000 (n=3) | -0.1189 | 0.0 |
| cicids2017 | binary | xgb | 1.000 ± 0.000 (n=3) | 0.953 ± 0.003 (n=3) | 1.000 ± 0.000 (n=3) | 0.0466 | 0.0 |
| cicids2017 | multiclass | dummy_majority | 0.241 ± 0.000 (n=3) | – | 0.241 ± 0.000 (n=3) |  | 0.0 |
| cicids2017 | multiclass | dummy_stratified | 0.241 ± 0.000 (n=3) | – | 0.241 ± 0.000 (n=3) |  | 0.0 |
| cicids2017 | multiclass | xgb | 1.000 ± 0.000 (n=3) | – | 1.000 ± 0.000 (n=3) |  | 0.0 |
| synthetic | binary | xgb | 0.756 ± 0.008 (n=3) | 0.369 ± 0.002 (n=3) | 0.445 ± 0.035 (n=3) | 0.3873 | 0.3119 |
| synthetic | multiclass | xgb | 0.743 ± 0.015 (n=3) | 0.362 ± 0.005 (n=3) | 0.350 ± 0.017 (n=3) | 0.3816 | 0.3932 |
