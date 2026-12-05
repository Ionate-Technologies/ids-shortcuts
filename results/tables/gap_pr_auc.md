### pr_auc: random vs honest splits (mean ± std over seeds)

| dataset | label_mode | model | random | temporal | shortcut_removal | gap_temporal | gap_shortcut_removal |
|---|---|---|---|---|---|---|---|
| cicids2017 | binary | dummy_majority | 0.241 ± 0.000 (n=3) | 0.360 ± 0.000 (n=3) | 0.241 ± 0.000 (n=3) | -0.1186 | 0.0 |
| cicids2017 | binary | dummy_stratified | 0.241 ± 0.000 (n=3) | 0.360 ± 0.000 (n=3) | 0.241 ± 0.000 (n=3) | -0.1189 | 0.0 |
| cicids2017 | multiclass | dummy_majority | 0.241 ± 0.000 (n=3) | – | 0.241 ± 0.000 (n=3) |  | 0.0 |
| cicids2017 | multiclass | dummy_stratified | 0.241 ± 0.000 (n=3) | – | 0.241 ± 0.000 (n=3) |  | 0.0 |
