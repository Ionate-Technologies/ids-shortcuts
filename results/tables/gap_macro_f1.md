### macro_f1: random vs honest splits (mean ± std over seeds)

| dataset | label_mode | model | random | temporal | shortcut_removal | gap_temporal | gap_shortcut_removal |
|---|---|---|---|---|---|---|---|
| cicids2017 | binary | dummy_majority | 0.432 ± 0.000 (n=3) | 0.390 ± 0.000 (n=3) | 0.432 ± 0.000 (n=3) | 0.0411 | 0.0 |
| cicids2017 | binary | dummy_stratified | 0.500 ± 0.001 (n=3) | 0.472 ± 0.000 (n=3) | 0.500 ± 0.001 (n=3) | 0.0276 | 0.0 |
| cicids2017 | binary | xgb | 1.000 ± 0.000 (n=3) | 0.481 ± 0.069 (n=3) | 1.000 ± 0.000 (n=3) | 0.5193 | 0.0001 |
| cicids2017 | multiclass | dummy_majority | 0.108 ± 0.000 (n=3) | – | 0.108 ± 0.000 (n=3) |  | 0.0 |
| cicids2017 | multiclass | dummy_stratified | 0.125 ± 0.000 (n=3) | – | 0.125 ± 0.000 (n=3) |  | 0.0 |
| cicids2017 | multiclass | xgb | 0.983 ± 0.006 (n=3) | – | 0.964 ± 0.013 (n=3) |  | 0.0197 |
| synthetic | binary | xgb | 0.807 ± 0.005 (n=3) | 0.434 ± 0.001 (n=3) | 0.653 ± 0.020 (n=3) | 0.3727 | 0.1533 |
| synthetic | multiclass | xgb | 0.459 ± 0.006 (n=3) | 0.467 ± 0.000 (n=3) | 0.207 ± 0.016 (n=3) | -0.0073 | 0.2521 |
