### macro_f1: random vs honest splits (mean ± std over seeds)

| dataset | label_mode | model | random | temporal | shortcut_removal | gap_temporal | gap_shortcut_removal |
|---|---|---|---|---|---|---|---|
| cicids2017 | binary | dummy_majority | 0.432 ± 0.000 (n=3) | 0.390 ± 0.000 (n=3) | 0.432 ± 0.000 (n=3) | 0.0411 | 0.0 |
| cicids2017 | binary | dummy_stratified | 0.500 ± 0.001 (n=3) | 0.472 ± 0.000 (n=3) | 0.500 ± 0.001 (n=3) | 0.0276 | 0.0 |
| cicids2017 | multiclass | dummy_majority | 0.108 ± 0.000 (n=3) | – | 0.108 ± 0.000 (n=3) |  | 0.0 |
| cicids2017 | multiclass | dummy_stratified | 0.125 ± 0.000 (n=3) | – | 0.125 ± 0.000 (n=3) |  | 0.0 |
