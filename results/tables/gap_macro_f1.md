### macro_f1: random vs honest splits (mean ± std over seeds)

| dataset | label_mode | model | random | temporal | shortcut_removal | gap_temporal | gap_shortcut_removal |
|---|---|---|---|---|---|---|---|
| cicids2017 | binary | autoencoder | 0.894 ± 0.006 (n=3) | 0.956 ± 0.002 (n=3) | 0.869 ± 0.014 (n=3) | -0.0621 | 0.0246 |
| cicids2017 | binary | cnn1d | 1.000 ± 0.000 (n=3) | 0.596 ± 0.016 (n=3) | 1.000 ± 0.000 (n=3) | 0.4038 | 0.0001 |
| cicids2017 | binary | dummy_majority | 0.432 ± 0.000 (n=3) | 0.390 ± 0.000 (n=3) | 0.432 ± 0.000 (n=3) | 0.0411 | 0.0 |
| cicids2017 | binary | dummy_stratified | 0.500 ± 0.001 (n=3) | 0.472 ± 0.000 (n=3) | 0.500 ± 0.001 (n=3) | 0.0276 | 0.0 |
| cicids2017 | binary | ft_transformer | 1.000 ± 0.000 (n=3) | 0.642 ± 0.004 (n=3) | 1.000 ± 0.000 (n=3) | 0.3578 | 0.0001 |
| cicids2017 | binary | mlp | 1.000 ± 0.000 (n=3) | 0.648 ± 0.001 (n=3) | 1.000 ± 0.000 (n=3) | 0.3519 | 0.0002 |
| cicids2017 | binary | xgb | 1.000 ± 0.000 (n=3) | 0.481 ± 0.069 (n=3) | 1.000 ± 0.000 (n=3) | 0.5193 | 0.0001 |
| cicids2017 | multiclass | cnn1d | 0.884 ± 0.033 (n=3) | – | 0.794 ± 0.033 (n=3) |  | 0.0907 |
| cicids2017 | multiclass | dummy_majority | 0.108 ± 0.000 (n=3) | – | 0.108 ± 0.000 (n=3) |  | 0.0 |
| cicids2017 | multiclass | dummy_stratified | 0.125 ± 0.000 (n=3) | – | 0.125 ± 0.000 (n=3) |  | 0.0 |
| cicids2017 | multiclass | ft_transformer | 0.906 ± 0.014 (n=3) | – | 0.825 ± 0.036 (n=3) |  | 0.0813 |
| cicids2017 | multiclass | mlp | 0.850 ± 0.005 (n=3) | – | 0.787 ± 0.028 (n=3) |  | 0.0635 |
| cicids2017 | multiclass | xgb | 0.983 ± 0.006 (n=3) | – | 0.964 ± 0.013 (n=3) |  | 0.0197 |
| synthetic | binary | mlp | 0.761 ± 0.015 (n=3) | 0.440 ± 0.004 (n=3) | 0.521 ± 0.016 (n=3) | 0.3206 | 0.2399 |
| synthetic | binary | xgb | 0.807 ± 0.005 (n=3) | 0.434 ± 0.001 (n=3) | 0.653 ± 0.020 (n=3) | 0.3727 | 0.1533 |
| synthetic | multiclass | mlp | 0.257 ± 0.043 (n=3) | 0.449 ± 0.017 (n=3) | 0.129 ± 0.014 (n=3) | -0.1916 | 0.1285 |
| synthetic | multiclass | xgb | 0.459 ± 0.006 (n=3) | 0.467 ± 0.000 (n=3) | 0.207 ± 0.016 (n=3) | -0.0073 | 0.2521 |
