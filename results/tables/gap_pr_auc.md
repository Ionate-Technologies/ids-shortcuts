### pr_auc: random vs honest splits (mean ± std over seeds)

| dataset | label_mode | model | random | temporal | shortcut_removal | gap_temporal | gap_shortcut_removal |
|---|---|---|---|---|---|---|---|
| cicids2017 | binary | autoencoder | 0.854 ± 0.014 (n=3) | 0.945 ± 0.006 (n=3) | 0.837 ± 0.029 (n=3) | -0.0907 | 0.0172 |
| cicids2017 | binary | cnn1d | 1.000 ± 0.000 (n=3) | 0.626 ± 0.023 (n=3) | 1.000 ± 0.000 (n=3) | 0.3741 | -0.0 |
| cicids2017 | binary | dummy_majority | 0.241 ± 0.000 (n=3) | 0.360 ± 0.000 (n=3) | 0.241 ± 0.000 (n=3) | -0.1186 | 0.0 |
| cicids2017 | binary | dummy_stratified | 0.241 ± 0.000 (n=3) | 0.360 ± 0.000 (n=3) | 0.241 ± 0.000 (n=3) | -0.1189 | 0.0 |
| cicids2017 | binary | ft_transformer | 1.000 ± 0.000 (n=3) | 0.626 ± 0.128 (n=3) | 1.000 ± 0.000 (n=3) | 0.3742 | 0.0 |
| cicids2017 | binary | mlp | 1.000 ± 0.000 (n=3) | 0.581 ± 0.007 (n=3) | 1.000 ± 0.000 (n=3) | 0.4191 | 0.0 |
| cicids2017 | binary | xgb | 1.000 ± 0.000 (n=3) | 0.953 ± 0.003 (n=3) | 1.000 ± 0.000 (n=3) | 0.0466 | 0.0 |
| cicids2017 | multiclass | cnn1d | 0.996 ± 0.004 (n=3) | – | 0.995 ± 0.003 (n=3) |  | 0.001 |
| cicids2017 | multiclass | dummy_majority | 0.241 ± 0.000 (n=3) | – | 0.241 ± 0.000 (n=3) |  | 0.0 |
| cicids2017 | multiclass | dummy_stratified | 0.241 ± 0.000 (n=3) | – | 0.241 ± 0.000 (n=3) |  | 0.0 |
| cicids2017 | multiclass | ft_transformer | 1.000 ± 0.000 (n=3) | – | 1.000 ± 0.000 (n=3) |  | -0.0 |
| cicids2017 | multiclass | mlp | 0.998 ± 0.002 (n=3) | – | 0.997 ± 0.002 (n=3) |  | 0.0007 |
| cicids2017 | multiclass | xgb | 1.000 ± 0.000 (n=3) | – | 1.000 ± 0.000 (n=3) |  | 0.0 |
| synthetic | binary | mlp | 0.676 ± 0.028 (n=3) | 0.271 ± 0.009 (n=3) | 0.257 ± 0.024 (n=3) | 0.4043 | 0.4183 |
| synthetic | binary | xgb | 0.756 ± 0.008 (n=3) | 0.369 ± 0.002 (n=3) | 0.445 ± 0.035 (n=3) | 0.3873 | 0.3119 |
| synthetic | multiclass | mlp | 0.540 ± 0.069 (n=3) | 0.333 ± 0.099 (n=3) | 0.253 ± 0.021 (n=3) | 0.2062 | 0.2868 |
| synthetic | multiclass | xgb | 0.743 ± 0.015 (n=3) | 0.362 ± 0.005 (n=3) | 0.350 ± 0.017 (n=3) | 0.3816 | 0.3932 |
