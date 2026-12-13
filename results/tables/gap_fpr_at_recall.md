### fpr_at_recall: random vs honest splits (mean ± std over seeds)

| dataset | label_mode | model | random | temporal | shortcut_removal | gap_temporal | gap_shortcut_removal |
|---|---|---|---|---|---|---|---|
| cicids2017 | binary | autoencoder | 0.100 ± 0.013 (n=3) | 0.041 ± 0.003 (n=3) | 0.147 ± 0.025 (n=3) | 0.0592 | -0.0473 |
| cicids2017 | binary | cnn1d | 0.000 ± 0.000 (n=3) | 1.000 ± 0.000 (n=3) | 0.000 ± 0.000 (n=3) | -1.0 | -0.0 |
| cicids2017 | binary | dummy_majority | 1.000 ± 0.000 (n=3) | 1.000 ± 0.000 (n=3) | 1.000 ± 0.000 (n=3) | 0.0 | 0.0 |
| cicids2017 | binary | dummy_stratified | 1.000 ± 0.000 (n=3) | 1.000 ± 0.000 (n=3) | 1.000 ± 0.000 (n=3) | 0.0 | 0.0 |
| cicids2017 | binary | ft_transformer | 0.000 ± 0.000 (n=3) | 0.878 ± 0.188 (n=3) | 0.000 ± 0.000 (n=3) | -0.8778 | -0.0 |
| cicids2017 | binary | mlp | 0.000 ± 0.000 (n=3) | 1.000 ± 0.000 (n=3) | 0.000 ± 0.000 (n=3) | -1.0 | -0.0 |
| cicids2017 | binary | xgb | 0.000 ± 0.000 (n=3) | 0.135 ± 0.065 (n=3) | 0.000 ± 0.000 (n=3) | -0.1345 | -0.0 |
| cicids2017 | multiclass | cnn1d | 0.001 ± 0.000 (n=3) | – | 0.001 ± 0.001 (n=3) |  | -0.0004 |
| cicids2017 | multiclass | dummy_majority | 1.000 ± 0.000 (n=3) | – | 1.000 ± 0.000 (n=3) |  | 0.0 |
| cicids2017 | multiclass | dummy_stratified | 1.000 ± 0.000 (n=3) | – | 1.000 ± 0.000 (n=3) |  | 0.0 |
| cicids2017 | multiclass | ft_transformer | 0.000 ± 0.000 (n=3) | – | 0.000 ± 0.000 (n=3) |  | -0.0 |
| cicids2017 | multiclass | mlp | 0.001 ± 0.001 (n=3) | – | 0.001 ± 0.001 (n=3) |  | -0.0004 |
| cicids2017 | multiclass | xgb | 0.000 ± 0.000 (n=3) | – | 0.000 ± 0.000 (n=3) |  | -0.0 |
| synthetic | binary | mlp | 0.864 ± 0.031 (n=3) | 0.937 ± 0.018 (n=3) | 0.929 ± 0.002 (n=3) | -0.0729 | -0.0654 |
| synthetic | binary | xgb | 0.716 ± 0.010 (n=3) | 0.924 ± 0.014 (n=3) | 0.899 ± 0.008 (n=3) | -0.2082 | -0.1834 |
| synthetic | multiclass | mlp | 0.878 ± 0.045 (n=3) | 0.925 ± 0.007 (n=3) | 0.928 ± 0.010 (n=3) | -0.0473 | -0.0502 |
| synthetic | multiclass | xgb | 0.770 ± 0.069 (n=3) | 0.933 ± 0.003 (n=3) | 0.916 ± 0.039 (n=3) | -0.1628 | -0.1462 |
