# 双击权重

`spectral_svm_f1_shadow.npz` = F1-only 双击判定模型（`infer/double_click_trial.py` 使用）。

- 训练来源：`v4_dc_prefix_models` 的 `spectral_svm_f1_shadow.npz`（seed 43, balanced）；
- 输入：205 维（4 带 motif 特征 + F1 包络特征），5 个 horizon（6/8/10/12/14 tick）；
- 决策：adaptive_f1_only，cap 336ms，threshold 见 metadata；
- 离线校准：hit 78/90、false_single 1/120、v4 负例 1；
- 必须配套 `infer/double_click_features.py` + `infer/f1_double_click_trial.py` 使用，不要单独解释权重。
