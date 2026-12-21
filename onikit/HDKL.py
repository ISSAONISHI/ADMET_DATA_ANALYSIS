# -*- coding: utf-8 -*-
"""
Heteroscedastic Deep Kernel Learning (HDKL / HDKL2)  v2

旧 HDKL.py と HDKL2.py を統合したモジュール。両者の違いは特徴抽出器の形だけなので、
arch 引数で切り替える（HDKL_ARCHS）。
    arch="HDKL"  : x -> 32 -> latent(4)
    arch="HDKL2" : x -> 64 -> 32 -> latent(8)   （旧 HDKL2 の 256->64->16 から縮小）
旧 HDKL2.py のクラス名 HeteroscedasticDeepKernelGaussianProcessRegression2 も
このモジュールから使える（arch="HDKL2" を既定にしたサブクラス）。

DKL.py v2（生入力の混合カーネル + 潜在空間カーネル）を平均モデルとし、
HGPR.py v4 と同じ異分散ノイズ推定（GPCore [C7]）を組み合わせたもの。
設計の詳細・参考文献は GPCore.py / DKL.py / HGPR.py を参照。

手順
----
1) y を標準化し、train_dkl() で等分散 DKL を学習
   （Stage 1: GP の MAP 推定 → Stage 2: NN+GP 同時学習・val で early stopping
    → Stage 3: 全データで条件付け・GP 再推定）
2) NN を固定したまま、残差から log ノイズ分散を推定 → ノイズ GP で平滑化 →
   固定ノイズで GP ハイパーパラメータを再推定、を反復
3) 等分散/異分散を LOO 対数予測密度で比較して自動選択

v1 からの主な変更（v1 の問題点への対応）
---------------------------------------
- v1 は warm-start を val を含む全データで行ってから train/val 分割していたため、
  val が学習に使われていた → 分割を先に行う（train_dkl 内）。
- v1 は予測時の条件付けが train 分割のみだった → 全データで条件付け（Stage 3）。
- v1 の noise 経路（別 NN + 多項式 NoiseGP）は自由度が大きすぎた → ノイズ GP に置換。
- NN を p->64->16 から p->32->4 に縮小、Dropout 廃止、float64・L-BFGS。

インターフェース（machine_learning_pipeline.py と互換）
------------------------------------------------------
HeteroscedasticDeepKernelGaussianProcessRegression(input_dim, kernel=1, ...)
    .fit(X, y)                     # 元のスケールのままでよい
    .predict(X, return_std=False)  # 元の y スケール
v1 の fit/__init__ 引数（n_iter, lr_main_nn など）は受け付けるが無視する。
"""

import os

N = 1
os.environ["OMP_NUM_THREADS"] = str(N)
os.environ["MKL_NUM_THREADS"] = str(N)
os.environ["OPENBLAS_NUM_THREADS"] = str(N)
os.environ["NUMEXPR_NUM_THREADS"] = str(N)

import warnings
import numpy as np
import torch
torch.set_num_threads(N)

try:
    from onikit.GPCore import (DTYPE, fit_heteroscedastic, predict_y, standardize_y,
                               parse_kernel_index)
    from onikit.DKL import train_dkl
except ImportError:
    from GPCore import (DTYPE, fit_heteroscedastic, predict_y, standardize_y,
                        parse_kernel_index)
    from DKL import train_dkl


_LEGACY_INIT_KEYS = {"noise_degree", "noise_penalty_weight", "dropout_p", "hidden_dims"}

HDKL_ARCHS = {
    "HDKL":  dict(hidden_dim=(32,), latent_dim=4),
    "HDKL2": dict(hidden_dim=(64, 32), latent_dim=8),
}
_LEGACY_FIT_KEYS = {"n_iter", "warm_start_iter", "phase2_iter", "lr_main_nn", "lr_main_gp",
                    "lr_noise_nn", "lr_noise_gp", "wd_nn", "grad_clip", "tol_grad",
                    "check_interval", "stagnation_tol", "lr_min"}


class HeteroscedasticDeepKernelGaussianProcessRegression:
    """
    Parameters
    ----------
    input_dim : int
    kernel : int or str            0..11（GP_0..GP_11 と同じ意味）
    kernel_mode : {"auto", "mixed", "legacy"}（既定 "auto"、HGPR.py 参照）
    arch : "HDKL" or "HDKL2"（HDKL_ARCHS）。hidden_dim / latent_dim の既定値を決める
    latent_dim : NN の出力次元（None なら arch の既定値）
    hidden_dim : 隠れ層の幅（int / タプル / ()、None なら arch の既定値）
    training_iter, val_split, patience : train_dkl の Stage 2 の設定
    heteroscedastic, n_hetero_iter, select_by_loo : HGPR.py と同じ
    noise_clamp_min, noise_clamp_max : 標準化 y スケールでのノイズ分散の下限・上限
    """

    def __init__(self, input_dim, kernel=1, kernel_mode="auto", arch="HDKL",
                 latent_dim=None, hidden_dim=None, training_iter=500, val_split=0.2,
                 patience=100, heteroscedastic=True, n_hetero_iter=3, select_by_loo=True,
                 noise_clamp_min=1e-4, noise_clamp_max=1.0, n_restarts=3,
                 random_state=42, device="cpu", **legacy_kwargs):
        unknown = set(legacy_kwargs) - _LEGACY_INIT_KEYS
        if unknown:
            raise TypeError(f"Unexpected arguments: {sorted(unknown)}")
        if hidden_dim is None and "hidden_dims" in legacy_kwargs:   # 旧 HDKL2 の引数名
            hidden_dim = tuple(legacy_kwargs.pop("hidden_dims"))
        if legacy_kwargs:
            warnings.warn(f"HDKL v2 ignores legacy arguments: {sorted(legacy_kwargs)}",
                          RuntimeWarning, stacklevel=2)
        if arch not in HDKL_ARCHS:
            raise ValueError(f"Unknown arch: {arch} (choose from {list(HDKL_ARCHS)})")
        self.arch = arch
        hidden_dim = HDKL_ARCHS[arch]["hidden_dim"] if hidden_dim is None else hidden_dim
        latent_dim = HDKL_ARCHS[arch]["latent_dim"] if latent_dim is None else latent_dim
        self.input_dim = input_dim
        self.kernel_idx = parse_kernel_index(kernel)
        self.kernel_mode = kernel_mode
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.training_iter = training_iter
        self.val_split = val_split
        self.patience = patience
        self.heteroscedastic = heteroscedastic
        self.n_hetero_iter = n_hetero_iter
        self.select_by_loo = select_by_loo
        self.noise_clamp_min = noise_clamp_min
        self.noise_clamp_max = noise_clamp_max
        self.n_restarts = n_restarts
        self.random_state = random_state
        self.device = device

    def fit(self, X, y, **legacy_fit_kwargs):
        unknown = set(legacy_fit_kwargs) - _LEGACY_FIT_KEYS
        if unknown:
            raise TypeError(f"Unexpected arguments: {sorted(unknown)}")

        X_np = np.asarray(X, dtype=float)
        if X_np.ndim != 2 or X_np.shape[1] != self.input_dim:
            raise ValueError(f"X must be 2D with {self.input_dim} columns, got {X_np.shape}")
        if np.isnan(X_np).any() or np.isinf(X_np).any():
            raise ValueError("NaN or inf detected in X")
        ys_np, self.y_mean, self.y_std = standardize_y(y)

        model, _ = train_dkl(X_np, ys_np, kernel_name=self.kernel_idx,
                             training_iter=self.training_iter, latent_dim=self.latent_dim,
                             hidden_dim=self.hidden_dim, val_split=self.val_split,
                             patience=self.patience, random_state=self.random_state,
                             kernel_mode=self.kernel_mode,
                             n_restarts=self.n_restarts)
        self.homo_model_ = model
        self.prep_ = model.prep
        self.history_ = model.history

        if self.heteroscedastic:
            Xt = torch.as_tensor(X_np, dtype=DTYPE)
            yt = torch.as_tensor(ys_np, dtype=DTYPE)
            res = fit_heteroscedastic(model, Xt, yt, self.prep_, n_iter=self.n_hetero_iter,
                                      noise_lo=self.noise_clamp_min,
                                      noise_hi=self.noise_clamp_max,
                                      seed=self.random_state,
                                      select_by_loo=self.select_by_loo)
            self.model_ = res["model"]
            self.noise_gp_ = res["noise_gp"]
            self.heteroscedastic_ = res["heteroscedastic"]
            self.loo_lpd_ = dict(homo=res["lpd_homo"], hetero=res["lpd_hetero"])
        else:
            self.model_, self.noise_gp_, self.heteroscedastic_ = model, None, False
            self.loo_lpd_ = None

        self.mean_model = self.model_   # v1 互換の属性名
        self.model_.eval()
        return self

    def predict(self, X, return_std=False, include_noise=True, batch_size=2048):
        X_np = np.asarray(X, dtype=float)
        if np.isnan(X_np).any() or np.isinf(X_np).any():
            raise ValueError("NaN or inf detected in X (HDKL.predict)")
        mu, sd = predict_y(self.model_, self.noise_gp_, X_np, self.y_mean, self.y_std,
                           include_noise=include_noise, noise_lo=self.noise_clamp_min,
                           noise_hi=self.noise_clamp_max, batch_size=batch_size)
        return (mu, sd) if return_std else mu

    def encode(self, X):
        """平均モデルの潜在変数 z。"""
        return self.model_.encode(np.asarray(X, dtype=float)).cpu().numpy()


# =========================================================
#  旧 HDKL2.py 互換のクラス名
# =========================================================
class HeteroscedasticDeepKernelGaussianProcessRegression2(
        HeteroscedasticDeepKernelGaussianProcessRegression):
    """arch="HDKL2" を既定にしたもの。"""

    def __init__(self, input_dim, kernel=1, **kwargs):
        kwargs.setdefault("arch", "HDKL2")
        super().__init__(input_dim, kernel=kernel, **kwargs)
