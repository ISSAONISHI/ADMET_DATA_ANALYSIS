# -*- coding: utf-8 -*-
"""
Heteroscedastic Gaussian Process Regression (HGPR)  v4

n ~ 100、p < 100（実験条件のダミー変数を多く含む）を想定した全面改訂版。
共通部品は GPCore.py（設計の詳細・参考文献もそちらに記載）。

v3 からの主な変更
-----------------
[H1] ノイズモデル
     v3 の NoiseGP は「生の x（p 次元）の2次多項式」で、パラメータが 2p+1 個あり、
     学習データの周辺尤度だけで最適化していたため過学習しやすかった。
     v4 では Kersting et al. (2007) の考え方に基づき、
       残差から log ノイズ分散を推定 → それを「ノイズ GP」で平滑化 →
       固定ノイズで平均 GP を再学習
     を反復する（GPCore [C7]）。
[H2] 異分散の自動判定
     最後に等分散 GP と異分散 GP の LOO 対数予測密度を比較し、異分散側が明確に
     良く（1点あたり 0.05 nats 以上）、かつ平均予測が崩壊していない場合のみ採用する
     （heteroscedastic_ 属性で確認可能）。
     注意: ノイズ GP は全学習点から推定しているため、異分散側の LOO 値は
     わずかに楽観的になる。
[H3] カーネル（GPCore [C2][C3][C8]）
     ダミー列と連続列を分けた混合カーネル / 従来どおりの全列共通カーネルを、
     学習データ内 CV で自動選択（kernel_mode="auto"）。kernel 番号（0..11）の意味は従来どおり。
[H4] 平均関数は v3 と同じ定数平均。
[H5] 学習
     Adam 30000 iter → float64・L-BFGS による MAP 推定（複数初期値）。
     乱数シードを固定（random_state）。
[H6] 予測
     predict(X, return_std=True, include_noise=False) で潜在関数 f の
     標準偏差を返す。BO の獲得関数には include_noise=False を推奨
     （ノイズが大きい領域を「不確か」として探索しにいくのを防ぐ）。
     大量候補（NSGA-II 等）はチャンク処理する（batch_size）。

インターフェース
----------------
HeteroscedasticGaussianProcessRegression(input_dim, kernel=1, ...)
    .fit(X, y)                        # X, y は元のスケールのままでよい（内部で処理）
    .predict(X, return_std=False)     # 元の y スケールで返す
v3 の fit/__init__ 引数（n_iter, lr_main, noise_degree など）は受け付けるが無視する。

NoiseGP クラスは HDKL2.py などからの import 互換のため v3 のまま残している
（このファイル内では使用しない）。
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

import torch.nn as nn
import gpytorch

try:
    from onikit.GPCore import (DTYPE, InputPreprocessor, MixedGP, default_likelihood,
                               fit_map, fit_heteroscedastic, predict_y, standardize_y,
                               parse_kernel_index, select_kernel_mode)
except ImportError:  # onikit パッケージ外から直接使う場合
    from GPCore import (DTYPE, InputPreprocessor, MixedGP, default_likelihood,
                        fit_map, fit_heteroscedastic, predict_y, standardize_y,
                        parse_kernel_index, select_kernel_mode)


_LEGACY_INIT_KEYS = {"noise_degree", "noise_penalty_weight"}
_LEGACY_FIT_KEYS = {"n_iter", "warm_start_iter", "lr_main", "lr_noise", "grad_clip",
                    "tol_grad", "check_interval", "stagnation_tol", "lr_min"}


# =========================================================
#  Heteroscedastic Gaussian Process Regression (v4)
# =========================================================
class HeteroscedasticGaussianProcessRegression:
    """
    Parameters
    ----------
    input_dim : int
        入力の列数（整合性チェックに使う）。
    kernel : int or str
        0..11（GP_0..GP_11 と同じ意味）。
    kernel_mode : {"auto", "mixed", "legacy"}
        "mixed" : ダミー列と連続列を分けた混合カーネル
        "legacy": 全列に同じ基底カーネル（v3 までと同じ扱い）
        "auto"  : 学習データ内の 5-fold CV で上の2つから選ぶ（既定）。
                  実データで、どちらが良いかが目的変数によって逆転したため。
    heteroscedastic : bool
        False にすると等分散 GP（ノイズ推定の反復を行わない）。
    n_hetero_iter : int
        ノイズ推定の反復回数。
    select_by_loo : bool
        True のとき LOO で等分散/異分散を自動選択する。
    noise_clamp_min, noise_clamp_max : float
        標準化 y スケールでの異分散ノイズ分散の下限・上限。
    n_restarts : int
        MAP 推定の初期値の数。
    """

    def __init__(self, input_dim, kernel=1, kernel_mode="auto",
                 heteroscedastic=True, n_hetero_iter=3, select_by_loo=True,
                 noise_clamp_min=1e-4, noise_clamp_max=1.0, n_restarts=3,
                 random_state=42, device="cpu", **legacy_kwargs):
        unknown = set(legacy_kwargs) - _LEGACY_INIT_KEYS
        if unknown:
            raise TypeError(f"Unexpected arguments: {sorted(unknown)}")
        if legacy_kwargs:
            warnings.warn(f"HGPR v4 ignores legacy arguments: {sorted(legacy_kwargs)}",
                          RuntimeWarning, stacklevel=2)
        self.input_dim = input_dim
        self.kernel_idx = parse_kernel_index(kernel)
        self.kernel_mode = kernel_mode
        self.heteroscedastic = heteroscedastic
        self.n_hetero_iter = n_hetero_iter
        self.select_by_loo = select_by_loo
        self.noise_clamp_min = noise_clamp_min
        self.noise_clamp_max = noise_clamp_max
        self.n_restarts = n_restarts
        self.random_state = random_state
        self.device = device  # n ~ 100 では CPU で十分なため、計算は CPU で行う

    # =========================================================
    #  FIT
    # =========================================================
    def fit(self, X, y, **legacy_fit_kwargs):
        unknown = set(legacy_fit_kwargs) - _LEGACY_FIT_KEYS
        if unknown:
            raise TypeError(f"Unexpected arguments: {sorted(unknown)}")

        X_np = np.asarray(X, dtype=float)
        if X_np.ndim != 2 or X_np.shape[1] != self.input_dim:
            raise ValueError(f"X must be 2D with {self.input_dim} columns, got {X_np.shape}")
        ys_np, self.y_mean, self.y_std = standardize_y(y)

        torch.manual_seed(self.random_state)
        if self.kernel_mode == "auto":
            self.kernel_mode_, self.kernel_mode_scores_ = select_kernel_mode(
                X_np, ys_np, self.kernel_idx, seed=self.random_state)
        else:
            self.kernel_mode_, self.kernel_mode_scores_ = self.kernel_mode, None
        self.prep_ = InputPreprocessor().fit(X_np)
        Xt = torch.as_tensor(X_np, dtype=DTYPE)
        yt = torch.as_tensor(ys_np, dtype=DTYPE)

        model = MixedGP(Xt, yt, default_likelihood(), self.prep_,
                        kernel_idx=self.kernel_idx, kernel_mode=self.kernel_mode_)
        fit_map(model, Xt, yt, n_restarts=self.n_restarts, seed=self.random_state)
        self.homo_model_ = model

        if self.heteroscedastic:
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

        # v3 互換の属性名
        self.main_model = self.model_
        self.model_.eval()
        return self

    # =========================================================
    #  PREDICT
    # =========================================================
    def predict(self, X, return_std=False, include_noise=True, batch_size=2048):
        X_np = np.asarray(X, dtype=float)
        if np.isnan(X_np).any() or np.isinf(X_np).any():
            raise ValueError("NaN or inf detected in X (HGPR.predict)")
        mu, sd = predict_y(self.model_, self.noise_gp_, X_np, self.y_mean, self.y_std,
                           include_noise=include_noise, noise_lo=self.noise_clamp_min,
                           noise_hi=self.noise_clamp_max, batch_size=batch_size)
        return (mu, sd) if return_std else mu

    def predict_noise_std(self, X):
        """観測ノイズの標準偏差（元の y スケール）。"""
        X_np = np.asarray(X, dtype=float)
        mu_y, sd_y = self.predict(X_np, return_std=True, include_noise=True)
        _, sd_f = self.predict(X_np, return_std=True, include_noise=False)
        return np.sqrt(np.clip(sd_y ** 2 - sd_f ** 2, 0, None))


# =========================================================
#  NoiseGP（v3 から変更なし。HDKL2.py 等の import 互換のために残す）
#
#  sigma2(x) = exp(log_kal + sum_d theta_d^T x^(d)) + sigma2_floor
# =========================================================
class NoiseGP(nn.Module):
    def __init__(self, train_x,
                 input_dim, degree=2,
                 sigma2_floor=1e-5):
        super().__init__()

        self.input_dim    = int(input_dim)
        self.degree       = degree
        self.sigma2_floor = sigma2_floor  # [F9] 固定定数

        # theta (degree x input_dim)
        theta = torch.zeros(degree, self.input_dim)
        nn.init.normal_(theta, mean=0.0, std=0.01)
        self.theta = nn.Parameter(theta)

        # log(k_al): k_al = exp(log_kal) > 0
        self.log_kal = nn.Parameter(torch.tensor(-4.0))

        self.register_buffer("x_min", train_x.min(dim=0).values)
        self.register_buffer("x_max", train_x.max(dim=0).values)

    def forward(self, x, clip_input=False):
        """log sigma2_hetero(x) を返す（floor加算前）。"""
        if clip_input:
            margin  = 0.2
            x_range = self.x_max - self.x_min + 1e-8
            lo = self.x_min - margin * x_range
            hi = self.x_max + margin * x_range
            x  = torch.clamp(x, lo, hi)

        Xpow = torch.stack([x ** d for d in range(1, self.degree + 1)], dim=0)
        dot  = (Xpow * self.theta[:, None, :]).sum(dim=2).sum(dim=0)
        dot  = torch.clamp(dot, -20.0, 20.0)

        return self.log_kal + dot  # log sigma2_hetero

    def sigma2_total(self, x, clip_input=False):
        """
        sigma2(x) = sigma2_hetero(x) + sigma2_floor
        [F9] sigma2_floorは（学習しない）固定の定数。
        """
        log_sigma2_hetero = self.forward(x, clip_input=clip_input)
        log_sigma2_hetero = torch.clamp(log_sigma2_hetero, min=-15.0, max=10.0)
        sigma2_hetero     = torch.exp(log_sigma2_hetero)

        return sigma2_hetero + self.sigma2_floor
