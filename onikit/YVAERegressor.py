# -*- coding: utf-8 -*-
"""
onikit/YVAERegressor.py

02_GA×YVAE最適化.py の GA で求めた最適化条件（result.json の cfg）で、
「X を標準化 → YVAE で潜在変数の平均 μ に圧縮 → 回帰モデル（GP など）で y を予測」を 1 つのモデルとして
扱うための、fit(X, y) / predict(X) を持つクラス（CVPFI などの、モデルを外から学習・予測する計算に使う）。

学習・予測の処理は GAYVAEOptimizer.fit_predict と同じ。
  - X の標準化: 学習データの平均・標準偏差（ddof=1。値が一定の列は 1）で全列を標準化
    （Research7: cfg に "x_types"（列名。onikit/XTypes.py）があれば、ダミー変数の列は標準化せず 0/1 のまま、
      YVAE にも x_types を渡す。GAYVAEOptimizer の dummy_mode="typed" と同じ）
  - YVAE: 学習データの y（変換後のスケール）を平均 0・標準偏差 1 にしたもので学習
  - 値が変わらない潜在変数は回帰モデルに渡さない
  - 回帰モデル: RegressionModelTrainer.train_model（ハイパーパラメータは model_cv_fold 分割の CV で最適化）
y は変換後のスケール（log / logit / normal）で渡す。predict も変換後のスケールで返す。

@author: Issa Onishi
"""

import contextlib
import os

import numpy as np
import pandas as pd

from onikit.machine_learning_pipeline import RegressionModelTrainer, RegressionResultOutputter
from onikit.YVAE import YVAE
from onikit.XTypes import dummy_mask, to_index_spec


class YVAERegressor:
    """
    Parameters
    ----------
    cfg : dict  02 の result.json の "cfg"（z_dim, hidden / hidden_dec（または net）, alpha, beta, lam,
                model_name を使う）
    param_dict : dict  回帰モデルのハイパーパラメータの候補（HyperParameterDictMaker。02 と同じもの）
    yvae_params : dict  YVAE の固定引数（02 の YVAE_PARAMS と同じもの）
    model_cv_fold : int  回帰モデルのハイパーパラメータ最適化の CV 分割数（02 の MODEL_CV_FOLD）
    random_state : int  YVAE のシード
    """

    def __init__(self, cfg, param_dict, yvae_params=None, model_cv_fold=5, random_state=42):
        self.cfg = cfg
        self.param_dict = param_dict
        self.yvae_params = dict(yvae_params or {})
        self.model_cv_fold = model_cv_fold
        self.random_state = random_state

    def fit(self, X, y):
        import torch
        torch.set_num_threads(1)
        X = np.asarray(X, dtype=float)
        y_t = pd.Series(np.ravel(np.asarray(y, dtype=float)))
        self.x_mean_ = X.mean(axis=0)
        sd = X.std(axis=0, ddof=1)
        self.x_std_ = np.where(sd < 1e-12, 1.0, sd)
        x_types = None
        if self.cfg.get("x_types") is not None:
            cols = list(self.cfg["columns"])
            dm = dummy_mask(self.cfg["x_types"], cols)
            self.x_mean_ = np.where(dm, 0.0, self.x_mean_)       # ダミー変数は 0/1 のまま
            self.x_std_ = np.where(dm, 1.0, self.x_std_)
            x_types = to_index_spec(self.cfg["x_types"], cols)
        x_tr = (X - self.x_mean_) / self.x_std_

        ym, ys = float(y_t.mean()), float(y_t.std())
        ys = ys if ys > 1e-12 else 1.0
        cfg = self.cfg
        if cfg.get("hidden") is not None:
            net_kw = {"hidden": tuple(cfg["hidden"]), "decoder_hidden": tuple(cfg["hidden_dec"])}
        else:
            net_kw = {"network_pattern": int(cfg["net"])}
        self.yvae_ = YVAE(input_dim=x_tr.shape[1], latent_dim=cfg["z_dim"], **net_kw,
                          alpha=cfg.get("alpha", 1.0), beta=cfg["beta"], lambda_y=cfg["lam"],
                          activation=cfg.get("activation", "relu"), x_types=x_types,
                          random_state=self.random_state, **self.yvae_params)
        self.yvae_.fit(x_tr, ((y_t - ym) / ys).to_numpy(dtype=float))

        mu = self.yvae_.encode(x_tr)
        z = pd.DataFrame(mu, columns=[f"z{i}" for i in range(mu.shape[1])])
        self.z_used_ = (z.std() > 1e-12).to_numpy()
        if not self.z_used_.any():
            raise ValueError("all latent variables are constant")
        self.z_train_ = z.loc[:, self.z_used_]
        self.y_train_t_ = y_t
        name = cfg["model_name"]
        with open(os.devnull, "w") as devnull:
            with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
                self.model_ = RegressionModelTrainer().train_model(
                    {**self.param_dict, "_seed": int(self.random_state)}, name, self.z_train_, self.y_train_t_,
                    fold=self.model_cv_fold)       # HGP などの乱数も YVAE と同じシードにする（Research7）
        if self.model_ is None:
            raise ValueError(f"train_model returned None for {name}")
        return self

    def transform(self, X):
        """X（元の単位）を潜在変数の平均 μ（回帰モデルに渡す列のみ）に変換する。"""
        X = np.asarray(X, dtype=float)
        mu = self.yvae_.encode((X - self.x_mean_) / self.x_std_)
        z = pd.DataFrame(mu, columns=[f"z{i}" for i in range(mu.shape[1])])
        return z.loc[:, self.z_used_]

    def predict(self, X):
        z = self.transform(X)
        name = self.cfg["model_name"]
        dummy = pd.Series(np.zeros(len(z)), index=z.index)
        with open(os.devnull, "w") as devnull:
            with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
                pred = RegressionResultOutputter().predict_all(
                    {name: self.model_}, [name], self.z_train_, z, self.y_train_t_, dummy)[name]
        return np.ravel(np.asarray(pred, dtype=float))
