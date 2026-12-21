# -*- coding: utf-8 -*-
"""
Deep Kernel Learning (DKL / DKL2)  v2

旧 DKL.py と DKL2.py を統合したモジュール。両者の違いは特徴抽出器の形だけなので、
arch 引数で切り替える（DKL_ARCHS）。
    arch="DKL"  : x -> Linear(d, 32) -> SiLU -> Linear(32, 4)
    arch="DKL2" : x -> Linear(d, 16)                     （隠れ層なし、旧 DKL2 相当）
旧 DKL2.py の関数名（train_dkl2 / predict_dkl2 / encode_dkl2 / DeepKernelFunction2）も
このモジュールから使える。

n ~ 100、p < 100（実験条件のダミー変数を多く含む）を想定した全面改訂版。
共通部品は GPCore.py（設計の詳細・参考文献もそちらに記載）。

構造
----
    k(x, x') = k_mixed(x, x') + k_latent(g(x), g(x'))
      k_mixed  : 生入力上のカーネル（混合 or 従来構成を学習データ内 CV で選択, GPCore [C2][C8]）
      g        : NN  Linear(d -> 32) -> SiLU -> Linear(32 -> latent_dim=4)
      k_latent : 潜在空間上のカーネル（kernel_name の番号の意味は従来どおり）

v1 からの主な変更
-----------------
[K1] 生入力カーネルとの和にした
     n ~ 100 では NN 前段の自由度が過大になりやすく、DKL の周辺尤度は
     過学習しうる（Ober, Rasmussen & van der Wilk, UAI 2021）。生入力の
     カーネルを残すことで、NN が役に立たない場合は k_latent の出力スケールが
     小さくなり、素の GP と同程度に戻れるようにした。
[K2] NN を小さく（p->32->4）、Dropout を廃止
     Dropout は学習時のカーネル行列を毎回揺らし、周辺尤度の最適化を不安定に
     するため使わない。正則化は weight_decay で行う。
[K3] 3段階の学習（Stage 2 で val NLPD が nn_accept_margin 以上改善しなければ NN は不採用）
     Stage 1: NN を初期値のまま固定し、GP ハイパーパラメータを L-BFGS で MAP 推定
              （train 分割）。
     Stage 2: NN と GP を Adam で同時学習し、val 分割の負の対数予測密度で
              early stopping。Stage 1 の状態（iter 0）も候補に含めるので、
              val 上で Stage 1 より悪いモデルは選ばれない。
     Stage 3: 学習データ全体で条件付けし直し、NN を固定して GP ハイパーパラメータを
              L-BFGS で再推定する（複数初期値。v1 は val 分のデータを予測に使っていなかった）。
[K4] float64、乱数シード固定。平均関数は v1 と同じ定数平均。

インターフェース（machine_learning_pipeline.py と互換）
------------------------------------------------------
model, likelihood = train_dkl(x_np, y_np, kernel_name="GP_7", arch="DKL")
model, likelihood = train_dkl(x_np, y_np, kernel_name="GP_9", arch="DKL2")
mean, var = predict_dkl(model, likelihood, x_np)   # include_noise=True が既定
z = encode_dkl(model, x_np)

注意
----
- v1 と同様、y は標準化済み（平均0・分散1程度）で渡すことを前提とする
  （パイプラインは標準化して渡している）。ノイズ分散の事前分布はこのスケールを想定。
- model(x) / likelihood(model(x)) は生の x をそのまま受け付ける（内部で前処理）。
- training_iter は Stage 2（Adam）の最大イテレーション数。
"""

import os

N = 1
os.environ["OMP_NUM_THREADS"] = str(N)
os.environ["MKL_NUM_THREADS"] = str(N)
os.environ["OPENBLAS_NUM_THREADS"] = str(N)
os.environ["NUMEXPR_NUM_THREADS"] = str(N)

import copy
import warnings
import numpy as np
import torch
torch.set_num_threads(N)

import gpytorch

try:
    from onikit.GPCore import (DTYPE, InputPreprocessor, DeepMixedGP, default_likelihood,
                               fit_map, neg_mll, predict_latent, parse_kernel_index,
                               _gp_params, select_kernel_mode)
except ImportError:
    from GPCore import (DTYPE, InputPreprocessor, DeepMixedGP, default_likelihood,
                        fit_map, neg_mll, predict_latent, parse_kernel_index, _gp_params,
                        select_kernel_mode)


# =========================================
# 特徴抽出器の形（arch）
# =========================================
DKL_ARCHS = {
    "DKL":  dict(hidden_dim=32, latent_dim=4),
    "DKL2": dict(hidden_dim=(), latent_dim=16),
}


def _arch_defaults(arch, hidden_dim, latent_dim):
    if arch not in DKL_ARCHS:
        raise ValueError(f"Unknown arch: {arch} (choose from {list(DKL_ARCHS)})")
    cfg = DKL_ARCHS[arch]
    return (cfg["hidden_dim"] if hidden_dim is None else hidden_dim,
            cfg["latent_dim"] if latent_dim is None else latent_dim)


# =========================================
# DKLモデル（v1 のクラス名を維持）
# =========================================
class DeepKernelFunction(DeepMixedGP):
    """
    v1 と同じ呼び出し方 DeepKernelFunction(train_x, train_y, likelihood, kernel_name, latent_dim)
    で構築できるようにした薄いラッパー。前処理器は train_x から作る。
    通常は train_dkl() を使うこと。
    """

    def __init__(self, train_x, train_y, likelihood, kernel_name="GP_1", latent_dim=None,
                 prep=None, arch="DKL", hidden_dim=None, **kwargs):
        hidden_dim, latent_dim = _arch_defaults(arch, hidden_dim, latent_dim)
        kwargs["hidden_dim"] = hidden_dim
        if prep is None:
            prep = InputPreprocessor().fit(train_x)
        train_x = torch.as_tensor(train_x, dtype=DTYPE)
        train_y = torch.as_tensor(train_y, dtype=DTYPE)
        super().__init__(train_x, train_y, likelihood.to(DTYPE), prep,
                         kernel_idx=parse_kernel_index(kernel_name),
                         latent_dim=latent_dim, **kwargs)


def _val_nlpd(model, x_val, y_val):
    """val 点の負の対数予測密度（点ごとの周辺分布の平均）。"""
    model.eval()
    with torch.no_grad(), gpytorch.settings.cholesky_jitter(1e-6):
        pred = model.likelihood(model(x_val))
        mu, var = pred.mean, pred.variance.clamp_min(1e-10)
        nlpd = 0.5 * torch.log(2 * np.pi * var) + 0.5 * (y_val - mu) ** 2 / var
    model.train()
    return nlpd.mean().item()


# =========================================
# 学習
# =========================================
def train_dkl(x_np, y_np, kernel_name="GP_1", training_iter=500, latent_dim=None,
              val_split=0.2, patience=100, random_state=42,
              kernel_mode="auto", hidden_dim=None, arch="DKL",
              lr_nn=1e-2, lr_gp=1e-2, weight_decay=1e-3, n_restarts=3,
              min_val_size=8, nn_accept_margin=0.1, verbose=False):
    """
    Parameters
    ----------
    x_np : (n, p) 生の x（標準化済みでもよい。内部で前処理する）
    y_np : (n,)   標準化済みの y
    kernel_name : "GP_0".."GP_11"（番号の意味は従来と同じ）
    training_iter : Stage 2 の最大イテレーション数（0 なら NN は初期値のまま固定）
    arch : "DKL" or "DKL2"（DKL_ARCHS）。hidden_dim / latent_dim の既定値を決める
    latent_dim : NN の出力次元（None なら arch の既定値）
    hidden_dim : 隠れ層の幅。int なら1層、タプルなら複数層、() なら隠れ層なし
                 （None なら arch の既定値）
    val_split, patience, min_val_size : Stage 2 の early stopping 設定。
        val 点数が min_val_size 未満なら Stage 2 を行わない。
    nn_accept_margin : Stage 2 の最良 val NLPD が Stage 1（NN なし）より
        この値以上（1点あたり nats）改善した場合のみ NN を採用する。
        改善しなければ潜在カーネルを外し、素の GP として扱う。
        val は 20 点前後しかなく、多数のイテレーションから最小値を選ぶと
        楽観的になるため（実データの O2 rate で NN 採用時に精度が低下した）。
    kernel_mode : "auto"（既定・学習データ内 CV で選択）, "mixed", "legacy"
    n_restarts : Stage 1 の MAP 推定の初期値の数

    Returns
    -------
    model, likelihood
        model.history に学習履歴（best_val_nlpd, best_iteration など）を格納。
    """
    x_np = np.asarray(x_np, dtype=float)
    y_np = np.asarray(y_np, dtype=float).ravel()
    if abs(y_np.mean()) > 0.5 or not (0.5 < y_np.std() < 2.0):
        warnings.warn("train_dkl expects standardized y (mean~0, std~1).",
                      RuntimeWarning, stacklevel=2)

    kernel_idx = parse_kernel_index(kernel_name)
    hidden_dim, latent_dim = _arch_defaults(arch, hidden_dim, latent_dim)
    torch.manual_seed(random_state)

    mode_scores = None
    if kernel_mode == "auto":
        # HGPR.py と同じ条件（母標準偏差で再標準化した y）で選ぶ
        kernel_mode, mode_scores = select_kernel_mode(
            x_np, (y_np - y_np.mean()) / y_np.std(), kernel_idx, seed=random_state)
    prep = InputPreprocessor().fit(x_np)
    X = torch.as_tensor(x_np, dtype=DTYPE)
    Y = torch.as_tensor(y_np, dtype=DTYPE)
    n = len(y_np)

    n_val = int(round(n * val_split))
    do_stage2 = training_iter > 0 and n_val >= min_val_size
    if do_stage2:
        perm = np.random.RandomState(random_state).permutation(n)
        tr_idx, va_idx = perm[n_val:], perm[:n_val]
    else:
        tr_idx, va_idx = np.arange(n), np.arange(0)
    X_tr, Y_tr = X[tr_idx], Y[tr_idx]
    X_va, Y_va = X[va_idx], Y[va_idx]

    model = DeepMixedGP(X_tr, Y_tr, default_likelihood(), prep, kernel_idx=kernel_idx,
                        kernel_mode=kernel_mode,
                        latent_dim=latent_dim, hidden_dim=hidden_dim,
                        random_state=random_state)

    # ----- Stage 1: NN 固定で GP ハイパーパラメータを MAP 推定 -----
    fit_map(model, X_tr, Y_tr, n_restarts=n_restarts, seed=random_state, include_nn=False)

    history = dict(arch=arch, stage2=do_stage2, best_iteration=0, best_val_nlpd=float("nan"),
                   n_iter_run=0, kernel_mode=kernel_mode, kernel_mode_scores=mode_scores)

    # ----- Stage 2: NN + GP を Adam で同時学習、val で early stopping -----
    if do_stage2:
        nn_params = list(model.feature_extractor.parameters())
        gp_params = _gp_params(model, include_nn=False)
        opt = torch.optim.Adam([
            {"params": nn_params, "lr": lr_nn, "weight_decay": weight_decay},
            {"params": gp_params, "lr": lr_gp, "weight_decay": 0.0},
        ])
        stage1_val = _val_nlpd(model, X_va, Y_va)
        best_val = stage1_val
        stage1_state = copy.deepcopy(model.state_dict())
        best_state, best_it = stage1_state, 0
        it = 0
        for it in range(1, training_iter + 1):
            model.train()
            opt.zero_grad()
            try:
                loss = neg_mll(model, X_tr, Y_tr)
                loss.backward()
            except Exception as e:  # NotPSD 等
                warnings.warn(f"DKL stage2 stopped at iter {it}: {e}", RuntimeWarning)
                break
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

            v = _val_nlpd(model, X_va, Y_va)
            if np.isfinite(v) and v < best_val:
                best_val, best_it = v, it
                best_state = copy.deepcopy(model.state_dict())
            if verbose and it % 50 == 0:
                print(f"[DKL-GP_{kernel_idx}] iter {it:4d} | train {loss.item():.4f} | "
                      f"val NLPD {v:.4f} | best {best_val:.4f}@{best_it}")
            if it - best_it > patience:
                break
        nn_used = best_it > 0 and (stage1_val - best_val) >= nn_accept_margin
        if nn_used:
            model.load_state_dict(best_state)
        else:
            model.load_state_dict(stage1_state)
            model.use_latent_kernel = False
        history.update(best_iteration=best_it, best_val_nlpd=best_val, n_iter_run=it,
                       stage1_val_nlpd=stage1_val, nn_used=nn_used)
    else:
        model.use_latent_kernel = False
        history.update(nn_used=False)

    # ----- Stage 3: 全データで条件付けし、NN 固定で GP を再推定 -----
    model.set_train_data_raw(X, Y)
    fit_map(model, X, Y, n_restarts=n_restarts, seed=random_state + 1, include_nn=False)

    model.history = history
    model.eval()
    model.likelihood.eval()
    return model, model.likelihood


# =========================================
# 予測
# =========================================
def predict_dkl(model, likelihood, x_np, include_noise=True, batch_size=2048):
    """
    Returns
    -------
    mean, var : np.ndarray
        include_noise=True  : 観測 y の予測分散（v1 と同じ）
        include_noise=False : 潜在関数 f の予測分散（BO の獲得関数向け）
    """
    mu, var = predict_latent(model, x_np, batch_size)
    if include_noise:
        var = var + likelihood.noise.detach().reshape(-1)[0]
    return mu.cpu().numpy(), var.cpu().numpy()


# =========================================
# エンコード
# =========================================
def encode_dkl(model, x_np):
    """特徴抽出器の出力（潜在変数 z）を返す。shape (n, latent_dim)"""
    model.eval()
    return model.encode(x_np).cpu().numpy()


# =========================================
# 旧 DKL2.py 互換の関数名
# =========================================
class DeepKernelFunction2(DeepKernelFunction):
    def __init__(self, train_x, train_y, likelihood, kernel_name="GP_9", latent_dim=None, **kwargs):
        kwargs.setdefault("arch", "DKL2")
        super().__init__(train_x, train_y, likelihood, kernel_name=kernel_name,
                         latent_dim=latent_dim, **kwargs)


def train_dkl2(x_np, y_np, kernel_name="GP_9", training_iter=500, latent_dim=None,
               val_split=0.2, patience=100, random_state=42, **kwargs):
    """train_dkl(arch="DKL2") と同じ。戻り値は旧 DKL2.py と同じく (model, likelihood, history)。"""
    kwargs.setdefault("arch", "DKL2")
    model, likelihood = train_dkl(x_np, y_np, kernel_name=kernel_name,
                                  training_iter=training_iter, latent_dim=latent_dim,
                                  val_split=val_split, patience=patience,
                                  random_state=random_state, **kwargs)
    history = dict(model.history)
    history["best_val_loss"] = history.get("best_val_nlpd")
    return model, likelihood, history


predict_dkl2 = predict_dkl
encode_dkl2 = encode_dkl
