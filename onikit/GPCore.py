# -*- coding: utf-8 -*-
"""
GPCore.py

DKL.py / HGPR.py / HDKL.py が共通で使う部品。
n ~ 100、p < 100、実験条件のダミー変数を多く含む記述子を想定している。

主な構成要素
------------
[C1] InputPreprocessor
     - 分散ゼロ列を除去
     - 値が2種類の列（ダミー変数）は 0/1 に二値化し、標準化しない
       （出現が1件だけのダミーが標準化で z ~ 10 になり、等方性カーネルの
       距離を支配する問題を避けるため）
     - それ以外の連続列は学習データの min/max で [0, 1] に正規化
     モデルの __call__ 内で毎回適用するので、モデルには「生の x」を渡せばよい。

[C2] 混合カーネル（kernel_mode="mixed"）
     GP_0..GP_11 の番号の意味（カーネル種・ARDの有無・線形項の有無）は従来の
     対応表と同じだが、その基底カーネルは「連続列」にのみ適用し、ダミー列には
     ARD 付きの指数ハミング型カーネル exp(-Σ_d δ_d / (2 l_d^2)) を割り当てる。
     両者は CoCaBO (Ru et al., ICML 2020) と同様に
         k = s1*k_cont + s2*k_cat + s3*k_cont*k_cat
     で組み合わせる。線形項（GP_0,2,4,6,8,10）は全列に対して加算する。
     kernel_mode="legacy" にすると、従来どおり全列に同じ基底カーネルを適用する。

[C3] 長さスケールの事前分布
     LogNormal(√2 + log(d)/2, √3)（Hvarfner et al., ICML 2024 の次元スケール事前分布）。
     d はそのカーネルが受け持つ次元数。入力は [0,1] 正規化済みであることが前提。

[C4] 平均関数
     通常の GP と同じ定数平均（ConstantMean）。

[C5] 学習
     ハイパーパラメータは torch.float64・L-BFGS による MAP 推定（事前分布込みの
     周辺尤度最大化）で、複数初期値から最良を選ぶ。

[C6] LOO
     厳密 GP の閉形式 LOO 予測（Rasmussen & Williams 2006, 5.4.2節）。
     異分散モデルを採用するかどうかの判定に使う。

[C7] 異分散ノイズ推定
     Kersting et al. (ICML 2007) の "most likely heteroscedastic GP" の考え方に
     基づく反復法。
       1) 等分散 GP を学習
       2) 学習点ごとに r_i = (y_i - μ_i)^2 + σ_f,i^2 を計算し、
          z_i = log r_i + 1.2704 を求める（1.2704 は E[log χ²_1] = -1.2704 の補正）
       3) z を目的変数とする「ノイズ GP」を学習（その観測ノイズは log χ²_1 の
          分散 π²/2 を中心とする事前分布）
       4) σ²_i = exp(ノイズGPの予測平均) を固定ノイズとして GP を再学習
     2)〜4) を数回繰り返す。最後に、等分散 GP と異分散 GP の LOO 対数予測密度を
     比較し、異分散側が 1点あたり loo_margin（0.05 nats）以上良く、かつ平均予測が
     崩壊していない（学習点での平均予測の標準偏差が等分散モデルの半分以上）場合にのみ
     異分散モデルを採用する。ノイズ分散は標準化 y スケールで [1e-4, 1.0] に制限する。

[C8] kernel_mode の自動選択（select_kernel_mode）
     実データで「混合」と「従来（全列共通）」の優劣が目的変数によって逆転した
     （O2 rate では従来、CO selectivity では混合が良い）ため、学習データ内の
     5-fold CV の予測二乗誤差で選ぶ。

参考文献
--------
- C. E. Rasmussen, C. K. I. Williams, Gaussian Processes for Machine Learning,
  MIT Press, 2006.
- K. Kersting, C. Plagemann, P. Pfaff, W. Burgard, "Most likely heteroscedastic
  Gaussian process regression", ICML 2007.
- B. Ru, A. S. Alvi, V. Nguyen, M. A. Osborne, S. J. Roberts, "Bayesian
  optimisation over multiple continuous and categorical inputs", ICML 2020.
- C. Hvarfner, E. O. Hellsten, L. Nardi, "Vanilla Bayesian optimization performs
  great in high dimensions", ICML 2024.
"""

import os

N = 1
os.environ["OMP_NUM_THREADS"] = str(N)
os.environ["MKL_NUM_THREADS"] = str(N)
os.environ["OPENBLAS_NUM_THREADS"] = str(N)
os.environ["NUMEXPR_NUM_THREADS"] = str(N)

import copy
import math
import warnings

import numpy as np
import torch
torch.set_num_threads(N)

import torch.nn as nn
import gpytorch
from gpytorch.kernels import (ScaleKernel, RBFKernel, MaternKernel,
                              LinearKernel, SpectralMixtureKernel)
from gpytorch.priors import LogNormalPrior
from gpytorch.utils.errors import NotPSDError

DTYPE = torch.float64
SQRT2 = math.sqrt(2.0)
SQRT3 = math.sqrt(3.0)
LOG_CHI2_1_MEAN = -1.2703628454614782   # E[log χ²_1] = ψ(1/2) + log 2
LOG_CHI2_1_VAR = math.pi ** 2 / 2.0     # Var[log χ²_1]


# =========================================================
#  ユーティリティ
# =========================================================
def parse_kernel_index(kernel):
    """1, "1", "GP_1", "DKL_1" などを int に変換する。"""
    if isinstance(kernel, (int, np.integer)):
        return int(kernel)
    s = str(kernel)
    tail = s.rsplit("_", 1)[-1]
    return int(tail)


def _as_numpy_2d(X):
    if isinstance(X, torch.Tensor):
        X = X.detach().cpu().numpy()
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    return X


# =========================================================
#  [C1] 入力前処理
# =========================================================
class InputPreprocessor:
    """
    生の x を「[連続列（[0,1]正規化）, ダミー列（0/1）]」に変換する。

    binary_as_categorical=False にすると、値が2種類の列も連続列として扱う。
    """

    def __init__(self, binary_as_categorical=True):
        self.binary_as_categorical = binary_as_categorical

    def fit(self, X):
        X = _as_numpy_2d(X)
        if np.isnan(X).any() or np.isinf(X).any():
            raise ValueError("NaN or inf detected in X")

        self.n_features_in_ = X.shape[1]
        std = X.std(axis=0)
        keep = std > 1e-12
        if not keep.any():
            raise ValueError("All features have zero variance.")
        self.dropped_cols_ = np.where(~keep)[0]

        n_unique = np.array([len(np.unique(X[:, j])) for j in range(X.shape[1])])
        is_bin = keep & (n_unique == 2) & self.binary_as_categorical
        is_cont = keep & ~is_bin

        self.cont_cols_ = np.where(is_cont)[0]
        self.bin_cols_ = np.where(is_bin)[0]
        self.d_cont = len(self.cont_cols_)
        self.d_bin = len(self.bin_cols_)
        self.d = self.d_cont + self.d_bin

        Xc = X[:, self.cont_cols_]
        self.cont_lo_ = Xc.min(axis=0) if self.d_cont else np.zeros(0)
        self.cont_scale_ = (Xc.max(axis=0) - self.cont_lo_) if self.d_cont else np.ones(0)

        if self.d_bin:
            lo = np.array([np.unique(X[:, j])[0] for j in self.bin_cols_])
            hi = np.array([np.unique(X[:, j])[1] for j in self.bin_cols_])
            self.bin_thr_ = (lo + hi) / 2.0
        else:
            self.bin_thr_ = np.zeros(0)

        self._t_cont_cols = torch.as_tensor(self.cont_cols_, dtype=torch.long)
        self._t_bin_cols = torch.as_tensor(self.bin_cols_, dtype=torch.long)
        self._t_lo = torch.as_tensor(self.cont_lo_, dtype=DTYPE)
        self._t_scale = torch.as_tensor(self.cont_scale_, dtype=DTYPE)
        self._t_thr = torch.as_tensor(self.bin_thr_, dtype=DTYPE)
        return self

    def transform(self, X):
        """生の x（numpy または tensor）-> 前処理済み tensor (float64)。"""
        X = torch.as_tensor(X, dtype=DTYPE)
        if X.dim() == 1:
            X = X.unsqueeze(-1)
        if X.shape[-1] != self.n_features_in_:
            raise ValueError(
                f"X has {X.shape[-1]} features, but the model was fitted with "
                f"{self.n_features_in_} features.")
        dev = X.device
        parts = []
        if self.d_cont:
            xc = X.index_select(-1, self._t_cont_cols.to(dev))
            parts.append((xc - self._t_lo.to(dev)) / self._t_scale.to(dev))
        if self.d_bin:
            xb = X.index_select(-1, self._t_bin_cols.to(dev))
            parts.append((xb >= self._t_thr.to(dev)).to(DTYPE))
        return torch.cat(parts, dim=-1)

    @property
    def cont_dims(self):
        return list(range(self.d_cont))

    @property
    def bin_dims(self):
        return list(range(self.d_cont, self.d))


# =========================================================
#  [C2][C3] カーネル
# =========================================================
# 番号の意味は従来の GPR_kernel 対応表と同じ
#   base : 基底カーネル (None / rbf / m05 / m15 / m25 / sm)
#   ard  : 次元ごとの長さスケールを持つか
#   lin  : 線形項を加えるか
KERNEL_TABLE = {
    0:  dict(base=None,  ard=False, lin=True),
    1:  dict(base="rbf", ard=False, lin=False),
    2:  dict(base="rbf", ard=False, lin=True),
    3:  dict(base="rbf", ard=True,  lin=False),
    4:  dict(base="rbf", ard=True,  lin=True),
    5:  dict(base="m15", ard=False, lin=False),
    6:  dict(base="m15", ard=False, lin=True),
    7:  dict(base="m05", ard=False, lin=False),
    8:  dict(base="m05", ard=False, lin=True),
    9:  dict(base="m25", ard=False, lin=False),
    10: dict(base="m25", ard=False, lin=True),
    11: dict(base="sm",  ard=True,  lin=False),
}


def _lengthscale_prior(d, ard=True):
    """ARD: Hvarfner et al. (2024) の次元スケール事前分布。
    等方性: 中央値 √d（[0,1]^d 上の距離のスケール）とした同じ幅の対数正規分布（本実装の選択）。"""
    if ard:
        return LogNormalPrior(loc=SQRT2 + 0.5 * math.log(max(d, 1)), scale=SQRT3)
    return LogNormalPrior(loc=0.5 * math.log(max(d, 1)), scale=SQRT3)


def _make_base_kernel(base, dims, ard, use_prior=True):
    """active_dims=dims 上の基底カーネル。use_prior=False のとき事前分布なし。"""
    d = len(dims)
    ard_num = d if ard else None
    prior = _lengthscale_prior(d, ard) if use_prior else None
    kw = dict(ard_num_dims=ard_num, active_dims=dims)
    if base == "rbf":
        k = RBFKernel(lengthscale_prior=prior, **kw)
    elif base == "m05":
        k = MaternKernel(nu=0.5, lengthscale_prior=prior, **kw)
    elif base == "m15":
        k = MaternKernel(nu=1.5, lengthscale_prior=prior, **kw)
    elif base == "m25":
        k = MaternKernel(nu=2.5, lengthscale_prior=prior, **kw)
    elif base == "sm":
        # machine_learning_pipeline.py の GP_11（SpectralMixtureKernel.py: SM + Matern(1.5, ARD)）に合わせる
        sm = SpectralMixtureKernel(num_mixtures=2, ard_num_dims=d, active_dims=dims)
        mat = MaternKernel(nu=1.5, ard_num_dims=d, active_dims=dims,
                           lengthscale_prior=_lengthscale_prior(d, True) if use_prior else None)
        if use_prior:
            mat.lengthscale = math.exp(_lengthscale_prior(d, True).loc.item())
        return ScaleKernel(sm) + ScaleKernel(mat)
    else:
        raise ValueError(f"Unknown base kernel: {base}")
    if prior is not None:
        k.lengthscale = math.exp(prior.loc.item())   # 事前分布の中央値で初期化
    return k


def _make_categorical_kernel(dims):
    """0/1 列上の ARD-RBF = 重み付きハミング距離の指数カーネル。"""
    k = RBFKernel(ard_num_dims=len(dims), active_dims=dims,
                  lengthscale_prior=_lengthscale_prior(len(dims)))
    k.lengthscale = math.exp(_lengthscale_prior(len(dims)).loc.item())
    return k


def _sc(k, init=1.0):
    s = ScaleKernel(k)
    s.outputscale = init
    return s


def build_covar_module(kernel_idx, prep, kernel_mode="mixed", base_override=None):
    """
    kernel_idx  : 0..11（KERNEL_TABLE）
    prep        : fit 済み InputPreprocessor
    kernel_mode : "mixed" or "legacy"
    base_override : dict(base=..., ard=..., lin=...) で表を上書き（ノイズGP用）
    """
    cfg = base_override if base_override is not None else KERNEL_TABLE[kernel_idx]
    all_dims = list(range(prep.d))
    cont, cat = prep.cont_dims, prep.bin_dims
    terms = []

    if kernel_mode not in ("mixed", "legacy"):
        raise ValueError(f"Unknown kernel_mode: {kernel_mode}")

    if cfg["base"] is not None:
        if kernel_mode == "legacy" or len(cat) == 0:
            terms.append(_sc(_make_base_kernel(cfg["base"], all_dims, cfg["ard"])))
        else:
            if len(cont) == 0:
                terms.append(_sc(_make_categorical_kernel(cat)))
            else:
                kc1 = _make_base_kernel(cfg["base"], cont, cfg["ard"])
                kc2 = _make_base_kernel(cfg["base"], cont, cfg["ard"])
                kh1 = _make_categorical_kernel(cat)
                kh2 = _make_categorical_kernel(cat)
                terms.append(_sc(kc1, 1.0))
                terms.append(_sc(kh1, 0.5))
                terms.append(_sc(kc2 * kh2, 0.5))

    if cfg["lin"]:
        terms.append(_sc(LinearKernel(active_dims=all_dims), 0.5 if terms else 1.0))

    k = terms[0]
    for t in terms[1:]:
        k = k + t
    return k


def build_latent_kernel(kernel_idx, latent_dim):
    """DKL の潜在空間 z 用カーネル（番号の意味は KERNEL_TABLE と同じ）。"""
    cfg = KERNEL_TABLE[kernel_idx]
    dims = list(range(latent_dim))
    terms = []
    if cfg["base"] is not None:
        terms.append(_sc(_make_base_kernel(cfg["base"], dims, cfg["ard"], use_prior=False), 0.1))
    if cfg["lin"]:
        terms.append(_sc(LinearKernel(active_dims=dims), 0.1))
    k = terms[0]
    for t in terms[1:]:
        k = k + t
    return k


def _init_spectral_mixture(module, x_proc, y):
    for m in module.modules():
        if isinstance(m, SpectralMixtureKernel):
            dims = m.active_dims if m.active_dims is not None else torch.arange(x_proc.shape[-1])
            try:
                m.initialize_from_data(x_proc[:, dims].detach().cpu(), y.detach().cpu())
            except Exception as e:  # SMの初期化は失敗しても致命的ではない
                warnings.warn(f"SpectralMixture init failed: {e}", RuntimeWarning)


def default_likelihood():
    lik = gpytorch.likelihoods.GaussianLikelihood(
        noise_prior=LogNormalPrior(loc=math.log(0.1), scale=1.5),
        noise_constraint=gpytorch.constraints.GreaterThan(1e-5),
    )
    lik.noise = 0.1
    return lik.to(DTYPE)


# =========================================================
#  GP モデル
# =========================================================
class _PrepCallMixin:
    """__call__ で生の x を前処理してから ExactGP に渡す。"""

    def __call__(self, *inputs, **kwargs):
        inputs = [self.prep.transform(x) for x in inputs]
        return super().__call__(*inputs, **kwargs)


class MixedGP(_PrepCallMixin, gpytorch.models.ExactGP):
    """混合カーネル + 定数平均の厳密 GP。入力は生の x。"""

    def __init__(self, train_x_raw, train_y, likelihood, prep, kernel_idx=7,
                 kernel_mode="mixed", base_override=None):
        x_proc = prep.transform(train_x_raw)
        super().__init__(x_proc, train_y, likelihood)
        self.prep = prep
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = build_covar_module(kernel_idx, prep, kernel_mode, base_override)
        _init_spectral_mixture(self.covar_module, x_proc, train_y)
        self.to(DTYPE)

    def forward(self, x):
        return gpytorch.distributions.MultivariateNormal(
            self.mean_module(x), self.covar_module(x))

    def set_train_data_raw(self, x_raw, y):
        x_proc = self.prep.transform(x_raw)
        self.set_train_data(inputs=x_proc, targets=y, strict=False)


class FeatureExtractor(nn.Sequential):
    """Linear -> SiLU を hidden_dims の数だけ重ね、最後に Linear(-> latent_dim)。
    hidden_dims=() なら隠れ層なしの線形写像。Dropout は使わない（GPCore 冒頭参照）。"""
    def __init__(self, d_in, hidden_dims, latent_dim):
        if isinstance(hidden_dims, int):
            hidden_dims = (hidden_dims,)
        layers, d = [], d_in
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.SiLU()]
            d = h
        layers.append(nn.Linear(d, latent_dim))
        super().__init__(*layers)
        for layer in self:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)


class DeepMixedGP(MixedGP):
    """
    k(x, x') = k_mixed(x, x') + k_latent(g(x), g(x'))

    生入力上の混合カーネルを残すことで、NN が役に立たない場合でも
    素の GP と同程度の性能に戻れる（k_latent の出力スケールが小さくなる）。
    """

    def __init__(self, train_x_raw, train_y, likelihood, prep, kernel_idx=7,
                 kernel_mode="mixed", latent_dim=4, hidden_dim=32,
                 use_base_kernel=True, random_state=0):
        super().__init__(train_x_raw, train_y, likelihood, prep, kernel_idx,
                         kernel_mode, None)
        torch.manual_seed(random_state)
        self.latent_dim = latent_dim
        self.use_base_kernel = use_base_kernel
        self.use_latent_kernel = True   # train_dkl が NN 不採用と判断したら False にする
        self.feature_extractor = FeatureExtractor(prep.d, hidden_dim, latent_dim).to(DTYPE)
        self.hidden_dims = hidden_dim
        self.latent_covar_module = build_latent_kernel(kernel_idx, latent_dim).to(DTYPE)
        if KERNEL_TABLE[kernel_idx]["base"] == "sm":
            with torch.no_grad():
                z0 = self.feature_extractor(self.train_inputs[0])
            _init_spectral_mixture(self.latent_covar_module, z0, train_y)

    def forward(self, x):
        if not self.use_latent_kernel:
            return gpytorch.distributions.MultivariateNormal(self.mean_module(x),
                                                             self.covar_module(x))
        z = self.feature_extractor(x)
        covar = self.latent_covar_module(z)
        if self.use_base_kernel:
            covar = self.covar_module(x) + covar
        return gpytorch.distributions.MultivariateNormal(self.mean_module(x), covar)

    def encode(self, x_raw):
        with torch.no_grad():
            return self.feature_extractor(self.prep.transform(x_raw))


# =========================================================
#  [C5] 学習
# =========================================================
def _gp_params(model, include_nn=False):
    return [p for n, p in model.named_parameters()
            if p.requires_grad and (include_nn or not n.startswith("feature_extractor"))]


def _median_heuristic_hypers(model):
    """各カーネルの長さスケールを、担当次元での学習点間距離の中央値に設定する。"""
    x = model.train_inputs[0]
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, (RBFKernel, MaternKernel)) and m.lengthscale is not None:
                dims = m.active_dims if m.active_dims is not None else torch.arange(x.shape[-1])
                xs = x[:, dims]
                dist = torch.cdist(xs, xs)
                med = dist[dist > 0].median() if (dist > 0).any() else torch.tensor(1.0, dtype=DTYPE)
                m.lengthscale = torch.full_like(m.lengthscale, float(med)).clamp(1e-2, 1e3)
            elif isinstance(m, ScaleKernel):
                m.outputscale = 0.5


def _randomize_hypers(model, gen):
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, (RBFKernel, MaternKernel)) and m.lengthscale is not None:
                prior = getattr(m, "lengthscale_prior", None)
                shape = m.lengthscale.shape
                if prior is not None:
                    z = torch.randn(shape, generator=gen, dtype=DTYPE)
                    m.lengthscale = torch.exp(prior.loc + prior.scale * z).clamp(1e-2, 1e3)
                else:
                    z = torch.randn(shape, generator=gen, dtype=DTYPE)
                    m.lengthscale = (m.lengthscale * torch.exp(z)).clamp(1e-2, 1e3)
            elif isinstance(m, ScaleKernel):
                m.outputscale = float(torch.exp(0.7 * torch.randn(1, generator=gen, dtype=DTYPE)))
        lik = model.likelihood
        if isinstance(lik, gpytorch.likelihoods.GaussianLikelihood) and \
                not isinstance(lik, gpytorch.likelihoods.FixedNoiseGaussianLikelihood):
            lik.noise = float(torch.exp(math.log(0.1) + torch.randn(1, generator=gen, dtype=DTYPE)))


def neg_mll(model, x_raw, y):
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(model.likelihood, model)
    with gpytorch.settings.cholesky_jitter(1e-6):
        return -mll(model(x_raw), y)


def fit_map(model, x_raw, y, n_restarts=3, max_iter=200, seed=0, include_nn=False):
    """L-BFGS による MAP 推定（事前分布込み周辺尤度の最大化）。
    1回目: 現在の値から / 2回目: 長さスケールを距離の中央値で初期化 / 3回目以降: 事前分布からランダム初期化。
    最も損失の小さい結果を採用する。"""
    gen = torch.Generator().manual_seed(seed)
    init_state = copy.deepcopy(model.state_dict())
    best_loss, best_state = float("inf"), None
    for r in range(max(1, n_restarts)):
        model.load_state_dict(init_state)
        if r == 1:
            _median_heuristic_hypers(model)
        elif r > 1:
            _randomize_hypers(model, gen)
        model.train()
        params = _gp_params(model, include_nn)
        opt = torch.optim.LBFGS(params, lr=1.0, max_iter=max_iter,
                                line_search_fn="strong_wolfe",
                                tolerance_grad=1e-6, tolerance_change=1e-9)

        def closure():
            opt.zero_grad()
            loss = neg_mll(model, x_raw, y)
            loss.backward()
            return loss
        try:
            opt.step(closure)
            with torch.no_grad():
                loss = neg_mll(model, x_raw, y).item()
        except (NotPSDError, RuntimeError, ValueError) as e:
            warnings.warn(f"fit_map restart {r} failed: {e}", RuntimeWarning)
            continue
        if np.isfinite(loss) and loss < best_loss:
            best_loss, best_state = loss, copy.deepcopy(model.state_dict())
    if best_state is None:
        model.load_state_dict(init_state)
        warnings.warn("All MAP restarts failed; using initial hyperparameters.", RuntimeWarning)
    else:
        model.load_state_dict(best_state)
    model.train()
    return best_loss


# =========================================================
#  [C6] LOO
# =========================================================
def loo_predictive(model, x_raw, y):
    """閉形式 LOO 予測（観測ノイズ込み）。戻り値: (mean_lpd, mu_loo, var_loo)"""
    model.train()
    with torch.no_grad(), gpytorch.settings.cholesky_jitter(1e-6):
        marg = model.likelihood(model(x_raw))
        K = marg.covariance_matrix
        m = marg.mean
        K = K + 1e-8 * torch.eye(K.shape[0], dtype=K.dtype)
        L = torch.linalg.cholesky(K)
        Kinv = torch.cholesky_inverse(L)
        alpha = Kinv @ (y - m)
        d = torch.diagonal(Kinv)
        mu = y - alpha / d
        var = 1.0 / d
        lpd = -0.5 * torch.log(2 * math.pi * var) - 0.5 * (y - mu) ** 2 / var
    return lpd.mean().item(), mu, var


# =========================================================
#  予測（チャンク処理）
# =========================================================
def predict_latent(model, x_raw, batch_size=2048):
    """潜在関数 f の事後平均・分散（観測ノイズなし）。BO / NSGA-II 用に大量候補をチャンク処理。"""
    model.eval()
    X = torch.as_tensor(_as_numpy_2d(x_raw) if not isinstance(x_raw, torch.Tensor) else x_raw,
                        dtype=DTYPE)
    mus, vars_ = [], []
    with torch.no_grad(), gpytorch.settings.cholesky_jitter(1e-6):
        for i in range(0, X.shape[0], batch_size):
            post = model(X[i:i + batch_size])
            mus.append(post.mean)
            vars_.append(post.variance.clamp_min(0.0))
    return torch.cat(mus), torch.cat(vars_)


# =========================================================
#  [C7] 異分散ノイズ推定
# =========================================================
NOISE_GP_KERNEL = dict(base="m25", ard=True, lin=False)


def _fit_noise_gp(x_raw, z, prep, seed, n_restarts=2):
    lik = gpytorch.likelihoods.GaussianLikelihood(
        noise_prior=LogNormalPrior(loc=math.log(LOG_CHI2_1_VAR), scale=0.5),
        noise_constraint=gpytorch.constraints.GreaterThan(1e-3),
    ).to(DTYPE)
    lik.noise = LOG_CHI2_1_VAR
    z_mean = z.mean()
    gp = MixedGP(x_raw, z - z_mean, lik, prep, kernel_idx=9,
                 kernel_mode="mixed", base_override=NOISE_GP_KERNEL)
    fit_map(gp, x_raw, z - z_mean, n_restarts=n_restarts, seed=seed)
    gp.z_offset = z_mean.item()
    gp.eval()
    return gp


def noise_from_noise_gp(noise_gp, x_raw, lo, hi, batch_size=2048):
    mu, _ = predict_latent(noise_gp, x_raw, batch_size)
    return torch.exp(mu + noise_gp.z_offset).clamp(lo, hi)


def fit_heteroscedastic(model, x_raw, y, prep, n_iter=3, noise_lo=1e-4, noise_hi=1.0,
                        seed=0, refit_restarts=1, select_by_loo=True, loo_margin=0.05,
                        collapse_ratio=0.5):
    """
    model : 学習済みの等分散 GP（MixedGP / DeepMixedGP）
    戻り値: dict(model=..., noise_gp=... or None, heteroscedastic=bool,
                 lpd_homo=..., lpd_hetero=...)
    """
    lpd_homo, _, _ = loo_predictive(model, x_raw, y)
    current = model
    noise_gp = None
    het_model = None
    try:
        for it in range(n_iter):
            mu, var_f = predict_latent(current, x_raw)
            r = (y - mu) ** 2 + var_f
            z = torch.log(r.clamp_min(1e-10)) - LOG_CHI2_1_MEAN
            noise_gp = _fit_noise_gp(x_raw, z, prep, seed + it)
            s2 = noise_from_noise_gp(noise_gp, x_raw, noise_lo, noise_hi)

            het_model = copy.deepcopy(current)
            het_model.likelihood = gpytorch.likelihoods.FixedNoiseGaussianLikelihood(
                noise=s2.detach().clone(), learn_additional_noise=False).to(DTYPE)
            het_model.train()
            fit_map(het_model, x_raw, y, n_restarts=refit_restarts, seed=seed + 100 + it)
            current = het_model
        lpd_het, _, _ = loo_predictive(het_model, x_raw, y)
    except (NotPSDError, RuntimeError, ValueError) as e:
        warnings.warn(f"Heteroscedastic fit failed, falling back to homoscedastic: {e}",
                      RuntimeWarning)
        return dict(model=model, noise_gp=None, heteroscedastic=False,
                    lpd_homo=lpd_homo, lpd_hetero=float("nan"))

    # 平均予測の崩壊チェック: ノイズが全てを吸収すると平均予測がほぼ定数になる
    # （v3 の HGPR でも問題になった現象）。学習点での平均予測の標準偏差が
    # 等分散モデルの collapse_ratio 倍未満なら異分散モデルは採用しない。
    mu_homo, _ = predict_latent(model, x_raw)
    mu_het, _ = predict_latent(het_model, x_raw)
    collapsed = float(mu_het.std()) < collapse_ratio * float(mu_homo.std())
    use_het = not collapsed and ((lpd_het > lpd_homo + loo_margin) or not select_by_loo)
    if use_het:
        return dict(model=het_model, noise_gp=noise_gp, heteroscedastic=True,
                    lpd_homo=lpd_homo, lpd_hetero=lpd_het)
    model.train()
    return dict(model=model, noise_gp=None, heteroscedastic=False,
                lpd_homo=lpd_homo, lpd_hetero=lpd_het)


def predict_y(model, noise_gp, x_raw, y_mean, y_std, include_noise=True,
              noise_lo=1e-4, noise_hi=2.0, batch_size=2048):
    """
    元の y スケールでの予測平均・標準偏差。
    include_noise=True : 観測 y の予測分布（潜在分散 + ノイズ分散）
    include_noise=False: 潜在関数 f の予測分布（BO の獲得関数向け）
    """
    mu, var = predict_latent(model, x_raw, batch_size)
    if include_noise:
        if noise_gp is not None:
            var = var + noise_from_noise_gp(noise_gp, x_raw, noise_lo, noise_hi, batch_size)
        else:
            var = var + model.likelihood.noise.detach().reshape(-1)[0]
    mu = mu.cpu().numpy() * y_std + y_mean
    sd = np.sqrt(var.cpu().numpy()) * y_std
    return mu, sd


def select_kernel_mode(x_raw, y, kernel_idx, n_splits=5, seed=0, n_restarts=1,
                       candidates=("mixed", "legacy")):
    """
    [C8] kernel_mode の自動選択（kernel_mode="auto" のとき使用）。
    学習データ内の K-fold CV で、各 kernel_mode の等分散 GP の予測二乗誤差を比べ、
    小さい方を返す。閉形式 LOO は全データで推定したハイパーパラメータを使うため
    柔軟なモデルに甘く、実データ（O2 rate）で CV の勝者と一致しなかったので使わない。
    戻り値: (best_mode, dict(mode -> CV MSE（標準化 y スケール）))
    """
    from sklearn.model_selection import KFold
    X = torch.as_tensor(x_raw, dtype=DTYPE)
    Y = torch.as_tensor(y, dtype=DTYPE)
    n = len(Y)
    kf = KFold(n_splits=min(n_splits, n), shuffle=True, random_state=seed)
    scores = {}
    for mode in candidates:
        sq = []
        for tr, te in kf.split(np.arange(n)):
            prep = InputPreprocessor().fit(X[tr])
            m = MixedGP(X[tr], Y[tr], default_likelihood(), prep,
                        kernel_idx=kernel_idx, kernel_mode=mode)
            fit_map(m, X[tr], Y[tr], n_restarts=n_restarts, seed=seed)
            mu, _ = predict_latent(m, X[te])
            sq.append(((Y[te] - mu) ** 2).cpu().numpy())
        scores[mode] = float(np.mean(np.concatenate(sq)))
    best = min(scores, key=scores.get)
    return best, scores


def standardize_y(y):
    y = np.asarray(y, dtype=float).ravel()
    if np.isnan(y).any() or np.isinf(y).any():
        raise ValueError("NaN or inf detected in y")
    sd = y.std()
    if sd == 0:
        raise ValueError("y is constant.")
    mu = y.mean()
    return (y - mu) / sd, mu, sd
