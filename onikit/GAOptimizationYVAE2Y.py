# -*- coding: utf-8 -*-
"""
GAOptimizationYVAE2Y.py

1 つの YVAE（潜在変数 z を共有）で 2 つの目的変数（O2 rate と CO selectivity）を予測するモデルの条件・記述子を、
NSGA-II（2 目的: 2 つの r2DCV を同時に最大化）で最適化する。
GAOptimizationYVAE.py の GAYVAEOptimizer を継承し、変数選択・ネットワーク構造（free）のデコード・x の標準化は
そのまま使う（GAOptimizationYVAE.py・GeneticAlgorithm.py は変更しない）。

モデル
------
  X（標準化）→ YVAE（y_dim=2。回帰器は z → (y1, y2) の線形回帰）→ z の平均 μ
  → y ごとに回帰モデル（GP / HGP。y ごとに別のモデル・別のハイパーパラメータ）で y を予測。
  YVAE の損失 = alpha × 再構成誤差 + beta × KL + Σ_j lam_j × (y_j の二乗誤差の平均)
  （y_j は変換後に学習側の平均・標準偏差で標準化したもの）。

染色体（GAOptimizationYVAE.py と同じ書き方。全て float で、整数・離散値は floor / 丸めでデコード）
------------------------------------------------------------------------------------------
[ブロック1: 変数選択]  b_0 ... b_(n_normal-1)、cat_gene（GAOptimizationYVAE.py と同じ）
[ブロック2: YVAE の条件]
    n_layers, h1..h{max_hidden_layers}, n_layers_dec, hd1..hd{max_hidden_layers}（network_search="free" と同じ）
    act     : 活性化関数（activations の中から floor で選ぶ。候補が 1 つなら遺伝子なし）
    alpha   : alpha_range（0.1 刻み）  再構成誤差の重み
    beta    : beta_range（0.1 刻み）
    lam_{y} : lam_range（0.1 刻み）  y ごとの y 損失の重み（y の数だけ）
[ブロック3: モデル・データ]
    model_{y}     : y ごとの回帰モデル（model_candidates の中から floor で選ぶ。候補が 1 つなら遺伝子なし）
    pattern       : 記述子パターン（パターンが 1 つなら遺伝子なし）
    transform_{y} : y ごとの変換（transforms[y] の中から floor で選ぶ。変換が 1 つなら遺伝子なし）
latent_dim は固定（既定 2）。隠れ層のユニット数は latent_dim より大きくする（GAOptimizationYVAE.py と同じ）。

適合度（2 目的）
----------------
  (r2DCV(y1), r2DCV(y2))。cv_fold 分割（KFold, shuffle=True, random_state=split_seed）は全個体で共通。
  分割ごとに学習側だけで YVAE と回帰モデルを学習し、テスト側を予測する。r2 は元のスケール。
  デコードできない・計算に失敗した個体は (BAD_FITNESS, BAD_FITNESS)。
  fitness_seeds（2026-11-02 追加）を渡すと、YVAE のシードごとに計算し、y ごとの r2 の平均を適合度にする
  （GAOptimizationYVAE.py と同じ。recon_r2_min の判定も再構成の r2 のシードの平均で行う）。
  recon_r2_min を指定したときは、テスト側の再構成の r2（全変数をまとめた値。recon_overall_r2）が
  recon_r2_min 未満の個体も (BAD_FITNESS, BAD_FITNESS) にする（既定 None = 制約なし）。

適合度（3 目的。recon_objective=True。2026-11-02 追加）
----------------
  (r2DCV(y1), r2DCV(y2), 再構成の r2)。再構成の r2 は、各分割のテスト側の再構成 X'（元の単位）を連結し、
  recon_scores の全変数をまとめた r2（各変数を標準化してからまとめて計算）で求める。
  fitness_seeds を渡したときは、3 つともシードの平均。失敗した個体は (BAD_FITNESS,) × 3。
  パレート解の entry には "recon_score"（= 再構成の r2）と "recon_r2" が加わる。

NSGA-II
-------
  初期集団（population_size）→ 各世代:
    親の選択: 2 個体をランダムに選び、非劣ランクが小さい方（同じなら混雑距離が大きい方）を選ぶ（二項トーナメント）
    交叉: ブロック内で遺伝子ごとに 50% で入れ替える（GAOptimizationYVAE.py と同じ）を crossover_prob で
    変異: 多項式境界変異（mutation_prob）+ リセット変異（GeneticAlgorithm.py と同じく 0.05 → 0.01 に減らす）
    次世代: 親 + 子 から tools.selNSGA2 で population_size 個体を選ぶ（エリート保存）
  パレート解の保存: これまでに評価した全ての条件（重複は 1 つ）の中の非劣解を保持する。
  早期停止: パレート解（条件の集合）が early_stopping_rounds 世代連続で変わらなければ止める。
           early_stopping_tol を指定したとき（2026-11-11 追加）は、パレート解のハイパーボリューム（HV）で判定する:
           HV が、最後に改善と判定した世代の HV の (1 + early_stopping_tol) 倍を超えない世代が
           early_stopping_rounds 世代連続したら止める（= early_stopping_rounds 世代での HV の改善が
           early_stopping_tol の割合未満）。パレート解は全世代の非劣解のアーカイブなので HV は減らない。
           基準点（全ての目的で最大化。これより悪い側は HV に入れない）:
             y の r2DCV → 0（r2 が 0 以下の解は HV に寄与しない）
             3 つ目の目的（再構成）→ Gen 0 のパレート解の最小値 − 0.1 ×（最大値 − 最小値）
             基準点は Gen 0 で決めてチェックポイントに保存し、途中から再開しても変えない
             （古いチェックポイントから再開するときは、そのときのパレート解から同じ式で決める）。
  多様性の維持（2026-11-02 追加。GAOptimizationYVAE.py の「多様性の維持」と同じ）:
    bit_flip_prob を指定すると、変数選択の遺伝子をビット反転で変異させる。
    immigrant_diversity を指定すると、次世代の集団の diversity がそれを下回ったとき、
    selNSGA2 の順で後ろ（非劣ランクが悪い）immigrant_frac の個体をランダムな個体に入れ替える
    （パレート解の保存（アーカイブ）は別に持っているので、良い解は失われない）。

最終解の選び方（select_final。method で選ぶ）
------------------------------
  method="maximin"（既定。2026-11-02 追加）
    1. 全ての y で r2DCV が最大の解（どの解よりも優れている解）があれば、それを選ぶ。
    2. 無ければ、y ごとに 比 = r2DCV / baseline_r2[y] を計算し、比の最小値が最大の解を選ぶ
       （どの y も baseline から一番離れない解。同じなら、比の和が大きい解）。
       baseline_r2 が無いときは、パレート解の中の y ごとの最大の r2DCV を baseline の代わりに使う。
    baseline_met は、選んだ解が全ての y で baseline_r2 を上回るとき True
    （上回る解があれば、比の最小値が 1 を超えるので必ずその中から選ばれる）。
  method="rank_sum"（以前の版）
    1. パレート解のうち、全ての y で r2DCV が baseline_r2（単独モデルの最良値）を上回る解に絞る。
       該当が無ければ、全てのパレート解を対象にする（baseline_met=False として記録する）。
    2. その中に、全ての y で r2DCV が最大の解（どの解よりも優れている解）があれば、それを選ぶ。
    3. 無ければ、y ごとに r2DCV の順位（1 = 最良）を付け、順位の和が最小の解を選ぶ
       （同じなら、2 つの r2DCV の小さい方が大きい解）。
  3 目的（recon_objective=True）のときは、再構成の r2 も目的の 1 つとして比べる:
    maximin は、比ではなく 差 = 値 − 基準値 の最小値が最大の解（同じなら差の和が大きい解）を選ぶ
    （再構成の r2 は 0 以下にもなり比が使えないため。差なら 3 つとも r2 の単位で比べられる）。
    基準値は y が baseline_r2、再構成の r2 が recon_baseline（None ならパレート解の中の再構成の r2 の最大値）。
    rank_sum は再構成の r2 の順位も足す。baseline_r2 での絞り込み・baseline_met は y だけで判定する。

適合度のキャッシュ・チェックポイントは GAOptimizationYVAE.py と同じ考え方（{checkpoint_path}.fitness_cache.pkl）。

Research7 の変更（2026-11-10。引数で切り替える。既定は以前の版と同じ）
--------------------
  split_per_seed, dummy_mode : GAOptimizationYVAE.py と同じ（シードごとに分割・YVAE・回帰モデルの乱数を変える、
                               ダミー変数を 0/1 のまま YVAE に入れる）。
  recon_metric="mse"         : 3 つ目の目的を「再構成した X 全体の MSE（最小化）」にする。MSE は学習に使ったスケール
                               （連続変数は学習側で標準化した値、ダミー変数は出力の確率と 0/1 の差）で、各分割のテスト側の
                               全ての要素の二乗誤差の平均（fitness_seeds があればシードの平均）。
                               NSGA-II の内部では −MSE を最大化する（目的の値 recon_score = −MSE）。
                               パレート解の entry には "recon_mse"（正の値）も入る。
                               "r2"（既定）は以前の版と同じ（再構成の r2 を最大化。entry には "recon_r2"）。
  最終解の選び方（maximin の差）は、どちらも recon_score（大きいほど良い）で比べる。
"""

import contextlib
import os
import pickle
import random
import time

import numpy as np
import pandas as pd
from deap import base, tools
from scipy.stats import beta as beta_dist
from scipy.stats import rankdata
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

from onikit.GAOptimizationYVAE import (GAYVAEOptimizer, _floor_gene, parallel_with_retry, make_mutate,
                                      selection_diversity)
from onikit.machine_learning_pipeline import RegressionModelTrainer, RegressionResultOutputter
from onikit.YVAE import YVAE, ACTIVATIONS

BAD_FITNESS = -1.0e6


# =============================================================================
# 個体・適合度のクラス（GAOptimizationYVAE.py と同じ理由で、モジュールの普通のクラスとして定義する）
# =============================================================================
class Fitness2Max(base.Fitness):
    weights = (1.0, 1.0)


class Individual2Y(list):
    def __init__(self, iterable=()):
        super().__init__(iterable)
        self.fitness = Fitness2Max()


class Fitness3Max(base.Fitness):
    weights = (1.0, 1.0, 1.0)


class Individual3Y(list):
    """3 目的（2 つの y の r2 + 再構成の r2）の個体。"""
    def __init__(self, iterable=()):
        super().__init__(iterable)
        self.fitness = Fitness3Max()


# =============================================================================
# 名前・指標
# =============================================================================
def config_label_2y(cfg):
    """例: YVAE2Y_z2_net66-64-2-8-66_al2.3_be0.1_lam1.7-3.0_relu_GP_3-GP_5_descvol4_maceuma
    （lam・モデルは cfg["y_names"] の順）"""
    pattern = str(cfg["pattern"]).replace("desc_vol", "descvol")
    lams = "-".join(f"{cfg['lams'][y]:.1f}" for y in cfg["y_names"])
    models = "-".join(cfg["model_names"][y] for y in cfg["y_names"])
    return (f"YVAE2Y_z{cfg['z_dim']}_net{cfg['net']}_al{cfg['alpha']:.1f}_be{cfg['beta']:.1f}_"
            f"lam{lams}_{cfg['activation']}_{models}_{pattern}")


def recon_scores(x_true, x_hat, scale_mean=None, scale_std=None):
    """再構成の指標。x_true, x_hat: 同じ形の DataFrame（元の単位）。
    戻り値: (変数ごとの r2 の Series, 全変数をまとめた r2)
      変数ごとの r2: 元の単位で計算（値が一定の変数は NaN）。
      全変数をまとめた r2: 各変数を scale_mean・scale_std（既定は x_true の平均・標準偏差）で標準化してから、
                          全ての値をまとめて 1 - Σ誤差² / Σ(値 - 変数の平均)² で計算（変数の単位の違いに影響されない）。"""
    xt = x_true.to_numpy(dtype=float)
    xh = x_hat.to_numpy(dtype=float)
    per = {}
    for j, c in enumerate(x_true.columns):
        per[c] = float(r2_score(xt[:, j], xh[:, j])) if np.std(xt[:, j]) > 1e-12 else np.nan
    m = xt.mean(axis=0) if scale_mean is None else np.asarray(scale_mean, dtype=float)
    s = xt.std(axis=0, ddof=1) if scale_std is None else np.asarray(scale_std, dtype=float)
    s = np.where(s < 1e-12, 1.0, s)
    zt, zh = (xt - m) / s, (xh - m) / s
    ok = np.std(xt, axis=0) > 1e-12
    sse = float(((zt[:, ok] - zh[:, ok]) ** 2).sum())
    sst = float(((zt[:, ok] - zt[:, ok].mean(axis=0)) ** 2).sum())
    overall = 1.0 - sse / sst if sst > 0 else np.nan
    return pd.Series(per, name="r2"), overall


SELECTION_METHODS = ("maximin", "rank_sum")


RECON = "recon"      # select_final で再構成の r2 を表す目的の名前


def _objectives(entries, y_names):
    """最終解の選び方で比べる目的の名前（y の名前 + 再構成の目的があれば RECON）。"""
    return list(y_names) + ([RECON] if entries and "recon_score" in entries[0] else [])


def _val(e, name):
    """再構成の目的は recon_score（大きいほど良い。r2 ならその値、MSE なら −MSE）。"""
    return e["recon_score"] if name == RECON else e["r2"][name]


def maximin_scores(entries, y_names, baseline_r2=None, recon_baseline=None):
    """各 entry の (最小値, 和)。
    2 目的（entry に recon_score が無い）: 比 = r2 / 基準値 の最小値と和。
    3 目的（entry に recon_score がある）: 差 = 値 − 基準値 の最小値と和
      （再構成の r2 は 0 以下にもなり比が使えないため。差なら 3 つとも r2 の単位で比べられる）。
    基準値: y は baseline_r2[y]（無ければパレート解の中の最大値）、
            再構成の目的は recon_baseline（recon_score の単位。None ならパレート解の中の最大値）。"""
    names = _objectives(entries, y_names)
    use_gap = RECON in names
    ref = {}
    for nm in names:
        given = recon_baseline if nm == RECON else (baseline_r2 or {}).get(nm)
        ref[nm] = float(given) if given is not None else max(_val(e, nm) for e in entries)
        if not use_gap and not ref[nm] > 0:
            raise ValueError(f"maximin: {nm} の基準値が正ではありません ({ref[nm]})")
    if use_gap:
        vals = [[_val(e, nm) - ref[nm] for nm in names] for e in entries]
    else:
        vals = [[_val(e, nm) / ref[nm] for nm in names] for e in entries]
    return [(min(r), sum(r)) for r in vals]


def select_final(entries, y_names, baseline_r2=None, method="maximin", recon_baseline=None):
    """最終解を選ぶ（docstring 冒頭「最終解の選び方」）。
    entries: [{"r2": {y: 値}, ["recon_score": 値], ...}, ...]（パレート解）。
    recon_score がある（3 目的の）ときは、再構成の目的も 1 つとして同じように比べる
    （maximin: 差 = recon_score − recon_baseline（None ならパレート解の中の最大値）、rank_sum: 順位を足す）。
    baseline_met は y だけで判定する。
    戻り値: (選んだ entry の位置, 理由の文字列, baseline_met)"""
    if not entries:
        raise ValueError("entries is empty")
    if method not in SELECTION_METHODS:
        raise ValueError(f"method must be one of {SELECTION_METHODS}: {method}")
    names = _objectives(entries, y_names)

    def beats(i):
        return all(entries[i]["r2"][y] > baseline_r2[y] for y in y_names if y in baseline_r2)

    if method == "maximin":
        idx = list(range(len(entries)))
        best = {nm: max(_val(entries[i], nm) for i in idx) for nm in names}
        both = [i for i in idx if all(_val(entries[i], nm) >= best[nm] for nm in names)]
        if both:
            k, reason = both[0], "best_in_all_y"
        else:
            sc = maximin_scores(entries, y_names, baseline_r2, recon_baseline)
            k, reason = max(idx, key=lambda i: (sc[i][0], sc[i][1])), "maximin"
        met = beats(k) if baseline_r2 else True
        return k, reason, met

    # method == "rank_sum"（以前の版）
    idx = list(range(len(entries)))
    met = True
    if baseline_r2:
        ok = [i for i in idx if beats(i)]
        if ok:
            idx = ok
        else:
            met = False
    best = {nm: max(_val(entries[i], nm) for i in idx) for nm in names}
    both = [i for i in idx if all(_val(entries[i], nm) >= best[nm] for nm in names)]
    if both:
        return both[0], "best_in_all_y", met
    ranks = np.zeros(len(idx))
    for nm in names:
        vals = np.array([_val(entries[i], nm) for i in idx], dtype=float)
        ranks += rankdata(-vals, method="min")
    mins = np.array([min(_val(entries[i], nm) for nm in names) for i in idx], dtype=float)
    order = sorted(range(len(idx)), key=lambda a: (ranks[a], -mins[a]))
    return idx[order[0]], "min_rank_sum", met


def _dominates(a, b):
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def _hv2d(pts, ref):
    """2 目的（最大化）のハイパーボリューム。pts は ref より全ての目的で大きい点の配列（n × 2）。"""
    if len(pts) == 0:
        return 0.0
    pts = pts[np.argsort(-pts[:, 0])]
    area, max_y = 0.0, ref[1]
    for i in range(len(pts)):
        max_y = max(max_y, pts[i, 1])
        x_next = pts[i + 1, 0] if i + 1 < len(pts) else ref[0]
        area += (pts[i, 0] - x_next) * (max_y - ref[1])
    return float(area)


def hypervolume_max(points, ref):
    """全ての目的を最大化するときのハイパーボリューム（2 目的・3 目的）。ref より悪い側の点は除く。
    3 目的は 3 つ目の目的の値で切り分け、各区間の 2 目的の面積 × 区間の幅を足す（厳密な値）。"""
    pts = np.asarray(points, dtype=float).reshape(-1, len(ref))
    ref = np.asarray(ref, dtype=float)
    pts = pts[np.all(pts > ref, axis=1)]
    if len(pts) == 0:
        return 0.0
    if len(ref) == 2:
        return _hv2d(pts, ref)
    if len(ref) != 3:
        raise ValueError("hypervolume_max は 2 目的・3 目的だけ")
    levels = np.sort(np.unique(pts[:, 2]))[::-1]          # 3 つ目の目的の値（大きい順）
    vol = 0.0
    for i, lv in enumerate(levels):
        nxt = levels[i + 1] if i + 1 < len(levels) else ref[2]
        vol += _hv2d(pts[pts[:, 2] >= lv][:, :2], ref[:2]) * (lv - nxt)
    return float(vol)


# =============================================================================
# 最適化クラス
# =============================================================================
class GAYVAE2YOptimizer(GAYVAEOptimizer):
    """
    Parameters
    ----------
    tables : dict[str, DataFrame]
        {記述子パターン名: X}。全て y_df と同じ index・同じ行順。
    y_df : DataFrame
        元のスケールの目的変数（列 = y の名前。例: ["O2_rate", "CO_selectivity"]）。
    transforms : dict[str, list[str]]
        y ごとに探索する変換（例: {"O2_rate": ["normal"], "CO_selectivity": ["log", "logit"]}）。
    model_candidates : list[str]
        回帰モデル名の候補（y ごとに、この中から遺伝子で選ぶ）。
    latent_dim : int
        潜在変数の次元数（固定。既定 2）。
    activations : list[str]
        隠れ層の活性化関数の候補（YVAE.ACTIVATIONS のキー。既定 ["relu"]）。
    recon_r2_min : float or None
        再構成の r2（テスト側、全変数をまとめた値）の下限。None なら制約なし。
    recon_objective : bool
        True なら再構成の r2 を 3 つ目の目的にする（docstring 冒頭「適合度（3 目的）」）。既定 False（2 目的）。
    その他は GAYVAEOptimizer と同じ（network_search は "free" 固定、n_elites は使わない）。
    """

    def __init__(self, tables, y_df, y_transform_fn, y_inverse_fn, transforms, param_dict,
                 normal_select_variables=None, category_groups=None, model_candidates=None,
                 latent_dim=2, activations=("relu",), max_hidden_layers=None,
                 alpha_range=(1.0, 5.0), beta_range=(0.1, 5.0), lam_range=(0.1, 5.0),
                 yvae_params=None, sample_idx=None, cv_fold=10, split_seed=None, model_cv_fold=5,
                 population_size=100, n_generations=150, crossover_prob=0.5, mutation_prob=0.2,
                 n_jobs=None, random_state=42, early_stopping_rounds=30, recon_r2_min=None,
                 fitness_seeds=None, recon_objective=False,
                 bit_flip_prob=None, immigrant_diversity=None, immigrant_frac=0.3,
                 split_per_seed=False, dummy_mode="standardize", recon_metric="r2", early_stopping_tol=None):
        y_df = pd.DataFrame(y_df)
        self.early_stopping_tol = None if early_stopping_tol is None else float(early_stopping_tol)
        if y_df.shape[1] < 2:
            raise ValueError("y_df には 2 つ以上の目的変数の列が必要です")
        self.y_names = [str(c) for c in y_df.columns]
        self.y_df = y_df.copy()
        self.transforms_by_y = {y: list(transforms[y]) for y in self.y_names}
        self.activations = [str(a) for a in activations]
        bad = [a for a in self.activations if a not in ACTIVATIONS]
        if bad or not self.activations:
            raise ValueError(f"activations は {list(ACTIVATIONS)} から選んでください: {bad}")
        self.recon_r2_min = None if recon_r2_min is None else float(recon_r2_min)
        self.recon_objective = bool(recon_objective)
        if recon_metric not in ("r2", "mse"):
            raise ValueError('recon_metric must be "r2" or "mse"')
        self.recon_metric = recon_metric
        self.n_obj = len(self.y_names) + (1 if self.recon_objective else 0)
        if self.recon_objective and len(self.y_names) != 2:
            raise ValueError("recon_objective=True は y が 2 つのときだけ使えます")
        super().__init__(
            tables=tables, y=y_df.iloc[:, 0], y_transform_fn=y_transform_fn, y_inverse_fn=y_inverse_fn,
            transforms=self.transforms_by_y[self.y_names[0]], param_dict=param_dict,
            normal_select_variables=normal_select_variables, category_groups=category_groups,
            model_candidates=model_candidates, yvae_params=yvae_params, latent_dim=latent_dim,
            network_search="free", max_hidden_layers=max_hidden_layers, activations=self.activations,
            alpha_range=alpha_range, beta_range=beta_range, lam_range=lam_range,
            sample_idx=sample_idx, cv_fold=cv_fold, split_seed=split_seed, model_cv_fold=model_cv_fold,
            population_size=population_size, n_generations=n_generations,
            crossover_prob=crossover_prob, mutation_prob=mutation_prob, tournament_size=2,
            selection_method="tournament", n_jobs=n_jobs, random_state=random_state,
            early_stopping_rounds=early_stopping_rounds, n_elites=1, fitness_seeds=fitness_seeds,
            bit_flip_prob=bit_flip_prob, immigrant_diversity=immigrant_diversity, immigrant_frac=immigrant_frac,
            split_per_seed=split_per_seed, dummy_mode=dummy_mode,
        )
        self._y_t2 = {(y, tr): self.y_transform_fn(self.y_df[y], tr)
                      for y in self.y_names for tr in self.transforms_by_y[y]}

    # ============================================================
    # GA セットアップ
    # ============================================================
    def _setup_deap(self):
        self.toolbox = base.Toolbox()
        n_normal = len(self.normal_vars)
        n_cat = len(self.category_groups)
        self._n_normal_genes = n_normal
        lows, ups = [0.0] * n_normal, [1.0] * n_normal
        self._gene_idx = {}

        def add_gene(name, lo, hi):
            self._gene_idx[name] = len(lows)
            lows.append(float(lo))
            ups.append(float(hi))
            return self._gene_idx[name]

        block_sel = list(range(n_normal))
        if n_cat > 0:
            block_sel.append(add_gene("cat", 0.0, float(n_cat)))
        block_yvae = []
        for n_name, h_name in (("n_layers", "h"), ("n_layers_dec", "hd")):
            block_yvae.append(add_gene(n_name, 0.0, float(self.max_hidden_layers + 1)))
            if self.hidden_exp_max >= self.hidden_exp_min:
                for k in range(1, self.max_hidden_layers + 1):
                    block_yvae.append(add_gene(f"{h_name}{k}", float(self.hidden_exp_min),
                                               float(self.hidden_exp_max + 1)))
        if len(self.activations) > 1:
            block_yvae.append(add_gene("act", 0.0, float(len(self.activations))))
        block_yvae += [add_gene("alpha", *self.alpha_range), add_gene("beta", *self.beta_range)]
        block_yvae += [add_gene(f"lam_{y}", *self.lam_range) for y in self.y_names]
        block_model = []
        if len(self.model_candidates) > 1:
            block_model += [add_gene(f"model_{y}", 0.0, float(len(self.model_candidates)))
                            for y in self.y_names]
        if len(self.table_names) > 1:
            block_model.append(add_gene("pattern", 0.0, float(len(self.table_names))))
        for y in self.y_names:
            if len(self.transforms_by_y[y]) > 1:
                block_model.append(add_gene(f"transform_{y}", 0.0, float(len(self.transforms_by_y[y]))))

        self._blocks = [b for b in (block_sel, block_yvae, block_model) if b]
        self._min_b, self._max_b = np.array(lows), np.array(ups)
        print(f"[DEBUG] n_genes={len(lows)}  blocks(sel/yvae/model)="
              f"{[len(block_sel), len(block_yvae), len(block_model)]}  genes={list(self._gene_idx)}")

        _beta_params = [(0.5, 5.0), (2.0, 2.0), (5.0, 0.5)]
        extra_idx = [i for b in (block_yvae, block_model) for i in b] + ([self._gene_idx["cat"]] if n_cat else [])

        def create_ind():
            a, b = random.choice(_beta_params)
            genes = [float(np.clip(beta_dist.rvs(a, b), 0.0, 1.0)) for _ in range(n_normal)]
            genes += [0.0] * (len(lows) - n_normal)
            for i in extra_idx:
                genes[i] = random.uniform(lows[i], ups[i])
            return genes

        ind_cls = Individual3Y if getattr(self, "recon_objective", False) else Individual2Y
        self.toolbox.register("individual", tools.initIterate, ind_cls, create_ind)
        self.toolbox.register("population", tools.initRepeat, list, self.toolbox.individual)

        def _blockwise_mate(c1, c2):
            for block in self._blocks:
                for i in block:
                    if random.random() < 0.5:
                        c1[i], c2[i] = c2[i], c1[i]
            return c1, c2

        self.toolbox.register("mate", _blockwise_mate)
        self.toolbox.register("mutate", make_mutate(n_normal, self._min_b, self._max_b,
                                                    getattr(self, "bit_flip_prob", None)))

        def _reset_mutate(individual, reset_prob=0.1):
            for i, (lo, hi) in enumerate(zip(self._min_b, self._max_b)):
                if random.random() < reset_prob:
                    individual[i] = random.uniform(lo, hi)
            return (individual,)

        self.toolbox.register("mutate_reset", _reset_mutate)
        self.toolbox.register("evaluate", self._fitness)

    # ============================================================
    # 染色体 -> 設定
    # ============================================================
    def _decode(self, individual):
        ind = np.asarray(individual, dtype=float)
        g = self._gene_idx
        pattern = (self.table_names[_floor_gene(ind[g["pattern"]], len(self.table_names))]
                   if "pattern" in g else self.table_names[0])
        transforms = {y: (self.transforms_by_y[y][_floor_gene(ind[g[f"transform_{y}"]], len(self.transforms_by_y[y]))]
                          if f"transform_{y}" in g else self.transforms_by_y[y][0]) for y in self.y_names}
        models = {y: (self.model_candidates[_floor_gene(ind[g[f"model_{y}"]], len(self.model_candidates))]
                      if f"model_{y}" in g else self.model_candidates[0]) for y in self.y_names}
        activation = (self.activations[_floor_gene(ind[g["act"]], len(self.activations))]
                      if "act" in g else self.activations[0])
        alpha = round(float(np.clip(ind[g["alpha"]], *self.alpha_range)), 1)
        beta = round(float(np.clip(ind[g["beta"]], *self.beta_range)), 1)
        lams = {y: round(float(np.clip(ind[g[f"lam_{y}"]], *self.lam_range)), 1) for y in self.y_names}

        excluded = None
        if self.category_groups:
            cat_idx = int(np.floor(ind[g["cat"]]))
            if 1 <= cat_idx <= len(self.category_groups):
                excluded = self.category_groups[cat_idx - 1]
        normal_here = self._table_normal[pattern]
        selected = [v for v, gene in zip(self.normal_vars, ind[:self._n_normal_genes])
                    if gene >= 0.5 and v in normal_here]
        columns = list(self._table_fixed[pattern]) + selected
        if excluded is not None:
            if not any(p in c for p in excluded for c in columns):
                excluded = None
            else:
                columns = [c for c in columns if not any(p in c for p in excluded)]
                selected = [c for c in selected if not any(p in c for p in excluded)]
        if not columns:
            return None
        n_in = len(columns)
        z_dim = self.latent_dim_fixed
        if z_dim >= n_in:
            return None
        hidden = self._decode_layers(ind, "n_layers", "h", n_in, z_dim)
        hidden_dec = self._decode_layers(ind, "n_layers_dec", "hd", n_in, z_dim)[::-1]
        net = "-".join(str(v) for v in [n_in] + hidden + [int(z_dim)] + hidden_dec + [n_in])
        return {
            "y_names": list(self.y_names), "pattern": pattern, "transforms": transforms,
            "model_names": models, "activation": activation,
            "net": net, "z_dim": int(z_dim), "z_dim_gene": int(z_dim),
            "alpha": alpha, "beta": beta, "lams": lams,
            "columns": columns, "normal_variables": selected, "excluded_category": excluded,
            "hidden": list(hidden), "hidden_dec": list(hidden_dec),
        }

    # ============================================================
    # 学習・予測
    # ============================================================
    def fit_predict(self, cfg, train_pos, test_pos, seed=None, return_models=False, return_recon=False):
        """train_pos の行で YVAE と y ごとの回帰モデルを学習し、test_pos の行を予測する。
        戻り値: dict
            pred : {y: test_pos の予測値（元のスケールの Series）}
            mu_train, mu_test : 潜在変数の平均
            x_hat : test_pos の再構成（元の単位の DataFrame。return_recon=True のとき）
            yvae, models, z_train_df, y_train_t, z_used, x_scaling : return_models=True のとき"""
        import torch
        torch.set_num_threads(1)
        train_pos = np.asarray(train_pos, dtype=int)
        test_pos = np.asarray(test_pos, dtype=int)
        seed = self.random_state if seed is None else int(seed)
        x_tr, x_te = self._prepare_x(cfg, train_pos, test_pos)

        y_tr_t, y_te_t, y_std = {}, {}, []
        for y in self.y_names:
            yt = self._y_t2[(y, cfg["transforms"][y])]
            y_tr_t[y], y_te_t[y] = yt.iloc[train_pos], yt.iloc[test_pos]
            ym, ys = float(y_tr_t[y].mean()), float(y_tr_t[y].std())
            ys = ys if ys > 1e-12 else 1.0
            y_std.append(((y_tr_t[y] - ym) / ys).to_numpy(dtype=float))
        y_std = np.column_stack(y_std)

        yvae = YVAE(input_dim=x_tr.shape[1], latent_dim=cfg["z_dim"], hidden=tuple(cfg["hidden"]),
                    decoder_hidden=tuple(cfg["hidden_dec"]), alpha=cfg["alpha"], beta=cfg["beta"],
                    lambda_y=[cfg["lams"][y] for y in self.y_names], y_dim=len(self.y_names),
                    activation=cfg["activation"], x_types=self.x_types_spec(cfg),
                    random_state=seed, **self.yvae_params)
        yvae.fit(x_tr, y_std)
        mu_tr, mu_te = yvae.encode(x_tr), yvae.encode(x_te)
        idx_tr, idx_te = self.y_df.index[train_pos], self.y_df.index[test_pos]
        z_cols = [f"z{i}" for i in range(mu_tr.shape[1])]
        z_tr = pd.DataFrame(mu_tr, index=idx_tr, columns=z_cols)
        z_te = pd.DataFrame(mu_te, index=idx_te, columns=z_cols)
        nz = z_tr.std() > 1e-12
        if not nz.any():
            raise ValueError("all latent variables are constant")
        z_tr, z_te = z_tr.loc[:, nz], z_te.loc[:, nz]

        trainer, predictor = RegressionModelTrainer(), RegressionResultOutputter()
        preds, models = {}, {}
        for y in self.y_names:
            name = cfg["model_names"][y]
            with open(os.devnull, "w") as devnull:
                with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
                    m = trainer.train_model(self._param_dict_for(seed), name, z_tr, y_tr_t[y], fold=self.model_cv_fold)
            if m is None:
                raise ValueError(f"train_model returned None for {name}")
            with open(os.devnull, "w") as devnull:
                with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
                    p_t = predictor.predict_all({name: m}, [name], z_tr, z_te, y_tr_t[y], y_te_t[y])[name]
            p_t = pd.Series(np.ravel(np.asarray(p_t, dtype=float)), index=idx_te)
            preds[y] = self.y_inverse_fn(p_t, cfg["transforms"][y])
            models[y] = m

        out = {"pred": preds, "mu_train": mu_tr, "mu_test": mu_te}
        if return_recon:
            mean, std = self.x_scaling(cfg, train_pos)
            x_rec = yvae.reconstruct(x_te)                    # 学習に使ったスケール（ダミー変数は確率）
            out["x_hat"] = pd.DataFrame(x_rec * std + mean, index=idx_te, columns=cfg["columns"])
            out["recon_se_sum"] = float(((x_te - x_rec) ** 2).sum())   # 再構成 MSE 用（学習に使ったスケール）
            out["recon_n"] = int(x_te.size)
        if return_models:
            out.update({"yvae": yvae, "models": models, "z_train_df": z_tr, "y_train_t": y_tr_t,
                        "z_used": nz.to_numpy(), "x_scaling": self.x_scaling(cfg, train_pos)})
        return out

    def cv_predict(self, cfg, return_recon=False, seed=None):
        """sample_pos の行を cv_fold 分割し、各分割のテスト側の予測値を返す。
        seed: YVAE の学習のシード（fold k は seed + k）。None なら random_state。
        戻り値: (pred DataFrame（列 = y）, fold 番号の Series[, 再構成の DataFrame（元の単位）])"""
        base_seed = self.random_state if seed is None else int(seed)
        pos = self.sample_pos
        kf = KFold(n_splits=self.cv_fold, shuffle=True,
                   random_state=base_seed if self.split_per_seed else self.split_seed)
        idx = self.y_df.index[pos]
        self._last_recon_mse = np.nan
        pred = pd.DataFrame(np.nan, index=idx, columns=self.y_names, dtype=float)
        fold_no = pd.Series(-1, index=idx, dtype=int)
        x_hat = pd.DataFrame(np.nan, index=idx, columns=cfg["columns"], dtype=float) if return_recon else None
        se_sum, n_el = 0.0, 0
        for k, (tr, te) in enumerate(kf.split(pos)):
            res = self.fit_predict(cfg, pos[tr], pos[te], seed=base_seed + k, return_recon=return_recon)
            for y in self.y_names:
                pred.iloc[te, pred.columns.get_loc(y)] = res["pred"][y].to_numpy(dtype=float)
            fold_no.iloc[te] = k
            if return_recon:
                x_hat.iloc[te] = res["x_hat"].to_numpy(dtype=float)
                se_sum += res["recon_se_sum"]
                n_el += res["recon_n"]
        if return_recon and n_el > 0:
            self._last_recon_mse = se_sum / n_el     # 再構成した X 全体の MSE（学習に使ったスケール）
        return (pred, fold_no, x_hat) if return_recon else (pred, fold_no)

    def x_table(self, cfg):
        """cfg の列の X（元の単位、sample_pos の行）。"""
        return self.tables[cfg["pattern"]][cfg["columns"]].iloc[self.sample_pos]

    # ============================================================
    # 適合度（2 目的）
    # ============================================================
    def _fitness(self, individual):
        bad = (BAD_FITNESS,) * self.n_obj
        cfg = self._decode(individual)
        if cfg is None:
            return bad
        need_recon = self.recon_r2_min is not None or self.recon_objective
        r2s, recons = [], []
        for seed in (self.fitness_seeds or [self.random_state]):
            try:
                out = self.cv_predict(cfg, return_recon=need_recon, seed=seed)
            except Exception as e:
                print(f"[WARN] fitness raised exception ({cfg['model_names']}, net={cfg['net']}, seed={seed}): {e}")
                return bad
            pred = out[0]
            if not np.isfinite(pred.to_numpy(dtype=float)).all():
                return bad
            if need_recon:
                if self.recon_metric == "mse" and self.recon_objective:
                    overall = -float(self._last_recon_mse)          # −MSE（大きいほど良い）
                else:
                    _, overall = recon_scores(self.x_table(cfg), out[2])
                if not np.isfinite(overall):
                    return bad
                recons.append(overall)
            r2s.append([float(r2_score(self.y_df.loc[pred.index, y].to_numpy(dtype=float),
                                       pred[y].to_numpy(dtype=float))) for y in self.y_names])
        if self.recon_r2_min is not None and self.recon_metric == "r2" and float(np.mean(recons)) < self.recon_r2_min:
            return bad
        fit = [float(v) for v in np.mean(np.array(r2s), axis=0)]   # シードが 1 つなら、その r2（以前の版と同じ）
        if self.recon_objective:
            fit.append(float(np.mean(recons)))
        return tuple(fit)

    # ============================================================
    # キャッシュ
    # ============================================================
    @staticmethod
    def _cache_key_from_cfg(cfg):
        if cfg is None:
            return None
        ys = cfg["y_names"]
        return (cfg["pattern"], tuple(cfg["transforms"][y] for y in ys), tuple(cfg["model_names"][y] for y in ys),
                tuple(cfg["columns"]), (tuple(cfg["hidden"]), tuple(cfg["hidden_dec"])), int(cfg["z_dim"]),
                float(cfg["alpha"]), float(cfg["beta"]), tuple(float(cfg["lams"][y]) for y in ys),
                cfg["activation"])

    def _evaluate_individuals(self, individuals):
        bad = (BAD_FITNESS,) * self.n_obj
        cache = self.__dict__.setdefault("_fitness_cache", {})
        keys = [self._cache_key(ind) for ind in individuals]
        todo, todo_ind = [], []
        for k, ind in zip(keys, individuals):
            if k is None or k in cache or k in todo:
                continue
            todo.append(k)
            todo_ind.append(ind)
        if todo_ind:
            saved, self._fitness_cache = self._fitness_cache, {}
            try:
                fits = parallel_with_retry(self.toolbox.evaluate, todo_ind, self.n_jobs)   # ワーカーが壊れたら並列数を半分にしてやり直す
            finally:
                self._fitness_cache = saved
            for k, f in zip(todo, fits):
                cache[k] = tuple(f)
            self._save_cache()
        n_hit = sum(1 for k in keys if k is not None) - len(todo)
        print(f"[CACHE] individuals: {len(individuals)}  computed: {len(todo)}  "
              f"from cache: {n_hit}  (cache size: {len(cache)})")
        return [bad if k is None else cache[k] for k in keys]

    # ============================================================
    # パレート解（これまでに評価した全ての条件の中の非劣解）
    # ============================================================
    def _update_front(self, front, individuals):
        """front: {key: 個体}。individuals を加えて非劣解だけを残した dict を返す。"""
        cand = dict(front)
        for ind in individuals:
            k = self._cache_key(ind)
            if k is None or not ind.fitness.valid or min(ind.fitness.values) <= BAD_FITNESS:
                continue
            if k not in cand:
                cand[k] = self.toolbox.clone(ind)
        items = list(cand.items())
        keep = {}
        for k, ind in items:
            f = ind.fitness.values
            if not any(_dominates(o.fitness.values, f) for k2, o in items if k2 != k):
                keep[k] = ind
        return keep

    def _select_parents(self, pop, n):
        """非劣ランク → 混雑距離 の二項トーナメント。"""
        fronts = tools.sortNondominated(pop, len(pop))
        rank = {}
        for r, fr in enumerate(fronts):
            for ind in fr:
                rank[id(ind)] = r
        chosen = []
        for _ in range(n):
            a, b = random.sample(pop, 2)
            ra, rb = rank[id(a)], rank[id(b)]
            if ra != rb:
                chosen.append(a if ra < rb else b)
            else:
                ca = getattr(a.fitness, "crowding_dist", 0.0)
                cb = getattr(b.fitness, "crowding_dist", 0.0)
                chosen.append(a if ca >= cb else b)
        return chosen

    # ============================================================
    # 実行（NSGA-II）
    # ============================================================
    def run(self, checkpoint_path=None, baseline_r2=None, selection_method="maximin", recon_baseline=None):
        self._fitness_cache = {}
        self._cache_path = (checkpoint_path + ".fitness_cache.pkl") if checkpoint_path else None
        if self._cache_path and os.path.exists(self._cache_path):
            try:
                with open(self._cache_path, "rb") as f:
                    self._fitness_cache = pickle.load(f)
                print(f"[CACHE] loaded {len(self._fitness_cache)} entries: {self._cache_path}")
            except Exception as e:
                print(f"[CACHE] could not load {self._cache_path} ({e}); start with an empty cache")
                self._fitness_cache = {}

        start_gen, no_improve, history = 0, 0, []
        hv_ref, hv_base = None, None          # HV の基準点・最後に改善と判定した世代の HV（early_stopping_tol のとき）
        if checkpoint_path and os.path.exists(checkpoint_path):
            print(f"[RESTART] loading checkpoint: {checkpoint_path}")
            with open(checkpoint_path, "rb") as f:
                ckpt = pickle.load(f)
            pop, front = ckpt["pop"], ckpt["front"]
            start_gen, self._eval_counter = ckpt["generation"], ckpt["eval_counter"]
            no_improve, history = ckpt.get("no_improve_count", 0), ckpt.get("history", [])
            hv_ref, hv_base = ckpt.get("hv_ref"), ckpt.get("hv_base")
            for ind in pop + list(front.values()):
                k = self._cache_key(ind)
                if k is not None and ind.fitness.valid:
                    self._fitness_cache.setdefault(k, tuple(ind.fitness.values))
            print(f"[RESTART] resuming from Gen {start_gen}  front size: {len(front)}  "
                  f"no_improve_count: {no_improve}")
        else:
            pop = self.toolbox.population(n=self.population_size)
            for ind, f in zip(pop, self._evaluate_individuals(pop)):
                ind.fitness.values = f
            self._eval_counter += len(pop)
            front = self._update_front({}, pop)
            if self.early_stopping_tol is not None:
                hv_ref = self._hv_reference(front)
                hv_base = self._front_hv(front, hv_ref)
                print(f"[HV] reference point: {[round(v, 4) for v in hv_ref]}  HV(Gen 0): {hv_base:.6g}")
            history.append(self._history_row(0, front, hv=hv_base))
        if self.early_stopping_tol is not None and hv_ref is None:   # HV の無い古いチェックポイントから再開
            hv_ref = self._hv_reference(front)
            hv_base = self._front_hv(front, hv_ref)
            print(f"[HV] reference point (from the resumed front): {[round(v, 4) for v in hv_ref]}  "
                  f"HV: {hv_base:.6g}")
        pop = tools.selNSGA2(pop, len(pop))          # 混雑距離を付ける

        for g in range(start_gen, self.n_generations):
            t0 = time.time()
            print(f"\nGen {g + 1}/{self.n_generations}")
            half = max(1, self.n_generations // 2)
            progress = min(g / half, 1.0)
            offspring = [self.toolbox.clone(ind) for ind in self._select_parents(pop, len(pop))]
            for c1, c2 in zip(offspring[::2], offspring[1::2]):
                if random.random() < self.crossover_prob:
                    self.toolbox.mate(c1, c2)
                    del c1.fitness.values, c2.fitness.values
            reset_p = 0.05 * (1.0 - progress) + 0.01 * progress
            for m in offspring:
                if random.random() < self.mutation_prob:
                    self.toolbox.mutate(m)
                    del m.fitness.values
                if random.random() < reset_p:
                    self.toolbox.mutate_reset(m)
                    del m.fitness.values
            invalid = [ind for ind in offspring if not ind.fitness.valid]
            for ind, f in zip(invalid, self._evaluate_individuals(invalid)):
                ind.fitness.values = f
            self._eval_counter += len(invalid)

            pop = tools.selNSGA2(pop + offspring, self.population_size)
            new_front = self._update_front(front, offspring)
            # 多様性の維持: diversity が低ければ、後ろ（非劣ランクが悪い）の個体をランダムな個体に入れ替える
            diversity = selection_diversity(pop, self._n_normal_genes)
            if self.immigrant_diversity is not None and diversity < self.immigrant_diversity:
                n_imm = max(1, int(round(len(pop) * self.immigrant_frac)))
                new = [self.toolbox.individual() for _ in range(n_imm)]
                for ind, f in zip(new, self._evaluate_individuals(new)):
                    ind.fitness.values = f
                self._eval_counter += len(new)
                pop = pop[:len(pop) - n_imm] + new
                pop = tools.selNSGA2(pop, len(pop))          # 混雑距離を付け直す（個体は全て残る）
                new_front = self._update_front(new_front, new)
                print(f"[IMMIGRANT] diversity {diversity:.3f} < {self.immigrant_diversity}: "
                      f"replaced the last {n_imm} individuals with random ones")
            hv = None
            if self.early_stopping_tol is None:
                no_improve = 0 if set(new_front) != set(front) else no_improve + 1
            else:
                hv = self._front_hv(new_front, hv_ref)
                if hv > hv_base * (1.0 + self.early_stopping_tol):
                    no_improve, hv_base = 0, hv
                else:
                    no_improve += 1
            front = new_front
            row = self._history_row(g + 1, front, hv=hv)
            history.append(row)
            m_, s_ = divmod(int(time.time() - t0), 60)
            best_txt = "  ".join(f"best r2 {y}: {row[f'best_r2_{y}']:.4f}" for y in self.y_names)
            if self.recon_objective:
                best_txt += (f"  best recon MSE: {-row['best_recon_score']:.4f}" if self.recon_metric == "mse"
                             else f"  best recon r2: {row['best_recon_score']:.4f}")
            if hv is not None:
                best_txt += f"  HV: {hv:.6g} (base {hv_base:.6g})"
            print(f"[DEBUG] {best_txt}  front: {len(front)}  time: {m_:02d}'{s_:02d}\"  "
                  f"total_evals: {self._eval_counter}  n_invalid: {len(invalid)}  "
                  f"no_improve: {no_improve}/{self.early_stopping_rounds}  diversity: {diversity:.3f}")

            if checkpoint_path:
                tmp = checkpoint_path + ".tmp"
                with open(tmp, "wb") as f:
                    pickle.dump({"pop": pop, "front": front, "generation": g + 1,
                                 "eval_counter": self._eval_counter, "no_improve_count": no_improve,
                                 "history": history, "hv_ref": hv_ref, "hv_base": hv_base}, f)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, checkpoint_path)
            if no_improve >= self.early_stopping_rounds:
                if self.early_stopping_tol is None:
                    print(f"\n[EARLY STOP] Pareto front unchanged for {self.early_stopping_rounds} "
                          f"consecutive generations (Gen {g + 1}/{self.n_generations})")
                else:
                    print(f"\n[EARLY STOP] hypervolume improved by less than {self.early_stopping_tol:.3g} "
                          f"(relative) over {self.early_stopping_rounds} consecutive generations "
                          f"(Gen {g + 1}/{self.n_generations})")
                break

        all_evals = [tuple(v) for v in self._fitness_cache.values()]
        if checkpoint_path and os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)
            print(f"[INFO] checkpoint removed: {checkpoint_path}")
        if self._cache_path and os.path.exists(self._cache_path):
            os.remove(self._cache_path)

        entries = []
        for ind in front.values():
            cfg = self._decode(ind)
            fv = list(map(float, ind.fitness.values))
            e = {"cfg": cfg, "r2": dict(zip(self.y_names, fv[:len(self.y_names)]))}
            if self.recon_objective:
                e["recon_score"] = fv[len(self.y_names)]
                if self.recon_metric == "mse":
                    e["recon_mse"] = -fv[len(self.y_names)]
                else:
                    e["recon_r2"] = fv[len(self.y_names)]
            entries.append(e)
        entries.sort(key=lambda e: -e["r2"][self.y_names[0]])
        if not entries:
            raise RuntimeError("有効なパレート解がありません（全ての個体の計算に失敗しました）")
        i, reason, met = select_final(entries, self.y_names, baseline_r2, method=selection_method,
                                      recon_baseline=recon_baseline)
        return {"selected": entries[i], "selected_index": i, "selection_reason": reason,
                "selection_method": selection_method,
                "baseline_met": met, "baseline_r2": baseline_r2, "front": entries,
                "history": history, "all_evaluated": all_evals}

    def _hv_reference(self, front):
        """HV の基準点。y の r2DCV は 0、3 つ目の目的（再構成）はパレート解の最小値 − 0.1 ×（最大値 − 最小値）。"""
        ref = [0.0] * len(self.y_names)
        if self.recon_objective:
            v = np.array([ind.fitness.values[len(self.y_names)] for ind in front.values()], dtype=float)
            if len(v) == 0:
                raise RuntimeError("HV の基準点を決められません（有効なパレート解がありません）")
            span = float(v.max() - v.min())
            ref.append(float(v.min() - 0.1 * (span if span > 0 else max(abs(float(v.min())), 1.0))))
        return ref

    def _front_hv(self, front, ref):
        return hypervolume_max([ind.fitness.values for ind in front.values()], ref)

    def _history_row(self, gen, front, hv=None):
        row = {"generation": gen, "front_size": len(front)}
        if hv is not None:
            row["hypervolume"] = hv
        for j, y in enumerate(self.y_names):
            row[f"best_r2_{y}"] = max((ind.fitness.values[j] for ind in front.values()), default=np.nan)
        if self.recon_objective:
            row["best_recon_score"] = max((ind.fitness.values[len(self.y_names)] for ind in front.values()),
                                          default=np.nan)
            if self.recon_metric == "mse":
                row["best_recon_mse"] = -row["best_recon_score"]
        return row
