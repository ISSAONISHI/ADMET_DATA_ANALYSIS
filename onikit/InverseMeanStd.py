# -*- coding: utf-8 -*-
"""
InverseMeanStd.py

予測の平均（μ）と標準偏差（σ）の 2 種類のパレート解に基づく助触媒条件の逆解析（Research7。2026-11-13 決定）。
3_Inverse_Analysis/01a_NSGAII逆解析_平均標準偏差.py（NSGA-II）と
3_Inverse_Analysis/01b_NSGAIII逆解析_平均標準偏差.py（NSGA-III）から共通で使う。

参考: H. Kaneko, "Discussion on candidate screening in Bayesian optimization based on two types of
      pareto-optimal solutions for the mean and standard deviation of predictions",
      Next Research 13 (2026) 102369. https://doi.org/10.1016/j.nexres.2026.102369
  論文の手順（y を大きくしたいとき）:
    1. PF0（予測の平均を最大化・標準偏差を最小化するパレート解。活用）を多目的最適化で探す
    2. PF0 に、予測の平均が目標値を超える候補があれば 3、無ければ 4
    3. PF0 の目標値を超える候補から、標準偏差が最小、または PTR（目標値を超える確率）が最大の候補を選ぶ
    4. PF1（予測の平均・標準偏差の両方を最大化するパレート解。探索）を多目的最適化で探す
    5. PF1 から獲得関数（PI・EI・UCB など）が大きい候補を選ぶ
  y が m 個のときは、平均と標準偏差の 2m 個の目的で探す（論文 3 章。多目的の詳細は論文では未検討）。

本研究での決め方（2026-11-13）
------------------------------
  y         : O2 生成速度・CO 選択率（どちらも最大化）。4 目的（μ_O2, σ_O2, μ_CO, σ_CO）
  μ, σ      : 評価用の 10 シード（cfg.EVAL_SEEDS）で全データ学習した 10 個のモデルの予測を混ぜた分布の平均と標準偏差
              （全分散の公式。2026-11-13 決定）。シード s のモデルの予測の平均を m_s、GP の予測の標準偏差を s_s として
                μ  = mean_s(m_s)
                σ² = mean_s(s_s²) + var_s(m_s)      （var はシード間の分散。ddof=0 = 10 個の分布を等しい重みで混ぜた分散）
              m_s・s_s は元のスケール（変換したモデルは、m_s = 逆変換(μ_t)、s_s = デルタ法で σ_t を元のスケールに
              したもの。前の逆解析 CocatalystNSGAII._sigma_to_original と同じ）。
              理由: O2 のモデル（GP_7）には乱数が無く、全データで学習するとシードによらず同じモデルになり、
              シード間の標準偏差だけでは σ_O2 = 0 になるため（小さい設定での試験で確認）。
              O2: 助触媒記述子そのまま（desc_vol2、GP_7、変換なし）。シード s は回帰モデルの乱数（param_dict の _seed）
              CO: YVAE×GA（02 の r7_z4to32 の最終解。desc_vol1、z = 16、GP_7、logit）。シード s は YVAE と回帰モデルの乱数。
                  YVAE は全データで学習（早期停止用の検証データを取り分けない val_split=0。03a などの全データ学習と同じ）。
                  候補の X（vol1 記述子 + 実験条件）を、シードごとの YVAE のエンコーダで z（平均）にしてから予測する
                  （YVAE の潜在空間はシードごとに別物なので、z ではなく X の空間で候補を作る）。
  目標値     : y ごとに、データの最大値 × TARGET_RATIO（スクリプトで指定。2026-11-14 から 1.0 = 現状の最大活性）。元のスケール
  PF0 の判定 : μ_O2 > 目標値_O2 かつ μ_CO > 目標値_CO の候補が PF0 にあれば PF0 から選ぶ
  PF0 の選択 : PTR の積 = P(y_O2 > 目標値_O2) × P(y_CO > 目標値_CO) が最大の候補
              （P は正規分布 N(μ, σ²) を仮定。σ = 0 のときは μ > 目標値なら 1）
  PF1 の選択 : 最終世代のパレート解で、y ごとに PI・EI・UCB（k = 0.5, 1, 2, 3, 4, 5）を計算する
              （y_best = データの最大値、元のスケール）。獲得関数は最適化の目的にはしない（候補を選ぶ指標）
  早期停止   : 4 つの目的それぞれの集団の中の最良値が、どれも early_stop_rounds 世代連続で更新されなければ止める

探索空間・制約
--------------
  個体・交叉・突然変異は前の逆解析（onikit.CocatalystNSGAII / CocatalystSearchSpace）と同じ
  （光触媒は CocatalystIndividual._repair() で NaTaO3:Ir,La に固定。各世代 5% をランダムな個体に入れ替え）。
  前の逆解析の 2 つのソフトルール（合計担持量 <= max_total_loading [wt%]、CoOx と Au/Pd の担持順序）は、
  獲得関数に掛けるペナルティ（0.5 倍・0.25 倍）だったが、今回は目的に σ の最小化（PF0）があり掛け算のペナルティが
  使えないので、「制約違反の数」として扱う（制約付きの非劣ソート。違反の少ない個体ほど優先し、違反の数が同じ個体の
  中で NSGA-II / NSGA-III の選択をする）。学習データと同じ条件の個体は違反の数を TRAINING_VIOLATION とする
  （= 必ず最後に回す）。

NSGA-II / NSGA-III
------------------
  NSGA-II  : 環境選択 = deap.tools.selNSGA2（非劣ランク → 混雑距離）。
             親の選択 = 二項トーナメント（違反の数 → パレート優越 → 混雑距離。deap.tools.selTournamentDCD と同じ考え方）
  NSGA-III : 環境選択 = deap.tools.selNSGA3（非劣ランク → 参照点へのニッチング）。
             参照点 = deap.tools.uniform_reference_points(4, nsga3_p)（p = 12 で 455 点）。
             親の選択 = 違反の数だけで比べる二項トーナメント（同じならランダム）
             （Deb & Jain 2014 は制約なしではランダムに親を選ぶ。制約付きは Jain & Deb 2014 の考え方）
  交叉・突然変異・ランダムな個体の注入・早期停止は両方とも同じ。

@author: Issa Onishi
"""

import contextlib
import json
import os
import random
import re
import time

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.ticker
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from deap import base, tools
from scipy.stats import norm

from onikit import reg_common as rc
from onikit.CocatalystNSGAII import NSGAIIOptimizer
from onikit.CocatalystSearchSpace import (
    CocatalystIndividual,
    _MOLAR_MASS,
    _MOLAR_MASS_SPD2,
    _MAX_TOTAL_LOADING_WT,
    _SPD_FIXED_LOAD2,
    _SPD_SET,
    _compute_total_loading_wt,
    _violates_coox_aupd_deposition_order,
    build_slot_micromol_table,
)
from onikit.GAOptimizationYVAE import GAYVAEOptimizer, make_unique_columns
from onikit.machine_learning_pipeline import RegressionModelTrainer, RegressionResultOutputter

Y_NAMES = ["O2_rate", "CO_selectivity"]                 # 目的の並び（μ_O2, σ_O2, μ_CO, σ_CO）
Y_LABELS = {"O2_rate": "O$_2$ rate [μmol h$^{-1}$]", "CO_selectivity": "CO selectivity [-]"}
UCB_KS = [0.5, 1, 2, 3, 4, 5]
AF_NAMES = ["PI", "EI"] + [f"UCB_k{k:g}" for k in UCB_KS]
TRAINING_VIOLATION = 100        # 学習データと同じ条件の個体の「違反の数」
FONT_SIZE = 18


@contextlib.contextmanager
def _quiet():
    with open(os.devnull, "w") as devnull:
        with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
            yield


# =============================================================================
# 候補の記述子 -> 学習時と同じ列の X（onikit.reg_common.build_x_y と同じ手順）
# =============================================================================
def align_like_build_x_y(desc_df, train_cols, unique_columns=False):
    """dispatcher.generate() の出力（ダミー変数化の前）を、build_x_y と同じ手順
    （列名のサニタイズ → get_dummies → 列名のサニタイズ）で X にし、学習時の列（train_cols）に合わせる。
    学習時に無かった列（学習データに無い水準のダミー変数など）は捨て、候補に無い列は 0 にする。
    unique_columns=True なら make_unique_columns もかける（02 の load_tables と同じ）。"""
    df = desc_df.drop(columns=[c for c in rc.TARGET_COLS_RAW + rc.TARGET_COLS if c in desc_df.columns])
    df = df.copy()
    df.columns = [re.sub(r"[^\w]", "_", str(c)) for c in df.columns]
    df = pd.get_dummies(df, drop_first=False)
    for col in df.select_dtypes(include=["uint8", "bool"]).columns:
        df[col] = df[col].astype(int)
    df.columns = [re.sub(r"[^\w]", "_", str(c)) for c in df.columns]
    if unique_columns:
        df = make_unique_columns(df)
    df = df.replace([np.inf, -np.inf], np.nan)
    out = df.reindex(columns=list(train_cols), fill_value=0.0).astype(float).fillna(0.0)
    return out


# =============================================================================
# 10 シードのモデル（O2: 記述子そのまま、CO: YVAE×GA）
# =============================================================================
class DescriptorModelEnsemble:
    """記述子そのままの回帰モデルを、シードごとに全データで学習する（01b の Fitting と同じ X）。"""

    kind = "desc"

    def __init__(self, y_name, pattern, transform, model_name, seeds, param_dict, inner_fold=5,
                 apply_corr_filter=True):
        self.y_name, self.pattern, self.transform, self.model_name = y_name, pattern, transform, model_name
        self.seeds = [int(s) for s in seeds]
        self.param_dict, self.inner_fold = param_dict, int(inner_fold)
        self.apply_corr_filter = bool(apply_corr_filter)
        self.label = f"{model_name}, desc = {pattern} ({transform})"

    def fit(self):
        with _quiet():
            x, y = rc.build_x_y(self.pattern, self.y_name, apply_corr_filter=self.apply_corr_filter)
        if x is None:
            raise FileNotFoundError(f"{rc.DATASET_DIR}/{self.pattern}.csv（{self.y_name}）がありません")
        self.x_train, self.y_raw = x, y.astype(float)
        self.y_t = rc.apply_y_transform(self.y_raw, self.transform)
        trainer = RegressionModelTrainer()
        self.models = {}
        for s in self.seeds:
            with _quiet():
                m = trainer.train_model({**self.param_dict, "_seed": s}, self.model_name, self.x_train, self.y_t,
                                        fold=self.inner_fold)
            if m is None:
                raise RuntimeError(f"[{self.y_name}] seed {s}: {self.model_name} の学習に失敗しました")
            self.models[s] = m
        print(f"  [{self.y_name}] {self.label}  X = {self.x_train.shape[1]} 列  シード {self.seeds} で学習しました")
        return self

    def predict_x(self, x_df):
        """x_df（学習時と同じ列の X）の予測。戻り値: (平均, 標準偏差)。どちらも (n, シードの数) の ndarray（元のスケール）"""
        x_df = x_df.reset_index(drop=True)
        mean, sd = np.zeros((len(x_df), len(self.seeds))), np.zeros((len(x_df), len(self.seeds)))
        for j, s in enumerate(self.seeds):
            mean[:, j], sd[:, j] = predict_mean_sd(self.model_name, self.models[s], self.x_train, x_df, self.y_t,
                                                   self.transform)
        return mean, sd

    def x_from_desc(self, desc_df):
        return align_like_build_x_y(desc_df, self.x_train.columns)

    def check_alignment(self, desc_train_df):
        """学習データを dispatcher で作り直した記述子を、候補と同じ手順で X にしたとき、
        build_x_y の X と一致するか（最大の差）。"""
        x_re = self.x_from_desc(desc_train_df)
        return float(np.max(np.abs(x_re.to_numpy() - self.x_train.to_numpy(dtype=float))))


class YVAEModelEnsemble:
    """02（GA×YVAE、1y）の最終解の YVAE + 回帰モデルを、シードごとに全データで学習する。
    YVAE の入力の表は 02 の load_tables と同じ作り方（build_x_y(apply_corr_filter=False) → make_unique_columns →
    欠損・一定の列を除く）で、最終解の記述子パターンだけを作る。"""

    kind = "yvae"

    def __init__(self, y_name, result_json, settings_json, seeds, param_dict, full_fit_val_split=0.0):
        self.y_name = y_name
        with open(result_json, encoding="utf-8") as f:
            self.cfg = json.load(f)["cfg"]
        with open(settings_json, encoding="utf-8") as f:
            self.settings = json.load(f)
        self.seeds = [int(s) for s in seeds]
        self.param_dict = param_dict
        self.full_fit_val_split = float(full_fit_val_split)
        self.pattern, self.transform, self.model_name = self.cfg["pattern"], self.cfg["transform"], self.cfg["model_name"]
        self.label = (f"{self.model_name}, YVAE z = {self.cfg['z_dim']} (net {self.cfg['net']}), "
                      f"desc = {self.pattern} ({self.transform})")

    def fit(self):
        st = self.settings
        with _quiet():
            x, y = rc.build_x_y(self.pattern, self.y_name, apply_corr_filter=False)
        if x is None:
            raise FileNotFoundError(f"{rc.DATASET_DIR}/{self.pattern}.csv（{self.y_name}）がありません")
        x = make_unique_columns(x)
        x = x.drop(columns=x.columns[x.isnull().any()].tolist())
        x = x.drop(columns=x.columns[x.std() == 0].tolist())
        missing = [c for c in self.cfg["columns"] if c not in x.columns]
        if missing:
            raise ValueError(f"[{self.y_name}] YVAE の最終解の列が表にありません: {missing[:10]}")
        self.table, self.y_raw = x, y.astype(float)
        z_rng = st.get("Z_EXP_RANGE") or [1, 5]
        with _quiet():
            self.opt = GAYVAEOptimizer(
                tables={self.pattern: x}, y=self.y_raw,
                y_transform_fn=rc.apply_y_transform, y_inverse_fn=rc.apply_y_inverse_transform,
                transforms=[self.transform], param_dict=self.param_dict,
                normal_select_variables=st.get("GA_TARGET_PATTERNS"), category_groups=st.get("CATEGORY_GROUPS"),
                model_candidates=[self.model_name], z_exp_min=z_rng[0], z_exp_max=z_rng[1],
                yvae_params={**st["YVAE_PARAMS"], "val_split": self.full_fit_val_split},
                latent_dim=st.get("LATENT_DIM"), network_search=st.get("NETWORK_SEARCH", "free"),
                max_hidden_layers=st.get("MAX_HIDDEN_LAYERS"), activations=st.get("ACTIVATIONS"),
                alpha_range=st.get("ALPHA_RANGE", (1.0, 5.0)), beta_range=st.get("BETA_RANGE", (0.1, 5.0)),
                lam_range=st.get("LAM_RANGE", (0.1, 5.0)),
                cv_fold=st.get("OUTER_FOLD", 10), split_seed=st.get("randomseed", 42),
                model_cv_fold=st.get("MODEL_CV_FOLD", 5), population_size=2, n_generations=1, n_jobs=1,
                random_state=st.get("randomseed", 42), split_per_seed=True,
                dummy_mode=st.get("DUMMY_MODE", "standardize"),
            )
        allpos = np.arange(len(self.y_raw))
        self.fitted = {}
        for s in self.seeds:
            with _quiet():
                self.fitted[s] = self.opt.fit_predict(self.cfg, allpos, allpos, seed=s, return_models=True)
        print(f"  [{self.y_name}] {self.label}  入力 {len(self.cfg['columns'])} 列  シード {self.seeds} で学習しました")
        return self

    def predict_x(self, x_df):
        """x_df（YVAE の表と同じ列の X）の予測。シードごとに、そのシードの YVAE のエンコーダで z（平均）にして
        回帰モデルで予測する（GAYVAEOptimizer.predict_from_mu と同じ処理に、予測の標準偏差を加えたもの）。
        戻り値: (平均, 標準偏差)。どちらも (n, シードの数) の ndarray（元のスケール）"""
        import torch
        torch.set_num_threads(1)
        X = x_df[self.cfg["columns"]].to_numpy(dtype=float)
        mean, sd = np.zeros((len(X), len(self.seeds))), np.zeros((len(X), len(self.seeds)))
        for j, s in enumerate(self.seeds):
            fit = self.fitted[s]
            xm, xs = fit["x_scaling"]
            mu = np.atleast_2d(fit["yvae"].encode((X - xm) / xs))
            z_new = pd.DataFrame(mu, columns=[f"z{i}" for i in range(mu.shape[1])]).loc[:, fit["z_used"]]
            mean[:, j], sd[:, j] = predict_mean_sd(self.model_name, fit["gp"], fit["z_train_df"], z_new,
                                                   fit["y_train_t"], self.transform)
        return mean, sd

    def x_from_desc(self, desc_df):
        return align_like_build_x_y(desc_df, self.table.columns, unique_columns=True)

    def check_alignment(self, desc_train_df):
        x_re = self.x_from_desc(desc_train_df)[self.cfg["columns"]]
        return float(np.max(np.abs(x_re.to_numpy() - self.table[self.cfg["columns"]].to_numpy(dtype=float))))


def predict_mean_sd(model_name, model, x_train, x_new, y_train_t, transform):
    """回帰モデル 1 つの予測の平均と標準偏差（元のスケール）。predict_all(out_std=True) の値（変換後のスケール）を、
    平均は逆変換、標準偏差はデルタ法（CocatalystNSGAII._sigma_to_original）で元のスケールにする。"""
    predictor = RegressionResultOutputter()
    x_new = x_new.reset_index(drop=True)
    with _quiet():
        mu_df, sd_df = predictor.predict_all({model_name: model}, [model_name], x_train, x_new,
                                             y_train_t.reset_index(drop=True), None, out_std=True)
    mu_t = np.ravel(np.asarray(mu_df[model_name], dtype=float))
    sd_t = np.ravel(np.asarray(sd_df[model_name], dtype=float))
    mean = rc.apply_y_inverse_transform(pd.Series(mu_t), transform).to_numpy(dtype=float)
    sd = NSGAIIOptimizer._sigma_to_original(mu_t, sd_t, transform)
    return mean, sd


# =============================================================================
# 獲得関数・PTR（元のスケール。σ = 0 は極限の値）
# =============================================================================
def total_mean_sd(mean, sd):
    """シードごとの予測の平均 mean・標準偏差 sd（1 次元、シードの数）から、混ぜた分布の (μ, σ)（全分散の公式）。"""
    mean, sd = np.asarray(mean, dtype=float), np.asarray(sd, dtype=float)
    mu = float(mean.mean())
    return mu, float(np.sqrt(np.mean(sd ** 2) + np.mean((mean - mu) ** 2)))


def acquisition(mu, sigma, y_best):
    """y ごとの獲得関数。戻り値: {AF 名: ndarray}"""
    mu, sigma = np.asarray(mu, dtype=float), np.asarray(sigma, dtype=float)
    pos = sigma > 0
    s = np.where(pos, sigma, 1.0)
    z = (mu - y_best) / s
    pi = np.where(pos, norm.cdf(z), (mu > y_best).astype(float))
    ei = np.where(pos, (mu - y_best) * norm.cdf(z) + s * norm.pdf(z), np.maximum(mu - y_best, 0.0))
    out = {"PI": pi, "EI": ei}
    for k in UCB_KS:
        out[f"UCB_k{k:g}"] = mu + k * sigma
    return out


def ptr(mu, sigma, target):
    """P(y > target)（y ~ N(mu, sigma^2)）。σ = 0 なら mu > target で 1。"""
    mu, sigma = np.asarray(mu, dtype=float), np.asarray(sigma, dtype=float)
    pos = sigma > 0
    return np.where(pos, 1.0 - norm.cdf((target - mu) / np.where(pos, sigma, 1.0)), (mu > target).astype(float))


# =============================================================================
# 最適化
# =============================================================================
class FitnessMax4(base.Fitness):
    weights = (1.0, 1.0, 1.0, 1.0)


class MeanStdInverseOptimizer:
    """
    PF0 / PF1 を NSGA-II または NSGA-III で探す。
    models: {"O2_rate": ensemble, "CO_selectivity": ensemble}（DescriptorModelEnsemble / YVAEModelEnsemble、fit 済み）
    """

    def __init__(self, base_df, mol_df, dispatcher, models, algorithm="nsga2", target_ratio=0.9,
                 population_size=500, n_generations=500, mut_prob=0.2, crossover_prob=0.9,
                 early_stop_rounds=30, nsga3_p=12, inject_frac=0.05, random_state=42,
                 max_total_loading=_MAX_TOTAL_LOADING_WT, output_dir="./results"):
        if algorithm not in ("nsga2", "nsga3"):
            raise ValueError('algorithm must be "nsga2" or "nsga3"')
        self.base_df, self.mol_df, self.dispatcher, self.models = base_df, mol_df, dispatcher, models
        self.algorithm = algorithm
        self.population_size, self.n_generations = int(population_size), int(n_generations)
        self.mut_prob, self.crossover_prob = float(mut_prob), float(crossover_prob)
        self.early_stop_rounds, self.inject_frac = int(early_stop_rounds), float(inject_frac)
        self.random_state, self.max_total_loading = int(random_state), float(max_total_loading)
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.ref_points = (tools.uniform_reference_points(4, int(nsga3_p)) if algorithm == "nsga3" else None)
        if self.ref_points is not None:
            print(f"[NSGA-III] 参照点 {len(self.ref_points)} 個（p = {nsga3_p}）  集団 {self.population_size}")

        # y ごとの目標値・y_best（元のスケール。データの最大値）
        y_raw = {"O2_rate": base_df["O2 rate"].astype(float), "CO_selectivity": base_df["CO selectivity"].astype(float)}
        self.y_max = {y: float(v.max()) for y, v in y_raw.items()}
        self.targets = {y: target_ratio * self.y_max[y] for y in Y_NAMES}
        self.target_ratio = float(target_ratio)
        print("[目標値] " + "  ".join(f"{y}: {self.targets[y]:.4g}（最大値 {self.y_max[y]:.4g} × {target_ratio}）"
                                    for y in Y_NAMES))

        self._micromol_table = build_slot_micromol_table()
        self._training_keys = NSGAIIOptimizer._build_training_keys(None, base_df)
        self._stats = {}               # cache_key -> dict（μ・σ・違反の数・各シードの予測）
        self._rows = {}                # candidate_id -> 記述子を作るための条件の行（to_row_dict。02 で潜在空間に置くのに使う）
        self._mut = type("M", (), {"mut_prob": self.mut_prob})()

    # ------------------------------------------------------------------
    # 評価（キャッシュに無い個体だけ、記述子をまとめて作って 10 シードで予測）
    # ------------------------------------------------------------------
    def _violations(self, ind):
        d = ind.decode()
        n = 0
        if _compute_total_loading_wt(d["slots"]) > self.max_total_loading:
            n += 1
        if _violates_coox_aupd_deposition_order(d["slots"]):
            n += 1
        return n

    def evaluate_stats(self, individuals):
        miss, seen = [], set()
        for ind in individuals:
            k = ind.cache_key()
            if k in self._stats or k in seen:
                continue
            seen.add(k)
            if k in self._training_keys:
                self._stats[k] = {"mu_O2_rate": np.nan, "sigma_O2_rate": np.nan, "mu_CO_selectivity": np.nan,
                                  "sigma_CO_selectivity": np.nan, "violations": TRAINING_VIOLATION,
                                  "in_training": True}
                continue
            miss.append(ind)
        if not miss:
            return
        rows = pd.DataFrame([ind.to_row_dict(self._micromol_table) for ind in miss])
        rows.index = [f"cand_{i}" for i in range(len(rows))]
        desc = {}
        res = {}
        for y in Y_NAMES:
            m = self.models[y]
            if m.pattern not in desc:
                with _quiet():
                    desc[m.pattern] = self.dispatcher.generate(m.pattern, rows, apply_filter=False)
            x = m.x_from_desc(desc[m.pattern])
            res[y] = m.predict_x(x)
        for i, ind in enumerate(miss):
            self._rows[candidate_id(ind)] = rows.iloc[i].to_dict()
            st = {"violations": self._violations(ind), "in_training": False}
            for y in Y_NAMES:
                mean, sd = res[y][0][i], res[y][1][i]
                st[f"mu_{y}"], st[f"sigma_{y}"] = total_mean_sd(mean, sd)
                st[f"pred_{y}"], st[f"gpsd_{y}"] = mean, sd
            self._stats[ind.cache_key()] = st

    def _objectives(self, st, mode):
        if st["in_training"]:
            return (-1e9,) * 4
        sgn = -1.0 if mode == "PF0" else 1.0          # PF0: σ を最小化（−σ を最大化）、PF1: σ を最大化
        return (st["mu_O2_rate"], sgn * st["sigma_O2_rate"], st["mu_CO_selectivity"], sgn * st["sigma_CO_selectivity"])

    def _assign(self, individuals, mode):
        self.evaluate_stats(individuals)
        for ind in individuals:
            st = self._stats[ind.cache_key()]
            ind.fitness = FitnessMax4(self._objectives(st, mode))
            ind.violations = st["violations"]

    # ------------------------------------------------------------------
    # 選択
    # ------------------------------------------------------------------
    def _env_select(self, pop, k):
        """制約付きの環境選択: 違反の数が少ない順にまとめて入れ、入りきらない違反の数のグループの中で
        NSGA-II / NSGA-III の選択をする。"""
        groups = {}
        for ind in pop:
            groups.setdefault(ind.violations, []).append(ind)
        chosen = []
        for v in sorted(groups):
            g = groups[v]
            if len(chosen) + len(g) <= k:
                chosen.extend(g)
            else:
                need = k - len(chosen)
                chosen.extend(self._select_within(g, need))
                break
        if self.algorithm == "nsga2":          # 親の選択で使う混雑距離を、選ばれた集団の中で付け直す
            feas = [ind for ind in chosen]
            tools.selNSGA2(feas, len(feas))
        return chosen

    def _select_within(self, group, k):
        if k <= 0:
            return []
        if self.algorithm == "nsga2":
            return tools.selNSGA2(group, k)
        return tools.selNSGA3(group, k, self.ref_points)

    def _select_parents(self, pop):
        parents = []
        for _ in range(len(pop)):
            a, b = random.sample(pop, 2)
            if a.violations != b.violations:
                w = a if a.violations < b.violations else b
            elif self.algorithm == "nsga3":
                w = random.choice((a, b))
            elif a.fitness.dominates(b.fitness):
                w = a
            elif b.fitness.dominates(a.fitness):
                w = b
            else:
                ca, cb = getattr(a.fitness, "crowding_dist", 0.0), getattr(b.fitness, "crowding_dist", 0.0)
                w = a if ca > cb else (b if cb > ca else random.choice((a, b)))
            parents.append(w.clone())
        return parents

    # ------------------------------------------------------------------
    # 実行（PF0 または PF1 を探す）
    # ------------------------------------------------------------------
    def run(self, mode):
        if mode not in ("PF0", "PF1"):
            raise ValueError('mode must be "PF0" or "PF1"')
        random.seed(self.random_state)
        np.random.seed(self.random_state)
        out_dir = os.path.join(self.output_dir, mode)
        os.makedirs(out_dir, exist_ok=True)
        alg = "NSGA-II" if self.algorithm == "nsga2" else "NSGA-III"
        goal = "μ 最大・σ 最小（活用）" if mode == "PF0" else "μ 最大・σ 最大（探索）"
        print(f"\n[{alg}] {mode}: {goal}  集団 {self.population_size}  世代 {self.n_generations}")

        t0 = time.time()
        pop = [CocatalystIndividual() for _ in range(self.population_size)]
        self._assign(pop, mode)
        pop = self._env_select(pop, len(pop))
        print(f"  [Gen 0] {time.time() - t0:.1f}s  評価済みの条件 {len(self._stats)}")

        history, best_ever, no_improve = [], None, 0
        evaluated_keys = {ind.cache_key() for ind in pop}
        pop_hist = self._population_records(pop, 0)       # 世代ごとの全集団の μ・σ（0 = 初期集団）
        for gen in range(1, self.n_generations + 1):
            t_gen = time.time()
            parents = self._select_parents(pop)
            offspring = []
            for i in range(0, len(parents) - 1, 2):
                if random.random() < self.crossover_prob:
                    c1, c2 = NSGAIIOptimizer._crossover(parents[i], parents[i + 1])
                else:
                    c1, c2 = parents[i].clone(), parents[i + 1].clone()
                offspring.extend([NSGAIIOptimizer._mutate(self._mut, c1), NSGAIIOptimizer._mutate(self._mut, c2)])
            offspring = offspring[:self.population_size]
            n_inj = max(1, int(round(self.population_size * self.inject_frac)))
            for k in random.sample(range(len(offspring)), min(n_inj, len(offspring))):
                offspring[k] = CocatalystIndividual()
            n_before = len(self._stats)
            self._assign(offspring, mode)
            evaluated_keys.update(ind.cache_key() for ind in offspring)
            pop = self._env_select(pop + offspring, self.population_size)
            pop_hist.extend(self._population_records(pop, gen))

            feas = [ind for ind in pop if ind.violations == 0]
            vals = np.array([ind.fitness.values for ind in feas]) if feas else np.full((1, 4), np.nan)
            best = np.nanmax(vals, axis=0)
            row = {"generation": gen, "n_feasible": len(feas), "n_new": len(self._stats) - n_before}
            for j, nm in enumerate(self._obj_names(mode)):
                row[f"best_{nm}"] = float(best[j]) if mode == "PF1" or j % 2 == 0 else float(-best[j])
            history.append(row)
            if best_ever is None:
                best_ever, no_improve = best.copy(), 0
            elif np.any(best > best_ever):
                best_ever, no_improve = np.maximum(best_ever, best), 0
            else:
                no_improve += 1
            print(f"  Gen {gen:3d}/{self.n_generations} | {time.time() - t_gen:.1f}s | new {row['n_new']:4d} | "
                  f"feasible {len(feas):4d} | "
                  + " | ".join(f"{k[5:]} {v:.4g}" for k, v in row.items() if k.startswith("best_"))
                  + f" | no_improve {no_improve}/{self.early_stop_rounds}")
            if no_improve >= self.early_stop_rounds:
                print(f"  [Early Stop] 4 つの目的の最良値が {self.early_stop_rounds} 世代連続で更新されませんでした"
                      f"（Gen {gen}）")
                break

        # 最終世代のパレート解（違反の無い個体の非劣解）
        feas = [ind for ind in pop if ind.violations == 0]
        front = tools.sortNondominated(feas, len(feas), first_front_only=True)[0] if feas else []
        uniq = {}
        for ind in front:
            uniq.setdefault(ind.cache_key(), ind)
        pareto = self._records(list(uniq.values()))
        all_eval = self._records_from_keys(evaluated_keys)
        hist = pd.DataFrame(history)
        pareto.to_csv(os.path.join(out_dir, f"{mode}_pareto.csv"), index=False, encoding="utf-8-sig")
        self.save_rows(pareto["candidate_id"], os.path.join(out_dir, f"{mode}_pareto_rows.csv"))
        all_eval.to_csv(os.path.join(out_dir, f"{mode}_all_evaluated.csv"), index=False, encoding="utf-8-sig")
        hist.to_csv(os.path.join(out_dir, f"{mode}_history.csv"), index=False, encoding="utf-8-sig")
        self._plot_history(hist, mode, out_dir)
        pop_hist = pd.DataFrame(pop_hist)
        pop_hist.to_csv(os.path.join(out_dir, f"{mode}_population_history.csv"), index=False, encoding="utf-8-sig")
        self._plot_mean_std_by_generation(pop_hist, mode, out_dir)
        self._plot_af_by_generation(pop_hist, mode, out_dir)
        print(f"  [{mode}] パレート解 {len(pareto)} 件（評価した条件 {len(all_eval)} 件）  {time.time() - t0:.0f}s")
        return pareto, all_eval, hist

    def save_rows(self, ids, path):
        """候補の条件の行（dispatcher.generate にそのまま渡せる形。index = candidate_id）を保存する。"""
        ids = [i for i in pd.unique(pd.Series(ids)) if i in self._rows]
        pd.DataFrame([self._rows[i] for i in ids], index=pd.Index(ids, name="candidate_id")).to_csv(
            path, encoding="utf-8-sig")

    @staticmethod
    def _obj_names(mode):
        return ["mu_O2_rate", "sigma_O2_rate", "mu_CO_selectivity", "sigma_CO_selectivity"]

    # ------------------------------------------------------------------
    # 結果の表
    # ------------------------------------------------------------------
    def _records(self, individuals):
        recs = []
        for ind in individuals:
            st = self._stats[ind.cache_key()]
            rec = {"candidate_id": candidate_id(ind), **describe_individual(ind)}
            for y in Y_NAMES:
                rec[f"mu_{y}"] = st[f"mu_{y}"]
                rec[f"sigma_{y}"] = st[f"sigma_{y}"]
            rec["violations"] = st["violations"]
            for y in Y_NAMES:
                p, q = st.get(f"pred_{y}"), st.get(f"gpsd_{y}")
                rec[f"sigma_between_seeds_{y}"] = float(np.std(p)) if p is not None else np.nan
                rec[f"sigma_gp_mean_{y}"] = float(np.sqrt(np.mean(q ** 2))) if q is not None else np.nan
                for j, s in enumerate(self.models[y].seeds):
                    rec[f"pred_{y}_seed{s}"] = float(p[j]) if p is not None else np.nan
                for j, s in enumerate(self.models[y].seeds):
                    rec[f"gpsd_{y}_seed{s}"] = float(q[j]) if q is not None else np.nan
            recs.append(rec)
        return pd.DataFrame(recs)

    def _population_records(self, pop, gen):
        """ある世代の集団の全個体の μ・σ・違反の数（同じ条件が複数いれば、その数だけ行がある）。"""
        rows = []
        for ind in pop:
            st = self._stats[ind.cache_key()]
            rows.append({"generation": gen, "candidate_id": candidate_id(ind),
                         "mu_O2_rate": st["mu_O2_rate"], "sigma_O2_rate": st["sigma_O2_rate"],
                         "mu_CO_selectivity": st["mu_CO_selectivity"],
                         "sigma_CO_selectivity": st["sigma_CO_selectivity"], "violations": ind.violations})
        return rows

    def _records_from_keys(self, keys):
        rows = []
        for k in keys:
            st = self._stats[k]
            if st["in_training"]:
                continue
            rows.append({"mu_O2_rate": st["mu_O2_rate"], "sigma_O2_rate": st["sigma_O2_rate"],
                         "mu_CO_selectivity": st["mu_CO_selectivity"],
                         "sigma_CO_selectivity": st["sigma_CO_selectivity"], "violations": st["violations"]})
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # 論文の手順（PF0 → 目標値の判定 → PF1）
    # ------------------------------------------------------------------
    def run_flow(self):
        pf0, all0, _ = self.run("PF0")
        t = self.targets
        exceed = (pf0["mu_O2_rate"] > t["O2_rate"]) & (pf0["mu_CO_selectivity"] > t["CO_selectivity"])
        for y in Y_NAMES:
            pf0[f"PTR_{y}"] = ptr(pf0[f"mu_{y}"], pf0[f"sigma_{y}"], t[y])
        pf0["PTR_product"] = pf0["PTR_O2_rate"] * pf0["PTR_CO_selectivity"]
        pf0["exceeds_both_targets"] = exceeds = exceed.to_numpy()
        pf0 = pf0.sort_values("PTR_product", ascending=False).reset_index(drop=True)
        pf0.to_csv(os.path.join(self.output_dir, "PF0", "PF0_pareto.csv"), index=False, encoding="utf-8-sig")
        n_ex = int(pf0["exceeds_both_targets"].sum())
        print(f"\n[判定] PF0 で μ が両方の目標値を超える候補: {n_ex} 件")
        summary = {"algorithm": self.algorithm, "targets": t, "y_max": self.y_max, "target_ratio": self.target_ratio,
                   "n_PF0": int(len(pf0)), "n_PF0_exceeding_both": n_ex}
        selected = None
        if n_ex > 0:
            ex = pf0[pf0["exceeds_both_targets"]]
            selected = ex.sort_values("PTR_product", ascending=False).iloc[[0]].copy()
            selected.insert(0, "selected_from", "PF0 (max PTR product)")
            summary["used"] = "PF0"
            self._plot_mean_std(all0, pf0, "PF0", os.path.join(self.output_dir, "PF0"), selected=selected)
            self._plot_mu_mu(all0, pf0, "PF0", os.path.join(self.output_dir, "PF0"), selected=selected)
        else:
            self._plot_mean_std(all0, pf0, "PF0", os.path.join(self.output_dir, "PF0"))
            self._plot_mu_mu(all0, pf0, "PF0", os.path.join(self.output_dir, "PF0"))
            pf1, all1, _ = self.run("PF1")
            best_rows = []
            for y in Y_NAMES:
                afs = acquisition(pf1[f"mu_{y}"], pf1[f"sigma_{y}"], self.y_max[y])
                for nm in AF_NAMES:
                    pf1[f"{nm}_{y}"] = afs[nm]
            for y in Y_NAMES:
                for nm in AF_NAMES:
                    i = int(pf1[f"{nm}_{y}"].to_numpy().argmax())
                    r = pf1.iloc[[i]].copy()
                    r.insert(0, "selected_from", f"PF1 (max {nm} of {y})")
                    best_rows.append(r)
            pf1.to_csv(os.path.join(self.output_dir, "PF1", "PF1_pareto.csv"), index=False, encoding="utf-8-sig")
            selected = pd.concat(best_rows, ignore_index=True)
            summary["used"] = "PF1"
            summary["n_PF1"] = int(len(pf1))
            d1 = os.path.join(self.output_dir, "PF1")
            self._plot_mean_std(all1, pf1, "PF1", d1)
            self._plot_mu_mu(all1, pf1, "PF1", d1)
            self._plot_af(pf1, d1)
        selected.to_csv(os.path.join(self.output_dir, "selected_candidates.csv"), index=False, encoding="utf-8-sig")
        self.save_rows(selected["candidate_id"].drop_duplicates(),
                       os.path.join(self.output_dir, "selected_candidates_rows.csv"))
        with open(os.path.join(self.output_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"\n[結果] {summary['used']} から選んだ候補 -> {os.path.join(self.output_dir, 'selected_candidates.csv')}")
        return selected, summary

    # ------------------------------------------------------------------
    # 図
    # ------------------------------------------------------------------
    def _plot_mean_std(self, all_eval, pareto, mode, out_dir, selected=None):
        """y ごとに 1 枚: 予測の標準偏差（横軸）–平均（縦軸）。灰 = 評価した全ての条件、
        色 = 最終世代のパレート解、破線 = 目標値、赤の星 = 選んだ候補（PF0 のとき）。
        出力: {mode}_mean_std_{y}.png"""
        plt.rcParams["font.size"] = FONT_SIZE
        ok = all_eval[all_eval["violations"] == 0]
        for y in Y_NAMES:
            fig, ax = plt.subplots(figsize=(7, 5.5))
            ax.scatter(ok[f"sigma_{y}"], ok[f"mu_{y}"], s=8, color="lightgray", label="evaluated")
            ax.scatter(pareto[f"sigma_{y}"], pareto[f"mu_{y}"], s=30, color="tab:blue" if mode == "PF0" else "tab:red",
                       edgecolors="black", linewidths=0.3, label=mode)
            ax.axhline(self.targets[y], color="green", ls="--", lw=1.5, label="target")
            if selected is not None:
                ax.scatter(selected[f"sigma_{y}"], selected[f"mu_{y}"], s=250, marker="*", color="red",
                           edgecolors="black", zorder=5, label="selected")
            ax.set_xlabel("std of predictions")
            ax.set_ylabel(f"mean of predicted\n{Y_LABELS[y]}")
            ax.legend(fontsize=14, loc="best")
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, f"{mode}_mean_std_{y}.png"), dpi=300)
            plt.close(fig)

    def _plot_mean_std_by_generation(self, pop_hist, mode, out_dir):
        """y ごとに 1 枚: 初期集団（0 世代）から最終世代までの全集団の、予測の標準偏差（横軸）–平均（縦軸）。
        色 = 世代（後の世代ほど上に描く）。違反のある個体（制約違反・学習データと同じ条件）は描かない。
        出力: {mode}_mean_std_by_generation_{y}.png"""
        plt.rcParams["font.size"] = FONT_SIZE
        ok = pop_hist[pop_hist["violations"] == 0].sort_values("generation", kind="stable")
        for y in Y_NAMES:
            fig, ax = plt.subplots(figsize=(7.5, 5.5))
            sc = ax.scatter(ok[f"sigma_{y}"], ok[f"mu_{y}"], c=ok["generation"], cmap="viridis",
                            vmin=0, vmax=int(pop_hist["generation"].max()), rasterized=True)
            cb = fig.colorbar(sc, ax=ax)
            cb.set_label("generation")
            ax.set_xlabel("std of predictions")
            ax.set_ylabel(f"mean of predicted\n{Y_LABELS[y]}")
            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, f"{mode}_mean_std_by_generation_{y}.png"), dpi=300)
            plt.close(fig)

    def _plot_af_by_generation(self, pop_hist, mode, out_dir):
        """獲得関数ごとに 1 枚: 初期集団（0 世代）から最終世代までの全集団の、O2 の獲得関数（横軸）–CO の獲得関数（縦軸）。
        色 = 世代（後の世代ほど上に描く）。獲得関数の式・y_best（データの最大値）は PF1_AF と同じ。
        違反のある個体は描かない。出力: {mode}_AF_by_generation/{mode}_AF_{獲得関数}_O2_vs_CO_by_generation.png"""
        plt.rcParams["font.size"] = FONT_SIZE
        ok = pop_hist[pop_hist["violations"] == 0].sort_values("generation", kind="stable")
        af = {y: acquisition(ok[f"mu_{y}"], ok[f"sigma_{y}"], self.y_max[y]) for y in Y_NAMES}
        af_dir = os.path.join(out_dir, f"{mode}_AF_by_generation")
        os.makedirs(af_dir, exist_ok=True)
        for nm in AF_NAMES:
            fig, ax = plt.subplots(figsize=(7.5, 5.5))
            sc = ax.scatter(af["O2_rate"][nm], af["CO_selectivity"][nm], c=ok["generation"], cmap="viridis",
                            vmin=0, vmax=int(pop_hist["generation"].max()), rasterized=True)
            cb = fig.colorbar(sc, ax=ax)
            cb.set_label("generation")
            ax.ticklabel_format(axis="both", style="sci", scilimits=(-3, 4))   # 小さい値（PI・EI）の目盛りが重ならないように
            ax.set_xlabel(f"{af_label(nm)} of O$_2$ rate")
            ax.set_ylabel(f"{af_label(nm)} of CO selectivity")
            fig.tight_layout()
            fig.savefig(os.path.join(af_dir, f"{mode}_AF_{nm}_O2_vs_CO_by_generation.png"), dpi=300)
            plt.close(fig)

    def _plot_mu_mu(self, all_eval, pareto, mode, out_dir, selected=None):
        plt.rcParams["font.size"] = FONT_SIZE
        fig, ax = plt.subplots(figsize=(7, 5.5))
        ok = all_eval[all_eval["violations"] == 0]
        ax.scatter(ok["mu_O2_rate"], ok["mu_CO_selectivity"], s=8, color="lightgray", label="evaluated")
        ax.scatter(pareto["mu_O2_rate"], pareto["mu_CO_selectivity"], s=30,
                   color="tab:blue" if mode == "PF0" else "tab:red", edgecolors="black", linewidths=0.3, label=mode)
        ax.axvline(self.targets["O2_rate"], color="green", ls="--", lw=1.5)
        ax.axhline(self.targets["CO_selectivity"], color="green", ls="--", lw=1.5, label="target")
        if selected is not None:
            ax.scatter(selected["mu_O2_rate"], selected["mu_CO_selectivity"], s=250, marker="*", color="red",
                       edgecolors="black", zorder=5, label="selected")
        ax.set_xlabel(f"mean of predicted {Y_LABELS['O2_rate']}")
        ax.set_ylabel(f"mean of predicted\n{Y_LABELS['CO_selectivity']}")
        ax.legend(fontsize=14, loc="best")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"{mode}_mean_O2_vs_CO.png"), dpi=300)
        plt.close(fig)

    def _plot_af(self, pf1, out_dir):
        """y ごと・獲得関数ごとに 1 枚: PF1 の候補を標準偏差（横軸）–平均（縦軸）の図に、獲得関数の値の色で表示
        （赤の星 = その獲得関数が最大の候補）。出力: PF1_AF/PF1_AF_{y}_{獲得関数}.png"""
        plt.rcParams["font.size"] = FONT_SIZE
        af_dir = os.path.join(out_dir, "PF1_AF")
        os.makedirs(af_dir, exist_ok=True)
        for y in Y_NAMES:
            for nm in AF_NAMES:
                v = pf1[f"{nm}_{y}"].to_numpy(dtype=float)
                fig, ax = plt.subplots(figsize=(7.5, 5.5))
                sc = ax.scatter(pf1[f"sigma_{y}"], pf1[f"mu_{y}"], c=v, cmap="viridis", s=40, edgecolors="black",
                                linewidths=0.3)
                i = int(np.argmax(v))
                ax.scatter(pf1[f"sigma_{y}"].iloc[i], pf1[f"mu_{y}"].iloc[i], s=300, marker="*", color="red",
                           edgecolors="black", zorder=5, label=f"{af_label(nm)} best")
                ax.axhline(self.targets[y], color="green", ls="--", lw=1.5, label="target")
                cb = fig.colorbar(sc, ax=ax)
                cb.set_label(af_label(nm))
                cb.formatter.set_powerlimits((-3, 4))
                cb.update_ticks()
                ax.set_xlabel("std of predictions")
                ax.set_ylabel(f"mean of predicted\n{Y_LABELS[y]}")
                ax.legend(fontsize=14, loc="best")
                fig.tight_layout()
                fig.savefig(os.path.join(af_dir, f"PF1_AF_{y}_{nm}.png"), dpi=300)
                plt.close(fig)

    def _plot_history(self, hist, mode, out_dir):
        """目的ごとに 1 枚: 世代ごとの集団の中の最良値。出力: {mode}_history/{mode}_history_{目的}.png"""
        if hist.empty:
            return
        plt.rcParams["font.size"] = FONT_SIZE
        h_dir = os.path.join(out_dir, f"{mode}_history")
        os.makedirs(h_dir, exist_ok=True)
        for nm in self._obj_names(mode):
            better = "min" if (mode == "PF0" and nm.startswith("sigma")) else "max"
            kind, y = nm.split("_", 1)
            fig, ax = plt.subplots(figsize=(7, 5.5))
            ax.plot(hist["generation"], hist[f"best_{nm}"], color="blue", lw=1.5)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
            ax.ticklabel_format(axis="y", useOffset=False)          # 「1e-5+1.39」のようなオフセット表記にしない
            ax.set_xlabel("Generation")
            ax.set_ylabel(f"{better} of {'mean' if kind == 'mu' else 'std'} of\npredicted {Y_LABELS[y]}")
            fig.tight_layout()
            fig.savefig(os.path.join(h_dir, f"{mode}_history_{nm}.png"), dpi=300)
            plt.close(fig)


def af_label(nm):
    """獲得関数の名前の表示（PI, EI, UCB (k = 0.5) など）"""
    return nm.replace("UCB_k", "UCB (k = ") + ")" if nm.startswith("UCB_k") else nm


def candidate_id(ind):
    """個体の条件（cache_key）から作る短い ID（同じ条件なら同じ ID）。"""
    import hashlib
    return "c" + hashlib.md5(repr(ind.cache_key()).encode("utf-8")).hexdigest()[:10]


def plot_fitting(models, out_dir):
    """全データで学習した 10 シードのモデルの、学習データの予測（μ ± σ。全分散）の yy プロット（確認用）。"""
    plt.rcParams["font.size"] = FONT_SIZE
    for y, m in models.items():
        x = m.x_train if m.kind == "desc" else m.table
        mu, sd = np.array([total_mean_sd(a, b) for a, b in zip(*m.predict_x(x))]).T
        yt = m.y_raw.to_numpy(dtype=float)
        lo, hi = min(yt.min(), (mu - sd).min()), max(yt.max(), (mu + sd).max())
        pad = 0.05 * (hi - lo)
        fig, ax = plt.subplots(figsize=(6.5, 6.5))
        ax.errorbar(yt, mu, yerr=sd, fmt="o", color="tab:blue", ecolor="gray", ms=5, capsize=2)
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "k-", lw=1)
        ax.set_xlim(lo - pad, hi + pad)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_aspect("equal")
        r2 = 1 - np.sum((yt - mu) ** 2) / np.sum((yt - yt.mean()) ** 2)
        ax.text(0.04, 0.96, f"{m.model_name}\nfitting r$^2$ = {r2:.3f}", transform=ax.transAxes, ha="left", va="top")
        ax.set_xlabel(f"actual {Y_LABELS[y]}")
        ax.set_ylabel(f"predicted μ ± σ ({len(m.seeds)} seeds)")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"fitting_yy_{y}.png"), dpi=300)
        plt.close(fig)


# =============================================================================
# 個体 -> 実験条件の表（前の逆解析 CocatalystNSGAII.run() の結果の条件列と同じ作り方）
# =============================================================================
def describe_individual(ind):
    d = ind.decode()
    active = [s for s in d["slots"] if s[0] != "None"]
    suf = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}
    wt_cols = {}
    for i, slot in enumerate(active, 1):
        cocat, lw = slot[0], slot[1]
        key = f"{suf[i]} cocatalyst loading [wt%]"
        if cocat in _SPD_SET:
            fixed2 = _SPD_FIXED_LOAD2.get(cocat)
            if fixed2 is not None:
                lw2 = fixed2
            elif cocat == "Ag-CrOx":
                lw2 = round(lw * (_MOLAR_MASS_SPD2["Ag-CrOx"] / _MOLAR_MASS["Ag"]), 4)
            else:
                lw2 = lw
            wt_cols[key] = f"{lw}+{lw2}"
        else:
            wt_cols[key] = lw
    for j in range(len(active) + 1, 5):
        wt_cols[f"{suf[j]} cocatalyst loading [wt%]"] = 0.0
    pd1, pd2, n_pd = "", "", 0
    for slot in d["slots"]:
        cocat, method, sol = slot[0], slot[2], slot[3]
        if cocat != "None" and ("PD" in method or "SPD" in method):
            n_pd += 1
            if n_pd == 1:
                pd1 = sol if sol != "None" else ""
            elif n_pd == 2:
                pd2 = sol if sol != "None" else ""
    return {
        "photocatalyst": d["photocatalyst"],
        "cocatalyst": "/".join(s[0] for s in reversed(active)) if active else "",
        "loading method": "/".join(s[2] for s in reversed(active)) if active else "",
        "Solution conditions at PD1": pd1,
        "Solution conditions at PD2": pd2,
        "timing for Starting Cr Support [h]": d["cr_timing"] if d["cr_timing"] != "None" else "",
        "pH conditions at LPR(Au)": d["ph_condition"] if d["ph_condition"] != "None" else "",
        **wt_cols,
        "total loading [wt%]": float(_compute_total_loading_wt(d["slots"])),
    }
