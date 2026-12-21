# -*- coding: utf-8 -*-
"""
Created on Fri Nov 21 10:37:26 2025

@author: Issa Onishi
"""

import re
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.stats import norm


def remove_highly_correlated_featuresX_new(df, threshold=0.95):
    corr_matrix = df.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    to_drop = []
    for column in tqdm(upper.columns, desc='Removing highly correlated features'):
        if any(upper[column] > threshold):
            to_drop.append(column)
    return df.drop(columns=to_drop)

def remove_low_variability_features(df, threshold=0.9):
    """1つの値が`threshold`を超える割合を占める特徴量を除去する。"""
    low_var_cols = []
    for col in tqdm(df.columns, desc='Removing low variability features'):
        top_ratio = df[col].value_counts(normalize=True, dropna=False).values[0]
        if top_ratio >= threshold:
            low_var_cols.append(col)
    return df.drop(columns=low_var_cols)

# ---------- BO用 Acquisition Function（PI/EI/UCB） ----------
def calc_PI(mu, sigma, f_best, xi=0.0):
    # sigma=0 は回避
    sigma = np.maximum(sigma, 1e-12)
    Z = (mu - f_best - xi) / sigma
    return norm.cdf(Z)

def calc_EI(mu, sigma, f_best, xi=0.0):
    sigma = np.maximum(sigma, 1e-12)
    Z = (mu - f_best - xi) / sigma
    return (mu - f_best - xi) * norm.cdf(Z) + sigma * norm.pdf(Z)

def calc_UCB(mu, sigma, kappa):
    return mu + kappa * sigma


# ---------- ハイパーパラメーターの辞書を作成する関数 ----------
def HyperParameterDictMaker(
        dt_estimators = 500,
        dt_max_depth = 25,
        pls_max_components = 30,
        gmm_max_components = 5,
        n_jobs = -1,
        randomseed = 42,
        max_depth_cv=False):

    param_dict = {
        "PLS": {
            "n_components": list(range(1, pls_max_components+1))
        },
        "RR": {
            "alpha": list(2.0 ** np.arange(-20, 9+1, dtype=float))
        },
        "LASSO": {
            "alpha": list(2.0 ** np.arange(-15, 0+1, dtype=float))
        },
        "EN": {
            "l1_ratio": [round(x, 10) for x in np.arange(0.0, 1.00+0.2, 0.2)],
            "alpha": list(2.0 ** np.arange(-15, 0))
        },
        "GMR": {
            "n_components": list(range(1, gmm_max_components + 1)),
            "covariance_type": ["full", "tied", "diag", "spherical"],
            "rep": ["mean"],
            "max_iter": [100],
            "random_state": [randomseed]
        },
        "VBGMR": {
            "n_components": list(range(1, gmm_max_components + 1)),
            "covariance_type": ["full", "tied", "diag", "spherical"],
            "weight_concentration_prior_type": ["dirichlet_process"],
            "weight_concentration_prior": [0.001, 0.01, 0.1, 1.0, 10.0],
            "rep": ["mean"],
            "max_iter": [200],
            "random_state": [randomseed]
        },
        "LSVR": {
            "C": list(2.0 ** np.arange(-5, 2+1, dtype=float)),
            "epsilon": list(2.0 ** np.arange(-15, 0+1, dtype=float))
        },
        "NLSVR": {
            "C": list(2.0 ** np.arange(-5, 10+1, dtype=float)),
            "epsilon": list(2.0 ** np.arange(-15, 0+1, dtype=float)),
            "gamma": list(2.0 ** np.arange(-20, 10+1, dtype=float))
        },
        "RF": {
            "n_estimators": [dt_estimators],
            "max_features": [round(x, 10) for x in np.arange(0.2, 1.2, 0.2)],
            "n_jobs": [n_jobs]
        },
        "GBDT": {
            "n_estimators": [dt_estimators]
        },
        "LGBM": {
            "n_estimators": [dt_estimators],
            "random_state": [randomseed],
            "verbose": [0],
            "n_jobs": [n_jobs]
        },
        "XGB": {
            "n_estimators": [dt_estimators],
            "random_state": [randomseed],
            "n_jobs": [n_jobs]
        },
        "ET": {
            "n_estimators": [dt_estimators],
            "n_jobs": [n_jobs]
        },
        "DT": {
            "random_state": [randomseed]
        }
    }

    # ====== max_depth / max_features を追加する処理 ======
    if max_depth_cv:
        param_dict["RF"]["max_depth"] = list(range(1, dt_max_depth+2, 2))
        param_dict["GBDT"]["max_depth"] = list(range(1, dt_max_depth+2, 2))
        param_dict["LGBM"]["max_depth"] = list(range(1, dt_max_depth+2, 2))
        param_dict["XGB"]["max_depth"] = list(range(1, dt_max_depth+2, 2))
        param_dict["ET"]["max_depth"] = list(range(1, dt_max_depth+2, 2))
        param_dict["DT"]["max_depth"] = list(range(1, dt_max_depth+2, 2))

    # 全モデル共通のシード（Research6: 分割・各モデルの乱数を同じシードで変える）。
    # train_model・RegressionHyperparameterOptimizer がここから読む（inner CV の分割、木系・DKL・HGP などの乱数）。
    param_dict["_seed"] = int(randomseed)

    return param_dict


def ClassificationHyperParameterDictMaker(
        dt_estimators=500,
        n_jobs=-1,
        randomseed=42):

    param_dict = {
        "LR": {
            "C": [0.01, 0.1, 1, 10],
            "penalty": ["l2"],
            "solver": ["liblinear"]
        },
        "kNN": {
            "n_neighbors": list(np.arange(3, 15, 2)),
            "weights": ["uniform", "distance"],
            "metric": ["euclidean"],
            "n_jobs": [n_jobs]
        },
        "LSVM": {
            "C": list(2.0 ** np.arange(-25, 5, dtype=float))
        },
        "NLSVM": {
            "C": list(2.0 ** np.arange(-5, 5, 1.0)),
            "gamma": list(2.0 ** np.arange(-5, 5, dtype=float))
        },
        "DT": {
            "max_depth": [5, 10, 15],
            "min_samples_split": [2],
            "min_samples_leaf": [2]
        },
        "RF": {
            "n_estimators": [dt_estimators],
            "max_depth": list(np.arange(5, 25, 5, dtype=int)),
            "n_jobs": [n_jobs]
        },
        "LGBM": {
            "n_estimators": [dt_estimators],
            "max_depth": [10, 15],
            "learning_rate": [0.15, 0.1, 0.05],
            "num_leaves": [25],
            "colsample_bytree": [1.0],
            "min_child_samples": [20],
            "min_sum_hessian_in_leaf": [1e-3],
            "random_state": [randomseed],
            "verbose": [-1],
            "n_jobs": [n_jobs]
        },
        "XGB": {
            "n_estimators": [dt_estimators],
            "max_depth": [10, 15],
            "learning_rate": [0.15, 0.1, 0.05],
            "colsample_bytree": [1.0],
            "random_state": [randomseed],
            "n_jobs": [n_jobs]
        },
        "GBDT": {
            "n_estimators": [dt_estimators * 2],
            "learning_rate": [0.15, 0.1, 0.05],
            "max_depth": [10, 15],
            "max_features": ["sqrt"],
            "min_samples_leaf": [10],
            "min_samples_split": [2]
        }
    }

    return param_dict


def expand_calc_methods(calculate_method_list, task='regression'):

    # ==================== 使用するモデルグループの定義 ====================
    if task == 'regression':

        GP_ALL   = [f"GP_{i}"  for i in range(11)]      # 0~11
        HGP_ALL  = [f"HGP_{i}" for i in range(11)]      # 0~11
        DKL_ALL  = [f"DKL_{i}" for i in range(12)]      # 0~11
        DKL2_ALL  = [f"DKL2_{i}" for i in range(12)]      # 0~11
        HDKL_ALL  = [f"HDKL_{i}" for i in range(12)]      # 0~11
        HDKL2_ALL = [f"HDKL2_{i}" for i in range(12)]     # 0~11

        method_dict = {
            "all": [
                "OLS","PLS","RR","LASSO","EN",
                *GP_ALL,
                *HGP_ALL,
                *DKL_ALL,
                *DKL2_ALL,
                *HDKL_ALL,
                *HDKL2_ALL,
                "LSVR","NLSVR","GMR","VBGMR",
                "DT","RF","XGB","LGBM","GBDT","ET"
            ],

            "lr": ["OLS","PLS","RR","LASSO","EN"],

            "dt": ["DT","RF","XGB","LGBM","GBDT","ET"],

            # GPR
            "gpr": GP_ALL,
            "gpr_light": [f"GP_{i}" for i in range(12) if i not in [3, 4]],
            "gpr_odd":  [m for m in GP_ALL if int(m.split("_")[1]) % 2 == 1],
            "gpr_even": [m for m in GP_ALL if int(m.split("_")[1]) % 2 == 0],

            # HGPR
            "hgpr": HGP_ALL,
            "hgpr_odd":  [m for m in HGP_ALL if int(m.split("_")[1]) % 2 == 1],
            "hgpr_even": [m for m in HGP_ALL if int(m.split("_")[1]) % 2 == 0],

            # DKL
            "dkl": DKL_ALL,
            "dkl_odd":  [m for m in DKL_ALL if int(m.split("_")[1]) % 2 == 1],
            "dkl_even": [m for m in DKL_ALL if int(m.split("_")[1]) % 2 == 0],
            "dkl2": DKL2_ALL,
            "dkl2_odd":  [m for m in DKL2_ALL if int(m.split("_")[1]) % 2 == 1],
            "dkl2_even": [m for m in DKL2_ALL if int(m.split("_")[1]) % 2 == 0],

            # HDKL
            "hdkl": HDKL_ALL,
            "hdkl_odd":  [m for m in HDKL_ALL if int(m.split("_")[1]) % 2 == 1],
            "hdkl_even": [m for m in HDKL_ALL if int(m.split("_")[1]) % 2 == 0],
            "hdkl2": HDKL2_ALL,
            "hdkl2_odd":  [m for m in HDKL2_ALL if int(m.split("_")[1]) % 2 == 1],
            "hdkl2_even": [m for m in HDKL2_ALL if int(m.split("_")[1]) % 2 == 0],

            # その他
            "svr": ["LSVR","NLSVR"],
            "gmr": ["GMR","VBGMR"],

            # 速度別グループ
            "high_speed_method": [
                "OLS","PLS","RR","LASSO",
                *[f"GP_{i}" for i in range(11) if i not in [3, 4]],
                "NLSVM" if False else "NLSVR","DT","LGBM","XGB","GBDT","ET"
            ],

            "low_speed_method": [
                "EN",
                *[f"GP_{i}" for i in [3, 4, 11]],
                *HGP_ALL,
                *DKL_ALL,
                *DKL2_ALL,
                *HDKL_ALL,
                *HDKL2_ALL,
                "LSVR","GMR","VBGMR","RF"
            ]
        }

    elif task == 'classification':
        method_dict = {
            "all":    ["LR","LDA","NB","kNN","LSVM","NLSVM","DT","RF","XGB","LGBM","GBDT"],
            "linear": ["LR","LDA"],
            "nb":     ["NB"],
            "knn":    ["kNN"],
            "svm":    ["LSVM","NLSVM"],
            "dt":     ["DT","RF","XGB","LGBM","GBDT"]
        }

    else:
        raise ValueError(f"Unknown task: {task}. Choose 'regression' or 'classification'.")

    # ==================== 有効なメソッド集合 ====================
    ALL_METHODS = set(method_dict["all"])

    methods = []

    for frag in calculate_method_list:
        sub_frags = frag.split("+") if "+" in frag else [frag]

        for sf in sub_frags:
            if sf in method_dict:
                methods.extend(method_dict[sf])
            elif sf in ALL_METHODS:
                methods.append(sf)
            else:
                raise ValueError(f"Unknown method fragment: {sf}")

    return methods


# ---------- EGISV関数用 ----------
def normalize_cocatalyst_token(tok):
    tok = tok.strip()

    # 酸化物の正規化
    if re.match(r"^Co(O|Ox|[0-9])", tok):
        return "CoOx"
    if re.match(r"^Cr(O|Ox|[0-9])", tok):
        return "CrOx"

    # 単体元素
    if tok in ["Ag", "Au", "Rh", "Pd", "Ni", "Cu"]:
        return tok

    return None


def extract_cocatalyst_groups(s, cocatalyst_group_list):
    if s in ["None", "", None]:
        return []

    tokens = re.split(r"[/-]", s)
    groups = []

    for tok in tokens:
        g = normalize_cocatalyst_token(tok)
        if g is not None and g in cocatalyst_group_list:
            groups.append(g)

    return list(set(groups))


# ---------- 逆解析用サンプル生成のための関数 ----------
def count_PD(method_str):
    return sum(m == "PD" for m in split_methods(method_str))

def split_cocats(x):
    if pd.isna(x):
        return []
    return [p for p in re.split(r'[/\\-]', x) if p]

def split_methods(x):
    if pd.isna(x):
        return []
    return [p for p in x.split('/') if p]

def contains_LPR(m):
    return "LPR" in m

def contains_PD(m):
    return "PD" in m

def contains_SPD(m):
    return "SPD" in m

def make_get_solution(cocats, is_single):
    def get_solution(m1, m2):
        # --- Loading method の結合 ---
        m_combined = f"{m1}/{m2}"

        # --- ① PD / SPD を含まない → None ---
        if ("PD" not in m_combined) and ("SPD" not in m_combined):
            return ["None"]   # 1通りのみ（None）

        # --- ② PD / SPD を含む → 条件に応じて複数候補を返す ---
        results = []

        # CoOx, MnOx / Cr 系 → Pure Water 1通り
        if any(x in {"CoOx", "CrOx", "Cr2O3", "MnOx"} for x in cocats):
            results.append("Pure Water")
            return results

        # Ag / Au → Pure Water と acidic（2通り）
        if any(x in {"Ag", "Au"} for x in cocats):
            results.append("Pure Water")
            results.append("acidic aqueous solution")
            return results

        # Cu / Ni / Pd / Rh → methanol と Pure Water（2通り）
        if any(x in {"Cu", "Ni", "Pd", "Rh"} for x in cocats):
            results.append("10 vol% methanol")
            results.append("Pure Water")
            return results

        # その他（通常出ないが）→ Pure Water のみ
        return ["Pure Water"]

    return get_solution

def generate_solution_conditions(cocatalyst_str, method_str):

    n_pd = count_PD(method_str)

    base_conditions = [
        "Pure Water",
        "acidic aqueous solution",
        "10 vol% methanol"
    ]

    cocat_list  = cocatalyst_str.split("/")
    method_list = method_str.split("/")

    # 安全ルール
    for coc, met in zip(cocat_list, method_list):
        if met == "PD" and coc in ["Ru", "RuOx", "IrOx"]:
            base_conditions = ["Pure Water"]
            break

    # CoOx-PDの場合はmethanolを除去
    for coc, met in zip(cocat_list, method_list):
        if coc == "CoOx" and met == "PD":
            if "10 vol% methanol" in base_conditions:
                base_conditions.remove("10 vol% methanol")
            break

    if "Cr2O3" in cocatalyst_str and "Rh" in cocatalyst_str:
        base_conditions.append(
            "In pure water, Cr2O3/Rh only in air"
        )

    # -------------------------------------------------
    # 重要な修正ポイント
    # -------------------------------------------------

    # 担持ステップなし
    if n_pd == 0 and "SPD" not in method_str:
        return [("None", "None")]

    # SPDのみ、または単一PD
    if n_pd == 1 or (n_pd == 0 and "SPD" in method_str):
        return [(c, "None") for c in base_conditions]

    # PDステップが2回
    return [(c, c) for c in base_conditions]

def generate_cr_timing(cocatalyst_str, method_str):
    cocats = split_cocats(cocatalyst_str)
    methods = split_methods(method_str)

    # スロット不整合は即 None
    if len(cocats) != len(methods):
        return ["None"]

    # 対象組合せのみ
    has_target_combo = (
        ("Cr2O3" in cocats and "Au" in cocats) or
        ("CrOx" in cocats and "CoOx" in cocats and "Au" in cocats) or
        ("Cr2O3" in cocats and "CoOx" in cocats and "Au" in cocats)
    )
    if not has_target_combo:
        return ["None"]

    # Au が LPR のときのみ
    au_is_lpr = any(
        c == "Au" and m == "LPR"
        for c, m in zip(cocats, methods)
    )
    if not au_is_lpr:
        return ["None"]

    # このときのみ 0 h / 3 h
    return ["0 h", "3 h"]



# ---------- 全メソッドマップ（ベースデータに限定しない） ----------
def generate_full_method_map():
    """
    各助触媒について、有効な単一ステップ手法のリストを対応付けた辞書を返す。
    01_Inverse_Sample_Generationで構築されるベースデータ由来のmethod_mapとは異なり、
    データに存在するかどうかに関わらず、化学的に妥当な組み合わせを全て網羅する。

    01_Inverse_Sample_Generation.py (v2) が、学習データセットに現れない
    (cocat, method) の組を許容するために使用する。
    """
    full_map = {
        "Ag":    ["LPR", "DP", "PD"],
        "Au":    ["LPR"],
        "Cu":    ["LPR", "DP", "PD"],
        "Ni":    ["DP", "PD"],
        "Pd":    ["DP", "PD"],
        "Rh":    ["DP", "PD"],
        "CoOx":  ["DP", "PD"],
        "MnOx":  ["PD"],
        "IrOx":  ["PD"],
        "RuO2":  ["PD", "H2-red.(473K-2h)"],
        "CrOx":  ["PD"],
        "Cr2O3": ["PD"],
    }
    return full_map


# ---------- CrOx の eqmol_M を決める関数 ----------
metal_set = {}
def get_M_for_CrOx(cocats):
    """
    cocats = [2nd, 1st] の順
    CrOx の直前に来る「金属」だけを M として採用
    """
    if "CrOx" not in cocats:
        return None
    idx = cocats.index("CrOx")

    # 直前方向（左→右:2nd→1st）
    for k in range(idx - 1, -1, -1):
        if cocats[k] in metal_set:
            return cocats[k]
    return None