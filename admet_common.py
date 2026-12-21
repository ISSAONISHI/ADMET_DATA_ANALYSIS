"""
03・04 で共通に使う設定・データ分割・前処理。

データ分割
----------
全データを train : val : test = 7 : 1.5 : 1.5 に分割する（シャッフルあり、シード固定）。
分割は 03 と 04 で完全に共通。同じ (dataset, seed) なら必ず同じ行が同じ split に入る。

    train : モデルの学習、PCA / t-SNE の fit、前処理の決定（削除する変数の決定）
    val   : 最良の回帰手法の選択
    test  : 最終評価

val は手法の選択にのみ使い、学習には使わない（test 評価に使うモデルは train のみで学習したもの）。
ハイパーパラメータは train 内の 5-fold CV で選ぶ。

前処理
------
すべて **train の統計量だけ** で削除する変数を決め、同じ列を val / test にも適用する。
適用順:

    1. inf / float32 の表現範囲超過を NaN 化し、train に欠損がある列を削除
    2. train の分散が 0（var <= 1e-12）の列を削除
    3. 低変動フィルタ: 最頻値の占有率が 99% 以上の列を削除
    4. 高相関フィルタ: 相関係数の絶対値が 0.98 を超える組の片方を削除
    5. スミルノフ・グラブス検定: 記述子の尖度が外れ値（上側）になる記述子を削除

5 は 240507_onishi_課題16.py の実装を踏襲する。すなわち「記述子の値」ではなく
「各記述子の尖度 x.kurt() を 1 個のデータ点とみなした検定」で、信頼率 99.99%、
検出されなくなるまで 1 個ずつ反復除去する。
元コードは G_plus（尖度が大きすぎる）と G_minus（小さすぎる）の両方を外れ値としたが、
本プロジェクトでは「大きな外れ値がある記述子を削除する」という目的に合わせ、
**G_plus のみ** を判定する片側検定に変更している。tau の式・信頼率・反復は元のまま。
0/1 の 2 値しか取らない列（フィンガープリント）は 5 の対象外とする。

回帰手法
--------
1290 件未満 : lr + svr + dt + gpr_light + gmr（GP_11 を除く 24 手法）
1290 件以上 : OLS, PLS, RR, NLSVR, LGBM, DT の 6 手法
              （GPR は O(n^3)、GMR の cv_bo・RF・XGB・GBDT・ET も重いため除外）
"""

import os
import re

import numpy as np
import pandas as pd
from scipy import stats

from onikit import FeatureRemover
from onikit.BasicFuncion import expand_calc_methods

FLT32_MAX = np.finfo(np.float32).max

# ==============================================================================
# 設定
# ==============================================================================
DESCRIPTOR_DIR = "./dataset/descriptor"

DATASETS = [
    "Caco2_Wang",
    "Lipophilicity_AstraZeneca",
    "PPBR_AZ",
    "VDss_Lombardo",
    "Half_Life_Obach",
    "Clearance_Hepatocyte_AZ",
    "Clearance_Microsome_AZ",
    "LD50_Zhu",
]

DESCRIPTORS = [
    "RDKit",
    "Mordred",
    "MACCSKeys",
    "ECFP1",
    "ECFP2",
    "ECFP3",
    "ECFP4",
    "pymatgen",
    "combined",
]

# --- データ分割 ---
RANDOM_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# --- 前処理 ---
VAR_EPS = 1e-12            # 分散0とみなす閾値
LOW_VARIABILITY_THRESHOLD = 0.99   # 最頻値の占有率がこれ以上なら削除
CORRELATION_THRESHOLD = 0.98       # 相関がこれを超える組の片方を削除
GRUBBS_CONFIDENCE_PERCENTAGE = 99.99

# --- 回帰手法 ---
LARGE_DATA_THRESHOLD = 1290
METHOD_FRAGMENTS_SMALL = ["lr", "svr", "dt", "gpr_light", "gmr"]
EXCLUDED_METHODS = ["GP_11"]
METHODS_LARGE = ["OLS", "PLS", "RR", "NLSVR", "LGBM", "DT"]

INNER_FOLD = 5


def methods_for(n_samples):
    """データ件数に応じた回帰手法のリストを返す。"""
    if n_samples >= LARGE_DATA_THRESHOLD:
        return list(METHODS_LARGE)
    methods = expand_calc_methods(METHOD_FRAGMENTS_SMALL)
    return [m for m in methods if m not in EXCLUDED_METHODS]


def safe_name(name):
    return re.sub(r"[^\w]", "_", str(name))


# ==============================================================================
# 記述子テーブルの読み込み
# ==============================================================================
def descriptor_path(dataset, descriptor, descriptor_dir=DESCRIPTOR_DIR):
    return os.path.join(descriptor_dir, f"{dataset}_{descriptor}_descriptor.csv")


def load_descriptor_table(dataset, descriptor, descriptor_dir=DESCRIPTOR_DIR):
    """02 が出力した記述子CSVを読む。

    CSV の形式: index = SMILES, 1列目 = y（列名はデータセット名）, 2列目以降 = 記述子。
    SMILES は重複しうるので index には使わず、行番号を index にして SMILES は別に返す。

    戻り値: (x, y, smiles)  読み込めなければ (None, None, None)
    """
    path = descriptor_path(dataset, descriptor, descriptor_dir)
    if not os.path.exists(path):
        return None, None, None

    df = pd.read_csv(path, index_col=0)
    smiles = df.index.astype(str).to_numpy()
    df = df.reset_index(drop=True)
    df.columns = [safe_name(c) for c in df.columns]

    y_col = safe_name(dataset)
    if y_col not in df.columns:
        y_col = df.columns[0]

    y = df[y_col].astype(float)
    x = df.drop(columns=[y_col])

    # 数値として読めない列があれば落とす（例: complex がそのまま文字列で書かれた列）。
    # 02 側で実部に直しているので通常は 0 列。
    bad = [c for c in x.columns if not pd.api.types.is_numeric_dtype(x[c])]
    if bad:
        print(f"    [warn] 数値でない列を削除: {len(bad)} 列 "
              f"({', '.join(map(str, bad[:5]))}{' ...' if len(bad) > 5 else ''})")
        x = x.drop(columns=bad)

    # y が欠損している行を落とす
    valid = y.notna().to_numpy()
    x, y, smiles = x.loc[valid].reset_index(drop=True), y.loc[valid].reset_index(drop=True), smiles[valid]
    return x, y, smiles


# ==============================================================================
# データ分割（03・04 で共通）
# ==============================================================================
def split_indices(n_samples, seed=RANDOM_SEED):
    """train : val : test = 7 : 1.5 : 1.5 の位置インデックスを返す。

    同じ (n_samples, seed) なら必ず同じ結果になる。
    """
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_samples)

    n_train = int(round(n_samples * TRAIN_RATIO))
    n_val = int(round(n_samples * VAL_RATIO))

    train_idx = np.sort(perm[:n_train])
    val_idx = np.sort(perm[n_train:n_train + n_val])
    test_idx = np.sort(perm[n_train + n_val:])
    return train_idx, val_idx, test_idx


# ==============================================================================
# 前処理
# ==============================================================================
def _binary_columns(x_train):
    """0 と 1 しか取らない列（フィンガープリント）の列名を返す。"""
    cols = []
    for col in x_train.columns:
        vals = pd.unique(x_train[col].dropna())
        if len(vals) <= 2 and set(np.asarray(vals, dtype=float)) <= {0.0, 1.0}:
            cols.append(col)
    return cols


def smirnov_grubbs_outlier_inspection(data, label=None,
                                      confidence_percentage=GRUBBS_CONFIDENCE_PERCENTAGE,
                                      upper_only=True):
    """スミルノフ・グラブス検定で外れ値の index を返す。

    240507_onishi_課題16.py の実装がもと。tau の式・信頼率・反復除去はそのまま。
    upper_only=True のときは G_plus（上側）だけを判定する。
    """
    if label is None:
        raise ValueError("Label is not specified.")

    alpha = (100 - confidence_percentage) / 100
    data = data.copy()
    outliers = []
    n = len(data)

    while True:
        if n < 3:
            break
        t = stats.t.ppf(1 - alpha / (2 * n), n - 2)
        tau = (n - 1) * t / np.sqrt(n * (n - 2) + n * t ** 2)
        mean_value = data[label].mean()
        std_dev = data[label].std(ddof=1)
        if not np.isfinite(std_dev) or std_dev == 0:
            break

        max_value = data[label].max()
        min_value = data[label].min()
        G_plus = (max_value - mean_value) / std_dev
        G_minus = (mean_value - min_value) / std_dev

        if G_plus > tau:
            outlier_index = data[label].idxmax()
        elif (not upper_only) and G_minus > tau:
            outlier_index = data[label].idxmin()
        else:
            break

        outliers.append(outlier_index)
        data = data.drop(outlier_index)
        n -= 1

    return outliers


def preprocess(x, train_idx, verbose=True):
    """train の統計量だけで残す列を決め、同じ列構成の x を返す。

    戻り値: (x_filtered, log)
        log は各段階で残った列数の記録（dict）。
    """
    log = {"n_features_input": x.shape[1]}

    # --- 1. inf / float32 範囲超過を NaN 化し、train に欠損がある列を削除 ---
    x = x.replace([np.inf, -np.inf], np.nan)
    x = x.where(np.abs(x) <= FLT32_MAX, np.nan)

    x_train = x.iloc[train_idx]
    keep = x_train.notna().all(axis=0)
    x = x.loc[:, keep]
    log["after_dropna_train"] = x.shape[1]

    # train で決めた列に val / test の欠損が残ると予測時に落ちるため、ここで併せて除く。
    # （「train において欠損がある変数を削除」という指定には無い処理なので、件数を記録する）
    keep_all = x.notna().all(axis=0)
    n_nan_outside = int((~keep_all).sum())
    if n_nan_outside:
        x = x.loc[:, keep_all]
    log["dropped_nan_in_val_or_test"] = n_nan_outside
    log["after_dropna_all"] = x.shape[1]

    # --- 2. train の分散が 0 の列を削除 ---
    x_train = x.iloc[train_idx]
    x = x.loc[:, x_train.var() > VAR_EPS]
    log["after_var0"] = x.shape[1]

    # --- 3. 低変動フィルタ（最頻値の占有率） ---
    x_train = x.iloc[train_idx]
    x_train_f = FeatureRemover.remove_low_variability_features(
        x_train, threshold=LOW_VARIABILITY_THRESHOLD)
    x = x[x_train_f.columns]
    log["after_low_variability"] = x.shape[1]

    # --- 4. 高相関フィルタ ---
    x_train = x.iloc[train_idx]
    x_train_f = FeatureRemover.remove_highly_correlated_featuresX_new(
        x_train, threshold=CORRELATION_THRESHOLD)
    x = x[x_train_f.columns]
    log["after_correlation"] = x.shape[1]

    # --- 5. スミルノフ・グラブス検定（記述子の尖度、上側のみ） ---
    x_train = x.iloc[train_idx]
    binary_cols = _binary_columns(x_train)
    target_cols = [c for c in x.columns if c not in binary_cols]
    log["n_binary_features"] = len(binary_cols)

    if len(target_cols) >= 3:
        kurt = pd.DataFrame(x_train[target_cols].kurt(), columns=["kurtosis"])
        kurt = kurt.replace([np.inf, -np.inf], np.nan).dropna()
        dropped = smirnov_grubbs_outlier_inspection(kurt, label="kurtosis", upper_only=True)
        x = x.drop(columns=dropped)
        log["n_dropped_by_grubbs"] = len(dropped)
    else:
        log["n_dropped_by_grubbs"] = 0

    log["n_features_output"] = x.shape[1]

    if verbose:
        print(f"    前処理: {log['n_features_input']} -> 欠損 {log['after_dropna_all']}"
              f" -> 分散0 {log['after_var0']}"
              f" -> 低変動 {log['after_low_variability']}"
              f" -> 相関 {log['after_correlation']}"
              f" -> グラブス {log['n_features_output']}"
              f"  (2値列 {log['n_binary_features']}, "
              f"val/test欠損で追加削除 {log['dropped_nan_in_val_or_test']})")

    return x, log


def autoscale(x, train_idx):
    """train の平均・標準偏差でオートスケーリングする（std=0 の列は 1 で割る）。"""
    x_train = x.iloc[train_idx]
    mean = x_train.mean()
    std = x_train.std().replace(0, 1)
    return (x - mean) / std
