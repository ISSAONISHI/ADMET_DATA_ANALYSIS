# -*- coding: utf-8 -*-
"""
onikit.reg_common

01〜04（回帰分析・GA変数選択・変数重要度計算）で共通して使う設定・関数をまとめたモジュール。
onikitパッケージの一部として配置し、01〜04からは `from onikit import reg_common as rc` で読み込む。

旧コード（光触媒研究コード/3_Regression Analysis）との主な違い:
  - 記述子CSVは desc_vol{1-6}_maceuma.csv の6種類（吸着エネルギーは MACE+UMA）
    （旧: cocatalyst_v4_RD1〜RD10 × DOS種別で多数のパターンが存在した）
  - 記述子CSV自体にX（記述子）とY（O2 rate, CO selectivity）が両方含まれている
    （旧: 記述子CSVはXのみで、Yは別ファイルcocatalyst_v4.csvからreindexして結合していた）
  - 光触媒のダミー変数・hkl面の情報は含まれない
  - EGISVモード（助触媒元素グループ単位のLeave-Group-Out評価）は今回は実装しない
    （新しい記述子CSVには、グループ分けに使う生の"cocatalyst"文字列カラムが含まれていないため）
"""

import os
import re
import warnings

import numpy as np
import pandas as pd
from scipy.special import logit as scipy_logit, expit as scipy_expit

from sklearn.model_selection import KFold, LeaveOneOut, train_test_split

from onikit.BasicFuncion import (
    remove_highly_correlated_featuresX_new,
    remove_low_variability_features,
)
from onikit.machine_learning_pipeline import run_dcv_fold_loop, _read_status, _failed_methods
from onikit.result_maker import RegressionEvaluator, YYPlotmaker
from onikit.SpecialKFold import FullFitCV, HoldoutCV

warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", message=".*_count_physical_cores.*")

FLT32_MAX = np.finfo(np.float32).max

# ==============================================================================
# 記述子パターン（dataset/ 直下のファイル名, 拡張子なし）
# 01_吸着エネルギー記述子構築.py が出力する desc_vol{1-6}_maceuma.csv の6種類。
#   vol1: スロット別・生の吸着エネルギー
#   vol2: スロット別・律速段階に圧縮した記述子
#   vol3: 系全体で集約（vol1ベース）
#   vol4: 系全体で集約（vol2ベース）
#   vol5: vol4 + CO2 還元と水素生成の競合を表す差分記述子（dE_COOH_H, dE_CO_H。系全体で集約）
#   vol6: vol5 の 2 つの面（f001, f110）を等量の重みで平均してから系全体で集約
# ==============================================================================
DESCRIPTOR_SOURCES = ["maceuma"]
DESCRIPTOR_VOLS     = [1, 2, 3, 4, 5, 6]
DESCRIPTOR_PATTERNS = [
    f"desc_vol{n}_{src}" for n in DESCRIPTOR_VOLS for src in DESCRIPTOR_SOURCES
]

DATASET_DIR = "./dataset"

# ==============================================================================
# 目的変数
# ==============================================================================
TARGET_COLS_RAW = ["O2 rate", "CO selectivity"]
TARGET_COLS = [re.sub(r"[^\w]", "_", c) for c in TARGET_COLS_RAW]  # ["O2_rate", "CO_selectivity"]

# "normal" : 変換なし
# "log"    : np.log（逆変換: np.exp）
# "logit"  : scipy_logit（逆変換: scipy_expit）
Y_TRANSFORMS = {
    "O2_rate":        ["normal"],
    "CO_selectivity": ["log", "logit"],
}
LOGIT_CLIP_EPS = 1e-4
LOG_CLIP_EPS   = 1e-6

# ==============================================================================
# 実験条件カラム（分散・相関フィルタの対象外とするカラム）
# 担持量・担持方法・溶液条件・LPR の ΔT・Au LPR flag・pH・タイミング・分離回収方法を識別するパターン。
# CoreShell_ElectroNegativity（コアシェル助触媒の電気陰性度記述子）はここには
# 含めない＝物性記述子と同様にフィルタ対象とする。
# ==============================================================================
COND_PATTERNS = [
    "_loading_micromol",
    "_loading_method_",
    "Solution_conditions_",
    "DeltaT_during_LPR_",
    "Au_LPR_flag",
    "pH_conditions_",
    "timing_for_Starting_Cr_Support_",
    "separation_and_recovery_method_",
]


# ==============================================================================
# 目的変数の変換
# ==============================================================================
def apply_y_transform(y_series, transform):
    if transform == "normal":
        return y_series.copy()
    elif transform == "log":
        return np.log(y_series.clip(lower=LOG_CLIP_EPS))
    elif transform == "logit":
        return y_series.clip(lower=LOGIT_CLIP_EPS, upper=1.0 - LOGIT_CLIP_EPS).apply(scipy_logit)
    else:
        raise ValueError(f"Unknown transform: {transform}")


def apply_y_inverse_transform(pred_series, transform):
    if transform == "normal":
        return pred_series.copy()
    elif transform == "log":
        return pred_series.apply(np.exp)
    elif transform == "logit":
        return pred_series.apply(scipy_expit)
    else:
        raise ValueError(f"Unknown transform: {transform}")


# ==============================================================================
# 記述子CSVの読み込み（X, y を分離し、ダミー変数化・欠損/低分散除去まで行う）
# ==============================================================================
def safe_mkdir(path):
    os.makedirs(path, exist_ok=True)


def load_descriptor_table(base_data_name):
    """
    dataset/{base_data_name}.csv を読み込み、列名をサニタイズしてそのまま返す
    （X/Yの分離やフィルタはまだ行わない）。
    """
    file_name = f"{DATASET_DIR}/{base_data_name}.csv"
    if not os.path.exists(file_name):
        return None
    df = pd.read_csv(file_name, index_col=0, header=0, na_values=[], keep_default_na=False)
    df.columns = [re.sub(r"[^\w]", "_", c) for c in df.columns]
    return df


def is_ga_pattern(pattern):
    """記述子パターン名がGA選択済み（02の出力）かどうかを判定する。"""
    return pattern not in DESCRIPTOR_PATTERNS


def build_x_y(base_data_name, y_name, apply_corr_filter=True):
    """
    記述子CSV（X・Y同居）を読み込み、指定した目的変数y_nameに対する
    (x, y) を組み立てる。

    apply_corr_filter=True の場合、実験条件カラム（COND_PATTERNS）を除いた
    記述子カラムに対して、低分散・高相関フィルタをかける（01用）。
    GA選択済みCSVを読み込む03では、追加フィルタをかけないため False にする。

    戻り値: (x, y) または、読み込み・カラムが無ければ (None, None)
    """
    df = load_descriptor_table(base_data_name)
    if df is None:
        return None, None
    if y_name not in df.columns:
        return None, None

    y = df[y_name]
    valid_mask = ~y.isna()
    df = df.loc[valid_mask]
    y = y.loc[valid_mask]

    data = pd.get_dummies(df.drop(columns=TARGET_COLS, errors="ignore"), drop_first=False)
    for col in data.select_dtypes(include=["uint8", "bool"]).columns:
        data[col] = data[col].astype(int)
    data.columns = [re.sub(r"[^\w]", "_", c) for c in data.columns]

    x = data.replace([np.inf, -np.inf], np.nan)
    x = x.where(np.abs(x) <= FLT32_MAX, np.nan)
    x = x.dropna(axis=1)
    x = x.loc[:, x.var() > 1e-12]

    if apply_corr_filter:
        x_cond_cols = [c for c in x.columns if any(p in c for p in COND_PATTERNS)]
        x_desc_cols = [c for c in x.columns if c not in x_cond_cols]

        x_desc_filtered = remove_low_variability_features(x[x_desc_cols], threshold=0.98)
        x_desc_filtered = remove_highly_correlated_featuresX_new(x_desc_filtered, threshold=0.99)
        x = pd.concat([x_desc_filtered, x[x_cond_cols]], axis=1)

    return x, y


# ==============================================================================
# 回帰実行（DCV / Fitting / Holdout）
# 01（全記述子）・03（GA選択済み記述子）の両方から共通で呼び出す。
# EGISV（助触媒元素グループ単位のLeave-Group-Out）は今回は非対応。
# ==============================================================================
MODES = ["DCV", "Fitting", "Holdout"]


def _evaluate_and_plot(y, y_predict_all, methods, transform, yyplot_folder, plot_suffix=""):
    """y_predict_all（各モデルの予測値）を評価し、YYプロットを保存し、評価表を返す。"""
    evaluator = RegressionEvaluator()
    plotter = YYPlotmaker()
    for model_name in methods:
        try:
            if pd.isna(y_predict_all[model_name]).any():
                continue
            y_pred_eval = apply_y_inverse_transform(y_predict_all[model_name], transform)
            evaluator.evaluate(y, y_pred_eval, model_name)
            plotter.plot(y, y_pred_eval, method=model_name,
                         yyplot_folder=yyplot_folder,
                         plot_name=f"yyplot_{model_name}{plot_suffix}")
        except Exception as e:
            print(f"  [Eval error] {model_name}: {e}")
    return evaluator.df


def _load_or_init_predict_all(path, y):
    if os.path.exists(path):
        return pd.read_csv(path, index_col=0)
    return pd.DataFrame(index=y.index, columns=[])


def result_dir(mode, outer_fold_number, seed, pattern, y_name, transform):
    """run_regression() の出力先: ./{mode} result/reg outer {N}/seed {seed}/{pattern}/{y_name} {transform}"""
    return f"./{mode} result/reg outer {outer_fold_number}/seed {seed}/{pattern}/{y_name} {transform}"


def run_regression(pattern, y_name, transform, x, y, mode, methods, param_dict,
                    outer_fold_number=10, inner_fold_number=5, randomseed=42,
                    train_size=0.7, holdout_shuffle=True, calc_restart=True, verbose=True,
                    calc_mode="sequential", n_jobs=1):
    """
    1つの (記述子パターン, y_name, transform) の組について、指定モードで回帰を実行し、
    予測値CSV・評価表CSV・YYプロットを保存する。

    randomseed（Research6）: outer の分割・inner CV の分割・各モデルの乱数を、すべてこのシードにする
    （param_dict の _seed もこの値で上書きする。Bouthillier et al. 2021 の FixHOptEst(k, All) の考え方）。
    出力先: result_dir() = ./{mode} result/reg outer {outer_fold_number}/seed {randomseed}/{pattern}/{y_name} {transform}/
    calc_mode: "sequential"（従来どおり） / "parallel"（(fold, 手法) をシングルスレッドで n_jobs 個並列）
    ある fold で失敗した手法は、この組では失敗として残りの fold を計算せず、予測値・評価から除く
    （記録: result folder/{y_name} method status.csv。run_dcv_fold_loop の docstring 参照）。
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode: {mode} (choose from {MODES})")

    param_dict = {**param_dict, "_seed": int(randomseed)}   # 分割と各モデルの乱数を同じシードにする
    y_folder = f"{y_name} {transform}"
    base = result_dir(mode, outer_fold_number, randomseed, pattern, y_name, transform)
    result_folder = f"{base}/result folder"
    yyplot_folder = f"{base}/yyplot folder"
    safe_mkdir(result_folder)
    safe_mkdir(yyplot_folder)

    y_model = apply_y_transform(y, transform)
    y_predict_all_path = f"{result_folder}/{y_name} predicted all.csv"
    evaluation_parameter_path = f"{result_folder}/{y_name} evaluation parameter.csv"
    status_path = f"{result_folder}/{y_name} method status.csv"

    print(f"\n{'='*60}\n[{mode}] {pattern} | y={y_folder}\n{'='*60}")

    if mode == "DCV":
        outer_cv = (LeaveOneOut() if outer_fold_number == "LOO"
                    else KFold(n_splits=outer_fold_number, shuffle=True, random_state=randomseed))
        actual_outer_fold_number = outer_fold_number
    elif mode == "Fitting":
        outer_cv = FullFitCV()
        actual_outer_fold_number = 1
    else:  # Holdout
        train_idx, test_idx = train_test_split(
            np.arange(len(x)), train_size=train_size,
            shuffle=holdout_shuffle,
            random_state=randomseed if holdout_shuffle else None,
        )
        outer_cv = HoldoutCV(train_idx, test_idx)
        actual_outer_fold_number = 1

    y_predict_all = _load_or_init_predict_all(y_predict_all_path, y)
    y_updated = run_dcv_fold_loop(
        x, y_model, outer_cv=outer_cv, methods=methods,
        outer_fold_number=actual_outer_fold_number, inner_fold_number=inner_fold_number,
        param_dict=param_dict, y_predict_all=y_predict_all,
        y_predict_all_path=y_predict_all_path, verbose=verbose, restart_flag=calc_restart,
        calc_mode=calc_mode, n_jobs=n_jobs, status_path=status_path,
    )
    y_predict_all = y_updated if y_updated is not None else pd.read_csv(y_predict_all_path, index_col=0)

    if mode in ("DCV", "Fitting"):
        eval_df = _evaluate_and_plot(y, y_predict_all, methods, transform, yyplot_folder)
        if os.path.exists(evaluation_parameter_path):
            prev = pd.read_csv(evaluation_parameter_path, index_col=0)
            eval_df = eval_df.combine_first(prev)
        # 失敗した手法の行は評価表から除く（以前の実行で書かれた行も含む）
        failed = _failed_methods(_read_status(status_path))
        eval_df = eval_df.drop(index=[m for m in eval_df.index if m in failed])
        eval_df.to_csv(evaluation_parameter_path)
        y_predict_all.to_csv(y_predict_all_path)
        print(f">>> {mode} completed | {pattern} | {y_folder}")

    else:  # Holdout: train/testそれぞれ別々に評価・保存
        for split_name, idx_arr in [("train", train_idx), ("test", test_idx)]:
            y_split = y.iloc[idx_arr]
            pred_split = y_predict_all.iloc[idx_arr]
            eval_df = _evaluate_and_plot(y_split, pred_split, methods, transform,
                                          yyplot_folder, plot_suffix=f"_{split_name}")
            eval_path = f"{result_folder}/{y_name} evaluation parameter {split_name}.csv"
            pred_path = f"{result_folder}/{y_name} predicted all {split_name}.csv"
            eval_df.to_csv(eval_path)
            pred_split.to_csv(pred_path)
        print(f">>> Holdout completed | {pattern} | {y_folder}")


# ==============================================================================
# DCV_integration_result: 全ての評価結果CSVを1つのサマリーテーブルへ統合する
# （旧00_Summary_of_Regression_Results.pyの役割を01・03の最後で自動的に行う）
# ==============================================================================
def eval_csv_path(reg_frag, outer_fold_number, pattern, y_name, transform, split=None, seed=42):
    """run_regression()が保存する評価表CSVのパスを組み立てる。"""
    fname = f"{y_name} evaluation parameter.csv"
    if split is not None:
        fname = f"{y_name} evaluation parameter {split}.csv"
    return os.path.join(result_dir(reg_frag, outer_fold_number, seed, pattern, y_name, transform),
                        "result folder", fname)


def pred_csv_path(reg_frag, outer_fold_number, pattern, y_name, transform, seed=42):
    """run_regression()が保存する予測値CSV（DCV の予測値。y の変換後のスケール）のパス。"""
    return os.path.join(result_dir(reg_frag, outer_fold_number, seed, pattern, y_name, transform),
                        "result folder", f"{y_name} predicted all.csv")


_eval_csv_path = eval_csv_path  # 内部互換用エイリアス


def _scan_ga_patterns(y_name_sanitized):
    """dataset/内をスキャンし、{desc}_GA{tag}_{model}_{y_name}_{transform}.csv を列挙する。"""
    patterns = []
    if not os.path.isdir(DATASET_DIR):
        return patterns
    ga_re = re.compile(
        r"^(?:" + "|".join(re.escape(p) for p in DESCRIPTOR_PATTERNS) + r")"
        r"_GA.+_" + re.escape(y_name_sanitized) + r"_(normal|log|logit)\.csv$"
    )
    for fname in sorted(os.listdir(DATASET_DIR)):
        m = ga_re.match(fname)
        if not m:
            continue
        stem = fname.replace(".csv", "")
        transform = m.group(1)
        patterns.append((stem, transform))
    return patterns


def build_dcv_integration_result(reg_frag="DCV", outer_fold_number=20, split=None):
    """
    （Research5 からの関数。seed 42 の結果だけを見る。Research6 では summarize_dcv_over_seeds を使う）

    dataset/内の記述子パターン（desc_vol{1-6}_maceuma）と、そこから派生したGA選択済み
    パターンの両方について、計算済みの評価結果CSVを全てスキャンし、
    y_nameごとに1つの統合テーブルへまとめて保存する。

    現在の実行で計算したかどうかに関わらず、ディスク上に存在する結果は
    全て拾い上げる（旧00_Summary_of_Regression_Results.pyと同じ考え方）。

    保存先: ./{reg_frag}_integration_result/{y_name} evaluation parameter all {reg_frag}.csv
    """
    result_folder = f"./{reg_frag}_integration_result"
    safe_mkdir(result_folder)

    for y_name in Y_TRANSFORMS:
        all_rows = pd.DataFrame()
        ga_patterns = _scan_ga_patterns(y_name)

        for transform in Y_TRANSFORMS[y_name]:
            # ---- 全記述子パターン（desc_vol{1-6}_maceuma） ----
            candidates = [(p, transform) for p in DESCRIPTOR_PATTERNS]
            # ---- GA選択済みパターン（このtransformのものだけ） ----
            candidates += [(p, tr) for p, tr in ga_patterns if tr == transform]

            for pattern, tr in candidates:
                path = _eval_csv_path(reg_frag, outer_fold_number, pattern, y_name, tr, split=split)
                if not os.path.exists(path):
                    continue
                try:
                    eval_df = pd.read_csv(path, index_col=0)
                except Exception as e:
                    print(f"  [Read error] {path}: {e}")
                    continue
                eval_df = eval_df[~eval_df.index.duplicated(keep="first")]
                eval_df = eval_df.reset_index().rename(columns={"index": "method"})
                eval_df.insert(0, "transform", tr)
                eval_df.insert(0, "descriptor_pattern", pattern)
                all_rows = pd.concat([all_rows, eval_df], axis=0, ignore_index=True)

        if all_rows.empty:
            print(f"[DCV_integration] {y_name}: no results found yet")
            continue

        save_name = f"{y_name} evaluation parameter all {reg_frag}.csv"
        if split is not None:
            save_name = f"{y_name} evaluation parameter all {reg_frag} {split}.csv"
        save_path = os.path.join(result_folder, save_name)
        all_rows.to_csv(save_path, index=False, encoding="utf-8-sig")
        print(f"[DCV_integration] Saved {save_path} "
              f"(rows={len(all_rows)}, patterns={all_rows['descriptor_pattern'].nunique()})")


# ==============================================================================
# Research6: シードごとの DCV 結果を 1 つの表にまとめる（r2 の分布を見るため）
# ==============================================================================
def summarize_dcv_over_seeds(patterns, seeds, outer_fold_number, tag, reg_frag="DCV",
                             out_dir="./DCV_integration_result"):
    """
    run_regression() が seed ごとに保存した評価表を集めて、y_name ごとに 2 つの CSV を保存する。
      {tag} {y_name} by seed.csv : 1 行 = (pattern, transform, method, seed) の評価値（r2, RMSE, MAE など）
      {tag} {y_name} summary.csv : 1 行 = (pattern, transform, method)。シードの間の平均・std・最小・最大と、計算済みのシード数
    まだ計算していないシードは飛ばす（n_seeds で分かる）。
    """
    safe_mkdir(out_dir)
    for y_name in Y_TRANSFORMS:
        rows = []
        for transform in Y_TRANSFORMS[y_name]:
            for pattern in patterns:
                for seed in seeds:
                    path = eval_csv_path(reg_frag, outer_fold_number, pattern, y_name, transform, seed=seed)
                    if not os.path.exists(path):
                        continue
                    df = pd.read_csv(path, index_col=0)
                    df = df[~df.index.duplicated(keep="first")].reset_index().rename(columns={"index": "method"})
                    df.insert(0, "seed", seed)
                    df.insert(0, "transform", transform)
                    df.insert(0, "descriptor_pattern", pattern)
                    rows.append(df)
        if not rows:
            print(f"[summary] {tag} {y_name}: no results found yet")
            continue
        long = pd.concat(rows, axis=0, ignore_index=True)
        long.to_csv(os.path.join(out_dir, f"{tag} {y_name} by seed.csv"), index=False, encoding="utf-8-sig")

        keys = ["descriptor_pattern", "transform", "method"]
        metrics = [c for c in long.columns if c not in keys + ["seed"] and pd.api.types.is_numeric_dtype(long[c])]
        g = long.groupby(keys)
        summ = g[metrics].agg(["mean", "std", "min", "max"])
        summ.columns = [f"{m}_{s}" for m, s in summ.columns]
        summ.insert(0, "n_seeds", g["seed"].nunique())
        summ = summ.reset_index()
        if "r2_mean" in summ.columns:
            summ = summ.sort_values("r2_mean", ascending=False)
        summ.to_csv(os.path.join(out_dir, f"{tag} {y_name} summary.csv"), index=False, encoding="utf-8-sig")
        print(f"[summary] {tag} {y_name}: rows={len(long)}, combos={len(summ)} -> {out_dir}")


# ==============================================================================
# Research6: シードの間のばらつきを示す yy プロット（点 = シードの予測の平均、エラーバーと色 = シードの予測の std）
# ==============================================================================
def plot_seed_mean_yy(patterns, seeds, outer_fold_number, tag, get_y, reg_frag="DCV",
                      out_dir="./DCV_integration_result/yyplot_seed_mean", fontsize=18):
    """
    run_regression() が seed ごとに保存した予測値（{y_name} predicted all.csv、y の変換後のスケール）を読み、
    元のスケールに戻してから、試料ごとにシードの間の平均と std を計算して yy プロットを描く。
      点        : シードの予測の平均
      エラーバー: シードの予測の std（灰色）
      色        : シードの予測の std（viridis）

    get_y(pattern, y_name) : そのパターンの実測値 y（元のスケール、index = sample No.）を返す関数
    出力: {out_dir}/{tag}/{pattern}/{y_name} {transform}/yyplot_{method}.png
          同じ場所に {y_name} prediction seed mean.csv / {y_name} prediction seed std.csv
          {out_dir}/{tag}/yyplot_seed_mean_status.csv : (pattern, y, transform, method) ごとに描けたか・描けなかった理由

    描けないもの（予測ファイルが無いシードがある、どこかのシードで手法の予測が無い・NaN、元のスケールに戻すと
    inf になる）は飛ばして status に理由を残す。1 つの手法でエラーが起きても、ほかの手法・組み合わせは続ける。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    status_rows = []

    def _status(pattern, y_name, transform, method, state, detail=""):
        status_rows.append({"descriptor_pattern": pattern, "y_name": y_name, "transform": transform,
                            "method": method, "status": state, "detail": detail})

    for y_name in Y_TRANSFORMS:
        for pattern in patterns:
            try:
                y_true = get_y(pattern, y_name)
            except Exception as e:
                y_true = None
                print(f"[yy seed mean] get_y error {pattern} {y_name}: {e}")
            if y_true is None:
                for transform in Y_TRANSFORMS[y_name]:
                    _status(pattern, y_name, transform, "-", "skipped", "no y")
                continue
            y_true = y_true.copy()
            y_true.index = y_true.index.astype(str)

            for transform in Y_TRANSFORMS[y_name]:
                # --- シードごとの予測ファイルを読む ---
                preds, missing_seeds = {}, []
                for seed in seeds:
                    path = pred_csv_path(reg_frag, outer_fold_number, pattern, y_name, transform, seed=seed)
                    if not os.path.exists(path):
                        missing_seeds.append(seed)
                        continue
                    p = pd.read_csv(path, index_col=0)
                    p.index = p.index.astype(str)
                    p = p.loc[:, ~p.columns.duplicated()]
                    preds[seed] = p.reindex(y_true.index)
                if missing_seeds:
                    print(f"[yy seed mean] skip {tag} {pattern} {y_name} {transform}: "
                          f"prediction file missing for seeds {missing_seeds}")
                    _status(pattern, y_name, transform, "-", "skipped",
                            f"prediction file missing for seeds {missing_seeds}")
                    continue

                save_dir = os.path.join(out_dir, tag, pattern, f"{y_name} {transform}")
                safe_mkdir(save_dir)
                methods_all = sorted(set().union(*[set(p.columns) for p in preds.values()]))
                mean_tab, std_tab = {}, {}

                n_never = 0
                for method in methods_all:
                    try:
                        # どのシードでも計算していない手法（予測値 CSV には全手法の列が最初から作られ、空のまま残る）
                        if all(method not in p.columns or p[method].isna().all() for p in preds.values()):
                            _status(pattern, y_name, transform, method, "not_computed", "not computed in any seed")
                            n_never += 1
                            continue
                        no_col = [s for s, p in preds.items() if method not in p.columns]
                        if no_col:
                            _status(pattern, y_name, transform, method, "skipped", f"not computed in seeds {no_col}")
                            continue
                        nan_seeds = [s for s, p in preds.items() if p[method].isna().any()]
                        if nan_seeds:
                            _status(pattern, y_name, transform, method, "skipped", f"NaN prediction in seeds {nan_seeds}")
                            continue
                        orig = np.column_stack([
                            apply_y_inverse_transform(preds[s][method].astype(float), transform).values for s in seeds
                        ])
                        if not np.isfinite(orig).all():
                            bad = [s for j, s in enumerate(seeds) if not np.isfinite(orig[:, j]).all()]
                            _status(pattern, y_name, transform, method, "skipped",
                                    f"inf after inverse transform in seeds {bad}")
                            continue
                        with np.errstate(over="ignore", invalid="ignore"):
                            m = orig.mean(axis=1)
                            s_ = orig.std(axis=1, ddof=1)
                        if not (np.isfinite(m).all() and np.isfinite(s_).all()):
                            # 予測は有限でも極端に大きいと、平均・std の計算であふれる（log 変換の exp など）
                            _status(pattern, y_name, transform, method, "skipped",
                                    f"overflow in mean/std over seeds (max |prediction| = {np.nanmax(np.abs(orig)):.3g})")
                            continue
                        mean_tab[method], std_tab[method] = m, s_

                        yt = y_true.values.astype(float)
                        fig, ax = plt.subplots(figsize=(6.4, 5.4))
                        ax.errorbar(yt, m, yerr=s_, fmt="none", ecolor="gray",
                                    elinewidth=1.2, capsize=2.5, alpha=0.8, zorder=1)
                        sc = ax.scatter(yt, m, c=s_, cmap="viridis", s=45, zorder=2)
                        lo = min(np.nanmin(yt), np.nanmin(m - s_))
                        hi = max(np.nanmax(yt), np.nanmax(m + s_))
                        pad = 0.05 * (hi - lo) if hi > lo else 1.0
                        lim = (lo - pad, hi + pad)
                        ax.plot(lim, lim, color="black", lw=1.2, zorder=0)
                        ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
                        ax.set_xlabel("actual y", fontsize=fontsize)
                        ax.set_ylabel(f"predicted y (mean of {len(seeds)} seeds)", fontsize=fontsize)
                        ax.tick_params(labelsize=fontsize)
                        cb = fig.colorbar(sc, ax=ax)
                        cb.set_label("std of prediction over seeds", fontsize=fontsize)
                        cb.ax.tick_params(labelsize=fontsize)
                        fig.tight_layout()
                        fig.savefig(os.path.join(save_dir, f"yyplot_{method}.png"), dpi=300)
                        plt.close(fig)
                        _status(pattern, y_name, transform, method, "plotted")
                    except Exception as e:
                        plt.close("all")
                        _status(pattern, y_name, transform, method, "error", repr(e))
                        print(f"[yy seed mean] error {tag} {pattern} {y_name} {transform} {method}: {e}")

                pd.DataFrame(mean_tab, index=y_true.index).to_csv(
                    os.path.join(save_dir, f"{y_name} prediction seed mean.csv"), encoding="utf-8-sig")
                pd.DataFrame(std_tab, index=y_true.index).to_csv(
                    os.path.join(save_dir, f"{y_name} prediction seed std.csv"), encoding="utf-8-sig")
                n_skip = len(methods_all) - len(mean_tab) - n_never
                print(f"[yy seed mean] {tag} {pattern} {y_name} {transform}: {len(mean_tab)} plotted"
                      + (f", {n_skip} not plotted (see status csv)" if n_skip else ""))

    safe_mkdir(os.path.join(out_dir, tag))
    status = pd.DataFrame(status_rows)
    status_path = os.path.join(out_dir, tag, "yyplot_seed_mean_status.csv")
    status.to_csv(status_path, index=False, encoding="utf-8-sig")
    if len(status):
        print(f"[yy seed mean] {tag}: status counts {status['status'].value_counts().to_dict()} -> {status_path}")
    return status
