# -*- coding: utf-8 -*-
"""
Created on Fri Mar 14 13:32:56 2025

@author: Issa Onishi
"""

# 環境・スレッド制御
import os, torch, re, time, warnings, uuid
N = 1
os.environ["OMP_NUM_THREADS"] = str(N)
os.environ["MKL_NUM_THREADS"] = str(N)
os.environ["OPENBLAS_NUM_THREADS"] = str(N)
os.environ["NUMEXPR_NUM_THREADS"] = str(N)
torch.set_num_threads(N)

# サードパーティライブラリ
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from boruta import BorutaPy
from sklearn.decomposition import PCA
from sklearn.linear_model import (LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression)
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVR, SVC
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import (ConstantKernel, DotProduct, RBF, Matern, WhiteKernel)
from sklearn.ensemble import (RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor, RandomForestClassifier, GradientBoostingClassifier)
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from lightgbm import LGBMClassifier
from xgboost import XGBClassifier
try:
    from filelock import FileLock, Timeout
except ImportError:
    FileLock = None

# onikit（自作モジュール）
from onikit.HGPR import HeteroscedasticGaussianProcessRegression
from onikit.DKL import train_dkl, predict_dkl                      # DKL / DKL2 は arch で切替
from onikit.HDKL import HeteroscedasticDeepKernelGaussianProcessRegression   # HDKL / HDKL2 は arch で切替
from onikit.SpectralMixtureKernel import (train_gpytorch_sm_matern, predict_gpytorch)
from onikit.parameter_selection import (RegressionHyperparameterOptimizer, ClassificationHyperparameterOptimizer)

# dcekit（GMR/VBGMRはdcekitのクラスを直接使用し、model.cv_bo()でベイズ最適化する）
from dcekit.generative_model import GMR, VBGMR

# 警告制御
warnings.filterwarnings("ignore")
warnings.filterwarnings("ignore", message=".*_count_physical_cores.*")

# =========================================================================
# GMR/VBGMR: model.cv_bo() 用のハイパーパラメータ探索空間
# 01_DCV_GMM_YVAE.py（YVAE+GMR/VBGMR）の設定に合わせている
# =========================================================================
GMR_covariance_types                  = ["full", "diag", "tied", "spherical"]
GMR_numbers_of_components             = np.arange(2, 31, 2)
GMR_weight_concentration_prior_types  = ["dirichlet_process", "dirichlet_distribution"]
GMR_weight_concentration_priors       = 10 ** np.arange(-4, 3, 1, dtype=float)
GMR_bo_iteration_number               = 20  # 従来のcv_bo_optimization呼び出しと同じ値


# =========================================================================
# DCV / Fitting / Holdout の fold ループ
# =========================================================================
STATUS_COLUMNS = ["method", "fold", "status", "message", "time"]


def _read_status(status_path):
    """手法 × fold の計算状況のログ（{y_name} method status.csv）を読む。無ければ空の表。"""
    if status_path and os.path.exists(status_path):
        try:
            df = pd.read_csv(status_path, dtype={"method": str, "status": str, "message": str})
            return df.reindex(columns=STATUS_COLUMNS)
        except Exception:
            pass
    return pd.DataFrame(columns=STATUS_COLUMNS)


def _failed_methods(status_df):
    return set(status_df.loc[status_df["status"] == "failed", "method"].astype(str))


def _fit_predict_one(x, y, train_idx, test_idx, model_name, param_dict, inner_fold_number,
                     do_pca=False, pca_components=0.9, status_path=None):
    """
    1つの (fold, 手法) の学習・予測。並列計算（parallel）のワーカーでも、逐次計算（sequential）でも使う。
    戻り値: (status, 予測値 Series or None, message)
        status: "done" / "failed" / "skipped"（並列計算で、開始前に同じ手法が他の fold で失敗していたとき）
    失敗とみなすもの: train_model が None を返した / 例外 / 予測値に NaN・inf がある。
    """
    if status_path is not None and model_name in _failed_methods(_read_status(status_path)):
        return "skipped", None, "already failed in another fold"
    try:
        x_train_new, x_test_new = x.iloc[train_idx], x.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        nz = x_train_new.std() != 0
        x_train_new, x_test_new = x_train_new.loc[:, nz], x_test_new.loc[:, nz]
        if do_pca:
            pca = PCA(n_components=pca_components, random_state=42)
            xm, xs = x_train_new.mean(), x_train_new.std()
            x_train_new = pd.DataFrame(pca.fit_transform((x_train_new - xm) / xs), index=x_train_new.index)
            x_test_new = pd.DataFrame(pca.transform((x_test_new - xm) / xs),
                                      columns=x_train_new.columns, index=x_test_new.index)

        trainer = RegressionModelTrainer()
        predictor = RegressionResultOutputter()
        model = trainer.train_model(param_dict, model_name, x_train_new, y_train,
                                    inner_fold_number, scaling=False if do_pca else True)
        if model is None:
            return "failed", None, "train_model returned None (see ./train_model_error.log)"
        y_pred_df = predictor.predict_all({model_name: model}, [model_name],
                                          x_train_new, x_test_new, y_train, y_test,
                                          scaling=False if do_pca else True)
        pred = pd.Series(np.ravel(np.asarray(y_pred_df[model_name], dtype=float)), index=y_test.index)
        if not np.isfinite(pred.to_numpy()).all():
            return "failed", None, "prediction contains NaN or inf"
        return "done", pred, ""
    except Exception as e:
        return "failed", None, f"{type(e).__name__}: {e}"


def _parallel_task(fold, model_name, x, y, train_idx, test_idx, param_dict, inner_fold_number,
                   do_pca, pca_components, status_path):
    """並列計算のワーカーで実行する 1 つの (fold, 手法)。戻り値: (fold, 手法, status, pred, message)"""
    return (fold, model_name, *_fit_predict_one(x, y, train_idx, test_idx, model_name, param_dict,
                                                inner_fold_number, do_pca=do_pca,
                                                pca_components=pca_components, status_path=status_path))


def run_dcv_fold_loop(
        x, y, outer_cv, methods, outer_fold_number,
        inner_fold_number, param_dict, y_predict_all,
        y_predict_all_path, verbose=True, restart_flag=True,
        groups=None,
        do_pca=False, pca_components=0.9,
        calc_mode="sequential", n_jobs=1, status_path=None
    ):
    """
    calc_mode
        "sequential": 従来どおり、fold ごとに手法を順番に計算する（各手法の中の並列は param_dict の n_jobs）。
        "parallel"  : (fold, 手法) の組を 1 つの仕事として、シングルスレッドの仕事を n_jobs 個並列に計算する
                      （param_dict の n_jobs は 1 にしておくこと。01 では自動で 1 にしている）。
    失敗した手法の扱い
        ある fold で学習・予測に失敗した手法は、その (記述子パターン, y, 変換) では「失敗」として、
        残りの fold を計算せず、それまでの fold の予測値も消す（予測値 CSV でも NaN にする）。
        失敗は status_path（{y_name} method status.csv）に記録し、再実行しても計算しない。
        再実行時、ログに記録が無い手法で「予測値の無い fold があり、それより後ろの fold に予測値がある
        （途中が抜けている）」場合（以前の版で、失敗した fold を飛ばして続けていた結果）も、失敗として消す。
        後ろの fold に予測値が無いだけ（計算がそこまで届いていない）なら失敗とせず、続きから計算する。
    保存
        (fold, 手法) が 1 つ終わるたびに予測値 CSV を保存し、status_path に done / failed を記録する。
    """
    if calc_mode not in ("sequential", "parallel"):
        raise ValueError('calc_mode must be "sequential" or "parallel"')
    if status_path is None:
        status_path = os.path.join(os.path.dirname(y_predict_all_path) or ".", "method status.csv")
    status_lock_path = status_path + ".lock"

    # --- 1. 定義とセッション管理 ---
    pid = os.getpid()
    session_id = uuid.uuid4().hex[:8]
    # このプロセス専用のチェックポイント（クラッシュ時の保険）
    local_checkpoint_path = f"{y_predict_all_path}.{pid}_{session_id}.tmp"
    lock_path = y_predict_all_path + ".lock"
    global_writing_tmp = y_predict_all_path + ".writing"

    # 全手法のスキーマ定義
    GP_ALL, HGP_ALL, DKL_ALL, DKL2_ALL, HDKL_ALL, HDKL2_ALL = [[f"{t}_{i}" for i in range(12)] for t in ["GP", "HGP", "DKL", "DKL2", "HDKL", "HDKL2"]]
    ALL_METHODS = ["OLS","PLS","RR","LASSO","EN", *GP_ALL, *HGP_ALL, *DKL_ALL, *DKL2_ALL, *HDKL_ALL, *HDKL2_ALL,
                   "LSVR","NLSVR","GMR","VBGMR", "DT","RF","XGB","LGBM","GBDT","ET"]

    # --- 2. 計算状況のログ（失敗の記録） ---
    def _append_status(rows):
        """rows: list of dict(method, fold, status, message)。ロックして追記する。"""
        if not rows:
            return
        df = pd.DataFrame(rows)
        df["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        df = df.reindex(columns=STATUS_COLUMNS)

        def _write():
            header = not os.path.exists(status_path)
            df.to_csv(status_path, mode="a", header=header, index=False, encoding="utf-8-sig")
        if FileLock:
            try:
                with FileLock(status_lock_path, timeout=30):
                    _write()
                return
            except Timeout:
                pass
        _write()

    if not restart_flag:
        # 再計算するので、この手法の記録を消す（他の手法の記録は残す）
        old = _read_status(status_path)
        if not old.empty:
            keep = old[~old["method"].astype(str).isin(methods)]
            keep.to_csv(status_path, index=False, encoding="utf-8-sig")

    def _current_failed():
        return _failed_methods(_read_status(status_path))

    # --- 3. 内部ユーティリティ：メモリ上のマージ ---
    def _merge_to_memory(target_df, source_df):
        """source_dfにある有効な値をtarget_dfに厳密に反映する（NaNは上書きしない）"""
        if source_df is None or source_df.empty:
            return target_df
        source_df = source_df.reindex(target_df.index)
        mask = source_df.notna()
        for col in ALL_METHODS:
            if col in source_df.columns:
                target_df.loc[mask[col], col] = source_df.loc[mask[col], col]
        return target_df

    # --- 4. 究極のセーブロジック (Atomic Global Write & Locked Read) ---
    def persistent_save(df_to_save, global_path, local_path):
        """
        1. Local: Atomic Write（障害時の保険）
        2. Global: Locked Read-Modify-Write & Atomic Replace（ Lost Update 防止）
        """
        # (A) Local Atomic Save: 書き出し中のクラッシュによるファイル破壊を防ぐ
        writing_local = local_path + ".writing"
        try:
            df_to_save.to_csv(writing_local)
            os.replace(writing_local, local_path)
        except Exception as e:
            if verbose: print(f"Warning: Local checkpoint failed: {e}")

        # (B) Global Sync: ロック取得、最新読込、マージ、アトミック置換
        if not FileLock:
            _atomic_global_merge(df_to_save, global_path)
            return True

        for _ in range(3): # 最大3回リトライ
            lock = FileLock(lock_path, timeout=10)
            try:
                with lock:
                    _atomic_global_merge(df_to_save, global_path)
                return True
            except Timeout:
                time.sleep(2)
            except Exception as e:
                if verbose: print(f"Error during global sync: {e}")
                time.sleep(1)
        return False

    def _atomic_global_merge(df_to_save, path):
        """ロック内で安全に実行されるマージ・置換処理（失敗した手法の列は常に NaN にする）"""
        failed_now = _current_failed()
        if os.path.exists(path):
            try:
                # 常に最新状態をロード
                existing = pd.read_csv(path, index_col=0).reindex(y.index)
            except Exception:
                # 破損時は空DataFrameでリセットせず、例外を投げて旧ファイルを保護する
                raise IOError(f"Global file {path} is corrupted. Safe merge aborted.")

            for m in ALL_METHODS:
                if m not in existing.columns: existing[m] = np.nan

            # メモリ上の新データを統合
            existing = _merge_to_memory(existing, df_to_save)
        else:
            # 初回作成時
            existing = df_to_save.reindex(y.index).copy()
            for m in ALL_METHODS:
                if m not in existing.columns: existing[m] = np.nan
        for m in failed_now:
            if m in existing.columns:
                existing[m] = np.nan
        # Atomic Write: .writingに書いてから replace
        tmp_global = path + ".writing"
        existing[ALL_METHODS].to_csv(tmp_global)
        os.replace(tmp_global, path)

    # --- 5. 起動時リカバリと初期化 (Self-Healing & TOCTOU対策) ---
    # 【修復】前回のクラッシュで残った .writing を回収
    if os.path.exists(global_writing_tmp) and not os.path.exists(y_predict_all_path):
        try: os.replace(global_writing_tmp, y_predict_all_path)
        except: pass

    # 【初期化】排他制御下での初回ファイル生成
    if FileLock:
        try:
            with FileLock(lock_path, timeout=15):
                if not os.path.exists(y_predict_all_path):
                    pd.DataFrame(index=y.index, columns=ALL_METHODS).to_csv(y_predict_all_path)
        except Timeout: pass

    # グローバルデータのロード
    try:
        y_predict_all = pd.read_csv(y_predict_all_path, index_col=0).reindex(y.index)
    except Exception:
        y_predict_all = pd.DataFrame(index=y.index, columns=ALL_METHODS)

    # Local Checkpointからの復旧
    if os.path.exists(local_checkpoint_path):
        try:
            local_tmp = pd.read_csv(local_checkpoint_path, index_col=0)
            y_predict_all = _merge_to_memory(y_predict_all, local_tmp)
            if verbose: print(f">>> Session {session_id}: Recovered from local checkpoint.")
        except: pass

    for m in ALL_METHODS:
        if m not in y_predict_all.columns: y_predict_all[m] = np.nan
    y_predict_all = y_predict_all[ALL_METHODS].astype(float)
    if not restart_flag:
        for m in methods:
            if m in y_predict_all.columns:
                y_predict_all[m] = np.nan

    # --- 6. fold の分割（全ての fold を先に確定する） ---
    split_gen = outer_cv.split(x, y, groups) if groups is not None else outer_cv.split(x, y)
    folds = [(k, np.asarray(tr), np.asarray(te)) for k, (tr, te) in enumerate(split_gen, start=1)]
    fold_label = (lambda k, te: f"LOO: {te[0]+1}/{len(y)}") if outer_fold_number == "LOO" \
        else (lambda k, te: f"Fold: {k}/{outer_fold_number}")

    # --- 7. 再実行時の確認: 以前の版で失敗した fold を飛ばしていた（途中が抜けている）手法を「失敗」にする ---
    def _mark_failed(method, fold, message):
        _append_status([{"method": method, "fold": fold, "status": "failed", "message": message}])
        y_predict_all[method] = np.nan
        print(f"[FAILED] {method} (fold {fold}): {message} -> この手法の予測値を削除し、以降は計算しません")

    if restart_flag:
        status_df = _read_status(status_path)
        logged = set(status_df["method"].astype(str))
        failed0 = _failed_methods(status_df)
        for m in methods:
            if m not in ALL_METHODS or m in failed0 or m in logged:
                continue
            col = y_predict_all[m]
            if not col.notna().any():
                continue
            # fold ごとに予測値が揃っているか（fold の順番 = 以前の版の計算順）
            has = [bool(col.loc[y.index[te]].notna().all()) for _, _, te in folds]
            for i, (k, tr, te) in enumerate(folds):
                if not has[i] and any(has[i + 1:]):
                    _mark_failed(m, k, "restart check: no prediction in this fold "
                                       "although later folds have predictions")
                    break

    failed = _current_failed()
    # ログ・メモリ上で失敗した手法の列は NaN にしてから保存し直す（予測値 CSV からも消える）
    for m in failed:
        if m in y_predict_all.columns:
            y_predict_all[m] = np.nan
    persistent_save(y_predict_all, y_predict_all_path, local_checkpoint_path)

    def _todo(k, te):
        rows = y.index[te]
        return [m for m in methods if m in ALL_METHODS and m not in failed
                and (not restart_flag or y_predict_all.loc[rows, m].isnull().any())]

    all_folds_skipped = True

    # --- 8a. 逐次計算（従来どおり: fold ごとに手法を順番に） ---
    if calc_mode == "sequential":
        for k, train_idx, test_idx in folds:
            fold_start_time = time.time()
            # 【分散協調】Fold開始時に最新のGlobal状態をPullし、重複計算を回避
            if FileLock:
                try:
                    with FileLock(lock_path, timeout=5):
                        if os.path.exists(y_predict_all_path):
                            latest = pd.read_csv(y_predict_all_path, index_col=0)
                            y_predict_all = _merge_to_memory(y_predict_all, latest)
                except: pass
            failed |= _current_failed()            # 他のプロセスが記録した失敗も反映

            current_methods = _todo(k, test_idx)
            if not current_methods:
                continue
            all_folds_skipped = False
            if verbose:
                print(f"\n{fold_label(k, test_idx)} | Running: {current_methods}")

            for model_name in current_methods:
                status, pred, msg = _fit_predict_one(
                    x, y, train_idx, test_idx, model_name, param_dict, inner_fold_number,
                    do_pca=do_pca, pca_components=pca_components)
                if status == "done":
                    y_predict_all.loc[pred.index, model_name] = pred
                    _append_status([{"method": model_name, "fold": k, "status": "done", "message": ""}])
                else:
                    failed.add(model_name)
                    _mark_failed(model_name, k, msg)
                # (fold, 手法) ごとに保存
                persistent_save(y_predict_all, y_predict_all_path, local_checkpoint_path)

            if verbose:
                mm, ss = divmod(int(time.time() - fold_start_time), 60)
                print(f"Fold Time: {mm:02d}'{ss:02d}\" | Session: {session_id}")

    # --- 8b. 並列計算: (fold, 手法) の組をシングルスレッドで n_jobs 個並列 ---
    else:
        from joblib import Parallel, delayed
        tasks = [(k, tr, te, m) for k, tr, te in folds for m in _todo(k, te)]
        if tasks:
            all_folds_skipped = False
            if verbose:
                print(f"\n[parallel] {len(tasks)} tasks (fold × method), n_jobs={n_jobs}")
            t0 = time.time()
            jobs = (delayed(_parallel_task)(k, m, x, y, tr, te, param_dict, inner_fold_number,
                                            do_pca, pca_components, status_path)
                    for k, tr, te, m in tasks)
            try:
                results = Parallel(n_jobs=n_jobs, return_as="generator_unordered")(jobs)
            except (TypeError, ValueError):          # 古い joblib（return_as が無い）
                results = Parallel(n_jobs=n_jobs)(jobs)
            n_done = 0
            for k, model_name, status, pred, msg in results:
                n_done += 1
                if model_name in failed:
                    continue                          # 他の fold で既に失敗した手法の結果は捨てる
                if status == "done":
                    y_predict_all.loc[pred.index, model_name] = pred
                    _append_status([{"method": model_name, "fold": k, "status": "done", "message": ""}])
                elif status == "failed":
                    failed.add(model_name)
                    _mark_failed(model_name, k, msg)
                else:   # skipped
                    continue
                persistent_save(y_predict_all, y_predict_all_path, local_checkpoint_path)
                if verbose:
                    mm, ss = divmod(int(time.time() - t0), 60)
                    print(f"  [{n_done}/{len(tasks)}] {model_name} fold {k}: {status}  ({mm:02d}'{ss:02d}\")")

    # --- 9. 最終クリーンアップ ---
    # 最後にGlobalへの同期を試み、成功したらローカル一時ファイルを消去
    if persistent_save(y_predict_all, y_predict_all_path, local_checkpoint_path):
        try: os.remove(local_checkpoint_path)
        except: pass

    failed_here = sorted(m for m in _current_failed() if m in methods)
    if failed_here and verbose:
        print(f"[FAILED methods] {failed_here}  (log: {status_path})")

    return None if all_folds_skipped else y_predict_all



def boruta(
    x,
    y,
    percentile,
    verbose=2,
    max_iter=100,
    n_random_iter=1000,
    random_state=42,
    ):
    """
    アダプティブpercentileに対応したBoruta特徴量選択:
    - percentile: int/float（例: 80, 90）
                  または '100(1-p)' でランダム相関から自動計算
    """

    X_np = x.values
    y_np = y.values.ravel()

    # =========================
    # アダプティブpercentile
    # =========================
    if percentile == "100(1-p)":
        large_correlations = []

        for i in range(n_random_iter):
            rng = np.random.default_rng(seed=i)
            permuted_index = rng.permutation(X_np.shape[0])
            X_random = X_np[permuted_index]

            X_random_df = pd.DataFrame(X_random, columns=x.columns)
            dataset_random = pd.concat(
                [y.reset_index(drop=True), X_random_df.reset_index(drop=True)],
                axis=1,
            )

            corr = dataset_random.corr(numeric_only=True).iloc[1:, 0]
            large_correlations.append(corr.abs().max())

        r_ccmax = max(large_correlations)
        perc = 100 * (1 - r_ccmax)

        if verbose >= 1:
            print("Adaptive Boruta percentile calculated")
            print(f"r_ccmax = {r_ccmax:.4f}")
            print(f"perc     = {perc:.2f}")

    else:
        perc = float(percentile)

        if verbose >= 1:
            print(f"Fixed Boruta percentile: {perc}")

    # =========================
    # Boruta
    # =========================
    rf = RandomForestRegressor(
        n_estimators="auto",
        n_jobs=-1,
        random_state=random_state,
    )

    boruta_selector = BorutaPy(
        estimator=rf,
        n_estimators="auto",
        perc=perc,
        max_iter=max_iter,
        verbose=verbose,
        random_state=random_state,
    )

    boruta_selector.fit(X_np, y_np)

    selected_features = x.columns[boruta_selector.support_].tolist()

    if verbose >= 1:
        print(f"Selected features ({len(selected_features)}):")
        print(selected_features)

    x_selected = x.loc[:, selected_features]

    return x_selected


# =========================================================================
# DKL・DKL2モデルをsklearn互換にするラッパークラス
# RegressionModelTrainerクラスの定義より前に配置すること
# =========================================================================

def _parse_dkl_name(model_name):
    """"DKL_7" -> ("DKL", "GP_7"), "DKL2_9" -> ("DKL2", "GP_9"),
    "HDKL2_3" -> ("HDKL2", 3) のように (arch, カーネル) に分解する。"""
    arch, idx = model_name.rsplit("_", 1)
    return arch, int(idx)


class SklearnCompatibleDKLWrapper:
    """
    DKL / DKL2 を sklearn 形式（fit / predict）で使うためのラッパー。
    arch="DKL" or "DKL2"。予測は onikit.DKL.predict_dkl を通す。
    """
    def __init__(self, kernel_name, arch="DKL", **train_kwargs):
        self.kernel_name = kernel_name
        self.arch = arch
        self.train_kwargs = train_kwargs
        self.model = None
        self.likelihood = None

    def fit(self, X, y):
        self.model, self.likelihood = train_dkl(
            np.asarray(X, dtype=float), np.asarray(y, dtype=float),
            kernel_name=self.kernel_name, arch=self.arch, **self.train_kwargs)
        return self

    def predict(self, X, return_std=False):
        if self.model is None or self.likelihood is None:
            raise ValueError("Model must be fitted before prediction")
        mu, var = predict_dkl(self.model, self.likelihood, np.asarray(X, dtype=float))
        return (mu, np.sqrt(var)) if return_std else mu


class SklearnCompatibleDKL2Wrapper(SklearnCompatibleDKLWrapper):
    """旧名との互換用（arch="DKL2" の SklearnCompatibleDKLWrapper）。"""
    def __init__(self, kernel_name, **train_kwargs):
        super().__init__(kernel_name, arch="DKL2", **train_kwargs)


class RegressionModelTrainer:
    def __init__(self):
        self.models = {}
        self.failed_methods = []
        self.method_class = self.set_model_classes()

        # HGP用のスケーリングパラメータを保持
        self.hgp_x_mean = None
        self.hgp_x_std = None

    def set_model_classes(self):
        return {
            "OLS": LinearRegression,
            "PLS": PLSRegression,
            "RR": Ridge,
            "LASSO": Lasso,
            "EN": ElasticNet,
            "LSVR": SVR,
            "NLSVR": SVR,
            "GMR": GMR,
            "VBGMR": VBGMR,
            "RF": RandomForestRegressor,
            "XGB": xgb.XGBRegressor,
            "LGBM": lgb.LGBMRegressor,
            "GBDT": GradientBoostingRegressor,
            "ET": ExtraTreesRegressor,
            "DT": DecisionTreeRegressor
        }

    def train_model(self, param_dict, model_name, x_train, y_train, fold, scaling=True):
        print(f"\n{model_name}")
        # 全モデル共通のシード（HyperParameterDictMaker の _seed。無ければ以前と同じ 42）
        seed = int(param_dict.get("_seed", 42)) if isinstance(param_dict, dict) else 42
    
        tree_methods = ["RF", "XGB", "LGBM", "GBDT", "ET", "DT"]
    
        # =========================================================
        # 分散ゼロ・NaNの列を除去
        # =========================================================
        std = x_train.std()
        nz = (std != 0) & (std.notna())
        x_train = x_train.loc[:, nz]
    
        # =========================================================
        # スケーリング
        # =========================================================
        if scaling:
            x_scaled = (x_train - x_train.mean()) / x_train.std()
        else:
            x_scaled = x_train
    
        y_scaled = (y_train - y_train.mean()) / y_train.std()
    
        dataset_train = np.hstack([y_scaled.values.reshape(-1, 1), x_scaled])
    
        # =========================================================
        # sklearn GPRカーネル
        # =========================================================
        GPR_kernel = {
            "GP_0": ConstantKernel() * DotProduct() + WhiteKernel(),
            "GP_1": ConstantKernel() * RBF() + WhiteKernel(),
            "GP_2": ConstantKernel() * RBF() + WhiteKernel() + ConstantKernel() * DotProduct(),
            "GP_3": ConstantKernel() * RBF(np.ones(x_scaled.shape[1])) + WhiteKernel(),
            "GP_4": ConstantKernel() * RBF(np.ones(x_scaled.shape[1])) + WhiteKernel() + ConstantKernel() * DotProduct(),
            "GP_5": ConstantKernel() * Matern(nu=1.5) + WhiteKernel(),
            "GP_6": ConstantKernel() * Matern(nu=1.5) + WhiteKernel() + ConstantKernel() * DotProduct(),
            "GP_7": ConstantKernel() * Matern(nu=0.5) + WhiteKernel(),
            "GP_8": ConstantKernel() * Matern(nu=0.5) + WhiteKernel() + ConstantKernel() * DotProduct(),
            "GP_9": ConstantKernel() * Matern(nu=2.5) + WhiteKernel(),
            "GP_10": ConstantKernel() * Matern(nu=2.5) + WhiteKernel() + ConstantKernel() * DotProduct(),
        }
    
        try:
            model_class = self.method_class.get(model_name)
            optimizer = RegressionHyperparameterOptimizer(param_dict)
    
            # =========================================================
            # HGP
            # =========================================================
            if model_name.startswith("HGP_"):
                X_in = x_train.astype(float).values
                y_in = y_train.astype(float).values
    
                if np.isnan(X_in).any() or np.isinf(X_in).any():
                    raise ValueError("NaN or inf values detected in HGP input X")
    
                model = HeteroscedasticGaussianProcessRegression(
                    input_dim=X_in.shape[1],
                    kernel=int(re.search(r"\d+", model_name).group()),
                    random_state=seed,
                )
    
                model.fit(X_in, y_in)
    
                self.models[model_name] = model
                print(f"\n{model_name} end")
                return model
            
            # =========================================================
            # DKL / DKL2（onikit.DKL、arch で特徴抽出器の形を切替）
            # =========================================================
            elif model_name.startswith(("DKL_", "DKL2_")):
                arch, k = _parse_dkl_name(model_name)

                model, likelihood = train_dkl(
                    x_scaled.to_numpy(),
                    y_scaled.to_numpy(),
                    kernel_name=f"GP_{k}",
                    arch=arch,
                    random_state=seed,
                )

                self.models[model_name] = (model, likelihood)
                print(f"\n{model_name} end ({model.history})")
                return (model, likelihood)

            # =========================================================
            # HDKL / HDKL2（onikit.HDKL、arch で特徴抽出器の形を切替）
            # =========================================================
            elif model_name.startswith(("HDKL_", "HDKL2_")):
                X_in = x_train.astype(float).values
                y_in = y_train.astype(float).values

                if np.isnan(X_in).any() or np.isinf(X_in).any():
                    raise ValueError(f"NaN or inf values detected in {model_name} input X")

                arch, k = _parse_dkl_name(model_name)
                model = HeteroscedasticDeepKernelGaussianProcessRegression(
                    input_dim=X_in.shape[1],
                    kernel=k,
                    arch=arch,
                    random_state=seed,
                )

                model.fit(X_in, y_in)

                self.models[model_name] = model
                print(f"\n{model_name} end (heteroscedastic={model.heteroscedastic_})")
                return model

            # =========================================================
            # GP_11 (GPyTorch: SM + Matern) ← 最優先
            # =========================================================
            elif model_name == "GP_11":
                torch.manual_seed(seed)
                model, likelihood = train_gpytorch_sm_matern(
                    x_scaled.to_numpy(),
                    y_scaled.to_numpy(),
                    num_mixtures=2,
                    training_iter=300
                )
    
                self.models[model_name] = (model, likelihood)
                print(f"\n{model_name} end")
                return (model, likelihood)
    
            # =========================================================
            # sklearn GPR
            # =========================================================
            elif model_name.startswith("GP_"):
                model = GaussianProcessRegressor(
                    kernel=GPR_kernel[model_name],
                    copy_X_train=False,
                    normalize_y=True
                )
    
                model.fit(x_scaled, y_scaled)
    
                self.models[model_name] = model
                print(f"\n{model_name} end")
                return model
    
            # =========================================================
            # GMR / VBGMR (dcekit.generative_model, model.cv_bo()でBO)
            # =========================================================
            elif model_name in ["GMR", "VBGMR"]:
                numbers_of_x = list(range(1, dataset_train.shape[1]))
                numbers_of_y = [0]

                model = model_class(display_flag=False)

                if model_name == "GMR":
                    model.cv_bo(
                        dataset_train,
                        numbers_of_x,
                        numbers_of_y,
                        GMR_covariance_types,
                        GMR_numbers_of_components,
                        fold,
                        GMR_bo_iteration_number
                    )
                else:  # VBGMR
                    model.cv_bo(
                        dataset_train,
                        numbers_of_x,
                        numbers_of_y,
                        GMR_covariance_types,
                        GMR_numbers_of_components,
                        GMR_weight_concentration_prior_types,
                        GMR_weight_concentration_priors,
                        fold,
                        GMR_bo_iteration_number
                    )

                model.fit(dataset_train)

                self.models[model_name] = model
                print(f"\n{model_name} end, r2cv:{model.r2cv:.4f}")
                return model
    
            # =========================================================
            # その他のモデル
            # =========================================================
            else:
                if model_name == "OLS":
                    model = model_class()
                    best_params = None
    
                elif model_name in ["PLS", "RR", "LASSO"]:
                    best_params = optimizer.cross_validation(x_scaled, y_scaled, model_name, fold)
                    model = model_class(**best_params)
    
                elif model_name == "EN":
                    best_params = optimizer.grid_search(x_scaled, y_scaled, model_name, fold)
                    model = model_class(**best_params)
    
                elif model_name == "NLSVR":
                    best_params = optimizer.optimize_nlsvr_model(
                        x_scaled, y_scaled,
                        param_dict["NLSVR"].get("epsilon"),
                        param_dict["NLSVR"].get("C"),
                        param_dict["NLSVR"].get("gamma"),
                        fold
                    )
                    model = model_class(kernel="rbf", **best_params)
    
                elif model_name == "LSVR":
                    best_params = optimizer.optimize_lsvr_model(
                        x_scaled, y_scaled,
                        param_dict["LSVR"].get("epsilon"),
                        param_dict["LSVR"].get("C"),
                        fold
                    )
                    model = model_class(kernel="linear", **best_params)
    
                elif model_name in tree_methods:
                    best_params = optimizer.grid_search(x_train, y_train, model_name, fold)
    
                    if model_name == "XGB":
                        # nthreadはXGBoost 2.xで非推奨。joblib worker内から
                        # 呼び出されたときのスレッド過剰割当を避けるためn_jobs=1にする。
                        model = model_class(**best_params, n_jobs=1)
                    elif model_name in ["RF", "GBDT", "ET", "DT"]:
                        # グリッドサーチ（parameter_selection._get_model_instance）と同じ random_state=seed で
                        # 固定する（max_features='sqrt' などの乱数で、学習のたびに結果が変わらないように）。
                        # LGBM・XGB は best_params に random_state（= seed）が入っている。
                        model = model_class(**best_params, random_state=seed)
                    else:
                        model = model_class(**best_params)
    
                # fit
                model.fit(
                    x_scaled if model_name not in tree_methods else x_train,
                    y_scaled if model_name not in tree_methods else y_train
                )
    
                self.models[model_name] = model
                print(f"\n{model_name} end\nbest params:{best_params}")
                return model
    
        except Exception as e:
            import traceback
            print(f"\n{model_name} Error occurred: {str(e)}\n")
            with open("./train_model_error.log", "a") as _logf:
                _logf.write(f"[ERROR] {model_name}: {e}\n{traceback.format_exc()}\n---\n")
            return None


class RegressionResultOutputter:
    def __init__(self):
        self.tree_methods = ["RF", "XGB", "LGBM", "GBDT", "ET", "DT"]
        self.gmr_methods = ["GMR", "VBGMR"]

    def predict_all(
        self, model_dict, model_keys,
        x_train, x_test,
        y_train, y_test,
        out_std=False,
        scaling=True
    ):

        y_pred_all = pd.DataFrame(index=x_test.index, columns=model_keys)
        y_pred_std = None
        if out_std:
            y_pred_std = pd.DataFrame(index=x_test.index, columns=model_keys)

        # =========================================================
        # スケーリング
        # =========================================================
        x_mean = x_train.mean()
        x_std  = x_train.std().replace(0, 1)

        if scaling:
            x_scaled = (x_test - x_mean) / x_std
        else:
            x_scaled = x_test.copy()

        train_y_mean = y_train.mean()
        train_y_std  = y_train.std()

        # =========================================================
        # メインループ
        # =========================================================
        for method in model_keys:
            model = model_dict[method]

            # =====================================================
            # GP_11 (GPyTorch) ← 最優先
            # =====================================================
            if method == "GP_11":
                model_gp, likelihood = model

                mu, var = predict_gpytorch(
                    model_gp,
                    likelihood,
                    x_scaled.to_numpy()
                )

                sigma = np.sqrt(var)

                # 元スケールに戻す
                mu = mu * train_y_std + train_y_mean
                sigma = sigma * train_y_std

                y_pred_all[method] = mu
                if out_std:
                    y_pred_std[method] = sigma
                continue

            # =====================================================
            # sklearn GPR
            # =====================================================
            elif method.startswith("GP_"):
                try:
                    mu, sigma = model.predict(x_scaled, return_std=True)
                except Exception:
                    mu = model.predict(x_scaled)
                    sigma = np.zeros_like(mu)

                mu = mu * train_y_std + train_y_mean
                sigma = sigma * train_y_std

                y_pred_all[method] = mu
                if out_std:
                    y_pred_std[method] = sigma
                continue
            
            # =========================================================
            # DKL / DKL2（学習時と同じスケーリング済み x を渡し、y を元に戻す）
            # =========================================================
            elif method.startswith(("DKL_", "DKL2_")):
                model_gp, likelihood = model

                mu, var = predict_dkl(
                    model_gp,
                    likelihood,
                    x_scaled.to_numpy()
                )

                sigma = np.sqrt(var)

                mu = mu * train_y_std + train_y_mean
                sigma = sigma * train_y_std

                y_pred_all[method] = mu
                if out_std:
                    y_pred_std[method] = sigma
                continue

            # =====================================================
            # HGP / HDKL / HDKL2（生の x を渡し、元の y スケールで返る）
            # =====================================================
            elif method.startswith(("HGP_", "HDKL_", "HDKL2_")):
                X_raw = x_test.values.astype(float)

                mu, sigma = model.predict(X_raw, return_std=True)

                y_pred_all[method] = mu
                if out_std:
                    y_pred_std[method] = sigma
                continue

            # =====================================================
            # Tree
            # =====================================================
            elif method in self.tree_methods:
                y_pred_all[method] = model.predict(x_test)
                continue

            # =====================================================
            # GMR
            # =====================================================
            elif method in self.gmr_methods:
                x_scaled_num = x_scaled.to_numpy()
                y_test_scaled = (y_test - train_y_mean) / train_y_std

                dataset_test = np.hstack([
                    y_test_scaled.values.reshape(-1, 1),
                    x_scaled_num
                ])

                input_idx = list(range(1, x_scaled_num.shape[1] + 1))
                output_idx = [0]

                # dcekit.generative_model の GMR/VBGMR は predict_rep(...) を使う
                y_pred = model.predict_rep(dataset_test[:, input_idx], input_idx, output_idx)
                y_pred = y_pred.flatten() * train_y_std + train_y_mean

                y_pred_all[method] = y_pred
                continue

            # =====================================================
            # その他（線形、SVR等）/ tree methods
            # =====================================================
            if method in self.tree_methods:
                # Tree methods: 生のx_train, y_trainで学習したため、
                # 予測も生のx_testで行う（スケーリング・y逆変換なし）。
                y_pred = model.predict(x_test)
                y_pred_all[method] = y_pred
            else:
                y_pred = model.predict(x_scaled)
                y_pred = y_pred * train_y_std + train_y_mean
                y_pred_all[method] = y_pred

        return (y_pred_all, y_pred_std) if out_std else y_pred_all


class ClassificationModelTrainer:
    def __init__(self):
        '''
        ハイパーパラメータ設定の辞書でtrainerを初期化する。
        '''
        self.models = {}
        self.failed_methods = []
        self.method_class = self.set_model_classes()

    def set_model_classes(self):
        '''
        モデル名を分類器クラスに対応付けた辞書を返す。
        '''
        return {
            "LR": LogisticRegression,
            "LDA": LinearDiscriminantAnalysis,
            "NB": GaussianNB,
            "kNN": KNeighborsClassifier,
            "LSVM": SVC,
            "NLSVM": SVC,
            "DT": DecisionTreeClassifier,
            "RF": RandomForestClassifier,
            "LGBM": LGBMClassifier,
            "XGB": XGBClassifier,
            "GBDT": GradientBoostingClassifier
        }

    def train_model(self, param_dict, model_name, x_train, y_train, inner_fold=5):
        '''
        任意のハイパーパラメータ最適化付きで分類モデルを学習する。

        Parameters:
        - model_name: str, モデル名キー
        - x_train: pd.DataFrame or ndarray, 特徴量行列
        - y_train: array-like, クラスラベル
        - inner_fold: int, CV fold数

        Returns:
        - 学習済みモデルインスタンス、失敗時はNone
        '''
        print(f"\n{model_name}")
        optimizer = ClassificationHyperparameterOptimizer(param_dict)
        tree_based_methods = ["DT", "RF", "XGB", "LGBM", "GBDT"]

        # 非木系モデル用にデータをスケーリング
        x_train_scaled = x_train if model_name in tree_based_methods else (x_train - x_train.mean()) / x_train.std()

        try:
            model_class = self.method_class[model_name]

            if model_name in param_dict:
                if model_name == "NLSVM":
                    best_params = optimizer.optimize_nlsvm_model(x_train_scaled, y_train, inner_fold)
                    model = model_class(kernel="rbf", **best_params)
                elif model_name == "LSVM":
                    best_params = optimizer.grid_search(x_train_scaled, y_train, model_name, inner_fold)
                    model = model_class(kernel="linear", **best_params)
                else:
                    best_params = optimizer.grid_search(x_train_scaled, y_train, model_name, inner_fold)
                    model = model_class(**best_params)
            else:
                model = model_class()

            model.fit(
                x_train_scaled if model_name not in tree_based_methods else x_train,
                y_train
            )
            
            self.models[model_name] = model
            print(f"\n{model_name} end")
            return model

        except Exception as e:
            print(f"Error training {model_name}: {e}")
            self.failed_methods.append(model_name)
            return None


class ClassificationResultOutputter:
    def __init__(self):
        '''
        分類予測器を初期化する。
        '''
        self.tree_based_methods = ['RF', 'XGB', 'LGBM', 'GBDT', 'ET', 'DT']
        self.probabilistic_methods = ['NB']

    def predict_all(self, model_dict, model_keys, x_train, x_test, y_train, y_test):
        '''
        全分類モデルについて予測を実行する。

        Parameters:
        - model_dict: dict of trained models
        - model_keys: list of model names
        - x_test: test features (DataFrame)
        - y_train: training labels (Series) [インデックス整合用]
        - x_train: training features (DataFrame) [スケーリング用]

        Returns:
        - pd.DataFrame: 全モデルの予測結果（真ラベル付き）
        '''
        # 出力用DataFrameを準備
        y_predict_all = pd.DataFrame(index=x_test.index, columns=model_keys)

        # 学習データの統計量でx_testをスケーリング
        x_train_mean = x_train.mean()
        x_train_std = x_train.std()
        x_test_scaled = (x_test - x_train_mean) / x_train_std

        for model_name in model_keys:
            model = model_dict[model_name]

            if model_name in self.tree_based_methods:
                x_input = x_test.values if isinstance(x_test, pd.DataFrame) else x_test
                y_pred = model.predict(x_input)
            else:
                y_pred = model.predict(x_test_scaled)

            y_predict_all.loc[:, model_name] = y_pred

        y_predict_all['actual_y'] = y_train
        return y_predict_all