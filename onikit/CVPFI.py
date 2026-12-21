# -*- coding: utf-8 -*-
"""
onikit/CVPFI.py

CVPFI（Cross-Validated Permutation Feature Importance）の並列計算版。
dcekit.variable_selection.cvpfi と同じ計算を、CV の fold ごとに joblib で並列に行う。

計算の手順（dcekit と同じ）
  1. X の相関行列を求め、alpha_r の信頼区間で補正する（Fisher の z 変換。区間が 0 をまたぐ組は 0、
     それ以外は区間の下限。alpha_r == 1 なら相関の補正なし（単位行列））。
  2. サンプルを fold_number 個の fold に分け、fold ごとに
       - 残りの fold で estimator を学習し、その fold を予測する
       - 変数ごとに n_repeats 回、その fold の変数の値を全サンプルの値からランダムに選んだ値に置き換え
         （相関のある変数も、補正した相関係数の確率で同時に置き換える）、予測し直す
  3. 置き換え前の CV 予測の r2 と、置き換え後の CV 予測の r2 の差を重要度とする
     （n_repeats 回の平均・標準偏差）。

dcekit からの変更点
  - fold ごとの計算を joblib.Parallel で並列化（n_jobs）。
  - 乱数: dcekit は np.random のグローバルな状態を順に使うので、並列にすると結果が変わってしまう。
    ここでは fold ごとに独立な乱数生成器（np.random.default_rng(random_state + fold 番号 + 1)）を使い、
    n_jobs によらず同じ結果になるようにした。そのため dcekit の結果と数値は一致しない（計算方法は同じ）。
    fold の分け方も np.random.default_rng(random_state) で決める。
  - np.matlib（非推奨）を np.tile に置き換えた。
  - scoring は "r2" のみ（dcekit の "accuracy" は省略）。y は 1 次元のみ。
  - estimator は fold ごとに copy.deepcopy してから学習する（並列のワーカー間で共有しないため）。
    estimator は fit(X, y) と predict(X) を持つこと。並列で使う場合は pickle できること
    （__main__ で定義したクラスでなく、モジュールで定義したクラスにするのが安全）。

参考文献
  Kaneko, H. Cross-validated permutation feature importance considering correlation between features.
  （PubMed Central: PMC10989554。掲載誌・巻・ページは原著で確認すること）

@author: Issa Onishi
"""

import copy

import numpy as np
from joblib import Parallel, delayed
from scipy.stats import norm
from sklearn.metrics import r2_score


def corrected_correlation(X, alpha_r):
    """相関係数の絶対値を、alpha_r の信頼区間の下限で補正した行列（dcekit と同じ）。"""
    n_samples, n_vars = X.shape
    if alpha_r == 1:
        return np.eye(n_vars)
    with np.errstate(invalid="ignore", divide="ignore"):
        x_corr = np.abs(np.corrcoef(X.T))
    x_corr = np.nan_to_num(x_corr, nan=0.0)
    np.fill_diagonal(x_corr, 1.0)
    if alpha_r == 0:
        return x_corr
    scale = (1 / (n_samples - 3)) ** 0.5
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            r = min(x_corr[i, j], 1 - 1e-12)
            z = 0.5 * np.log((1 + r) / (1 - r))                  # Fisher の z 変換
            lo, hi = norm.interval(alpha_r, loc=z, scale=scale)
            r_lo = (np.exp(2 * lo) - 1) / (np.exp(2 * lo) + 1)
            r_hi = (np.exp(2 * hi) - 1) / (np.exp(2 * hi) + 1)
            v = 0.0 if r_lo * r_hi < 0 else r_lo
            x_corr[i, j] = x_corr[j, i] = v
    return x_corr


def _one_fold(estimator, X, y, fold_index, k, x_corr, n_repeats, replace, seed):
    """fold k を学習・予測し、変数を置き換えた予測も返す。
    戻り値: (テスト側の位置, 予測値, 置き換え後の予測値 [テスト数 × n_repeats × 変数の数])"""
    rng = np.random.default_rng(seed)
    est = copy.deepcopy(estimator)
    tr, te = fold_index != k, fold_index == k
    est.fit(X[tr], y[tr])
    x_test = X[te]
    pred = np.ravel(est.predict(x_test))
    n_te, n_vars = x_test.shape
    pred_sh = np.zeros((n_te, n_repeats, n_vars))
    for v in range(n_vars):
        target_all = X[:, v]
        corr_v = x_corr[:, v]
        corr_flag = corr_v.sum() != 1
        for rep in range(n_repeats):
            x_sh = x_test.copy()
            x_sh[:, v] = rng.choice(target_all, n_te, replace=replace)
            if corr_flag:
                for c in range(n_vars):
                    if c != v and corr_v[c]:
                        for s in range(n_te):
                            if rng.random() < corr_v[c]:
                                x_sh[s, c] = rng.choice(X[:, c], 1, replace=replace)[0]
            pred_sh[:, rep, v] = np.ravel(est.predict(x_sh))
    return np.where(te)[0], pred, pred_sh


def cvpfi(estimator, X, y, fold_number=5, scoring="r2", n_repeats=5, alpha_r=0.999,
          random_state=None, replace=False, n_jobs=1, verbose=0):
    """
    CVPFI の並列計算版（引数は dcekit.variable_selection.cvpfi と同じ。n_jobs・verbose を追加）。

    Parameters
    ----------
    estimator : fit(X, y) と predict(X) を持つモデル
    X : array-like (n_samples, n_features)
    y : array-like (n_samples,)
    fold_number : int  CV の分割数
    scoring : "r2" のみ
    n_repeats : int  変数ごとの置き換えの回数
    alpha_r : float  相関の補正に使う信頼区間の確率（1 なら補正なし）
    random_state : int or None
    replace : bool  置き換える値を復元抽出するか
    n_jobs : int  並列数（fold ごとに並列。fold_number より大きくしても速くならない）
    verbose : int  joblib の進捗表示

    Returns
    -------
    importances_mean : (n_features,)
    importances_std : (n_features,)  （ddof=1）
    importances : (n_features, n_repeats)
    """
    if scoring != "r2":
        raise ValueError('scoring は "r2" のみ対応しています')
    X = np.asarray(X, dtype=float)
    y = np.ravel(np.asarray(y, dtype=float))
    n_samples, n_vars = X.shape

    x_corr = corrected_correlation(X, alpha_r)

    base = 0 if random_state is None else int(random_state)
    rng = np.random.default_rng(random_state)
    min_number, mod_number = divmod(n_samples, fold_number)
    index = np.tile(np.arange(fold_number), min_number)
    if mod_number:
        index = np.r_[index, np.arange(mod_number)]
    fold_index = rng.permutation(index)

    seeds = [None if random_state is None else base + k + 1 for k in range(fold_number)]
    out = Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(_one_fold)(estimator, X, y, fold_index, k, x_corr, n_repeats, replace, seeds[k])
        for k in range(fold_number))

    est_y = np.zeros(n_samples)
    est_y_sh = np.zeros((n_samples, n_repeats, n_vars))
    for te, pred, pred_sh in out:
        est_y[te] = pred
        est_y_sh[te] = pred_sh

    r2cv = r2_score(y, est_y)
    importances = np.zeros((n_vars, n_repeats))
    for v in range(n_vars):
        for rep in range(n_repeats):
            importances[v, rep] = r2cv - r2_score(y, est_y_sh[:, rep, v])
    std = importances.std(axis=1, ddof=1) if n_repeats > 1 else np.zeros(n_vars)
    return importances.mean(axis=1), std, importances
