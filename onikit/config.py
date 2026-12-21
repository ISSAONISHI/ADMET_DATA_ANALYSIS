# -*- coding: utf-8 -*-
"""
onikit.config

Research6（Variance-Aware Evaluation）の全スクリプトで共通の設定。スクリプトからは
`from onikit import config as cfg` で読み込み、ここの値を使う（スクリプトごとに書き換えない）。

シードの考え方（Bouthillier et al., MLSys 2021 の FixHOptEst(k, All)）
  1 つのシード s で、DCV の outer の分割・inner CV の分割・YVAE・各回帰モデルの乱数を、すべて s にする。
  GA（ハイパラ最適化に当たる）の適合度は GA_SEEDS の平均、性能評価は GA_SEEDS と重ならない EVAL_SEEDS で行う
  （GA が選んだ構成を、選ぶのに使ったシードで評価すると r2 が高めに出るため）。
  解釈用のモデル（全データで学習して可視化するもの）は INTERPRET_SEED。
"""

import os
from onikit.BasicFuncion import expand_calc_methods

# ==============================================================================
# シード
# ==============================================================================
GA_SEEDS        = [42, 0, 1]                                # GA の適合度（r2DCV の平均）に使う（2026-11-10: 5 個 → 3 個）
EVAL_SEEDS      = [3, 7, 10, 99, 123, 5, 11, 13, 17, 19]    # 性能評価（r2 の分布）に使う
INTERPRET_SEED  = 42                                        # 解釈用（全データで学習するモデル）

assert not set(GA_SEEDS) & set(EVAL_SEEDS), "GA_SEEDS と EVAL_SEEDS は重ならないようにする"

# ==============================================================================
# DCV
# ==============================================================================
OUTER_FOLD = 10
INNER_FOLD = 5

# ==============================================================================
# 回帰手法
#   BASELINE_FRAG_COND : 実験条件のみ（37 手法。DKL 系なし）
#   BASELINE_FRAG_DESC : 記述子そのまま（37 手法 + DKL 系）
#   YVAE_MODELS        : YVAE×GA で遺伝子として選ぶ回帰モデル（GP_0〜10 と HGP_0〜10）
# ==============================================================================
BASELINE_FRAG_COND = ["lr", "gpr", "hgpr", "svr", "gmr", "dt"]
BASELINE_FRAG_DESC = BASELINE_FRAG_COND + ["dkl"]
YVAE_MODELS = [f"GP_{k}" for k in range(11)] + [f"HGP_{k}" for k in range(11)]


def baseline_methods(kind):
    """kind: "cond"（実験条件のみ） / "desc"（記述子そのまま）"""
    frag = {"cond": BASELINE_FRAG_COND, "desc": BASELINE_FRAG_DESC}[kind]
    return expand_calc_methods(frag)


# ==============================================================================
# 回帰手法のハイパーパラメータ（HyperParameterDictMaker に渡す値。シードは run_regression で上書きする）
# ==============================================================================
DT_ESTIMATORS      = 200
DT_MAX_DEPTH       = 25
PLS_MAX_COMPONENTS = 30
GMM_MAX_COMPONENTS = 10
MAX_DEPTH_CV       = False   # 木系の max_depth は探索しない（2026-11-10 決定。今後はすべて False）

# ==============================================================================
# 並列計算
# ==============================================================================
N_JOBS = os.cpu_count()
