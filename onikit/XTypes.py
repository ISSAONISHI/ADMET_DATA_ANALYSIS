# -*- coding: utf-8 -*-
"""
onikit/XTypes.py

YVAE に入れる X の列を、次の 3 種類に分ける（Research7。2026-11-06・11-10 の決定）。
  cont     : 連続変数（記述子・連続の実験条件）。学習側の平均・標準偏差で標準化し、デコーダの出力は線形（LeakyReLU）・損失は MSE
  softmax  : 「どれか 1 つだけが 1」のダミー変数のグループ。0/1 のまま。デコーダの出力はグループごとのソフトマックス・損失は交差エントロピー
  sigmoid  : それ以外のダミー変数（複数が同時に 1 になりうる列・単独の 0/1 列）。0/1 のまま。シグモイド・BCE

ダミー変数 = 値が 0 と 1 だけの列。
ソフトマックスのグループ = SOFTMAX_PREFIXES のどれかで始まるダミー変数の列が 2 つ以上あり、
全ての行で行の和がちょうど 1 になるもの（データで確認した結果。2026-11-06）。
条件を満たさないもの（行の和が 1 でない行がある・列が 1 つしか残っていない）はシグモイドにする。
"""

import numpy as np
import pandas as pd

# 「どれか 1 つだけが 1」になる、元のカテゴリ変数の列名の先頭（get_dummies の前の列名）
SOFTMAX_PREFIXES = [
    "Coc1_loading_method_", "Coc2_loading_method_", "Coc3_loading_method_", "Coc4_loading_method_",
    "Solution_conditions_at_PD1_", "Solution_conditions_at_PD2_",
    "timing_for_Starting_Cr_Support", "separation_and_recovery_method",
]


def is_binary(s):
    v = pd.unique(pd.Series(s).dropna().astype(float))
    return len(v) > 0 and set(v.tolist()) <= {0.0, 1.0}


def detect_x_types(df, verbose=False):
    """df（全行の X）の列を cont / softmax / sigmoid に分ける。戻り値は列名の dict:
    {"cont": [...], "softmax": [[...], ...], "sigmoid": [...]}"""
    cols = list(df.columns)
    binary = [c for c in cols if is_binary(df[c])]
    used, groups = set(), []
    for p in SOFTMAX_PREFIXES:
        g = [c for c in binary if c.startswith(p) and c not in used]
        if len(g) < 2:
            continue
        if np.allclose(df[g].to_numpy(dtype=float).sum(axis=1), 1.0):
            groups.append(g)
            used.update(g)
    sigmoid = [c for c in binary if c not in used]
    cont = [c for c in cols if c not in set(binary)]
    if verbose:
        print(f"[XTypes] cont={len(cont)}  softmax groups={[len(g) for g in groups]}  sigmoid={len(sigmoid)}")
    return {"cont": cont, "softmax": groups, "sigmoid": sigmoid}


def subset_x_types(types, columns):
    """types（列名）を columns に含まれる列だけに絞る。2 列未満になったソフトマックスのグループはシグモイドにする。"""
    cs = set(columns)
    out = {"cont": [c for c in types["cont"] if c in cs], "softmax": [], "sigmoid": []}
    for g in types["softmax"]:
        g2 = [c for c in g if c in cs]
        if len(g2) >= 2:
            out["softmax"].append(g2)
        else:
            out["sigmoid"] += g2
    out["sigmoid"] += [c for c in types["sigmoid"] if c in cs]
    known = set(out["cont"]) | set(out["sigmoid"]) | {c for g in out["softmax"] for c in g}
    out["cont"] += [c for c in columns if c not in known]      # 型の分からない列は連続変数として扱う
    return out


def to_index_spec(types, columns):
    """列名の types を、columns の並びでの位置（YVAE の x_types 引数）にする。"""
    pos = {c: i for i, c in enumerate(columns)}
    return {"cont": sorted(pos[c] for c in types["cont"]),
            "softmax": [[pos[c] for c in g] for g in types["softmax"]],
            "sigmoid": sorted(pos[c] for c in types["sigmoid"])}


def dummy_mask(types, columns):
    """columns の並びで、ダミー変数（softmax・sigmoid）の列なら True の配列。"""
    dummies = set(types["sigmoid"]) | {c for g in types["softmax"] for c in g}
    return np.array([c in dummies for c in columns], dtype=bool)
