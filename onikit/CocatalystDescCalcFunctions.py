# -*- coding: utf-8 -*-
"""
Created on Fri Apr 24 15:43:19 2026

@author: Admin
"""

import os
import re
import sys
import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.append(os.path.abspath("../3_Regression Analysis"))
from onikit.DescriptorCalculator import *
from onikit.DescriptorCalculator import CocatalystMolConverter
from onikit.BasicFuncion import *

# ============================================================
# モジュールレベルのグローバル変数
# これらはメインスクリプトからのinit()呼び出しで設定される。
# alias_cacheとparse_cacheはここが所有し、それ以外は注入される。
# ============================================================

# 元素記述子計算器（init()呼び出し1で注入）
calc_xeno = None
calc_mat  = None

# 定数（init()呼び出し1で注入）
BASE        = None
ADS_USE     = None
DOS_ALL_CSV = None
DOS_PCA_CSV = None
DOS_SPEC_CSV = None
DOS_VAE_CSV  = None
ALIAS_MAP   = None
cd_cols     = []

# コアシェル助触媒の化学式集合（Crシェル材料）
CORE_SET: set = {"Cr", "CrOx", "Cr2O3"}

# メモ化キャッシュ: このモジュールが所有し、初回使用時に埋まる。
# init()経由では渡さないこと。メインスクリプトでこれらの名前を
# シャドーイングしないこと。
alias_cache: dict = {}
parse_cache: dict = {}

# ルックアップテーブル（メインスクリプトでのprebuild後、init()呼び出し2で注入）
all_adsorbates:    list = []
elem_cache:        dict = {}
formula_wf_lookup:  dict = {}
formula_ads_lookup: dict = {}
formula_cd_lookup:  dict = {}
formula_dband_lookup: dict = {}
dband_cols:           list = []
slot_desc_cache:   dict = {}

_INIT_KEYS = frozenset({
    "calc_xeno", "calc_mat",
    "BASE", "ADS_USE", "DOS_ALL_CSV", "DOS_PCA_CSV", "DOS_SPEC_CSV", "DOS_VAE_CSV", "ALIAS_MAP",
    "cd_cols", "all_adsorbates",
    "formula_wf_lookup", "formula_ads_lookup", "formula_cd_lookup",
    "formula_dband_lookup", "dband_cols",
    "slot_desc_cache", "elem_cache",
})

def init(**kwargs):
    """
    メインスクリプトからモジュールレベルのグローバル変数を注入する。

    呼び出し1（prebuildフェーズの前）:
        calc_xeno, calc_mat, BASE, ADS_USE, DOS_ALL_CSV, DOS_PCA_CSV,
        DOS_SPEC_CSV, DOS_VAE_CSV, ALIAS_MAP, cd_cols
    呼び出し2（prebuildフェーズの後）:
        all_adsorbates, elem_cache, formula_wf_lookup,
        formula_ads_lookup, formula_cd_lookup, slot_desc_cache

    未知のキーに対してはValueErrorを送出し、タイポを早期に検出する。
    """
    g = globals()
    for k, v in kwargs.items():
        if k not in _INIT_KEYS:
            raise ValueError(f"init(): unknown key '{k}'")
        g[k] = v


# ============================================================
# 関数
# ============================================================

# ---- データ分割ヘルパー --------------------------------

def split_slash(s, keys):
    """スラッシュ区切りの文字列を、個々のスロット値（逆順）に分割する。"""
    vals = s.split("/")[::-1] if s not in [None, '', 'None'] else []
    return pd.Series(vals + [None] * (4 - len(vals)), index=keys)


# ---- 元素記述子の計算 -----------------------

def calc_elem_stats(elem: dict, stat: str, mode: str, prefix: str) -> dict:
    """
    元素辞書に対して1つの集約統計量を計算する。
    prefix付きの特徴量辞書を返す。
    `elem`   : {元素記号: 重み}
    `stat`   : use_statsのいずれか
    `mode`   : 記述子モード（例: "xen+mat"）
    `prefix` : 全ての出力キーに前置する文字列
    """
    dispatch_xeno = {
        "WA": calc_xeno.weighted_average, "WV": calc_xeno.weighted_variance,
        "GM": calc_xeno.geometric_mean,   "HM": calc_xeno.harmonic_mean,
        "max": calc_xeno.max_value,        "min": calc_xeno.min_value,
    }
    dispatch_mat = {
        "WA": calc_mat.weighted_average, "WV": calc_mat.weighted_variance,
        "GM": calc_mat.geometric_mean,   "HM": calc_mat.harmonic_mean,
        "max": calc_mat.max_value,        "min": calc_mat.min_value,
    }
    out = {}
    for k, v in dispatch_xeno[stat](elem).items():
        out[f"{prefix}XenonPy_{stat}_{k}"] = 0.0 if pd.isna(v) else v
    if mode == "xen+mat":
        for k, v in dispatch_mat[stat](elem).items():
            out[f"{prefix}Matminer_{stat}_{k}"] = 0.0 if pd.isna(v) else v
    return out


# ---- 後処理ヘルパー ------------------------------

def filter_element_features(df: pd.DataFrame) -> pd.DataFrame:
    """低分散・高相関の元素記述子カラムを除去する。"""
    el_cols = [c for c in df.columns if "XenonPy_" in c or "Matminer_" in c]
    df_el = df[el_cols].fillna(0.0)
    df_el = df_el.loc[:, df_el.std() != 0]
    df_el = remove_low_variability_features(df_el, 0.95)
    df_el = remove_highly_correlated_featuresX_new(df_el, 0.99)
    return pd.concat([df.drop(columns=el_cols), df_el], axis=1)


def finalize_df(df: pd.DataFrame, base_df: pd.DataFrame, cols: list) -> pd.DataFrame:
    """keep_colsを追加し、分散ゼロの数値カラムを除去し、重複を排除する。"""
    df = pd.concat([df, base_df[cols]], axis=1)
    num_cols = df.select_dtypes(include=[np.number]).columns
    df = df.drop(columns=num_cols[df[num_cols].std() == 0])
    df = df.T.loc[~df.T.duplicated()].T
    return df.fillna(0.0)


def get_dos_df(dos: str):
    """指定されたdosオプションに対応するDOS記述子DataFrameを読み込む。"""
    if dos == "raw":
        return pd.read_csv(DOS_ALL_CSV, index_col=0)
    elif dos == "pca":
        return pd.read_csv(DOS_PCA_CSV, index_col=0)
    elif dos == "spec":
        df = pd.read_csv(DOS_SPEC_CSV, index_col=0)
        return df.drop(columns=["mp_id"], errors="ignore")
    elif dos in ("vae", "vae_only"):
        df = pd.read_csv(DOS_VAE_CSV, index_col=0)
        return df.drop(columns=["material_id"], errors="ignore")
    elif dos == "None":
        return None
    else:
        raise ValueError(f"Invalid dos option: {dos}")


def out_csv_path(vol_desc: str, mode: str, dos: str) -> str:
    """指定された vol_desc / mode / dos の組み合わせに対する出力CSVパスを構築する。"""
    base   = f"../3_Regression Analysis/dataset/cocatalyst_v4_RD{vol_desc}_{mode}"
    suffix = f"_DOS{dos}" if dos != "None" else ""
    return f"{base}{suffix}.csv"


# ---- Alias / parseキャッシュ ---------------------------------

def get_aliases(f: str) -> list:
    """化学式fの展開済みaliasリストを、メモ化して返す。"""
    if f not in alias_cache:
        alias_cache[f] = expand_alias(f, ALIAS_MAP)
    return alias_cache[f]


def parse_formula_cached(fa: str) -> dict:
    """化学式faをパースした元素辞書を、メモ化して返す。"""
    if fa not in parse_cache:
        parse_cache[fa] = calc_xeno.parse_formula(fa)
    return parse_cache[fa]


# ---- 同時担持ヘルパー ----------------------

def is_simultaneous(formula: str) -> bool:
    """
    化学式が同時共担持システムを表す場合Trueを返す。
    例: "Ag-CoOx" -> True, "CoOx" -> False。
    """
    return "-" in str(formula)


def split_simultaneous_formula(formula: str) -> list:
    """
    同時担持の化学式を構成要素のリストに分割する。
    例: "Ag-CoOx" -> ["Ag", "CoOx"]
    """
    return str(formula).split("-")


def parse_component_weights(raw_loading_str) -> list:
    """
    "n+m"形式の担持量文字列をfloatの重みリストにパースする。
    例: "1.854+1.018" -> [1.854, 1.018]
    パース不能な入力に対しては[1.0]にフォールバックする。
    """
    s = str(raw_loading_str)
    if "+" in s:
        try:
            return [float(v) for v in s.split("+") if v.strip()]
        except ValueError:
            pass
    try:
        val = float(s)
        return [val] if val > 0.0 else [1.0]
    except ValueError:
        return [1.0]


def get_slot_components_weights(formula: str, raw_loading_str) -> list:
    """
    1つのスロットに対する [(component_formula, weight), ...] を返す。
    "n+m"担持量を持つ同時担持システム "X-Y" -> [(X, n), (Y, m)]。
    担持量wを持つ単一システム "X"           -> [(X, w)]。
    重みの数がコンポーネント数と一致しない場合、等重みにフォールバックする。
    """
    if is_simultaneous(formula):
        comps   = split_simultaneous_formula(formula)
        weights = parse_component_weights(raw_loading_str)
        if len(weights) != len(comps):
            weights = [1.0] * len(comps)
        return list(zip(comps, weights))
    else:
        try:
            w = float(raw_loading_str)
        except (ValueError, TypeError):
            w = 1.0
        return [(formula, w if w > 0.0 else 1.0)]


def weighted_avg_scalar(values: list, weights: list) -> float:
    """
    スカラー値の担持量重み付き平均を計算する。
    NoneおよびーinfのエントリはスキップされQ（欠測データとして扱う）。
    有効な値が存在しない場合は0.0を返す。
    """
    pairs = [
        (v, w) for v, w in zip(values, weights)
        if v is not None and v != -np.inf and not np.isnan(float(v))
    ]
    if not pairs:
        return 0.0
    total_w = sum(w for _, w in pairs)
    if total_w == 0.0:
        return 0.0
    return sum(v * w for v, w in pairs) / total_w


def get_effective_wf(formula: str, hkl: str, raw_loading_str) -> float:
    """
    与えられたhkl面における化学式の実効WFを返す。
    同時担持システムの場合、成分WFの担持量重み付き平均を返す。
    WFデータが存在しない場合は-infを返す（vol1でのWFランキングに使用）。
    """
    if is_simultaneous(formula):
        comp_weights = get_slot_components_weights(formula, raw_loading_str)
        comps   = [c for c, _ in comp_weights]
        weights = [w for _, w in comp_weights]
        wf_vals = [formula_wf_lookup.get((c, hkl), None) for c in comps]
        val = weighted_avg_scalar(wf_vals, weights)
        return val if val != 0.0 else -np.inf
    else:
        return formula_wf_lookup.get((formula, hkl), -np.inf)


def get_face_avg_wf(formula: str, raw_loading_str, hkl_list: list) -> float:
    """
    化学式に対する面平均（全hklにわたる平均）の実効WFを返す。
    vol4でのWFランキングに使用され、面ごとのランキングを単一の
    面平均ランキングに置き換える。
    WFデータが存在しない場合は-infを返す。
    """
    if formula == "None":
        return -np.inf
    comp_weights = get_slot_components_weights(formula, raw_loading_str)
    comps   = [c for c, _ in comp_weights]
    weights = [w for _, w in comp_weights]
    vals = [
        weighted_avg_scalar(
            [formula_wf_lookup.get((c, h), None) for c in comps], weights)
        for h in hkl_list
    ]
    valid = [v for v in vals if v != 0.0]
    return float(np.mean(valid)) if valid else -np.inf


# ---- 行レベルの記述子書き込み関数 -----------------

def write_phys_desc_for_formula(
        out: dict, prefix: str, formula: str, hkl: str,
        raw_loading_str, write_all_adsorbates: bool) -> None:
    """
    指定した化学式・hklについて、WF / Eads / CDのエントリを`out`に書き込む。

    同時共担持システム（n+m担持のX-Y）の場合、各記述子は成分記述子の
    担持量重み付き平均となる。

    `prefix`               : カラムprefix（例: "001_WF1", "001_Coc2"）
    `raw_loading_str`      : raw_loading_dfからの生の担持量文字列（例: "1.854+1.018"）
    `write_all_adsorbates` : vol1ではTrue（全吸着質）、vol2ではFalse（ADS_USEのみ）
    """
    ads_list = all_adsorbates if write_all_adsorbates else ADS_USE

    if formula == "None":
        out[f"{prefix}_WF"] = 0.0
        for ads in ads_list:
            out[f"{prefix}_{ads}_Eads"] = 0.0
        for c in cd_cols:
            out[f"{prefix}_CD{c}"] = 0.0
        for col in dband_cols:
            out[f"{prefix}_DBAND_{col}"] = 0.0
        return

    comp_weights = get_slot_components_weights(formula, raw_loading_str)
    comps   = [c for c, _ in comp_weights]
    weights = [w for _, w in comp_weights]

    # WF: 成分間の重み付き平均
    out[f"{prefix}_WF"] = weighted_avg_scalar(
        [formula_wf_lookup.get((c, hkl), None) for c in comps],
        weights)

    # Eads: 吸着質ごとの重み付き平均
    for ads in ads_list:
        out[f"{prefix}_{ads}_Eads"] = weighted_avg_scalar(
            [formula_ads_lookup.get((c, hkl, ads), None) for c in comps],
            weights)

    # CD: 特徴量カラムごとの重み付き平均
    for col in cd_cols:
        out[f"{prefix}_CD{col}"] = weighted_avg_scalar(
            [formula_cd_lookup.get((c, hkl), {}).get(col, None) for c in comps],
            weights)

    # d-band記述子: 金属はDFT値を持つ；酸化物はキー欠損によりデフォルト0
    for col in dband_cols:
        out[f"{prefix}_DBAND_{col}"] = weighted_avg_scalar(
            [formula_dband_lookup.get((c, hkl), {}).get(col, None) for c in comps],
            weights)


def write_dos_desc(
        out: dict, slot_prefix: str, formula: str,
        dos_lookup: dict, dos_cols: list) -> None:
    """
    1スロット分のDOS記述子を`out`に書き込む。
    同時担持システムの場合、成分DOSの等重み平均を使用する
    （DOSはaliasを通じて平均されるバルク特性であり、等重みが妥当）。
    """
    if formula in ("None", BASE):
        return

    if is_simultaneous(formula):
        comps = split_simultaneous_formula(formula)
        valid = [(c, dos_lookup[c]) for c in comps if c in dos_lookup]
        if not valid:
            out.update({f"{slot_prefix}_DOS_{c}": 0.0 for c in dos_cols})
            return
        n = len(valid)
        for col in dos_cols:
            out[f"{slot_prefix}_DOS_{col}"] = (
                sum(d.get(col, 0.0) for _, d in valid) / n)
        return

    dos_vals = dos_lookup.get(formula, None)
    if dos_vals is None:
        out.update({f"{slot_prefix}_DOS_{c}": 0.0 for c in dos_cols})
    else:
        for col, val in dos_vals.items():
            out[f"{slot_prefix}_DOS_{col}"] = val


def write_slot_elem_desc(
        out: dict, slot_prefix: str, formula: str,
        mode: str, raw_loading_str=None) -> None:
    """
    事前計算済みのスロット元素記述子を`out`に書き込む。
    同時共担持システムの場合、slot_desc_cacheの値を使って
    成分記述子を担持量重み付き平均で結合する。
    """
    if formula in ("None", BASE):
        return

    if is_simultaneous(formula):
        comp_weights = get_slot_components_weights(formula, raw_loading_str)
        total_w = sum(w for _, w in comp_weights)
        if total_w == 0.0:
            return
        combined: dict = {}
        for comp, w in comp_weights:
            for k, v in slot_desc_cache.get((comp, mode), {}).items():
                combined[k] = combined.get(k, 0.0) + v * w / total_w
        for k, v in combined.items():
            out[f"{slot_prefix} {k}"] = v
        return

    for k, v in slot_desc_cache.get((formula, mode), {}).items():
        out[f"{slot_prefix} {k}"] = v


def write_coreshell_elem_desc(
        out: dict, row: pd.Series, mode: str,
        suf_keys: list = None,
        core_set: set = None) -> None:
    """
    コアシェル助触媒（Cr2O3/CrOx）の元素記述子を書き込む。

    行の助触媒カラム（1st~4th）からコアシェル化学式を検出する。
    直接エントリ（例: "Cr2O3"）と同時共担持システム
    （例: "Ag-CrOx" -> 成分 "CrOx"）の両方を扱う。

    prefix "[CoreShell]" のもとで全use_stats(WA/WV/GM/HM/max/min)を書き込む。
    コアシェル化学式が見つからない場合は何も書き込まない。
    """
    if suf_keys is None:
        suf_keys = ["1st cocatalyst", "2nd cocatalyst",
                    "3rd cocatalyst", "4th cocatalyst"]
    if core_set is None:
        core_set = CORE_SET

    # Cr関連トークンの完全な集合を構築（CORE_SET + alias）
    cr_tokens = set(core_set)
    for c in core_set:
        cr_tokens.update(get_aliases(c))

    core_formulas = []
    for col in suf_keys:
        f = str(row.get(col, "None"))
        if f in ("None", "nan", ""):
            continue
        # 同時共担持を分割（例: "Ag-CrOx" -> ["Ag", "CrOx"]）
        comps = f.split("-") if "-" in f else [f]
        for comp in comps:
            if comp in cr_tokens:
                # slot_desc_cacheに存在するキーへ正規化
                canonical = next(
                    (c for c in core_set
                     if comp == c or comp in get_aliases(c)), comp)
                if (canonical, mode) in slot_desc_cache:
                    core_formulas.append(canonical)

    if not core_formulas:
        return

    combined: dict = {}
    n = len(core_formulas)
    for f in core_formulas:
        for k, v in slot_desc_cache.get((f, mode), {}).items():
            combined[k] = combined.get(k, 0.0) + v / n

    for k, v in combined.items():
        out[f"[CoreShell] {k}"] = v


def write_coreshell_phys_cross_desc(
        out: dict, row: pd.Series, mode: str,
        other_desc_keys: list,
        suf_keys: list = None,
        core_set: set = None) -> None:
    """
    交差項特徴量を書き込む: CoreShell元素記述子 x 各非CoreShell物理記述子。

    (core_shell_elem_key, phys_key) の各ペアについて、以下を書き込む:
        CoreShell_x_{elem_key}_x_{phys_key}
    """
    if suf_keys is None:
        suf_keys = ["1st cocatalyst", "2nd cocatalyst",
                    "3rd cocatalyst", "4th cocatalyst"]
    if core_set is None:
        core_set = CORE_SET

    cr_tokens = set(core_set)
    for c in core_set:
        cr_tokens.update(get_aliases(c))

    core_formulas = []
    for col in suf_keys:
        f = str(row.get(col, "None"))
        if f in ("None", "nan", ""):
            continue
        comps = f.split("-") if "-" in f else [f]
        for comp in comps:
            if comp in cr_tokens:
                canonical = next(
                    (c for c in core_set
                     if comp == c or comp in get_aliases(c)), comp)
                if (canonical, mode) in slot_desc_cache:
                    core_formulas.append(canonical)

    if not core_formulas:
        return

    core_elem: dict = {}
    n = len(core_formulas)
    for f in core_formulas:
        for k, v in slot_desc_cache.get((f, mode), {}).items():
            core_elem[k] = core_elem.get(k, 0.0) + v / n

    for elem_k, elem_v in core_elem.items():
        if "_WA_" not in elem_k:
            continue
        for phys_k in other_desc_keys:
            if not phys_k.endswith("_mean"):
                continue
            phys_v = out.get(phys_k, 0.0)
            try:
                phys_v = float(phys_v)
            except (TypeError, ValueError):
                continue
            out[f"CoreShell_x_{elem_k}_x_{phys_k}"] = elem_v * phys_v


def write_cross_term_desc(
        out: dict, slot_prefix: str, formula: str,
        raw_loading_str, loading_micromol: float,
        hkl_list: list, ads_list: list) -> None:
    """
    (7面平均物理記述子) x loading_micromol の交差項特徴量を書き込む。

    WF、Eads(ads_list)、CD(cd_cols)のそれぞれについて、全hkl面にわたる
    平均を計算しloading_micromolを掛ける。カラム名は
    <slot_prefix>_x_loading_WF,  <slot_prefix>_x_loading_<ads>_Eads,
    <slot_prefix>_x_loading_<cd_col> というパターンに従う。

    formulaが"None"またはloading_micromolが0の場合は何も書き込まない。
    単独のloading_micromol自体は呼び出し元が書き込んではならない。
    """
    if formula == "None" or loading_micromol == 0.0:
        return

    comp_weights = get_slot_components_weights(formula, raw_loading_str)
    comps   = [c for c, _ in comp_weights]
    weights = [w for _, w in comp_weights]

    # WF: 7面平均 x loading
    wf_avg = float(np.mean([
        weighted_avg_scalar(
            [formula_wf_lookup.get((c, h), None) for c in comps], weights)
        for h in hkl_list
    ]))
    out[f"{slot_prefix}_x_loading_WF"] = wf_avg * loading_micromol

    # Eads: 吸着質ごとに7面平均 x loading
    for ads in ads_list:
        eads_avg = float(np.mean([
            weighted_avg_scalar(
                [formula_ads_lookup.get((c, h, ads), None) for c in comps], weights)
            for h in hkl_list
        ]))
        out[f"{slot_prefix}_x_loading_{ads}_Eads"] = eads_avg * loading_micromol

    # CD: 特徴量カラムごとに7面平均 x loading
    for col in cd_cols:
        cd_avg = float(np.mean([
            weighted_avg_scalar(
                [formula_cd_lookup.get((c, h), {}).get(col, None) for c in comps], weights)
            for h in hkl_list
        ]))
        out[f"{slot_prefix}_x_loading_{col}"] = cd_avg * loading_micromol


def write_face_avg_phys_desc(
        out: dict, prefix: str, formula: str,
        raw_loading_str, hkl_list: list,
        write_all_adsorbates: bool = False,
        write_cross: bool = False,
        loading_micromol: float = 0.0,
        face_stats: tuple = ("mean",)) -> None:
    """
    面集約済みの物理記述子を`out`に書き込む。

    face_statsは、7つのhkl面にわたるどの集約統計量を書き込むかを制御する。
    face_statsの各要素は "mean", "max", "min" のいずれかでなければならない。
    カラム名:
        <prefix>_WF_mean / _WF_max / _WF_min  （("mean",)のみのときは<prefix>_WF）
        <prefix>_<ads>_Eads_mean / ...
        <prefix>_CD<col>_mean / ...
        <prefix>_DBAND_<col>_mean / ...
    交差項カラム（write_cross=Trueのとき）:
        <prefix>_WF_mean_x_loading / ...

    後方互換性のため、face_stats==("mean",)のときは"_mean" suffixを省略し、
    既存のカラム名を維持する。
    """
    _multi = len(face_stats) > 1 or (len(face_stats) == 1 and face_stats[0] != "mean")
    def _stat_suffix(s):
        return f"_{s}" if _multi else ""

    def _agg(vals_per_face, stat):
        arr = [v for v in vals_per_face if v != 0.0]
        if not arr:
            return 0.0
        if stat == "mean":
            return float(np.mean(arr))
        elif stat == "max":
            return float(np.max(arr))
        elif stat == "min":
            return float(np.min(arr))
        return 0.0

    ads_list = all_adsorbates if write_all_adsorbates else ADS_USE

    if formula == "None":
        for stat in face_stats:
            suf = _stat_suffix(stat)
            out[f"{prefix}_WF{suf}"] = 0.0
            for ads in ads_list:
                out[f"{prefix}_{ads}_Eads{suf}"] = 0.0
            for c in cd_cols:
                out[f"{prefix}_CD{c}{suf}"] = 0.0
            for col in dband_cols:
                out[f"{prefix}_DBAND_{col}{suf}"] = 0.0
            # OER中間体差分記述子（化学式がない場合はゼロ）
            out[f"{prefix}_OER_O_minus_OH_Eads{suf}"] = 0.0
            out[f"{prefix}_OER_OH_minus_H_Eads{suf}"] = 0.0
            if write_cross:
                out[f"{prefix}_WF{suf}_x_loading"] = 0.0
                for ads in ads_list:
                    out[f"{prefix}_{ads}_Eads{suf}_x_loading"] = 0.0
                for c in cd_cols:
                    out[f"{prefix}_CD{c}{suf}_x_loading"] = 0.0
                for col in dband_cols:
                    out[f"{prefix}_DBAND_{col}{suf}_x_loading"] = 0.0
                out[f"{prefix}_OER_O_minus_OH_Eads{suf}_x_loading"] = 0.0
                out[f"{prefix}_OER_OH_minus_H_Eads{suf}_x_loading"] = 0.0
        return

    comp_weights = get_slot_components_weights(formula, raw_loading_str)
    comps   = [c for c, _ in comp_weights]
    weights = [w for _, w in comp_weights]

    # 記述子タイプごとに面ごとの値を事前計算
    wf_per_face = [
        weighted_avg_scalar(
            [formula_wf_lookup.get((c, h), None) for c in comps], weights)
        for h in hkl_list
    ]

    eads_per_face = {
        ads: [
            weighted_avg_scalar(
                [formula_ads_lookup.get((c, h, ads), None) for c in comps], weights)
            for h in hkl_list
        ]
        for ads in ads_list
    }

    cd_per_face = {
        col: [
            weighted_avg_scalar(
                [formula_cd_lookup.get((c, h), {}).get(col, None) for c in comps], weights)
            for h in hkl_list
        ]
        for col in cd_cols
    }

    dband_per_face = {
        col: [
            weighted_avg_scalar(
                [formula_dband_lookup.get((c, h), {}).get(col, None) for c in comps], weights)
            for h in hkl_list
        ]
        for col in dband_cols
    }

    for stat in face_stats:
        suf = _stat_suffix(stat)

        wf_val = _agg(wf_per_face, stat)
        out[f"{prefix}_WF{suf}"] = wf_val
        if write_cross:
            out[f"{prefix}_WF{suf}_x_loading"] = wf_val * loading_micromol

        for ads in ads_list:
            v = _agg(eads_per_face[ads], stat)
            out[f"{prefix}_{ads}_Eads{suf}"] = v
            if write_cross:
                out[f"{prefix}_{ads}_Eads{suf}_x_loading"] = v * loading_micromol

        for col in cd_cols:
            v = _agg(cd_per_face[col], stat)
            out[f"{prefix}_CD{col}{suf}"] = v
            if write_cross:
                out[f"{prefix}_CD{col}{suf}_x_loading"] = v * loading_micromol

        for col in dband_cols:
            v = _agg(dband_per_face[col], stat)
            out[f"{prefix}_DBAND_{col}{suf}"] = v
            if write_cross:
                out[f"{prefix}_DBAND_{col}{suf}_x_loading"] = v * loading_micromol

        # OER中間体差分記述子
        # Eads(O) - Eads(OH): *OH->*O ステップの代理指標（OER律速段階）
        # Eads(OH) - Eads(H): プロトン共役電子移動能の代理指標
        # 参考文献: Man et al., ChemCatChem 3, 1159-1165 (2011)
        _o_val  = _agg(eads_per_face.get("O",  [0.0] * len(hkl_list)), stat)
        _oh_val = _agg(eads_per_face.get("OH", [0.0] * len(hkl_list)), stat)
        _h_val  = _agg(eads_per_face.get("H",  [0.0] * len(hkl_list)), stat)
        oer_o_oh = _o_val  - _oh_val
        oer_oh_h = _oh_val - _h_val
        out[f"{prefix}_OER_O_minus_OH_Eads{suf}"] = oer_o_oh
        out[f"{prefix}_OER_OH_minus_H_Eads{suf}"] = oer_oh_h
        if write_cross:
            out[f"{prefix}_OER_O_minus_OH_Eads{suf}_x_loading"] = oer_o_oh * loading_micromol
            out[f"{prefix}_OER_OH_minus_H_Eads{suf}_x_loading"] = oer_oh_h * loading_micromol


def build_agg_elem(
        base_df: pd.DataFrame, raw_loading_df: pd.DataFrame, idx) -> dict:
    """
    1行分の全スロットにわたる、担持量重み付きの結合元素辞書を構築する。
    同時共担持システム（n+m担持のX-Y）の場合、各成分は合計ではなく
    個別の担持量（nまたはm）で重み付けされる。
    vol3の集約元素記述子に使用される。
    """
    elem: dict = {}
    for suf in ["1st", "2nd", "3rd", "4th"]:
        f = str(base_df.loc[idx, f"{suf} cocatalyst"])
        raw_loading_str = raw_loading_df.loc[idx, f"{suf} cocatalyst loading [micromol]"]
        total_m = float(base_df.loc[idx, f"{suf} cocatalyst loading [micromol]"])

        if total_m == 0.0 or f in ("None", BASE):
            continue

        # 同時システムの場合: n+mから個別の成分重みを使用
        # 単一システムの場合: 合計担持量を重みとして使用
        comp_weights = get_slot_components_weights(f, raw_loading_str)
        for comp, w in comp_weights:
            for el, el_w in elem_cache.get(comp, {}).items():
                elem[el] = elem.get(el, 0.0) + el_w * w

    return elem


def match_slot_raw_loadings(
        slots: list, row: pd.Series,
        raw_loading_df: pd.DataFrame, idx) -> list:
    """
    build_coc_slotsが返す各スロットを、元の生の担持量文字列に対応付ける。

    スロットは1st -> 2nd -> 3rd -> 4th のsuffix順を維持し、None/BASEはスキップする。
    この関数は同じ順序をたどって各スロットのraw_loading_strを探す。
    一致が見つからない場合は str(slot["loading_micromol"]) にフォールバックする。

    `slots`と対応するraw_loading_str値のリストを返す。
    """
    suf_info = []
    for suf in ["1st", "2nd", "3rd", "4th"]:
        f = str(row.get(f"{suf} cocatalyst", "None"))
        col = f"{suf} cocatalyst loading [micromol]"
        raw_str = str(raw_loading_df.loc[idx, col]) if col in raw_loading_df.columns else "0"
        suf_info.append((f, raw_str))

    slot_raw_loadings = []
    suf_pos = 0
    for s in slots:
        found = False
        while suf_pos < len(suf_info):
            sf, raw_str = suf_info[suf_pos]
            suf_pos += 1
            if sf == s["formula"]:
                slot_raw_loadings.append(raw_str)
                found = True
                break
        if not found:
            # フォールバック: 合計担持量を文字列として使用（同時担持は等重み）
            slot_raw_loadings.append(str(s["loading_micromol"]))

    return slot_raw_loadings

def write_inter_slot_cross_diff(
        out: dict,
        slot_desc_pairs: list) -> None:
    """
    スロット物理記述子間のペアワイズな交差項・差分特徴量を`out`に書き込む。

    write_face_avg_phys_descが既に書き込んだスロットごとの面平均物理記述子に、
    スロット間の相互作用項を追加するため、vol7, vol8, vol9で使用される。

    書き込まれるカラム名
    --------------------
    交差項 : <pfx_i>_<desc>_x_<pfx_j>_<desc>
    差分   : <pfx_i>_<desc>_minus_<pfx_j>_<desc>

    x_loading交差項は除外される。
    """
    for pfx_i, pfx_j in slot_desc_pairs:
        map_i = {}
        map_j = {}
        pi_len = len(pfx_i) + 1
        pj_len = len(pfx_j) + 1
        for key, val in out.items():
            if key.startswith(pfx_i + "_"):
                suffix = key[pi_len:]
                if "_x_loading" in suffix:
                    continue
                try:
                    map_i[suffix] = float(val)
                except (TypeError, ValueError):
                    pass
            elif key.startswith(pfx_j + "_"):
                suffix = key[pj_len:]
                if "_x_loading" in suffix:
                    continue
                try:
                    map_j[suffix] = float(val)
                except (TypeError, ValueError):
                    pass
        common = set(map_i.keys()) & set(map_j.keys())
        for suf in sorted(common):
            vi = map_i[suf]
            vj = map_j[suf]
            out[f"{pfx_i}_{suf}_x_{pfx_j}_{suf}"]     = vi * vj
            out[f"{pfx_i}_{suf}_minus_{pfx_j}_{suf}"] = vi - vj


def write_mas_phys_desc(
        out: dict,
        prefix: str,
        formula: str,
        raw_loading_str,
        loading_micromol: float,
        hkl_list: list,
        write_cross: bool = True) -> None:
    """
    最も活性なスロット（MAS: Most-Active Slot）の物理記述子を書き込む。

    face_statsにわたって平均するwrite_face_avg_phys_descとは異なり、
    この関数はOER最小面記述子を計算する:
      - 標準的な面平均記述子（hkl_listにわたる平均）
      - OER最小面記述子: Eads(O)-Eads(OH) が最小（= OERに最も有利）となる
        hkl面を特定し、その特定の面についての物理記述子一式を記録する。
      - loading_micromolとの交差項（write_cross=Trueのとき）

    書き込まれるカラム名
    --------------------
    標準的な面平均       : MAS_WF_mean, MAS_O_Eads_mean, ...
    OER最小面            : MAS_OERface_WF, MAS_OERface_O_Eads, ...
    交差項               : MAS_WF_mean_x_loading, MAS_OERface_WF_x_loading, ...
    最小面でのOER差分    : MAS_OERface_OER_O_minus_OH_Eads, ...
    """
    if formula == "None" or loading_micromol == 0.0:
        # カラム集合の一貫性を保つためゼロのプレースホルダを書き込む
        ads_list = ADS_USE
        for tag in ("mean",):
            out[f"{prefix}_WF_{tag}"] = 0.0
            for ads in ads_list:
                out[f"{prefix}_{ads}_Eads_{tag}"] = 0.0
            for c in cd_cols:
                out[f"{prefix}_CD{c}_{tag}"] = 0.0
            for col in dband_cols:
                out[f"{prefix}_DBAND_{col}_{tag}"] = 0.0
            out[f"{prefix}_OER_O_minus_OH_Eads_{tag}"] = 0.0
            out[f"{prefix}_OER_OH_minus_H_Eads_{tag}"]  = 0.0
        for tag in ("OERface",):
            out[f"{prefix}_WF_{tag}"] = 0.0
            for ads in ads_list:
                out[f"{prefix}_{ads}_Eads_{tag}"] = 0.0
            for c in cd_cols:
                out[f"{prefix}_CD{c}_{tag}"] = 0.0
            for col in dband_cols:
                out[f"{prefix}_DBAND_{col}_{tag}"] = 0.0
            out[f"{prefix}_OER_O_minus_OH_Eads_{tag}"] = 0.0
            out[f"{prefix}_OER_OH_minus_H_Eads_{tag}"]  = 0.0
        if write_cross:
            out[f"{prefix}_loading_micromol"] = 0.0
        return

    comp_weights = get_slot_components_weights(formula, raw_loading_str)
    comps   = [c for c, _ in comp_weights]
    weights = [w for _, w in comp_weights]

    ads_list = ADS_USE

    # 全記述子について面ごとの配列
    wf_per_face = [
        weighted_avg_scalar(
            [formula_wf_lookup.get((c, h), None) for c in comps], weights)
        for h in hkl_list
    ]
    eads_per_face = {
        ads: [
            weighted_avg_scalar(
                [formula_ads_lookup.get((c, h, ads), None) for c in comps], weights)
            for h in hkl_list
        ]
        for ads in ads_list
    }
    cd_per_face = {
        col: [
            weighted_avg_scalar(
                [formula_cd_lookup.get((c, h), {}).get(col, None) for c in comps], weights)
            for h in hkl_list
        ]
        for col in cd_cols
    }
    dband_per_face = {
        col: [
            weighted_avg_scalar(
                [formula_dband_lookup.get((c, h), {}).get(col, None) for c in comps], weights)
            for h in hkl_list
        ]
        for col in dband_cols
    }

    # 面ごとのOER過電圧代理指標: Eads(O) - Eads(OH)
    o_per_face  = eads_per_face.get("O",  [0.0] * len(hkl_list))
    oh_per_face = eads_per_face.get("OH", [0.0] * len(hkl_list))
    h_per_face  = eads_per_face.get("H",  [0.0] * len(hkl_list))
    oer_proxy   = [o - oh for o, oh in zip(o_per_face, oh_per_face)]

    # OER最小面（OERに最も有利な面）を特定
    valid_oer = [(v, i) for i, v in enumerate(oer_proxy) if v != 0.0]
    if valid_oer:
        oer_min_idx = min(valid_oer, key=lambda x: x[0])[1]
    else:
        oer_min_idx = 0

    # --- 標準的な面平均記述子 ---
    def _mean(vals):
        v = [x for x in vals if x != 0.0]
        return float(np.mean(v)) if v else 0.0

    wf_m = _mean(wf_per_face)
    out[f"{prefix}_WF_mean"] = wf_m
    for ads in ads_list:
        v = _mean(eads_per_face[ads])
        out[f"{prefix}_{ads}_Eads_mean"] = v
    for col in cd_cols:
        v = _mean(cd_per_face[col])
        out[f"{prefix}_CD{col}_mean"] = v
    for col in dband_cols:
        v = _mean(dband_per_face[col])
        out[f"{prefix}_DBAND_{col}_mean"] = v
    o_m  = _mean(o_per_face)
    oh_m = _mean(oh_per_face)
    h_m  = _mean(h_per_face)
    out[f"{prefix}_OER_O_minus_OH_Eads_mean"] = o_m - oh_m
    out[f"{prefix}_OER_OH_minus_H_Eads_mean"] = oh_m - h_m

    # --- OER最小面記述子 ---
    # 全ての物理記述子を、E(O)-E(OH)が最小となる面で評価する
    hkl_min = hkl_list[oer_min_idx]
    out[f"{prefix}_WF_OERface"] = wf_per_face[oer_min_idx]
    for ads in ads_list:
        out[f"{prefix}_{ads}_Eads_OERface"] = eads_per_face[ads][oer_min_idx]
    for col in cd_cols:
        out[f"{prefix}_CD{col}_OERface"] = cd_per_face[col][oer_min_idx]
    for col in dband_cols:
        out[f"{prefix}_DBAND_{col}_OERface"] = dband_per_face[col][oer_min_idx]
    o_oer  = o_per_face[oer_min_idx]
    oh_oer = oh_per_face[oer_min_idx]
    h_oer  = h_per_face[oer_min_idx]
    out[f"{prefix}_OER_O_minus_OH_Eads_OERface"] = o_oer - oh_oer
    out[f"{prefix}_OER_OH_minus_H_Eads_OERface"]  = oh_oer - h_oer
    out[f"{prefix}_OERface_hkl_index"] = float(oer_min_idx)  # どの面が選ばれたか

    # --- loadingとの交差項 ---
    if write_cross:
        out[f"{prefix}_loading_micromol"] = loading_micromol
        for key in list(out.keys()):
            if key.startswith(prefix + "_") and not key.endswith("_x_loading"):
                try:
                    out[f"{key}_x_loading"] = float(out[key]) * loading_micromol
                except (TypeError, ValueError):
                    pass


# ============================================================
# 統一RD記述子計算
# ------------------------------------------------------------
# 記述子生成の単一の情報源であり、以下から共有される:
#   - 01_Calculate_RD_Descriptors.py（ベースデータセットCSV生成）
#   - InverseDescriptorCalculator.py（逆解析サンプル生成）
#
# この関数は、01_Calculate_RD_Descriptors.pyのメインループにおける
# vol_desc in {1..10} ごとのロジックを完全に再現する。
#
# 前提条件: ccdf.init()が（呼び出し1・2の両方）済んでおり、
# 全ルックアップテーブルが01_Calculate_RD_Descriptors.pyと同一に
# 埋まっていること。
# ============================================================

def compute_rd_descriptors(
    base_df: pd.DataFrame,
    raw_loading_df: pd.DataFrame,
    vol_desc: str,
    mode: str,
    dos: str,
    dos_slot_lookup: dict,
    dos_cols: list,
    dos_df_is_none: bool,
    hkl_list: list,
    use_stats: list,
    ADS_USE: list,
    SUF: dict,
    CORE_SET: set,
    cd_cols: list,
    keep_cols: list,
    target_cols: list,
    pc_elem_df: pd.DataFrame = None,
    apply_filter: bool = True,
    vol2_df_for_vol3: pd.DataFrame = None,
) -> pd.DataFrame:
    """
    01_Calculate_RD_Descriptors.pyと同一のロジックで、1つのvol_descに
    対するRD記述子を計算する。

    Parameters
    ----------
    base_df : mol変換済みdataframe（1st cocatalyst, 1st method,
              1st cocatalyst loading [micromol], ...）。micromolカラムは合算済み。
    raw_loading_df : 合算前の生のmicromol文字列（例: "1.85+1.02"）。
    vol_desc : "1".."10"
    mode : "xen+mat" または "xen"
    dos : "vae", "raw", "pca", "None", ...
    dos_slot_lookup, dos_cols, dos_df_is_none : DOSルックアップ（get_dos_df + prebuildより）
    hkl_list, use_stats, ADS_USE, SUF, CORE_SET, cd_cols : 定数
    keep_cols, target_cols : finalize用のカラムグループ
    pc_elem_df : 光触媒元素記述子df（フィルタ済み）。
                 Noneの場合、光触媒ブロックはスキップされる。
    apply_filter : Trueの場合、元素特徴量フィルタを適用する（ベースデータセット）。
                   Falseの場合、フィルタをスキップする（逆解析サンプルは後で整合を取る必要あり）。
    vol2_df_for_vol3 : vol_descが{"3"}のとき必須（統計的集約がvol2のカラムを読む）。

    Returns
    -------
    df_final : 記述子DataFrame（keep_cols, pc_elem, target_colsが利用可能なら追加済み）。
               Index = base_df.index。
    """
    import itertools

    dos_df_present = not dos_df_is_none

    # ------------------------------------------------------------------
    def _append_pc_and_targets(df_final):
        if pc_elem_df is not None:
            df_final = pd.concat([df_final, pc_elem_df], axis=1)
        df_final = df_final.T.loc[~df_final.T.duplicated()].T.fillna(0.0)
        tgt_present = [c for c in target_cols if c in base_df.columns]
        if tgt_present:
            df_final = pd.concat([df_final, base_df[tgt_present]], axis=1)
        return df_final

    # ==================================================================
    # vol1: Coc1-3へのWFランキング割り当て
    # ==================================================================
    if vol_desc == '1':
        MAX_COC = 3
        records = []
        for idx, row in base_df.iterrows():
            out = {}
            slots = build_coc_slots(row, MAX_COC, SUF, BASE, CORE_SET)
            slot_raw_loadings = match_slot_raw_loadings(slots, row, raw_loading_df, idx)

            for i in range(1, MAX_COC + 1):
                if i <= len(slots):
                    out[f"Coc{i}_loading_micromol"] = slots[i-1]["loading_micromol"]
                    out[f"Coc{i}_loading_method"]   = slots[i-1]["loading_method"]
                else:
                    out[f"Coc{i}_loading_micromol"] = 0.0
                    out[f"Coc{i}_loading_method"]   = "None"

            formula_to_raw = {s["formula"]: raw_str
                              for s, raw_str in zip(slots, slot_raw_loadings)}
            cocats = [s["formula"] for s in slots]
            cocats = (cocats * MAX_COC)[:MAX_COC] if cocats else ["None"] * MAX_COC

            _RANK_STR = {1: "1st", 2: "2nd", 3: "3rd"}
            for hkl in hkl_list:
                wf_ranked = sorted(
                    [(f, get_effective_wf(f, hkl, formula_to_raw.get(f, 1.0)))
                     for f in cocats],
                    key=lambda x: -x[1])
                for rank, (f, _wf) in enumerate(wf_ranked[:MAX_COC], 1):
                    p = f"{_RANK_STR[rank]}WF_{hkl}"
                    write_phys_desc_for_formula(
                        out, p, f, hkl,
                        raw_loading_str=formula_to_raw.get(f, 1.0),
                        write_all_adsorbates=True)

            if dos_df_present:
                for i, s in enumerate(slots, 1):
                    write_dos_desc(out, f"Coc{i}", s["formula"], dos_slot_lookup, dos_cols)
            for i, (s, raw_str) in enumerate(zip(slots, slot_raw_loadings), 1):
                write_slot_elem_desc(out, f"[Coc{i}]", s["formula"], mode, raw_loading_str=raw_str)
            write_coreshell_elem_desc(out, row, mode)
            records.append(out)

        df = pd.DataFrame(records, index=base_df.index)
        if apply_filter:
            df = filter_element_features(df)
        df_final = finalize_df(df, base_df, keep_cols)
        df_final = _append_pc_and_targets(df_final)
        return df_final

    # ==================================================================
    # vol2: スロット物理記述子の直接使用
    # ==================================================================
    elif vol_desc == '2':
        MAX_COC = 4
        records, el_rows = [], []
        for idx, row in base_df.iterrows():
            out, el_out = {}, {}
            slots = build_coc_slots(row, MAX_COC, SUF, BASE, CORE_SET)
            slot_raw_loadings = match_slot_raw_loadings(slots, row, raw_loading_df, idx)

            for i, s in enumerate(slots, 1):
                out[f"Coc{i}_loading_micromol"] = s["loading_micromol"]
                out[f"Coc{i}_loading_method"]   = s["loading_method"]

            for hkl in hkl_list:
                for i, (s, raw_str) in enumerate(zip(slots, slot_raw_loadings), 1):
                    p = f"Coc{i}_{hkl}"
                    if s["core_only"]:
                        out[f"{p}_WF"] = 0.0
                        for ads in ADS_USE:
                            out[f"{p}_{ads}_Eads"] = 0.0
                        for c in cd_cols:
                            out[f"{p}_CD{c}"] = 0.0
                    else:
                        write_phys_desc_for_formula(
                            out, p, s["formula"], hkl,
                            raw_loading_str=raw_str, write_all_adsorbates=False)

            if dos_df_present:
                for i, s in enumerate(slots, 1):
                    write_dos_desc(out, f"Coc{i}", s["formula"], dos_slot_lookup, dos_cols)
            for i, (s, raw_str) in enumerate(zip(slots, slot_raw_loadings), 1):
                write_slot_elem_desc(el_out, f"[Coc{i}]", s["formula"], mode, raw_loading_str=raw_str)
            write_coreshell_elem_desc(el_out, row, mode)
            records.append(out)
            el_rows.append(el_out)

        df    = pd.DataFrame(records, index=base_df.index)
        el_df = pd.DataFrame(el_rows, index=base_df.index).fillna(0.0)
        if apply_filter:
            el_df = el_df.loc[:, el_df.std() != 0]
            el_df = remove_low_variability_features(el_df, 0.95)
            el_df = remove_highly_correlated_featuresX_new(el_df, 0.99)
        df_final = finalize_df(pd.concat([df, el_df], axis=1), base_df, keep_cols)
        df_final = _append_pc_and_targets(df_final)
        return df_final

    # ==================================================================
    # vol3: vol2カラムからの統計的集約
    # ==================================================================
    elif vol_desc == '3':
        MAX_COC = 4
        if vol2_df_for_vol3 is None:
            raise ValueError("vol3 requires vol2_df_for_vol3")
        vol2_df = vol2_df_for_vol3
        records = []
        for idx in base_df.index:
            out = {}
            for hkl in hkl_list:
                wf_vals = [vol2_df.loc[idx, f"Coc{i}_{hkl}_WF"]
                           for i in range(1, MAX_COC + 1)
                           if f"Coc{i}_{hkl}_WF" in vol2_df.columns]
                for s, v in calc_stats(wf_vals, use_stats, base_df, idx).items():
                    out[f"{hkl}_WF_{s}"] = v
                for ads in ADS_USE:
                    eads_vals = [vol2_df.loc[idx, f"Coc{i}_{hkl}_{ads}_Eads"]
                                 for i in range(1, MAX_COC + 1)
                                 if f"Coc{i}_{hkl}_{ads}_Eads" in vol2_df.columns]
                    for s, v in calc_stats(eads_vals, use_stats, base_df, idx).items():
                        out[f"{hkl}_{ads}_Eads_{s}"] = v
                for cd in cd_cols:
                    cd_vals = [vol2_df.loc[idx, f"Coc{i}_{hkl}_CD{cd}"]
                               for i in range(1, MAX_COC + 1)
                               if f"Coc{i}_{hkl}_CD{cd}" in vol2_df.columns]
                    for s, v in calc_stats(cd_vals, use_stats, base_df, idx).items():
                        out[f"{hkl}_CD{cd}_{s}"] = v
            if dos_df_present:
                for dcol in [c for c in vol2_df.columns if c.startswith("Coc1_DOS_")]:
                    base_name = dcol.replace("Coc1_", "")
                    vals = [vol2_df.loc[idx, f"Coc{i}_{base_name}"]
                            for i in range(1, MAX_COC + 1)
                            if f"Coc{i}_{base_name}" in vol2_df.columns
                            and pd.notna(vol2_df.loc[idx, f"Coc{i}_{base_name}"])]
                    for s, v in calc_stats(vals, use_stats, base_df, idx).items():
                        out[f"{base_name}_{s}"] = v
            agg_elem = build_agg_elem(base_df, raw_loading_df, idx)
            for stat in use_stats:
                out.update(calc_elem_stats(agg_elem, stat, mode, prefix=f"CocAgg_{stat}_"))
            write_coreshell_elem_desc(out, base_df.loc[idx], mode)
            records.append(out)

        df = pd.DataFrame(records, index=base_df.index).fillna(0.0)
        if apply_filter:
            df = filter_element_features(df)
        df_final = finalize_df(df, base_df, keep_cols)
        df_final = _append_pc_and_targets(df_final)
        df_final.columns = [
            re.sub(r'^\d{3}_WF_(Coc\d+_loading_(micromol|method))$', r'\1', col)
            for col in df_final.columns]
        return df_final

    # ==================================================================
    # vol4: WFランキング + 面平均 + 交差項 + coreshell交差項
    # ==================================================================
    elif vol_desc == '4':
        MAX_COC = 3
        FACE_STATS = ("mean", "max", "min")
        records = []
        for idx, row in base_df.iterrows():
            out = {}
            slots = build_coc_slots(row, MAX_COC, SUF, BASE, CORE_SET)
            slot_raw_loadings = match_slot_raw_loadings(slots, row, raw_loading_df, idx)
            formula_to_raw     = {s["formula"]: raw_str for s, raw_str in zip(slots, slot_raw_loadings)}
            formula_to_loading = {s["formula"]: s["loading_micromol"] for s in slots}
            cocats = [s["formula"] for s in slots]
            cocats = (cocats * MAX_COC)[:MAX_COC] if cocats else ["None"] * MAX_COC
            wf_ranked = sorted(
                [(f, get_face_avg_wf(f, formula_to_raw.get(f, 1.0), hkl_list)) for f in cocats],
                key=lambda x: -x[1])
            phys_keys_per_slot = {}
            for rank, (f, _wf) in enumerate(wf_ranked[:MAX_COC], 1):
                raw_str   = formula_to_raw.get(f, 1.0)
                loading_m = formula_to_loading.get(f, 0.0)
                before    = set(out.keys())
                write_face_avg_phys_desc(out, f"WF{rank}", f, raw_str, hkl_list,
                                         write_all_adsorbates=True, write_cross=True,
                                         loading_micromol=loading_m, face_stats=FACE_STATS)
                phys_keys_per_slot[rank] = [k for k in out if k not in before]
            if dos_df_present:
                for i, s in enumerate(slots, 1):
                    write_dos_desc(out, f"Coc{i}", s["formula"], dos_slot_lookup, dos_cols)
            for i, (s, raw_str) in enumerate(zip(slots, slot_raw_loadings), 1):
                write_slot_elem_desc(out, f"[Coc{i}]", s["formula"], mode, raw_loading_str=raw_str)
            write_coreshell_elem_desc(out, row, mode)
            all_phys_keys = [k for keys in phys_keys_per_slot.values() for k in keys]
            write_coreshell_phys_cross_desc(out, row, mode, other_desc_keys=all_phys_keys)
            records.append(out)

        df = pd.DataFrame(records, index=base_df.index)
        if apply_filter:
            df = filter_element_features(df)
        df_final = finalize_df(df, base_df, keep_cols)
        df_final = _append_pc_and_targets(df_final)
        return df_final

    # ==================================================================
    # vol5: 直接スロット + 面集約 + 交差項 + coreshell交差項
    # ==================================================================
    elif vol_desc == '5':
        MAX_COC = 4
        FACE_STATS = ("mean", "max", "min")
        records, el_rows = [], []
        for idx, row in base_df.iterrows():
            out, el_out = {}, {}
            slots = build_coc_slots(row, MAX_COC, SUF, BASE, CORE_SET)
            slot_raw_loadings = match_slot_raw_loadings(slots, row, raw_loading_df, idx)
            phys_keys_per_slot = {}
            for i, (s, raw_str) in enumerate(zip(slots, slot_raw_loadings), 1):
                before = set(out.keys())
                if s["core_only"]:
                    write_face_avg_phys_desc(out, f"Coc{i}", "None", raw_str, hkl_list,
                                             write_all_adsorbates=False, write_cross=True,
                                             loading_micromol=0.0, face_stats=FACE_STATS)
                else:
                    write_face_avg_phys_desc(out, f"Coc{i}", s["formula"], raw_str, hkl_list,
                                             write_all_adsorbates=False, write_cross=True,
                                             loading_micromol=s["loading_micromol"], face_stats=FACE_STATS)
                phys_keys_per_slot[i] = [k for k in out if k not in before]
            if dos_df_present:
                for i, s in enumerate(slots, 1):
                    write_dos_desc(out, f"Coc{i}", s["formula"], dos_slot_lookup, dos_cols)
            for i, (s, raw_str) in enumerate(zip(slots, slot_raw_loadings), 1):
                write_slot_elem_desc(el_out, f"[Coc{i}]", s["formula"], mode, raw_loading_str=raw_str)
            write_coreshell_elem_desc(el_out, row, mode)
            all_phys_keys = [k for keys in phys_keys_per_slot.values() for k in keys]
            write_coreshell_phys_cross_desc(out, row, mode, other_desc_keys=all_phys_keys)
            records.append(out)
            el_rows.append(el_out)

        df    = pd.DataFrame(records, index=base_df.index)
        el_df = pd.DataFrame(el_rows, index=base_df.index).fillna(0.0)
        if apply_filter:
            el_df = el_df.loc[:, el_df.std() != 0]
            el_df = remove_low_variability_features(el_df, 0.95)
            el_df = remove_highly_correlated_featuresX_new(el_df, 0.99)
        df_final = finalize_df(pd.concat([df, el_df], axis=1), base_df, keep_cols)
        df_final = _append_pc_and_targets(df_final)
        return df_final

    # ==================================================================
    # vol6: 面記述子の統計的集約 + 交差項 + coreshell
    # ==================================================================
    elif vol_desc == '6':
        MAX_COC = 4
        FACE_STATS = ("mean", "max", "min")
        records = []
        for idx, row in base_df.iterrows():
            out = {}
            slots = build_coc_slots(row, MAX_COC, SUF, BASE, CORE_SET)
            slot_raw_loadings = match_slot_raw_loadings(slots, row, raw_loading_df, idx)
            slot_phys  = {stat: [] for stat in FACE_STATS}
            slot_cross = {stat: [] for stat in FACE_STATS}
            for s, raw_str in zip(slots, slot_raw_loadings):
                combined = {}
                write_face_avg_phys_desc(combined, "x", s["formula"], raw_str, hkl_list,
                                         write_all_adsorbates=False, write_cross=True,
                                         loading_micromol=s["loading_micromol"], face_stats=FACE_STATS)
                for stat in FACE_STATS:
                    suf = f"_{stat}"
                    phys  = {k: v for k, v in combined.items()
                             if k.endswith(suf) and not k.endswith(f"{suf}_x_loading")}
                    cross = {k: v for k, v in combined.items() if k.endswith(f"{suf}_x_loading")}
                    slot_phys[stat].append(phys)
                    slot_cross[stat].append(cross)
            agg_phys_keys = []
            for stat in FACE_STATS:
                if slot_phys[stat]:
                    for key in slot_phys[stat][0].keys():
                        vals = [d[key] for d in slot_phys[stat] if key in d and pd.notna(d[key])]
                        col_name = key[2:]
                        for s, v in calc_stats(vals, use_stats, base_df, idx).items():
                            col = f"CocAgg_{s}_{col_name}"
                            out[col] = v
                            agg_phys_keys.append(col)
                if slot_cross[stat]:
                    for key in slot_cross[stat][0].keys():
                        vals = [d[key] for d in slot_cross[stat] if key in d and pd.notna(d[key])]
                        col_name = key[2:]
                        for s, v in calc_stats(vals, use_stats, base_df, idx).items():
                            out[f"CocAgg_{s}_{col_name}"] = v
            if dos_df_present:
                slot_dos = []
                for s in slots:
                    d = {}
                    write_dos_desc(d, "x", s["formula"], dos_slot_lookup, dos_cols)
                    slot_dos.append(d)
                if slot_dos:
                    for key in slot_dos[0].keys():
                        vals = [d[key] for d in slot_dos if key in d and pd.notna(d[key])]
                        base_name = key.replace("x_", "", 1)
                        for s, v in calc_stats(vals, use_stats, base_df, idx).items():
                            out[f"{base_name}_{s}"] = v
            agg_elem = build_agg_elem(base_df, raw_loading_df, idx)
            for stat in use_stats:
                out.update(calc_elem_stats(agg_elem, stat, mode, prefix=f"CocAgg_{stat}_"))
            write_coreshell_elem_desc(out, row, mode)
            write_coreshell_phys_cross_desc(out, row, mode, other_desc_keys=list(set(agg_phys_keys)))
            records.append(out)

        df = pd.DataFrame(records, index=base_df.index).fillna(0.0)
        if apply_filter:
            df = filter_element_features(df)
        df_final = finalize_df(df, base_df, keep_cols)
        df_final = _append_pc_and_targets(df_final)
        return df_final

    # ==================================================================
    # vol7: vol4 + スロット間交差項/差分（WFランキング）
    # ==================================================================
    elif vol_desc == '7':
        MAX_COC = 3
        FACE_STATS = ("mean", "max", "min")
        records = []
        for idx, row in base_df.iterrows():
            out = {}
            slots = build_coc_slots(row, MAX_COC, SUF, BASE, CORE_SET)
            slot_raw_loadings = match_slot_raw_loadings(slots, row, raw_loading_df, idx)
            formula_to_raw     = {s["formula"]: raw_str for s, raw_str in zip(slots, slot_raw_loadings)}
            formula_to_loading = {s["formula"]: s["loading_micromol"] for s in slots}
            cocats = [s["formula"] for s in slots]
            cocats = (cocats * MAX_COC)[:MAX_COC] if cocats else ["None"] * MAX_COC
            wf_ranked = sorted(
                [(f, get_face_avg_wf(f, formula_to_raw.get(f, 1.0), hkl_list)) for f in cocats],
                key=lambda x: -x[1])
            slot_prefixes = []
            phys_keys_per_slot = {}
            for rank, (f, _wf) in enumerate(wf_ranked[:MAX_COC], 1):
                raw_str   = formula_to_raw.get(f, 1.0)
                loading_m = formula_to_loading.get(f, 0.0)
                pfx = f"WF{rank}"
                slot_prefixes.append(pfx)
                before = set(out.keys())
                write_face_avg_phys_desc(out, pfx, f, raw_str, hkl_list,
                                         write_all_adsorbates=True, write_cross=True,
                                         loading_micromol=loading_m, face_stats=FACE_STATS)
                phys_keys_per_slot[rank] = [k for k in out if k not in before]
            write_inter_slot_cross_diff(out, list(itertools.combinations(slot_prefixes, 2)))
            if dos_df_present:
                for i, s in enumerate(slots, 1):
                    write_dos_desc(out, f"Coc{i}", s["formula"], dos_slot_lookup, dos_cols)
            for i, (s, raw_str) in enumerate(zip(slots, slot_raw_loadings), 1):
                write_slot_elem_desc(out, f"[Coc{i}]", s["formula"], mode, raw_loading_str=raw_str)
            write_coreshell_elem_desc(out, row, mode)
            all_phys_keys = [k for keys in phys_keys_per_slot.values() for k in keys]
            write_coreshell_phys_cross_desc(out, row, mode, other_desc_keys=all_phys_keys)
            records.append(out)

        df = pd.DataFrame(records, index=base_df.index)
        if apply_filter:
            df = filter_element_features(df)
        df_final = finalize_df(df, base_df, keep_cols)
        df_final = _append_pc_and_targets(df_final)
        return df_final

    # ==================================================================
    # vol8: vol5 + スロット間交差項/差分（直接スロット）
    # ==================================================================
    elif vol_desc == '8':
        MAX_COC = 4
        FACE_STATS = ("mean", "max", "min")
        records, el_rows = [], []
        for idx, row in base_df.iterrows():
            out, el_out = {}, {}
            slots = build_coc_slots(row, MAX_COC, SUF, BASE, CORE_SET)
            slot_raw_loadings = match_slot_raw_loadings(slots, row, raw_loading_df, idx)
            slot_prefixes = []
            phys_keys_per_slot = {}
            for i, (s, raw_str) in enumerate(zip(slots, slot_raw_loadings), 1):
                pfx = f"Coc{i}"
                slot_prefixes.append(pfx)
                before = set(out.keys())
                if s["core_only"]:
                    write_face_avg_phys_desc(out, pfx, "None", raw_str, hkl_list,
                                             write_all_adsorbates=False, write_cross=True,
                                             loading_micromol=0.0, face_stats=FACE_STATS)
                else:
                    write_face_avg_phys_desc(out, pfx, s["formula"], raw_str, hkl_list,
                                             write_all_adsorbates=False, write_cross=True,
                                             loading_micromol=s["loading_micromol"], face_stats=FACE_STATS)
                phys_keys_per_slot[i] = [k for k in out if k not in before]
            write_inter_slot_cross_diff(out, list(itertools.combinations(slot_prefixes, 2)))
            if dos_df_present:
                for i, s in enumerate(slots, 1):
                    write_dos_desc(out, f"Coc{i}", s["formula"], dos_slot_lookup, dos_cols)
            for i, (s, raw_str) in enumerate(zip(slots, slot_raw_loadings), 1):
                write_slot_elem_desc(el_out, f"[Coc{i}]", s["formula"], mode, raw_loading_str=raw_str)
            write_coreshell_elem_desc(el_out, row, mode)
            all_phys_keys = [k for keys in phys_keys_per_slot.values() for k in keys]
            write_coreshell_phys_cross_desc(out, row, mode, other_desc_keys=all_phys_keys)
            records.append(out)
            el_rows.append(el_out)

        df    = pd.DataFrame(records, index=base_df.index)
        el_df = pd.DataFrame(el_rows, index=base_df.index).fillna(0.0)
        if apply_filter:
            el_df = el_df.loc[:, el_df.std() != 0]
            el_df = remove_low_variability_features(el_df, 0.95)
            el_df = remove_highly_correlated_featuresX_new(el_df, 0.99)
        df_final = finalize_df(pd.concat([df, el_df], axis=1), base_df, keep_cols)
        df_final = _append_pc_and_targets(df_final)
        return df_final

    # ==================================================================
    # vol9: vol6 + CocAgg（統計集約）上でのスロット間交差項/差分
    # ==================================================================
    elif vol_desc == '9':
        MAX_COC = 4
        FACE_STATS = ("mean", "max", "min")
        records = []
        for idx, row in base_df.iterrows():
            out = {}
            slots = build_coc_slots(row, MAX_COC, SUF, BASE, CORE_SET)
            slot_raw_loadings = match_slot_raw_loadings(slots, row, raw_loading_df, idx)
            slot_phys  = {stat: [] for stat in FACE_STATS}
            slot_cross = {stat: [] for stat in FACE_STATS}
            for s, raw_str in zip(slots, slot_raw_loadings):
                combined = {}
                write_face_avg_phys_desc(combined, "x", s["formula"], raw_str, hkl_list,
                                         write_all_adsorbates=False, write_cross=True,
                                         loading_micromol=s["loading_micromol"], face_stats=FACE_STATS)
                for stat in FACE_STATS:
                    suf = f"_{stat}"
                    phys  = {k: v for k, v in combined.items()
                             if k.endswith(suf) and not k.endswith(f"{suf}_x_loading")}
                    cross = {k: v for k, v in combined.items() if k.endswith(f"{suf}_x_loading")}
                    slot_phys[stat].append(phys)
                    slot_cross[stat].append(cross)
            agg_phys_keys = []
            for stat in FACE_STATS:
                if slot_phys[stat]:
                    for key in slot_phys[stat][0].keys():
                        vals = [d[key] for d in slot_phys[stat] if key in d and pd.notna(d[key])]
                        col_name = key[2:]
                        for s, v in calc_stats(vals, use_stats, base_df, idx).items():
                            col = f"CocAgg_{s}_{col_name}"
                            out[col] = v
                            agg_phys_keys.append(col)
                if slot_cross[stat]:
                    for key in slot_cross[stat][0].keys():
                        vals = [d[key] for d in slot_cross[stat] if key in d and pd.notna(d[key])]
                        col_name = key[2:]
                        for s, v in calc_stats(vals, use_stats, base_df, idx).items():
                            out[f"CocAgg_{s}_{col_name}"] = v
            for stat_i, stat_j in itertools.combinations(use_stats, 2):
                write_inter_slot_cross_diff(out, [(f"CocAgg_{stat_i}", f"CocAgg_{stat_j}")])
            if dos_df_present:
                slot_dos = []
                for s in slots:
                    d = {}
                    write_dos_desc(d, "x", s["formula"], dos_slot_lookup, dos_cols)
                    slot_dos.append(d)
                if slot_dos:
                    for key in slot_dos[0].keys():
                        vals = [d[key] for d in slot_dos if key in d and pd.notna(d[key])]
                        base_name = key.replace("x_", "", 1)
                        for s, v in calc_stats(vals, use_stats, base_df, idx).items():
                            out[f"{base_name}_{s}"] = v
            agg_elem = build_agg_elem(base_df, raw_loading_df, idx)
            for stat in use_stats:
                out.update(calc_elem_stats(agg_elem, stat, mode, prefix=f"CocAgg_{stat}_"))
            write_coreshell_elem_desc(out, row, mode)
            write_coreshell_phys_cross_desc(out, row, mode, other_desc_keys=list(set(agg_phys_keys)))
            records.append(out)

        df = pd.DataFrame(records, index=base_df.index).fillna(0.0)
        if apply_filter:
            df = filter_element_features(df)
        df_final = finalize_df(df, base_df, keep_cols)
        df_final = _append_pc_and_targets(df_final)
        return df_final

    # ==================================================================
    # vol10: 最も活性なスロット（MAS）+ OER最小面記述子
    # ==================================================================
    elif vol_desc == '10':
        MAX_COC = 4
        records, el_rows = [], []
        for idx, row in base_df.iterrows():
            out, el_out = {}, {}
            slots = build_coc_slots(row, MAX_COC, SUF, BASE, CORE_SET)
            slot_raw_loadings = match_slot_raw_loadings(slots, row, raw_loading_df, idx)

            mas_idx, mas_loading = 0, -1.0
            for si, s in enumerate(slots):
                if not s["core_only"] and s["loading_micromol"] > mas_loading:
                    mas_loading = s["loading_micromol"]
                    mas_idx = si
            mas_slot = slots[mas_idx]
            mas_raw  = slot_raw_loadings[mas_idx]
            phys_keys = set(out.keys())
            write_mas_phys_desc(out, prefix="MAS", formula=mas_slot["formula"],
                                raw_loading_str=mas_raw, loading_micromol=mas_slot["loading_micromol"],
                                hkl_list=hkl_list, write_cross=True)
            phys_keys = set(out.keys()) - phys_keys
            sub_loading = sum(s["loading_micromol"] for si, s in enumerate(slots)
                              if si != mas_idx and not s["core_only"])
            sub_n = sum(1 for si, s in enumerate(slots)
                        if si != mas_idx and not s["core_only"] and s["loading_micromol"] > 0)
            out["sub_total_loading"] = sub_loading
            out["sub_n_slots"]       = float(sub_n)
            if dos_df_present:
                for i, s in enumerate(slots, 1):
                    write_dos_desc(out, f"Coc{i}", s["formula"], dos_slot_lookup, dos_cols)
            for i, (s, raw_str) in enumerate(zip(slots, slot_raw_loadings), 1):
                write_slot_elem_desc(el_out, f"[Coc{i}]", s["formula"], mode, raw_loading_str=raw_str)
            write_coreshell_elem_desc(el_out, row, mode)
            write_coreshell_phys_cross_desc(out, row, mode, other_desc_keys=list(phys_keys))
            records.append(out)
            el_rows.append(el_out)

        df    = pd.DataFrame(records, index=base_df.index)
        el_df = pd.DataFrame(el_rows, index=base_df.index).fillna(0.0)
        if apply_filter:
            el_df = el_df.loc[:, el_df.std() != 0]
            el_df = remove_low_variability_features(el_df, 0.95)
            el_df = remove_highly_correlated_featuresX_new(el_df, 0.99)
        df_final = finalize_df(pd.concat([df, el_df], axis=1), base_df, keep_cols)
        df_final = _append_pc_and_targets(df_final)
        return df_final

    else:
        raise ValueError(f"Unknown vol_desc: {vol_desc}")
