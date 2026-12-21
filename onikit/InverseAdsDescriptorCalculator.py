# -*- coding: utf-8 -*-
"""
InverseAdsDescriptorCalculator.py  ―  吸着エネルギー記述子の逆解析用ジェネレータ

目的
----
NSGA-II（onikit.CocatalystNSGAII）が生成した「まだ実験していない候補条件」に対して、
1_Descriptor_Calculate/01_吸着エネルギー記述子構築.py が学習データに対して作るのと
**完全に同一のルール**で記述子を組み立てる。

旧 onikit/InverseDescriptorCalculator.py との関係
------------------------------------------------
旧モジュールは旧記述子スキーム（hkl面ごとのEads・WF・CD・DOS・VAE圧縮・
XenonPy/Matminer元素記述子）専用であり、本プロジェクトの吸着エネルギー記述子
（desc_vol{1-6}_maceuma）には一切使えない。そのため旧モジュールは削除し、
本モジュールで置き換えている。

対応する記述子パターン
--------------------
  desc_vol1_maceuma / desc_vol2_maceuma / desc_vol3_maceuma / desc_vol4_maceuma /
  desc_vol5_maceuma / desc_vol6_maceuma（2026-11-01 追加。vol5: vol4 + CO2 還元と水素生成の競合を表す
  差分記述子、vol6: vol5 の 2 つの面を等量の重みで平均。定義は順計算のdocstring参照）
（吸着エネルギーは MACE+UMA。旧版の uma / umagpaw は 2026-10-21 に廃止）
および、それらを接頭辞に持つGA選択済みパターン
  例: desc_vol3_maceuma_GAlight_GP_5_O2_rate_normal
      -> 先頭の "desc_vol3_maceuma" を見て vol=3, source="maceuma" と解釈する。
      （GA選択によるカラムの絞り込みは CocatalystNSGAII 側の
        _filter_ga_cols / _align_to_train が担当するため、本モジュールは
        常にフルの記述子テーブルを返す。）

入力DataFrameに必要なカラム
--------------------------
学習データ（CocatalystMolConverterで変換したmol_df）と、NSGA-IIの
CocatalystIndividual.to_row_dict() の出力の**両方**が満たす形式:

  photocatalyst
  {1st,2nd,3rd,4th} cocatalyst
  {1st,2nd,3rd,4th} method
  {1st,2nd,3rd,4th} cocatalyst loading [micromol]
    - 同時担持（"Ag-CoOx" のような "-" 区切り）のスロットは "mic1+mic2" の
      文字列で与えられる。これは順計算側の raw_loading_df と同じ形式であり、
      成分ごとの重み付き平均に使われる。
  KEEP_COLS（実験条件カラム。既定値は順計算と同一の6列。pH 条件は区分の文字列で与え、
             本モジュールが ph_encoding.json の設定で Au LPR flag + 代表値に変換する。
             DeltaT が無ければ LPR の有無から決める）

【重要】順計算との同一性について
------------------------------
本モジュールの記述子計算ロジック（スロット分解・Cr を含む助触媒の Cr 修飾表面への
対応（2026-10-21）・面(f001/f110)ごとの変数化・同時担持成分の重み付き平均・
未担持/Cr のみのスロットへの光触媒本体表面値のフォールバック
（2026-09-23修正、詳細は順計算側のdocstring参照）・CoreShell電気陰性度・
vol1〜vol6の組み立て・4統計量による系全体集約）は、
01_吸着エネルギー記述子構築.py の実装を移植したものである。
両者がずれると逆解析の予測がそのまま壊れるため、
3_Inverse_Analysis_NSGAII/01_NSGAII逆解析.py の冒頭で、学習データに対する
再生成結果が dataset/desc_vol{n}_{src}.csv と一致するかを毎回検証している
（verify_against_forward()）。順計算側を変更した場合は本モジュールも必ず
合わせて修正すること。

pattern <-> photocatalyst の対応付け
------------------------------------
PATTERN_MAP は 01_吸着エネルギー記述子構築.py と同一（NaTaO3:Ir,Ba -> Ir_2Ba_2K、
NaTaO3:Ir,La -> Ir_La_Rb）。変更する場合は順計算側と本モジュールの**両方**を修正すること。

@author: Issa Onishi
"""

import os
import re

import numpy as np
import pandas as pd

from onikit.DescriptorCalculator import ElementDescriptorCalculator


# ============================================================
# 定数（01_吸着エネルギー記述子構築.py と同一）
# ============================================================
MAX_COC = 4
SUF = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}

# Cr の成分（それ自体は吸着エネルギーの重み付き平均に含めない）
CORE_SET = {"Cr", "CrOx", "Cr2O3"}

# CrOxは化学式として不正なため、実在の化学式に展開する
CORE_SET_ALIAS_MAP = {"CrOx": ["Cr2O3", "CrO3"]}

# Cr で修飾した表面を計算した M と、Cr 成分 -> 段階的担持の表面名の接頭辞
CR_METALS = {"Rh", "Au", "Ag"}
CR_STEPWISE_PREFIX = {"CrOx": "CrOx", "Cr2O3": "Cr2O3"}   # -> "{prefix}-on-{M}"
# 同時担持の表面名: "{M}-on-Cr2O3"

# 吸着エネルギーCSVに含まれる吸着質（CO2RR/HER/OERの3反応にまたがる7種）
ADSORBATES = ["CO2", "COOH", "CO", "H", "OH", "O", "OOH"]

# 実験条件変数（順計算のKEEP_COLSと同一）
KEEP_COLS = [
    "Solution conditions at PD1",
    "Solution conditions at PD2",
    "DeltaT during LPR [K]",
    "pH conditions at LPR(Au)",
    "timing for Starting Cr Support [h]",
    "separation and recovery method",
]

# 入力DataFrameに "DeltaT during LPR [K]" が無いとき（NSGA-II の候補など）の値。
# 実験データでは LPR を含む条件で 35 K（1件のみ 55 K）、含まない条件で 0 K なので、
# LPR を含めば DELTA_T_LPR、含まなければ 0 とする。
DELTA_T_COLUMN = "DeltaT during LPR [K]"
DELTA_T_LPR = 35

TARGET_COLS = ["O2 rate", "CO selectivity"]

# 光触媒 photocatalyst 列 <-> 吸着エネルギーCSVのスラブ名の base 対応（順計算と同一）
PATTERN_MAP = {
    "NaTaO3:Ir,Ba": "Ir_2Ba_2K",
    "NaTaO3:Ir,La": "Ir_La_Rb",
}

DESCRIPTOR_SOURCES = ["maceuma"]
DESCRIPTOR_VOLS = [1, 2, 3, 4, 5, 6]

# "desc_vol{n}_{src}" を先頭に持つパターン名から (vol, source) を取り出す正規表現。
# GA選択済みパターン（末尾に _GA... が付く）にもマッチする。
_PATTERN_RE = re.compile(r"^desc_vol([1-6])_(maceuma)(?:_.*)?$")

# スラブ名 "{base}_f{hkl}_s{番号}" から base と facet を取り出す正規表現（順計算と同一）
_SLAB_RE = re.compile(r"^(?P<base>.+)_(?P<facet>f\d+)_s\d+$")


# ============================================================
# 小さなユーティリティ（01_吸着エネルギー記述子構築.py と同一の挙動）
# ============================================================
def norm_token(s):
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return "None"
    if s is not None and pd.isna(s):
        return "None"
    s = str(s).strip().replace(" ", "")
    if s.lower() in ["", "none", "nan", "0"]:
        return "None"
    if s.lower() == "coox":
        return "CoOx"
    if s.lower() == "mnox":
        return "MnOx"
    if s.lower() == "irox":
        return "IrOx"
    if s.lower() == "crox":
        return "CrOx"
    return s


def is_simultaneous(formula):
    return "-" in str(formula)


def split_simultaneous_formula(formula):
    return str(formula).split("-")


def parse_component_weights(raw_loading_str):
    """"n+m"形式の担持量文字列をfloatの重みリストにパースする。"""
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


def sum_loading_str(raw_loading_str):
    """"n+m"形式または単一数値の担持量文字列を合計値[micromol]に変換する。
    順計算側の base_df[col] への合算処理と同一。"""
    s = raw_loading_str
    if isinstance(s, str) and "+" in s:
        try:
            return float(sum(float(v) for v in s.split("+") if v.strip()))
        except ValueError:
            return 0.0
    val = pd.to_numeric(s, errors="coerce")
    return 0.0 if pd.isna(val) else float(val)


def weighted_avg_scalar(values, weights):
    """欠測(None/NaN)を除いた担持量重み付き平均。有効値が無ければ0.0。"""
    pairs = [
        (v, w) for v, w in zip(values, weights)
        if v is not None and not (isinstance(v, float) and np.isnan(v))
    ]
    if not pairs:
        return 0.0
    total_w = sum(w for _, w in pairs)
    if total_w == 0.0:
        return 0.0
    return sum(v * w for v, w in pairs) / total_w


def weighted_stats(values, weights):
    """vol3・vol4のスロット横断集約で使う4統計量（加重平均・加重分散・最大・最小）。
    幾何平均・調和平均は吸着エネルギーが負値を取りうるため対象外（順計算と同一）。"""
    pairs = [
        (v, w) for v, w in zip(values, weights)
        if v is not None and not (isinstance(v, float) and np.isnan(v))
    ]
    if not pairs:
        return {"WA": 0.0, "WV": 0.0, "max": 0.0, "min": 0.0}

    vals = [v for v, _ in pairs]
    total_w = sum(w for _, w in pairs)
    if total_w > 0:
        wa = sum(v * w for v, w in pairs) / total_w
        wv = sum(w * (v - wa) ** 2 for v, w in pairs) / total_w
    else:
        wa = sum(vals) / len(vals)
        wv = sum((v - wa) ** 2 for v in vals) / len(vals)
    return {"WA": wa, "WV": wv, "max": max(vals), "min": min(vals)}


def safe_name(name):
    return re.sub(r"[^\w]", "_", str(name))


def split_slash(s, keys):
    """スラッシュ区切りの文字列を、個々のスロット値（逆順）に分割する。
    01_吸着エネルギー記述子構築.py の同名関数と同一。"""
    vals = s.split("/")[::-1] if s not in [None, "", "None"] else []
    return pd.Series(vals + [None] * (MAX_COC - len(vals)), index=keys)


def prepare_base_dataframes(raw_csv: str) -> tuple:
    """
    cocatalyst_v5.csv を読み込み、(raw_df, mol_df) を返す。

    01_吸着エネルギー記述子構築.py のステップ1と同一の前処理:
      cocatalyst / loading method のスラッシュ区切りをCoc1〜Coc4に逆順分割し、
      CocatalystMolConverter で担持量を wt% -> micromol に変換する。

    raw_df : 生のCSV（NSGAIIOptimizerのbase_df用。wt%カラムと目的変数を持つ）
    mol_df : mol変換済み（記述子生成用。[micromol]カラムを持つ）

    ※ CocatalystMolConverter は "Catalyst amount [g]" 列が無い場合、
       全行 0.1 g を仮定して換算する（順計算と同じ挙動）。
    """
    from onikit.DescriptorCalculator import CocatalystMolConverter

    raw_df = pd.read_csv(raw_csv, index_col=0, na_values=[], keep_default_na=False)

    cocat_raw = (raw_df["cocatalyst"].copy() if "cocatalyst" in raw_df.columns
                 else pd.Series([None] * len(raw_df), index=raw_df.index))
    method_raw = (raw_df["loading method"].copy() if "loading method" in raw_df.columns
                  else pd.Series([None] * len(raw_df), index=raw_df.index))

    suffixes = [SUF[i] for i in range(1, MAX_COC + 1)]
    cocat_split = cocat_raw.apply(split_slash, keys=[f"{s} cocatalyst" for s in suffixes])
    method_split = method_raw.apply(split_slash, keys=[f"{s} method" for s in suffixes])

    processed_df = raw_df.drop(columns=["cocatalyst", "loading method"], errors="ignore")
    processed_df = pd.concat([cocat_split, method_split, processed_df], axis=1)
    processed_df = processed_df.where(pd.notnull(processed_df), None).fillna("None")

    mol_df = CocatalystMolConverter(processed_df).convert()
    return raw_df, mol_df


def parse_descriptor_pattern(pattern: str) -> tuple:
    """記述子パターン名から (vol, source) を取り出す。

    "desc_vol3_maceuma"                                -> (3, "maceuma")
    "desc_vol3_maceuma_GAlight_GP_5_O2_rate_normal"    -> (3, "maceuma")
    """
    m = _PATTERN_RE.match(str(pattern))
    if not m:
        raise ValueError(
            f"[InverseAdsDescriptorCalculator] 未対応の記述子パターンです: {pattern!r}\n"
            f"  'desc_vol{{1-6}}_maceuma' で始まる名前である必要があります。"
        )
    return int(m.group(1)), m.group(2)


# ============================================================
# 記述子ジェネレータ
# ============================================================
class AdsDescriptorGenerator:
    """
    吸着エネルギー記述子（desc_vol1〜vol6 × maceuma）を、
    任意の実験条件DataFrameに対して生成する。

    CocatalystNSGAII.NSGAIIOptimizer が要求する dispatcher インタフェース
    （generate(pattern, df, apply_filter) -> pd.DataFrame）を満たす。

    Parameters
    ----------
    base_df_mol : pd.DataFrame
        学習データ（CocatalystMolConverterで変換済み）。
        vol3〜vol6の has_loading_method_{method} カラムを学習データと
        完全に一致させるため、担持法の一覧をここから決定する。
    ads_csv : str
        cocatalyst_descriptors_mace_uma.csv（0_Calc_Eads_MACE_UMA の
        04_build_descriptor_csv.py の出力。順計算の ADS_CSV と同じファイル）のパス。
    element_data_xenonpy : str
        CoreShell電気陰性度の計算に使うXenonPy元素記述子CSVのパス。
    keep_cols : list
        記述子テーブルの末尾に付加する実験条件カラム（既定は順計算と同一）。
    pattern_map : dict
        photocatalyst -> スラブ名の base 対応。
    """

    def __init__(
        self,
        base_df_mol: pd.DataFrame,
        ads_csv: str,
        element_data_xenonpy: str,
        ph_encoding_json: str,
        keep_cols: list = None,
        pattern_map: dict = None,
        verbose: bool = True,
    ):
        self.keep_cols = list(KEEP_COLS if keep_cols is None else keep_cols)

        # ---- pH 条件の数値化の設定（順計算 01_吸着エネルギー記述子構築.py が書き出したもの） ----
        import json
        with open(ph_encoding_json, encoding="utf-8") as f:
            self.ph_encoding = json.load(f)
        self.pattern_map = dict(PATTERN_MAP if pattern_map is None else pattern_map)
        self.verbose = verbose

        # ---- 担持法の一覧（vol3〜vol6のhas_loading_method_*カラム用） ----
        method_cols_all = [f"{SUF[i]} method" for i in range(1, MAX_COC + 1)]
        missing_method_cols = [c for c in method_cols_all if c not in base_df_mol.columns]
        if missing_method_cols:
            raise ValueError(
                f"[AdsDescriptorGenerator] base_df_mol に担持法カラムがありません: "
                f"{missing_method_cols}"
            )
        self.all_loading_methods = sorted(
            v for v in pd.unique(base_df_mol[method_cols_all].values.ravel())
            if v not in (None, "None", "")
        )

        # ---- CoreShell（CrOx/Cr2O3）の重み付き平均電気陰性度を事前計算 ----
        calc_xeno = ElementDescriptorCalculator(
            pd.read_csv(element_data_xenonpy, index_col=0), normalize=False
        )

        def _combined_elem_dict(formula):
            aliases = CORE_SET_ALIAS_MAP.get(formula, [formula])
            combined = {}
            for fa in aliases:
                for el, w in calc_xeno.parse_formula(fa).items():
                    combined[el] = combined.get(el, 0.0) + w / len(aliases)
            return combined

        self.core_shell_en = {}
        for f in CORE_SET:
            en = calc_xeno.weighted_average(_combined_elem_dict(f)).get("electron_negativity")
            self.core_shell_en[f] = float(en) if en is not None and pd.notna(en) else 0.0

        # ---- MACE+UMA 吸着エネルギーのルックアップ（順計算のステップ2と同一） ----
        ads_df = pd.read_csv(ads_csv, na_values=[], keep_default_na=False)
        lookup = {}
        for _, r in ads_df.iterrows():
            m = _SLAB_RE.match(str(r["slab"]))
            if not m:
                if self.verbose:
                    print(f"  [WARN] スラブ名 {r['slab']} から base / facet を読めないため使いません。")
                continue
            base, facet = m.group("base"), m.group("facet")
            coc = norm_token(r["cocatalyst"])
            for ads in ADSORBATES:
                v = pd.to_numeric(r.get(f"E_{ads}", ""), errors="coerce")
                if pd.isna(v):
                    continue
                key = (base, facet, coc, ads)
                if key in lookup:
                    raise ValueError(f"[AdsDescriptorGenerator] {ads_csv} に {key} が複数あります。")
                lookup[key] = float(v)

        self.lookups = {"maceuma": lookup}
        # 変数化する面の一覧（順計算の FACETS と同一の決め方）
        self.facets = sorted({k[1] for k in lookup})

        # ---- 吸着エネルギーデータを持つ助触媒（表面名）の一覧（探索空間の検証用） ----
        self.available_cocatalysts = {
            src: sorted({k[2] for k in lk.keys()}) for src, lk in self.lookups.items()
        }

        # 記述子生成のたびに追記される「ルックアップに無かった組み合わせ」
        self.missing_components = set()

        self.assemblers = {
            1: self._assemble_vol1_row,
            2: self._assemble_vol2_row,
            3: self._assemble_vol3_row,
            4: self._assemble_vol4_row,
            5: self._assemble_vol5_row,
            6: self._assemble_vol6_row,
        }

        if self.verbose:
            print(f"[AdsDescriptorGenerator] 初期化完了")
            print(f"  ALL_LOADING_METHODS = {self.all_loading_methods}")
            print(f"  CoreShell electron_negativity = "
                  f"{ {k: round(v, 4) for k, v in self.core_shell_en.items()} }")
            print(f"  MACE+UMA lookup keys: {len(lookup)}  FACETS = {self.facets}")

    # --------------------------------------------------------
    # 探索空間の検証
    # --------------------------------------------------------
    def check_cocatalyst_coverage(self, cocatalysts, source: str = "maceuma") -> dict:
        """
        NSGA-IIが生成しうる助触媒のうち、吸着エネルギーデータを持たないものを洗い出す。

        データを持たない助触媒が探索空間に含まれていると、その候補の吸着エネルギー
        記述子は0.0埋め（＝「データ無し」を意味するはずの値）のまま予測に回ってしまい、
        意味のない外挿になる。CORE_SET（Cr/CrOx/Cr2O3）はそれ自体の値を持たない
        （前に担持した M の Cr 修飾表面・CoreShell_ElectroNegativity で表現する）ため、
        欠落として扱わない。同時担持の M と Cr（"Ag-CrOx" など）は M-on-Cr2O3 の
        表面があるかで判定する。

        戻り値: {"covered": [...], "core_only": [...], "missing": [...]}
        """
        available = set(self.available_cocatalysts[source])
        covered, core_only, missing = [], [], []
        for raw in cocatalysts:
            token = norm_token(raw)
            if token == "None":
                continue
            comps = split_simultaneous_formula(token) if is_simultaneous(token) else [token]
            comps = [norm_token(c) for c in comps]
            non_core = [c for c in comps if c not in CORE_SET]
            if not non_core:
                core_only.append(token)
                continue
            has_cr = any(c in CR_STEPWISE_PREFIX for c in comps)
            names = [f"{c}-on-Cr2O3" if has_cr and c in CR_METALS else c for c in non_core]
            if all(n in available for n in names):
                covered.append(token)
            else:
                missing.append(token)
        return {
            "covered": sorted(set(covered)),
            "core_only": sorted(set(core_only)),
            "missing": sorted(set(missing)),
        }

    # --------------------------------------------------------
    # スロット分解・スロット単位の吸着エネルギー
    # --------------------------------------------------------
    @staticmethod
    def _build_slots(row: dict) -> list:
        """1行分のcocatalyst/method/loadingをCoc1..Coc4のスロットに分解する。"""
        slots = []
        for i in range(1, MAX_COC + 1):
            formula_raw = row.get(f"{SUF[i]} cocatalyst", "None")
            if formula_raw is None or (not isinstance(formula_raw, str) and pd.isna(formula_raw)):
                formula_raw = "None"
            formula_raw = "None" if formula_raw in ("", "None") else str(formula_raw)

            method = row.get(f"{SUF[i]} method", "None")
            if method is None or (not isinstance(method, str) and pd.isna(method)):
                method = "None"
            method = "None" if method in ("", "None") else str(method)

            raw_loading_str = row.get(f"{SUF[i]} cocatalyst loading [micromol]", 0.0)
            slots.append({
                "formula": formula_raw,
                "loading_micromol": sum_loading_str(raw_loading_str),
                "loading_method": method,
                "raw_loading_str": raw_loading_str,
            })
        return slots

    @staticmethod
    def _slot_components(slot: dict) -> tuple:
        """スロットの成分（norm_token 済み）と担持量の重み。未担持なら ([], [])。
        順計算側 slot_components() と同一。"""
        formula = slot["formula"]
        if formula == "None":
            return [], []
        comps = split_simultaneous_formula(formula) if is_simultaneous(formula) else [formula]
        comps = [norm_token(c) for c in comps]
        weights = parse_component_weights(slot["raw_loading_str"])
        if len(weights) != len(comps):
            weights = [1.0] * len(comps)
        return comps, weights

    def _resolve_cr_surfaces(self, slots: list) -> list:
        """Cr を含む助触媒を Cr 修飾表面に対応させる（順計算側 resolve_cr_surfaces() と同一）。
        戻り値: スロットごとの {成分の位置: 吸着エネルギーを引く表面名}。"""
        comps_all = [self._slot_components(s)[0] for s in slots]
        surface_of = [dict() for _ in slots]
        for k, comps in enumerate(comps_all):
            for c in comps:
                if c not in CR_STEPWISE_PREFIX:
                    continue
                earlier = [j for j in range(k)
                           if len(comps_all[j]) == 1 and comps_all[j][0] in CR_METALS]
                for j in earlier:
                    name = f"{CR_STEPWISE_PREFIX[c]}-on-{comps_all[j][0]}"
                    if 0 in surface_of[j] and surface_of[j][0] != name:
                        continue   # 先に担持した Cr の表面を使う（順計算と同一）
                    surface_of[j][0] = name
                if len(comps) > 1 and not earlier:
                    for p, m in enumerate(comps):
                        if m in CR_METALS:
                            surface_of[k][p] = f"{m}-on-Cr2O3"
        return surface_of

    def _bare_surface_eads(self, pattern, lookup: dict) -> dict:
        """光触媒本体表面（助触媒なし）の吸着エネルギーをlookupから取得する。
        未担持スロット・Cr のみのスロットの Coc{i}_{facet}_{adsorbate}_Eads に使う
        （順計算側 bare_surface_eads() と同一ロジック）。
        データが無ければ0.0（self.missing_componentsに記録）。
        """
        eads = {f: {ads: 0.0 for ads in ADSORBATES} for f in self.facets}
        if pattern is None:
            return eads
        for f in self.facets:
            for ads in ADSORBATES:
                v = lookup.get((pattern, f, "None", ads), None)
                if v is None:
                    self.missing_components.add((pattern, f, "None", ads))
                eads[f][ads] = v if v is not None else 0.0
        return eads

    def _compute_slot_eads(self, slot: dict, surface_of: dict, pattern, lookup: dict) -> tuple:
        """1スロット分の吸着エネルギー・CoreShell電気陰性度を計算する。
        戻り値: (eads_dict, coreshell_en, has_ads_data, has_coreshell_data)
        ※ 順計算側 compute_slot_eads() と同一（対応表用の表面名は返さない）。
          eads_dict は {facet: {adsorbate: 値}}。has_ads_dataは「実際に助触媒（Cr 以外）
          が担持されているか」を表し、vol3〜vol6の系全体集約はこれがTrueのスロット
          のみを対象とする（本体表面値はvol1/vol2にのみ反映）。
        """
        coreshell_en = 0.0
        has_ads_data = False
        has_coreshell_data = False

        comps, weights = self._slot_components(slot)
        if not comps:
            eads = self._bare_surface_eads(pattern, lookup)
            return eads, coreshell_en, has_ads_data, has_coreshell_data

        core_pairs = [(c, w) for c, w in zip(comps, weights) if c in CORE_SET]
        if core_pairs:
            coreshell_en = weighted_avg_scalar(
                [self.core_shell_en.get(c, 0.0) for c, _ in core_pairs],
                [w for _, w in core_pairs],
            )
            has_coreshell_data = True

        kept = [(surface_of.get(p, c), w) for p, (c, w) in enumerate(zip(comps, weights))
                if c not in CORE_SET]
        if not kept or pattern is None:
            eads = self._bare_surface_eads(pattern, lookup)
            return eads, coreshell_en, has_ads_data, has_coreshell_data

        kept_surfaces = [c for c, _ in kept]
        kept_weights = [w for _, w in kept]
        eads = {f: {ads: 0.0 for ads in ADSORBATES} for f in self.facets}
        for f in self.facets:
            for ads in ADSORBATES:
                vals = []
                for c in kept_surfaces:
                    v = lookup.get((pattern, f, c, ads), None)
                    if v is None:
                        self.missing_components.add((pattern, f, c, ads))
                    vals.append(v)
                eads[f][ads] = weighted_avg_scalar(vals, kept_weights)
        has_ads_data = True
        return eads, coreshell_en, has_ads_data, has_coreshell_data

    # --------------------------------------------------------
    # vol1〜vol6の組み立て（順計算と同一）
    # --------------------------------------------------------
    def _assemble_vol1_row(self, slot_results: list) -> dict:
        out = {}
        for i, sr in enumerate(slot_results, 1):
            out[f"Coc{i}_loading_micromol"] = sr["loading_micromol"]
            out[f"Coc{i}_loading_method"] = sr["loading_method"]
            for f in self.facets:
                for ads in ADSORBATES:
                    out[f"Coc{i}_{f}_{ads}_Eads"] = sr["eads"][f][ads]
            out[f"Coc{i}_CoreShell_ElectroNegativity"] = sr["coreshell_en"]
        return out

    @staticmethod
    def _rate_determining_descriptors(eads: dict) -> dict:
        oer_demax = max(eads["OH"], eads["O"] - eads["OH"], eads["OOH"] - eads["O"])
        co2rr_demax = max(eads["COOH"] - eads["CO2"], eads["CO"] - eads["COOH"])
        her_abse = abs(eads["H"])
        return {"OER_dEmax": oer_demax, "CO2RR_dEmax": co2rr_demax, "HER_absE": her_abse}

    def _assemble_vol2_row(self, slot_results: list) -> dict:
        out = {}
        for i, sr in enumerate(slot_results, 1):
            out[f"Coc{i}_loading_micromol"] = sr["loading_micromol"]
            out[f"Coc{i}_loading_method"] = sr["loading_method"]
            for f in self.facets:
                rd = self._rate_determining_descriptors(sr["eads"][f])
                for k, v in rd.items():
                    out[f"Coc{i}_{f}_{k}"] = v
            out[f"Coc{i}_CoreShell_ElectroNegativity"] = sr["coreshell_en"]
        return out

    def _assemble_loading_and_coreshell(self, out: dict, slot_results: list) -> None:
        cs_vals = [sr["coreshell_en"] for sr in slot_results if sr["has_coreshell_data"]]
        cs_wts = [sr["loading_micromol"] for sr in slot_results if sr["has_coreshell_data"]]
        for stat_name, stat_val in weighted_stats(cs_vals, cs_wts).items():
            out[f"CoreShell_ElectroNegativity_{stat_name}"] = stat_val

        for m in self.all_loading_methods:
            out[f"has_loading_method_{safe_name(m)}"] = int(
                any(sr["loading_method"] == m for sr in slot_results)
            )

        out["Total_loading_micromol"] = sum(sr["loading_micromol"] for sr in slot_results)

    def _assemble_vol3_row(self, slot_results: list) -> dict:
        out = {}
        for f in self.facets:
            for ads in ADSORBATES:
                vals = [sr["eads"][f][ads] for sr in slot_results if sr["has_ads_data"]]
                wts = [sr["loading_micromol"] for sr in slot_results if sr["has_ads_data"]]
                for stat_name, stat_val in weighted_stats(vals, wts).items():
                    out[f"{f}_{ads}_Eads_{stat_name}"] = stat_val
        self._assemble_loading_and_coreshell(out, slot_results)
        return out

    def _assemble_vol4_row(self, slot_results: list) -> dict:
        out = {}
        for f in self.facets:
            for key in ["OER_dEmax", "CO2RR_dEmax", "HER_absE"]:
                vals = [self._rate_determining_descriptors(sr["eads"][f])[key]
                        for sr in slot_results if sr["has_ads_data"]]
                wts = [sr["loading_micromol"] for sr in slot_results if sr["has_ads_data"]]
                for stat_name, stat_val in weighted_stats(vals, wts).items():
                    out[f"{f}_{key}_{stat_name}"] = stat_val
        self._assemble_loading_and_coreshell(out, slot_results)
        return out

    RD_KEYS = ["OER_dEmax", "CO2RR_dEmax", "HER_absE"]
    COMPETITION_KEYS = ["dE_COOH_H", "dE_CO_H"]

    @classmethod
    def _slot_descriptors(cls, eads: dict) -> dict:
        """vol5・vol6: 律速段階記述子 + CO2 還元と水素生成の競合を表す差分記述子（順計算と同一）。"""
        out = cls._rate_determining_descriptors(eads)
        out["dE_COOH_H"] = eads["COOH"] - eads["H"]
        out["dE_CO_H"] = eads["CO"] - eads["H"]
        return out

    def _assemble_vol5_row(self, slot_results: list) -> dict:
        out = {}
        wts = [sr["loading_micromol"] for sr in slot_results if sr["has_ads_data"]]
        for f in self.facets:
            for key in self.RD_KEYS + self.COMPETITION_KEYS:
                vals = [self._slot_descriptors(sr["eads"][f])[key]
                        for sr in slot_results if sr["has_ads_data"]]
                for stat_name, stat_val in weighted_stats(vals, wts).items():
                    out[f"{f}_{key}_{stat_name}"] = stat_val
        self._assemble_loading_and_coreshell(out, slot_results)
        return out

    def _assemble_vol6_row(self, slot_results: list) -> dict:
        out = {}
        wts = [sr["loading_micromol"] for sr in slot_results if sr["has_ads_data"]]
        for key in self.RD_KEYS + self.COMPETITION_KEYS:
            vals = [float(np.mean([self._slot_descriptors(sr["eads"][f])[key] for f in self.facets]))
                    for sr in slot_results if sr["has_ads_data"]]
            for stat_name, stat_val in weighted_stats(vals, wts).items():
                out[f"favg_{key}_{stat_name}"] = stat_val
        self._assemble_loading_and_coreshell(out, slot_results)
        return out

    # --------------------------------------------------------
    # 公開API
    # --------------------------------------------------------
    def generate(self, pattern: str, df: pd.DataFrame, apply_filter: bool = True) -> pd.DataFrame:
        """
        指定した記述子パターンの記述子テーブルを組み立てて返す。

        Parameters
        ----------
        pattern : str
            "desc_vol{1-6}_maceuma"、またはそれを接頭辞に持つGAパターン名。
        df : pd.DataFrame
            実験条件のDataFrame（必要カラムはモジュール冒頭のdocstring参照）。
        apply_filter : bool
            インタフェース互換のために受け取るが、本モジュールでは使用しない。
            低分散・高相関フィルタは、学習側（onikit.reg_common.build_x_y）と
            同様に呼び出し元（NSGAIIOptimizer._clean_desc）がダミー変数化の
            後に適用するため、ここでフィルタをかけると二重適用になる。

        Returns
        -------
        pd.DataFrame
            dfと同じindexを持つ記述子テーブル（末尾にkeep_colsを付加、欠損は0.0埋め）。
        """
        vol, source = parse_descriptor_pattern(pattern)
        lookup = self.lookups[source]
        assembler = self.assemblers[vol]

        if "photocatalyst" not in df.columns:
            raise ValueError(
                "[AdsDescriptorGenerator] 入力DataFrameに 'photocatalyst' カラムがありません。"
            )

        records = []
        for _, row in df.iterrows():
            row_dict = row.to_dict()
            pattern_key = self.pattern_map.get(row_dict.get("photocatalyst"))

            slots = self._build_slots(row_dict)
            surface_of = self._resolve_cr_surfaces(slots)
            slot_results = []
            for s, so in zip(slots, surface_of):
                eads, coreshell_en, has_ads, has_cs = self._compute_slot_eads(
                    s, so, pattern_key, lookup)
                slot_results.append({
                    "loading_micromol": s["loading_micromol"],
                    "loading_method": s["loading_method"],
                    "eads": eads,
                    "coreshell_en": coreshell_en,
                    "has_ads_data": has_ads,
                    "has_coreshell_data": has_cs,
                })

            records.append(assembler(slot_results))

        out_df = pd.DataFrame(records, index=df.index)

        # 実験条件カラムを付加する（順計算と同じ並び。欠けている列は "None" 扱い。
        # DeltaT は数値なので、無ければ LPR の有無から決める）
        for c in self.keep_cols:
            if c in df.columns:
                out_df[c] = df[c]
            elif c == DELTA_T_COLUMN:
                method_cols = [f"{SUF[i]} method" for i in range(1, MAX_COC + 1)
                               if f"{SUF[i]} method" in df.columns]
                has_lpr = df[method_cols].astype(str).apply(
                    lambda r: any("LPR" in v for v in r), axis=1) if method_cols else False
                out_df[c] = np.where(has_lpr, DELTA_T_LPR, 0)
            else:
                out_df[c] = "None"

        # pH 条件の数値化（順計算と同じ: Au LPR flag + 区分の代表値、None は補完値）
        enc = self.ph_encoding
        cat = out_df[enc["column"]].astype(str).map(norm_token)
        unknown = sorted(set(cat) - set(enc["representative"]) - {"None"})
        if unknown:
            raise ValueError(f"[AdsDescriptorGenerator] ph_encoding に無い pH の区分があります: {unknown}")
        out_df.insert(out_df.columns.get_loc(enc["column"]), enc["flag_column"],
                      (cat != "None").astype(int))
        out_df[enc["column"]] = cat.map(enc["representative"]).astype(float).fillna(
            float(enc["none_fill_value"]))

        return out_df.fillna(0.0)

    def generate_all(self, df: pd.DataFrame) -> dict:
        """全パターン（desc_vol{1-6}_maceuma）の記述子テーブルをまとめて生成する（検証用）。"""
        return {
            f"desc_vol{n}_{src}": self.generate(f"desc_vol{n}_{src}", df)
            for n in DESCRIPTOR_VOLS for src in DESCRIPTOR_SOURCES
        }

    # --------------------------------------------------------
    # 順計算との一致検証
    # --------------------------------------------------------
    def verify_against_forward(
        self,
        base_df_mol: pd.DataFrame,
        dataset_dir: str,
        rtol: float = 0.0,
        atol: float = 1e-10,
        verbose: bool = True,
    ) -> dict:
        """
        学習データに対して本モジュールが生成した記述子が、
        01_吸着エネルギー記述子構築.py の出力（dataset/desc_vol{n}_{src}.csv）と
        一致するかを検証する。

        目的変数カラム（O2 rate / CO selectivity）は順計算側のCSVにのみ含まれるため
        比較対象から除外する。

        戻り値: {pattern: {"ok": bool, "reason": str}} の辞書。
        """
        results = {}
        for n in DESCRIPTOR_VOLS:
            for src in DESCRIPTOR_SOURCES:
                pattern = f"desc_vol{n}_{src}"
                csv_path = os.path.join(dataset_dir, f"{pattern}.csv")
                if not os.path.exists(csv_path):
                    results[pattern] = {"ok": False, "reason": f"CSVが見つかりません: {csv_path}"}
                    continue

                expected = pd.read_csv(
                    csv_path, index_col=0, na_values=[], keep_default_na=False)
                expected = expected.drop(
                    columns=[c for c in TARGET_COLS if c in expected.columns], errors="ignore")
                actual = self.generate(pattern, base_df_mol)

                # index/カラムを揃える（順計算CSVのindexは文字列として読まれる）
                actual.index = actual.index.astype(str)
                expected.index = expected.index.astype(str)

                if list(actual.columns) != list(expected.columns):
                    only_a = [c for c in actual.columns if c not in expected.columns]
                    only_e = [c for c in expected.columns if c not in actual.columns]
                    results[pattern] = {
                        "ok": False,
                        "reason": (f"カラム不一致 (逆解析側のみ={only_a[:5]}, "
                                   f"順計算側のみ={only_e[:5]})"),
                    }
                    continue

                if not actual.index.equals(expected.index):
                    results[pattern] = {"ok": False, "reason": "indexが一致しません"}
                    continue

                num_cols = [c for c in expected.columns
                            if pd.api.types.is_numeric_dtype(expected[c])]
                obj_cols = [c for c in expected.columns if c not in num_cols]

                bad = []
                if num_cols:
                    a = actual[num_cols].astype(float).values
                    e = expected[num_cols].astype(float).values
                    close = np.isclose(a, e, rtol=rtol, atol=atol, equal_nan=True)
                    if not close.all():
                        cols_arr = np.array(num_cols)
                        bad += [f"{c}(数値)" for c in cols_arr[~close.all(axis=0)][:5]]
                for c in obj_cols:
                    if not (actual[c].astype(str) == expected[c].astype(str)).all():
                        bad.append(f"{c}(文字列)")

                if bad:
                    results[pattern] = {"ok": False, "reason": f"値不一致: {bad[:8]}"}
                else:
                    results[pattern] = {"ok": True, "reason": f"一致 (shape={actual.shape})"}

        if verbose:
            print("\n[記述子の順計算との一致検証]")
            for pattern, r in results.items():
                mark = "OK  " if r["ok"] else "NG  "
                print(f"  {mark}{pattern}: {r['reason']}")
            n_ok = sum(1 for r in results.values() if r["ok"])
            print(f"  -> {n_ok}/{len(results)} パターンが一致")

        return results
