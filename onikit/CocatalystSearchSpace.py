# -*- coding: utf-8 -*-
"""
CocatalystSearchSpace.py
------------------------
NSGA-II（onikit.CocatalystNSGAII）で探索する助触媒条件の探索空間。
  - 選択肢（助触媒・担持法・担持量・溶液・pH・Cr 担持のタイミング・光触媒）
  - 制約（助触媒の組み合わせ・担持順序・溶液条件）と修復
  - 個体 CocatalystIndividual（整数染色体）と、担持量 wt% -> micromol の事前計算テーブル

染色体エンコーディング
-------------------
CocatalystIndividualは遺伝子をfloatではなくINTEGERとして直接保持する。
各遺伝子は対応する選択肢リストへの離散インデックスである。
これにより交叉・突然変異が本当に異なる個体を生成することが保証される。

遺伝子レイアウト（整数リスト、長さ = N_SLOTS*4 + 4 = 20）:
    スロット i (i=0..3)、遺伝子 [i*4 .. i*4+3]:
        [0] cocat_idx   : _SINGLE_COCATSへのインデックス (0..len(_SINGLE_COCATS)-1)
        [1] loading_idx : _LOADING_VALSへのインデックス  (0..15)
        [2] method_idx  : _COCAT_METHODS[cocat]へのインデックス (0..n_methods-1)
        [3] sol_idx     : _SOLUTION_ALLへのインデックス  (0..3)
    グローバル遺伝子 [16..19]:
        [16] n_slots_idx : 0..3 -> 1..4個の有効スロット
        [17] photo_idx   : _PHOTOCATALYSTSへのインデックス (0..1)
        [18] ph_idx      : _PH_CONDITIONSへのインデックス  (0..4)
        [19] cr_idx      : _CR_TIMINGへのインデックス      (0..2)
"""

import random

import numpy as np

# ============================================================
# 定数
# ============================================================

_SINGLE_COCATS = [
    "None", "Ag", "Au", "Cu", "Ni", "Pd", "Rh",
    "CoOx", "MnOx", "IrOx", "CrOx", "Cr2O3",
    # SPD複合助触媒（同時光析出ペア）
    "Ag-CoOx", "Ag-CrOx", "Ag-MnOx", "Au-CoOx",
]

_COCAT_METHODS = {
    "None":   ["None"],
    "Ag":     ["LPR", "DP", "PD"],
    "Au":     ["LPR", "PD", "H2-red."],
    "Cu":     ["LPR", "PD"],
    "Ni":     ["LPR", "PD"],
    "Pd":     ["LPR", "PD"],
    "Rh":     ["LPR", "PD"],
    "CoOx":   ["DP"],
    "MnOx":   ["PD"],
    "IrOx":   ["PD"],
    "CrOx":   ["PD"],
    "Cr2O3":  ["PD"],
    # SPD複合手法
    "Ag-CoOx": ["SPD"],
    "Ag-CrOx": ["SPD"],
    "Ag-MnOx": ["SPD"],
    "Au-CoOx": ["SPD"],
}

_CR_SET    = {"CrOx", "Cr2O3"}
_METAL_SET = {"Ag", "Au", "Cu", "Ni", "Pd", "Rh"}
# SPD複合集合: 1スロットとして扱うが、2成分に展開される
_SPD_SET   = {"Ag-CoOx", "Ag-CrOx", "Ag-MnOx", "Au-CoOx"}

# SPDの第2成分担持量（データで観測された固定wt%値）
# Ag-CrOx: CrOxはAgに対して当量mol -> デコード時にAg担持量から計算
# その他: 第2成分のwt%は固定値
_SPD_FIXED_LOAD2 = {
    "Ag-CoOx": 0.06,
    "Ag-MnOx": None,   # 独立: 両成分にloading_idxを使用
    "Au-CoOx": 0.06,
    # Ag-CrOx: 当量molを動的に計算
}

# SPD第2成分のモル質量（micromol計算用）
_MOLAR_MASS_SPD2 = {
    "Ag-CoOx": 74.93,   # CoOx
    "Ag-CrOx": 84.00,   # CrOx
    "Ag-MnOx": 70.94,   # MnOx
    "Au-CoOx": 74.93,   # CoOx
}

_LOADING_VALS = [round(x, 2) for x in np.arange(0.05, 0.21, 0.01)]  # 16通り

_SOLUTION_ALL = ["None", "Pure Water", "acidic aqueous solution", "10 vol% methanol"]

_PH_CONDITIONS = [
    "None",
    "neutral_6<=pH<=8",
    "weakly_acidic_3<=pH<6",
    "weakly_basic_8<pH<=11",
    "strongly_acidic_pH<3",
]

_CR_TIMING = ["None", "0 h", "3 h"]

# cocatalyst_v5.csv の photocatalyst 列の表記に合わせること。
# onikit.InverseAdsDescriptorCalculator.PATTERN_MAP のキーと一致している必要がある
# （一致しない場合、吸着エネルギー記述子が全て0.0埋めになる）。
_PHOTOCATALYSTS = [
    "NaTaO3:Ir,Ba",
    "NaTaO3:Ir,La",
]

# cocatalyst_v5.csv に実在し、かつNSGA-IIでは探索せず固定する実験条件。
# 旧コードにあった "light source" / "Catalyst amount [g]" / "solution (liquid)" /
# "cell" は cocatalyst_v5.csv に存在しない列のため削除した。
_FIXED_CONDITIONS = {
    "separation and recovery method": "centrifuge",
}

_MOLAR_MASS = {
    "None":   1.0,
    "Ag":     107.87, "Au": 196.97, "Cu":  63.55,
    "Ni":      58.69, "Pd": 106.42, "Rh": 102.91,
    "CoOx":    74.93, "MnOx": 70.94, "IrOx": 224.22,
    "CrOx": 84.00, "Cr2O3": 152.00,
    # SPD複合材料: loading_idx遺伝子には主たる金属のモル質量を使用
    "Ag-CoOx": 107.87,
    "Ag-CrOx": 107.87,
    "Ag-MnOx": 107.87,
    "Au-CoOx": 196.97,
}


# ------------------------------------------------------------
# 設計ルール。
#
# ハード制約（絶対に生成されない -- CocatalystIndividual._repair()内で
# 強制され、既存の不正な助触媒組み合わせルールと同じ仕組み）:
#   - 優先光触媒 (_PREFERRED_PHOTOCATALYST): 部分的に妥当な状態が存在しない
#     二値選択であるため、非優先の選択肢を生成してから後で罰則を課すことに
#     得るものはない。ランダム生成の遺伝子空間をシミュレーションしたところ、
#     旧来のソフトペナルティ設計の下で、非優先光触媒だけが個体の50%を
#     fitnessゼロに追い込む原因になっていた。
#
# ソフト制約（依然として生成される；AF_O2とAF_COを減衰させる --
# NSGAIIOptimizer._compute_soft_penalty_multiplier / _evaluate_batch参照）:
#   - 担持済み合計量 <= _MAX_TOTAL_LOADING_WT
#   - CoOx + Au/Pd 担持順序ルール
#   この2つは、二値選択の光触媒とは異なり、違反が1回の突然変異/交叉で
#   有効な高fitness個体に変わりうるため、段階的な（ゼロでない）ペナルティを
#   維持する。
# ------------------------------------------------------------

# 担持済み合計量（SPD第2成分を含む全有効スロットの合計）はこの値[wt%]を
# 超えてはならない。
_MAX_TOTAL_LOADING_WT = 0.3

# 優先光触媒（Laドープ）。CocatalystIndividual._repair()内でハード制約として
# 強制される -- 非優先の選択肢は生成・保持されることがないため、
# ペナルティとしてチェックされることは一切ない。
_PREFERRED_PHOTOCATALYST = "NaTaO3:Ir,La"



# ============================================================
# 制約ヘルパー
# ============================================================

def _valid_solution_for_slot(cocat: str, method: str) -> list:
    if "PD" not in method and "SPD" not in method:
        return ["None"]
    if method == "SPD":
        if cocat in {"Ag-CoOx", "Au-CoOx", "Ag-MnOx"}:
            return ["Pure Water"]
        if cocat == "Ag-CrOx":
            return ["Pure Water", "acidic aqueous solution", "10 vol% methanol"]
        return ["Pure Water"]
    if cocat in {"CoOx", "CrOx", "Cr2O3", "MnOx", "IrOx"}:
        return ["Pure Water"]
    if cocat in {"Ag", "Au"}:
        return ["Pure Water", "acidic aqueous solution"]
    if cocat in {"Cu", "Ni", "Pd", "Rh"}:
        return ["10 vol% methanol", "Pure Water"]
    return ["Pure Water"]


def _valid_ph_for_individual(slots: list) -> list:
    for cocat, _, method, _ in slots:
        if cocat == "Au" and method == "LPR":
            return _PH_CONDITIONS
    return ["None"]


def _valid_cr_timing(slots: list) -> list:
    # コンポーネントレベルのチェックのためSPD複合材料を展開する
    expanded_cocats = []
    for cocat, _, _, _ in slots:
        if cocat in _SPD_SET:
            expanded_cocats.extend(cocat.split("-"))
        else:
            expanded_cocats.append(cocat)
    has_cr     = any(c in _CR_SET             for c in expanded_cocats if c != "None")
    has_au_lpr = any(c == "Au" and m == "LPR" for c, _, m, _ in slots  if c != "None")
    has_coox   = any(c in {"CoOx", "Cr2O3"}   for c in expanded_cocats if c != "None")
    if has_cr and has_au_lpr and has_coox:
        return ["0 h", "3 h"]
    return ["None"]


def _repair_solution_idx(cocat: str, method: str, sol_idx: int) -> int:
    valid = _valid_solution_for_slot(cocat, method)
    sol   = _SOLUTION_ALL[sol_idx]
    if sol in valid:
        return sol_idx
    return _SOLUTION_ALL.index(valid[0])


def _is_metal_type(cocat: str) -> bool:
    """金属助触媒、またはSPD複合材料（必ず金属成分を含む）の場合True。"""
    return cocat in _METAL_SET or cocat in _SPD_SET


def _is_valid_cocat_combination(cocats: list) -> bool:
    """
    cocatsはスロット順（index 0 = 最初に担持されたスロット）でなければならず、
    'None'エントリはどこにあっても許容される
    （以下でフィルタされるが、実際の助触媒の相対的な順序は保持される）。
    """
    active = [c for c in cocats if c != "None"]
    # 重複/制約チェックのためSPD複合材料を成分名に展開する
    expanded = []
    for c in active:
        if c in _SPD_SET:
            expanded.extend(c.split("-"))
        else:
            expanded.append(c)
    if len(expanded) != len(set(expanded)):
        return False
    cr_present    = any(c in _CR_SET    for c in expanded)
    metal_present = any(c in _METAL_SET for c in expanded)
    coox_present  = "CoOx" in expanded
    mnox_present  = "MnOx" in expanded
    irox_present  = "IrOx" in expanded
    if cr_present and not metal_present:
        return False
    if coox_present and cr_present and irox_present:
        return False
    if mnox_present and cr_present and irox_present:
        return False
    # 担持順序ルール: 組み合わせのどこかに金属タイプの助触媒が存在する場合、
    # 最初に担持される助触媒（active[0]、すなわちスロット順で最初の
    # non-Noneスロット）自体が金属タイプでなければならない。金属より前に
    # 酸化物を担持することは許されない。酸化物のみの組み合わせ
    # （金属が全く無い）はこのルールの影響を受けない。
    if active and metal_present and not _is_metal_type(active[0]):
        return False
    return True


def _compute_total_loading_wt(slots: list) -> float:
    """
    ルール1のヘルパー: SPD第2成分を含む、全有効スロットにわたる
    担持済み成分wt%の合計。

    slots: CocatalystIndividual.decode()["slots"] が返す形式の
    (cocat, loading_wt, method, sol) タプルのリスト。

    ParetoリザルトCSVに "*_cocatalyst loading [wt%]" カラムを書き込む際に
    使われるのと全く同じSPD第2成分ロジックを踏襲しているため（
    NSGAIIOptimizer.run()参照）、報告される合計値とペナルティチェックは
    常に互いに一致する。
    """
    total = 0.0
    for cocat, lw, _method, _sol in slots:
        if cocat == "None":
            continue
        total += lw
        if cocat in _SPD_SET:
            fixed2 = _SPD_FIXED_LOAD2.get(cocat)
            if fixed2 is not None:
                total += fixed2
            elif cocat == "Ag-CrOx":
                total += round(
                    lw * (_MOLAR_MASS_SPD2["Ag-CrOx"] / _MOLAR_MASS["Ag"]), 4
                )
            else:
                # 独立した第2成分 (Ag-MnOx):
                # 主成分と同じloading_idx値を使用する
                total += lw
    return total


def _violates_coox_aupd_deposition_order(slots: list) -> bool:
    """
    ルール2のヘルパー。

    同一個体内でCoOxがAuまたはPdと共存する場合（Au/Pdが単独スロットか
    SPD複合材料の成分かに関わらず）、Au/Pdは最初に担持される助触媒
    （担持順でslots[0]、このファイルの他の場所で使われている既存の
    担持順の慣習と整合）でなければならない。Au/Pdより前にCoOxを担持すると
    溶液が酸性になり、後から担持されるAu/Pdを剥がしてしまう。

    CoOxと共にAu/Pdを同時にSPD担持する場合（Au-CoOx, Pd-CoOx）も
    このルール違反となる。この場合Au/PdはCoOxより厳密に先ではなく、
    CoOxと同時に担持されるため。

    ルールに違反している場合Trueを返す（その個体はペナルティを課すべき）。
    """
    active = [s for s in slots if s[0] != "None"]
    if not active:
        return False

    has_coox            = False
    has_aupd            = False
    aupd_with_coox_spd  = False

    for cocat, *_rest in active:
        parts = cocat.split("-") if cocat in _SPD_SET else [cocat]
        if "CoOx" in parts:
            has_coox = True
            if "Au" in parts or "Pd" in parts:
                aupd_with_coox_spd = True
        if "Au" in parts or "Pd" in parts:
            has_aupd = True

    if not (has_coox and has_aupd):
        return False
    if aupd_with_coox_spd:
        return True

    first_cocat = active[0][0]
    first_parts = (
        first_cocat.split("-") if first_cocat in _SPD_SET else [first_cocat]
    )
    if "Au" in first_parts or "Pd" in first_parts:
        return False
    return True


# ============================================================
# 高速化C: 事前計算済みmicromolルックアップテーブル
# ============================================================

def build_slot_micromol_table() -> dict:
    table = {}
    mass_catalyst = 0.1
    for cocat, methods in _COCAT_METHODS.items():
        if cocat == "None":
            table[("None", 0.0, "None")] = 0.0
            continue
        if cocat in _SPD_SET:
            mm1 = _MOLAR_MASS[cocat]
            mm2 = _MOLAR_MASS_SPD2[cocat]
            for method in methods:
                for loading_wt in _LOADING_VALS:
                    mic1 = loading_wt / 100.0 * mass_catalyst / mm1 * 1e6
                    fixed2 = _SPD_FIXED_LOAD2.get(cocat)
                    if fixed2 is not None:
                        mic2 = fixed2 / 100.0 * mass_catalyst / mm2 * 1e6
                    elif cocat == "Ag-CrOx":
                        # CrOxはAgに対して当量mol
                        mic2 = mic1
                    else:
                        # Ag-MnOx: 第2成分は同じloading_wtを使用
                        mic2 = loading_wt / 100.0 * mass_catalyst / mm2 * 1e6
                    # Dispatcher用に "mic1+mic2" 文字列として保存
                    table[(cocat, loading_wt, method)] = f"{mic1:.6f}+{mic2:.6f}"
            continue
        mm = _MOLAR_MASS.get(cocat, 100.0)
        for method in methods:
            for loading_wt in _LOADING_VALS:
                table[(cocat, loading_wt, method)] = (
                    loading_wt / 100.0 * mass_catalyst / mm * 1e6
                )
    return table


# ============================================================
# Individual: 整数染色体
# ============================================================

class CocatalystIndividual:
    """
    1つの実験条件を表す整数染色体。

    genes: 整数のリスト、長さ20。
    各遺伝子は対応する選択肢リストへの直接インデックスである。
    交叉・突然変異はこれらの整数を直接操作し、異なる遺伝子は
    必ず異なるデコード結果になることを保証する。
    """

    N_SLOTS   = 4
    N_COCAT   = len(_SINGLE_COCATS)
    N_LOADING = len(_LOADING_VALS)    # 16
    N_SOL     = len(_SOLUTION_ALL)    # 4
    N_PHOTO   = len(_PHOTOCATALYSTS)  # 2
    N_PH      = len(_PH_CONDITIONS)   # 5
    N_CR      = len(_CR_TIMING)       # 3
    GENE_LEN  = N_SLOTS * 4 + 4      # 20

    # 遺伝子の範囲: スロット内の各遺伝子位置ごとの (最小値含む, 最大値含まず)
    # [cocat_idx, loading_idx, method_idx, sol_idx]
    # method_idxの範囲はcocatに依存する -> デコード時にクランプ

    def __init__(self, genes: list | None = None):
        if genes is not None:
            assert len(genes) == self.GENE_LEN
            self.genes = [int(g) for g in genes]
        else:
            self.genes = self._random_genes()
        self._repair()

    # ----------------------------------------------------------
    def _random_genes(self) -> list:
        # 偏り: 1スロット(40%), 2スロット(30%), 3(20%), 4(10%)
        n_active = random.choices([1, 2, 3, 4], weights=[4, 3, 2, 1])[0]
        n_slots_idx = n_active - 1  # 0..3

        genes = []
        for i in range(self.N_SLOTS):
            cocat_idx   = random.randrange(self.N_COCAT)
            loading_idx = random.randrange(self.N_LOADING)
            cocat       = _SINGLE_COCATS[cocat_idx]
            methods     = _COCAT_METHODS.get(cocat, ["None"])
            method_idx  = random.randrange(len(methods))
            sol_idx     = random.randrange(self.N_SOL)
            genes += [cocat_idx, loading_idx, method_idx, sol_idx]

        genes += [
            n_slots_idx,
            random.randrange(self.N_PHOTO),
            random.randrange(self.N_PH),
            random.randrange(self.N_CR),
        ]
        return genes

    # ----------------------------------------------------------
    def _clamp(self):
        """全ての遺伝子を有効な範囲にクランプする。"""
        for i in range(self.N_SLOTS):
            self.genes[i*4+0] = max(0, min(self.N_COCAT   - 1, self.genes[i*4+0]))
            self.genes[i*4+1] = max(0, min(self.N_LOADING - 1, self.genes[i*4+1]))
            # method_idxはデコード時にクランプ（cocatに依存するため）
            self.genes[i*4+2] = max(0, self.genes[i*4+2])
            self.genes[i*4+3] = max(0, min(self.N_SOL     - 1, self.genes[i*4+3]))
        b = self.N_SLOTS * 4
        self.genes[b]   = max(0, min(self.N_SLOTS - 1, self.genes[b]))
        self.genes[b+1] = max(0, min(self.N_PHOTO - 1, self.genes[b+1]))
        self.genes[b+2] = max(0, min(self.N_PH    - 1, self.genes[b+2]))
        self.genes[b+3] = max(0, min(self.N_CR    - 1, self.genes[b+3]))

    # ----------------------------------------------------------
    def _repair(self):
        """
        クランプ + 不正な助触媒組み合わせの修正。

        修正の順序:
          1. 助触媒の重複（SPD成分の重複を含む）:
             担持順にスロットを走査し、各助触媒の最初の出現のみを残し、
             それ以降の重複は全てゼロにする。1回のパスで、同時に発生する
             任意の数の重複ペアを解消できる。
             （以前の「ちょうど1スロットだけ除去を試みる」アプローチは
             1回の除去で解決可能な組み合わせしか修正できなかった。
             例えば2組の重複ペアが同時に存在する場合 -- Rh/Rh +
             Cr2O3/Cr2O3 -- は、単一スロット除去では組み合わせ全体を
             有効にできず未修正のまま残っていた。）
          2. 担持順序ルール: 最初に担持される助触媒（スロット順で最初の
             non-Noneスロット）は金属タイプ（または必ず金属を含む
             SPD複合材料）でなければならない。現在それが単独の酸化物で
             あり、かつスロット順で後方に金属タイプの助触媒が存在する
             場合、遺伝子ブロック全体（cocat + loading + method +
             solutionをまとめて）を入れ替えることで、助触媒情報が
             一切失われないようにする。
          3. 残りの組み合わせレベルのルール（Crは金属パートナーが必須、
             CoOx/MnOx + Cr + IrOxの衝突など）: 組み合わせが有効になるか
             有効なスロットが無くなるまで、違反しているスロットを
             反復的にゼロにし続ける。これにより、1回の修正試行で
             止まるのではなく、複数の同時違反が完全に解消される。
          4. 光触媒: gene[b+1]を優先光触媒インデックス
             (_PREFERRED_PHOTOCATALYST) に強制する。ハード制約 --
             合計担持量やCoOx/Au-Pd担持順序ルールとは異なり、この
             二値選択には部分的に妥当な状態が無いため、非優先の選択肢を
             生成・保持してから後で罰則を課すことに価値は一切ない
             （_MAX_TOTAL_LOADING_WT直前のモジュールレベル「設計ルール」
             コメント参照）。
        """
        self._clamp()

        b        = self.N_SLOTS * 4
        n_active = self.genes[b] + 1  # 1..4

        def _cocat_at(i: int) -> str:
            return _SINGLE_COCATS[self.genes[i*4+0]]

        def _expand(cocat: str) -> list:
            return cocat.split("-") if cocat in _SPD_SET else [cocat]

        def _zero(i: int):
            self.genes[i*4+0] = 0
            self.genes[i*4+1] = 0
            self.genes[i*4+2] = 0
            self.genes[i*4+3] = 0

        def _swap(i: int, j: int):
            gi = self.genes[i*4:i*4+4]
            gj = self.genes[j*4:j*4+4]
            self.genes[i*4:i*4+4] = gj
            self.genes[j*4:j*4+4] = gi

        # ---- 1) 重複解消（単一パス、任意の個数に対応） ----
        seen = set()
        for i in range(n_active):
            cocat = _cocat_at(i)
            if cocat == "None":
                continue
            parts = _expand(cocat)
            if any(p in seen for p in parts):
                _zero(i)
            else:
                seen.update(parts)

        # ---- 2) 担持順序ルール: 最初のスロットは金属タイプでなければならない ----
        first_idx = next(
            (i for i in range(n_active) if _cocat_at(i) != "None"), None
        )
        if first_idx is not None and not _is_metal_type(_cocat_at(first_idx)):
            swap_idx = next(
                (i for i in range(first_idx + 1, n_active)
                 if _is_metal_type(_cocat_at(i))),
                None
            )
            if swap_idx is not None:
                _swap(first_idx, swap_idx)
            # else: 組み合わせのどこにも金属が無い（酸化物のみ）->
            # ルールは適用されないので、そのままにする。

        # ---- 3) 残りの組み合わせレベルのルール ----
        while True:
            cocats = [_cocat_at(i) for i in range(n_active)]
            if _is_valid_cocat_combination(cocats):
                break
            fixed = False
            for i in range(n_active):
                if cocats[i] == "None":
                    continue
                remaining = [c for j, c in enumerate(cocats) if j != i and c != "None"]
                if _is_valid_cocat_combination(remaining):
                    _zero(i)
                    fixed = True
                    break
            if not fixed:
                # 現在のルールセットでは通常ステップ1-2の後にこの状態には
                # ならないはずだが、無限ループへの保険として:
                # 残っている最初の有効スロットをクリアして再チェックする。
                cleared = False
                for i in range(n_active):
                    if cocats[i] != "None":
                        _zero(i)
                        cleared = True
                        break
                if not cleared:
                    break

        # ---- 3.5) 空きスロットを後ろに詰める（2026-11-18 追加） ----
        # 記述子は 1st〜4th のスロットをそのまま Coc1〜Coc4 に割り当てて計算する。学習データでは最初に担持した
        # 助触媒が必ず Coc1 に入る（空きは後ろだけ）ので、途中や先頭に空き（None）があると記述子の位置がずれ、
        # 学習データに無いパターンになる。担持順は保ったまま、助触媒のあるスロットを前に詰める。
        # これで同じ条件の表現も 1 通りになり、cache_key（重複・学習データとの一致の判定）もそろう。
        blocks = [self.genes[i*4:i*4+4] for i in range(n_active)]
        filled = [g for g in blocks if _SINGLE_COCATS[g[0]] != "None"]
        if filled and len(filled) < n_active:
            for i, g in enumerate(filled + [[0, 0, 0, 0]] * (n_active - len(filled))):
                self.genes[i*4:i*4+4] = list(g)
            self.genes[b] = len(filled) - 1

        # ---- 4) 光触媒: 優先オプションをハード強制する ----
        self.genes[b + 1] = _PHOTOCATALYSTS.index(_PREFERRED_PHOTOCATALYST)

    # ----------------------------------------------------------
    def decode(self) -> dict:
        b        = self.N_SLOTS * 4
        n_active = self.genes[b] + 1

        slots = []
        for i in range(n_active):
            cocat       = _SINGLE_COCATS[self.genes[i*4+0]]
            if cocat == "None":
                # スロットはNoneに修復済み; loading/method/solをnull値に強制する
                slots.append(("None", 0.0, "None", "None"))
                continue
            loading     = _LOADING_VALS [self.genes[i*4+1]]
            methods     = _COCAT_METHODS.get(cocat, ["None"])
            method_idx  = self.genes[i*4+2] % len(methods)
            method      = methods[method_idx]
            sol_idx     = _repair_solution_idx(cocat, method, self.genes[i*4+3])
            sol         = _SOLUTION_ALL[sol_idx]
            slots.append((cocat, loading, method, sol))

        while len(slots) < self.N_SLOTS:
            slots.append(("None", 0.0, "None", "None"))

        photocatalyst = _PHOTOCATALYSTS[self.genes[b+1]]
        valid_ph      = _valid_ph_for_individual(slots[:n_active])
        valid_cr      = _valid_cr_timing(slots[:n_active])
        ph_cond       = valid_ph[self.genes[b+2] % len(valid_ph)]
        cr_timing     = valid_cr[self.genes[b+3] % len(valid_cr)]

        return {
            "slots":         slots,
            "photocatalyst": photocatalyst,
            "ph_condition":  ph_cond,
            "cr_timing":     cr_timing,
            "n_slots":       n_active,
        }

    # ----------------------------------------------------------
    def to_row_dict(self, micromol_table: dict) -> dict:
        d        = self.decode()
        suf      = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}
        row      = {}
        pd1_sol  = "None"
        pd2_sol  = "None"
        pd_count = 0

        for i in range(1, self.N_SLOTS + 1):
            cocat, loading_wt, method, sol = d["slots"][i - 1]
            s = suf[i]

            if cocat in _SPD_SET:
                # SPD: micromolは "mic1+mic2" 文字列として保存
                micromol = micromol_table.get(
                    (cocat, loading_wt, method),
                    "0.0+0.0"
                )
            else:
                micromol = micromol_table.get(
                    (cocat, loading_wt, method),
                    0.0 if cocat == "None" else
                    (loading_wt / 100.0 * 0.1 / _MOLAR_MASS.get(cocat, 100.0)) * 1e6
                )

            row[f"{s} cocatalyst"]                    = cocat if cocat != "None" else ""
            row[f"{s} method"]                        = method if method != "None" else ""
            row[f"{s} cocatalyst loading [micromol]"] = micromol

            if cocat != "None" and ("PD" in method or "SPD" in method):
                pd_count += 1
                if pd_count == 1:
                    pd1_sol = sol
                elif pd_count == 2:
                    pd2_sol = sol

        row["photocatalyst"]                      = d["photocatalyst"]
        row["Solution conditions at PD1"]         = pd1_sol
        row["Solution conditions at PD2"]         = pd2_sol
        row["pH conditions at LPR(Au)"]           = d["ph_condition"]
        row["timing for Starting Cr Support [h]"] = d["cr_timing"]
        row.update(_FIXED_CONDITIONS)
        return row

    # ----------------------------------------------------------
    def cache_key(self) -> tuple:
        d = self.decode()
        return (
            tuple(d["slots"]),
            d["photocatalyst"],
            d["ph_condition"],
            d["cr_timing"],
        )

    def clone(self) -> "CocatalystIndividual":
        return CocatalystIndividual(genes=list(self.genes))
