# -*- coding: utf-8 -*-
"""
CocatalystNSGAII.py
-------------------
助触媒最適化のためのNSGA-IIベース多目的逆解析（最適化器 NSGAIIOptimizer）。
探索空間（選択肢・制約・個体 CocatalystIndividual）は onikit.CocatalystSearchSpace に分けている。
O2生成速度とCO選択率の獲得関数を同時に最適化する。

このファイルはGeneticAlgorithm.pyと同じonikit/内に置くこと。

本プロジェクト（吸着エネルギー記述子）向けの変更点
------------------------------------------------
記述子スキームが旧来の「hkl面ごとのEads・WF・CD・DOS・元素記述子」から
「MACE+UMA の吸着エネルギーに基づく desc_vol{1-6}_maceuma」へ移行したことに伴い、
以下を変更している（NSGA-IIのアルゴリズム本体・制約処理・キャッシュ・作図は変更なし）。

  - dispatcher: onikit.InverseAdsDescriptorCalculator.AdsDescriptorGenerator を使う。
    （旧 onikit.InverseDescriptorCalculator は旧記述子専用のため削除済み）
  - _PHOTOCATALYSTS: cocatalyst_v5.csv の photocatalyst 列の表記
    （"NaTaO3:Ir,Ba" / "NaTaO3:Ir,La"）に合わせた。旧コードは組成式表記
    （"Na0.998Ta0.999O3Ir0.001La0.002" 等）で、現データと一致していなかった。
  - _FIXED_CONDITIONS: cocatalyst_v5.csv に存在する列のみに限定した。
    旧コードの "light source" / "Catalyst amount [g]" / "solution (liquid)" /
    "cell" は現データに存在しないため削除。
  - _clean_desc / _align_to_train: pd.get_dummies() の「後」にもカラム名の
    サニタイズを行うようにした。学習側（onikit.reg_common.build_x_y）が
    ダミー変数化の後にもサニタイズしており、これを揃えないと
    "Solution_conditions_at_PD1_Pure Water"（逆解析側）と
    "Solution_conditions_at_PD1_Pure_Water"（学習側）が別名になり、
    _align_to_train の名前一致が全て外れて条件カラムが無言で全て0になる。
  - ga_dataset_dir の既定値を本プロジェクトの "../2_Regression Analysis/dataset" にした。
  - o2_filter_threshold の既定値を None（= 学習データのO2生成速度の中央値を使う）にした。

染色体（探索空間）は onikit.CocatalystSearchSpace を参照。

高速化 (A + B + C):
    A) 個体レベルのキャッシュ: cache_key() -> (AF_O2, AF_CO)
    B) バッチ計算: キャッシュミスした全個体を1回のdispatcher呼び出しにまとめる
    C) 事前計算済みmicromolテーブル: (cocat, loading_wt, method) -> micromol

獲得関数（元スケール）:
    EI  : Expected Improvement
    UCB5: Upper Confidence Bound (kappa=5)
    mu / sigmaは、獲得関数を計算する前にdelta法によって変換空間から
    元のスケールへ変換される。
"""

import os
import re
import time
import random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
from scipy.special import logit, expit
from onikit.BasicFuncion import (
    remove_low_variability_features,
    remove_highly_correlated_featuresX_new,
)
from onikit.reg_common import COND_PATTERNS  # noqa: E402
from onikit.CocatalystSearchSpace import (  # noqa: E402
    CocatalystIndividual,
    _COCAT_METHODS,
    _MAX_TOTAL_LOADING_WT,
    _MOLAR_MASS,
    _MOLAR_MASS_SPD2,
    _PREFERRED_PHOTOCATALYST,
    _SINGLE_COCATS,
    _SPD_FIXED_LOAD2,
    _SPD_SET,
    _compute_total_loading_wt,
    _violates_coox_aupd_deposition_order,
    build_slot_micromol_table,
)

_UNC_PREFIXES = ("GP_", "HGP_", "DKL_", "DKL2_")

# 02_GA×YVAE最適化.py の結果（YVAE の潜在変数が特徴量）の行。記述子を候補から作れないので、
# 最良パターンの候補から除く。
_YVAE_PREFIX = "YVAEopt_"

# 2つのソフトルール（合計担持量、CoOx/Au-Pd順序）のうち何個が違反しているかに
# 基づいて (AF_O2, AF_CO) に適用するソフトペナルティ乗数。
_SOFT_PENALTY_MULTIPLIER = {0: 1.0, 1: 0.5, 2: 0.25}


# ============================================================
# NSGAIIOptimizer
# ============================================================

class NSGAIIOptimizer:
    """
    助触媒条件のためのNSGA-II多目的最適化器。

    目的関数（両方とも最大化）:
        AF_O2 : O2生成速度の獲得関数    (元スケール)
        AF_CO : CO選択率の獲得関数      (元スケール)
    """

    def __init__(
        self,
        base_df: pd.DataFrame,
        mol_df: pd.DataFrame,
        dispatcher,
        trainer,
        predictor,
        param_dict: dict,
        dcv_csv_o2: str,
        dcv_csv_co: str,
        population_size: int = 10000,
        n_generations: int = 200,
        output_dir: str = "./NSGAII_results",
        acq_func: str = "EI",
        alpha: float = 0.8,
        random_state: int = 42,
        mut_prob: float = 0.2,
        crossover_prob: float = 0.9,
        early_stop_rounds: int = 30,
        ga_dataset_dir: str = "../2_Regression Analysis/dataset",
        o2_filter_threshold: float = None,
        max_total_loading: float = _MAX_TOTAL_LOADING_WT,
    ):
        self.base_df             = base_df.copy()
        self.mol_df              = mol_df.copy()
        self.dispatcher          = dispatcher
        self.trainer             = trainer
        self.predictor           = predictor
        self.param_dict          = param_dict
        self.population_size     = population_size
        self.n_generations       = n_generations
        self.output_dir          = output_dir
        self.acq_func            = acq_func
        self.alpha               = alpha
        self.beta                = 1.0 - alpha
        self.random_state        = random_state
        self.mut_prob            = mut_prob
        self.crossover_prob      = crossover_prob
        self.early_stop_rounds   = early_stop_rounds
        self.ga_dataset_dir      = ga_dataset_dir
        self.max_total_loading       = max_total_loading

        # 低活性フィルタの閾値。None の場合は学習データのO2生成速度の中央値を使う
        # （固定値3.0では cocatalyst_v5.csv の104件中11件しか超えず、
        #   Pareto解がほぼ全滅するため）。
        if o2_filter_threshold is None:
            self.o2_filter_threshold = float(self.base_df["O2 rate"].median())
            print(f"[NSGA-II] o2_filter_threshold=None -> 学習データの中央値 "
                  f"{self.o2_filter_threshold:.4f} を使用します")
        else:
            self.o2_filter_threshold = float(o2_filter_threshold)

        random.seed(random_state)
        np.random.seed(random_state)

        self._micromol_table = build_slot_micromol_table()
        self._fitness_cache: dict = {}
        self._musig_cache:   dict = {}  # key -> (mu_o2, sig_o2, mu_co, sig_co, mu_o2_filter)

        os.makedirs(output_dir, exist_ok=True)

        # 重複除外用に学習データのcache_key集合を構築する
        self._training_keys: set = self._build_training_keys(base_df)
        print(f"[NSGA-II] Training keys built: {len(self._training_keys)} samples")

        print("[NSGA-II] Loading best descriptor patterns...")
        self._info_o2 = self._load_best_unc_pattern(dcv_csv_o2, "O2_rate")
        self._info_co = self._load_best_unc_pattern(dcv_csv_co, "CO_selectivity")
        print(f"  O2  pattern={self._info_o2['pattern']}  method={self._info_o2['method']}"
              f"  transform={self._info_o2['transform']}  r2={self._info_o2['r2']:.3f}")
        print(f"  CO  pattern={self._info_co['pattern']}  method={self._info_co['method']}"
              f"  transform={self._info_co['transform']}  r2={self._info_co['r2']:.3f}")

        # O2生成速度の低活性フィルタ: 全モデルタイプの中でベストなもの
        self._info_o2_filter = self._load_best_all_pattern(dcv_csv_o2, "O2_rate")
        print(f"  O2_filter  pattern={self._info_o2_filter['pattern']}"
              f"  method={self._info_o2_filter['method']}"
              f"  transform={self._info_o2_filter['transform']}"
              f"  r2={self._info_o2_filter['r2']:.3f}"
              f"  (threshold={self.o2_filter_threshold})")

        print(f"  [Hard constraint] photocatalyst forced to "
              f"{_PREFERRED_PHOTOCATALYST} in CocatalystIndividual._repair() "
              f"(never generated wrong)")
        print(f"  [Soft penalty] max_total_loading={self.max_total_loading} wt%"
              f"  |  CoOx+Au/Pd deposition-order rule"
              f"  |  multiplier={_SOFT_PENALTY_MULTIPLIER}")

        self._model_o2     = None
        self._model_co     = None
        self._X_train_o2   = None
        self._X_train_co   = None
        self._y_train_o2   = None
        self._y_train_co   = None
        self._cols_o2      = None
        self._cols_co      = None
        self._f_best_o2    = None  # 元スケールでのmax(y_raw)
        self._f_best_co    = None
        self._transform_o2 = None
        self._transform_co = None

        # O2生成速度の低活性フィルタモデル（GP/DKLを含む全プール中のベスト）
        # mu_O2 < o2_filter_threshold のParetoの候補を却下するために使用
        self._model_o2_filter     = None
        self._X_train_o2_filter   = None
        self._y_train_o2_filter   = None
        self._cols_o2_filter      = None
        self._transform_o2_filter = None
        # 注意: self._info_o2_filterは上で既に読み込み済み；ここで上書きしないこと。

    # ----------------------------------------------------------
    def _build_training_keys(self, base_df: pd.DataFrame) -> set:
        """
        全学習サンプルに対するcache_key()値の集合を構築する。

        base_dfは以下のカラムを持つ必要がある:
            photocatalyst
            cocatalyst / loading method  (スラッシュ区切り、逆順)
            1st~4th cocatalyst loading [wt%]
            Solution conditions at PD1/PD2
            timing for Starting Cr Support [h]
            pH conditions at LPR(Au)

        キー形式はCocatalystIndividual.cache_key()を踏襲する:
            (4個のスロットタプルからなるタプル, photocatalyst, ph_condition, cr_timing)

        スロットタプルの形式は、4遺伝子版・5遺伝子版どちらのエンコーディングが
        有効な場合でも整合を保つよう、CocatalystIndividual.decode()から
        実行時に決定する。
        """
        keys = set()

        # CocatalystIndividualの遺伝子エンコーディングバージョンに関わらず
        # このメソッドが正しく動作するよう、ダミーのdecode()呼び出しから
        # スロットタプルの幅を決定する。
        _dummy = CocatalystIndividual()
        _slot_width = len(_dummy.decode()["slots"][0])  # 4（旧）または5（新）
        if _slot_width == 5:
            _NONE_SLOT   = ("None", 0.0, 0.0, "None", "None")
            def _ACTIVE_SLOT(cocat, lw1, method, sol):
                return (cocat, lw1, 0.0, method, sol)
        else:
            _NONE_SLOT   = ("None", 0.0, "None", "None")
            def _ACTIVE_SLOT(cocat, lw1, method, sol):
                return (cocat, lw1, method, sol)

        def _norm(v):
            """欠測/None的な値を文字列'None'に正規化する。"""
            if v is None:
                return "None"
            s = str(v).strip()
            return "None" if s in ("", "nan", "None", "NaN") else s

        suf_cocat  = ["1st cocatalyst", "2nd cocatalyst",
                      "3rd cocatalyst", "4th cocatalyst"]
        suf_method = ["1st method",     "2nd method",
                      "3rd method",     "4th method"]
        suf_wt     = ["1st cocatalyst loading [wt%]",
                      "2nd cocatalyst loading [wt%]",
                      "3rd cocatalyst loading [wt%]",
                      "4th cocatalyst loading [wt%]"]

        # 利用可能なカラムセットを判定する:
        # base_dfは生の形式（cocatalyst / loading methodのスラッシュ区切り
        # カラム）または事前分割済み（1st cocatalyst, 1st method, ...）形式の
        # いずれかで渡されうる。事前分割済みバージョンが必要であり、
        # 存在しなければその場で分割する。
        if "1st cocatalyst" not in base_df.columns:
            def _split_rev(series, n):
                rows = []
                for val in series:
                    s = _norm(val)
                    parts = s.split("/")[::-1] if s != "None" else []
                    parts += ["None"] * (n - len(parts))
                    rows.append(parts[:n])
                return rows
            cocat_rows  = _split_rev(base_df["cocatalyst"],     4)
            method_rows = _split_rev(base_df["loading method"], 4)
        else:
            cocat_rows  = [
                [_norm(row.get(c, "None")) for c in suf_cocat]
                for _, row in base_df.iterrows()
            ]
            method_rows = [
                [_norm(row.get(c, "None")) for c in suf_method]
                for _, row in base_df.iterrows()
            ]

        for idx, (_, row) in enumerate(base_df.iterrows()):
            cocats  = cocat_rows[idx]
            methods = method_rows[idx]

            # スロットごとにwt%をパースする
            wt_vals = []
            for wc in suf_wt:
                raw = row.get(wc, 0.0)
                try:
                    wt_vals.append(float(raw))
                except (ValueError, TypeError):
                    # 例: "Cr_eqmol_Au" -> 0.0として扱う（非数値の特殊値）
                    wt_vals.append(0.0)

            # PD溶液の割り当てを決定する（PDスロットの順にPD1 / PD2）
            pd1_sol  = _norm(row.get("Solution conditions at PD1", "None"))
            pd2_sol  = _norm(row.get("Solution conditions at PD2", "None"))
            pd_count = 0

            slots = []
            for i in range(4):
                cocat  = cocats[i]
                method = methods[i]
                lw_raw = wt_vals[i]

                if cocat == "None":
                    slots.append(_NONE_SLOT)
                    continue

                lw1 = round(lw_raw, 2)

                # Solution: PDスロット順に割り当てる
                sol = "None"
                if "PD" in method or "SPD" in method:
                    pd_count += 1
                    sol = pd1_sol if pd_count == 1 else pd2_sol

                slots.append(_ACTIVE_SLOT(cocat, lw1, method, sol))

            # 4スロットになるようパディング
            while len(slots) < 4:
                slots.append(_NONE_SLOT)

            photocatalyst = _norm(row.get("photocatalyst", "None"))
            ph_cond       = _norm(row.get("pH conditions at LPR(Au)", "None"))
            cr_timing     = _norm(row.get("timing for Starting Cr Support [h]", "None"))

            key = (tuple(slots), photocatalyst, ph_cond, cr_timing)
            keys.add(key)

        return keys

    # ----------------------------------------------------------
    def _load_best_unc_pattern(self, csv_path: str, target: str) -> dict:
        """
        獲得関数モデル用の最良の記述子/モデルを選択する。

        候補: GP/HGP/DKL/DKL2モデルのみ（不確実性を考慮するもの）。YVAEopt_ の行は除く。
        GA記述子も含まれる: GA選択済み記述子が不確実性考慮モデルの中で
        最高のr2を達成すれば、それが選ばれる。

        GAパターンの場合、記述子CSVはga_dataset_dirから読み込まれ、
        選択されたカラムはfit()で使用するためinfo["ga_cols"]に格納される。
        非GAパターンではinfo["ga_cols"] = Noneとなる。
        """
        df       = pd.read_csv(csv_path)
        df       = df[~df["descriptor_pattern"].astype(str).str.startswith(_YVAE_PREFIX)]
        unc_mask = df["method"].str.startswith(tuple(_UNC_PREFIXES), na=False)
        cands    = df[unc_mask]
        if cands.empty:
            raise ValueError(f"[{target}] No GP/HGP/DKL/DKL2 pattern in {csv_path}.")
        best = cands.sort_values("r2", ascending=False).iloc[0]
        info = {
            "pattern":   best["descriptor_pattern"],
            "method":    best["method"],
            "transform": best.get("transform", "normal"),
            "r2":        best["r2"],
            "ga_cols":   None,
        }
        if "GA" in info["pattern"]:
            info["ga_cols"] = self._load_ga_cols(info["pattern"])
            print(f"    [GA descriptor] {info['pattern']}: {len(info['ga_cols'])} selected cols loaded")
        return info

    def _load_best_all_pattern(self, csv_path: str, target: str) -> dict:
        """
        全モデルタイプ（GP/HGP/DKL/DKL2 + tree/SVR/linear。SLOW_MODELSのみ除外）の中から
        最良の記述子/モデルを選択する。

        O2生成速度の低活性フィルタモデル専用に使用される。
        GA記述子も上記と同じga_cols処理で含まれる。
        """
        _SLOW = {"GP_11", "RF"}
        df    = pd.read_csv(csv_path)
        df    = df[~df["descriptor_pattern"].astype(str).str.startswith(_YVAE_PREFIX)]
        cands = df[~df["method"].isin(_SLOW)]
        if cands.empty:
            raise ValueError(f"[{target}] No valid model in {csv_path}.")
        best = cands.sort_values("r2", ascending=False).iloc[0]
        info = {
            "pattern":   best["descriptor_pattern"],
            "method":    best["method"],
            "transform": best.get("transform", "normal"),
            "r2":        best["r2"],
            "ga_cols":   None,
        }
        if "GA" in info["pattern"]:
            info["ga_cols"] = self._load_ga_cols(info["pattern"])
            print(f"    [GA descriptor / filter] {info['pattern']}: {len(info['ga_cols'])} selected cols loaded")
        return info

    def _load_ga_cols(self, pattern: str) -> list:
        """
        GA選択済みのカラムリストをdataset CSVから読み込む。
        CSVには選択された特徴量+目的変数カラムのみが含まれる。
        CSVに存在する非目的変数カラムのリストを返す。
        """
        target_cols = {"O2 rate", "CO selectivity", "O2_rate", "CO_selectivity",
                       "H2 rate", "CO rate", "H2_rate", "CO_rate"}
        csv_path = os.path.join(self.ga_dataset_dir, f"{pattern}.csv")
        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f"[GA cols] Dataset CSV not found: {csv_path}\n"
                f"  Run 03_Variable_Selection_GA.py first."
            )
        df   = pd.read_csv(csv_path, index_col=0, nrows=0)  # header only
        cols = [c for c in df.columns if c not in target_cols]
        return cols

    # ----------------------------------------------------------
    # Transformヘルパー
    # ----------------------------------------------------------
    # クリップ用のイプシロンは01_Regression_Normal.pyのLOG_CLIP_EPS /
    # LOGIT_CLIP_EPSからそのままコピーしている。このファイルの以前のバージョンは
    # 1e-10 (log) と 1e-6 (logit) を使っており、これは01_Regression_Normal.py
    # (1e-6 / 1e-4) と一致していなかった -- クリップ境界付近のy値
    # （例えばCO選択率が0や1に近い場合）では実際の学習ターゲット値がずれてしまい、
    # これはfitの乖離の実在する隠れた原因となる。
    _LOG_CLIP_EPS   = 1e-6
    _LOGIT_CLIP_EPS = 1e-4

    @staticmethod
    def _transform(y: np.ndarray, mode: str) -> np.ndarray:
        if mode == "log":
            return np.log(np.maximum(y, NSGAIIOptimizer._LOG_CLIP_EPS))
        if mode == "logit":
            eps = NSGAIIOptimizer._LOGIT_CLIP_EPS
            return logit(np.clip(y, eps, 1 - eps))
        return y.copy()

    @staticmethod
    def _inv_transform(yt: np.ndarray, mode: str) -> np.ndarray:
        if mode == "log":
            return np.exp(yt)
        if mode == "logit":
            return expit(yt)
        return yt.copy()

    @staticmethod
    def _sigma_to_original(mu_t: np.ndarray, sigma_t: np.ndarray, mode: str) -> np.ndarray:
        """
        Delta法: sigma_orig = sigma_t * |d(inv_transform)/d(mu_t)|
        normal : 1
        log    : exp(mu_t)
        logit  : expit(mu_t) * (1 - expit(mu_t))
        """
        sigma_t = np.maximum(sigma_t, 1e-12)
        if mode == "log":
            return sigma_t * np.exp(mu_t)
        if mode == "logit":
            p = expit(mu_t)
            return sigma_t * p * (1.0 - p)
        return sigma_t

    # ----------------------------------------------------------
    # 獲得関数（元スケール）
    # ----------------------------------------------------------
    def _acq(
        self,
        mu_t: np.ndarray,
        sigma_t: np.ndarray,
        f_best: float,
        transform: str,
    ) -> np.ndarray:
        """
        元スケールでのEIまたはUCB5。
        mu_t / sigma_t: predict_allの出力（変換空間、y_trainスケール）。
        f_best: 元スケールでのmax(y_raw)。
        """
        mu_orig    = self._inv_transform(mu_t, transform)
        sigma_orig = self._sigma_to_original(mu_t, sigma_t, transform)
        sigma_orig = np.maximum(sigma_orig, 1e-12)

        if self.acq_func == "EI":
            Z = (mu_orig - f_best) / sigma_orig
            return (mu_orig - f_best) * norm.cdf(Z) + sigma_orig * norm.pdf(Z)
        else:  # UCB5
            return mu_orig + 5.0 * sigma_orig

    # ----------------------------------------------------------
    # 記述子の前処理
    # ----------------------------------------------------------
    @staticmethod
    def _sanitize_colnames(df: pd.DataFrame) -> pd.DataFrame:
        """
        全ての非英数字文字を'_'に置換してカラム名をリネームする。
        これは、03_Variable_Selection_GA.py / 04_Regression_GA.pyが
        pd.get_dummies()を適用する前にベースのカラム名に対して行う
        カラム名サニタイズ（例: "pH conditions at LPR(Au)" ->
        "pH_conditions_at_LPR_Au_"）をそのまま踏襲するもので、これにより
        ここで生成されるダミーエンコード済み条件カラムが、GA選択済み
        dataset CSVと同じprefix規則を使うようになる。サニタイズされるのは
        カラム「名」（ダミーのprefix）のみであり、カテゴリ「値」は
        触れられない。pd.get_dummies()がそれをそのまま値名に追加するため。

        注記: GA選択済み条件カラムが失われていた実際の根本原因は、
        _filter_ga_cols()がダミーエンコードの「前」に実行されており、
        ダミー形式のga_cols名を生の（まだカテゴリカルのままダミー
        エンコードされていない）カラム名と比較していたためだった --
        これはサニタイズしても絶対にマッチしない。これは
        _filter_ga_cols()を_clean_desc()の後で実行するように移動する
        ことで修正済み。このサニタイズステップと_filter_ga_cols()内の
        正規化マッチングの組み合わせにより、既存のGA選択済みCSVが
        03_Variable_Selection_GA.pyの異なる過去バージョン（prefixのみ
        サニタイズするもの、値を含むダミー名全体を再サニタイズし
        "..._Pure_Water"のようにする新しいもの、という2種類の異なる規則）
        で生成されている事実を両方まとめて処理できる。
        """
        df = df.copy()
        df.columns = [re.sub(r"[^0-9a-zA-Z]", "_", str(c)) for c in df.columns]
        return df

    # 条件カラムのパターン（onikit.reg_common.COND_PATTERNS と同じものを使う）。これらのカラム
    # （担持量、担持方法、溶液条件、LPR の ΔT、Au LPR flag、pH、タイミング、分離方法）は
    # 以下の分散・相関フィルタの対象外とする。
    _COND_PATTERNS = COND_PATTERNS

    @staticmethod
    def _clean_desc(desc_df: pd.DataFrame, skip_corr_filter: bool = False) -> tuple:
        """
        01_Regression_Normal.pyと同一の手順でXを準備する:
          1. 目的変数カラム(O2 rate, CO selectivity)を除去
          2. カラム名をサニタイズ（学習時のダミー命名と一致させる）
          3. カテゴリカル（実験条件）カラムをダミーエンコード
          4. inf/NaNのカラム・分散ゼロのカラムを除去
          5. corr_filter: 記述子カラムのみに対して
             remove_low_variability_features(0.98) +
             remove_highly_correlated_featuresX_new(0.99) を適用
             （_COND_PATTERNSに含まれる条件カラムは対象外）。
             01_Regression_Normal.pyのcorr_filter=Trueブロックと一致させている。
             このステップは以前ここに「欠けていた」ため、fit()は記録された
             DCVのr2を生み出したものより大きく・ノイズが多く・冗長な
             特徴量セットで学習していた -- これは冗長な特徴量に敏感な手法
             （例: DKL/DKL2）でフィットが劣化していた主な原因である
             可能性が非常に高い。

        skip_corr_filter : GA由来のパターン（info["ga_cols"]がNoneでない）では
            Trueにする。GA選択済みのカラムCSVは既に
            03_Variable_Selection_GA.pyでキュレーション済みであり、
            それらのCSVで実際に学習を行うスクリプトである
            04_Regression_GA.pyには、GA選択の上に01_Regression_Normal.pyの
            一律な0.98/0.99 corr_filterに相当する処理が見当たらない。
            ここでも適用すると、GAプロセスが意図的に選んだカラムが
            サイレントに落とされ、それが_filter_ga_cols内で
            「[GA coverage WARNING]」として現れ、GA実行が本来意図した
            特徴量セットより静かに縮小してしまう可能性がある。
        """
        FLT32_MAX = np.finfo(np.float32).max
        target_cols = ["O2 rate", "CO selectivity", "O2_rate", "CO_selectivity",
                       "H2 rate", "CO rate", "H2_rate", "CO_rate"]

        df = desc_df.drop(columns=[c for c in target_cols if c in desc_df.columns],
                          errors="ignore").copy()

        df = NSGAIIOptimizer._sanitize_colnames(df)

        # カテゴリカル（文字列）カラム（担持方法、溶液等）をダミーエンコード
        df = pd.get_dummies(df, drop_first=False)
        for col in df.select_dtypes(include=["uint8", "bool"]).columns:
            df[col] = df[col].astype(int)

        # ダミー変数化の「後」にもサニタイズする。学習側
        # （onikit.reg_common.build_x_y）がget_dummies()の後にも
        # カラム名をサニタイズしているため、これを揃えないとカテゴリ「値」
        # 部分のスペース/記号が残り（例: "..._Pure Water"）、学習時のカラム名
        # （例: "..._Pure_Water"）と一致しなくなる。
        df = NSGAIIOptimizer._sanitize_colnames(df)

        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.where(np.abs(df) <= FLT32_MAX, np.nan)
        df = df.dropna(axis=1)
        df = df.loc[:, df.var() > 1e-12]

        if skip_corr_filter:
            return df.values.astype(float), df.columns.tolist()

        # ---- corr_filter（01_Regression_Normal.pyと同一の閾値・範囲） ----
        cond_cols = [
            c for c in df.columns
            if any(p in c for p in NSGAIIOptimizer._COND_PATTERNS)
        ]
        desc_cols = [c for c in df.columns if c not in cond_cols]
        if desc_cols:
            desc_filtered = remove_low_variability_features(df[desc_cols], threshold=0.98)
            desc_filtered = remove_highly_correlated_featuresX_new(desc_filtered, threshold=0.99)
            df = pd.concat([desc_filtered, df[cond_cols]], axis=1)

        return df.values.astype(float), df.columns.tolist()

    def _align_to_train(self, desc_df: pd.DataFrame, train_cols: list) -> np.ndarray:
        """
        逆解析サンプルの記述子をダミーエンコードし、学習時のカラムに整合させる。
        欠けているダミーカラム（このバッチに存在しない条件）は0にする。
        """
        target_cols = ["O2 rate", "CO selectivity", "O2_rate", "CO_selectivity",
                       "H2 rate", "CO rate", "H2_rate", "CO_rate"]
        df = desc_df.drop(columns=[c for c in target_cols if c in desc_df.columns],
                          errors="ignore").copy()
        df = self._sanitize_colnames(df)
        df = pd.get_dummies(df, drop_first=False)
        for col in df.select_dtypes(include=["uint8", "bool"]).columns:
            df[col] = df[col].astype(int)
        # _clean_desc()と同じく、ダミー変数化の後にもサニタイズして
        # 学習時のカラム名と同じ表記に揃える（詳細は_clean_desc()のコメント参照）。
        df = self._sanitize_colnames(df)

        for c in train_cols:
            if c not in df.columns:
                df[c] = 0.0
        df = df[train_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return df.values.astype(float)

    @staticmethod
    def _norm_key(s: str) -> str:
        """規則に依存しないGAカラムマッチングのためカラム名を正規化する:
        全ての非英数字文字を除去し小文字化する。"""
        return re.sub(r"[^0-9a-zA-Z]", "", str(s)).lower()

    def _filter_ga_cols(self, X: np.ndarray, cols: list, ga_cols: list) -> tuple:
        """
        既にダミーエンコード・クリーニング済みの記述子行列（_clean_descの出力。
        生のdispatcher.generate()の出力ではない）を、GA選択済みカラムに限定する。

        マッチングは完全一致ではなく、正規化されたキー（_norm_key: 全ての
        非英数字文字を除去し小文字化）で行う。これが必要な理由は、既存の
        GA選択済みdataset CSVが全て同じカラム命名規則を使っているわけでは
        ないため -- 保存済みファイルを直接確認して確認済み: 一部
        （例: cocatalyst_v4_RD6_..._DKL2_4_O2_rate_normal.csv）は
        ダミーエンコード前にカラム名の「prefix」のみをサニタイズする
        （値はそのまま: "Solution_conditions_at_PD1_Pure Water"）一方、
        他のもの（例: cocatalyst_v4_RD8_..._DKL2_10_CO_selectivity_logit.csv）は
        pd.get_dummies()後にダミー名「全体」を再サニタイズし、値内の
        スペース/句読点も置換する（"..._Pure_Water"）。両方とも同じ
        正規化キーに畳み込まれるため、これによりどちらのGA選択済みCSVが
        どちらの規則を使ったか事前に知る必要なく、どちらにもマッチする。

        重要: これはダミーエンコードの「後」（すなわち_clean_descの出力上）で
        実行しなければならず、生のdispatcher.generate()出力上ではいけない --
        ga_colsはダミーエンコード済みの名前であり、どんなサニタイズや正規化を
        行っても、まだダミーエンコードされていない生のカテゴリカルカラムとは
        絶対にマッチしない。
        """
        norm_to_actual: dict = {}
        for c in cols:
            key = self._norm_key(c)
            if key in norm_to_actual and norm_to_actual[key] != c:
                print(f"    [GA coverage NOTE] normalized collision: "
                      f"'{norm_to_actual[key]}' and '{c}' both normalize "
                      f"to '{key}' -- keeping the first match.")
                continue
            norm_to_actual[key] = c

        col_idx = {c: i for i, c in enumerate(cols)}
        keep_cols, missing = [], []
        for g in ga_cols:
            actual = norm_to_actual.get(self._norm_key(g))
            if actual is not None:
                keep_cols.append(actual)
            else:
                missing.append(g)
        keep_cols = list(dict.fromkeys(keep_cols))
        keep_idx  = [col_idx[c] for c in keep_cols]

        if missing:
            print(f"    [GA coverage WARNING] {len(missing)}/{len(ga_cols)} "
                  f"GA-selected columns NOT found (even after normalized "
                  f"matching) in cleaned descriptors:")
            for c in missing[:20]:
                print(f"      missing: {c}")
            if len(missing) > 20:
                print(f"      ... and {len(missing) - 20} more")
        else:
            print(f"    [GA coverage] all {len(ga_cols)} GA-selected columns "
                  f"found in cleaned descriptors.")

        return X[:, keep_idx], keep_cols

    # ----------------------------------------------------------
    # Fit
    # ----------------------------------------------------------
    def fit(self) -> None:
        print("\n[NSGA-II] fit(): computing base descriptors and training models...")

        for info_key, y_col, store_attr in [
            ("_info_o2", "O2 rate",        "_o2"),
            ("_info_co", "CO selectivity", "_co"),
        ]:
            info  = getattr(self, info_key)
            print(f"  [{y_col}] pattern={info['pattern']}  method={info['method']}")

            desc  = self.dispatcher.generate(
                info["pattern"], self.mol_df, apply_filter=True
            )

            y_raw = self.base_df[y_col].values.astype(float)
            y_t   = self._transform(y_raw, info["transform"])

            X, cols = self._clean_desc(desc, skip_corr_filter=(info["ga_cols"] is not None))
            # GA記述子: GA選択済みカラムのみに限定する。
            # ga_colsはダミーエンコード済みの名前であるため、
            # _clean_desc()（ダミーエンコード）の「後」に実行しなければ
            # ならない -- _filter_ga_cols()参照。
            if info["ga_cols"] is not None:
                X, cols = self._filter_ga_cols(X, cols, info["ga_cols"])
            X_df    = pd.DataFrame(X, columns=cols)
            y_s     = pd.Series(y_t)

            print(f"    X shape: {X.shape}  y_raw max: {y_raw.max():.4f}")

            model = self.trainer.train_model(
                self.param_dict, info["method"], X_df, y_s, fold=5
            )
            if model is None:
                raise RuntimeError(f"[{y_col}] Model training failed.")

            setattr(self, f"_model{store_attr}",    model)
            setattr(self, f"_X_train{store_attr}",  X)
            setattr(self, f"_y_train{store_attr}",  y_t)
            setattr(self, f"_cols{store_attr}",     cols)
            setattr(self, f"_f_best{store_attr}",   float(y_raw.max()))
            setattr(self, f"_transform{store_attr}", info["transform"])

            self._plot_yy(X, cols, y_t, y_raw, model, info, y_col.replace(" ", "_"))

        # O2生成速度の低活性フィルタモデル
        print(f"\n  [O2 filter] pattern={self._info_o2_filter['pattern']}"
              f"  method={self._info_o2_filter['method']}")
        desc_f = self.dispatcher.generate(
            self._info_o2_filter["pattern"], self.mol_df, apply_filter=True
        )

        y_raw_f = self.base_df["O2 rate"].values.astype(float)
        y_t_f   = self._transform(y_raw_f, self._info_o2_filter["transform"])
        X_f, cols_f = self._clean_desc(desc_f, skip_corr_filter=(self._info_o2_filter["ga_cols"] is not None))
        if self._info_o2_filter["ga_cols"] is not None:
            X_f, cols_f = self._filter_ga_cols(
                X_f, cols_f, self._info_o2_filter["ga_cols"]
            )
        X_df_f      = pd.DataFrame(X_f, columns=cols_f)
        y_s_f       = pd.Series(y_t_f)

        print(f"    X shape: {X_f.shape}")
        model_f = self.trainer.train_model(
            self.param_dict, self._info_o2_filter["method"], X_df_f, y_s_f, fold=5
        )
        if model_f is None:
            raise RuntimeError("[O2 filter] Filter model training failed.")

        self._model_o2_filter     = model_f
        self._X_train_o2_filter   = X_f
        self._y_train_o2_filter   = y_t_f
        self._cols_o2_filter      = cols_f
        self._transform_o2_filter = self._info_o2_filter["transform"]

        self._plot_yy(X_f, cols_f, y_t_f, y_raw_f, model_f,
                      self._info_o2_filter, "O2_rate_filter")

        print("[NSGA-II] fit() complete.\n")

    def _dcv_predict(
        self,
        X: np.ndarray,
        cols: list,
        y_t: np.ndarray,
        method: str,
        outer_fold: int = 20,
        inner_fold: int = 5,
    ) -> np.ndarray:
        """
        01_Regression_Normal.py（reg_frag="DCV"）と同一のDCV予測。
        run_dcv_fold_loopのロジックを使用する:
          - KFold(outer_fold, shuffle=True, random_state=42)
          - fold毎に train_model -> predict_all
          - y_tスケール（変換後）でy_predを返す
        """
        from sklearn.model_selection import KFold

        X_df = pd.DataFrame(X, columns=cols)
        y_s  = pd.Series(y_t, name=method)
        n    = len(y_s)
        y_pred_all = np.full(n, np.nan)

        outer_cv = KFold(
            n_splits=outer_fold, shuffle=True,
            random_state=self.random_state,
        )

        for train_idx, test_idx in outer_cv.split(X_df):
            x_tr = X_df.iloc[train_idx]
            x_te = X_df.iloc[test_idx]
            y_tr = y_s.iloc[train_idx]
            y_te = y_s.iloc[test_idx]

            model_fold = self.trainer.train_model(
                self.param_dict, method, x_tr, y_tr, fold=inner_fold
            )
            if model_fold is None:
                continue

            # predict_all: 01_Regression_Normal.pyと同じ呼び出し
            pred_df, _ = self.predictor.predict_all(
                {method: model_fold},
                [method],
                x_tr, x_te, y_tr,
                y_test=y_te,
                out_std=True,
            )
            y_pred_all[test_idx] = pred_df.iloc[:, 0].values.astype(float)

        return y_pred_all

    def _plot_yy(
        self,
        X: np.ndarray,
        cols: list,
        y_t: np.ndarray,
        y_raw: np.ndarray,
        model,
        info: dict,
        target_name: str,
    ) -> None:
        """
        「Fitting」モード評価（train=test=全データ）用のYYプロット。
        01_Regression_Normal.pyのreg_frag="Fitting"
        (outer_cv=FullFitCV(), outer_fold_number=1) と完全に一致させる。

        重要: これはself.predictor.predict_all()を呼び出す -- このコード
        ベースの他の全ての場所でrun_dcv_fold_loopが使うのと「同じ」
        RegressionResultOutputter -- であり、モデルごとの予測/スケーリング
        式をローカルに再実装するのではない。

        このメソッドの以前のバージョンは、モデルファミリー
        (GP/DKL/DKL2/HGP + 汎用の「else」) ごとに予測式を再実装していた。
        その汎用の分岐はOLS/PLS/RR/LASSO/EN/LSVR/NLSVR/GMR/VBGMRに対して
        「間違って」いた: これらの手法は標準化されたx/yで学習される
        （RegressionModelTrainer.train_model参照）が、汎用分岐は生の
        （標準化されていない）Xに対してmodel.predict()を呼び出し、
        出力を標準化されたyスケールから逆変換することも一切していなかった
        -- GMR/VBGMRについては呼び出しシグネチャ自体が完全に間違っていた
        （model.predict(X)であるべきところmodel.predict(X, input_idx,
        output_idx)ではなかった）。predict_all()に委譲することで、
        この種のバグのクラス全体と、2つの実装が将来ずれていくリスクを、
        全ての手法タイプ（GP/DKL/DKL2/HGP/GMR/VBGMR/linear/SVR/tree）に
        対して一度に排除する。
        """
        from sklearn.metrics import r2_score

        print(f"    [YY] running fitting prediction (train=test=all data)...")

        method = info["method"]
        X_df   = pd.DataFrame(X, columns=cols)
        y_s    = pd.Series(y_t)

        pred_df = self.predictor.predict_all(
            {method: model}, [method],
            X_df, X_df, y_s, y_test=y_s,
            out_std=False,
        )
        pred_t = pred_df[method].values.astype(float)

        valid    = ~pd.isna(pred_t)
        pred_raw = self._inv_transform(pred_t[valid], info["transform"])
        y_obs    = y_raw[valid]
        r2       = r2_score(y_obs, pred_raw)


        plt.rcParams["font.size"] = 18
        fig = plt.figure(figsize=matplotlib.figure.figaspect(1))
        ax  = fig.add_subplot(111)
        ax.scatter(y_obs, pred_raw, alpha=0.8, color="blue")
        lims = [
            min(y_obs.min(), pred_raw.min()) * 0.95,
            max(y_obs.max(), pred_raw.max()) * 1.05,
        ]
        ax.plot(lims, lims, "k-")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xlabel("Actual Y")
        ax.set_ylabel("Predicted Y")
        fig.tight_layout()
        path = os.path.join(
            self.output_dir, f"yyplot_{target_name}_{info['method']}.png"
        )
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"    YY plot saved: {path}  (r2={r2:.3f})")

    # ----------------------------------------------------------
    # バッチfitness評価（高速化A + 高速化B + 並列チャンク）
    # ----------------------------------------------------------
    def _predict_in_batches(self, X_new, X_tr_df, y_tr, model_dict,
                            method_key, cols, min_batch=10):
        """
        NotPSDError（DKLの潜在ベクトルがほぼ重複する場合に発生）を処理するため、
        自動的なサブバッチ分割付きでpredictor.predict_all()を呼び出す。
        """
        import gpytorch
        from gpytorch.utils.errors import NotPSDError as _NotPSDError

        def _try_batch(X_sub):
            X_sub_df = pd.DataFrame(X_sub, columns=cols)
            with gpytorch.settings.cholesky_jitter(1e-2), \
                 gpytorch.settings.fast_pred_var(False):
                mu_df, sig_df = self.predictor.predict_all(
                    model_dict, [method_key],
                    X_tr_df, X_sub_df, y_tr,
                    y_test=None, out_std=True,
                )
            return (mu_df.iloc[:, 0].values.astype(float),
                    sig_df.iloc[:, 0].values.astype(float))

        def _recursive(X_sub):
            try:
                return _try_batch(X_sub)
            except _NotPSDError:
                m = X_sub.shape[0]
                if m <= min_batch:
                    mu_arr, sig_arr = np.zeros(m), np.zeros(m)
                    train_mean = float(y_tr.mean())
                    for k in range(m):
                        try:
                            mu_k, sig_k = _try_batch(X_sub[[k]])
                            mu_arr[k], sig_arr[k] = mu_k[0], sig_k[0]
                        except _NotPSDError:
                            mu_arr[k], sig_arr[k] = train_mean, 0.0
                    return mu_arr, sig_arr
                half = m // 2
                mu1, sig1 = _recursive(X_sub[:half])
                mu2, sig2 = _recursive(X_sub[half:])
                return np.concatenate([mu1, mu2]), np.concatenate([sig1, sig2])

        return _recursive(X_new)

    # ----------------------------------------------------------
    # ハードペナルティルール（decode()のみ；ML予測は不要）
    # ----------------------------------------------------------
    def _compute_soft_penalty_multiplier(self, individuals: list) -> np.ndarray:
        """
        記述子/予測パイプラインに触れることなく、decode()から直接
        2つのソフトルールを評価する。どちらかのルールに違反する個体も
        通常通り生成・評価され続ける；AF_O2とAF_COはゼロに強制されるのでは
        なく、呼び出し元（_evaluate_batch）によって減衰される。ここでの
        違反は1回の突然変異/交叉で有効な高fitness個体に変わりうるため。

        ルールA: 合計担持量 <= self.max_total_loading [wt%]。
        ルールB: CoOx + Au/Pd 担持順序ルール
                (_violates_coox_aupd_deposition_order参照)。

        （以前の光触媒ルールは、現在はCocatalystIndividual._repair()内で
        強制されるハード制約となっており -- 誤って生成されることは
        絶対に無いため、ここではチェックしない。）

        _SOFT_PENALTY_MULTIPLIERからのfloat配列（`individuals`と対応）を
        返す: 違反なしなら1.0、2つのルールのうちちょうど1つ違反なら0.5、
        両方違反なら0.25。
        """
        multiplier = np.ones(len(individuals), dtype=float)
        for i, ind in enumerate(individuals):
            d = ind.decode()

            n_violations = 0
            if _compute_total_loading_wt(d["slots"]) > self.max_total_loading:
                n_violations += 1
            if _violates_coox_aupd_deposition_order(d["slots"]):
                n_violations += 1

            multiplier[i] = _SOFT_PENALTY_MULTIPLIER[n_violations]

        return multiplier

    # ----------------------------------------------------------
    # バッチfitness評価
    # ----------------------------------------------------------
    def _evaluate_batch(self, individuals: list) -> list:
        results   = [None] * len(individuals)
        miss_idx  = []
        miss_inds = []

        for i, ind in enumerate(individuals):
            key = ind.cache_key()
            if key in self._fitness_cache:
                results[i] = self._fitness_cache[key]
            elif key in self._training_keys:
                results[i] = (0.0, 0.0)
                self._fitness_cache[key] = (0.0, 0.0)
            else:
                miss_idx.append(i)
                miss_inds.append(ind)

        if not miss_inds:
            return results

        # ------------------------------------------------------
        # ソフトペナルティ乗数（合計担持量、CoOx/Au-Pd順序）:
        # decode()のみで安価に計算できる。以前の「ハードゼロ」設計とは異なり、
        # 違反する個体も下のMLパイプラインから実際のAF_O2/AF_COを取得する
        # 必要がある（0.5または0.25で減衰させるため）ため、記述子/予測
        # ステップの前でショートサーキットすることはもうできない。
        # （光触媒ルールは現在CocatalystIndividual._repair()内で強制される
        # ハード制約であり、誤って生成されることは絶対に無いため、
        # ここでのペナルティ処理は不要。）
        # ------------------------------------------------------
        penalty_mult = self._compute_soft_penalty_multiplier(miss_inds)

        rows   = [ind.to_row_dict(self._micromol_table) for ind in miss_inds]
        tmp_df = pd.DataFrame(rows)
        tmp_df.index = [f"nsga_{i}" for i in range(len(rows))]

        # O2生成速度
        desc_o2  = self.dispatcher.generate(
            self._info_o2["pattern"], tmp_df, apply_filter=False
        )
        X_o2_new = self._align_to_train(desc_o2, self._cols_o2)
        _, o2_uniq_idx, o2_inv_idx = np.unique(
            X_o2_new, axis=0, return_index=True, return_inverse=True
        )
        X_o2_tr = pd.DataFrame(self._X_train_o2, columns=self._cols_o2)
        mu_o2_u, sig_o2_u = self._predict_in_batches(
            X_o2_new[o2_uniq_idx], X_o2_tr, pd.Series(self._y_train_o2),
            {self._info_o2["method"]: self._model_o2},
            self._info_o2["method"], self._cols_o2,
        )
        mu_o2  = mu_o2_u[o2_inv_idx]
        sig_o2 = sig_o2_u[o2_inv_idx]
        af_o2  = self._acq(mu_o2, sig_o2, self._f_best_o2, self._transform_o2)

        # CO選択率
        desc_co  = self.dispatcher.generate(
            self._info_co["pattern"], tmp_df, apply_filter=False
        )
        X_co_new = self._align_to_train(desc_co, self._cols_co)
        _, co_uniq_idx, co_inv_idx = np.unique(
            X_co_new, axis=0, return_index=True, return_inverse=True
        )
        X_co_tr = pd.DataFrame(self._X_train_co, columns=self._cols_co)
        mu_co_u, sig_co_u = self._predict_in_batches(
            X_co_new[co_uniq_idx], X_co_tr, pd.Series(self._y_train_co),
            {self._info_co["method"]: self._model_co},
            self._info_co["method"], self._cols_co,
        )
        mu_co  = mu_co_u[co_inv_idx]
        sig_co = sig_co_u[co_inv_idx]
        af_co  = self._acq(mu_co, sig_co, self._f_best_co, self._transform_co)

        # O2フィルタ（記述子パターンが同一ならO2記述子を再利用）
        if self._info_o2_filter["pattern"] == self._info_o2["pattern"]:
            X_f_new = self._align_to_train(desc_o2, self._cols_o2_filter)
        else:
            desc_f  = self.dispatcher.generate(
                self._info_o2_filter["pattern"], tmp_df, apply_filter=False
            )
            X_f_new = self._align_to_train(desc_f, self._cols_o2_filter)
        _, f_uniq_idx, f_inv_idx = np.unique(
            X_f_new, axis=0, return_index=True, return_inverse=True
        )
        X_f_tr = pd.DataFrame(self._X_train_o2_filter, columns=self._cols_o2_filter)
        mu_f_u, _ = self._predict_in_batches(
            X_f_new[f_uniq_idx], X_f_tr, pd.Series(self._y_train_o2_filter),
            {self._info_o2_filter["method"]: self._model_o2_filter},
            self._info_o2_filter["method"], self._cols_o2_filter,
        )
        mu_o2_filter_t = mu_f_u[f_inv_idx]
        mu_o2_filter   = self._inv_transform(mu_o2_filter_t, self._transform_o2_filter)
        low_activity   = mu_o2_filter < self.o2_filter_threshold

        for local_i, (orig_i, ind) in enumerate(zip(miss_idx, miss_inds)):
            if low_activity[local_i]:
                fit = (0.0, 0.0)
            else:
                mult = penalty_mult[local_i]
                fit = (float(af_o2[local_i]) * mult, float(af_co[local_i]) * mult)
            results[orig_i] = fit
            key = ind.cache_key()
            self._fitness_cache[key] = fit
            self._musig_cache[key]   = (
                float(mu_o2[local_i]),        float(sig_o2[local_i]),
                float(mu_co[local_i]),        float(sig_co[local_i]),
                float(mu_o2_filter[local_i]),
            )

        return results

    # ----------------------------------------------------------
    # NSGA-II: 非優越ソート（最大化）
    # ----------------------------------------------------------
    @staticmethod
    def _non_dominated_sort(fitnesses: list) -> list:
        n         = len(fitnesses)
        dom_count = [0] * n
        dominated = [[] for _ in range(n)]
        front0    = []

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                fi, fj = fitnesses[i], fitnesses[j]
                if (fi[0] >= fj[0] and fi[1] >= fj[1] and
                        (fi[0] > fj[0] or fi[1] > fj[1])):
                    dominated[i].append(j)
                elif (fj[0] >= fi[0] and fj[1] >= fi[1] and
                        (fj[0] > fi[0] or fj[1] > fi[1])):
                    dom_count[i] += 1
            if dom_count[i] == 0:
                front0.append(i)

        fronts  = [front0]
        current = front0
        rank    = [0] * n
        r       = 0
        while current:
            nxt = []
            for i in current:
                for j in dominated[i]:
                    dom_count[j] -= 1
                    if dom_count[j] == 0:
                        nxt.append(j)
                        rank[j] = r + 1
            if nxt:
                fronts.append(nxt)
            current = nxt
            r += 1
        return rank

    # ----------------------------------------------------------
    # NSGA-II: 混雑度距離
    # ----------------------------------------------------------
    @staticmethod
    def _crowding_distance(fitnesses: list, front: list) -> dict:
        n = len(front)
        if n <= 2:
            return {i: float("inf") for i in front}
        dist = {i: 0.0 for i in front}
        for m in range(len(fitnesses[0])):
            sf   = sorted(front, key=lambda i: fitnesses[i][m])
            dist[sf[0]]  = float("inf")
            dist[sf[-1]] = float("inf")
            fmin = fitnesses[sf[0]][m]
            fmax = fitnesses[sf[-1]][m]
            span = fmax - fmin if fmax != fmin else 1.0
            for k in range(1, n - 1):
                dist[sf[k]] += (
                    fitnesses[sf[k+1]][m] - fitnesses[sf[k-1]][m]
                ) / span
        return dist

    # ----------------------------------------------------------
    # NSGA-II: 環境選択
    # ----------------------------------------------------------
    def _select(
        self, combined: list, combined_fit: list, n_select: int
    ) -> tuple:
        ranks = self._non_dominated_sort(combined_fit)
        front_groups: dict = {}
        for i, r in enumerate(ranks):
            front_groups.setdefault(r, []).append(i)

        selected = []
        for r in sorted(front_groups):
            front = front_groups[r]
            if len(selected) + len(front) <= n_select:
                selected.extend(front)
            else:
                needed  = n_select - len(selected)
                dist    = self._crowding_distance(combined_fit, front)
                by_dist = sorted(front, key=lambda i: dist[i], reverse=True)
                selected.extend(by_dist[:needed])
                break

        return [combined[i] for i in selected], [combined_fit[i] for i in selected]

    # ----------------------------------------------------------
    # NSGA-II: 二者間トーナメント選択
    # ----------------------------------------------------------
    def _tournament(self, pop: list, fits: list, ranks: list) -> list:
        # 有効ランクを割り当てる: fitnessがゼロの個体（フィルタ済み/学習データ
        # との重複）には実在するどのランクよりも厳格に悪いランクを与え、
        # トーナメント選択で親として選ばれることが絶対にないようにする。
        _ZERO    = (0.0, 0.0)
        _INF_RNK = (max(ranks) + 1) if ranks else 1
        eff_rnk  = [
            _INF_RNK if fits[i] == _ZERO else ranks[i]
            for i in range(len(pop))
        ]

        front_groups: dict = {}
        for i, r in enumerate(eff_rnk):
            front_groups.setdefault(r, []).append(i)
        crowding: dict = {}
        for r, front in front_groups.items():
            if r == _INF_RNK:
                # fitnessゼロのグループ: 全ての同点で必ず負けるよう最悪の
                # 混雑度を割り当てる；crowding_distanceは同一点がN回繰り返される
                # 場合には未定義なので、-1.0にハードコードする。
                crowding.update({i: -1.0 for i in front})
            else:
                crowding.update(self._crowding_distance(fits, front))

        parents = []
        for _ in range(self.population_size):
            a, b = random.sample(range(len(pop)), 2)
            ra, rb = eff_rnk[a], eff_rnk[b]
            if ra < rb:
                w = a
            elif ra > rb:
                w = b
            elif crowding.get(a, 0.0) >= crowding.get(b, 0.0):
                w = a
            else:
                w = b
            parents.append(pop[w].clone())
        return parents

    # ----------------------------------------------------------
    # 交叉: 遺伝子レベルでの一様交叉
    # ----------------------------------------------------------
    @staticmethod
    def _crossover_uniform(
        p1: CocatalystIndividual, p2: CocatalystIndividual
    ) -> tuple:
        """
        一様交叉: 各遺伝子を独立に確率0.5で交換する。
        """
        c1, c2 = p1.clone(), p2.clone()
        for i in range(CocatalystIndividual.GENE_LEN):
            if random.random() < 0.5:
                c1.genes[i], c2.genes[i] = c2.genes[i], c1.genes[i]
        c1._repair()
        c2._repair()
        return c1, c2

    @staticmethod
    def _crossover_slot(
        p1: CocatalystIndividual, p2: CocatalystIndividual
    ) -> tuple:
        """
        二点スロット交叉: 連続する範囲の完全なスロットを丸ごと交換する。
        スロットレベルの遺伝子構造を保持し、それぞれの親から無傷の
        スロット構成を受け継いだ子個体を生成する。
        """
        c1, c2 = p1.clone(), p2.clone()
        n  = CocatalystIndividual.N_SLOTS
        s1 = random.randrange(n)
        s2 = random.randrange(n)
        if s1 > s2:
            s1, s2 = s2, s1
        for i in range(s1, s2 + 1):
            for g in range(4):
                idx = i * 4 + g
                c1.genes[idx], c2.genes[idx] = c2.genes[idx], c1.genes[idx]
        b = n * 4
        for g in range(4):
            if random.random() < 0.5:
                c1.genes[b + g], c2.genes[b + g] = c2.genes[b + g], c1.genes[b + g]
        c1._repair()
        c2._repair()
        return c1, c2

    @staticmethod
    def _crossover(
        p1: CocatalystIndividual, p2: CocatalystIndividual
    ) -> tuple:
        """
        一様交叉と二点スロット交叉を50/50で混合する。
        一様交叉はきめ細かい遺伝子の組み合わせを探索し、
        スロット交叉はスロットレベルの構造を保持する。
        """
        if random.random() < 0.5:
            return NSGAIIOptimizer._crossover_uniform(p1, p2)
        return NSGAIIOptimizer._crossover_slot(p1, p2)

    # ----------------------------------------------------------
    # 突然変異: 各遺伝子を独立にランダムリセット
    # ----------------------------------------------------------
    def _mutate(
        self,
        ind: CocatalystIndividual,
    ) -> CocatalystIndividual:
        """
        ランダムリセット変異: 各遺伝子を確率self.mut_probでランダムな
        有効値に置き換える。
        """
        child    = ind.clone()
        N_SLOTS  = CocatalystIndividual.N_SLOTS
        mut_prob = self.mut_prob

        for i in range(N_SLOTS):
            if random.random() < mut_prob:
                child.genes[i*4+0] = random.randrange(CocatalystIndividual.N_COCAT)
            if random.random() < mut_prob:
                child.genes[i*4+1] = random.randrange(CocatalystIndividual.N_LOADING)
            if random.random() < mut_prob:
                cocat   = _SINGLE_COCATS[child.genes[i*4+0]]
                n_meth  = len(_COCAT_METHODS.get(cocat, ["None"]))
                child.genes[i*4+2] = random.randrange(n_meth)
            if random.random() < mut_prob:
                child.genes[i*4+3] = random.randrange(CocatalystIndividual.N_SOL)

        b = N_SLOTS * 4
        if random.random() < mut_prob:
            child.genes[b]   = random.randrange(CocatalystIndividual.N_SLOTS)
        if random.random() < mut_prob:
            child.genes[b+1] = random.randrange(CocatalystIndividual.N_PHOTO)
        if random.random() < mut_prob:
            child.genes[b+2] = random.randrange(CocatalystIndividual.N_PH)
        if random.random() < mut_prob:
            child.genes[b+3] = random.randrange(CocatalystIndividual.N_CR)

        child._repair()
        return child

    # ----------------------------------------------------------
    # MAF: min-max正規化してから重み付き積
    # ----------------------------------------------------------
    def _compute_maf(
        self, af_o2_arr: np.ndarray, af_co_arr: np.ndarray
    ) -> np.ndarray:
        def minmax(x: np.ndarray) -> np.ndarray:
            lo, hi = x.min(), x.max()
            return np.ones_like(x) if hi == lo else (x - lo) / (hi - lo)
        return (
            np.maximum(minmax(af_o2_arr), 1e-12) ** self.alpha *
            np.maximum(minmax(af_co_arr), 1e-12) ** self.beta
        )

    # ----------------------------------------------------------
    # 世代ごとの散布図 + CSV
    # ----------------------------------------------------------
    def _plot_gen(
        self,
        gen: int,
        pop: list,
        fits: list,
        case_name: str,
        history_o2: list,
        history_co: list,
    ) -> None:
        # 世代ごとの出力フォルダ
        gen_dir = os.path.join(self.output_dir, f"Generation{gen}")
        os.makedirs(gen_dir, exist_ok=True)

        af_o2 = np.array([f[0] for f in fits])
        af_co = np.array([f[1] for f in fits])
        base  = f"NSGAII_plot_{case_name}_Gen{gen}"

        # 各個体についてキャッシュからmu/sigmaを取得
        mu_o2_arr  = np.full(len(pop), np.nan)
        sig_o2_arr = np.full(len(pop), np.nan)
        mu_co_arr  = np.full(len(pop), np.nan)
        sig_co_arr = np.full(len(pop), np.nan)
        for i, ind in enumerate(pop):
            ms = self._musig_cache.get(ind.cache_key())
            if ms is not None:
                mu_o2_arr[i], sig_o2_arr[i], mu_co_arr[i], sig_co_arr[i] = ms[:4]

        # --- 線形スケール散布図 (AF_O2 vs AF_CO) ---
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.scatter(af_co, af_o2, color="black", alpha=0.8)
        ax.set_xlabel(f"CO selectivity {self.acq_func}")
        ax.set_ylabel(f"O2 rate {self.acq_func}")
        ax.set_title(f"{case_name} | Gen {gen}")
        fig.tight_layout()
        fig.savefig(os.path.join(gen_dir, base + ".png"), dpi=120)
        plt.close(fig)

        # --- 対数スケール散布図 (AF_O2 vs AF_CO) ---
        log_co = np.log10(np.maximum(af_co, 1e-12))
        log_o2 = np.log10(np.maximum(af_o2, 1e-12))
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.scatter(log_co, log_o2, color="black", alpha=0.8)
        ax.set_xlabel(f"log10(CO selectivity {self.acq_func})")
        ax.set_ylabel(f"log10(O2 rate {self.acq_func})")
        ax.set_title(f"{case_name} | Gen {gen} [log]")
        fig.tight_layout()
        fig.savefig(os.path.join(gen_dir, base + "_log.png"), dpi=120)
        plt.close(fig)

        # --- mu vs sigma散布図 (O2生成速度) ---
        valid = ~np.isnan(sig_o2_arr)
        if valid.any():
            fig, ax = plt.subplots(figsize=(7, 6))
            ax.scatter(sig_o2_arr[valid], mu_o2_arr[valid],
                       color="blue", alpha=0.8)
            ax.set_xlabel(f"Std (O2 rate)")
            ax.set_ylabel(f"Pred mean (O2 rate)")
            ax.set_title(f"Gen {gen} | O2 rate mu vs sigma")
            fig.tight_layout()
            fig.savefig(os.path.join(gen_dir, base + "_musig_O2.png"), dpi=120)
            plt.close(fig)

        # --- mu vs sigma散布図 (CO選択率) ---
        valid = ~np.isnan(sig_co_arr)
        if valid.any():
            fig, ax = plt.subplots(figsize=(7, 6))
            ax.scatter(sig_co_arr[valid], mu_co_arr[valid],
                       color="green", alpha=0.8)
            ax.set_xlabel(f"Std (CO selectivity)")
            ax.set_ylabel(f"Pred mean (CO selectivity)")
            ax.set_title(f"Gen {gen} | CO selectivity mu vs sigma")
            fig.tight_layout()
            fig.savefig(os.path.join(gen_dir, base + "_musig_CO.png"), dpi=120)
            plt.close(fig)

        # --- CSV: 個体ごとのfitness + 助触媒表記 ---
        cocat_strs, method_strs = [], []
        for ind in pop:
            d = ind.decode()
            active = [s for s in d["slots"] if s[0] != "None"]
            cocat_strs.append(
                "/".join(s[0] for s in reversed(active)) if active else ""
            )
            method_strs.append(
                "/".join(s[2] for s in reversed(active)) if active else ""
            )
        pd.DataFrame({
            "cocatalyst":                          cocat_strs,
            "loading_method":                      method_strs,
            f"AF_O2_rate_{self.acq_func}":         af_o2,
            f"AF_CO_selectivity_{self.acq_func}":  af_co,
        }).to_csv(os.path.join(gen_dir, base + ".csv"), index=False)

        # --- 統計CSV: 逐次追記（世代ごとのmax/mean/min） ---
        # gen_dirではなくoutput_dirに書き込むことで、世代を跨いで蓄積する。
        # mode='a'で開き、初回書き込みのみheaderを付けることで、
        # 実行が途中で中断してもファイルが使える状態になる。
        stats_csv = os.path.join(
            self.output_dir, f"NSGAII_fitness_{case_name}_stats.csv"
        )
        nz_mask = (af_o2 > 0.0) | (af_co > 0.0)
        nz_o2   = af_o2[nz_mask]
        nz_co   = af_co[nz_mask]
        n_nz    = int(nz_mask.sum())
        stats_row = pd.DataFrame([{
            "generation":                             gen,
            f"max_AF_O2_{self.acq_func}":             float(af_o2.max()),
            f"mean_AF_O2_{self.acq_func}":            float(nz_o2.mean()) if n_nz > 0 else 0.0,
            f"min_AF_O2_{self.acq_func}":             float(nz_o2.min())  if n_nz > 0 else 0.0,
            f"max_AF_CO_{self.acq_func}":             float(af_co.max()),
            f"mean_AF_CO_{self.acq_func}":            float(nz_co.mean()) if n_nz > 0 else 0.0,
            f"min_AF_CO_{self.acq_func}":             float(nz_co.min())  if n_nz > 0 else 0.0,
            "n_nonzero":                              n_nz,
        }])
        write_header = not os.path.exists(stats_csv)
        stats_row.to_csv(stats_csv, mode="a", header=write_header, index=False)

        # --- fitness履歴: 世代に対するmax/mean/min（世代ごとに上書き） ---
        # 世代を跨いで蓄積するようgen_dirではなくoutput_dirに保存する
        gens = list(range(1, len(history_o2) + 1))
        for target, history, label in [
            ("O2_rate",        history_o2, f"O2 rate {self.acq_func}"),
            ("CO_selectivity", history_co, f"CO selectivity {self.acq_func}"),
        ]:
            arr_max  = [h[0] for h in history]
            arr_mean = [h[1] for h in history]
            arr_min  = [h[2] for h in history]
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.plot(gens, arr_max,  color="red",   label="max")
            ax.plot(gens, arr_mean, color="green",  label="mean")
            ax.plot(gens, arr_min,  color="blue",   label="min")
            ax.set_xlabel("Generation")
            ax.set_ylabel("Fitness")
            ax.set_title(f"{target} | {case_name}")
            ax.legend()
            fig.tight_layout()
            fig.savefig(os.path.join(
                self.output_dir,
                f"NSGAII_fitness_{case_name}_{target}.png"
            ), dpi=120)
            plt.close(fig)

    # ----------------------------------------------------------
    # 全世代プロット
    # ----------------------------------------------------------
    def _plot_all_gen(
        self,
        all_fits: list,
        case_name: str,
        best_fit: tuple = None,   # トップMAF個体の(af_o2, af_co)
    ) -> None:
        n_gens = len(all_fits)
        cmap   = plt.get_cmap("plasma")

        # 線形スケール
        fig, ax = plt.subplots(figsize=(8, 6))
        for g, fits in enumerate(all_fits):
            color = cmap(g / max(n_gens - 1, 1))
            ax.scatter(
                [f[1] for f in fits], [f[0] for f in fits],
                color=[color], alpha=0.8
            )
        if best_fit is not None:
            ax.scatter(
                [best_fit[1]], [best_fit[0]],
                marker="*", s=300, color="black", zorder=5,
                label="Best (MAF max)"
            )
            ax.legend(loc="upper left", fontsize=9)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(1, n_gens))
        sm.set_array([])
        fig.colorbar(sm, ax=ax, label="Generation")
        ax.set_xlabel(f"CO selectivity {self.acq_func}")
        ax.set_ylabel(f"O2 rate {self.acq_func}")
        ax.set_title(f"{case_name} | All Generations")
        fig.tight_layout()
        path = os.path.join(
            self.output_dir, f"NSGAII_plot_{case_name}_AllGen.png"
        )
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  [Plot] All-gen saved: {path}")

        # 対数スケール
        fig, ax = plt.subplots(figsize=(8, 6))
        for g, fits in enumerate(all_fits):
            color  = cmap(g / max(n_gens - 1, 1))
            log_co = np.log10(np.maximum([f[1] for f in fits], 1e-12))
            log_o2 = np.log10(np.maximum([f[0] for f in fits], 1e-12))
            ax.scatter(log_co, log_o2, color=[color], alpha=0.8)
        if best_fit is not None:
            ax.scatter(
                [np.log10(max(best_fit[1], 1e-12))],
                [np.log10(max(best_fit[0], 1e-12))],
                marker="*", s=300, color="black", zorder=5,
                label="Best (MAF max)"
            )
            ax.legend(loc="upper left", fontsize=9)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(1, n_gens))
        sm.set_array([])
        fig.colorbar(sm, ax=ax, label="Generation")
        ax.set_xlabel(f"log10(CO selectivity {self.acq_func})")
        ax.set_ylabel(f"log10(O2 rate {self.acq_func})")
        ax.set_title(f"{case_name} | All Generations [log]")
        fig.tight_layout()
        path_log = os.path.join(
            self.output_dir, f"NSGAII_plot_{case_name}_AllGen_log.png"
        )
        fig.savefig(path_log, dpi=150)
        plt.close(fig)
        print(f"  [Plot] All-gen (log) saved: {path_log}")

    # ----------------------------------------------------------
    # メインのNSGA-IIループ
    # ----------------------------------------------------------
    def run(self, case_name: str) -> pd.DataFrame:
        if self._model_o2 is None or self._model_co is None:
            raise RuntimeError("Call fit() before run().")

        print(f"\n[NSGA-II] {case_name}  acq={self.acq_func}  "
              f"alpha={self.alpha:.1f}  beta={self.beta:.1f}  "
              f"pop={self.population_size}  gens={self.n_generations}")

        pop = [CocatalystIndividual() for _ in range(self.population_size)]
        print(f"  [Gen 0] evaluating initial population...")
        t0      = time.time()
        pop_fit = self._evaluate_batch(pop)
        print(f"  [Gen 0] done in {time.time()-t0:.1f}s | "
              f"cache={len(self._fitness_cache)}")

        all_gen_fits = []
        fitness_history_o2: list = []  # 世代ごとの(max, mean, min)のリスト
        fitness_history_co: list = []

        EARLY_STOP_ROUNDS = self.early_stop_rounds
        _init_o2 = np.array([f[0] for f in pop_fit])
        _init_co = np.array([f[1] for f in pop_fit])
        _nz0     = (_init_o2 > 0.0) | (_init_co > 0.0)
        best_o2_ever = float(_init_o2.max())
        best_co_ever = float(_init_co.max())
        mean_o2_ever = float(_init_o2[_nz0].mean()) if _nz0.any() else 0.0
        mean_co_ever = float(_init_co[_nz0].mean()) if _nz0.any() else 0.0
        no_improve_o2 = 0
        no_improve_co = 0

        for gen in range(1, self.n_generations + 1):
            t_gen = time.time()

            ranks   = self._non_dominated_sort(pop_fit)
            parents = self._tournament(pop, pop_fit, ranks)

            offspring = []
            for i in range(0, len(parents) - 1, 2):
                if random.random() < self.crossover_prob:
                    c1, c2 = self._crossover(parents[i], parents[i + 1])
                else:
                    c1, c2 = parents[i].clone(), parents[i + 1].clone()
                c1 = self._mutate(c1)
                c2 = self._mutate(c2)
                offspring.extend([c1, c2])
            offspring = offspring[:self.population_size]

            # ランダム注入: 探索の多様性を維持し、狭い領域への早期収束を
            # 防ぐため、子個体の一部を新しいランダムな個体に置き換える。
            n_inject = max(1, int(self.population_size * 0.05))
            inj_idx  = random.sample(range(len(offspring)), min(n_inject, len(offspring)))
            for k in inj_idx:
                offspring[k] = CocatalystIndividual()

            off_fit = self._evaluate_batch(offspring)

            pop, pop_fit = self._select(
                pop + offspring, pop_fit + off_fit, self.population_size
            )

            all_gen_fits.append(list(pop_fit))

            af_o2_arr = np.array([f[0] for f in pop_fit])
            af_co_arr = np.array([f[1] for f in pop_fit])

            # fitnessがゼロでない個体のみでmean/minを計算する。
            # fitnessゼロのエントリ（フィルタ済み/学習データとの重複）を
            # 含めると平均がほぼ0に潰れてしまい、実際の改善が見えなくなる。
            nz_mask = (af_o2_arr > 0.0) | (af_co_arr > 0.0)
            nz_o2   = af_o2_arr[nz_mask]
            nz_co   = af_co_arr[nz_mask]
            n_nz    = int(nz_mask.sum())
            mean_o2 = float(nz_o2.mean()) if n_nz > 0 else 0.0
            mean_co = float(nz_co.mean()) if n_nz > 0 else 0.0
            min_o2  = float(nz_o2.min())  if n_nz > 0 else 0.0
            min_co  = float(nz_co.min())  if n_nz > 0 else 0.0

            fitness_history_o2.append((float(af_o2_arr.max()), mean_o2, min_o2))
            fitness_history_co.append((float(af_co_arr.max()), mean_co, min_co))

            self._plot_gen(gen, pop, pop_fit, case_name, fitness_history_o2, fitness_history_co)

            best_o2 = float(af_o2_arr.max())
            best_co = float(af_co_arr.max())
            n_miss  = sum(
                1 for ind in offspring
                if ind.cache_key() not in self._fitness_cache
            )
            print(
                f"  Gen {gen:3d}/{self.n_generations} | "
                f"{time.time()-t_gen:.1f}s | "
                f"cache={len(self._fitness_cache)} | "
                f"miss={n_miss} | nz={n_nz} | "
                f"best_AF_O2={best_o2:.4f} | best_AF_CO={best_co:.4f} | "
                f"mean_AF_O2={mean_o2:.4f} | mean_AF_CO={mean_co:.4f}"
            )

            # Early stopping: 非ゼロ平均・最大値の改善を追跡する。
            # max・mean共にfitnessがゼロでない個体だけで計算する。
            o2_improved = (best_o2 > best_o2_ever) or (mean_o2 > mean_o2_ever)
            co_improved = (best_co > best_co_ever) or (mean_co > mean_co_ever)

            if o2_improved:
                best_o2_ever  = max(best_o2_ever, best_o2)
                mean_o2_ever  = max(mean_o2_ever, mean_o2)
                no_improve_o2 = 0
            else:
                no_improve_o2 += 1

            if co_improved:
                best_co_ever  = max(best_co_ever, best_co)
                mean_co_ever  = max(mean_co_ever, mean_co)
                no_improve_co = 0
            else:
                no_improve_co += 1

            if no_improve_o2 >= EARLY_STOP_ROUNDS and no_improve_co >= EARLY_STOP_ROUNDS:
                print(
                    f"  [Early Stop] No improvement in max or mean of both AF_O2 and AF_CO "
                    f"for {EARLY_STOP_ROUNDS} consecutive generations. "
                    f"Stopped at gen {gen}."
                )
                break

        ranks       = self._non_dominated_sort(pop_fit)
        pareto_idx  = [i for i, r in enumerate(ranks) if r == 0]
        pareto_inds = [pop[i]     for i in pareto_idx]
        pareto_fits = [pop_fit[i] for i in pareto_idx]

        af_o2_arr = np.array([f[0] for f in pareto_fits])
        af_co_arr = np.array([f[1] for f in pareto_fits])
        maf_arr   = self._compute_maf(af_o2_arr, af_co_arr)

        # プロット前にトップMAF個体を特定し、全世代散布図上に
        # マークできるようにする。
        # タイブレーク: 複数の個体が同じ最大MAF値を共有する場合、
        # af_o2が最も高いものを優先する。lexsortのキーは右から左に
        # 適用されるため、(af_o2昇順, maf昇順) -> ソート後の最後の
        # インデックス = maf最大、同点の中ではaf_o2最大。
        best_idx  = int(
            np.lexsort((af_o2_arr, maf_arr))[-1]
        )
        best_fit  = pareto_fits[best_idx]   # (af_o2, af_co)

        self._plot_all_gen(all_gen_fits, case_name, best_fit=best_fit)

        records = []
        for ind, (af_o2, af_co), maf in zip(pareto_inds, pareto_fits, maf_arr):
            d   = ind.decode()
            key = ind.cache_key()
            ms  = self._musig_cache.get(key, (np.nan, np.nan, np.nan, np.nan, np.nan))
            mu_o2, sig_o2, mu_co, sig_co, mu_o2_f = ms

            # --- 助触媒 / 担持方法のスラッシュ文字列 (CoC4/.../CoC1の順) ---
            active_slots = [s for s in d["slots"] if s[0] != "None"]
            cocat_str  = "/".join(s[0] for s in reversed(active_slots)) if active_slots else ""
            method_str = "/".join(s[2] for s in reversed(active_slots)) if active_slots else ""

            # --- スロットごとのwt% (1st..4th。Noneスロットは完全に無視し、
            # 「有効」スロットの担持順のみで割り当てる)。
            # 以前はenumerate(d["slots"])が使われており、これは生の遺伝子
            # 位置にあるNoneスロットも含んでいた。2つの実在助触媒の間に
            # Noneスロットがあると、それ以降の全ラベルが1つずつずれていた。
            wt_cols = {}
            suf = {1: "1st", 2: "2nd", 3: "3rd", 4: "4th"}
            for i, slot in enumerate(active_slots, 1):
                cocat = slot[0]
                lw    = slot[1]
                key_s = f"{suf[i]} cocatalyst loading [wt%]"
                if cocat in _SPD_SET:
                    fixed2 = _SPD_FIXED_LOAD2.get(cocat)
                    if fixed2 is not None:
                        lw2 = fixed2
                    elif cocat == "Ag-CrOx":
                        lw2 = round(
                            lw * (_MOLAR_MASS_SPD2["Ag-CrOx"] / _MOLAR_MASS["Ag"]), 4
                        )
                    else:
                        lw2 = lw
                    wt_cols[key_s] = f"{lw}+{lw2}"
                else:
                    wt_cols[key_s] = lw
            # 未使用スロットをゼロ埋め
            for j in range(len(active_slots) + 1, 5):
                wt_cols[f"{suf[j]} cocatalyst loading [wt%]"] = 0.0

            # --- PD溶液の追跡 ---
            pd1_sol  = ""
            pd2_sol  = ""
            pd_count = 0
            for slot in d["slots"]:
                cocat  = slot[0]
                method = slot[2] if len(slot) == 5 else slot[2]
                sol    = slot[4] if len(slot) == 5 else slot[3]
                if cocat != "None" and ("PD" in method or "SPD" in method):
                    pd_count += 1
                    if pd_count == 1:
                        pd1_sol = sol if sol != "None" else ""
                    elif pd_count == 2:
                        pd2_sol = sol if sol != "None" else ""

            rec = {
                # --- 条件カラム ---
                "photocatalyst":                      d["photocatalyst"],
                "cocatalyst":                         cocat_str,
                "loading method":                     method_str,
                "Solution conditions at PD1":         pd1_sol,
                "Solution conditions at PD2":         pd2_sol,
                "timing for Starting Cr Support [h]": (
                    d["cr_timing"] if d["cr_timing"] != "None" else ""
                ),
                "pH conditions at LPR(Au)": (
                    d["ph_condition"] if d["ph_condition"] != "None" else ""
                ),
                **wt_cols,
                # --- 予測結果 ---
                "mu_O2_rate":                        float(self._inv_transform(
                                                         np.array([mu_o2]), self._transform_o2
                                                     )[0]),
                "sigma_O2_rate":                     float(self._sigma_to_original(
                                                         np.array([mu_o2]),
                                                         np.array([sig_o2]),
                                                         self._transform_o2
                                                     )[0]),
                "mu_O2_rate_filter":                 float(mu_o2_f),
                "mu_CO_selectivity":                 float(self._inv_transform(
                                                         np.array([mu_co]), self._transform_co
                                                     )[0]),
                "sigma_CO_selectivity":              float(self._sigma_to_original(
                                                         np.array([mu_co]),
                                                         np.array([sig_co]),
                                                         self._transform_co
                                                     )[0]),
                f"AF_O2_rate_{self.acq_func}":        float(af_o2),
                f"AF_CO_selectivity_{self.acq_func}": float(af_co),
                "MAF":                               float(maf),
            }
            records.append(rec)

        result_df = (
            pd.DataFrame(records)
            .sort_values("MAF", ascending=False)
            .reset_index(drop=True)
        )

        # 事後フィルタ: 両モデルがO2生成速度を閾値未満と予測したサンプルのみ
        # 除外する。主となる不確実性モデル「または」全プールフィルタモデルの
        # どちらかが閾値以上と予測すれば、そのサンプルは保持される。
        thr = self.o2_filter_threshold
        n_before = len(result_df)
        result_df = result_df[
            (result_df["mu_O2_rate"] >= thr) |
            (result_df["mu_O2_rate_filter"] >= thr)
        ].reset_index(drop=True)
        n_removed = n_before - len(result_df)
        if n_removed > 0:
            print(f"  [Post-filter] removed {n_removed} Pareto samples "
                  f"where both mu_O2_rate and mu_O2_rate_filter "
                  f"< {thr}")
        out_csv = os.path.join(
            self.output_dir, f"NSGAII_pareto_{case_name}.csv"
        )
        result_df.to_csv(out_csv, index=False)
        print(f"  [Result] {len(result_df)} Pareto samples -> {out_csv}")

        # 最良の単一個体（MAF最大）を別のCSVとして保存する。
        best_csv = os.path.join(
            self.output_dir, f"NSGAII_best_{case_name}.csv"
        )
        result_df.iloc[[0]].to_csv(best_csv, index=False)
        print(f"  [Best]   Top-MAF sample -> {best_csv}")

        return result_df