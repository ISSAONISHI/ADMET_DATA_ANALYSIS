# -*- coding: utf-8 -*-
"""
Created on Sat May 31 12:30:19 2025

@author: issa_
"""

import re
import numpy as np
import pandas as pd
from tqdm import tqdm
from scipy.signal import find_peaks
from scipy.fft import rfft, rfftfreq
from pymatgen.core.composition import Composition

FLOAT32_MAX = np.finfo(np.float32).max


class ElementDescriptorCalculator:
    def __init__(self, data: pd.DataFrame, normalize: bool = True):
        self.data = data
        self.normalize = normalize

    def parse_formula(self, formula):
        """化学式文字列を元素辞書に変換する"""
        try:
            comp = Composition(str(formula))
            return {str(el): float(comp[el]) for el in comp}
        except:
            return {}

    def _get_weights(self, d):
        if self.normalize:
            total = sum(d.values())
            if total == 0:
                return None
            return {e: w / total for e, w in d.items()}
        else:
            return d

    def weighted_average(self, d):
        result = {}
        weights = self._get_weights(d)
        if weights is None:
            return result
        for feature in self.data.columns:
            try:
                result[feature] = sum(weights[e] * self.data.at[e, feature] for e in weights)
            except KeyError:
                continue
        return result

    def weighted_variance(self, d):
        result = {}
        weights = self._get_weights(d)
        if weights is None:
            return result
        for feature in self.data.columns:
            try:
                avg = sum(weights[e] * self.data.at[e, feature] for e in weights)
                var = sum(weights[e] * (self.data.at[e, feature] - avg) ** 2 for e in weights)
                result[feature] = var
            except KeyError:
                continue
        return result

    def geometric_mean(self, d):
        result = {}
        weights = self._get_weights(d)
        if weights is None:
            return result
    
        limit = np.finfo(np.float32).max
        for feature in self.data.columns:
            try:
                vals = [self.data.at[e, feature] for e in weights if self.data.at[e, feature] > 0]
                wts = [weights[e] for e in weights if self.data.at[e, feature] > 0]
                if not vals or not wts:
                    continue
    
                log_mean = sum(w * np.log(v) for w, v in zip(wts, vals))
                val = np.exp(log_mean)
    
                # Inf や float32 上限を超えた場合は NaN 扱い
                if np.isinf(val) or val > limit:
                    result[feature] = np.nan
                else:
                    result[feature] = val
            except (KeyError, ValueError, OverflowError, FloatingPointError):
                result[feature] = np.nan
                continue
        return result
    
    
    def harmonic_mean(self, d):
        result = {}
        weights = self._get_weights(d)
        if weights is None:
            return result
    
        limit = np.finfo(np.float32).max
        for feature in self.data.columns:
            try:
                vals = [self.data.at[e, feature] for e in weights if self.data.at[e, feature] > 0]
                wts = [weights[e] for e in weights if self.data.at[e, feature] > 0]
                if not vals or not wts:
                    continue
    
                denom = sum(w / v for w, v in zip(wts, vals))
                if denom <= 0:
                    result[feature] = np.nan
                    continue
    
                hm = sum(wts) / denom
    
                # Inf や float32 上限を超えた場合は NaN 扱い
                if np.isinf(hm) or hm > limit:
                    result[feature] = np.nan
                else:
                    result[feature] = hm
            except (KeyError, ZeroDivisionError, OverflowError, FloatingPointError):
                result[feature] = np.nan
                continue
        return result


    def max_value(self, d):
        result = {}
        for feature in self.data.columns:
            try:
                vals = [
                    self.data.at[e, feature]
                    for e in d
                    if e in self.data.index and not pd.isna(self.data.at[e, feature])
                ]
                if len(vals) == 0:     # ★ 空 or NaN除外
                    continue
                result[feature] = max(vals)
            except KeyError:
                continue
        return result
    
    def min_value(self, d):
        result = {}
        for feature in self.data.columns:
            try:
                vals = [
                    self.data.at[e, feature]
                    for e in d
                    if e in self.data.index and not pd.isna(self.data.at[e, feature])
                ]
                if len(vals) == 0:     # ★ 空 or NaN除外
                    continue
                result[feature] = min(vals)
            except KeyError:
                continue
        return result
    

class CocatalystMolConverter:
    """
    wt% → micromol 変換クラス（最適化版）

    主な改善点:
    - モル質量をキャッシュして Composition() の重複計算を排除
    - apply(axis=1) → リスト内包表記に置き換えて CPython ループオーバーヘッドを削減
    - _resolve_eqmol_placeholders を eqmol 含有行のみに絞り込み
    - None / 'None' の扱いを統一
    """

    _SUFFIXES = {1: '1st', 2: '2nd', 3: '3rd', 4: '4th'}

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self._mm_cache: dict[str, float] = {}

    # ------------------------------------------------------------------ #
    #  ユーティリティ
    # ------------------------------------------------------------------ #

    def _suffix(self, i: int) -> str:
        return self._SUFFIXES[i]

    def _molar_mass(self, formula: str) -> float:
        """モル質量を返す。同一式は再計算しない。"""
        if formula in self._mm_cache:
            return self._mm_cache[formula]
        cleaned = formula.replace('Ox', '').replace('O', '')
        try:
            mm = Composition(cleaned).weight
        except Exception as e:
            raise ValueError(f"無効な化学式: {formula}（解釈後: {cleaned}）") from e
        self._mm_cache[formula] = mm
        return mm

    @staticmethod
    def _is_empty(val) -> bool:
        return val in (None, '', 'None', '0', 0, 'nan')

    # ------------------------------------------------------------------ #
    #  単一エントリの変換
    # ------------------------------------------------------------------ #

    def _convert_entry(
        self,
        formula_str: str,
        wt_str: str,
        row_index,
        catalyst_mass: float,
    ) -> str:
        """
        1行・1列分の変換。
        - 複合式: 'Pt-Cr' / '0.5+0.3'  → '+' 区切りの micromol 文字列
        - eqmol:  '_eqmol_' を含む wt トークンはプレースホルダのまま残す
        """
        if self._is_empty(formula_str) or self._is_empty(wt_str):
            return '0'

        wt_str = str(wt_str).strip()
        formula_str = str(formula_str).strip()

        wt_parts = wt_str.split('+')
        formula_parts = formula_str.split('-')

        if len(wt_parts) != len(formula_parts):
            raise ValueError(
                f"構成数の不一致: {formula_parts} vs {wt_parts}｜index={row_index}"
            )

        results = []
        for f, w in zip(formula_parts, wt_parts):
            f, w = f.strip(), w.strip()
            if '_eqmol_' in w:
                results.append(w)  # プレースホルダはそのまま
            else:
                mm = self._molar_mass(f)
                micromol = (float(w) / 100) * catalyst_mass / mm * 1e6
                results.append(str(round(micromol, 3)))

        return '+'.join(results)

    # ------------------------------------------------------------------ #
    #  eqmol プレースホルダの解決
    # ------------------------------------------------------------------ #

    def _resolve_eqmol_placeholders(self, df: pd.DataFrame) -> None:
        """
        '_eqmol_' を含むセルだけを対象にインプレース解決。
        全行 apply を避けるため mask でフィルタしてから row ループ。
        """
        suffixes = [self._suffix(i) for i in range(1, 5)]
        micromol_cols = [f"{s} cocatalyst loading [micromol]" for s in suffixes]
        cocat_cols = [f"{s} cocatalyst" for s in suffixes]

        for micromol_col in micromol_cols:
            if micromol_col not in df.columns:
                continue

            # eqmol を含む行だけ処理（ここが旧版と比べて最大の改善点）
            mask = df[micromol_col].astype(str).str.contains('_eqmol_', na=False)
            if not mask.any():
                continue

            for idx in df.index[mask]:
                val = str(df.at[idx, micromol_col])
                parts = val.split('+')
                resolved_parts = []

                for part in parts:
                    part = part.strip()
                    if '_eqmol_' not in part:
                        resolved_parts.append(part)
                        continue

                    m = re.match(r'([A-Za-z]+)_eqmol_([A-Za-z]+)', part)
                    if not m:
                        continue  # フォーマット違反は無視

                    _, base = m.groups()

                    # base 元素に対応する micromol を他列から検索
                    resolved = None
                    for cocat_col, mm_col in zip(cocat_cols, micromol_cols):
                        if cocat_col not in df.columns or mm_col not in df.columns:
                            continue
                        cocat_val = df.at[idx, cocat_col]
                        if (
                            isinstance(cocat_val, str)
                            and base in cocat_val.split('-')
                        ):
                            resolved = df.at[idx, mm_col]
                            break

                    if resolved is not None:
                        resolved_parts.append(str(resolved))

                df.at[idx, micromol_col] = '+'.join(resolved_parts)

    # ------------------------------------------------------------------ #
    #  メイン変換
    # ------------------------------------------------------------------ #

    def convert(self) -> pd.DataFrame:
        df = self.df.copy()
        suffixes = [self._suffix(i) for i in range(1, 5)]
        micromol_cols = []

        for suffix in suffixes:
            wt_col = f'{suffix} cocatalyst loading [wt%]'
            formula_col = f'{suffix} cocatalyst'
            micromol_col = f'{suffix} cocatalyst loading [micromol]'
            micromol_cols.append(micromol_col)

            if wt_col not in df.columns or formula_col not in df.columns:
                continue

            # apply(axis=1) → リスト内包表記（apply の行ループ Python オーバーヘッドを回避）
            cat_mass = df.get('Catalyst amount [g]', pd.Series(0.1, index=df.index))
            df[micromol_col] = [
                self._convert_entry(
                    row[formula_col], row[wt_col], idx, cat_mass.at[idx]
                )
                for idx, row in tqdm(
                    df[[formula_col, wt_col]].iterrows(),
                    total=len(df),
                    desc=f'Converting {suffix}',
                    leave=True,
                )
            ]

        # eqmol プレースホルダの解決
        self._resolve_eqmol_placeholders(df)

        # 残骸 '_eqmol_' トークンの末尾削除
        _eqmol_re = re.compile(r'(\+[A-Za-z]+_eqmol_[A-Za-z]+)+$')
        for col in micromol_cols:
            if col not in df.columns:
                continue
            mask = df[col].astype(str).str.contains('_eqmol_', na=False)
            if mask.any():
                df.loc[mask, col] = df.loc[mask, col].apply(
                    lambda x: _eqmol_re.sub('', x) if isinstance(x, str) else x
                )

        # wt% カラム削除
        wt_cols = [f'{suffix} cocatalyst loading [wt%]' for suffix in suffixes]
        df.drop(columns=wt_cols, errors='ignore', inplace=True)

        # light source の直前に micromol 列を移動
        if 'light source' in df.columns:
            cols = df.columns.tolist()
            idx = cols.index('light source')
            for col in reversed(micromol_cols):
                if col in cols:
                    cols.remove(col)
                    cols.insert(idx, col)
            df = df[cols]

        return df
    
    
    
# ============== 記述子計算用の関数 ==============
def norm_token(s):
    if s is None or pd.isna(s):
        return "None"
    s = str(s).strip().replace(" ","")
    if s.lower() in ["","none","nan","0"]:
        return "None"
    if s.lower()=="coox": return "CoOx"
    if s.lower()=="mnox": return "MnOx"
    if s.lower()=="irox": return "IrOx"
    if s.lower()=="crox": return "CrOx"
    return s

def expand_alias(f, ALIAS_MAP):
    return ALIAS_MAP.get(f,[f])

def split_formula_micromol(formula_str, micromol_str):
    f_raw = "" if pd.isna(formula_str) else str(formula_str)
    m_raw = "" if pd.isna(micromol_str) else str(micromol_str)

    f_list = [norm_token(x) for x in re.split(r"[-/]", f_raw) if x]
    m_list = [float(x) if re.match(r"^-?\d+(\.\d+)?$",x) else 0.0
              for x in m_raw.split("+")] if m_raw else []

    if len(m_list) < len(f_list):
        m_list += [0.0]*(len(f_list)-len(m_list))

    return f_list, m_list

def norm(s):
    if s is None or pd.isna(s):
        return "None"
    s = str(s).strip().replace(" ","")
    if s.lower() in ["","none","nan","0"]:
        return "None"
    return s

def split_formula(s):
    return [norm(x) for x in re.split(r"[-/]", str(s)) if x]

def parse_micromol(mic_str, n):
    if mic_str is None or pd.isna(mic_str):
        return [0.0]*n
    vals=[]
    for x in str(mic_str).split("+"):
        try:
            vals.append(float(x))
        except ValueError:
            vals.append(0.0)
    if len(vals) < n:
        vals += [0.0]*(n-len(vals))
    return vals[:n]


# ============== 助触媒スロット ==============
def build_coc_slots(row, MAX_COC, SUF, BASE, CORE_SET):
    slots=[]
    for i in range(1,MAX_COC+1):
        f_list = split_formula(row.get(f"{SUF[i]} cocatalyst"))
        m_list = parse_micromol(
            row.get(f"{SUF[i]} cocatalyst loading [micromol]"),
            len(f_list)
        )
        method = row.get(f"{SUF[i]} method")
        method = method if pd.notna(method) else "None"

        normal_f = BASE
        normal_m = 0.0
        core_f = None
        core_m = 0.0

        for f,m in zip(f_list,m_list):
            if f in CORE_SET:
                core_f = f
                core_m += m
            else:
                normal_f = f
                normal_m += m

        slots.append({
            "formula": normal_f,
            "loading_micromol": normal_m,
            "loading_method": method,
            "core_formula": core_f,
            "core_loading_micromol": core_m,
            "core_only": (core_f is not None and normal_m == 0.0)
        })
    return slots


def calc_stats(vals, use_stats, base_df, idx):
    vals = np.asarray(vals, dtype=float)
    if len(vals) == 0:
        return {s: 0.0 for s in use_stats}

    out = {}
    # ============== 助触媒の担持量・担持方法（集約しない） ==============
    for i, suf in enumerate(["1st", "2nd", "3rd", "4th"], start=1):
        out[f"Coc{i}_loading_micromol"] = (
            base_df.loc[idx, f"{suf} cocatalyst loading [micromol]"]
            if f"{suf} cocatalyst loading [micromol]" in base_df.columns
            else 0.0
        )
        out[f"Coc{i}_loading_method"] = (
            base_df.loc[idx, f"{suf} method"]
            if f"{suf} method" in base_df.columns
            else "None"
        )
    out["WA"] = vals.mean()
    out["WV"] = vals.var()
    out["max"] = vals.max()
    out["min"] = vals.min()

    if np.any(vals > 0):
        out["GM"] = np.exp(np.mean(np.log(vals[vals > 0])))
        out["HM"] = len(vals[vals > 0]) / np.sum(1.0 / vals[vals > 0])
    else:
        out["GM"] = 0.0
        out["HM"] = 0.0

    return out


# ============== CD記述子 ==============
def extract_cd_features(path):
    df = pd.read_csv(path)
    z = df.iloc[:,0].values
    rho = df.iloc[:,1].values
    grad = np.gradient(rho, z)
    peaks,_ = find_peaks(rho)

    fft = np.abs(rfft(rho - rho.mean()))[1:]
    freq = rfftfreq(len(rho))[1:]
    idx = np.argmax(fft) if len(fft)>0 else 0
    n = len(rho)

    return {
        "CD_mean_rho": rho.mean(),
        "CD_std_rho": rho.std(),
        "CD_grad_max": grad.max(),
        "CD_num_peaks": len(peaks),
        "CD_fft_main_amp": fft[idx] if len(fft)>0 else 0.0,
        "CD_fft_main_freq": freq[idx] if len(freq)>0 else 0.0,
        "CD_fft_centroid": (fft*freq).sum()/fft.sum() if fft.sum()!=0 else 0.0,
        "CD_delta_surface_bulk": rho[:n//10].mean() - rho[-n//10:].mean()
    }

def calc_cd(path):
    df = pd.read_csv(path)
    z = df.iloc[:,0].values
    rho = df.iloc[:,1].values
    grad = np.gradient(rho, z)
    peaks,_ = find_peaks(rho)
    fft = np.abs(rfft(rho-rho.mean()))[1:]
    freq = rfftfreq(len(rho))[1:]
    idx = np.argmax(fft) if len(fft)>0 else 0
    n=len(rho)
    return {
        "CD_mean_rho": rho.mean(),
        "CD_std_rho": rho.std(),
        "CD_grad_max": grad.max(),
        "CD_num_peaks": len(peaks),
        "CD_fft_main_amp": fft[idx] if len(fft)>0 else 0.0,
        "CD_fft_main_freq": freq[idx] if len(freq)>0 else 0.0,
        "CD_fft_centroid": (fft*freq).sum()/fft.sum() if fft.sum()!=0 else 0.0,
        "CD_delta_surface_bulk": rho[:n//10].mean()-rho[-n//10:].mean()
    }