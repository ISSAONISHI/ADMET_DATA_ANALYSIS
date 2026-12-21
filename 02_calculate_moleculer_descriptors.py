"""
01 が取得した TDC 回帰データセットについて、分子記述子を計算する。

記述子の種類（onikit/MolDesCalc.py の実装をそのまま使う）:
    RDKit       RDKit 2D 記述子 (Descriptors._descList, 約210種)
    Mordred     Mordred 全記述子 0D+1D+2D+3D (ignore_3D=False, 1826種)
    MACCSKeys   MACCS keys 167bit
    ECFP1       Morgan fingerprint radius=1, 2048bit
    ECFP2       Morgan fingerprint radius=2, 2048bit
    ECFP3       Morgan fingerprint radius=3, 2048bit
    ECFP4       Morgan fingerprint radius=4, 2048bit
    pymatgen    組成記述子（ネガティブ記述子として意図的に含めている）
    combined    上記すべてを結合

実行:
    python 02_calculate_moleculer_descriptors.py
    python 02_calculate_moleculer_descriptors.py --dataset Caco2_Wang
    python 02_calculate_moleculer_descriptors.py --descriptors RDKit MACCSKeys
    python 02_calculate_moleculer_descriptors.py --nproc 8

入力:
    ./dataset/raw/{dataset}.csv            列: Drug_ID, Drug(SMILES), Y
出力:
    ./dataset/descriptor/{dataset}_{desc}_descriptor.csv
        index = SMILES, 1列目 = Y, 2列目以降 = 記述子（数値列のみ）
    ./dataset/descriptor/_descriptor_shape.csv   計算結果の行数・列数の記録


3D 配座について
---------------
Mordred の 3D 記述子（213種）は分子に 3D 座標が無いと計算できない。
onikit/MolDesCalc.py の mordred_3d_descriptor_calculator() は配座生成を行わないため、
本スクリプト側で ETKDGv3 による配座生成 + MMFF 最適化を行ってから渡している。

既定では、配座生成のために付加した水素を残したまま Mordred に渡す（--remove-hs で取り除ける）。
25分子で比較した結果、これは記述子の数に大きく効く。

    水素を残す   : 3D記述子 213/213 が計算できる（Mordred 全体で 1508 列）
    水素を除く   : 3D記述子  56/213 しか計算できない（Mordred 全体で 1351 列）

3D-MoRSE（Mor01〜Mor32 系）や GRAV 系は、水素を陽に持たない分子では計算に失敗する。
失敗した値は数値型にならないため、後段の select_dtypes(include=["number"]) で列ごと落ちる。

    --remove-hs : 0D/1D/2D 記述子の値が「水素を陽に持たない分子」で計算した値と一致する
                  （onikit の Mordred 2D 計算と同じ値になる）が、3D記述子の大半を失う。

--no-3d を付けると配座生成を省略する（Mordred は ignore_3D=True 相当の結果になり、
3D 記述子の列は計算失敗として落ちる）。
"""

import argparse
import os
import re
import sys

import numpy as np
import pandas as pd
from tqdm import tqdm

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from pymatgen.core import Composition, Element

from onikit import MolDesCalc

RDLogger.DisableLog("rdApp.*")


DATASETS = [
    "Caco2_Wang",
    "Lipophilicity_AstraZeneca",
    "PPBR_AZ",
    "VDss_Lombardo",
    "Half_Life_Obach",
    "Clearance_Hepatocyte_AZ",
    "Clearance_Microsome_AZ",
    "LD50_Zhu",
]

DESCRIPTORS = [
    "RDKit",
    "Mordred",
    "MACCSKeys",
    "ECFP1",
    "ECFP2",
    "ECFP3",
    "ECFP4",
    "pymatgen",
    "combined",
]

# ECFP の radius。MolDesCalc.ecfp_descriptors_batch の nBits 既定値は 2048。
ECFP_RADIUS = {"ECFP1": 1, "ECFP2": 2, "ECFP3": 3, "ECFP4": 4}
ECFP_NBITS = 2048

INPUT_DIR = "./dataset/raw"
OUTPUT_DIR = "./dataset/descriptor"

Y_COLUMN = "Y"
SMILES_COLUMN = "Drug"


# ==================== pymatgen 組成記述子 ====================
# logS_DCV/分子記述子計算.py の pymatgen_composition_descriptors_batch をそのまま使う。
# pymatgenにはSMILESから分子記述子を計算する機能が無いため、
# SMILES -> 分子式(RDKit) -> pymatgen Composition に変換し、
# 構成元素の性質を組成比で重み付けして集約する（xenonpy/matminerの組成記述子と同じ発想）。
# electrical_resistivity は H, N, O, F 等で未定義のため除外している。
PMG_ELEMENT_PROPERTIES = [
    "Z", "atomic_mass", "atomic_radius", "atomic_radius_calculated",
    "van_der_waals_radius", "average_ionic_radius", "X", "row", "group",
    "mendeleev_no", "molar_volume", "melting_point", "boiling_point",
    "thermal_conductivity", "ionization_energy", "electron_affinity",
    "max_oxidation_state", "min_oxidation_state",
]


def _pmg_element_property(el, prop):
    """pymatgenのElementから数値を取り出す。未定義・数値化できない場合はNaN。"""
    try:
        v = getattr(el, prop)
    except Exception:
        return np.nan
    if v is None:
        return np.nan
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def pymatgen_composition_descriptors_batch(mols, desc="pymatgen"):
    """他のMolDesCalcのbatch関数と同じく、1分子1辞書のlistを返す。"""
    comps = []
    for mol in tqdm(mols, desc=desc):
        if mol is None:
            comps.append(None)
            continue
        try:
            comps.append(Composition(CalcMolFormula(mol)))
        except Exception:
            comps.append(None)

    # 列を全分子で揃えるため、データ全体に現れる元素を先に集める
    all_elements = sorted({str(e) for c in comps if c is not None for e in c.elements})

    rows = []
    for c in comps:
        if c is None:
            rows.append({})
            continue

        amounts = {str(e): a for e, a in c.get_el_amt_dict().items()}
        n_atoms = sum(amounts.values())
        fracs = np.array([amounts[e] / n_atoms for e in amounts], dtype=float)
        els = [Element(e) for e in amounts]

        row = {
            "pmg_n_atoms": n_atoms,
            "pmg_n_elements": float(len(amounts)),
            "pmg_molecular_weight": float(c.weight),
        }

        # 元素ごとの原子分率（データ全体に現れる元素すべてについて、無ければ0）
        for e in all_elements:
            row[f"pmg_frac_{e}"] = amounts.get(e, 0.0) / n_atoms

        # 元素の性質を原子分率で重み付けして集約
        for prop in PMG_ELEMENT_PROPERTIES:
            v = np.array([_pmg_element_property(el, prop) for el in els], dtype=float)
            ok = ~np.isnan(v)
            if not ok.any():
                mean = std = vmin = vmax = rng = np.nan
            else:
                w = fracs[ok] / fracs[ok].sum()   # 未定義の元素を除いて重みを正規化
                mean = float(np.sum(w * v[ok]))
                std = float(np.sqrt(np.sum(w * (v[ok] - mean) ** 2)))
                vmin, vmax = float(v[ok].min()), float(v[ok].max())
                rng = vmax - vmin
            row[f"pmg_{prop}_wmean"] = mean
            row[f"pmg_{prop}_wstd"] = std
            row[f"pmg_{prop}_min"] = vmin
            row[f"pmg_{prop}_max"] = vmax
            row[f"pmg_{prop}_range"] = rng

        rows.append(row)
    return rows


# ==================== 3D 配座生成 ====================
def embed_one(mol, seed, keep_hs, max_iters):
    """1分子の配座生成。失敗したら None を返す。"""
    if mol is None:
        return None

    mol_h = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    cid = AllChem.EmbedMolecule(mol_h, params)

    if cid < 0:
        # 既定の距離幾何で埋め込めない分子は、ランダム座標から再試行する
        params = AllChem.ETKDGv3()
        params.randomSeed = seed
        params.useRandomCoords = True
        cid = AllChem.EmbedMolecule(mol_h, params)

    if cid < 0:
        return None

    try:
        AllChem.MMFFOptimizeMolecule(mol_h, maxIters=max_iters)
    except Exception:
        # MMFF のパラメータが割り当てられない分子は、最適化せずに埋め込み座標を使う
        pass

    if keep_hs:
        return mol_h
    try:
        return Chem.RemoveHs(mol_h)   # 配座（重原子の座標）は保持される
    except Exception:
        return mol_h


def generate_3d_mols(mols, seed=42, keep_hs=False, max_iters=500, nproc=1):
    """ETKDGv3 + MMFF で 3D 配座を生成する。"""
    if nproc > 1:
        from joblib import Parallel, delayed
        results = Parallel(n_jobs=nproc)(
            delayed(embed_one)(m, seed, keep_hs, max_iters)
            for m in tqdm(mols, desc=f"3D embedding (nproc={nproc})")
        )
    else:
        results = [embed_one(m, seed, keep_hs, max_iters)
                   for m in tqdm(mols, desc="3D embedding")]

    n_failed = sum(1 for m in results if m is None)
    if n_failed:
        print(f"  [warn] 3D配座の生成に失敗: {n_failed} / {len(mols)} 分子")
    return results


# ==================== Mordred ====================
def mordred_descriptors_batch(mols, nproc=1):
    """onikit/MolDesCalc.py の Calculator(descriptors, ignore_3D=False) をそのまま使う。

    MolDesCalc.mordred_3d_descriptors_batch() は1分子ずつ逐次計算するため、
    数千分子だと現実的な時間で終わらない。計算そのものは同じ Calculator に任せ、
    mordred 自身の並列実行 (Calculator.pandas) を使う。
    nproc=1 のときは MolDesCalc の関数をそのまま呼ぶ。
    """
    if nproc <= 1:
        return MolDesCalc.mordred_3d_descriptors_batch(mols)

    calc = MolDesCalc.mordred_calc_3d
    valid = [m for m in mols if m is not None]
    df = calc.pandas(valid, nproc=nproc, quiet=False)

    # 計算できなかった分子の位置に空の辞書を戻す
    records = df.to_dict("records")
    out, k = [], 0
    for m in mols:
        if m is None:
            out.append({})
        else:
            out.append(records[k])
            k += 1
    return out


# ==================== 記述子の計算 ====================
def calculate_descriptor(name, mols_2d, mols_3d, nproc):
    """記述子名を受け取り、1分子1辞書のlistを返す。"""
    if name == "RDKit":
        return MolDesCalc.rdkit_descriptors_batch(mols_2d)
    if name == "Mordred":
        return mordred_descriptors_batch(mols_3d if mols_3d is not None else mols_2d,
                                         nproc=nproc)
    if name == "MACCSKeys":
        return MolDesCalc.maccs_keys_descriptors_batch(mols_2d)
    if name in ECFP_RADIUS:
        r = ECFP_RADIUS[name]
        return MolDesCalc.ecfp_descriptors_batch(mols_2d, radius=r, nBits=ECFP_NBITS,
                                                 desc=f"{name} (radius={r})")
    if name == "pymatgen":
        return pymatgen_composition_descriptors_batch(mols_2d)
    raise ValueError(f"Unknown descriptor: {name}")


def to_dataframe(records, index, y):
    """1分子1辞書のlistを「index=SMILES, 1列目=Y, 以降=数値記述子」のDataFrameにする。"""
    df = pd.DataFrame(records, index=index)
    # 数値以外の列（mordred の Error オブジェクトなど）を削除する。
    # 1分子でも計算に失敗すると、その記述子は列ごと落ちる（参考コードと同じ挙動）。
    n_before = df.shape[1]
    df = df.select_dtypes(include=["number"])
    n_dropped = n_before - df.shape[1]
    if n_dropped:
        print(f"  [info] 計算に失敗した記述子を削除: {n_dropped} / {n_before} 列")

    # Mordred の MOMI-X/Y/Z（慣性主モーメント）は complex で返る。pandas の
    # select_dtypes(include=["number"]) は complex も数値とみなすため素通りし、
    # CSV には "(3930.5+0j)" という文字列で書かれて読み戻せなくなる。
    # 虚部が 0 とみなせるものは実部に直し、そうでないものは削除する。
    complex_cols = list(df.select_dtypes(include=["complexfloating"]).columns)
    for col in complex_cols:
        vals = df[col].to_numpy()
        if np.allclose(vals.imag, 0.0, atol=1e-8, equal_nan=True):
            df[col] = vals.real
        else:
            df = df.drop(columns=[col])
            print(f"  [info] 虚部が残る複素記述子を削除: {col}")
    if complex_cols:
        print(f"  [info] 複素数で返った記述子を実部に変換: {len(complex_cols)} 列 "
              f"({', '.join(complex_cols[:5])}{' ...' if len(complex_cols) > 5 else ''})")
    df.columns = [str(c) for c in df.columns]
    out = pd.concat([y, df], axis=1)
    out.index.name = "index"
    return out


def unique_columns(df):
    """列名が重複した場合に連番を付けて一意にする（combined 用）。"""
    seen, cols = {}, []
    for c in df.columns:
        if c in seen:
            seen[c] += 1
            cols.append(f"{c}.{seen[c]}")
        else:
            seen[c] = 0
            cols.append(c)
    df.columns = cols
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", nargs="*", default=DATASETS,
                        help=f"対象データセット（既定: 全{len(DATASETS)}件）")
    parser.add_argument("--descriptors", nargs="*", default=DESCRIPTORS,
                        help=f"計算する記述子（既定: {' '.join(DESCRIPTORS)}）")
    parser.add_argument("--indir", default=INPUT_DIR)
    parser.add_argument("--outdir", default=OUTPUT_DIR)
    parser.add_argument("--nproc", type=int, default=1,
                        help="Mordred と 3D 配座生成の並列数")
    parser.add_argument("--seed", type=int, default=42,
                        help="ETKDGv3 の乱数シード")
    parser.add_argument("--remove-hs", action="store_true",
                        help="配座生成で付加した水素を取り除いてから Mordred を計算する"
                             "（3D記述子の大半が計算できなくなる）")
    parser.add_argument("--no-3d", action="store_true",
                        help="3D配座を生成しない（Mordred の3D記述子は計算されない）")
    parser.add_argument("--overwrite", action="store_true",
                        help="既存の出力CSVがあっても計算し直す")
    args = parser.parse_args()

    for name in args.descriptors:
        if name not in DESCRIPTORS:
            raise SystemExit(f"Unknown descriptor: {name}\n選べるのは: {', '.join(DESCRIPTORS)}")

    os.makedirs(args.outdir, exist_ok=True)
    shape_log = []

    for dataset in args.dataset:
        path = os.path.join(args.indir, f"{dataset}.csv")
        if not os.path.exists(path):
            print(f"[Skip] {path} が見つかりません")
            continue

        print(f"\n{'='*70}\n{dataset}\n{'='*70}")
        df_in = pd.read_csv(path)
        if SMILES_COLUMN not in df_in.columns or Y_COLUMN not in df_in.columns:
            print(f"[Skip] {path}: 列 {SMILES_COLUMN} / {Y_COLUMN} がありません")
            continue

        smiles = df_in[SMILES_COLUMN].astype(str).tolist()
        y = pd.Series(df_in[Y_COLUMN].to_numpy(), index=smiles, name=dataset)

        mols_2d = [Chem.MolFromSmiles(s) for s in tqdm(smiles, desc="smiles to mols")]
        n_bad = sum(1 for m in mols_2d if m is None)
        if n_bad:
            print(f"  [warn] SMILES を解釈できなかった分子: {n_bad} / {len(mols_2d)}")

        # Mordred を計算するときだけ 3D 配座を作る
        mols_3d = None
        need_3d = ("Mordred" in args.descriptors or "combined" in args.descriptors)
        if need_3d and not args.no_3d:
            mols_3d = generate_3d_mols(mols_2d, seed=args.seed,
                                       keep_hs=not args.remove_hs,
                                       nproc=args.nproc)

        tables = {}
        targets = [d for d in args.descriptors if d != "combined"]
        if "combined" in args.descriptors:
            # combined は全記述子の結合なので、全部を計算する必要がある
            targets = [d for d in DESCRIPTORS if d != "combined"]

        for desc_name in targets:
            out_path = os.path.join(args.outdir, f"{dataset}_{desc_name}_descriptor.csv")
            if os.path.exists(out_path) and not args.overwrite:
                print(f"[Skip] {out_path} は計算済み（--overwrite で再計算）")
                tables[desc_name] = pd.read_csv(out_path, index_col=0)
                continue

            print(f"\n--- {desc_name} ---")
            records = calculate_descriptor(desc_name, mols_2d, mols_3d, args.nproc)
            table = to_dataframe(records, smiles, y)
            tables[desc_name] = table

            if desc_name in args.descriptors:
                table.to_csv(out_path)
                print(f"  保存: {out_path}  shape={table.shape}")
                shape_log.append({"dataset": dataset, "descriptor": desc_name,
                                  "n_samples": table.shape[0],
                                  "n_features": table.shape[1] - 1})

        if "combined" in args.descriptors:
            print("\n--- combined ---")
            parts = [tables[d].drop(columns=[dataset], errors="ignore")
                     for d in DESCRIPTORS if d != "combined" and d in tables]
            combined = pd.concat([y] + parts, axis=1)
            combined = unique_columns(combined)
            combined.index.name = "index"
            out_path = os.path.join(args.outdir, f"{dataset}_combined_descriptor.csv")
            combined.to_csv(out_path)
            print(f"  保存: {out_path}  shape={combined.shape}")
            shape_log.append({"dataset": dataset, "descriptor": "combined",
                              "n_samples": combined.shape[0],
                              "n_features": combined.shape[1] - 1})

    if shape_log:
        df_shape = pd.DataFrame(shape_log)
        shape_path = os.path.join(args.outdir, "_descriptor_shape.csv")
        if os.path.exists(shape_path):
            prev = pd.read_csv(shape_path)
            df_shape = (pd.concat([prev, df_shape])
                        .drop_duplicates(subset=["dataset", "descriptor"], keep="last"))
        df_shape.to_csv(shape_path, index=False)
        print("\n========== 計算結果 ==========")
        print(df_shape.to_string(index=False))

    print("\n========== Done ==========")


if __name__ == "__main__":
    main()
