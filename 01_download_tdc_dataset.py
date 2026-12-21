"""
TDC ADMET Benchmark Group のうち回帰タスク8件を一括ダウンロードする。

事前準備:
    環境構築は docs/環境構築.md を参照。要点のみ:
        pip install PyTDC --no-deps
        pip install "setuptools<81" huggingface_hub fuzzywuzzy

    ※ 素の `pip install PyTDC` は Windows で失敗する。PyTDC は単一分子の
      データ取得には不要な cellxgene-census / tiledbsoma に依存しており、
      tiledbsoma に Windows 用のビルド済み配布物が無いため
      「Could not find module 'tiledbsoma.dll'」で止まる。
      --no-deps で本体のみ入れ、実際に必要な依存だけ別途入れれば回避できる。
      numpy/pandas/requests/tqdm/scikit-learn/seaborn/openpyxl は
      既存環境にあれば流用される。rdkit はデータ取得だけなら不要。

    ※ Harvard Dataverse が既定の User-Agent を弾く問題には、本スクリプトの
      patch_requests_user_agent() で対処済み。

実行:
    python 01_download_tdc_dataset.py            # ベンチマーク版 + 生データ版
    python 01_download_tdc_dataset.py --raw      # 生データ版のみ
    python 01_download_tdc_dataset.py --benchmark  # ベンチマーク版のみ
    python 01_download_tdc_dataset.py --outdir ./別のフォルダ   # 保存先を変える場合

出力（既定）:
    ./dataset/raw/{dataset}.csv                   全件（02 の入力はこちら）
    ./dataset/benchmark/{dataset}_train_val.csv   公式 scaffold split
    ./dataset/benchmark/{dataset}_test.csv
    ./dataset/benchmark/_summary.csv
    ./dataset/_tdc_cache/                         PyTDC のキャッシュ（再取得可能）
"""

import argparse
import os

import pandas as pd
import requests

# Harvard Dataverse は User-Agent が既定の "python-requests/x.y.z" のままだと
# 403 を返す。PyTDC はステータスコードを確認せずにボディを保存するため、
# 199バイトのHTMLエラーページをTSVとして読み込み
#   ['<!DOCTYPE HTML PUBLIC "-//IETF//DTD HTML 2.0//EN">']
#   Please report this error to contact@tdcommons.ai, thanks!
# で終了する。自動取得クライアントであることを明示するUAを名乗れば通る。
USER_AGENT = "tdc-dataset-downloader/1.0 (research use; PyTDC client)"


def patch_requests_user_agent():
    """requests.get に User-Agent を注入し、異常ステータスで明示的に落とす。"""
    if getattr(requests.get, "_tdc_patched", False):
        return

    original_get = requests.get

    def patched_get(url, **kwargs):
        headers = dict(kwargs.pop("headers", None) or {})
        headers.setdefault("User-Agent", USER_AGENT)
        response = original_get(url, headers=headers, **kwargs)
        if response.status_code != 200:
            raise RuntimeError(
                f"ダウンロード失敗 (HTTP {response.status_code}): {url}\n"
                f"応答の先頭: {response.text[:200]!r}"
            )
        ctype = response.headers.get("content-type", "")
        if "text/html" in ctype:
            raise RuntimeError(
                f"データではなくHTMLが返されました: {url}\n"
                f"Content-Type: {ctype}\n"
                f"応答の先頭: {response.text[:200]!r}"
            )
        return response

    patched_get._tdc_patched = True
    requests.get = patched_get

# (ローダ名, 種別, 日本語ラベル, 単位)
#   種別: 'ADME' は tdc.single_pred.ADME, 'Tox' は tdc.single_pred.Tox
DATASETS = [
    ("Caco2_Wang",             "ADME", "Caco-2細胞透過性",         "cm/s"),
    ("Lipophilicity_AstraZeneca", "ADME", "logD (pH 7.4)",        "log-ratio"),
    ("PPBR_AZ",                "ADME", "血漿タンパク結合率",       "%"),
    ("VDss_Lombardo",          "ADME", "定常状態分布容積",         "L/kg"),
    ("Half_Life_Obach",        "ADME", "終末相半減期",             "hr"),
    ("Clearance_Hepatocyte_AZ","ADME", "肝細胞クリアランス",       "uL/min/10^6 cells"),
    ("Clearance_Microsome_AZ", "ADME", "ミクロソームクリアランス", "mL/min/g"),
    ("LD50_Zhu",               "Tox",  "急性毒性 LD50",            "log(1/(mol/kg))"),
]


def clean_broken_cache(cache_dir, verbose=True):
    """壊れたキャッシュを削除する。

    Dataverse が 403 を返したとき、PyTDC は HTML エラーページをそのまま
    <dataset>.tab として保存する。次回以降は "Found local copy..." と表示して
    その壊れたファイルを読みに行くため、User-Agent を直しても同じ
    エラーが再現し続ける。先に消しておく。
    """
    if not os.path.isdir(cache_dir):
        return 0

    removed = 0
    for fname in sorted(os.listdir(cache_dir)):
        fpath = os.path.join(cache_dir, fname)
        if not os.path.isfile(fpath):
            continue
        try:
            with open(fpath, "rb") as f:
                head = f.read(512)
        except OSError:
            continue

        lowered = head.lstrip().lower()
        is_html = lowered.startswith(b"<!doctype html") or lowered.startswith(b"<html")
        is_tiny = os.path.getsize(fpath) < 1024

        if is_html or is_tiny:
            os.remove(fpath)
            removed += 1
            reason = "HTMLエラーページ" if is_html else "サイズ異常"
            if verbose:
                print(f"[clean] 壊れたキャッシュを削除: {fname} ({reason})")

    return removed


def download_benchmark(outdir):
    """ADMET Benchmark Group 版。公式の scaffold split (train_val / test) 付き。"""
    from tdc.benchmark_group import admet_group

    bench_dir = os.path.join(outdir, "benchmark")
    os.makedirs(bench_dir, exist_ok=True)
    group = admet_group(path=os.path.join(outdir, "_tdc_cache"))

    rows = []
    for name, _kind, label_ja, unit in DATASETS:
        benchmark = group.get(name)
        train_val, test = benchmark["train_val"], benchmark["test"]

        train_val.to_csv(os.path.join(bench_dir, f"{name}_train_val.csv"), index=False)
        test.to_csv(os.path.join(bench_dir, f"{name}_test.csv"), index=False)

        rows.append({
            "dataset": name,
            "property_ja": label_ja,
            "unit": unit,
            "n_train_val": len(train_val),
            "n_test": len(test),
            "n_total": len(train_val) + len(test),
            "y_min": float(train_val["Y"].min()),
            "y_max": float(train_val["Y"].max()),
        })
        print(f"[benchmark] {name:28s} train_val={len(train_val):6d}  test={len(test):5d}")

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(bench_dir, "_summary.csv"), index=False)
    print("\n" + summary.to_string(index=False))
    return summary


def download_raw(outdir):
    """生データ版。全件を1ファイルに保存する(分割は自分で決めたい場合向け)。"""
    from tdc.single_pred import ADME, Tox

    raw_dir = os.path.join(outdir, "raw")
    os.makedirs(raw_dir, exist_ok=True)
    cache = os.path.join(outdir, "_tdc_cache")

    rows = []
    for name, kind, label_ja, unit in DATASETS:
        loader = ADME if kind == "ADME" else Tox
        data = loader(name=name, path=cache)
        df = data.get_data()                      # 列: Drug_ID, Drug (SMILES), Y
        df.to_csv(os.path.join(raw_dir, f"{name}.csv"), index=False)

        rows.append({
            "dataset": name,
            "property_ja": label_ja,
            "unit": unit,
            "n": len(df),
            "n_unique_smiles": int(df["Drug"].nunique()),
            "y_min": float(df["Y"].min()),
            "y_max": float(df["Y"].max()),
        })
        print(f"[raw]       {name:28s} n={len(df):6d}  ({label_ja}, {unit})")

    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(raw_dir, "_summary.csv"), index=False)
    print("\n" + summary.to_string(index=False))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outdir", default="./dataset")
    parser.add_argument("--raw", action="store_true",
                        help="生データ版のみ取得する")
    parser.add_argument("--benchmark", action="store_true",
                        help="ベンチマーク版のみ取得する")
    parser.add_argument("--clean", action="store_true",
                        help="キャッシュを全削除してから取得する")
    args = parser.parse_args()

    try:
        import tdc  # noqa: F401
    except ImportError:
        raise SystemExit(
            "PyTDC が見つかりません。docs/環境構築.md を参照してください:\n"
            "    pip install PyTDC --no-deps\n"
            '    pip install "setuptools<81" huggingface_hub fuzzywuzzy'
        )

    patch_requests_user_agent()
    os.makedirs(args.outdir, exist_ok=True)

    cache_dir = os.path.join(args.outdir, "_tdc_cache")
    if args.clean:
        import shutil
        if os.path.isdir(cache_dir):
            shutil.rmtree(cache_dir)
            print(f"[clean] キャッシュを全削除: {cache_dir}")
    else:
        clean_broken_cache(cache_dir)

    # どちらも指定が無ければ両方取得する
    do_benchmark = args.benchmark or not args.raw
    do_raw = args.raw or not args.benchmark

    if do_benchmark:
        download_benchmark(args.outdir)
    if do_raw:
        download_raw(args.outdir)

    print(f"\n保存先: {os.path.abspath(args.outdir)}")


if __name__ == "__main__":
    main()
