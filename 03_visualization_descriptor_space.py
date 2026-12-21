"""
記述子空間の可視化。PCA / t-SNE / サンプル間ユークリッド距離。

データ分割は 04 と共通（admet_common.split_indices）。
PCA と t-SNE は **train で fit し、val / test に適用する**。

    PCA    : sklearn.decomposition.PCA を train で fit し、val / test を transform
    t-SNE  : openTSNE を train で fit し、val / test を embedding.transform() で埋め込む
             （sklearn.manifold.TSNE には transform() が無いため openTSNE を使う）
    距離   : 標準化した記述子ベクトル間のユークリッド距離と |y_i - y_j| の関係
             （logS_DCV/ユークリッド距離出力.py と同じ考え方。参考: https://datachemeng.com/discussion_on_distances_between_samples_in_x_y/）

標準化は train の平均・標準偏差で行う（admet_common.autoscale）。

実行:
    python 03_visualization_descriptor_space.py
    python 03_visualization_descriptor_space.py --dataset Caco2_Wang
    python 03_visualization_descriptor_space.py --dataset Caco2_Wang --descriptors RDKit combined
    python 03_visualization_descriptor_space.py --skip tsne distance

出力:
    ./result/03_descriptor_space/{dataset}/{descriptor}/
        pca_contribution_ratio.png      寄与率・累積寄与率（PC1-PC10）
        pca_score_by_y.png              PC1-PC2、y で色付け
        pca_score_by_split.png          PC1-PC2、train/val/test で色分け
        pca_score.csv                   PC1-PC10 のスコアと split, y
        tsne_by_y.png / tsne_by_split.png / tsne_embedding.csv
        distance_vs_delta_y.png         ユークリッド距離 vs |Delta y|
        preprocess_log.csv              前処理で残った列数
    ./result/03_descriptor_space/_summary.csv
"""

import argparse
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.decomposition import PCA

import admet_common as ac

warnings.filterwarnings("ignore")

OUT_ROOT = "./result/03_descriptor_space"

SPLIT_COLORS = {"train": "tab:blue", "val": "tab:orange", "test": "tab:green"}
N_PC_PLOT = 10

# t-SNE の前段で PCA により次元を落とす（openTSNE の標準的な使い方にあわせる）。
# --tsne-pca-components 0 で無効化できる。
TSNE_PCA_COMPONENTS = 50
TSNE_PERPLEXITY = 30
TSNE_SEED = 42

# 距離計算は n(n-1)/2 組になるので、サンプル数が多いときは無作為抽出する
MAX_SAMPLES_FOR_DISTANCE = 2000


def split_labels(n, train_idx, val_idx, test_idx):
    lab = np.empty(n, dtype=object)
    lab[train_idx] = "train"
    lab[val_idx] = "val"
    lab[test_idx] = "test"
    return lab


def scatter_by_y(xs, ys, y, xlabel, ylabel, title, path, cbar_label):
    plt.rcParams["font.size"] = 16
    plt.figure(figsize=(8, 6))
    sc = plt.scatter(xs, ys, c=y, cmap="viridis", s=14, edgecolors="none")
    cbar = plt.colorbar(sc)
    cbar.set_label(cbar_label)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title, pad=12)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight", dpi=300)
    plt.close()


def scatter_by_split(xs, ys, labels, xlabel, ylabel, title, path):
    plt.rcParams["font.size"] = 16
    plt.figure(figsize=(8, 6))
    for name in ["train", "val", "test"]:
        m = labels == name
        if not m.any():
            continue
        plt.scatter(xs[m], ys[m], s=14, alpha=0.7, edgecolors="none",
                    color=SPLIT_COLORS[name], label=f"{name} (n={int(m.sum())})")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title, pad=12)
    plt.legend(fontsize=12)
    plt.tight_layout()
    plt.savefig(path, bbox_inches="tight", dpi=300)
    plt.close()


# ==============================================================================
# PCA
# ==============================================================================
def run_pca(x_scaled, y, labels, train_idx, outdir, title):
    pca = PCA()
    pca.fit(x_scaled.iloc[train_idx])
    scores = pca.transform(x_scaled)

    n_pc = min(N_PC_PLOT, scores.shape[1])
    ratios = pca.explained_variance_ratio_[:n_pc]
    cum = np.cumsum(pca.explained_variance_ratio_)[:n_pc]

    plt.rcParams["font.size"] = 14
    plt.figure(figsize=(6, 5))
    axis = range(1, n_pc + 1)
    plt.bar(axis, ratios, align="center", color="blue")
    plt.plot(axis, cum, linestyle="-", color="red")
    plt.xlabel("Number of principal components")
    plt.ylabel("Contribution ratio (blue),\nCumulative contribution ratio (red)")
    plt.xticks(list(axis), [f"PC{i}" for i in axis], rotation=90)
    plt.ylim(0.0, 1.0)
    plt.title(title, pad=12)
    plt.savefig(os.path.join(outdir, "pca_contribution_ratio.png"),
                bbox_inches="tight", dpi=300)
    plt.close()

    scatter_by_y(scores[:, 0], scores[:, 1], y, "PC1", "PC2",
                 title, os.path.join(outdir, "pca_score_by_y.png"), cbar_label="y")
    scatter_by_split(scores[:, 0], scores[:, 1], labels, "PC1", "PC2",
                     title, os.path.join(outdir, "pca_score_by_split.png"))

    df = pd.DataFrame(scores[:, :n_pc], columns=[f"PC{i}" for i in axis])
    df.insert(0, "split", labels)
    df.insert(1, "y", y.to_numpy())
    df.to_csv(os.path.join(outdir, "pca_score.csv"), index_label="sample_no")

    return {"pc1_contribution": float(pca.explained_variance_ratio_[0]),
            f"pc1_pc{n_pc}_cumulative": float(cum[-1])}


# ==============================================================================
# t-SNE
# ==============================================================================
def run_tsne(x_scaled, y, labels, train_idx, val_idx, test_idx, outdir, title,
             pca_components=TSNE_PCA_COMPONENTS, seed=TSNE_SEED):
    try:
        from openTSNE import TSNE
    except ImportError:
        print("    [Skip] openTSNE が入っていません（pip install openTSNE）")
        return {}

    X = x_scaled.to_numpy(dtype=float)

    # t-SNE の前段で次元を落とす（train で fit した PCA を使う）
    if pca_components and X.shape[1] > pca_components:
        pre = PCA(n_components=pca_components, random_state=seed)
        pre.fit(X[train_idx])
        X = pre.transform(X)

    n_train = len(train_idx)
    perplexity = min(TSNE_PERPLEXITY, max(5, (n_train - 1) // 3))

    tsne = TSNE(perplexity=perplexity, metric="euclidean",
                random_state=seed, verbose=False)
    embedding_train = tsne.fit(X[train_idx])

    emb = np.empty((X.shape[0], 2), dtype=float)
    emb[train_idx] = np.asarray(embedding_train)
    for idx in (val_idx, test_idx):
        if len(idx):
            emb[idx] = np.asarray(embedding_train.transform(X[idx]))

    scatter_by_y(emb[:, 0], emb[:, 1], y, "t-SNE 1", "t-SNE 2",
                 title, os.path.join(outdir, "tsne_by_y.png"), cbar_label="y")
    scatter_by_split(emb[:, 0], emb[:, 1], labels, "t-SNE 1", "t-SNE 2",
                     title, os.path.join(outdir, "tsne_by_split.png"))

    df = pd.DataFrame(emb, columns=["tsne_1", "tsne_2"])
    df.insert(0, "split", labels)
    df.insert(1, "y", y.to_numpy())
    df.to_csv(os.path.join(outdir, "tsne_embedding.csv"), index_label="sample_no")

    return {"tsne_perplexity": perplexity}


# ==============================================================================
# サンプル間ユークリッド距離
# ==============================================================================
def run_distance(x_scaled, y, outdir, title, seed=ac.RANDOM_SEED,
                 max_samples=MAX_SAMPLES_FOR_DISTANCE):
    n = len(y)
    if n < 3:
        return {}

    sub = np.arange(n)
    if n > max_samples:
        rng = np.random.default_rng(seed)
        sub = np.sort(rng.choice(n, size=max_samples, replace=False))

    X = x_scaled.to_numpy(dtype=float)[sub]
    y_np = y.to_numpy(dtype=float)[sub]

    dist = pdist(X, metric="euclidean")
    delta_y = pdist(y_np.reshape(-1, 1), metric="cityblock")
    rho, _ = spearmanr(dist, delta_y)

    plt.rcParams["font.size"] = 16
    plt.figure(figsize=(8, 6))
    plt.scatter(dist, delta_y, color="blue", s=3, alpha=0.2, edgecolors="none")
    plt.xlabel("Euclidean Distance")
    plt.ylabel("|Delta Y|")
    plt.grid(True)
    plt.title(f"{title}\nSpearman rho = {rho:.3f} (n={len(sub)}, pairs={len(dist)})",
              fontsize=13, pad=12)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "distance_vs_delta_y.png"),
                bbox_inches="tight", dpi=300)
    plt.close()

    return {"distance_spearman_rho": float(rho),
            "distance_n_samples": int(len(sub)),
            "distance_n_pairs": int(len(dist))}


# ==============================================================================
# main
# ==============================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", nargs="*", default=ac.DATASETS)
    parser.add_argument("--descriptors", nargs="*", default=ac.DESCRIPTORS)
    parser.add_argument("--outdir", default=OUT_ROOT)
    parser.add_argument("--seed", type=int, default=ac.RANDOM_SEED)
    parser.add_argument("--skip", nargs="*", default=[],
                        choices=["pca", "tsne", "distance"],
                        help="計算を省略する項目")
    parser.add_argument("--tsne-pca-components", type=int, default=TSNE_PCA_COMPONENTS,
                        help="t-SNE の前段 PCA の次元数（0 で無効）")
    parser.add_argument("--max-samples-distance", type=int, default=MAX_SAMPLES_FOR_DISTANCE,
                        help="距離計算に使うサンプル数の上限")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    summary = []

    for dataset in args.dataset:
        for descriptor in args.descriptors:
            x, y, _smiles = ac.load_descriptor_table(dataset, descriptor)
            if x is None:
                print(f"[Skip] {dataset} / {descriptor}: 記述子CSVがありません")
                continue

            print(f"\n{'='*70}\n{dataset} / {descriptor}  (n={len(y)}, x={x.shape[1]})\n{'='*70}")
            train_idx, val_idx, test_idx = ac.split_indices(len(y), seed=args.seed)
            x_f, log = ac.preprocess(x, train_idx)
            if x_f.shape[1] < 2:
                print("    [Skip] 前処理後の記述子が2列未満です")
                continue

            x_scaled = ac.autoscale(x_f, train_idx)
            labels = split_labels(len(y), train_idx, val_idx, test_idx)

            outdir = os.path.join(args.outdir, dataset, descriptor)
            os.makedirs(outdir, exist_ok=True)
            pd.DataFrame([log]).to_csv(os.path.join(outdir, "preprocess_log.csv"), index=False)

            title = f"{dataset} / {descriptor}"
            row = {"dataset": dataset, "descriptor": descriptor,
                   "n_samples": len(y), "n_train": len(train_idx),
                   "n_val": len(val_idx), "n_test": len(test_idx),
                   "n_features_input": log["n_features_input"],
                   "n_features_used": log["n_features_output"]}

            if "pca" not in args.skip:
                print("    PCA ...")
                row.update(run_pca(x_scaled, y, labels, train_idx, outdir, title))
            if "tsne" not in args.skip:
                print("    t-SNE ...")
                row.update(run_tsne(x_scaled, y, labels, train_idx, val_idx, test_idx,
                                    outdir, title,
                                    pca_components=args.tsne_pca_components,
                                    seed=args.seed))
            if "distance" not in args.skip:
                print("    Euclidean distance ...")
                row.update(run_distance(x_scaled, y, outdir, title, seed=args.seed,
                                        max_samples=args.max_samples_distance))

            summary.append(row)
            print(f"    -> {outdir}")

    if summary:
        df = pd.DataFrame(summary)
        path = os.path.join(args.outdir, "_summary.csv")
        if os.path.exists(path):
            prev = pd.read_csv(path)
            df = (pd.concat([prev, df])
                  .drop_duplicates(subset=["dataset", "descriptor"], keep="last"))
        df.to_csv(path, index=False, encoding="utf-8-sig")
        print("\n========== summary ==========")
        print(df.to_string(index=False))

    print("\n========== Done ==========")


if __name__ == "__main__":
    main()
