"""
回帰分析。train : val : test = 7 : 1.5 : 1.5。

    train : モデルの学習（ハイパーパラメータは train 内の 5-fold CV で選ぶ）
    val   : 最良の回帰手法の選択（r2 が最大の手法）
    test  : 最終評価

val は手法の選択にのみ使い、学習には使わない。test を評価するモデルは train だけで
学習したものをそのまま使う（train+val での再学習はしない）。

データ分割と前処理は 03 と共通（admet_common）。

回帰手法（onikit/BasicFuncion.py の expand_calc_methods で展開）:
    1290 件未満 : lr + svr + dt + gpr_light + gmr から GP_11 を除いた 24 手法
                  OLS, PLS, RR, LASSO, EN, LSVR, NLSVR, DT, RF, XGB, LGBM, GBDT, ET,
                  GP_0, GP_1, GP_2, GP_5, GP_6, GP_7, GP_8, GP_9, GP_10, GMR, VBGMR
    1290 件以上 : OLS, PLS, RR, NLSVR, LGBM, DT の 6 手法
                  （GPR は O(n^3)、GMR の cv_bo・RF・XGB・GBDT・ET も重いため除外）

実行:
    python 04_regression_analysis.py --dataset Caco2_Wang --descriptors RDKit
    python 04_regression_analysis.py --dataset Caco2_Wang
    python 04_regression_analysis.py                      # 全データセット・全記述子
    python 04_regression_analysis.py --methods OLS PLS RR # 手法を直接指定する

出力:
    ./result/04_regression/{dataset}/{descriptor}/
        evaluation_train.csv / evaluation_val.csv / evaluation_test.csv
        predicted.csv            split, y, 各手法の予測値
        method_status.csv        手法ごとの成否・所要時間
        preprocess_log.csv
        yyplot/yyplot_{method}_{split}.png
    ./result/04_regression/_summary.csv     (dataset, descriptor) ごとの最良手法と test 評価
"""

import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd

import admet_common as ac
from onikit import config as cfg
from onikit.BasicFuncion import HyperParameterDictMaker
from onikit.machine_learning_pipeline import RegressionModelTrainer, RegressionResultOutputter
from onikit.result_maker import RegressionEvaluator, YYPlotmaker

warnings.filterwarnings("ignore")

OUT_ROOT = "./result/04_regression"
SELECTION_METRIC = "r2"      # val でこの指標が最大の手法を選ぶ


def evaluate_split(y_true, pred_df, methods, yyplot_folder, split_name, make_plot=True):
    """1つの split について r2 / RMSE / MAE を計算し、yy プロットを保存する。"""
    evaluator = RegressionEvaluator()
    plotter = YYPlotmaker()
    for method in methods:
        if method not in pred_df.columns:
            continue
        pred = pd.to_numeric(pred_df[method], errors="coerce")
        if pred.isna().any():
            continue
        evaluator.evaluate(y_true, pred, method)
        if make_plot:
            plotter.plot(y_true, pred, method=method, yyplot_folder=yyplot_folder,
                         plot_name=f"yyplot_{method}_{split_name}")
    return evaluator.df


def run_one(dataset, descriptor, args):
    x, y, smiles = ac.load_descriptor_table(dataset, descriptor)
    if x is None:
        print(f"[Skip] {dataset} / {descriptor}: 記述子CSVがありません")
        return None

    n = len(y)
    print(f"\n{'='*70}\n{dataset} / {descriptor}  (n={n}, x={x.shape[1]})\n{'='*70}")

    train_idx, val_idx, test_idx = ac.split_indices(n, seed=args.seed)
    x_f, log = ac.preprocess(x, train_idx)
    if x_f.shape[1] < 1:
        print("    [Skip] 前処理後に記述子が残りませんでした")
        return None

    x_train, x_val, x_test = x_f.iloc[train_idx], x_f.iloc[val_idx], x_f.iloc[test_idx]
    y_train, y_val, y_test = y.iloc[train_idx], y.iloc[val_idx], y.iloc[test_idx]

    methods = args.methods if args.methods else ac.methods_for(n)
    print(f"    手法 ({len(methods)}): {', '.join(methods)}")

    param_dict = HyperParameterDictMaker(
        cfg.DT_ESTIMATORS, cfg.DT_MAX_DEPTH, cfg.PLS_MAX_COMPONENTS, cfg.GMM_MAX_COMPONENTS,
        args.n_jobs, args.seed, max_depth_cv=cfg.MAX_DEPTH_CV,
    )

    outdir = os.path.join(args.outdir, dataset, descriptor)
    yyplot_folder = os.path.join(outdir, "yyplot")
    os.makedirs(outdir, exist_ok=True)
    pd.DataFrame([log]).to_csv(os.path.join(outdir, "preprocess_log.csv"), index=False)

    trainer = RegressionModelTrainer()
    predictor = RegressionResultOutputter()

    pred_train = pd.DataFrame(index=x_train.index)
    pred_val = pd.DataFrame(index=x_val.index)
    pred_test = pd.DataFrame(index=x_test.index)
    status = []
    ok_methods = []

    for method in methods:
        t0 = time.time()
        try:
            model = trainer.train_model(param_dict, method, x_train, y_train, ac.INNER_FOLD)
            if model is None:
                raise RuntimeError("train_model returned None (./train_model_error.log を参照)")

            md, mk = {method: model}, [method]
            p_train = predictor.predict_all(md, mk, x_train, x_train, y_train, y_train)
            p_val = predictor.predict_all(md, mk, x_train, x_val, y_train, y_val)
            p_test = predictor.predict_all(md, mk, x_train, x_test, y_train, y_test)

            for dst, src in ((pred_train, p_train), (pred_val, p_val), (pred_test, p_test)):
                vals = pd.to_numeric(pd.Series(np.ravel(src[method].to_numpy()),
                                               index=dst.index), errors="coerce")
                if not np.isfinite(vals.to_numpy(dtype=float)).all():
                    raise RuntimeError("prediction contains NaN or inf")
                dst[method] = vals

            ok_methods.append(method)
            status.append({"method": method, "status": "done", "message": "",
                           "seconds": round(time.time() - t0, 2)})
            print(f"    [done] {method}  ({time.time() - t0:.1f}s)")

        except Exception as e:
            for dst in (pred_train, pred_val, pred_test):
                dst.drop(columns=[method], errors="ignore", inplace=True)
            status.append({"method": method, "status": "failed",
                           "message": f"{type(e).__name__}: {e}",
                           "seconds": round(time.time() - t0, 2)})
            print(f"    [FAILED] {method}: {type(e).__name__}: {e}")

        # 途中で止めたときにどこまで進んだか分かるよう、手法ごとに書き出す
        pd.DataFrame(status).to_csv(os.path.join(outdir, "method_status.csv"), index=False)

    pd.DataFrame(status).to_csv(os.path.join(outdir, "method_status.csv"), index=False)
    if not ok_methods:
        print("    [Skip] 成功した手法がありません")
        return None

    eval_train = evaluate_split(y_train, pred_train, ok_methods, yyplot_folder, "train",
                                make_plot=not args.no_plot)
    eval_val = evaluate_split(y_val, pred_val, ok_methods, yyplot_folder, "val",
                              make_plot=not args.no_plot)
    eval_test = evaluate_split(y_test, pred_test, ok_methods, yyplot_folder, "test",
                               make_plot=not args.no_plot)

    eval_train.to_csv(os.path.join(outdir, "evaluation_train.csv"))
    eval_val.to_csv(os.path.join(outdir, "evaluation_val.csv"))
    eval_test.to_csv(os.path.join(outdir, "evaluation_test.csv"))

    # 予測値を1ファイルにまとめる
    frames = []
    for split_name, idx, y_s, pred in (("train", train_idx, y_train, pred_train),
                                       ("val", val_idx, y_val, pred_val),
                                       ("test", test_idx, y_test, pred_test)):
        f = pred.copy()
        f.insert(0, "y", y_s.to_numpy())
        f.insert(0, "split", split_name)
        f.insert(0, "SMILES", smiles[idx])
        frames.append(f)
    pd.concat(frames).to_csv(os.path.join(outdir, "predicted.csv"), index_label="sample_no")

    # --- val で最良手法を選び、その test 評価を記録する ---
    best = eval_val[SELECTION_METRIC].astype(float).idxmax()
    print(f"    最良手法 (val {SELECTION_METRIC}): {best}")
    print(f"      val : r2={eval_val.loc[best,'r2']}, RMSE={eval_val.loc[best,'RMSE']}, MAE={eval_val.loc[best,'MAE']}")
    print(f"      test: r2={eval_test.loc[best,'r2']}, RMSE={eval_test.loc[best,'RMSE']}, MAE={eval_test.loc[best,'MAE']}")

    row = {
        "dataset": dataset, "descriptor": descriptor,
        "n_samples": n, "n_train": len(train_idx), "n_val": len(val_idx), "n_test": len(test_idx),
        "n_features_input": log["n_features_input"], "n_features_used": log["n_features_output"],
        "n_methods_tried": len(methods), "n_methods_ok": len(ok_methods),
        "best_method": best,
        "val_r2": eval_val.loc[best, "r2"], "val_RMSE": eval_val.loc[best, "RMSE"],
        "val_MAE": eval_val.loc[best, "MAE"],
        "test_r2": eval_test.loc[best, "r2"], "test_RMSE": eval_test.loc[best, "RMSE"],
        "test_MAE": eval_test.loc[best, "MAE"],
        "train_r2": eval_train.loc[best, "r2"] if best in eval_train.index else np.nan,
        "total_seconds": round(sum(s["seconds"] for s in status), 1),
    }
    print(f"    -> {outdir}")
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", nargs="*", default=ac.DATASETS)
    parser.add_argument("--descriptors", nargs="*", default=ac.DESCRIPTORS)
    parser.add_argument("--methods", nargs="*", default=None,
                        help="手法を直接指定する（既定は件数に応じて自動で決める）")
    parser.add_argument("--outdir", default=OUT_ROOT)
    parser.add_argument("--seed", type=int, default=ac.RANDOM_SEED)
    parser.add_argument("--n-jobs", type=int, default=-1,
                        help="グリッドサーチなどの並列数")
    parser.add_argument("--no-plot", action="store_true", help="yy プロットを作らない")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    summary = []

    for dataset in args.dataset:
        for descriptor in args.descriptors:
            row = run_one(dataset, descriptor, args)
            if row is None:
                continue
            summary.append(row)

            # 途中で止めても結果が残るよう、1件ごとに書き出す
            df = pd.DataFrame(summary)
            path = os.path.join(args.outdir, "_summary.csv")
            if os.path.exists(path):
                prev = pd.read_csv(path)
                df = (pd.concat([prev, df])
                      .drop_duplicates(subset=["dataset", "descriptor"], keep="last"))
            df.to_csv(path, index=False, encoding="utf-8-sig")

    if summary:
        print("\n========== summary ==========")
        print(pd.DataFrame(summary).to_string(index=False))

    print("\n========== Done ==========")


if __name__ == "__main__":
    main()
