# -*- coding: utf-8 -*-
"""
Created on Sat May 24 19:59:24 2025

@author: Issa Onishi
"""

import os
import pandas as pd
import numpy as np
from sklearn import metrics
import matplotlib.pyplot as plt
import matplotlib.figure as figure
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
plt.rcParams['font.size'] = 20

class YYPlotmaker:
    def plot(self, y, y_pred, method=None, y_name='Y',plot_color='blue',
             label_plot=True, yyplot_folder=None,
             plot_name=None, title_display=False, show_plot=False):
        '''
        Y-Yプロット（予測値 vs 実測値）を生成する。

        Parameters:
        - y: array-like, 実測値
        - y_pred: array-like, 予測値
        - method: str, プロットタイトル用のモデル名
        - yyplot_folder: str, 保存先フォルダパス
        - plot_name: str, ファイル名（拡張子なし）
        - show_plot: bool, プロットを表示するかどうか
        '''
        plt.rcParams['font.size'] = 20
        plt.figure(figsize=figure.figaspect(1))
        plt.scatter(y, y_pred, color=plot_color, alpha=0.8, edgecolors='none', marker='o')

        y_max = max(y.max(), y_pred.max())
        y_min = min(y.min(), y_pred.min())
        margin = 0.05 * (y_max - y_min)
        
        # y = x の直線をプロット
        plt.plot(
            [y_min - margin, y_max + margin],
            [y_min - margin, y_max + margin],
            'k-'
        )
        
        plt.ylim(y_min - margin, y_max + margin)
        plt.xlim(y_min - margin, y_max + margin)
        if label_plot:
            plt.xlabel(f"Actual {y_name}")
            plt.ylabel(f"Predicted {y_name}")
        if title_display and method:
            plt.title(f'{method}')

        if yyplot_folder and plot_name:
            os.makedirs(yyplot_folder, exist_ok=True)
            plt.savefig(os.path.join(yyplot_folder, f"{plot_name}.png"), bbox_inches='tight', dpi=300)

        if show_plot:
            plt.show()
        else:
            plt.close()


class FixedScaleYYPlotmaker:
    '''
    Y-Yプロット（予測値 vs 実測値）を、目的変数ごとに指定した固定の目盛り(ticks)で
    生成するクラス（2026-09-28、05_DCV_YYプロット_目盛り統一.py用に追加）。

    通常のYYPlotmakerは軸範囲をそのプロットのy/y_predのmin-maxから自動計算するため、
    モデルや記述子パターンが変わるたびに軸スケール・目盛り間隔が微妙にずれ、
    複数のプロットを並べて見た目で比較しづらい。このクラスは目盛り(xticks/yticks)を
    呼び出し側で指定した固定値にすることで、同じ目的変数のプロット同士を
    同一スケールで比較できるようにする。

    データがy_ticksの範囲外に出た場合、黙って切り捨てず警告を出す
    （表示範囲を固定した結果、一部の点が軸の外に出て見えなくなることがあるため）。
    '''
    def __init__(self):
        plt.rcParams['font.size'] = 20

    def plot(self, y, y_pred, y_ticks, method=None, y_name='Y', plot_color='blue',
             label_plot=True, yyplot_folder=None,
             plot_name=None, title_display=False, show_plot=False,
             tick_margin_frac=0.08, warn_out_of_range=True,
             axis_min=None, axis_max=None, tick_format=None):
        '''
        Parameters:
        - y: array-like, 実測値
        - y_pred: array-like, 予測値
        - y_ticks: list/array, 軸に表示する目盛りの値（例: [0.0, 2.0, 4.0, 6.0]）。
          軸範囲は y_ticks の最小値・最大値を基準に、tick_margin_frac分の余白を付けて決める
          （実際のy/y_predの値からは計算しない＝これが「目盛りを揃える」ということ）。
        - method: str, プロットタイトル用のモデル名
        - yyplot_folder: str, 保存先フォルダパス
        - plot_name: str, ファイル名（拡張子なし）
        - tick_margin_frac: float, 軸範囲に付ける余白（y_ticksのレンジに対する比率）
          axis_min/axis_maxが指定された場合、その側はこのmargin計算を使わず指定値をそのまま使う。
        - axis_min, axis_max: float, 軸の下限・上限を明示的に指定する（例: axis_max=6.5）。
          Noneの場合はtick_margin_fracによる自動計算を使う。
        - tick_format: str, 目盛りラベルのformat文字列（例: "{:.1f}" -> "0.0","2.0",...）。
          Noneの場合はmatplotlibのデフォルト表示（整数値は小数点なしで表示される）。
        - warn_out_of_range: bool, y/y_predがy_ticksの範囲外に出た点があれば
          標準出力に警告するかどうか（デフォルトTrue。切り捨てて黙っておくのは事故のもと）
        - show_plot: bool, プロットを表示するかどうか
        '''
        y = pd.Series(y)
        y_pred = pd.Series(y_pred)
        y_ticks = list(y_ticks)

        plt.rcParams['font.size'] = 20
        plt.figure(figsize=figure.figaspect(1))
        plt.scatter(y, y_pred, color=plot_color, alpha=0.8, edgecolors='none', marker='o')

        tick_min, tick_max = min(y_ticks), max(y_ticks)
        margin = tick_margin_frac * (tick_max - tick_min)
        lo = axis_min if axis_min is not None else tick_min - margin
        hi = axis_max if axis_max is not None else tick_max + margin

        # y = x の直線をプロット（固定範囲の端から端まで）
        plt.plot([lo, hi], [lo, hi], 'k-')

        plt.xlim(lo, hi)
        plt.ylim(lo, hi)
        tick_labels = [tick_format.format(t) for t in y_ticks] if tick_format else None
        plt.xticks(y_ticks, tick_labels)
        plt.yticks(y_ticks, tick_labels)

        if label_plot:
            plt.xlabel(f"Actual {y_name}")
            plt.ylabel(f"Predicted {y_name}")
        if title_display and method:
            plt.title(f'{method}')

        if warn_out_of_range:
            n_out = int(((y < tick_min) | (y > tick_max) |
                         (y_pred < tick_min) | (y_pred > tick_max)).sum())
            if n_out > 0:
                print(f"  [WARN][FixedScaleYYPlotmaker] {method or plot_name}: "
                      f"{n_out}点が固定目盛り範囲[{tick_min}, {tick_max}]の外側 "
                      f"(実測 min={y.min():.4g} max={y.max():.4g}, "
                      f"予測 min={y_pred.min():.4g} max={y_pred.max():.4g})")

        if yyplot_folder and plot_name:
            os.makedirs(yyplot_folder, exist_ok=True)
            plt.savefig(os.path.join(yyplot_folder, f"{plot_name}.png"), bbox_inches='tight', dpi=300)

        if show_plot:
            plt.show()
        else:
            plt.close()


class EGISVYYPlotmaker:
    """
    EGISV（Element Group Independent Split Validation）用のY-Yプロッター。

    各元素グループを異なる色でプロットする。
    """

    def __init__(self):
        plt.rcParams['font.size'] = 20

    def plot(
        self,
        y, y_pred, groups, element_list, method=None,
        y_name='Y', yyplot_folder=None, plot_name=None, 
        title_display=False, show_plot=True, cmap_name="tab10"):
        """
        EGISV用に、グループごとに色分けしたY-Yプロットを生成する。

        Parameters
        ----------
        y : pd.Series, 実測値（EGISV用に展開済み）
        y_pred : pd.Series, 予測値（EGISV用に展開済み）
        groups : pd.Series, y / y_predのindexに対応する元素グループラベル
        element_list : list, 元素記号のリスト（順序が色の順序を決める）
        method : str, モデル名（タイトルに使用）
        y_name : str, 目的変数名
        yyplot_folder : str, 保存先フォルダ
        plot_name : str, ファイル名（拡張子なし）
        title_display : bool, タイトルを表示するかどうか
        show_plot : bool, プロットを表示するかどうか
        cmap_name : str, matplotlibのカラーマップ名
        """

        # ---- 整合性チェック ----
        if not (y.index.equals(y_pred.index) and y.index.equals(groups.index)):
            raise ValueError("Index mismatch among y, y_pred, and groups")

        # ---- 有効なグループを決定（データ中に実際に出現するもののみ） ----
        valid_groups = [
            g for g in element_list
            if (groups == g).any()
        ]

        color_map = plt.cm.get_cmap(cmap_name, len(valid_groups))

        plt.figure(figsize=figure.figaspect(1))

        # ---- グループごとに散布図 ----
        for i, g in enumerate(valid_groups):
            mask = (groups == g)
            plt.scatter(
                y[mask], y_pred[mask], color=color_map(i),
                alpha=0.8, edgecolors='none', marker='o', label=g
            )

        # ---- 軸範囲 ----
        y_max = max(y.max(), y_pred.max())
        y_min = min(y.min(), y_pred.min())
        margin = 0.05 * (y_max - y_min)

        # ---- y = x の直線 ----
        plt.plot(
            [y_min - margin, y_max + margin],
            [y_min - margin, y_max + margin],
            'k-'
        )

        plt.xlim(y_min - margin, y_max + margin)
        plt.ylim(y_min - margin, y_max + margin)

        plt.xlabel(f"Actual {y_name}")
        plt.ylabel(f"Predicted {y_name}")

        if title_display and method:
            plt.title(method)

        # ---- 凡例 ----
        plt.legend(
            title="Element Group",
            bbox_to_anchor=(1.02, 0),
            loc="lower left",
            borderaxespad=0,
            ncol=2,
            frameon=True
        )

        # ---- 保存 ----
        if yyplot_folder and plot_name:
            os.makedirs(yyplot_folder, exist_ok=True)
            plt.savefig(
                os.path.join(yyplot_folder, f"{plot_name}.png"),
                dpi=300,
                bbox_inches="tight"
            )

        if show_plot:
            plt.show()
        else:
            plt.close()



class UnifiedScaleYYPlotter:
    '''
    同一回帰手法のfitting（例: DCV）結果とprediction結果を、
    軸スケールを揃えて比較するY-Yプロット（実測 vs 予測）を生成するクラス。

    このバージョンでは fitting → prediction の順に別々にプロットする。
    '''

    def __init__(self):
        plt.rcParams['font.size'] = 20

    def plot(self, y_true, y_fitting, y_pred, method=None, y_name='Y',
             yyplot_folder=None, plot_name=None, title_display=False, show_plot=True):

        # 統一されたスケール範囲
        y_max = max(y_true.max(), y_fitting.max(), y_pred.max())
        y_min = min(y_true.min(), y_fitting.min(), y_pred.min())
        margin = 0.05 * (y_max - y_min)
        xlim = ylim = (y_min - margin, y_max + margin)

        # --- Plot 1: Fitting ---
        fig1 = plt.figure(figsize=figure.figaspect(1))
        ax1 = fig1.add_subplot(1, 1, 1)
        ax1.scatter(y_true, y_fitting, color='blue', alpha=0.8, edgecolors='none', marker='o')
        ax1.plot([xlim[0], xlim[1]], [ylim[0], ylim[1]], 'k-')
        ax1.set_xlabel(f'Actual {y_name}')
        ax1.set_ylabel(f'Predicted {y_name}')
        ax1.set_xlim(xlim)
        ax1.set_ylim(ylim)
        if title_display and method:
            ax1.set_title(f'{method} Fitting')

        if yyplot_folder and plot_name and method:
            fitting_name = f"{yyplot_folder}/{plot_name} fit.png"
            fig1.savefig(fitting_name, dpi=300, bbox_inches='tight')

        if show_plot:
            plt.show(fig1)
        else:
            plt.close(fig1)

        # --- Plot 2: Prediction ---
        fig2 = plt.figure(figsize=figure.figaspect(1))
        ax2 = fig2.add_subplot(1, 1, 1)
        ax2.scatter(y_true, y_pred, color='blue', alpha=0.8, edgecolors='none', marker='o')
        ax2.plot([xlim[0], xlim[1]], [ylim[0], ylim[1]], 'k-')
        ax2.set_xlabel(f'Actual {y_name}')
        ax2.set_ylabel(f'Predicted {y_name}')
        ax2.set_xlim(xlim)
        ax2.set_ylim(ylim)
        if title_display and method:
            ax2.set_title(f'{method} Prediction')

        if yyplot_folder and plot_name and method:
            pred_name = f"{yyplot_folder}/{plot_name} dcv.png"
            fig2.savefig(pred_name, dpi=300, bbox_inches='tight')

        if show_plot:
            plt.show(fig2)
        else:
            plt.close(fig2)


class MultiYYPlotGenerator:
    '''
    同一回帰手法のfitting（例: DCV）結果とprediction結果を、
    軸スケールを揃えて比較するY-Yプロット（実測 vs 予測）を生成するクラス。
    '''

    def __init__(self):
        plt.rcParams['font.size'] = 20

    def plot(self, y_true, y_preds: pd.DataFrame, y_name='Y', yyplot_folder=None,
                   plot_name=None, title_display=False, show_plot=True):
        '''
        共通のy_trueと、y_preds内の各列（予測セット）についてYYプロットを複数生成する。
    
        Parameters:
        - y_true: array-like, 実測値
        - y_preds: pd.DataFrame, 各列が1つの予測値セット
        - y_name: str, 目的変数名
        - yyplot_folder: str, 保存先フォルダ
        - plot_name: str, 保存ファイル名のベース
        - title_display: bool, タイトルを表示するかどうか
        - show_plot: bool, プロットをインタラクティブに表示するかどうか
        '''
        if not isinstance(y_preds, pd.DataFrame):
            raise TypeError("y_preds must be a pandas DataFrame with each column as a prediction")
    
        if y_preds.shape[1] > 4:
            raise ValueError("Only up to 4 prediction sets (columns) are supported")
    
        y_all = [y_true] + [y_preds[col] for col in y_preds.columns]
        y_max = max([arr.max() for arr in y_all])
        y_min = min([arr.min() for arr in y_all])
        margin = 0.05 * (y_max - y_min)
        xlim = ylim = (y_min - margin, y_max + margin)
    
        for i, col in enumerate(y_preds.columns):
            y_pred = y_preds[col]
            fig = plt.figure(figsize=plt.figaspect(1))
            ax = fig.add_subplot(1, 1, 1)
            ax.scatter(y_true, y_pred, color='blue', alpha=0.8, edgecolors='none', marker='o')
            ax.plot([xlim[0], xlim[1]], [ylim[0], ylim[1]], 'k-')
            ax.set_xlabel(f'Actual {y_name}')
            ax.set_ylabel(f'Predicted {y_name}')
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
    
            if title_display:
                ax.set_title(f'Prediction: {col}')
    
            if yyplot_folder and plot_name:
                filename = f"{yyplot_folder}/{plot_name} {col}.png"
                fig.savefig(filename, dpi=300, bbox_inches='tight')
    
            if show_plot:
                plt.show(fig)
            else:
                plt.close(fig)


class EvaluationVisualizer:
    def __init__(self):
        '''
        評価指標のデフォルトアスペクト比とカラーマッピングを設定する。
        '''
        self.aspect_ratio = 3 / 4  # height / width
        self.color_map = {
            'r2': 'red',
            'RMSE': 'blue',
            'MAE': 'green',
            'Accuracy': 'purple',
            'F1': 'orange'
        }
        self.scale_to_one = {'r2', 'Accuracy', 'F1'}

    def plot(self, evaluation_df, save_path=None):
        '''
        評価指標の棒グラフをプロットする。

        Parameters:
        - evaluation_df: DataFrame, indexがモデル名、columnsが各指標。
        - save_path: str or None. 指定した場合、このパスをprefixとしてプロットを保存する。
        '''
        metrics = evaluation_df.columns
        models = evaluation_df.index
        n_models = len(models)

        # モデル数に応じて図のサイズを調整（上限あり）
        height = max(4, n_models * 1.0)
        width = height / self.aspect_ratio

        # 図の高さに反比例させてフォントサイズをスケール
        base_font_size = 20
        scaled_font_size = max(10, base_font_size * 4 / height)
        plt.rcParams['font.size'] = scaled_font_size

        for metric in metrics:
            color = self.color_map.get(metric, 'gray')
            plt.figure(figsize=(width, height))
            plt.bar(models, evaluation_df[metric], color=color, alpha=0.6)
            plt.ylabel(metric)
            plt.xticks(rotation=45, ha='right')

            if metric in self.scale_to_one:
                plt.ylim(0, 1)

            if save_path:
                plt.savefig(f'{save_path}_{metric}.png', bbox_inches='tight', dpi=300)
            plt.show()



class RegressionEvaluator:
    def __init__(self):
        self.df = pd.DataFrame()

    @staticmethod
    def format_sig3(x):
        """
        数値を有効数字3桁にフォーマットする。
        abs(x) >= 1 の場合は小数点以下3桁に丸める。
        """
        if abs(x) >= 1:
            return round(x, 3)
        else:
            return float(f"{x:.3g}")

    def evaluate(self, y, y_pred, model_name):
        """
        r2, RMSE, MAEを計算し、有効数字3桁でmodel_name行に格納する。

        Parameters:
        - y: array-like, 実測値
        - y_pred: array-like, 予測値
        - model_name: str, モデル名

        Returns:
        - pd.DataFrame: 更新後の評価パラメータDataFrame
        """
        r2 = metrics.r2_score(y, y_pred)
        rmse = np.sqrt(metrics.mean_squared_error(y, y_pred))
        mae = metrics.mean_absolute_error(y, y_pred)

        self.df.loc[model_name, 'r2'] = self.format_sig3(r2)
        self.df.loc[model_name, 'RMSE'] = self.format_sig3(rmse)
        self.df.loc[model_name, 'MAE'] = self.format_sig3(mae)

        return self.df


class ClassificationEvaluator:
    def __init__(self):
        self.df = pd.DataFrame()

    @staticmethod
    def format_sig3(x):
        """
        数値を有効数字3桁にフォーマットする。
        abs(x) >= 1 の場合は小数点以下3桁に丸める。
        """
        if abs(x) >= 1:
            return round(x, 3)
        else:
            return float(f"{x:.3g}")

    def evaluate(self, y_true, y_pred, model_name):
        """
        分類性能（Accuracy, F1-score, 混同行列）を評価し、
        有効数字3桁でフォーマットする。

        Parameters:
        - y_true: Series or array-like, 実際のクラスラベル
        - y_pred: Series or array-like, 予測クラスラベル
        - model_name: str, モデル名

        Returns:
        - tuple: (更新後の評価DataFrame, 混同行列のDataFrame)
        """
        y_true = pd.Series(y_true).astype(str)
        y_pred = pd.Series(y_pred).astype(str)

        labels = sorted(set(y_true) | set(y_pred))
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
        conf_mat = confusion_matrix(y_true, y_pred, labels=labels)

        self.df.loc[model_name, 'Accuracy'] = self.format_sig3(acc)
        self.df.loc[model_name, 'F1'] = self.format_sig3(f1)

        conf_mat_df = pd.DataFrame(conf_mat, 
                                   index=[f"true_{label}" for label in labels],
                                   columns=[f"pred_{label}" for label in labels])
        return self.df, conf_mat_df
