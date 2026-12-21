# -*- coding: utf-8 -*-
"""
GAOptimizationYVAE.py

GA による YVAE の条件・記述子の同時最適化。
GeneticAlgorithm.py の GAVariableSelector を継承し、染色体・適合度・交叉・デコードだけを
上書きしている（GeneticAlgorithm.py 自体は変更しない）。
世代ループ・エリート保存・早期停止・チェックポイントは GAVariableSelector.run() をそのまま使う。

染色体の構造（全て float。整数・離散値の遺伝子は floor / 丸めでデコードする）
---------------------------------------------------------------------------
[ブロック1: 変数選択]
    b_0 ... b_(n_normal-1)   : 0.0~1.0（>= 0.5 なら選択）。列名はdict内の全記述子パターンの
                               GA対象列の和集合の順。選んだ記述子パターンに存在しない列は無視される。
    cat_gene                 : 0~n_category_groups（category_groups を渡した場合のみ）。
                               floor == 0 なら除外なし、floor == i ならカテゴリ i-1 を除外。
[ブロック2: YVAE の条件]
    （network_search="pattern" のとき。以前の版と同じ）
    net     : 1~4（floor）           network_pattern（YVAE.py の NETWORK_PATTERNS）
    （network_search="free" のとき。決まったパターンを使わず、層の数・各層のユニット数を GA で決める。
      エンコーダとデコーダは別々の遺伝子で決める＝対称とは限らない）
    n_layers: 0~max_hidden_layers（floor）  エンコーダの隠れ層の数（0 なら 入力→z）
    h1 ... h{max_hidden_layers} : hidden_exp_min~hidden_exp_max（floor）  エンコーダの k 層目のユニット数
              = 2 ** h_k（入力側から数える）。先頭の n_layers 個だけ使う（残りは使わない遺伝子）。
    n_layers_dec: 0~max_hidden_layers（floor）  デコーダの隠れ層の数（0 なら z→出力）
    hd1 ... hd{max_hidden_layers} : hidden_exp_min~hidden_exp_max（floor）  デコーダの k 層目のユニット数
              = 2 ** hd_k（出力側から数える。スライドの h'_k）。先頭の n_layers_dec 個だけ使う。
              下の「ネットワーク構造（free）」参照。
    （latent_dim を固定しないとき）
    z_exp   : z_exp_min~z_exp_max（floor）  latent_dim = 2 ** z_exp
    act     : 隠れ層の活性化関数（activations の中から floor で選ぶ。候補が 1 つなら遺伝子なし。2026-11-01 追加）
    alpha   : alpha_range（既定 1.0~5.0。0.1刻みに丸め）  YVAE の alpha（再構成誤差の重み）
    beta    : beta_range（既定 0.1~5.0。0.1刻みに丸め）
    lam     : lam_range（既定 0.1~5.0。0.1刻みに丸め）  YVAE の lambda_y
[ブロック3: モデル・データ]
    model   : 回帰モデル名（model_candidates の中から floor で選ぶ。"GP_3", "PLS", "LSVR" など。
              RegressionModelTrainer が扱える名前ならよい。ハイパーパラメータは param_dict に従って内側で最適化される）
    pattern : 記述子パターン（tables のキーの中から floor で選ぶ。パターンが1つなら遺伝子なし）
    transform : y の変換（transforms の中から floor で選ぶ。変換が1つなら遺伝子なし）

交叉は、スライドの「ブロック内で独立に一様交叉」に合わせて、ブロックごとに、
遺伝子ごと独立に 50% の確率で入れ替える。

ネットワーク構造（free）
------------------------
エンコーダは 入力次元 → h1 → h2 → ... → z、デコーダは z → ... → hd2 → hd1 → 出力（出力の次元 = 入力次元）。
ユニット数は 2 のべき乗で、エンコーダは入力側から、デコーダは出力側から順に
「直前の層（1層目は入力・出力の次元）より小さく」「latent_dim より大きい」ようにデコードする
（逆ボトルネック＝途中の層が latent_dim 以下になる構造は作らない）。
latent_dim は隠れ層より先に決める（固定値、または z_exp の遺伝子。下の「latent_dim について」）。
    k 層目: h_k を「latent_dim より大きい最小の 2 のべき乗の指数」以上に切り上げ（hidden_exp_max 以下）、
            2 ** h_k が直前の層の次元数以上なら、直前の層より小さい最大の 2 のべき乗に切り下げる。
            それが latent_dim 以下になるなら、そこで層を打ち切る。
例（入力 66 次元、latent_dim=2）: 66→z, 66→16→z, 66→64→32→16→z, 66→64→32→16→8→4→z など。
例（入力 66 次元、latent_dim=16）: 66→z, 66→32→z, 66→64→32→z（隠れ層は 32 以上）。
hidden_exp_min は latent_dim の最小値（固定値、または 2 ** z_exp_min）より大きい最小の 2 のべき乗の
指数（latent_dim=2 なら 2 → 4 ユニット。遺伝子 h_k の範囲の下限）、
hidden_exp_max は全記述子パターンの最大列数より小さい最大の 2 のべき乗の指数（102 列なら 6 → 64 ユニット）。
max_hidden_layers の既定は hidden_exp_max - hidden_exp_min + 1（2 のべき乗で単調に減らせる最大の層数）。
デコード結果: hidden（エンコーダの隠れ層。入力側から）、hidden_dec（デコーダの隠れ層。z 側から＝計算の順）、
net（"入力-h1-...-z-...-hd1-出力" の文字列。名前に使う）。
例: 66→64→32→z、z→8→64→66 なら net = "66-64-32-2-8-64-66"。

latent_dim について
-------------------
latent_dim を固定したとき（latent_dim=2 など）は z_exp の遺伝子を持たない。以下は固定しないとき。
latent_dim は「直前の Dense 層の次元数より小さい」こと（YVAE.max_latent_dim）。
network_search="free" では、latent_dim = 2 ** z_exp を先に決め、隠れ層をそれより大きくする
（上の「ネットワーク構造（free）」）。2 ** z_exp が入力の列数以上のときだけ、入力の列数より
小さい最大の 2 のべき乗に切り下げる（それが 2 ** z_exp_min 未満なら、デコードできない個体とする）。network_search="pattern" では、2 ** z_exp が直前の Dense 層の
次元数以上なら、それより小さい最大の 2 のべき乗（それも無ければ 1）に切り下げる。
（デコード結果の z_dim は切り下げ後の値。z_dim_gene が元の値）

適合度のキャッシュ
------------------
同じ条件（記述子パターン・実際に使う列・ネットワーク構造・latent_dim・alpha・beta・lam・モデル・y の変換）の
個体は、同じシードで同じ計算になり適合度も同じになるので、一度計算した適合度を覚えておき、
同じ条件の個体には計算せずにその値を使う（メインプロセスで重複を除いてから並列計算する）。
キャッシュは {checkpoint_path}.fitness_cache.pkl に保存し、再開時に読み込む。
チェックポイントから再開したときは、チェックポイントの集団・エリートの適合度もキャッシュに入れる。
ログの total_evals はキャッシュを使った個体も数える（従来と同じ「評価した個体の数」）。
実際に計算した数は [CACHE] の行に出す。

適合度
------
sample_idx で指定した行（既定は全行）の cv_fold 分割 CV の予測値に対する r2。
cv_fold=10 で全行なら、02 の r2DCV（outer=10）そのもの。
分割（KFold, shuffle=True, random_state=split_seed）は全個体で共通。
分割ごとに、その学習側だけで YVAE を学習し（VAE がテスト側の x・y を見ない）、
潜在変数の平均 mu を特徴量にして回帰モデル（RegressionModelTrainer。GP_k, PLS, LSVR など）を学習する。
r2 は、y の変換（log / logit）を逆変換した元のスケールで計算する
（変換が異なる個体同士を比較できるようにするため）。
fitness_seeds（2026-11-02 追加）: YVAE の学習のシードのリスト（例: [42, 0, 1]）を渡すと、
シードごとに上の r2 を計算し、その平均を適合度にする（fold k の YVAE のシードは seed + k）。
YVAE の学習はシードによって r2DCV が大きく変わる（02d の検証）ので、シードの当たり外れで条件が選ばれないようにする。
None（既定）なら random_state の 1 つだけ（以前の版と同じ）。
cv_predict(cfg, seed=s) で、シード s の予測値を計算できる（seed=None なら random_state）。

YVAE への入力のスケーリング（2026-10-22 変更）
---------------------------------------------
ダミー変数（0/1 の列）も含め、全ての列を学習側の平均・標準偏差で標準化する
（以前の版はダミー変数を 0/1 のままにしていた）。学習側で値が一定の列（1 件しかない水準が
テスト側にあるときなど）は、標準偏差を 1 として平均を引くだけにする。
y は、変換後に学習側の平均・標準偏差で標準化して YVAE に渡す。

多様性の維持（2026-11-02 追加。bit_flip_prob・immigrant_diversity）
--------------------
以前の版の変異（多項式変異 eta=20）は値を少し動かすだけなので、変数選択の遺伝子（0.5 以上 = 使う）が
0.5 をまたぐ（使う・使わないが入れ替わる）ことがほとんど無く、集団が同じ変数の組み合わせに収束すると抜け出せなかった
（02 の z4to32_v4 で diversity が 0.38 → 0.06）。
  bit_flip_prob : 変異する個体の、変数選択の遺伝子ごとに、この確率で「使う ↔ 使わない」を反転する
                  （0.5 以上なら [0, 0.5) の一様乱数に、0.5 未満なら [0.5, 1] の一様乱数にする）。
                  変数選択以外の遺伝子（カテゴリ除外・ネットワーク・alpha など）は以前と同じ多項式変異。
                  None（既定）なら以前の版と同じ（全ての遺伝子に多項式変異）。
  immigrant_diversity, immigrant_frac : 世代の終わりの diversity（変数選択の遺伝子の平均ハミング距離）が
                  immigrant_diversity を下回ったら、集団の適合度の低い immigrant_frac の個体を
                  ランダムな個体（初期集団と同じ作り方）に入れ替えて評価する（エリートは残る）。
                  None（既定）なら入れ替えない（以前の版と同じ）。

並列計算の自動やり直し（2026-11-02 追加。parallel_with_retry）
--------------------
適合度の並列計算でワーカーが壊れたとき（Windows の「ページング ファイルが小さすぎる」（WinError 1455）など、
ワーカーごとに torch を読み込むためのメモリ不足）、並列数を半分にして、その世代の計算を自動でやり直す
（n_jobs → n_jobs/2 → … → 1。1 でも失敗したらエラーで止める）。次の世代はまた n_jobs から始める。
並列数は計算結果に影響しない（同じ条件・同じシードなら同じ適合度）。

Research7 の変更（2026-11-10。引数で切り替える。既定は以前の版と同じ）
--------------------
  split_per_seed=True : 適合度・cv_predict の分割をシードごとに変える（KFold の random_state = シード）。
                        YVAE（fold k は シード + k）と回帰モデル（HGP など。param_dict の _seed）の乱数も同じシードにする
                        （Bouthillier et al., MLSys 2021 の FixHOptEst(k, All)）。False なら分割は split_seed で固定（以前の版）。
  dummy_mode="typed"  : ダミー変数（0/1 の列）を標準化せず 0/1 のまま YVAE に入れ、YVAE の出力・損失を列の種類ごとにする
                        （onikit/XTypes.py・YVAE の x_types）。"standardize"（既定）は以前の版と同じ（全列を標準化）。
  keep_all_models=True: 世代の終わりに、集団にいない回帰モデル（model_candidates）があれば、そのモデルでそれまでに
                        最も適合度が高かった個体を戻す（まだ計算したことが無ければ、そのモデルのランダムな個体を作って計算する）。
                        入れ替えるのは適合度の低い個体（そのモデルの最後の 1 個体は入れ替えない）。
                        最終世代の集団のモデルごとの最良（best_per_model_in_last_pop）を参考値として比べるため。

カテゴリ除外について
--------------------
どの記述子パターンにも該当する列が無いカテゴリは、遺伝子の選択肢に入れない。
選んだ記述子パターンに該当する列が無いカテゴリが選ばれたときは、除外なし（excluded_category = None）とする。
"""

import contextlib
import os

import numpy as np
import pandas as pd
import random
from scipy.stats import beta as beta_dist

from deap import base, creator, tools
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

from onikit.GeneticAlgorithm import GAVariableSelector
from onikit.machine_learning_pipeline import RegressionModelTrainer, RegressionResultOutputter
from onikit.YVAE import YVAE, ACTIVATIONS, max_latent_dim
from onikit.XTypes import detect_x_types, subset_x_types, to_index_spec, dummy_mask


# =============================================================================
# 並列計算の自動やり直し（docstring 冒頭「並列計算の自動やり直し」）
# =============================================================================
def parallel_with_retry(func, items, n_jobs, min_n_jobs=1):
    """[func(x) for x in items] を joblib.Parallel で計算する。ワーカーが壊れたら並列数を半分にしてやり直す。"""
    from joblib import Parallel, delayed
    from joblib.externals.loky.process_executor import BrokenProcessPool

    items = list(items)
    if not items:
        return []
    if n_jobs is None:
        n = 1
    elif int(n_jobs) < 0:
        n = max(1, (os.cpu_count() or 1) + 1 + int(n_jobs))     # joblib と同じ（-1 = 全コア）
    else:
        n = max(1, int(n_jobs))
    n = min(n, len(items))
    while True:
        try:
            return Parallel(n_jobs=n)(delayed(func)(x) for x in items)
        except (BrokenProcessPool, OSError, MemoryError) as e:
            if n <= min_n_jobs:
                raise
            n_next = max(min_n_jobs, n // 2)
            msg = str(e).strip().splitlines()
            print(f"[RETRY] parallel evaluation failed ({type(e).__name__}: {msg[0][:120] if msg else ''}). "
                  f"n_jobs {n} -> {n_next}")
            n = n_next


# =============================================================================
# 多様性の維持（docstring 冒頭「多様性の維持」）
# =============================================================================
def make_mutate(n_bits, low, up, bit_flip_prob=None, eta=20.0, indpb=0.05):
    """変異の関数を作る。bit_flip_prob=None なら以前の版と同じ（全ての遺伝子に多項式変異）。
    それ以外は、先頭 n_bits 個（変数選択の遺伝子）をビット反転、残りを多項式変異にする。"""
    from deap import tools as _tools
    low, up = list(low), list(up)
    if bit_flip_prob is None:
        return lambda ind: _tools.mutPolynomialBounded(ind, low=low, up=up, eta=eta, indpb=indpb)

    def _mutate(ind):
        bits = list(ind[:n_bits])
        _tools.mutPolynomialBounded(ind, low=low, up=up, eta=eta, indpb=indpb)
        for i, v in enumerate(bits):                      # 変数選択の遺伝子は多項式変異しない（元に戻す）
            if random.random() < bit_flip_prob:
                ind[i] = random.uniform(0.0, 0.5 - 1e-9) if v >= 0.5 else random.uniform(0.5, 1.0)
            else:
                ind[i] = v
        return (ind,)
    return _mutate


def selection_diversity(pop, n_bits, sample_size=30):
    """変数選択の遺伝子の平均ハミング距離（GeneticAlgorithm.py の diversity と同じ計算）。"""
    if n_bits <= 0 or len(pop) < 2:
        return 0.0
    sample = random.sample(pop, min(sample_size, len(pop)))
    bits = np.array([[1 if g >= 0.5 else 0 for g in ind[:n_bits]] for ind in sample])
    d = [(bits[i] != bits[j]).mean() for i in range(len(sample)) for j in range(i + 1, len(sample))]
    return float(np.mean(d)) if d else 0.0


# =============================================================================
# 名前（DCV_integration_result の descriptor_pattern 列に書く文字列）
# =============================================================================
def config_label(cfg):
    """例: YVAEopt_z16_net2_al1.0_be1.0_lam5.0_GP_3_descvol1_maceuma（network_search="pattern"）
          YVAEopt_z1_net66-64-32-1-8-64-66_al2.3_be0.1_lam1.7_GP_3_descvol4_maceuma（network_search="free"）
    alpha の無い以前の版の条件は alpha = 1.0（以前の版は再構成誤差の重みが 1 で固定）。
    activation（隠れ層の活性化関数）を持つ条件は、lam の後ろに付ける（例: ..._lam1.7_elu_GP_3_...）。
    activation の無い以前の版の条件は relu で、名前も以前と同じ。"""
    pattern = str(cfg["pattern"]).replace("desc_vol", "descvol")
    act = f"_{cfg['activation']}" if "activation" in cfg else ""
    return (f"YVAEopt_z{cfg['z_dim']}_net{cfg['net']}_al{cfg.get('alpha', 1.0):.1f}_be{cfg['beta']:.1f}_"
            f"lam{cfg['lam']:.1f}{act}_{cfg['model_name']}_{pattern}")


# =============================================================================
# 個体・適合度のクラス
# deap.creator.create で作るクラスは実行時に動的に作られるため、チェックポイントから再開したときに
# joblib（loky）がワーカーへ個体を送る際、クラスを「値」として送ろうとして失敗することがある
# （TypeError: metaclass conflict）。そこで、このモジュールに普通のクラスとして定義し、
# ワーカー側でもインポートで同じクラスを参照できるようにする。
# =============================================================================
class FitnessMax(base.Fitness):
    weights = (1.0,)


class Individual(list):
    def __init__(self, iterable=()):
        super().__init__(iterable)
        self.fitness = FitnessMax()


def _to_module_individual(ind):
    """deap.creator.Individual など別クラスの個体を、このモジュールの Individual に変換する（遺伝子と適合度を引き継ぐ）。"""
    if type(ind) is Individual:
        return ind
    new = Individual(list(ind))
    if getattr(ind, "fitness", None) is not None and ind.fitness.valid:
        new.fitness.values = tuple(ind.fitness.values)
    return new


def make_unique_columns(df):
    """
    列名が重複しているとき（get_dummies の後に列名をサニタイズすると、"Ag/CoOx" と "Ag-CoOx" などが
    同じ名前になることがある）、2つ目以降に "__dup1", "__dup2", ... を付けて名前だけを一意にする。
    値・列の順序は変えない。重複が無ければそのまま返す。
    """
    if not df.columns.duplicated().any():
        return df
    seen, new_cols = {}, []
    for c in df.columns:
        if c in seen:
            seen[c] += 1
            new_cols.append(f"{c}__dup{seen[c]}")
        else:
            seen[c] = 0
            new_cols.append(c)
    out = df.copy()
    out.columns = new_cols
    return out


def _floor_gene(value, n):
    """[0, n] の float を 0..n-1 の整数にする（上端は n-1）。"""
    return int(min(max(int(np.floor(value)), 0), n - 1))


class GAYVAEOptimizer(GAVariableSelector):
    """
    Parameters
    ----------
    tables : dict[str, DataFrame]
        {記述子パターン名: X}。全て y と同じ index・同じ行順であること。
    y : Series
        元のスケールの目的変数。
    y_transform_fn, y_inverse_fn : callable
        (Series, transform名) -> Series。reg_common.apply_y_transform / apply_y_inverse_transform。
    transforms : list[str]
        探索する y の変換（例: ["normal"] や ["log", "logit"]）。2つ以上なら遺伝子を持つ。
    param_dict : dict
        HyperParameterDictMaker の戻り値（GP の学習に RegressionModelTrainer を使うため）。
    normal_select_variables, category_groups :
        GAVariableSelector と同じ（変数選択の対象列パターン、カテゴリ除外）。
        対象外の列（実験条件など）は常に使う。
    model_candidates : list[str]
        回帰モデル名の候補（既定 GP_0~GP_10）。2つ以上なら遺伝子で選ぶ。DKL/DKL2/HDKL/HDKL2系は不可。
    z_exp_min, z_exp_max : int
        latent_dim = 2 ** z_exp の z_exp の範囲（既定 1~5 → 2~32。02 では 1~4 → 2~16）。
        latent_dim を固定したときは使わない。
    latent_dim : int or None
        潜在変数の次元数を固定する（例: 2）。None なら z_exp の遺伝子で決める（以前の版と同じ）。
    network_search : "pattern" or "free"
        "pattern": YVAE.py の NETWORK_PATTERNS（4 種類）から選ぶ（以前の版と同じ。既定）。
        "free"   : 層の数・各層のユニット数を GA で決める（docstring 冒頭「ネットワーク構造（free）」）。
    max_hidden_layers : int or None
        network_search="free" の隠れ層の最大数（エンコーダ・デコーダそれぞれ）。None なら
        2 のべき乗で単調に減らせる最大の層数。
    activations : list[str] or None
        隠れ層の活性化関数の候補（YVAE.ACTIVATIONS のキー。"relu", "leaky_relu", "elu", "tanh", "silu"）。
        2 つ以上なら遺伝子で選ぶ。None（既定）なら遺伝子を持たず relu（以前の版と同じ。cfg にも activation を入れない）。
    alpha_range, beta_range, lam_range : (float, float)
        alpha・beta・lambda_y の遺伝子の範囲（最小値, 最大値）。既定 (1.0, 5.0)・(0.1, 5.0)・(0.1, 5.0)。
    yvae_params : dict
        YVAE のコンストラクタに渡す固定の引数（epochs など。beta・lambda_y・latent_dim・
        network_pattern・random_state は染色体と GA の設定で決まるので指定しない）。
    sample_idx : array-like of int or None
        GA の適合度計算（CV）に使う行の位置。None なら全行。
        DCV の外側 fold では、その学習側の行を渡す。
    split_seed : int or None
        cv_fold 分割の random_state（None なら random_state と同じ）。全個体で同じ分割を使う。
    model_cv_fold : int
        回帰モデル自身のハイパーパラメータ最適化（RegressionModelTrainer.train_model の fold）の
        CV 分割数（既定 5）。各分割の学習側の中だけで行う。
    cv_fold : int
        適合度の CV 分割数（既定 5）。
    fitness_seeds : list[int] or None
        適合度を平均する YVAE のシード（docstring 冒頭「適合度」）。None なら random_state だけ。
    bit_flip_prob, immigrant_diversity, immigrant_frac
        多様性の維持（docstring 冒頭「多様性の維持」）。None なら以前の版と同じ。
    split_per_seed, dummy_mode, keep_all_models
        Research7 の変更（docstring 冒頭「Research7 の変更」）。既定は以前の版と同じ。
    その他（population_size など）は GAVariableSelector と同じ。
    """

    def __init__(self, tables, y, y_transform_fn, y_inverse_fn, transforms, param_dict,
                 normal_select_variables=None, category_groups=None,
                 model_candidates=None, z_exp_min=1, z_exp_max=5, yvae_params=None,
                 latent_dim=None, network_search="pattern", max_hidden_layers=None, activations=None,
                 alpha_range=(1.0, 5.0), beta_range=(0.1, 5.0), lam_range=(0.1, 5.0),
                 sample_idx=None, cv_fold=5, split_seed=None, model_cv_fold=5,
                 population_size=100, n_generations=150, crossover_prob=0.5,
                 mutation_prob=0.2, tournament_size=3, selection_method="tournament",
                 n_jobs=None, random_state=42, early_stopping_rounds=15, n_elites=3,
                 fitness_seeds=None, bit_flip_prob=None, immigrant_diversity=None, immigrant_frac=0.3,
                 split_per_seed=False, dummy_mode="standardize", keep_all_models=False):

        if not tables:
            raise ValueError("tables is empty")
        y = pd.Series(y)
        for name, tab in tables.items():
            if not tab.index.equals(y.index):
                raise ValueError(f"tables['{name}'] の index が y と一致しません")
        if tab.columns.duplicated().any():
            raise ValueError(f"tables['{name}'] に列名の重複があります（make_unique_columns を使ってください）")
        yvae_params = dict(yvae_params or {})
        for key in ("alpha", "beta", "lambda_y", "latent_dim", "network_pattern", "hidden", "decoder_hidden",
                    "random_state", "input_dim", "activation", "y_dim"):
            if key in yvae_params:
                raise ValueError(f"yvae_params に '{key}' は指定できません（染色体・GA の設定で決まります）")

        self.tables = {k: v.copy() for k, v in tables.items()}
        self.table_names = list(self.tables.keys())
        self.y_orig = y.copy()
        self.y_transform_fn = y_transform_fn
        self.y_inverse_fn = y_inverse_fn
        self.transforms = list(transforms)
        self.model_candidates = ([f"GP_{i}" for i in range(11)] if model_candidates is None
                                 else [str(m) for m in model_candidates])
        if len(self.model_candidates) == 0:
            raise ValueError("model_candidates is empty")
        bad = [m for m in self.model_candidates
               if m.startswith(("DKL", "HDKL"))]
        if bad:
            raise ValueError(f"次元圧縮を内部に持つモデルは使えません（YVAEと二重になるため）: {bad}")
        self.z_exp_min, self.z_exp_max = int(z_exp_min), int(z_exp_max)
        if self.z_exp_min < 0 or self.z_exp_max < self.z_exp_min:
            raise ValueError("z_exp range is invalid")
        self.yvae_params = yvae_params
        self.activations = None if activations is None else [str(a) for a in activations]
        if self.activations is not None:
            bad = [a for a in self.activations if a not in ACTIVATIONS]
            if bad or not self.activations:
                raise ValueError(f"activations は {list(ACTIVATIONS)} から選んでください: {bad}")
        self.alpha_range = (float(alpha_range[0]), float(alpha_range[1]))
        self.beta_range = (float(beta_range[0]), float(beta_range[1]))
        self.lam_range = (float(lam_range[0]), float(lam_range[1]))
        for name, (lo, hi) in (("alpha_range", self.alpha_range), ("beta_range", self.beta_range),
                               ("lam_range", self.lam_range)):
            if not (0.0 <= lo <= hi):
                raise ValueError(f"{name} is invalid: {(lo, hi)}")

        # どの記述子パターンにも該当する列が無いカテゴリは、カテゴリ除外の選択肢から外す
        if category_groups:
            all_cols = {c for tab in tables.values() for c in tab.columns}
            kept = [grp for grp in category_groups if any(p in c for p in grp for c in all_cols)]
            dropped = [grp for grp in category_groups if grp not in kept]
            if dropped:
                print(f"[INFO] 該当する列が無いので、カテゴリ除外の選択肢から外します: {dropped}")
            category_groups = kept

        # 潜在変数の次元数（固定する場合）とネットワーク構造の探索方法
        self.latent_dim_fixed = None if latent_dim is None else int(latent_dim)
        if self.latent_dim_fixed is not None and self.latent_dim_fixed < 1:
            raise ValueError("latent_dim must be >= 1")
        if network_search not in ("pattern", "free"):
            raise ValueError('network_search must be "pattern" or "free"')
        self.network_search = network_search
        if network_search == "free":
            z_low = (self.latent_dim_fixed if self.latent_dim_fixed is not None
                     else 2 ** self.z_exp_min)
            self.hidden_exp_min = int(np.floor(np.log2(z_low))) + 1          # 2**e > z_low となる最小の e
            max_cols = max(tab.shape[1] for tab in tables.values())
            self.hidden_exp_max = int(np.ceil(np.log2(max_cols))) - 1         # 2**e < max_cols となる最大の e
            if self.hidden_exp_max < self.hidden_exp_min:
                self.hidden_exp_max = self.hidden_exp_min - 1                  # 隠れ層を作れない（n_layers=0 のみ）
            n_avail = max(0, self.hidden_exp_max - self.hidden_exp_min + 1)
            self.max_hidden_layers = int(n_avail if max_hidden_layers is None else max_hidden_layers)
            if self.max_hidden_layers < 0:
                raise ValueError("max_hidden_layers must be >= 0")
            print(f"[DEBUG] network_search=free  hidden units: 2^{self.hidden_exp_min}"
                  f"~2^{self.hidden_exp_max}  max_hidden_layers={self.max_hidden_layers}")
        else:
            self.hidden_exp_min = self.hidden_exp_max = self.max_hidden_layers = None

        self.cv_fold = int(cv_fold)
        self.model_cv_fold = int(model_cv_fold)
        self.split_seed = int(random_state if split_seed is None else split_seed)
        self.fitness_seeds = None if fitness_seeds is None else [int(v) for v in fitness_seeds]
        if self.fitness_seeds is not None and len(self.fitness_seeds) == 0:
            raise ValueError("fitness_seeds is empty")
        self.bit_flip_prob = None if bit_flip_prob is None else float(bit_flip_prob)
        self.immigrant_diversity = None if immigrant_diversity is None else float(immigrant_diversity)
        self.immigrant_frac = float(immigrant_frac)
        if not 0.0 < self.immigrant_frac < 1.0:
            raise ValueError("immigrant_frac must be in (0, 1)")
        self.split_per_seed = bool(split_per_seed)
        if dummy_mode not in ("standardize", "typed"):
            raise ValueError('dummy_mode must be "standardize" or "typed"')
        self.dummy_mode = dummy_mode
        self.keep_all_models = bool(keep_all_models)
        self._x_types_by_pattern = ({name: detect_x_types(tab) for name, tab in tables.items()}
                                    if dummy_mode == "typed" else None)
        if self._x_types_by_pattern is not None:
            for name, t in self._x_types_by_pattern.items():
                print(f"[XTypes] {name}: cont={len(t['cont'])}  softmax groups={[len(g) for g in t['softmax']]}"
                      f"  sigmoid={len(t['sigmoid'])}")
        self.n_samples = len(y)
        self.sample_pos = (np.arange(self.n_samples) if sample_idx is None
                           else np.asarray(sample_idx, dtype=int))
        self._y_t_cache = {tr: self.y_transform_fn(self.y_orig, tr) for tr in self.transforms}

        # 基底クラスの __init__ が _prepare_variables / _setup_deap を呼ぶ。
        # X_df は基底クラスが保持するだけ（このクラスでは使わない）なので、全列の和集合の空表を渡す。
        union_all = []
        for tab in self.tables.values():
            for c in tab.columns:
                if c not in union_all:
                    union_all.append(c)
        placeholder = pd.DataFrame(index=y.index, columns=union_all, dtype=float)

        super().__init__(
            X_df=placeholder, y=y, param_dict=param_dict, model_name="GP_*",
            normal_select_variables=normal_select_variables, category_groups=category_groups,
            population_size=population_size, n_generations=n_generations,
            crossover_prob=crossover_prob, mutation_prob=mutation_prob,
            tournament_size=tournament_size, selection_method=selection_method,
            outer_fold=self.cv_fold, inner_fold=self.cv_fold,
            n_jobs=n_jobs, random_state=random_state,
            early_stopping_rounds=early_stopping_rounds, n_elites=n_elites,
        )

    # ============================================================
    # 変数の準備（記述子パターンごとの固定列・GA対象列と、その和集合）
    # ============================================================
    def _prepare_variables(self):
        self._table_fixed = {}
        self._table_normal = {}
        union_normal = []
        for name, tab in self.tables.items():
            normal = [c for c in tab.columns if any(p in c for p in self.normal_patterns)]
            used = set(normal)
            self._table_fixed[name] = [c for c in tab.columns if c not in used]
            self._table_normal[name] = set(normal)
            for c in normal:
                if c not in union_normal:
                    union_normal.append(c)
        self.normal_vars = union_normal
        self.fixed_vars = []          # パターンごとに異なるので _table_fixed を使う
        print(f"[DEBUG] n_union_normal_vars: {len(self.normal_vars)}  "
              f"patterns: {self.table_names}")

    # ============================================================
    # GA セットアップ（染色体・初期集団・交叉・変異）
    # ============================================================
    def _setup_deap(self):
        if "FitnessMax" not in creator.__dict__:
            creator.create("FitnessMax", base.Fitness, weights=(1.0,))
        if "Individual" not in creator.__dict__:
            creator.create("Individual", list, fitness=creator.FitnessMax)

        self.toolbox = base.Toolbox()

        n_normal = len(self.normal_vars)
        n_cat = len(self.category_groups)
        self._n_normal_genes = n_normal

        lows, ups = [0.0] * n_normal, [1.0] * n_normal
        sel_idx = list(range(n_normal))
        self._gene_idx = {}

        def add_gene(name, lo, hi):
            self._gene_idx[name] = len(lows)
            lows.append(float(lo))
            ups.append(float(hi))
            return self._gene_idx[name]

        block_sel = list(sel_idx)
        if n_cat > 0:
            block_sel.append(add_gene("cat", 0.0, float(n_cat)))
        block_yvae = []
        if self.network_search == "pattern":
            block_yvae.append(add_gene("net", 1.0, 5.0))
        else:
            # エンコーダ（h）とデコーダ（hd）の層の数・ユニット数
            for n_name, h_name in (("n_layers", "h"), ("n_layers_dec", "hd")):
                block_yvae.append(add_gene(n_name, 0.0, float(self.max_hidden_layers + 1)))
                if self.hidden_exp_max >= self.hidden_exp_min:
                    for k in range(1, self.max_hidden_layers + 1):
                        block_yvae.append(add_gene(f"{h_name}{k}", float(self.hidden_exp_min),
                                                   float(self.hidden_exp_max + 1)))
        if self.latent_dim_fixed is None:
            block_yvae.append(add_gene("z_exp", float(self.z_exp_min), float(self.z_exp_max + 1)))
        if self.activations is not None and len(self.activations) > 1:
            block_yvae.append(add_gene("act", 0.0, float(len(self.activations))))
        block_yvae += [
            add_gene("alpha", *self.alpha_range),
            add_gene("beta", *self.beta_range),
            add_gene("lam", *self.lam_range),
        ]
        block_model = [add_gene("model", 0.0, float(len(self.model_candidates)))]
        if len(self.table_names) > 1:
            block_model.append(add_gene("pattern", 0.0, float(len(self.table_names))))
        if len(self.transforms) > 1:
            block_model.append(add_gene("transform", 0.0, float(len(self.transforms))))

        self._blocks = [block_sel, block_yvae, block_model]
        self._min_b = np.array(lows)
        self._max_b = np.array(ups)
        print(f"[DEBUG] n_genes={len(lows)}  blocks(sel/yvae/model)="
              f"{[len(b) for b in self._blocks]}  genes={list(self._gene_idx)}")

        # ---- 初期個体: 変数選択ブロックは GeneticAlgorithm.py と同じ3戦略のBeta分布、
        #      それ以外の遺伝子は範囲内で一様 ----
        _beta_params = [(0.5, 5.0), (2.0, 2.0), (5.0, 0.5)]
        extra_idx = [i for b in self._blocks[1:] for i in b] + (
            [self._gene_idx["cat"]] if n_cat > 0 else [])

        def create_ind():
            alpha, beta_b = random.choice(_beta_params)
            genes = [float(np.clip(beta_dist.rvs(alpha, beta_b), 0.0, 1.0)) for _ in range(n_normal)]
            genes += [0.0] * (len(lows) - n_normal)
            for i in extra_idx:
                genes[i] = random.uniform(lows[i], ups[i])
            return genes

        self.toolbox.register("individual", tools.initIterate, Individual, create_ind)
        self.toolbox.register("population", tools.initRepeat, list, self.toolbox.individual)

        # ---- 交叉: ブロック内で、遺伝子ごと独立に 50% で入れ替える（一様交叉） ----
        def _blockwise_mate(c1, c2):
            for block in self._blocks:
                for i in block:
                    if random.random() < 0.5:
                        c1[i], c2[i] = c2[i], c1[i]
            return c1, c2

        self.toolbox.register("mate", _blockwise_mate)

        # ---- 変異: GeneticAlgorithm.py と同じ（多項式境界変異 + リセット変異） ----
        # bit_flip_prob を指定したときは、変数選択の遺伝子をビット反転（docstring 冒頭「多様性の維持」）
        self.toolbox.register("mutate", make_mutate(n_normal, self._min_b, self._max_b,
                                                    getattr(self, "bit_flip_prob", None)))

        def _reset_mutate(individual, reset_prob=0.1):
            for i, (lo, hi) in enumerate(zip(self._min_b, self._max_b)):
                if random.random() < reset_prob:
                    individual[i] = random.uniform(lo, hi)
            return (individual,)

        self.toolbox.register("mutate_reset", _reset_mutate)
        self.toolbox.register("evaluate", self._fitness)

    # ============================================================
    # 染色体 -> 設定
    # ============================================================
    def _decode(self, individual):
        """染色体を設定 dict にデコードする。デコードできない（使える列・latent_dim が無い）なら None。"""
        ind = np.asarray(individual, dtype=float)
        g = self._gene_idx

        pattern = (self.table_names[_floor_gene(ind[g["pattern"]], len(self.table_names))]
                   if "pattern" in g else self.table_names[0])
        transform = (self.transforms[_floor_gene(ind[g["transform"]], len(self.transforms))]
                     if "transform" in g else self.transforms[0])
        model_name = self.model_candidates[_floor_gene(ind[g["model"]], len(self.model_candidates))]

        alpha = round(float(np.clip(ind[g["alpha"]], *self.alpha_range)), 1)
        beta = round(float(np.clip(ind[g["beta"]], *self.beta_range)), 1)
        lam = round(float(np.clip(ind[g["lam"]], *self.lam_range)), 1)

        # 列: そのパターンの固定列 + 選択した GA 対象列（カテゴリ除外を適用）
        excluded = None
        if self.category_groups:
            cat_idx = int(np.floor(ind[g["cat"]]))
            if 1 <= cat_idx <= len(self.category_groups):
                excluded = self.category_groups[cat_idx - 1]
        normal_here = self._table_normal[pattern]
        selected_normals = [
            v for v, gene in zip(self.normal_vars, ind[:self._n_normal_genes])
            if gene >= 0.5 and v in normal_here
        ]
        columns = list(self._table_fixed[pattern]) + selected_normals
        if excluded is not None:
            if not any(p in c for p in excluded for c in columns):
                excluded = None      # このパターンには該当する列が無い（除外なしと同じ）
            else:
                columns = [c for c in columns if not any(p in c for p in excluded)]
                selected_normals = [c for c in selected_normals if not any(p in c for p in excluded)]
        if len(columns) == 0:
            return None

        n_in = len(columns)

        # latent_dim（隠れ層より先に決める。docstring 冒頭「latent_dim について」）
        if self.latent_dim_fixed is not None:
            z_dim_gene = z_dim = self.latent_dim_fixed
        else:
            z_exp = int(min(int(np.floor(ind[g["z_exp"]])), self.z_exp_max))
            z_exp = max(z_exp, self.z_exp_min)
            z_dim_gene = z_dim = 2 ** z_exp

        hidden = hidden_dec = None
        if self.network_search == "pattern":
            net = int(min(int(np.floor(ind[g["net"]])), 4))
            net = max(net, 1)
        else:
            if z_dim >= n_in:
                if self.latent_dim_fixed is not None:
                    return None      # 入力の列数が latent_dim 以下（次元圧縮にならない）
                while z_dim >= n_in and z_dim > 1:
                    z_dim //= 2
                if z_dim < 2 ** self.z_exp_min:
                    return None      # latent_dim が範囲（2 ** z_exp_min 以上）に入らない
            # 層の数・ユニット数（docstring 冒頭「ネットワーク構造（free）」）。
            # どの層も latent_dim より大きくする（逆ボトルネックにしない）。
            # エンコーダは入力側から、デコーダは出力側から数える（デコーダは最後に計算の順に並べ直す）
            hidden = self._decode_layers(ind, "n_layers", "h", n_in, z_dim)
            hidden_dec = self._decode_layers(ind, "n_layers_dec", "hd", n_in, z_dim)[::-1]

        upper = (max_latent_dim(None, n_in, hidden=hidden) if hidden is not None
                 else max_latent_dim(net, n_in))
        if upper < 1:
            return None
        if self.latent_dim_fixed is not None:
            if z_dim > upper:
                return None          # 入力の列数が latent_dim 以下（次元圧縮にならない）
        else:
            # pattern のとき: 2 ** z_exp を、直前の Dense 層の次元数より小さい最大の2のべき乗に切り下げる
            # （free のときは上で隠れ層を z_dim より大きくしているので切り下げは起きない）
            while z_dim > upper and z_dim > 1:
                z_dim //= 2
        if hidden is not None:
            net = "-".join(str(v) for v in [n_in] + hidden + [int(z_dim)] + hidden_dec + [n_in])

        out = {
            "pattern": pattern, "transform": transform,
            "model_name": model_name,
            "net": net, "z_dim": int(z_dim), "z_dim_gene": int(z_dim_gene),
            "alpha": alpha, "beta": beta, "lam": lam,
            "columns": columns,
            "normal_variables": selected_normals,
            "excluded_category": excluded,
        }
        if hidden is not None:
            out["hidden"] = list(hidden)
            out["hidden_dec"] = list(hidden_dec)
        if self.activations is not None:
            out["activation"] = (self.activations[_floor_gene(ind[g["act"]], len(self.activations))]
                                 if "act" in g else self.activations[0])
        return out

    def _decode_layers(self, ind, n_name, h_name, n_in, z_dim):
        """隠れ層のユニット数のリスト（入力・出力の側から z の側へ。docstring 冒頭「ネットワーク構造（free）」）。
        どの層も latent_dim より大きく、直前の層より小さくする（逆ボトルネックにしない）。"""
        g = self._gene_idx
        e_min = max(self.hidden_exp_min, int(np.floor(np.log2(z_dim))) + 1)
        n_layers = _floor_gene(ind[g[n_name]], self.max_hidden_layers + 1)
        layers, prev = [], n_in
        for k in range(1, n_layers + 1):
            if f"{h_name}{k}" not in g or e_min > self.hidden_exp_max:
                break
            e = int(min(max(int(np.floor(ind[g[f"{h_name}{k}"]])), e_min), self.hidden_exp_max))
            units = 2 ** e
            while units >= prev and units > 1:
                units //= 2
            if units <= z_dim or units >= prev:
                break
            layers.append(int(units))
            prev = units
        return layers

    # ============================================================
    # 1回分の学習・予測（適合度の内側CV、DCVの外側fold、最終学習の共通処理）
    # ============================================================
    def x_types_names(self, cfg):
        """cfg の列の種類（列名。dummy_mode="typed" のときのみ。それ以外は None）。"""
        if self._x_types_by_pattern is None:
            return None
        return subset_x_types(self._x_types_by_pattern[cfg["pattern"]], cfg["columns"])

    def x_types_spec(self, cfg):
        """YVAE の x_types 引数（列の位置）。dummy_mode="typed" でなければ None。"""
        t = self.x_types_names(cfg)
        return None if t is None else to_index_spec(t, list(cfg["columns"]))

    def x_scaling(self, cfg, train_pos):
        """YVAE への入力のスケーリング（train_pos の行の統計量で全列を標準化）。
        戻り値: (mean, std)。値が一定の列は std = 1。
        dummy_mode="typed" のときは、ダミー変数の列は mean = 0・std = 1（0/1 のまま）。"""
        tab = self.tables[cfg["pattern"]][cfg["columns"]]
        X = tab.to_numpy(dtype=float)[np.asarray(train_pos, dtype=int)]
        mean = X.mean(axis=0)
        sd = X.std(axis=0, ddof=1)
        std = np.where(sd < 1e-12, 1.0, sd)
        t = self.x_types_names(cfg)
        if t is not None:
            dm = dummy_mask(t, list(cfg["columns"]))
            mean, std = np.where(dm, 0.0, mean), np.where(dm, 1.0, std)
        return mean, std

    def _param_dict_for(self, seed):
        """回帰モデルの学習に使う param_dict。split_per_seed=True なら _seed（HGP などの乱数）をシードにする。"""
        if self.split_per_seed:
            return {**self.param_dict, "_seed": int(seed)}
        return self.param_dict

    def _prepare_x(self, cfg, train_pos, other_pos):
        tab = self.tables[cfg["pattern"]][cfg["columns"]]
        X = tab.to_numpy(dtype=float)
        x_tr, x_ot = X[train_pos].copy(), X[other_pos].copy()
        mean, std = self.x_scaling(cfg, train_pos)
        x_tr = (x_tr - mean) / std
        x_ot = (x_ot - mean) / std
        return x_tr, x_ot

    def fit_predict(self, cfg, train_pos, test_pos, seed=None, return_models=False):
        """
        train_pos の行で YVAE と GP を学習し、test_pos の行を予測する。
        戻り値: dict
            pred      : test_pos の予測値（元のスケール。Series、index は y の index）
            mu_train, mu_test : 潜在変数の平均（ndarray）
            yvae, gp  : return_models=True のときのみ（学習済みの YVAE と GP モデル）
        """
        import torch
        torch.set_num_threads(1)

        train_pos = np.asarray(train_pos, dtype=int)
        test_pos = np.asarray(test_pos, dtype=int)
        seed = self.random_state if seed is None else int(seed)

        x_tr, x_te = self._prepare_x(cfg, train_pos, test_pos)

        y_t = self._y_t_cache[cfg["transform"]]
        y_tr_t = y_t.iloc[train_pos]
        y_te_t = y_t.iloc[test_pos]
        ym, ys = float(y_tr_t.mean()), float(y_tr_t.std())
        ys = ys if ys > 1e-12 else 1.0
        y_tr_std = ((y_tr_t - ym) / ys).to_numpy(dtype=float)

        if cfg.get("hidden") is not None:        # network_search="free" の結果
            net_kw = {"hidden": tuple(cfg["hidden"]), "decoder_hidden": tuple(cfg["hidden_dec"])}
        else:                                     # network_search="pattern" の結果（以前の版）
            net_kw = {"network_pattern": int(cfg["net"])}
        yvae = YVAE(input_dim=x_tr.shape[1], latent_dim=cfg["z_dim"], **net_kw,
                    alpha=cfg.get("alpha", 1.0), beta=cfg["beta"], lambda_y=cfg["lam"],
                    activation=cfg.get("activation", "relu"), x_types=self.x_types_spec(cfg),
                    random_state=seed, **self.yvae_params)
        yvae.fit(x_tr, y_tr_std)
        mu_tr, mu_te = yvae.encode(x_tr), yvae.encode(x_te)

        z_cols = [f"z{i}" for i in range(mu_tr.shape[1])]
        z_tr = pd.DataFrame(mu_tr, index=y_tr_t.index, columns=z_cols)
        z_te = pd.DataFrame(mu_te, index=y_te_t.index, columns=z_cols)
        nz = z_tr.std() > 1e-12                      # 値が変わらない潜在変数は GP に渡さない
        if not nz.any():
            raise ValueError("all latent variables are constant")
        z_tr, z_te = z_tr.loc[:, nz], z_te.loc[:, nz]

        trainer, predictor = RegressionModelTrainer(), RegressionResultOutputter()
        name = cfg["model_name"]
        with open(os.devnull, "w") as devnull:
            with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
                gp = trainer.train_model(self._param_dict_for(seed), name, z_tr, y_tr_t, fold=self.model_cv_fold)
        if gp is None:
            raise ValueError(f"train_model returned None for {name}")
        pred_t = predictor.predict_all({name: gp}, [name], z_tr, z_te, y_tr_t, y_te_t)[name]
        pred_t = pd.Series(np.ravel(np.asarray(pred_t, dtype=float)), index=y_te_t.index)
        pred = self.y_inverse_fn(pred_t, cfg["transform"])

        out = {"pred": pred, "mu_train": mu_tr, "mu_test": mu_te}
        if return_models:
            out["yvae"], out["gp"] = yvae, gp
            # 潜在空間の任意の点から予測するための情報（predict_from_mu で使う）
            out["z_train_df"], out["y_train_t"] = z_tr, y_tr_t
            out["z_used"] = nz.to_numpy()
            out["x_scaling"] = self.x_scaling(cfg, train_pos)
        return out

    def predict_from_mu(self, cfg, fitted, mu_new):
        """潜在空間の点 mu_new（n×z_dim）から y を予測する（元のスケール）。
        fitted は fit_predict(..., return_models=True) の戻り値。"""
        mu_new = np.atleast_2d(np.asarray(mu_new, dtype=float))
        z_cols = [f"z{i}" for i in range(mu_new.shape[1])]
        z_new = pd.DataFrame(mu_new, columns=z_cols).loc[:, fitted["z_used"]]
        name = cfg["model_name"]
        dummy_y = pd.Series(np.zeros(len(z_new)), index=z_new.index)
        predictor = RegressionResultOutputter()
        with open(os.devnull, "w") as devnull:
            with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
                pred_t = predictor.predict_all({name: fitted["gp"]}, [name], fitted["z_train_df"],
                                               z_new, fitted["y_train_t"], dummy_y)[name]
        pred_t = pd.Series(np.ravel(np.asarray(pred_t, dtype=float)), index=z_new.index)
        return self.y_inverse_fn(pred_t, cfg["transform"])

    def decode_to_x(self, cfg, fitted, mu_new, binarize=False):
        """潜在空間の点 mu_new をデコーダで x に戻し、元の単位の DataFrame（列は cfg["columns"]）で返す
        （学習側の平均・標準偏差で標準化を戻す。dummy_mode="standardize" ではダミー変数の列は 0/1 付近の連続値、
        "typed" では確率。binarize=True なら 0/1 にする（"typed" のときのみ意味がある））。"""
        z_ = np.atleast_2d(np.asarray(mu_new, dtype=float))
        x_hat = fitted["yvae"].decode_binary(z_) if binarize else fitted["yvae"].decode(z_)
        mean, std = fitted["x_scaling"]
        return pd.DataFrame(x_hat * std + mean, columns=cfg["columns"])

    # ============================================================
    # CV 予測（適合度と、最良個体の予測値の出力に共通）
    # ============================================================
    def cv_predict(self, cfg, seed=None):
        """sample_pos の行を cv_fold 分割し、各分割のテスト側の予測値（元のスケール）を返す。
        seed: YVAE の学習のシード（fold k は seed + k）。None なら random_state。
        戻り値: (pred Series, fold 番号の Series)。index は y の index（sample_pos の行のみ）。"""
        base_seed = self.random_state if seed is None else int(seed)
        pos = self.sample_pos
        kf = KFold(n_splits=self.cv_fold, shuffle=True,
                   random_state=base_seed if self.split_per_seed else self.split_seed)
        idx = self.y_orig.index[pos]
        pred = pd.Series(np.nan, index=idx, dtype=float)
        fold_no = pd.Series(-1, index=idx, dtype=int)
        for k, (tr, te) in enumerate(kf.split(pos)):
            res = self.fit_predict(cfg, pos[tr], pos[te], seed=base_seed + k)
            pred.iloc[te] = res["pred"].to_numpy(dtype=float)
            fold_no.iloc[te] = k
        return pred, fold_no

    # ============================================================
    # 適合度: cv_fold 分割 CV の r2（元のスケール）
    # ============================================================
    def _fitness(self, individual):
        cfg = self._decode(individual)
        if cfg is None:
            return (-np.inf,)
        r2s = []
        for seed in (self.fitness_seeds or [self.random_state]):
            try:
                pred, _ = self.cv_predict(cfg, seed=seed)
            except Exception as e:
                print(f"[WARN] fitness raised exception ({cfg['model_name']}, net={cfg['net']}, "
                      f"z={cfg['z_dim']}, seed={seed}): {e}")
                return (-np.inf,)
            p = pred.to_numpy(dtype=float)
            if not np.isfinite(p).all():
                return (-np.inf,)
            r2s.append(float(r2_score(self.y_orig.loc[pred.index].to_numpy(dtype=float), p)))
        return (float(np.mean(r2s)),)      # シードが 1 つなら、その r2（以前の版と同じ）

    # ============================================================
    # 適合度のキャッシュ（docstring 冒頭「適合度のキャッシュ」）
    # ============================================================
    @staticmethod
    def _cache_key_from_cfg(cfg):
        if cfg is None:
            return None
        net = ((tuple(cfg["hidden"]), tuple(cfg["hidden_dec"])) if cfg.get("hidden") is not None
               else ("pattern", int(cfg["net"])))
        return (cfg["pattern"], cfg["transform"], cfg["model_name"], tuple(cfg["columns"]),
                net, int(cfg["z_dim"]), float(cfg.get("alpha", 1.0)), float(cfg["beta"]), float(cfg["lam"]),
                cfg.get("activation", "relu"))

    def _cache_key(self, individual):
        return self._cache_key_from_cfg(self._decode(individual))

    def _save_cache(self):
        path = getattr(self, "_cache_path", None)
        if not path:
            return
        import pickle
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(self._fitness_cache, f)
        os.replace(tmp, path)
        if getattr(self, "keep_all_models", False):
            bpath = path.replace(".fitness_cache.pkl", ".best_by_model.pkl")
            with open(bpath + ".tmp", "wb") as f:
                pickle.dump({m: (fv, list(ind)) for m, (fv, ind) in self._best_by_model.items()}, f)
            os.replace(bpath + ".tmp", bpath)

    # ============================================================
    # モデルごとの最良個体の保持（docstring 冒頭「Research7 の変更」の keep_all_models）
    # ============================================================
    def _update_best_by_model(self, individuals, fits):
        best = self.__dict__.setdefault("_best_by_model", {})
        for ind, f in zip(individuals, fits):
            fv = float(f[0])
            if not np.isfinite(fv):
                continue
            cfg = self._decode(ind)
            if cfg is None:
                continue
            m = cfg["model_name"]
            if m not in best or fv > best[m][0]:
                best[m] = (fv, list(ind))

    def _restore_missing_models(self, pop):
        """集団にいないモデルがあれば、そのモデルの最良個体（無ければランダムな個体）を、適合度の低い個体と入れ替える。"""
        models = []
        for ind in pop:
            cfg = self._decode(ind)
            models.append(None if cfg is None else cfg["model_name"])
        count = {m: models.count(m) for m in self.model_candidates}
        missing = [m for m in self.model_candidates if count[m] == 0]
        if not missing:
            return
        best = self.__dict__.setdefault("_best_by_model", {})
        new_inds, restored, created = [], [], []
        for m in missing:
            if m in best:
                ind = Individual(best[m][1])
                ind.fitness.values = (best[m][0],)
                restored.append(m)
            else:
                ind = self.toolbox.individual()
                ind[self._gene_idx["model"]] = self.model_candidates.index(m) + 0.5
                created.append((m, ind))
            new_inds.append((m, ind))
        if created:
            fits = self._evaluate_individuals([ind for _, ind in created])
            for (m, ind), f in zip(created, fits):
                ind.fitness.values = f
            self._eval_counter += len(created)
        order = sorted(range(len(pop)), key=lambda i: pop[i].fitness.values[0])     # 適合度の低い順
        replaced = 0
        for m, ind in new_inds:
            for i in order:
                mi = models[i]
                if mi is not None and count.get(mi, 0) <= 1:
                    continue                       # そのモデルの最後の 1 個体は残す
                pop[i] = ind
                if mi is not None:
                    count[mi] -= 1
                models[i] = m
                count[m] = count.get(m, 0) + 1
                order.remove(i)
                replaced += 1
                break
        print(f"[KEEP MODELS] restored best: {restored}  new random: {[m for m, _ in created]}  "
              f"replaced: {replaced}")

    def best_per_model_in_last_pop(self):
        """最終世代の集団の、モデルごとの最良個体（適合度・設定）のリスト（適合度の高い順）。"""
        rows = {}
        for ind in getattr(self, "_last_pop", []):
            cfg = self._decode(ind)
            if cfg is None or not ind.fitness.valid:
                continue
            fv = float(ind.fitness.values[0])
            m = cfg["model_name"]
            if m not in rows or fv > rows[m]["fitness"]:
                rows[m] = {"model": m, "fitness": fv, "cfg": cfg}
        return sorted(rows.values(), key=lambda r: -r["fitness"])

    def _after_generation(self, pop, diversity, generation):
        """diversity が immigrant_diversity を下回ったら、適合度の低い個体をランダムな個体に入れ替える。
        keep_all_models=True なら、その後、集団にいないモデルの最良個体を戻す。最後に集団を _last_pop に覚える。"""
        self._immigrate(pop, diversity)
        if self.keep_all_models:
            self._restore_missing_models(pop)
        self._last_pop = [self.toolbox.clone(ind) for ind in pop]

    def _immigrate(self, pop, diversity):
        if self.immigrant_diversity is None or diversity >= self.immigrant_diversity:
            return
        n = max(1, int(round(len(pop) * self.immigrant_frac)))
        order = sorted(range(len(pop)), key=lambda i: pop[i].fitness.values[0])   # 適合度の低い順
        new = [self.toolbox.individual() for _ in range(n)]
        for ind, f in zip(new, self._evaluate_individuals(new)):
            ind.fitness.values = f
        self._eval_counter += len(new)
        for i, ind in zip(order[:n], new):
            pop[i] = ind
        print(f"[IMMIGRANT] diversity {diversity:.3f} < {self.immigrant_diversity}: "
              f"replaced the worst {n} individuals with random ones")

    def _evaluate_individuals(self, individuals):
        """重複・計算済みの条件を除いてから並列計算し、全個体の適合度を返す。"""
        cache = self.__dict__.setdefault("_fitness_cache", {})
        keys = [self._cache_key(ind) for ind in individuals]
        todo, todo_ind = [], []
        for k, ind in zip(keys, individuals):
            if k is None or k in cache or k in todo:
                continue
            todo.append(k)
            todo_ind.append(ind)
        if todo_ind:
            # キャッシュはワーカーに送らない（送るとワーカーへ渡すデータが毎回大きくなるため）
            saved, self._fitness_cache = self._fitness_cache, {}
            try:
                fits = parallel_with_retry(self.toolbox.evaluate, todo_ind, self.n_jobs)
            finally:
                self._fitness_cache = saved
            for k, f in zip(todo, fits):
                cache[k] = tuple(f)
        out = [(-np.inf,) if k is None else cache[k] for k in keys]
        if getattr(self, "keep_all_models", False):
            self._update_best_by_model(individuals, out)
        if todo_ind:
            self._save_cache()
        n_hit = sum(1 for k in keys if k is not None) - len(todo)
        print(f"[CACHE] individuals: {len(individuals)}  computed: {len(todo)}  "
              f"from cache: {n_hit}  (cache size: {len(cache)})")
        return out

    # ============================================================
    # 実行: 基底クラスの run() に、最良個体の適合度を加える
    # ============================================================
    def run(self, checkpoint_path=None):
        import pickle
        self._fitness_cache = {}
        self._best_by_model = {}
        self._last_pop = []
        self._cache_path = (checkpoint_path + ".fitness_cache.pkl") if checkpoint_path else None
        bpath = (checkpoint_path + ".best_by_model.pkl") if checkpoint_path else None
        if self.keep_all_models and bpath and os.path.exists(bpath):
            with open(bpath, "rb") as f:
                saved = pickle.load(f)
            self._best_by_model = {m: (fv, genes) for m, (fv, genes) in saved.items()}
            print(f"[KEEP MODELS] loaded best individuals of {len(self._best_by_model)} models: {bpath}")
        if self._cache_path and os.path.exists(self._cache_path):
            try:
                with open(self._cache_path, "rb") as f:
                    self._fitness_cache = pickle.load(f)
                print(f"[CACHE] loaded {len(self._fitness_cache)} entries: {self._cache_path}")
            except Exception as e:
                print(f"[CACHE] could not load {self._cache_path} ({e}); start with an empty cache")
                self._fitness_cache = {}
        # 以前の版（deap.creator.Individual を使っていた版）のチェックポイントは、
        # 個体をこのモジュールの Individual に変換して保存し直してから再開する
        if checkpoint_path and os.path.exists(checkpoint_path):
            import pickle
            with open(checkpoint_path, "rb") as f:
                ckpt = pickle.load(f)
            changed = False
            for key in ("pop", "elite_pool"):
                if key in ckpt and any(type(ind) is not Individual for ind in ckpt[key]):
                    ckpt[key] = [_to_module_individual(ind) for ind in ckpt[key]]
                    changed = True
            if changed:
                tmp = checkpoint_path + ".tmp"
                with open(tmp, "wb") as f:
                    pickle.dump(ckpt, f)
                os.replace(tmp, checkpoint_path)
                print(f"[RESTART] checkpoint converted to GAOptimizationYVAE.Individual: {checkpoint_path}")
            # チェックポイントの集団・エリートの適合度をキャッシュに入れる
            n0 = len(self._fitness_cache)
            for key in ("pop", "elite_pool"):
                for ind in ckpt.get(key, []):
                    if getattr(ind, "fitness", None) is not None and ind.fitness.valid:
                        k = self._cache_key(ind)
                        if k is not None:
                            self._fitness_cache.setdefault(k, tuple(ind.fitness.values))
            print(f"[CACHE] added {len(self._fitness_cache) - n0} entries from the checkpoint")
        result = super().run(checkpoint_path=checkpoint_path)
        # GA が最後まで終わったらキャッシュも消す（チェックポイントと同じ扱い）
        if self._cache_path and os.path.exists(self._cache_path) and \
                not (checkpoint_path and os.path.exists(checkpoint_path)):
            os.remove(self._cache_path)
            if bpath and os.path.exists(bpath):
                os.remove(bpath)
        result["best_fitness"] = result["fitness_history"][-1]
        return result
