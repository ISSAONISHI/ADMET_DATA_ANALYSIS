# -*- coding: utf-8 -*-
"""
Created on Wed Mar 18 16:25:30 2026

@author: Issa Onishi

遺伝的アルゴリズム（GA）による記述子の変数選択。

選択対象:
  - normal_select_variables に一致する列（部分一致）を、列ごとにON/OFFで選択する。
  - 上記に一致しない列（実験条件など）は常に固定して使う。
  - category_groups を渡した場合は、カテゴリ単位の除外（最大1カテゴリ）も同時に探索する。

適合度は、選択した列でのモデルのK-fold CV予測値に対するr2。
"""

import os
import time
import pickle
import contextlib
import numpy as np
import pandas as pd
import random
from scipy.stats import beta as beta_dist

from deap import base, creator, tools
from joblib import Parallel, delayed
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score

from onikit.machine_learning_pipeline import RegressionModelTrainer, RegressionResultOutputter


class GAVariableSelector:

    def __init__(self,
                 X_df,
                 y,
                 param_dict,
                 model_name="PLS",
                 normal_select_variables=None,
                 category_groups=None,
                 population_size=100,
                 n_generations=150,
                 crossover_prob=0.5,
                 mutation_prob=0.2,
                 tournament_size=3,
                 selection_method="tournament",
                 outer_fold=5,
                 inner_fold=5,
                 n_jobs=None,
                 random_state=42,
                 early_stopping_rounds=15,
                 n_elites=3):

        self.X_df = X_df.copy()
        self.y = pd.Series(y)

        self.param_dict = param_dict
        self.model_name = model_name

        # GAの選択対象とする列名のパターン（部分一致）。
        # 一致しない列は常に固定して使う。
        self.normal_patterns = normal_select_variables or []

        # category_groups: 選択可能なカテゴリを定義するパターンリストのリスト。
        # 各要素は1つのカテゴリを識別する列名の部分文字列のリスト
        # （例: [["Eads"], ["CoreShell_ElectroNegativity"]]）。
        # cat_geneが染色体の末尾に追加される。floor(cat_gene) == 0なら
        # 除外なし、floor(cat_gene) == i ならカテゴリi-1を除外。
        self.category_groups = category_groups or []

        self.population_size = population_size
        self.n_generations = n_generations
        self.crossover_prob = crossover_prob
        self.mutation_prob = mutation_prob
        self.tournament_size = tournament_size
        self.selection_method = selection_method
        self.outer_fold = outer_fold
        self.inner_fold = inner_fold
        self.n_jobs = n_jobs
        self.random_state = random_state
        self.early_stopping_rounds = early_stopping_rounds
        self.n_elites              = n_elites

        # _eval_counterはrun()内でのみ更新する。
        # 並列評価中に_fitness内でインクリメントすると、worker processは
        # selfの独立したコピーを持つため、インクリメントがメインプロセスに
        # 反映されない。
        self._eval_counter = 0

        random.seed(random_state)
        np.random.seed(random_state)

        self._prepare_variables()
        self._setup_deap()

    # ============================================================
    # 変数の準備
    # ============================================================
    def _prepare_variables(self):
        cols = self.X_df.columns

        # GAで選択する列 / 常に固定して使う列
        self.normal_vars = [c for c in cols if any(p in c for p in self.normal_patterns)]
        used = set(self.normal_vars)
        self.fixed_vars = [c for c in cols if c not in used]

        print(f"[DEBUG] n_normal_vars: {len(self.normal_vars)}, "
              f"n_fixed_vars: {len(self.fixed_vars)}")

    # ============================================================
    # GAセットアップ
    # ============================================================
    def _setup_deap(self):
        if "FitnessMax" not in creator.__dict__:
            creator.create("FitnessMax", base.Fitness, weights=(1.0,))
        if "Individual" not in creator.__dict__:
            creator.create("Individual", list, fitness=creator.FitnessMax)

        self.toolbox = base.Toolbox()

        # 遺伝子ベクトルの構造:
        #
        # [ b0, b1, ..., b(n_normal-1),   <- normal_vars: 0.0~1.0
        #   cat_gene ]                    <- カテゴリ除外（category_groupsが空でないときのみ）
        #
        # _construct_features / _decode:
        #   ind[:n_normal]  -> 列の選択ビット（>= 0.5なら選択）
        #   ind[-1]         -> cat_gene（category_groupsが空でないときのみ）
        #
        # cat_gene: [0, n_categories]内のfloat
        #   floor == 0              -> カテゴリ除外なし
        #   floor == i (i >= 1)     -> category_groups[i-1]のパターンを列から除外

        n_normal = len(self.normal_vars)

        normal_min = np.zeros(n_normal)
        normal_max = np.ones(n_normal)

        n_cat = len(self.category_groups)
        if n_cat > 0:
            # cat_gene in [0, n_cat]: floor 0 = 除外なし、floor i = カテゴリi-1を除外
            cat_min = np.array([0.0])
            cat_max = np.array([float(n_cat)])
            self._min_b = np.concatenate([normal_min, cat_min])
            self._max_b = np.concatenate([normal_max, cat_max])
        else:
            self._min_b = normal_min
            self._max_b = normal_max

        self._n_normal_genes = n_normal

        print(f"[DEBUG] n_normal_genes={n_normal}  n_category_groups={n_cat}")

        # ---- 多様な初期個体の生成 ----
        # 3つの戦略を均等な比率で混ぜることで、初期集団がほぼ空から
        # ほぼ全選択まで、幅広いスパース度をカバーするようにする:
        #
        # 戦略A（スパース）: Beta(0.5, 5) -> ほとんどの遺伝子が0付近（10~20%選択）。
        #   根拠: 最適な記述子は少数の情報量の高いサブセットであることが多い。
        #
        # 戦略B（中庸）:     Beta(2, 2)   -> 0.5を中心とした対称な釣鐘型（~50%選択）。
        #
        # 戦略C（密）:       Beta(5, 0.5) -> ほとんどの遺伝子が1付近（80~90%選択）。
        #   根拠: 豊富な特徴量セットからGAに刈り込ませることを可能にする。
        #
        # cat_gene: [0, n_cat]で一様。

        _beta_params = [
            (0.5, 5.0),   # sparse
            (2.0, 2.0),   # medium
            (5.0, 0.5),   # dense
        ]

        def create_ind():
            alpha, beta_b = random.choice(_beta_params)
            # 選択遺伝子: 個体ごとのスパース度をBetaから抽出
            normal_genes = [
                np.clip(beta_dist.rvs(alpha, beta_b), 0.0, 1.0)
                for _ in range(n_normal)
            ]

            if n_cat > 0:
                cat_gene = [random.uniform(0.0, float(n_cat))]
                return normal_genes + cat_gene
            return normal_genes

        self.toolbox.register("individual", tools.initIterate,
                              creator.Individual, create_ind)
        self.toolbox.register("population", tools.initRepeat,
                              list, self.toolbox.individual)

        # 2種類の交叉演算子: 二点交叉（局所構造を活用）と
        # 一様交叉（相関ブロックを破壊し多様性を高める）。
        # _adaptive_mate()がこの2つをランダムに選ぶ。
        self.toolbox.register("mate_twopoint", tools.cxTwoPoint)
        self.toolbox.register("mate_uniform",  tools.cxUniform, indpb=0.5)

        def _adaptive_mate(c1, c2):
            """二点交叉と一様交叉を50/50で混合する。"""
            if random.random() < 0.5:
                return self.toolbox.mate_twopoint(c1, c2)
            return self.toolbox.mate_uniform(c1, c2)

        self.toolbox.register("mate", _adaptive_mate)

        # 多項式境界突然変異（eta=20 -> 現在値付近できめ細かく変異）。
        # run()内で低確率で適用されるリセット変異で補完する。
        self.toolbox.register(
            "mutate", tools.mutPolynomialBounded,
            low=list(self._min_b),
            up=list(self._max_b),
            eta=20.0,
            indpb=0.05
        )

        # リセット変異: 遺伝子のランダムな一部を新しいランダム値に置き換える。
        # 深い局所最適から脱出するため低確率で適用（run()参照）。
        def _reset_mutate(individual, reset_prob=0.1):
            """
            遺伝子ごとにreset_probの確率で、[min_b, max_b]から新しく
            一様ランダムに引いた値に置き換える。
            通常のステップでは多項式変異を維持する。
            """
            for i, (lo, hi) in enumerate(zip(self._min_b, self._max_b)):
                if random.random() < reset_prob:
                    individual[i] = random.uniform(lo, hi)
            return (individual,)

        self.toolbox.register("mutate_reset", _reset_mutate)

        self.toolbox.register("evaluate", self._fitness)

    # ============================================================
    # 個体 -> 特徴量列
    # ============================================================
    def _construct_features(self, individual):
        ind      = np.array(individual)
        n_normal = self._n_normal_genes

        # 選択ビットの処理の前にcat_geneを抽出して切り離す
        if self.category_groups:
            cat_idx = int(np.floor(ind[-1]))  # 0 = 除外なし、i >= 1 = カテゴリi-1を除外
            ind = ind[:-1]
        else:
            cat_idx = 0

        selected_normals = [
            v for v, gene in zip(self.normal_vars, ind[:n_normal])
            if gene >= 0.5
        ]

        cols = list(self.fixed_vars) + selected_normals

        # カテゴリ除外の適用: 除外対象カテゴリに一致する列を全て除去
        if cat_idx >= 1 and cat_idx <= len(self.category_groups):
            excl_patterns = self.category_groups[cat_idx - 1]
            cols = [c for c in cols if not any(p in c for p in excl_patterns)]

        if len(cols) == 0:
            return None

        return self.X_df[cols]

    # ============================================================
    # Fitness
    # ============================================================
    def _fitness(self, individual):
        # 評価回数のカウンタはここでは更新しない。
        # 並列モード（lokyバックエンドのParallel）では、各workerはselfの
        # pickle化されたコピーを受け取り、worker内でのインクリメントは
        # メインプロセスに反映されないため。
        # カウンタは各Parallel呼び出し後にrun()内で加算する。
        X = self._construct_features(individual)

        if X is None:
            return (-np.inf,)

        kf = KFold(n_splits=self.outer_fold, shuffle=True,
                   random_state=self.random_state)

        all_pred = []
        all_true = []
        trainer   = RegressionModelTrainer()
        predictor = RegressionResultOutputter()

        for tr, te in kf.split(X):
            x_tr, x_te = X.iloc[tr], X.iloc[te]
            y_tr, y_te = self.y.iloc[tr], self.y.iloc[te]

            std = x_tr.std()
            nz  = (std != 0) & (std.notna())
            x_tr = x_tr.loc[:, nz]
            x_te = x_te.loc[:, nz]

            try:
                with open(os.devnull, 'w') as devnull:
                    with contextlib.redirect_stdout(devnull), contextlib.redirect_stderr(devnull):
                        model = trainer.train_model(
                            self.param_dict, self.model_name, x_tr, y_tr, fold=self.inner_fold
                        )
            except Exception as e:
                import traceback
                print(f"[WARN] train_model raised exception for {self.model_name}: {e}")
                traceback.print_exc()
                return (-np.inf,)

            if model is None:
                print(f"[WARN] train_model returned None for {self.model_name} "
                      f"(n_cols={x_tr.shape[1]}, n_rows={x_tr.shape[0]})")
                return (-np.inf,)

            try:
                pred = predictor.predict_all(
                    {self.model_name: model}, [self.model_name],
                    x_tr, x_te, y_tr, y_te
                )[self.model_name]
            except Exception as e:
                print(f"[WARN] predict_all raised exception for {self.model_name}: {e}")
                return (-np.inf,)

            all_pred.extend(np.ravel(pred))
            all_true.extend(np.ravel(y_te))

        r2 = r2_score(all_true, all_pred)
        return (r2,)

    # ============================================================
    # 個体の評価（並列）。サブクラスで上書きできるように分けている（動作は従来と同じ）
    # ============================================================
    def _evaluate_individuals(self, individuals):
        return Parallel(n_jobs=self.n_jobs)(
            delayed(self.toolbox.evaluate)(ind) for ind in individuals
        )

    # ============================================================
    # Run
    # ============================================================
    def _after_generation(self, pop, diversity, generation):
        """各世代の最後（エリートを集団に戻し、diversity を計算した後）に呼ぶ。既定は何もしない
        （以前の版と同じ）。pop をその場で書き換えてよい（書き換えた集団がチェックポイントに保存される）。"""
        return None

    def run(self, checkpoint_path=None):
        """
        checkpoint_path: str or None
            指定した場合、チェックポイントの保存・復元を行う。
            例: checkpoint_path="ga_checkpoint.pkl"

        Early stopping:
            best fitnessがself.early_stopping_rounds世代連続で改善しない
            場合に探索を終了する。
        """
        start_gen = 0
        elite_pool = []          # 全世代を通じたtop n_elites個体
        no_improve_count = 0
        fitness_history = []

        # チェックポイントから復元
        if checkpoint_path and os.path.exists(checkpoint_path):
            print(f"[RESTART] loading checkpoint: {checkpoint_path}")
            with open(checkpoint_path, 'rb') as f:
                ckpt = pickle.load(f)
            pop                = ckpt['pop']
            elite_pool         = ckpt['elite_pool']
            start_gen          = ckpt['generation']
            self._eval_counter = ckpt['eval_counter']
            no_improve_count   = ckpt.get('no_improve_count', 0)
            fitness_history    = ckpt.get('fitness_history', [])
            best_ever          = elite_pool[0]
            print(f"[RESTART] resuming from Gen {start_gen}, "
                  f"best fitness: {best_ever.fitness.values[0]:.4f}, "
                  f"no_improve_count: {no_improve_count}")
        else:
            pop = self.toolbox.population(n=self.population_size)
            print("[DEBUG] pop:", len(pop))

            fits = self._evaluate_individuals(pop)
            for ind, f in zip(pop, fits):
                ind.fitness.values = f

            self._eval_counter += len(pop)

            # 第0世代からエリートプールを初期化
            elite_pool = [self.toolbox.clone(ind)
                          for ind in tools.selBest(pop, min(self.n_elites, len(pop)))]
            best_ever  = elite_pool[0]
            fitness_history.append(best_ever.fitness.values[0])

        for g in range(start_gen, self.n_generations):
            gen_start = time.time()
            print(f"\nGen {g+1}/{self.n_generations}")

            # 適応的トーナメントサイズ: 序盤は多様性のため小さく(2)、
            # 終盤は活用のため大きく(tournament_size)する。
            # n_generationsの前半にわたって2からtournament_sizeまで
            # 線形に増やし、その後は固定。
            half = max(1, self.n_generations // 2)
            progress = min(g / half, 1.0)
            t_size = max(2, int(round(2 + (self.tournament_size - 2) * progress)))

            if self.selection_method == "tournament":
                offspring = tools.selTournament(pop, len(pop),
                                                tournsize=t_size)
            else:
                raise ValueError(f"Unknown selection_method: {self.selection_method}")

            offspring = list(map(self.toolbox.clone, offspring))

            for c1, c2 in zip(offspring[::2], offspring[1::2]):
                if random.random() < self.crossover_prob:
                    self.toolbox.mate(c1, c2)
                    del c1.fitness.values, c2.fitness.values

            for m in offspring:
                if random.random() < self.mutation_prob:
                    self.toolbox.mutate(m)
                    del m.fitness.values
                # リセット変異: 低確率で遺伝子の一部をランダムに置き換える。
                # 局所最適から脱出するため、通常の変異とは独立に適用する。
                # 探索が進むにつれ、確率は0.05（序盤・高探索性）から
                # 0.01（終盤・低破壊性）へ線形に減少する。
                reset_p = 0.05 * (1.0 - progress) + 0.01 * progress
                if random.random() < reset_p:
                    self.toolbox.mutate_reset(m)
                    del m.fitness.values

            invalid = [ind for ind in offspring if not ind.fitness.valid]

            fits = self._evaluate_individuals(invalid)
            for ind, f in zip(invalid, fits):
                ind.fitness.values = f

            # 並列評価後、メインプロセスでカウンタを更新する。
            self._eval_counter += len(invalid)

            pop[:] = offspring

            # ---- エリートプールの更新 ----
            # 現在のpopと既存のエリートをマージし、上位n_elitesを保持する。
            # これにより全世代を通じたベスト個体が保存される。
            prev_best_fitness = elite_pool[0].fitness.values[0]
            candidates = pop + elite_pool
            new_elites = tools.selBest(candidates, min(self.n_elites, len(candidates)))
            elite_pool = [self.toolbox.clone(ind) for ind in new_elites]
            best_ever  = elite_pool[0]

            current_best_fitness = best_ever.fitness.values[0]
            if current_best_fitness > prev_best_fitness:
                no_improve_count = 0
            else:
                no_improve_count += 1

            # 最悪個体を置き換える形で、全エリートを集団に戻す。
            # ワースト順にソートすることで、エリートを自分自身で
            # 誤って置き換えてしまうのを防ぐ。
            worst_inds = tools.selWorst(pop, min(self.n_elites, len(pop)))
            for elite, worst in zip(elite_pool, worst_inds):
                worst_idx = pop.index(worst)
                pop[worst_idx] = self.toolbox.clone(elite)

            fitness_history.append(best_ever.fitness.values[0])

            elapsed = time.time() - gen_start
            m, s = divmod(int(elapsed), 60)
            elite_r2s = [f"{e.fitness.values[0]:.4f}" for e in elite_pool]

            # 多様性モニタ: 集団全体の選択遺伝子の平均ハミング距離
            # （ペアごとに異なるビットの割合を、ランダムサンプルしたペアで平均）。
            n_normal = self._n_normal_genes
            sample_size = min(30, len(pop))
            sample = random.sample(pop, sample_size)
            bits = np.array([[1 if g >= 0.5 else 0
                               for g in ind[:n_normal]] for ind in sample])
            if bits.shape[1] > 0:
                pair_dists = []
                for pi in range(len(sample)):
                    for pj in range(pi + 1, len(sample)):
                        pair_dists.append((bits[pi] != bits[pj]).mean())
                diversity = float(np.mean(pair_dists)) if pair_dists else 0.0
            else:
                diversity = 0.0

            print(f"[DEBUG] best fitness: {best_ever.fitness.values[0]:.4f}  "
                  f"elites({len(elite_pool)}): [{', '.join(elite_r2s)}]  "
                  f"time: {m:02d}'{s:02d}\"  "
                  f"total_evals: {self._eval_counter}  "
                  f"n_invalid: {len(invalid)}  "
                  f"no_improve: {no_improve_count}/{self.early_stopping_rounds}  "
                  f"t_size: {t_size}  "
                  f"diversity: {diversity:.3f}")

            # 世代の終わりのフック（既定は何もしない。サブクラスで多様性の維持などに使う。2026-11-02 追加）
            self._after_generation(pop, diversity, g)

            # チェックポイント保存（アトミック: .tmpに書いてからrename）
            if checkpoint_path:
                tmp_path = checkpoint_path + ".tmp"
                with open(tmp_path, 'wb') as f:
                    pickle.dump({
                        'pop':              pop,
                        'elite_pool':       elite_pool,
                        'generation':       g + 1,
                        'eval_counter':     self._eval_counter,
                        'no_improve_count': no_improve_count,
                        'fitness_history':  fitness_history
                    }, f)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp_path, checkpoint_path)

            # Early stoppingチェック
            if no_improve_count >= self.early_stopping_rounds:
                print(f"\n[EARLY STOP] no improvement for {self.early_stopping_rounds} "
                      f"consecutive generations (Gen {g+1}/{self.n_generations})")
                break

        if checkpoint_path and os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)
            print(f"[INFO] checkpoint removed: {checkpoint_path}")

        result = self._decode(best_ever)
        result["fitness_history"] = fitness_history
        return result

    # ============================================================
    # Decode
    # ============================================================
    def _decode(self, individual):
        ind      = np.array(individual)
        n_normal = self._n_normal_genes

        # 選択ビットの処理の前にcat_geneを抽出して切り離す
        if self.category_groups:
            cat_idx = int(np.floor(ind[-1]))
            ind = ind[:-1]
            excluded_category = (
                self.category_groups[cat_idx - 1]
                if cat_idx >= 1 and cat_idx <= len(self.category_groups)
                else None
            )
        else:
            excluded_category = None

        # normal_vars: gene >= 0.5 -> 選択
        normal_variables = [
            v for v, gene in zip(self.normal_vars, ind[:n_normal])
            if gene >= 0.5
        ]

        # normal_variablesにカテゴリ除外を適用
        if excluded_category is not None:
            normal_variables = [
                v for v in normal_variables
                if not any(p in v for p in excluded_category)
            ]

        return {
            "normal_variables":   normal_variables,
            "excluded_category":  excluded_category,
        }
