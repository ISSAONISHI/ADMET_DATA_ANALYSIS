# -*- coding: utf-8 -*-
"""
Created on Fri Mar 14 13:32:56 2025

@author: Issa Onishi
"""


from itertools import product
import numpy as np
from tqdm import tqdm
import pandas as pd
from sklearn import metrics
from sklearn.model_selection import KFold, LeaveOneOut, cross_val_predict
from sklearn.metrics import accuracy_score
from sklearn.linear_model import Ridge, Lasso, ElasticNet, LogisticRegression
from sklearn.cross_decomposition import PLSRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier, ExtraTreesRegressor,
    RandomForestRegressor, GradientBoostingRegressor
)
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from onikit.GMM import GaussianMixtureRegression, BayesianGaussianMixtureRegression
from sklearn.metrics.pairwise import rbf_kernel


class RegressionHyperparameterOptimizer:
    def __init__(self, parameter):
        '''
        指定されたパラメータ辞書でoptimizerを初期化する。

        Parameters:
        - parameter: dict
            モデル名をキー、パラメータグリッドを値とする辞書。
        '''
        self.parameter = parameter
        # inner CV の分割・木系モデルの乱数のシード（HyperParameterDictMaker の _seed。無ければ以前と同じ 42）
        self.seed = int(parameter.get("_seed", 42)) if isinstance(parameter, dict) else 42

    def merge_params(self, user_dict, default_dict):
        '''
        ユーザー指定のハイパーパラメータとデフォルト値をマージする。

        Parameters:
        - user_dict: dict
            ユーザー指定のパラメータ値。
        - default_dict: dict
            フォールバック用のデフォルトパラメータ値。

        Returns:
        - merged: dict
            全パラメータ値をリストで包んだ辞書。
        '''
        merged = {}
        for key, default_val in default_dict.items():
            if key in user_dict and user_dict[key]:
                merged[key] = user_dict[key] if isinstance(user_dict[key], list) else [user_dict[key]]
            else:
                merged[key] = [default_val]
        return merged

    def cross_validation(self, x, y, model_name, fold_number):
        '''
        線形モデル・確率モデルに対して交差検証を行う。

        Parameters:
        - x: ndarray
            特徴量行列。
        - y: ndarray
            目的変数。
        - model_name: str
            モデル識別子。
        - fold_number: int or str
            fold数、または'LOO'（Leave-One-Out CV）。

        Returns:
        - dict
            R²スコアが最良となるパラメータセット。
        '''
        r2_cv_all = []
        param_all = []
        param_dict = self.parameter.get(model_name, {})
        param_combinations = list(product(*param_dict.values())) if param_dict else None
        if param_combinations is None:
            raise ValueError(f"Unsupported model type or missing parameters: {model_name}")

        num_features = x.shape[1]
        cv_strategy = LeaveOneOut() if fold_number == 'LOO' else KFold(n_splits=int(fold_number), shuffle=True, random_state=self.seed)

        if model_name in ['GMR', 'VBGMR']:
            dataset = np.column_stack([y, x])
            output_idx = [0]
            input_idx = list(range(1, dataset.shape[1]))

        for param_values in tqdm(param_combinations, total=len(param_combinations), desc=f"{model_name} Progress", unit="param"):
            best_params = dict(zip(param_dict.keys(), param_values))

            if model_name in ['PLS', 'GMR', 'VBGMR']:
                n_components = best_params.get('n_components', num_features)
                min_train_size = min(len(train_idx) for train_idx, _ in cv_strategy.split(x))
                if n_components > min(min_train_size - 1, num_features):
                    continue

            if model_name == 'PLS':
                model = PLSRegression(**best_params)
            elif model_name == 'RR':
                model = Ridge(**best_params)
            elif model_name == 'LASSO':
                model = Lasso(**best_params)
            elif model_name == 'GMR':
                model = GaussianMixtureRegression(**best_params)
            elif model_name == 'VBGMR':
                model = BayesianGaussianMixtureRegression(**best_params)
            else:
                raise ValueError(f"Unsupported model type: {model_name}")

            if model_name in ['PLS', 'RR', 'LASSO']:
                y_pred = cross_val_predict(model, x, y, cv=cv_strategy)
                r2_cv = metrics.r2_score(y, y_pred)

            elif model_name in ['GMR', 'VBGMR']:
                y_pred_all = np.zeros_like(y, dtype=float)
                sum_sq_res = 0.0
                sum_sq_total = np.sum((y - y.mean())**2)

                for train_idx, test_idx in cv_strategy.split(dataset):
                    train_data, test_data = dataset[train_idx], dataset[test_idx]
                    model.fit(train_data)
                    y_pred = model.predict_rep(test_data[:, input_idx], input_idx, output_idx)[0].ravel()
                    y_true = test_data[:, output_idx].ravel()
                    y_pred_all[test_idx] = y_pred
                    sum_sq_res += np.sum((y_true - y_pred)**2)

                r2_cv = metrics.r2_score(y, y_pred_all) if fold_number == 'LOO' else 1 - (sum_sq_res / sum_sq_total)

            r2_cv_all.append(r2_cv)
            param_all.append(best_params)
            
        return param_all[np.argmax(r2_cv_all)] if r2_cv_all else None

    def cv_bo_optimization(self, x, y, model_name, fold_number, bo_iteration_number=15):
        '''
        GMR/VBGMR向けのベイズ最適化ベースのハイパーパラメータ探索。
        グリッドサーチの代わりにdcekit内部のcv_bo()を使用する。

        Parameters:
        - x: ndarray
            特徴量行列。
        - y: ndarray
            目的変数。
        - model_name: str
            'GMR' または 'VBGMR'
        - fold_number: int or str
            CV fold数、または'LOO'。
        - bo_iteration_number: int
            BOのイテレーション数（デフォルト: 20）。

        Returns:
        - dict: cv_bo()内部最適化に基づくベストパラメータセット。
        '''
        if model_name not in ['GMR', 'VBGMR']:
            raise ValueError(f"cv_bo_optimization only supports GMR/VBGMR, got {model_name}")

        param_dict = self.parameter.get(model_name, {})
        if not param_dict:
            raise ValueError(f"No parameters found for {model_name}")

        dataset = np.column_stack([y, x])
        output_idx = [0]
        input_idx = list(range(1, dataset.shape[1]))

        covariance_types = param_dict.get('covariance_type', ["full", "tied", "diag", "spherical"])
        n_components_range = param_dict.get('n_components', list(range(1, 6)))

        if model_name == 'VBGMR':
            weight_prior_types = param_dict.get('weight_concentration_prior_type', ["dirichlet_process"])
            weight_priors = param_dict.get('weight_concentration_prior', [0.001, 0.01, 0.1, 1.0, 10.0])
        else:
            weight_prior_types = [None]
            weight_priors = [None]

        cv_folds = fold_number if fold_number != 'LOO' else 10

        if model_name == 'GMR':
            model = GaussianMixtureRegression(display_flag=False)
            model.cv_bo(
                dataset,
                input_idx,
                output_idx,
                covariance_types,
                n_components_range,
                cv_folds,
                bo_iteration_number
            )

        elif model_name == 'VBGMR':
            model = BayesianGaussianMixtureRegression(display_flag=False)
            model.cv_bo(
                dataset,
                input_idx,
                output_idx,
                covariance_types,
                n_components_range,
                weight_prior_types,
                weight_priors,
                cv_folds,
                bo_iteration_number
            )

        best_params = {
            'n_components': model.n_components if hasattr(model, 'n_components') else n_components_range[0],
            'covariance_type': model.covariance_type if hasattr(model, 'covariance_type') else covariance_types[0],
        }

        if model_name == 'VBGMR' and hasattr(model, 'weight_concentration_prior_type'):
            best_params['weight_concentration_prior_type'] = model.weight_concentration_prior_type
            best_params['weight_concentration_prior'] = model.weight_concentration_prior

        for key in ['rep', 'max_iter', 'random_state']:
            if key in param_dict:
                best_params[key] = param_dict[key][0]

        return best_params

    def grid_search(self, x, y, model_name, fold_number):
        '''
        木系モデル・正則化モデルに対して交差検証付きグリッドサーチを行う。

        Parameters:
        - x: ndarray
        - y: ndarray
        - model_name: str
        - fold_number: int or str

        Returns:
        - dict: R²スコアに基づくベストパラメータの組み合わせ
        '''
        default_dicts = {
            'EN': {'alpha': 1.0, 'l1_ratio': 0.5},
            'RF': {'n_estimators': 100, 'max_features': 'sqrt', 'max_depth': 10},
            'GBDT': {'n_estimators': 100, 'learning_rate': 0.1, 'max_depth': 10, 'max_features': 'sqrt', 'min_samples_leaf': 1, 'min_samples_split': 2},
            'LGBM': {'n_estimators': 100, 'max_depth': 10, 'learning_rate': 0.1, 'num_leaves': 31, 'colsample_bytree': 1.0, 'min_child_samples': 20, 'min_sum_hessian_in_leaf': 1e-3, 'random_state': self.seed},
            'XGB': {'n_estimators': 100, 'max_depth': 6, 'learning_rate': 0.3, 'colsample_bytree': 1.0, 'random_state': self.seed},
            'ET': {'n_estimators': 100, 'max_depth': 10, 'min_samples_split': 2, 'min_samples_leaf': 1, 'max_features': 'sqrt'},
            'DT': {'max_depth': 10, 'min_samples_split': 2, 'min_samples_leaf': 1, 'max_features': 'sqrt'},
        }

        user_dict = self.parameter.get(model_name, {})
        merged_params = self.merge_params(user_dict, default_dicts[model_name])
        param_combinations = list(product(*merged_params.values()))
        param_keys = list(merged_params.keys())

        cv_strategy = LeaveOneOut() if fold_number == 'LOO' else KFold(n_splits=int(fold_number), shuffle=True, random_state=self.seed)
        r2_cv_all, param_all = [], []
        
        for param_values in tqdm(param_combinations, total=len(param_combinations), desc=f"{model_name} Progress", unit="param"):
            param_dict = dict(zip(param_keys, param_values))
            model = self._get_model_instance(model_name, param_dict)
            y_pred = cross_val_predict(model, x, y, cv=cv_strategy)
            r2_cv_all.append(metrics.r2_score(y, y_pred))
            param_all.append(param_dict)
        
        
        return param_all[np.argmax(r2_cv_all)]
    
    def optimize_nlsvr_model(self, x, y, epsilon, C, gammas, fold_number):
        '''
        非線形SVRのパラメータ(C, epsilon, gamma)をR²スコアに基づき最適化する。
    
        Parameters:
        - x, y: データ
        - epsilon, C, gammas: 探索する値のリスト
        - fold_number: CV fold数
    
        Returns:
        - dict: 最適パラメータ {C, epsilon, gamma}
        '''
        if fold_number == 'LOO':
            cv_strategy = LeaveOneOut()
        else:
            cv_strategy = KFold(n_splits=int(fold_number), shuffle=True, random_state=self.seed)
    
        # 1. Gramマトリックスの分散によるgamma最適化
        var_list = [rbf_kernel(x, gamma=g).var(ddof=1) for g in gammas]
        gamma_opt = gammas[np.argmax(var_list)]
    
        # 2. epsilon最適化
        r2_eps = []
        for ep in tqdm(epsilon, desc="Optimizing epsilon", unit="epsilon"):
            model = SVR(kernel='rbf', C=3, gamma=gamma_opt, epsilon=ep)
            y_pred = pd.DataFrame(cross_val_predict(model, x, y, cv=cv_strategy))
            r2_eps.append(metrics.r2_score(y, y_pred * y.std() + y.mean()))
        eps_opt = epsilon[np.argmax(r2_eps)]
    
        # 3. C最適化
        r2_C = []
        for c in tqdm(C, desc="Optimizing C", unit="C"):
            model = SVR(kernel='rbf', C=c, gamma=gamma_opt, epsilon=eps_opt)
            y_pred = pd.DataFrame(cross_val_predict(model, x, y, cv=cv_strategy))
            r2_C.append(metrics.r2_score(y, y_pred * y.std() + y.mean()))
        c_opt = C[np.argmax(r2_C)]
    
        # 4. gamma再最適化
        r2_gamma = []
        for g in tqdm(gammas, desc="Optimizing gamma", unit="gamma"):
            model = SVR(kernel='rbf', C=c_opt, gamma=g, epsilon=eps_opt)
            y_pred = pd.DataFrame(cross_val_predict(model, x, y, cv=cv_strategy))
            r2_gamma.append(metrics.r2_score(y, y_pred * y.std() + y.mean()))
        gamma_opt = gammas[np.argmax(r2_gamma)]
    
        return {"C": c_opt, "epsilon": eps_opt, "gamma": gamma_opt}
    
    def optimize_lsvr_model(self, x, y, epsilon, C, fold_number):
        '''
        線形SVR (LSVR) のパラメータ(C, epsilon)をR²スコアに基づき最適化する。
    
        Parameters:
        - x, y: ndarray
            特徴量行列と目的変数。
        - epsilon: 探索するepsilon値のリスト
        - C: 探索するC値のリスト
        - fold_number: int or 'LOO'（leave-one-out CV）
    
        Returns:
        - dict: 最適パラメータセット {C, epsilon}
        '''
        if fold_number == 'LOO':
            cv_strategy = LeaveOneOut()
        else:
            cv_strategy = KFold(n_splits=int(fold_number), shuffle=True, random_state=self.seed)
    
        # Step 1: C = 3 でepsilonを最適化
        r2_eps = []
        for ep in tqdm(epsilon, desc="Optimizing epsilon", unit="epsilon"):
            model = SVR(kernel='linear', C=3, epsilon=ep)
            y_pred = cross_val_predict(model, x, y, cv=cv_strategy)
            r2_eps.append(metrics.r2_score(y, y_pred))
        eps_opt = epsilon[np.argmax(r2_eps)]
    
        # Step 2: 最適化済みepsilonでCを最適化
        r2_C = []
        for c in tqdm(C, desc="Optimizing C", unit="C"):
            model = SVR(kernel='linear', C=c, epsilon=eps_opt)
            y_pred = cross_val_predict(model, x, y, cv=cv_strategy)
            r2_C.append(metrics.r2_score(y, y_pred))
        c_opt = C[np.argmax(r2_C)]
    
        return {"C": c_opt, "epsilon": eps_opt}
    
    def _get_model_instance(self, model_name, param_dict):
        '''
        指定パラメータでモデルインスタンスを返す。

        Parameters:
        - model_name: str
        - param_dict: dict

        Returns:
        - instantiated model
        '''
        if model_name == 'RF':
            return RandomForestRegressor(**param_dict, random_state=self.seed, bootstrap=True)
        elif model_name == 'GBDT':
            return GradientBoostingRegressor(**param_dict, random_state=self.seed)
        elif model_name == 'LGBM':
            return LGBMRegressor(**param_dict, verbose=-1)
        elif model_name == 'XGB':
            return XGBRegressor(**param_dict)
        elif model_name == 'ET':
            return ExtraTreesRegressor(**param_dict, random_state=self.seed, bootstrap=True)
        elif model_name == 'DT':
            return DecisionTreeRegressor(**param_dict, random_state=self.seed)
        elif model_name == 'EN':
            return ElasticNet(**param_dict)
        elif model_name == 'LSVR':
            return SVR(kernel='linear', **param_dict)
        else:
            raise ValueError(f"Unsupported model type: {model_name}")


class ClassificationHyperparameterOptimizer:
    '''分類モデルのハイパーパラメータ最適化を行うクラス。'''
    
    def __init__(self, param_dict):
        '''モデルごとのハイパーパラメータ探索空間の辞書で初期化する。'''
        self.param_dict = param_dict

    def evaluate_model(self, x, y, model, inner_cv, model_name):
        '''交差検証でモデルの分類accuracyを評価する。'''
        y_pred_all, y_true_all = [], []

        for train_idx, test_idx in inner_cv.split(x):
            x_train, x_test = x.iloc[train_idx], x.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            model.fit(x_train, y_train)
            y_pred = model.predict(x_test)
            y_pred_all.extend(y_pred)
            y_true_all.extend(y_test)

        return accuracy_score(y_true_all, y_pred_all)

    def grid_search(self, x, y, model_name, fold_number):
        '''交差検証で指定パラメータの組み合わせをグリッドサーチする。'''
        best_score = -np.inf
        best_params = {}

        param_grid = self.param_dict.get(model_name, {})
        param_keys = list(param_grid.keys())
        param_combinations = list(product(*param_grid.values()))

        inner_cv = LeaveOneOut() if fold_number == 'LOO' else KFold(n_splits=int(fold_number), shuffle=True, random_state=42)

        for param_values in tqdm(param_combinations, total=len(param_combinations), desc=f"{model_name} Progress", unit="param"):
            param_config = dict(zip(param_keys, param_values))
            model = self._get_model_instance(model_name, param_config)
            score = self.evaluate_model(x, y, model, inner_cv, model_name)

            if score > best_score:
                best_score = score
                best_params = param_config

        return best_params

    def optimize_nlsvm_model(self, x, y, fold_number):
        '''非線形SVM（RBFカーネル）のハイパーパラメータ(C, gamma)を最適化する。'''
        best_score = -np.inf
        best_params = {}

        c_values = self.param_dict["NLSVM"]["C"]
        gamma_values = self.param_dict["NLSVM"]["gamma"]
        inner_cv = LeaveOneOut() if fold_number == 'LOO' else KFold(n_splits=int(fold_number), shuffle=True, random_state=42)

        for C, gamma in tqdm(product(c_values, gamma_values), total=len(c_values) * len(gamma_values), desc="NSVM Progress", unit="param"):
            model = SVC(kernel="rbf", C=C, gamma=gamma, max_iter=10000)
            y_pred_all, y_true_all = [], []

            for train_idx, test_idx in inner_cv.split(x):
                x_train, x_test = x.iloc[train_idx], x.iloc[test_idx]
                y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

                model.fit(x_train, y_train)
                y_pred = model.predict(x_test)
                y_pred_all.extend(y_pred)
                y_true_all.extend(y_test)

            score = accuracy_score(y_true_all, y_pred_all)

            if score > best_score:
                best_score = score
                best_params = {"C": C, "gamma": gamma}

        return best_params

    def _get_model_instance(self, model_name, param_config):
        '''指定モデル名・パラメータでモデルインスタンスを返す。'''
        if model_name == "LR":
            return LogisticRegression(**param_config)
        elif model_name == "LDA":
            return LinearDiscriminantAnalysis(**param_config)
        elif model_name == "NB":
            return GaussianNB()
        elif model_name == "kNN":
            return KNeighborsClassifier(**param_config)
        elif model_name == "LSVM":
            return SVC(kernel="linear", **param_config)
        elif model_name == "NLSVM":
            return SVC(kernel="rbf", **param_config)
        elif model_name == "DT":
            return DecisionTreeClassifier(**param_config)
        elif model_name == "RF":
            return RandomForestClassifier(**param_config)
        elif model_name == "LGBM":
            return LGBMClassifier(**param_config)
        elif model_name == "XGB":
            return XGBClassifier(**param_config)
        elif model_name == "GBDT":
            return GradientBoostingClassifier(**param_config)
        else:
            raise ValueError(f"Unsupported model name: {model_name}")
