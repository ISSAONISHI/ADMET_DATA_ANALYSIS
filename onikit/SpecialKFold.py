# -*- coding: utf-8 -*-
"""
Created on Thu Jan 15 16:49:19 2026

@author: Issa Onishi
"""

import numpy as np

class EGISVCV:
    """
    Element Group Independent Split Validation (EGISV)
    """

    def __init__(self, sample_groups):
        self.sample_groups = sample_groups

        # 実データから有効なグループを抽出
        self.valid_elements = sorted(
            set(e for lst in sample_groups for e in lst)
        )

        # 位置ベースのインデックスを保持
        self.pos_index = np.arange(len(sample_groups))

    def split(self, X, y=None, groups=None):
        for g in self.valid_elements:
            # テストマスク（位置ベース）
            test_mask = self.sample_groups.apply(lambda lst: g in lst).values

            test_idx = self.pos_index[test_mask]
            train_idx = self.pos_index[~test_mask]

            if len(test_idx) == 0:
                continue

            yield train_idx, test_idx



class FullFitCV:
    def split(self, X, y=None, groups=None):
        idx = np.arange(len(X))
        yield idx, idx



class HoldoutCV:
    def __init__(self, train_idx, test_idx):
        self.train_idx = train_idx
        self.test_idx = test_idx

    def split(self, X, y=None, groups=None):
        yield self.train_idx, self.test_idx