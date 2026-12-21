# -*- coding: utf-8 -*-
"""
Created on Mon Jun  2 13:48:34 2025

@author: Issa Onishi
"""

import numpy as np
from tqdm import tqdm

def remove_highly_correlated_featuresX_new(df, threshold=0.95):
    corr_matrix = df.corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    to_drop = []
    for column in tqdm(upper.columns, desc='Removing highly correlated features'):
        if any(upper[column] > threshold):
            to_drop.append(column)
    return df.drop(columns=to_drop)

def remove_low_variability_features(df, threshold=0.9):
    """Remove features where one value accounts for more than `threshold`."""
    low_var_cols = []
    for col in tqdm(df.columns, desc='Removing low variability features'):
        top_ratio = df[col].value_counts(normalize=True, dropna=False).values[0]
        if top_ratio >= threshold:
            low_var_cols.append(col)
    return df.drop(columns=low_var_cols)