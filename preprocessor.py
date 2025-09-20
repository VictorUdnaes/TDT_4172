from scipy import stats
import numpy as np
import pandas as pd

class Preprocessor:
    def __init__(self):
        pass
    
    def mean_impute(self, df):
        df_imputed = df.copy()
        numeric_cols = df_imputed.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            if df_imputed[col].isnull().any():
                mean_value = df_imputed[col].mean()
                df_imputed[col] = df_imputed[col].fillna(mean_value)
    
        return df_imputed

    def remove_entries_with_missing_values(self, X, y):
        mask = X.notnull().all(axis=1)
        return X[mask], y[mask]

    def remove_outliers(self, X, y, z_thresh=3):
        z_scores = np.abs(stats.zscore(X))
        filtered_entries = (z_scores < z_thresh).all(axis=1)
        return X[filtered_entries], y[filtered_entries]
    
    def rectify_test_data(self, test):
        cols = list(test.columns)
        fixed_test = pd.DataFrame()
        fixed_test["ownership_type"] = test["ownership_type"]
        fixed_test["nexus_rating"] = test["grid_connections"]
        for i in range(2, len(cols)):
            fixed_test[cols[i]] = test[cols[i-1]]
        assert list(fixed_test.columns) == cols
        return fixed_test