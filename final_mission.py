from xgboost import XGBRegressor
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

class FinalMission:
    def __init__(self):
        pass

    def rmsle(self, y_true, y_pred):
        # Ensure both inputs are numpy arrays
        y_true = np.array(y_true).flatten()
        y_pred = np.array(y_pred).flatten()
        return np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2))

    def _optimize_params(self, train_data, train_target, test_data, test_target, model_type):
        """Generic parameter optimization method for both XGBoost and CatBoost"""
        # Convert to numpy arrays and flatten targets
        train_data = np.array(train_data)
        train_target = np.array(train_target).flatten()
        test_data = np.array(test_data)
        test_target = np.array(test_target).flatten()
        
        iterations = [100, 200, 500]
        learning_rates = [0.01, 0.1, 0.2]
        depths = [4, 6, 8]
        l2_leaf_regs = [1, 3, 5]

        best_params = None
        best_score = np.inf
        
        print(f"Optimizing {model_type} parameters...")

        for iteration in iterations:
            for learning_rate in learning_rates:
                for depth in depths:
                    for l2_leaf_reg in l2_leaf_regs:
                        try:
                            # Create model based on type
                            if model_type == 'xgboost':
                                model = XGBRegressor(
                                    n_estimators=iteration, 
                                    learning_rate=learning_rate, 
                                    max_depth=depth, 
                                    reg_lambda=l2_leaf_reg,  # XGBoost uses reg_lambda
                                    random_state=42,
                                    verbosity=0  # Suppress XGBoost warnings
                                )
                            elif model_type == 'catboost':
                                model = CatBoostRegressor(
                                    iterations=iteration, 
                                    learning_rate=learning_rate, 
                                    depth=depth, 
                                    l2_leaf_reg=l2_leaf_reg,
                                    loss_function="RMSE",  
                                    verbose=0,
                                    random_seed=42
                                )
                            
                            model.fit(train_data, train_target)
                            predictions = model.predict(test_data)
                            predictions = np.expm1(predictions)
                            
                            # Calculate original scale test_target for RMSLE
                            test_target_original = np.expm1(test_target)
                            score = self.rmsle(test_target_original, predictions)
                            
                            if score < best_score:
                                best_score = score
                                best_params = {
                                    'iterations': iteration,
                                    'learning_rate': learning_rate,
                                    'depth': depth,
                                    'l2_leaf_reg': l2_leaf_reg
                                }
                                
                        except Exception as e:
                            print(f"Error with params {iteration}, {learning_rate}, {depth}, {l2_leaf_reg}: {e}")
                            continue
        
        print(f"Best {model_type} score: {best_score:.4f}")
        return best_params, best_score

    def optimize_xgboost_params(self, train_data, train_target, test_data, test_target):
        return self._optimize_params(train_data, train_target, test_data, test_target, 'xgboost')
    
    def optimize_catboost_params(self, train_data, train_target, test_data, test_target):
        return self._optimize_params(train_data, train_target, test_data, test_target, 'catboost')