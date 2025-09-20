import numpy as np
from pandas import DataFrame

class LogisticalRegression():
    def __init__(self, learning_rate=0.2, epochs=10000, normalize=True, certainty=0.5):
        self.certainty = certainty
        self.learning_rate = learning_rate
        self.normalize = normalize
        self.epochs = epochs
        self.weights = None
        self.bias = None
        self.losses, self.train_accuracies = [], []

    def sigmoid_function(self, x):
        return 1 / (1 + np.exp(-x))

    def _compute_loss(self, y, y_pred):
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        return -np.mean(y * np.log(y_pred) + (1 - y) * np.log(1 - y_pred))
    
    def compute_gradients(self, X, y, y_pred):
        m = X.shape[0]  # number of samplesE

        grad_w = (1/m) * np.dot(X.T, (y_pred - y))
        grad_b = (1/m) * np.sum(y_pred - y)

        return grad_w, grad_b

    def update_parameters(self, grad_weights, grad_b):
        self.weights -= self.learning_rate * grad_weights
        self.bias -= self.learning_rate * grad_b

    def accuracy(self, true_values, predictions):
        return np.mean(true_values == predictions)

    def fit(self, x_0: DataFrame, x_1: DataFrame, y: DataFrame):
        if hasattr(x_0, 'values'):
            x_0 = x_0.values
        if hasattr(x_1, 'values'):
            x_1 = x_1.values
        if hasattr(y, 'values'):
            y = y.values
            
        # Reshape if 1D
        x_0 = np.array(x_0).flatten()
        x_1 = np.array(x_1).flatten()
        y = np.array(y).flatten()
            
        radial_distance = x_0 * x_1
        X = np.column_stack([x_0, x_1, radial_distance])
    
        self.weights = np.random.normal(0, 0.01, X.shape[1])
        self.bias = 0
        self.losses = []
        self.train_accuracies = []

        # Gradient Descent
        for _ in range(self.epochs):
            lin_model = np.dot(X, self.weights) + self.bias  # Fixed matrix multiplication
            y_pred = self.sigmoid_function(lin_model)
            grad_w, grad_b = self.compute_gradients(X, y, y_pred)
            self.update_parameters(grad_w, grad_b)
            loss = self._compute_loss(y, y_pred)
            pred_to_class = [1 if _y > 0.5 else 0 for _y in y_pred]
            self.train_accuracies.append(self.accuracy(y, pred_to_class))
            self.losses.append(loss)
    
    def predict(self, x_0, x_1):
        if hasattr(x_0, 'values'):
            x_0 = x_0.values
        if hasattr(x_1, 'values'):
            x_1 = x_1.values
            
        x_0 = np.array(x_0).flatten()
        x_1 = np.array(x_1).flatten()
        
        radial_distance = x_0 * x_1
        X = np.column_stack([x_0, x_1, radial_distance])
        
        lin_model = np.dot(X, self.weights) + self.bias
        y_pred = self.sigmoid_function(lin_model)
        return [1 if _y > self.certainty else 0 for _y in y_pred]
    
    def _normalize_features(self, X, fit=False):
        if fit:
            self.mean_ = np.mean(X, axis=0)
            self.std_ = np.std(X, axis=0)
            self.std_[self.std_ == 0] = 1
        
        if self.normalize and self.mean_ is not None and self.std_ is not None:
            return (X - self.mean_) / self.std_
        return X
    
    # Add this method to your LogisticalRegression class
    def predict_proba(self, x_0, x_1):
        x_0 = np.array(x_0).flatten()
        x_1 = np.array(x_1).flatten()
        
        radial_distance = x_0 * x_1
        X = np.column_stack([x_0, x_1, radial_distance])
        
        lin_model = np.dot(X, self.weights) + self.bias
        y_pred = self.sigmoid_function(lin_model)
        return y_pred  # Return raw probabilities, not thresholded predictions
    
    