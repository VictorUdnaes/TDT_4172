import numpy as np
from pandas import DataFrame

class LinearRegression():
    def __init__(self, learning_rate=0.0001, epochs=100):
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.weights, self.bias = None, None
        self.losses = []

    def _compute_loss(self, y, y_pred):
        return np.mean((y - y_pred) ** 2)
    
    def compute_gradients(self, x, y, y_pred):
        m = x.shape[0]  # number of samples
     
        grad_w = -(2/m) * np.dot(x.T, (y - y_pred))
        grad_b = -(2/m) * np.sum(y - y_pred)
        
        return grad_w, grad_b

    def update_parameters(self, grad_w, grad_b):
        self.weights -= self.learning_rate * grad_w
        self.bias -= self.learning_rate * grad_b

    def fit(self, X, y):
        if hasattr(X, 'values'):
            X = X.values
        if hasattr(y, 'values'):
            y = y.values
            
        # Ensure X is 2D
        if X.ndim == 1:
            X = X.reshape(-1, 1)
            
        # Initialize parameters
        self.weights = np.random.normal(0, 0.01, X.shape[1])
        self.bias = 0
        self.losses = []
        
        for _ in range(self.epochs):
            y_pred = np.dot(X, self.weights) + self.bias
            
            grad_w, grad_b = self.compute_gradients(X, y, y_pred)
            self.update_parameters(grad_w, grad_b)
            loss = self._compute_loss(y, y_pred)
            self.losses.append(loss)

    def predict(self, x):
        if hasattr(x, 'values'):
            x = x.values
        if x.ndim == 1:
            x = x.reshape(-1, 1)
            
        return np.dot(x, self.weights) + self.bias




