from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier

class DecisionTreeService():
    def __init__(self):
        self.clf = None
        self.rf_clf = None

    def fit(self, X, y): 
        self.clf = DecisionTreeClassifier(
            max_depth=7,
            min_samples_split=17,
            min_samples_leaf=15,
            random_state=42
        )
        self.clf.fit(X, y)

    def predict(self, X):
        return self.clf.predict(X)
    
    def random_forest_fit(self, X, y):
        rf_clf = RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            min_samples_split=20,
            min_samples_leaf=10,
            random_state=42
        )
        rf_clf.fit(X, y)
        self.rf_clf = rf_clf

    def accuracy(self, y_true, y_pred):
        return accuracy_score(y_true, y_pred)

    def classification_report(self, y_true, y_pred):
        return classification_report(y_true, y_pred)
    
    def predict_proba(self, X):
        return self.clf.predict_proba(X)
    
    def rf_predict_proba(self, X):
        if self.rf_clf is None:
            raise ValueError("Random Forest model is not fitted yet.")
        return self.rf_clf.predict_proba(X)