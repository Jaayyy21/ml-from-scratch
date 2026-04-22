import numpy as np


class LogisticRegression:
    def __init__(self, learning_rate=0.01, n_iterations=1000, threshold=0.5):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.threshold = threshold
        self.w = None
        self.b = None
        self.loss_history = []

    def _prepare_input(self, X):
        X = np.array(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return X

    def sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def fit(self, X, y):
        X = self._prepare_input(X)
        y = np.array(y, dtype=float).reshape(-1)

        m, n = X.shape

        self.w = np.zeros(n)
        self.b = 0
        self.loss_history = []

        for _ in range(self.n_iterations):
            linear_model = np.dot(X, self.w) + self.b
            y_pred = self.sigmoid(linear_model)

            dw = (1 / m) * np.dot(X.T, (y_pred - y))
            db = (1 / m) * np.sum(y_pred - y)

            self.w -= self.learning_rate * dw
            self.b -= self.learning_rate * db

            loss = -(1 / m) * np.sum(
                y * np.log(y_pred + 1e-9) +
                (1 - y) * np.log(1 - y_pred + 1e-9)
            )

            self.loss_history.append(loss)

        return self

    def predict_proba(self, X):
        X = self._prepare_input(X)
        linear_model = np.dot(X, self.w) + self.b
        return self.sigmoid(linear_model)

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return np.where(probabilities >= self.threshold, 1, 0)

    def accuracy(self, X, y):
        y = np.array(y).reshape(-1)
        pred = self.predict(X)
        return np.mean(pred == y)