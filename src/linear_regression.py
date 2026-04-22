import numpy as np


class LinearRegression:
    def __init__(self, learning_rate=0.01, n_iterations=1000):
        self.learning_rate = learning_rate
        self.n_iterations = n_iterations
        self.w = None
        self.b = None
        self.loss_history = []

    def _prepare_input(self, X):
        X = np.array(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        return X

    def fit(self, X, y):
        X = self._prepare_input(X)
        y = np.array(y, dtype=float).reshape(-1)

        self.X = X
        self.y = y

        m, n = X.shape
        self.m = m

        self.w = np.zeros(n)
        self.b = 0.0
        self.loss_history = []

        for _ in range(self.n_iterations):
            self.update_weights()

        return self

    def update_weights(self):
        y_pred = self.X.dot(self.w) + self.b

        error = y_pred - self.y

        dw = (1 / self.m) * self.X.T.dot(error)
        db = (1 / self.m) * np.sum(error)

        self.w -= self.learning_rate * dw
        self.b -= self.learning_rate * db

        loss = (1 / (2 * self.m)) * np.sum(error ** 2)
        self.loss_history.append(loss)

    def predict(self, X):
        X = self._prepare_input(X)
        return X.dot(self.w) + self.b

    def mse(self, X, y):
        y = np.array(y, dtype=float).reshape(-1)
        pred = self.predict(X)
        return np.mean((y - pred) ** 2)

    def r2_score(self, X, y):
        y = np.array(y, dtype=float).reshape(-1)
        pred = self.predict(X)

        ss_res = np.sum((y - pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)

        return 1 - (ss_res / ss_tot if ss_tot != 0 else 0.0)