import numpy as np


class SVM:
    def __init__(self, learning_rate=0.001, lambda_param=0.01, n_iterations=1000):
        self.learning_rate = learning_rate
        self.lambda_param = lambda_param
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
        y = np.array(y).reshape(-1)

        m, n = X.shape
        y = np.where(y <= 0, -1, 1)

        self.w = np.zeros(n)
        self.b = 0
        self.loss_history = []

        for _ in range(self.n_iterations):
            total_loss = 0

            for i in range(m):
                x_i = X[i]
                condition = y[i] * (np.dot(x_i, self.w) - self.b)

                if condition >= 1:
                    dw = 2 * self.lambda_param * self.w
                    db = 0
                    loss = self.lambda_param * np.dot(self.w, self.w)

                else:
                    dw = (
                        2 * self.lambda_param * self.w
                        - y[i] * x_i
                    )
                    db = y[i]

                    loss = (
                        self.lambda_param * np.dot(self.w, self.w)
                        + (1 - condition)
                    )

                self.w -= self.learning_rate * dw
                self.b -= self.learning_rate * db

                total_loss += loss

            self.loss_history.append(total_loss / m)

        return self

    def decision_function(self, X):
        X = self._prepare_input(X)
        return np.dot(X, self.w) - self.b

    def predict(self, X):
        scores = self.decision_function(X)
        return np.where(scores >= 0, 1, 0)

    def accuracy(self, X, y):
        y = np.array(y).reshape(-1)
        pred = self.predict(X)
        return np.mean(pred == y)