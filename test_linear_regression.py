import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression as SklearnLR
from sklearn.metrics import mean_squared_error, r2_score

from src.linear_regression import LinearRegression

# Dataset
X = np.array([[1], [2], [3], [4], [5], [6], [7], [8]], dtype=float)
y = np.array([2, 4, 6, 8, 10, 12, 14, 16], dtype=float)

# ----------------------------
# Your Model
# ----------------------------
my_model = LinearRegression(learning_rate=0.01, n_iterations=1000)
my_model.fit(X, y)

my_pred = my_model.predict(X)

# ----------------------------
# sklearn Model
# ----------------------------
sk_model = SklearnLR()
sk_model.fit(X, y)

sk_pred = sk_model.predict(X)

# ----------------------------
# Results
# ----------------------------
print("===== YOUR MODEL =====")
print("Weights:", my_model.w)
print("Bias:", my_model.b)
print("MSE:", my_model.mse(X, y))
print("R2 Score:", my_model.r2_score(X, y))

print()

print("===== SKLEARN MODEL =====")
print("Weights:", sk_model.coef_)
print("Bias:", sk_model.intercept_)
print("MSE:", mean_squared_error(y, sk_pred))
print("R2 Score:", r2_score(y, sk_pred))

# ----------------------------
# Plot 1: Data + Lines
# ----------------------------
plt.scatter(X, y, label="Actual Data")
plt.plot(X, my_pred, label="My Model")
plt.plot(X, sk_pred, linestyle="--", label="Sklearn Model")

plt.title("Linear Regression Comparison")
plt.xlabel("X")
plt.ylabel("y")
plt.legend()
plt.show()

# ----------------------------
# Plot 2: Loss Curve
# ----------------------------
plt.plot(my_model.loss_history)
plt.title("Training Loss Curve")
plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.show()