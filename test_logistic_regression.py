import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression as SklearnLR
from sklearn.metrics import accuracy_score, confusion_matrix

from src.logistic_regression import LogisticRegression

# Load dataset
data = load_breast_cancer()

X = data.data
y = data.target

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale data
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ----------------------------
# Custom Model
# ----------------------------
my_model = LogisticRegression(
    learning_rate=0.01,
    n_iterations=2000
)

my_model.fit(X_train, y_train)

my_pred = my_model.predict(X_test)

# ----------------------------
# Sklearn Model
# ----------------------------
sk_model = SklearnLR(max_iter=2000)
sk_model.fit(X_train, y_train)

sk_pred = sk_model.predict(X_test)

# ----------------------------
# Results
# ----------------------------
print("===== CUSTOM MODEL =====")
print("Accuracy:", accuracy_score(y_test, my_pred))

print()
print("===== SKLEARN MODEL =====")
print("Accuracy:", accuracy_score(y_test, sk_pred))

# ----------------------------
# Graph 1 Loss Curve
# ----------------------------
plt.figure(figsize=(10,5))
plt.plot(my_model.loss_history, color="purple")
plt.title("Training Loss Curve")
plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.grid(alpha=0.3)
plt.show()

# ----------------------------
# Graph 2 Prediction Comparison
# ----------------------------
plt.figure(figsize=(8,6))
plt.scatter(range(len(my_pred)), my_pred, label="Custom", alpha=0.7)
plt.scatter(range(len(sk_pred)), sk_pred, label="Sklearn", alpha=0.5)

plt.title("Prediction Comparison")
plt.xlabel("Sample Index")
plt.ylabel("Predicted Class")
plt.legend()
plt.show()