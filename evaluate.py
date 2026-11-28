import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Load Model
model = tf.keras.models.load_model("best_model.keras")

# Load Processed Data
X = np.load("processed/X.npy")
y = np.load("processed/y.npy")

# Same preprocessing as training
y = y - 1

# IMPORTANT:
# Data already normalized hai
X = X.astype("float32")

print("X Shape:", X.shape)
print("Y Shape:", y.shape)
print("Min Pixel:", X.min())
print("Max Pixel:", X.max())

# Same split as training
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Evaluate Model
loss, acc = model.evaluate(X_test, y_test, verbose=1)

print("\n========================")
print("Test Accuracy:", acc)
print("Test Loss:", loss)
print("========================")

# Predictions
y_pred_prob = model.predict(X_test)
y_pred = np.argmax(y_pred_prob, axis=1)

# Classification Report
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:\n")
print(cm)

print("\nUnique Predictions:", np.unique(y_pred))
print("Unique Actual:", np.unique(y_test))

# Plot Confusion Matrix
plt.figure(figsize=(8,6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Brain ")