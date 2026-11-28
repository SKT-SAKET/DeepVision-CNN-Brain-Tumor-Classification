import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

# Load Data
X = np.load("processed/X.npy")
y = np.load("processed/y.npy")

# Labels: 1,2,3 -> 0,1,2
y = y - 1

# IMPORTANT:
# Yahan /255.0 MAT karna
# Data pehle se normalized hai
X = X.astype("float32")

print("X Shape:", X.shape)
print("Y Shape:", y.shape)

print("Min Pixel:", X.min())
print("Max Pixel:", X.max())

print("Label Distribution:")
print(np.unique(y, return_counts=True))

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# CNN Model
model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(
        32,
        (3, 3),
        activation="relu",
        input_shape=(224, 224, 3)
    ),

    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Conv2D(
        64,
        (3, 3),
        activation="relu"
    ),

    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Flatten(),

    tf.keras.layers.Dense(
        128,
        activation="relu"
    ),

    tf.keras.layers.Dense(
        3,
        activation="softmax"
    )
])

model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

history = model.fit(
    X_train,
    y_train,
    validation_split=0.2,
    epochs=10,
    batch_size=16
)

# Test Evaluation
test_loss, test_acc = model.evaluate(
    X_test,
    y_test,
    verbose=1
)

print("\nTest Accuracy:", test_acc)
print("Test Loss:", test_loss)

# Save Model
model.save("best_model.keras")

print("\nModel Saved Successfully!")