
import os
import pickle
import numpy as np
import cv2

# =====================================
# 1. PROJECT PATH
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(
    BASE_DIR,
    "dataset",
    "brain_tumor_mri",
    "new_dataset",
    "training_data.pickle"
)

PROCESSED_DIR = os.path.join(BASE_DIR, "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

X_PATH = os.path.join(PROCESSED_DIR, "X.npy")
Y_PATH = os.path.join(PROCESSED_DIR, "y.npy")


# =====================================
# 2. LOAD DATASET
# =====================================

print("Loading dataset...")

with open(DATASET_PATH, "rb") as f:
    data = pickle.load(f)

print("Dataset loaded successfully!")
print("Total images:", len(data))


# =====================================
# 3. CHECK LABELS
# =====================================

y = np.array([label for image, label in data])

print("Original labels:", np.unique(y, return_counts=True))
print("First image shape:", data[0][0].shape)


# =====================================
# 4. CREATE MEMORY-MAPPED ARRAY
# =====================================

X = np.lib.format.open_memmap(
    X_PATH,
    mode="w+",
    dtype=np.float32,
    shape=(len(data), 224, 224, 3)
)


# =====================================
# 5. IMAGE PREPROCESSING
# =====================================

for i, (image, label) in enumerate(data):

    # Handle grayscale images
    if len(image.shape) == 2:
        image = cv2.cvtColor(
            image,
            cv2.COLOR_GRAY2RGB
        )

    # Handle images with 4 channels
    elif image.shape[2] == 4:
        image = cv2.cvtColor(
            image,
            cv2.COLOR_BGRA2RGB
        )

    resized = cv2.resize(
        image,
        (224, 224),
        interpolation=cv2.INTER_AREA
    )

    X[i] = resized.astype(np.float32) / 255.0

    if (i + 1) % 250 == 0:
        print(f"Processed {i+1}/{len(data)} images")

X.flush()


# =====================================
# 6. SAVE LABELS
# =====================================

np.save(Y_PATH, y)

# =====================================
# 7. FINAL SUMMARY
# =====================================

print("\n========== PREPROCESSING COMPLETE ==========")

print("X shape:", X.shape)
print("y shape:", y.shape)
print("X dtype:", X.dtype)
print("Classes:", np.unique(y))

print("X saved:", X_PATH)
print("y saved:", Y_PATH)

print("\nDeepVision-CNN preprocessing successful!")


import tensorflow as tf
from tensorflow.keras import layers, models

def build_cnn(num_classes):

    model = models.Sequential([

        # Input
        layers.Input(shape=(224, 224, 3)),

        # Block 1
        layers.Conv2D(32, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Block 2
        layers.Conv2D(64, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Block 3
        layers.Conv2D(128, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Block 4
        layers.Conv2D(256, (3, 3), activation="relu", padding="same"),
        layers.BatchNormalization(),
        layers.MaxPooling2D((2, 2)),

        # Classification
        layers.GlobalAveragePooling2D(),

        layers.Dense(128, activation="relu"),
        layers.Dropout(0.5),

        layers.Dense(num_classes, activation="softmax")
    ])

    return model


if __name__ == "__main__":

    model = build_cnn(num_classes=4)

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

import os
import numpy as np

os.makedirs("processed", exist_ok=True)

np.save("processed/X.npy", X)
np.save("processed/y.npy", y)

print("Files Saved Successfully!")

