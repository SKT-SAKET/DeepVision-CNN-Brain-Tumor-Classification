import numpy as np
import tensorflow as tf
from tensorflow.keras.utils import load_img, img_to_array

# Load model
model = tf.keras.models.load_model("best_model.keras")

# Image path
img_path = r"C:\Users\saket\.matplotlib\cnn\DeepVision-CNN\notebooks\gettyimages-1320679117-612x612.jpg"

# Load image
img = load_img(img_path, target_size=(224, 224))
img = img_to_array(img)

# Same preprocessing as training
img = img.astype("float32") / 255.0

# Add batch dimension
img = np.expand_dims(img, axis=0)

# Predict
prediction = model.predict(img)

predicted_class = np.argmax(prediction)
confidence = np.max(prediction) * 100

print("\nPrediction Probabilities:")
print(prediction)

print("\nPredicted Class:")
print(predicted_class)

print("\nConfidence:")
print(f"{confidence:.2f}%")