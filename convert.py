
import tensorflow as tf
from pathlib import Path

# --------------------------------------------------
# File locations
# --------------------------------------------------

MODEL_DIR = Path("models")

KERAS_MODEL = MODEL_DIR / "quishing_model.keras"
TFLITE_MODEL = MODEL_DIR / "quishing_model.tflite"

# --------------------------------------------------
# Load the newly trained model
# --------------------------------------------------

print("Loading trained Keras model...")

model = tf.keras.models.load_model(KERAS_MODEL)

model.summary()

# --------------------------------------------------
# Convert Keras model to TensorFlow Lite
# --------------------------------------------------

print("\nConverting model to TensorFlow Lite...")

converter = tf.lite.TFLiteConverter.from_keras_model(model)

tflite_model = converter.convert()

# --------------------------------------------------
# Save TensorFlow Lite model
# --------------------------------------------------

with open(TFLITE_MODEL, "wb") as file:
    file.write(tflite_model)

print("\nConversion successful!")
print(f"Saved model: {TFLITE_MODEL}")
print(f"Model size: {TFLITE_MODEL.stat().st_size / 1024:.2f} KB")
