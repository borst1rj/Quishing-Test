import json
import numpy as np
import tensorflow as tf

from sklearn.preprocessing import StandardScaler

# Load the original trained Keras model
model = tf.keras.models.load_model(
    "quishing_model.keras"
)

# Load the scaler values
with open("scaler.json", "r") as file:
    scaler_data = json.load(file)

mean = np.array(scaler_data["mean"], dtype=np.float32)
scale = np.array(scaler_data["scale"], dtype=np.float32)

# Exact raw feature vector from Android
raw_features = np.array([[
    22.0, 13.0, 0.0, 3.0, 8.0,
    0.36363637, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 1.0,
    0.0, 0.0, 0.0, 1.0
]], dtype=np.float32)

# Apply the same standardization
scaled_features = (raw_features - mean) / scale

# Run the Keras model
probability = model.predict(
    scaled_features,
    verbose=0
)[0][0]

trust_score = round((1 - probability) * 100)

print("Raw features:")
print(raw_features)

print("\nScaled features:")
print(scaled_features)

print("\nKeras phishing probability:")
print(float(probability))

print("\nKeras trust score:")
print(trust_score)