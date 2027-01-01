import tensorflow as tf
import numpy as np
from pathlib import Path


# Locate the project folder
project_path = Path(__file__).resolve().parent.parent

# Locate our trained Custom CNN
model_path = (
    project_path / "models" / "cew_custom_cnn_final.keras"
)

print("\n--- Custom CNN Model Verification ---")

# Check whether the model exists
if not model_path.is_file():
    print("Error: CNN model file not found.")
    print(model_path)
    raise SystemExit(1)

print("Model file found successfully!")

# Calculate model file size
model_size = model_path.stat().st_size / (1024 * 1024)

print(f"Model size: {model_size:.2f} MB")

# Load the trained model
model = tf.keras.models.load_model(
    str(model_path),
    compile=False
)

print("\nCustom CNN loaded successfully!")

# Display model information
print("\n--- Model Information ---")

print("Input shape:", model.input_shape)
print("Output shape:", model.output_shape)
print("Total parameters:", model.count_params())

# Display model architecture
print("\n--- Model Architecture ---")

model.summary()

# Create a dummy input image
dummy_image = np.zeros(
    (1, 24, 24, 1),
    dtype=np.float32
)

print("\n--- Test Prediction ---")

print("Test input shape:", dummy_image.shape)

# Perform a test prediction
prediction = model.predict(
    dummy_image,
    verbose=0
)

print("Prediction output:", prediction)
print("Prediction shape:", prediction.shape)

# Verify expected model properties
assert model.input_shape == (None, 24, 24, 1)
assert model.output_shape == (None, 1)
assert model.count_params() == 166401
assert prediction.shape == (1, 1)
assert np.isfinite(prediction).all()
assert 0 <= prediction[0][0] <= 1

print("\nAll model verification checks passed!")
print("Custom CNN is ready for live integration.")

#python src/08_load_cnn_model.py