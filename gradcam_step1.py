import tensorflow as tf
from tensorflow.keras.models import load_model

# -----------------------------
# 1. LOAD TRAINED MODEL
# -----------------------------
model = load_model("brain_tumor_model.keras")
print("Model loaded successfully\n")

# -----------------------------
# 2. PRINT TOP-LEVEL LAYERS
# -----------------------------
print("Top-level model layers:\n")
for i, layer in enumerate(model.layers):
    print(i, layer.name, layer.output_shape if hasattr(layer, "output_shape") else "no output shape")

# -----------------------------
# 3. PRINT LAYERS INSIDE EFFICIENTNET
# -----------------------------
print("\nLayers inside EfficientNet backbone:\n")

base_model = None
for layer in model.layers:
    if "efficientnet" in layer.name.lower():
        base_model = layer
        break

if base_model is None:
    raise ValueError("EfficientNet base model not found inside loaded model.")

for i, layer in enumerate(base_model.layers[-30:]):  # show only last 30 layers
    print(i, layer.name, layer.output.shape)