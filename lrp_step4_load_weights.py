import tensorflow as tf

# Required for iNNvestigate
tf.compat.v1.disable_eager_execution()

from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0

# -----------------------------
# 1. SETTINGS
# -----------------------------
WEIGHTS_PATH = "model_weights.weights.h5"
NUM_CLASSES = 3

# -----------------------------
# 2. REBUILD SAME ARCHITECTURE
# -----------------------------
base_model = EfficientNetB0(
    include_top=False,
    weights=None,
    input_shape=(224, 224, 3)
)
base_model.trainable = False

inputs = layers.Input(shape=(224, 224, 3))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

model = models.Model(inputs, outputs)

print("Architecture rebuilt")

# -----------------------------
# 3. LOAD SAVED WEIGHTS
# -----------------------------
model.load_weights(WEIGHTS_PATH)

print("Weights loaded successfully")
print("Model is ready for LRP")