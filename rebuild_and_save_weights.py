import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0

# -----------------------------
# 1. REBUILD SAME ARCHITECTURE
# -----------------------------
IMG_SIZE = (224, 224, 3)
NUM_CLASSES = 3

base_model = EfficientNetB0(
    include_top=False,
    weights=None,   # IMPORTANT: no ImageNet download needed here
    input_shape=IMG_SIZE
)

inputs = layers.Input(shape=IMG_SIZE)
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(NUM_CLASSES, activation="softmax")(x)

model = models.Model(inputs, outputs)

print("Architecture rebuilt successfully")
model.summary()