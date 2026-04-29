import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

tf.compat.v1.disable_eager_execution()

import innvestigate
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.utils import load_img, img_to_array

# -----------------------------
# 1. SETTINGS
# -----------------------------
WEIGHTS_PATH = "model_weights.weights.h5"
IMAGE_PATH = "Brain_MRI_Dataset/brain_glioma/brain_glioma_0001.jpg"
IMG_SIZE = (224, 224)
NUM_CLASSES = 3

class_names = ['brain_glioma', 'brain_menin', 'brain_tumor']

# -----------------------------
# 2. BUILD A FLAT MODEL
# -----------------------------
base_model = EfficientNetB0(
    include_top=False,
    weights=None,
    input_shape=(224, 224, 3)
)
base_model.trainable = False

# IMPORTANT:
# use base_model.input and base_model.output directly
x = base_model.output
x = layers.GlobalAveragePooling2D(name="gap")(x)
x = layers.Dropout(0.3, name="dropout_head")(x)
outputs = layers.Dense(NUM_CLASSES, activation="softmax", name="predictions")(x)

model = models.Model(inputs=base_model.input, outputs=outputs, name="brain_tumor_flat_model")
model.load_weights(WEIGHTS_PATH)

print("Flat model rebuilt and weights loaded")

# -----------------------------
# 3. PREPARE FOR LRP
# -----------------------------
model_wo_softmax = innvestigate.model_wo_softmax(model)

analyzer = innvestigate.create_analyzer(
    "lrp.epsilon",
    model_wo_softmax,
    neuron_selection_mode="max_activation"
)

print("LRP analyzer created successfully")

# -----------------------------
# 4. LOAD IMAGE
# -----------------------------
img = load_img(IMAGE_PATH, target_size=IMG_SIZE)
img_array = img_to_array(img).astype("float32")
x = np.expand_dims(img_array, axis=0)

print("Image loaded:", IMAGE_PATH)
print("Input shape:", x.shape)

# -----------------------------
# 5. PREDICT
# -----------------------------
preds = model.predict(x)
pred_index = int(np.argmax(preds[0]))
predicted_class = class_names[pred_index]
predicted_prob = float(np.max(preds[0]))

print("Predicted class:", predicted_class)
print("Prediction confidence:", round(predicted_prob, 4))

# -----------------------------
# 6. LRP
# -----------------------------
analysis = analyzer.analyze(x)
analysis = analysis[0]

analysis_2d = np.sum(analysis, axis=-1)

max_abs = np.max(np.abs(analysis_2d))
if max_abs > 0:
    analysis_2d = analysis_2d / max_abs

# -----------------------------
# 7. DISPLAY
# -----------------------------
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.imshow(img_array.astype("uint8"))
plt.title("Original MRI")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(analysis_2d, cmap="seismic", vmin=-1, vmax=1)
plt.title("LRP Relevance Map")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(img_array.astype("uint8"))
plt.imshow(analysis_2d, cmap="seismic", vmin=-1, vmax=1, alpha=0.4)
plt.title(f"LRP Overlay\n{predicted_class}")
plt.axis("off")

plt.tight_layout()
plt.show()