import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

# IMPORTANT: disable eager execution before importing innvestigate
tf.compat.v1.disable_eager_execution()

import innvestigate
from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array

# -----------------------------
# 1. SETTINGS
# -----------------------------
MODEL_PATH = "brain_tumor_model.keras"
IMAGE_PATH = "Brain_MRI_Dataset/brain_glioma/brain_glioma_0001.jpg"   # change if needed
IMG_SIZE = (224, 224)

class_names = ['brain_glioma', 'brain_menin', 'brain_tumor']

# -----------------------------
# 2. LOAD MODEL
# -----------------------------
model = load_model(MODEL_PATH)
print("Model loaded successfully")

# Remove softmax for LRP analysis
model_wo_sm = innvestigate.model_wo_softmax(model)
print("Softmax removed for LRP")

# -----------------------------
# 3. CREATE LRP ANALYZER
# -----------------------------
analyzer = innvestigate.create_analyzer(
    "lrp.epsilon",
    model_wo_sm,
    neuron_selection_mode="max_activation"
)
print("LRP analyzer created successfully")

# -----------------------------
# 4. LOAD ONE IMAGE
# -----------------------------
img = load_img(IMAGE_PATH, target_size=IMG_SIZE)
img_array = img_to_array(img).astype("float32")
x = np.expand_dims(img_array, axis=0)

print("Image loaded:", IMAGE_PATH)
print("Input shape:", x.shape)

# -----------------------------
# 5. PREDICT CLASS
# -----------------------------
preds = model.predict(x)
pred_index = int(np.argmax(preds[0]))
predicted_class = class_names[pred_index]
predicted_prob = float(np.max(preds[0]))

print("Predicted class:", predicted_class)
print("Prediction confidence:", round(predicted_prob, 4))

# -----------------------------
# 6. RUN LRP
# -----------------------------
analysis = analyzer.analyze(x)

# analysis shape will be like (1, 224, 224, 3)
analysis = analysis[0]

# Aggregate over RGB channels to get a 2D relevance map
analysis_2d = np.sum(analysis, axis=-1)

# Normalize to [-1, 1] for visualization
max_abs = np.max(np.abs(analysis_2d))
if max_abs > 0:
    analysis_2d = analysis_2d / max_abs

# -----------------------------
# 7. SHOW RESULTS
# -----------------------------
plt.figure(figsize=(12, 4))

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