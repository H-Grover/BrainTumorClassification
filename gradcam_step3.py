import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array

# -----------------------------
# 1. SETTINGS
# -----------------------------
MODEL_PATH = "brain_tumor_model.keras"
IMAGE_PATH = "Brain_MRI_Dataset/brain_menin/brain_menin_0001.jpg"
IMG_SIZE = (224, 224)
LAST_CONV_LAYER_NAME = "top_conv"

class_names = ['brain_glioma', 'brain_menin', 'brain_tumor']

# -----------------------------
# 2. LOAD MODEL
# -----------------------------
model = load_model(MODEL_PATH)
print("Model loaded successfully")

# -----------------------------
# 3. LOAD IMAGE
# -----------------------------
img = load_img(IMAGE_PATH, target_size=IMG_SIZE)
img_array = img_to_array(img)
img_array_expanded = np.expand_dims(img_array, axis=0).astype("float32")

print("Image loaded:", IMAGE_PATH)
print("Input shape:", img_array_expanded.shape)

# -----------------------------
# 4. GET MODEL PARTS
# -----------------------------
base_model = model.get_layer("efficientnetb0")
gap_layer = model.get_layer("global_average_pooling2d")
dropout_layer = model.get_layer("dropout")
classifier_layer = model.get_layer("dense")

last_conv_layer = base_model.get_layer(LAST_CONV_LAYER_NAME)

conv_model = tf.keras.Model(
    inputs=base_model.input,
    outputs=last_conv_layer.output
)

# -----------------------------
# 5. COMPUTE GRAD-CAM
# -----------------------------
input_tensor = tf.convert_to_tensor(img_array_expanded)

with tf.GradientTape() as tape:
    conv_outputs = conv_model(input_tensor, training=False)
    tape.watch(conv_outputs)

    x = gap_layer(conv_outputs)
    x = dropout_layer(x, training=False)
    predictions = classifier_layer(x)

    pred_index = tf.argmax(predictions[0])
    class_channel = predictions[:, pred_index]

grads = tape.gradient(class_channel, conv_outputs)
pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

conv_outputs = conv_outputs[0]
heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)

heatmap = tf.maximum(heatmap, 0)
max_val = tf.reduce_max(heatmap)
if max_val > 0:
    heatmap = heatmap / max_val

heatmap = heatmap.numpy()

predicted_class = class_names[int(pred_index)]
predicted_prob = float(tf.reduce_max(predictions[0]))

print("Predicted class:", predicted_class)
print("Prediction confidence:", round(predicted_prob, 4))

# -----------------------------
# 6. RESIZE HEATMAP TO IMAGE SIZE
# -----------------------------
heatmap_resized = tf.image.resize(
    heatmap[..., np.newaxis],
    IMG_SIZE
).numpy().squeeze()

# -----------------------------
# 7. CREATE OVERLAY
# -----------------------------
plt.figure(figsize=(15, 5))

# Original MRI
plt.subplot(1, 3, 1)
plt.imshow(img_array.astype("uint8"))
plt.title("Original MRI")
plt.axis("off")

# Heatmap only
plt.subplot(1, 3, 2)
plt.imshow(heatmap_resized, cmap="jet")
plt.title("Grad-CAM Heatmap")
plt.axis("off")

# Overlay
plt.subplot(1, 3, 3)
plt.imshow(img_array.astype("uint8"))
plt.imshow(heatmap_resized, cmap="jet", alpha=0.4)
plt.title(f"Overlay\n{predicted_class}")
plt.axis("off")

plt.tight_layout()
plt.show()