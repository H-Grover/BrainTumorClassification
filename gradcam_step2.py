import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model
from tensorflow.keras.utils import load_img, img_to_array

# -----------------------------
# 1. SETTINGS
# -----------------------------
MODEL_PATH = "brain_tumor_model.keras"
IMAGE_PATH = "Brain_MRI_Dataset/brain_glioma/brain_glioma_0001.jpg"   # change this
IMG_SIZE = (224, 224)
LAST_CONV_LAYER_NAME = "top_conv"

class_names = ['brain_glioma', 'brain_menin', 'brain_tumor']

# -----------------------------
# 2. LOAD MODEL
# -----------------------------
model = load_model(MODEL_PATH)
print("Model loaded successfully")

# -----------------------------
# 3. LOAD ONE IMAGE
# -----------------------------
img = load_img(IMAGE_PATH, target_size=IMG_SIZE)
img_array = img_to_array(img)
img_array = np.expand_dims(img_array, axis=0).astype("float32")

print("Image loaded:", IMAGE_PATH)
print("Input shape:", img_array.shape)

# -----------------------------
# 4. GET SUBMODELS / HEAD LAYERS
# -----------------------------
base_model = model.get_layer("efficientnetb0")
gap_layer = model.get_layer("global_average_pooling2d")
dropout_layer = model.get_layer("dropout")
classifier_layer = model.get_layer("dense")

# Model from EfficientNet input to last conv layer
last_conv_layer = base_model.get_layer(LAST_CONV_LAYER_NAME)
conv_model = tf.keras.Model(
    inputs=base_model.input,
    outputs=last_conv_layer.output
)

# -----------------------------
# 5. COMPUTE GRAD-CAM
# -----------------------------
input_tensor = tf.convert_to_tensor(img_array)

with tf.GradientTape() as tape:
    conv_outputs = conv_model(input_tensor, training=False)
    tape.watch(conv_outputs)

    x = gap_layer(conv_outputs)
    x = dropout_layer(x, training=False)
    predictions = classifier_layer(x)

    pred_index = tf.argmax(predictions[0])
    class_channel = predictions[:, pred_index]

grads = tape.gradient(class_channel, conv_outputs)

# Global average pooling over gradients
pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

# Weight the feature maps
conv_outputs = conv_outputs[0]              # shape: (7, 7, channels)
heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)

# ReLU + normalize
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
# 6. SHOW ORIGINAL IMAGE AND HEATMAP
# -----------------------------
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(img)
plt.title("Original MRI")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(heatmap, cmap="jet")
plt.title(f"Grad-CAM Heatmap\n{predicted_class}")
plt.axis("off")

plt.tight_layout()
plt.show()