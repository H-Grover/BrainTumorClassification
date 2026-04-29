import tensorflow as tf

tf.compat.v1.disable_eager_execution()

from tensorflow.keras.models import load_model

MODEL_PATH = "brain_tumor_model.keras"

print("Loading model...")

model = load_model(MODEL_PATH)

print("Model loaded successfully")
print("Model summary:")
model.summary()