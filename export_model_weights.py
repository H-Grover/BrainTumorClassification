import tensorflow as tf

print("Loading model...")

model = tf.keras.models.load_model("brain_tumor_model.keras")

print("Model loaded successfully")

# Save only weights
model.save_weights("model_weights.h5")

print("Weights saved successfully")
