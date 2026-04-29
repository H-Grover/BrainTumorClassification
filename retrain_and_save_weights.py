import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.preprocessing import image_dataset_from_directory

# -----------------------------
# 1. SETTINGS
# -----------------------------
DATASET_PATH = "Brain_MRI_Dataset"
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42
NUM_CLASSES = 3
EPOCHS = 10

# -----------------------------
# 2. LOAD DATA
# -----------------------------
train_ds = image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical"
)

val_ds = image_dataset_from_directory(
    DATASET_PATH,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical"
)

class_names = train_ds.class_names
print("Class names:", class_names)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.prefetch(buffer_size=AUTOTUNE)

# -----------------------------
# 3. BUILD MODEL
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

model.compile(
    optimizer=tf.keras.optimizers.legacy.Adam(learning_rate=1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("Model compiled successfully")

# -----------------------------
# 4. SAVE WEIGHTS DURING TRAINING
# -----------------------------
checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
    filepath="model_weights.weights.h5",
    save_weights_only=True,
    save_best_only=True,
    monitor="val_accuracy",
    mode="max",
    verbose=1
)

# -----------------------------
# 5. TRAIN
# -----------------------------
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=EPOCHS,
    callbacks=[checkpoint_cb]
)

print("Training complete")
print("Best weights should now be in: model_weights.weights.h5")