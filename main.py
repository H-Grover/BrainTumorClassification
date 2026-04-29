import os
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.callbacks import EarlyStopping

# 1. SET DATASET PATH

DATASET_DIR = "Brain_MRI_Dataset"  # change if needed

# 2. CHECKING IF PATH EXISTS

if not os.path.exists(DATASET_DIR):
    raise FileNotFoundError(f"Dataset folder not found: {DATASET_DIR}")

print("Dataset found at:", os.path.abspath(DATASET_DIR))

# 3. LOAD DATASET

train_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=(224, 224),
    batch_size=32,
    label_mode="categorical"
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    DATASET_DIR,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=(224, 224),
    batch_size=32,
    label_mode="categorical"
)

# 4. PRINT CLASS NAMES

class_names = train_ds.class_names
print("\nClass names:", class_names)


# 5. CHECK ONE BATCH

for images, labels in train_ds.take(1):
    print("\nImage batch shape:", images.shape)
    print("Label batch shape:", labels.shape)


#------------------------------------
#THIS FUNCTION: 
#reads your folder structure
#assigns labels automatically
#splits into training and validation

#80% → training
#20% → validation
#-------------------------------------
import matplotlib.pyplot as plt
import numpy as np

# -----------------------------
# 6. SHOW SAMPLE IMAGES
# -----------------------------
plt.figure(figsize=(10, 10))

for images, labels in train_ds.take(1):
    for i in range(9):
        ax = plt.subplot(3, 3, i + 1)
        plt.imshow(images[i].numpy().astype("uint8"))
        
        label_index = np.argmax(labels[i].numpy())
        plt.title(class_names[label_index])
        plt.axis("off")

plt.tight_layout()
plt.show(block=False)
plt.pause(3)
plt.close()

# -----------------------------
# 7. BUILD THE MODEL
# -----------------------------
num_classes = len(class_names)

base_model = EfficientNetB0(
    include_top=False,
    weights=None,
    input_shape=(224, 224, 3)
)

# Freeze the pretrained base model for now
base_model.trainable = True

# Build the full model
inputs = keras.Input(shape=(224, 224, 3))
x = base_model(inputs, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
outputs = layers.Dense(num_classes, activation="softmax")(x)

model = keras.Model(inputs, outputs)

# Show the model structure
model.summary()

# -----------------------------
# 8. COMPILE THE MODEL
# -----------------------------
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.0001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("\nModel compiled successfully")

early_stopping = EarlyStopping(
    monitor="val_loss",
    patience=3,
    restore_best_weights=True
)

# -----------------------------
# 9. TRAIN THE MODEL
# -----------------------------
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=20,
    callbacks=[early_stopping]
)

# -----------------------------
# 10. PLOT LEARNING CURVES
# -----------------------------
plt.figure(figsize=(8, 5))
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Training vs Validation Accuracy")
plt.legend()
plt.tight_layout()
plt.show()

plt.figure(figsize=(8, 5))
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()
plt.tight_layout()
plt.show()

from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import numpy as np

# -----------------------------
# SAVE MODEL
# -----------------------------
model.save("brain_tumor_model.keras")
print("Model saved successfully")

# -----------------------------
# 11. EVALUATION
# -----------------------------
y_true = []
y_pred = []

for images, labels in val_ds:
    predictions = model.predict(images, verbose=0)
    
    y_true.extend(np.argmax(labels.numpy(), axis=1))
    y_pred.extend(np.argmax(predictions, axis=1))

y_true = np.array(y_true)
y_pred = np.array(y_pred)

# -----------------------------
# CLASSIFICATION REPORT
# -----------------------------
print("\nClassification Report:\n")
print(classification_report(y_true, y_pred, target_names=class_names))

# -----------------------------
# CONFUSION MATRIX
# -----------------------------
cm = confusion_matrix(y_true, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(xticks_rotation=45)

plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()