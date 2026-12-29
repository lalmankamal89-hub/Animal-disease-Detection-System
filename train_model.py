"""
Train an image classifier for animal-condition categories.

Expected folder structure:
dataset/
  train/
    Class_Name_1/
      image1.jpg
    Class_Name_2/
      image2.jpg
  validation/
    Class_Name_1/
    Class_Name_2/

Use the same class folder names in train and validation.
"""
import json
from pathlib import Path
import tensorflow as tf

ROOT = Path(__file__).parent
TRAIN_DIR = ROOT / "dataset" / "train"
VAL_DIR = ROOT / "dataset" / "validation"
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS_HEAD = 8
EPOCHS_FINE = 5
SEED = 42

if not TRAIN_DIR.exists() or not VAL_DIR.exists():
    raise FileNotFoundError("Create dataset/train and dataset/validation folders first.")

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR, image_size=IMG_SIZE, batch_size=BATCH_SIZE,
    label_mode="int", shuffle=True, seed=SEED
)
val_ds = tf.keras.utils.image_dataset_from_directory(
    VAL_DIR, image_size=IMG_SIZE, batch_size=BATCH_SIZE,
    label_mode="int", shuffle=False
)
class_names = train_ds.class_names
if val_ds.class_names != class_names:
    raise ValueError("Train and validation class folders must match exactly.")

with open(MODEL_DIR / "class_names.json", "w", encoding="utf-8") as f:
    json.dump(class_names, f, indent=2)

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.prefetch(AUTOTUNE)
val_ds = val_ds.prefetch(AUTOTUNE)

augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomFlip("horizontal"),
    tf.keras.layers.RandomRotation(0.08),
    tf.keras.layers.RandomZoom(0.10),
], name="augmentation")

base = tf.keras.applications.MobileNetV2(
    input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet"
)
base.trainable = False

inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
x = augmentation(inputs)
x = tf.keras.applications.mobilenet_v2.preprocess_input(x)
x = base(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.30)(x)
outputs = tf.keras.layers.Dense(len(class_names), activation="softmax")(x)
model = tf.keras.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks = [
    tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True, monitor="val_loss"),
    tf.keras.callbacks.ModelCheckpoint(
        MODEL_DIR / "best_model.keras", save_best_only=True, monitor="val_loss"
    )
]
print("Training classifier head...")
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_HEAD, callbacks=callbacks)

print("Fine-tuning final MobileNetV2 layers...")
base.trainable = True
for layer in base.layers[:-30]:
    layer.trainable = False
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)
model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS_FINE, callbacks=callbacks)

best_path = MODEL_DIR / "best_model.keras"
best_model = tf.keras.models.load_model(best_path) if best_path.exists() else model
best_model.save(MODEL_DIR / "animal_disease_model.keras")

loss, accuracy = best_model.evaluate(val_ds, verbose=0)
print(f"Validation loss: {loss:.4f}")
print(f"Validation accuracy: {accuracy:.4f}")
print(f"Saved model to: {MODEL_DIR / 'animal_disease_model.keras'}")
print("Important: report per-class precision/recall and test on a separate external dataset before any real-world use.")
