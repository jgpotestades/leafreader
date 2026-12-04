import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import DenseNet201
from stem_filter import suppress_thick_white_stem_rgb

dataset_dir = r"dataset_3class"
img_height, img_width = 224, 224
batch_size = 32

train_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_dir,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=(img_height, img_width),
    batch_size=batch_size
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_dir,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=(img_height, img_width),
    batch_size=batch_size
)

class_names = train_ds.class_names
with open("class_names.json", "w") as f:
    json.dump(class_names, f)
print("Detected classes:", class_names)


def apply_stem_filter_batch(images, labels):
    def _filter_np(batch):
        batch_u8 = np.clip(batch, 0, 255).astype(np.uint8)
        filtered = np.stack([suppress_thick_white_stem_rgb(img) for img in batch_u8], axis=0)
        return filtered.astype(np.float32)

    filtered_images = tf.py_function(_filter_np, [images], tf.float32)
    filtered_images.set_shape(images.shape)
    return filtered_images, labels


AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.map(apply_stem_filter_batch, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
val_ds = val_ds.map(apply_stem_filter_batch, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)

# Data augmentation (Flipping & Rotation)
data_augmentation = models.Sequential([
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
])

# DenseNet-201 Transfer Learning Base
base_model = DenseNet201(
    weights="imagenet",
    include_top=False,
    input_shape=(img_height, img_width, 3)
)
base_model.trainable = False

inputs = layers.Input(shape=(img_height, img_width, 3))
x = data_augmentation(inputs)
x = tf.keras.applications.densenet.preprocess_input(x)
x = base_model(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.3)(x)
x = layers.Dense(128, activation="relu")(x)
outputs = layers.Dense(len(class_names), activation="softmax")(x)

model = models.Model(inputs, outputs)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.fit(train_ds, validation_data=val_ds, epochs=10)

model.save("leafreader.keras")
print("Saved leafreader.keras and class_names.json successfully!")

# Export updated TensorFlow Lite model automatically
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()
with open("leafreader.tflite", "wb") as f:
    f.write(tflite_model)
print("Saved leafreader.tflite successfully!")