import json
import tensorflow as tf

classes = json.load(open("class_names.json"))
base = tf.keras.applications.DenseNet201(weights="imagenet", include_top=False, input_shape=(224, 224, 3))
inp = tf.keras.layers.Input(shape=(224, 224, 3))
x = tf.keras.layers.RandomFlip("horizontal_and_vertical")(inp)
x = tf.keras.layers.RandomRotation(0.2)(x)
x = tf.keras.applications.densenet.preprocess_input(x)
x = base(x, training=False)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.3)(x)
x = tf.keras.layers.Dense(128, activation="relu")(x)
out = tf.keras.layers.Dense(len(classes), activation="softmax")(x)

m = tf.keras.Model(inp, out)
m.load_weights("leafreader_pi.weights.h5")

tflite_bytes = tf.lite.TFLiteConverter.from_keras_model(m).convert()
with open("leafreader.tflite", "wb") as f:
    f.write(tflite_bytes)

print("Valid TFLite exported!")
