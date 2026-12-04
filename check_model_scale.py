import numpy as np
import tensorflow as tf

interpreter = tf.lite.Interpreter(model_path="leafreader.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()[0]
output_details = interpreter.get_output_details()[0]
print("Input shape:", input_details["shape"], "dtype:", input_details["dtype"])

# Inspect early layers/ops inside the TFLite graph for built-in Rescaling
tensor_details = interpreter.get_tensor_details()
early_ops = [t["name"] for t in tensor_details[:20]]
print("Early graph tensors:", early_ops)

# Compare output variance across three input scales on a synthetic green leaf patch
green_patch = np.zeros((1, 224, 224, 3), dtype=np.float32)
green_patch[:, :, :, 1] = 180.0  # Green channel = 180

scales = {
    "0_to_255 (raw float32)": green_patch,
    "0_to_1 (div 255)": green_patch / 255.0,
    "densenet_preprocess": tf.keras.applications.densenet.preprocess_input(green_patch.copy())
}

for name, tensor in scales.items():
    interpreter.set_tensor(input_details["index"], tensor)
    interpreter.invoke()
    preds = interpreter.get_tensor(output_details["index"])[0]
    print(f"{name:25s} -> {np.round(preds, 4)}")