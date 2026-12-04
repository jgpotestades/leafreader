#!/usr/bin/python3
import os
import json
import shutil
import inspect
import threading
import subprocess
from datetime import datetime
import cv2
import flatbuffers
import numpy as np
import tensorflow as tf
from tkinter import *
from tkinter import filedialog, messagebox
from PIL import ImageTk, Image, ImageOps
from picamera2 import Picamera2
from stem_filter import center_crop_and_resize_rgb, suppress_thick_white_stem_rgb

DEFAULT_CLASSES = ["Black_Leaf_Spot", "Healthy", "Leaf_Miner"]
DATASET_DIR = "/home/pi/dataset"
WEIGHTS_FILE = "/home/pi/leafreader.weights.h5"
TFLITE_MODEL_FILE = "/home/pi/leafreader.tflite"
CLASSES_JSON_FILE = "/home/pi/class_names.json"
VALID_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
MIN_FREE_MB = 600.0  # Reserve 600 MB for OS + temporary model export

for cls in DEFAULT_CLASSES:
    os.makedirs(os.path.join(DATASET_DIR, cls), exist_ok=True)


def normalize_key(name: str) -> str:
    return name.strip().lower().replace(" ", "_")


def load_class_names(json_path=CLASSES_JSON_FILE):
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return DEFAULT_CLASSES


def get_free_space_mb(path="/home/pi") -> float:
    return shutil.disk_usage(path).free / (1024 * 1024)


def find_mounted_usb():
    media_roots = ["/media/pi", f"/media/{os.getenv('USER', 'pi')}", "/media", "/mnt"]
    for root_dir in media_roots:
        if os.path.isdir(root_dir):
            for entry in os.listdir(root_dir):
                full_path = os.path.join(root_dir, entry)
                if os.path.ismount(full_path) and os.access(full_path, os.W_OK):
                    return full_path
    return None


def raw_crop_and_resize_rgb(frame_array, target_size=(224, 224)):
    """Unmasked 224x224 crop used when archiving raw images to /home/pi/dataset."""
    h, w, _ = frame_array.shape
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    cropped = frame_array[y0:y0 + side, x0:x0 + side]
    img = Image.fromarray(cropped).resize(target_size, Image.Resampling.LANCZOS)
    return np.array(img, dtype=np.uint8)


def build_densenet_model(num_classes: int):
    """Builds DenseNet-201 natively on the Pi's Keras version for cross-version weight loading."""
    base_model = tf.keras.applications.DenseNet201(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )
    base_model.trainable = False

    inputs = tf.keras.layers.Input(shape=(224, 224, 3))
    x = tf.keras.layers.RandomFlip("horizontal_and_vertical")(inputs)
    x = tf.keras.layers.RandomRotation(0.2)(x)
    x = tf.keras.applications.densenet.preprocess_input(x)
    x = base_model(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs)


# 1. Initialize Pi Camera Safely (True RGB888 + Auto White Balance)
picam2 = None
camera_available = False
try:
    picam2 = Picamera2()
    config = picam2.create_preview_configuration(main={"size": (640, 480), "format": "RGB888"})
    picam2.configure(config)
    picam2.start()
    picam2.set_controls({"AwbEnable": True, "AeEnable": True})
    camera_available = True
except Exception as cam_err:
    print(f"Camera warning: {cam_err}")

# 2. Global TFLite Interpreter State
class_names = load_class_names()
interpreter = None
input_details = None
output_details = None
is_retraining = False

# 3. Setup Fullscreen Touchscreen GUI Window
root = Tk()
root.wm_title("Detection of Pest and Diseases in Romaine Lactuca Sativa Using DCNN")
screen_w = root.winfo_screenwidth()
screen_h = root.winfo_screenheight()
root.geometry(f"{screen_w}x{screen_h}+0+0")
root.configure(bg="#1E222A")
root.update_idletasks()
root.attributes("-fullscreen", True)

BG_DARK = "#1E222A"
CARD_BG = "#282C34"
CARD_BORDER = "#3E4451"
TEXT_PRIMARY = "#ABB2BF"
TEXT_HEADER = "#FFFFFF"
ACCENT_BLUE = "#61AFEF"
ACCENT_GREEN = "#98C379"
ACCENT_RED = "#E06C75"
ACCENT_YELLOW = "#E5C07B"
ACCENT_PURPLE = "#C678DD"


def reload_tflite_interpreter() -> bool:
    global interpreter, input_details, output_details, class_names
    class_names = load_class_names()
    if os.path.exists(TFLITE_MODEL_FILE):
        try:
            new_interp = tf.lite.Interpreter(model_path=TFLITE_MODEL_FILE)
            new_interp.allocate_tensors()
            interpreter = new_interp
            input_details = interpreter.get_input_details()
            output_details = interpreter.get_output_details()
            status_badge.config(text="DENSENET-201 READY", bg="#284B35", fg=ACCENT_GREEN)
            return True
        except Exception as e:
            status_badge.config(text="MODEL LOAD ERROR", bg="#4B2828", fg=ACCENT_RED)
            print(f"TFLite load error: {e}")
    else:
        status_badge.config(text="MODEL NOT FOUND", bg="#4B3828", fg=ACCENT_YELLOW)
    return False


def update_storage_badge():
    free_mb = get_free_space_mb("/home/pi")
    free_gb = free_mb / 1024.0
    if free_mb < MIN_FREE_MB:
        storage_badge.config(text=f"LOW: {free_mb:.0f} MB", bg="#4B2828", fg=ACCENT_RED)
    else:
        storage_badge.config(text=f"FREE: {free_gb:.1f} GB", bg="#2C313A", fg=TEXT_PRIMARY)


def start_retrain_pipeline():
    """Validates dataset counts and launches background fine-tuning + TFLite hot-reload."""
    global is_retraining
    if is_retraining:
        messagebox.showinfo("Retraining Active", "Model retraining is already running. Please wait.")
        return

    if not os.path.exists(WEIGHTS_FILE):
        messagebox.showerror(
            "Base Weights Missing",
            f"Cannot retrain because {WEIGHTS_FILE} was not found.\n"
            "Copy leafreader.weights.h5 into /home/pi/ first."
        )
        return

    if get_free_space_mb("/home/pi") < MIN_FREE_MB:
        messagebox.showerror("Low Storage", "At least 600 MB of free SD card space is required to retrain.")
        return

    counts = {}
    for cls in DEFAULT_CLASSES:
        c_dir = os.path.join(DATASET_DIR, cls)
        counts[cls] = sum(
            1 for f in os.listdir(c_dir)
            if os.path.isfile(os.path.join(c_dir, f)) and f.lower().endswith(VALID_IMAGE_EXTS)
        )

    if any(c < 5 for c in counts.values()):
        messagebox.showwarning(
            "Insufficient Samples",
            f"Each class needs at least 5 images to retrain:\n"
            f"- Healthy: {counts['Healthy']}\n"
            f"- Black Leaf Spot: {counts['Black_Leaf_Spot']}\n"
            f"- Leaf Miner: {counts['Leaf_Miner']}"
        )
        return

    confirm = messagebox.askyesno(
        "Retrain Edge Model",
        f"Fine-tune DenseNet-201 on current dataset?\n\n"
        f"• Healthy: {counts['Healthy']} images\n"
        f"• Black Leaf Spot: {counts['Black_Leaf_Spot']} images\n"
        f"• Leaf Miner: {counts['Leaf_Miner']} images\n\n"
        "This takes ~1–2 minutes on Raspberry Pi 5. Keep power plugged in."
    )
    if not confirm:
        return

    is_retraining = True
    btn_retrain.config(state=DISABLED, text="TRAINING...")
    btn_capture.config(state=DISABLED)
    status_badge.config(text="RETRAINING MODEL...", bg="#432C52", fg=ACCENT_PURPLE)
    status_msg.config(text="Loading dataset & fine-tuning classifier head (please wait)...", fg=ACCENT_PURPLE)

    def worker():
        global is_retraining
        try:
            if os.path.exists(TFLITE_MODEL_FILE):
                shutil.copy2(TFLITE_MODEL_FILE, TFLITE_MODEL_FILE + ".bak")

            train_ds = tf.keras.utils.image_dataset_from_directory(
                DATASET_DIR,
                validation_split=0.2,
                subset="training",
                seed=123,
                image_size=(224, 224),
                batch_size=8
            )
            val_ds = tf.keras.utils.image_dataset_from_directory(
                DATASET_DIR,
                validation_split=0.2,
                subset="validation",
                seed=123,
                image_size=(224, 224),
                batch_size=8
            )

            trained_classes = train_ds.class_names

            def apply_stem_filter_batch(images, labels):
                def _filter_np(batch):
                    batch_u8 = np.clip(batch, 0, 255).astype(np.uint8)
                    filtered = np.stack([suppress_thick_white_stem_rgb(img) for img in batch_u8], axis=0)
                    return filtered.astype(np.float32)

                filtered_images = tf.py_function(_filter_np, [images], tf.float32)
                filtered_images.set_shape(images.shape)
                return filtered_images, labels

            train_ds = train_ds.map(apply_stem_filter_batch)
            val_ds = val_ds.map(apply_stem_filter_batch)

            total_imgs = sum(counts.values())
            class_weight = {
                i: total_imgs / (len(trained_classes) * counts[name])
                for i, name in enumerate(trained_classes)
            }

            model = build_densenet_model(len(trained_classes))
            model.load_weights(WEIGHTS_FILE)

            model.compile(
                optimizer=tf.keras.optimizers.Adam(learning_rate=2e-4),
                loss="sparse_categorical_crossentropy",
                metrics=["accuracy"]
            )

            class GuiProgressCallback(tf.keras.callbacks.Callback):
                def on_epoch_end(self, epoch, logs=None):
                    acc = (logs or {}).get("val_accuracy", (logs or {}).get("accuracy", 0.0)) * 100
                    root.after(0, lambda e=epoch + 1, a=acc: status_msg.config(
                        text=f"Retraining Epoch {e}/5 — Val Accuracy: {a:.1f}%...",
                        fg=ACCENT_PURPLE
                    ))

            model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=5,
                class_weight=class_weight,
                callbacks=[GuiProgressCallback()],
                verbose=0
            )

            root.after(0, lambda: status_msg.config(text="Exporting updated TensorFlow Lite model...", fg=ACCENT_BLUE))
            model.save_weights(WEIGHTS_FILE)

            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            tflite_bytes = converter.convert()
            with open(TFLITE_MODEL_FILE, "wb") as f:
                f.write(tflite_bytes)
            with open(CLASSES_JSON_FILE, "w", encoding="utf-8") as f:
                json.dump(trained_classes, f)

            def finish_ui():
                global is_retraining
                is_retraining = False
                reload_tflite_interpreter()
                update_storage_badge()
                btn_retrain.config(state=NORMAL, text="RETRAIN")
                btn_capture.config(state=NORMAL)
                status_msg.config(text="Retraining complete! Updated TFLite model loaded.", fg=ACCENT_GREEN)
                messagebox.showinfo("Retraining Complete", "DenseNet-201 has been updated and reloaded!")

            root.after(0, finish_ui)

        except Exception as err:
            def fail_ui(e=err):
                global is_retraining
                is_retraining = False
                if os.path.exists(TFLITE_MODEL_FILE + ".bak") and not os.path.exists(TFLITE_MODEL_FILE):
                    shutil.copy2(TFLITE_MODEL_FILE + ".bak", TFLITE_MODEL_FILE)
                reload_tflite_interpreter()
                btn_retrain.config(state=NORMAL, text="RETRAIN")
                btn_capture.config(state=NORMAL)
                status_msg.config(text=f"Retrain failed: {e}", fg=ACCENT_RED)
                messagebox.showerror("Retraining Error", f"Failed to retrain model:\n{e}")

            root.after(0, fail_ui)

    threading.Thread(target=worker, daemon=True).start()


def export_dataset_to_usb():
    usb_path = find_mounted_usb()
    if usb_path is None:
        messagebox.showwarning(
            "No USB Drive Detected",
            "Please insert a FAT32/exFAT USB flash drive into the Raspberry Pi USB port and tap EXPORT USB again."
        )
        return

    total_files = 0
    for cls in DEFAULT_CLASSES:
        c_dir = os.path.join(DATASET_DIR, cls)
        if os.path.isdir(c_dir):
            total_files += sum(
                1 for f in os.listdir(c_dir)
                if os.path.isfile(os.path.join(c_dir, f)) and f.lower().endswith(VALID_IMAGE_EXTS)
            )

    if total_files == 0:
        messagebox.showinfo("Dataset Empty", "There are no captured images in /home/pi/dataset to export yet.")
        return

    try:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        dest_dir = os.path.join(usb_path, f"LeafReader_Dataset_{ts}")
        shutil.copytree(DATASET_DIR, dest_dir)
        subprocess.run(["sync"], check=False)

        clear_after = messagebox.askyesno(
            "Export Successful",
            f"Copied {total_files} dataset images to:\n{dest_dir}\n\n"
            "Do you want to clear the Pi's local dataset folder now to free up storage?"
        )
        if clear_after:
            for cls in DEFAULT_CLASSES:
                c_dir = os.path.join(DATASET_DIR, cls)
                for f in os.listdir(c_dir):
                    f_path = os.path.join(c_dir, f)
                    if os.path.isfile(f_path):
                        os.remove(f_path)
            update_storage_badge()
            status_msg.config(text=f"Exported {total_files} images to USB & cleared Pi storage.", fg=ACCENT_GREEN)
        else:
            status_msg.config(text=f"Exported {total_files} images to USB ({os.path.basename(usb_path)}).", fg=ACCENT_GREEN)

    except Exception as exp_err:
        messagebox.showerror("USB Export Error", f"Failed to copy dataset to USB:\n{exp_err}")


def safe_shutdown():
    if is_retraining:
        messagebox.showwarning("Busy", "Model retraining is in progress. Please wait until it finishes before shutting down.")
        return
    confirm = messagebox.askyesno(
        "Safe System Shutdown",
        "Are you sure you want to safely power off the Raspberry Pi?\n\nWait 10 seconds after the screen turns black before unplugging power."
    )
    if confirm:
        try:
            if picam2 is not None:
                picam2.stop()
        except Exception:
            pass
        root.destroy()
        subprocess.run(["sudo", "shutdown", "-h", "now"])


# --- Top Header Bar ---
header_frame = Frame(root, bg=CARD_BG, height=50)
header_frame.pack(fill=X, side=TOP)

Label(
    header_frame,
    text="Romaine Lettuce Console",
    font=("Verdana", 11, "bold"),
    bg=CARD_BG,
    fg=TEXT_HEADER,
    padx=14,
    pady=10
).pack(side=LEFT)

btn_power = Button(
    header_frame,
    text="POWER OFF",
    font=("Verdana", 8, "bold"),
    bg="#7A2828",
    fg=TEXT_HEADER,
    activebackground="#9E3333",
    activeforeground=TEXT_HEADER,
    bd=0,
    relief=FLAT,
    padx=9,
    pady=4,
    command=safe_shutdown
)
btn_power.pack(side=RIGHT, padx=(4, 14), pady=8)

btn_usb = Button(
    header_frame,
    text="EXPORT USB",
    font=("Verdana", 8, "bold"),
    bg="#2B5B84",
    fg=TEXT_HEADER,
    activebackground="#3773A6",
    activeforeground=TEXT_HEADER,
    bd=0,
    relief=FLAT,
    padx=9,
    pady=4,
    command=export_dataset_to_usb
)
btn_usb.pack(side=RIGHT, padx=4, pady=8)

btn_retrain = Button(
    header_frame,
    text="RETRAIN",
    font=("Verdana", 8, "bold"),
    bg="#5C3B73",
    fg=TEXT_HEADER,
    activebackground="#744B91",
    activeforeground=TEXT_HEADER,
    bd=0,
    relief=FLAT,
    padx=9,
    pady=4,
    command=start_retrain_pipeline
)
btn_retrain.pack(side=RIGHT, padx=4, pady=8)

storage_badge = Label(
    header_frame,
    text="FREE: -- GB",
    font=("Verdana", 8, "bold"),
    bg="#2C313A",
    fg=TEXT_PRIMARY,
    padx=7,
    pady=4
)
storage_badge.pack(side=RIGHT, padx=4)
update_storage_badge()

status_badge = Label(
    header_frame,
    text="INITIALIZING...",
    font=("Verdana", 8, "bold"),
    bg="#3E4451",
    fg=TEXT_PRIMARY,
    padx=7,
    pady=4
)
status_badge.pack(side=RIGHT, padx=4)
reload_tflite_interpreter()

# --- Main Layout Container ---
main_container = Frame(root, bg=BG_DARK)
main_container.pack(fill=BOTH, expand=True, padx=20, pady=15)

# --- Left Column: Specimen Preview Card ---
cam_card = Frame(main_container, bg=CARD_BG, highlightbackground=CARD_BORDER, highlightthickness=1)
cam_card.place(x=0, y=0, width=620, height=450)

viewport_header = Label(
    cam_card,
    text="SPECIMEN VIEWPORT (LIVE PI CAMERA)",
    font=("Verdana", 10, "bold"),
    bg=CARD_BG,
    fg=ACCENT_BLUE
)
viewport_header.pack(anchor=W, padx=15, pady=(10, 5))

camera_label = Label(cam_card, bg="#181A1F")
camera_label.pack(fill=BOTH, expand=True, padx=10, pady=(0, 10))

# --- Right Column: 3-Class Diagnostic Results Card ---
results_card = Frame(main_container, bg=CARD_BG, highlightbackground=CARD_BORDER, highlightthickness=1)
results_card.place(x=640, y=0, width=344, height=450)

Label(
    results_card,
    text="DIAGNOSTIC ANALYSIS",
    font=("Verdana", 10, "bold"),
    bg=CARD_BG,
    fg=ACCENT_BLUE
).pack(anchor=W, padx=15, pady=(10, 12))

Label(results_card, text="PRIMARY CLASSIFICATION", font=("Verdana", 8, "bold"), bg=CARD_BG, fg=TEXT_PRIMARY).pack(anchor=W, padx=15)
top_class_val = Label(results_card, text="Waiting for input...", font=("Verdana", 13, "bold"), bg=CARD_BG, fg=ACCENT_BLUE)
top_class_val.pack(anchor=W, padx=15, pady=(2, 15))

h_frame = Frame(results_card, bg=CARD_BG)
h_frame.pack(fill=X, padx=15, pady=6)
Label(h_frame, text="1. Healthy", font=("Verdana", 10), bg=CARD_BG, fg=TEXT_PRIMARY).pack(anchor=W)
h_val = Label(h_frame, text="0.0%", font=("Verdana", 16, "bold"), bg=CARD_BG, fg=ACCENT_GREEN)
h_val.pack(anchor=W)

bls_frame = Frame(results_card, bg=CARD_BG)
bls_frame.pack(fill=X, padx=15, pady=6)
Label(bls_frame, text="2. Black Leaf Spot", font=("Verdana", 10), bg=CARD_BG, fg=TEXT_PRIMARY).pack(anchor=W)
bls_val = Label(bls_frame, text="0.0%", font=("Verdana", 16, "bold"), bg=CARD_BG, fg=ACCENT_RED)
bls_val.pack(anchor=W)

lm_frame = Frame(results_card, bg=CARD_BG)
lm_frame.pack(fill=X, padx=15, pady=6)
Label(lm_frame, text="3. Leaf Miner", font=("Verdana", 10), bg=CARD_BG, fg=TEXT_PRIMARY).pack(anchor=W)
lm_val = Label(lm_frame, text="0.0%", font=("Verdana", 16, "bold"), bg=CARD_BG, fg=ACCENT_YELLOW)
lm_val.pack(anchor=W)

status_msg = Label(
    results_card,
    text="Place leaf on specimen stage and tap button.",
    font=("Verdana", 8, "italic"),
    bg=CARD_BG,
    fg=TEXT_PRIMARY,
    wraplength=310,
    justify=LEFT
)
status_msg.pack(anchor=W, padx=15, pady=(15, 0))

current_frame = None
static_image_loaded = False
camera_frozen = False


def display_frame(frame_rgb):
    img = Image.fromarray(frame_rgb)
    img_fitted = ImageOps.pad(img, (600, 400), method=Image.Resampling.LANCZOS, color="#181A1F")
    imgtk = ImageTk.PhotoImage(image=img_fitted)
    camera_label.imgtk = imgtk
    camera_label.configure(image=imgtk)


def update_camera_feed():
    global current_frame
    if not static_image_loaded and not camera_frozen:
        if camera_available and picam2 is not None:
            current_frame = picam2.capture_array()
        else:
            current_frame = np.zeros((400, 600, 3), dtype=np.uint8)
        display_frame(current_frame)
    camera_label.after(20, update_camera_feed)


def use_camera_capture():
    global static_image_loaded, camera_frozen
    if not camera_available:
        status_msg.config(text="Pi Camera not detected. Use LOAD IMAGE.", fg=ACCENT_YELLOW)
        return
    if static_image_loaded or camera_frozen:
        static_image_loaded = False
        camera_frozen = False
        btn_camera.config(text="CAPTURE CAM", bg="#3E4451")
        viewport_header.config(text="SPECIMEN VIEWPORT (LIVE PI CAMERA)")
        status_msg.config(text="Live camera stream active.", fg=ACCENT_BLUE)
    else:
        camera_frozen = True
        btn_camera.config(text="RESUME LIVE CAM", bg="#284B35")
        viewport_header.config(text="SPECIMEN VIEWPORT (CAPTURED SNAPSHOT)")
        status_msg.config(text="Snapshot captured. Ready to evaluate or save.", fg=ACCENT_GREEN)


def load_local_image():
    global static_image_loaded, camera_frozen, current_frame
    file_path = filedialog.askopenfilename(
        initialdir="/home/pi",
        title="Select a Leaf Image",
        filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff")]
    )
    if file_path:
        bgr = cv2.imread(file_path)
        if bgr is not None:
            static_image_loaded = True
            camera_frozen = False
            btn_camera.config(text="SWITCH TO CAM", bg="#3E4451")
            viewport_header.config(text="SPECIMEN VIEWPORT (LOCAL FILE)")
            current_frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            display_frame(current_frame)
            status_msg.config(text=f"Loaded: {os.path.basename(file_path)}", fg=ACCENT_BLUE)


def open_dataset_dialog():
    if current_frame is None or np.max(current_frame) == 0:
        status_msg.config(text="No valid specimen frame to save.", fg=ACCENT_RED)
        return

    free_mb = get_free_space_mb("/home/pi")
    if free_mb < MIN_FREE_MB:
        status_msg.config(
            text=f"Storage low ({free_mb:.0f} MB left). Tap EXPORT USB first.",
            fg=ACCENT_RED
        )
        return

    popup = Toplevel(root)
    popup.title("Save Specimen to Dataset")
    popup.configure(bg=CARD_BG)
    popup.geometry("420x260")
    popup.transient(root)
    popup.grab_set()

    Label(
        popup,
        text="SELECT ACTUAL SPECIMEN CLASS:",
        font=("Verdana", 10, "bold"),
        bg=CARD_BG,
        fg=TEXT_HEADER
    ).pack(pady=(16, 12))

    def save_to_class(folder_name, label_text):
        if get_free_space_mb("/home/pi") < MIN_FREE_MB:
            status_msg.config(text="Storage full (<600 MB free). Export via USB first.", fg=ACCENT_RED)
            popup.destroy()
            return

        cropped_rgb = raw_crop_and_resize_rgb(current_frame, target_size=(224, 224))
        bgr_save = cv2.cvtColor(cropped_rgb, cv2.COLOR_RGB2BGR)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        class_dir = os.path.join(DATASET_DIR, folder_name)
        out_path = os.path.join(class_dir, f"{folder_name}_{ts}.png")

        if not cv2.imwrite(out_path, bgr_save):
            status_msg.config(text="Write error: Check SD card storage.", fg=ACCENT_RED)
            popup.destroy()
            return

        update_storage_badge()
        total = sum(
            1 for f in os.listdir(class_dir)
            if os.path.isfile(os.path.join(class_dir, f)) and f.lower().endswith(VALID_IMAGE_EXTS)
        )
        status_msg.config(
            text=f"Saved to {label_text} dataset (Total: {total} images).",
            fg=ACCENT_GREEN
        )
        popup.destroy()

    buttons = [
        ("SAVE AS HEALTHY", "Healthy", "#284B35", ACCENT_GREEN),
        ("SAVE AS BLACK LEAF SPOT", "Black_Leaf_Spot", "#4B2828", ACCENT_RED),
        ("SAVE AS LEAF MINER", "Leaf_Miner", "#4B3828", ACCENT_YELLOW),
    ]
    for btn_text, folder, bg_col, fg_col in buttons:
        Button(
            popup,
            text=btn_text,
            font=("Verdana", 10, "bold"),
            bg=bg_col,
            fg=fg_col,
            activebackground=bg_col,
            bd=0,
            height=2,
            command=lambda f=folder, l=btn_text.replace("SAVE AS ", ""): save_to_class(f, l)
        ).pack(fill=X, padx=28, pady=4)


def run_diagnosis():
    global current_frame
    if is_retraining:
        status_msg.config(text="Wait for model retraining to complete.", fg=ACCENT_PURPLE)
        return

    if current_frame is None:
        status_msg.config(text="Error: No image frame detected.", fg=ACCENT_RED)
        return

    if interpreter is None:
        status_msg.config(text="Error: Model not loaded.", fg=ACCENT_RED)
        return

    try:
        status_msg.config(text="Running DenseNet-201 inference...", fg=ACCENT_BLUE)
        root.update_idletasks()

        cropped_rgb, img_batch = center_crop_and_resize_rgb(current_frame, target_size=(224, 224))
        if get_free_space_mb("/home/pi") >= MIN_FREE_MB:
            os.makedirs("/home/pi/examine", exist_ok=True)
            cv2.imwrite("/home/pi/examine/lettuce.png", cv2.cvtColor(cropped_rgb, cv2.COLOR_RGB2BGR))

        interpreter.set_tensor(input_details[0]["index"], img_batch)
        interpreter.invoke()
        predictions = interpreter.get_tensor(output_details[0]["index"])[0]

        if len(predictions) != len(class_names):
            status_msg.config(text="Error: Model output mismatch.", fg=ACCENT_RED)
            return

        scores = {normalize_key(name): float(prob) * 100 for name, prob in zip(class_names, predictions)}
        best_idx = int(np.argmax(predictions))
        top_key = normalize_key(class_names[best_idx])
        top_conf = float(predictions[best_idx]) * 100

        display_names = {
            "healthy": ("Healthy", ACCENT_GREEN),
            "black_leaf_spot": ("Black Leaf Spot", ACCENT_RED),
            "leaf_miner": ("Leaf Miner", ACCENT_YELLOW)
        }
        clean_name, color = display_names.get(top_key, (top_key, ACCENT_BLUE))
        top_class_val.config(text=f"{clean_name} ({top_conf:.1f}%)", fg=color)

        h_val.config(text=f"{scores.get('healthy', 0.0):.1f}%")
        bls_val.config(text=f"{scores.get('black_leaf_spot', 0.0):.1f}%")
        lm_val.config(text=f"{scores.get('leaf_miner', 0.0):.1f}%")

        status_msg.config(text="Evaluation complete (stem-calibrated 224x224 RGB).", fg=ACCENT_GREEN)

    except Exception as err:
        print(f"Error: {err}")
        status_msg.config(text=f"Error: {err}", fg=ACCENT_RED)


# --- Bottom 4-Button Action Bar ---
btn_camera = Button(
    main_container,
    text="CAPTURE CAM",
    font=("Verdana", 9, "bold"),
    bg="#3E4451",
    fg=TEXT_HEADER,
    activebackground="#4B5363",
    activeforeground=TEXT_HEADER,
    bd=0,
    relief=FLAT,
    command=use_camera_capture
)
btn_camera.place(x=0, y=465, width=175, height=50)

btn_load = Button(
    main_container,
    text="LOAD IMAGE",
    font=("Verdana", 9, "bold"),
    bg="#3E4451",
    fg=TEXT_HEADER,
    activebackground="#4B5363",
    activeforeground=TEXT_HEADER,
    bd=0,
    relief=FLAT,
    command=load_local_image
)
btn_load.place(x=185, y=465, width=165, height=50)

btn_save_ds = Button(
    main_container,
    text="SAVE TO DATASET",
    font=("Verdana", 9, "bold"),
    bg="#284B35",
    fg=ACCENT_GREEN,
    activebackground="#346145",
    activeforeground=TEXT_HEADER,
    bd=0,
    relief=FLAT,
    command=open_dataset_dialog
)
btn_save_ds.place(x=360, y=465, width=195, height=50)

btn_capture = Button(
    main_container,
    text="RUN DIAGNOSTIC EVALUATION",
    font=("Verdana", 11, "bold"),
    bg=ACCENT_BLUE,
    fg="#1E222A",
    activebackground="#4FA6ED",
    activeforeground="#1E222A",
    bd=0,
    relief=FLAT,
    command=run_diagnosis
)
btn_capture.place(x=565, y=465, width=419, height=50)


def exit_app():
    try:
        if picam2 is not None:
            picam2.stop()
    except Exception:
        pass
    root.destroy()


root.bind("<Escape>", lambda e: root.attributes("-fullscreen", False))
root.bind("q", lambda e: exit_app())

update_camera_feed()
root.mainloop()