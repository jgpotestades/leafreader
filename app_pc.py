import os
import json
import shutil
from datetime import datetime
import cv2
import numpy as np
import tensorflow as tf
from tkinter import *
from tkinter import filedialog, messagebox
from PIL import ImageTk, Image, ImageOps
from stem_filter import center_crop_and_resize_rgb

DEFAULT_CLASSES = ["Black_Leaf_Spot", "Healthy", "Leaf_Miner"]
DATASET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset_3class")
VALID_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
MIN_FREE_MB = 500.0

for cls in DEFAULT_CLASSES:
    os.makedirs(os.path.join(DATASET_DIR, cls), exist_ok=True)


def normalize_key(name: str) -> str:
    """Standardizes 'Leaf_Miner' and 'Leaf Miner' into 'leaf_miner'."""
    return name.strip().lower().replace(" ", "_")


def load_class_names(json_path="class_names.json"):
    if os.path.exists(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return DEFAULT_CLASSES


def get_free_space_mb(path=DATASET_DIR) -> float:
    return shutil.disk_usage(path).free / (1024 * 1024)

"""
def center_crop_and_resize_rgb(frame_array, target_size=(224, 224)):
    \"\"\"
    Center-crops a true-RGB frame to a 1:1 square so thin Leaf Miner trails
    are not squashed, then resizes to 224x224 (0-255 float32, matching
    densenet.preprocess_input baked inside leafreader.keras).
    \"\"\"
    if frame_array is None:
        raise ValueError("Invalid frame array")
    h, w, _ = frame_array.shape
    side = min(h, w)
    y0 = (h - side) // 2
    x0 = (w - side) // 2
    cropped = frame_array[y0:y0 + side, x0:x0 + side]

    img = Image.fromarray(cropped)
    img = img.resize(target_size, Image.Resampling.LANCZOS)
    img_array = np.array(img, dtype=np.float32)
    img_batch = np.expand_dims(img_array, axis=0)
    return np.array(img, dtype=np.uint8), img_batch
"""



def parse_3class_predictions(predictions, class_names):
    """Maps raw softmax output into normalized keys for the 3 target classes."""
    if len(predictions) != len(class_names):
        raise ValueError("Prediction length does not match 3 classes")
    results = {normalize_key(name): float(prob) * 100 for name, prob in zip(class_names, predictions)}
    best_idx = int(np.argmax(predictions))
    return normalize_key(class_names[best_idx]), float(predictions[best_idx]) * 100, results


class ModernDiagnosticApp:
    def __init__(self, root, model_path="leafreader.keras"):
        self.root = root
        self.root.wm_title("Detection of Pest and Diseases in Romaine Lactuca Sativa Using DCNN")
        self.root.geometry("1024x600")
        self.root.configure(bg="#1E222A")

        self.BG_DARK = "#1E222A"
        self.CARD_BG = "#282C34"
        self.CARD_BORDER = "#3E4451"
        self.TEXT_PRIMARY = "#ABB2BF"
        self.TEXT_HEADER = "#FFFFFF"
        self.ACCENT_BLUE = "#61AFEF"
        self.ACCENT_GREEN = "#98C379"
        self.ACCENT_RED = "#E06C75"
        self.ACCENT_YELLOW = "#E5C07B"

        self.class_names = load_class_names()

        # --- Top Header Bar ---
        self.header_frame = Frame(root, bg=self.CARD_BG, height=50)
        self.header_frame.pack(fill=X, side=TOP)

        Label(
            self.header_frame,
            text="🌿 Romaine Lettuce Diagnostic Console (DenseNet-201)",
            font=("Segoe UI", 12, "bold"),
            bg=self.CARD_BG,
            fg=self.TEXT_HEADER,
            padx=20,
            pady=10
        ).pack(side=LEFT)

        self.btn_export = Button(
            self.header_frame,
            text="EXPORT DATASET",
            font=("Segoe UI", 8, "bold"),
            bg="#2B5B84",
            fg=self.TEXT_HEADER,
            activebackground="#3773A6",
            activeforeground=self.TEXT_HEADER,
            bd=0,
            relief=FLAT,
            padx=10,
            pady=4,
            cursor="hand2",
            command=self.export_dataset
        )
        self.btn_export.pack(side=RIGHT, padx=(6, 20), pady=8)

        self.storage_badge = Label(
            self.header_frame,
            text="FREE: -- GB",
            font=("Segoe UI", 8, "bold"),
            bg="#2C313A",
            fg=self.TEXT_PRIMARY,
            padx=8,
            pady=4
        )
        self.storage_badge.pack(side=RIGHT, padx=4)
        self.update_storage_badge()

        self.status_badge = Label(
            self.header_frame,
            text="INITIALIZING...",
            font=("Segoe UI", 8, "bold"),
            bg="#3E4451",
            fg=self.TEXT_PRIMARY,
            padx=10,
            pady=4
        )
        self.status_badge.pack(side=RIGHT, padx=4)

        # --- Main Layout Container ---
        self.main_container = Frame(root, bg=self.BG_DARK)
        self.main_container.pack(fill=BOTH, expand=True, padx=20, pady=15)

        # --- Left Column: Specimen Preview Card ---
        self.cam_card = Frame(
            self.main_container, bg=self.CARD_BG,
            highlightbackground=self.CARD_BORDER, highlightthickness=1
        )
        self.cam_card.place(x=0, y=0, width=620, height=450)

        self.viewport_header = Label(
            self.cam_card,
            text="SPECIMEN VIEWPORT (LIVE CAMERA MODE)",
            font=("Segoe UI", 10, "bold"),
            bg=self.CARD_BG,
            fg=self.ACCENT_BLUE
        )
        self.viewport_header.pack(anchor=W, padx=15, pady=(10, 5))

        self.camera_label = Label(self.cam_card, bg="#181A1F")
        self.camera_label.pack(fill=BOTH, expand=True, padx=10, pady=(0, 10))

        # --- Right Column: 3-Class Diagnostic Results Card ---
        self.results_card = Frame(
            self.main_container, bg=self.CARD_BG,
            highlightbackground=self.CARD_BORDER, highlightthickness=1
        )
        self.results_card.place(x=640, y=0, width=344, height=450)

        Label(
            self.results_card,
            text="DIAGNOSTIC ANALYSIS",
            font=("Segoe UI", 10, "bold"),
            bg=self.CARD_BG,
            fg=self.ACCENT_BLUE
        ).pack(anchor=W, padx=15, pady=(10, 12))

        Label(
            self.results_card, text="PRIMARY CLASSIFICATION",
            font=("Segoe UI", 8, "bold"), bg=self.CARD_BG, fg=self.TEXT_PRIMARY
        ).pack(anchor=W, padx=15)

        self.top_class_val = Label(
            self.results_card, text="Waiting for input...",
            font=("Segoe UI", 14, "bold"), bg=self.CARD_BG, fg=self.ACCENT_BLUE
        )
        self.top_class_val.pack(anchor=W, padx=15, pady=(2, 15))

        # Metric 1: Healthy
        self.h_frame = Frame(self.results_card, bg=self.CARD_BG)
        self.h_frame.pack(fill=X, padx=15, pady=6)
        Label(self.h_frame, text="1. Healthy", font=("Segoe UI", 10), bg=self.CARD_BG, fg=self.TEXT_PRIMARY).pack(anchor=W)
        self.h_val = Label(self.h_frame, text="0.0%", font=("Segoe UI", 18, "bold"), bg=self.CARD_BG, fg=self.ACCENT_GREEN)
        self.h_val.pack(anchor=W)

        # Metric 2: Black Leaf Spot
        self.bls_frame = Frame(self.results_card, bg=self.CARD_BG)
        self.bls_frame.pack(fill=X, padx=15, pady=6)
        Label(self.bls_frame, text="2. Black Leaf Spot", font=("Segoe UI", 10), bg=self.CARD_BG, fg=self.TEXT_PRIMARY).pack(anchor=W)
        self.bls_val = Label(self.bls_frame, text="0.0%", font=("Segoe UI", 18, "bold"), bg=self.CARD_BG, fg=self.ACCENT_RED)
        self.bls_val.pack(anchor=W)

        # Metric 3: Leaf Miner
        self.lm_frame = Frame(self.results_card, bg=self.CARD_BG)
        self.lm_frame.pack(fill=X, padx=15, pady=6)
        Label(self.lm_frame, text="3. Leaf Miner", font=("Segoe UI", 10), bg=self.CARD_BG, fg=self.TEXT_PRIMARY).pack(anchor=W)
        self.lm_val = Label(self.lm_frame, text="0.0%", font=("Segoe UI", 18, "bold"), bg=self.CARD_BG, fg=self.ACCENT_YELLOW)
        self.lm_val.pack(anchor=W)

        self.status_msg = Label(
            self.results_card,
            text="Ready to evaluate specimen.",
            font=("Segoe UI", 9, "italic"),
            bg=self.CARD_BG,
            fg=self.TEXT_PRIMARY,
            wraplength=310,
            justify=LEFT
        )
        self.status_msg.pack(anchor=W, padx=15, pady=(15, 0))

        # --- Bottom Action Buttons (4-Button Layout with Dataset Capture) ---
        self.btn_camera = Button(
            self.main_container,
            text="📷  CAPTURE CAM",
            font=("Segoe UI", 9, "bold"),
            bg="#3E4451",
            fg=self.TEXT_HEADER,
            activebackground="#4B5363",
            activeforeground=self.TEXT_HEADER,
            bd=0,
            relief=FLAT,
            cursor="hand2",
            command=self.use_camera_capture
        )
        self.btn_camera.place(x=0, y=465, width=175, height=50)

        self.btn_load = Button(
            self.main_container,
            text="📂  LOAD IMAGE",
            font=("Segoe UI", 9, "bold"),
            bg="#3E4451",
            fg=self.TEXT_HEADER,
            activebackground="#4B5363",
            activeforeground=self.TEXT_HEADER,
            bd=0,
            relief=FLAT,
            cursor="hand2",
            command=self.load_dataset_image
        )
        self.btn_load.place(x=185, y=465, width=165, height=50)

        self.btn_save_ds = Button(
            self.main_container,
            text="💾  SAVE TO DATASET",
            font=("Segoe UI", 9, "bold"),
            bg="#284B35",
            fg=self.ACCENT_GREEN,
            activebackground="#346145",
            activeforeground=self.TEXT_HEADER,
            bd=0,
            relief=FLAT,
            cursor="hand2",
            command=self.open_dataset_dialog
        )
        self.btn_save_ds.place(x=360, y=465, width=195, height=50)

        self.btn_capture = Button(
            self.main_container,
            text="⚡  RUN DIAGNOSTIC EVALUATION",
            font=("Segoe UI", 11, "bold"),
            bg=self.ACCENT_BLUE,
            fg="#1E222A",
            activebackground="#4FA6ED",
            activeforeground="#1E222A",
            bd=0,
            relief=FLAT,
            cursor="hand2",
            command=self.run_diagnosis
        )
        self.btn_capture.place(x=565, y=465, width=419, height=50)

        # Load Trained Model (no fake fallback predictions)
        self.model = None
        if os.path.exists(model_path):
            try:
                self.model = tf.keras.models.load_model(model_path)
                self.status_badge.config(text="ONLINE / DENSENET-201 LOADED", bg="#284B35", fg=self.ACCENT_GREEN)
            except Exception:
                self.status_badge.config(text="ERROR LOADING MODEL", bg="#4B2828", fg=self.ACCENT_RED)
        else:
            self.status_badge.config(text="MODEL FILE NOT FOUND", bg="#4B2828", fg=self.ACCENT_RED)

        self.cap = cv2.VideoCapture(0)
        self.current_frame = None
        self.static_image_loaded = False
        self.camera_frozen = False

        self.root.bind("q", lambda e: self.close())
        self.update_feed()

    def update_storage_badge(self):
        free_mb = get_free_space_mb(DATASET_DIR)
        free_gb = free_mb / 1024.0
        if free_mb < MIN_FREE_MB:
            self.storage_badge.config(text=f"LOW: {free_mb:.0f} MB", bg="#4B2828", fg=self.ACCENT_RED)
        else:
            self.storage_badge.config(text=f"FREE: {free_gb:.1f} GB", bg="#2C313A", fg=self.TEXT_PRIMARY)

    def export_dataset(self):
        total_files = sum(
            1 for cls in DEFAULT_CLASSES
            if os.path.isdir(os.path.join(DATASET_DIR, cls))
            for f in os.listdir(os.path.join(DATASET_DIR, cls))
            if os.path.isfile(os.path.join(DATASET_DIR, cls, f)) and f.lower().endswith(VALID_IMAGE_EXTS)
        )
        if total_files == 0:
            messagebox.showinfo("Dataset Empty", "No images found in dataset_3class to export.")
            return

        target_parent = filedialog.askdirectory(title="Select Destination Folder / USB Drive for Dataset Export")
        if not target_parent:
            return

        try:
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            dest_dir = os.path.join(target_parent, f"LeafReader_Dataset_{ts}")
            shutil.copytree(DATASET_DIR, dest_dir)
            self.status_msg.config(
                text=f"Exported {total_files} images to {os.path.basename(dest_dir)}.",
                fg=self.ACCENT_GREEN
            )
            messagebox.showinfo("Export Complete", f"Copied {total_files} dataset images to:\n{dest_dir}")
        except Exception as e:
            messagebox.showerror("Export Error", f"Failed to export dataset:\n{e}")

    def display_frame(self, frame_rgb):
        img = Image.fromarray(frame_rgb)
        img_fitted = ImageOps.pad(img, (600, 400), method=Image.Resampling.LANCZOS, color="#181A1F")
        imgtk = ImageTk.PhotoImage(image=img_fitted)
        self.camera_label.imgtk = imgtk
        self.camera_label.configure(image=imgtk)

    def update_feed(self):
        if not self.static_image_loaded and not self.camera_frozen:
            ret, frame = self.cap.read()
            if ret:
                self.current_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            else:
                self.current_frame = np.zeros((400, 600, 3), dtype=np.uint8)
            self.display_frame(self.current_frame)
        self.camera_label.after(30, self.update_feed)

    def use_camera_capture(self):
        """Toggles between live camera preview and capturing a still snapshot."""
        if self.static_image_loaded or self.camera_frozen:
            self.static_image_loaded = False
            self.camera_frozen = False
            self.btn_camera.config(text="📷  CAPTURE CAM", bg="#3E4451")
            self.viewport_header.config(text="SPECIMEN VIEWPORT (LIVE CAMERA STREAM)")
            self.status_msg.config(text="Live camera stream active.", fg=self.ACCENT_BLUE)
        else:
            if not self.cap.isOpened():
                self.status_msg.config(text="No PC webcam detected. Use Load Image.", fg=self.ACCENT_YELLOW)
                return
            self.camera_frozen = True
            self.btn_camera.config(text="🔄  RESUME LIVE CAM", bg="#284B35")
            self.viewport_header.config(text="SPECIMEN VIEWPORT (CAPTURED SNAPSHOT)")
            self.status_msg.config(text="Camera snapshot captured. Ready to evaluate or save.", fg=self.ACCENT_GREEN)

    def load_dataset_image(self):
        initial_dir = DATASET_DIR if os.path.exists(DATASET_DIR) else os.getcwd()

        file_path = filedialog.askopenfilename(
            initialdir=initial_dir,
            title="Select a Lettuce Dataset Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff")]
        )
        if file_path:
            bgr = cv2.imread(file_path)
            if bgr is not None:
                self.static_image_loaded = True
                self.camera_frozen = False
                self.btn_camera.config(text="📷  SWITCH TO CAM", bg="#3E4451")
                self.viewport_header.config(text="SPECIMEN VIEWPORT (DATASET FILE)")
                self.current_frame = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                self.display_frame(self.current_frame)
                actual_folder = os.path.basename(os.path.dirname(file_path))
                self.status_msg.config(text=f"Ground Truth Folder: {actual_folder}", fg=self.ACCENT_BLUE)

    def open_dataset_dialog(self):
        """Saves the current calibrated 224x224 specimen image with low-storage guard."""
        if self.current_frame is None or np.max(self.current_frame) == 0:
            self.status_msg.config(text="No valid specimen image to save.", fg=self.ACCENT_RED)
            return

        free_mb = get_free_space_mb(DATASET_DIR)
        if free_mb < MIN_FREE_MB:
            self.status_msg.config(
                text=f"Storage low ({free_mb:.0f} MB left). Export dataset first.",
                fg=self.ACCENT_RED
            )
            return

        popup = Toplevel(self.root)
        popup.title("Save Specimen to Training Dataset")
        popup.configure(bg=self.CARD_BG)
        popup.geometry("400x250")
        popup.transient(self.root)
        popup.grab_set()

        Label(
            popup, text="SELECT ACTUAL SPECIMEN CLASS:",
            font=("Segoe UI", 10, "bold"), bg=self.CARD_BG, fg=self.TEXT_HEADER
        ).pack(pady=(16, 12))

        def save_to_class(folder_name, label_text):
            if get_free_space_mb(DATASET_DIR) < MIN_FREE_MB:
                self.status_msg.config(text="Storage full (<500 MB free).", fg=self.ACCENT_RED)
                popup.destroy()
                return

            cropped_rgb, _ = center_crop_and_resize_rgb(self.current_frame, target_size=(224, 224))
            bgr_save = cv2.cvtColor(cropped_rgb, cv2.COLOR_RGB2BGR)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            class_dir = os.path.join(DATASET_DIR, folder_name)
            out_path = os.path.join(class_dir, f"{folder_name}_{ts}.png")

            if not cv2.imwrite(out_path, bgr_save):
                self.status_msg.config(text="Write error: Check disk space.", fg=self.ACCENT_RED)
                popup.destroy()
                return

            self.update_storage_badge()
            total = sum(
                1 for f in os.listdir(class_dir)
                if os.path.isfile(os.path.join(class_dir, f)) and f.lower().endswith(VALID_IMAGE_EXTS)
            )
            self.status_msg.config(
                text=f"Saved to {label_text} dataset (Total: {total} images).",
                fg=self.ACCENT_GREEN
            )
            popup.destroy()

        buttons = [
            ("SAVE AS HEALTHY", "Healthy", "#284B35", self.ACCENT_GREEN),
            ("SAVE AS BLACK LEAF SPOT", "Black_Leaf_Spot", "#4B2828", self.ACCENT_RED),
            ("SAVE AS LEAF MINER", "Leaf_Miner", "#4B3828", self.ACCENT_YELLOW),
        ]
        for btn_text, folder, bg_col, fg_col in buttons:
            Button(
                popup, text=btn_text, font=("Segoe UI", 10, "bold"),
                bg=bg_col, fg=fg_col, activebackground=bg_col, bd=0, height=2, cursor="hand2",
                command=lambda f=folder, l=btn_text.replace("SAVE AS ", ""): save_to_class(f, l)
            ).pack(fill=X, padx=28, pady=4)

    def run_diagnosis(self):
        if self.current_frame is None:
            return

        if self.model is None or self.model.output_shape[-1] != len(self.class_names):
            self.top_class_val.config(text="MODEL NOT LOADED", fg=self.ACCENT_RED)
            self.status_msg.config(
                text="Inference blocked: leafreader.keras missing or class count mismatch.",
                fg=self.ACCENT_RED
            )
            return

        try:
            self.status_msg.config(text="Running DenseNet-201 inference...", fg=self.ACCENT_BLUE)
            self.root.update_idletasks()

            _, img_batch = center_crop_and_resize_rgb(self.current_frame, target_size=(224, 224))
            raw_preds = self.model.predict(img_batch, verbose=0)[0]

            top_key, top_conf, scores = parse_3class_predictions(raw_preds, self.class_names)

            display_names = {
                "healthy": ("Healthy", self.ACCENT_GREEN),
                "black_leaf_spot": ("Black Leaf Spot", self.ACCENT_RED),
                "leaf_miner": ("Leaf Miner", self.ACCENT_YELLOW)
            }
            clean_name, color = display_names.get(top_key, (top_key, self.ACCENT_BLUE))
            self.top_class_val.config(text=f"{clean_name} ({top_conf:.1f}%)", fg=color)

            self.h_val.config(text=f"{scores.get('healthy', 0.0):.1f}%")
            self.bls_val.config(text=f"{scores.get('black_leaf_spot', 0.0):.1f}%")
            self.lm_val.config(text=f"{scores.get('leaf_miner', 0.0):.1f}%")

            self.status_msg.config(text="Evaluation complete (center-cropped 224x224 RGB).", fg=self.ACCENT_GREEN)

        except Exception as e:
            self.status_msg.config(text=f"Error: {e}", fg=self.ACCENT_RED)

    def close(self):
        if self.cap.isOpened():
            self.cap.release()
        self.root.destroy()


if __name__ == "__main__":
    root = Tk()
    app = ModernDiagnosticApp(root)
    root.mainloop()