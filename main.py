#!/usr/bin/python
from tkinter import *
from PIL import ImageTk, Image
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
import numpy as np
import cv2
import os

# Initialize Root Window for 1024x600 Display Configuration
root = Tk()
root.wm_title("Lactuca sativa Diagnostic Interface")
root.configure(bg="#2E3440") # Clean modern dark background for higher contrast
root.geometry("1024x600")
root.attributes("-fullscreen", True)

# Camera Feed Geometry Configuration (Standard 4:3 Aspect Ratio)
# Placed on the left side of the screen with a slight margin
label_2 = Label(root, height=440, width=600, bg="#4C566A", bd=2, relief="solid")
label_2.place(x=20, y=20)  

# Fixed Text Output Label: Expanded character dimensions to prevent row clipping (\n)
labeltext = Label(
    root, 
    height=6, 
    width=20, 
    font="Verdana 18 bold", 
    bg="#3B4252", 
    fg="#ECEFF4", 
    bd=4, 
    relief="solid", 
    justify=LEFT, 
    anchor=W, 
    padx=15
)
labeltext.place(x=650, y=20)
labeltext["text"] = "BLS: 0.00%\nHEALTHY: 0.00%\nLEAF MINER: 0.00%"

# Hardware Initialization
cap = cv2.VideoCapture(0)
dir_path = r'.\examine'
if not os.path.exists(dir_path):
    os.makedirs(dir_path)

# Verify and Load Deep Learning Weights Stack
if os.path.exists('leafmodel.keras'):
    model = load_model('leafmodel.keras')
    print('Model loaded successfully.')
else:
    print('Error: leafmodel.keras not found!')
    labeltext["text"] = "ERROR:\nModel File\nNot Found!"

def show_frames():
    global test
    ret, frame = cap.read()
    if ret:
        # Orient and format frame array configurations
        cv2image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Resize frame dynamically to match our UI window limits cleanly
        cv2image_resized = cv2.resize(cv2image, (600, 440))
        img = Image.fromarray(cv2image_resized)
        imgtk = ImageTk.PhotoImage(image=img)
        
        test = cv2image # Keep raw captured data line for high-res save file extraction
        label_2.imgtk = imgtk
        label_2.configure(image=imgtk)
        
    # Standard refresh rate optimized for smooth touch panel rendering
    label_2.after(15, show_frames)
        
def changebutton():
    global test
    try:
        # Process and preserve target specimen image vector
        target_file = os.path.join(dir_path, "lettuce.png")
        # Save raw frame array using RGB to BGR conversion shift
        cv2.imwrite(target_file, cv2.cvtColor(test, cv2.COLOR_RGB2BGR))
        print("Evaluating leaf specimen...")
        
        # Preprocessing matching the input structure rules of the paper pipeline
        img = image.load_img(target_file, target_size=(100, 100))
        X = image.img_to_array(img)
        X = np.expand_dims(X, axis=0)
        images = np.vstack([X])
        
        # Execute forward inference pass
        val = model.predict(images)
        
        # Map outputs to matching Keras categorical alphabetical indexes:
        # Index 0: Bacterial Leaf Spot (BLS)
        # Index 1: Healthy Variety (H)
        # Index 2: Leaf Miner (LM)
        bls_prob = val[0][0] * 100
        h_prob   = val[0][1] * 100
        lm_prob  = val[0][2] * 100
        
        # Update output panel view details strings cleanly
        labeltext["text"] = f"BLS: {bls_prob:.2f}%\nHEALTHY: {h_prob:.2f}%\nLEAF MINER: {lm_prob:.2f}%"
        
    except Exception as e:
        print(f"Inference Error: {e}")
        labeltext["text"] = "Error during\nclassification\nroutine."

# UI Exit Subroutines
def end_fullscreen(event):
    root.attributes("-fullscreen", False)

def end_program(event):
    cap.release()
    root.destroy()
    exit()

# Large, high-visibility touchscreen target Capture Button at the bottom layout sector
bcapture = Button(
    root, 
    text="RUN SYSTEM DIAGNOSTIC", 
    font="Verdana 22 bold", 
    width=32, 
    height=2,
    bg="#88C0D0", 
    fg="#2E3440", 
    bd=4, 
    activebackground="#81A1C1", 
    command=changebutton
)
bcapture.place(x=20, y=485)

# Trigger video loops and window initialization pipelines
show_frames()
root.bind("<Escape>", end_fullscreen)
root.bind("q", end_program)
root.mainloop()