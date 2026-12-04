#!/usr/bin/python
from tkinter import * # imports the Tkinter lib
from PIL import ImageTk, Image
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.preprocessing import image
from tensorflow.keras.optimizers import RMSprop
from tensorflow.keras.models import Model, load_model
import matplotlib.pyplot as plt
import tensorflow as tf
import numpy as np
import cv2
import os
from picamera2 import Picamera2

picam2 = Picamera2()
picam2.start()

root = Tk() # create the root object
#root.wm_title("Hello World")# sets title of the window
root.configure(bg="#4BE9690")# change the background color
root.attributes("-fullscreen", True)# set to fullscreen

label_2 = Label(root, height=465, width=620)
label_2.place(x=20, y=10)
labeltext = Label(root, height=3, width=15, font="Verdana 25 bold", bg="skyblue", bd=5)
labeltext.place(x=650, y=10)

if os.path.exists('leafreader.keras'):
    model = load_model('leafreader.keras')
    print('Model loaded successfully!')
else:
    print('Error: Model not found! Train a model first.')

dir_path = './'

def show_frames():
    global test
    cap = picam2.capture_array()
    # Get the latest frame and convert into image
    cv2image = cv2.cvtColor(cap, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(cv2image)
    # Convert image to PhotoImage
    imgtk = ImageTk.PhotoImage(image=img)

    test = cv2image
    img = img.resize((100, 100))
    X = np.array(img)
    X = np.expand_dims(X, axis=0)
    images = np.vstack([X])
    val = model.predict(X)
    print(val[0]*100)
    labeltext["text"] = f"B: {val[0][0]*100:.2f}%\nH: {val[0][1]*100:.2f}%\nLM: {val[0][2]*100:.2f}%"

    label_2.imgtk = imgtk
    label_2.configure(image=imgtk)
    # Repeat after an interval to capture continuously
    label_2.after(1, show_frames)
    #label_2.place_forget()

def changebutton():
    cv2.imwrite("testingtesting.png", test)
    print("evaluating")
    # for i in os.listdir(dir_path):# load images from testing folder
    #     img=image.load_img(dir_path+'/'+i, target_size=(100, 100))
    #     print(i)
    #     plt.imshow(img)
    #     plt.show()
    #     X=image.img_to_array(img)
    #     X=np.expand_dims(X, axis=0)
    #     images=np.vstack([X])
    #     val=model.predict(images)
    #     print(val)

    img = image.load_img(dir_path+'/'+'lettuce.png', target_size=(100, 100))
    X = image.img_to_array(img)
    X = np.expand_dims(X, axis=0)
    images = np.vstack([X])
    val = model.predict(images)
    print(val[0]*100)
    labeltext["text"] = f"B: {val[0][0]*100:.2f}%\nH: {val[0][1]*100:.2f}%\nLM: {val[0][2]*100:.2f}%"

# we can exit when we press the escape key
def end_fullscreen(event):
    root.attributes("-fullscreen", False)

def end_program(event):
    root.destroy()
    picam2.stop()
    exit()

bcapture = Button(root, text="CAPTURE", font="Verdana 20 bold", width=22, height=1,
                  bg="skyblue", bd=5, command=changebutton)
bcapture.place(x=190, y=500)

show_frames()
root.bind("<Escape>", end_fullscreen)
root.bind("q", end_program)
root.mainloop()