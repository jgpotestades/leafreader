#!/usr/bin/python
from tkinter import * # imports the Tkinter lib
from PIL import ImageTk, Image
import cv2

root = Tk() # create the root object
#root.wm_title("Hello World")# sets title of the window
root.configure(bg="#4BE9690")# change the background color
root.attributes("-fullscreen", True)# set to fullscreen
cap = cv2.VideoCapture(0)

label_2 = Label(root, height=480, width=638)
label_2.place(x=200, y=20)

def show_frames():
    global test

    # Get the latest frame and convert into image
    cv2image = cv2.cvtColor(cap.read()[1], cv2.COLOR_BGR2RGB)
    img = Image.fromarray(cv2image)
    # Convert image to PhotoImage
    imgtk = ImageTk.PhotoImage(image=img)
    test = cv2image
    label_2.imgtk = imgtk
    label_2.configure(image=imgtk)
    # Repeat after an interval to capture continuously
    label_2.after(1, show_frames)
    #label_2.place_forget()

def changebutton():
    cv2.imwrite("testimg.png", test)

# we can exit when we press the escape key
def end_fullscreen(event):
    root.attributes("-fullscreen", False)

bcapture = Button(root, text="CAPTURE", font="Verdana 30 bold", width=22, height=1,
                  bg="skyblue", bd=5, command=changebutton)
bcapture.place(x=195, y=525)

show_frames()
root.bind("<Escape>", end_fullscreen)
root.mainloop()