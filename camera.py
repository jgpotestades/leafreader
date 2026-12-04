#import required libraries
from tkinter import *
from PIL import Image, ImageTk
import cv2
from picamera2 import Picamera2

picam=Picamera2()
picam.start()

#Create an instance of TKinter Window or frame
win = Tk()

# Set the size of the window
win.geometry("700x350")

#Create a Label to capture the Video frames
label = Label(win)
label.grid (row=0,column=0)


cap = picam.capture_array()

def hide():
    label_2.pack_forget()

#Define function to show frame

def show_frames():
    #Get the latest frames and convert into Image
    #image = picam.capture_array()

    cvimage = cv2.cvtColor(cap,cv2.COLOR_BGR2RGB)
    img = Image.fromarray(cv2image)

    #Convert image to Photoimage
    imgtk = ImageTk.PhotoImage(image = img)
    label.imgtk = imgtk
    label.configure(image=imgtk)

    #Repeat after an interval to capture continiously
    label.after(20, show_frames)

show_frames()
win.mainloop()
