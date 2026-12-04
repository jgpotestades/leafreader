from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.preprocessing import image
from tensorflow.keras.optimizers import RMSprop
from tensorflow.keras.models import Model, load_model
import matplotlib.pyplot as plt
import tensorflow as tf
import numpy as np
import cv2
import os

if os.path.exists('leafreader.keras'):
    model = load_model('leafreader.keras')
    print('Model loaded successfully!')
else:
    print('Error: Model not found! Train a model first.')

dir_path = 'basedata/testing'
for i in os.listdir(dir_path): # load images from testing folder
    img = image.load_img(dir_path + '/' + i, target_size=(150, 150))
    print(i)
    plt.imshow(img)
    plt.show()

    X = image.img_to_array(img)
    X = np.expand_dims(X, axis=0)
    images = np.vstack([X])
    val = model.predict(images)
    print(val)