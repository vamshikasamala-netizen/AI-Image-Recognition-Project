import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input, decode_predictions

model = tf.keras.applications.MobileNetV2(weights='imagenet')

img_path = "images/cat.jpg"

img = image.load_img(img_path, target_size=(224,224))
x = image.img_to_array(img)
x = np.expand_dims(x, axis=0)
x = preprocess_input(x)

prediction = model.predict(x)

results = decode_predictions(prediction, top=3)

print("Prediction:")
for i in results[0]:
    print(i[1], "-", round(i[2]*100,2), "%")