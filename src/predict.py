import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

class_names = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']

model = tf.keras.models.load_model("models/waste_classifier.keras")

def predict_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    predictions = model.predict(img_array)
    predicted_class = class_names[np.argmax(predictions)]

    print("Prediction:", predicted_class)

# Test
if __name__ == "__main__":
    print("Provide an image path to test prediction.")