import os
from flask import Flask, render_template, request
from tensorflow.keras.applications.mobilenet_v2 import MobileNetV2, preprocess_input, decode_predictions
from tensorflow.keras.preprocessing import image
import numpy as np

app = Flask(__name__)

# 1. Load the Pre-Trained Brain (MobileNetV2)
# We use this because it's fast and already knows 1000 objects (animals, cars, items).
model = MobileNetV2(weights='imagenet')

# Folder to save user images temporarily
UPLOAD_FOLDER = 'static'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        # 2. Get the file from the website
        image_file = request.files['image_file']
        if image_file:
            # Save the file so we can read it
            path = os.path.join(app.config['UPLOAD_FOLDER'], image_file.filename)
            image_file.save(path)

            # 3. Prepare the image for the AI
            # The AI expects images to be 224x224 pixels
            img = image.load_img(path, target_size=(224, 224))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0) # Add batch dimension
            img_array = preprocess_input(img_array)

            # 4. Make the prediction
            predictions = model.predict(img_array)
            
            # Decode the result (Translate math into English, e.g., "Golden Retriever")
            results = decode_predictions(predictions, top=1)[0]
            predicted_label = results[0][1] # Get the name of the object

            return render_template('index.html', prediction=predicted_label, image_path=path)

    return render_template('index.html', prediction=None)

if __name__ == '__main__':
    app.run(debug=True)