from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)

# Load model
MODEL_PATH = "model/leaf_disease_model.h5"
model = load_model(MODEL_PATH)

# Get class names dynamically from dataset folder
DATASET_DIR = "dataset"
class_names = sorted(os.listdir(DATASET_DIR))

UPLOAD_FOLDER = "static/uploads"
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']
    if file.filename == '':
        return render_template('index.html', prediction="No file selected.")

    # Save uploaded file
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
    file.save(file_path)

    # Load image for prediction
    img = image.load_img(file_path, target_size=(128, 128))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Predict
    preds = model.predict(img_array)
    class_index = np.argmax(preds)
    confidence = preds[0][class_index] * 100

    predicted_class = class_names[class_index]

    return render_template(
        'index.html',
        prediction=predicted_class,
        confidence=round(confidence, 2),
        image_file=file.filename
    )

if __name__ == "__main__":
    app.run(debug=True)
