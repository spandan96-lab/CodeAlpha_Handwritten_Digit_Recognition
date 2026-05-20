from flask import Flask, request, render_template
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np

# Create Flask App
app = Flask(__name__)

# Load Trained Model
model = load_model("handwritten_model.h5")


# Home Page
@app.route('/')
def home():
    return render_template('index.html')


# Prediction Route
@app.route('/predict', methods=['POST'])
def predict():

    # Get Uploaded Image
    file = request.files['image']

    # Open Image
    image = Image.open(file).convert('L')

    # Resize Image
    image = image.resize((28, 28))

    # Convert to Array
    image = np.array(image)

    # Normalize
    image = image / 255.0

    # Reshape for CNN
    image = image.reshape(1, 28, 28, 1)

    # Prediction
    prediction = model.predict(image)

    # Get Digit
    digit = np.argmax(prediction)

    # Confidence
    confidence = np.max(prediction) * 100

    return f"""
    <h1>Prediction Result</h1>

    <h2>Predicted Digit: {digit}</h2>

    <h3>Confidence: {confidence:.2f}%</h3>

    <br>

    <a href="/">Try Another Image</a>
    """


# Run App
if __name__ == '__main__':
    app.run(debug=True)