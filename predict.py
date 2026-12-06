
import numpy as np
from PIL import Image
import sys
import os

IMAGE_SIZE = (64, 64)


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def predict_image(image_path):

    if not os.path.exists("cat_model.npz"):
        print("Please train the model first!")
        return

    if not os.path.isfile(image_path):
        print("Image file not found!")
        return

    # Load saved model
    model = np.load("cat_model.npz")

    W = model["W"]
    b = float(model["b"])

    # Load image
    image = Image.open(image_path).convert("RGB")
    image = image.resize(IMAGE_SIZE)

    # Preprocessing
    image_array = np.array(image)
    image_array = image_array.reshape(-1, 1) / 255.0

    # Prediction
    probability = sigmoid(np.dot(W.T, image_array) + b)[0, 0]

    confidence = probability if probability >= 0.5 else 1 - probability

    print("\n========== CATVISION RESULT ==========")

    if probability >= 0.5:
        print("Prediction: CAT")
    else:
        print("Prediction: NON-CAT")

    print(f"Cat probability: {probability * 100:.2f}%")
    print(f"Prediction confidence: {confidence * 100:.2f}%")

    print("======================================")


if __name__ == "__main__":

    if len(sys.argv) < 2:
        print('Usage: python predict.py "image_path"')
    else:
        predict_image(sys.argv[1])
