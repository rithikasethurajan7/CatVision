
import os
import numpy as np
from PIL import Image

# Image configuration
IMAGE_SIZE = (64, 64)
MODEL_FILE = "cat_model.npz"


# 1. Sigmoid Function
def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


# 2. Load and preprocess images
def load_images(folder):

    images = []
    labels = []

    categories = [
        ("cat", 1),
        ("not_cat", 0)
    ]

    for category, label in categories:

        path = os.path.join(folder, category)

        if not os.path.isdir(path):
            raise FileNotFoundError(
                f"Folder not found: {path}"
            )

        for filename in os.listdir(path):

            file_path = os.path.join(path, filename)

            try:
                image = Image.open(file_path).convert("RGB")
                image = image.resize(IMAGE_SIZE)

                image_array = np.array(image)

                images.append(image_array)
                labels.append(label)

            except Exception:
                continue

    if len(images) == 0:
        raise ValueError(f"No valid images found in {folder}")

    # Convert to NumPy arrays
    X = np.array(images)
    Y = np.array(labels).reshape(1, -1)

    # Flatten images and normalize pixels
    X = X.reshape(X.shape[0], -1).T / 255.0

    return X, Y


# 3. Initialize parameters
def initialize_parameters(number_of_features):

    W = np.zeros((number_of_features, 1))
    b = 0.0

    return W, b


# 4. Forward propagation and cost calculation
def propagate(W, b, X, Y, regularization=0.01):

    m = X.shape[1]

    Z = np.dot(W.T, X) + b
    A = sigmoid(Z)

    epsilon = 1e-12

    cost = -np.sum(
        Y * np.log(A + epsilon)
        + (1 - Y) * np.log(1 - A + epsilon)
    ) / m

    # L2 regularization to reduce overfitting
    cost += regularization * np.sum(W ** 2) / (2 * m)

    # Backward propagation
    dW = np.dot(X, (A - Y).T) / m
    dW += regularization * W / m

    db = np.sum(A - Y) / m

    return cost, dW, db


# 5. Gradient Descent
def train_model(X, Y, iterations=3000, learning_rate=0.05):

    W, b = initialize_parameters(X.shape[0])

    for i in range(iterations):

        cost, dW, db = propagate(W, b, X, Y)

        W = W - learning_rate * dW
        b = b - learning_rate * db

        if i % 500 == 0:
            print(f"Iteration {i}: Cost = {cost:.4f}")

    return W, b


# 6. Prediction function
def predict(X, W, b):

    probabilities = sigmoid(np.dot(W.T, X) + b)

    predictions = (probabilities >= 0.5).astype(int)

    return predictions, probabilities


# 7. Calculate accuracy
def calculate_accuracy(X, Y, W, b):

    predictions, _ = predict(X, W, b)

    accuracy = np.mean(predictions == Y) * 100

    return accuracy


# 8. Main training program
if __name__ == "__main__":

    print("\n========== CATVISION ==========")
    print("Loading training images...")

    X_train, Y_train = load_images("dataset/train")

    print("Training images:", X_train.shape[1])

    print("\nLoading testing images...")

    X_test, Y_test = load_images("dataset/test")

    print("Testing images:", X_test.shape[1])

    print("\nTraining Logistic Regression Model...")

    W, b = train_model(X_train, Y_train)

    # Training and testing accuracy
    train_accuracy = calculate_accuracy(
        X_train, Y_train, W, b
    )

    test_accuracy = calculate_accuracy(
        X_test, Y_test, W, b
    )

    print("\n========== RESULTS ==========")
    print(f"Training Accuracy: {train_accuracy:.2f}%")
    print(f"Testing Accuracy: {test_accuracy:.2f}%")

    # Save trained model
    np.savez(MODEL_FILE, W=W, b=b)

    print("\nModel saved successfully!")
    print("File:", MODEL_FILE)
