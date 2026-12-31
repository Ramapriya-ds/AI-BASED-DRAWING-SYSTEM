import os
import pickle
import numpy as np

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

gestures = ["fist", "draw", "erase", "save"]

X = []
y = []

print("Loading dataset...")

for gesture in gestures:
    folder = os.path.join(DATASET_DIR, gesture)

    if not os.path.exists(folder):
        print("Missing folder:", gesture)
        exit()

    for file in os.listdir(folder):
        if file.endswith(".npy"):
            data = np.load(os.path.join(folder, file))

            if data.shape == (63,):
                X.append(data)
                y.append(gesture)

X = np.array(X)
y = np.array(y)

if len(X) == 0:
    print("No training data found!")
    exit()

print("Total samples:", len(X))

centroids = {}
test_sets = {}

np.random.seed(42)

# First train all four gestures
for gesture in gestures:
    samples = X[y == gesture]

    if len(samples) < 2:
        print("Not enough samples:", gesture)
        exit()

    indices = np.random.permutation(len(samples))
    split = int(len(samples) * 0.8)

    train_data = samples[indices[:split]]
    test_data = samples[indices[split:]]

    centroids[gesture] = np.mean(train_data, axis=0)
    test_sets[gesture] = test_data

# Then test against all four gestures
correct = 0
total = 0

for gesture in gestures:
    for sample in test_sets[gesture]:

        distances = {
            name: np.linalg.norm(sample - center)
            for name, center in centroids.items()
        }

        prediction = min(distances, key=distances.get)

        if prediction == gesture:
            correct += 1

        total += 1

model = {
    "centroids": centroids,
    "gestures": gestures
}

model_path = os.path.join(MODEL_DIR, "gesture_model.pkl")

with open(model_path, "wb") as f:
    pickle.dump(model, f)

print("Model saved successfully!")
print("Test accuracy:", round(correct / total * 100, 2), "%")