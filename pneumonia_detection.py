import numpy as np
import pandas as pd
import os
import cv2
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler

# --- CONFIGURATION ---
TRAIN_PATH = 'chest_xray/chest_xray/train'
TEST_PATH = 'chest_xray/chest_xray/test'
IMG_SIZE = 32
MAX_IMAGES_PER_CATEGORY = 10  # Small subset for quick demo

# --- DATA LOADING FUNCTION ---
def load_data(data_path, max_per_category=MAX_IMAGES_PER_CATEGORY):
    data = []
    labels = []
    categories = ['NORMAL', 'PNEUMONIA']

    for category in categories:
        path = os.path.join(data_path, category)
        label = categories.index(category)
        count = 0

        for img_name in os.listdir(path):
            if count >= max_per_category:
                break
            try:
                img_path = os.path.join(path, img_name)
                img_arr = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                resized_arr = cv2.resize(img_arr, (IMG_SIZE, IMG_SIZE))
                data.append(resized_arr.flatten())
                labels.append(label)
                count += 1
            except Exception:
                continue

    return np.array(data), np.array(labels)

# --- MAIN WORKFLOW ---
def main():
    print("Loading training data...")
    X_train, y_train = load_data(TRAIN_PATH)

    print("Loading test data...")
    X_test, y_test = load_data(TEST_PATH)

    print(f"Training data shape: {X_train.shape}")
    print(f"Test data shape: {X_test.shape}")

    # Preprocessing
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Training
    print("Training SVM...")
    model = SVC(kernel='linear', C=1.0)
    model.fit(X_train_scaled, y_train)

    # Evaluation
    y_pred = model.predict(X_test_scaled)
    print(f"Accuracy: {accuracy_score(y_test, y_pred) * 100:.2f}%")
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Pneumonia']))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Normal', 'Pneumonia'])
    disp.plot(cmap='Blues')
    disp.figure_.savefig("confusion_matrix.png")
    print("Confusion matrix saved as confusion_matrix.png")

if __name__ == "__main__":
    main()
