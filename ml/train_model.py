# ml/train_model.py
import os
import numpy as np
import joblib
from feature_extraction import extract_features
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report

DATASET_DIR = '../dataset/' 
MODEL_DIR = '../models/'

def load_data(dataset_dir):
    X, y = [], []
    classes = os.listdir(dataset_dir)
    
    for label in classes:
        class_dir = os.path.join(dataset_dir, label)
        if not os.path.isdir(class_dir):
            continue
            
        print(f"Mengekstraksi fitur dari kelas: {label}")
        for img_name in os.listdir(class_dir):
            img_path = os.path.join(class_dir, img_name)
            features = extract_features(img_path)
            if features is not None:
                X.append(features)
                y.append(label)
    return np.array(X), np.array(y)

def train_and_evaluate():
    print("[INFO] Memuat Dataset...")
    X, y = load_data(DATASET_DIR)
    
    if len(X) == 0:
        print("[ERROR] Dataset kosong! Pastikan folder '../dataset/' berisi gambar.")
        return

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Split: Train 70%, Val 15%, Test 15%
    X_temp, X_test, y_temp, y_test = train_test_split(X, y_encoded, test_size=0.15, random_state=42, stratify=y_encoded)
    X_train, X_val, y_train, y_val = train_test_split(X_temp, y_temp, test_size=0.1764, random_state=42, stratify=y_temp)
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    param_grid = {'n_neighbors': [3, 5, 7, 9, 11], 'metric': ['euclidean']}
    grid = GridSearchCV(KNeighborsClassifier(), param_grid, cv=5, scoring='accuracy')
    
    print("[INFO] Melatih model KNN...")
    grid.fit(X_train_scaled, y_train)
    
    best_model = grid.best_estimator_
    print(f"[INFO] Parameter terbaik: {grid.best_params_}")
    
    y_pred = best_model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    print(f"[INFO] Akurasi Test: {acc * 100:.2f}%")
    
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best_model, os.path.join(MODEL_DIR, 'knn_model.pkl'))
    joblib.dump(scaler, os.path.join(MODEL_DIR, 'scaler.pkl'))
    joblib.dump(le, os.path.join(MODEL_DIR, 'label_encoder.pkl'))
    print("[INFO] Model disimpan ke folder models/")

if __name__ == "__main__":
    train_and_evaluate()