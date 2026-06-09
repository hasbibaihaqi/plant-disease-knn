# ml/evaluation.py
import os
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from feature_extraction import extract_features

# Load models
MODEL_DIR = '../models/'
DATASET_DIR = '../dataset/test/' # Pastikan data test sudah dipisahkan
RESULTS_DIR = '../static/results/'

os.makedirs(RESULTS_DIR, exist_ok=True)

def evaluate_model():
    print("[INFO] Memuat model untuk evaluasi...")
    knn_model = joblib.load(os.path.join(MODEL_DIR, 'knn_model.pkl'))
    scaler = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
    le = joblib.load(os.path.join(MODEL_DIR, 'label_encoder.pkl'))
    
    X_test, y_true = [], []
    classes = le.classes_
    
    print("[INFO] Memproses data uji...")
    for label in classes:
        class_dir = os.path.join(DATASET_DIR, label)
        if not os.path.isdir(class_dir):
            continue
        for img_name in os.listdir(class_dir):
            img_path = os.path.join(class_dir, img_name)
            features = extract_features(img_path)
            if features is not None:
                X_test.append(features)
                y_true.append(label)
                
    X_test_scaled = scaler.transform(X_test)
    y_pred = knn_model.predict(X_test_scaled)
    y_pred_labels = le.inverse_transform(y_pred)
    
    print("\n[INFO] Laporan Klasifikasi:")
    print(classification_report(y_true, y_pred_labels))
    
    # Visualisasi Confusion Matrix
    cm = confusion_matrix(y_true, y_pred_labels, labels=classes)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix - KNN Plant Disease Detection', color='white')
    plt.ylabel('True Label', color='white')
    plt.xlabel('Predicted Label', color='white')
    
    # Menyesuaikan tema gelap untuk plot
    plt.gcf().set_facecolor('#0f172a')
    plt.gca().set_facecolor('#0f172a')
    plt.tick_params(colors='white', which='both')
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'confusion_matrix.png'), facecolor='#0f172a')
    print(f"[INFO] Confusion Matrix disimpan di {RESULTS_DIR}confusion_matrix.png")

if __name__ == "__main__":
    evaluate_model()