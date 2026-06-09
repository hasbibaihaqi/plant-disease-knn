# ml/predict.py
import sys
import joblib
import argparse
from feature_extraction import extract_features

def main(image_path):
    try:
        model = joblib.load('../models/knn_model.pkl')
        scaler = joblib.load('../models/scaler.pkl')
        le = joblib.load('../models/label_encoder.pkl')
        
        features = extract_features(image_path)
        if features is None:
            print("Gagal membaca gambar.")
            return
            
        features_scaled = scaler.transform([features])
        prediction = model.predict(features_scaled)
        predicted_class = le.inverse_transform(prediction)[0]
        
        print(f"[{image_path}] -> Prediksi: {predicted_class}")
        
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("-i", "--image", required=True, help="Path ke gambar daun")
    args = parser.parse_args()
    main(args.image)