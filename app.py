# app.py
import os
import uuid
import joblib
import numpy as np
import sqlite3
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from ml.feature_extraction import extract_features
from init_db import init_db

app = Flask(__name__)

# Inisialisasi Database
init_db()

# Konfigurasi Folder Upload
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load Models
MODEL_PATH = 'models/knn_model.pkl'
SCALER_PATH = 'models/scaler.pkl'
ENCODER_PATH = 'models/label_encoder.pkl'

# Dictionary Mapping Nama Class Kaggle ke Nama Bersih
KAGGLE_TO_CLEAN = {
    'Tomato___healthy': 'Healthy',
    'Tomato___Bacterial_spot': 'Bacterial Spot',
    'Tomato___Early_blight': 'Early Blight',
    'Tomato___Late_blight': 'Late Blight',
    'Tomato___Leaf_Mold': 'Leaf Mold',
    'Tomato___Septoria_leaf_spot': 'Septoria Leaf Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus': 'Yellow Leaf Curl Virus',
    'Tomato___Tomato_mosaic_virus': 'Mosaic Virus',
    'Tomato___Spider_mites Two-spotted_spider_mite': 'Spider Mites',
    'Tomato___Target_Spot': 'Target Spot'
}

# Dictionary Solusi Penyakit (Untuk UI)
DISEASE_INFO = {
    "Healthy": "Tanaman Anda sehat. Terus pertahankan perawatan yang baik!",
    "Bacterial Spot": "Buang daun yang terinfeksi. Gunakan fungisida berbahan dasar tembaga (copper-based).",
    "Early Blight": "Potong daun yang terinfeksi dan pastikan sirkulasi udara baik. Gunakan fungisida yang tepat.",
    "Late Blight": "Penyakit serius! Segera buang dan bakar tanaman yang terinfeksi untuk mencegah penyebaran.",
    "Leaf Mold": "Tingkatkan ventilasi udara dan kurangi kelembapan. Hindari menyiram dari atas daun.",
    "Septoria Leaf Spot": "Buang daun yang sakit, gunakan mulsa di pangkal tanaman, dan semprotkan fungisida.",
    "Yellow Leaf Curl Virus": "Kendalikan populasi kutu kebul (whitefly) menggunakan insektisida atau perangkap kuning.",
    "Mosaic Virus": "Tidak ada obat. Segera cabut dan musnahkan tanaman yang terinfeksi. Cuci tangan/alat setelah kontak.",
    "Spider Mites": "Gunakan akarisida, tingkatkan kelembapan sekitar tanaman, dan singkirkan daun yang terserang parah.",
    "Target Spot": "Hindari penyiraman dari atas, pastikan sirkulasi udara baik, dan gunakan fungisida."
}

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/dashboard', methods=['GET'])
def dashboard():
    conn = sqlite3.connect('database.db')
    cursor = conn.cursor()
    
    # Ambil total prediksi
    cursor.execute("SELECT COUNT(*) FROM predictions")
    total_predictions = cursor.fetchone()[0]
    
    # Ambil distribusi prediksi
    cursor.execute("SELECT disease_name, COUNT(*) FROM predictions GROUP BY disease_name")
    distribution = cursor.fetchall()
    conn.close()
    
    labels = [row[0] for row in distribution]
    counts = [row[1] for row in distribution]
    
    return render_template('dashboard.html', 
                           total_predictions=total_predictions,
                           labels=labels,
                           counts=counts)

@app.route('/info', methods=['GET'])
def info():
    return render_template('disease_info.html')

@app.route('/about', methods=['GET'])
def about():
    return render_template('about.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'Tidak ada file yang diunggah'})
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'File tidak valid'})
        
    if file:
        # Load model hanya saat dibutuhkan (menghindari error jika file model belum ada saat dev)
        try:
            knn_model = joblib.load(MODEL_PATH)
            scaler = joblib.load(SCALER_PATH)
            label_encoder = joblib.load(ENCODER_PATH)
        except FileNotFoundError:
            return jsonify({'error': 'Model belum dilatih. Jalankan train_model.py terlebih dahulu!'})

        # Generate unique filename
        ext = file.filename.rsplit('.', 1)[1].lower()
        filename = secure_filename(f"{uuid.uuid4().hex}.{ext}")
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Ekstraksi dan Prediksi
        features = extract_features(filepath)
        if features is None:
            return jsonify({'error': 'Gagal memproses gambar'})
            
        features_scaled = scaler.transform([features])
        prediction = knn_model.predict(features_scaled)
        
        # Hitung confidence
        try:
            probabilities = knn_model.predict_proba(features_scaled)
            confidence = float(np.max(probabilities) * 100)
        except:
            confidence = 0.0

        raw_predicted_class = label_encoder.inverse_transform(prediction)[0]
        
        # Konversi nama class Kaggle ke nama bersih
        clean_predicted_class = KAGGLE_TO_CLEAN.get(raw_predicted_class, raw_predicted_class)
        solusi = DISEASE_INFO.get(clean_predicted_class, "Informasi solusi tidak tersedia.")
        
        # Simpan ke Database
        try:
            conn = sqlite3.connect('database.db')
            cursor = conn.cursor()
            cursor.execute("INSERT INTO predictions (image_path, disease_name, confidence) VALUES (?, ?, ?)",
                           (filepath, clean_predicted_class, confidence))
            conn.commit()
            conn.close()
        except Exception as e:
            print(f"[ERROR] Database error: {e}")

        return jsonify({
            'success': True,
            'image_path': f"/{filepath}",
            'disease': clean_predicted_class,
            'confidence': round(confidence, 2),
            'solution': solusi
        })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)