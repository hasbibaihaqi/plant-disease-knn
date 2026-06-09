import os
import shutil
import random

# ==========================================
# 1. UBAH LOKASI FOLDER INI
# Masukkan lokasi folder tempat Anda mengekstrak dataset tadi.
# Gunakan garis miring (/) seperti contoh di bawah.
SOURCE_DIR = 'C:/Users/Yasifa Iqlima/Downloads/tomatoleaf/train' 
# ==========================================

TARGET_DIR = './dataset'

# Mapping dari nama folder Kaggle agar sesuai dengan UI Web Anda
TARGET_CLASSES = {
    'Tomato___healthy': 'Healthy',
    'Tomato___Bacterial_spot': 'Bacterial Spot',
    'Tomato___Early_blight': 'Early Blight',
    'Tomato___Late_blight': 'Late Blight',
    'Tomato___Leaf_Mold': 'Leaf Mold',
    'Tomato___Septoria_leaf_spot': 'Septoria Leaf Spot',
    'Tomato___Tomato_Yellow_Leaf_Curl_Virus': 'Yellow Leaf Curl Virus',
    'Tomato___Tomato_mosaic_virus': 'Mosaic Virus'
}

# Ambil 150 gambar secara acak untuk setiap kelas (agar proses training cepat)
NUM_SAMPLES = 150

os.makedirs(TARGET_DIR, exist_ok=True)
print("[INFO] Memulai penyusunan dataset otomatis...")

for kaggle_folder, clean_name in TARGET_CLASSES.items():
    source_class_dir = os.path.join(SOURCE_DIR, kaggle_folder)
    target_class_dir = os.path.join(TARGET_DIR, clean_name)

    if os.path.exists(source_class_dir):
        os.makedirs(target_class_dir, exist_ok=True)
        all_images = [f for f in os.listdir(source_class_dir) if f.endswith(('.jpg', '.png', '.JPG', '.jpeg'))]
        sampled_images = random.sample(all_images, min(NUM_SAMPLES, len(all_images)))
        
        print(f"Menyalin {len(sampled_images)} gambar -> {clean_name}")
        for img in sampled_images:
            shutil.copy2(os.path.join(source_class_dir, img), os.path.join(target_class_dir, img))
    else:
        print(f"[WARNING] Folder {kaggle_folder} tidak ditemukan di {SOURCE_DIR}")

print("\n[SUCCESS] Dataset berhasil disusun! Silakan jalankan train_model.py")