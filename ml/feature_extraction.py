# ml/feature_extraction.py
import cv2
import numpy as np
from skimage.feature import hog

def extract_features(image_path, img_size=(128, 128)):
    image = cv2.imread(image_path)
    if image is None:
        return None
    
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_resized = cv2.resize(image_rgb, img_size)
    
    # Feature 1: Color Histogram
    hist_features = []
    for i in range(3):
        hist = cv2.calcHist([image_resized], [i], None, [32], [0, 256])
        cv2.normalize(hist, hist)
        hist_features.extend(hist.flatten())
        
    # Feature 2: HOG (Histogram of Oriented Gradients)
    image_gray = cv2.cvtColor(image_resized, cv2.COLOR_RGB2GRAY)
    hog_features = hog(image_gray, orientations=9, pixels_per_cell=(8, 8),
                       cells_per_block=(2, 2), block_norm='L2-Hys', visualize=False)
    
    # Gabungkan fitur
    combined_features = np.hstack((hist_features, hog_features))
    return combined_features