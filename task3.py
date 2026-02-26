import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')
IMG_SIZE = (64, 64)          
DATA_DIR = "PetImages"        
CLASSES = {'Cat': 0, 'Dogs': 1}
def extract_simple_features(img_path):
    try:
        img = cv2.imread(img_path)
        if img is None:
            return None
        img = cv2.resize(img, IMG_SIZE)
        hist = cv2.calcHist([img], [0,1,2], None, [8,8,8], [0,256,0,256,0,256])
        hist = cv2.normalize(hist, hist).flatten()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        flat = gray.flatten().astype(np.float32) / 255.0
        features = np.hstack([hist, flat])
        return features
    except Exception as e:
        print(f"Error reading image {img_path}: {e}")
        return None
print("Loading your existing images for training...")
X, y = [], []
for class_name, label in CLASSES.items():
    folder = os.path.join(DATA_DIR, class_name)
    if not os.path.exists(folder):
        print(f"Folder not found: {folder}")
        continue
    
    files = [f for f in os.listdir(folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    for fname in tqdm(files, desc=f"Loading {class_name}s"):
        path = os.path.join(folder, fname)
        feats = extract_simple_features(path)
        if feats is not None:
            X.append(feats)
            y.append(label)
X = np.array(X)
y = np.array(y)
print(f"\nLoaded {len(X)} images (Cats: {sum(y==0)}, Dogs: {sum(y==1)})")
if len(X) < 4:
    print("Too few images to train. Add more cat/dog photos to Cat/ and Dog/ folders.")
    exit()
print("\nTraining quick SVM model...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
model = SVC(kernel='rbf', probability=True, C=10, random_state=42)
model.fit(X_scaled, y)
print("Model ready!")
# USER INPUT 
print("\n" + "-"*70)
print("     CATS vs DOGS PREDICTOR")
print("     Enter full path to your image (jpg/png) or 'q' to quit")
print("-"*70)

while True:
    path = input("\nImage path: ").strip()
    
    if path.lower() in ['q', 'quit', 'exit']:
        print("Goodbye!")
        break  
    if not os.path.exists(path):
        print("File not found. Check the path.")
        continue
    feats = extract_simple_features(path)
    if feats is None:
        print("Cannot process this image. Try another.")
        continue
    feats_scaled = scaler.transform(feats.reshape(1, -1))
    pred = model.predict(feats_scaled)[0]
    prob = model.predict_proba(feats_scaled)[0]
    label = "Dog" if pred == 1 else "Cat"
    confidence = prob[pred] * 100
    color = 'green' if confidence > 70 else 'orange' if confidence > 50 else 'red'
   # result
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    plt.figure(figsize=(6, 6))
    plt.imshow(img)
    plt.title(f"Prediction: {label}\nConfidence: {confidence:.1f}%", 
              color=color, fontsize=16, fontweight='bold')
    plt.axis('off')
    plt.show()
    
    print(f"→ Predicted: {label} (Confidence: {confidence:.1f}%)")