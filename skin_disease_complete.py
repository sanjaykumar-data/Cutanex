"""
=============================================================================
  SKIN DISEASE ANALYSIS SYSTEM - COMPLETE SOURCE CODE
  Project: AI-Based Skin Disease Detection using CNN and Naive Bayes
=============================================================================
  File Structure:
    - Section 1:  Dataset Generation (Synthetic Mini Dataset)
    - Section 2:  Symptom-based Model Training (Naive Bayes)
    - Section 3:  Image-based Model Training (Custom CNN - PyTorch)
    - Section 4:  Prediction Utilities
    - Section 5:  Streamlit Web Application
=============================================================================
"""

# ─────────────────────────────────────────────────────────────────────────────
# SECTION 1: SYNTHETIC IMAGE DATASET GENERATION
# ─────────────────────────────────────────────────────────────────────────────
import os, random, shutil
from PIL import Image, ImageDraw, ImageFilter, ImageOps, ImageEnhance

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(BASE_DIR, 'data', 'images')

CLASS_PROFILES = {
    'akiec': {'colors': [(200,150,150),(210,140,130),(190,160,160)], 'shape': 'irregular'},
    'bcc':   {'colors': [(220,130,140),(230,120,130),(215,135,145)], 'shape': 'round'},
    'bkl':   {'colors': [(160,110,80),(150,100,70),(170,120,90)],   'shape': 'multi'},
    'df':    {'colors': [(180,130,110),(170,120,100),(190,140,120)], 'shape': 'round'},
    'mel':   {'colors': [(40,25,25),(50,30,20),(35,20,20)],          'shape': 'irregular'},
    'nv':    {'colors': [(100,65,45),(110,70,50),(95,60,40)],        'shape': 'round'},
    'vasc':  {'colors': [(190,30,30),(200,40,40),(180,25,25)],       'shape': 'small_multi'}
}

LABEL_DESCRIPTIONS = {
    'akiec': 'Actinic Keratoses', 'bcc': 'Basal Cell Carcinoma',
    'bkl': 'Benign Keratosis', 'df': 'Dermatofibroma',
    'mel': 'Melanoma', 'nv': 'Melanocytic Nevi', 'vasc': 'Vascular Lesions'
}

def draw_irregular_lesion(draw, cx, cy, rx, ry, color):
    import math
    points = []
    for i in range(0, 360, 20):
        angle = math.radians(i)
        x = cx + int((rx + random.randint(-10, 10)) * math.cos(angle))
        y = cy + int((ry + random.randint(-10, 10)) * math.sin(angle))
        points.append((x, y))
    draw.polygon(points, fill=color)

def generate_synthetic_dataset(images_per_class=200):
    if os.path.exists(IMAGES_DIR):
        shutil.rmtree(IMAGES_DIR)
    os.makedirs(IMAGES_DIR, exist_ok=True)
    total = 0
    for label, profile in CLASS_PROFILES.items():
        class_dir = os.path.join(IMAGES_DIR, label)
        os.makedirs(class_dir, exist_ok=True)
        for i in range(images_per_class):
            skin_r, skin_g, skin_b = random.randint(200,255), random.randint(170,220), random.randint(140,185)
            img = Image.new('RGB', (224, 224), (skin_r, skin_g, skin_b))
            pixels = img.load()
            for px in range(0, 224, 4):
                for py in range(0, 224, 4):
                    n = random.randint(-8, 8)
                    r, g, b = pixels[px, py]
                    pixels[px, py] = (max(0,min(255,r+n)), max(0,min(255,g+n)), max(0,min(255,b+n)))
            draw = ImageDraw.Draw(img)
            base = random.choice(profile['colors'])
            color = tuple(max(0,min(255,v+random.randint(-15,15))) for v in base)
            cx, cy = random.randint(70,154), random.randint(70,154)
            rx, ry = random.randint(25,60), random.randint(25,60)
            if profile['shape'] == 'irregular':
                draw_irregular_lesion(draw, cx, cy, rx, ry, color)
            elif profile['shape'] == 'round':
                draw.ellipse((cx-rx, cy-ry, cx+rx, cy+ry), fill=color)
            elif profile['shape'] == 'multi':
                for _ in range(random.randint(3,7)):
                    ox, oy = random.randint(-30,30), random.randint(-30,30)
                    r2 = random.randint(5,15)
                    c2 = tuple(max(0,min(255,v+random.randint(-15,15))) for v in base)
                    draw.ellipse((cx+ox-r2, cy+oy-r2, cx+ox+r2, cy+oy+r2), fill=c2)
            elif profile['shape'] == 'small_multi':
                for _ in range(random.randint(5,10)):
                    ox, oy = random.randint(-40,40), random.randint(-40,40)
                    r2 = random.randint(3,10)
                    draw.ellipse((cx+ox-r2, cy+oy-r2, cx+ox+r2, cy+oy+r2), fill=color)
            if random.random() > 0.5:
                img = img.filter(ImageFilter.GaussianBlur(radius=0.8))
            img.save(os.path.join(class_dir, f"{label}_{i:04d}.jpg"), quality=90)
            total += 1
    print(f"Generated {total} images across {len(CLASS_PROFILES)} classes")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 2: SYMPTOM-BASED NAIVE BAYES MODEL TRAINING
# ─────────────────────────────────────────────────────────────────────────────
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

def train_symptom_model():
    data_path = os.path.join(BASE_DIR, 'data', 'dataset.csv')
    df = pd.read_csv(data_path)
    features = [c for c in df.columns if c != 'disease']
    X, y = df[features], df['disease']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
    model = MultinomialNB()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print("Symptom Model Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred, zero_division=0))
    os.makedirs(os.path.join(BASE_DIR, 'models'), exist_ok=True)
    joblib.dump(model, os.path.join(BASE_DIR, 'models', 'disease_model.joblib'))
    print("Symptom model saved.")

def predict_disease(symptoms_dict):
    model_path = os.path.join(BASE_DIR, 'models', 'disease_model.joblib')
    model = joblib.load(model_path)
    features = ['itching', 'rash', 'skin_peeling', 'dry_skin', 'fever', 'redness']
    input_data = pd.DataFrame([symptoms_dict], columns=features).fillna(0)
    return model.predict(input_data)[0]


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 3: IMAGE-BASED CNN MODEL TRAINING (PyTorch)
# ─────────────────────────────────────────────────────────────────────────────
import copy, time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import warnings
warnings.filterwarnings("ignore")

IMAGE_SIZE   = 64
BATCH_SIZE   = 64
NUM_EPOCHS   = 15
LEARNING_RATE = 0.001
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

def augment_image(image, training=True):
    if not training:
        return image
    if random.random() > 0.5: image = ImageOps.mirror(image)
    if random.random() > 0.5: image = ImageOps.flip(image)
    if random.random() > 0.5: image = image.rotate(random.uniform(-30, 30), fillcolor=(210,190,170))
    if random.random() > 0.5: image = ImageEnhance.Brightness(image).enhance(random.uniform(0.7, 1.3))
    if random.random() > 0.5: image = ImageEnhance.Contrast(image).enhance(random.uniform(0.7, 1.3))
    if random.random() > 0.5: image = ImageEnhance.Color(image).enhance(random.uniform(0.7, 1.3))
    return image

def to_tensor(image, image_size=IMAGE_SIZE):
    image = image.resize((image_size, image_size))
    img_array = np.array(image) / 255.0
    img_array = (img_array - np.array([0.485,0.456,0.406])) / np.array([0.229,0.224,0.225])
    return torch.tensor(np.transpose(img_array, (2,0,1)), dtype=torch.float32)

class SkinImageDataset(Dataset):
    def __init__(self, data_dir, training=True):
        self.training = training
        self.classes = sorted(os.listdir(data_dir))
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.samples = []
        for cls in self.classes:
            cls_dir = os.path.join(data_dir, cls)
            if not os.path.isdir(cls_dir): continue
            for f in os.listdir(cls_dir):
                if f.lower().endswith(('.jpg','.jpeg','.png')):
                    self.samples.append((os.path.join(cls_dir, f), self.class_to_idx[cls]))
    def __len__(self): return len(self.samples)
    def __getitem__(self, idx):
        path, label = self.samples[idx]
        image = Image.open(path).convert('RGB')
        return to_tensor(augment_image(image, self.training)), torch.tensor(label, dtype=torch.long)

class ImprovedSkinCNN(nn.Module):
    def __init__(self, num_classes=7):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3,32,3,padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.Conv2d(32,32,3,padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.MaxPool2d(2,2), nn.Dropout2d(0.25),
            nn.Conv2d(32,64,3,padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64,64,3,padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.MaxPool2d(2,2), nn.Dropout2d(0.25),
            nn.Conv2d(64,128,3,padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128,128,3,padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.MaxPool2d(2,2), nn.Dropout2d(0.25),
            nn.Conv2d(128,256,3,padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.MaxPool2d(2,2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256*4*4, 512), nn.BatchNorm1d(512), nn.ReLU(True), nn.Dropout(0.5),
            nn.Linear(512, 256), nn.ReLU(True), nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    def forward(self, x): return self.classifier(self.features(x))

def train_image_model():
    train_ds = SkinImageDataset(IMAGES_DIR, training=True)
    val_ds   = SkinImageDataset(IMAGES_DIR, training=False)
    class_names = train_ds.classes
    n = len(train_ds)
    train_size, val_size = int(0.8*n), n - int(0.8*n)
    train_idx, val_idx = torch.utils.data.random_split(range(n), [train_size, val_size], generator=torch.Generator().manual_seed(42))
    train_loader = DataLoader(torch.utils.data.Subset(train_ds, train_idx.indices), BATCH_SIZE, shuffle=True)
    val_loader   = DataLoader(torch.utils.data.Subset(val_ds,   val_idx.indices),   BATCH_SIZE, shuffle=False)
    model = ImprovedSkinCNN(num_classes=len(class_names)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', factor=0.5, patience=3)
    best_acc, best_wts = 0.0, copy.deepcopy(model.state_dict())
    for epoch in range(NUM_EPOCHS):
        model.train()
        rl, rc = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(x); loss = criterion(out, y)
            _, p = torch.max(out, 1); loss.backward(); optimizer.step()
            rl += loss.item()*x.size(0); rc += torch.sum(p==y.data)
        model.eval()
        vl, vc = 0.0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                out = model(x); loss = criterion(out, y)
                _, p = torch.max(out, 1)
                vl += loss.item()*x.size(0); vc += torch.sum(p==y.data)
        va = vc.double() / val_size
        print(f"Epoch {epoch+1:2d}/{NUM_EPOCHS} | Train Acc: {rc.double()/train_size:.4f} | Val Acc: {va:.4f}")
        scheduler.step(va)
        if va > best_acc:
            best_acc = va; best_wts = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_wts)
    os.makedirs(os.path.join(BASE_DIR, 'models'), exist_ok=True)
    torch.save({'model_state_dict': model.state_dict(), 'class_names': class_names, 'image_size': IMAGE_SIZE}, os.path.join(BASE_DIR, 'models', 'skin_disease_cnn.pth'))
    print(f"Best Val Accuracy: {best_acc:.4f} ({best_acc*100:.1f}%) - Model saved.")


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 4: PREDICTION UTILITIES
# ─────────────────────────────────────────────────────────────────────────────
def load_image_model():
    path = os.path.join(BASE_DIR, 'models', 'skin_disease_cnn.pth')
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    class_names = ckpt['class_names']
    model = ImprovedSkinCNN(num_classes=len(class_names))
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model, class_names

def predict_from_image(image_input):
    model, class_names = load_image_model()
    if isinstance(image_input, str):
        image = Image.open(image_input).convert('RGB')
    else:
        image = image_input.convert('RGB')
    tensor = to_tensor(image).unsqueeze(0)
    with torch.no_grad():
        out = model(tensor)
        probs = torch.nn.functional.softmax(out, dim=1)
        conf, idx = torch.max(probs, 1)
    label = class_names[idx.item()]
    return {
        'class_label': label,
        'class_name': LABEL_DESCRIPTIONS.get(label, label),
        'confidence': round(conf.item()*100, 2),
        'all_probabilities': {class_names[i]: round(probs[0][i].item()*100, 2) for i in range(len(class_names))}
    }


# ─────────────────────────────────────────────────────────────────────────────
# SECTION 5: STREAMLIT WEB APPLICATION
# ─────────────────────────────────────────────────────────────────────────────
# Run with: streamlit run skin_disease_complete.py

DISEASE_INFO = {
    'Actinic Keratoses': 'Rough, scaly patches caused by years of sun exposure.',
    'Basal Cell Carcinoma': 'Most common skin cancer. Appears as a transparent bump.',
    'Benign Keratosis': 'Non-cancerous skin growth. Generally harmless.',
    'Dermatofibroma': 'Common benign skin growth usually on lower legs.',
    'Melanoma': 'Most serious skin cancer. Develops in pigment-producing cells.',
    'Melanocytic Nevi': 'Common moles caused by clusters of pigmented cells.',
    'Vascular Lesions': 'Abnormalities of blood vessels in the skin.'
}

def run_app():
    import streamlit as st
    st.set_page_config(page_title="Skin Disease Analyzer", page_icon="skin disease analysis", layout="centered")
    st.title("Skin Disease Analyzer")
    st.write("Analyze skin conditions using AI-powered image classification or symptom-based prediction.")
    tab1, tab2 = st.tabs(["Image Analysis", "Symptom Checker"])

    with tab1:
        st.header("Upload a Skin Image")
        cnn_model_path = os.path.join(BASE_DIR, 'models', 'skin_disease_cnn.pth')
        if not os.path.exists(cnn_model_path):
            st.warning("CNN model not trained. Run train_image_model() first.")
        uploaded = st.file_uploader("Choose an image...", type=['jpg','jpeg','png'])
        if uploaded:
            image = Image.open(uploaded)
            col1, col2 = st.columns(2)
            with col1:
                st.image(image, caption="Uploaded Image", width='stretch')
            with col2:
                if os.path.exists(cnn_model_path):
                    with st.spinner("Analyzing..."):
                        result = predict_from_image(image)
                    if result:
                        st.success(f"### {result['class_name']}")
                        st.metric("Confidence", f"{result['confidence']}%")
                        info = DISEASE_INFO.get(result['class_name'], '')
                        if info: st.info(f"i {info}")
                        st.write("**All Probabilities:**")
                        for lbl, prob in sorted(result['all_probabilities'].items(), key=lambda x: x[1], reverse=True):
                            st.progress(prob/100, text=f"{LABEL_DESCRIPTIONS.get(lbl, lbl)}: {prob}%")
        st.caption("Disclaimer: Educational purposes only. Consult a dermatologist for diagnosis.")

    with tab2:
        st.header("Symptom-Based Prediction")
        col1, col2 = st.columns(2)
        with col1:
            itching = st.checkbox("Itching"); rash = st.checkbox("Rash"); skin_peeling = st.checkbox("Skin Peeling")
        with col2:
            dry_skin = st.checkbox("Dry Skin"); fever = st.checkbox("Fever"); redness = st.checkbox("Redness")
        if st.button("Predict Disease", type="primary"):
            symptoms = {'itching':int(itching),'rash':int(rash),'skin_peeling':int(skin_peeling),'dry_skin':int(dry_skin),'fever':int(fever),'redness':int(redness)}
            result = predict_disease(symptoms)
            if result:
                st.success(f"### Predicted: **{result.replace('_', ' ').title()}**")
        st.caption("Disclaimer: Educational purposes only. Consult a dermatologist for diagnosis.")


if __name__ == "__main__":
    run_app()
