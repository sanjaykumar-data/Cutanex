import os
import copy
import random
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from PIL import Image, ImageOps, ImageEnhance
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings("ignore")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Real downloaded dataset
REAL_DATA_DIR = os.path.join(BASE_DIR, 'data', 'real_images', 'skin-disease-datasaet', 'train_set')
TEST_DATA_DIR  = os.path.join(BASE_DIR, 'data', 'real_images', 'skin-disease-datasaet', 'test_set')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
PLOTS_DIR  = os.path.join(BASE_DIR, 'plots')
MODEL_PATH = os.path.join(MODELS_DIR, 'skin_disease_cnn.pth')

IMAGE_SIZE    = 64
BATCH_SIZE    = 32
NUM_EPOCHS    = 20
LEARNING_RATE = 0.001
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Friendly disease name mapping
CLASS_NAME_MAP = {
    'BA- cellulitis':           'Cellulitis',
    'BA-impetigo':              'Impetigo',
    'FU-athlete-foot':          'Athlete Foot',
    'FU-nail-fungus':           'Nail Fungus',
    'FU-ringworm':              'Ringworm',
    'PA-cutaneous-larva-migrans':'Cutaneous Larva Migrans',
    'VI-chickenpox':            'Chickenpox',
    'VI-shingles':              'Shingles',
}


def augment_image(image, training=True):
    if not training:
        return image
    if random.random() > 0.5: image = ImageOps.mirror(image)
    if random.random() > 0.5: image = ImageOps.flip(image)
    if random.random() > 0.5: image = image.rotate(random.uniform(-30, 30), fillcolor=(200, 170, 150))
    if random.random() > 0.5: image = ImageEnhance.Brightness(image).enhance(random.uniform(0.7, 1.4))
    if random.random() > 0.5: image = ImageEnhance.Contrast(image).enhance(random.uniform(0.7, 1.4))
    if random.random() > 0.5: image = ImageEnhance.Color(image).enhance(random.uniform(0.6, 1.4))
    return image


def to_tensor(image):
    image = image.resize((IMAGE_SIZE, IMAGE_SIZE))
    arr   = np.array(image) / 255.0
    arr   = (arr - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    return torch.tensor(np.transpose(arr, (2, 0, 1)), dtype=torch.float32)


class SkinDataset(Dataset):
    def __init__(self, data_dir, training=True):
        self.training = training
        self.classes  = sorted(os.listdir(data_dir))
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.samples = []
        for cls in self.classes:
            cls_dir = os.path.join(data_dir, cls)
            if not os.path.isdir(cls_dir): continue
            for f in os.listdir(cls_dir):
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                    self.samples.append((os.path.join(cls_dir, f), self.class_to_idx[cls]))
        print(f"  Loaded {len(self.samples)} images from {data_dir}")

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            image = Image.open(path).convert('RGB')
        except Exception:
            image = Image.new('RGB', (IMAGE_SIZE, IMAGE_SIZE), (200, 170, 150))
        image = augment_image(image, self.training)
        return to_tensor(image), torch.tensor(label, dtype=torch.long)


class ImprovedSkinCNN(nn.Module):
    def __init__(self, num_classes=8):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(True),
            nn.MaxPool2d(2, 2), nn.Dropout2d(0.25),

            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.MaxPool2d(2, 2), nn.Dropout2d(0.25),

            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(True),
            nn.MaxPool2d(2, 2), nn.Dropout2d(0.25),

            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(True),
            nn.MaxPool2d(2, 2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 4 * 4, 512), nn.BatchNorm1d(512), nn.ReLU(True), nn.Dropout(0.5),
            nn.Linear(512, 256), nn.ReLU(True), nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x): return self.classifier(self.features(x))


def train_model():
    print("Loading real skin disease dataset...")
    train_ds  = SkinDataset(REAL_DATA_DIR, training=True)
    class_names = train_ds.classes
    num_classes = len(class_names)
    print(f"Classes ({num_classes}): {class_names}")

    # Use test_set as validation if available
    if os.path.exists(TEST_DATA_DIR):
        print("Using real test set for validation...")
        val_ds = SkinDataset(TEST_DATA_DIR, training=False)
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
        val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        train_size   = len(train_ds)
        val_size     = len(val_ds)
    else:
        n = len(train_ds)
        train_size = int(0.8 * n)
        val_size   = n - train_size
        train_sub, val_sub = torch.utils.data.random_split(
            train_ds, [train_size, val_size], generator=torch.Generator().manual_seed(42))
        train_loader = DataLoader(train_sub, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
        val_loader   = DataLoader(val_sub,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"\nTrain: {train_size} | Val: {val_size}")

    model     = ImprovedSkinCNN(num_classes=num_classes).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', factor=0.5, patience=3)

    best_acc, best_wts = 0.0, copy.deepcopy(model.state_dict())
    train_accs, val_accs, train_losses, val_losses = [], [], [], []

    print(f"\n{'='*65}")
    print(f"Training {NUM_EPOCHS} epochs on {DEVICE} | Image size: {IMAGE_SIZE}px")
    print(f"{'='*65}")

    for epoch in range(NUM_EPOCHS):
        # ---- Train ----
        model.train()
        rl, rc = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out  = model(x)
            loss = criterion(out, y)
            _, p = torch.max(out, 1)
            loss.backward()
            optimizer.step()
            rl += loss.item() * x.size(0)
            rc += torch.sum(p == y.data)

        ta = rc.double() / train_size
        tl = rl / train_size

        # ---- Validate ----
        model.eval()
        vl, vc = 0.0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                out  = model(x)
                loss = criterion(out, y)
                _, p = torch.max(out, 1)
                vl += loss.item() * x.size(0)
                vc += torch.sum(p == y.data)

        va = vc.double() / val_size
        vl = vl / val_size

        train_accs.append(ta.item()); val_accs.append(va.item())
        train_losses.append(tl);       val_losses.append(vl)

        print(f"Epoch {epoch+1:2d}/{NUM_EPOCHS} | "
              f"Train Acc: {ta:.4f} | Val Acc: {va:.4f} | "
              f"LR: {optimizer.param_groups[0]['lr']:.5f}")

        scheduler.step(va)

        if va > best_acc:
            best_acc = va
            best_wts = copy.deepcopy(model.state_dict())
            print(f"  >> Best model saved (val acc: {best_acc:.4f})")

    model.load_state_dict(best_wts)
    print(f"\nBest Val Accuracy: {best_acc:.4f} ({best_acc*100:.1f}%)")

    # ---- Classification Report ----
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(DEVICE)
            _, p = torch.max(model(x), 1)
            all_preds.extend(p.cpu().numpy())
            all_labels.extend(y.numpy())

    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names, zero_division=0))

    # ---- Save Model ----
    os.makedirs(MODELS_DIR, exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'class_names': class_names,
        'class_name_map': CLASS_NAME_MAP,
        'image_size': IMAGE_SIZE
    }, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

    # ---- Plots ----
    os.makedirs(PLOTS_DIR, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(train_losses, label='Train Loss'); ax1.plot(val_losses, label='Val Loss')
    ax1.set_title('Loss'); ax1.legend(); ax1.grid(True)
    ax2.plot([a*100 for a in train_accs], label='Train Acc')
    ax2.plot([a*100 for a in val_accs],   label='Val Acc')
    ax2.set_title('Accuracy (%)'); ax2.legend(); ax2.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'training_curves.png'), dpi=150)
    plt.close()

    cm = confusion_matrix(all_labels, all_preds)
    short_names = [CLASS_NAME_MAP.get(c, c) for c in class_names]
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=short_names, yticklabels=short_names, ax=ax)
    ax.set_title('Confusion Matrix'); ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
    plt.xticks(rotation=30, ha='right'); plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'confusion_matrix.png'), dpi=150)
    plt.close()
    print("Plots saved.")


if __name__ == '__main__':
    train_model()
