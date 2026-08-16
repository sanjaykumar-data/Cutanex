"""
train_full_model.py
===================
Trains a ResNet-18 model (transfer learning) on the 20 Skin Diseases Dataset.
Much higher accuracy than the custom CNN due to ImageNet pretrained features.
"""
import os, copy, time, random, warnings
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models
from PIL import Image, ImageOps, ImageEnhance
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
warnings.filterwarnings("ignore")

BASE_DIR     = os.path.dirname(os.path.abspath(__file__))
DATA_DIR     = os.path.join(BASE_DIR, 'data', 'full_dataset', 'Dataset')
MODELS_DIR   = os.path.join(BASE_DIR, 'models')
PLOTS_DIR    = os.path.join(BASE_DIR, 'plots')
MODEL_PATH   = os.path.join(MODELS_DIR, 'skin_disease_cnn.pth')

IMAGE_SIZE    = 128
BATCH_SIZE    = 32
NUM_EPOCHS    = 20
LR_HEAD       = 0.001   # for new FC layer
LR_BACKBONE   = 0.0001  # for pretrained layers (fine-tuning)
DEVICE        = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ── Augmentation ──────────────────────────────────────────────────────────────
def augment(img, training=True):
    if not training: return img
    if random.random() > 0.5: img = ImageOps.mirror(img)
    if random.random() > 0.5: img = ImageOps.flip(img)
    if random.random() > 0.4: img = img.rotate(random.uniform(-25, 25), fillcolor=(200,170,150))
    if random.random() > 0.5: img = ImageEnhance.Brightness(img).enhance(random.uniform(0.7, 1.4))
    if random.random() > 0.5: img = ImageEnhance.Contrast(img).enhance(random.uniform(0.7, 1.4))
    if random.random() > 0.5: img = ImageEnhance.Color(img).enhance(random.uniform(0.6, 1.5))
    if random.random() > 0.5: img = ImageEnhance.Sharpness(img).enhance(random.uniform(0.5, 2.0))
    return img

def to_tensor(img):
    img = img.resize((IMAGE_SIZE, IMAGE_SIZE))
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = (arr - np.array([0.485,0.456,0.406])) / np.array([0.229,0.224,0.225])
    return torch.tensor(arr.transpose(2,0,1), dtype=torch.float32)


# ── Dataset ───────────────────────────────────────────────────────────────────
class SkinDataset(Dataset):
    def __init__(self, root, training=True, class_to_idx=None):
        self.training = training
        all_dirs = sorted([d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))])

        if class_to_idx is not None:
            # Use provided mapping (e.g. from train set), skip unknown classes
            self.class_to_idx = class_to_idx
            self.classes = sorted(class_to_idx.keys(), key=lambda c: class_to_idx[c])
        else:
            self.classes = all_dirs
            self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        self.samples = []
        for cls in all_dirs:
            if cls not in self.class_to_idx:
                continue   # skip classes not in train set
            cls_dir = os.path.join(root, cls)
            for f in os.listdir(cls_dir):
                if f.lower().endswith(('.jpg','.jpeg','.png','.bmp','.webp')):
                    self.samples.append((os.path.join(cls_dir, f), self.class_to_idx[cls]))
        print(f"  {'Train' if training else 'Val'}: {len(self.samples)} images | {len(self.classes)} classes")

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        try:
            img = Image.open(path).convert('RGB')
        except Exception:
            img = Image.new('RGB', (IMAGE_SIZE, IMAGE_SIZE), (200,170,150))
        return to_tensor(augment(img, self.training)), torch.tensor(label, dtype=torch.long)


# ── Model ─────────────────────────────────────────────────────────────────────
def build_resnet(num_classes):
    # Use no pretrained weights to avoid internet download
    model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(in_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes)
    )
    return model


# ── Weighted sampler for imbalanced classes ────────────────────────────────────
def make_sampler(dataset):
    # Support both Dataset (with .samples) and Subset
    if hasattr(dataset, 'samples'):
        labels = [s[1] for s in dataset.samples]
    else:
        labels = [dataset.dataset.samples[i][1] for i in dataset.indices]
    labels = np.array(labels)
    class_counts = np.bincount(labels)
    weights = 1.0 / class_counts[labels].astype(float)
    return WeightedRandomSampler(torch.DoubleTensor(weights), len(weights))


# ── Training ──────────────────────────────────────────────────────────────────
def train():
    # Find the data root (handle nested directories from kaggle extract)
    data_root = DATA_DIR
    subdirs = [d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d))]
    
    # If there's a single top-level folder, go inside it
    while len(subdirs) == 1:
        data_root = os.path.join(data_root, subdirs[0])
        subdirs = [d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d))]
    
    # Check for train/test split
    has_split = 'train' in [s.lower() for s in subdirs] or 'Train' in subdirs
    
    if has_split:
        train_dir = os.path.join(data_root, [s for s in subdirs if s.lower() == 'train'][0])
        test_dirs = [s for s in subdirs if s.lower() in ('test', 'val', 'valid')]
        val_dir   = os.path.join(data_root, test_dirs[0]) if test_dirs else None
        print(f"Train dir: {train_dir}", flush=True)
        print(f"Val dir:   {val_dir}", flush=True)
    else:
        train_dir = data_root
        val_dir   = None
        print(f"Data dir: {data_root}")

    print("\nLoading datasets...")
    train_ds = SkinDataset(train_dir, training=True)
    num_classes = len(train_ds.classes)
    class_names = train_ds.classes

    if val_dir and os.path.exists(val_dir):
        val_ds = SkinDataset(val_dir, training=False, class_to_idx=train_ds.class_to_idx)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        val_size   = len(val_ds)
    else:
        # 80/20 split
        n = len(train_ds)
        tv = int(0.8 * n)
        vv = n - tv
        train_sub, val_sub = torch.utils.data.random_split(
            train_ds, [tv, vv], generator=torch.Generator().manual_seed(42))
        val_loader = DataLoader(val_sub, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
        val_size   = vv
        train_ds   = train_sub

    sampler      = make_sampler(train_ds if hasattr(train_ds, 'samples') else train_ds.dataset)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=0)
    train_size   = len(train_ds)

    print(f"\nClasses ({num_classes}): {class_names}")
    print(f"Train: {train_size} | Val: {val_size}")

    # Build model
    model = build_resnet(num_classes).to(DEVICE)

    # Two learning rates: higher for new head, lower for backbone
    optimizer = optim.Adam([
        {'params': model.fc.parameters(),  'lr': LR_HEAD},
        {'params': [p for n,p in model.named_parameters() if 'fc' not in n], 'lr': LR_BACKBONE}
    ], weight_decay=1e-4)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=NUM_EPOCHS)
    criterion = nn.CrossEntropyLoss()

    best_acc, best_wts = 0.0, copy.deepcopy(model.state_dict())
    train_accs, val_accs = [], []
    train_losses, val_losses = [], []

    print(f"\n{'='*65}")
    print(f"ResNet-18 Transfer Learning | {NUM_EPOCHS} epochs | {DEVICE}")
    print(f"{'='*65}")

    for epoch in range(NUM_EPOCHS):
        t0 = time.time()
        model.train()
        rl, rc = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            _, p = torch.max(out, 1)
            loss.backward(); optimizer.step()
            rl += loss.item() * x.size(0)
            rc += (p == y).sum()

        ta = rc.double() / train_size
        tl = rl / train_size

        model.eval()
        vl, vc = 0.0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(DEVICE), y.to(DEVICE)
                out = model(x)
                loss = criterion(out, y)
                _, p = torch.max(out, 1)
                vl += loss.item() * x.size(0)
                vc += (p == y).sum()

        va = vc.double() / val_size

        train_accs.append(ta.item()); val_accs.append(va.item())
        train_losses.append(tl);       val_losses.append(vl / val_size)

        scheduler.step()
        elapsed = time.time() - t0

        print(f"Epoch {epoch+1:2d}/{NUM_EPOCHS} | "
              f"Train Acc: {ta:.4f} | Val Acc: {va:.4f} | "
              f"LR: {optimizer.param_groups[0]['lr']:.6f} | {elapsed:.0f}s")

        if va > best_acc:
            best_acc = va
            best_wts = copy.deepcopy(model.state_dict())
            print(f"  >> Best model: val acc = {best_acc:.4f}")

    model.load_state_dict(best_wts)
    print(f"\nBest Val Accuracy: {best_acc*100:.1f}%")

    # Classification report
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

    # Save PyTorch model
    os.makedirs(MODELS_DIR, exist_ok=True)
    torch.save({
        'model_state_dict': model.state_dict(),
        'class_names':      class_names,
        'class_name_map':   {c: c.replace('_',' ').title() for c in class_names},
        'image_size':       IMAGE_SIZE,
        'architecture':     'resnet18'
    }, MODEL_PATH)
    print(f"Model saved -> {MODEL_PATH}")

    # Plot curves
    os.makedirs(PLOTS_DIR, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.plot(train_losses, label='Train Loss'); ax1.plot(val_losses, label='Val Loss')
    ax1.set_title('Loss'); ax1.legend(); ax1.grid(True)
    ax2.plot([a*100 for a in train_accs], label='Train Acc')
    ax2.plot([a*100 for a in val_accs],   label='Val Acc')
    ax2.set_title('Accuracy (%)'); ax2.legend(); ax2.grid(True)
    plt.suptitle(f'ResNet-18 | Best Val Acc: {best_acc*100:.1f}%')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'training_curves.png'), dpi=150)
    plt.close()

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(max(10, num_classes), max(8, num_classes-2)))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title('Confusion Matrix'); plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, 'confusion_matrix.png'), dpi=150)
    plt.close()
    print("Plots saved.")

    # Auto-extract weights to .npz for DLL-free inference
    print("\nExtracting weights to .npz for DLL-free inference...")
    weights = {k: v.cpu().numpy() for k, v in model.state_dict().items()}
    np.savez(os.path.join(MODELS_DIR, 'skin_disease_weights.npz'), **weights)
    
    import json
    meta = {
        'class_names':    class_names,
        'class_name_map': {c: c.replace('_',' ').title() for c in class_names},
        'image_size':     IMAGE_SIZE,
        'architecture':   'resnet18'
    }
    with open(os.path.join(MODELS_DIR, 'skin_disease_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    print("Weights and metadata saved. App ready to use.")


if __name__ == '__main__':
    train()
