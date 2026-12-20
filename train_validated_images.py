"""Offline image fine-tuning, requiring deidentified and permission-cleared data.

CSV columns: image_path,label,patient_id. Patient IDs must be pseudonymous.
The held-out groups are untouched during training. This is a research baseline,
not a clinically validated device. Run outside Vercel on an approved GPU/CPU.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import classification_report, balanced_accuracy_score
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

class ImageDataset(Dataset):
    def __init__(self, records, labels, transform, root):
        self.records = records.reset_index(drop=True)
        self.labels = labels
        self.transform = transform
        self.root = root
    def __len__(self):
        return len(self.records)
    def __getitem__(self, index):
        row = self.records.iloc[index]
        path = (self.root / row.image_path).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Image paths must be within the dataset folder.")
        with Image.open(path) as img:
            sample = self.transform(img.convert("RGB"))
        return sample, self.labels[row.label]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--output", type=Path, default=Path("research_artifacts"))
    parser.add_argument("--pretrained", action="store_true", help="Use torchvision ImageNet weights if available.")
    args = parser.parse_args()
    torch.manual_seed(42)
    frame = pd.read_csv(args.manifest, dtype=str)
    required = {"image_path", "label", "patient_id"}
    if not required.issubset(frame.columns) or frame[list(required)].isna().any().any():
        raise ValueError("Manifest requires image_path, label and patient_id on every row.")
    if frame.image_path.duplicated().any() or frame.patient_id.nunique() < 10:
        raise ValueError("Require unique image paths and at least ten patient groups.")
    import hashlib
    root = args.manifest.resolve().parent
    hashes = []
    for name in frame.image_path:
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Image path leaves dataset folder.")
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
    if len(set(hashes)) != len(hashes):
        raise ValueError("Exact duplicate images present; deduplicate before splitting.")
    labels = {s:i for i,s in enumerate(sorted(frame.label.unique()))}
    if len(labels) < 2:
        raise ValueError("At least two classes are required.")
    train, hold = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42).split(frame, groups=frame.patient_id))
    for subset in (train, hold):
        if set(frame.iloc[subset].label) != set(labels):
            raise ValueError("All classes must be represented in the patient-separated train and test sets.")
    assert not set(frame.iloc[train].patient_id) & set(frame.iloc[hold].patient_id)
    preprocess = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
                                     transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    augment = transforms.Compose([transforms.RandomResizedCrop(224, scale=(.8,1)), transforms.RandomHorizontalFlip(),
                                  transforms.ToTensor(), transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    train_loader = DataLoader(ImageDataset(frame.iloc[train],labels,augment,root), batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(ImageDataset(frame.iloc[hold],labels,preprocess,root), batch_size=args.batch_size)
    weights = models.EfficientNet_B0_Weights.DEFAULT if args.pretrained else None
    model = models.efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(labels))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    counts = frame.iloc[train].label.value_counts()
    class_weight = torch.tensor([1/counts[label] for label in labels], dtype=torch.float32, device=device)
    loss_fn = nn.CrossEntropyLoss(weight=class_weight / class_weight.mean())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4 if args.pretrained else 3e-4)
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for x,y in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
            total += loss.item()
        print(f"Epoch {epoch+1}: train loss {total/len(train_loader):.4f}")
    model.eval()
    truth, pred = [], []
    with torch.no_grad():
        for x,y in test_loader:
            pred.extend(model(x.to(device)).argmax(1).cpu().tolist())
            truth.extend(y.tolist())
    args.output.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.output/"efficientnet_research.pt")
    metrics = {"train_images":len(train), "held_out_images":len(hold),
               "patient_overlap":0, "exact_duplicate_images":0,
               "balanced_accuracy":float(balanced_accuracy_score(truth,pred)),
               "classification_report":classification_report(truth,pred,labels=list(labels.values()),target_names=list(labels),output_dict=True,zero_division=0),
               "class_names":list(labels), "clinical_validation":False}
    (args.output/"evaluation.json").write_text(json.dumps(metrics,indent=2))
    print("Research artifacts saved. Do not use for patient diagnosis.")

if __name__ == "__main__":
    main()
