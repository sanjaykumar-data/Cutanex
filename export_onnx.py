"""
Export the trained PyTorch CNN model to ONNX format.
Run this once from command line: python export_onnx.py
After this, the Streamlit app uses onnxruntime (no torch DLL needed).
"""
import torch
import torch.nn as nn
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'skin_disease_cnn.pth')
ONNX_PATH  = os.path.join(BASE_DIR, 'models', 'skin_disease_cnn.onnx')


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

    def forward(self, x):
        return self.classifier(self.features(x))


def export():
    print(f"Loading checkpoint from {MODEL_PATH}...")
    ckpt = torch.load(MODEL_PATH, map_location='cpu', weights_only=False)

    class_names    = ckpt['class_names']
    class_name_map = ckpt.get('class_name_map', {})
    image_size     = ckpt.get('image_size', 64)
    num_classes    = len(class_names)

    model = ImprovedSkinCNN(num_classes=num_classes)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # Dummy input: batch=1, channels=3, H=image_size, W=image_size
    dummy_input = torch.randn(1, 3, image_size, image_size)

    print(f"Exporting to ONNX: {ONNX_PATH}")
    torch.onnx.export(
        model,
        dummy_input,
        ONNX_PATH,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch_size'}, 'output': {0: 'batch_size'}}
    )

    # Save metadata alongside the ONNX file
    import json
    meta = {
        'class_names':    class_names,
        'class_name_map': class_name_map,
        'image_size':     image_size
    }
    meta_path = ONNX_PATH.replace('.onnx', '_meta.json')
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)

    print(f"Metadata saved to {meta_path}")
    print(f"\nDone! ONNX model exported successfully.")
    print(f"Classes: {class_names}")


if __name__ == '__main__':
    export()
