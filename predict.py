"""
predict.py — Pure NumPy/PIL inference. Zero torch or DLL dependencies.
Uses extracted .npz weights + NumPy CNN for image classification.
Uses joblib Random Forest for symptom prediction.
"""
import os, json
import numpy as np
import joblib
import pandas as pd
from PIL import Image

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
NPZ_PATH  = os.path.join(BASE_DIR, 'models', 'skin_disease_weights.npz')
META_PATH = os.path.join(BASE_DIR, 'models', 'skin_disease_meta.json')

# ═══════════════════════════════════════════════════════════
# NumPy CNN forward pass (mirrors ImprovedSkinCNN exactly)
# ═══════════════════════════════════════════════════════════

def _relu(x):
    return np.maximum(0, x)

def _conv2d(x, W, b, padding=1):
    """x: (C,H,W), W: (F,C,kH,kW), b: (F,) -> (F,H,W)"""
    F, C, kH, kW = W.shape
    H, Ww = x.shape[1], x.shape[2]
    if padding > 0:
        x = np.pad(x, ((0,0),(padding,padding),(padding,padding)), mode='constant')
    Hout = x.shape[1] - kH + 1
    Wout = x.shape[2] - kW + 1
    out  = np.zeros((F, Hout, Wout), dtype=np.float32)
    for f in range(F):
        for c in range(C):
            for i in range(kH):
                for j in range(kW):
                    out[f] += W[f,c,i,j] * x[c, i:i+Hout, j:j+Wout]
        out[f] += b[f]
    return out

def _batch_norm(x, gamma, beta, running_mean, running_var, eps=1e-5):
    """Inference-time BN: x can be (C,H,W) or (C,)"""
    if x.ndim == 3:
        rm = running_mean[:, None, None]
        rv = running_var[:, None, None]
        g  = gamma[:, None, None]
        b  = beta[:, None, None]
    else:
        rm, rv, g, b = running_mean, running_var, gamma, beta
    return g * (x - rm) / np.sqrt(rv + eps) + b

def _maxpool2d(x, k=2, stride=2):
    """x: (C,H,W)"""
    C, H, W = x.shape
    Ho, Wo  = H // stride, W // stride
    out     = np.zeros((C, Ho, Wo), dtype=np.float32)
    for i in range(Ho):
        for j in range(Wo):
            out[:, i, j] = x[:, i*stride:i*stride+k, j*stride:j*stride+k].max(axis=(1,2))
    return out

def _linear(x, W, b):
    return W @ x + b

def _softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


class NumpyCNN:
    """ImprovedSkinCNN forward pass in NumPy."""

    def __init__(self, weights):
        w = weights

        # Features block
        self.f0w  = w['features.0.weight'].astype(np.float32)
        self.f0b  = w['features.0.bias'].astype(np.float32)
        self.f1g  = w['features.1.weight'].astype(np.float32)
        self.f1b  = w['features.1.bias'].astype(np.float32)
        self.f1rm = w['features.1.running_mean'].astype(np.float32)
        self.f1rv = w['features.1.running_var'].astype(np.float32)

        self.f3w  = w['features.3.weight'].astype(np.float32)
        self.f3b  = w['features.3.bias'].astype(np.float32)
        self.f4g  = w['features.4.weight'].astype(np.float32)
        self.f4b  = w['features.4.bias'].astype(np.float32)
        self.f4rm = w['features.4.running_mean'].astype(np.float32)
        self.f4rv = w['features.4.running_var'].astype(np.float32)

        self.f8w  = w['features.8.weight'].astype(np.float32)
        self.f8b  = w['features.8.bias'].astype(np.float32)
        self.f9g  = w['features.9.weight'].astype(np.float32)
        self.f9b  = w['features.9.bias'].astype(np.float32)
        self.f9rm = w['features.9.running_mean'].astype(np.float32)
        self.f9rv = w['features.9.running_var'].astype(np.float32)

        self.f11w  = w['features.11.weight'].astype(np.float32)
        self.f11b  = w['features.11.bias'].astype(np.float32)
        self.f12g  = w['features.12.weight'].astype(np.float32)
        self.f12b  = w['features.12.bias'].astype(np.float32)
        self.f12rm = w['features.12.running_mean'].astype(np.float32)
        self.f12rv = w['features.12.running_var'].astype(np.float32)

        self.f16w  = w['features.16.weight'].astype(np.float32)
        self.f16b  = w['features.16.bias'].astype(np.float32)
        self.f17g  = w['features.17.weight'].astype(np.float32)
        self.f17b  = w['features.17.bias'].astype(np.float32)
        self.f17rm = w['features.17.running_mean'].astype(np.float32)
        self.f17rv = w['features.17.running_var'].astype(np.float32)

        self.f19w  = w['features.19.weight'].astype(np.float32)
        self.f19b  = w['features.19.bias'].astype(np.float32)
        self.f20g  = w['features.20.weight'].astype(np.float32)
        self.f20b  = w['features.20.bias'].astype(np.float32)
        self.f20rm = w['features.20.running_mean'].astype(np.float32)
        self.f20rv = w['features.20.running_var'].astype(np.float32)

        self.f24w  = w['features.24.weight'].astype(np.float32)
        self.f24b  = w['features.24.bias'].astype(np.float32)
        self.f25g  = w['features.25.weight'].astype(np.float32)
        self.f25b  = w['features.25.bias'].astype(np.float32)
        self.f25rm = w['features.25.running_mean'].astype(np.float32)
        self.f25rv = w['features.25.running_var'].astype(np.float32)

        # Classifier
        self.c1w  = w['classifier.1.weight'].astype(np.float32)
        self.c1b  = w['classifier.1.bias'].astype(np.float32)
        self.c2g  = w['classifier.2.weight'].astype(np.float32)
        self.c2b  = w['classifier.2.bias'].astype(np.float32)
        self.c2rm = w['classifier.2.running_mean'].astype(np.float32)
        self.c2rv = w['classifier.2.running_var'].astype(np.float32)

        self.c5w  = w['classifier.5.weight'].astype(np.float32)
        self.c5b  = w['classifier.5.bias'].astype(np.float32)
        self.c8w  = w['classifier.8.weight'].astype(np.float32)
        self.c8b  = w['classifier.8.bias'].astype(np.float32)

    def forward(self, x):
        """x: (3, H, W) float32"""
        # Block 1
        x = _relu(_batch_norm(_conv2d(x, self.f0w, self.f0b), self.f1g, self.f1b, self.f1rm, self.f1rv))
        x = _relu(_batch_norm(_conv2d(x, self.f3w, self.f3b), self.f4g, self.f4b, self.f4rm, self.f4rv))
        x = _maxpool2d(x)
        # Block 2
        x = _relu(_batch_norm(_conv2d(x, self.f8w, self.f8b), self.f9g, self.f9b, self.f9rm, self.f9rv))
        x = _relu(_batch_norm(_conv2d(x, self.f11w, self.f11b), self.f12g, self.f12b, self.f12rm, self.f12rv))
        x = _maxpool2d(x)
        # Block 3
        x = _relu(_batch_norm(_conv2d(x, self.f16w, self.f16b), self.f17g, self.f17b, self.f17rm, self.f17rv))
        x = _relu(_batch_norm(_conv2d(x, self.f19w, self.f19b), self.f20g, self.f20b, self.f20rm, self.f20rv))
        x = _maxpool2d(x)
        # Block 4
        x = _relu(_batch_norm(_conv2d(x, self.f24w, self.f24b), self.f25g, self.f25b, self.f25rm, self.f25rv))
        x = _maxpool2d(x)
        # Classifier
        x = x.flatten()
        x = _relu(_batch_norm(_linear(x, self.c1w, self.c1b), self.c2g, self.c2b, self.c2rm, self.c2rv))
        x = _relu(_linear(x, self.c5w, self.c5b))
        x = _linear(x, self.c8w, self.c8b)
        return _softmax(x)


# ── Singleton loader ───────────────────────────────────────
_model = None
_meta  = None

def _load_model():
    global _model, _meta
    if _model is None:
        if not os.path.exists(NPZ_PATH):
            raise FileNotFoundError(f"Weights not found: {NPZ_PATH}. Run extract_weights.py first.")
        weights = dict(np.load(NPZ_PATH))
        _model  = NumpyCNN(weights)
        with open(META_PATH) as f:
            _meta = json.load(f)
    return _model, _meta


# ── Image preprocessing ────────────────────────────────────
def _preprocess(image_input, image_size=64):
    if isinstance(image_input, str):
        image = Image.open(image_input).convert('RGB')
    else:
        image = image_input.convert('RGB')
    image = image.resize((image_size, image_size))
    arr   = np.array(image, dtype=np.float32) / 255.0
    arr   = (arr - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    return arr.transpose(2, 0, 1).astype(np.float32)   # CHW


# ── Public API ─────────────────────────────────────────────
def predict_from_image(image_input):
    try:
        model, meta = _load_model()
    except FileNotFoundError as e:
        print(e)
        return None

    class_names    = meta['class_names']
    class_name_map = meta.get('class_name_map', {})
    image_size     = meta.get('image_size', 64)

    arr   = _preprocess(image_input, image_size)
    probs = model.forward(arr)

    idx   = int(np.argmax(probs))
    label = class_names[idx]
    name  = class_name_map.get(label, label)
    conf  = round(float(probs[idx]) * 100, 2)

    return {
        'class_label':       label,
        'class_name':        name,
        'confidence':        conf,
        'all_probabilities': {class_names[i]: round(float(probs[i])*100, 2) for i in range(len(class_names))}
    }


# ── Symptom model ──────────────────────────────────────────
_symptom_model    = None
_symptom_features = None

def _load_symptom():
    global _symptom_model, _symptom_features
    if _symptom_model is None:
        path = os.path.join(BASE_DIR, 'models', 'disease_model.joblib')
        data = joblib.load(path)
        if isinstance(data, dict):
            _symptom_model    = data['model']
            _symptom_features = data['features']
        else:
            _symptom_model    = data
            _symptom_features = ['itching','rash','skin_peeling','dry_skin','fever','redness']
    return _symptom_model, _symptom_features


def predict_disease(symptoms_dict):
    try:
        model, features = _load_symptom()
    except Exception as e:
        print(f"Symptom model error: {e}")
        return None
    row = [symptoms_dict.get(f, 0) for f in features]
    X   = pd.DataFrame([row], columns=features)
    return model.predict(X)[0]


def get_symptom_features():
    try:
        _, features = _load_symptom()
        return features
    except Exception:
        return ['itching','rash','skin_peeling','dry_skin','fever','redness']
