import streamlit as st
import numpy as np
import pandas as pd
import joblib
from PIL import Image
import os
import json
import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ==============================================================================
# PREDICT LOGIC (Merged from predict.py)
# ==============================================================================

NPZ_PATH  = os.path.join(BASE_DIR, 'models', 'skin_disease_weights.npz')
META_PATH = os.path.join(BASE_DIR, 'models', 'skin_disease_meta.json')

def _relu(x):
    return np.maximum(0, x)

def _conv2d(x, W, b, padding=1):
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
    if x.ndim == 3:
        rm = running_mean[:, None, None]
        rv = running_var[:, None, None]
        g  = gamma[:, None, None]
        b  = beta[:, None, None]
    else:
        rm, rv, g, b = running_mean, running_var, gamma, beta
    return g * (x - rm) / np.sqrt(rv + eps) + b

def _maxpool2d(x, k=2, stride=2):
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
    def __init__(self, weights):
        w = weights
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
        x = _relu(_batch_norm(_conv2d(x, self.f0w, self.f0b), self.f1g, self.f1b, self.f1rm, self.f1rv))
        x = _relu(_batch_norm(_conv2d(x, self.f3w, self.f3b), self.f4g, self.f4b, self.f4rm, self.f4rv))
        x = _maxpool2d(x)
        x = _relu(_batch_norm(_conv2d(x, self.f8w, self.f8b), self.f9g, self.f9b, self.f9rm, self.f9rv))
        x = _relu(_batch_norm(_conv2d(x, self.f11w, self.f11b), self.f12g, self.f12b, self.f12rm, self.f12rv))
        x = _maxpool2d(x)
        x = _relu(_batch_norm(_conv2d(x, self.f16w, self.f16b), self.f17g, self.f17b, self.f17rm, self.f17rv))
        x = _relu(_batch_norm(_conv2d(x, self.f19w, self.f19b), self.f20g, self.f20b, self.f20rm, self.f20rv))
        x = _maxpool2d(x)
        x = _relu(_batch_norm(_conv2d(x, self.f24w, self.f24b), self.f25g, self.f25b, self.f25rm, self.f25rv))
        x = _maxpool2d(x)
        x = x.flatten()
        x = _relu(_batch_norm(_linear(x, self.c1w, self.c1b), self.c2g, self.c2b, self.c2rm, self.c2rv))
        x = _relu(_linear(x, self.c5w, self.c5b))
        x = _linear(x, self.c8w, self.c8b)
        return _softmax(x)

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

def _preprocess(image_input, image_size=64):
    if isinstance(image_input, str):
        image = Image.open(image_input).convert('RGB')
    else:
        image = image_input.convert('RGB')
    image = image.resize((image_size, image_size))
    arr   = np.array(image, dtype=np.float32) / 255.0
    arr   = (arr - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    return arr.transpose(2, 0, 1).astype(np.float32)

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


# ==============================================================================
# UI LOGIC (Merged from app.py)
# ==============================================================================

CLASS_NAME_MAP = {
    'BA- cellulitis':            'Cellulitis',
    'BA-impetigo':               'Impetigo',
    'FU-athlete-foot':           'Athlete\'s Foot',
    'FU-nail-fungus':            'Nail Fungus',
    'FU-ringworm':               'Ringworm',
    'PA-cutaneous-larva-migrans':'Cutaneous Larva Migrans',
    'VI-chickenpox':             'Chickenpox',
    'VI-shingles':               'Shingles',
}

DISEASE_INFO = {
    'Cellulitis':              {'desc': 'Bacterial skin infection causing redness, swelling and pain.', 'severity': 'high', 'action': 'Requires immediate antibiotic treatment.'},
    'Impetigo':                {'desc': 'Contagious bacterial infection causing blisters and sores.', 'severity': 'med', 'action': 'Topical or oral antibiotics.'},
    'Athlete\'s Foot':         {'desc': 'Fungal infection between toes causing itching and burning.', 'severity': 'low', 'action': 'Antifungal creams and keep area dry.'},
    'Nail Fungus':             {'desc': 'Fungal infection of nails causing discoloration.', 'severity': 'low', 'action': 'Antifungal lacquers or oral meds.'},
    'Ringworm':                {'desc': 'Fungal infection causing ring-shaped, scaly rash.', 'severity': 'med', 'action': 'Antifungal creams.'},
    'Cutaneous Larva Migrans': {'desc': 'Hookworm larvae migrating under the skin.', 'severity': 'med', 'action': 'Anti-parasitic medication.'},
    'Chickenpox':              {'desc': 'Viral disease causing itchy, blister-like rash.', 'severity': 'high', 'action': 'Antiviral meds and isolation.'},
    'Shingles':                {'desc': 'Viral infection causing painful rash (varicella-zoster).', 'severity': 'high', 'action': 'Antivirals and pain management.'},
    'Eczema':                  {'desc': 'Chronic inflammatory condition causing dry, itchy patches.', 'severity': 'med', 'action': 'Moisturizers and topical steroids.'},
    'Psoriasis':               {'desc': 'Autoimmune condition causing rapid skin cell build-up.', 'severity': 'med', 'action': 'Topical treatments and phototherapy.'},
    'Fungal Infection':        {'desc': 'Fungal infection causing itching, scaling, and redness.', 'severity': 'low', 'action': 'Antifungal treatments.'},
    'Contact Dermatitis':      {'desc': 'Skin inflammation from allergen or irritant contact.', 'severity': 'low', 'action': 'Avoid trigger and use hydrocortisone.'},
}

def init_state():
    if "history" not in st.session_state:
        st.session_state.history = []

def add_to_history(entry_type, details, result, confidence=None):
    st.session_state.history.append({
        'timestamp': datetime.datetime.now().strftime("%Y-%m-%d %H:%M"),
        'type': entry_type,
        'details': details,
        'result': result,
        'confidence': confidence
    })

def inject_premium_css():
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
        
        /* Reset and Global Styles */
        .stApp {
            background-color: #090B10;
            color: #E2E8F0;
            font-family: 'Inter', sans-serif;
        }
        
        /* Hide Default Streamlit Chrome */
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        header {visibility: hidden;}
        .block-container {
            padding: 3rem 2rem !important;
            max-width: 1200px;
        }

        /* Typography */
        h1, h2, h3, h4, p, span, label {
            font-family: 'Inter', sans-serif !important;
        }
        h1, h2, h3 {
            color: #F8FAFC !important;
            font-weight: 600 !important;
            letter-spacing: -0.02em;
        }

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {
            border-bottom: 1px solid #1E293B;
            gap: 32px;
            margin-bottom: 2rem;
        }
        .stTabs [data-baseweb="tab"] {
            color: #64748B;
            background: transparent;
            font-weight: 500;
            font-size: 1rem;
            padding: 12px 4px;
            transition: color 0.2s ease;
        }
        .stTabs [data-baseweb="tab"]:hover {
            color: #94A3B8;
        }
        .stTabs [aria-selected="true"] {
            color: #38BDF8 !important;
            border-bottom: 2px solid #38BDF8 !important;
            background: transparent !important;
        }

        /* Buttons */
        .stButton>button {
            background: #2563EB !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 8px !important;
            padding: 0.75rem 1.5rem !important;
            font-weight: 500 !important;
            transition: all 0.2s ease !important;
            width: 100%;
        }
        .stButton>button:hover {
            background: #3B82F6 !important;
            box-shadow: 0 4px 12px rgba(37, 99, 235, 0.2) !important;
            transform: translateY(-1px);
        }

        /* File Uploader */
        [data-testid="stFileUploadDropzone"] {
            background-color: #0F172A !important;
            border: 1.5px dashed #334155 !important;
            border-radius: 12px !important;
            padding: 3rem 2rem !important;
            transition: all 0.2s ease;
        }
        [data-testid="stFileUploadDropzone"]:hover {
            background-color: #1E293B !important;
            border-color: #38BDF8 !important;
        }

        /* Metrics */
        [data-testid="stMetricValue"] {
            color: #F8FAFC !important;
            font-size: 2.5rem !important;
            font-weight: 700 !important;
            letter-spacing: -0.03em !important;
        }
        [data-testid="stMetricLabel"] {
            color: #64748B !important;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            font-weight: 500;
            font-size: 0.8rem;
        }

        /* Checkboxes as Pills */
        [data-testid="stCheckbox"] {
            background: #0F172A;
            border: 1px solid #1E293B;
            padding: 12px 16px;
            border-radius: 8px;
            transition: all 0.2s ease;
            margin-bottom: 12px;
        }
        [data-testid="stCheckbox"]:hover {
            border-color: #38BDF8;
            background: #1E293B;
        }

        /* Premium HTML Cards */
        .premium-card {
            background: #0F172A;
            border: 1px solid #1E293B;
            border-radius: 16px;
            padding: 24px;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
            margin-bottom: 1.5rem;
        }
        .premium-badge {
            display: inline-block;
            padding: 4px 12px;
            border-radius: 9999px;
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }
        
        .badge-high { background: rgba(239, 68, 68, 0.1); color: #F87171; }
        .badge-med { background: rgba(245, 158, 11, 0.1); color: #FBBF24; }
        .badge-low { background: rgba(16, 185, 129, 0.1); color: #34D399; }
        .badge-info { background: rgba(56, 189, 248, 0.1); color: #38BDF8; }

        /* Progress Bars */
        .stProgress > div > div > div > div {
            background-color: #38BDF8 !important;
            border-radius: 9999px !important;
        }
    </style>
    """, unsafe_allow_html=True)

def render_header():
    st.markdown("""
    <div style="margin-bottom: 3rem; border-bottom: 1px solid #1E293B; padding-bottom: 1.5rem;">
        <h1 style="font-size: 2rem; margin-bottom: 0.5rem; color: #F8FAFC;">Clinical Dermatology AI</h1>
        <p style="color: #64748B; margin: 0; font-size: 1rem; font-weight: 400;">Advanced diagnostic imaging and symptom analysis platform.</p>
    </div>
    """, unsafe_allow_html=True)

def main():
    st.set_page_config(page_title="Clinical AI Platform", layout="wide", initial_sidebar_state="collapsed")
    init_state()
    inject_premium_css()
    render_header()

    tab1, tab2, tab3 = st.tabs(["Imaging Diagnostics", "Symptom Analysis", "Patient History"])

    # ─────────────────────────────────────────────────────
    # TAB 1: IMAGING
    # ─────────────────────────────────────────────────────
    with tab1:
        st.markdown("<h3 style='margin-bottom: 1.5rem; font-size: 1.25rem;'>Visual Assessment</h3>", unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader("Upload dermatological scan", type=['jpg', 'jpeg', 'png', 'webp'], label_visibility="collapsed")
        
        if uploaded_file:
            image = Image.open(uploaded_file)
            col1, col2 = st.columns([1, 1.2], gap="large")

            with col1:
                st.markdown("<div class='premium-card' style='padding: 12px;'>", unsafe_allow_html=True)
                st.image(image, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

            with col2:
                with st.spinner("Analyzing image features..."):
                    result = predict_from_image(image)

                if result:
                    label = result['class_label']
                    name  = CLASS_NAME_MAP.get(label, result['class_name'])
                    conf  = result['confidence']
                    
                    if not st.session_state.history or st.session_state.history[-1]['result'] != name or st.session_state.history[-1]['type'] != 'Imaging':
                        add_to_history('Imaging', uploaded_file.name, name, f"{conf}%")

                    info = DISEASE_INFO.get(name, {'desc': 'Clinical assessment required.', 'severity': 'low', 'action': 'Consult specialist.'})
                    sev_class = f"badge-{info['severity']}"
                    
                    st.markdown(f"""
                    <div class="premium-card">
                        <div style="display: flex; justify-content: space-between; align-items: start; margin-bottom: 1rem;">
                            <span class="premium-badge {sev_class}">Severity: {info['severity']}</span>
                            <span class="premium-badge badge-info">{conf}% Confidence</span>
                        </div>
                        <h2 style="font-size: 2rem; margin: 0 0 0.5rem 0;">{name}</h2>
                        <p style="color: #94A3B8; font-size: 1rem; line-height: 1.5; margin: 0;">{info['desc']}</p>
                    </div>
                    
                    <div class="premium-card" style="padding: 20px;">
                        <h4 style="font-size: 0.875rem; color: #64748B; text-transform: uppercase; margin: 0 0 0.5rem 0;">Recommended Protocol</h4>
                        <p style="color: #E2E8F0; margin: 0;">{info['action']}</p>
                    </div>
                    """, unsafe_allow_html=True)

                    st.markdown("<h4 style='font-size: 1rem; margin: 2rem 0 1rem 0;'>Differential Diagnosis</h4>", unsafe_allow_html=True)
                    
                    sorted_probs = sorted(result['all_probabilities'].items(), key=lambda x: x[1], reverse=True)[:4]
                    for lbl, prob in sorted_probs:
                        display = CLASS_NAME_MAP.get(lbl, lbl)
                        st.progress(prob / 100, text=f"{display} ({prob}%)")
                else:
                    st.error("Analysis engine unavailable.")

    # ─────────────────────────────────────────────────────
    # TAB 2: SYMPTOMS
    # ─────────────────────────────────────────────────────
    with tab2:
        st.markdown("<h3 style='margin-bottom: 1.5rem; font-size: 1.25rem;'>Reported Symptoms</h3>", unsafe_allow_html=True)

        model_features = get_symptom_features()
        all_symptom_labels = {
            'itching':      'Itching (Pruritus)',
            'rash':         'Rash / Erythema',
            'skin_peeling': 'Skin Peeling',
            'dry_skin':     'Dry Skin',
            'fever':        'Fever',
            'redness':      'Redness',
            'blisters':     'Blisters / Vesicles',
            'pain':         'Pain / Tenderness',
            'spreading':    'Rapid Spreading',
            'odor':         'Unusual Odor',
            'scaling':      'Scaling / Flaking',
            'swelling':     'Swelling (Edema)',
        }

        cols = st.columns(3)
        symptom_vals = {}
        items = [(k, v) for k, v in all_symptom_labels.items() if k in model_features]
        
        for i, (key, label) in enumerate(items):
            with cols[i % 3]:
                symptom_vals[key] = int(st.checkbox(label, key=f"sym_{key}"))

        active_symptoms = [all_symptom_labels[k] for k, v in symptom_vals.items() if v == 1]
        
        if sum(symptom_vals.values()) > 0:
            st.markdown("<div style='height: 2rem;'></div>", unsafe_allow_html=True)
            colA, colB = st.columns([1, 1], gap="large")
            
            with colA:
                prediction = predict_disease(symptom_vals)
                if prediction:
                    info = DISEASE_INFO.get(prediction, {'desc': 'Assessment required.', 'severity': 'low', 'action': 'Monitor.'})
                    sev_class = f"badge-{info['severity']}"
                    
                    st.markdown(f"""
                    <div class="premium-card">
                        <span class="premium-badge {sev_class}" style="margin-bottom: 1rem;">Severity: {info['severity']}</span>
                        <h2 style="font-size: 2rem; margin: 0 0 0.5rem 0;">{prediction}</h2>
                        <p style="color: #94A3B8; font-size: 1rem; line-height: 1.5; margin: 0;">{info['desc']}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    log_details = ", ".join(active_symptoms)
                    if not st.session_state.history or st.session_state.history[-1]['result'] != prediction or st.session_state.history[-1]['details'] != log_details:
                        add_to_history('Symptoms', log_details, prediction, 'N/A')

            with colB:
                if prediction:
                    st.markdown(f"""
                    <div class="premium-card" style="padding: 24px;">
                        <h4 style="font-size: 0.875rem; color: #64748B; text-transform: uppercase; margin: 0 0 0.5rem 0;">Recommended Action</h4>
                        <p style="color: #E2E8F0; margin-bottom: 1.5rem;">{info['action']}</p>
                        
                        <h4 style="font-size: 0.875rem; color: #64748B; text-transform: uppercase; margin: 0 0 0.5rem 0;">Active Indicators</h4>
                        <ul style="color: #94A3B8; padding-left: 1.2rem; margin: 0;">
                            {''.join(f'<li>{s}</li>' for s in active_symptoms)}
                        </ul>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style='text-align: center; color: #64748B; padding: 4rem; border: 1.5px dashed #1E293B; border-radius: 12px; margin-top: 2rem;'>
                Select active patient symptoms above to generate clinical assessment.
            </div>
            """, unsafe_allow_html=True)

    # ─────────────────────────────────────────────────────
    # TAB 3: HISTORY
    # ─────────────────────────────────────────────────────
    with tab3:
        st.markdown("<h3 style='margin-bottom: 1.5rem; font-size: 1.25rem;'>Patient Session History</h3>", unsafe_allow_html=True)
        
        if not st.session_state.history:
            st.markdown("<p style='color: #64748B;'>No diagnostic records in current session.</p>", unsafe_allow_html=True)
        else:
            for item in reversed(st.session_state.history):
                is_imaging = item['type'] == 'Imaging'
                badge_class = "badge-info" if is_imaging else "badge-med"
                
                st.markdown(f"""
                <div class="premium-card" style="padding: 1.5rem; margin-bottom: 1rem;">
                    <div style="display: flex; justify-content: space-between; margin-bottom: 0.5rem;">
                        <span class="premium-badge {badge_class}">{item['type']}</span>
                        <span style="color: #64748B; font-size: 0.875rem;">{item['timestamp']}</span>
                    </div>
                    <h4 style="color: #F8FAFC; margin: 0 0 0.5rem 0; font-size: 1.25rem;">{item['result']}</h4>
                    <p style="color: #94A3B8; margin: 0; font-size: 0.9rem;">Inputs: {item['details']}</p>
                    {f'<p style="color: #64748B; margin: 0.25rem 0 0 0; font-size: 0.875rem;">Confidence: {item["confidence"]}</p>' if item['confidence'] != 'N/A' else ''}
                </div>
                """, unsafe_allow_html=True)

        if st.session_state.history:
            st.markdown("<br/>", unsafe_allow_html=True)
            if st.button("Clear Session History"):
                st.session_state.history = []
                st.rerun()

if __name__ == "__main__":
    main()
