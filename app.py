import streamlit as st
import numpy as np
from predict import predict_from_image, predict_disease, get_symptom_features
from PIL import Image
import os
import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Image model class names (real dataset)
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
