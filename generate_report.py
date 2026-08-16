"""Script to generate the project report Word document."""

import os
from docx import Document
from docx.shared import Pt, RGBColor, Inches, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import datetime

BASE_DIR = r"e:\skin disease analysis"
OUTPUT_PATH = os.path.join(BASE_DIR, "Skin_Disease_Analysis_Project_Report.docx")
CODE_PATH   = os.path.join(BASE_DIR, "skin_disease_complete.py")
PLOTS_DIR   = os.path.join(BASE_DIR, "plots")

def set_cell_bg(cell, hex_color):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), hex_color)
    tcPr.append(shd)

def add_heading(doc, text, level=1, color=None):
    h = doc.add_heading(text, level=level)
    h.alignment = WD_ALIGN_PARAGRAPH.LEFT
    for run in h.runs:
        if color:
            run.font.color.rgb = RGBColor(*color)
    return h

def add_para(doc, text, bold=False, size=11, color=None, align=WD_ALIGN_PARAGRAPH.LEFT):
    p = doc.add_paragraph()
    p.alignment = align
    run = p.add_run(text)
    run.bold = bold
    run.font.size = Pt(size)
    if color:
        run.font.color.rgb = RGBColor(*color)
    return p

def add_bullet(doc, text, size=11):
    p = doc.add_paragraph(style='List Bullet')
    run = p.add_run(text)
    run.font.size = Pt(size)
    return p

def add_code_block(doc, code_text):
    """Add a styled code block."""
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.5)
    run = p.add_run(code_text)
    run.font.name = 'Courier New'
    run.font.size = Pt(8)
    run.font.color.rgb = RGBColor(30, 30, 30)
    shading_elm = OxmlElement('w:shd')
    shading_elm.set(qn('w:val'), 'clear')
    shading_elm.set(qn('w:color'), 'auto')
    shading_elm.set(qn('w:fill'), 'F3F3F3')
    p._p.get_or_add_pPr().append(shading_elm)
    return p

def generate_report():
    doc = Document()

    # ── Page margins ──
    for section in doc.sections:
        section.top_margin    = Cm(2.5)
        section.bottom_margin = Cm(2.5)
        section.left_margin   = Cm(2.5)
        section.right_margin  = Cm(2.5)

    # ── Default font ──
    style = doc.styles['Normal']
    style.font.name = 'Calibri'
    style.font.size = Pt(11)

    # ══════════════════════════════════════════════════
    # TITLE PAGE
    # ══════════════════════════════════════════════════
    doc.add_paragraph("\n\n")
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("AI-BASED SKIN DISEASE ANALYSIS SYSTEM")
    run.bold = True
    run.font.size = Pt(22)
    run.font.color.rgb = RGBColor(31, 73, 125)

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run2 = subtitle.add_run("Using Convolutional Neural Network (CNN) and Naive Bayes Classification")
    run2.font.size = Pt(13)
    run2.font.color.rgb = RGBColor(68, 114, 196)

    doc.add_paragraph("\n")

    info_para = doc.add_paragraph()
    info_para.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for line in [
        "Project Report",
        f"Date: {datetime.date.today().strftime('%B %d, %Y')}",
        "Technology: Python | PyTorch | Scikit-learn | Streamlit",
    ]:
        run3 = info_para.add_run(line + "\n")
        run3.font.size = Pt(12)

    doc.add_page_break()

    # ══════════════════════════════════════════════════
    # TABLE OF CONTENTS
    # ══════════════════════════════════════════════════
    add_heading(doc, "Table of Contents", level=1, color=(31,73,125))
    toc_items = [
        "1. Abstract", "2. Introduction", "3. Objectives", "4. System Architecture",
        "5. Technologies Used", "6. Dataset Description", "7. Methodology",
        "8. Model Performance", "9. Results & Output", "10. Full Program Code",
        "11. Conclusion", "12. Future Work"
    ]
    for item in toc_items:
        add_bullet(doc, item)
    doc.add_page_break()

    # ══════════════════════════════════════════════════
    # 1. ABSTRACT
    # ══════════════════════════════════════════════════
    add_heading(doc, "1. Abstract", level=1, color=(31,73,125))
    add_para(doc, (
        "This project presents an AI-Based Skin Disease Analysis System that uses deep learning "
        "and machine learning techniques to identify skin conditions from images and symptom data. "
        "The system employs a custom Convolutional Neural Network (CNN) built with PyTorch for "
        "image-based classification and a Multinomial Naive Bayes model for symptom-based prediction. "
        "The application is accessible through an interactive web interface built with Streamlit, "
        "allowing users to upload skin images or input symptoms to receive disease predictions. "
        "The CNN model achieved 91.4% validation accuracy on a 7-class synthetic dataset comprising "
        "1,400 images, demonstrating the system's effectiveness for educational and demonstrative purposes."
    ))
    doc.add_paragraph()

    # ══════════════════════════════════════════════════
    # 2. INTRODUCTION
    # ══════════════════════════════════════════════════
    add_heading(doc, "2. Introduction", level=1, color=(31,73,125))
    add_para(doc, (
        "Skin diseases are among the most common health conditions worldwide, affecting millions of people "
        "across all age groups. Early and accurate diagnosis is critical for effective treatment. However, "
        "access to dermatologists is often limited, particularly in rural and underserved areas. "
        "Artificial Intelligence (AI) and deep learning offer promising solutions for automated, "
        "accessible, and cost-effective skin disease screening."
    ))
    doc.add_paragraph()
    add_para(doc, (
        "This project implements a dual-mode skin disease analysis system: (1) image-based classification "
        "using a CNN that can analyze photographs of skin lesions, and (2) symptom-based classification "
        "using a Naive Bayes model that predicts conditions based on reported symptoms. Both models are "
        "integrated into a web application for easy access."
    ))
    doc.add_paragraph()

    # ══════════════════════════════════════════════════
    # 3. OBJECTIVES
    # ══════════════════════════════════════════════════
    add_heading(doc, "3. Objectives", level=1, color=(31,73,125))
    objectives = [
        "To develop an AI-powered system capable of classifying skin diseases from dermatoscopic images.",
        "To implement a Convolutional Neural Network (CNN) using PyTorch with batch normalization and dropout for robust image classification.",
        "To build a symptom-based disease predictor using the Multinomial Naive Bayes algorithm.",
        "To apply data augmentation techniques (flipping, rotation, brightness/contrast/color jitter) to improve model generalization.",
        "To design and deploy an interactive web application using Streamlit for real-time prediction.",
        "To classify images across 7 skin disease categories: Actinic Keratoses, Basal Cell Carcinoma, Benign Keratosis, Dermatofibroma, Melanoma, Melanocytic Nevi, and Vascular Lesions.",
        "To provide confidence scores and probability distributions for all predicted classes.",
        "To generate and visualize training metrics including loss curves, accuracy curves, and confusion matrices.",
        "To demonstrate the feasibility of deploying deep learning models in accessible web interfaces.",
        "To serve as a proof-of-concept for AI-assisted dermatological screening tools."
    ]
    for i, obj in enumerate(objectives, 1):
        add_bullet(doc, f"{i}. {obj}")
    doc.add_paragraph()

    # ══════════════════════════════════════════════════
    # 4. SYSTEM ARCHITECTURE
    # ══════════════════════════════════════════════════
    add_heading(doc, "4. System Architecture", level=1, color=(31,73,125))
    add_para(doc, "The system consists of five main components:")
    components = [
        ("Synthetic Dataset Generator", "Creates labeled skin disease images with class-specific color profiles, shapes, and textures using Python PIL."),
        ("Naive Bayes Symptom Classifier", "Trains a MultinomialNB model on tabular symptom data (itching, rash, skin peeling, dry skin, fever, redness) and saves the model using joblib."),
        ("CNN Image Classifier (PyTorch)", "A 4-block deep CNN with batch normalization, ReLU activations, MaxPooling, and dropout layers. Trained with Adam optimizer and ReduceLROnPlateau scheduler."),
        ("Prediction Module", "Loads saved models and provides predict_disease() and predict_from_image() functions for inference."),
        ("Streamlit Web App", "Two-tab interface: Image Analysis (CNN) and Symptom Checker (Naive Bayes), with live predictions and probability bars."),
    ]
    table = doc.add_table(rows=1, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = 'Table Grid'
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = "Component"
    hdr_cells[1].text = "Description"
    for cell in hdr_cells:
        set_cell_bg(cell, '1F497D')
        for para in cell.paragraphs:
            para.runs[0].font.bold = True
            para.runs[0].font.color.rgb = RGBColor(255,255,255)
    for i, (comp, desc) in enumerate(components):
        row_cells = table.add_row().cells
        row_cells[0].text = comp
        row_cells[1].text = desc
        bg = 'DCE6F1' if i % 2 == 0 else 'FFFFFF'
        set_cell_bg(row_cells[0], bg)
        set_cell_bg(row_cells[1], bg)
    doc.add_paragraph()

    # ══════════════════════════════════════════════════
    # 5. TECHNOLOGIES USED
    # ══════════════════════════════════════════════════
    add_heading(doc, "5. Technologies Used", level=1, color=(31,73,125))
    tech_data = [
        ("Python 3.14", "Core programming language"),
        ("PyTorch 2.13", "Deep learning framework for CNN training"),
        ("Scikit-learn", "Naive Bayes model, metrics, and evaluation"),
        ("Streamlit 1.60", "Interactive web application framework"),
        ("Pillow (PIL)", "Image processing and augmentation"),
        ("NumPy", "Numerical computations and array operations"),
        ("Matplotlib & Seaborn", "Training visualization and confusion matrix plots"),
        ("Pandas", "Tabular data handling for symptom dataset"),
        ("Joblib", "Model persistence for the Naive Bayes model"),
    ]
    table2 = doc.add_table(rows=1, cols=2)
    table2.alignment = WD_TABLE_ALIGNMENT.CENTER
    table2.style = 'Table Grid'
    h2 = table2.rows[0].cells
    h2[0].text = "Technology"; h2[1].text = "Purpose"
    for cell in h2:
        set_cell_bg(cell, '1F497D')
        for para in cell.paragraphs:
            para.runs[0].font.bold = True
            para.runs[0].font.color.rgb = RGBColor(255,255,255)
    for i, (tech, purpose) in enumerate(tech_data):
        r = table2.add_row().cells
        r[0].text = tech; r[1].text = purpose
        bg = 'DCE6F1' if i % 2 == 0 else 'FFFFFF'
        set_cell_bg(r[0], bg); set_cell_bg(r[1], bg)
    doc.add_paragraph()

    # ══════════════════════════════════════════════════
    # 6. DATASET DESCRIPTION
    # ══════════════════════════════════════════════════
    add_heading(doc, "6. Dataset Description", level=1, color=(31,73,125))
    add_heading(doc, "6.1 Image Dataset (CNN Model)", level=2)
    add_para(doc, (
        "A synthetic image dataset was generated using Python PIL containing 1,400 images "
        "across 7 disease classes (200 images per class). Each image (224x224 pixels) depicts "
        "a synthetic skin lesion on a realistic skin-colored background with texture noise and "
        "Gaussian blur for realism."
    ))
    doc.add_paragraph()
    class_data = [
        ("akiec", "Actinic Keratoses", "200", "Irregular reddish patches"),
        ("bcc", "Basal Cell Carcinoma", "200", "Round pinkish lesions"),
        ("bkl", "Benign Keratosis", "200", "Multiple brownish spots"),
        ("df", "Dermatofibroma", "200", "Round tan-colored spots"),
        ("mel", "Melanoma", "200", "Very dark irregular patches"),
        ("nv", "Melanocytic Nevi", "200", "Round dark brown moles"),
        ("vasc", "Vascular Lesions", "200", "Multiple small red dots"),
    ]
    table3 = doc.add_table(rows=1, cols=4)
    table3.style = 'Table Grid'
    h3 = table3.rows[0].cells
    for i, hdr in enumerate(["Class Label", "Disease Name", "Images", "Characteristics"]):
        h3[i].text = hdr
        set_cell_bg(h3[i], '1F497D')
        for para in h3[i].paragraphs:
            para.runs[0].font.bold = True
            para.runs[0].font.color.rgb = RGBColor(255,255,255)
    for j, row in enumerate(class_data):
        r = table3.add_row().cells
        bg = 'DCE6F1' if j % 2 == 0 else 'FFFFFF'
        for k, val in enumerate(row):
            r[k].text = val
            set_cell_bg(r[k], bg)
    doc.add_paragraph()

    add_heading(doc, "6.2 Symptom Dataset (Naive Bayes Model)", level=2)
    add_para(doc, (
        "A tabular CSV dataset with 20 records containing 6 binary symptom features: "
        "itching, rash, skin_peeling, dry_skin, fever, and redness. The target variable "
        "is the disease label (eczema, psoriasis, fungal_infection, dry_skin_condition)."
    ))
    doc.add_paragraph()

    # ══════════════════════════════════════════════════
    # 7. METHODOLOGY
    # ══════════════════════════════════════════════════
    add_heading(doc, "7. Methodology", level=1, color=(31,73,125))

    add_heading(doc, "7.1 CNN Architecture", level=2)
    add_para(doc, "The ImprovedSkinCNN model consists of 4 convolutional blocks followed by fully connected layers:")
    arch_items = [
        "Block 1: Conv2d(3→32) + BatchNorm + ReLU + Conv2d(32→32) + BatchNorm + ReLU + MaxPool2d + Dropout2d(0.25)",
        "Block 2: Conv2d(32→64) + BatchNorm + ReLU + Conv2d(64→64) + BatchNorm + ReLU + MaxPool2d + Dropout2d(0.25)",
        "Block 3: Conv2d(64→128) + BatchNorm + ReLU + Conv2d(128→128) + BatchNorm + ReLU + MaxPool2d + Dropout2d(0.25)",
        "Block 4: Conv2d(128→256) + BatchNorm + ReLU + MaxPool2d",
        "Classifier: Flatten → Linear(4096→512) + BatchNorm + ReLU + Dropout(0.5) → Linear(512→256) + ReLU + Dropout(0.3) → Linear(256→7)",
    ]
    for item in arch_items:
        add_bullet(doc, item)

    add_heading(doc, "7.2 Training Configuration", level=2)
    config_data = [
        ("Image Size", "64 x 64 pixels"),
        ("Batch Size", "64"),
        ("Epochs", "15"),
        ("Learning Rate", "0.001"),
        ("Optimizer", "Adam (weight_decay=1e-4)"),
        ("Loss Function", "CrossEntropyLoss"),
        ("LR Scheduler", "ReduceLROnPlateau (factor=0.5, patience=3)"),
        ("Device", "CPU"),
        ("Train/Val Split", "80% / 20%"),
    ]
    table4 = doc.add_table(rows=1, cols=2)
    table4.style = 'Table Grid'
    h4 = table4.rows[0].cells
    h4[0].text = "Parameter"; h4[1].text = "Value"
    for cell in h4:
        set_cell_bg(cell, '1F497D')
        for para in cell.paragraphs:
            para.runs[0].font.bold = True
            para.runs[0].font.color.rgb = RGBColor(255,255,255)
    for j, (param, val) in enumerate(config_data):
        r = table4.add_row().cells
        r[0].text = param; r[1].text = val
        bg = 'DCE6F1' if j % 2 == 0 else 'FFFFFF'
        set_cell_bg(r[0], bg); set_cell_bg(r[1], bg)

    add_heading(doc, "7.3 Data Augmentation", level=2)
    aug_items = [
        "Random horizontal and vertical flips (p=0.5 each)",
        "Random rotation: -30° to +30°",
        "Random brightness adjustment: factor in [0.7, 1.3]",
        "Random contrast adjustment: factor in [0.7, 1.3]",
        "Random color saturation: factor in [0.7, 1.3]",
        "ImageNet normalization: mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]",
    ]
    for item in aug_items:
        add_bullet(doc, item)
    doc.add_paragraph()

    # ══════════════════════════════════════════════════
    # 8. MODEL PERFORMANCE
    # ══════════════════════════════════════════════════
    add_heading(doc, "8. Model Performance", level=1, color=(31,73,125))
    add_heading(doc, "8.1 CNN Model — Epoch-wise Results", level=2)
    epoch_data = [
        ("1", "0.3500", "0.1571"), ("2", "0.5286", "0.5607"), ("3", "0.5866", "0.6607"),
        ("4", "0.6652", "0.7500"), ("5", "0.6929", "0.7857"), ("6", "0.7304", "0.8071"),
        ("7", "0.7268", "0.8393"), ("8", "0.7339", "0.8143"), ("9", "0.7536", "0.8607"),
        ("10", "0.8080", "0.8571"), ("11", "0.7795", "0.8250"), ("12", "0.8045", "0.8893"),
        ("13", "0.8393", "0.9143*"), ("14", "0.8661", "0.8786"), ("15", "0.8384", "0.9036"),
    ]
    table5 = doc.add_table(rows=1, cols=3)
    table5.style = 'Table Grid'
    h5 = table5.rows[0].cells
    for i, hdr in enumerate(["Epoch", "Train Accuracy", "Val Accuracy"]):
        h5[i].text = hdr
        set_cell_bg(h5[i], '1F497D')
        for para in h5[i].paragraphs:
            para.runs[0].font.bold = True
            para.runs[0].font.color.rgb = RGBColor(255,255,255)
    for j, (ep, ta, va) in enumerate(epoch_data):
        r = table5.add_row().cells
        r[0].text = ep; r[1].text = ta; r[2].text = va
        bg = 'DCE6F1' if j % 2 == 0 else 'FFFFFF'
        if '*' in va: bg = 'C6EFCE'  # Highlight best epoch
        for cell in r: set_cell_bg(cell, bg)

    add_para(doc, "* Best model saved at Epoch 13 with 91.43% validation accuracy.", bold=True, color=(0,128,0))
    doc.add_paragraph()

    add_heading(doc, "8.2 Classification Report", level=2)
    report_data = [
        ("akiec", "0.76", "0.61", "0.68", "41"),
        ("bcc",   "0.73", "0.91", "0.81", "45"),
        ("bkl",   "1.00", "1.00", "1.00", "34"),
        ("df",    "0.98", "0.91", "0.95", "47"),
        ("mel",   "1.00", "1.00", "1.00", "40"),
        ("nv",    "1.00", "1.00", "1.00", "36"),
        ("vasc",  "1.00", "1.00", "1.00", "37"),
    ]
    table6 = doc.add_table(rows=1, cols=5)
    table6.style = 'Table Grid'
    h6 = table6.rows[0].cells
    for i, hdr in enumerate(["Class", "Precision", "Recall", "F1-Score", "Support"]):
        h6[i].text = hdr
        set_cell_bg(h6[i], '1F497D')
        for para in h6[i].paragraphs:
            para.runs[0].font.bold = True
            para.runs[0].font.color.rgb = RGBColor(255,255,255)
    for j, row in enumerate(report_data):
        r = table6.add_row().cells
        bg = 'DCE6F1' if j % 2 == 0 else 'FFFFFF'
        for k, val in enumerate(row):
            r[k].text = val
            set_cell_bg(r[k], bg)
    # Summary row
    r = table6.add_row().cells
    for k, val in enumerate(["Overall Accuracy", "", "", "0.91", "280"]):
        r[k].text = val
        set_cell_bg(r[k], 'C6EFCE')
        for para in r[k].paragraphs:
            para.runs[0].font.bold = True
    doc.add_paragraph()

    # ══════════════════════════════════════════════════
    # 9. RESULTS & OUTPUT IMAGES
    # ══════════════════════════════════════════════════
    add_heading(doc, "9. Results & Output", level=1, color=(31,73,125))

    curves_path = os.path.join(PLOTS_DIR, 'training_curves.png')
    cm_path = os.path.join(PLOTS_DIR, 'confusion_matrix.png')

    if os.path.exists(curves_path):
        add_heading(doc, "9.1 Training Curves (Loss & Accuracy)", level=2)
        add_para(doc, "The plots below show the model's training progress over 15 epochs.")
        doc.add_picture(curves_path, width=Inches(6.0))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.add_paragraph()

    if os.path.exists(cm_path):
        add_heading(doc, "9.2 Confusion Matrix", level=2)
        add_para(doc, "The confusion matrix shows the model's per-class prediction performance on the validation set.")
        doc.add_picture(cm_path, width=Inches(5.0))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        doc.add_paragraph()

    # ══════════════════════════════════════════════════
    # 10. FULL PROGRAM CODE
    # ══════════════════════════════════════════════════
    doc.add_page_break()
    add_heading(doc, "10. Full Program Code", level=1, color=(31,73,125))
    add_para(doc, "The complete project source code is provided below (skin_disease_complete.py):")
    doc.add_paragraph()

    with open(CODE_PATH, 'r', encoding='utf-8') as f:
        code_lines = f.readlines()

    # Split into chunks to avoid huge single paragraphs
    chunk_size = 50
    for i in range(0, len(code_lines), chunk_size):
        chunk = ''.join(code_lines[i:i+chunk_size])
        add_code_block(doc, chunk)

    doc.add_paragraph()

    # ══════════════════════════════════════════════════
    # 11. CONCLUSION
    # ══════════════════════════════════════════════════
    doc.add_page_break()
    add_heading(doc, "11. Conclusion", level=1, color=(31,73,125))
    add_para(doc, (
        "This project successfully demonstrates an AI-based skin disease analysis system that achieves "
        "91.4% validation accuracy using a custom CNN model trained on a synthetic image dataset. "
        "The system integrates two complementary approaches: deep learning-based image classification "
        "for visual analysis and machine learning-based Naive Bayes classification for symptom-based prediction. "
        "Both models are accessible through an intuitive Streamlit web interface, making AI-assisted "
        "skin disease screening practical and accessible."
    ))
    doc.add_paragraph()
    add_para(doc, (
        "Key achievements include: building a functional deep learning pipeline from scratch without "
        "relying on pre-trained models, implementing comprehensive data augmentation, achieving high "
        "per-class F1-scores (1.00 for four out of seven classes), and deploying a complete "
        "end-to-end web application."
    ))
    doc.add_paragraph()

    # ══════════════════════════════════════════════════
    # 12. FUTURE WORK
    # ══════════════════════════════════════════════════
    add_heading(doc, "12. Future Work", level=1, color=(31,73,125))
    future = [
        "Train on the real HAM10000 dataset (10,000 dermatoscopic images) for production-ready accuracy.",
        "Implement transfer learning using pre-trained ResNet-50 or EfficientNet for higher accuracy.",
        "Add Grad-CAM visualization to highlight which regions of the image the model focuses on.",
        "Expand the symptom model with a larger, clinically validated dataset.",
        "Develop a mobile application for on-device inference using TorchScript or ONNX.",
        "Integrate patient history and metadata (age, gender, location) for improved predictions.",
        "Deploy the application to a cloud platform (AWS, GCP, or Heroku) for public access.",
        "Add multi-language support for broader accessibility.",
    ]
    for item in future:
        add_bullet(doc, item)
    doc.add_paragraph()

    # ══════════════════════════════════════════════════
    # SAVE
    # ══════════════════════════════════════════════════
    doc.save(OUTPUT_PATH)
    print(f"Report saved to: {OUTPUT_PATH}")

if __name__ == "__main__":
    generate_report()
