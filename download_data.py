"""
Download and organize the HAM10000 skin disease dataset from Kaggle.
Requires: kaggle API credentials in ~/.kaggle/kaggle.json

If you don't have Kaggle credentials:
1. Go to https://www.kaggle.com/settings
2. Click "Create New Token" to download kaggle.json
3. Place it in C:/Users/<YourUser>/.kaggle/kaggle.json
"""

import os
import shutil
import zipfile
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
IMAGES_DIR = os.path.join(DATA_DIR, 'images')
RAW_DIR = os.path.join(DATA_DIR, 'raw')

# Class label mapping
LABEL_MAP = {
    'akiec': 'Actinic Keratoses',
    'bcc': 'Basal Cell Carcinoma',
    'bkl': 'Benign Keratosis',
    'df': 'Dermatofibroma',
    'mel': 'Melanoma',
    'nv': 'Melanocytic Nevi',
    'vasc': 'Vascular Lesions'
}


def download_dataset():
    """Download the HAM10000 dataset using the Kaggle API."""
    os.makedirs(RAW_DIR, exist_ok=True)

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()

        print("Downloading HAM10000 dataset from Kaggle...")
        api.dataset_download_files(
            'kmader/skin-cancer-mnist-ham10000',
            path=RAW_DIR,
            unzip=True
        )
        print("Download complete!")
        return True

    except Exception as e:
        print(f"\nKaggle API error: {e}")
        print("\n" + "=" * 60)
        print("MANUAL DOWNLOAD INSTRUCTIONS:")
        print("=" * 60)
        print("1. Go to: https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000")
        print("2. Click 'Download' to get the zip file")
        print(f"3. Extract the contents into: {RAW_DIR}")
        print("4. Re-run this script to organize the images")
        print("=" * 60)
        return False


def organize_images():
    """Organize downloaded images into class-based folder structure."""
    # Find the metadata CSV
    metadata_path = None
    for root, dirs, files in os.walk(RAW_DIR):
        for f in files:
            if 'HAM10000_metadata' in f and f.endswith('.csv'):
                metadata_path = os.path.join(root, f)
                break
        if metadata_path:
            break

    if not metadata_path:
        print(f"Error: Could not find HAM10000_metadata.csv in {RAW_DIR}")
        print("Please make sure the dataset is downloaded and extracted correctly.")
        return False

    print(f"Found metadata at: {metadata_path}")
    metadata = pd.read_csv(metadata_path)

    print(f"Total images in metadata: {len(metadata)}")
    print(f"Disease distribution:\n{metadata['dx'].value_counts()}")

    # Create class directories
    for label in LABEL_MAP.keys():
        os.makedirs(os.path.join(IMAGES_DIR, label), exist_ok=True)

    # Find all image files
    image_files = {}
    for root, dirs, files in os.walk(RAW_DIR):
        for f in files:
            if f.endswith(('.jpg', '.png', '.jpeg')):
                name_no_ext = os.path.splitext(f)[0]
                image_files[name_no_ext] = os.path.join(root, f)

    print(f"Found {len(image_files)} image files on disk")

    # Copy images to class folders
    copied = 0
    skipped = 0
    for _, row in metadata.iterrows():
        image_id = row['image_id']
        label = row['dx']

        if image_id in image_files:
            src = image_files[image_id]
            dst = os.path.join(IMAGES_DIR, label, f"{image_id}.jpg")
            if not os.path.exists(dst):
                shutil.copy2(src, dst)
                copied += 1
            else:
                skipped += 1
        else:
            pass  # Image not found on disk

    print(f"\nOrganized {copied} images into class folders ({skipped} already existed)")

    # Print final distribution
    print("\nFinal folder distribution:")
    for label in sorted(LABEL_MAP.keys()):
        folder = os.path.join(IMAGES_DIR, label)
        count = len(os.listdir(folder)) if os.path.exists(folder) else 0
        print(f"  {label} ({LABEL_MAP[label]}): {count} images")

    return True


if __name__ == "__main__":
    # Check if images are already organized
    if os.path.exists(IMAGES_DIR):
        total_images = sum(
            len(files) for _, _, files in os.walk(IMAGES_DIR)
        )
        if total_images > 100:
            print(f"Images already organized ({total_images} found). Skipping download.")
            organize_images()  # Re-print stats
            exit(0)

    # Check if raw data exists (manual download)
    if os.path.exists(RAW_DIR) and any(
        f.endswith('.csv') for _, _, files in os.walk(RAW_DIR) for f in files
    ):
        print("Raw data found. Organizing images...")
        organize_images()
    else:
        # Try downloading via Kaggle API
        if download_dataset():
            organize_images()
