"""
Download the Chest X-Ray (Pneumonia) dataset from Kaggle.
Requires: kaggle CLI  →  pip install kaggle

Setup:
  1. Go to https://www.kaggle.com/settings → API → Create New Token
  2. Place the downloaded kaggle.json at:
       Windows : C:\\Users\\<YourUser>\\.kaggle\\kaggle.json
       Mac/Linux: ~/.kaggle/kaggle.json
  3. Run:  python download_data.py
"""

import os, sys, zipfile, shutil

DATASET  = "paultimothymooney/chest-xray-pneumonia"
OUT_DIR  = "data"
ZIP_NAME = "chest-xray-pneumonia.zip"

def check_kaggle():
    try:
        import kaggle
        return True
    except ImportError:
        print("❌  kaggle package not found.  Run:  pip install kaggle")
        sys.exit(1)

def download():
    check_kaggle()
    import kaggle

    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"⬇️  Downloading dataset: {DATASET}")
    kaggle.api.authenticate()
    kaggle.api.dataset_download_files(DATASET, path=OUT_DIR, unzip=False)

    zip_path = os.path.join(OUT_DIR, ZIP_NAME)
    print(f"📦  Extracting {zip_path} …")
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(OUT_DIR)
    os.remove(zip_path)

    # The zip extracts to data/chest_xray/
    extracted = os.path.join(OUT_DIR, "chest_xray")
    print(f"\n✅  Dataset ready at: {extracted}")
    for split in ["train","val","test"]:
        sp = os.path.join(extracted, split)
        if os.path.isdir(sp):
            classes = os.listdir(sp)
            for c in classes:
                cp = os.path.join(sp, c)
                if os.path.isdir(cp):
                    n = len(os.listdir(cp))
                    print(f"   {split}/{c}: {n} images")

if __name__ == "__main__":
    download()
