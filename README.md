# 🫁 PneumoScan — Chest X-Ray Pneumonia Detector

AI-powered chest X-ray classification using **VGG16 Transfer Learning** + **Flask Web App**.

---

## 📁 Project Structure

```
pneumonia_detector/
├── app.py               ← Flask web application
├── train.py             ← Model training script
├── download_data.py     
├── requirements.txt     ← Python dependencies
├── .vscode/
│   └── launch.json      ← VS Code run configs
├── templates/
│   └── index.html       ← Web UI
├── static/
│   └── plots/           ← Training graphs (auto-generated)
├── model/               ← Saved model (auto-generated after training)
└── data/
    └── chest_xray/
        ├── train/
        │   ├── NORMAL/
        │   └── PNEUMONIA/
        ├── val/
        │   ├── NORMAL/
        │   └── PNEUMONIA/
        └── test/
            ├── NORMAL/
            └── PNEUMONIA/
```

---

## ⚡ Quick Start

### Step 1 — Clone / Open in VS Code

Open the `pneumonia_detector` folder in VS Code.

---

### Step 2 — Create a Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac / Linux
python3 -m venv venv
source venv/bin/activate
```

---

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

---

### Step 4 — Download the Dataset
already downloaded set will be used

**4c.** Run the downloader:

```bash
python download_data.py
```

This downloads ~1.2 GB and extracts into `data/chest_xray/`.

---

### Step 5 — Train the Model

```bash
python train.py
```

What happens:
1. Loads VGG16 pre-trained on ImageNet
2. Freezes base layers, trains custom head (20 epochs)
3. Fine-tunes last VGG16 block (10 epochs)
4. Saves best model → `model/pneumonia_model.h5`
5. Saves confusion matrix + training curves → `static/plots/`

> ⏱ Training takes ~20–40 min on CPU, ~5–10 min with GPU.

---

### Step 6 — Run the Flask App

```bash
python app.py
```

Then open your browser: **http://localhost:5000**

---

## 🖥️ Running via VS Code (alternative)

VS Code launch configs are pre-configured in `.vscode/launch.json`.

Use the **Run & Debug** panel (Ctrl+Shift+D) and select:
- `Download Dataset` → downloads data
- `Train Model` → trains and saves model
- `Flask App` → starts the web server

---

## 🧠 Model Architecture

```
VGG16 (ImageNet weights, frozen base)
    └── GlobalAveragePooling2D
    └── Dense(256, relu)
    └── Dropout(0.5)
    └── Dense(128, relu)
    └── Dropout(0.3)
    └── Dense(1, sigmoid)   ← NORMAL / PNEUMONIA
```

**Fine-tuning:** Last 8 layers of VGG16 are unfrozen in phase 2 with LR/10.

---

## 📊 Dataset

- **Source:** [Kaggle — Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- **Classes:** NORMAL, PNEUMONIA
- **Splits:** ~5,200 train / 16 val / 624 test images

---

## 🌐 Web App Features

| Feature | Description |
|---|---|
| Upload | Click or drag & drop chest X-ray |
| Preview | Shows the uploaded image |
| Diagnosis | NORMAL / PNEUMONIA label |
| Confidence | Percentage confidence bar |
| Raw Probability | Sigmoid output value |
| Model Info | Parameters, architecture |
| Training Plots | Curves + confusion matrix (post-training) |

---

## 🛠 Troubleshooting


## 📝 Disclaimer

This tool is for **educational purposes only** and is **not a medical device**. Do not use for clinical diagnosis.
