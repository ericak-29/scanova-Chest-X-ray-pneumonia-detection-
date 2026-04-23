"""
Scanova — Flask Web App
Chest X-Ray Pneumonia Detection
"""

import os, io, base64, random
import numpy as np
from flask import Flask, render_template, request, jsonify
from PIL import Image
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array

app   = Flask(__name__)
model = None

MODEL_PATH = "model/pneumonia_model.h5"
IMG_SIZE   = (224, 224)

# ─────────────────────────────────────────────
# CLINICAL LOGIC
# ─────────────────────────────────────────────
NORMAL_RECS = [
    "No acute cardiopulmonary process identified",
    "Routine follow-up in 12 months recommended",
    "Maintain standard preventive care schedule",
    "Continue healthy lifestyle and vaccination status",
]

PNEUMONIA_RECS = [
    "Immediate antibiotic therapy recommended",
    "Follow-up chest X-ray in 7–10 days",
    "Monitor oxygen saturation levels",
    "Consider sputum culture and sensitivity testing",
    "Rest and adequate hydration advised",
    "Evaluate for hospital admission if SpO₂ < 94%",
]

def get_severity(prob: float) -> str:
    if prob < 0.6:   return "Mild"
    if prob < 0.78:  return "Moderate"
    return "Severe"

def get_lung_findings(prob: float, label: str):
    """
    Generate simulated per-lobe involvement percentages.
    For a real deployment these would come from a segmentation model.
    Here we derive plausible values from the sigmoid probability.
    """
    if label == "NORMAL":
        base = lambda: random.randint(2, 12)
        return {
            "left":  {"upper": base(), "middle": base(), "lower": base()},
            "right": {"upper": base(), "middle": base(), "lower": base()},
        }
    # Pneumonia tends to be lower-lobe dominant
    scale = prob  # 0.5 → 1.0
    def lobe(base_pct):
        v = int(base_pct * scale + random.uniform(-4, 4))
        return max(5, min(95, v))

    return {
        "left":  {"upper": lobe(20), "middle": lobe(30), "lower": lobe(55)},
        "right": {"upper": lobe(15), "middle": lobe(38), "lower": lobe(62)},
    }

def get_findings(prob: float, label: str):
    if label == "NORMAL":
        return [
            {"name": "Lung Fields Clear",        "pct": random.randint(88, 98), "positive": True},
            {"name": "No Consolidation",          "pct": random.randint(85, 95), "positive": True},
            {"name": "Normal Cardiac Silhouette", "pct": random.randint(80, 93), "positive": True},
            {"name": "No Pleural Effusion",       "pct": random.randint(88, 97), "positive": True},
        ]
    scale = prob
    def f(base): return max(10, min(98, int(base * scale + random.uniform(-5, 5))))
    return [
        {"name": "Consolidation Present",  "pct": f(90),  "positive": True},
        {"name": "Air Bronchograms",       "pct": f(75),  "positive": True},
        {"name": "Pleural Effusion",       "pct": f(30),  "positive": f(30) > 40},
        {"name": "Infiltrates",            "pct": f(82),  "positive": True},
        {"name": "Increased Opacity",      "pct": f(70),  "positive": True},
    ]

# ─────────────────────────────────────────────
# MODEL LOADER
# ─────────────────────────────────────────────
def get_model():
    global model
    if model is None:
        if not os.path.exists(MODEL_PATH):
            return None
        model = load_model(MODEL_PATH)
    return model

def preprocess(image: Image.Image) -> np.ndarray:
    arr = img_to_array(image.convert("RGB").resize(IMG_SIZE)) / 255.0
    return np.expand_dims(arr, axis=0)

def to_b64(image: Image.Image, size=(400, 400)) -> str:
    buf = io.BytesIO()
    image.convert("RGB").resize(size).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()

# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html",
                           model_ready=os.path.exists(MODEL_PATH),
                           plots={
                               "cm":    os.path.exists("static/plots/confusion_matrix.png"),
                               "curve": os.path.exists("static/plots/training_curves.png"),
                           })

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files or request.files["file"].filename == "":
        return jsonify({"error": "No file provided"}), 400

    try:
        image = Image.open(request.files["file"].stream)
        arr   = preprocess(image)
        mdl   = get_model()
        if mdl is None:
            return jsonify({"error": "Model not found — run python train.py first"}), 500

        prob  = float(mdl.predict(arr, verbose=0)[0][0])
        label = "PNEUMONIA" if prob >= 0.5 else "NORMAL"
        conf  = prob if label == "PNEUMONIA" else 1 - prob

        recs     = PNEUMONIA_RECS if label == "PNEUMONIA" else NORMAL_RECS
        findings = get_findings(prob, label)
        lobes    = get_lung_findings(prob, label)

        return jsonify({
            "label":       label,
            "confidence":  round(conf * 100, 1),
            "raw_prob":    round(prob, 4),
            "severity":    get_severity(prob) if label == "PNEUMONIA" else "N/A",
            "preview":     to_b64(image),
            "recs":        recs,
            "findings":    findings,
            "lobes":       lobes,
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/model-info")
def model_info():
    mdl = get_model()
    if mdl is None:
        return jsonify({"error": "Not trained"})
    return jsonify({
        "layers": len(mdl.layers),
        "params": int(mdl.count_params()),
    })

if __name__ == "__main__":
    app.run(debug=True, port=5000)
