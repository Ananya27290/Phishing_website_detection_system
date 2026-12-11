import re
import pickle
import numpy as np

from flask import Flask, render_template, request
from explain_dataset2 import explain_url

from tensorflow.keras.models import load_model

# =========================
# LOAD MODEL
# =========================

model = load_model(
    "saved_models/phishing_detection_model.h5"
)

# =========================
# LOAD TOKENIZER
# =========================

with open("tokenizer/tokenizer.pkl", "rb") as f:
    tokenizer = pickle.load(f)

# =========================
# LOAD SCALER
# =========================

with open("saved_models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# =========================
# FLASK APP
# =========================

app = Flask(
    __name__,
    template_folder='app/templates',
    static_folder='app/static'
)

# =========================
# HOME PAGE
# =========================

@app.route('/')

def home():

    return render_template("index.html")

# =========================
# PREDICTION
# =========================

@app.route('/predict', methods=['POST'])

def predict():

    url = request.form['url']

    # =========================
    # AI ANALYSIS
    # =========================

    analysis = explain_url(url)

    result = analysis["result"]

    confidence = analysis["confidence"]

    explanation = analysis["explanation"]
    
    shap_explanation = analysis["shap_explanation"]
    print("SHAP FROM APP:")
    print(shap_explanation)

    # =========================
    # THREAT LEVEL LOGIC
    # =========================

    if result == "Phishing Website":

        if confidence >= 90:

            threat_level = "CRITICAL"

            threat_color = "#ff2e63"

        elif confidence >= 75:

            threat_level = "HIGH RISK"

            threat_color = "#ff7b00"

        else:

            threat_level = "MEDIUM RISK"

            threat_color = "#ffd000"

    else:

        if confidence >= 90:

            threat_level = "SAFE"

            threat_color = "#00d26a"

        elif confidence >= 75:

            threat_level = "LOW RISK"

            threat_color = "#00c3ff"

        else:

            threat_level = "SUSPICIOUS"

            threat_color = "#ffd000"

    # =========================
    # RETURN RESULT
    # =========================

    return render_template(

        "index.html",

        prediction_text=result,

        confidence=confidence,

        url=url,

        explanation=explanation,
        
        shap_explanation=shap_explanation,

        threat_level=threat_level,

        threat_color=threat_color
    )

# =========================
# RUN APP
# =========================

if __name__ == "__main__":

    app.run(debug=True)