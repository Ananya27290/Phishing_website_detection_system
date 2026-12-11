import shap
import pickle
import numpy as np

from tensorflow.keras.models import load_model

# =========================
# LOAD MODEL
# =========================

model = load_model(
    "saved_models/phishing_detection_model.h5"
)

# =========================
# FEATURE NAMES
# =========================

feature_names = [

    "URL Length",
    "Dot Count",
    "Hyphen Count",
    "Digit Count",
    "HTTPS",
    "Suspicious Keywords",
    "IP Address",
    "@ Symbol",
    "Double Slash",
    "URL Shortener",
    "Suspicious TLD"
]

# =========================
# LOAD TRAIN FEATURES
# =========================

background = np.load(
    "dataset/X_feat_train.npy"
)[:100]

# =========================
# WRAPPER MODEL
# =========================

def predict_feature_only(x):

    dummy_seq = np.zeros(
        (len(x), 100)
    )

    return model.predict(
        [dummy_seq, x],
        verbose=0
    )

# =========================
# SHAP EXPLAINER
# =========================

explainer = shap.KernelExplainer(

    predict_feature_only,

    background
)

# =========================
# SHAP FUNCTION
# =========================

def get_shap_explanation(feature_vector):

    shap_values = explainer.shap_values(
        feature_vector
    )

    shap_values = np.array(
        shap_values
    )

    print(
        "SHAP Shape:",
        shap_values.shape
    )

    if len(shap_values.shape) == 3:

        values = shap_values[0, :, 0]

    elif len(shap_values.shape) == 2:

        values = shap_values[0]

    else:

        values = shap_values.flatten()

    explanation = []

    for name, value in zip(
        feature_names,
        values
    ):

        explanation.append({

            "feature": name,

            "impact": float(value)
        })

    explanation = sorted(

        explanation,

        key=lambda x: abs(
            x["impact"]
        ),

        reverse=True
    )

    return explanation[:5]