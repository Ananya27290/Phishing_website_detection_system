import numpy as np
import shap
import onnxruntime as ort

# =========================
# 1. LOAD ONNX MODEL (Zero TensorFlow!)
# =========================
ort_session = ort.InferenceSession("saved_models/best_model_dataset2.onnx")
INPUT_NAMES = [inp.name for inp in ort_session.get_inputs()]

# =========================
# 2. SUMMARIZE BACKGROUND DATA (100 rows -> 10 representative clusters)
# =========================
raw_bg = np.load("dataset/dataset2/X_feat_train_dataset2.npy")[:200]
background_features = shap.kmeans(raw_bg, 10)

MAX_LEN = 100

# =========================
# 3. ULTRA-FAST ONNX WRAPPER
# =========================
def model_wrapper(feature_data):
    batch_size = len(feature_data)
    dummy_seq = np.zeros((batch_size, MAX_LEN), dtype=np.float32)
    feat_float32 = np.array(feature_data, dtype=np.float32)
    
    preds = ort_session.run(
        None,
        {INPUT_NAMES[0]: dummy_seq, INPUT_NAMES[1]: feat_float32}
    )[0]
    return preds

# =========================
# 4. SHAP EXPLAINER
# =========================
explainer = shap.KernelExplainer(model_wrapper, background_features)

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
# 5. FAST EXPLAIN FUNCTION
# =========================
def get_shap_explanation(feature_vector):
    # nsamples=64 evaluates the top coalitions in milliseconds
    shap_values = explainer.shap_values(feature_vector, nsamples=64, silent=True)
    shap_values = np.array(shap_values)

    if len(shap_values.shape) == 3:
        values = shap_values[0, :, 0]
    elif len(shap_values.shape) == 2:
        values = shap_values[0]
    else:
        values = shap_values.flatten()

    explanation = [
        {"feature": name, "impact": float(value)}
        for name, value in zip(feature_names, values)
    ]

    explanation = sorted(
        explanation,
        key=lambda x: abs(x["impact"]),
        reverse=True
    )
    return explanation[:5]
