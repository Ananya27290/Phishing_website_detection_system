import re
import pickle
import numpy as np

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from shap_explainer import get_shap_explanation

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
# MAX LENGTH
# =========================

MAX_LEN = 100

# =========================
# CLEAN URL
# =========================

def clean_url(url):

    url = str(url)

    url = url.lower()

    url = re.sub(r"https?://", "", url)

    url = re.sub(r"www\.", "", url)

    return url

# =========================
# FEATURE EXTRACTION
# =========================

def extract_features(original_url, cleaned_url):

    features = []

    # =========================
    # URL Length
    # =========================

    features.append(len(cleaned_url))

    # =========================
    # Dot Count
    # =========================

    features.append(cleaned_url.count('.'))

    # =========================
    # Hyphen Count
    # =========================

    features.append(cleaned_url.count('-'))

    # =========================
    # Digit Count
    # =========================

    features.append(
        sum(c.isdigit() for c in cleaned_url)
    )

    # =========================
    # HTTPS Detection
    # =========================

    features.append(
        1 if original_url.startswith("https://")
        else 0
    )

    # =========================
    # Suspicious Keywords
    # =========================

    suspicious_words = [
        'login',
        'verify',
        'secure',
        'update',
        'account',
        'bank',
        'signin',
        'confirm',
        'password',
        'wallet'
    ]

    suspicious_count = sum(
        word in cleaned_url
        for word in suspicious_words
    )

    features.append(suspicious_count)

    # =========================
    # IP ADDRESS DETECTION
    # =========================

    ip_pattern = r'(\d{1,3}\.){3}\d{1,3}'

    features.append(
        1 if re.search(ip_pattern, cleaned_url)
        else 0
    )

    # =========================
    # @ SYMBOL DETECTION
    # =========================

    features.append(
        1 if '@' in cleaned_url
        else 0
    )

    # =========================
    # DOUBLE SLASH DETECTION
    # =========================

    redirect_check_url = (
    original_url.replace("https://", "")
                .replace("http://", "")
    )   

    features.append(
    redirect_check_url.count('//')
    )
    # =========================
    # URL SHORTENER DETECTION
    # =========================

    domain = cleaned_url.split('/')[0]

    shorteners = {
        'bit.ly',
        'tinyurl.com',
        'goo.gl',
        't.co',
        'ow.ly'
    }

    features.append(
        int(domain in shorteners)
)

    # =========================
    # SUSPICIOUS TLD
    # =========================

    suspicious_tlds = [
        '.tk',
        '.xyz',
        '.top',
        '.club',
        '.online',
        '.ru'
    ]

    features.append(
        1 if any(
            tld in cleaned_url
            for tld in suspicious_tlds
        )
        else 0
    )

    return features

# =========================
# EXPLAINABLE AI FUNCTION
# =========================

def explain_url(url):

    cleaned_url = clean_url(url)

    # =========================
    # TOKENIZE URL
    # =========================

    sequence = tokenizer.texts_to_sequences(
        [url.lower()]
    )

    padded = pad_sequences(
        sequence,
        maxlen=MAX_LEN,
        padding='post'
    )

    # =========================
    # EXTRACT FEATURES
    # =========================

    features = np.array([
        extract_features(url, cleaned_url)
    ])

    scaled_features = scaler.transform(features)

    shap_explanation = get_shap_explanation(
        scaled_features
    )

    # =========================
    # MODEL PREDICTION
    # =========================

    prediction = model.predict(
        [padded, scaled_features],
        verbose=0
    )[0][0]

    prediction = float(prediction)

    print("Model Prediction:", prediction)

    # =========================
    # FEATURE-BASED RISK BOOST
    # =========================


    # =========================
    # EXPLANATION LIST
    # =========================

    explanation = []

    # =========================
    # URL LENGTH
    # =========================

    if features[0][0] > 75:

        explanation.append(
            "⚠ URL is unusually long"
        )

    else:

        explanation.append(
            "✔ URL length appears normal"
        )

    # =========================
    # DOT COUNT
    # =========================

    if features[0][1] > 3:

        explanation.append(
            "⚠ Multiple subdomains detected"
        )

    else:

        explanation.append(
            "✔ Domain structure looks normal"
        )

    # =========================
    # HYPHEN COUNT
    # =========================

    if features[0][2] > 2:

        explanation.append(
            "⚠ Excessive hyphens found"
        )

    else:

        explanation.append(
            "✔ URL formatting appears clean"
        )

    # =========================
    # DIGIT COUNT
    # =========================

    if features[0][3] > 5:

        explanation.append(
            "⚠ Large number of digits detected"
        )

    else:

        explanation.append(
            "✔ Numeric usage appears safe"
        )

    # =========================
    # HTTPS
    # =========================

    if features[0][4] == 0:

        explanation.append(
            "⚠ HTTPS security not detected"
        )

    else:

        explanation.append(
            "✔ HTTPS security enabled"
        )

    # =========================
    # SUSPICIOUS KEYWORDS
    # =========================

    if features[0][5] > 0:

        explanation.append(
            "⚠ Suspicious phishing keywords found"
        )

    else:

        explanation.append(
            "✔ No suspicious keywords detected"
        )

    # =========================
    # IP ADDRESS
    # =========================

    if features[0][6] == 1:

        explanation.append(
            "⚠ IP address detected in URL"
        )

    else:

        explanation.append(
            "✔ Domain name structure appears safe"
        )

    # =========================
    # @ SYMBOL
    # =========================

    if features[0][7] == 1:

        explanation.append(
            "⚠ @ symbol detected"
        )

    # =========================
    # DOUBLE SLASH
    # =========================

    if features[0][8] > 0:

        explanation.append(
            "⚠ Suspicious redirect pattern detected"
        )

    # =========================
    # URL SHORTENER
    # =========================

    if features[0][9] == 1:

        explanation.append(
            "⚠ URL shortener detected"
        )

    # =========================
    # SUSPICIOUS TLD
    # =========================

    if features[0][10] == 1:

        explanation.append(
            "⚠ Suspicious domain extension detected"
        )

    # =========================
    # RISK LEVEL
    # =========================

    if prediction > 0.85:

        risk_level = "High Risk"

    elif prediction > 0.60:

        risk_level = "Medium Risk"

    else:

        risk_level = "Low Risk"

    # =========================
    # FINAL RESULT
    # =========================
    if prediction > 0.65:

        result = "Phishing Website"

        confidence = round(
            prediction * 100,
            2
        )

    else:

        result = "Legitimate Website"

        confidence = round(
            (1 - prediction ) * 100,
            2
        )
        confidence = min(confidence, 99.99)

    # =========================
    # RETURN DATA
    # =========================

    return {

        "result": result,

        "confidence": confidence,

        "risk_level": risk_level,

        "prediction_probability": float(prediction),
        "shap_explanation": shap_explanation,

        "features": {

            "URL Length": int(features[0][0]),

            "Dots Count": int(features[0][1]),

            "Hyphen Count": int(features[0][2]),

            "Digits Count": int(features[0][3]),

            "HTTPS Security": int(features[0][4]),

            "Suspicious Keywords": int(features[0][5]),

            "IP Address": int(features[0][6]),

            "At Symbol": int(features[0][7]),

            "Double Slash": int(features[0][8]),

            "URL Shortener": int(features[0][9]),

            "Suspicious TLD": int(features[0][10])
        },

        "explanation": explanation
    }