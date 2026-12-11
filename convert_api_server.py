import re
import time
import pickle
import hashlib
import numpy as np
import onnxruntime as ort
import json
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from shap_explainer2 import get_shap_explanation
from urllib.parse import urlparse

app = FastAPI(title="Real-Time Phishing Defense API", version="2.0")

# Allow Chrome Extension to query this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Load ONNX Model (Fast CPU inference, zero TensorFlow overhead)
ort_session = ort.InferenceSession("saved_models/best_model_dataset2.onnx")
INPUT_NAMES = [inp.name for inp in ort_session.get_inputs()]

# 2. Load Tokenizer & Scaler from Dataset 2
with open("dataset/dataset2/tokenizer_dataset2.json", "r") as f:
    word_index = json.load(f)

with open("dataset/dataset2/scaler_dataset2.pkl", "rb") as f:
    scaler = pickle.load(f)

MAX_LEN = 100
SCAN_CACHE = {}

class ScanRequest(BaseModel):
    url: str

def pad_seq(seq, maxlen=100):
    """Lightweight replacement for keras.preprocessing.sequence.pad_sequences"""
    arr = np.zeros((1, maxlen), dtype=np.float32)
    if seq and len(seq[0]) > 0:
        trunc = seq[0][:maxlen]
        arr[0, :len(trunc)] = trunc
    return arr

def extract_features_aligned(url: str):
    """Matches preprocess_dataset2.py feature extraction for consistent scaling."""
    url_lower = str(url).lower().strip()
    features = [
        len(url_lower),                                                     # 0: URL Length
        url_lower.count('.'),                                               # 1: Dot Count
        url_lower.count('-'),                                               # 2: Hyphen Count
        sum(c.isdigit() for c in url_lower),                                # 3: Digit Count
        1 if url_lower.startswith("https") else 0,                          # 4: HTTPS Presence
        sum(w in url_lower for w in [                                       # 5: Suspicious Keywords
            'login', 'verify', 'secure', 'update', 'signin',
            'confirm', 'password', 'webscr', 'cgi-bin'
        ]),
        1 if re.search(r'(\d{1,3}\.){3}\d{1,3}', url_lower) else 0,         # 6: IP Address
        1 if '@' in url_lower else 0,                                       # 7: @ Symbol
        url_lower.replace("https://", "").replace("http://", "").count('//'), # 8: Double Slash
        1 if any(s in url_lower for s in [                                  # 9: URL Shortener
            'bit.ly', 'tinyurl', 'goo.gl', 't.co', 'ow.ly'
        ]) else 0,
        1 if any(tld in url_lower for tld in [                              # 10: Suspicious TLD
            '.tk', '.xyz', '.top', '.club', '.online', '.ru'
        ]) else 0,
    ]
    return features

@app.get("/health")
def health_check():
    return {"status": "online", "engine": "ONNXRuntime", "inputs": INPUT_NAMES}

@app.post("/api/v1/scan")
def scan_url(payload: ScanRequest):
    start_time = time.perf_counter()
    url = payload.url.strip()
    if not url:
        raise HTTPException(status_code=400, detail="URL cannot be empty")

    cache_key = hashlib.sha256(url.encode()).hexdigest()

    # Serve from cache in < 1ms if already scanned
    if cache_key in SCAN_CACHE:
        cached_resp = SCAN_CACHE[cache_key].copy()
        cached_resp["cached"] = True
        cached_resp["latency_ms"] = round((time.perf_counter() - start_time) * 1000, 2)
        return cached_resp

    # 1. Tokenize & Pad (matches tokenizer_dataset2.pkl trained on raw URLs)
    seq = [[word_index.get(ch, 0) for ch in url.lower()]]

    padded = pad_seq(seq, maxlen=MAX_LEN)

    # 2. Extract & Scale Lexical Features
    raw_features = np.array([extract_features_aligned(url)], dtype=np.float32)
    scaled_features = scaler.transform(raw_features).astype(np.float32)

    # 3. ONNX Inference
    prediction = float(ort_session.run(
        None,
        {INPUT_NAMES[0]: padded, INPUT_NAMES[1]: scaled_features}
    )[0][0][0])

    # 4. SHAP Explainability
    try:
        shap_explanation = get_shap_explanation(scaled_features)
    except Exception:
        shap_explanation = []

    # 5. Human-Readable Rules
    f = raw_features[0]
    reasons = []
    if f[6] == 1: reasons.append("Raw IP address used instead of domain name")
    if f[5] > 0:  reasons.append(f"Contains {int(f[5])} suspicious phishing keyword(s)")
    if f[4] == 0: reasons.append("Missing HTTPS encryption")
    if f[9] == 1: reasons.append("Uses a URL shortening service")
    if f[10] == 1: reasons.append("High-risk domain extension (.tk/.xyz/.top)")
    if f[0] > 75: reasons.append(f"Unusually long URL ({int(f[0])} chars)")
    if f[1] > 3:  reasons.append(f"Excessive subdomains ({int(f[1])} dots)")
    if f[7] == 1: reasons.append("Contains '@' redirect obfuscation symbol")
    if not reasons:
        reasons.append("Clean URL structure and standard domain formatting")

    # 6. Threat Classification
    domain = urlparse(url).netloc.lower()
    trusted_suffixes = (".gov.in", ".nic.in", ".bank.in", ".ac.in", ".edu", ".gov")

    if domain.endswith(trusted_suffixes) and f[6] == 0 and f[7] == 0:
        is_phishing = False
        confidence = max(round((1 - prediction) * 100, 2), 95.0)
        threat_level = "VERIFIED SAFE"
        reasons.insert(0, f"Verified institutional domain ({domain.split('.')[-2]}.{domain.split('.')[-1]})")
    else:
        is_phishing = prediction > 0.65
        if is_phishing:
            confidence = round(prediction * 100, 2)
            threat_level = "CRITICAL" if confidence >= 90 else ("HIGH RISK" if confidence >= 75 else "MEDIUM RISK")
        else:
            confidence = min(round((1 - prediction) * 100, 2), 99.99)
            threat_level = "SAFE" if confidence >= 70 else "LOW RISK"

    response = {
        "url": url,
        "is_phishing": is_phishing,
        "result": "Phishing Website" if is_phishing else "Legitimate Website",
        "confidence": confidence,
        "threat_level": threat_level,
        "shap_explanation": shap_explanation,
        "explanation": reasons,
        "cached": False,
        "latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
    }

    SCAN_CACHE[cache_key] = response
    return response
