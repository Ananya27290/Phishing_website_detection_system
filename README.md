# 🛡️ AI Phishing Defense System (CNN-BiLSTM + ONNX + SHAP + Chrome Extension)

A real-time, full-stack phishing detection and Explainable AI (XAI) browser defense system. Originally built as a static URL analyzer, this system has been re-architected into a low-latency **FastAPI** microservice powered by **ONNX Runtime**, **SHAP** feature attribution, **SHA-256** caching, **Docker**, and a **Manifest V3 Chrome Extension**.

---

## 🏗️ System Architecture

```text
┌─────────────────────────────┐        POST /api/v1/scan         ┌─────────────────────────────────────────┐
│   Chrome Extension (MV3)    │ ───────────────────────────────► │         FastAPI Microservice            │
│  - background.js (Auto-Scan)│                                  │  - SHA-256 In-Memory Response Cache     │
│  - popup.js (SHAP & Alerts) │ ◄─────────────────────────────── │  - Verified Domain Reputation Fast-Path │
└─────────────────────────────┘   JSON (Verdict, SHAP, Latency)  └────────────────────┬────────────────────┘
                                                                                      │
                                                                                      ▼
                                                                 ┌─────────────────────────────────────────┐
                                                                 │       Inference & XAI Engine (CPU)      │
                                                                 │  - ONNX Runtime (Hybrid CNN-BiLSTM)     │
                                                                 │  - SHAP KernelExplainer (10 K-Means)    │
                                                                 │  - Pure-JSON Tokenizer + StandardScaler │
                                                                 └─────────────────────────────────────────┘
```

---

## 🚀 Key Engineering Highlights

* **Hybrid Deep Learning Engine (95.76% Accuracy):** Fuses a character-level **1D-CNN + BiLSTM** branch (capturing local n-gram patterns and sequential context) with **11 engineered lexical features** (URL length, dot/hyphen/digit counts, HTTPS presence, suspicious keywords, raw IP usage, `@` obfuscation, double slashes, shorteners, and high-risk TLDs).
* **Zero-TensorFlow Production Inference (ONNX Runtime):** Exported trained Keras weights (`.h5`) to **ONNX** (`.onnx`) and migrated the tokenizer vocabulary to pure JSON, eliminating heavy framework overhead in production and shrinking the Docker image to ~300 MB.
* **Sub-Millisecond Latency Optimization:**
  * Summarized SHAP background training samples into **10 representative centroids** via `shap.kmeans` running on ONNX Runtime.
  * Implemented **SHA-256 URL caching**, reducing repeat-domain scan latency from **~26,000 ms** down to **0.03 ms**.
* **Hybrid Reputation + ML Decision Layer:** Combines neural network probability scores with an institutional domain fast-path (`.bank.in`, `.gov.in`, `.nic.in`, `.edu`) to prevent false positives on legitimate multi-subdomain portals.
* **Real-Time Browser Protection (Manifest V3):** Background service worker (`background.js`) automatically scans active tabs on navigation, updating toolbar badges (`OK` / `!`) and surfacing real-time SHAP feature impacts in the popup UI.

---

## ⚡ Performance Benchmarks

| Metric / Optimization Stage | Inference Engine | Latency per Scan |
| :--- | :--- | :--- |
| Baseline Keras + Full SHAP (100 samples) | TensorFlow / Keras | ~26,138 ms |
| Optimized ONNX + K-Means SHAP (10 clusters) | ONNX Runtime | ~35 ms |
| **Cached Domain Lookup (SHA-256)** | **ONNX + FastAPI Cache** | **0.03 ms** |

---

## 📂 Project Structure

```text
phising_detection/
├── convert_api_server.py       # FastAPI microservice with SHA-256 caching & domain rules
├── shap_explainer2.py          # ONNX-accelerated SHAP KernelExplainer
├── convert_to_onnx.py          # Keras (.h5) to ONNX (.onnx) model export script
├── Dockerfile                  # Lightweight python:3.10-slim container configuration
├── requirements-prod.txt       # Minimal production dependencies (no TensorFlow)
├── saved_models/
│   └── best_model_dataset2.onnx
├── dataset/dataset2/
│   ├── tokenizer_dataset2.json # Pure-JSON character vocabulary
│   ├── scaler_dataset2.pkl     # Fitted StandardScaler for lexical features
│   └── X_feat_train_dataset2.npy
└── extension/                  # Chrome Extension (Manifest V3)
    ├── manifest.json
    ├── background.js           # Automatic tab scanning & badge/notification alerts
    ├── popup.html
    └── popup.js                # Live threat score, SHAP impacts & latency display
```

---

## 🛠️ Quick Start

### Option 1: Run with Docker (Recommended)

```bash
# 1. Build the production container
docker build -t phishing-defense-api .

# 2. Run the API server on port 8000
docker run -p 8000:8000 phishing-defense-api
```

### Option 2: Run Locally with Python

```bash
# 1. Activate virtual environment and install dependencies
pip install -r requirements-prod.txt

# 2. Start the FastAPI server
uvicorn convert_api_server:app --reload --port 8000
```

Interactive API documentation (Swagger UI) is available at **`http://localhost:8000/docs`**.

---

## 🧩 Load the Chrome Extension

1. Open Google Chrome and navigate to **`chrome://extensions/`**.
2. Enable **Developer mode** (top-right toggle).
3. Click **Load unpacked** and select the **`extension/`** directory from this repository.
4. Browse any website—the extension will automatically scan the URL in the background and display live **SHAP explanations** and **scan latency** when clicked.

---

## 🔮 Future Enhancements

* **Distributed Caching:** Migrate in-memory SHA-256 caching to **Redis** for multi-worker horizontal scaling.
* **Multi-Modal DOM Inspection:** Extract lightweight client-side HTML signals (login form targets, hidden iframes) via content scripts to detect phishing pages hosted on compromised legitimate domains.
