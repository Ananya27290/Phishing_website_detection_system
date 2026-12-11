FROM python:3.10-slim

WORKDIR /app

# Install dependencies
COPY requirements-prod.txt .
RUN pip install --no-cache-dir -r requirements-prod.txt

# Copy API code, ONNX model, and Dataset 2 artifacts
COPY convert_api_server.py shap_explainer2.py ./
COPY saved_models/best_model_dataset2.onnx ./saved_models/
COPY dataset/dataset2/tokenizer_dataset2.json dataset/dataset2/scaler_dataset2.pkl dataset/dataset2/X_feat_train_dataset2.npy ./dataset/dataset2/

EXPOSE 8000

# Start the FastAPI server
CMD ["uvicorn", "convert_api_server:app", "--host", "0.0.0.0", "--port", "8000"]
