import os
import joblib
import torch
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from model.net import MLP  # Imports your model architecture from model/net.py

app = Flask(__name__)
CORS(app)  # Enable CORS to allow external apps (like your React UI) to connect

# --- Configuration & Paths ---
# Use absolute paths to ensure the server finds files no matter where it starts
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SCALER_PATH = os.path.join(BASE_DIR, "outputs", "scaler.joblib")
MODEL_PATH = os.path.join(BASE_DIR, "outputs", "best_model.pth")

# --- Load Model Artifacts ---
print("Loading model artifacts...")
model = None
scaler = None

try:
    if os.path.exists(SCALER_PATH) and os.path.exists(MODEL_PATH):
        # 1. Load Scaler
        scaler = joblib.load(SCALER_PATH)
        
        # 2. Initialize Model
        # We infer input dimensions from the scaler (e.g., 7 features)
        input_dim = scaler.mean_.shape[0] 
        model = MLP(input_dim=input_dim, hidden=[64, 32], dropout=0.0)
        
        # 3. Load Weights
        model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
        model.eval() # Set to evaluation mode (turns off dropout)
        print("✅ Model and Scaler loaded successfully!")
    else:
        print(f"❌ Error: Files not found at {SCALER_PATH} or {MODEL_PATH}")
except Exception as e:
    print(f"❌ Error loading artifacts: {e}")

# --- Routes ---

@app.route('/', methods=['GET'])
def health_check():
    """Simple check to see if server is running"""
    return jsonify({
        "status": "active", 
        "service": "Student Risk Prediction API", 
        "model_loaded": model is not None
    })

@app.route('/predict', methods=['POST'])
def predict():
    """
    Main prediction endpoint.
    Expected JSON: {"features": [[80, 150, 60, 0, 2, 5, 1]]}
    """
    if model is None or scaler is None:
        return jsonify({'status': 'error', 'message': 'Model not loaded on server.'}), 500

    try:
        # 1. Parse Input
        data = request.get_json(force=True)
        if 'features' not in data:
            return jsonify({'status': 'error', 'message': 'Missing "features" key in JSON'}), 400
            
        features_raw = np.array(data['features'])
        
        # 2. Scale Data (Critical step!)
        features_scaled = scaler.transform(features_raw)
        
        # 3. Predict with Neural Network
        with torch.no_grad():
            tensor_in = torch.tensor(features_scaled, dtype=torch.float32)
            logit = model(tensor_in)
            prob = torch.sigmoid(logit).item()
            
        # 4. Format Response
        risk_level = 'High' if prob > 0.7 else 'Medium' if prob > 0.4 else 'Low'
        
        return jsonify({
            'status': 'success',
            'risk_score': round(prob, 4),
            'risk_level': risk_level
        })

    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500

if __name__ == '__main__':
    # Local development run
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)))