import os
import io
import json
import librosa
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from scipy.spatial.distance import cosine

app = Flask(__name__)
CORS(app)

DATA_DIR = r"d:\pokemon_app\data\sound"
LABEL_FILE = r"d:\pokemon_app\mobile_app\assets\model\labels.json"

print("Loading labels...")
with open(LABEL_FILE, "r") as f:
    labels = json.load(f) # e.g. ["1", "2", "3", ...]

print("Precomputing MFCCs for all reference files...")
reference_mfccs = {}
for idx, label_name in labels.items():
    filepath = os.path.join(DATA_DIR, f"{label_name}.MP3")
    if os.path.exists(filepath):
        y, sr = librosa.load(filepath, sr=16000)
        # Compute MFCC and take the mean across time
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        mfcc_mean = np.mean(mfcc, axis=1)
        reference_mfccs[label_name] = mfcc_mean
    else:
        print(f"Warning: {filepath} not found")

print(f"Loaded {len(reference_mfccs)} reference audio files.")

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'audio' not in request.files:
        return jsonify({"error": "No audio file provided"}), 400
    
    file = request.files['audio']
    audio_bytes = file.read()
    
    try:
        # Check if format is raw_float32
        if request.form.get('format') == 'raw_float32':
            y = np.frombuffer(audio_bytes, dtype=np.float32)
            sr = 16000
        else:
            # Read audio from bytes
            y, sr = librosa.load(io.BytesIO(audio_bytes), sr=16000)
        
        # Trim silence to make comparison more robust
        y_trimmed, _ = librosa.effects.trim(y, top_db=20)
        
        if len(y_trimmed) == 0:
            return jsonify({"error": "Audio is silent"}), 400

        # Compute MFCC mean
        mfcc_query = librosa.feature.mfcc(y=y_trimmed, sr=sr, n_mfcc=20)
        mfcc_query_mean = np.mean(mfcc_query, axis=1)
        
        # Find best match using Cosine Distance
        best_label = None
        min_distance = float('inf')
        
        for label, mfcc_ref in reference_mfccs.items():
            distance = cosine(mfcc_query_mean, mfcc_ref)
            if distance < min_distance:
                min_distance = distance
                best_label = label
                
        if best_label is None:
            return jsonify({"error": "No match found"}), 404
            
        print(f"Best match: {best_label} with distance {min_distance}")
        return jsonify({
            "pokemon_id": best_label,
            "confidence": float(max(0.0, 1.0 - distance)), # Rough proxy for confidence
            "distance": float(min_distance)
        })
    except Exception as e:
        print("Error during analysis:", e)
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000)
