import os
import pickle
from flask import Flask, request, jsonify

app = Flask(__name__)

# Use the absolute path to your project folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load model and vectorizer with full paths
try:
    with open(os.path.join(BASE_DIR, 'model.pkl'), 'rb') as f:
        model = pickle.load(f)
    with open(os.path.join(BASE_DIR, 'vectorizer.pkl'), 'rb') as f:
        vectorizer = pickle.load(f)
    print("✅ Model and Vectorizer loaded successfully.")
except FileNotFoundError as e:
    print(f"❌ Error: Could not find model files. {e}")
@app.route('/')
def home():
    return "<h1>Spam Classifier API is Running!</h1><p>Use POST requests on /predict to get results.</p>"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    
    # 1. Check if data exists and contains 'text'
    if not data or 'text' not in data:
        return jsonify({'error': 'No text provided'}), 400

    text = data['text']
    
    try:
        # 2. Transform and Predict
        text_vec = vectorizer.transform([text])
        pred = model.predict(text_vec)[0]
        
        # 3. Return JSON response
        return jsonify({
            'text_received': text,
            'prediction': 'spam' if pred == 1 else 'ham',
            'status': 'success'
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
