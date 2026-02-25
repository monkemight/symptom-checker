from flask import Flask, request, jsonify, render_template
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)

# Load model and symptoms
with open('model/symptom_checker_model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('model/symptoms.pkl', 'rb') as f:
    symptoms = pickle.load(f)

all_symptoms = symptoms  # keep full list for model
symptoms = [s for s in symptoms if not s.startswith('Unnamed')]

@app.route('/')
def home():
    return render_template('index.html', symptoms=symptoms)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    selected_symptoms = data.get('symptoms', [])
    
    # Create input dataframe matching exact feature names model was trained on
    input_df = pd.DataFrame([{s: 0 for s in all_symptoms}])
    for symptom in selected_symptoms:
        if symptom in all_symptoms:
            input_df[symptom] = 1
    
    probabilities = model.predict_proba(input_df)[0]
    top3_indices = np.argsort(probabilities)[::-1][:3]
    
    results = []
    for i in top3_indices:
        results.append({
            'disease': model.classes_[i],
            'confidence': round(probabilities[i] * 100, 2)
        })
    
    return jsonify({'predictions': results})

if __name__ == '__main__':
    app.run(debug=True)