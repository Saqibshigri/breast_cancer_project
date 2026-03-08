"""
predict.py — Use trained model to predict on new data
Usage:
    python predict.py                   # runs demo sample
    python predict.py --input data.csv  # predict from CSV file
"""

import numpy as np
import pandas as pd
import joblib
import json
import argparse
import os

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model', 'best_model.pkl')
META_PATH  = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'model', 'metadata.json')

def load_model():
    model = joblib.load(MODEL_PATH)
    with open(META_PATH) as f:
        meta = json.load(f)
    return model, meta

def predict(features: dict) -> dict:
    """
    Predict breast cancer diagnosis from a dict of feature values.
    Returns: { diagnosis, probability_malignant, probability_benign, confidence }
    """
    model, meta = load_model()
    feature_names = meta['feature_names']
    X = pd.DataFrame([features])[feature_names]

    pred  = model.predict(X)[0]          # 0=malignant, 1=benign
    proba = model.predict_proba(X)[0]    # [p_malignant, p_benign]

    label = meta['target_names'][pred]   # 'malignant' or 'benign'
    p_mal = float(proba[0])
    p_ben = float(proba[1])
    conf  = max(p_mal, p_ben)

    return {
        "diagnosis": label.upper(),
        "probability_malignant": round(p_mal, 4),
        "probability_benign": round(p_ben, 4),
        "confidence": round(conf, 4),
        "confidence_level": "HIGH" if conf > 0.85 else "MEDIUM" if conf > 0.65 else "LOW",
    }

def predict_from_csv(csv_path: str) -> pd.DataFrame:
    model, meta = load_model()
    df = pd.read_csv(csv_path)
    feature_names = meta['feature_names']
    X = df[feature_names]

    preds  = model.predict(X)
    probas = model.predict_proba(X)

    df['predicted_diagnosis'] = [meta['target_names'][p].upper() for p in preds]
    df['prob_malignant']       = probas[:, 0].round(4)
    df['prob_benign']          = probas[:, 1].round(4)
    return df

# ── Demo ─────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=str, help='Path to CSV file for batch prediction')
    args = parser.parse_args()

    if args.input:
        print(f"\n📂 Batch predicting from: {args.input}")
        results = predict_from_csv(args.input)
        print(results[['predicted_diagnosis', 'prob_malignant', 'prob_benign']].to_string())
    else:
        print("\n🔬 Demo Prediction — Sample Benign Case")
        benign_sample = {
            'mean radius': 12.0, 'mean texture': 17.5, 'mean perimeter': 78.0,
            'mean area': 450.0, 'mean smoothness': 0.090, 'mean compactness': 0.075,
            'mean concavity': 0.045, 'mean concave points': 0.025,
            'mean symmetry': 0.175, 'mean fractal dimension': 0.062,
            'radius error': 0.3, 'texture error': 1.2, 'perimeter error': 2.1,
            'area error': 25.0, 'smoothness error': 0.005, 'compactness error': 0.015,
            'concavity error': 0.020, 'concave points error': 0.008,
            'symmetry error': 0.018, 'fractal dimension error': 0.003,
            'worst radius': 14.0, 'worst texture': 22.0, 'worst perimeter': 92.0,
            'worst area': 620.0, 'worst smoothness': 0.120, 'worst compactness': 0.150,
            'worst concavity': 0.120, 'worst concave points': 0.060,
            'worst symmetry': 0.260, 'worst fractal dimension': 0.078,
        }
        result = predict(benign_sample)
        print(f"\n  Diagnosis          : {result['diagnosis']}")
        print(f"  Prob. Malignant    : {result['probability_malignant']*100:.2f}%")
        print(f"  Prob. Benign       : {result['probability_benign']*100:.2f}%")
        print(f"  Confidence         : {result['confidence']*100:.2f}% ({result['confidence_level']})")
        print("\n⚠️  For educational use only. Not a medical diagnosis.")
