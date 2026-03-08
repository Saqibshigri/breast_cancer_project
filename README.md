# 🔬 Breast Cancer Detection Model

A machine learning project that classifies breast tumors as **Benign** or **Malignant** using the **Wisconsin Breast Cancer Diagnostic Dataset**.

---

## 📁 Project Structure

```
breast_cancer_project/
├── train_model.py          ← Train all 4 models, saves .pkl files
├── predict.py              ← Use the best model for predictions
├── requirements.txt        ← Python dependencies
├── model/
│   ├── best_model.pkl              ← 🏆 Best model (SVM RBF, AUC=0.9957)
│   ├── logistic_regression.pkl     ← Logistic Regression (AUC=0.9954)
│   ├── random_forest.pkl           ← Random Forest (AUC=0.9937)
│   ├── gradient_boosting.pkl       ← Gradient Boosting (AUC=0.9888)
│   ├── svm_rbf.pkl                 ← SVM with RBF kernel (AUC=0.9957)
│   └── metadata.json               ← Feature names, stats, results
└── data/
    └── breast_cancer_dataset.csv   ← Full dataset (569 samples, 30 features)
```

---

## 🧬 Dataset

- **Source:** UCI Wisconsin Breast Cancer Diagnostic Dataset
- **Samples:** 569 (357 Benign, 212 Malignant)
- **Features:** 30 numeric features computed from FNA (Fine Needle Aspirate) images
  - Mean, standard error, and worst values for:
    - Radius, Texture, Perimeter, Area, Smoothness
    - Compactness, Concavity, Concave Points, Symmetry, Fractal Dimension

---

## 🏆 Model Performance

| Model               | Accuracy | Precision | Recall | F1    | AUC    |
|---------------------|----------|-----------|--------|-------|--------|
| **SVM (RBF)** ⭐    | 97.37%   | 98.59%    | 97.22% | 97.90%| 0.9957 |
| Logistic Regression | 98.25%   | —         | —      | —     | 0.9954 |
| Random Forest       | 95.61%   | —         | —      | —     | 0.9937 |
| Gradient Boosting   | 95.61%   | —         | —      | —     | 0.9888 |

Best model: **SVM with RBF kernel** (highest AUC = 0.9957)

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model
```bash
python train_model.py
```

### 3. Run a prediction
```bash
python predict.py
```

### 4. Batch predict from CSV
```bash
python predict.py --input my_data.csv
```

---

## 🐍 Use in Your Code

```python
import joblib, json, pandas as pd

# Load model
model = joblib.load('model/best_model.pkl')

# Load feature names
with open('model/metadata.json') as f:
    meta = json.load(f)

# Create sample input (30 features)
sample = pd.DataFrame([{...your 30 feature values...}])[meta['feature_names']]

# Predict
prediction = model.predict(sample)        # 0=malignant, 1=benign
probability = model.predict_proba(sample) # [p_malignant, p_benign]

print("Diagnosis:", meta['target_names'][prediction[0]])
```

---

## ⚠️ Disclaimer

This project is for **educational purposes only**. It is **not** a substitute for professional medical diagnosis. Always consult a qualified healthcare provider for medical decisions.

---

## 📚 References

- [UCI ML Repository - Breast Cancer Wisconsin](https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+(Diagnostic))
- Scikit-learn documentation
