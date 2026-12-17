# 🛡️ Open Source Spam Message Detector in Python

An end-to-end Spam Message Detection system built using open-source Python tools (`scikit-learn`, `pandas`, `nltk`, `streamlit`, `joblib`).

## 🌟 Features
- **Strict Data Pipeline**: Train/Test split before vectorization to avoid data leakage.
- **NLP Text Normalization**: URL/Email stripping, punctuation removal, stop-word filtering, and n-gram TF-IDF vectorization with sublinear scaling.
- **Multi-Model Benchmarking**: Trains and compares 4 machine learning algorithms:
  1. Multinomial Naive Bayes (`MultinomialNB`)
  2. Logistic Regression (`LogisticRegression`)
  3. Linear Support Vector Classifier (`LinearSVC`)
  4. Random Forest Classifier (`RandomForestClassifier`)
- **Evaluation Metrics**: Calculates Accuracy, Precision, Recall, F1-Score, ROC-AUC, and Confusion Matrix.
- **Interactive Streamlit Web Dashboard**: Real-time message testing, confidence scores, preprocessed tokens, metrics table, and keyword feature analysis.
- **Command-Line Interface (CLI)**: Fast CLI for model training, evaluation, single message prediction, and automated testing.

---

## 🚀 Quick Start Guide

### 1. Set Up Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# On Windows:
.venv\Scripts\python.exe -m pip install -r requirements.txt
# On Linux/macOS:
source .venv/bin/activate && pip install -r requirements.txt
```

---

### 2. Train Models & Run CLI Benchmarks
Train models and compare performance metrics:
```bash
.venv\Scripts\python.exe cli.py train
```

Run demo automated predictions:
```bash
.venv\Scripts\python.exe cli.py demo
```

Classify a custom message via terminal:
```bash
.venv\Scripts\python.exe cli.py predict --message "CONGRATS! You won $1000 cash prize! Call 800-123-4567 now!"
```

---

### 3. Launch Streamlit Web Application
Launch the interactive web UI in your browser:
```bash
.venv\Scripts\python.exe -m streamlit run app.py
```

---

## 📁 Project Structure
```
spam_detector/
├── data/
│   └── sms_spam_collection.csv      # SMS Spam dataset
├── models/
│   ├── best_model.pkl               # Saved classifier artifact
│   ├── vectorizer.pkl               # Saved TF-IDF vectorizer artifact
│   └── full_pipeline.pkl            # Complete sklearn Pipeline object
├── src/
│   ├── __init__.py
│   ├── data_loader.py               # Dataset fetcher & preprocessor
│   ├── text_preprocessor.py         # NLP text cleaner & TF-IDF vectorizer
│   ├── model_trainer.py             # Model training, comparison & persistence
│   └── evaluator.py                 # Metrics computation & reporting
├── app.py                           # Streamlit web UI
├── cli.py                           # Command Line Interface
├── requirements.txt                 # Project dependencies
└── README.md                        # Documentation
```
