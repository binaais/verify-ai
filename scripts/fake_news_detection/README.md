# 🔍 Fake News Detection using Machine Learning

A complete beginner-friendly Data Science project that uses Machine Learning to detect fake news articles.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![ML](https://img.shields.io/badge/Machine%20Learning-scikit--learn-orange)
![NLP](https://img.shields.io/badge/NLP-NLTK-green)

## 📋 Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Installation](#installation)
- [Usage](#usage)
- [How It Works](#how-it-works)
- [Model Performance](#model-performance)
- [Streamlit Web App](#streamlit-web-app)
- [Contributing](#contributing)

## 🎯 Overview

This project demonstrates how to build a Fake News Detection system using Natural Language Processing (NLP) and Machine Learning. It's designed to be educational and beginner-friendly, with detailed comments explaining every step.

### Features

- ✅ Complete data preprocessing pipeline
- ✅ TF-IDF feature extraction
- ✅ Multiple ML models (Logistic Regression, Naive Bayes)
- ✅ Comprehensive model evaluation
- ✅ Beautiful visualizations
- ✅ Interactive prediction function
- ✅ Streamlit web application

## 📁 Project Structure

```
fake_news_detection/
│
├── data/                       # Dataset folder
│   ├── Fake.csv               # Fake news articles
│   └── True.csv               # Real news articles
│
├── model/                      # Saved models
│   ├── tfidf_vectorizer.pkl   # TF-IDF vectorizer
│   ├── logistic_regression.pkl
│   ├── naive_bayes.pkl
│   └── best_model.pkl
│
├── visualizations/             # Generated plots
│   ├── class_distribution.png
│   ├── common_words.png
│   ├── word_comparison.png
│   ├── model_comparison.png
│   └── roc_curves.png
│
├── src/                        # Source code modules
│   ├── __init__.py
│   ├── data_preprocessing.py  # Text cleaning & preprocessing
│   ├── feature_engineering.py # TF-IDF vectorization
│   ├── model_training.py      # Model training functions
│   ├── model_evaluation.py    # Evaluation metrics
│   ├── visualization.py       # Plotting functions
│   └── prediction.py          # Prediction functions
│
├── notebooks/                  # Jupyter notebooks (optional)
│
├── main.py                     # Main training script
├── streamlit_app.py           # Web application
├── requirements.txt           # Dependencies
└── README.md                  # This file
```

## 📊 Dataset

This project uses the **Fake and Real News Dataset** from Kaggle.

### Dataset Details

| Feature | Description |
|---------|-------------|
| **Source** | Kaggle |
| **Total Articles** | ~44,000 |
| **Fake News** | ~23,000 |
| **Real News** | ~21,000 |
| **Columns** | title, text, subject, date |

### Download Dataset

1. Visit: [Kaggle - Fake and Real News Dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
2. Download `Fake.csv` and `True.csv`
3. Place them in the `data/` folder

> **Note:** If you don't have the dataset, the script will create a sample dataset for demonstration purposes.

## 🚀 Installation

### Prerequisites

- Python 3.8 or higher
- pip or uv package manager

### Step 1: Navigate to the project

```bash
cd scripts/fake_news_detection
```

### Step 2: Create virtual environment (recommended)

```bash
# Using uv (recommended)
uv venv
source .venv/bin/activate  # Linux/Mac
.venv\Scripts\activate     # Windows

# Or using venv
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate      # Windows
```

### Step 3: Install dependencies

```bash
# Using uv
uv pip install pandas numpy scikit-learn nltk matplotlib seaborn wordcloud streamlit joblib

# Or using pip
pip install pandas numpy scikit-learn nltk matplotlib seaborn wordcloud streamlit joblib
```

## 💻 Usage

### Option 1: Run the Complete Pipeline

```bash
python main.py
```

This will:
1. Load and preprocess the dataset
2. Create TF-IDF features
3. Train Logistic Regression and Naive Bayes models
4. Evaluate and compare models
5. Save trained models
6. Generate visualizations

### Option 2: Run the Web Application

```bash
streamlit run streamlit_app.py
```

This launches an interactive web interface where you can paste news articles and get instant predictions.

### Option 3: Use Individual Modules

```python
from src.data_preprocessing import preprocess_text
from src.prediction import predict_single

# Preprocess text
clean_text = preprocess_text("Your news article here...")

# Load model and vectorizer
import joblib
model = joblib.load('model/best_model.pkl')
vectorizer = joblib.load('model/tfidf_vectorizer.pkl')

# Make prediction
prediction, confidence = predict_single(article, model, vectorizer)
print(f"Prediction: {prediction}, Confidence: {confidence:.2%}")
```

## 🔧 How It Works

### 1. Data Preprocessing

```python
# Original text
"BREAKING NEWS!!! Scientists discover cure at http://link.com"

# After preprocessing
"breaking news scientists discover cure"
```

Steps:
- Convert to lowercase
- Remove URLs
- Remove punctuation
- Remove numbers
- Remove stopwords

### 2. Feature Engineering (TF-IDF)

TF-IDF (Term Frequency-Inverse Document Frequency) converts text into numerical vectors:

```
TF-IDF = TF × IDF

TF = count(word) / total_words_in_document
IDF = log(total_documents / documents_containing_word)
```

Words that are frequent in a document but rare across all documents get higher scores.

### 3. Model Training

**Logistic Regression:**
- Linear classifier
- Fast and interpretable
- Good for high-dimensional data

**Naive Bayes:**
- Probabilistic classifier
- Very fast training
- Works well with text data

### 4. Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **Accuracy** | % of correct predictions |
| **Precision** | Of predicted Real, how many were actually Real? |
| **Recall** | Of actual Real, how many did we predict? |
| **F1-Score** | Balance between precision and recall |
| **ROC-AUC** | Model's ability to distinguish classes |

## 📈 Model Performance

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Logistic Regression | ~95% | ~95% | ~95% | ~95% |
| Naive Bayes | ~93% | ~94% | ~92% | ~93% |

> Note: Actual results may vary based on the dataset used.

## 🌐 Streamlit Web App

The web app provides:
- 📝 Text input area for pasting articles
- 🎯 One-click analysis
- 📊 Confidence scores
- 📈 Analysis details
- ⚠️ Warning indicators

### Screenshots

```
┌─────────────────────────────────────────────┐
│  🔍 Fake News Detector                      │
│─────────────────────────────────────────────│
│  [Enter news article here...]               │
│                                             │
│  [🔍 Analyze]                               │
│                                             │
│  ┌─────────────────────────────────────┐   │
│  │ ✅ LIKELY REAL NEWS                 │   │
│  │ Confidence: 94.5%                   │   │
│  └─────────────────────────────────────┘   │
└─────────────────────────────────────────────┘
```

## 📚 Learning Resources

### Understanding the Concepts

1. **TF-IDF**: [scikit-learn TF-IDF documentation](https://scikit-learn.org/stable/modules/feature_extraction.html#tfidf-term-weighting)
2. **Logistic Regression**: [StatQuest video](https://www.youtube.com/watch?v=yIYKR4sgzI8)
3. **Naive Bayes**: [StatQuest video](https://www.youtube.com/watch?v=O2L2Uv9pdDA)
4. **NLTK**: [NLTK Book](https://www.nltk.org/book/)

### Improving the Model

- Use more advanced models (SVM, Random Forest, XGBoost)
- Try deep learning (LSTM, BERT, Transformers)
- Collect more diverse training data
- Experiment with different preprocessing techniques
- Use word embeddings (Word2Vec, GloVe)

## 🤝 Contributing

Contributions are welcome! Here are some ideas:

- [ ] Add more ML models
- [ ] Implement BERT-based classification
- [ ] Add more visualization options
- [ ] Support multiple languages
- [ ] Add browser extension

## ⚠️ Disclaimer

This tool is for **educational purposes only**. No machine learning model is 100% accurate. Always verify news from multiple trusted sources before drawing conclusions.

## 📄 License

This project is open source and available under the MIT License.

---

Made with ❤️ for learning Data Science and Machine Learning
