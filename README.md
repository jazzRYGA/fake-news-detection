# Fake News Detection System

A complete Machine Learning pipeline for detecting fake news using TF-IDF vectorization and Logistic Regression.

## 🎯 Features

- **Text Preprocessing**: Advanced NLP pipeline with cleaning, normalization, and lemmatization
- **TF-IDF Vectorization**: Converts text to numerical features
- **Logistic Regression**: Binary classification model
- **Trust Score**: 0-100 confidence score based on model probability
- **Comprehensive Evaluation**: Accuracy, Precision, Recall, F1, Confusion Matrix
- **Interactive UI**: Streamlit web application for real-time predictions
- **Feature Importance**: Explainable predictions with top features

## 📁 Project Structure

```
fake-news-detection/
├── data_preprocessing.py    # Text cleaning and preprocessing
├── model_training.py        # Model training pipeline
├── evaluation.py            # Model evaluation metrics
├── inference.py             # Prediction functions
├── trust_score.py           # Trust score calculation
├── app.py                   # Streamlit web application
├── requirements.txt         # Python dependencies
├── README.md               # This file
├── models/                 # Saved models directory
│   └── fake_news_model.pkl
└── results/                # Evaluation results
    ├── confusion_matrix.png
    └── roc_curve.png
```

## 🚀 Installation

### Step 1: Clone or Download the Project

```bash
# Create project directory
mkdir fake-news-detection
cd fake-news-detection
```

### Step 2: Create Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Mac/Linux:
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Download NLTK Data

```python
# Run Python and execute:
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

## 📊 Dataset Requirements

### Expected Format

Your dataset should be a **CSV file** with the following columns:

| Column | Type | Description | Values |
|--------|------|-------------|--------|
| `text` | string | News article text | Any text |
| `label` | int/string | Class label | 0/1 or 'real'/'fake' |

### Example CSV:

```csv
text,label
"Scientists at MIT have discovered a new method for renewable energy production.",0
"SHOCKING! You won't believe what this celebrity did! Click now!",1
"The government announced new policies to address climate change.",0
"Miracle cure discovered! Doctors hate this one trick!",1
```

### Alternative Format:

If your dataset has `title` and `content` columns instead of `text`, the preprocessing script will automatically combine them.

### Recommended Datasets:

1. **LIAR Dataset**: https://www.cs.ucsb.edu/~william/data/liar_dataset.zip
2. **Fake News Dataset (Kaggle)**: https://www.kaggle.com/c/fake-news/data
3. **ISOT Fake News Dataset**: https://www.uvic.ca/engineering/ece/isot/datasets/

## 🔧 Usage

### Option 1: Train Model with Your Dataset

#### Step 1: Prepare Your Dataset

Place your CSV file in the project directory (e.g., `dataset.csv`)

#### Step 2: Train the Model

```python
# Method 1: Using the training script directly
from model_training import train_pipeline

# Train model
model, X_test, y_test = train_pipeline('dataset.csv', 'models/fake_news_model.pkl')
```

Or use the command line:

```bash
python model_training.py
```

Then modify the script to include your dataset path.

#### Step 3: Evaluate the Model

```python
from evaluation import evaluate_model_pipeline

# Evaluate model
metrics = evaluate_model_pipeline(model, X_test, y_test, plot_results=True)
```

Or:

```bash
python evaluation.py
```

### Option 2: Use Pre-trained Model (If Available)

If you have a pre-trained model:

```python
from inference import predict_news

# Make prediction
result = predict_news("Your news article text here")
print(f"Prediction: {result['prediction']}")
print(f"Trust Score: {result['confidence']*100:.2f}%")
```

### Option 3: Run Streamlit Web Application

```bash
streamlit run app.py
```

This will open a browser window with the interactive interface.

## 📝 Pipeline Steps Explained

### 1. Data Loading
- Reads CSV file
- Validates required columns
- Normalizes labels to 0 (real) and 1 (fake)

### 2. Text Preprocessing
- **Lowercase conversion**: Standardizes text
- **URL removal**: Removes web links
- **Punctuation removal**: Removes special characters
- **Tokenization**: Splits text into words
- **Stopword removal**: Removes common words (the, is, at, etc.)
- **Lemmatization**: Converts words to base form (running → run)

### 3. TF-IDF Vectorization
- **Term Frequency (TF)**: How often a word appears in a document
- **Inverse Document Frequency (IDF)**: How rare a word is across all documents
- **Result**: Numerical representation of text that captures important words

### 4. Train/Test Split
- 80% training data
- 20% test data
- Stratified split maintains class distribution

### 5. Model Training
- **Algorithm**: Logistic Regression
- **Regularization**: L2 (Ridge)
- **Optimization**: LBFGS solver

### 6. Model Evaluation
- **Accuracy**: Overall correctness
- **Precision**: Of predicted fake news, how many are actually fake
- **Recall**: Of actual fake news, how many were detected
- **F1 Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Breakdown of all predictions

### 7. Trust Score Calculation
- Converts model probability (0-1) to trust score (0-100)
- Higher score = more trustworthy (likely real news)
- Lower score = less trustworthy (likely fake news)

## 🎨 Using the Streamlit App

### Features:

1. **Text Input**: 
   - Paste news article text directly
   - Upload text files

2. **Example Loading**:
   - Load real news example
   - Load fake news example

3. **Analysis Results**:
   - Trust Score (0-100)
   - Prediction (REAL/FAKE)
   - Trust Level category
   - Probability breakdown
   - Recommendation

4. **Visualizations**:
   - Gauge chart for trust score
   - Bar chart for probabilities
   - Feature importance (optional)

5. **Settings**:
   - Toggle detailed analysis
   - Show/hide feature importance

## 📈 Performance Metrics

Expected performance on balanced datasets:
- **Accuracy**: 85-95%
- **Precision**: 80-90%
- **Recall**: 80-90%
- **F1 Score**: 85-92%

Note: Actual performance depends on dataset quality and size.

## 🔍 Example Code Usage

### Basic Prediction:

```python
from inference import predict_news

text = "Scientists discover breakthrough in renewable energy technology."
result = predict_news(text)

print(f"Prediction: {result['prediction']}")
print(f"Confidence: {result['confidence']*100:.2f}%")
```

### Prediction with Explanation:

```python
from inference import predict_news_with_explanation

text = "SHOCKING NEWS! You won't believe this!"
result = predict_news_with_explanation(text)

print(f"Prediction: {result['prediction']}")
print(f"Top Fake Indicators: {result['top_fake_indicators']}")
print(f"Top Real Indicators: {result['top_real_indicators']}")
```

### Calculate Trust Score:

```python
from trust_score import get_trust_analysis

analysis = get_trust_analysis(
    probability_real=0.75,
    probability_fake=0.25
)

print(f"Trust Score: {analysis['trust_score']}")
print(f"Trust Level: {analysis['trust_level']}")
print(f"Recommendation: {analysis['recommendation']}")
```

## 🚧 Future Improvements

### 1. Advanced Models
- **BERT/Transformers**: Use pre-trained language models for better understanding
- **Ensemble Methods**: Combine multiple models (Random Forest, XGBoost, Neural Networks)
- **Deep Learning**: LSTM/CNN for sequence modeling

### 2. Enhanced Features
- **Metadata Analysis**: Include author, publication date, source credibility
- **Sentiment Analysis**: Detect emotional manipulation
- **Named Entity Recognition**: Extract and verify entities (people, organizations)
- **Fact-Checking Integration**: Cross-reference with fact-checking databases

### 3. Evidence Retrieval
- **Source Verification**: Check if claims have credible sources
- **Citation Analysis**: Verify referenced studies and statistics
- **Image Verification**: Reverse image search for fake images
- **URL Reputation**: Check domain credibility scores

### 4. Real-Time Features
- **Web Scraping**: Automatically fetch and analyze articles from URLs
- **Browser Extension**: Check news directly while browsing
- **API Endpoint**: REST API for integration with other applications
- **Batch Processing**: Analyze multiple articles simultaneously

### 5. Explainability
- **LIME/SHAP**: Local interpretable model-agnostic explanations
- **Attention Visualization**: Show which words/phrases influenced prediction
- **Counterfactual Examples**: Show what changes would flip the prediction

### 6. User Features
- **Feedback Loop**: Let users report incorrect predictions
- **Personalization**: Adapt to user preferences and reading patterns
- **History Tracking**: Save and review past analyses
- **Report Generation**: Export detailed reports in PDF/HTML

## ⚠️ Limitations

1. **Not 100% Accurate**: ML models make mistakes; always verify from multiple sources
2. **Dataset Dependent**: Performance depends on training data quality
3. **Context Blind**: Cannot verify factual accuracy, only detects patterns
4. **Evolving Tactics**: Fake news techniques constantly evolve
5. **Language Limited**: Currently works best with English text
6. **Bias**: Model may inherit biases from training data



## 🤝 Best Practices

1. **Always verify information** from multiple credible sources
2. **Check the source**: Who published the article? Are they reputable?
3. **Look for evidence**: Are claims backed by citations and data?
4. **Be skeptical** of sensational headlines and emotional language
5. **Use this tool** as one of many verification methods

## 📄 License

This project is for educational purposes. Use responsibly.

## 👨‍💻 Support

For issues or questions:
1. Check this README thoroughly
2. Review code comments
3. Test with example data first
4. Verify all dependencies are installed

## 🎓 References

- **TF-IDF**: https://scikit-learn.org/stable/modules/feature_extraction.html
- **Logistic Regression**: https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression
- **NLTK**: https://www.nltk.org/
- **Streamlit**: https://streamlit.io/

---

**Built with Python, scikit-learn, NLTK, and Streamlit** 🚀