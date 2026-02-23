"""
Model Training Module for Fake News Detection
Implements TF-IDF vectorization and Logistic Regression classifier
"""

import pickle
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from data_preprocessing import TextPreprocessor, load_data


class FakeNewsModel:
    """
    Fake News Detection Model using TF-IDF + Logistic Regression
    """
    
    def __init__(self, max_features=5000, ngram_range=(1, 2)):
        """
        Initialize model components
        
        Args:
            max_features (int): Maximum number of TF-IDF features
            ngram_range (tuple): N-gram range for TF-IDF (unigrams and bigrams)
        """
        self.preprocessor = TextPreprocessor()
        
        # TF-IDF Vectorizer
        # Converts text to numerical features based on term frequency
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=2,  # Ignore terms that appear in fewer than 2 documents
            max_df=0.8,  # Ignore terms that appear in more than 80% of documents
            sublinear_tf=True  # Apply logarithmic term frequency scaling
        )
        
        # Logistic Regression Classifier
        # Binary classifier with L2 regularization
        self.classifier = LogisticRegression(
            max_iter=1000,
            random_state=42,
            solver='lbfgs',
            C=1.0  # Inverse of regularization strength
        )
        
        self.is_trained = False
    
    def prepare_data(self, df, text_column='cleaned_text', label_column='label', 
                     test_size=0.2, random_state=42):
        """
        Prepare train/test split
        
        Args:
            df (pd.DataFrame): Input dataframe
            text_column (str): Name of text column
            label_column (str): Name of label column
            test_size (float): Proportion of test set
            random_state (int): Random seed for reproducibility
            
        Returns:
            tuple: X_train, X_test, y_train, y_test
        """
        X = df[text_column].values
        y = df[label_column].values
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=random_state,
            stratify=y  # Maintain class distribution
        )
        
        print(f"Training set size: {len(X_train)}")
        print(f"Test set size: {len(X_test)}")
        print(f"Class distribution in training: Real={sum(y_train==0)}, Fake={sum(y_train==1)}")
        
        return X_train, X_test, y_train, y_test
    
    def train(self, X_train, y_train):
        """
        Train the model
        
        Args:
            X_train (array): Training texts
            y_train (array): Training labels
        """
        print("\n" + "="*60)
        print("Starting model training...")
        print("="*60)
        
        # Step 1: Fit TF-IDF vectorizer on training data
        print("\n1. Fitting TF-IDF vectorizer...")
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        print(f"   TF-IDF matrix shape: {X_train_tfidf.shape}")
        print(f"   Vocabulary size: {len(self.vectorizer.vocabulary_)}")
        
        # Step 2: Train Logistic Regression classifier
        print("\n2. Training Logistic Regression classifier...")
        self.classifier.fit(X_train_tfidf, y_train)
        print("   Training complete!")
        
        self.is_trained = True
        
        # Display top features for each class
        self._display_top_features(n=10)
    
    def _display_top_features(self, n=10):
        """Display top features for fake and real news"""
        feature_names = self.vectorizer.get_feature_names_out()
        coef = self.classifier.coef_[0]
        
        # Top features for FAKE news (positive coefficients)
        top_fake_indices = np.argsort(coef)[-n:][::-1]
        top_fake_features = [feature_names[i] for i in top_fake_indices]
        
        # Top features for REAL news (negative coefficients)
        top_real_indices = np.argsort(coef)[:n]
        top_real_features = [feature_names[i] for i in top_real_indices]
        
        print(f"\n3. Top {n} features indicating FAKE news:")
        print("   ", ", ".join(top_fake_features))
        
        print(f"\n4. Top {n} features indicating REAL news:")
        print("   ", ", ".join(top_real_features))
    
    def predict(self, texts):
        """
        Predict labels for texts
        
        Args:
            texts (list or array): Input texts
            
        Returns:
            array: Predicted labels (0=real, 1=fake)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Transform texts using fitted vectorizer
        X_tfidf = self.vectorizer.transform(texts)
        
        # Predict
        predictions = self.classifier.predict(X_tfidf)
        
        return predictions
    
    def predict_proba(self, texts):
        """
        Predict probabilities for texts
        
        Args:
            texts (list or array): Input texts
            
        Returns:
            array: Prediction probabilities [prob_real, prob_fake]
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        # Transform texts using fitted vectorizer
        X_tfidf = self.vectorizer.transform(texts)
        
        # Predict probabilities
        probabilities = self.classifier.predict_proba(X_tfidf)
        
        return probabilities
    
    def save_model(self, filepath='models/fake_news_model.pkl'):
        """
        Save trained model to disk
        
        Args:
            filepath (str): Path to save model
        """
        if not self.is_trained:
            raise ValueError("Cannot save untrained model")
        
        model_data = {
            'vectorizer': self.vectorizer,
            'classifier': self.classifier,
            'preprocessor': self.preprocessor
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(model_data, f)
        
        print(f"\nModel saved to {filepath}")
    
    @classmethod
    def load_model(cls, filepath='models/fake_news_model.pkl'):
        """
        Load trained model from disk
        
        Args:
            filepath (str): Path to saved model
            
        Returns:
            FakeNewsModel: Loaded model instance
        """
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        model = cls()
        model.vectorizer = model_data['vectorizer']
        model.classifier = model_data['classifier']
        model.preprocessor = model_data['preprocessor']
        model.is_trained = True
        
        print(f"Model loaded from {filepath}")
        return model


def train_pipeline(data_filepath, model_save_path='models/fake_news_model.pkl'):
    """
    Complete training pipeline
    
    Args:
        data_filepath (str): Path to training data CSV
        model_save_path (str): Path to save trained model
    """
    # Step 1: Load data
    print("Step 1: Loading data...")
    df = load_data(data_filepath)
    
    # Step 2: Preprocess data
    print("\nStep 2: Preprocessing data...")
    preprocessor = TextPreprocessor()
    df = preprocessor.preprocess_dataframe(df)
    
    # Step 3: Initialize model
    print("\nStep 3: Initializing model...")
    model = FakeNewsModel(max_features=5000, ngram_range=(1, 2))
    
    # Step 4: Prepare train/test split
    print("\nStep 4: Preparing train/test split...")
    X_train, X_test, y_train, y_test = model.prepare_data(df)
    
    # Step 5: Train model
    print("\nStep 5: Training model...")
    model.train(X_train, y_train)
    
    # Step 6: Save model
    print("\nStep 6: Saving model...")
    import os
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    model.save_model(model_save_path)
    
    print("\n" + "="*60)
    print("Training pipeline complete!")
    print("="*60)
    
    return model, X_test, y_test


if __name__ == "__main__":
    """
    Example usage with placeholder data loading
    
    To use with real data:
    1. Prepare CSV file with 'text' and 'label' columns
    2. Replace 'path/to/your/dataset.csv' with actual path
    3. Run: python model_training.py
    """
    
    print("Fake News Detection - Model Training")
    print("="*60)
    print("\nNote: This is example code. Replace with your actual dataset path.")
    print("\nExpected dataset format:")
    print("  - CSV file with columns: 'text', 'label'")
    print("  - 'text': Article text (string)")
    print("  - 'label': 0 (real) or 1 (fake)")
    print("\nExample:")
    print("  text,label")
    print("  'Scientists discover new species...',0")
    print("  'You won\\'t believe this shocking news!',1")
    print("="*60)
    
    # Placeholder: Uncomment and modify when you have actual data
    # model, X_test, y_test = train_pipeline('path/to/your/dataset.csv')
    
    print("\nTo train the model:")
    print("1. Prepare your dataset in the format above")
    print("2. Update the file path in train_pipeline()")
    print("3. Run this script")