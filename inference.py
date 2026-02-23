"""
Inference Module for Fake News Detection
Handles predictions on new, unseen text data
"""

import numpy as np
from model_training import FakeNewsModel
from data_preprocessing import TextPreprocessor


class FakeNewsPredictor:
    """
    Handles inference for fake news detection
    """
    
    def __init__(self, model_path='models/fake_news_model.pkl'):
        """
        Initialize predictor with trained model
        
        Args:
            model_path (str): Path to saved model
        """
        self.model = FakeNewsModel.load_model(model_path)
        self.preprocessor = self.model.preprocessor
    
    def predict_single(self, text):
        """
        Predict for a single text
        
        Args:
            text (str): Input text to classify
            
        Returns:
            dict: Prediction results with label, confidence, and probabilities
        """
        # Preprocess text
        cleaned_text = self.preprocessor.clean_text(text)
        
        # Handle empty text after preprocessing
        if not cleaned_text.strip():
            return {
                'text': text,
                'cleaned_text': cleaned_text,
                'prediction': 'Unknown',
                'prediction_label': -1,
                'confidence': 0.0,
                'probability_real': 0.5,
                'probability_fake': 0.5,
                'trust_score': 50.0,
                'warning': 'Text is empty after preprocessing'
            }
        
        # Get prediction
        prediction = self.model.predict([cleaned_text])[0]
        probabilities = self.model.predict_proba([cleaned_text])[0]
        
        # Extract probabilities
        prob_real = probabilities[0]
        prob_fake = probabilities[1]
        
        # Determine prediction label
        prediction_label = 'REAL' if prediction == 0 else 'FAKE'
        
        # Calculate confidence (probability of predicted class)
        confidence = prob_real if prediction == 0 else prob_fake
        
        return {
            'text': text,
            'cleaned_text': cleaned_text,
            'prediction': prediction_label,
            'prediction_label': int(prediction),
            'confidence': float(confidence),
            'probability_real': float(prob_real),
            'probability_fake': float(prob_fake)
        }
    
    def predict_batch(self, texts):
        """
        Predict for multiple texts
        
        Args:
            texts (list): List of input texts
            
        Returns:
            list: List of prediction dictionaries
        """
        results = []
        
        for text in texts:
            result = self.predict_single(text)
            results.append(result)
        
        return results
    
    def predict_with_explanation(self, text, top_n_features=5):
        """
        Predict with feature importance explanation
        
        Args:
            text (str): Input text
            top_n_features (int): Number of top features to show
            
        Returns:
            dict: Prediction with feature explanations
        """
        # Get basic prediction
        result = self.predict_single(text)
        
        if result.get('warning'):
            return result
        
        # Get feature importance
        cleaned_text = result['cleaned_text']
        X_tfidf = self.model.vectorizer.transform([cleaned_text])
        
        # Get feature names and their TF-IDF values
        feature_names = self.model.vectorizer.get_feature_names_out()
        tfidf_values = X_tfidf.toarray()[0]
        
        # Get model coefficients
        coefficients = self.model.classifier.coef_[0]
        
        # Calculate feature contributions (TF-IDF * coefficient)
        contributions = tfidf_values * coefficients
        
        # Get top features pushing towards FAKE
        top_fake_idx = np.argsort(contributions)[-top_n_features:][::-1]
        top_fake_features = [
            (feature_names[i], contributions[i], tfidf_values[i])
            for i in top_fake_idx if contributions[i] > 0
        ]
        
        # Get top features pushing towards REAL
        top_real_idx = np.argsort(contributions)[:top_n_features]
        top_real_features = [
            (feature_names[i], abs(contributions[i]), tfidf_values[i])
            for i in top_real_idx if contributions[i] < 0
        ]
        
        result['top_fake_indicators'] = [
            {'feature': feat, 'contribution': float(contrib), 'tfidf': float(tfidf)}
            for feat, contrib, tfidf in top_fake_features
        ]
        
        result['top_real_indicators'] = [
            {'feature': feat, 'contribution': float(contrib), 'tfidf': float(tfidf)}
            for feat, contrib, tfidf in top_real_features
        ]
        
        return result


def predict_news(text, model_path='models/fake_news_model.pkl'):
    """
    Simple function to predict if news is fake or real
    
    Args:
        text (str): News article text
        model_path (str): Path to trained model
        
    Returns:
        dict: Prediction results
    """
    predictor = FakeNewsPredictor(model_path)
    return predictor.predict_single(text)


def predict_news_with_explanation(text, model_path='models/fake_news_model.pkl'):
    """
    Predict with feature explanations
    
    Args:
        text (str): News article text
        model_path (str): Path to trained model
        
    Returns:
        dict: Prediction with explanations
    """
    predictor = FakeNewsPredictor(model_path)
    return predictor.predict_with_explanation(text)


if __name__ == "__main__":
    """
    Example usage of inference module
    """
    
    print("Fake News Detection - Inference Module")
    print("="*60)
    
    # Example texts
    example_texts = [
        "Scientists at MIT have developed a new technology that could revolutionize renewable energy. The research, published in Nature, shows promising results.",
        "SHOCKING! You won't believe what this celebrity did! Click here now! Limited time offer!",
        "The government announced new policies to address climate change, focusing on renewable energy and carbon reduction.",
        "BREAKING: Miracle cure discovered! Doctors hate this! Buy now before it's banned!"
    ]
    
    print("\nExample Predictions:")
    print("-"*60)
    
    for i, text in enumerate(example_texts, 1):
        print(f"\nExample {i}:")
        print(f"Text: {text[:80]}...")
        
        # This would work if model was trained
        # result = predict_news(text)
        # print(f"Prediction: {result['prediction']}")
        # print(f"Confidence: {result['confidence']*100:.2f}%")
        
        print("(Prediction would appear here with trained model)")
    
    print("\n" + "="*60)
    print("\nTo use this module:")
    print("1. Train a model using model_training.py")
    print("2. Import: from inference import predict_news")
    print("3. Use: result = predict_news('Your news text here')")
    print("="*60)