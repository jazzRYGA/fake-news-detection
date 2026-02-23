"""
Data Preprocessing Module for Fake News Detection
Handles text cleaning, normalization, and preparation
"""

import re
import string
import pandas as pd
import nltk

# Download required NLTK data (simplified)
def download_nltk_resources():
    """Download necessary NLTK resources"""
    resources = ['punkt', 'stopwords']
    for resource in resources:
        try:
            nltk.download(resource, quiet=True)
        except Exception as e:
            print(f"Warning: Could not download {resource}: {e}")

# Initialize once
download_nltk_resources()


class TextPreprocessor:
    """
    Text preprocessing pipeline for fake news detection
    Performs: lowercase, punctuation removal, stopword removal
    (Lemmatization removed to avoid memory issues)
    """
    
    def __init__(self):
        try:
            from nltk.corpus import stopwords
            self.stop_words = set(stopwords.words('english'))
        except:
            # Fallback stopwords if NLTK fails
            self.stop_words = {
                'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', 
                'your', 'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself',
                'she', 'her', 'hers', 'herself', 'it', 'its', 'itself', 'they', 'them',
                'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom', 'this',
                'that', 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been',
                'being', 'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing',
                'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until',
                'while', 'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between',
                'into', 'through', 'during', 'before', 'after', 'above', 'below', 'to',
                'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again',
                'further', 'then', 'once'
            }
    
    def clean_text(self, text):
        """
        Complete text cleaning pipeline (simplified for reliability)
        
        Args:
            text (str): Raw input text
            
        Returns:
            str: Cleaned and preprocessed text
        """
        if pd.isna(text) or not isinstance(text, str):
            return ""
        
        # Step 1: Convert to lowercase
        text = text.lower()
        
        # Step 2: Remove URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Step 3: Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Step 4: Remove punctuation
        text = text.translate(str.maketrans('', '', string.punctuation))
        
        # Step 5: Remove digits
        text = re.sub(r'\d+', '', text)
        
        # Step 6: Remove extra whitespace
        text = ' '.join(text.split())
        
        # Step 7: Tokenization (simple split - more reliable than word_tokenize)
        tokens = text.split()
        
        # Step 8: Remove stopwords
        tokens = [word for word in tokens if word not in self.stop_words and len(word) > 2]
        
        # Step 9: Join tokens back to string
        cleaned_text = ' '.join(tokens)
        
        return cleaned_text
    
    def preprocess_dataframe(self, df, text_column='text'):
        """
        Preprocess entire dataframe
        
        Args:
            df (pd.DataFrame): Input dataframe
            text_column (str): Name of text column
            
        Returns:
            pd.DataFrame: Dataframe with cleaned text
        """
        print(f"Preprocessing {len(df)} records...")
        df = df.copy()
        df['cleaned_text'] = df[text_column].apply(self.clean_text)
        
        # Remove empty texts after cleaning
        initial_count = len(df)
        df = df[df['cleaned_text'].str.strip() != '']
        final_count = len(df)
        
        if initial_count > final_count:
            print(f"Removed {initial_count - final_count} empty records after preprocessing")
        
        return df


def load_data(filepath):
    """
    Load dataset from CSV file
    
    Expected format:
    - CSV file with columns: 'text' (article text) and 'label' (0=real, 1=fake)
    - Alternative: 'title' + 'text' combined, label as 'real'/'fake'
    
    Args:
        filepath (str): Path to CSV file
        
    Returns:
        pd.DataFrame: Loaded dataframe
    """
    try:
        df = pd.read_csv(filepath)
        print(f"Loaded {len(df)} records from {filepath}")
        
        # Validate required columns
        if 'text' not in df.columns:
            if 'title' in df.columns and 'content' in df.columns:
                print("Combining 'title' and 'content' into 'text' column")
                df['text'] = df['title'] + " " + df['content']
            else:
                raise ValueError("Dataset must contain 'text' column or 'title'+'content' columns")
        
        if 'label' not in df.columns:
            raise ValueError("Dataset must contain 'label' column")
        
        # Normalize labels to 0 and 1
        unique_labels = df['label'].unique()
        if set(unique_labels).issubset({0, 1}):
            pass  # Already binary
        elif set(unique_labels).issubset({'real', 'fake'}):
            print("Converting labels: 'real'->0, 'fake'->1")
            df['label'] = df['label'].map({'real': 0, 'fake': 1})
        elif set(unique_labels).issubset({'REAL', 'FAKE'}):
            print("Converting labels: 'REAL'->0, 'FAKE'->1")
            df['label'] = df['label'].map({'REAL': 0, 'FAKE': 1})
        else:
            print(f"Warning: Unexpected label values: {unique_labels}")
        
        # Remove null values
        df = df.dropna(subset=['text', 'label'])
        print(f"After removing nulls: {len(df)} records")
        
        return df
    
    except FileNotFoundError:
        print(f"Error: File not found at {filepath}")
        raise
    except Exception as e:
        print(f"Error loading data: {e}")
        raise


def save_preprocessed_data(df, output_filepath):
    """
    Save preprocessed dataframe
    
    Args:
        df (pd.DataFrame): Preprocessed dataframe
        output_filepath (str): Output file path
    """
    df.to_csv(output_filepath, index=False)
    print(f"Saved preprocessed data to {output_filepath}")


if __name__ == "__main__":
    """
    Example usage:
    This demonstrates how to use the preprocessing module
    """
    
    # Example: Create sample data for testing
    sample_data = {
        'text': [
            "Breaking News! This is URGENT! Visit www.fake-news.com for more!!!",
            "According to the latest research published in Nature, scientists have discovered...",
            "YOU WON'T BELIEVE what happened next! Click here: http://spam.com",
            "The government announced new policies regarding climate change initiatives."
        ],
        'label': [1, 0, 1, 0]
    }
    
    df = pd.DataFrame(sample_data)
    print("Sample Data:")
    print(df)
    print("\n" + "="*60 + "\n")
    
    # Initialize preprocessor
    preprocessor = TextPreprocessor()
    
    # Preprocess data
    df_cleaned = preprocessor.preprocess_dataframe(df)
    
    print("Preprocessed Data:")
    print(df_cleaned[['text', 'cleaned_text', 'label']])
    print("\n" + "="*60 + "\n")
    
    print("Preprocessing complete!")
    print(f"Original text example: {df['text'].iloc[0]}")
    print(f"Cleaned text example: {df_cleaned['cleaned_text'].iloc[0]}")