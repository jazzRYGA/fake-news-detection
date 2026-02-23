"""
Complete Example: Train Fake News Detection Model
This script demonstrates the full training pipeline
"""

import os
import pandas as pd
from data_preprocessing import TextPreprocessor, load_data
from model_training import FakeNewsModel, train_pipeline
from evaluation import evaluate_model_pipeline

def create_sample_dataset(filepath='sample_dataset.csv', n_samples=100):
    """
    Create a sample dataset for testing
    This generates synthetic data for demonstration
    
    Args:
        filepath (str): Output path for CSV
        n_samples (int): Number of samples to generate
    """
    print("Creating sample dataset...")
    
    # Real news examples (more formal, credible language)
    real_news_templates = [
        "Scientists at {org} published research in {journal} showing {finding}.",
        "According to recent data from {org}, {statistic} has increased by {percent}%.",
        "The government announced new policies regarding {topic}.",
        "Researchers discovered that {finding} in a peer-reviewed study.",
        "Economic analysts report that {statistic} due to market conditions.",
        "{org} released a statement confirming {finding}.",
        "A study published in {journal} demonstrates {finding}.",
        "Officials confirmed that {statistic} based on recent surveys.",
    ]
    
    # Fake news examples (sensational, emotional, unverified)
    fake_news_templates = [
        "SHOCKING! You won't BELIEVE what {person} did! Click NOW!",
        "BREAKING: {finding}! Doctors are STUNNED! Share this before it's BANNED!",
        "Miracle {product} discovered! {person} HATES this one weird trick!",
        "URGENT: This will change EVERYTHING! {finding}! Share NOW!",
        "UNBELIEVABLE! {person} exposes the TRUTH about {topic}!",
        "WARNING: Big {org} doesn't want you to know this SECRET!",
        "AMAZING discovery! {finding}! Limited time only! Click HERE!",
        "You won't believe this CRAZY {topic}! Share with everyone!",
    ]
    
    # Placeholder values
    orgs = ['MIT', 'Harvard University', 'Stanford', 'WHO', 'CDC', 'NASA']
    journals = ['Nature', 'Science', 'The Lancet', 'JAMA', 'Cell']
    topics = ['climate change', 'public health', 'technology', 'education', 'economy']
    persons = ['celebrities', 'politicians', 'scientists', 'experts']
    products = ['supplement', 'diet', 'treatment', 'device']
    
    import random
    random.seed(42)
    
    data = []
    
    # Generate real news
    for _ in range(n_samples // 2):
        template = random.choice(real_news_templates)
        text = template.format(
            org=random.choice(orgs),
            journal=random.choice(journals),
            finding=f"significant results in {random.choice(topics)} research",
            statistic=random.choice(topics),
            percent=random.randint(5, 30),
            topic=random.choice(topics),
            person=random.choice(persons)
        )
        data.append({'text': text, 'label': 0})
    
    # Generate fake news
    for _ in range(n_samples // 2):
        template = random.choice(fake_news_templates)
        text = template.format(
            person=random.choice(persons),
            finding=f"this {random.choice(topics)} scandal",
            product=random.choice(products),
            topic=random.choice(topics),
            org=random.choice(orgs)
        )
        data.append({'text': text, 'label': 1})
    
    # Create DataFrame and save
    df = pd.DataFrame(data)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # Shuffle
    df.to_csv(filepath, index=False)
    
    print(f"Sample dataset created: {filepath}")
    print(f"Total samples: {len(df)}")
    print(f"Real news: {sum(df['label']==0)}")
    print(f"Fake news: {sum(df['label']==1)}")
    
    return filepath


def main():
    """
    Main training pipeline execution
    """
    print("="*60)
    print("FAKE NEWS DETECTION - MODEL TRAINING")
    print("="*60)
    
    # Configuration
    DATASET_PATH = 'sample_dataset.csv'  # Change this to your dataset path
    MODEL_PATH = 'models/fake_news_model.pkl'
    USE_SAMPLE_DATA = True  # Set to False if you have real dataset
    
    # Step 1: Prepare dataset
    if USE_SAMPLE_DATA:
        print("\n[1/5] Creating sample dataset...")
        DATASET_PATH = create_sample_dataset(n_samples=200)
    else:
        print("\n[1/5] Using existing dataset...")
        if not os.path.exists(DATASET_PATH):
            print(f"Error: Dataset not found at {DATASET_PATH}")
            print("Please provide a valid dataset or set USE_SAMPLE_DATA=True")
            return
    
    # Step 2: Train model
    print("\n[2/5] Training model...")
    try:
        model, X_test, y_test = train_pipeline(DATASET_PATH, MODEL_PATH)
    except Exception as e:
        print(f"Error during training: {e}")
        return
    
    # Step 3: Evaluate model
    print("\n[3/5] Evaluating model...")
    try:
        metrics = evaluate_model_pipeline(model, X_test, y_test, plot_results=False)
    except Exception as e:
        print(f"Error during evaluation: {e}")
        return
    
    # Step 4: Test with examples
    print("\n[4/5] Testing with example texts...")
    test_examples = [
        "Scientists at Stanford published groundbreaking research in Nature journal.",
        "SHOCKING! You won't believe this crazy miracle cure! Click now!",
    ]
    
    for i, text in enumerate(test_examples, 1):
        result = model.predict([model.preprocessor.clean_text(text)])[0]
        proba = model.predict_proba([model.preprocessor.clean_text(text)])[0]
        print(f"\nExample {i}: {text[:60]}...")
        print(f"  Prediction: {'REAL' if result == 0 else 'FAKE'}")
        print(f"  Confidence: {max(proba)*100:.2f}%")
    
    # Step 5: Summary
    print("\n[5/5] Training Complete!")
    print("="*60)
    print("\nModel saved to:", MODEL_PATH)
    print("\nPerformance Summary:")
    print(f"  Accuracy:  {metrics['accuracy']*100:.2f}%")
    print(f"  Precision: {metrics['precision']*100:.2f}%")
    print(f"  Recall:    {metrics['recall']*100:.2f}%")
    print(f"  F1 Score:  {metrics['f1_score']*100:.2f}%")
    print("\nNext Steps:")
    print("  1. Run Streamlit app: streamlit run app.py")
    print("  2. Use inference.py for predictions")
    print("  3. Check evaluation.py for detailed metrics")
    print("="*60)


if __name__ == "__main__":
    # Create necessary directories
    os.makedirs('models', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # Run training pipeline
    main()