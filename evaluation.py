"""
Model Evaluation Module for Fake News Detection
Provides comprehensive evaluation metrics and visualizations
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    auc,
    roc_auc_score
)
from model_training import FakeNewsModel


class ModelEvaluator:
    """
    Comprehensive model evaluation with multiple metrics
    """
    
    def __init__(self, model):
        """
        Initialize evaluator with trained model
        
        Args:
            model (FakeNewsModel): Trained model instance
        """
        self.model = model
        
    def evaluate(self, X_test, y_test, verbose=True):
        """
        Comprehensive model evaluation
        
        Args:
            X_test (array): Test texts
            y_test (array): True labels
            verbose (bool): Print detailed results
            
        Returns:
            dict: Evaluation metrics
        """
        # Get predictions
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)
        
        # Calculate metrics
        metrics = self._calculate_metrics(y_test, y_pred, y_pred_proba)
        
        if verbose:
            self._print_evaluation_report(metrics, y_test, y_pred)
        
        return metrics
    
    def _calculate_metrics(self, y_true, y_pred, y_pred_proba):
        """
        Calculate all evaluation metrics
        
        Args:
            y_true (array): True labels
            y_pred (array): Predicted labels
            y_pred_proba (array): Prediction probabilities
            
        Returns:
            dict: Dictionary of metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, zero_division=0),
            'confusion_matrix': confusion_matrix(y_true, y_pred),
            'roc_auc': roc_auc_score(y_true, y_pred_proba[:, 1])
        }
        
        return metrics
    
    def _print_evaluation_report(self, metrics, y_true, y_pred):
        """
        Print formatted evaluation report
        
        Args:
            metrics (dict): Evaluation metrics
            y_true (array): True labels
            y_pred (array): Predicted labels
        """
        print("\n" + "="*60)
        print("MODEL EVALUATION RESULTS")
        print("="*60)
        
        print("\n1. CLASSIFICATION METRICS")
        print("-"*60)
        print(f"Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
        print(f"Precision: {metrics['precision']:.4f} ({metrics['precision']*100:.2f}%)")
        print(f"Recall:    {metrics['recall']:.4f} ({metrics['recall']*100:.2f}%)")
        print(f"F1 Score:  {metrics['f1_score']:.4f} ({metrics['f1_score']*100:.2f}%)")
        print(f"ROC AUC:   {metrics['roc_auc']:.4f} ({metrics['roc_auc']*100:.2f}%)")
        
        print("\n2. CONFUSION MATRIX")
        print("-"*60)
        cm = metrics['confusion_matrix']
        print(f"                Predicted Real  Predicted Fake")
        print(f"Actual Real     {cm[0][0]:14d}  {cm[0][1]:14d}")
        print(f"Actual Fake     {cm[1][0]:14d}  {cm[1][1]:14d}")
        
        # Calculate additional metrics from confusion matrix
        tn, fp, fn, tp = cm.ravel()
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        print("\n3. DETAILED METRICS")
        print("-"*60)
        print(f"True Positives (TP):  {tp} - Correctly identified fake news")
        print(f"True Negatives (TN):  {tn} - Correctly identified real news")
        print(f"False Positives (FP): {fp} - Real news misclassified as fake")
        print(f"False Negatives (FN): {fn} - Fake news misclassified as real")
        print(f"Specificity:          {specificity:.4f} ({specificity*100:.2f}%)")
        
        print("\n4. CLASSIFICATION REPORT")
        print("-"*60)
        print(classification_report(y_true, y_pred, 
                                   target_names=['Real News', 'Fake News'],
                                   digits=4))
        
        print("="*60)
    
    def plot_confusion_matrix(self, y_true, y_pred, save_path=None):
        """
        Plot confusion matrix heatmap
        
        Args:
            y_true (array): True labels
            y_pred (array): Predicted labels
            save_path (str): Path to save plot (optional)
        """
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Real', 'Fake'],
                   yticklabels=['Real', 'Fake'])
        plt.title('Confusion Matrix - Fake News Detection', fontsize=14, fontweight='bold')
        plt.ylabel('Actual Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to {save_path}")
        
        plt.show()
    
    def plot_roc_curve(self, y_true, y_pred_proba, save_path=None):
        """
        Plot ROC curve
        
        Args:
            y_true (array): True labels
            y_pred_proba (array): Prediction probabilities
            save_path (str): Path to save plot (optional)
        """
        fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba[:, 1])
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
                label='Random Classifier')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title('ROC Curve - Fake News Detection', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right", fontsize=10)
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC curve saved to {save_path}")
        
        plt.show()
    
    def analyze_misclassifications(self, X_test, y_test, n_examples=5):
        """
        Analyze misclassified examples
        
        Args:
            X_test (array): Test texts
            y_test (array): True labels
            n_examples (int): Number of examples to display
        """
        y_pred = self.model.predict(X_test)
        y_pred_proba = self.model.predict_proba(X_test)
        
        # Find misclassified examples
        misclassified_idx = np.where(y_pred != y_test)[0]
        
        print("\n" + "="*60)
        print("MISCLASSIFICATION ANALYSIS")
        print("="*60)
        print(f"\nTotal misclassifications: {len(misclassified_idx)}")
        print(f"Misclassification rate: {len(misclassified_idx)/len(y_test)*100:.2f}%")
        
        # Show examples
        print(f"\n{n_examples} Example Misclassifications:")
        print("-"*60)
        
        for i, idx in enumerate(misclassified_idx[:n_examples]):
            true_label = "Real" if y_test[idx] == 0 else "Fake"
            pred_label = "Real" if y_pred[idx] == 0 else "Fake"
            confidence = y_pred_proba[idx][y_pred[idx]] * 100
            
            print(f"\nExample {i+1}:")
            print(f"  True Label: {true_label}")
            print(f"  Predicted: {pred_label} (confidence: {confidence:.2f}%)")
            print(f"  Text: {X_test[idx][:200]}...")
        
        print("="*60)


def evaluate_model_pipeline(model, X_test, y_test, plot_results=True):
    """
    Complete evaluation pipeline
    
    Args:
        model (FakeNewsModel): Trained model
        X_test (array): Test texts
        y_test (array): True labels
        plot_results (bool): Whether to generate plots
        
    Returns:
        dict: Evaluation metrics
    """
    print("\n" + "="*60)
    print("STARTING MODEL EVALUATION")
    print("="*60)
    
    # Initialize evaluator
    evaluator = ModelEvaluator(model)
    
    # Run evaluation
    metrics = evaluator.evaluate(X_test, y_test, verbose=True)
    
    # Get predictions for plotting
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)
    
    # Generate plots
    if plot_results:
        print("\nGenerating visualizations...")
        evaluator.plot_confusion_matrix(y_test, y_pred, 
                                        save_path='results/confusion_matrix.png')
        evaluator.plot_roc_curve(y_test, y_pred_proba,
                                save_path='results/roc_curve.png')
    
    # Analyze misclassifications
    evaluator.analyze_misclassifications(X_test, y_test, n_examples=3)
    
    return metrics


if __name__ == "__main__":
    """
    Example usage
    
    To evaluate a trained model:
    1. Train model using model_training.py
    2. Load model and test data
    3. Run evaluation
    """
    
    print("Model Evaluation Module")
    print("="*60)
    print("\nThis module provides comprehensive evaluation of trained models.")
    print("\nMetrics included:")
    print("  - Accuracy: Overall correctness")
    print("  - Precision: Of predicted fake news, how many are actually fake")
    print("  - Recall: Of actual fake news, how many were detected")
    print("  - F1 Score: Harmonic mean of precision and recall")
    print("  - Confusion Matrix: Breakdown of predictions")
    print("  - ROC AUC: Area under ROC curve")
    print("\nUsage:")
    print("  from evaluation import evaluate_model_pipeline")
    print("  metrics = evaluate_model_pipeline(model, X_test, y_test)")
    print("="*60)