"""
Model Evaluation Module for Fake News Detection
================================================

This module handles evaluating trained models:
- Accuracy score
- Confusion matrix
- Classification report
- Model comparison

Author: Beginner-friendly Data Science Project
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, 
    confusion_matrix, 
    classification_report,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve
)
from typing import Any, Dict
import matplotlib.pyplot as plt
import seaborn as sns


def calculate_accuracy(model: Any, X_test: np.ndarray, 
                       y_test: np.ndarray) -> float:
    """
    Calculate the accuracy of a model on test data.
    
    What is Accuracy?
    -----------------
    Accuracy = (Correct Predictions) / (Total Predictions)
    
    It tells us what percentage of predictions were correct.
    
    Parameters:
    -----------
    model : Any
        Trained sklearn model
    X_test : np.ndarray
        Test feature matrix
    y_test : np.ndarray
        True labels
    
    Returns:
    --------
    float
        Accuracy score (0 to 1)
    
    Example:
    --------
    >>> accuracy = calculate_accuracy(model, X_test, y_test)
    >>> print(f"Accuracy: {accuracy:.2%}")
    """
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    return accuracy


def get_confusion_matrix(model: Any, X_test: np.ndarray, 
                         y_test: np.ndarray) -> np.ndarray:
    """
    Generate a confusion matrix for the model predictions.
    
    What is a Confusion Matrix?
    ---------------------------
    A confusion matrix shows the breakdown of predictions:
    
                        Predicted
                    Fake    |    Real
                  ─────────────────────
    Actual  Fake │   TN    |    FP    │  True Negatives, False Positives
            Real │   FN    |    TP    │  False Negatives, True Positives
    
    - True Negative (TN): Correctly predicted Fake
    - True Positive (TP): Correctly predicted Real
    - False Positive (FP): Predicted Real, but actually Fake (Type I error)
    - False Negative (FN): Predicted Fake, but actually Real (Type II error)
    
    Parameters:
    -----------
    model : Any
        Trained sklearn model
    X_test : np.ndarray
        Test feature matrix
    y_test : np.ndarray
        True labels
    
    Returns:
    --------
    np.ndarray
        2x2 confusion matrix
    
    Example:
    --------
    >>> cm = get_confusion_matrix(model, X_test, y_test)
    >>> print(cm)
    """
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    return cm


def print_confusion_matrix(cm: np.ndarray, model_name: str = "Model") -> None:
    """
    Print a nicely formatted confusion matrix.
    
    Parameters:
    -----------
    cm : np.ndarray
        Confusion matrix
    model_name : str
        Name of the model for display
    """
    print(f"\n{'='*50}")
    print(f"Confusion Matrix - {model_name}")
    print(f"{'='*50}")
    print(f"""
                      Predicted
                  Fake    |    Real
                ─────────────────────
    Actual Fake │  {cm[0][0]:5d}  │  {cm[0][1]:5d}  │
           Real │  {cm[1][0]:5d}  │  {cm[1][1]:5d}  │
    
    True Negatives (Fake→Fake):  {cm[0][0]}
    False Positives (Fake→Real): {cm[0][1]}
    False Negatives (Real→Fake): {cm[1][0]}
    True Positives (Real→Real):  {cm[1][1]}
    """)


def get_classification_report(model: Any, X_test: np.ndarray, 
                               y_test: np.ndarray) -> str:
    """
    Generate a detailed classification report.
    
    What's in the Report?
    ---------------------
    - Precision: Of all predicted Real, how many were actually Real?
      Formula: TP / (TP + FP)
      
    - Recall: Of all actual Real news, how many did we correctly predict?
      Formula: TP / (TP + FN)
      
    - F1-Score: Harmonic mean of precision and recall
      Formula: 2 * (precision * recall) / (precision + recall)
      
    - Support: Number of actual occurrences of each class
    
    Parameters:
    -----------
    model : Any
        Trained sklearn model
    X_test : np.ndarray
        Test feature matrix
    y_test : np.ndarray
        True labels
    
    Returns:
    --------
    str
        Formatted classification report
    """
    y_pred = model.predict(X_test)
    report = classification_report(
        y_test, y_pred, 
        target_names=['Fake News', 'Real News']
    )
    return report


def print_classification_report(model: Any, X_test: np.ndarray, 
                                y_test: np.ndarray, 
                                model_name: str = "Model") -> None:
    """
    Print the classification report with explanation.
    """
    print(f"\n{'='*50}")
    print(f"Classification Report - {model_name}")
    print(f"{'='*50}")
    print(get_classification_report(model, X_test, y_test))


def evaluate_model(model: Any, X_test: np.ndarray, y_test: np.ndarray,
                   model_name: str = "Model") -> Dict:
    """
    Perform complete evaluation of a model.
    
    Parameters:
    -----------
    model : Any
        Trained sklearn model
    X_test : np.ndarray
        Test feature matrix
    y_test : np.ndarray
        True labels
    model_name : str
        Name of the model
    
    Returns:
    --------
    Dict
        Dictionary containing all evaluation metrics
    """
    y_pred = model.predict(X_test)
    
    # Try to get probability predictions for ROC-AUC
    try:
        y_prob = model.predict_proba(X_test)[:, 1]
        roc_auc = roc_auc_score(y_test, y_prob)
    except:
        roc_auc = None
    
    metrics = {
        'model_name': model_name,
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'roc_auc': roc_auc,
        'confusion_matrix': confusion_matrix(y_test, y_pred)
    }
    
    return metrics


def compare_models(models_metrics: list) -> pd.DataFrame:
    """
    Compare multiple models side by side.
    
    Parameters:
    -----------
    models_metrics : list
        List of metric dictionaries from evaluate_model()
    
    Returns:
    --------
    pd.DataFrame
        Comparison table
    """
    comparison_data = []
    
    for metrics in models_metrics:
        comparison_data.append({
            'Model': metrics['model_name'],
            'Accuracy': f"{metrics['accuracy']:.4f}",
            'Precision': f"{metrics['precision']:.4f}",
            'Recall': f"{metrics['recall']:.4f}",
            'F1-Score': f"{metrics['f1_score']:.4f}",
            'ROC-AUC': f"{metrics['roc_auc']:.4f}" if metrics['roc_auc'] else 'N/A'
        })
    
    df = pd.DataFrame(comparison_data)
    return df


def print_full_evaluation(model: Any, X_test: np.ndarray, y_test: np.ndarray,
                          model_name: str = "Model") -> Dict:
    """
    Print complete evaluation results for a model.
    
    Parameters:
    -----------
    model : Any
        Trained sklearn model
    X_test : np.ndarray
        Test feature matrix
    y_test : np.ndarray
        True labels
    model_name : str
        Name of the model
    
    Returns:
    --------
    Dict
        Evaluation metrics
    """
    print("\n" + "="*60)
    print(f"  EVALUATION RESULTS: {model_name}")
    print("="*60)
    
    metrics = evaluate_model(model, X_test, y_test, model_name)
    
    # Print accuracy
    print(f"\n📊 ACCURACY: {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
    
    # Print confusion matrix
    cm = metrics['confusion_matrix']
    print_confusion_matrix(cm, model_name)
    
    # Print classification report
    print_classification_report(model, X_test, y_test, model_name)
    
    # Print summary
    print(f"\n📈 SUMMARY METRICS:")
    print(f"   • Precision: {metrics['precision']:.4f}")
    print(f"   • Recall:    {metrics['recall']:.4f}")
    print(f"   • F1-Score:  {metrics['f1_score']:.4f}")
    if metrics['roc_auc']:
        print(f"   • ROC-AUC:   {metrics['roc_auc']:.4f}")
    
    return metrics


def explain_metrics():
    """
    Print beginner-friendly explanations of evaluation metrics.
    """
    explanation = """
    ╔══════════════════════════════════════════════════════════════════╗
    ║                    Understanding Evaluation Metrics               ║
    ╠══════════════════════════════════════════════════════════════════╣
    ║                                                                  ║
    ║  ACCURACY                                                        ║
    ║  ─────────────────────────────────────────────────────────────  ║
    ║  • What % of predictions were correct?                           ║
    ║  • Formula: (TP + TN) / Total                                    ║
    ║  • Easy to understand, but can be misleading with imbalanced     ║
    ║    classes (e.g., 95% real news → always predicting "real"       ║
    ║    gives 95% accuracy!)                                          ║
    ║                                                                  ║
    ║  PRECISION                                                       ║
    ║  ─────────────────────────────────────────────────────────────  ║
    ║  • Of everything we predicted as Real, how many were actually?   ║
    ║  • Formula: TP / (TP + FP)                                       ║
    ║  • High precision = few false alarms                             ║
    ║  • Important when false positives are costly                     ║
    ║                                                                  ║
    ║  RECALL (Sensitivity)                                            ║
    ║  ─────────────────────────────────────────────────────────────  ║
    ║  • Of all actual Real news, how many did we catch?               ║
    ║  • Formula: TP / (TP + FN)                                       ║
    ║  • High recall = few missed cases                                ║
    ║  • Important when missing positives is costly                    ║
    ║                                                                  ║
    ║  F1-SCORE                                                        ║
    ║  ─────────────────────────────────────────────────────────────  ║
    ║  • Balance between precision and recall                          ║
    ║  • Formula: 2 × (Precision × Recall) / (Precision + Recall)      ║
    ║  • Use when you need a single metric and classes are imbalanced  ║
    ║                                                                  ║
    ║  ROC-AUC                                                         ║
    ║  ─────────────────────────────────────────────────────────────  ║
    ║  • Measures how well the model separates classes                 ║
    ║  • 0.5 = random guessing, 1.0 = perfect separation               ║
    ║  • Good for comparing models                                     ║
    ║                                                                  ║
    ╚══════════════════════════════════════════════════════════════════╝
    """
    print(explanation)


# Example usage
if __name__ == "__main__":
    # Print metric explanations
    explain_metrics()
