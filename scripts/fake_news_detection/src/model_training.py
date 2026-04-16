"""
Model Training Module for Fake News Detection
==============================================

This module handles training machine learning models:
- Logistic Regression
- Naive Bayes (Multinomial)

It also includes functions for saving and loading trained models.

Author: Beginner-friendly Data Science Project
"""

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
import joblib
import os
from typing import Tuple, Any


def split_data(X: np.ndarray, y: np.ndarray, 
               test_size: float = 0.2, 
               random_state: int = 42) -> Tuple:
    """
    Split data into training and testing sets.
    
    Why split the data?
    -------------------
    We need to evaluate how well our model performs on data it hasn't 
    seen before. If we train and test on the same data, we can't know
    if the model has truly learned or just memorized the training data.
    
    Parameters:
    -----------
    X : np.ndarray
        Feature matrix (TF-IDF vectors)
    y : np.ndarray
        Labels (0 = Fake, 1 = Real)
    test_size : float
        Proportion of data for testing (default: 0.2 = 20%)
    random_state : int
        Seed for reproducibility
    
    Returns:
    --------
    tuple
        (X_train, X_test, y_train, y_test)
    
    Example:
    --------
    >>> X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2)
    >>> print(f"Training samples: {len(X_train)}")
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state,
        stratify=y  # Ensure balanced class distribution in both sets
    )
    
    print(f"Data split complete!")
    print(f"  Training samples: {X_train.shape[0]}")
    print(f"  Testing samples: {X_test.shape[0]}")
    print(f"  Features per sample: {X_train.shape[1]}")
    
    return X_train, X_test, y_train, y_test


def train_logistic_regression(X_train: np.ndarray, 
                              y_train: np.ndarray,
                              max_iter: int = 1000) -> LogisticRegression:
    """
    Train a Logistic Regression classifier.
    
    What is Logistic Regression?
    ----------------------------
    Despite its name, Logistic Regression is used for CLASSIFICATION, 
    not regression. It predicts the probability that an input belongs 
    to a particular class.
    
    How it works:
    1. Takes input features (TF-IDF vectors)
    2. Applies weights to each feature
    3. Passes through a sigmoid function to get probability (0-1)
    4. If probability > 0.5 → Class 1 (Real), else → Class 0 (Fake)
    
    Parameters:
    -----------
    X_train : np.ndarray
        Training feature matrix
    y_train : np.ndarray
        Training labels
    max_iter : int
        Maximum iterations for optimization
    
    Returns:
    --------
    LogisticRegression
        Trained model
    
    Example:
    --------
    >>> lr_model = train_logistic_regression(X_train, y_train)
    """
    print("\n" + "="*50)
    print("Training Logistic Regression...")
    print("="*50)
    
    # Create the model
    model = LogisticRegression(
        max_iter=max_iter,      # Max iterations to converge
        random_state=42,         # For reproducibility
        solver='lbfgs',          # Optimization algorithm
        n_jobs=-1                # Use all CPU cores
    )
    
    # Train the model
    model.fit(X_train, y_train)
    
    # Calculate training accuracy
    train_accuracy = model.score(X_train, y_train)
    print(f"Training accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
    
    return model


def train_naive_bayes(X_train: np.ndarray, 
                      y_train: np.ndarray) -> MultinomialNB:
    """
    Train a Multinomial Naive Bayes classifier.
    
    What is Naive Bayes?
    --------------------
    Naive Bayes is a probabilistic classifier based on Bayes' Theorem.
    It's called "naive" because it assumes all features are independent
    (which isn't always true, but it still works well in practice!).
    
    Why Multinomial?
    ----------------
    - Multinomial NB is ideal for text classification
    - It works well with word counts and TF-IDF features
    - It models the probability of word occurrences
    
    Advantages:
    - Very fast to train
    - Works well with high-dimensional data (many features)
    - Good baseline for text classification
    
    Parameters:
    -----------
    X_train : np.ndarray
        Training feature matrix
    y_train : np.ndarray
        Training labels
    
    Returns:
    --------
    MultinomialNB
        Trained model
    
    Example:
    --------
    >>> nb_model = train_naive_bayes(X_train, y_train)
    """
    print("\n" + "="*50)
    print("Training Naive Bayes...")
    print("="*50)
    
    # Create the model
    model = MultinomialNB(
        alpha=1.0  # Smoothing parameter (handles unseen words)
    )
    
    # Train the model
    model.fit(X_train, y_train)
    
    # Calculate training accuracy
    train_accuracy = model.score(X_train, y_train)
    print(f"Training accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
    
    return model


def train_random_forest(X_train: np.ndarray, 
                        y_train: np.ndarray,
                        n_estimators: int = 100) -> RandomForestClassifier:
    """
    Train a Random Forest classifier (bonus model).
    
    What is Random Forest?
    ----------------------
    Random Forest is an ensemble method that creates multiple decision
    trees and combines their predictions. It's like asking many experts
    and taking a vote!
    
    Parameters:
    -----------
    X_train : np.ndarray
        Training feature matrix
    y_train : np.ndarray
        Training labels
    n_estimators : int
        Number of trees in the forest
    
    Returns:
    --------
    RandomForestClassifier
        Trained model
    """
    print("\n" + "="*50)
    print("Training Random Forest...")
    print("="*50)
    
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=42,
        n_jobs=-1,
        max_depth=50  # Limit depth to prevent overfitting
    )
    
    model.fit(X_train, y_train)
    
    train_accuracy = model.score(X_train, y_train)
    print(f"Training accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")
    
    return model


def save_model(model: Any, filepath: str) -> None:
    """
    Save a trained model to disk.
    
    Parameters:
    -----------
    model : Any
        Trained sklearn model
    filepath : str
        Path to save the model
    
    Example:
    --------
    >>> save_model(lr_model, 'model/logistic_regression.pkl')
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(model, filepath)
    print(f"Model saved to {filepath}")


def load_model(filepath: str) -> Any:
    """
    Load a previously saved model from disk.
    
    Parameters:
    -----------
    filepath : str
        Path to the saved model
    
    Returns:
    --------
    Any
        Loaded sklearn model
    
    Example:
    --------
    >>> model = load_model('model/logistic_regression.pkl')
    """
    model = joblib.load(filepath)
    print(f"Model loaded from {filepath}")
    return model


def explain_models():
    """
    Print beginner-friendly explanations of the models used.
    """
    explanation = """
    ╔══════════════════════════════════════════════════════════════════╗
    ║                    Machine Learning Models                        ║
    ╠══════════════════════════════════════════════════════════════════╣
    ║                                                                  ║
    ║  1. LOGISTIC REGRESSION                                          ║
    ║  ─────────────────────────────────────────────────────────────  ║
    ║  • Simple but powerful linear classifier                         ║
    ║  • Learns weights for each feature (word)                        ║
    ║  • Outputs probability: P(Real News | text)                      ║
    ║  • Fast training and prediction                                  ║
    ║  • Highly interpretable (can see which words matter)             ║
    ║                                                                  ║
    ║  2. NAIVE BAYES (Multinomial)                                    ║
    ║  ─────────────────────────────────────────────────────────────  ║
    ║  • Probabilistic classifier based on Bayes' theorem              ║
    ║  • "Naive" = assumes features are independent                    ║
    ║  • Very fast (good for large datasets)                           ║
    ║  • Works well for text classification                            ║
    ║  • Often used as a baseline model                                ║
    ║                                                                  ║
    ║  3. RANDOM FOREST (Bonus)                                        ║
    ║  ─────────────────────────────────────────────────────────────  ║
    ║  • Ensemble of many decision trees                               ║
    ║  • Each tree votes on the prediction                             ║
    ║  • More robust, less prone to overfitting                        ║
    ║  • Slower to train but often more accurate                       ║
    ║                                                                  ║
    ╚══════════════════════════════════════════════════════════════════╝
    """
    print(explanation)


# Example usage
if __name__ == "__main__":
    # Print model explanations
    explain_models()
    
    # Create dummy data for demonstration
    print("\n--- Testing Model Training ---")
    from sklearn.datasets import make_classification
    
    X, y = make_classification(
        n_samples=1000, 
        n_features=100, 
        n_classes=2, 
        random_state=42
    )
    
    # Split data
    X_train, X_test, y_train, y_test = split_data(X, y)
    
    # Train models
    lr_model = train_logistic_regression(X_train, y_train)
    nb_model = train_naive_bayes(X_train, y_train)
    
    print("\n--- Model Testing ---")
    print(f"Logistic Regression test accuracy: {lr_model.score(X_test, y_test):.4f}")
    print(f"Naive Bayes test accuracy: {nb_model.score(X_test, y_test):.4f}")
