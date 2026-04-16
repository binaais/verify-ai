"""
Feature Engineering Module for Fake News Detection
===================================================

This module handles converting text data into numerical features
that machine learning models can understand.

Main technique used: TF-IDF (Term Frequency-Inverse Document Frequency)

Author: Beginner-friendly Data Science Project
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import os


def create_tfidf_vectorizer(max_features: int = 5000, 
                            ngram_range: tuple = (1, 2)) -> TfidfVectorizer:
    """
    Create a TF-IDF vectorizer with specified parameters.
    
    What is TF-IDF?
    ---------------
    TF-IDF stands for Term Frequency-Inverse Document Frequency.
    It converts text into numerical vectors by measuring:
    - TF (Term Frequency): How often a word appears in a document
    - IDF (Inverse Document Frequency): How rare/common a word is across all documents
    
    Words that appear frequently in one document but rarely in others 
    get higher TF-IDF scores (they're more important for that document).
    
    Parameters:
    -----------
    max_features : int
        Maximum number of features (words) to keep (default: 5000)
        Higher = more features but slower training
    ngram_range : tuple
        Range of n-grams to extract (default: (1, 2))
        (1, 1) = only single words (unigrams)
        (1, 2) = single words + pairs of words (bigrams)
        Example: "fake news" → ["fake", "news", "fake news"]
    
    Returns:
    --------
    TfidfVectorizer
        Configured TF-IDF vectorizer (not yet fitted)
    
    Example:
    --------
    >>> vectorizer = create_tfidf_vectorizer(max_features=3000)
    """
    vectorizer = TfidfVectorizer(
        max_features=max_features,  # Limit vocabulary size
        ngram_range=ngram_range,    # Include unigrams and bigrams
        stop_words='english',       # Remove English stopwords
        lowercase=True,             # Convert to lowercase
        max_df=0.95,               # Ignore terms in >95% of documents
        min_df=2                    # Ignore terms in <2 documents
    )
    
    print(f"TF-IDF Vectorizer created with:")
    print(f"  - Max features: {max_features}")
    print(f"  - N-gram range: {ngram_range}")
    
    return vectorizer


def fit_tfidf(vectorizer: TfidfVectorizer, 
              texts: pd.Series) -> TfidfVectorizer:
    """
    Fit the TF-IDF vectorizer on the training texts.
    
    This step learns the vocabulary and IDF weights from the training data.
    
    Parameters:
    -----------
    vectorizer : TfidfVectorizer
        The vectorizer to fit
    texts : pd.Series
        Series of text documents to fit on
    
    Returns:
    --------
    TfidfVectorizer
        Fitted vectorizer
    
    Example:
    --------
    >>> fitted_vectorizer = fit_tfidf(vectorizer, train_texts)
    """
    print(f"Fitting TF-IDF on {len(texts)} documents...")
    vectorizer.fit(texts)
    print(f"Vocabulary size: {len(vectorizer.vocabulary_)}")
    return vectorizer


def transform_tfidf(vectorizer: TfidfVectorizer, 
                    texts: pd.Series) -> np.ndarray:
    """
    Transform texts into TF-IDF feature vectors.
    
    Parameters:
    -----------
    vectorizer : TfidfVectorizer
        Fitted TF-IDF vectorizer
    texts : pd.Series
        Series of text documents to transform
    
    Returns:
    --------
    np.ndarray
        Sparse matrix of TF-IDF features
    
    Example:
    --------
    >>> X_train = transform_tfidf(vectorizer, train_texts)
    >>> print(X_train.shape)  # (num_samples, num_features)
    """
    print(f"Transforming {len(texts)} documents to TF-IDF vectors...")
    features = vectorizer.transform(texts)
    print(f"Feature matrix shape: {features.shape}")
    return features


def fit_transform_tfidf(texts: pd.Series, 
                        max_features: int = 5000,
                        ngram_range: tuple = (1, 2)) -> tuple:
    """
    Create, fit, and transform TF-IDF in one step.
    
    This is a convenience function that combines all steps.
    
    Parameters:
    -----------
    texts : pd.Series
        Series of text documents
    max_features : int
        Maximum number of features
    ngram_range : tuple
        Range of n-grams
    
    Returns:
    --------
    tuple
        (features, fitted_vectorizer)
    
    Example:
    --------
    >>> X, vectorizer = fit_transform_tfidf(df['processed_text'])
    """
    vectorizer = create_tfidf_vectorizer(max_features, ngram_range)
    vectorizer = fit_tfidf(vectorizer, texts)
    features = transform_tfidf(vectorizer, texts)
    return features, vectorizer


def get_top_features(vectorizer: TfidfVectorizer, n: int = 20) -> list:
    """
    Get the top N most important features (words) from the vectorizer.
    
    Parameters:
    -----------
    vectorizer : TfidfVectorizer
        Fitted vectorizer
    n : int
        Number of top features to return
    
    Returns:
    --------
    list
        List of top feature names
    
    Example:
    --------
    >>> top_words = get_top_features(vectorizer, n=10)
    >>> print(top_words)
    """
    feature_names = vectorizer.get_feature_names_out()
    # Get IDF scores
    idf_scores = vectorizer.idf_
    # Create feature-IDF pairs and sort by IDF (lower = more common)
    feature_idf = list(zip(feature_names, idf_scores))
    # Sort by IDF score (ascending for most common)
    sorted_features = sorted(feature_idf, key=lambda x: x[1])
    return [f[0] for f in sorted_features[:n]]


def save_vectorizer(vectorizer: TfidfVectorizer, filepath: str) -> None:
    """
    Save the fitted vectorizer to disk for later use.
    
    Parameters:
    -----------
    vectorizer : TfidfVectorizer
        Fitted vectorizer to save
    filepath : str
        Path to save the vectorizer
    
    Example:
    --------
    >>> save_vectorizer(vectorizer, 'model/tfidf_vectorizer.pkl')
    """
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    joblib.dump(vectorizer, filepath)
    print(f"Vectorizer saved to {filepath}")


def load_vectorizer(filepath: str) -> TfidfVectorizer:
    """
    Load a previously saved vectorizer from disk.
    
    Parameters:
    -----------
    filepath : str
        Path to the saved vectorizer
    
    Returns:
    --------
    TfidfVectorizer
        Loaded vectorizer
    
    Example:
    --------
    >>> vectorizer = load_vectorizer('model/tfidf_vectorizer.pkl')
    """
    vectorizer = joblib.load(filepath)
    print(f"Vectorizer loaded from {filepath}")
    return vectorizer


def explain_tfidf():
    """
    Print a beginner-friendly explanation of TF-IDF.
    """
    explanation = """
    ╔══════════════════════════════════════════════════════════════════╗
    ║                    Understanding TF-IDF                          ║
    ╠══════════════════════════════════════════════════════════════════╣
    ║                                                                  ║
    ║  TF-IDF = Term Frequency × Inverse Document Frequency            ║
    ║                                                                  ║
    ║  TERM FREQUENCY (TF):                                            ║
    ║  • Measures how often a word appears in a document               ║
    ║  • Formula: count(word) / total_words_in_document                ║
    ║  • Example: "news" appears 5 times in a 100-word article         ║
    ║    → TF = 5/100 = 0.05                                           ║
    ║                                                                  ║
    ║  INVERSE DOCUMENT FREQUENCY (IDF):                               ║
    ║  • Measures how rare/common a word is across ALL documents       ║
    ║  • Formula: log(total_documents / documents_containing_word)     ║
    ║  • Common words like "the" have LOW IDF (appear everywhere)      ║
    ║  • Rare words like "cryptocurrency" have HIGH IDF                ║
    ║                                                                  ║
    ║  WHY TF-IDF?                                                     ║
    ║  • Words frequent in ONE doc but rare overall → HIGH score       ║
    ║  • These words are likely important for that document            ║
    ║  • Better than simple word counts for classification             ║
    ║                                                                  ║
    ╚══════════════════════════════════════════════════════════════════╝
    """
    print(explanation)


# Example usage
if __name__ == "__main__":
    # Print explanation
    explain_tfidf()
    
    # Simple example
    sample_texts = pd.Series([
        "breaking news about politics and elections",
        "sports news football championship results",
        "fake news spreading on social media platforms",
        "real news from trusted journalists today"
    ])
    
    print("\n--- Testing TF-IDF ---")
    print("Sample texts:")
    for i, text in enumerate(sample_texts):
        print(f"  {i+1}. {text}")
    
    # Create and fit vectorizer
    X, vectorizer = fit_transform_tfidf(sample_texts, max_features=100, ngram_range=(1, 1))
    
    print(f"\nFeature matrix shape: {X.shape}")
    print(f"Top features: {get_top_features(vectorizer, n=10)}")
