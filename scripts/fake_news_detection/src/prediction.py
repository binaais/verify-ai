"""
Prediction Module for Fake News Detection
==========================================

This module provides functions to predict whether a news article
is Fake or Real using trained models.

Author: Beginner-friendly Data Science Project
"""

import numpy as np
from typing import Any, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer

# Import our preprocessing functions
from .data_preprocessing import preprocess_text


def predict_single(text: str, model: Any, vectorizer: TfidfVectorizer,
                   return_proba: bool = True) -> Tuple:
    """
    Predict whether a single news article is Fake or Real.
    
    Parameters:
    -----------
    text : str
        The news article text to classify
    model : Any
        Trained sklearn model
    vectorizer : TfidfVectorizer
        Fitted TF-IDF vectorizer
    return_proba : bool
        Whether to return probability scores
    
    Returns:
    --------
    Tuple
        (prediction, probability) where:
        - prediction: 'FAKE' or 'REAL'
        - probability: confidence score (0-1)
    
    Example:
    --------
    >>> prediction, confidence = predict_single(article, model, vectorizer)
    >>> print(f"Prediction: {prediction} (Confidence: {confidence:.2%})")
    """
    # Step 1: Preprocess the text
    processed_text = preprocess_text(text)
    
    # Step 2: Convert to TF-IDF features
    features = vectorizer.transform([processed_text])
    
    # Step 3: Make prediction
    prediction_num = model.predict(features)[0]
    prediction = 'REAL' if prediction_num == 1 else 'FAKE'
    
    # Step 4: Get probability (if available)
    probability = None
    if return_proba:
        try:
            proba = model.predict_proba(features)[0]
            # Return the probability of the predicted class
            probability = proba[prediction_num]
        except:
            # Some models don't support predict_proba
            probability = None
    
    return prediction, probability


def predict_batch(texts: list, model: Any, vectorizer: TfidfVectorizer) -> list:
    """
    Predict labels for multiple news articles.
    
    Parameters:
    -----------
    texts : list
        List of news article texts
    model : Any
        Trained sklearn model
    vectorizer : TfidfVectorizer
        Fitted TF-IDF vectorizer
    
    Returns:
    --------
    list
        List of (prediction, probability) tuples
    
    Example:
    --------
    >>> articles = ["Article 1...", "Article 2...", "Article 3..."]
    >>> results = predict_batch(articles, model, vectorizer)
    >>> for article, (pred, prob) in zip(articles, results):
    ...     print(f"{pred}: {article[:50]}...")
    """
    results = []
    for text in texts:
        result = predict_single(text, model, vectorizer)
        results.append(result)
    return results


def interactive_prediction(model: Any, vectorizer: TfidfVectorizer) -> None:
    """
    Start an interactive prediction session.
    
    The user can input news articles and get predictions
    until they type 'quit' or 'exit'.
    
    Parameters:
    -----------
    model : Any
        Trained sklearn model
    vectorizer : TfidfVectorizer
        Fitted TF-IDF vectorizer
    """
    print("\n" + "="*60)
    print("  FAKE NEWS DETECTOR - Interactive Mode")
    print("="*60)
    print("Enter a news article to check if it's FAKE or REAL.")
    print("Type 'quit' or 'exit' to stop.\n")
    
    while True:
        print("-" * 40)
        user_input = input("Enter news article:\n> ")
        
        # Check for exit command
        if user_input.lower().strip() in ['quit', 'exit', 'q']:
            print("\nThank you for using Fake News Detector! Goodbye! 👋")
            break
        
        # Check for empty input
        if not user_input.strip():
            print("⚠️ Please enter some text to analyze.")
            continue
        
        # Make prediction
        prediction, probability = predict_single(user_input, model, vectorizer)
        
        # Display result with nice formatting
        print("\n" + "="*40)
        if prediction == 'FAKE':
            print("🚨 PREDICTION: FAKE NEWS 🚨")
        else:
            print("✅ PREDICTION: REAL NEWS ✅")
        
        if probability is not None:
            print(f"📊 Confidence: {probability:.2%}")
        print("="*40 + "\n")


def get_prediction_explanation(text: str, model: Any, 
                                vectorizer: TfidfVectorizer,
                                top_n: int = 10) -> dict:
    """
    Get an explanation for the prediction.
    
    This function shows which words contributed most to the prediction.
    
    Parameters:
    -----------
    text : str
        The news article text
    model : Any
        Trained sklearn model (must have coef_ attribute)
    vectorizer : TfidfVectorizer
        Fitted TF-IDF vectorizer
    top_n : int
        Number of top contributing words to show
    
    Returns:
    --------
    dict
        Dictionary with prediction and explanation
    """
    # Get prediction
    prediction, probability = predict_single(text, model, vectorizer)
    
    # Preprocess text
    processed_text = preprocess_text(text)
    features = vectorizer.transform([processed_text])
    
    explanation = {
        'prediction': prediction,
        'probability': probability,
        'processed_text': processed_text,
        'top_words_for_fake': [],
        'top_words_for_real': []
    }
    
    # Try to get feature importance (only works for linear models)
    try:
        if hasattr(model, 'coef_'):
            feature_names = vectorizer.get_feature_names_out()
            coefficients = model.coef_[0]
            
            # Get indices of non-zero features in the input
            non_zero_idx = features.nonzero()[1]
            
            # Get the words and their coefficients for this text
            word_importance = []
            for idx in non_zero_idx:
                word = feature_names[idx]
                coef = coefficients[idx]
                tfidf_score = features[0, idx]
                contribution = coef * tfidf_score
                word_importance.append((word, contribution))
            
            # Sort by absolute contribution
            word_importance.sort(key=lambda x: abs(x[1]), reverse=True)
            
            # Separate into fake vs real indicators
            for word, contribution in word_importance[:top_n]:
                if contribution < 0:
                    explanation['top_words_for_fake'].append((word, abs(contribution)))
                else:
                    explanation['top_words_for_real'].append((word, contribution))
    except Exception as e:
        explanation['note'] = f"Could not extract feature importance: {e}"
    
    return explanation


def print_prediction_report(text: str, model: Any, 
                            vectorizer: TfidfVectorizer) -> None:
    """
    Print a detailed prediction report.
    
    Parameters:
    -----------
    text : str
        The news article text
    model : Any
        Trained sklearn model
    vectorizer : TfidfVectorizer
        Fitted TF-IDF vectorizer
    """
    explanation = get_prediction_explanation(text, model, vectorizer)
    
    print("\n" + "="*60)
    print("  FAKE NEWS DETECTION REPORT")
    print("="*60)
    
    # Prediction
    pred = explanation['prediction']
    prob = explanation['probability']
    
    if pred == 'FAKE':
        print(f"\n🚨 VERDICT: FAKE NEWS")
    else:
        print(f"\n✅ VERDICT: REAL NEWS")
    
    if prob:
        print(f"📊 Confidence: {prob:.2%}")
    
    # Original text preview
    print(f"\n📝 Text Preview: {text[:200]}{'...' if len(text) > 200 else ''}")
    
    # Processed text preview
    processed = explanation['processed_text']
    print(f"\n🔧 After Processing: {processed[:150]}{'...' if len(processed) > 150 else ''}")
    
    # Top indicators (if available)
    if explanation.get('top_words_for_fake'):
        print("\n⚠️ Words suggesting FAKE:")
        for word, score in explanation['top_words_for_fake'][:5]:
            print(f"   - '{word}' (score: {score:.4f})")
    
    if explanation.get('top_words_for_real'):
        print("\n✓ Words suggesting REAL:")
        for word, score in explanation['top_words_for_real'][:5]:
            print(f"   - '{word}' (score: {score:.4f})")
    
    print("\n" + "="*60)


# Example usage
if __name__ == "__main__":
    print("Prediction module loaded!")
    print("\nAvailable functions:")
    print("  - predict_single(text, model, vectorizer)")
    print("  - predict_batch(texts, model, vectorizer)")
    print("  - interactive_prediction(model, vectorizer)")
    print("  - get_prediction_explanation(text, model, vectorizer)")
    print("  - print_prediction_report(text, model, vectorizer)")
