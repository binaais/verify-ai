"""
Fake News Detection - Main Training Script
==========================================

This is the main script that ties everything together:
1. Load and preprocess data
2. Create TF-IDF features
3. Train multiple models
4. Evaluate and compare models
5. Save trained models
6. Create visualizations

Author: Beginner-friendly Data Science Project

How to Run:
-----------
1. Make sure you have the dataset in the data/ folder
2. Run: python main.py
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime

# Add the current directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import our custom modules
from src.data_preprocessing import (
    download_nltk_data,
    load_dataset,
    preprocess_dataframe
)
from src.feature_engineering import (
    fit_transform_tfidf,
    transform_tfidf,
    save_vectorizer,
    explain_tfidf
)
from src.model_training import (
    split_data,
    train_logistic_regression,
    train_naive_bayes,
    save_model,
    explain_models
)
from src.model_evaluation import (
    print_full_evaluation,
    compare_models,
    explain_metrics
)
from src.visualization import (
    plot_class_distribution,
    plot_most_common_words,
    plot_word_comparison,
    plot_confusion_matrix,
    plot_model_comparison,
    plot_roc_curves
)
from src.prediction import (
    predict_single,
    interactive_prediction
)


def print_header(title: str) -> None:
    """Print a formatted section header."""
    print("\n")
    print("╔" + "═" * 58 + "╗")
    print("║" + title.center(58) + "║")
    print("╚" + "═" * 58 + "╝")


def main():
    """
    Main function to run the complete Fake News Detection pipeline.
    """
    print_header("FAKE NEWS DETECTION - MACHINE LEARNING PROJECT")
    print(f"\n🕐 Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Create necessary directories
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(base_dir, 'model')
    viz_dir = os.path.join(base_dir, 'visualizations')
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(viz_dir, exist_ok=True)
    
    # =========================================================================
    # STEP 1: DOWNLOAD NLTK DATA
    # =========================================================================
    print_header("STEP 1: SETTING UP NLTK")
    download_nltk_data()
    
    # =========================================================================
    # STEP 2: LOAD AND EXPLORE DATASET
    # =========================================================================
    print_header("STEP 2: LOADING DATASET")
    
    # Define data paths
    data_dir = os.path.join(base_dir, 'data')
    fake_path = os.path.join(data_dir, 'Fake.csv')
    real_path = os.path.join(data_dir, 'True.csv')
    
    # Check if data exists
    if not os.path.exists(fake_path) or not os.path.exists(real_path):
        print("\n⚠️ Dataset not found!")
        print(f"Please download the dataset and place it in: {data_dir}")
        print("\nExpected files:")
        print(f"  - {fake_path}")
        print(f"  - {real_path}")
        print("\nDataset source: Kaggle - Fake and Real News Dataset")
        print("URL: https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset")
        print("\n💡 Creating sample dataset for demonstration...")
        
        # Create sample data for demonstration
        os.makedirs(data_dir, exist_ok=True)
        
        # Sample fake news
        fake_samples = pd.DataFrame({
            'title': [
                'BREAKING: Scientists Discover Aliens Living Among Us',
                'Government Secretly Controls Weather Using Chemtrails',
                'Miracle Cure Found in Common Household Item',
                'Celebrity Secretly Replaced by Clone, Insider Claims',
                'Ancient Pyramid Found on Mars by NASA Rover'
            ] * 100,
            'text': [
                'In a shocking revelation that has rocked the scientific community, researchers at a secret government facility have confirmed the existence of extraterrestrial beings living among ordinary citizens. The aliens, disguised as humans, have reportedly infiltrated all levels of society.',
                'Top whistleblowers have finally exposed the truth about chemtrails. Government agencies have been using aircraft to spray chemicals into the atmosphere for decades, controlling weather patterns and manipulating climate data.',
                'A simple kitchen ingredient has been found to cure virtually every disease known to mankind. Big Pharma has allegedly suppressed this information for years to protect their profits.',
                'Hollywood insiders are speaking out about a disturbing trend where celebrities are being replaced by clones. The original stars are reportedly held in secret facilities while their doubles continue their careers.',
                'NASA has accidentally released images showing a perfectly geometric pyramid structure on the Martian surface. The space agency quickly deleted the photos, but not before they were saved by vigilant observers.'
            ] * 100,
            'subject': ['News', 'politicsNews', 'News', 'News', 'News'] * 100,
            'date': ['January 1, 2020'] * 500
        })
        
        # Sample real news
        real_samples = pd.DataFrame({
            'title': [
                'Federal Reserve Announces Interest Rate Decision',
                'Tech Companies Report Quarterly Earnings',
                'International Climate Summit Reaches Agreement',
                'New Study Reveals Health Benefits of Exercise',
                'Economic Indicators Show Mixed Signals'
            ] * 100,
            'text': [
                'The Federal Reserve announced its decision on interest rates following its two-day policy meeting. Fed Chair discussed the economic outlook and inflation expectations during the press conference.',
                'Major technology companies released their quarterly financial results, showing varied performance across the sector. Analysts noted shifts in consumer spending patterns and advertising revenue.',
                'World leaders gathered at the international climate summit reached a landmark agreement on emission reduction targets. The accord includes commitments from both developed and developing nations.',
                'Researchers published findings in a peer-reviewed medical journal demonstrating the cardiovascular benefits of regular physical activity. The study tracked participants over a ten-year period.',
                'The latest economic data presents a complex picture of the economy. While employment figures exceeded expectations, manufacturing output showed signs of slowdown amid global uncertainties.'
            ] * 100,
            'subject': ['politics', 'politics', 'worldnews', 'politics', 'politics'] * 100,
            'date': ['January 1, 2020'] * 500
        })
        
        # Save sample data
        fake_samples.to_csv(fake_path, index=False)
        real_samples.to_csv(real_path, index=False)
        print(f"✅ Sample dataset created with {len(fake_samples)} fake and {len(real_samples)} real articles")
    
    # Load dataset
    df = load_dataset(fake_path, real_path)
    
    # Display dataset info
    print("\n📊 Dataset Overview:")
    print(f"   Total samples: {len(df):,}")
    print(f"   Columns: {list(df.columns)}")
    print(f"   Fake news: {(df['label'] == 0).sum():,}")
    print(f"   Real news: {(df['label'] == 1).sum():,}")
    
    # Combine title and text for better analysis
    df['combined_text'] = df['title'].fillna('') + ' ' + df['text'].fillna('')
    
    # =========================================================================
    # STEP 3: DATA PREPROCESSING
    # =========================================================================
    print_header("STEP 3: DATA PREPROCESSING")
    
    print("\n📝 Preprocessing steps:")
    print("   1. Convert to lowercase")
    print("   2. Remove URLs")
    print("   3. Remove HTML tags")
    print("   4. Remove punctuation")
    print("   5. Remove numbers")
    print("   6. Remove stopwords")
    
    df = preprocess_dataframe(df, text_column='combined_text')
    
    # Show sample
    print("\n📌 Sample preprocessed text:")
    print(f"   Original: {df['combined_text'].iloc[0][:100]}...")
    print(f"   Processed: {df['processed_text'].iloc[0][:100]}...")
    
    # =========================================================================
    # STEP 4: FEATURE ENGINEERING (TF-IDF)
    # =========================================================================
    print_header("STEP 4: FEATURE ENGINEERING (TF-IDF)")
    
    # Explain TF-IDF
    explain_tfidf()
    
    # Create TF-IDF features
    print("\n🔢 Creating TF-IDF features...")
    X, vectorizer = fit_transform_tfidf(
        df['processed_text'], 
        max_features=5000,
        ngram_range=(1, 2)
    )
    y = df['label'].values
    
    print(f"\n✅ Feature matrix created:")
    print(f"   Shape: {X.shape}")
    print(f"   Samples: {X.shape[0]:,}")
    print(f"   Features: {X.shape[1]:,}")
    
    # =========================================================================
    # STEP 5: SPLIT DATA
    # =========================================================================
    print_header("STEP 5: SPLITTING DATA")
    
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2)
    
    # =========================================================================
    # STEP 6: TRAIN MODELS
    # =========================================================================
    print_header("STEP 6: TRAINING MODELS")
    
    # Explain models
    explain_models()
    
    # Train Logistic Regression
    lr_model = train_logistic_regression(X_train, y_train)
    
    # Train Naive Bayes
    nb_model = train_naive_bayes(X_train, y_train)
    
    # =========================================================================
    # STEP 7: EVALUATE MODELS
    # =========================================================================
    print_header("STEP 7: EVALUATING MODELS")
    
    # Explain metrics
    explain_metrics()
    
    # Evaluate Logistic Regression
    lr_metrics = print_full_evaluation(lr_model, X_test, y_test, "Logistic Regression")
    
    # Evaluate Naive Bayes
    nb_metrics = print_full_evaluation(nb_model, X_test, y_test, "Naive Bayes")
    
    # Compare models
    print_header("MODEL COMPARISON")
    comparison_df = compare_models([lr_metrics, nb_metrics])
    print("\n" + comparison_df.to_string(index=False))
    
    # Determine best model
    if lr_metrics['f1_score'] >= nb_metrics['f1_score']:
        best_model = lr_model
        best_model_name = "Logistic Regression"
    else:
        best_model = nb_model
        best_model_name = "Naive Bayes"
    
    print(f"\n🏆 Best Model: {best_model_name}")
    
    # =========================================================================
    # STEP 8: SAVE MODELS
    # =========================================================================
    print_header("STEP 8: SAVING MODELS")
    
    # Save vectorizer
    save_vectorizer(vectorizer, os.path.join(model_dir, 'tfidf_vectorizer.pkl'))
    
    # Save models
    save_model(lr_model, os.path.join(model_dir, 'logistic_regression.pkl'))
    save_model(nb_model, os.path.join(model_dir, 'naive_bayes.pkl'))
    save_model(best_model, os.path.join(model_dir, 'best_model.pkl'))
    
    print("\n✅ All models saved successfully!")
    
    # =========================================================================
    # STEP 9: CREATE VISUALIZATIONS
    # =========================================================================
    print_header("STEP 9: CREATING VISUALIZATIONS")
    
    print("\n📊 Generating visualizations...")
    
    # Note: In non-interactive mode, we save plots instead of displaying them
    try:
        # Class distribution
        plot_class_distribution(df, save_path=os.path.join(viz_dir, 'class_distribution.png'))
        
        # Most common words
        plot_most_common_words(df['processed_text'], 
                              save_path=os.path.join(viz_dir, 'common_words.png'))
        
        # Word comparison
        fake_texts = df[df['label'] == 0]['processed_text']
        real_texts = df[df['label'] == 1]['processed_text']
        plot_word_comparison(fake_texts, real_texts,
                            save_path=os.path.join(viz_dir, 'word_comparison.png'))
        
        # Model comparison
        plot_model_comparison([lr_metrics, nb_metrics],
                             save_path=os.path.join(viz_dir, 'model_comparison.png'))
        
        # Confusion matrices
        plot_confusion_matrix(lr_metrics['confusion_matrix'], 'Logistic Regression',
                             save_path=os.path.join(viz_dir, 'cm_logistic_regression.png'))
        plot_confusion_matrix(nb_metrics['confusion_matrix'], 'Naive Bayes',
                             save_path=os.path.join(viz_dir, 'cm_naive_bayes.png'))
        
        # ROC curves
        plot_roc_curves([(lr_model, 'Logistic Regression'), 
                        (nb_model, 'Naive Bayes')],
                       X_test, y_test,
                       save_path=os.path.join(viz_dir, 'roc_curves.png'))
        
        print(f"\n✅ Visualizations saved to: {viz_dir}")
    except Exception as e:
        print(f"\n⚠️ Could not create some visualizations: {e}")
        print("   This is normal if running without a display.")
    
    # =========================================================================
    # STEP 10: DEMO PREDICTIONS
    # =========================================================================
    print_header("STEP 10: DEMO PREDICTIONS")
    
    # Test predictions with sample texts
    sample_texts = [
        "BREAKING: Scientists have just discovered that the moon is made of cheese! Government officials are scrambling to cover up this revelation.",
        "The Federal Reserve announced today that interest rates will remain unchanged following their two-day policy meeting. Chair Powell emphasized the need for continued vigilance on inflation.",
        "You won't believe what this celebrity did! Click here to see the shocking photos that will make you question everything!",
        "Researchers at Stanford University published a peer-reviewed study showing the effectiveness of the new cancer treatment. The clinical trials involved over 5,000 participants."
    ]
    
    print("\n🔮 Testing predictions on sample articles:\n")
    
    for i, text in enumerate(sample_texts, 1):
        prediction, probability = predict_single(text, best_model, vectorizer)
        emoji = "🚨" if prediction == "FAKE" else "✅"
        print(f"{i}. {emoji} {prediction}")
        if probability:
            print(f"   Confidence: {probability:.2%}")
        print(f"   Text: {text[:80]}...")
        print()
    
    # =========================================================================
    # SUMMARY
    # =========================================================================
    print_header("PROJECT COMPLETE!")
    
    print(f"""
    ✅ Summary:
    ─────────────────────────────────────────────────
    📁 Project Directory: {base_dir}
    📊 Dataset: {len(df):,} articles
    🎯 Best Model: {best_model_name}
    📈 Accuracy: {max(lr_metrics['accuracy'], nb_metrics['accuracy']):.2%}
    
    📂 Files Created:
       • model/tfidf_vectorizer.pkl
       • model/logistic_regression.pkl
       • model/naive_bayes.pkl
       • model/best_model.pkl
       • visualizations/*.png
    
    🚀 Next Steps:
       1. Run the Streamlit app: streamlit run streamlit_app.py
       2. Try the interactive prediction mode
       3. Experiment with different models and parameters
    
    🕐 Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    """)


if __name__ == "__main__":
    main()
