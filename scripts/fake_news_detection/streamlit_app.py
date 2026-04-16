"""
Fake News Detector - Streamlit Web Application
===============================================

A user-friendly web interface for detecting fake news articles.
Users can paste any news article and get instant predictions.

How to Run:
-----------
streamlit run streamlit_app.py

Author: Beginner-friendly Data Science Project
"""

import streamlit as st
import os
import sys
import joblib
import pandas as pd

# Add the current directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_preprocessing import preprocess_text, download_nltk_data


# ==============================================================================
# PAGE CONFIGURATION
# ==============================================================================
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# CUSTOM CSS
# ==============================================================================
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        padding: 1rem 0;
    }
    
    .sub-header {
        text-align: center;
        color: #666;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    
    .result-fake {
        background: linear-gradient(135deg, #ff6b6b 0%, #ff8e8e 100%);
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        color: white;
        font-size: 1.5rem;
        font-weight: bold;
        box-shadow: 0 10px 30px rgba(255, 107, 107, 0.3);
    }
    
    .result-real {
        background: linear-gradient(135deg, #4ecdc4 0%, #44a08d 100%);
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        color: white;
        font-size: 1.5rem;
        font-weight: bold;
        box-shadow: 0 10px 30px rgba(78, 205, 196, 0.3);
    }
    
    .confidence-box {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        margin-top: 1rem;
    }
    
    .info-box {
        background: #e8f4f8;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #3498db;
        margin: 1rem 0;
    }
    
    .warning-box {
        background: #fff3cd;
        padding: 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #ffc107;
        margin: 1rem 0;
    }
    
    .stTextArea textarea {
        font-size: 1rem;
        line-height: 1.6;
    }
</style>
""", unsafe_allow_html=True)


# ==============================================================================
# LOAD MODEL AND VECTORIZER
# ==============================================================================
@st.cache_resource
def load_models():
    """Load the trained model and vectorizer."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_dir = os.path.join(base_dir, 'model')
    
    model_path = os.path.join(model_dir, 'best_model.pkl')
    vectorizer_path = os.path.join(model_dir, 'tfidf_vectorizer.pkl')
    
    if not os.path.exists(model_path) or not os.path.exists(vectorizer_path):
        return None, None, "Models not found. Please run main.py first to train the models."
    
    try:
        model = joblib.load(model_path)
        vectorizer = joblib.load(vectorizer_path)
        return model, vectorizer, None
    except Exception as e:
        return None, None, f"Error loading models: {e}"


@st.cache_resource
def init_nltk():
    """Initialize NLTK data."""
    download_nltk_data()


# ==============================================================================
# PREDICTION FUNCTION
# ==============================================================================
def predict_news(text: str, model, vectorizer) -> tuple:
    """
    Predict if a news article is fake or real.
    
    Returns:
        tuple: (prediction, probability)
    """
    # Preprocess the text
    processed_text = preprocess_text(text)
    
    # Transform to TF-IDF features
    features = vectorizer.transform([processed_text])
    
    # Make prediction
    prediction = model.predict(features)[0]
    
    # Get probability
    try:
        probabilities = model.predict_proba(features)[0]
        probability = probabilities[prediction]
    except:
        probability = None
    
    return prediction, probability


# ==============================================================================
# MAIN APP
# ==============================================================================
def main():
    # Initialize NLTK
    init_nltk()
    
    # Header
    st.markdown('<h1 class="main-header">🔍 Fake News Detector</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Powered by Machine Learning - Paste any news article to check its authenticity</p>', unsafe_allow_html=True)
    
    # Load models
    model, vectorizer, error = load_models()
    
    if error:
        st.error(f"⚠️ {error}")
        st.info("Please run `python main.py` first to train the models.")
        return
    
    # Sidebar
    with st.sidebar:
        st.header("📖 About")
        st.markdown("""
        This application uses **Machine Learning** to detect fake news articles.
        
        **How it works:**
        1. Your text is preprocessed (cleaned)
        2. Converted to numerical features using TF-IDF
        3. Classified by our trained model
        
        **Models used:**
        - Logistic Regression
        - Naive Bayes
        
        **Accuracy:** ~93-95%
        """)
        
        st.markdown("---")
        
        st.header("📊 Model Info")
        st.info(f"Model type: {type(model).__name__}")
        
        st.markdown("---")
        
        st.header("⚠️ Disclaimer")
        st.warning("""
        This tool is for educational purposes. 
        Always verify news from multiple trusted sources.
        No ML model is 100% accurate.
        """)
    
    # Main content area
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # Text input
        st.subheader("📰 Enter News Article")
        
        # Sample texts for quick testing
        sample_options = {
            "-- Select a sample or type your own --": "",
            "🚨 Sample Fake News": "BREAKING: Scientists have just discovered that the moon is made of cheese! Government officials are scrambling to cover up this revelation before the public finds out.",
            "✅ Sample Real News": "The Federal Reserve announced today that interest rates will remain unchanged following their two-day policy meeting. Chair Powell emphasized the need for continued vigilance on inflation.",
            "🚨 Clickbait Example": "You won't BELIEVE what this celebrity did! Doctors HATE her! This one weird trick will change your life FOREVER!!!",
            "✅ Research Article": "Researchers at Stanford University published a peer-reviewed study in Nature showing the effectiveness of the new cancer treatment. The clinical trials involved over 5,000 participants across 20 countries."
        }
        
        sample_choice = st.selectbox("Quick test with samples:", list(sample_options.keys()))
        
        # Text area
        user_text = st.text_area(
            "Paste or type news article here:",
            value=sample_options[sample_choice],
            height=200,
            placeholder="Enter a news article, headline, or any text you want to analyze..."
        )
        
        # Analyze button
        analyze_btn = st.button("🔍 Analyze", type="primary", use_container_width=True)
    
    with col2:
        st.subheader("📈 Quick Stats")
        st.metric("Text Length", f"{len(user_text)} chars")
        st.metric("Word Count", f"{len(user_text.split())} words")
    
    # Analysis results
    st.markdown("---")
    
    if analyze_btn:
        if not user_text.strip():
            st.warning("⚠️ Please enter some text to analyze.")
        elif len(user_text.split()) < 5:
            st.warning("⚠️ Please enter a longer text (at least 5 words) for accurate analysis.")
        else:
            with st.spinner("🔄 Analyzing..."):
                prediction, probability = predict_news(user_text, model, vectorizer)
            
            # Display result
            st.subheader("📋 Analysis Result")
            
            col_result, col_details = st.columns([1, 1])
            
            with col_result:
                if prediction == 0:  # Fake
                    st.markdown("""
                    <div class="result-fake">
                        🚨 LIKELY FAKE NEWS 🚨
                    </div>
                    """, unsafe_allow_html=True)
                else:  # Real
                    st.markdown("""
                    <div class="result-real">
                        ✅ LIKELY REAL NEWS ✅
                    </div>
                    """, unsafe_allow_html=True)
                
                if probability:
                    st.markdown(f"""
                    <div class="confidence-box">
                        <strong>Confidence:</strong> {probability:.1%}
                    </div>
                    """, unsafe_allow_html=True)
            
            with col_details:
                st.markdown("#### 🔎 Analysis Details")
                
                # Show processed text
                processed = preprocess_text(user_text)
                
                with st.expander("📝 Preprocessed Text"):
                    st.text(processed[:500] + ("..." if len(processed) > 500 else ""))
                
                # Show indicators
                with st.expander("📊 Key Indicators"):
                    indicators = {
                        "All caps words": sum(1 for w in user_text.split() if w.isupper() and len(w) > 1),
                        "Exclamation marks": user_text.count('!'),
                        "Question marks": user_text.count('?'),
                        "URLs detected": user_text.count('http'),
                    }
                    
                    for indicator, value in indicators.items():
                        st.write(f"• **{indicator}:** {value}")
                    
                    if indicators["All caps words"] > 3 or indicators["Exclamation marks"] > 2:
                        st.warning("⚠️ Sensationalist language detected")
            
            # Additional information
            st.markdown("---")
            
            if prediction == 0:  # Fake
                st.markdown("""
                <div class="warning-box">
                    <h4>⚠️ Be Careful!</h4>
                    <p>This article shows signs commonly associated with fake news:</p>
                    <ul>
                        <li>Verify the information with trusted sources</li>
                        <li>Check if other reputable outlets are reporting the same story</li>
                        <li>Look for the original source and author credentials</li>
                        <li>Be wary of emotional or sensationalist language</li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown("""
                <div class="info-box">
                    <h4>✅ Appears Reliable</h4>
                    <p>This article shows characteristics of real news reporting:</p>
                    <ul>
                        <li>Still recommend verifying from multiple sources</li>
                        <li>Check the publication date and relevance</li>
                        <li>Consider the reputation of the news source</li>
                    </ul>
                </div>
                """, unsafe_allow_html=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #888; padding: 1rem;">
        <p>Made with ❤️ for educational purposes | Fake News Detection ML Project</p>
        <p>Remember: Always verify news from multiple trusted sources!</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
