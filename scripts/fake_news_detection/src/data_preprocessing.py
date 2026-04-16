"""
Data Preprocessing Module for Fake News Detection
==================================================

This module handles all data cleaning and preprocessing tasks:
- Loading the dataset
- Cleaning text data
- Removing stopwords and punctuation
- Tokenization

Author: Beginner-friendly Data Science Project
"""

import pandas as pd
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer

# Download required NLTK data (run once)
def download_nltk_data():
    """
    Download necessary NLTK datasets for text processing.
    This includes stopwords and tokenizer data.
    """
    print("Downloading NLTK data...")
    nltk.download('punkt', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('stopwords', quiet=True)
    print("NLTK data downloaded successfully!")


def load_dataset(fake_path: str, real_path: str) -> pd.DataFrame:
    """
    Load and combine fake and real news datasets.
    
    Parameters:
    -----------
    fake_path : str
        Path to the fake news CSV file
    real_path : str
        Path to the real news CSV file
    
    Returns:
    --------
    pd.DataFrame
        Combined dataset with a 'label' column (0 = Fake, 1 = Real)
    
    Example:
    --------
    >>> df = load_dataset('data/Fake.csv', 'data/True.csv')
    >>> print(df.shape)
    """
    # Load both datasets
    print("Loading datasets...")
    fake_df = pd.read_csv(fake_path)
    real_df = pd.read_csv(real_path)
    
    # Add labels: 0 for Fake news, 1 for Real news
    fake_df['label'] = 0
    real_df['label'] = 1
    
    # Combine both datasets
    df = pd.concat([fake_df, real_df], ignore_index=True)
    
    print(f"Dataset loaded successfully!")
    print(f"Total samples: {len(df)}")
    print(f"Fake news: {len(fake_df)}, Real news: {len(real_df)}")
    
    return df


def clean_text(text: str) -> str:
    """
    Clean a single text string by performing the following operations:
    1. Convert to lowercase
    2. Remove URLs
    3. Remove HTML tags
    4. Remove punctuation
    5. Remove numbers
    6. Remove extra whitespace
    
    Parameters:
    -----------
    text : str
        The raw text to clean
    
    Returns:
    --------
    str
        Cleaned text
    
    Example:
    --------
    >>> clean_text("BREAKING NEWS!!! Check http://example.com for more...")
    'breaking news check for more'
    """
    # Handle missing values
    if pd.isna(text):
        return ""
    
    # Convert to string (in case of non-string input)
    text = str(text)
    
    # Step 1: Convert to lowercase
    text = text.lower()
    
    # Step 2: Remove URLs (http, https, www)
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Step 3: Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    
    # Step 4: Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Step 5: Remove numbers
    text = re.sub(r'\d+', '', text)
    
    # Step 6: Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text


def remove_stopwords(text: str) -> str:
    """
    Remove common English stopwords from text.
    
    Stopwords are common words like 'the', 'is', 'at', 'which' that 
    don't carry significant meaning for our classification task.
    
    Parameters:
    -----------
    text : str
        Text with stopwords
    
    Returns:
    --------
    str
        Text without stopwords
    
    Example:
    --------
    >>> remove_stopwords("this is a sample news article")
    'sample news article'
    """
    # Get English stopwords
    stop_words = set(stopwords.words('english'))
    
    # Tokenize (split into words)
    words = text.split()
    
    # Remove stopwords
    filtered_words = [word for word in words if word not in stop_words]
    
    return ' '.join(filtered_words)


def tokenize_text(text: str) -> list:
    """
    Tokenize text into individual words/tokens.
    
    Tokenization is the process of breaking down text into 
    smaller units called tokens (usually words).
    
    Parameters:
    -----------
    text : str
        Text to tokenize
    
    Returns:
    --------
    list
        List of tokens
    
    Example:
    --------
    >>> tokenize_text("machine learning is awesome")
    ['machine', 'learning', 'is', 'awesome']
    """
    return word_tokenize(text)


def stem_text(text: str) -> str:
    """
    Apply stemming to reduce words to their root form.
    
    Stemming reduces words like 'running', 'runs', 'ran' to 'run'.
    This helps reduce vocabulary size and improve model performance.
    
    Parameters:
    -----------
    text : str
        Text to stem
    
    Returns:
    --------
    str
        Stemmed text
    
    Example:
    --------
    >>> stem_text("running quickly towards the finish")
    'run quick toward the finish'
    """
    stemmer = PorterStemmer()
    words = text.split()
    stemmed_words = [stemmer.stem(word) for word in words]
    return ' '.join(stemmed_words)


def preprocess_text(text: str, use_stemming: bool = False) -> str:
    """
    Complete preprocessing pipeline for a single text.
    
    This function combines all preprocessing steps:
    1. Clean text (lowercase, remove URLs, punctuation, etc.)
    2. Remove stopwords
    3. Optionally apply stemming
    
    Parameters:
    -----------
    text : str
        Raw text to preprocess
    use_stemming : bool
        Whether to apply stemming (default: False)
    
    Returns:
    --------
    str
        Fully preprocessed text
    
    Example:
    --------
    >>> preprocess_text("BREAKING: Scientists discover NEW cure!!! http://link.com")
    'breaking scientists discover new cure'
    """
    # Step 1: Clean the text
    text = clean_text(text)
    
    # Step 2: Remove stopwords
    text = remove_stopwords(text)
    
    # Step 3: Optionally apply stemming
    if use_stemming:
        text = stem_text(text)
    
    return text


def preprocess_dataframe(df: pd.DataFrame, text_column: str = 'text', 
                         use_stemming: bool = False) -> pd.DataFrame:
    """
    Preprocess an entire DataFrame's text column.
    
    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame containing text data
    text_column : str
        Name of the column containing text (default: 'text')
    use_stemming : bool
        Whether to apply stemming (default: False)
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with new 'processed_text' column
    
    Example:
    --------
    >>> df = preprocess_dataframe(df, text_column='text')
    >>> print(df['processed_text'].head())
    """
    print(f"Preprocessing {len(df)} text samples...")
    
    # Create a copy to avoid modifying original
    df = df.copy()
    
    # If 'text' column doesn't exist, try to combine title and text
    if text_column not in df.columns:
        if 'title' in df.columns and 'text' in df.columns:
            df['combined_text'] = df['title'].fillna('') + ' ' + df['text'].fillna('')
            text_column = 'combined_text'
        else:
            raise ValueError(f"Column '{text_column}' not found in DataFrame")
    
    # Apply preprocessing to each row
    df['processed_text'] = df[text_column].apply(
        lambda x: preprocess_text(x, use_stemming)
    )
    
    print("Preprocessing complete!")
    return df


# Example usage and testing
if __name__ == "__main__":
    # Download NLTK data first
    download_nltk_data()
    
    # Test the preprocessing functions
    sample_text = "BREAKING NEWS!!! Scientists at NASA discover NEW planet. Check http://nasa.gov for more details."
    
    print("\n--- Testing Preprocessing Functions ---")
    print(f"Original text: {sample_text}")
    print(f"After clean_text: {clean_text(sample_text)}")
    print(f"After remove_stopwords: {remove_stopwords(clean_text(sample_text))}")
    print(f"Full preprocessing: {preprocess_text(sample_text)}")
    print(f"With stemming: {preprocess_text(sample_text, use_stemming=True)}")
