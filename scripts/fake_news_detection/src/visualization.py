"""
Visualization Module for Fake News Detection
=============================================

This module handles all visualizations:
- Word frequency charts
- Model performance comparison
- Confusion matrix heatmaps
- ROC curves

Author: Beginner-friendly Data Science Project
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from collections import Counter
from sklearn.metrics import confusion_matrix, roc_curve, auc
from typing import Any, List, Dict
from wordcloud import WordCloud
import os


# Set style for all plots
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def plot_class_distribution(df: pd.DataFrame, label_column: str = 'label',
                            save_path: str = None) -> None:
    """
    Plot the distribution of Fake vs Real news in the dataset.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataset with labels
    label_column : str
        Name of the label column
    save_path : str
        Path to save the plot (optional)
    """
    plt.figure(figsize=(8, 6))
    
    # Count labels
    label_counts = df[label_column].value_counts()
    labels = ['Fake News', 'Real News']
    colors = ['#FF6B6B', '#4ECDC4']
    
    # Create bar plot
    bars = plt.bar(labels, [label_counts.get(0, 0), label_counts.get(1, 0)], 
                   color=colors, edgecolor='white', linewidth=2)
    
    # Add value labels on bars
    for bar, count in zip(bars, [label_counts.get(0, 0), label_counts.get(1, 0)]):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 100,
                f'{count:,}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    plt.title('Distribution of Fake vs Real News', fontsize=14, fontweight='bold')
    plt.xlabel('News Type', fontsize=12)
    plt.ylabel('Number of Articles', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()


def plot_most_common_words(texts: pd.Series, n_words: int = 20,
                           title: str = "Most Common Words",
                           save_path: str = None) -> None:
    """
    Plot the most common words in the text data.
    
    Parameters:
    -----------
    texts : pd.Series
        Series of preprocessed text
    n_words : int
        Number of top words to show
    title : str
        Plot title
    save_path : str
        Path to save the plot (optional)
    """
    # Combine all texts and split into words
    all_words = ' '.join(texts.dropna()).split()
    
    # Count word frequencies
    word_counts = Counter(all_words)
    
    # Get top N words
    most_common = word_counts.most_common(n_words)
    words, counts = zip(*most_common)
    
    # Create horizontal bar plot
    plt.figure(figsize=(10, 8))
    colors = plt.cm.viridis(np.linspace(0, 0.8, n_words))
    
    bars = plt.barh(range(len(words)), counts, color=colors)
    plt.yticks(range(len(words)), words)
    plt.gca().invert_yaxis()  # Highest count at top
    
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel('Frequency', fontsize=12)
    plt.ylabel('Words', fontsize=12)
    
    # Add count labels
    for bar, count in zip(bars, counts):
        plt.text(bar.get_width() + 50, bar.get_y() + bar.get_height()/2,
                f'{count:,}', va='center', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()


def plot_word_comparison(fake_texts: pd.Series, real_texts: pd.Series,
                         n_words: int = 15, save_path: str = None) -> None:
    """
    Compare most common words in Fake vs Real news.
    
    Parameters:
    -----------
    fake_texts : pd.Series
        Preprocessed fake news texts
    real_texts : pd.Series
        Preprocessed real news texts
    n_words : int
        Number of top words to show for each
    save_path : str
        Path to save the plot (optional)
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 8))
    
    # Fake news words
    fake_words = ' '.join(fake_texts.dropna()).split()
    fake_common = Counter(fake_words).most_common(n_words)
    
    if fake_common:
        words_f, counts_f = zip(*fake_common)
        axes[0].barh(range(len(words_f)), counts_f, color='#FF6B6B')
        axes[0].set_yticks(range(len(words_f)))
        axes[0].set_yticklabels(words_f)
        axes[0].invert_yaxis()
    axes[0].set_title('Most Common Words in FAKE News', fontsize=12, fontweight='bold')
    axes[0].set_xlabel('Frequency')
    
    # Real news words
    real_words = ' '.join(real_texts.dropna()).split()
    real_common = Counter(real_words).most_common(n_words)
    
    if real_common:
        words_r, counts_r = zip(*real_common)
        axes[1].barh(range(len(words_r)), counts_r, color='#4ECDC4')
        axes[1].set_yticks(range(len(words_r)))
        axes[1].set_yticklabels(words_r)
        axes[1].invert_yaxis()
    axes[1].set_title('Most Common Words in REAL News', fontsize=12, fontweight='bold')
    axes[1].set_xlabel('Frequency')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()


def plot_wordcloud(texts: pd.Series, title: str = "Word Cloud",
                   save_path: str = None) -> None:
    """
    Create a word cloud visualization.
    
    Parameters:
    -----------
    texts : pd.Series
        Series of preprocessed text
    title : str
        Plot title
    save_path : str
        Path to save the plot (optional)
    """
    # Combine all texts
    all_text = ' '.join(texts.dropna())
    
    # Create word cloud
    wordcloud = WordCloud(
        width=800, height=400,
        background_color='white',
        max_words=100,
        colormap='viridis',
        contour_width=2,
        contour_color='steelblue'
    ).generate(all_text)
    
    plt.figure(figsize=(12, 6))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()


def plot_confusion_matrix(cm: np.ndarray, model_name: str = "Model",
                          save_path: str = None) -> None:
    """
    Plot a confusion matrix as a heatmap.
    
    Parameters:
    -----------
    cm : np.ndarray
        2x2 confusion matrix
    model_name : str
        Name of the model for title
    save_path : str
        Path to save the plot (optional)
    """
    plt.figure(figsize=(8, 6))
    
    # Create heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Fake', 'Real'],
                yticklabels=['Fake', 'Real'],
                annot_kws={'size': 16})
    
    plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()


def plot_model_comparison(metrics_list: List[Dict], save_path: str = None) -> None:
    """
    Create a bar chart comparing multiple models.
    
    Parameters:
    -----------
    metrics_list : List[Dict]
        List of metric dictionaries from evaluate_model()
    save_path : str
        Path to save the plot (optional)
    """
    # Extract data
    model_names = [m['model_name'] for m in metrics_list]
    metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1_score']
    
    # Prepare data for plotting
    x = np.arange(len(model_names))
    width = 0.2
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    colors = ['#3498db', '#2ecc71', '#e74c3c', '#9b59b6']
    
    for i, metric in enumerate(metrics_to_plot):
        values = [m[metric] for m in metrics_list]
        bars = ax.bar(x + i*width, values, width, label=metric.replace('_', ' ').title(),
                     color=colors[i])
        
        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                   f'{val:.3f}', ha='center', va='bottom', fontsize=8, rotation=45)
    
    ax.set_xlabel('Model', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(model_names)
    ax.legend(loc='lower right')
    ax.set_ylim(0, 1.15)
    ax.axhline(y=0.5, color='gray', linestyle='--', alpha=0.5, label='Random Baseline')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()


def plot_roc_curves(models: List[tuple], X_test: np.ndarray, 
                    y_test: np.ndarray, save_path: str = None) -> None:
    """
    Plot ROC curves for multiple models.
    
    Parameters:
    -----------
    models : List[tuple]
        List of (model, name) tuples
    X_test : np.ndarray
        Test feature matrix
    y_test : np.ndarray
        True labels
    save_path : str
        Path to save the plot (optional)
    """
    plt.figure(figsize=(10, 8))
    
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6']
    
    for (model, name), color in zip(models, colors):
        try:
            # Get probability predictions
            y_prob = model.predict_proba(X_test)[:, 1]
            
            # Calculate ROC curve
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            roc_auc = auc(fpr, tpr)
            
            # Plot
            plt.plot(fpr, tpr, color=color, lw=2,
                    label=f'{name} (AUC = {roc_auc:.3f})')
        except Exception as e:
            print(f"Could not plot ROC for {name}: {e}")
    
    # Plot diagonal (random classifier)
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Classifier')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()


def plot_text_length_distribution(df: pd.DataFrame, text_column: str = 'text',
                                   label_column: str = 'label',
                                   save_path: str = None) -> None:
    """
    Plot the distribution of text lengths for Fake vs Real news.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataset with text and labels
    text_column : str
        Name of the text column
    label_column : str
        Name of the label column
    save_path : str
        Path to save the plot (optional)
    """
    # Calculate text lengths
    df = df.copy()
    df['text_length'] = df[text_column].fillna('').apply(len)
    
    plt.figure(figsize=(10, 6))
    
    # Plot distributions
    fake_lengths = df[df[label_column] == 0]['text_length']
    real_lengths = df[df[label_column] == 1]['text_length']
    
    plt.hist(fake_lengths, bins=50, alpha=0.5, label='Fake News', color='#FF6B6B')
    plt.hist(real_lengths, bins=50, alpha=0.5, label='Real News', color='#4ECDC4')
    
    plt.xlabel('Text Length (characters)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Distribution of Text Lengths', fontsize=14, fontweight='bold')
    plt.legend()
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    plt.show()


def create_all_visualizations(df: pd.DataFrame, models_metrics: List[Dict],
                              output_dir: str = 'visualizations/') -> None:
    """
    Create all visualizations and save them to a directory.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Dataset with processed text and labels
    models_metrics : List[Dict]
        List of model evaluation metrics
    output_dir : str
        Directory to save plots
    """
    os.makedirs(output_dir, exist_ok=True)
    
    print("Creating visualizations...")
    
    # 1. Class distribution
    plot_class_distribution(df, save_path=f'{output_dir}class_distribution.png')
    
    # 2. Most common words
    if 'processed_text' in df.columns:
        plot_most_common_words(df['processed_text'], 
                              save_path=f'{output_dir}common_words.png')
        
        # 3. Word comparison
        fake_texts = df[df['label'] == 0]['processed_text']
        real_texts = df[df['label'] == 1]['processed_text']
        plot_word_comparison(fake_texts, real_texts,
                            save_path=f'{output_dir}word_comparison.png')
    
    # 4. Model comparison
    if models_metrics:
        plot_model_comparison(models_metrics, 
                             save_path=f'{output_dir}model_comparison.png')
        
        # 5. Confusion matrices
        for metrics in models_metrics:
            name = metrics['model_name'].lower().replace(' ', '_')
            plot_confusion_matrix(metrics['confusion_matrix'], 
                                 metrics['model_name'],
                                 save_path=f'{output_dir}cm_{name}.png')
    
    print(f"All visualizations saved to {output_dir}")


# Example usage
if __name__ == "__main__":
    print("Visualization module loaded!")
    print("Available functions:")
    print("  - plot_class_distribution()")
    print("  - plot_most_common_words()")
    print("  - plot_word_comparison()")
    print("  - plot_wordcloud()")
    print("  - plot_confusion_matrix()")
    print("  - plot_model_comparison()")
    print("  - plot_roc_curves()")
    print("  - plot_text_length_distribution()")
    print("  - create_all_visualizations()")
