"""
Sentiment Analysis Module for NVIDIA Stock Analysis

This module implements sentiment analysis using multiple approaches:
1. VADER (Valence Aware Dictionary and sEntiment Reasoner) - Optimized for social media
2. TextBlob - Simple polarity and subjectivity analysis
3. Ensemble/Fusion methods for robust sentiment scoring

Author: Data Quality Project Team
Date: December 2025
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, List, Optional
import os
import sys

# Sentiment Analysis Libraries
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob

# Download NLTK data if needed
import nltk
try:
    nltk.data.find('sentiment/vader_lexicon.zip')
except LookupError:
    nltk.download('vader_lexicon', quiet=True)


class SentimentAnalyzer:
    """
    Multi-method sentiment analyzer combining VADER and TextBlob.
    
    This analyzer is specifically designed for financial social media text,
    providing multiple sentiment scores and aggregation strategies.
    
    Attributes:
        vader: VADER sentiment analyzer instance
        positive_threshold: Threshold for positive classification
        negative_threshold: Threshold for negative classification
        vader_weight: Weight for VADER in fusion (default: 0.6)
        textblob_weight: Weight for TextBlob in fusion (default: 0.4)
    """
    
    def __init__(self, 
                 positive_threshold: float = 0.05,
                 negative_threshold: float = -0.05,
                 vader_weight: float = 0.6,
                 textblob_weight: float = 0.4):
        """
        Initialize the sentiment analyzer.
        
        Args:
            positive_threshold: Threshold above which sentiment is positive
            negative_threshold: Threshold below which sentiment is negative
            vader_weight: Weight for VADER score in fusion (should sum to 1 with textblob_weight)
            textblob_weight: Weight for TextBlob score in fusion
        """
        # Initialize VADER
        self.vader = SentimentIntensityAnalyzer()
        
        # Add financial/stock market specific terms to VADER lexicon
        self._enhance_vader_lexicon()
        
        # Set thresholds
        self.positive_threshold = positive_threshold
        self.negative_threshold = negative_threshold
        
        # Set fusion weights (should sum to 1)
        self.vader_weight = vader_weight
        self.textblob_weight = textblob_weight
        
        print("✅ SentimentAnalyzer initialized")
        print(f"   VADER weight: {vader_weight}, TextBlob weight: {textblob_weight}")
        
    def _enhance_vader_lexicon(self):
        """
        Enhance VADER lexicon with financial/stock market terms.
        
        This improves sentiment detection for financial discussions.
        """
        # Positive financial terms
        positive_terms = {
            'bull': 2.0, 'bullish': 3.0, 'moon': 2.5, 'mooning': 3.0,
            'rocket': 2.0, 'rockets': 2.0, 'rocketship': 2.5,
            'tendies': 2.0, 'gains': 2.0, 'gain': 1.5,
            'calls': 1.0, 'yolo': 1.5, 'diamond': 2.0, 'diamonds': 2.0,
            'hodl': 1.5, 'hold': 0.5, 'long': 1.0,
            'squeeze': 2.0, 'squeezing': 2.0,
            'breakout': 2.0, 'rally': 2.0, 'rallying': 2.0,
            'undervalued': 2.0, 'dip': 1.0, 'buying': 1.0,
            'upgrade': 2.0, 'upgraded': 2.0, 'beat': 2.0, 'beats': 2.0,
            'exceeds': 2.0, 'exceeded': 2.0, 'crushing': 2.0,
            'dominance': 2.0, 'dominant': 2.0, 'moat': 2.0,
            'genius': 2.5, 'revolution': 2.0, 'revolutionary': 2.5
        }
        
        # Negative financial terms
        negative_terms = {
            'bear': -2.0, 'bearish': -3.0, 'crash': -3.0, 'crashing': -3.0,
            'dump': -2.5, 'dumping': -2.5, 'dumps': -2.5,
            'puts': -1.0, 'short': -1.5, 'shorting': -2.0,
            'bagholder': -2.5, 'bagholding': -2.5, 'bags': -1.5,
            'overvalued': -2.0, 'bubble': -2.5, 'bubbles': -2.5,
            'downgrade': -2.0, 'downgraded': -2.0,
            'miss': -2.0, 'missed': -2.0, 'misses': -2.0,
            'selloff': -2.5, 'selling': -1.0, 'sold': -1.0,
            'tank': -2.5, 'tanking': -2.5, 'tanks': -2.5,
            'rip': -2.0, 'dead': -2.5, 'dying': -2.5,
            'scam': -3.0, 'fraud': -3.0, 'ponzi': -3.0,
            'fud': -1.5, 'fear': -2.0, 'panic': -2.5,
            'correction': -1.5, 'decline': -2.0, 'declining': -2.0
        }
        
        # Update VADER lexicon
        self.vader.lexicon.update(positive_terms)
        self.vader.lexicon.update(negative_terms)
        
    def analyze_vader(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment using VADER.
        
        VADER is specifically attuned to social media sentiment,
        handling emojis, slang, and informal language well.
        
        Args:
            text: Input text to analyze
            
        Returns:
            Dictionary with 'neg', 'neu', 'pos', 'compound' scores
        """
        if not isinstance(text, str) or not text.strip():
            return {'neg': 0.0, 'neu': 1.0, 'pos': 0.0, 'compound': 0.0}
            
        scores = self.vader.polarity_scores(text)
        return scores
    
    def analyze_textblob(self, text: str) -> Dict[str, float]:
        """
        Analyze sentiment using TextBlob.
        
        TextBlob provides:
        - Polarity: [-1.0, 1.0] (negative to positive)
        - Subjectivity: [0.0, 1.0] (objective to subjective)
        
        Args:
            text: Input text to analyze
            
        Returns:
            Dictionary with 'polarity' and 'subjectivity' scores
        """
        if not isinstance(text, str) or not text.strip():
            return {'polarity': 0.0, 'subjectivity': 0.0}
            
        blob = TextBlob(text)
        return {
            'polarity': blob.sentiment.polarity,
            'subjectivity': blob.sentiment.subjectivity
        }
    
    def analyze_sentiment(self, text: str) -> Dict[str, float]:
        """
        Perform comprehensive sentiment analysis using both methods.
        
        Combines VADER and TextBlob scores with weighted fusion.
        
        Args:
            text: Input text to analyze
            
        Returns:
            Dictionary with all sentiment scores and final aggregated score
        """
        # Get individual scores
        vader_scores = self.analyze_vader(text)
        textblob_scores = self.analyze_textblob(text)
        
        # Calculate fused sentiment score
        fused_score = self._fuse_scores(
            vader_scores['compound'],
            textblob_scores['polarity']
        )
        
        # Determine sentiment label using majority voting
        sentiment_label = self._majority_voting(
            vader_scores['compound'],
            textblob_scores['polarity']
        )
        
        return {
            # VADER scores
            'vader_neg': vader_scores['neg'],
            'vader_neu': vader_scores['neu'],
            'vader_pos': vader_scores['pos'],
            'vader_compound': vader_scores['compound'],
            
            # TextBlob scores
            'textblob_polarity': textblob_scores['polarity'],
            'textblob_subjectivity': textblob_scores['subjectivity'],
            
            # Aggregated scores
            'fused_sentiment': fused_score,
            'sentiment_label': sentiment_label
        }
    
    def _fuse_scores(self, vader_compound: float, textblob_polarity: float) -> float:
        """
        Fuse VADER and TextBlob scores using weighted average.
        
        Formula: Final_Sentiment = (VADER_weight * VADER_compound + TextBlob_weight * TextBlob_polarity)
        
        Args:
            vader_compound: VADER compound score [-1, 1]
            textblob_polarity: TextBlob polarity score [-1, 1]
            
        Returns:
            Fused sentiment score [-1, 1]
        """
        fused = (self.vader_weight * vader_compound + 
                 self.textblob_weight * textblob_polarity)
        
        # Clip to [-1, 1] range
        return np.clip(fused, -1.0, 1.0)
    
    def _majority_voting(self, vader_compound: float, textblob_polarity: float) -> str:
        """
        Determine sentiment label using majority voting.
        
        Rules:
        - Positive if both scores > positive_threshold
        - Negative if both scores < negative_threshold
        - Neutral otherwise
        
        Args:
            vader_compound: VADER compound score
            textblob_polarity: TextBlob polarity score
            
        Returns:
            Sentiment label: 'positive', 'negative', or 'neutral'
        """
        vader_sentiment = self._classify_score(vader_compound)
        textblob_sentiment = self._classify_score(textblob_polarity)
        
        # Majority voting
        if vader_sentiment == textblob_sentiment:
            return vader_sentiment
        else:
            # If disagreement, use the fused score
            fused = self._fuse_scores(vader_compound, textblob_polarity)
            return self._classify_score(fused)
    
    def _classify_score(self, score: float) -> str:
        """
        Classify a sentiment score into a label.
        
        Args:
            score: Sentiment score [-1, 1]
            
        Returns:
            'positive', 'negative', or 'neutral'
        """
        if score > self.positive_threshold:
            return 'positive'
        elif score < self.negative_threshold:
            return 'negative'
        else:
            return 'neutral'
    
    def analyze_dataframe(self, 
                          df: pd.DataFrame,
                          text_column: str = 'processed_text',
                          show_progress: bool = True) -> pd.DataFrame:
        """
        Apply sentiment analysis to entire DataFrame.
        
        Args:
            df: Input DataFrame with text column
            text_column: Name of column containing text to analyze
            show_progress: Whether to display progress bar
            
        Returns:
            DataFrame with added sentiment columns
        """
        df = df.copy()
        
        print(f"🎭 Analyzing sentiment for {len(df)} texts...")
        
        # Apply analysis
        if show_progress:
            try:
                from tqdm import tqdm
                tqdm.pandas(desc="Sentiment Analysis")
                sentiment_results = df[text_column].progress_apply(self.analyze_sentiment)
            except ImportError:
                sentiment_results = df[text_column].apply(self.analyze_sentiment)
        else:
            sentiment_results = df[text_column].apply(self.analyze_sentiment)
        
        # Convert results to DataFrame columns
        sentiment_df = pd.DataFrame(sentiment_results.tolist())
        
        # Combine with original DataFrame
        for col in sentiment_df.columns:
            df[col] = sentiment_df[col]
            
        # Add sentiment strength (absolute value of fused score)
        df['sentiment_strength'] = df['fused_sentiment'].abs()
        
        print(f"✅ Sentiment analysis complete!")
        self._print_sentiment_summary(df)
        
        return df
    
    def _print_sentiment_summary(self, df: pd.DataFrame):
        """Print summary of sentiment analysis results."""
        if 'sentiment_label' not in df.columns:
            return
            
        label_counts = df['sentiment_label'].value_counts()
        total = len(df)
        
        print(f"\n📊 Sentiment Distribution:")
        for label, count in label_counts.items():
            pct = count / total * 100
            emoji = '😊' if label == 'positive' else ('😞' if label == 'negative' else '😐')
            print(f"   {emoji} {label.capitalize()}: {count} ({pct:.1f}%)")
            
        print(f"\n📈 Score Statistics:")
        print(f"   VADER Compound: mean={df['vader_compound'].mean():.3f}, std={df['vader_compound'].std():.3f}")
        print(f"   TextBlob Polarity: mean={df['textblob_polarity'].mean():.3f}, std={df['textblob_polarity'].std():.3f}")
        print(f"   Fused Sentiment: mean={df['fused_sentiment'].mean():.3f}, std={df['fused_sentiment'].std():.3f}")
    
    def get_sentiment_agreement(self, df: pd.DataFrame) -> Dict:
        """
        Calculate agreement between VADER and TextBlob.
        
        Args:
            df: DataFrame with sentiment scores
            
        Returns:
            Dictionary with agreement statistics
        """
        # Classify each method's scores
        vader_labels = df['vader_compound'].apply(self._classify_score)
        textblob_labels = df['textblob_polarity'].apply(self._classify_score)
        
        # Calculate agreement
        agreement = (vader_labels == textblob_labels).mean()
        
        # Calculate correlation
        correlation = df['vader_compound'].corr(df['textblob_polarity'])
        
        return {
            'agreement_rate': agreement,
            'pearson_correlation': correlation,
            'vader_positive_rate': (vader_labels == 'positive').mean(),
            'vader_negative_rate': (vader_labels == 'negative').mean(),
            'textblob_positive_rate': (textblob_labels == 'positive').mean(),
            'textblob_negative_rate': (textblob_labels == 'negative').mean()
        }


class TemporalSentimentAnalyzer:
    """
    Analyzes sentiment patterns over time.
    
    Provides temporal aggregations and trend analysis.
    """
    
    def __init__(self):
        """Initialize temporal analyzer."""
        pass
        
    def aggregate_daily(self, 
                        df: pd.DataFrame,
                        date_column: str = 'created_utc',
                        sentiment_column: str = 'fused_sentiment') -> pd.DataFrame:
        """
        Aggregate sentiment by day.
        
        Args:
            df: DataFrame with sentiment and date columns
            date_column: Name of datetime column
            sentiment_column: Name of sentiment column
            
        Returns:
            DataFrame with daily aggregated sentiment
        """
        df = df.copy()
        df['date'] = pd.to_datetime(df[date_column]).dt.date
        
        daily_sentiment = df.groupby('date').agg({
            sentiment_column: ['mean', 'std', 'count'],
            'vader_compound': 'mean',
            'textblob_polarity': 'mean',
            'sentiment_label': lambda x: x.value_counts().to_dict()
        }).reset_index()
        
        # Flatten column names
        daily_sentiment.columns = [
            'date', 'sentiment_mean', 'sentiment_std', 'post_count',
            'vader_mean', 'textblob_mean', 'label_distribution'
        ]
        
        # Calculate sentiment momentum (7-day rolling change)
        daily_sentiment['sentiment_momentum'] = (
            daily_sentiment['sentiment_mean'].diff(periods=7) / 7
        )
        
        return daily_sentiment
    
    def calculate_trends(self, daily_df: pd.DataFrame) -> Dict:
        """
        Calculate sentiment trends.
        
        Args:
            daily_df: DataFrame with daily sentiment
            
        Returns:
            Dictionary with trend statistics
        """
        from scipy import stats
        
        # Linear regression for trend
        x = np.arange(len(daily_df))
        y = daily_df['sentiment_mean'].values
        
        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
        
        return {
            'trend_slope': slope,
            'trend_r_squared': r_value ** 2,
            'trend_p_value': p_value,
            'trend_direction': 'positive' if slope > 0 else 'negative',
            'avg_sentiment': daily_df['sentiment_mean'].mean(),
            'sentiment_volatility': daily_df['sentiment_mean'].std(),
            'max_sentiment': daily_df['sentiment_mean'].max(),
            'min_sentiment': daily_df['sentiment_mean'].min()
        }


if __name__ == "__main__":
    # Demo usage
    sample_texts = [
        "NVDA is absolutely crushing it! To the moon! 🚀",
        "Nvidia is overvalued, this bubble will pop soon.",
        "What do you think about NVDA earnings? Not sure which way it'll go.",
        "Jensen Huang is a genius! CUDA dominance continues!",
        "Sold all my NVDA, can't handle this volatility anymore 😢"
    ]
    
    # Initialize analyzer
    analyzer = SentimentAnalyzer()
    
    # Analyze each text
    print("\n🎭 Sentiment Analysis Examples:\n")
    for text in sample_texts:
        result = analyzer.analyze_sentiment(text)
        print(f"Text: {text[:50]}...")
        print(f"  VADER: {result['vader_compound']:.3f}")
        print(f"  TextBlob: {result['textblob_polarity']:.3f}")
        print(f"  Fused: {result['fused_sentiment']:.3f}")
        print(f"  Label: {result['sentiment_label']}")
        print("-" * 50)
