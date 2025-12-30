"""
Text Preprocessing Module for NVIDIA Sentiment Analysis

This module implements a comprehensive text preprocessing pipeline
specifically designed for social media financial discussions.

Preprocessing Steps:
1. Lowercasing
2. URL Removal
3. Emoji Removal
4. Special Character Removal
5. Stopwords Removal
6. Tokenization
7. NVIDIA Relevance Filtering

Author: Data Quality Project Team
Date: December 2025
"""

import re
import string
import pandas as pd
import numpy as np
from typing import List, Optional, Set
from collections import Counter
import os
import sys

# NLP Libraries
import nltk
from nltk.tokenize import word_tokenize, TweetTokenizer
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer, PorterStemmer

# Download required NLTK data
def download_nltk_resources():
    """Download required NLTK resources."""
    resources = ['punkt', 'stopwords', 'wordnet', 'averaged_perceptron_tagger']
    for resource in resources:
        try:
            nltk.data.find(f'tokenizers/{resource}' if resource == 'punkt' else f'corpora/{resource}')
        except LookupError:
            print(f"Downloading {resource}...")
            nltk.download(resource, quiet=True)

# Try to download resources
try:
    download_nltk_resources()
except:
    pass


class TextPreprocessor:
    """
    Comprehensive text preprocessing pipeline for social media financial text.
    
    This preprocessor is optimized for:
    - Social media language (hashtags, mentions, emojis)
    - Financial terminology
    - Stock ticker symbols
    
    Attributes:
        stopwords_set: Set of stopwords to remove
        nvidia_keywords: Keywords to identify NVIDIA-related posts
        lemmatizer: WordNet lemmatizer instance
        tweet_tokenizer: Tokenizer optimized for tweets
    """
    
    def __init__(self, 
                 remove_stopwords: bool = True,
                 remove_urls: bool = True,
                 remove_emojis: bool = True,
                 remove_numbers: bool = False,
                 preserve_tickers: bool = True,
                 min_token_length: int = 2,
                 custom_stopwords: List[str] = None):
        """
        Initialize the preprocessor with configuration options.
        
        Args:
            remove_stopwords: Whether to remove stopwords
            remove_urls: Whether to remove URLs
            remove_emojis: Whether to remove emojis
            remove_numbers: Whether to remove numbers
            preserve_tickers: Whether to preserve stock tickers ($NVDA)
            min_token_length: Minimum token length to keep
            custom_stopwords: Additional stopwords to remove
        """
        self.remove_stopwords = remove_stopwords
        self.remove_urls = remove_urls
        self.remove_emojis = remove_emojis
        self.remove_numbers = remove_numbers
        self.preserve_tickers = preserve_tickers
        self.min_token_length = min_token_length
        
        # Initialize NLTK components
        self.lemmatizer = WordNetLemmatizer()
        self.stemmer = PorterStemmer()
        self.tweet_tokenizer = TweetTokenizer(preserve_case=False, reduce_len=True)
        
        # Build stopwords set
        self.stopwords_set = self._build_stopwords(custom_stopwords)
        
        # NVIDIA-related keywords for filtering
        self.nvidia_keywords = self._build_nvidia_keywords()
        
        # Compile regex patterns for efficiency
        self._compile_patterns()
        
        print("✅ TextPreprocessor initialized")
        
    def _build_stopwords(self, custom_stopwords: List[str] = None) -> Set[str]:
        """Build comprehensive stopwords set."""
        # Start with NLTK stopwords
        try:
            stop_words = set(stopwords.words('english'))
        except LookupError:
            nltk.download('stopwords', quiet=True)
            stop_words = set(stopwords.words('english'))
            
        # Add financial-specific stopwords
        financial_stopwords = {
            'stock', 'stocks', 'share', 'shares', 'market', 'markets',
            'trading', 'trade', 'trades', 'trader', 'traders',
            'investor', 'investors', 'investing', 'investment',
            'buy', 'buying', 'sell', 'selling', 'hold', 'holding',
            'price', 'prices', 'dollar', 'dollars', 'money',
            'today', 'tomorrow', 'yesterday', 'week', 'month', 'year',
            'think', 'know', 'like', 'just', 'want', 'going', 'got',
            'get', 'getting', 'would', 'could', 'should', 'make', 'making'
        }
        
        # Add social media-specific stopwords
        social_media_stopwords = {
            'http', 'https', 'www', 'com', 'lol', 'lmao', 'omg',
            'gonna', 'wanna', 'gotta', 'idk', 'tbh', 'imo', 'imho',
            'btw', 'thx', 'pls', 'plz', 'ur', 'u', 'r', 'im'
        }
        
        stop_words.update(financial_stopwords)
        stop_words.update(social_media_stopwords)
        
        # Add custom stopwords
        if custom_stopwords:
            stop_words.update([w.lower() for w in custom_stopwords])
            
        return stop_words
    
    def _build_nvidia_keywords(self) -> Set[str]:
        """Build set of NVIDIA-related keywords."""
        return {
            # Company and stock
            'nvidia', 'nvda', '$nvda', '#nvda', '#nvidia',
            # Products
            'geforce', 'rtx', 'gtx', 'quadro', 'tesla', 'dgx',
            'h100', 'a100', 'v100', 'h200',
            # Technologies
            'cuda', 'tensorrt', 'dlss', 'ray tracing', 'raytracing',
            # People
            'jensen', 'huang', 'jensen huang',
            # Related terms
            'gpu', 'gpus', 'graphics card', 'graphics cards',
            # AI/ML related
            'ai chip', 'ai chips', 'datacenter', 'data center'
        }
        
    def _compile_patterns(self):
        """Compile regex patterns for efficient preprocessing."""
        # URL pattern
        self.url_pattern = re.compile(
            r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+|'
            r'www\.(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        )
        
        # Emoji pattern (covers most Unicode emoji ranges)
        self.emoji_pattern = re.compile(
            "["
            "\U0001F600-\U0001F64F"  # emoticons
            "\U0001F300-\U0001F5FF"  # symbols & pictographs
            "\U0001F680-\U0001F6FF"  # transport & map symbols
            "\U0001F700-\U0001F77F"  # alchemical symbols
            "\U0001F780-\U0001F7FF"  # Geometric Shapes
            "\U0001F800-\U0001F8FF"  # Supplemental Arrows-C
            "\U0001F900-\U0001F9FF"  # Supplemental Symbols and Pictographs
            "\U0001FA00-\U0001FA6F"  # Chess Symbols
            "\U0001FA70-\U0001FAFF"  # Symbols and Pictographs Extended-A
            "\U00002702-\U000027B0"  # Dingbats
            "\U000024C2-\U0001F251"
            "]+",
            flags=re.UNICODE
        )
        
        # Mention pattern (@username)
        self.mention_pattern = re.compile(r'@[\w]+')
        
        # Hashtag pattern (#hashtag)
        self.hashtag_pattern = re.compile(r'#[\w]+')
        
        # Stock ticker pattern ($NVDA)
        self.ticker_pattern = re.compile(r'\$[A-Za-z]{1,5}')
        
        # Number pattern
        self.number_pattern = re.compile(r'\b\d+(?:\.\d+)?(?:%|k|m|b)?\b', re.IGNORECASE)
        
        # Multiple spaces
        self.space_pattern = re.compile(r'\s+')
        
        # Special characters (but preserve some)
        self.special_char_pattern = re.compile(r'[^\w\s$#@]')
        
        # Repeated characters (e.g., "gooood" -> "good")
        self.repeated_chars_pattern = re.compile(r'(.)\1{2,}')
        
    def preprocess_text(self, text: str, 
                        return_tokens: bool = False,
                        lemmatize: bool = False) -> str:
        """
        Apply full preprocessing pipeline to a single text.
        
        Pipeline Order:
        1. Lowercase
        2. Extract and preserve tickers (optional)
        3. Remove URLs
        4. Remove emojis
        5. Remove mentions
        6. Remove special characters
        7. Normalize repeated characters
        8. Tokenize
        9. Remove stopwords
        10. Lemmatize (optional)
        11. Filter by token length
        12. Reconstruct text
        
        Args:
            text: Input text string
            return_tokens: If True, return list of tokens instead of string
            lemmatize: If True, apply lemmatization
            
        Returns:
            Preprocessed text string or list of tokens
        """
        if not isinstance(text, str) or not text.strip():
            return [] if return_tokens else ""
            
        original_text = text
        
        # Step 1: Lowercase
        text = text.lower()
        
        # Step 2: Extract tickers if preserving them
        tickers = []
        if self.preserve_tickers:
            tickers = self.ticker_pattern.findall(text)
            
        # Step 3: Remove URLs
        if self.remove_urls:
            text = self.url_pattern.sub(' ', text)
            
        # Step 4: Remove emojis
        if self.remove_emojis:
            text = self.emoji_pattern.sub(' ', text)
            
        # Step 5: Remove @mentions
        text = self.mention_pattern.sub(' ', text)
        
        # Step 6: Handle hashtags (remove # but keep word)
        text = re.sub(r'#(\w+)', r'\1', text)
        
        # Step 7: Handle stock tickers (remove $ but keep ticker)
        text = re.sub(r'\$(\w+)', r'\1', text)
        
        # Step 8: Remove numbers (optional)
        if self.remove_numbers:
            text = self.number_pattern.sub(' ', text)
            
        # Step 9: Remove special characters
        text = self.special_char_pattern.sub(' ', text)
        
        # Step 10: Normalize repeated characters
        text = self.repeated_chars_pattern.sub(r'\1\1', text)
        
        # Step 11: Normalize whitespace
        text = self.space_pattern.sub(' ', text).strip()
        
        # Step 12: Tokenize
        try:
            tokens = self.tweet_tokenizer.tokenize(text)
        except:
            tokens = text.split()
            
        # Step 13: Remove stopwords
        if self.remove_stopwords:
            tokens = [t for t in tokens if t not in self.stopwords_set]
            
        # Step 14: Lemmatize (optional)
        if lemmatize:
            tokens = [self.lemmatizer.lemmatize(t) for t in tokens]
            
        # Step 15: Filter by token length
        tokens = [t for t in tokens if len(t) >= self.min_token_length]
        
        # Add back preserved tickers
        if self.preserve_tickers and tickers:
            tokens.extend([t.lower().replace('$', '') for t in tickers])
            
        if return_tokens:
            return tokens
        else:
            return ' '.join(tokens)
            
    def preprocess_dataframe(self, 
                             df: pd.DataFrame, 
                             text_column: str = 'text',
                             output_column: str = 'processed_text',
                             add_token_column: bool = True,
                             show_progress: bool = True) -> pd.DataFrame:
        """
        Apply preprocessing to entire DataFrame.
        
        Args:
            df: Input DataFrame
            text_column: Name of column containing text
            output_column: Name of column for processed text
            add_token_column: Whether to add column with tokens
            show_progress: Whether to show progress bar
            
        Returns:
            DataFrame with added preprocessed columns
        """
        df = df.copy()
        
        print(f"🔄 Preprocessing {len(df)} texts...")
        
        # Apply preprocessing
        if show_progress:
            try:
                from tqdm import tqdm
                tqdm.pandas(desc="Preprocessing")
                df[output_column] = df[text_column].progress_apply(self.preprocess_text)
                if add_token_column:
                    df['tokens'] = df[text_column].progress_apply(
                        lambda x: self.preprocess_text(x, return_tokens=True)
                    )
            except ImportError:
                df[output_column] = df[text_column].apply(self.preprocess_text)
                if add_token_column:
                    df['tokens'] = df[text_column].apply(
                        lambda x: self.preprocess_text(x, return_tokens=True)
                    )
        else:
            df[output_column] = df[text_column].apply(self.preprocess_text)
            if add_token_column:
                df['tokens'] = df[text_column].apply(
                    lambda x: self.preprocess_text(x, return_tokens=True)
                )
                
        # Add token count column
        df['token_count'] = df['tokens'].apply(len) if 'tokens' in df.columns else df[output_column].apply(lambda x: len(x.split()))
        
        print(f"✅ Preprocessing complete!")
        print(f"   Average tokens per text: {df['token_count'].mean():.1f}")
        
        return df
    
    def filter_nvidia_relevant(self, 
                               df: pd.DataFrame, 
                               text_column: str = 'text',
                               strict: bool = False) -> pd.DataFrame:
        """
        Filter DataFrame to keep only NVIDIA-relevant posts.
        
        Args:
            df: Input DataFrame
            text_column: Name of text column
            strict: If True, require multiple NVIDIA keywords
            
        Returns:
            Filtered DataFrame with only NVIDIA-related posts
        """
        print(f"🔍 Filtering for NVIDIA-relevant posts...")
        original_count = len(df)
        
        def is_nvidia_related(text):
            if not isinstance(text, str):
                return False
            text_lower = text.lower()
            
            # Count keyword matches
            matches = sum(1 for kw in self.nvidia_keywords if kw in text_lower)
            
            if strict:
                return matches >= 2
            else:
                return matches >= 1
                
        mask = df[text_column].apply(is_nvidia_related)
        df_filtered = df[mask].copy()
        
        filtered_count = len(df_filtered)
        print(f"✅ Filtered: {original_count} → {filtered_count} posts ({filtered_count/original_count*100:.1f}% retained)")
        
        return df_filtered
    
    def get_word_frequencies(self, df: pd.DataFrame, 
                             token_column: str = 'tokens',
                             top_n: int = 50) -> pd.DataFrame:
        """
        Get word frequency statistics from processed tokens.
        
        Args:
            df: DataFrame with tokens column
            token_column: Name of tokens column
            top_n: Number of top words to return
            
        Returns:
            DataFrame with word frequencies
        """
        # Flatten all tokens
        all_tokens = [token for tokens in df[token_column] for token in tokens]
        
        # Count frequencies
        freq_counter = Counter(all_tokens)
        
        # Create DataFrame
        freq_df = pd.DataFrame(
            freq_counter.most_common(top_n),
            columns=['word', 'frequency']
        )
        
        freq_df['percentage'] = freq_df['frequency'] / len(all_tokens) * 100
        
        return freq_df
    
    def get_preprocessing_stats(self, 
                                df_original: pd.DataFrame,
                                df_processed: pd.DataFrame,
                                original_text_col: str = 'text',
                                processed_text_col: str = 'processed_text') -> dict:
        """
        Calculate statistics about preprocessing effects.
        
        Args:
            df_original: Original DataFrame
            df_processed: Processed DataFrame
            original_text_col: Column name for original text
            processed_text_col: Column name for processed text
            
        Returns:
            Dictionary with preprocessing statistics
        """
        stats = {
            'original_texts': len(df_original),
            'processed_texts': len(df_processed),
            'avg_original_length': df_original[original_text_col].str.len().mean(),
            'avg_processed_length': df_processed[processed_text_col].str.len().mean(),
            'avg_original_words': df_original[original_text_col].str.split().str.len().mean(),
            'avg_processed_tokens': df_processed['token_count'].mean() if 'token_count' in df_processed.columns else None,
            'text_reduction_pct': (1 - df_processed[processed_text_col].str.len().mean() / 
                                   df_original[original_text_col].str.len().mean()) * 100,
            'empty_after_processing': (df_processed[processed_text_col].str.len() == 0).sum()
        }
        
        return stats


class DataQualityChecker:
    """
    Data quality checks for preprocessed social media data.
    
    Ensures data meets quality standards before sentiment analysis.
    """
    
    def __init__(self, min_text_length: int = 10, max_text_length: int = 5000):
        """
        Initialize quality checker.
        
        Args:
            min_text_length: Minimum acceptable text length
            max_text_length: Maximum acceptable text length
        """
        self.min_text_length = min_text_length
        self.max_text_length = max_text_length
        
    def check_quality(self, df: pd.DataFrame, text_column: str = 'processed_text') -> dict:
        """
        Run quality checks on preprocessed data.
        
        Args:
            df: DataFrame to check
            text_column: Name of text column
            
        Returns:
            Dictionary with quality check results
        """
        results = {
            'total_rows': len(df),
            'null_texts': df[text_column].isnull().sum(),
            'empty_texts': (df[text_column].str.len() == 0).sum(),
            'too_short': (df[text_column].str.len() < self.min_text_length).sum(),
            'too_long': (df[text_column].str.len() > self.max_text_length).sum(),
            'duplicate_texts': df[text_column].duplicated().sum(),
        }
        
        results['quality_score'] = (
            (results['total_rows'] - results['null_texts'] - results['empty_texts'] 
             - results['too_short'] - results['duplicate_texts']) / results['total_rows'] * 100
        )
        
        return results
    
    def clean_data(self, df: pd.DataFrame, text_column: str = 'processed_text') -> pd.DataFrame:
        """
        Remove low-quality entries from DataFrame.
        
        Args:
            df: DataFrame to clean
            text_column: Name of text column
            
        Returns:
            Cleaned DataFrame
        """
        original_count = len(df)
        df = df.copy()
        
        # Remove nulls
        df = df.dropna(subset=[text_column])
        
        # Remove empty texts
        df = df[df[text_column].str.len() > 0]
        
        # Remove too short texts
        df = df[df[text_column].str.len() >= self.min_text_length]
        
        # Remove too long texts
        df = df[df[text_column].str.len() <= self.max_text_length]
        
        # Remove duplicates
        df = df.drop_duplicates(subset=[text_column])
        
        print(f"🧹 Data cleaning: {original_count} → {len(df)} rows ({len(df)/original_count*100:.1f}% retained)")
        
        return df.reset_index(drop=True)


if __name__ == "__main__":
    # Demo usage
    sample_texts = [
        "NVDA is going to the moon! 🚀🚀🚀 https://t.co/xyz123 @WSBmod $NVDA",
        "I think nvidia stock is overvalued... selling my position today 😢",
        "What do you guys think about NVIDIA earnings? #NVDA #stocks",
        "This is not about nvidia at all, random post here",
        "Jensen Huang is a genius! CUDA dominance continues! 💎🙌 HODL!!!"
    ]
    
    # Create preprocessor
    preprocessor = TextPreprocessor()
    
    # Process each text
    print("\n📝 Preprocessing Examples:\n")
    for text in sample_texts:
        processed = preprocessor.preprocess_text(text)
        tokens = preprocessor.preprocess_text(text, return_tokens=True)
        print(f"Original: {text[:60]}...")
        print(f"Processed: {processed}")
        print(f"Tokens: {tokens}")
        print("-" * 50)
