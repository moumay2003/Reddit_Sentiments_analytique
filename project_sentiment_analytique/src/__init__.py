# Package initialization
"""
NVIDIA (NVDA) Sentiment Analysis Package

This package provides tools for:
- Data collection from social media (web scraping)
- Text preprocessing
- Sentiment analysis (VADER + TextBlob)
- Social Influence Index calculation
- Visualization

Author: Data Quality Project Team
Date: December 2025
"""

from .data_collector import NVDADataCollector, TwitterDataCollector
from .web_scraper import NVDAWebScraper, StockTwitsScraper, RedditScraper, scrape_nvda_data
from .preprocessor import TextPreprocessor, DataQualityChecker
from .sentiment_analyzer import SentimentAnalyzer, TemporalSentimentAnalyzer
from .social_influence_index import SocialInfluenceIndex, SIIAnalytics
from .visualizer import SentimentVisualizer

__version__ = "1.0.0"
__author__ = "Data Quality Project Team"

__all__ = [
    'NVDADataCollector',
    'TwitterDataCollector',
    'NVDAWebScraper',
    'StockTwitsScraper',
    'RedditScraper',
    'scrape_nvda_data',
    'TextPreprocessor',
    'DataQualityChecker',
    'SentimentAnalyzer',
    'TemporalSentimentAnalyzer',
    'SocialInfluenceIndex',
    'SIIAnalytics',
    'SentimentVisualizer'
]
