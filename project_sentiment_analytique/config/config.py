"""
Configuration settings for NVIDIA Sentiment Analysis Project
"""
import os
from datetime import datetime, timedelta

# =============================================================================
# PROJECT PATHS
# =============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')
FEATURES_DIR = os.path.join(DATA_DIR, 'features')
VISUALIZATIONS_DIR = os.path.join(BASE_DIR, 'visualizations')

# Create directories if they don't exist
for dir_path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, FEATURES_DIR, VISUALIZATIONS_DIR]:
    os.makedirs(dir_path, exist_ok=True)

# =============================================================================
# DATA COLLECTION SETTINGS
# =============================================================================
# Target keywords for NVIDIA
NVIDIA_KEYWORDS = [
    'nvidia', 'nvda', '$nvda', '#nvda', '#nvidia',
    'geforce', 'rtx', 'cuda', 'jensen huang',
    'nvidia stock', 'nvda stock', 'nvidia earnings'
]

# Social media sources (equivalent to subreddits)
TARGET_SOURCES = {
    'twitter_hashtags': ['#NVDA', '#NVIDIA', '$NVDA', '#NvidiaStock'],
    'stocktwits': ['NVDA'],
    'communities': ['wallstreetbets', 'stocks', 'investing', 'nvda_investors']
}

# Date range for data collection
END_DATE = datetime.now()
START_DATE = END_DATE - timedelta(days=30)  # Last 30 days

# =============================================================================
# PREPROCESSING SETTINGS
# =============================================================================
# Minimum text length after preprocessing
MIN_TEXT_LENGTH = 10

# Maximum text length
MAX_TEXT_LENGTH = 5000

# Languages to include
ACCEPTED_LANGUAGES = ['en']

# Additional stopwords specific to financial discussions
FINANCIAL_STOPWORDS = [
    'stock', 'stocks', 'market', 'markets', 'share', 'shares',
    'trading', 'trader', 'traders', 'invest', 'investor', 'investors',
    'buy', 'sell', 'hold', 'price', 'prices'
]

# =============================================================================
# SENTIMENT ANALYSIS SETTINGS
# =============================================================================
# Sentiment thresholds
POSITIVE_THRESHOLD = 0.05
NEGATIVE_THRESHOLD = -0.05

# Weights for sentiment fusion
VADER_WEIGHT = 0.6  # VADER is better for social media
TEXTBLOB_WEIGHT = 0.4

# =============================================================================
# SOCIAL INFLUENCE INDEX SETTINGS
# =============================================================================
# Weights for SII components
SII_CONFIG = {
    'sentiment_weight': 1.0,
    'engagement_weight': 0.3,
    'karma_weight': 0.2,
    'recency_weight': 0.1
}

# Logarithm base for normalization
LOG_BASE = 10

# =============================================================================
# SPARK SETTINGS
# =============================================================================
SPARK_CONFIG = {
    'app_name': 'NVDA_Sentiment_Analysis',
    'master': 'local[*]',
    'executor_memory': '4g',
    'driver_memory': '2g'
}

# =============================================================================
# VISUALIZATION SETTINGS
# =============================================================================
VIZ_CONFIG = {
    'figure_size': (12, 8),
    'style': 'seaborn-v0_8-whitegrid',
    'color_palette': {
        'positive': '#2ecc71',
        'negative': '#e74c3c',
        'neutral': '#95a5a6',
        'nvidia': '#76B900'  # NVIDIA green
    },
    'dpi': 150
}
