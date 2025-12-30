"""
Social Influence Index (SII) Module for NVIDIA Sentiment Analysis

This module calculates the Social Influence Index, which represents
the weighted impact of social media posts based on:
1. What is being said (sentiment)
2. Who says it (author influence)
3. How the community reacts (engagement)

This is a KEY CONTRIBUTION of this project, providing a novel way
to quantify the impact of social media discussions on stock sentiment.

Author: Data Quality Project Team
Date: December 2025
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings('ignore')


class SocialInfluenceIndex:
    """
    Calculate Social Influence Index (SII) for social media posts.
    
    The SII combines sentiment analysis with engagement metrics
    to create a weighted measure of post influence.
    
    Mathematical Foundation:
    ========================
    
    Basic Formula:
        SII = Sentiment_Score × log(1 + Score + Author_Karma)
    
    Extended Formula (with all components):
        SII = Sentiment_Score × W_eng × log(1 + Score) × W_karma × log(1 + Author_Karma) × Recency_Factor
    
    Why Logarithm?
    - Reduces impact of extreme values (viral posts don't dominate)
    - Provides diminishing returns for very high engagement
    - Creates more normally distributed influence scores
    
    Why Weight by Sentiment?
    - Influential posts with strong sentiment have more market impact
    - Neutral posts, regardless of engagement, have less effect on stock perception
    
    Attributes:
        engagement_weight: Weight for engagement component
        karma_weight: Weight for author karma component
        recency_weight: Weight for time decay factor
        log_base: Base for logarithm (default: natural log)
    """
    
    def __init__(self,
                 engagement_weight: float = 1.0,
                 karma_weight: float = 0.5,
                 recency_weight: float = 0.2,
                 log_base: str = 'natural',
                 use_recency: bool = True):
        """
        Initialize the Social Influence Index calculator.
        
        Args:
            engagement_weight: Weight for post engagement (score + comments)
            karma_weight: Weight for author influence (karma)
            recency_weight: Weight for time decay factor
            log_base: 'natural' for ln, '10' for log10
            use_recency: Whether to apply time decay
        """
        self.engagement_weight = engagement_weight
        self.karma_weight = karma_weight
        self.recency_weight = recency_weight
        self.log_base = log_base
        self.use_recency = use_recency
        
        # Choose log function
        if log_base == '10':
            self.log_fn = np.log10
        else:
            self.log_fn = np.log  # Natural log
            
        print("✅ Social Influence Index calculator initialized")
        print(f"   Engagement weight: {engagement_weight}")
        print(f"   Karma weight: {karma_weight}")
        print(f"   Recency weight: {recency_weight}")
        print(f"   Log base: {log_base}")
        
    def calculate_sii_basic(self, 
                            sentiment_score: float,
                            score: float,
                            author_karma: float) -> float:
        """
        Calculate basic Social Influence Index.
        
        Formula: SII = Sentiment_Score × log(1 + Score + Author_Karma)
        
        Args:
            sentiment_score: Sentiment score [-1, 1]
            score: Post engagement score (upvotes - downvotes)
            author_karma: Author's total karma/influence
            
        Returns:
            Social Influence Index value
        """
        # Ensure non-negative values for log
        score = max(0, score)
        author_karma = max(0, author_karma)
        
        # Calculate influence component
        influence = self.log_fn(1 + score + author_karma)
        
        # Calculate SII
        sii = sentiment_score * influence
        
        return sii
    
    def calculate_sii_extended(self,
                               sentiment_score: float,
                               score: float,
                               num_comments: float,
                               author_karma: float,
                               post_date: datetime = None,
                               reference_date: datetime = None) -> Dict[str, float]:
        """
        Calculate extended Social Influence Index with all components.
        
        Extended Formula:
            SII = Sentiment × (W_eng × log(1 + Score + Comments) + W_karma × log(1 + Karma)) × Recency
        
        Args:
            sentiment_score: Sentiment score [-1, 1]
            score: Post engagement score
            num_comments: Number of comments/replies
            author_karma: Author's karma
            post_date: Date of the post (for recency calculation)
            reference_date: Reference date for recency (default: now)
            
        Returns:
            Dictionary with SII and component scores
        """
        # Ensure non-negative values
        score = max(0, score)
        num_comments = max(0, num_comments)
        author_karma = max(0, author_karma)
        
        # 1. Engagement Component
        engagement = self.log_fn(1 + score + num_comments)
        weighted_engagement = self.engagement_weight * engagement
        
        # 2. Author Influence Component
        author_influence = self.log_fn(1 + author_karma)
        weighted_karma = self.karma_weight * author_influence
        
        # 3. Recency Factor (optional)
        if self.use_recency and post_date is not None:
            if reference_date is None:
                reference_date = datetime.now()
            recency = self._calculate_recency(post_date, reference_date)
        else:
            recency = 1.0
            
        # 4. Combined Influence (without sentiment)
        combined_influence = (weighted_engagement + weighted_karma) * recency
        
        # 5. Final SII (sentiment-weighted)
        sii = sentiment_score * combined_influence
        
        # 6. Absolute SII (for ranking regardless of sentiment direction)
        sii_absolute = abs(sentiment_score) * combined_influence
        
        return {
            'sii': sii,
            'sii_absolute': sii_absolute,
            'engagement_component': weighted_engagement,
            'karma_component': weighted_karma,
            'recency_factor': recency,
            'combined_influence': combined_influence
        }
    
    def _calculate_recency(self, 
                           post_date: datetime,
                           reference_date: datetime,
                           half_life_days: float = 7.0) -> float:
        """
        Calculate recency factor using exponential decay.
        
        Formula: Recency = exp(-λ × days_old)
        Where λ = ln(2) / half_life_days
        
        Args:
            post_date: Date of the post
            reference_date: Reference date (usually current date)
            half_life_days: Days until influence is halved
            
        Returns:
            Recency factor [0, 1]
        """
        if not isinstance(post_date, datetime):
            post_date = pd.to_datetime(post_date)
        if not isinstance(reference_date, datetime):
            reference_date = pd.to_datetime(reference_date)
            
        # Calculate age in days
        days_old = (reference_date - post_date).total_seconds() / (24 * 3600)
        days_old = max(0, days_old)  # Ensure non-negative
        
        # Exponential decay
        decay_rate = np.log(2) / half_life_days
        recency = np.exp(-decay_rate * days_old)
        
        # Apply weight
        recency = 1 - self.recency_weight * (1 - recency)
        
        return recency
    
    def calculate_for_dataframe(self,
                                df: pd.DataFrame,
                                sentiment_column: str = 'fused_sentiment',
                                score_column: str = 'score',
                                comments_column: str = 'num_comments',
                                karma_column: str = 'author_karma',
                                date_column: str = 'created_utc',
                                extended: bool = True) -> pd.DataFrame:
        """
        Calculate SII for entire DataFrame.
        
        Args:
            df: Input DataFrame
            sentiment_column: Name of sentiment score column
            score_column: Name of engagement score column
            comments_column: Name of comments count column
            karma_column: Name of author karma column
            date_column: Name of date column
            extended: Whether to use extended formula
            
        Returns:
            DataFrame with SII columns added
        """
        df = df.copy()
        
        print(f"📊 Calculating Social Influence Index for {len(df)} posts...")
        
        # Get reference date (most recent post)
        if date_column in df.columns:
            reference_date = pd.to_datetime(df[date_column]).max()
        else:
            reference_date = datetime.now()
            
        if extended:
            # Calculate extended SII
            sii_results = df.apply(
                lambda row: self.calculate_sii_extended(
                    sentiment_score=row[sentiment_column],
                    score=row.get(score_column, 0),
                    num_comments=row.get(comments_column, 0),
                    author_karma=row.get(karma_column, 1000),
                    post_date=row.get(date_column),
                    reference_date=reference_date
                ),
                axis=1
            )
            
            # Add all components to DataFrame
            sii_df = pd.DataFrame(sii_results.tolist())
            for col in sii_df.columns:
                df[col] = sii_df[col]
        else:
            # Calculate basic SII
            df['sii'] = df.apply(
                lambda row: self.calculate_sii_basic(
                    sentiment_score=row[sentiment_column],
                    score=row.get(score_column, 0),
                    author_karma=row.get(karma_column, 1000)
                ),
                axis=1
            )
            df['sii_absolute'] = df['sii'].abs()
            
        print("✅ SII calculation complete!")
        self._print_sii_summary(df)
        
        return df
    
    def _print_sii_summary(self, df: pd.DataFrame):
        """Print summary of SII results."""
        print(f"\n📈 SII Statistics:")
        print(f"   Mean SII: {df['sii'].mean():.4f}")
        print(f"   Std SII: {df['sii'].std():.4f}")
        print(f"   Max SII: {df['sii'].max():.4f}")
        print(f"   Min SII: {df['sii'].min():.4f}")
        print(f"   Mean Absolute SII: {df['sii_absolute'].mean():.4f}")
        
        # Distribution of SII signs
        positive_sii = (df['sii'] > 0).sum()
        negative_sii = (df['sii'] < 0).sum()
        neutral_sii = (df['sii'] == 0).sum()
        
        print(f"\n   Positive SII: {positive_sii} ({positive_sii/len(df)*100:.1f}%)")
        print(f"   Negative SII: {negative_sii} ({negative_sii/len(df)*100:.1f}%)")
        print(f"   Neutral SII: {neutral_sii} ({neutral_sii/len(df)*100:.1f}%)")
    
    def aggregate_daily_sii(self,
                            df: pd.DataFrame,
                            date_column: str = 'created_utc') -> pd.DataFrame:
        """
        Aggregate SII by day.
        
        Args:
            df: DataFrame with SII column
            date_column: Name of date column
            
        Returns:
            DataFrame with daily aggregated SII
        """
        df = df.copy()
        df['date'] = pd.to_datetime(df[date_column]).dt.date
        
        daily_sii = df.groupby('date').agg({
            'sii': ['sum', 'mean', 'std', 'count'],
            'sii_absolute': ['sum', 'mean'],
            'fused_sentiment': 'mean'
        }).reset_index()
        
        # Flatten column names
        daily_sii.columns = [
            'date', 
            'sii_sum', 'sii_mean', 'sii_std', 'post_count',
            'sii_absolute_sum', 'sii_absolute_mean',
            'avg_sentiment'
        ]
        
        # Calculate normalized SII (per post)
        daily_sii['sii_normalized'] = daily_sii['sii_sum'] / daily_sii['post_count']
        
        # Calculate cumulative SII
        daily_sii['sii_cumulative'] = daily_sii['sii_sum'].cumsum()
        
        return daily_sii
    
    def get_influential_posts(self,
                              df: pd.DataFrame,
                              top_n: int = 10,
                              by: str = 'sii_absolute') -> pd.DataFrame:
        """
        Get most influential posts by SII.
        
        Args:
            df: DataFrame with SII column
            top_n: Number of top posts to return
            by: Column to sort by ('sii', 'sii_absolute')
            
        Returns:
            DataFrame with top influential posts
        """
        columns_to_show = ['text', 'fused_sentiment', 'sentiment_label', 
                          'sii', 'sii_absolute', 'score', 'author_karma']
        
        # Filter to available columns
        available_cols = [c for c in columns_to_show if c in df.columns]
        
        top_posts = df.nlargest(top_n, by)[available_cols]
        
        return top_posts


class SIIAnalytics:
    """
    Advanced analytics for Social Influence Index.
    
    Provides insights and metrics for SII analysis.
    """
    
    def __init__(self):
        """Initialize SII Analytics."""
        pass
    
    def calculate_market_sentiment_signal(self,
                                          daily_sii: pd.DataFrame,
                                          lookback_days: int = 7) -> pd.DataFrame:
        """
        Calculate market sentiment signal based on SII.
        
        Args:
            daily_sii: DataFrame with daily SII aggregates
            lookback_days: Days for moving average
            
        Returns:
            DataFrame with sentiment signals
        """
        df = daily_sii.copy()
        
        # Moving averages
        df['sii_ma'] = df['sii_sum'].rolling(window=lookback_days, min_periods=1).mean()
        df['sii_abs_ma'] = df['sii_absolute_sum'].rolling(window=lookback_days, min_periods=1).mean()
        
        # Signal: deviation from moving average
        df['sii_signal'] = df['sii_sum'] - df['sii_ma']
        
        # Momentum: change in SII
        df['sii_momentum'] = df['sii_sum'].diff(periods=1)
        df['sii_momentum_5d'] = df['sii_sum'].diff(periods=5)
        
        # Activity level (based on absolute SII)
        df['activity_level'] = pd.qcut(
            df['sii_absolute_sum'], 
            q=5, 
            labels=['very_low', 'low', 'medium', 'high', 'very_high'],
            duplicates='drop'
        )
        
        # Sentiment regime
        df['sentiment_regime'] = df['sii_ma'].apply(
            lambda x: 'bullish' if x > 0.1 else ('bearish' if x < -0.1 else 'neutral')
        )
        
        return df
    
    def calculate_influence_distribution(self, df: pd.DataFrame) -> Dict:
        """
        Analyze distribution of influence across posts.
        
        Args:
            df: DataFrame with SII column
            
        Returns:
            Dictionary with distribution metrics
        """
        sii_values = df['sii_absolute'].values
        
        # Gini coefficient (measure of inequality)
        def gini(x):
            x = np.sort(x)
            n = len(x)
            index = np.arange(1, n + 1)
            return (2 * np.sum(index * x) - (n + 1) * np.sum(x)) / (n * np.sum(x))
        
        # Calculate metrics
        metrics = {
            'gini_coefficient': gini(sii_values[sii_values > 0]),
            'top_10_pct_influence': np.percentile(sii_values, 90),
            'top_1_pct_influence': np.percentile(sii_values, 99),
            'median_influence': np.median(sii_values),
            'mean_influence': np.mean(sii_values),
            'influence_skewness': pd.Series(sii_values).skew(),
            'influence_kurtosis': pd.Series(sii_values).kurtosis()
        }
        
        # Top contributors share
        total_sii = df['sii_absolute'].sum()
        top_10_posts = df.nlargest(int(len(df) * 0.1), 'sii_absolute')['sii_absolute'].sum()
        metrics['top_10_pct_share'] = top_10_posts / total_sii
        
        return metrics


if __name__ == "__main__":
    # Demo usage
    import random
    
    # Create sample data
    sample_data = []
    for i in range(10):
        sample_data.append({
            'text': f"Sample post about NVDA #{i}",
            'fused_sentiment': random.uniform(-1, 1),
            'score': random.randint(1, 1000),
            'num_comments': random.randint(0, 100),
            'author_karma': random.randint(100, 100000),
            'created_utc': datetime.now() - timedelta(days=random.randint(0, 30))
        })
    
    df = pd.DataFrame(sample_data)
    
    # Calculate SII
    sii_calculator = SocialInfluenceIndex()
    df_with_sii = sii_calculator.calculate_for_dataframe(df)
    
    print("\n🏆 Most Influential Posts:")
    print(sii_calculator.get_influential_posts(df_with_sii, top_n=5))
