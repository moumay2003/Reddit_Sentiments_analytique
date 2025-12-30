"""
Visualization Module for NVIDIA Sentiment Analysis

This module provides comprehensive visualization functions for:
1. Sentiment distribution analysis
2. Time series sentiment trends
3. Social Influence Index visualizations
4. Word clouds and text analysis
5. Correlation and comparison charts

Author: Data Quality Project Team
Date: December 2025
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional, List, Dict, Tuple
from datetime import datetime
import warnings

warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-whitegrid')

# NVIDIA color palette
NVIDIA_COLORS = {
    'green': '#76B900',       # NVIDIA Green
    'dark_green': '#4A7C00',  # Dark Green
    'positive': '#2ECC71',    # Emerald Green
    'negative': '#E74C3C',    # Red
    'neutral': '#95A5A6',     # Gray
    'background': '#1A1A1A',  # Dark background
    'text': '#FFFFFF'         # White text
}


class SentimentVisualizer:
    """
    Comprehensive visualization suite for sentiment analysis results.
    
    Provides publication-ready charts and interactive visualizations.
    """
    
    def __init__(self, 
                 figsize: Tuple[int, int] = (12, 8),
                 style: str = 'seaborn-v0_8-whitegrid',
                 dpi: int = 150,
                 save_dir: str = None):
        """
        Initialize the visualizer.
        
        Args:
            figsize: Default figure size
            style: Matplotlib style
            dpi: Figure resolution
            save_dir: Directory to save figures
        """
        self.figsize = figsize
        self.dpi = dpi
        self.save_dir = save_dir
        
        plt.style.use(style)
        
        # Color schemes
        self.sentiment_colors = {
            'positive': NVIDIA_COLORS['positive'],
            'negative': NVIDIA_COLORS['negative'],
            'neutral': NVIDIA_COLORS['neutral']
        }
        
        print("✅ SentimentVisualizer initialized")
        
    def plot_sentiment_distribution(self, 
                                    df: pd.DataFrame,
                                    sentiment_column: str = 'fused_sentiment',
                                    label_column: str = 'sentiment_label',
                                    title: str = 'NVDA Sentiment Distribution') -> plt.Figure:
        """
        Create comprehensive sentiment distribution visualization.
        
        Args:
            df: DataFrame with sentiment data
            sentiment_column: Name of sentiment score column
            label_column: Name of sentiment label column
            title: Plot title
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. Histogram of sentiment scores
        ax1 = axes[0, 0]
        ax1.hist(df[sentiment_column], bins=50, color=NVIDIA_COLORS['green'], 
                 alpha=0.7, edgecolor='white')
        ax1.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Neutral')
        ax1.axvline(x=df[sentiment_column].mean(), color='blue', linestyle='-', 
                    linewidth=2, label=f'Mean: {df[sentiment_column].mean():.3f}')
        ax1.set_xlabel('Sentiment Score', fontsize=12)
        ax1.set_ylabel('Frequency', fontsize=12)
        ax1.set_title('Distribution of Sentiment Scores', fontsize=14, fontweight='bold')
        ax1.legend()
        
        # 2. Pie chart of sentiment labels
        ax2 = axes[0, 1]
        label_counts = df[label_column].value_counts()
        colors = [self.sentiment_colors.get(label, NVIDIA_COLORS['neutral']) 
                  for label in label_counts.index]
        wedges, texts, autotexts = ax2.pie(
            label_counts.values, 
            labels=label_counts.index,
            colors=colors,
            autopct='%1.1f%%',
            startangle=90,
            explode=[0.05] * len(label_counts)
        )
        ax2.set_title('Sentiment Label Distribution', fontsize=14, fontweight='bold')
        
        # 3. Box plot of sentiment by label
        ax3 = axes[1, 0]
        order = ['positive', 'neutral', 'negative']
        available_order = [l for l in order if l in df[label_column].unique()]
        palette = [self.sentiment_colors[l] for l in available_order]
        sns.boxplot(data=df, x=label_column, y=sentiment_column, 
                    order=available_order, palette=palette, ax=ax3)
        ax3.set_xlabel('Sentiment Label', fontsize=12)
        ax3.set_ylabel('Sentiment Score', fontsize=12)
        ax3.set_title('Sentiment Score by Label Category', fontsize=14, fontweight='bold')
        
        # 4. VADER vs TextBlob comparison
        ax4 = axes[1, 1]
        if 'vader_compound' in df.columns and 'textblob_polarity' in df.columns:
            ax4.scatter(df['vader_compound'], df['textblob_polarity'], 
                       alpha=0.5, c=NVIDIA_COLORS['green'], s=30)
            ax4.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
            ax4.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
            
            # Add correlation
            corr = df['vader_compound'].corr(df['textblob_polarity'])
            ax4.text(0.05, 0.95, f'Correlation: {corr:.3f}', 
                    transform=ax4.transAxes, fontsize=12,
                    verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white'))
            
            ax4.set_xlabel('VADER Compound Score', fontsize=12)
            ax4.set_ylabel('TextBlob Polarity', fontsize=12)
            ax4.set_title('VADER vs TextBlob Comparison', fontsize=14, fontweight='bold')
        
        fig.suptitle(title, fontsize=16, fontweight='bold', y=1.02)
        plt.tight_layout()
        
        return fig
    
    def plot_sentiment_timeline(self,
                                df: pd.DataFrame,
                                date_column: str = 'created_utc',
                                sentiment_column: str = 'fused_sentiment',
                                title: str = 'NVDA Sentiment Over Time') -> plt.Figure:
        """
        Create sentiment timeline visualization.
        
        Args:
            df: DataFrame with sentiment and date data
            date_column: Name of date column
            sentiment_column: Name of sentiment column
            title: Plot title
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(3, 1, figsize=(14, 12))
        
        # Prepare daily data
        df_copy = df.copy()
        df_copy['date'] = pd.to_datetime(df_copy[date_column]).dt.date
        
        daily = df_copy.groupby('date').agg({
            sentiment_column: ['mean', 'std', 'count'],
            'sentiment_label': lambda x: (x == 'positive').sum() / len(x)  # Positive ratio
        }).reset_index()
        daily.columns = ['date', 'sentiment_mean', 'sentiment_std', 'post_count', 'positive_ratio']
        daily['date'] = pd.to_datetime(daily['date'])
        
        # 1. Sentiment mean with confidence band
        ax1 = axes[0]
        ax1.fill_between(daily['date'], 
                         daily['sentiment_mean'] - daily['sentiment_std'],
                         daily['sentiment_mean'] + daily['sentiment_std'],
                         alpha=0.3, color=NVIDIA_COLORS['green'])
        ax1.plot(daily['date'], daily['sentiment_mean'], 
                 color=NVIDIA_COLORS['green'], linewidth=2, label='Mean Sentiment')
        ax1.axhline(y=0, color='red', linestyle='--', alpha=0.7, label='Neutral')
        
        # 7-day moving average
        ma7 = daily['sentiment_mean'].rolling(window=7, min_periods=1).mean()
        ax1.plot(daily['date'], ma7, color='blue', linewidth=2, 
                 linestyle='--', label='7-day MA')
        
        ax1.set_ylabel('Sentiment Score', fontsize=12)
        ax1.set_title('Daily Average Sentiment', fontsize=14, fontweight='bold')
        ax1.legend(loc='upper left')
        ax1.grid(True, alpha=0.3)
        
        # 2. Post volume
        ax2 = axes[1]
        colors = [NVIDIA_COLORS['green'] if s > 0 else NVIDIA_COLORS['negative'] 
                  for s in daily['sentiment_mean']]
        ax2.bar(daily['date'], daily['post_count'], color=colors, alpha=0.7)
        ax2.set_ylabel('Number of Posts', fontsize=12)
        ax2.set_title('Daily Post Volume', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # 3. Positive ratio heatmap-style
        ax3 = axes[2]
        cmap = plt.cm.RdYlGn
        bars = ax3.bar(daily['date'], daily['positive_ratio'], 
                       color=cmap(daily['positive_ratio']), alpha=0.8)
        ax3.axhline(y=0.5, color='gray', linestyle='--', alpha=0.7, label='50% baseline')
        ax3.set_ylabel('Positive Sentiment Ratio', fontsize=12)
        ax3.set_xlabel('Date', fontsize=12)
        ax3.set_title('Daily Positive Sentiment Ratio', fontsize=14, fontweight='bold')
        ax3.set_ylim(0, 1)
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        fig.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        return fig
    
    def plot_sii_analysis(self,
                          df: pd.DataFrame,
                          title: str = 'Social Influence Index Analysis') -> plt.Figure:
        """
        Create Social Influence Index visualization.
        
        Args:
            df: DataFrame with SII data
            title: Plot title
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # 1. SII distribution
        ax1 = axes[0, 0]
        ax1.hist(df['sii'], bins=50, color=NVIDIA_COLORS['green'], 
                 alpha=0.7, edgecolor='white')
        ax1.axvline(x=0, color='red', linestyle='--', linewidth=2)
        ax1.axvline(x=df['sii'].mean(), color='blue', linestyle='-', 
                    linewidth=2, label=f'Mean: {df["sii"].mean():.3f}')
        ax1.set_xlabel('Social Influence Index', fontsize=12)
        ax1.set_ylabel('Frequency', fontsize=12)
        ax1.set_title('SII Distribution', fontsize=14, fontweight='bold')
        ax1.legend()
        
        # 2. SII vs Engagement
        ax2 = axes[0, 1]
        if 'score' in df.columns:
            scatter = ax2.scatter(df['score'], df['sii_absolute'], 
                                 c=df['fused_sentiment'], cmap='RdYlGn',
                                 alpha=0.6, s=50)
            plt.colorbar(scatter, ax=ax2, label='Sentiment')
            ax2.set_xlabel('Engagement Score', fontsize=12)
            ax2.set_ylabel('Absolute SII', fontsize=12)
            ax2.set_title('SII vs Engagement (colored by sentiment)', 
                         fontsize=14, fontweight='bold')
            ax2.set_xscale('log')
        
        # 3. SII components breakdown
        ax3 = axes[1, 0]
        if 'engagement_component' in df.columns and 'karma_component' in df.columns:
            components = ['engagement_component', 'karma_component']
            means = [df[c].mean() for c in components]
            colors = [NVIDIA_COLORS['green'], NVIDIA_COLORS['dark_green']]
            bars = ax3.bar(['Engagement', 'Author Karma'], means, color=colors, alpha=0.8)
            ax3.set_ylabel('Average Component Value', fontsize=12)
            ax3.set_title('SII Component Contributions', fontsize=14, fontweight='bold')
            
            # Add value labels
            for bar, val in zip(bars, means):
                ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                        f'{val:.3f}', ha='center', fontsize=11)
        
        # 4. Top influential posts
        ax4 = axes[1, 1]
        top_posts = df.nlargest(10, 'sii_absolute')
        y_pos = np.arange(len(top_posts))
        colors = [NVIDIA_COLORS['positive'] if s > 0 else NVIDIA_COLORS['negative'] 
                  for s in top_posts['sii']]
        ax4.barh(y_pos, top_posts['sii_absolute'], color=colors, alpha=0.8)
        ax4.set_yticks(y_pos)
        ax4.set_yticklabels([f"Post {i+1}" for i in range(len(top_posts))], fontsize=10)
        ax4.set_xlabel('Absolute SII', fontsize=12)
        ax4.set_title('Top 10 Most Influential Posts', fontsize=14, fontweight='bold')
        ax4.invert_yaxis()
        
        fig.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        return fig
    
    def plot_daily_sii_trends(self,
                              daily_sii: pd.DataFrame,
                              title: str = 'Daily Social Influence Index Trends') -> plt.Figure:
        """
        Plot daily SII trends.
        
        Args:
            daily_sii: DataFrame with daily SII aggregates
            title: Plot title
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        
        daily_sii['date'] = pd.to_datetime(daily_sii['date'])
        
        # 1. Daily SII sum with cumulative
        ax1 = axes[0]
        
        # Bar chart for daily SII
        colors = [NVIDIA_COLORS['positive'] if s > 0 else NVIDIA_COLORS['negative'] 
                  for s in daily_sii['sii_sum']]
        ax1.bar(daily_sii['date'], daily_sii['sii_sum'], color=colors, alpha=0.7, label='Daily SII')
        
        # Cumulative line on secondary axis
        ax1_twin = ax1.twinx()
        ax1_twin.plot(daily_sii['date'], daily_sii['sii_cumulative'], 
                      color='purple', linewidth=2.5, label='Cumulative SII')
        ax1_twin.set_ylabel('Cumulative SII', fontsize=12, color='purple')
        
        ax1.set_ylabel('Daily SII Sum', fontsize=12)
        ax1.set_title('Daily vs Cumulative Social Influence Index', fontsize=14, fontweight='bold')
        ax1.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax1.grid(True, alpha=0.3)
        
        # Combine legends
        lines1, labels1 = ax1.get_legend_handles_labels()
        lines2, labels2 = ax1_twin.get_legend_handles_labels()
        ax1.legend(lines1 + lines2, labels1 + labels2, loc='upper left')
        
        # 2. SII activity heatmap
        ax2 = axes[1]
        
        # Rolling metrics
        daily_sii['sii_ma7'] = daily_sii['sii_mean'].rolling(window=7, min_periods=1).mean()
        daily_sii['activity_ma7'] = daily_sii['sii_absolute_mean'].rolling(window=7, min_periods=1).mean()
        
        ax2.fill_between(daily_sii['date'], daily_sii['activity_ma7'], 
                         alpha=0.3, color=NVIDIA_COLORS['green'], label='Activity Level (7-day MA)')
        ax2.plot(daily_sii['date'], daily_sii['sii_ma7'], 
                 color='blue', linewidth=2, label='Sentiment SII (7-day MA)')
        ax2.axhline(y=0, color='red', linestyle='--', alpha=0.5)
        
        ax2.set_xlabel('Date', fontsize=12)
        ax2.set_ylabel('SII Value', fontsize=12)
        ax2.set_title('SII Sentiment vs Activity Level', fontsize=14, fontweight='bold')
        ax2.legend(loc='upper left')
        ax2.grid(True, alpha=0.3)
        
        fig.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        return fig
    
    def plot_word_cloud(self,
                        df: pd.DataFrame,
                        text_column: str = 'processed_text',
                        sentiment_filter: str = None,
                        title: str = 'NVDA Discussion Word Cloud') -> plt.Figure:
        """
        Generate word cloud from text data.
        
        Args:
            df: DataFrame with text data
            text_column: Name of text column
            sentiment_filter: Filter by sentiment ('positive', 'negative', or None for all)
            title: Plot title
            
        Returns:
            Matplotlib figure
        """
        try:
            from wordcloud import WordCloud
        except ImportError:
            print("❌ WordCloud library not installed. Run: pip install wordcloud")
            return None
        
        # Filter by sentiment if specified
        if sentiment_filter and 'sentiment_label' in df.columns:
            df_filtered = df[df['sentiment_label'] == sentiment_filter]
            title = f"{title} ({sentiment_filter.capitalize()} Sentiment)"
        else:
            df_filtered = df
        
        # Combine all text
        all_text = ' '.join(df_filtered[text_column].dropna().astype(str))
        
        # Generate word cloud
        wordcloud = WordCloud(
            width=1600,
            height=800,
            background_color='white',
            colormap='YlGn',
            max_words=200,
            min_font_size=10,
            max_font_size=150
        ).generate(all_text)
        
        fig, ax = plt.subplots(figsize=(16, 8))
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        ax.set_title(title, fontsize=20, fontweight='bold', pad=20)
        
        return fig
    
    def plot_source_comparison(self,
                               df: pd.DataFrame,
                               source_column: str = 'source',
                               title: str = 'Sentiment by Source') -> plt.Figure:
        """
        Compare sentiment across different sources.
        
        Args:
            df: DataFrame with sentiment and source data
            source_column: Name of source column
            title: Plot title
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # 1. Average sentiment by source
        ax1 = axes[0]
        source_sentiment = df.groupby(source_column)['fused_sentiment'].agg(['mean', 'std', 'count'])
        source_sentiment = source_sentiment.sort_values('mean', ascending=True)
        
        colors = [NVIDIA_COLORS['positive'] if m > 0 else NVIDIA_COLORS['negative'] 
                  for m in source_sentiment['mean']]
        bars = ax1.barh(source_sentiment.index, source_sentiment['mean'], 
                        xerr=source_sentiment['std'], color=colors, alpha=0.8, capsize=5)
        ax1.axvline(x=0, color='gray', linestyle='--', alpha=0.5)
        ax1.set_xlabel('Average Sentiment Score', fontsize=12)
        ax1.set_title('Average Sentiment by Source', fontsize=14, fontweight='bold')
        
        # Add count labels
        for i, (idx, row) in enumerate(source_sentiment.iterrows()):
            ax1.text(row['mean'] + 0.02, i, f'n={int(row["count"])}', 
                    va='center', fontsize=10)
        
        # 2. Sentiment distribution by source
        ax2 = axes[1]
        source_labels = pd.crosstab(df[source_column], df['sentiment_label'], normalize='index')
        source_labels = source_labels[['positive', 'neutral', 'negative']]
        
        source_labels.plot(kind='bar', stacked=True, ax=ax2,
                          color=[NVIDIA_COLORS['positive'], NVIDIA_COLORS['neutral'], 
                                NVIDIA_COLORS['negative']])
        ax2.set_xlabel('Source', fontsize=12)
        ax2.set_ylabel('Proportion', fontsize=12)
        ax2.set_title('Sentiment Distribution by Source', fontsize=14, fontweight='bold')
        ax2.legend(title='Sentiment', bbox_to_anchor=(1.02, 1), loc='upper left')
        ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45, ha='right')
        
        fig.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        return fig
    
    def create_dashboard(self,
                         df: pd.DataFrame,
                         daily_sii: pd.DataFrame = None,
                         save_path: str = None) -> None:
        """
        Create comprehensive dashboard with all visualizations.
        
        Args:
            df: Main DataFrame with sentiment data
            daily_sii: Daily SII aggregates (optional)
            save_path: Path to save the dashboard
        """
        print("📊 Creating sentiment analysis dashboard...")
        
        # Create all plots
        fig1 = self.plot_sentiment_distribution(df)
        fig2 = self.plot_sentiment_timeline(df)
        fig3 = self.plot_sii_analysis(df)
        
        if daily_sii is not None:
            fig4 = self.plot_daily_sii_trends(daily_sii)
        
        fig5 = self.plot_source_comparison(df)
        
        # Save if path provided
        if save_path:
            fig1.savefig(f"{save_path}/sentiment_distribution.png", dpi=self.dpi, bbox_inches='tight')
            fig2.savefig(f"{save_path}/sentiment_timeline.png", dpi=self.dpi, bbox_inches='tight')
            fig3.savefig(f"{save_path}/sii_analysis.png", dpi=self.dpi, bbox_inches='tight')
            if daily_sii is not None:
                fig4.savefig(f"{save_path}/daily_sii_trends.png", dpi=self.dpi, bbox_inches='tight')
            fig5.savefig(f"{save_path}/source_comparison.png", dpi=self.dpi, bbox_inches='tight')
            print(f"✅ Dashboard saved to {save_path}")
        
        plt.show()


if __name__ == "__main__":
    # Demo with sample data
    import random
    from datetime import timedelta
    
    # Create sample data
    n_samples = 200
    dates = [datetime.now() - timedelta(days=random.randint(0, 30)) for _ in range(n_samples)]
    
    sample_data = pd.DataFrame({
        'text': [f'Sample NVDA post {i}' for i in range(n_samples)],
        'processed_text': [f'sample nvda post {i}' for i in range(n_samples)],
        'created_utc': dates,
        'fused_sentiment': np.random.normal(0.1, 0.4, n_samples),
        'vader_compound': np.random.normal(0.1, 0.5, n_samples),
        'textblob_polarity': np.random.normal(0.05, 0.3, n_samples),
        'score': np.random.exponential(100, n_samples).astype(int),
        'author_karma': np.random.exponential(10000, n_samples).astype(int),
        'sii': np.random.normal(0.5, 2, n_samples),
        'sii_absolute': np.abs(np.random.normal(0.5, 2, n_samples)),
        'engagement_component': np.random.uniform(1, 5, n_samples),
        'karma_component': np.random.uniform(2, 8, n_samples),
        'source': np.random.choice(['wallstreetbets', 'stocks', 'investing', 'nvda_investors'], n_samples)
    })
    
    # Add sentiment labels
    sample_data['sentiment_label'] = sample_data['fused_sentiment'].apply(
        lambda x: 'positive' if x > 0.05 else ('negative' if x < -0.05 else 'neutral')
    )
    
    # Create visualizer and show plots
    viz = SentimentVisualizer()
    
    print("\n📈 Generating sample visualizations...")
    fig1 = viz.plot_sentiment_distribution(sample_data)
    plt.show()
