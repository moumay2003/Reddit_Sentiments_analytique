"""
Quick Start Script for NVIDIA Sentiment Analysis

This script runs the complete sentiment analysis pipeline
and generates all outputs including visualizations.

Usage:
    python run_analysis.py

Author: Data Quality Project Team
Date: December 2025
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

def main():
    """Run the complete NVDA sentiment analysis pipeline."""
    
    print("="*70)
    print("🚀 NVIDIA (NVDA) SENTIMENT ANALYSIS PIPELINE")
    print("="*70)
    
    # Download NLTK resources
    print("\n📥 Downloading NLTK resources...")
    import nltk
    nltk.download('vader_lexicon', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
    nltk.download('wordnet', quiet=True)
    print("✅ NLTK resources ready")
    
    # Import modules
    from data_collector import NVDADataCollector
    from preprocessor import TextPreprocessor, DataQualityChecker
    from sentiment_analyzer import SentimentAnalyzer
    from social_influence_index import SocialInfluenceIndex
    from visualizer import SentimentVisualizer
    
    # =================================================================
    # STEP 1: DATA COLLECTION
    # =================================================================
    print("\n" + "="*50)
    print("📥 STEP 1: DATA COLLECTION")
    print("="*50)
    
    collector = NVDADataCollector()
    df_raw = collector.generate_time_series_data(days=60, posts_per_day_range=(30, 60))
    
    print(f"\n📊 Generated {len(df_raw)} posts")
    
    # Save raw data
    raw_path = collector.save_data(df_raw, "nvda_raw_data.csv")
    
    # =================================================================
    # STEP 2: PREPROCESSING
    # =================================================================
    print("\n" + "="*50)
    print("🔄 STEP 2: PREPROCESSING")
    print("="*50)
    
    preprocessor = TextPreprocessor()
    df_processed = preprocessor.preprocess_dataframe(df_raw, 'text', 'processed_text')
    
    # Quality check and clean
    quality_checker = DataQualityChecker(min_text_length=5)
    quality_results = quality_checker.check_quality(df_processed, 'processed_text')
    print(f"\n📋 Quality Score: {quality_results['quality_score']:.1f}%")
    
    df_clean = quality_checker.clean_data(df_processed, 'processed_text')
    
    # =================================================================
    # STEP 3: SENTIMENT ANALYSIS
    # =================================================================
    print("\n" + "="*50)
    print("🎭 STEP 3: SENTIMENT ANALYSIS")
    print("="*50)
    
    sentiment_analyzer = SentimentAnalyzer(
        vader_weight=0.6,
        textblob_weight=0.4
    )
    df_sentiment = sentiment_analyzer.analyze_dataframe(df_clean, 'processed_text')
    
    # =================================================================
    # STEP 4: SOCIAL INFLUENCE INDEX
    # =================================================================
    print("\n" + "="*50)
    print("⭐ STEP 4: SOCIAL INFLUENCE INDEX")
    print("="*50)
    
    sii_calculator = SocialInfluenceIndex(
        engagement_weight=1.0,
        karma_weight=0.5,
        recency_weight=0.2
    )
    df_final = sii_calculator.calculate_for_dataframe(df_sentiment)
    
    # Aggregate daily
    daily_sii = sii_calculator.aggregate_daily_sii(df_final)
    
    # =================================================================
    # STEP 5: SAVE FEATURES
    # =================================================================
    print("\n" + "="*50)
    print("💾 STEP 5: SAVING FEATURES")
    print("="*50)
    
    features_dir = os.path.join(os.path.dirname(__file__), 'data', 'features')
    os.makedirs(features_dir, exist_ok=True)
    
    # Save post-level features
    feature_cols = [
        'created_utc', 'source', 'processed_text',
        'vader_compound', 'textblob_polarity', 'textblob_subjectivity',
        'fused_sentiment', 'sentiment_label', 'sentiment_strength',
        'sii', 'sii_absolute', 'engagement_component', 'karma_component',
        'score', 'num_comments', 'author_karma'
    ]
    
    df_final[feature_cols].to_csv(
        os.path.join(features_dir, 'nvda_sentiment_features.csv'), 
        index=False
    )
    
    # Save daily features
    daily_sii.to_csv(
        os.path.join(features_dir, 'nvda_daily_features.csv'),
        index=False
    )
    
    print(f"✅ Features saved to {features_dir}")
    
    # =================================================================
    # STEP 6: VISUALIZATION
    # =================================================================
    print("\n" + "="*50)
    print("📊 STEP 6: GENERATING VISUALIZATIONS")
    print("="*50)
    
    viz_dir = os.path.join(os.path.dirname(__file__), 'visualizations')
    os.makedirs(viz_dir, exist_ok=True)
    
    visualizer = SentimentVisualizer(save_dir=viz_dir)
    
    # Generate and save visualizations
    import matplotlib.pyplot as plt
    
    fig1 = visualizer.plot_sentiment_distribution(df_final)
    fig1.savefig(os.path.join(viz_dir, 'sentiment_distribution.png'), dpi=150, bbox_inches='tight')
    plt.close(fig1)
    
    fig2 = visualizer.plot_sentiment_timeline(df_final)
    fig2.savefig(os.path.join(viz_dir, 'sentiment_timeline.png'), dpi=150, bbox_inches='tight')
    plt.close(fig2)
    
    fig3 = visualizer.plot_sii_analysis(df_final)
    fig3.savefig(os.path.join(viz_dir, 'sii_analysis.png'), dpi=150, bbox_inches='tight')
    plt.close(fig3)
    
    fig4 = visualizer.plot_daily_sii_trends(daily_sii)
    fig4.savefig(os.path.join(viz_dir, 'daily_sii_trends.png'), dpi=150, bbox_inches='tight')
    plt.close(fig4)
    
    fig5 = visualizer.plot_source_comparison(df_final)
    fig5.savefig(os.path.join(viz_dir, 'source_comparison.png'), dpi=150, bbox_inches='tight')
    plt.close(fig5)
    
    print(f"✅ Visualizations saved to {viz_dir}")
    
    # =================================================================
    # FINAL SUMMARY
    # =================================================================
    print("\n" + "="*70)
    print("📊 ANALYSIS COMPLETE - FINAL SUMMARY")
    print("="*70)
    
    sentiment_dist = df_final['sentiment_label'].value_counts(normalize=True)
    
    print(f"""
📥 DATA:
   Total posts: {len(df_final)}
   Date range: {df_final['created_utc'].min().strftime('%Y-%m-%d')} to {df_final['created_utc'].max().strftime('%Y-%m-%d')}
   Sources: {df_final['source'].nunique()} communities

🎭 SENTIMENT:
   Positive: {sentiment_dist.get('positive', 0)*100:.1f}%
   Neutral: {sentiment_dist.get('neutral', 0)*100:.1f}%
   Negative: {sentiment_dist.get('negative', 0)*100:.1f}%
   Average score: {df_final['fused_sentiment'].mean():.3f}

⭐ SOCIAL INFLUENCE INDEX:
   Average SII: {df_final['sii'].mean():.4f}
   Net influence: {df_final['sii'].sum():.2f}

📁 OUTPUT FILES:
   - data/features/nvda_sentiment_features.csv
   - data/features/nvda_daily_features.csv
   - visualizations/*.png
""")
    print("="*70)
    print("✅ Pipeline completed successfully!")
    print("="*70)
    
    return df_final, daily_sii


if __name__ == "__main__":
    df_final, daily_sii = main()
