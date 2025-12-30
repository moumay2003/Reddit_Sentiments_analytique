"""
Spark Processor Module for NVIDIA Sentiment Analysis

This module provides Apache Spark integration for large-scale
sentiment analysis processing. Enables distributed processing
of millions of social media posts.

Author: Data Quality Project Team
Date: December 2025
"""

import os
import sys
from typing import Optional, Dict, List
from datetime import datetime

# Spark imports
try:
    from pyspark.sql import SparkSession, DataFrame
    from pyspark.sql import functions as F
    from pyspark.sql.types import (
        StructType, StructField, StringType, FloatType, 
        IntegerType, TimestampType, ArrayType
    )
    from pyspark.ml.feature import Tokenizer, StopWordsRemover
    SPARK_AVAILABLE = True
except ImportError:
    SPARK_AVAILABLE = False
    print("⚠️ PySpark not installed. Install with: pip install pyspark")


class SparkSentimentProcessor:
    """
    Spark-based sentiment analysis processor for large-scale data.
    
    Provides distributed processing capabilities for:
    - Text preprocessing
    - Sentiment analysis
    - Social Influence Index calculation
    - Aggregation and feature engineering
    
    Attributes:
        spark: SparkSession instance
        app_name: Application name
    """
    
    def __init__(self, 
                 app_name: str = "NVDA_Sentiment_Analysis",
                 master: str = "local[*]",
                 config: Dict = None):
        """
        Initialize Spark session.
        
        Args:
            app_name: Spark application name
            master: Spark master URL (local[*] for local, yarn for cluster)
            config: Additional Spark configuration
        """
        if not SPARK_AVAILABLE:
            raise ImportError("PySpark is not installed")
            
        self.app_name = app_name
        
        # Build Spark session
        builder = SparkSession.builder \
            .appName(app_name) \
            .master(master)
        
        # Apply custom config
        if config:
            for key, value in config.items():
                builder = builder.config(key, value)
        
        # Default configurations
        builder = builder \
            .config("spark.sql.execution.arrow.pyspark.enabled", "true") \
            .config("spark.driver.memory", "4g") \
            .config("spark.executor.memory", "4g")
        
        self.spark = builder.getOrCreate()
        
        print(f"✅ Spark session initialized: {app_name}")
        print(f"   Master: {master}")
        print(f"   Version: {self.spark.version}")
        
    def load_data(self, 
                  filepath: str = None,
                  df_pandas = None,
                  schema: StructType = None) -> DataFrame:
        """
        Load data into Spark DataFrame.
        
        Args:
            filepath: Path to CSV/Parquet file
            df_pandas: Pandas DataFrame to convert
            schema: Optional schema definition
            
        Returns:
            Spark DataFrame
        """
        if df_pandas is not None:
            # Convert from pandas
            df = self.spark.createDataFrame(df_pandas)
            print(f"✅ Converted pandas DataFrame: {df.count()} rows")
            
        elif filepath:
            # Load from file
            if filepath.endswith('.parquet'):
                df = self.spark.read.parquet(filepath)
            elif filepath.endswith('.csv'):
                df = self.spark.read.csv(filepath, header=True, inferSchema=True)
            elif filepath.endswith('.json'):
                df = self.spark.read.json(filepath)
            else:
                raise ValueError(f"Unsupported file format: {filepath}")
                
            print(f"✅ Loaded data from {filepath}: {df.count()} rows")
        else:
            raise ValueError("Either filepath or df_pandas must be provided")
            
        return df
    
    def preprocess_text(self, 
                        df: DataFrame,
                        text_column: str = "text",
                        output_column: str = "processed_text") -> DataFrame:
        """
        Apply text preprocessing using Spark transformers.
        
        Args:
            df: Input DataFrame
            text_column: Name of text column
            output_column: Name of output column
            
        Returns:
            DataFrame with preprocessed text
        """
        print("🔄 Preprocessing text with Spark...")
        
        # UDF for text cleaning
        @F.udf(StringType())
        def clean_text(text):
            if text is None:
                return ""
            import re
            # Lowercase
            text = text.lower()
            # Remove URLs
            text = re.sub(r'http\S+|www\S+', '', text)
            # Remove emojis (simplified)
            text = re.sub(r'[^\w\s#$@]', '', text)
            # Remove extra spaces
            text = re.sub(r'\s+', ' ', text).strip()
            return text
        
        # Apply cleaning
        df = df.withColumn(output_column, clean_text(F.col(text_column)))
        
        # Tokenization
        tokenizer = Tokenizer(inputCol=output_column, outputCol="tokens_raw")
        df = tokenizer.transform(df)
        
        # Stopwords removal
        remover = StopWordsRemover(inputCol="tokens_raw", outputCol="tokens")
        df = remover.transform(df)
        
        # Count tokens
        df = df.withColumn("token_count", F.size("tokens"))
        
        print("✅ Preprocessing complete")
        
        return df
    
    def calculate_sentiment_spark(self, 
                                   df: DataFrame,
                                   text_column: str = "processed_text") -> DataFrame:
        """
        Calculate sentiment using Spark UDFs.
        
        Note: For production, consider using Spark NLP library
        for better performance.
        
        Args:
            df: Input DataFrame
            text_column: Name of text column
            
        Returns:
            DataFrame with sentiment scores
        """
        print("🎭 Calculating sentiment with Spark...")
        
        # VADER UDF
        @F.udf(FloatType())
        def vader_sentiment(text):
            if not text:
                return 0.0
            try:
                from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
                analyzer = SentimentIntensityAnalyzer()
                return float(analyzer.polarity_scores(text)['compound'])
            except:
                return 0.0
        
        # TextBlob UDF
        @F.udf(FloatType())
        def textblob_sentiment(text):
            if not text:
                return 0.0
            try:
                from textblob import TextBlob
                return float(TextBlob(text).sentiment.polarity)
            except:
                return 0.0
        
        # TextBlob Subjectivity UDF
        @F.udf(FloatType())
        def textblob_subjectivity(text):
            if not text:
                return 0.0
            try:
                from textblob import TextBlob
                return float(TextBlob(text).sentiment.subjectivity)
            except:
                return 0.0
        
        # Apply sentiment analysis
        df = df.withColumn("vader_compound", vader_sentiment(F.col(text_column)))
        df = df.withColumn("textblob_polarity", textblob_sentiment(F.col(text_column)))
        df = df.withColumn("textblob_subjectivity", textblob_subjectivity(F.col(text_column)))
        
        # Calculate fused sentiment (weighted average)
        df = df.withColumn(
            "fused_sentiment",
            F.col("vader_compound") * 0.6 + F.col("textblob_polarity") * 0.4
        )
        
        # Add sentiment label
        df = df.withColumn(
            "sentiment_label",
            F.when(F.col("fused_sentiment") > 0.05, "positive")
             .when(F.col("fused_sentiment") < -0.05, "negative")
             .otherwise("neutral")
        )
        
        print("✅ Sentiment analysis complete")
        
        return df
    
    def calculate_sii_spark(self,
                            df: DataFrame,
                            sentiment_column: str = "fused_sentiment",
                            score_column: str = "score",
                            karma_column: str = "author_karma") -> DataFrame:
        """
        Calculate Social Influence Index using Spark.
        
        Formula: SII = Sentiment × log(1 + Score + Karma)
        
        Args:
            df: Input DataFrame
            sentiment_column: Name of sentiment column
            score_column: Name of engagement score column
            karma_column: Name of author karma column
            
        Returns:
            DataFrame with SII columns
        """
        print("📊 Calculating Social Influence Index...")
        
        # Ensure columns are numeric
        df = df.withColumn(score_column, F.col(score_column).cast(FloatType()))
        df = df.withColumn(karma_column, F.col(karma_column).cast(FloatType()))
        
        # Calculate SII
        df = df.withColumn(
            "sii",
            F.col(sentiment_column) * F.log(
                F.lit(1.0) + F.abs(F.col(score_column)) + F.col(karma_column)
            )
        )
        
        # Absolute SII for ranking
        df = df.withColumn("sii_absolute", F.abs(F.col("sii")))
        
        # Engagement component
        df = df.withColumn(
            "engagement_component",
            F.log(F.lit(1.0) + F.abs(F.col(score_column)))
        )
        
        # Karma component
        df = df.withColumn(
            "karma_component",
            F.log(F.lit(1.0) + F.col(karma_column))
        )
        
        print("✅ SII calculation complete")
        
        return df
    
    def aggregate_daily(self, 
                        df: DataFrame,
                        date_column: str = "created_utc") -> DataFrame:
        """
        Aggregate sentiment and SII by day.
        
        Args:
            df: Input DataFrame with sentiment and SII
            date_column: Name of date column
            
        Returns:
            DataFrame with daily aggregates
        """
        print("📅 Aggregating daily metrics...")
        
        # Convert to date
        df = df.withColumn("date", F.to_date(F.col(date_column)))
        
        # Aggregate
        daily_df = df.groupBy("date").agg(
            F.count("*").alias("post_count"),
            F.mean("fused_sentiment").alias("sentiment_mean"),
            F.stddev("fused_sentiment").alias("sentiment_std"),
            F.sum("sii").alias("sii_sum"),
            F.mean("sii").alias("sii_mean"),
            F.sum("sii_absolute").alias("sii_absolute_sum"),
            F.mean("vader_compound").alias("vader_mean"),
            F.mean("textblob_polarity").alias("textblob_mean"),
            F.sum("score").alias("total_engagement"),
            F.sum(F.when(F.col("sentiment_label") == "positive", 1).otherwise(0)).alias("positive_count"),
            F.sum(F.when(F.col("sentiment_label") == "negative", 1).otherwise(0)).alias("negative_count"),
            F.sum(F.when(F.col("sentiment_label") == "neutral", 1).otherwise(0)).alias("neutral_count")
        ).orderBy("date")
        
        # Calculate positive ratio
        daily_df = daily_df.withColumn(
            "positive_ratio",
            F.col("positive_count") / F.col("post_count")
        )
        
        print("✅ Daily aggregation complete")
        
        return daily_df
    
    def run_full_pipeline(self,
                          df: DataFrame,
                          text_column: str = "text") -> Dict[str, DataFrame]:
        """
        Run the complete sentiment analysis pipeline.
        
        Args:
            df: Input DataFrame with text data
            text_column: Name of text column
            
        Returns:
            Dictionary with processed DataFrames
        """
        print("\n" + "="*60)
        print("🚀 RUNNING FULL SPARK SENTIMENT ANALYSIS PIPELINE")
        print("="*60 + "\n")
        
        # 1. Preprocessing
        df = self.preprocess_text(df, text_column)
        
        # 2. Sentiment Analysis
        df = self.calculate_sentiment_spark(df, "processed_text")
        
        # 3. Social Influence Index
        df = self.calculate_sii_spark(df)
        
        # 4. Daily Aggregation
        daily_df = self.aggregate_daily(df)
        
        # Print summary
        print("\n" + "="*60)
        print("📊 PIPELINE SUMMARY")
        print("="*60)
        print(f"Total posts processed: {df.count()}")
        print(f"Days covered: {daily_df.count()}")
        
        # Sentiment distribution
        sentiment_counts = df.groupBy("sentiment_label").count().collect()
        print("\nSentiment Distribution:")
        for row in sentiment_counts:
            print(f"  {row['sentiment_label']}: {row['count']}")
        
        print("="*60 + "\n")
        
        return {
            'posts': df,
            'daily': daily_df
        }
    
    def save_results(self,
                     df: DataFrame,
                     output_path: str,
                     format: str = "parquet",
                     mode: str = "overwrite") -> None:
        """
        Save processed data to file.
        
        Args:
            df: DataFrame to save
            output_path: Output file path
            format: Output format (parquet, csv, json)
            mode: Write mode (overwrite, append, ignore)
        """
        print(f"💾 Saving results to {output_path}...")
        
        if format == "parquet":
            df.write.mode(mode).parquet(output_path)
        elif format == "csv":
            df.write.mode(mode).option("header", True).csv(output_path)
        elif format == "json":
            df.write.mode(mode).json(output_path)
        else:
            raise ValueError(f"Unsupported format: {format}")
            
        print(f"✅ Results saved to {output_path}")
    
    def to_pandas(self, df: DataFrame):
        """
        Convert Spark DataFrame to pandas DataFrame.
        
        Args:
            df: Spark DataFrame
            
        Returns:
            pandas DataFrame
        """
        return df.toPandas()
    
    def stop(self):
        """Stop Spark session."""
        self.spark.stop()
        print("🛑 Spark session stopped")


# =============================================================================
# EXAMPLE USAGE
# =============================================================================

if __name__ == "__main__":
    if SPARK_AVAILABLE:
        print("🔥 Spark Sentiment Analysis Demo\n")
        
        # Initialize processor
        processor = SparkSentimentProcessor(
            app_name="NVDA_Demo",
            master="local[*]"
        )
        
        # Create sample data
        import pandas as pd
        sample_data = pd.DataFrame({
            'text': [
                "NVDA is going to the moon! Great earnings! 🚀",
                "Sold all my NVIDIA stock. This is overvalued.",
                "What do you think about NVDA at these levels?",
                "Jensen Huang is a genius! CUDA dominates!",
                "NVIDIA crash incoming. Bubble about to pop."
            ],
            'score': [500, 120, 80, 800, 200],
            'author_karma': [50000, 10000, 5000, 100000, 15000],
            'created_utc': pd.date_range('2025-01-01', periods=5, freq='D')
        })
        
        # Load into Spark
        df = processor.load_data(df_pandas=sample_data)
        
        # Run pipeline
        results = processor.run_full_pipeline(df, text_column='text')
        
        # Show results
        print("\n📊 Processed Posts:")
        results['posts'].select(
            'text', 'vader_compound', 'textblob_polarity', 
            'fused_sentiment', 'sentiment_label', 'sii'
        ).show(truncate=50)
        
        print("\n📅 Daily Aggregates:")
        results['daily'].show()
        
        # Stop Spark
        processor.stop()
    else:
        print("❌ PySpark not available. Install with: pip install pyspark")
