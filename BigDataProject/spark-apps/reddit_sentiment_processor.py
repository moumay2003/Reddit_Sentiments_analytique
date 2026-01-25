from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json, udf, concat_ws, to_timestamp, window, avg, date_format, from_utc_timestamp
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType, ArrayType, TimestampType
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# 1. Initialize VADER Analyzer
analyzer = SentimentIntensityAnalyzer()

# Define UDF for Sentiment Analysis
def get_sentiment(text):
    if text is None or text == "":
        return 0.0
    return float(analyzer.polarity_scores(text)['compound'])

sentiment_udf = udf(get_sentiment, DoubleType())

# 2. Schemas (as provided in your original code)
post_schema = StructType([
    StructField("id", StringType(), True),
    StructField("title", StringType(), True),
    StructField("selftext", StringType(), True),
    StructField("subreddit", StringType(), True),
    StructField("score", IntegerType(), True),
    StructField("num_comments", IntegerType(), True),
    StructField("created_utc", StringType(), True),
    StructField("permalink", StringType(), True)
])

reddit_schema = StructType([
    StructField("source", StringType(), True),
    StructField("query", StringType(), True),
    StructField("event_timestamp", StringType(), True),
    StructField("post", post_schema, True),
    StructField("comments", ArrayType(StringType()), True)
])

# 3. Spark Session with MongoDB configuration
# Note: Target collection is now 'nvda_sentiment'
spark = SparkSession.builder \
    .appName("RedditSentimentProcessor") \
    .config("spark.mongodb.write.connection.uri", 
            "mongodb://root:root@mongodb:27017/reddit_db.nvda_sentiment?authSource=admin") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

# 4. Read from Kafka
df = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "kafka:9092") \
    .option("subscribe", "reddit-nvda-topic") \
    .option("startingOffsets", "earliest") \
    .load()

# 5. Parsing and Transformations
parsed_df = df.selectExpr("CAST(value AS STRING) AS json") \
    .select(from_json(col("json"), reddit_schema).alias("data")) \
    .select("data.*")

# A. Align Timestamps: Convert Reddit strings to Spark Timestamps
# Reddit 'created_utc' format: 2026-01-21 13:30:33
processed_df = parsed_df.withColumn(
    "timestamp", 
    to_timestamp(col("post.created_utc"), "yyyy-MM-dd HH:mm:ss")
)

# B. Generate Sentiment Features
# Combine title, text, and all comments into one string for analysis
processed_df = processed_df.withColumn(
    "full_content", 
    concat_ws(" ", col("post.title"), col("post.selftext"), concat_ws(" ", col("comments")))
).withColumn(
    "sentiment_score", 
    sentiment_udf(col("full_content"))
)

# C. Weighted Sentiment Calculation
# We multiply sentiment by (score + 1) so that highly upvoted posts have more weight
processed_df = processed_df.withColumn(
    "weighted_sentiment",
    col("sentiment_score") * (col("post.score") + 1)
)

# D. Aggregation (Prepare for 1-minute Dashboard)
# This groups posts into 1-minute windows to match your yfinance data frequency
# sentiment_summary = processed_df \
#     .withWatermark("timestamp", "20 minutes") \
#     .groupBy(window(col("timestamp"), "1 minute")) \
#     .agg(
#         avg("sentiment_score").alias("avg_sentiment"),
#         avg("weighted_sentiment").alias("avg_weighted_sentiment")
#     ) \
#     .select(
#         col("window.start").alias("minute_timestamp"),
#         "avg_sentiment",
#         "avg_weighted_sentiment"
#     )

sentiment_summary = processed_df \
    .withWatermark("timestamp", "40 minutes") \
    .groupBy(
        window(col("timestamp"), "20 minutes", "1 minute") 
    ) \
    .agg(
        avg("sentiment_score").alias("avg_sentiment"),
        avg("weighted_sentiment").alias("avg_weighted_sentiment")
    ).select(
        date_format(from_utc_timestamp(col("window.start"), "Europe/Paris"), "yyyy-MM-dd HH-mm-ss").alias("minute_timestamp"),
        "avg_sentiment",
        "avg_weighted_sentiment"
    )

# 6. Write Results to MongoDB
query = sentiment_summary.writeStream \
    .format("mongodb") \
    .option("checkpointLocation", "/opt/spark-data/checkpoints/reddit_sentiment_v2") \
    .outputMode("append") \
    .start()

print("🚀 Sentiment Processor started. Results saving to reddit_db.nvda_sentiment")
query.awaitTermination()