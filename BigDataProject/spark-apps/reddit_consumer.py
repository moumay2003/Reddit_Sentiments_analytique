from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json
from pyspark.sql.types import StructType, StructField, StringType, IntegerType, DoubleType, ArrayType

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

spark = SparkSession.builder \
    .appName("RedditNVDAKafkaToMongo") \
    .config(
        "spark.mongodb.write.connection.uri",
        "mongodb://root:root@mongodb:27017/reddit_db.nvda_posts?authSource=admin"
    ) \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

df = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "kafka:9092") \
    .option("subscribe", "reddit-nvda-topic") \
    .option("startingOffsets", "latest") \
    .load()

parsed_df = df.selectExpr("CAST(value AS STRING) AS json") \
    .select(from_json(col("json"), reddit_schema).alias("data")) \
    .select("data.*")

query = parsed_df.writeStream \
    .format("mongodb") \
    .option("checkpointLocation", "/opt/spark-data/checkpoints/reddit_nvda") \
    .outputMode("append") \
    .start()

print("✅ Reddit NVDA streaming to MongoDB started")

query.awaitTermination()