from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json
from pyspark.sql.types import StructType, StructField, StringType, DoubleType

schema = StructType([
    StructField("ticker", StringType(), True),
    StructField("ticker_timestamp", StringType(), True),
    StructField("Open", DoubleType(), True),
    StructField("High", DoubleType(), True),
    StructField("Low", DoubleType(), True),
    StructField("Close", DoubleType(), True),
    StructField("Volume", DoubleType(), True),
    StructField("Dividends", DoubleType(), True),
    StructField("Stock Splits", DoubleType(), True),
    StructField("timestamp", StringType(), True)
])

spark = SparkSession.builder \
    .appName("NvidiaStreamAnalysis") \
    .config("spark.mongodb.write.connection.uri", "mongodb://root:root@mongodb:27017/stock_db.nvda_collection?authSource=admin") \
    .config("spark.mongodb.read.connection.uri", "mongodb://root:root@mongodb:27017/stock_db.nvda_collection?authSource=admin") \
    .getOrCreate()

df = spark.readStream \
    .format("kafka") \
    .option("kafka.bootstrap.servers", "kafka:9092") \
    .option("subscribe", "yfinance-nvda-topic") \
    .option("startingOffsets", "latest") \
    .load()

json_df = df.selectExpr("CAST(value AS STRING)") \
    .select(from_json(col("value"), schema).alias("data")) \
    .select("data.*")

# def write_to_mongo_and_console(batch_df, batch_id):
#     """
#     This runs for every micro-batch. 
#     batch_df is a standard (static) DataFrame containing the new data.
#     """
#     print(f"--- Processing Batch ID: {batch_id} ---")
    
#     # Action 1: Print to Console
#     # We use persist() because we are using the dataframe twice
#     batch_df.persist() 
    
#     if not batch_df.isEmpty():
#         batch_df.show(truncate=False)
        
#         # Action 2: Write to MongoDB
#         # Note: We use 'append' mode for batch writing
#         batch_df.write \
#             .format("mongodb") \
#             .mode("append") \
#             .save()
            
#     batch_df.unpersist()

# query = json_df.writeStream \
#     .foreachBatch(write_to_mongo_and_console) \
#     .outputMode("append") \
#     .start()

query = json_df.writeStream \
    .format("mongodb") \
    .option("checkpointLocation", "/opt/spark-data/checkpoints/nvda_mongo") \
    .option("forceDeleteTempCheckpointLocation", "true") \
    .outputMode("append") \
    .start()

print("Streaming to MongoDB started... Check Compass to see data arriving.")

query.awaitTermination()