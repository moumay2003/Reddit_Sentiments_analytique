import numpy as np
import pandas as pd
import logging
import gc
from pymongo import MongoClient, UpdateOne
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, LSTM
from tensorflow.keras import backend as K

logger = logging.getLogger(__name__)

def train_and_store_predictions():
    # 1. Connect to MongoDB
    client = MongoClient("mongodb://root:root@mongodb:27017/")
    db = client["stock_data"] 
    
    # 2. Fetch Data from both collections
    sentiment_docs = list(db["nvda_sentiment"].find())
    stock_docs = list(db["nvda_collection"].find())
    
    if not sentiment_docs or not stock_docs:
        logger.error("Required data not found in MongoDB. Check your collections.")
        return

    # 3. Process Sentiment Data
    # Use minute_timestamp from your CSV/Mongo schema
    df_sent = pd.DataFrame(sentiment_docs)
    df_sent["datetime"] = pd.to_datetime(df_sent["minute_timestamp"], utc=True).dt.tz_convert(None)
    
    # 4. Process Stock Data (Using existing RSI)
    df_stock = pd.DataFrame(stock_docs)
    df_stock["datetime"] = pd.to_datetime(df_stock["ticker_timestamp"], utc=True).dt.tz_convert(None)
    
    # 5. Merge datasets
    # We keep the Mongo '_id' from the stock df to ensure accurate updates later
    merged_df = pd.merge(
        df_sent[['datetime', 'avg_sentiment', 'avg_weighted_sentiment']], 
        df_stock[['_id', 'datetime', 'Close', 'Volume', 'RSI']], 
        on="datetime", 
        how="inner"
    ).dropna()

    if merged_df.empty:
        logger.warning("Merge resulted in empty dataframe. Check timestamp formats.")
        return

    # 6. Scaling
    features = ["Close", "Volume", "RSI", "avg_sentiment", "avg_weighted_sentiment"]
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(merged_df[features])
    
    # Create a separate scaler for 'Close' to inverse transform predictions later
    close_scaler = MinMaxScaler()
    close_scaler.fit(merged_df[["Close"]])

    # 7. Prepare LSTM Sequences (Sliding Window)
    lookback = 30
    X, y, mongo_ids = [], [], []
    
    for i in range(lookback, len(merged_df)):
        X.append(scaled_data[i-lookback:i])
        y.append(scaled_data[i, 0]) # Index 0 is 'Close'
        mongo_ids.append(merged_df["_id"].iloc[i])

    X, y = np.array(X), np.array(y)

    # 8. Define and Train LSTM Model
    # Architecture optimized for 16GB RAM (3 layers)
    model = Sequential([
        LSTM(50, return_sequences=True, input_shape=(X.shape[1], X.shape[2])),
        Dropout(0.2),
        LSTM(50, return_sequences=True),
        Dropout(0.2),
        LSTM(50),
        Dropout(0.2),
        Dense(1)
    ])
    
    model.compile(optimizer="adam", loss="mse")
    
    # Training (5 epochs to keep it fast for local execution every 20 mins)
    model.fit(X, y, epochs=5, batch_size=32, verbose=0)

    # 9. Predict and Inverse Scale
    preds_scaled = model.predict(X)
    preds = close_scaler.inverse_transform(preds_scaled)

    # 10. Bulk Update MongoDB
    # We update the original documents by their unique ID
    bulk_ops = [
        UpdateOne(
            {"_id": mongo_ids[i]}, 
            {"$set": {"predicted_close": float(preds[i][0])}}
        )
        for i in range(len(preds))
    ]
    
    if bulk_ops:
        db["nvda_collection"].bulk_write(bulk_ops)
        logger.info(f"Successfully updated {len(bulk_ops)} NVDA documents with predictions.")

    # 11. Crucial Memory Cleanup for Laptop
    K.clear_session()
    del model, X, y, merged_df, df_sent, df_stock
    gc.collect()