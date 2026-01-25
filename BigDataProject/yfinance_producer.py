import json
import random
import time
import pandas as pd
from confluent_kafka import Producer
import yfinance as yf

producer_config = {
    "bootstrap.servers": "localhost:29092",
    "client.id": "nvda-producer"
}

TOPIC = "yfinance-nvda-topic"

# --- RSI Calculation Function ---
def calculate_rsi(data, window=14):
    # Calculate price changes
    delta = data['Close'].diff()
    
    # Separate gains and losses
    gain = (delta.where(delta > 0, 0))
    loss = (-delta.where(delta < 0, 0))

    # Calculate exponential moving averages for smoothing
    avg_gain = gain.ewm(com=window - 1, min_periods=window).mean()
    avg_loss = loss.ewm(com=window - 1, min_periods=window).mean()

    rs = avg_gain / avg_loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def delivery_report(err, msg):
    if err is not None:
        print(f"Delivery failed for record {msg.key()}: {err}")
    else:
        print(f"NVDA Data delivered to {msg.topic()} [{msg.partition()}] at offset {msg.offset()}")

producer = Producer(producer_config)

last_sent_timestamp = None

company = 'NVDA'

print("Starting NVDA Stream... Press Ctrl+C to stop.")

try:
    while True:

        nvda = yf.Ticker(company)

        nvda_data = nvda.history(period='2d', interval='1m')

        if len(nvda_data) > 15:

            # Calculate RSI for all rows
            nvda_data['RSI'] = calculate_rsi(nvda_data, window=14)

            latest_row = nvda_data.iloc[-2]

            current_timestamp = str(nvda_data.index[-2])

            if current_timestamp != last_sent_timestamp:
                # Handle potential NaN if RSI isn't ready yet
                rsi_val = float(latest_row['RSI']) if not pd.isna(latest_row['RSI']) else None

                data = {
                    "ticker": "NVDA",
                    "ticker_timestamp": current_timestamp,
                    "Open": float(latest_row['Open']),
                    "High": float(latest_row['High']),
                    "Low": float(latest_row['Low']),
                    "Close": float(latest_row['Close']),
                    "Volume": float(latest_row['Volume']),
                    "Dividends": float(latest_row['Dividends']),
                    "Stock Splits": float(latest_row['Stock Splits']),
                    "RSI": rsi_val,
                    "timestamp": time.strftime("%Y-%m-%d %H-%M-%S", time.localtime(time.time() - 60))
                }

                producer.poll(0)

                producer.produce(
                    topic=TOPIC,
                    value=json.dumps(data).encode('utf-8'),
                    callback=delivery_report
                )

        time.sleep(60)

except KeyboardInterrupt:
    print("\nStopping producer...")
finally:
    producer.flush()