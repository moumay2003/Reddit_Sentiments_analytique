import json
import time
import requests
from datetime import datetime
from confluent_kafka import Producer

# ---------------- KAFKA CONFIG ----------------
producer_config = {
    "bootstrap.servers": "localhost:29092",
    "client.id": "reddit-nvda-producer"
}

TOPIC = "reddit-nvda-topic"
# --------------------------------------------

# ---------------- REDDIT CONFIG ----------------
QUERY = 'NVIDIA'
POSTS_PER_PAGE = 25      # max per request
COMMENT_LIMIT = 10
TIME_WINDOW_SECONDS = 300   # last minute

SEARCH_URL = "https://www.reddit.com/search.json"

HEADERS = {
    "User-Agent": "reddit-sentiment-producer/1.0"
}
# -----------------------------------------------

producer = Producer(producer_config)

def delivery_report(err, msg):
    if err is not None:
        print(f"Delivery failed: {err}")
    else:
        print(f"Reddit post delivered to {msg.topic()} [{msg.partition()}]")

def get_comments(permalink, limit=10):
    url = "https://www.reddit.com" + permalink + ".json"

    response = requests.get(url, headers=HEADERS)
    if response.status_code != 200:
        return []

    data = response.json()
    comments = data[1]["data"]["children"]

    texts = []
    for c in comments:
        if c["kind"] == "t1":
            body = c["data"].get("body")
            if body and body not in ["[deleted]", "[removed]"]:
                texts.append(body)
        if len(texts) >= limit:
            break

    return texts

def get_recent_posts():
    """
    Fetch only the first page of results, no pagination.
    """
    now = time.time()
    window_start = now - TIME_WINDOW_SECONDS

    params = {
        "q": QUERY,
        "sort": "new",
        "t": "hour",
        "limit": POSTS_PER_PAGE
    }

    response = requests.get(SEARCH_URL, headers=HEADERS, params=params)
    print(f"Response Status: {response.status_code}")
    if response.status_code != 200:
        return []

    data = response.json()
    posts = data["data"]["children"]

    recent_posts = []
    for post in posts:
        created = post["data"]["created_utc"]
        if created >= window_start:
            recent_posts.append(post)

    print(f"Recent posts found: {len(recent_posts)}")
    return recent_posts

print("Starting Reddit NVDA Kafka Producer... Press Ctrl+C to stop.")

try:
    while True:
        posts = get_recent_posts()

        for post in posts:
            p = post["data"]

            message = {
                "source": "reddit",
                "query": QUERY,
                "event_timestamp": time.strftime(
                    "%Y-%m-%d %H-%M-%S",
                    time.localtime(time.time() - TIME_WINDOW_SECONDS)
                ),
                "post": {
                    "id": p["id"],
                    "title": p["title"],
                    "selftext": p["selftext"],
                    "subreddit": p["subreddit"],
                    "score": p["score"],
                    "num_comments": p["num_comments"],
                    "created_utc": datetime.utcfromtimestamp(
                        p["created_utc"]
                    ).strftime("%Y-%m-%d %H:%M:%S"),
                    "permalink": "https://www.reddit.com" + p["permalink"]
                },
                "comments": get_comments(p["permalink"], COMMENT_LIMIT)
            }

            producer.poll(0)

            producer.produce(
                topic=TOPIC,
                value=json.dumps(message).encode("utf-8"),
                callback=delivery_report
            )

        producer.flush()
        time.sleep(60)  # run every minute

except KeyboardInterrupt:
    print("\nStopping Reddit producer...")
finally:
    producer.flush()
