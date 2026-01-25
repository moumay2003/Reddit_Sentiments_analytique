import requests
import time
from datetime import datetime

# ---------------- CONFIG ----------------
QUERY = "NVIDIA OR NVDA"
POSTS_PER_PAGE = 25        # Reddit max per request (~25–30)
COMMENT_LIMIT = 10
TIME_WINDOW_SECONDS = 300  # last 5 minutes (change freely)
MAX_PAGES = 10             # safety limit

SEARCH_URL = "https://www.reddit.com/search.json"

HEADERS = {
    "User-Agent": "reddit-sentiment-scraper/1.0 (by u/anonymous)"
}
# ----------------------------------------

def get_recent_posts_paginated():
    all_posts = []
    after = None

    now = time.time()
    window_start = now - TIME_WINDOW_SECONDS

    for page in range(MAX_PAGES):
        params = {
            "q": QUERY,
            "sort": "new",      # newest first
            "t": "hour",        # smallest Reddit filter
            "limit": POSTS_PER_PAGE,
            "after": after
        }

        response = requests.get(SEARCH_URL, headers=HEADERS, params=params)
        if response.status_code != 200:
            break

        data = response.json()
        posts = data["data"]["children"]

        if not posts:
            break

        for post in posts:
            created = post["data"]["created_utc"]

            # Stop early: posts are now older than the window
            if created < window_start:
                return all_posts

            all_posts.append(post)

        after = data["data"]["after"]
        if not after:
            break

        time.sleep(0.6)  # be polite

    return all_posts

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

def main():
    print(f"\nScanning Reddit for NVIDIA posts in the last {TIME_WINDOW_SECONDS} seconds...\n")

    posts = get_recent_posts_paginated()
    found = 0

    for post in posts:
        p = post["data"]

        created = p["created_utc"]
        title = p["title"]
        selftext = p["selftext"]
        subreddit = p["subreddit"]
        score = p["score"]
        num_comments = p["num_comments"]
        permalink = p["permalink"]

        comments = get_comments(permalink, COMMENT_LIMIT)

        found += 1

        print("=" * 90)
        print(f"Subreddit : r/{subreddit}")
        print(f"Created   : {datetime.utcfromtimestamp(created)} UTC")
        print(f"Score     : {score}")
        print(f"Comments  : {num_comments}")
        print(f"Title     : {title}")

        if selftext.strip():
            print("\nPost Text:")
            print(selftext[:500])

        if comments:
            print("\nTop Comments:")
            for i, c in enumerate(comments, 1):
                print(f"{i}. {c[:300]}")
        else:
            print("\nNo comments found.")

        time.sleep(0.6)

    print(f"\nTotal posts found: {found}")

if __name__ == "__main__":
    main()
