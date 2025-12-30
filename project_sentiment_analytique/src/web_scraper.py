"""
Web Scraping Module for NVIDIA Sentiment Analysis

This module scrapes REAL data from various financial platforms:
1. StockTwits - Stock-specific social media
2. Reddit - Using web scraping (no API needed)
3. Yahoo Finance - Comments and discussions
4. Finviz - News and sentiment

Author: Data Quality Project Team
Date: December 2025
"""

import requests
from bs4 import BeautifulSoup
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import random
import json
import re
import os
from typing import List, Dict, Optional
import warnings

warnings.filterwarnings('ignore')

# Headers to mimic browser requests
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
    'Accept-Language': 'en-US,en;q=0.5',
    'Accept-Encoding': 'gzip, deflate',
    'Connection': 'keep-alive',
}


class StockTwitsScraper:
    """
    Scrape messages from StockTwits for NVDA.
    
    StockTwits is a social network for traders and investors
    with real-time stock discussions.
    
    To get an access token:
    1. Go to https://api.stocktwits.com/developers
    2. Create an account and register your app
    3. Get your Access Token
    """
    
    def __init__(self, access_token: str = None):
        """
        Initialize StockTwits scraper.
        
        Args:
            access_token: StockTwits API access token (get from https://api.stocktwits.com/developers)
        """
        self.base_url = "https://api.stocktwits.com/api/2/streams/symbol/NVDA.json"
        self.access_token = access_token or os.environ.get('STOCKTWITS_TOKEN')
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        
    def scrape_messages(self, max_messages: int = 5000) -> pd.DataFrame:
        """
        Scrape StockTwits messages for NVDA.
        
        Args:
            max_messages: Maximum number of messages to collect
            
        Returns:
            DataFrame with scraped messages
        """
        print("📥 Scraping StockTwits for NVDA...")
        
        if not self.access_token:
            print("⚠️ No StockTwits access token provided!")
            print("   Get one at: https://api.stocktwits.com/developers")
            print("   Then pass it as: StockTwitsScraper(access_token='YOUR_TOKEN')")
            print("   Or set environment variable: STOCKTWITS_TOKEN")
            return pd.DataFrame()
        
        messages = []
        max_id = None
        
        while len(messages) < max_messages:
            try:
                # Build URL with pagination and authentication
                url = self.base_url
                params = {'access_token': self.access_token}
                if max_id:
                    params['max'] = max_id
                
                response = self.session.get(url, params=params, timeout=10)
                
                if response.status_code != 200:
                    print(f"⚠️ StockTwits returned status {response.status_code}")
                    break
                    
                data = response.json()
                
                if 'messages' not in data or not data['messages']:
                    break
                    
                for msg in data['messages']:
                    # Extract message data
                    message_data = {
                        'post_id': f"st_{msg.get('id', '')}",
                        'text': msg.get('body', ''),
                        'created_utc': pd.to_datetime(msg.get('created_at')),
                        'source': 'stocktwits',
                        'author': msg.get('user', {}).get('username', 'unknown'),
                        'author_karma': msg.get('user', {}).get('followers', 0),
                        'score': msg.get('likes', {}).get('total', 0) if msg.get('likes') else 0,
                        'num_comments': 0,  # StockTwits doesn't show this directly
                        'sentiment_tag': msg.get('entities', {}).get('sentiment', {}).get('basic', 'neutral') if msg.get('entities') else 'neutral'
                    }
                    messages.append(message_data)
                    
                # Get next page ID
                if data.get('cursor') and data['cursor'].get('max'):
                    max_id = data['cursor']['max']
                else:
                    break
                    
                # Rate limiting
                time.sleep(random.uniform(0.5, 1.5))
                
                print(f"   Collected {len(messages)} messages...", end='\r')
                
            except Exception as e:
                print(f"⚠️ Error scraping StockTwits: {e}")
                break
        
        df = pd.DataFrame(messages)
        print(f"\n✅ Scraped {len(df)} messages from StockTwits")
        
        return df


class RedditScraper:
    """
    Scrape Reddit posts without using the official API.
    
    Uses old.reddit.com and RSS feeds which are more accessible.
    """
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        
        # Target subreddits
        self.subreddits = ['wallstreetbets', 'stocks', 'investing', 'nvidia']
        
    def scrape_subreddit(self, subreddit: str, search_term: str = 'NVDA', 
                         limit: int = 1000) -> List[Dict]:
        """
        Scrape posts from a subreddit using JSON endpoint.
        
        Args:
            subreddit: Name of subreddit
            search_term: Term to search for
            limit: Maximum posts to collect
            
        Returns:
            List of post dictionaries
        """
        posts = []
        after = None
        
        base_url = f"https://www.reddit.com/r/{subreddit}/search.json"
        
        while len(posts) < limit:
            try:
                params = {
                    'q': search_term,
                    'restrict_sr': 'true',
                    'sort': 'new',
                    'limit': min(100, limit - len(posts)),
                    't': 'month'  # Last month
                }
                
                if after:
                    params['after'] = after
                
                response = self.session.get(base_url, params=params, timeout=10)
                
                if response.status_code == 429:
                    print(f"   Rate limited, waiting...")
                    time.sleep(60)
                    continue
                    
                if response.status_code != 200:
                    break
                    
                data = response.json()
                
                if 'data' not in data or 'children' not in data['data']:
                    break
                    
                children = data['data']['children']
                
                if not children:
                    break
                    
                for child in children:
                    post = child['data']
                    
                    # Combine title and selftext
                    text = post.get('title', '')
                    if post.get('selftext'):
                        text += ' ' + post.get('selftext', '')
                    
                    post_data = {
                        'post_id': f"reddit_{post.get('id', '')}",
                        'text': text,
                        'created_utc': datetime.fromtimestamp(post.get('created_utc', 0)),
                        'source': f"r/{subreddit}",
                        'author': post.get('author', 'unknown'),
                        'author_karma': 0,  # Not available in search
                        'score': post.get('score', 0),
                        'num_comments': post.get('num_comments', 0),
                        'url': f"https://reddit.com{post.get('permalink', '')}"
                    }
                    posts.append(post_data)
                
                after = data['data'].get('after')
                
                if not after:
                    break
                    
                # Rate limiting - be respectful
                time.sleep(random.uniform(2, 4))
                
            except Exception as e:
                print(f"   Error scraping r/{subreddit}: {e}")
                break
                
        return posts
    
    def scrape_all_subreddits(self, search_term: str = 'NVDA OR NVIDIA',
                              posts_per_sub: int = 1000) -> pd.DataFrame:
        """
        Scrape NVDA posts from all target subreddits.
        
        Args:
            search_term: Search query
            posts_per_sub: Posts per subreddit
            
        Returns:
            DataFrame with all scraped posts
        """
        print(f"📥 Scraping Reddit for '{search_term}'...")
        
        all_posts = []
        
        for subreddit in self.subreddits:
            print(f"   Scraping r/{subreddit}...")
            posts = self.scrape_subreddit(subreddit, search_term, posts_per_sub)
            all_posts.extend(posts)
            print(f"   Found {len(posts)} posts in r/{subreddit}")
            time.sleep(random.uniform(3, 5))
        
        df = pd.DataFrame(all_posts)
        
        if not df.empty:
            df = df.drop_duplicates(subset=['post_id'])
            
        print(f"✅ Scraped {len(df)} total posts from Reddit")
        
        return df


class YahooFinanceScraper:
    """
    Scrape news and conversations from Yahoo Finance.
    """
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        
    def scrape_conversations(self, symbol: str = 'NVDA', 
                             max_messages: int = 2000) -> pd.DataFrame:
        """
        Scrape Yahoo Finance conversations.
        
        Args:
            symbol: Stock symbol
            max_messages: Maximum messages to collect
            
        Returns:
            DataFrame with scraped messages
        """
        print(f"📥 Scraping Yahoo Finance conversations for {symbol}...")
        
        messages = []
        
        try:
            # Yahoo Finance conversation URL
            url = f"https://finance.yahoo.com/quote/{symbol}/community"
            
            response = self.session.get(url, timeout=10)
            
            if response.status_code == 200:
                soup = BeautifulSoup(response.text, 'html.parser')
                
                # Find conversation elements (structure may vary)
                # This is a simplified scraper - Yahoo's structure changes frequently
                comments = soup.find_all('div', class_=re.compile(r'comment|message', re.I))
                
                for comment in comments[:max_messages]:
                    text = comment.get_text(strip=True)
                    if text and len(text) > 10:
                        messages.append({
                            'post_id': f"yahoo_{hash(text) % 10**8}",
                            'text': text[:1000],
                            'created_utc': datetime.now(),
                            'source': 'yahoo_finance',
                            'author': 'unknown',
                            'author_karma': 0,
                            'score': 0,
                            'num_comments': 0
                        })
                        
        except Exception as e:
            print(f"⚠️ Error scraping Yahoo Finance: {e}")
        
        df = pd.DataFrame(messages)
        print(f"✅ Scraped {len(df)} messages from Yahoo Finance")
        
        return df
    
    def scrape_news(self, symbol: str = 'NVDA', max_articles: int = 500) -> pd.DataFrame:
        """
        Scrape news headlines from Yahoo Finance.
        
        Args:
            symbol: Stock symbol
            max_articles: Maximum articles to collect
            
        Returns:
            DataFrame with news articles
        """
        print(f"📥 Scraping Yahoo Finance news for {symbol}...")
        
        articles = []
        
        try:
            url = f"https://finance.yahoo.com/quote/{symbol}/news"
            
            response = self.session.get(url, timeout=10)
            
            if response.status_code == 200:
                soup = BeautifulSoup(response.text, 'html.parser')
                
                # Find news headlines
                headlines = soup.find_all(['h3', 'h4'], class_=re.compile(r'title|headline', re.I))
                
                for headline in headlines[:max_articles]:
                    text = headline.get_text(strip=True)
                    if text and 'nvda' in text.lower() or 'nvidia' in text.lower():
                        articles.append({
                            'post_id': f"yahoo_news_{hash(text) % 10**8}",
                            'text': text,
                            'created_utc': datetime.now(),
                            'source': 'yahoo_finance_news',
                            'author': 'Yahoo Finance',
                            'author_karma': 10000,  # News sources have high credibility
                            'score': 100,
                            'num_comments': 0
                        })
                        
        except Exception as e:
            print(f"⚠️ Error scraping Yahoo Finance news: {e}")
        
        df = pd.DataFrame(articles)
        print(f"✅ Scraped {len(df)} news articles from Yahoo Finance")
        
        return df


class FinvizScraper:
    """
    Scrape news from Finviz financial visualization site.
    """
    
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update(HEADERS)
        
    def scrape_news(self, symbol: str = 'NVDA') -> pd.DataFrame:
        """
        Scrape news from Finviz.
        
        Args:
            symbol: Stock symbol
            
        Returns:
            DataFrame with news articles
        """
        print(f"📥 Scraping Finviz news for {symbol}...")
        
        articles = []
        
        try:
            url = f"https://finviz.com/quote.ashx?t={symbol}"
            
            response = self.session.get(url, timeout=10)
            
            if response.status_code == 200:
                soup = BeautifulSoup(response.text, 'html.parser')
                
                # Find news table
                news_table = soup.find('table', {'id': 'news-table'})
                
                if news_table:
                    rows = news_table.find_all('tr')
                    
                    current_date = datetime.now()
                    
                    for row in rows:
                        try:
                            # Get date/time
                            td_date = row.find('td', {'align': 'right'})
                            if td_date:
                                date_text = td_date.get_text(strip=True)
                                # Parse date (can be "Dec-28" or "10:30AM")
                                if '-' in date_text:
                                    current_date = datetime.strptime(
                                        f"{date_text}-2025", "%b-%d-%Y"
                                    )
                            
                            # Get headline
                            headline = row.find('a', class_='tab-link-news')
                            if headline:
                                text = headline.get_text(strip=True)
                                link = headline.get('href', '')
                                
                                articles.append({
                                    'post_id': f"finviz_{hash(text) % 10**8}",
                                    'text': text,
                                    'created_utc': current_date,
                                    'source': 'finviz',
                                    'author': 'Finviz News',
                                    'author_karma': 10000,
                                    'score': 50,
                                    'num_comments': 0,
                                    'url': link
                                })
                                
                        except Exception:
                            continue
                            
        except Exception as e:
            print(f"⚠️ Error scraping Finviz: {e}")
        
        df = pd.DataFrame(articles)
        print(f"✅ Scraped {len(df)} articles from Finviz")
        
        return df


class NVDAWebScraper:
    """
    Main class that combines all scrapers to collect NVDA data.
    """
    
    def __init__(self, output_dir: str = None, stocktwits_token: str = None):
        """
        Initialize all scrapers.
        
        Args:
            output_dir: Directory to save scraped data
            stocktwits_token: StockTwits API access token (get from https://api.stocktwits.com/developers)
        """
        self.output_dir = output_dir or os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            'data', 'raw'
        )
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Initialize scrapers (pass token to StockTwits)
        self.stocktwits = StockTwitsScraper(access_token=stocktwits_token)
        self.reddit = RedditScraper()
        self.yahoo = YahooFinanceScraper()
        self.finviz = FinvizScraper()
        
        print("✅ NVDAWebScraper initialized")
        if stocktwits_token:
            print("   🔑 StockTwits token provided")
        else:
            print("   ⚠️ No StockTwits token - StockTwits scraping will be skipped")
        
    def scrape_all_sources(self, 
                           include_stocktwits: bool = True,
                           include_reddit: bool = True,
                           include_yahoo: bool = True,
                           include_finviz: bool = True,
                           stocktwits_limit: int = 3000,
                           reddit_limit: int = 1000) -> pd.DataFrame:
        """
        Scrape data from all available sources.
        
        Args:
            include_stocktwits: Whether to scrape StockTwits
            include_reddit: Whether to scrape Reddit
            include_yahoo: Whether to scrape Yahoo Finance
            include_finviz: Whether to scrape Finviz
            stocktwits_limit: Max messages from StockTwits
            reddit_limit: Max posts per subreddit
            
        Returns:
            Combined DataFrame with all scraped data
        """
        print("\n" + "="*60)
        print("🕷️ STARTING WEB SCRAPING FOR NVDA DATA")
        print("="*60 + "\n")
        
        all_data = []
        
        # 1. StockTwits
        if include_stocktwits:
            try:
                df_st = self.stocktwits.scrape_messages(stocktwits_limit)
                if not df_st.empty:
                    all_data.append(df_st)
            except Exception as e:
                print(f"⚠️ StockTwits scraping failed: {e}")
        
        # 2. Reddit
        if include_reddit:
            try:
                df_reddit = self.reddit.scrape_all_subreddits(
                    search_term='NVDA OR NVIDIA',
                    posts_per_sub=reddit_limit
                )
                if not df_reddit.empty:
                    all_data.append(df_reddit)
            except Exception as e:
                print(f"⚠️ Reddit scraping failed: {e}")
        
        # 3. Yahoo Finance
        if include_yahoo:
            try:
                df_yahoo_news = self.yahoo.scrape_news('NVDA')
                if not df_yahoo_news.empty:
                    all_data.append(df_yahoo_news)
            except Exception as e:
                print(f"⚠️ Yahoo Finance scraping failed: {e}")
        
        # 4. Finviz
        if include_finviz:
            try:
                df_finviz = self.finviz.scrape_news('NVDA')
                if not df_finviz.empty:
                    all_data.append(df_finviz)
            except Exception as e:
                print(f"⚠️ Finviz scraping failed: {e}")
        
        # Combine all data
        if all_data:
            df_combined = pd.concat(all_data, ignore_index=True)
            
            # Standardize columns
            required_cols = ['post_id', 'text', 'created_utc', 'source', 
                           'author', 'author_karma', 'score', 'num_comments']
            
            for col in required_cols:
                if col not in df_combined.columns:
                    df_combined[col] = 0 if col in ['score', 'num_comments', 'author_karma'] else ''
            
            # Remove duplicates
            df_combined = df_combined.drop_duplicates(subset=['text'])
            
            # Sort by date
            df_combined = df_combined.sort_values('created_utc', ascending=False)
            
            print("\n" + "="*60)
            print(f"✅ SCRAPING COMPLETE: {len(df_combined)} total posts")
            print("="*60)
            
            # Print summary by source
            print("\n📊 Data by Source:")
            for source, count in df_combined['source'].value_counts().items():
                print(f"   {source}: {count} posts")
                
            return df_combined
        else:
            print("❌ No data was scraped from any source")
            return pd.DataFrame()
    
    def save_data(self, df: pd.DataFrame, filename: str = None) -> str:
        """
        Save scraped data to CSV.
        
        Args:
            df: DataFrame to save
            filename: Output filename
            
        Returns:
            Path to saved file
        """
        if filename is None:
            filename = f"nvda_scraped_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        filepath = os.path.join(self.output_dir, filename)
        df.to_csv(filepath, index=False)
        
        print(f"💾 Data saved to {filepath}")
        
        return filepath


# =============================================================================
# QUICK SCRAPE FUNCTION
# =============================================================================

def scrape_nvda_data(output_dir: str = None, 
                     save: bool = True) -> pd.DataFrame:
    """
    Quick function to scrape all NVDA data.
    
    Args:
        output_dir: Directory to save data
        save: Whether to save to CSV
        
    Returns:
        DataFrame with scraped data
    """
    scraper = NVDAWebScraper(output_dir)
    df = scraper.scrape_all_sources()
    
    if save and not df.empty:
        scraper.save_data(df)
    
    return df


if __name__ == "__main__":
    # Run scraping
    print("🚀 Starting NVDA data scraping...\n")
    
    df = scrape_nvda_data()
    
    if not df.empty:
        print("\n📋 Sample scraped data:")
        print(df[['source', 'text', 'score']].head(10))
