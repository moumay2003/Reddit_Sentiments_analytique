# 📊 NVIDIA (NVDA) Sentiment Analysis Project

## 🎯 Project Objective

This project quantifies **public sentiment and social influence** around NVIDIA stock (NVDA) from social media platforms, transforming unstructured text into numerical features usable by **Spark** and **ML prediction models**.

**Pipeline:** Social Media Discussions → Sentiment Scores → Social Influence Index → ML Features

---

## 📁 Project Structure

```
project_sentiment_analytique/
│
├── 📄 README.md                    # Project documentation
├── 📄 requirements.txt             # Python dependencies
│
├── 📁 data/
│   ├── raw/                        # Raw collected data
│   ├── processed/                  # Cleaned & preprocessed data
│   └── features/                   # ML-ready features
│
├── 📁 src/
│   ├── __init__.py
│   ├── data_collector.py           # Data collection from social media
│   ├── preprocessor.py             # Text preprocessing pipeline
│   ├── sentiment_analyzer.py       # VADER + TextBlob sentiment analysis
│   ├── social_influence_index.py   # SII calculation
│   └── spark_processor.py          # Spark integration for large-scale processing
│
├── 📁 notebooks/
│   └── main_pipeline.ipynb         # Complete analysis notebook
│
├── 📁 visualizations/
│   └── (generated charts saved here)
│
└── 📁 config/
    └── config.py                   # Configuration settings
```

---

## 🔹 Data Sources

### Targeted Communities (Equivalent to Reddit)
- **Twitter/X** - Using hashtags: #NVDA, #NVIDIA, $NVDA
- **StockTwits** - NVDA symbol discussions
- **Financial Forums** - Investor discussions

### Collected Elements
| Field | Description |
|-------|-------------|
| `text` | Post content (title + body) |
| `created_utc` | Timestamp |
| `score` | Engagement metric (likes/retweets) |
| `num_comments` | Reply count |
| `author_karma` | User influence score |
| `source` | Platform origin |

---

## 🔧 Preprocessing Pipeline

1. **Lowercasing** - Normalize text case
2. **URL Removal** - Remove hyperlinks
3. **Emoji Removal** - Strip emojis and special characters
4. **Stopwords Removal** - Remove common words
5. **Tokenization** - Split into tokens
6. **Filtering** - Keep only NVIDIA-relevant posts

---

## 📈 Sentiment Analysis Methodology

### Tools Used
- **VADER** - Optimized for social media language (compound score ∈ [-1, 1])
- **TextBlob** - Polarity & subjectivity analysis (polarity ∈ [-1, 1])

### Aggregation Strategy
```
Final_Sentiment = (VADER_compound + TextBlob_polarity) / 2
```

**Majority Voting:**
- Positive if both > 0
- Negative if both < 0
- Neutral otherwise

---

## ⭐ Social Influence Index (SII)

### Definition
The **Social Influence Index** reflects:
- **What** is being said (sentiment)
- **Who** says it (author influence)
- **How** the community reacts (engagement)

### Formula
```
SII = Sentiment_Score × log(1 + Score + Author_Karma)
```

### Justification
- **Logarithm**: Reduces impact of extreme values
- **Weighting**: Influential users' opinions carry more weight

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download NLTK data
python -c "import nltk; nltk.download('vader_lexicon'); nltk.download('stopwords'); nltk.download('punkt')"

# 3. Run the main notebook
jupyter notebook notebooks/main_pipeline.ipynb
```

---

## 📊 Output Features (for ML)

| Feature | Description |
|---------|-------------|
| `vader_compound` | VADER sentiment score |
| `textblob_polarity` | TextBlob polarity score |
| `textblob_subjectivity` | TextBlob subjectivity |
| `final_sentiment` | Aggregated sentiment |
| `sentiment_label` | Categorical (Positive/Negative/Neutral) |
| `social_influence_index` | Weighted influence score |
| `daily_sentiment_avg` | Daily aggregated sentiment |
| `sentiment_momentum` | Sentiment trend indicator |

---

## 👥 Authors
- Data Quality Project Team - 2025

## 📝 License
Academic Use Only
