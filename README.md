#  Sentiment Analysis with ML

> **Analyze the emotional tone of any text** — Positive or Negative? This full-stack web app uses machine learning to classify sentiment with a beautiful, modern UI.

##  What is this?

This project lets you **type any piece of text** and instantly get back whether it has a **positive or negative sentiment**. 

Under the hood:
- A trained machine learning model (Naive Bayes or similar) classifies text
- Text preprocessing (removing stopwords, stemming, cleaning) prepares the input
- A modern, animated web interface makes it easy to use
- A FastAPI backend serves predictions in real-time

**Perfect for**: Learning ML, understanding text classification, building sentiment dashboards, or just playing around!

---

##  Project Structure

```
.
├── Client/
│   └── index.html           # Beautiful, animated web interface
├── Server/
│   ├── server.py            # FastAPI backend with sentiment prediction
│   └── requirements.txt      # Python dependencies
├── Model/
│   ├── sentiment_model.pkl   # (You add this) Trained ML model
│   └── vectorizer.pkl        # (You add this) Text vectorizer
└── README.md
```

###  File Guide

| File | What it does |
|------|-------------|
| **Client/index.html** | Beautiful, responsive frontend UI with glassmorphism design. Send text to the API and see instant results. |
| **Server/server.py** | FastAPI server that loads the ML model and vectorizer. Handles text preprocessing and prediction. Includes CORS setup. |
| **Server/requirements.txt** | Python package dependencies (FastAPI, scikit-learn, NLTK, etc.) |
| **Model/sentiment_model.pkl** | Your trained sentiment classifier (pickle file). Not included—you must provide this. |
| **Model/vectorizer.pkl** | Your text vectorizer (pickle file). Not included—you must provide this. |


##  Quick Start (5 minutes)

### Prerequisites

Before you begin, make sure you have:
- **Python 3.8+** installed
- **pip** (usually comes with Python)
- A terminal/command prompt
- A text editor or IDE (VS Code recommended)

### Step-by-Step Setup

1. Open a terminal and create a virtual environment (recommended):

   python3 -m venv .venv
   source .venv/bin/activate

2. Install server dependencies:

   pip install -r Server/requirements.txt

3. Place your trained model and vectorizer in the `Model/` folder (these files are not included in the repo):

   - `Model/sentiment_model.pkl`  (pickle file containing the trained classifier)
   - `Model/vectorizer.pkl`      (pickle file containing the fitted CountVectorizer/TfidfVectorizer)

   The server expects these exact filenames and the `Model` directory at the repository root.

4. NLTK stopwords: the server calls `nltk.download('stopwords')` at startup. If you prefer to download them manually, run a Python REPL and do:

   ```bash
   import nltk
   nltk.download('stopwords')
   ```


##  Running the Project

### 1. Start the FastAPI Server

From the project root run:

```bash
uvicorn Server.server:app --reload --host 127.0.0.1 --port 8000
```

You should see output like:
```
INFO:     Uvicorn running on http://127.0.0.1:8000
```


### 2. Open the Frontend

- **Option A** (Easiest): Open `Client/index.html` directly in your browser (File > Open)
- **Option B**: Use VS Code's Live Server extension
- **Option C**: Serve with Python: `python -m http.server 5500 --directory Client`

Then navigate to `http://localhost:5500` (or wherever you're serving from)


### 3. Try It Out!

1. Type some text in the input box (e.g., "I love this project!")
2. Click ** Analyze Sentiment**
3. See the result appear with a beautiful animation


---

##  How It Works

### Frontend Flow
```
User types text → Click "Analyze Sentiment" → POST to API → Display result
```

### Backend Flow
```
Text received → Remove HTML tags → Remove special characters → Lowercase
→ Remove stopwords → Stemming → Vectorize → Predict with ML model → Return sentiment
```


## Predict endpoint (example)

Request (curl):

   curl -X POST "http://127.0.0.1:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"text":"I absolutely love this product!"}'

Response (example):

   {
     "text": "I absolutely love this product!",
     "sentiment": "Positive"
   }

### Text Preprocessing Pipeline
The backend cleans incoming text in these steps:
1. **Remove HTML tags** — strips `<br>` tags and similar
2. **Remove special characters** — keeps only alphanumeric + spaces
3. **Lowercase** — normalizes case
4. **Remove stopwords** — filters out common English words (the, is, a, etc.)
5. **Stemming** — reduces words to their root form (running → run)
6. **Vectorization** — converts text to numeric features using TF-IDF or CountVectorizer
7. **Prediction** — ML model classifies as Positive or Negative

### API Response
The `/predict` endpoint always returns:
```json
{
  "text": "original text here",
  "sentiment": "Positive" or "Negative"
}
```



## 📖 Learning Resources

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [Scikit-learn Text Classification](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction)
- [NLTK Preprocessing](https://www.nltk.org/)
- [Porter Stemmer](https://tartarus.org/martin/PorterStemmer/)



