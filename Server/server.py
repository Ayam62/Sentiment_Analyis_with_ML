from fastapi import FastAPI
from pydantic import BaseModel
import pickle
from nltk.stem.porter import PorterStemmer
import re
from nltk.corpus import stopwords
import nltk
import logging
from fastapi.middleware.cors import CORSMiddleware



origins = [
    "http://localhost",
    "http://localhost:5500", 
    "http://127.0.0.1",
    "http://127.0.0.1:5500"
]

nltk.download('stopwords')
stop_words=stopwords.words('english')

# ---------- Load model and vectorizer ----------
with open("./Model/sentiment_model.pkl", "rb") as f:
    clf2 = pickle.load(f)

with open("./Model/vectorizer.pkl", "rb") as f:
    cv = pickle.load(f)


app = FastAPI(title="Sentiment Analysis API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,      # list of allowed origins
    allow_credentials=True,
    allow_methods=["*"],        # allow GET, POST, etc.
    allow_headers=["*"],        # allow all headers
)

class InputText(BaseModel):
    text: str


def remove_tags(raw_text):
  cleaned_text = re.sub(r'<br\s*/><br\s*/>', ' ', str(raw_text))
  return cleaned_text


def remove_special(text):
  x=""
  for i in text:
    if i.isalnum():
      x=x+i
    else:
      x=x+" "
  return x

def remove_stopwords(text):
  new_text=[]
  for word in text.split():
    if word not in stop_words:
      new_text.append(word)

  x=new_text[:]
  new_text.clear()
  return x


ps=PorterStemmer()
def stemming(text):
  new_text=[]
  for word in text:
    new_text.append(ps.stem(word))

  x=new_text[:]
  new_text.clear()
  return x

def clean_review(x):
    
    if isinstance(x, list):
        x = " ".join(x)
    words = re.findall(r"[a-zA-Z0-9]+", str(x))
    
    return " ".join(words)

# ---------- Prediction Function ----------
def predict_the_sentiment(new_paragraph):
    new_paragraph = remove_tags(new_paragraph)
    new_paragraph = remove_special(new_paragraph)
    new_paragraph = new_paragraph.lower()
    new_paragraph = remove_stopwords(new_paragraph)
    new_paragraph = stemming(new_paragraph)
    new_paragraph = clean_review(new_paragraph)
    new_paragraph = cv.transform([new_paragraph])
    ans = clf2.predict(new_paragraph)
    return ans[0]


@app.get("/")
def root():
    return {"message": "Welcome to the Sentiment Analysis API"}

@app.post("/predict")
def predict_sentiment(data: InputText):
    result = predict_the_sentiment(data.text)
    # logging.info(f"Received request: {result}")
    sentiment = "Positive" if result == "positive" else "Negative"
    return {"text": data.text, "sentiment": sentiment}
