# 🎬 IMDb Movie Review Sentiment Classification

The goal is to classify IMDb movie reviews into **positive** or **negative** sentiments using both **pretrained transformer models** and a **simpler baseline model**, and then compare their performance.

---

##  Approach

We implemented **two models** for sentiment classification:

### 1. **DistilBERT (Pretrained Transformer)**
- Model: [`distilbert-base-uncased-finetuned-sst-2-english`](https://huggingface.co/distilbert-base-uncased-finetuned-sst-2-english)  
- Advantages:
  - State-of-the-art NLP performance.
  - Handles negations and contextual meaning well.
- Achieves ~92–94% accuracy on IMDb sentiment benchmark.

### 2. **Logistic Regression + TF-IDF (Baseline)**
- A simpler machine learning pipeline:
  - **TF-IDF Vectorizer** converts text into numerical features.
  - **Logistic Regression** performs binary classification.
- Lightweight, fast to train and test.
- Achieves ~82–85% accuracy on IMDb / NLTK movie reviews dataset.

---

##  Comparison of Results

| Model                         | Accuracy (IMDb) | Strengths                                   | Weaknesses                                |
|-------------------------------|-----------------|---------------------------------------------|-------------------------------------------|
| Logistic Regression + TF-IDF  | ~82–85%         | Very fast, interpretable, low resource use  | Misses sarcasm, context, complex phrasing |
| DistilBERT (Transformer)      | ~92–94%         | Handles context, negation, subtle meaning   | Slower, requires more compute resources   |

**Example Predictions:**

| Review                                           | Logistic Regression | DistilBERT |
|--------------------------------------------------|---------------------|------------|
| “This movie was amazing, I loved it!”            | Positive (0.93)     | POSITIVE (0.999) |
| “This was the worst film I’ve ever seen.”        | Negative (0.95)     | NEGATIVE (0.998) |
| “The acting was good, but the story was boring.” | Positive (0.55) ❌  | NEGATIVE (0.87) ✅ |

---

##  User Interface

We built an interactive **Streamlit web app**:

- Users can type any movie review.  
- The app displays predictions from **both models** side by side.  
- DistilBERT is used as the main model, while Logistic Regression serves as a baseline.

---

## ⚙️ How to Run

### 1. Clone the Repository
```bash
git clone https://github.com/NeNish/imdb-sentiment-classification.git
cd imdb-sentiment-classification
```
### 2. Install Dependencies
pip install -r requirements.txt

### 3. Run the Streamlit App
```
streamlit run app.py
```

**Then open http://localhost:8501
 in your browser.**

###  Project Structure
```
├── app.py                 # Streamlit web app
├── simple_model.py        # Script to train Logistic Regression + TF-IDF
├── logreg_model.pkl       # Saved Logistic Regression model
├── tfidf.pkl              # Saved TF-IDF vectorizer
├── requirements.txt       # Python dependencies
└── README.md              # Project documentation
```

###  Resources
```
HuggingFace Transformers

DistilBERT Documentation

Streamlit

Flask
```

###  Team Notes

DistilBERT clearly outperforms the baseline model, especially on nuanced text.

Logistic Regression is still a useful, lightweight baseline for quick testing.

This comparison highlights the tradeoff between simplicity and performance in NLP.
git clone https://github.com/your-username/imdb-sentiment-classification.git
cd imdb-sentiment-classification
