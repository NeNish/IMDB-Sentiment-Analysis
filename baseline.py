import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

df = pd.read_csv("IMDB_Dataset.csv")
df['label'] = df['sentiment'].map({'positive': 1, 'negative': 0})

train_texts, test_texts, train_labels, test_labels = train_test_split(
    df['review'], df['label'], test_size=0.2, random_state=42
)

vectorizer = TfidfVectorizer(max_features=5000)
X_train = vectorizer.fit_transform(train_texts)
X_test = vectorizer.transform(test_texts)

clf = LogisticRegression()
clf.fit(X_train, train_labels)
preds = clf.predict(X_test)

print("Baseline Accuracy:", accuracy_score(test_labels, preds))
