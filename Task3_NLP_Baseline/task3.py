
import pandas as pd
import numpy as np
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

from gensim.models import Word2Vec


# 1. Create labelled dataset
positive = [
    "The product is excellent",
    "I am very happy",
    "Amazing customer service",
    "The experience was wonderful",
    "Very good quality",
    "I love this service",
    "The support was helpful",
    "Excellent experience",
    "Very satisfied customer",
    "The product works perfectly"
]

negative = [
    "The product is very bad",
    "I am disappointed",
    "Terrible customer service",
    "The experience was horrible",
    "Very poor quality",
    "I hate this service",
    "The support was useless",
    "Very bad experience",
    "Completely dissatisfied",
    "The product does not work"
]

df = pd.DataFrame({
    "text": positive * 20 + negative * 20,
    "label": ["Positive"] * 200 + ["Negative"] * 200
})

print("Total Records:", len(df))


# 2. Save dataset
df.to_csv("Task3_NLP_Baseline/dataset.csv", index=False)


# 3. Clean text and tokenize
def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return text.strip()

df["clean_text"] = df["text"].apply(clean_text)
df["tokens"] = df["clean_text"].apply(str.split)

print("\nCleaned Text:")
print(df[["clean_text", "tokens"]].head())


# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    df["clean_text"],
    df["label"],
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)


# 5. TF-IDF
vectorizer = TfidfVectorizer()

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)


# 6. Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

predictions = model.predict(X_test_tfidf)

accuracy = accuracy_score(y_test, predictions)
f1 = f1_score(y_test, predictions, average="macro")

print("\nTF-IDF Accuracy:", accuracy)
print("Macro F1 Score:", f1)


# 7. Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(
    y_test,
    predictions,
    labels=["Negative", "Positive"]
))


# 8. Top 10 important words
words = vectorizer.get_feature_names_out()
coefficients = model.coef_[0]

positive_words = coefficients.argsort()[-10:][::-1]
negative_words = coefficients.argsort()[:10]

print("\nTop 10 Positive Words:")
print(words[positive_words])

print("\nTop 10 Negative Words:")
print(words[negative_words])


# 9. Train Word2Vec
sentences = df["tokens"].tolist()

w2v = Word2Vec(
    sentences,
    vector_size=50,
    window=5,
    min_count=1,
    workers=1,
    seed=42,
    epochs=100
)


# 10. Find 5 nearest words
for word in ["product", "service"]:
    print(f"\nSimilar words to {word}:")

    print(w2v.wv.most_similar(
        word, topn=5
    ))


# 11. King - Man + Woman
# This small sentiment dataset does not contain
# these analogy words, so use a pretrained model
# or larger suitable corpus for this requirement.

if all(word in w2v.wv for word in ["king", "man", "woman"]):
    result = w2v.wv.most_similar(
        positive=["king", "woman"],
        negative=["man"],
        topn=1
    )
    print("\nKing - Man + Woman:", result)
else:
    print("\nKing - Man + Woman: Requires pretrained GloVe vectors or a larger corpus.")


# 12. Create sentence vectors
def sentence_vector(text):
    vectors = [
        w2v.wv[word]
        for word in text.split()
        if word in w2v.wv
    ]

    if len(vectors) == 0:
        return np.zeros(50)

    return np.mean(vectors, axis=0)


X_vectors = np.array([
    sentence_vector(text)
    for text in df["clean_text"]
])


# 13. Split sentence vectors
Xv_train, Xv_test, yv_train, yv_test = train_test_split(
    X_vectors,
    df["label"],
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)


# 14. Train sentence vector classifier
embedding_model = LogisticRegression(max_iter=1000)

embedding_model.fit(Xv_train, yv_train)

embedding_predictions = embedding_model.predict(Xv_test)

embedding_accuracy = accuracy_score(
    yv_test,
    embedding_predictions
)


# 15. Compare results
print("\n----- MODEL COMPARISON -----")

print("TF-IDF Accuracy:", accuracy)
print("TF-IDF Macro F1:", f1)

print("Word2Vec Sentence Accuracy:", embedding_accuracy)

print("\nTask 3 Execution Completed!")
