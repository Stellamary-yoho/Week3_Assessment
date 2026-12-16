
import pandas as pd
import time
import re
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from transformers import pipeline


# Get project folders
BASE_DIR = Path(__file__).resolve().parent.parent
TASK4_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "Task3_NLP_Baseline" / "dataset.csv"
MODEL_PATH = TASK4_DIR / "saved_model"
TIME_PATH = TASK4_DIR / "training_time.txt"
OUTPUT_PATH = TASK4_DIR / "comparison.csv"


# Step 1: Load dataset
print("Loading dataset...")

df = pd.read_csv(DATASET_PATH)

df = df.dropna(subset=["text", "label"])

X = df["text"].astype(str)
y = df["label"].astype(str).str.strip()

# Step 2: Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Step 3: Train TF-IDF model
print("\nTraining TF-IDF model...")

start_time = time.time()

vectorizer = TfidfVectorizer(max_features=5000)

X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

tfidf_model = LogisticRegression(max_iter=1000)

tfidf_model.fit(X_train_tfidf, y_train)

tfidf_training_time = time.time() - start_time


# Step 4: Evaluate TF-IDF model
start_time = time.time()

tfidf_predictions = tfidf_model.predict(X_test_tfidf)

tfidf_inference_time = time.time() - start_time

tfidf_accuracy = accuracy_score(y_test, tfidf_predictions)

tfidf_f1 = f1_score(
    y_test,
    tfidf_predictions,
    average="macro"
)


# Step 5: Load fine-tuned DistilBERT model
print("\nLoading DistilBERT model...")

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Saved model not found: {MODEL_PATH}. "
        "Run fine_tune.py first."
    )

classifier = pipeline(
    "text-classification",
    model=str(MODEL_PATH),
    tokenizer=str(MODEL_PATH),
    device=-1
)


# Step 6: Read DistilBERT training time
bert_training_time = "Not recorded"

if TIME_PATH.exists():
    with open(TIME_PATH, "r") as file:
        time_content = file.read().strip()

    numbers = re.findall(r"\d+(?:\.\d+)?", time_content)

    if numbers:
        bert_training_time = float(numbers[-1])

print("DistilBERT training time:", bert_training_time)


# Step 7: Predict using DistilBERT
print("\nPredicting with DistilBERT...")

start_time = time.time()

bert_outputs = classifier(
    X_test.tolist(),
    batch_size=16,
    truncation=True
)

bert_inference_time = time.time() - start_time


# Step 8: Convert predictions into labels
bert_predictions = []

for output in bert_outputs:

    predicted_label = output["label"]

    if predicted_label in y.unique():
        bert_predictions.append(predicted_label)

    elif predicted_label.upper() == "LABEL_1":
        bert_predictions.append("Positive")

    elif predicted_label.upper() == "LABEL_0":
        bert_predictions.append("Negative")

    else:
        bert_predictions.append(predicted_label)


# Step 9: Evaluate DistilBERT
bert_accuracy = accuracy_score(
    y_test,
    bert_predictions
)

bert_f1 = f1_score(
    y_test,
    bert_predictions,
    average="macro"
)


# Step 10: Create comparison table
results = pd.DataFrame({

    "Model": [
        "TF-IDF + Logistic Regression",
        "DistilBERT"
    ],

    "Accuracy": [
        tfidf_accuracy,
        bert_accuracy
    ],

    "Macro F1": [
        tfidf_f1,
        bert_f1
    ],

    "Training Time (seconds)": [
        tfidf_training_time,
        bert_training_time
    ],

    "Inference Time (seconds)": [
        tfidf_inference_time,
        bert_inference_time
    ]

})


# Step 11: Save comparison results
results.to_csv(OUTPUT_PATH, index=False)


# Step 12: Display results
print("\n========== MODEL COMPARISON ==========")

print(results.to_string(index=False))

print("\nComparison completed successfully!")

print("Results saved to:", OUTPUT_PATH)
