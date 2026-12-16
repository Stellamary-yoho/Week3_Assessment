import time
import pandas as pd
import numpy as np

from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score


# 1. Load Task 3 dataset
df = pd.read_csv("Task3_NLP_Baseline/dataset.csv")

df["label"] = df["label"].map({
    "Negative": 0,
    "Positive": 1
})

train_df, test_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df["label"]
)

train_data = Dataset.from_pandas(
    train_df[["text", "label"]].reset_index(drop=True)
)

test_data = Dataset.from_pandas(
    test_df[["text", "label"]].reset_index(drop=True)
)


# 2. Load DistilBERT tokenizer
model_name = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)


# 3. Tokenize text
def tokenize_data(data):
    return tokenizer(
        data["text"],
        truncation=True,
        max_length=128
    )


train_data = train_data.map(
    tokenize_data, batched=True
)

test_data = test_data.map(
    tokenize_data, batched=True
)

train_data = train_data.remove_columns(["text"])
test_data = test_data.remove_columns(["text"])

collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)


# 4. Load classification model
model = AutoModelForSequenceClassification.from_pretrained(
    model_name,
    num_labels=2
)


# 5. Calculate accuracy and F1
def calculate_metrics(result):
    predictions = np.argmax(result.predictions, axis=1)

    return {
        "accuracy": accuracy_score(
            result.label_ids, predictions
        ),
        "f1": f1_score(
            result.label_ids, predictions,
            average="macro"
        )
    }


# 6. Training settings
training_args = TrainingArguments(
    output_dir="Task4_Transformers_API/results",
    num_train_epochs=2,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=8,
    eval_strategy="epoch",
    save_strategy="epoch",
    logging_steps=10,
    report_to="none"
)


# 7. Create Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_data,
    eval_dataset=test_data,
    data_collator=collator,
    compute_metrics=calculate_metrics
)


# 8. Fine-tune model
print("Starting DistilBERT Training...")

trainer.train()


# 9. Evaluate model
results = trainer.evaluate()

print("\nFine-tuning Results:")
print("Accuracy:", results["eval_accuracy"])
print("Macro F1:", results["eval_f1"])


# 10. Save trained model
trainer.save_model(
    "Task4_Transformers_API/saved_model"
)

tokenizer.save_pretrained(
    "Task4_Transformers_API/saved_model"
)

print("\nDistilBERT Model Saved Successfully!")
