from transformers import (
    AutoTokenizer,
    pipeline
)

model_name = "distilbert-base-uncased"

tokenizer = AutoTokenizer.from_pretrained(model_name)

print("DistilBERT Tokenizer Loaded Successfully")

# Two sample sentences
sentences = [
    "The customer is very happy with the service.",
    "The product quality is very poor."
]

# Tokenize sentences
tokens = tokenizer(
    sentences,
    padding=True,
    truncation=True
)

print("\nTokens:")
for sentence in sentences:
    print(tokenizer.tokenize(sentence))

print("\nInput IDs:")
print(tokens["input_ids"])

print("\nAttention Mask:")
print(tokens["attention_mask"])

# Sentiment Analysis
sentiment = pipeline("sentiment-analysis")

sentences = [
    "I am very happy with this product.",
    "The customer service is excellent.",
    "I am disappointed with the quality."
]

print("\nSentiment Analysis Results:")

for sentence in sentences:
    result = sentiment(sentence)
    print(sentence, ":", result)

    # Named Entity Recognition
ner = pipeline(
    "ner",
    aggregation_strategy="simple"
)

sentences = [
    "Sundar Pichai works at Google.",
    "Microsoft is located in the United States.",
    "Elon Musk founded Tesla."
]

print("\nNER Results:")

for sentence in sentences:
    result = ner(sentence)
    print(sentence, ":", result)