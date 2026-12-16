
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

app = FastAPI(title="Customer Sentiment API")

# Load model only once
MODEL_PATH = "Task4_Transformers_API/saved_model"

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.eval()


# Request format
class TextInput(BaseModel):
    text: str


# Prediction endpoint
@app.post("/predict")
def predict(data: TextInput):

    if not data.text.strip():
        raise HTTPException(
            status_code=422,
            detail="Text cannot be empty"
        )

    inputs = tokenizer(
        data.text,
        return_tensors="pt",
        truncation=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(
            outputs.logits, dim=1
        )

    confidence, prediction = torch.max(
        probabilities, dim=1
    )

    label = (
        "Positive" if prediction.item() == 1
        else "Negative"
    )

    return {
        "label": label,
        "confidence": round(confidence.item(), 4)
    }


@app.get("/")
def home():
    return {"message": "Customer Sentiment API is running"}
