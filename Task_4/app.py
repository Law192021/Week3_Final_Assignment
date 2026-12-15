from fastapi import FastAPI
from pydantic import BaseModel, Field
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
app = FastAPI()
@app.get("/")
def home():
    return {"message": "Customer Support Ticket Classifier API is running"}
tokenizer = AutoTokenizer.from_pretrained("distilbert_ticket_model")
model = AutoModelForSequenceClassification.from_pretrained("distilbert_ticket_model")
model.eval()
labels = ["Account", "Login", "Payment", "Technical"]
class TextInput(BaseModel):
    text: str = Field(..., min_length=1)
@app.post("/predict")
def predict(data: TextInput):
    inputs = tokenizer(data.text, return_tensors="pt", truncation=True)
    with torch.no_grad():
        outputs = model(**inputs)
    probabilities = torch.softmax(outputs.logits, dim=1)[0]
    index = int(torch.argmax(probabilities))
    return {
        "label": labels[index],
        "confidence": float(probabilities[index])
    }
