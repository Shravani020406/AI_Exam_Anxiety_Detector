from fastapi import FastAPI
from pydantic import BaseModel
import torch
from transformers import BertTokenizer, BertForSequenceClassification

app = FastAPI()

MODEL_PATH = "model/bert_anxiety_model.pt"

tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

model = BertForSequenceClassification.from_pretrained(
    "bert-base-uncased",
    num_labels=3
)

model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device("cpu")))
model.eval()

class InputText(BaseModel):
    text: str

labels = {
    0: "Low Anxiety",
    1: "Medium Anxiety",
    2: "High Anxiety"
}

@app.get("/")
def home():
    return {"message": "AI Exam Anxiety Detector API Running"}

@app.post("/predict")
def predict(data: InputText):

    inputs = tokenizer(
        data.text,
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    outputs = model(**inputs)

    prediction = torch.argmax(outputs.logits)

    return {
        "text": data.text,
        "anxiety_level": labels[prediction.item()]
    }