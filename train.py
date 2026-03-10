import torch
from datasets import Dataset
from transformers import Trainer, TrainingArguments
from src.preprocessing import load_dataset
from src.model import load_model, tokenizer

# load dataset
X_train, X_test, y_train, y_test = load_dataset("data/anxiety_dataset.csv")

train_dataset = Dataset.from_dict({
    "text": X_train,
    "label": y_train
})

def tokenize(example):
    return tokenizer(
        example["text"],
        padding="max_length",
        truncation=True
    )

train_dataset = train_dataset.map(tokenize)

model = load_model()

training_args = TrainingArguments(
    output_dir="model",
    learning_rate=2e-5,
    per_device_train_batch_size=4,
    num_train_epochs=3
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset
)

trainer.train()

torch.save(model.state_dict(), "model/bert_anxiety_model.pt")

print("Model training completed and saved")