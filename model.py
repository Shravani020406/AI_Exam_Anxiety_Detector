from transformers import BertTokenizer, BertForSequenceClassification

MODEL_NAME = "bert-base-uncased"

tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

def load_model():

    model = BertForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=3
    )

    return model