
import torch
from transformers import BertTokenizer
from models.bert_model import BERTPhishingClassifier

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_DIR = "checkpoints"

# Load tokenizer
tokenizer = BertTokenizer.from_pretrained(CHECKPOINT_DIR)

# Load model
model = BERTPhishingClassifier()
model.load_state_dict(torch.load(f"{CHECKPOINT_DIR}/bert_phishing.pt", map_location=DEVICE))
model.eval()
model.to(DEVICE)

def predict(text: str):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=512)
    input_ids = inputs["input_ids"].to(DEVICE)
    attention_mask = inputs["attention_mask"].to(DEVICE)

    with torch.no_grad():
        output = model(input_ids, attention_mask)
    
    return output.item()
