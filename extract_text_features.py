from transformers import DistilBertTokenizer, DistilBertModel
import torch
import json
import numpy as np
from tqdm import tqdm

# load distilbert
tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
model = DistilBertModel.from_pretrained('distilbert-base-uncased')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
model.eval()

# extract [CLS] features
def extract_features(texts, tokenizer, model, device, batch_size=32):
    all_features = []

    for i in tqdm(range(0, len(texts), batch_size)):
        batch = texts[i:i+batch_size]
        inputs = tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors='pt')
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)

        cls_features = outputs.last_hidden_state[:, 0, :]
        all_features.append(cls_features.cpu().numpy())

    return np.concatenate(all_features)

# process each split
for split in ['train', 'val', 'test']:
    with open(f'data/{split}.json', 'r') as f:
        data = json.load(f)

    texts = [item['overview'] for item in data]
    print(f"Extracting {split} features ({len(texts)} texts)...")

    features = extract_features(texts, tokenizer, model, device)
    np.save(f'data/{split}_text_features.npy', features)
    print(f"Saved {split}_text_features.npy, shape: {features.shape}")
