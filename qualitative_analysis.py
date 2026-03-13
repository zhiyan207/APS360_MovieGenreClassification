import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image, ImageFilter
import json
import numpy as np
import matplotlib.pyplot as plt

# load genre list
with open('data/genre_list.json', 'r') as f:
    genre_list = json.load(f)
num_genres = len(genre_list)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# load baseline model
baseline = models.resnet18(weights=None)
baseline.fc = nn.Linear(baseline.fc.in_features, num_genres)
baseline.load_state_dict(torch.load('baseline_model.pth', map_location=device))
baseline = baseline.to(device)
baseline.eval()

# load multimodal model
class MultimodalModel(nn.Module):
    def __init__(self, num_genres):
        super().__init__()
        self.resnet = models.resnet18(weights=None)
        self.resnet.fc = nn.Identity()
        self.fc = nn.Linear(512 + 768, num_genres)

    def forward(self, image, text_feat):
        img_feat = self.resnet(image)
        combined = torch.cat([img_feat, text_feat], dim=1)
        return self.fc(combined)

multimodal = MultimodalModel(num_genres)
multimodal.load_state_dict(torch.load('multimodal_model.pth', map_location=device))
multimodal = multimodal.to(device)
multimodal.eval()

def predict_genres(logits, genre_list, threshold=0.5):
    probs = torch.sigmoid(logits)
    preds = (probs > threshold).squeeze().cpu().numpy()
    return [genre_list[i] for i in range(len(genre_list)) if preds[i]]

# load val data and text features
with open('data/val.json', 'r') as f:
    val_data = json.load(f)
val_text_features = np.load('data/val_text_features.npy')

# image transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# find examples where multimodal is better than baseline
candidates = []

from tqdm import tqdm
for idx in tqdm(range(len(val_data)), desc="Finding good samples"):
    item = val_data[idx]
    true_label = np.array(item['label'])

    img = Image.open(item['image_path']).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)
    text_feat = torch.tensor(val_text_features[idx]).unsqueeze(0).float().to(device)

    with torch.no_grad():
        base_pred = (torch.sigmoid(baseline(img_tensor)).squeeze().cpu().numpy() > 0.5).astype(int)
        multi_pred = (torch.sigmoid(multimodal(img_tensor, text_feat)).squeeze().cpu().numpy() > 0.5).astype(int)

    base_errors = np.sum(base_pred != true_label)
    multi_errors = np.sum(multi_pred != true_label)

    if multi_errors < base_errors:
        candidates.append((idx, base_errors - multi_errors))

# sort by improvement, pick top 6
candidates.sort(key=lambda x: x[1], reverse=True)
indices = [c[0] for c in candidates[:3]]
print(f"Found {len(candidates)} examples where multimodal is better")

# plot
fig, axes = plt.subplots(1, 3, figsize=(10, 4))

for i, idx in enumerate(indices):
    item = val_data[idx]

    img = Image.open(item['image_path']).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)
    text_feat = torch.tensor(val_text_features[idx]).unsqueeze(0).float().to(device)

    true_genres = [genre_list[j] for j in range(num_genres) if item['label'][j] == 1]

    with torch.no_grad():
        baseline_genres = predict_genres(baseline(img_tensor), genre_list)
        multi_genres = predict_genres(multimodal(img_tensor, text_feat), genre_list)

    display_img = Image.open(item['image_path']).convert('RGB').filter(ImageFilter.SHARPEN)
    axes[i].imshow(display_img)
    axes[i].axis('off')
    import textwrap
    max_chars = 22
    def fmt(label, genres):
        g = ', '.join(genres) if genres else 'None'
        first = label + g
        lines = textwrap.wrap(first, width=max_chars, subsequent_indent=' ' * len(label))
        return '\n'.join(lines)

    label_text = fmt('True:  ', true_genres) + '\n' + fmt('Base:  ', baseline_genres) + '\n' + fmt('Multi: ', multi_genres)
    axes[i].text(0.0, -0.05, label_text, transform=axes[i].transAxes,
                 fontsize=7, ha='left', va='top', linespacing=1.4,
                 family='monospace')

plt.subplots_adjust(wspace=0.1, bottom=0.35)
plt.savefig('figures/qualitative_analysis.png', dpi=200, bbox_inches='tight')
print("Saved qualitative_analysis.png")
