import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import json
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, accuracy_score
from tqdm import tqdm

# dataset - image + text features + label
class MultimodalDataset(Dataset):
    def __init__(self, json_path, text_features_path):
        with open(json_path, 'r') as f:
            self.data = json.load(f)
        self.text_features = np.load(text_features_path)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        try:
            image = Image.open(item['image_path']).convert('RGB')
            image = self.transform(image)
        except:
            image = torch.zeros(3, 224, 224)
        text_feat = torch.tensor(self.text_features[idx], dtype=torch.float32)
        label = torch.tensor(item['label'], dtype=torch.float32)
        return image, text_feat, label

# multimodal model
class MultimodalModel(nn.Module):
    def __init__(self, num_genres):
        super().__init__()
        self.resnet = models.resnet18(weights='IMAGENET1K_V1')
        for param in self.resnet.parameters():
            param.requires_grad = False
        self.resnet.fc = nn.Identity()

        self.fc = nn.Linear(512 + 768, num_genres)

    def forward(self, image, text_feat):
        img_feat = self.resnet(image)
        combined = torch.cat([img_feat, text_feat], dim=1)
        output = self.fc(combined)
        return output

# genre list
with open('data/genre_list.json', 'r') as f:
    genre_list = json.load(f)
num_genres = len(genre_list)

# dataloaders
train_dataset = MultimodalDataset('data/train.json', 'data/train_text_features.npy')
val_dataset = MultimodalDataset('data/val.json', 'data/val_text_features.npy')

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)

# model, loss, optimizer, device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = MultimodalModel(num_genres).to(device)

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.fc.parameters(), lr=0.001)

# training
num_epochs = 10
train_losses = []
val_losses = []

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0

    for images, text_feats, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
        images = images.to(device)
        text_feats = text_feats.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images, text_feats)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    train_loss = running_loss / len(train_loader)
    train_losses.append(train_loss)

    # val
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for images, text_feats, labels in val_loader:
            images = images.to(device)
            text_feats = text_feats.to(device)
            labels = labels.to(device)
            outputs = model(images, text_feats)
            loss = criterion(outputs, labels)
            val_loss += loss.item()

    val_loss = val_loss / len(val_loader)
    val_losses.append(val_loss)
    print(f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

# save model
torch.save(model.state_dict(), 'multimodal_model.pth')
print("Model saved.")

# plot loss curve
plt.figure(figsize=(10, 6))
plt.plot(range(1, num_epochs + 1), train_losses, label='Train Loss')
plt.plot(range(1, num_epochs + 1), val_losses, label='Val Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Multimodal Model Learning Curve')
plt.legend()
plt.savefig('multimodal_learning_curve.png')
print("Learning curve saved.")

# evaluate
def evaluate(model, data_loader, device):
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, text_feats, labels in data_loader:
            images = images.to(device)
            text_feats = text_feats.to(device)
            outputs = model(images, text_feats)
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()
            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.numpy())

    all_preds = np.concatenate(all_preds)
    all_labels = np.concatenate(all_labels)

    f1_macro = f1_score(all_labels, all_preds, average='macro', zero_division=0)
    f1_micro = f1_score(all_labels, all_preds, average='micro', zero_division=0)
    accuracy = accuracy_score(all_labels, all_preds)

    print(f"F1 Macro: {f1_macro:.4f}")
    print(f"F1 Micro: {f1_micro:.4f}")
    print(f"Accuracy: {accuracy:.4f}")

# test
test_dataset = MultimodalDataset('data/test.json', 'data/test_text_features.npy')
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

print("Test set evaluation:")
evaluate(model, test_loader, device)
