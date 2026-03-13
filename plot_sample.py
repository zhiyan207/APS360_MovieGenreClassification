from PIL import Image
from torchvision import models, transforms
import matplotlib.pyplot as plt
import torch

img = Image.open('data/Poster/2008/tt0468569/tt0468569.jpg').convert('RGB')

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])
img_normalized = transform(img)
img_normalized_show = img_normalized.permute(1, 2, 0).numpy()

# 提取 ResNet18 中间层特征图
resnet = models.resnet18(weights='IMAGENET1K_V1')
resnet.eval()
with torch.no_grad():
    x = img_normalized.unsqueeze(0)
    x = resnet.conv1(x)
    x = resnet.bn1(x)
    x = resnet.relu(x)
    x = resnet.maxpool(x)
    x = resnet.layer1(x)
    feature_map = x[0].mean(dim=0).numpy()  # 64个通道取均值

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
axes[0].imshow(img)
axes[0].set_title('Original Poster', fontsize=12)
axes[0].axis('off')
axes[1].imshow(img_normalized_show)
axes[1].set_title('After Normalize (224×224)', fontsize=12)
axes[1].axis('off')
axes[2].imshow(feature_map, cmap='viridis')
axes[2].set_title('CNN Feature Map (layer1)', fontsize=12)
axes[2].axis('off')
plt.suptitle('The Dark Knight (2008) - Genres: Action, Crime, Thriller', fontsize=13)
plt.tight_layout()
plt.savefig('figures/sample_training.png', dpi=150)
print("Saved")
