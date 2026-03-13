from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
import torch

img = Image.open('data/Poster/2008/tt0468569/tt0468569.jpg').convert('RGB')

transform_resize = transforms.Resize((224, 224))
transform_full = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

img_resized = transform_resize(img)
img_normalized = transform_full(img)
img_normalized_show = img_normalized.permute(1, 2, 0).numpy()

fig, axes = plt.subplots(1, 2, figsize=(8, 4))
axes[0].imshow(img_resized)
axes[0].set_title('Resized (224x224)', fontsize=12)
axes[0].axis('off')
axes[1].imshow(img_normalized_show)
axes[1].set_title('After Normalization', fontsize=12)
axes[1].axis('off')
plt.suptitle('The Dark Knight (2008) - Genres: Action, Crime, Thriller', fontsize=13)
plt.tight_layout()
plt.savefig('figures/sample_training.png', dpi=150)
print("Saved")