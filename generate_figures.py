import json
import numpy as np
import matplotlib.pyplot as plt
import os

# load data
with open('data/train.json', 'r') as f:
    train_data = json.load(f)
with open('data/genre_list.json', 'r') as f:
    genre_list = json.load(f)

# count each genre
labels = np.array([item['label'] for item in train_data])
genre_counts = labels.sum(axis=0)

# sort by count
sorted_idx = np.argsort(genre_counts)
sorted_genres = [genre_list[i] for i in sorted_idx]
sorted_counts = genre_counts[sorted_idx]

os.makedirs('figures', exist_ok=True)

# plot
plt.figure(figsize=(10, 8))
plt.barh(sorted_genres, sorted_counts)
plt.xlabel('Count')
plt.title('Genre Distribution (Train Set)')
plt.tight_layout()
plt.savefig('figures/genre_distribution.png')
print("Saved genre_distribution.png")
