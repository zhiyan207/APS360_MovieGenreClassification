import pandas as pd
import os
import json
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# load & filter csv
df = pd.read_csv('data/TMDB_all_movies.csv')
print(f"Original dataset size: {len(df)}")
df = df.dropna(subset=['imdb_id', 'overview', 'genres'])
print(f"After filtering: {len(df)}")

# scan poster paths
poster_dir = 'data/Poster'
poster_dict = {}

for year in os.listdir(poster_dir):
    year_path = os.path.join(poster_dir, year)
    if not os.path.isdir(year_path):
        continue
    for imdb_id in os.listdir(year_path):
        imdb_path = os.path.join(year_path, imdb_id)
        if not os.path.isdir(imdb_path):
            continue
        for file in os.listdir(imdb_path):
            if file.endswith('.jpg'):
                poster_dict[imdb_id] = os.path.join(imdb_path, file)

print(f"Total posters found: {len(poster_dict)}")

# match poster + metadata
df = df[df['imdb_id'].isin(poster_dict.keys())]
print(f"Movies with both poster and metadata: {len(df)}")

# unique genres
all_genres = set()
for genres_str in df['genres']:
    genres = [g.strip() for g in genres_str.split(',')]
    all_genres.update(genres)

all_genres = sorted(all_genres)
print(f"Total genres: {len(all_genres)}")
print(all_genres)

# genre -> idx
genre_to_idx = {g: i for i, g in enumerate(all_genres)}

# multi-hot encoding
def genres_to_multihot(genres_str, genre_to_idx):
    vector = [0] * len(genre_to_idx)
    for g in genres_str.split(','):
        g = g.strip()
        if g in genre_to_idx:
            vector[genre_to_idx[g]] = 1
    return vector

# generate labels
genre_labels = [genres_to_multihot(g, genre_to_idx) for g in df['genres']]
print(f"Example label: {genre_labels[0]}")

# 80/10/10 split
df_train, df_temp, labels_train, labels_temp = train_test_split(
    df, genre_labels, test_size=0.2, random_state=42
)

df_val, df_test, labels_val, labels_test = train_test_split(
    df_temp, labels_temp, test_size=0.5, random_state=42
)

print(f"Train: {len(df_train)}, Val: {len(df_val)}, Test: {len(df_test)}")

# save splits to json
def build_dataset(df, labels, poster_dict):
    data = []
    for (_, row), label in zip(df.iterrows(), labels):
        data.append({
            'image_path': poster_dict[row['imdb_id']],
            'overview': row['overview'],
            'label': label
        })
    return data

train_data = build_dataset(df_train, labels_train, poster_dict)
val_data = build_dataset(df_val, labels_val, poster_dict)
test_data = build_dataset(df_test, labels_test, poster_dict)

with open('data/train.json', 'w') as f:
    json.dump(train_data, f)
with open('data/val.json', 'w') as f:
    json.dump(val_data, f)
with open('data/test.json', 'w') as f:
    json.dump(test_data, f)

print(f"Saved - Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")

# save genre list
with open('data/genre_list.json', 'w') as f:
    json.dump(all_genres, f)
print(f"Genre list saved: {all_genres}")