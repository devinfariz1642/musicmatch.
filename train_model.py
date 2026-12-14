import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

CSV_PATH = "data/spotify_tracks.csv"
MODEL_PATH = "models/musicmatch_model.pth"
FEATURES = ["danceability", "energy", "valence", "tempo", "acousticness"]
INFO = ["track_name", "artists", "track_genre"]

df = pd.read_csv(CSV_PATH)
missing = [c for c in FEATURES + INFO if c not in df.columns]
if missing:
    raise ValueError(f"Kolom tidak ditemukan: {missing}")

df = df.dropna(subset=FEATURES + INFO).copy()
for c in FEATURES:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.dropna(subset=FEATURES)
df = df.drop_duplicates(subset=["track_name", "artists"]).reset_index(drop=True)

scaler = StandardScaler()
X = scaler.fit_transform(df[FEATURES]).astype("float32")

checkpoint = {
    "feature_names": FEATURES,
    "track_name": df["track_name"].astype(str).tolist(),
    "artists": df["artists"].astype(str).tolist(),
    "track_genre": df["track_genre"].astype(str).tolist(),
    "features_scaled": torch.tensor(X),
    "scaler_mean": torch.tensor(scaler.mean_, dtype=torch.float32),
    "scaler_scale": torch.tensor(scaler.scale_, dtype=torch.float32),
    "description": "MusicMatch Cosine Similarity model"
}
torch.save(checkpoint, MODEL_PATH)
print("Model tersimpan:", MODEL_PATH, "| Jumlah lagu:", len(df))
