# MusicMatch — Tugas Besar Machine Learning Part 3

Website rekomendasi lagu menggunakan Cosine Similarity, PyTorch (.pth), dan Streamlit.

## Dataset
Unduh Spotify Tracks Dataset dari:
https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset

Simpan CSV sebagai `data/spotify_tracks.csv`.

## Membuat model .pth
Jalankan dari folder utama project:
```bash
pip install -r requirements.txt
python train_model.py
```
File `models/musicmatch_model.pth` akan dibuat dari dataset. Untuk tugas yang meminta proses dari Google Colab, unggah CSV ke Colab, jalankan isi `train_model.py` setelah menyesuaikan `CSV_PATH`, lalu unduh:
```python
from google.colab import files
files.download("models/musicmatch_model.pth")
```
Letakkan hasil unduhan ke folder `models/`.

## Menjalankan website
```bash
streamlit run app.py
```

## Upload ke GitHub
Buat repository baru bernama `MusicMatch`, lalu jalankan:
```bash
git init
git add .
git commit -m "Initial MusicMatch web application"
git branch -M main
git remote add origin https://github.com/USERNAME/MusicMatch.git
git push -u origin main
```
Ganti `USERNAME` dengan username GitHub kamu. Jangan upload dataset besar ke GitHub; sertakan petunjuk unduh dataset. File model juga harus diperiksa ukurannya sebelum push.
