
import os
import streamlit as st
import torch
import torch.nn.functional as F

st.set_page_config(
    page_title="MusicMatch",
    page_icon="🎧",
    layout="centered"
)

# =========================
# CUSTOM DESIGN
# =========================
st.markdown("""
<style>

/* Background utama */
.stApp {
    background: linear-gradient(135deg, #0B1120, #111827, #17152B);
    color: #F8FAFC;
}

/* Area konten */
.block-container {
    max-width: 900px;
    padding-top: 3rem;
    padding-bottom: 3rem;
}

/* Judul */
h1 {
    color: #FFFFFF !important;
    font-size: 48px !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #E9D5FF !important;
}

/* Teks */
p, label, .stMarkdown {
    color: #D1D5DB;
}

/* Caption */
.stCaption {
    color: #22D3EE !important;
}

/* Input pencarian */
div[data-baseweb="input"] {
    background-color: #1E293B;
    border: 1px solid #475569;
    border-radius: 12px;
}

div[data-baseweb="input"] input {
    color: #FFFFFF !important;
}

/* Dropdown */
div[data-baseweb="select"] > div {
    background-color: #1E293B;
    border: 1px solid #8B5CF6;
    border-radius: 12px;
    color: white;
}

/* Tombol */
.stButton > button {
    background: linear-gradient(90deg, #7C3AED, #2563EB);
    color: white !important;
    border: none;
    border-radius: 12px;
    padding: 12px 24px;
    font-weight: 700;
    transition: 0.3s;
    width: 100%;
}

.stButton > button:hover {
    background: linear-gradient(90deg, #6D28D9, #0891B2);
    border: none;
    transform: translateY(-2px);
}

/* Notifikasi */
div[data-testid="stAlert"] {
    background-color: #172033;
    border-radius: 12px;
    border: 1px solid #334155;
    color: white;
}

/* Card rekomendasi */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #172033;
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 10px;
}

/* Expander */
div[data-testid="stExpander"] {
    background-color: #172033;
    border: 1px solid #475569;
    border-radius: 12px;
}

/* Garis pemisah */
hr {
    border-color: #334155;
}

/* Link */
a {
    color: #22D3EE !important;
}

/* Teks dalam pilihan dropdown */
div[role="listbox"] {
    background-color: #1E293B;
}

div[role="option"] {
    color: white;
}

/* Sidebar jika digunakan */
section[data-testid="stSidebar"] {
    background-color: #111827;
}

</style>
""", unsafe_allow_html=True)


# =========================
# HEADER
# =========================
st.title("🎧 MusicMatch")
st.caption("DISCOVER MUSIC • FIND YOUR MATCH")

st.markdown("""
<div style="
    background: linear-gradient(120deg, #312E81, #581C87);
    padding: 22px;
    border-radius: 16px;
    margin-bottom: 25px;
    border: 1px solid #7C3AED;
">
    <h3 style="color:white; margin:0;">
        Temukan Musik yang Sesuai dengan Selera Kamu
    </h3>
    <p style="color:#E9D5FF; margin-top:10px;">
        Dapatkan rekomendasi lagu berdasarkan kemiripan karakteristik musik.
    </p>
</div>
""", unsafe_allow_html=True)


# =========================
# LOAD MODEL
# =========================
MODEL_PATH = "models/musicmatch_model.pth"

if not os.path.exists(MODEL_PATH):
    st.error(
        "Model belum ditemukan. Simpan musicmatch_model.pth "
        "ke folder models/."
    )
    st.stop()


@st.cache_resource
def load_model(path):
    return torch.load(
        path,
        map_location="cpu",
        weights_only=False
    )


model = load_model(MODEL_PATH)

X = model["features_scaled"].float()
names = model["track_name"]
artists = model["artists"]
genres = model["track_genre"]

st.success(f"Model berhasil dimuat: {len(names):,} lagu.")


# =========================
# SEARCH MUSIC
# =========================
st.markdown("### 🔎 Cari Lagu Favorit")

query = st.text_input(
    "Cari judul lagu atau penyanyi",
    placeholder="Contoh: Love atau Taylor Swift"
)

top_n = st.selectbox(
    "Jumlah rekomendasi",
    [5, 10, 15],
    index=0
)


# =========================
# RECOMMENDATION
# =========================
if query:
    q = query.lower()

    found = [
        i for i, (n, a) in enumerate(zip(names, artists))
        if q in n.lower() or q in a.lower()
    ]

    if found:
        labels = [
            f"{names[i]} — {artists[i]}"
            for i in found[:300]
        ]

        chosen = st.selectbox(
            "Pilih lagu yang ingin dijadikan referensi",
            labels
        )

        idx = found[labels.index(chosen)]

        if st.button("🎵 Tampilkan Rekomendasi", type="primary"):

            sims = F.cosine_similarity(
                X[idx].unsqueeze(0),
                X,
                dim=1
            )

            sims[idx] = -1

            scores, ids = torch.topk(
                sims,
                k=min(top_n, len(names) - 1)
            )

            st.markdown("---")

            st.markdown("### 🎧 Lagu Pilihan")

            st.markdown(f"""
            <div style="
                background:#312E81;
                padding:18px;
                border-radius:14px;
                border:1px solid #8B5CF6;
            ">
                <h3 style="color:white;margin:0;">
                    {names[idx]}
                </h3>
                <p style="color:#C4B5FD;margin-bottom:0;">
                    {artists[idx]}
                </p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("### ✨ Rekomendasi Lagu")

            for rank, (i, score) in enumerate(
                zip(ids.tolist(), scores.tolist()), 1
            ):

                with st.container(border=True):

                    st.markdown(
                        f"**{rank}. {names[i]}**"
                    )

                    st.write(
                        f"🎤 {artists[i]} · 🎼 {genres[i]}"
                    )

                    st.progress(
                        max(0.0, min(1.0, float(score)))
                    )

                    st.caption(
                        f"Nilai kemiripan: {score:.4f}"
                    )

    else:
        st.warning(
            "Lagu tidak ditemukan. Coba kata kunci lain."
        )


# =========================
# ABOUT
# =========================
st.markdown("---")

with st.expander("ℹ️ Tentang MusicMatch"):

    st.write(
        "MusicMatch merupakan aplikasi rekomendasi lagu "
        "berdasarkan kemiripan karakteristik musik."
    )

    st.write(
        "Fitur yang digunakan: danceability, energy, "
        "valence, tempo, dan acousticness."
    )

    st.write(
        "Metode rekomendasi: Cosine Similarity."
    )

    st.write(
        "Aplikasi menggunakan metadata dataset dan tidak "
        "memutar audio lagu."
    )

st.markdown("""
<div style="text-align:center; padding:20px; color:#64748B;">
    🎧 MusicMatch | Discover Music, Find Your Match
</div>
""", unsafe_allow_html=True)
