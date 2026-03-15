"""
Streamlit Web Interfeysi - Film Tavsiya Tizimi
Ishga tushirish: streamlit run app.py
"""

import streamlit as st
import pandas as pd
from recommender import FilmTavsiyaTizimi

# ── Sahifa sozlamalari ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="CineMatch — Film Tavsiya Tizimi",
    page_icon="🎬",
    layout="wide"
)

# ── CSS uslublari ───────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.3rem;
    }
    .sub-header {
        color: #888;
        font-size: 1rem;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #f8f9fa;
        border-radius: 12px;
        padding: 1rem 1.5rem;
        border-left: 4px solid #667eea;
    }
    .rec-card {
        background: white;
        border: 1px solid #eee;
        border-radius: 10px;
        padding: 1rem;
        margin-bottom: 0.5rem;
        transition: box-shadow 0.2s;
    }
    .similarity-bar {
        background: #eee;
        border-radius: 4px;
        height: 6px;
        margin-top: 6px;
    }
    .similarity-fill {
        background: linear-gradient(90deg, #667eea, #764ba2);
        height: 6px;
        border-radius: 4px;
    }
    .genre-tag {
        background: #667eea22;
        color: #667eea;
        padding: 2px 10px;
        border-radius: 20px;
        font-size: 0.8rem;
        margin-right: 4px;
    }
    .algo-box {
        background: #f0f4ff;
        border-radius: 10px;
        padding: 1rem;
        border: 1px solid #c7d2fe;
        font-family: monospace;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)


# ── Model cache (bir marta yuklanadi) ───────────────────────────────────────
@st.cache_resource
def model_yuklash():
    tizim = FilmTavsiyaTizimi()
    tizim.dataset_yuklash()
    tizim.ma_lumot_tozalash()
    tizim.model_qurish()
    return tizim


# ── Asosiy dastur ───────────────────────────────────────────────────────────
def main():
    # Sarlavha
    st.markdown('<div class="main-header">🎬 CineMatch</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Content-Based Filtering · TF-IDF · Cosine Similarity</div>',
        unsafe_allow_html=True
    )

    # Model yuklash
    with st.spinner("Model yuklanmoqda..."):
        tizim = model_yuklash()

    # ── Yon panel (sidebar) ─────────────────────────────────────────────────
    with st.sidebar:
        st.header("⚙️ Sozlamalar")

        tavsiya_usuli = st.radio(
            "Tavsiya usuli:",
            ["Bitta film", "Bir necha film"],
            help="Bitta yoki bir necha film asosida tavsiya olish"
        )

        n_tavsiya = st.slider("Tavsiyalar soni:", 1, 10, 5)

        st.divider()
        st.subheader("📊 Dataset ma'lumoti")
        st.metric("Filmlar soni", len(tizim.df))
        st.metric("Vokabular hajmi", tizim.tfidf_matrix.shape[1])
        st.metric("Matritsa o'lchamlari",
                  f"{tizim.tfidf_matrix.shape[0]}×{tizim.tfidf_matrix.shape[1]}")

        st.divider()
        st.caption("💡 TF-IDF + Cosine Similarity yordamida filmlar o'xshashligi hisoblanadi")

    # ── Asosiy kontent ──────────────────────────────────────────────────────
    col1, col2 = st.columns([1, 1.2])

    with col1:
        st.subheader("🎯 Film tanlash")

        film_nomlari = sorted(tizim.df['title'].tolist())

        if tavsiya_usuli == "Bitta film":
            tanlangan = st.selectbox("Film tanlang:", film_nomlari, index=0)
            tanlangan_list = [tanlangan]
        else:
            tanlangan_list = st.multiselect(
                "Bir necha film tanlang (2-5 ta):",
                film_nomlari,
                default=film_nomlari[:2],
                max_selections=5
            )

        # Tanlangan film ma'lumoti
        if tanlangan_list:
            for nom in tanlangan_list:
                film_info = tizim.df[tizim.df['title'] == nom].iloc[0]
                st.markdown(f"""
                <div class="metric-card">
                    <strong>{film_info['title']}</strong> ({film_info['year']})<br>
                    <span class="genre-tag">{film_info['genre'].replace(' ', '</span><span class="genre-tag">')}</span><br>
                    ⭐ {film_info['rating']}
                </div>
                """, unsafe_allow_html=True)
                st.write("")

        # Tavsiya tugmasi
        tavsiya_btn = st.button("🔍 Tavsiya olish", type="primary", use_container_width=True)

    with col2:
        st.subheader("🌟 Tavsiyalar")

        if tavsiya_btn and tanlangan_list:
            with st.spinner("Analizlanmoqda..."):
                if len(tanlangan_list) == 1:
                    recs = tizim.tavsiya_qilish(tanlangan_list[0], n=n_tavsiya)
                else:
                    recs = tizim.bir_necha_film_asosida(tanlangan_list, n=n_tavsiya)

            if not recs.empty:
                for i, row in recs.iterrows():
                    sim = row['o_xshashlik_%']
                    bar_width = int(sim)
                    genres = row['genre'].split()

                    genre_html = " ".join([
                        f'<span class="genre-tag">{g.capitalize()}</span>'
                        for g in genres
                    ])

                    st.markdown(f"""
                    <div class="rec-card">
                        <div style="display:flex; justify-content:space-between; align-items:flex-start;">
                            <div>
                                <strong>{i+1}. {row['title']}</strong> ({row['year']})<br>
                                {genre_html}
                            </div>
                            <div style="text-align:right;">
                                ⭐ {row['rating']}<br>
                                <small style="color:#667eea; font-weight:600;">{sim}% o'xshash</small>
                            </div>
                        </div>
                        <div class="similarity-bar">
                            <div class="similarity-fill" style="width:{bar_width}%;"></div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.warning("Tavsiya topilmadi.")
        else:
            st.info("👈 Film tanlang va 'Tavsiya olish' tugmasini bosing")

    # ── Algoritm tushuntirishi ──────────────────────────────────────────────
    st.divider()
    st.subheader("🧮 Algoritm ishlash tartibi")

    a1, a2, a3, a4 = st.columns(4)
    with a1:
        st.markdown("**1️⃣ Dataset**")
        st.markdown("Film nomi, janr, tavsif, reyting ma'lumotlari yuklanadi")
    with a2:
        st.markdown("**2️⃣ TF-IDF**")
        st.markdown("Har bir film uchun so'z chastotasi vektori yaratiladi")
    with a3:
        st.markdown("**3️⃣ Cosine Similarity**")
        st.markdown("Filmlar vektorlari orasidagi burchak o'lchanadi")
    with a4:
        st.markdown("**4️⃣ Natija**")
        st.markdown("Eng o'xshash filmlar saralanib ko'rsatiladi")

    # ── Barcha filmlar jadvali ──────────────────────────────────────────────
    with st.expander("📋 Barcha filmlarni ko'rish"):
        display_df = tizim.df[['title', 'year', 'genre', 'rating']].copy()
        display_df.columns = ['Film nomi', 'Yil', 'Janr', 'Reyting']
        display_df = display_df.sort_values('Reyting', ascending=False).reset_index(drop=True)
        st.dataframe(display_df, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()