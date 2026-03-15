"""
Film Tavsiya Tizimi - Asosiy ishga tushirish skripti
Terminolda ishlatish: python main.py
"""

from recommender import FilmTavsiyaTizimi


def chiziq(n=55):
    print("─" * n)


def main():
    print()
    print("🎬  CineMatch — Film Tavsiya Tizimi")
    print("    Content-Based Filtering · TF-IDF · Cosine Similarity")
    chiziq()

    # ── 1. Dataset yuklash ───────────────────────────────────────────────
    print("\n📂 1-BOSQICH: Dataset yuklash")
    chiziq()
    tizim = FilmTavsiyaTizimi()
    df = tizim.dataset_yuklash()
    print(df[['title', 'year', 'genre', 'rating']].to_string(index=False))

    # ── 2. Ma'lumotlarni tozalash ────────────────────────────────────────
    print("\n\n🧹 2-BOSQICH: Ma'lumotlarni tozalash")
    chiziq()
    tizim.ma_lumot_tozalash()
    print("   combined_features namunasi:")
    print(f"   → {df['title'].iloc[0]}: {tizim.df['combined_features'].iloc[0][:80]}...")

    # ── 3. Model qurish ──────────────────────────────────────────────────
    print("\n\n⚙️  3-BOSQICH: Model qurish (TF-IDF + Cosine Similarity)")
    chiziq()
    tizim.model_qurish()

    # ── 4. Bitta film asosida tavsiya ────────────────────────────────────
    print("\n\n🎯 4-BOSQICH: Bitta film asosida tavsiya")
    chiziq()

    test_filmlar = ["Interstellar", "The Dark Knight", "Parasite"]

    for film in test_filmlar:
        print(f"\n  🎬 '{film}' filmi uchun tavsiyalar:")
        print("  " + "·" * 45)
        recs = tizim.tavsiya_qilish(film, n=5)
        if not recs.empty:
            for i, row in recs.iterrows():
                bar = "█" * int(row['o_xshashlik_%'] / 5) + "░" * (20 - int(row['o_xshashlik_%'] / 5))
                print(f"  {i+1}. {row['title']:<32} ⭐{row['rating']}  {row['o_xshashlik_%']:5.1f}% [{bar}]")

    # ── 5. Bir necha film asosida ────────────────────────────────────────
    print("\n\n🎯 5-BOSQICH: Bir necha film asosida tavsiya")
    chiziq()
    kombinatsiya = ["Inception", "The Matrix"]
    print(f"  Tanlangan: {' + '.join(kombinatsiya)}")
    print("  " + "·" * 45)
    recs = tizim.bir_necha_film_asosida(kombinatsiya, n=5)
    if not recs.empty:
        for i, row in recs.iterrows():
            bar = "█" * int(row['o_xshashlik_%'] / 5) + "░" * (20 - int(row['o_xshashlik_%'] / 5))
            print(f"  {i+1}. {row['title']:<32} ⭐{row['rating']}  {row['o_xshashlik_%']:5.1f}% [{bar}]")

    # ── 6. Model baholash ────────────────────────────────────────────────
    print("\n\n📊 6-BOSQICH: Model baholash")
    chiziq()
    print("  Hisoblanyapti...", end="", flush=True)
    metriks = tizim.model_baholash()
    print(" tayyor!\n")
    print(f"  Coverage          : {metriks['coverage_%']}%")
    print(f"  Avg Similarity    : {metriks['avg_similarity_%']}%")
    print(f"  Janrlar qamrovi   : {metriks['unique_genres_covered']} ta unikal janr")
    print(f"  Jami filmlar      : {metriks['total_films']} ta")

    # ── 7. Interaktiv rejim ──────────────────────────────────────────────
    print("\n\n🕹️  INTERAKTIV REJIM")
    chiziq()
    print("  Quyida film nomini kiriting. Chiqish uchun 'q' bosing.\n")

    while True:
        film = input("  Film nomi → ").strip()
        if film.lower() in ('q', 'quit', 'chiqish', ''):
            break
        recs = tizim.tavsiya_qilish(film, n=5)
        if not recs.empty:
            print()
            for i, row in recs.iterrows():
                print(f"    {i+1}. {row['title']} ({row['year']}) — ⭐{row['rating']} — {row['o_xshashlik_%']}% o'xshash")
            print()
        else:
            print("  ⚠️  Film topilmadi. Qayta urinib ko'ring.\n")

    print("\n  ✅ Dastur tugatildi. Streamlit interfeysi uchun: streamlit run app.py\n")
    chiziq()


if __name__ == "__main__":
    main()