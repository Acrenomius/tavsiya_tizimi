"""
Film Tavsiya Tizimi - Content-Based Filtering
Cosine Similarity + TF-IDF asosida
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler


class FilmTavsiyaTizimi:
    """
    Content-Based Filtering yordamida film tavsiya qiluvchi tizim.
    
    Algoritm:
    1. Film tavsifi va janrlardan TF-IDF vektori yaratiladi
    2. Cosine Similarity orqali o'xshashlik hisoblanadi
    3. Eng o'xshash filmlar qaytariladi
    """

    def __init__(self):
        self.df = None
        self.tfidf_matrix = None
        self.cosine_sim = None
        self.indices = None
        self.vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)

    def dataset_yuklash(self, filepath: str = None) -> pd.DataFrame:
        """
        Datasetni yuklaydi. Agar fayl ko'rsatilmasa, namuna dataset ishlatiladi.
        MovieLens yoki o'z dataset'ingizni ulashingiz mumkin.
        """
        if filepath:
            self.df = pd.read_csv(filepath)
        else:
            # Namuna dataset (MovieLens formatida)
            data = {
                'id': list(range(1, 21)),
                'title': [
                    'Interstellar', 'Inception', 'The Matrix', 'Gravity', 'Arrival',
                    'The Dark Knight', 'Avengers: Endgame', 'John Wick', 'Mad Max: Fury Road',
                    'Parasite', 'The Shawshank Redemption', 'Forrest Gump', 'Pulp Fiction',
                    'Fight Club', 'The Silence of the Lambs', 'Se7en', 'Joker',
                    'Titanic', 'Gladiator', 'The Prestige'
                ],
                'year': [
                    2014, 2010, 1999, 2013, 2016,
                    2008, 2019, 2014, 2015,
                    2019, 1994, 1994, 1994,
                    1999, 1991, 1995, 2019,
                    1997, 2000, 2006
                ],
                'genre': [
                    'Sci-Fi Drama', 'Sci-Fi Thriller', 'Sci-Fi Action', 'Sci-Fi Drama', 'Sci-Fi Drama',
                    'Action Crime', 'Action Sci-Fi', 'Action Thriller', 'Action Sci-Fi',
                    'Drama Thriller', 'Drama Crime', 'Drama Romance', 'Crime Drama',
                    'Drama Thriller', 'Thriller Crime', 'Thriller Crime', 'Drama Crime',
                    'Drama Romance', 'Action Drama', 'Drama Thriller'
                ],
                'rating': [
                    8.7, 8.8, 8.7, 7.7, 7.9,
                    9.0, 8.4, 7.4, 8.1,
                    8.6, 9.3, 8.8, 8.9,
                    8.8, 8.6, 8.6, 8.4,
                    7.9, 8.5, 8.5
                ],
                'description': [
                    'space time wormhole science father love earth future survival Cooper astronaut',
                    'dream mind heist layers time subconscious reality architecture memory',
                    'virtual reality AI future simulation hacker chosen red blue pill machine',
                    'space survival orbit astronaut earth alone disaster debris oxygen',
                    'alien language time communication mother loop humanity linguistics nonlinear',
                    'batman joker gotham crime chaos hero villain dark city mob',
                    'heroes time universe sacrifice team power battle infinity stones avengers',
                    'hitman revenge action dog underworld violence combat assassin gold coins',
                    'desert survival chase dystopia war fuel escape wasteland apocalypse',
                    'class family rich poor deception society korean inequality basement',
                    'prison hope friendship freedom redemption escape life banker wrongly convicted',
                    'life love history running fate simple journey america feathers destiny',
                    'crime dialogue nonlinear hitman redemption dark humor dance robbery',
                    'identity masculinity rules underground mind society chaos split personality',
                    'serial killer FBI psychology fear hunt genius cannibal investigation',
                    'serial killer sins detective dark rain evil crime seven deadly',
                    'society mental failure villain origin poverty chaos comedy stand up',
                    'love ship disaster class tragedy ocean sacrifice historical romance',
                    'roman empire arena revenge honor war freedom gladiator slave general',
                    'magic obsession rival trick sacrifice identity secret duplicate clone'
                ]
            }
            self.df = pd.DataFrame(data)

        print(f"✅ Dataset yuklandi: {len(self.df)} ta film")
        return self.df

    def ma_lumot_tozalash(self) -> pd.DataFrame:
        """
        Ma'lumotlarni tozalash va tayyorlash.
        """
        # Bo'sh qiymatlarni to'ldirish
        self.df['description'] = self.df['description'].fillna('')
        self.df['genre'] = self.df['genre'].fillna('')
        self.df['rating'] = self.df['rating'].fillna(self.df['rating'].mean())

        # Katta-kichik harfni birlashtirish
        self.df['genre'] = self.df['genre'].str.lower()
        self.df['title_lower'] = self.df['title'].str.lower()

        # Kombinatsiya maydoni: genre + description (janrga ko'proq og'irlik)
        self.df['combined_features'] = (
            self.df['genre'] + ' ' +
            self.df['genre'] + ' ' +  # Janrni ikki marta qo'shamiz (og'irlik uchun)
            self.df['description']
        )

        print("✅ Ma'lumotlar tozalandi")
        return self.df

    def model_qurish(self):
        """
        TF-IDF vektorizatsiya va Cosine Similarity matritsasini hisoblash.
        
        TF-IDF (Term Frequency-Inverse Document Frequency):
        - TF: so'z hujjatda necha marta uchraydi
        - IDF: so'z barcha hujjatlarda qanchalik kam uchraydi
        - TF-IDF = TF × IDF (muhim so'zlarga yuqori og'irlik)
        """
        print("🔄 TF-IDF vektorizatsiya...")
        self.tfidf_matrix = self.vectorizer.fit_transform(self.df['combined_features'])

        print(f"   Vektorizatsiya o'lchamlari: {self.tfidf_matrix.shape}")
        print(f"   ({self.tfidf_matrix.shape[0]} film × {self.tfidf_matrix.shape[1]} so'z)")

        print("🔄 Cosine Similarity hisoblanmoqda...")
        self.cosine_sim = cosine_similarity(self.tfidf_matrix, self.tfidf_matrix)

        # Indeks (title → qator raqami)
        self.indices = pd.Series(self.df.index, index=self.df['title_lower'])

        print("✅ Model tayyor!")
        print(f"   Cosine Similarity matritsa: {self.cosine_sim.shape}")

    def tavsiya_qilish(self, film_nomi: str, n: int = 5) -> pd.DataFrame:
        """
        Berilgan film asosida n ta tavsiya qaytaradi.
        
        Args:
            film_nomi: Film nomi (katta-kichik harfga sezgir emas)
            n: Tavsiyalar soni (default: 5)
        
        Returns:
            Tavsiya qilingan filmlar DataFrame
        """
        film_nomi_lower = film_nomi.lower()

        # Filmni topish
        if film_nomi_lower not in self.indices:
            # Qisman qidirish
            topildi = [t for t in self.indices.index if film_nomi_lower in t]
            if topildi:
                film_nomi_lower = topildi[0]
                print(f"ℹ️  '{film_nomi}' o'rniga '{self.indices[film_nomi_lower]}' topildi")
            else:
                print(f"❌ '{film_nomi}' topilmadi!")
                print(f"   Mavjud filmlar: {list(self.df['title'])}")
                return pd.DataFrame()

        idx = self.indices[film_nomi_lower]
        if isinstance(idx, pd.Series):
            idx = idx.iloc[0]

        # O'xshashlik ballari
        sim_scores = list(enumerate(self.cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:n+1]  # O'zini chiqarib tashlash

        movie_indices = [i[0] for i in sim_scores]
        scores = [round(i[1] * 100, 1) for i in sim_scores]

        result = self.df.iloc[movie_indices][['title', 'year', 'genre', 'rating']].copy()
        result['o_xshashlik_%'] = scores

        return result.reset_index(drop=True)

    def bir_necha_film_asosida(self, film_nomlari: list, n: int = 5) -> pd.DataFrame:
        """
        Bir necha film asosida tavsiya (vektor o'rtachalash).
        
        Args:
            film_nomlari: Film nomlari ro'yxati
            n: Tavsiyalar soni
        
        Returns:
            Tavsiya qilingan filmlar DataFrame
        """
        vektorlar = []
        for nom in film_nomlari:
            nom_lower = nom.lower()
            if nom_lower in self.indices:
                idx = self.indices[nom_lower]
                if isinstance(idx, pd.Series):
                    idx = idx.iloc[0]
                vektorlar.append(self.tfidf_matrix[idx].toarray())

        if not vektorlar:
            print("❌ Hech bir film topilmadi!")
            return pd.DataFrame()

        # O'rtacha vektor
        avg_vector = np.mean(vektorlar, axis=0)
        sim_scores = cosine_similarity(avg_vector, self.tfidf_matrix)[0]

        # Tanlangan filmlarni chiqarib tashlash
        tanlangan_indekslar = set()
        for nom in film_nomlari:
            nom_lower = nom.lower()
            if nom_lower in self.indices:
                idx = self.indices[nom_lower]
                if isinstance(idx, pd.Series):
                    tanlangan_indekslar.update(idx.tolist())
                else:
                    tanlangan_indekslar.add(idx)

        sim_with_idx = [(i, s) for i, s in enumerate(sim_scores) if i not in tanlangan_indekslar]
        sim_with_idx = sorted(sim_with_idx, key=lambda x: x[1], reverse=True)[:n]

        movie_indices = [i[0] for i in sim_with_idx]
        scores = [round(i[1] * 100, 1) for i in sim_with_idx]

        result = self.df.iloc[movie_indices][['title', 'year', 'genre', 'rating']].copy()
        result['o_xshashlik_%'] = scores

        return result.reset_index(drop=True)

    def model_baholash(self) -> dict:
        """
        Modelni baholash metrikalarini hisoblaydi.
        
        Returns:
            Metrikalar dict: coverage, diversity, avg_similarity
        """
        coverage_count = 0
        total_similarity = 0
        n_tests = len(self.df)

        for _, row in self.df.iterrows():
            recs = self.tavsiya_qilish(row['title'], n=5)
            if not recs.empty:
                coverage_count += 1
                total_similarity += recs['o_xshashlik_%'].mean()

        coverage = round(coverage_count / n_tests * 100, 1)
        avg_sim = round(total_similarity / coverage_count, 1) if coverage_count > 0 else 0

        # Janr xilma-xilligi
        all_genres = set()
        for _, row in self.df.iterrows():
            recs = self.tavsiya_qilish(row['title'], n=5)
            if not recs.empty:
                recs['genre'].str.split().apply(all_genres.update)

        metrics = {
            'coverage_%': coverage,
            'avg_similarity_%': avg_sim,
            'unique_genres_covered': len(all_genres),
            'total_films': len(self.df)
        }
        return metrics