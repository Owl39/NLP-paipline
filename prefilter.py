import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

class PreFilterModule:
    def __init__(self, vectorizer):
        # Ініціалізація модуля передфільтрації з переданим векторизатором
        self.vectorizer = vectorizer

    def top_tfidf_indices(self, query, top_k=10):
        # Векторизація запиту за допомогою TF-IDF
        query_vec = self.vectorizer.tfidf_vector(query)
        
        # Обчислення косинусної схожості між запитом і всією матрицею TF-IDF документів
        cosine_sim = cosine_similarity(query_vec, self.vectorizer.tfidf.tfidf_matrix).flatten()
        
        # Повертаємо індекси top_k документів з найвищою схожістю (у порядку спадання) та самі значення схожості
        return np.argsort(cosine_sim)[-top_k:][::-1], cosine_sim
