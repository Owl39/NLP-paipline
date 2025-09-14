import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Клас для обчислення схожості між запитом і документами на основі TF-IDF
class TFIDFSimilarity:
    def __init__(self, vectorizer):
        # Зберігаємо векторизатор (TF-IDF)
        self.vectorizer = vectorizer

    def get_scores_batch(self, documents, query):
        # Перетворюємо документи у TF-IDF-вектори
        doc_vectors = self.vectorizer.transform(documents)
        # Перетворюємо запит у TF-IDF-вектор
        query_vector = self.vectorizer.transform([query])
        # Обчислюємо косинусну схожість між запитом і кожним документом
        similarities = cosine_similarity(query_vector, doc_vectors).flatten()
        return similarities

# Клас для обчислення семантичної схожості між запитом і документами за допомогою Word2Vec
class Word2VecSimilarity:
    def __init__(self, vectorizer):
        # Зберігаємо векторизатор, який підтримує Word2Vec
        self.vectorizer = vectorizer

    def get_scores_batch(self, documents):
        scores = []
        # Для кожного документа обчислюємо схожість між запитанням і відповіддю
        for doc in documents:
            q_vec = self.vectorizer.word2vec_vector(doc["Question"])  # Вектор запиту
            s_vec = self.vectorizer.word2vec_vector(doc["Sentence"])  # Вектор відповіді
            sim = self._cosine(q_vec, s_vec)  # Косинусна схожість
            scores.append(sim)
        return scores

    def _cosine(self, vec1, vec2):
        # Обчислення косинусної схожості між двома векторами
        return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2) + 1e-10)

# Клас для обчислення семантичних оцінок на основі Word2Vec для вибраних індексів
class SemanticScoringModule:
    def __init__(self, vectorizer):
        # Використовуємо Word2VecSimilarity як основний механізм обчислення схожості
        self.model = Word2VecSimilarity(vectorizer)

    def get_scores(self, query, indices, documents):
        q_vec = self.model.vectorizer.word2vec_vector(query)  # Вектор запиту
        scores = []
        # Обчислюємо схожість лише для документів за заданими індексами
        for i in indices:
            s_vec = self.model.vectorizer.word2vec_vector(documents[i]["Sentence"])  # Вектор відповіді
            score = self.model._cosine(q_vec, s_vec)  # Косинусна схожість
            scores.append(score)
        return scores
