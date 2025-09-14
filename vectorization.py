import numpy as np
import joblib
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoTokenizer, AutoModel

class TextVectorizer:
    def __init__(self, binary, w2v_path=None):
        print("Loading Tf-idf model")
        self.tfidf = TfidfVectorizer()  # Ініціалізація TF-IDF векторайзера
        print("Tf-idf model loaded.")
        self.fitted = False  # Прапорець, чи навчили TF-IDF векторайзер
        self.embedding_dim = 300  # Розмірність векторів Word2Vec

        # Якщо вказаний шлях до моделі Word2Vec, завантажуємо її
        if w2v_path:
            from gensim.models import KeyedVectors
            print("Loading Word2Vec model...")
            self.w2v = KeyedVectors.load_word2vec_format(w2v_path, binary=binary)
            print("Word2Vec model loaded.")
        else:
            self.w2v = None  # Якщо шлях не заданий, Word2Vec відсутній

        # Завантаження BERT-моделі та токенізатора для ембеддингів
        print("Loading BERT model...")
        self.tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
        self.model = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
        self.model.eval()  # Встановлюємо модель у режим оцінки (inference)
        print("BERT model loaded.")

    def fit(self, texts):
        # Навчання TF-IDF на заданих текстах
        self.tfidf.fit(texts)
        self.fitted = True

    def transform(self, texts):
        # Перетворення текстів у TF-IDF вектори
        if not self.fitted:
            raise ValueError("TF-IDF vectorizer not fitted. Call fit() first.")
        return self.tfidf.transform(texts)

    def fit_transform(self, texts):
        # Навчання та трансформація TF-IDF за один крок
        self.fitted = True
        return self.tfidf.fit_transform(texts)

    def tfidf_vector(self, text):
        # Отримання TF-IDF вектору для одного тексту
        return self.transform([text])

    def word2vec_vector(self, text):
        # Отримання середнього вектору Word2Vec для тексту
        if self.w2v is None:
            return np.zeros(self.embedding_dim)  # Якщо Word2Vec відсутній — повертаємо нульовий вектор
        words = text.split()
        vecs = [self.w2v[word] for word in words if word in self.w2v]
        if vecs:
            return np.mean(vecs, axis=0)  # Середній вектор по словах
        else:
            return np.zeros(self.embedding_dim)  # Якщо жодного слова немає у моделі — повертаємо нульовий вектор

    def bert_vector(self, text):
        # Отримання BERT-ембеддингу для тексту методом усереднення по токенах з урахуванням маски уваги
        with torch.no_grad():
            tokens = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
            outputs = self.model(**tokens)
            embeddings = outputs.last_hidden_state
            attention_mask = tokens['attention_mask'].unsqueeze(-1)
            mean_emb = (embeddings * attention_mask).sum(1) / attention_mask.sum(1)
            return mean_emb.squeeze().cpu().numpy()

    # Збереження TF-IDF моделі та стану fitted (Word2Vec зберігається окремо)
    def save(self, path_tfidf, path_w2v=None):
        joblib.dump({'tfidf': self.tfidf, 'fitted': self.fitted}, path_tfidf)
        if path_w2v and self.w2v is not None:
            self.w2v.save(path_w2v)

    @staticmethod
    def load(path, binary):
        # Завантаження TF-IDF та ініціалізація інших моделей
        data = joblib.load(path)
        vectorizer = TextVectorizer(binary)
        vectorizer.tfidf = data['tfidf']
        vectorizer.fitted = data['fitted']

        # Завантаження Word2Vec та BERT
        from gensim.models import KeyedVectors
        vectorizer.w2v = KeyedVectors.load_word2vec_format("models/GoogleNews-vectors-negative300.bin", binary=binary)
        from transformers import AutoTokenizer, AutoModel
        vectorizer.tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
        vectorizer.model = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
        vectorizer.model.eval()

        return vectorizer
