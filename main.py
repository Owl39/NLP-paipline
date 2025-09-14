import numpy as np
from vectorization import TextVectorizer
from semantic import TFIDFSimilarity, Word2VecSimilarity
from deep_semantic import DeepScoringModule
from classifier import ClassifierModule
from utils import load_documents_from_tsv
from ui_output import UIModule
import joblib

def main():
    # Завантаження документів і попередньо натренованих моделей
    documents = load_documents_from_tsv("datasets/train3.tsv")
    vectorizer = TextVectorizer.load("models/vectorizer_tfidf.pkl", binary=True)
    classifier = ClassifierModule()
    classifier.load_model("models/classifier.pkl")
    scaler = joblib.load("models/scaler.pkl")  # Масштабувальник для нормалізації ознак

    # Ініціалізація модулів обчислення схожості
    tfidf_module = TFIDFSimilarity(vectorizer)
    w2v_module = Word2VecSimilarity(vectorizer)
    deep_module = DeepScoringModule()

    # Побудова мапи з тексту запиту до його ID
    question_to_id = {doc["Question"].strip().lower(): doc["QuestionID"] for doc in documents}

    def search_callback(query_text):
        # Нормалізація тексту запиту
        q_lower = query_text.strip().lower()
        question_id = question_to_id.get(q_lower)

        # Перевірка наявності запиту в базі
        if question_id is None:
            print(f"Question '{query_text}' not found in database.")
            return [], []

        # Вибірка документів, що відповідають ID запиту
        filtered_docs = [doc for doc in documents if doc["QuestionID"] == question_id]
        if not filtered_docs:
            return [], []

        # Обчислення оцінок за TF-IDF
        tfidf_scores = np.array([
            tfidf_module.get_scores_batch([doc["Question"] + " " + doc["Sentence"]], query_text)[0]
            for doc in filtered_docs
        ])
        
        # Обчислення оцінок за Word2Vec
        w2v_scores = np.array(w2v_module.get_scores_batch([
            {"Question": query_text, "Sentence": doc["Sentence"]} for doc in filtered_docs
        ]))
        
        # Обчислення оцінок за BERT
        bert_scores = np.array([deep_module.get_scores_batch([doc], {"Question": query_text})[0] 
                              for doc in filtered_docs])

        # Додаткові ознаки: довжина запиту, довжина відповіді, їхнє відношення
        q_length = len(query_text.split())
        a_lengths = np.array([len(doc["Sentence"].split()) for doc in filtered_docs]).reshape(-1, 1)
        length_ratio = (a_lengths / (q_length + 1e-5)).reshape(-1, 1)

        # Об'єднання всіх ознак в одну матрицю
        features = np.hstack([
            tfidf_scores.reshape(-1, 1),
            w2v_scores.reshape(-1, 1),
            bert_scores.reshape(-1, 1),
            np.full((len(filtered_docs), 1), q_length),
            a_lengths,
            length_ratio
        ])
        
        # Нормалізація ознак
        features = scaler.transform(features)

        # Класифікація: передбачення релевантності
        scores = classifier.predict(features)

        # Ранжування документів за передбаченими оцінками
        ranked = sorted(zip(filtered_docs, scores), key=lambda x: x[1], reverse=True)
        ranked_docs, ranked_scores = zip(*ranked) if ranked else ([], [])

        return list(ranked_docs), list(ranked_scores)

    # Ініціалізація та запуск графічного інтерфейсу
    ui = UIModule()
    ui.set_search_callback(search_callback)
    ui.run()

if __name__ == "__main__":
    main()
