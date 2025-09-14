from vectorization import TextVectorizer
from semantic import TFIDFSimilarity, Word2VecSimilarity
from deep_semantic import DeepScoringModule
from classifier import ClassifierModule
from utils import load_documents_from_tsv
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, precision_recall_curve
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE

def train_classifier():
    # Завантаження даних з TSV-файлу
    documents = load_documents_from_tsv("datasets/train3.tsv")
    
    # Ініціалізація векторизатора та навчання на текстах
    vectorizer = TextVectorizer(w2v_path="models/GoogleNews-vectors-negative300.bin", binary = True)
    texts = [doc["Question"] + " " + doc["Sentence"] for doc in documents]
    vectorizer.fit(texts)

    # Ініціалізація модулів для обчислення семантичної схожості
    tfidf = TFIDFSimilarity(vectorizer)
    w2v = Word2VecSimilarity(vectorizer)
    bert = DeepScoringModule()

    # Генерація ознак (TF-IDF, Word2Vec, BERT)
    print("Generating features...")
    tfidf_scores = np.array([tfidf.get_scores_batch([doc["Question"] + " " + doc["Sentence"]], doc["Question"])[0] for doc in documents])
    w2v_scores = np.array(w2v.get_scores_batch(documents))
    bert_scores = np.array([bert.get_scores_batch([doc], doc)[0] for doc in documents])

    # Додаткові ознаки: довжина запиту, довжина відповіді, їхнє відношення
    question_lengths = np.array([len(doc["Question"].split()) for doc in documents]).reshape(-1, 1)
    answer_lengths = np.array([len(doc["Sentence"].split()) for doc in documents]).reshape(-1, 1)
    length_ratio = (answer_lengths / (question_lengths + 1e-5)).reshape(-1, 1)

    # Об'єднання всіх ознак у загальну матрицю
    features = np.hstack([
        tfidf_scores.reshape(-1, 1),
        w2v_scores.reshape(-1, 1),
        bert_scores.reshape(-1, 1),
        question_lengths,
        answer_lengths,
        length_ratio
    ])
    
    # Масштабування ознак
    scaler = StandardScaler()
    features = scaler.fit_transform(features)

    # Отримання міток класів
    labels = np.array([doc["Label"] for doc in documents])

    # Розбиття на тренувальну і тестову вибірки
    X_train, X_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, stratify=labels, random_state=42
    )

    from collections import Counter
    print("Balance before SMOTE:", Counter(y_train))
    
    # Балансування класів за допомогою SMOTE
    X_train_res, y_train_res = SMOTE(random_state=42).fit_resample(X_train, y_train) 
    
    print("Balance after  SMOTE:", Counter(y_train_res))   

    # Навчання класифікатора
    clf = ClassifierModule()
    clf.train(X_train_res, y_train_res)

    # Отримання ймовірностей передбачення для тестової вибірки
    y_proba = clf.predict(X_test)
    
    # Підбір оптимального порогу класифікації за метрикою F1
    precision, recall, thresholds = precision_recall_curve(y_test, y_proba)
    f1_scores = 2 * precision * recall / (precision + recall + 1e-8)
    best_thresh = thresholds[np.argmax(f1_scores[:-1])]
    print(f"Optimal threshold by F1: {best_thresh:.3f}")

    # Вивід класифікаційного звіту при оптимальному порозі
    y_pred = y_proba >= best_thresh
    print("Classification Report at optimal threshold:")
    print(classification_report(y_test, y_pred))

    # Побудова гістограми розподілу ймовірностей
    plt.figure(figsize=(10, 6))
    plt.hist([y_proba[y_test == 1], y_proba[y_test == 0]], 
             bins=20, label=["Relevant", "Irrelevant"], 
             color=["dodgerblue", "orange"], alpha=0.7)
    plt.axvline(best_thresh, color='red', linestyle='--', 
                label=f'Threshold = {best_thresh:.3f}')
    plt.xlabel("Predicted probability")
    plt.ylabel("Count")
    plt.title("Distribution of predicted probabilities")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # Збереження моделі класифікатора та масштабувальника
    joblib.dump(clf, "models/classifier.pkl")
    joblib.dump(scaler, "models/scaler.pkl")
    print("Classifier and scaler saved.")

    # Збереження TF-IDF та Word2Vec векторизатора
    vectorizer.save("models/vectorizer_tfidf.pkl", "models/word2vec.kv")
    print("Vectorizer saved.")

# Запуск тренування, якщо скрипт виконується напряму
if __name__ == "__main__":
    train_classifier()
