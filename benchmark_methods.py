import time
import numpy as np
from vectorization import TextVectorizer  # Завантаження векторизатора для TF-IDF та Word2Vec
from semantic import TFIDFSimilarity, Word2VecSimilarity  # Модулі обчислення схожості
from deep_semantic import DeepScoringModule  # Глибока модель (BERT)
from classifier import ClassifierModule  # Модуль класифікатора
from utils import load_documents_from_tsv  # Функція для завантаження документів
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
import joblib  # Для завантаження scaler'а
from sklearn.metrics import ndcg_score


# Обчислення precision@k (точність на топ-k результатах)
def precision_at_k(y_true, y_score, k=5):
    top_k_indices = np.argsort(y_score)[::-1][:k]
    top_k_labels = [y_true[i] for i in top_k_indices]
    return sum(top_k_labels) / k

# Середня точність (Average Precision)
def average_precision(y_true, y_score):
    sorted_indices = np.argsort(y_score)[::-1]
    ap = 0.0
    correct = 0
    for i, idx in enumerate(sorted_indices):
        if y_true[idx] == 1:
            correct += 1
            ap += correct / (i + 1)
    return ap / max(1, sum(y_true))

# Функція для виводу базових метрик класифікації
def evaluate_model(name, scores_list, labels_list):
    y_pred_bin = [1 if s >= 0.5 else 0 for s in scores_list]
    print(f"\n=== {name} Evaluation ===")
    print(f"Accuracy:  {accuracy_score(labels_list, y_pred_bin):.4f}")
    print(f"Precision: {precision_score(labels_list, y_pred_bin):.4f}")
    print(f"Recall:    {recall_score(labels_list, y_pred_bin):.4f}")
    print(f"F1 Score:  {f1_score(labels_list, y_pred_bin):.4f}")

# Основна функція оцінювання
def run_evaluation():
    # Завантаження документів
    documents = load_documents_from_tsv("datasets/train3.tsv")
    documents = documents[:300]  # Обмеження кількості для пришвидшення

    # Завантаження моделей
    vectorizer = TextVectorizer.load("models/vectorizer_tfidf.pkl", binary=True)
    classifier = ClassifierModule()
    classifier.load_model("models/classifier.pkl")
    scaler = joblib.load("models/scaler.pkl")  # Завантаження нормалізатора

    # Ініціалізація модулів оцінки
    tfidf_module = TFIDFSimilarity(vectorizer)
    w2v_module = Word2VecSimilarity(vectorizer)
    deep_module = DeepScoringModule()

    # Ініціалізація списків для метрик та часу
    tfidf_scores_all, w2v_scores_all, bert_scores_all, combined_scores_all = [], [], [], []
    labels_all = []
    p_at_5_tfidf, p_at_5_w2v, p_at_5_bert, p_at_5_combined = [], [], [], []
    map_tfidf, map_w2v, map_bert, map_combined = [], [], [], []
    tfidf_time, w2v_time, bert_time, combined_time = [], [], [], []

    # Групування документів за QuestionID
    grouped_by_qid = {}
    for doc in documents:
        grouped_by_qid.setdefault(doc["QuestionID"], []).append(doc)

    # Перебір перших 20 запитань
    for qid, group in list(grouped_by_qid.items())[:20]:
        query = group[0]["Question"]
        docs = group
        labels = [doc["Label"] for doc in docs]
        context = [doc["Question"] + " " + doc["Sentence"] for doc in docs]

        # TF-IDF оцінка
        start = time.time()
        tfidf_score = tfidf_module.get_scores_batch(context, query).tolist()
        tfidf_time.append(time.time() - start)

        # Word2Vec оцінка
        start = time.time()
        w2v_score = w2v_module.get_scores_batch(docs)
        w2v_time.append(time.time() - start)

        # BERT оцінка
        start = time.time()
        bert_score = deep_module.get_scores_batch(docs, {"Question": query})
        bert_time.append(time.time() - start)

        # Формування ознак (features) для комбінованої моделі
        features = np.vstack([
            tfidf_score,
            w2v_score,
            bert_score,
            [len(doc["Question"].split()) for doc in docs],  # Довжина запитання
            [len(doc["Sentence"].split()) for doc in docs],  # Довжина відповіді
            [len(doc["Sentence"].split()) / (len(doc["Question"].split()) + 1e-5) for doc in docs]  # Співвідношення довжин
        ]).T

        # Масштабування ознак
        features = scaler.transform(features)

        # Комбінована модель
        start = time.time()
        combined_score = classifier.predict(features).tolist()
        combined_time.append(time.time() - start)

        # Збір усіх результатів
        tfidf_scores_all += tfidf_score
        w2v_scores_all += w2v_score
        bert_scores_all += bert_score
        combined_scores_all += combined_score
        labels_all += labels

        # Обчислення метрик на поточній групі
        p_at_5_tfidf.append(precision_at_k(labels, tfidf_score))
        p_at_5_w2v.append(precision_at_k(labels, w2v_score))
        p_at_5_bert.append(precision_at_k(labels, bert_score))
        p_at_5_combined.append(precision_at_k(labels, combined_score))

        map_tfidf.append(average_precision(labels, tfidf_score))
        map_w2v.append(average_precision(labels, w2v_score))
        map_bert.append(average_precision(labels, bert_score))
        map_combined.append(average_precision(labels, combined_score))

    # Виведення фінальних метрик
    evaluate_model("TF-IDF", tfidf_scores_all, labels_all)
    evaluate_model("Word2Vec", w2v_scores_all, labels_all)
    evaluate_model("BERT", bert_scores_all, labels_all)
    evaluate_model("Combined", combined_scores_all, labels_all)

    # Середня точність @5
    print("\n=== Precision@5 (avg) ===")
    print(f"TF-IDF:    {np.mean(p_at_5_tfidf):.4f}")
    print(f"Word2Vec:  {np.mean(p_at_5_w2v):.4f}")
    print(f"BERT:      {np.mean(p_at_5_bert):.4f}")
    print(f"Combined:  {np.mean(p_at_5_combined):.4f}")

    # Середня середня точність (MAP)
    print("\n=== MAP (avg) ===")
    print(f"TF-IDF:    {np.mean(map_tfidf):.4f}")
    print(f"Word2Vec:  {np.mean(map_w2v):.4f}")
    print(f"BERT:      {np.mean(map_bert):.4f}")
    print(f"Combined:  {np.mean(map_combined):.4f}")

    # nDCG
    def compute_ndcg(y_true_all, y_score_all, group_sizes):
        start = 0
        y_true_ndcg = []
        y_score_ndcg = []
        for size in group_sizes:
            end = start + size
            labels = y_true_all[start:end]
            scores = y_score_all[start:end]
            y_true_ndcg.append(np.array(labels).reshape(1, -1))
            y_score_ndcg.append(np.array(scores).reshape(1, -1))
            start = end
        return np.mean([ndcg_score(t, s) for t, s in zip(y_true_ndcg, y_score_ndcg)])

    group_sizes = [len(grouped_by_qid[qid]) for qid in list(grouped_by_qid)[:20]]

    print("\n=== nDCG ===")
    print(f"TF-IDF:    {compute_ndcg(labels_all, tfidf_scores_all, group_sizes):.4f}")
    print(f"Word2Vec:  {compute_ndcg(labels_all, w2v_scores_all, group_sizes):.4f}")
    print(f"BERT:      {compute_ndcg(labels_all, bert_scores_all, group_sizes):.4f}")
    print(f"Combined:  {compute_ndcg(labels_all, combined_scores_all, group_sizes):.4f}")

    # Середній час обробки одного запиту
    print("\n=== Average Time per Query ===")
    print(f"TF-IDF:    {np.mean(tfidf_time):.4f} sec")
    print(f"Word2Vec:  {np.mean(w2v_time):.4f} sec")
    print(f"BERT:      {np.mean(bert_time):.4f} sec")
    print(f"Combined:  {np.mean(combined_time):.4f} sec")


# Точка входу
if __name__ == "__main__":
    run_evaluation()
