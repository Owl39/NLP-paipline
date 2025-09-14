import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics.pairwise import cosine_similarity

class DeepScoringModule:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # перевірка CUDA
        self.tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
        self.model = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2").to(self.device)  # модель на GPU, якщо є
        self.model.eval()

    def _encode(self, texts):
        if isinstance(texts, str):
            texts = [texts]
        with torch.no_grad():
            tokens = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
            tokens = {k: v.to(self.device) for k, v in tokens.items()}  # тензори на GPU
            output = self.model(**tokens)
            embeddings = output.last_hidden_state[:, 0, :].cpu().numpy()  # переводимо назад на CPU перед numpy
        return embeddings if len(embeddings) > 1 else embeddings.reshape(1, -1)

    def get_scores_batch(self, documents, query_doc):
        query_text = query_doc["Question"] if isinstance(query_doc, dict) else query_doc
        query_vector = self._encode(query_text)

        doc_texts = [d["Sentence"] for d in documents]
        doc_vectors = self._encode(doc_texts)

        scores = cosine_similarity(query_vector, doc_vectors)[0]
        return scores.tolist()
