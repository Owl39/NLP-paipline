import csv

def load_documents_from_tsv(path):
    try:
        # Відкриваємо файл у кодуванні UTF-8
        with open(path, encoding="utf-8") as f:
            # Читаємо файл як словниковий об'єкт, роздільник — табуляція
            reader = csv.DictReader(f, delimiter="\t")
            # Формуємо список документів із необхідними полями
            return [{
                "QuestionID": int(r["QuestionID"]),
                "Question": r["Question"],
                "Sentence": r["Sentence"],
                "Label": int(r["Label"])
            } for r in reader]
    except FileNotFoundError:
        # Обробка випадку, якщо файл не знайдено
        print(f"Error: {path} not found.")
        return []
    except Exception as e:
        # Обробка інших можливих помилок
        print(f"An error occurred: {e}")
        return []
