from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
import joblib
import numpy as np

class ClassifierModule:
    def __init__(self):
        self.model = None  # Ініціалізація моделі

    def train(self, X, y):
        # Налаштування сітки параметрів для перебору
        param_grid = {
            'class_weight': [{0: 1, 1: 3}, {0: 1, 1: 5}, {0: 1, 1: 10}, 'balanced'],  # Ваги класів
            'n_estimators': [100, 200],     # Кількість дерев у лісі
            'max_depth': [10, 20],          # Максимальна глибина дерева
            'min_samples_split': [2, 5]     # Мінімальна кількість зразків для розбиття вузла
        }

        # Пошук найкращої комбінації параметрів із крос-валідацією
        grid_search = GridSearchCV(
            RandomForestClassifier(random_state=42),  # Використання випадкового лісу
            param_grid,
            cv=3,                 # 3-кратна крос-валідація
            scoring='f1',         # Метрика — F1-міра
            n_jobs=-1,            # Використовувати всі доступні ядра
            verbose=1             # Виводити хід пошуку
        )

        grid_search.fit(X, y)  # Навчання моделі
        self.model = grid_search.best_estimator_  # Збереження найкращої моделі
        print(f"Best parameters: {grid_search.best_params_}")
        print(f"Best F1 score: {grid_search.best_score_:.4f}")

    def predict(self, features):
        # Повернення ймовірностей або рішень залежно від доступного методу
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(features)[:, 1]  # Ймовірність позитивного класу
        elif hasattr(self.model, 'decision_function'):
            return self.model.decision_function(features)    # Вихід функції рішення
        else:
            return self.model.predict(features)              # Класове передбачення

    def save_model(self, path="models/classifier.pkl"):
        # Збереження моделі у файл
        joblib.dump(self.model, path)

    def load_model(self, path="models/classifier.pkl"):
        # Завантаження моделі з файлу
        self.model = joblib.load(path)
