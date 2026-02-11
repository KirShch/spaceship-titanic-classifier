import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
import joblib
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier


class CatBoostModel:
    """Финальная модель: CatBoostClassifier"""

    def __init__(self):
        self.is_trained = False
        self.params = {
            'learning_rate': 0.027695436736135653,
            'depth': 4,
            'l2_leaf_reg': 3.98116549493031,
            'bagging_temperature': 0.6563666242501882,
            'random_strength': 1.6891212595967557,
            'min_data_in_leaf': 4
        }

    def preprocess(self, X):
        df = X.drop(['Name'], axis=1)
        df['Group'] = df['PassengerId'].apply(lambda x: x.split('_')[0]).astype(int)
        df['GroupSize'] = df.groupby('Group')['Group'].transform('count')

        # Заполнение пропусков по группам (семейные связи для HomePlanet/Destination/CryoSleep)
        for col in ['HomePlanet', 'Destination', 'CryoSleep']:
            df[col] = df.groupby('Group')[col].transform(
                lambda x: x.fillna(x.mode()[0] if not x.mode().empty else np.nan))

        # Заполнение пропусков средними/модой
        num_cols = ['Age', 'RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']
        cat_cols = ['HomePlanet', 'CryoSleep', 'Destination', 'VIP']

        for col in num_cols:
            df[col] = df[col].fillna(df[col].median())

        for col in cat_cols:
            df[col] = df[col].fillna(df[col].mode()[0])

        # Выделение номера палубы и борта из номера кабины
        df['Deck'] = df['Cabin'].str.split('/').str[0]
        df['Side'] = df['Cabin'].str.split('/').str[2]
        df['Deck'] = df['Deck'].fillna(df['Deck'].mode()[0])
        df['Side'] = df['Side'].fillna(df['Side'].mode()[0])

        # Логарифмирование смещенных вправо числовых признаков
        for col in ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck']:
            df[col] = np.log1p(df[col])

        return df.drop(['PassengerId', 'Cabin'], axis=1)

    def cross_validation(self, X_processed, y):
        cat_features = X_processed.select_dtypes(include=['str', 'object']).columns.tolist()
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = []
        od = []

        i = 0
        print(f'CV {i}/5')
        i += 1
        for train_idx, val_idx in cv.split(X_processed, y):
            X_train, X_val = X_processed.iloc[train_idx], X_processed.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

            model = CatBoostClassifier(
                iterations=900,
                cat_features=cat_features,
                task_type='CPU',
                random_state=42,
                verbose=False,
                **self.params
            )
            model.fit(X_train, y_train, eval_set=(X_val, y_val))
            preds = model.predict(X_val)
            scores.append(accuracy_score(y_val, preds))
            train_preds = model.predict(X_train)
            val_preds = model.predict(X_val)
            train_acc = accuracy_score(y_train, train_preds)
            val_acc = accuracy_score(y_val, val_preds)
            od.append(train_acc - val_acc)

            print(f'CV {i}/5')
            i += 1

        print(f'CV Accuracy: {np.mean(scores):.4f} ± {np.std(scores):.4f}')
        print(f'Median overfitting delta: {np.mean(od)}')

    def train(self, X, y):
        """Обучение"""

        X_processed = self.preprocess(X)
        self.feature_names = X_processed.columns.tolist()
        print('Данные до обработки:')
        print(X.info())
        print('\nДанные после обработки:')
        print(X_processed.info())

        cat_features = X_processed.select_dtypes(include=['str', 'object']).columns.tolist()

        self.model = CatBoostClassifier(
            iterations=1000,
            cat_features=cat_features,
            task_type='CPU',
            random_state=42,
            verbose=100,
            **self.params
        )
        self.model.fit(X_processed, y)

        print(f"Accuracy score: {accuracy_score(y, self.model.predict(X_processed))}")

        self.cross_validation(X_processed, y)

        self.is_trained = True
        return self

    def predict(self, X):
        """Предсказание вероятностей"""
        if not self.is_trained:
            raise Exception("Модель не обучена!")
        X_processed = self.preprocess(X)
        return self.model.predict(X_processed)

    def save(self, path='../models/catboost_model.pkl'):
        joblib.dump({'model': self}, path)

    @staticmethod
    def load(path='../models/catboost_model.pkl'):
        obj = joblib.load(path)
        instance = obj['model']
        instance.is_trained = True
        return instance