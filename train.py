"""Полный пайплайн: обработка -> обучение -> сохранение"""
from src.model_catboost import CatBoostModel
import pandas as pd

if __name__ == "__main__":
    # Загрузка данных
    train = pd.read_csv('data/raw/train.csv')
    X_test = pd.read_csv('data/raw/test.csv')
    y_train = train['Transported']
    X_train = train.drop(['Transported'], axis=1)

    # Обучение модели
    model = CatBoostModel()
    model.train(X_train, y_train)
    model_path = "models/catboost_model.pkl"
    model.save(model_path)

    # Сохранение submission_base.csv
    submission_path = 'submission.csv'
    preds = model.predict(X_test)
    submission = pd.DataFrame({'PassengerId': X_test['PassengerId'], 'Transported': preds})
    submission.to_csv(submission_path, index=False)

    print(f"\nSubmission сохранён: {len(submission)} предсказаний")
    print("Загрузите submission.csv на Kaggle для проверки публичного скоринга")