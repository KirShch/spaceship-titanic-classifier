# 🚀 Spaceship Titanic Classifier

![Accuracy](https://img.shields.io/badge/Accuracy-0.80406-brightgreen)
![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![CatBoost](https://img.shields.io/badge/CatBoost-1.2%2B-orange)

[Kaggle Public Leaderboard (Kirill Shchelchkov)](https://www.kaggle.com/competitions/spaceship-titanic/leaderboard)

*Пет-проект для позиции Junior Data Scientist: предсказание транспортировки пассажиров в альтернативное измерение*

---

## 📌 Задача и данные

**Источник:** [Kaggle: Spaceship Titanic](https://www.kaggle.com/competitions/spaceship-titanic)  
**Тип задачи:** Бинарная классификация (`Transported: True/False`)  
**Метрика:** Accuracy  
**Данные:** 8,693 тренировочных / 4,277 тестовых наблюдений  
**Признаки:** 13 исходных → 14 после фича-инжиниринга (числовые + категориальные + пропуски до 2.5%, исходных признаков - 5)

> 💡 **Бизнес-контекст:** Космический лайнер «Титаник» столкнулся с аномалией в пространстве-времени. Необходимо предсказать, какие пассажиры были транспортированы в параллельное измерение — для спасательной операции.

---

## ⚙️ Пайплайн обработки

Сырые данные  
  ↓  
Группировка по PassengerId (выделение семейных групп)  
  ↓  
Заполнение пропусков:  
  • По группам (семейные связи для HomePlanet/Destination/CryoSleep)  
  • Median и Mode остальные  
  ↓  
Фича-инжиниринг:  
  • Deck и Side из Cabin  
  • Group и GroupSize из PassengerId  
  • RoomService, FoodCourt, ShoppingMall, Spa, VRDeck → log1p  
  ↓  
Выделение категориальных признаков (для CatBoost эффективнее, чем OHE, меньше столбцов)  
  ↓  
CatBoost Classifier (оптимизированный через Optuna)  
  ↓  
Предсказание → submission.csv  

---

## 📊 Результаты

| Модель | CV Accuracy | Std | Улучшение | Kaggle Public |
|--------|-------------|-----|-----------|---------------|
| Baseline (RandomForest) | 0.7901 | ±0.0065 | — | 0.78629 |
| Baseline (RandomForest) Фича-инжиниринг | 0.8003 | ±0.01 | +1.0% | — |
| **Final (CatBoost)** | **0.8055** | **±0.0072** | **+1.5%** | **0.80406** |

**ТОП-5 признаков по важности:**
1. `HomePlanet` (14.7%)
2. `Spa` (13.8%)
3. `CryoSleep` (13.3%)
4. `VRDeck` (12.3%)
5. `Deck` (7.9%)

[Kaggle Public Score: 0.80406](https://www.kaggle.com/competitions/spaceship-titanic/leaderboard) (топ-28%)
Kirill Shchelchkov (есть submission на 0.8064, но это случайность, стабильное - 0.80406)

---

## 🚀 Запуск проекта

```bash
# 1. Установка зависимостей
pip install -r requirements.txt

# 2. Скачивание данных (требуется Kaggle API или с сайта https://www.kaggle.com/competitions/spaceship-titanic/data)
kaggle competitions download -c spaceship-titanic -p data/raw/
unzip data/raw/spaceship-titanic.zip -d data/raw/

# 3. Полный пайплайн: обработка → обучение → предсказание
python train.py

# Результат: submission.csv готов к загрузке на Kaggle
