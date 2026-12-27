# Football Injury Prediction and Team Selection

A machine learning group project that predicts which university football players are at risk of injury next season, then uses that risk in a prototype best XI selector.

Academic project at American International University-Bangladesh (AIUB). I was the group leader.

## Dataset
[University Football Injury Prediction Dataset](https://www.kaggle.com/datasets/yuanchunhong/university-football-injury-prediction-dataset) on Kaggle: 800 players, 18 features (fitness, training, sleep, stress, previous injuries and position).

## Method
1. **Preprocessing:** median and most-frequent imputation, standard scaling, one-hot encoding of position.
2. **Split:** 480 training, 160 validation and 160 test players, stratified so each set has equal injured and non-injured players.
3. **Base models:** Logistic Regression, Random Forest, Extra Trees, Gradient Boosting, XGBoost and LightGBM.
4. **Stacking:** 5-fold out-of-fold predictions feed a meta-learner. 156 combinations of meta-learner and base models were compared **on validation data only**.
5. **Final test:** the chosen model and threshold were scored once on the test set.
6. **Team selection:** score = availability × (1 − injury risk), with a 4-3-3 formation.

## Results (test set, 160 players)
Final model: Random Forest meta-learner on Logistic Regression, Gradient Boosting and XGBoost (threshold 0.515).

| Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| 96.88% | 100.00% | 93.75% | 96.77% | 0.9955 |

It found 75 of the 80 injured players and raised no false alarms.

![Confusion matrix of the final model on the test set](confusion_matrix.png)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| **Stacking ensemble** | **96.88%** | **100.00%** | **93.75%** | **96.77%** |
| Logistic Regression | 95.62% | 100.00% | 91.25% | 95.42% |
| LightGBM | 95.00% | 95.00% | 95.00% | 95.00% |
| Random Forest | 95.00% | 98.65% | 91.25% | 94.81% |
| XGBoost | 94.38% | 94.94% | 93.75% | 94.34% |
| Extra Trees | 93.75% | 88.89% | 100.00% | 94.12% |
| Gradient Boosting | 93.12% | 90.59% | 96.25% | 93.33% |

## Limitations
- One public dataset and a small test set, with no external validation.
- The availability estimate does not work well (test R² = −0.057), so the best XI is only a prototype.
- The best XI ignores tactics and player skill.

## How to run
Open `football_injury_prediction.ipynb` in [Google Colab](https://colab.research.google.com) and choose **Runtime > Run all**. No API key is needed.

## Tools
Python, scikit-learn, XGBoost, LightGBM, Pandas, NumPy, Matplotlib, Google Colab
