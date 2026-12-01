# Student Performance Predictor

Can we predict whether a secondary-school student will pass their math course using
study habits and background information, instead of earlier grades?

## Problem
Schools often notice a struggling student only after the grades drop. This project tests
whether pass or fail (final grade >= 10 out of 20) can be predicted early from factors
like study time, past failures, absences and family background, and which factors matter most.

## Dataset
UCI Machine Learning Repository, Student Performance dataset (math course):
395 students, 30 features.
https://archive.ics.uci.edu/dataset/320/student+performance
Place `student-mat.csv` in the `data/` folder.

## Approach
1. **Analysis** (`src/01_pandas_analysis.py`): answered 7 questions with Pandas
   (groupby, filtering, ranking).
2. **Exploration** (`src/02_explore.py`): checked missing values (none), class balance, correlations, charts.
3. **Modeling** (`src/03_train_evaluate.py`): stratified 80/20 train/test split, a preprocessing
   pipeline (scaling + one-hot encoding), and 5-fold cross-validation for three models.
4. **Leakage decision:** I excluded G1 and G2 (earlier-period grades) because they almost
   reveal the final grade G3, which would make the model look good but be useless for early prediction.

## Key findings
- 67.1% of students passed, so the classes are imbalanced (about 2:1).
- Past failures matter a lot: pass rate is 75% with 0 failures, 48% with 1, and under 26% with 2 or more.
- Students who failed averaged more absences (6.8) than those who passed (5.2).
- Study time showed a modest link: students studying 5+ hours averaged about 11.3 vs about 10.1 for under 5 hours.

## Results
| Model | CV F1 | Test Accuracy | Test ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.780 | 0.658 | 0.589 |
| Random Forest | 0.797 | 0.671 | 0.639 |
| Gradient Boosting | 0.780 | 0.582 | 0.532 |

Random Forest performed best. Its top features were past failures, absences and going out with friends.

![Feature importance](outputs/feature_importance.png)

## Limitations
- Without earlier grades, accuracy (0.67) is about the same as always predicting "pass"
  (67%), so habits and background alone are weak predictors here.
- Only 395 students from two schools, so results may not generalise.
- Features are self-reported, and feature importance shows what the model used, not what causes passing.

## What I'd improve
Hyperparameter tuning, trying class weights to catch more failing students, and a Streamlit
app for predictions.

## How to run
```bash
pip install -r requirements.txt
python src/01_pandas_analysis.py
python src/02_explore.py
python src/03_train_evaluate.py
```
Run from the project root.

## Experiment: including earlier grades (G1, G2)
Setting `USE_PREVIOUS_GRADES = True` raised the best model's test accuracy from 0.67 to [your number]
and ROC-AUC from 0.64 to [your number]. This is data leakage: G1 and G2 are earlier grades in the
same course, so the model mostly learns that students who did well before do well again.
It is not useful for early prediction, which is why the main results exclude them.