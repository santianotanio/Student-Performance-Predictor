from common import load_data
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, accuracy_score)

USE_PREVIOUS_GRADES = False
RANDOM_STATE = 42

df = load_data()

drop_cols = ["G3", "passed"]         
if not USE_PREVIOUS_GRADES:
    drop_cols += ["G1", "G2"]
X = df.drop(columns=drop_cols)
y = df["passed"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

cat_cols = X.select_dtypes(exclude="number").columns.tolist()
num_cols = X.select_dtypes(include="number").columns.tolist()
pre = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
])

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE),
    "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
results, fitted = [], {}
for name, model in models.items():
    pipe = Pipeline([("pre", pre), ("model", model)])
    cv_f1 = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1")
    pipe.fit(X_train, y_train)
    fitted[name] = pipe
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    results.append({
        "Model": name,
        "CV F1 (mean)": round(cv_f1.mean(), 3),
        "Test Accuracy": round(accuracy_score(y_test, pred), 3),
        "Test ROC-AUC": round(roc_auc_score(y_test, proba), 3),
    })

res = pd.DataFrame(results)
print("\n=== Model comparison ===")
print(res.to_string(index=False))
res.to_csv("outputs/results.csv", index=False)

best_name = res.sort_values("CV F1 (mean)", ascending=False).iloc[0]["Model"]
best = fitted[best_name]
pred = best.predict(X_test)
print(f"\n=== Best model: {best_name} ===")
print(classification_report(y_test, pred, target_names=["fail", "pass"]))
print("Confusion matrix [rows=true, cols=pred]:\n", confusion_matrix(y_test, pred))

rf = fitted["Random Forest"]
names = rf.named_steps["pre"].get_feature_names_out()
imp = pd.Series(rf.named_steps["model"].feature_importances_, index=names)
top = imp.sort_values(ascending=False).head(10)
print("\nTop 10 features (Random Forest):\n", top.round(3))
top.sort_values().plot(kind="barh")
plt.title("Top 10 feature importances (Random Forest)")
plt.savefig("outputs/feature_importance.png", dpi=120, bbox_inches="tight")