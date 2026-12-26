import numpy as np
import pandas as pd

df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].str.strip().replace("", np.nan), errors="raise"
)

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = ["Contract"]

X = df[NUMERIC + CATEGORICAL]
y = df["Churn"].map({"No": 0, "Yes": 1})
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

numeric = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])
preprocess = ColumnTransformer([
    ("numeric", numeric, NUMERIC),
    ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
])
model = Pipeline([
    ("preprocess", preprocess),
    ("classifier", LogisticRegression(max_iter=1000)),
])
model.fit(X_train, y_train)
predicted = model.predict(X_test)

print(f"Accuracy:  {accuracy_score(y_test, predicted):.4f}")
print(f"Precision: {precision_score(y_test, predicted):.4f}")
print(f"Recall:    {recall_score(y_test, predicted):.4f}")
print(f"F1:        {f1_score(y_test, predicted):.4f}")
print(confusion_matrix(y_test, predicted, labels=[0, 1]))

import joblib
joblib.dump(model, "telco-churn.joblib")
print("Saved model: telco-churn.joblib")