import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score,
                             recall_score, f1_score, roc_auc_score)

# 1) Load the CSVs saved in Task 2
X_train = pd.read_csv("X_train.csv")
X_test = pd.read_csv("X_test.csv")
y_train = pd.read_csv("y_train.csv").values.ravel()  # turn 1-column table into 1D array
y_test = pd.read_csv("y_test.csv").values.ravel()

# 2) Split column names into numeric and categorical groups
num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
cat_cols = [c for c in X_train.columns if c not in num_cols]  # SeniorCitizen included

# 3) Preprocessor (same as Task 3)
num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),  # fill missing with median
    ("scaler", StandardScaler()),                   # scale to mean 0, std 1
])
cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),  # fill missing with most common value
    ("onehot", OneHotEncoder(handle_unknown="ignore")),    # text -> 0/1 columns
])
preprocessor = ColumnTransformer([
    ("num", num_pipe, num_cols),
    ("cat", cat_pipe, cat_cols),
])

def evaluate(name, model):
    # clone() gives a fresh copy of the preprocessor so each model starts clean
    prep = clone(preprocessor)

    # Full pipeline: preprocess -> model
    clf = Pipeline([("prep", prep), ("model", model)])
    clf.fit(X_train, y_train)            # learn scaling/encoding + model weights from TRAIN only

    y_pred = clf.predict(X_test)         # hard labels 0/1
    y_prob = clf.predict_proba(X_test)[:, 1]  # probability of class 1 (Churn=Yes)

    print(f"--- {name} ---")
    print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f}")
    print(f"Recall   : {recall_score(y_test, y_pred):.4f}")
    print(f"F1       : {f1_score(y_test, y_pred):.4f}")
    print(f"ROC-AUC  : {roc_auc_score(y_test, y_prob):.4f}")
    print()

# 4) Run both models
evaluate("Default LogisticRegression", LogisticRegression(max_iter=1000))
evaluate("Balanced LogisticRegression",
         LogisticRegression(max_iter=1000, class_weight="balanced"))