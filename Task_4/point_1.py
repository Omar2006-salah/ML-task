# Import pandas and the baseline model + metrics
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Read only the labels (DummyClassifier ignores features)
y_train = pd.read_csv("y_train.csv").squeeze()
y_test = pd.read_csv("y_test.csv").squeeze()

# Fit: it just finds the most frequent class in y_train (0 = No)
dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(y_train, y_train)  # <-- X is irrelevant, we pass y_train as a placeholder

# Predict: outputs 0 for every row (constant)
y_pred = dummy.predict(y_test)

# Probability of class 1 (needed for ROC-AUC)
y_proba = dummy.predict_proba(y_test)[:, 1]

# Print metrics
print("Accuracy :", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred, zero_division=0), 4))
print("Recall   :", round(recall_score(y_test, y_pred, zero_division=0), 4))
print("F1       :", round(f1_score(y_test, y_pred, zero_division=0), 4))
print("ROC-AUC  :", round(roc_auc_score(y_test, y_proba), 4))