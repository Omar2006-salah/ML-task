# Import pandas to read CSV files
import pandas as pd
# Import Pipeline, ColumnTransformer, imputer, scaler, encoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
# Import LogisticRegression and accuracy_score for the sanity check
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Read the raw train/test data saved by Task 2 (not yet preprocessed)
X_train = pd.read_csv("X_train.csv")
X_test = pd.read_csv("X_test.csv")
# y_train and y_test are 1-column CSVs; squeeze() converts them to a 1D Series
y_train = pd.read_csv("y_train.csv").squeeze() # squeez we need it as csv is 2d we want to make it 1d
y_test = pd.read_csv("y_test.csv").squeeze()

# Numeric and categorical column lists
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
CAT_COLS = [
    "SeniorCitizen", "gender", "Partner", "Dependents",
    "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod"
]

# Numeric pipeline: median imputation then scaling
num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical pipeline: most-frequent imputation then one-hot encoding
cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# ColumnTransformer routes numeric and categorical columns to their pipelines
preprocessor = ColumnTransformer([
    ("num", num_pipe, NUM_COLS),
    ("cat", cat_pipe, CAT_COLS)
])

# Full pipeline: preprocessor + LogisticRegression together
full_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000)) ## max number of iteration (this is the max to make model good)
])

# Fit on raw training data; the pipeline internally fits preprocessor then the model
full_pipeline.fit(X_train, y_train)

# Predict on raw test data; the pipeline internally transforms then predicts
y_pred = full_pipeline.predict(X_test)

# Print accuracy as a quick sanity check that the pipeline works end-to-end
print("Test accuracy (sanity check):", accuracy_score(y_test, y_pred))


# ============================================================
# fit vs transform vs predict — Quick Reference
# ============================================================
#
# 1) fit(X, y) — LEARN ONLY (does NOT change X)
#    - Imputer:  calculates the median / most_frequent and stores it.
#    - Scaler:   calculates mean and std and stores them.
#    - Encoder:  discovers the unique categories and stores them.
#    - Model:    learns the weights (w, b) from the transformed data.
#    Returns: None (it only modifies the object itself).
#
# 2) transform(X) — APPLY the learned values to new data (does NOT learn)
#    - Imputer:  fills NaN using the stored median / most_frequent.
#    - Scaler:   applies (x - mean) / std using the stored values.
#    - Encoder:  creates 0/1 columns using the stored categories.
#    Returns: a new transformed numpy array.
#
# 3) fit_transform(X) — LEARN + APPLY in one step
#    = fit(X) then transform(X).
#    Use it ONLY on X_train (never on X_test, to avoid data leakage).
#    Returns: the transformed training data.
#
# 4) predict(X) — APPLY preprocessing (transform) then predict classes
#    = preprocessor.transform(X) + model.predict(...)
#    Returns: predicted labels (0 or 1 for binary classification).
#
# 5) predict_proba(X) — same as predict, but returns probabilities
#    Returns: array of shape (n_samples, 2); use [:, 1] for P(class=1).
#
# ------------------------------------------------------------
# Inside a Pipeline, fit does this automatically step by step:
#   step1.fit_transform(X) -> step2.fit_transform(...) -> ... -> model.fit(...)
# Only the LAST step (the model) uses fit(); all earlier steps use fit_transform().
#
# On test data, predict does:
#   step1.transform(X) -> step2.transform(...) -> ... -> model.predict(...)
# No fit is called on X_test -> no data leakage.
# ============================================================