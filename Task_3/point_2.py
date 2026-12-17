# Import pandas to read CSV files
import pandas as pd
# Import Pipeline, ColumnTransformer, SimpleImputer, StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Read X_train and X_test saved by Task 2
X_train = pd.read_csv("X_train.csv")
X_test = pd.read_csv("X_test.csv")

# Define numeric and categorical columns
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
CAT_COLS = [
    "SeniorCitizen", "gender", "Partner", "Dependents",
    "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod"
]

# Build numeric pipeline: impute with median then scale
num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Build categorical pipeline: impute with most frequent then one-hot encode
cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine both pipelines using ColumnTransformer
preprocessor = ColumnTransformer([
    ("num", num_pipe, NUM_COLS),
    ("cat", cat_pipe, CAT_COLS)
])

# Fit and transform on training data only (this learns medians, scales, categories)
X_train_prepared = preprocessor.fit_transform(X_train)

# Transform test data using what was learned from training only (no refit)
X_test_prepared = preprocessor.transform(X_test)

# Print shapes before and after to verify the output
print("X_train before:", X_train.shape)
print("X_train after:", X_train_prepared.shape)
print("X_test before:", X_test.shape)
print("X_test after:", X_test_prepared.shape)

# Print the new column names produced by the preprocessor
print("\nFeature names after preprocessing:")
print(preprocessor.get_feature_names_out())

# Save the prepared arrays to CSV for later use (models, CV, etc.)
# Note: fit_transform returns a numpy array, not a DataFrame, so we wrap it
cols = preprocessor.get_feature_names_out()
X_train_prepared_df = pd.DataFrame(X_train_prepared, columns=cols)
X_test_prepared_df = pd.DataFrame(X_test_prepared, columns=cols)

X_train_prepared_df.to_csv("X_train_prepared.csv", index=False)
X_test_prepared_df.to_csv("X_test_prepared.csv", index=False)
print("\nSaved: X_train_prepared.csv, X_test_prepared.csv")