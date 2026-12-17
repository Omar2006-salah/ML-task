# Import Pipeline to chain preprocessing steps together
from sklearn.pipeline import Pipeline
# Import ColumnTransformer to apply different pipelines to different column groups
from sklearn.compose import ColumnTransformer
# Import SimpleImputer to fill missing values
from sklearn.impute import SimpleImputer
# Import StandardScaler to scale numeric features
from sklearn.preprocessing import StandardScaler
# Import OneHotEncoder to convert categorical text into 0/1 columns
from sklearn.preprocessing import OneHotEncoder

# Numeric columns: real numbers we can scale
NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

# Categorical columns: all remaining features (SeniorCitizen treated as categorical as required)
CAT_COLS = [
    "SeniorCitizen", "gender", "Partner", "Dependents",
    "PhoneService", "MultipleLines", "InternetService",
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaperlessBilling", "PaymentMethod"
]

# Numeric pipeline: fill NaN with median, then scale to mean=0 / std=1
num_pipe = Pipeline([
    # strategy="median": use the median of the column to fill missing values
    ("imputer", SimpleImputer(strategy="median")),
    # StandardScaler: transform numbers so mean=0 and std=1
    ("scaler", StandardScaler())
])

# Categorical pipeline: fill NaN with most frequent value, then one-hot encode
cat_pipe = Pipeline([
    # strategy="most_frequent": use the most common value to fill missing values
    ("imputer", SimpleImputer(strategy="most_frequent")),
    # handle_unknown="ignore": if an unseen category appears later, encode it as all zeros
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# ColumnTransformer: send NUM_COLS through num_pipe, CAT_COLS through cat_pipe
preprocessor = ColumnTransformer([
    # "num": name of this block (will prefix output names like num__tenure)
    ("num", num_pipe, NUM_COLS),
    # "cat": name of this block (will prefix output names like cat__Contract_...)
    ("cat", cat_pipe, CAT_COLS)
])

# Print the preprocessor to verify the structure (no data is fitted here)
print(preprocessor)