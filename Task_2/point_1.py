# Import pandas to work with tables
import pandas as pd
# Import train_test_split to divide data into training and testing sets
from sklearn.model_selection import train_test_split

# Read the file saved by Task 1 point 2 (TotalCharges is already numeric)
df = pd.read_csv("data_from_point_2.csv")

# 1) Drop customerID because it is just a unique identifier (no pattern to learn)
df = df.drop(columns=["customerID"])

# 2) Encode target Churn: "No" -> 0, "Yes" -> 1
# map() replaces each value according to the given dictionary
df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})

# 3) Separate features (X) and target (y)
# X = all columns except Churn (the inputs)
X = df.drop(columns=["Churn"])
# y = Churn column only (the answer we want to predict)
y = df["Churn"]

# 4) Split data into 80% train and 20% test
# test_size=0.2: 20% for testing
# random_state=42: fixed seed so the split is reproducible
# stratify=y: keep the same Churn proportion in train and test (important for imbalanced data)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42, # before splite randomize the order of rows
    stratify=y # make sure that same data same data 
)

# Print shapes to verify the split
print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

# Print Churn rate in train and test to confirm stratify worked
print("Train churn rate:", round(y_train.mean(), 3))
print("Test churn rate:", round(y_test.mean(), 3))

# 5) Save the 4 parts as CSV files for the next steps
# index=False: do not write the row index as an extra column

X_train.to_csv("X_train.csv", index=False)
X_test.to_csv("X_test.csv", index=False)
y_train.to_csv("y_train.csv", index=False)
y_test.to_csv("y_test.csv", index=False)

print("Saved: X_train.csv, X_test.csv, y_train.csv, y_test.csv")