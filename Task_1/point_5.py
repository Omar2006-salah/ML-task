# Import pandas to work with tables
import pandas as pd

# Read the file saved by point_2 (TotalCharges is already numeric)
df = pd.read_csv("data_from_point_2.csv")

# List of columns that contain "No internet service" or "No phone service"
cols_to_check = [
    "MultipleLines", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"
]

# Print the unique values of each column to inspect all categories
# unique() returns an array of distinct values in the column
for col in cols_to_check:
    print(f"{col} unique values:", df[col].unique())

# Crosstab: check relationship between InternetService and OnlineSecurity
# crosstab counts how many rows fall into each combination of the two columns
print("\nInternetService vs OnlineSecurity:")
print(pd.crosstab(df["InternetService"], df["OnlineSecurity"]))

# Crosstab: check relationship between PhoneService and MultipleLines
print("\nPhoneService vs MultipleLines:")
print(pd.crosstab(df["PhoneService"], df["MultipleLines"])) ## search for cross tab