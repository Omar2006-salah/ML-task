# Import pandas to work with tables
import pandas as pd

# Read the file saved by point_2 (TotalCharges is already numeric here)
df = pd.read_csv("data_from_point_2.csv")

# 1) Check missing values across the whole table
# isna() marks NaN as True, sum() counts them per column, sum() again totals them all
print("Total missing values:", df.isna().sum().sum())

# 2) Check duplicates excluding customerID
# customerID is unique per row, so we drop it from the comparison columns
cols_without_id = df.columns.drop("customerID")
# duplicated(subset=...) checks rows for duplication using only the given columns
print("Duplicates (excluding customerID):", df.duplicated(subset=cols_without_id).sum())

# 3) Check Churn distribution (counts)
# value_counts() counts how many times each unique value appears
print("\nChurn counts:")
print(df["Churn"].value_counts().to_string())
