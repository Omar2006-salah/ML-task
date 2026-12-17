# cols will be [1- col that take number , 2- col that take choise from set {Yes/No} , {c1,c2,c3}]]

# Import pandas to work with tables
import pandas as pd

# Read the file produced by point_2 (so we stay consistent with the pipeline)
# If you want to run point_3 alone, you can read from "data.csv" instead
df = pd.read_csv("data_from_point_2.csv")


# Define numerical columns manually (continuous numbers with real math meaning)
num_cols = ["tenure", "MonthlyCharges", "TotalCharges"] # array of cols that is number

# Define categorical columns: all columns EXCEPT numerical, customerID, and Churn (the target)
# We treat SeniorCitizen as categorical as requested by the task
cat_cols = [c for c in df.columns if c not in num_cols + ["customerID", "Churn"]] # array of cols that take choice

# Print both lists to verify the classification
print("Numerical columns:", num_cols)
print("Categorical columns:", cat_cols)
print("Number of numerical:", len(num_cols))
print("Number of categorical:", len(cat_cols))