# column TotalCharges is about money so it should be number
# but in data types it is string so we want to convert it to number (missing number will be nan)

# Import pandas to work with tables (DataFrames)
import pandas as pd

# Read the CSV file into a DataFrame named "df"
df = pd.read_csv("data.csv")

# Convert "TotalCharges" from text to numbers.
# errors="coerce": if a value cannot be converted to a number, turn it into NaN (missing value) instead of crashing.
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce") # coerce say that will be Nan

# Count how many missing (NaN) values exist now in TotalCharges
print("NaN in TotalCharges:", df["TotalCharges"].isna().sum())
## important note . isna() is 2D matrix copied

# Show the rows where TotalCharges is NaN to inspect them (only specific columns for readability)
# df["TotalCharges"].isna() is True for rows with NaN, and False otherwise
## df[condition][colmun name]
print(df[df["TotalCharges"].isna()][["tenure", "MonthlyCharges", "TotalCharges", "Churn"]])

# Save the modified table to a new file for the next steps
# index=False means: do not write the row index as an extra column
df.to_csv("data_from_point_2.csv", index=False)