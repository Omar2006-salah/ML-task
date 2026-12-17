
# we want to load data just we want to do this and print info

# Import pandas library and give it the short name "pd" to work with tables (DataFrames)
import pandas as pd

# Read the CSV file and store the table in a variable called "df" (DataFrame)
df = pd.read_csv("data.csv")

# Print the shape of the table as (number of rows, number of columns)
print(df.shape)

# Print the first paramter (defualt ix 5) rows to see what the data looks like
print(df.head(3))

# Print a summary of the table:
# column names, non-null counts, and data types
print(df.info())

# Print only the data type (dtype) of each column
print(df.dtypes)