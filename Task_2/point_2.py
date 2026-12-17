# Import pandas for data handling, matplotlib and seaborn for plotting
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Read X_train only (outlier rules must be learned from training data only)
X_train = pd.read_csv("X_train.csv")

# The 3 numeric columns to inspect for outliers
num_cols = ["tenure", "MonthlyCharges", "TotalCharges"]

# 1) Draw a boxplot for each numeric column
for col in num_cols:
    # Create a new figure (width=6, height=4)
    plt.figure(figsize=(6, 4))
    # Draw a horizontal boxplot for this column
    sns.boxplot(x=X_train[col])
    # Set the title
    plt.title(f"Boxplot of {col} (train only)")
    # Adjust layout so nothing is cut off
    plt.tight_layout()
    # Show the plot
    plt.show()

# 2) Compute IQR bounds and count outliers per column
for col in num_cols:
    # Q1: 25th percentile
    q1 = X_train[col].quantile(0.25)
    # Q3: 75th percentile
    q3 = X_train[col].quantile(0.75)
    # IQR: spread of the middle 50%
    iqr = q3 - q1
    # Bounds at 1.5 * IQR below Q1 and above Q3
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    # Count values outside [lower, upper] using OR (|)
    n_outliers = ((X_train[col] < lower) | (X_train[col] > upper)).sum()
    # Print a readable summary
    print(f"{col}: Q1={q1:.2f}, Q3={q3:.2f}, IQR={iqr:.2f}, "
          f"lower={lower:.2f}, upper={upper:.2f}, outliers={n_outliers}")

## Outlier is the un normale value that in our data
## we decide to keep as number of outliers is 0 (meaning that there is no outlier)
