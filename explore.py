import pandas as pd

# Load dataset
df = pd.read_csv("data/data_for_training.csv")

# Show first 5 rows
print("\n--- FIRST 5 ROWS ---")
print(df.head())

# Show column names and data types
print("\n--- DATA INFO ---")
print(df.info())

# Check missing values
print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

# Basic statistics
print("\n--- STATISTICS ---")
print(df.describe())

print("\n--- TARGET DISTRIBUTION ---")
print(df["target"].value_counts())
print(df["target"].value_counts(normalize=True))