
import pandas as pd

# Load business dataset
data = pd.read_csv("business_data.csv")

print("BUSINESS DATASET")
print("================")

print(data.to_string(index=False))

print("\nTotal Products:", data["Product"].nunique())

print("Total Sales Units:", data["Units_Sold"].sum())

print("\nDataset loaded successfully!")
