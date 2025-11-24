# Importing libraries
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Loading the dataset
df = pd.read_csv("dataset/raw-data.csv")

# Convert all string columns to lowercase and strip spaces
for col in df.select_dtypes(include='object').columns:
    df[col] = df[col].str.lower().str.strip()

# Convert 'yes/no' columns to 0/1
yes_no_cols = [col for col in df.columns if df[col].dropna().isin(['yes','no']).all()]
for col in yes_no_cols:
    df[col] = df[col].map({'yes': 1, 'no': 0})

# Handle 'TotalCharges' which may have spaces
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)

# Drop duplicates
df = df.drop_duplicates()

# One-hot encode for remaining categorical variables
cat_cols = df.select_dtypes(include='object').columns.tolist()
df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

# Scale numerical features
num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
scaler = StandardScaler()
df[num_cols] = scaler.fit_transform(df[num_cols])

# Save the cleaned dataset
df.to_csv("dataset/cleaned_data.csv", index=False)

print("Data cleaning and preprocessing completed. Cleaned data saved as 'dataset/cleaned_data.csv'")