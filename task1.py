# Step 1: Import all necessary libraries
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

# Step 2: Load the dataset
# Ensure 'train.csv' is in the same directory
try:
    df = pd.read_csv('Titanic-Dataset.csv')
    print("Dataset loaded successfully.")
except FileNotFoundError:
    print("Error: 'train.csv' not found. Please make sure the file is in the correct directory.")
    exit()

# --- Initial Data Exploration ---
print("\n--- Initial Data Exploration ---")
print("Original shape of the dataset:", df.shape)
print("\nBasic Info:")
df.info()
print("\nMissing values before cleaning:")
print(df.isnull().sum())


# --- Step 3: Handle Missing Values ---
print("\n--- Step 3: Handling Missing Values ---")

# Fill missing 'Age' with the median value
df['Age'].fillna(df['Age'].median(), inplace=True)
print("Missing 'Age' values filled with median.")

# Fill missing 'Embarked' with the most frequent value (mode)
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)
print("Missing 'Embarked' values filled with mode.")

# Drop the 'Cabin' column due to too many missing values
df.drop('Cabin', axis=1, inplace=True)
print("'Cabin' column dropped.")

# Verify that there are no more missing values in these columns
print("\nMissing values after handling:")
print(df.isnull().sum())


# --- Step 4: Convert Categorical Features to Numerical ---
print("\n--- Step 4: Converting Categorical Features ---")

# Use one-hot encoding for 'Sex' and 'Embarked' columns
df = pd.get_dummies(df, columns=['Sex', 'Embarked'], drop_first=True)
print("'Sex' and 'Embarked' columns converted using one-hot encoding.")

# Drop columns that are not useful for modeling
df.drop(['Name', 'Ticket', 'PassengerId'], axis=1, inplace=True)
print("'Name', 'Ticket', and 'PassengerId' columns dropped.")


# --- Step 5: Visualize and Remove Outliers ---
print("\n--- Step 5: Handling Outliers in 'Fare' ---")

# Visualize outliers in the 'Fare' column using a boxplot
plt.figure(figsize=(10, 5))
sns.boxplot(x=df['Fare'])
plt.title('Boxplot of Fare (Before Outlier Removal)')
plt.show()

# Calculate IQR to find and remove outliers
Q1 = df['Fare'].quantile(0.25)
Q3 = df['Fare'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

# Keep rows that are within the lower and upper bounds
initial_rows = df.shape[0]
df = df[(df['Fare'] >= lower_bound) & (df['Fare'] <= upper_bound)]
rows_after_removal = df.shape[0]
print(f"{initial_rows - rows_after_removal} outlier rows removed from 'Fare'.")


# --- Step 6: Feature Scaling (Standardization) ---
print("\n--- Step 6: Applying Feature Scaling ---")

# Identify numerical columns that need to be scaled
columns_to_scale = ['Age', 'Fare', 'Pclass', 'SibSp', 'Parch']

# Initialize the StandardScaler
scaler = StandardScaler()

# Fit and transform the data
df[columns_to_scale] = scaler.fit_transform(df[columns_to_scale])
print("Standardization applied to numerical columns.")


# --- Final Output ---
print("\n--- Final Cleaned and Preprocessed Data ---")
print("Final shape of the dataset:", df.shape)
print("\nFirst 5 rows of the final dataset:")
print(df.head())