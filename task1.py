import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# -----------------------------
# 1) CREATE RAW DATASET
# -----------------------------
data = {
    'Student_ID': [1, 2, 3, 4, 5, 5, 6, 7, 8, 9, 10],
    'Gender': ['M', 'F', 'F', 'M', 'F', 'F', 'M', 'M', 'F', 'M', 'F'],
    'Age': [18, 19, 20, np.nan, 21, 21, 22, 19, 18, 20, 100],
    'Study_Hours': [2, 4, 5, 3, np.nan, 6, 7, 5, 4, 3, 2],
    'Marks': [45, 67, 78, 56, 89, 89, 92, 76, 65, np.nan, 500]
}

df = pd.DataFrame(data)

print("RAW DATASET")
print(df)
print("\n" + "="*60 + "\n")

# -----------------------------
# 2) BASIC INSPECTION
# -----------------------------
print("INFO")
print(df.info())
print("\nDESCRIBE")
print(df.describe(include='all'))
print("\nMISSING VALUES")
print(df.isnull().sum())
print("\nDUPLICATES")
print(df.duplicated().sum())
print("\n" + "="*60 + "\n")

# -----------------------------
# 3) HANDLE MISSING VALUES
# -----------------------------
df['Age'] = df['Age'].fillna(df['Age'].median())
df['Study_Hours'] = df['Study_Hours'].fillna(df['Study_Hours'].mean())
df['Marks'] = df['Marks'].fillna(df['Marks'].mean())

# -----------------------------
# 4) REMOVE DUPLICATES
# -----------------------------
df = df.drop_duplicates()

# -----------------------------
# 5) REMOVE OUTLIERS USING IQR
# -----------------------------
def remove_outliers_iqr(dataframe, column):
    Q1 = dataframe[column].quantile(0.25)
    Q3 = dataframe[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    return dataframe[(dataframe[column] >= lower_bound) & (dataframe[column] <= upper_bound)]

df = remove_outliers_iqr(df, 'Age')
df = remove_outliers_iqr(df, 'Marks')

# -----------------------------
# 6) CLEANED DATASET
# -----------------------------
print("CLEANED DATASET")
print(df)
print("\nMISSING VALUES AFTER CLEANING")
print(df.isnull().sum())
print("\nDUPLICATES AFTER CLEANING")
print(df.duplicated().sum())
print("\n" + "="*60 + "\n")

# Save cleaned dataset
df.to_csv("cleaned_student_data.csv", index=False)

# -----------------------------
# 7) VISUALIZATIONS
# -----------------------------
sns.set_style("whitegrid")

# 7.1 Gender distribution
plt.figure(figsize=(6, 4))
sns.countplot(x='Gender', data=df)
plt.title('Gender Distribution')
plt.xlabel('Gender')
plt.ylabel('Count')
plt.tight_layout()
plt.show()

# 7.2 Study Hours vs Marks
plt.figure(figsize=(7, 5))
sns.scatterplot(x='Study_Hours', y='Marks', data=df, s=100)
plt.title('Study Hours vs Marks')
plt.xlabel('Study Hours')
plt.ylabel('Marks')
plt.tight_layout()
plt.show()

# 7.3 Marks distribution
plt.figure(figsize=(7, 5))
sns.histplot(df['Marks'], bins=8, kde=True)
plt.title('Marks Distribution')
plt.xlabel('Marks')
plt.ylabel('Frequency')
plt.tight_layout()
plt.show()

# 7.4 Boxplot of Marks
plt.figure(figsize=(7, 5))
sns.boxplot(y=df['Marks'])
plt.title('Boxplot of Marks')
plt.ylabel('Marks')
plt.tight_layout()
plt.show()

# 7.5 Correlation heatmap
plt.figure(figsize=(6, 4))
corr = df[['Age', 'Study_Hours', 'Marks']].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', linewidths=0.5)
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.show()

# -----------------------------
# 8) KEY FINDINGS
# -----------------------------
print("KEY FINDINGS")
print("1. Missing values were handled using median/mean imputation.")
print("2. Duplicate rows were removed.")
print("3. Outliers in Age and Marks were removed using IQR method.")
print("4. Higher study hours generally show better marks.")
print("5. The cleaned dataset is saved as 'cleaned_student_data.csv'.")

# -----------------------------
# 9) OPTIONAL SUMMARY STATS
# -----------------------------
print("\nFINAL SUMMARY STATISTICS")
print(df.describe())