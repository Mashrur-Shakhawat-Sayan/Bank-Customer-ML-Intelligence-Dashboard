import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

# Load Dataset
df = pd.read_csv("data/bank.csv")

# Basic Information
print("\nFirst 5 Rows:\n")
print(df.head())

print("\nDataset Shape:\n")
print(df.shape)

print("\nDataset Info:\n")
print(df.info())

print("\nMissing Values:\n")
print(df.isnull().sum())

print("\nStatistical Summary:\n")
print(df.describe())

# Age Distribution
plt.figure(figsize=(8,5))
sns.histplot(df['age'], bins=30, kde=True)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.savefig("images/age_distribution.png")
plt.show()

# Job Distribution
plt.figure(figsize=(12,6))
sns.countplot(x='job', data=df)
plt.xticks(rotation=45)
plt.title("Job Distribution")
plt.savefig("images/job_distribution.png")
plt.show()

# Marital Status
plt.figure(figsize=(6,4))
sns.countplot(x='marital', data=df)
plt.title("Marital Status Distribution")
plt.savefig("images/marital_distribution.png")
plt.show()

# Subscription Count
plt.figure(figsize=(6,4))
sns.countplot(x='y', data=df)
plt.title("Subscription Result")
plt.savefig("images/subscription_distribution.png")
plt.show()

print("\nEDA Completed Successfully.")


# ==============================
# Customer Segmentation using K-Means
# ==============================

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import joblib

# Selecting numerical features for clustering
features = df[['age', 'duration', 'campaign', 'previous', 'euribor3m', 'nr.employed']]

# Feature scaling
scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

# Elbow Method
wcss = []

for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
    kmeans.fit(scaled_features)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(8,5))
plt.plot(range(1, 11), wcss, marker='o')
plt.title("Elbow Method for Optimal Clusters")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.savefig("images/elbow_method.png")
plt.show()

# Applying K-Means with selected cluster number
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df['Customer_Segment'] = kmeans.fit_predict(scaled_features)

print("\nCustomer Segment Counts:\n")
print(df['Customer_Segment'].value_counts())

# Visualizing customer segments
plt.figure(figsize=(8,6))
sns.scatterplot(
    x=df['age'],
    y=df['duration'],
    hue=df['Customer_Segment'],
    palette='viridis'
)
plt.title("Customer Segments Based on Age and Call Duration")
plt.xlabel("Age")
plt.ylabel("Call Duration")
plt.savefig("images/customer_segments.png")
plt.show()

# Save clustered dataset
df.to_csv("data/segmented_bank_customers.csv", index=False)

# Save model and scaler
joblib.dump(kmeans, "models/kmeans_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("\nCustomer Segmentation Completed Successfully.")