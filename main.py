# ================================
# Mall Customer Segmentation
# K-Means Clustering (VS Code)
# ================================

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# -------------------------------
# 1. Load Dataset
# -------------------------------
df = pd.read_csv(r"C:\Users\prpra\practice\Mall_Customers.csv")

print("First 5 rows:")
print(df.head())
print("\nDataset Info:")
print(df.info())

# -------------------------------
# 2. Basic Checks
# -------------------------------
print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

# -------------------------------
# 3. Drop CustomerID
# -------------------------------
df.drop("CustomerID", axis=1, inplace=True)

# -------------------------------
# 4. Encode Gender
# -------------------------------
le = LabelEncoder()
df["Gender"] = le.fit_transform(df["Gender"])

# -------------------------------
# 5. Feature Selection
# -------------------------------
X = df[["Age", "Annual Income (k$)", "Spending Score (1-100)"]]

# -------------------------------
# 6. Feature Scaling
# -------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -------------------------------
# 7. Elbow Method
# -------------------------------
wcss = []

for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

plt.figure(figsize=(7,5))
plt.plot(range(1, 11), wcss, marker='o')
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.title("Elbow Method for Optimal K")
plt.show()

# -------------------------------
# 8. Train K-Means Model
# -------------------------------
kmeans = KMeans(n_clusters=5, random_state=42)
df["Cluster"] = kmeans.fit_predict(X_scaled)

# -------------------------------
# 9. Silhouette Score
# -------------------------------
score = silhouette_score(X_scaled, df["Cluster"])
print("\nSilhouette Score:", score)

# -------------------------------
# 10. Visualize Clusters (2D)
# -------------------------------
plt.figure(figsize=(8,6))
plt.scatter(
    X_scaled[:,1],  # Annual Income
    X_scaled[:,2],  # Spending Score
    c=df["Cluster"],
    cmap="viridis"
)
plt.xlabel("Annual Income (scaled)")
plt.ylabel("Spending Score (scaled)")
plt.title("Customer Segments")
plt.show()

# -------------------------------
# 11. Cluster Profiling
# -------------------------------
print("\nCluster Profile (Mean Values):")
print(df.groupby("Cluster").mean())

# -------------------------------
# 12. Save Segmented Data
# -------------------------------
df.to_csv("segmented_customers.csv", index=False)
print("\nSegmented data saved as 'segmented_customers.csv'")
