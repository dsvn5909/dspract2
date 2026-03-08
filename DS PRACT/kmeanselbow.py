import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
# Load the Iris dataset
iris = load_iris()
iris_df = pd.DataFrame(
 data=np.c_[iris['data'], iris['target']],
 columns=iris['feature_names'] + ['target']
)
# Selecting features
X = iris_df.drop('target', axis=1)
# Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
# Determine the optimal number of clusters using the elbow method
wcss = []
for i in range(1, 11):
 kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
 kmeans.fit(X_scaled)
 wcss.append(kmeans.inertia_)
# Plot the elbow method
plt.figure(figsize=(8, 6))
plt.plot(range(1, 11), wcss, marker='o', linestyle='--')
plt.title("Elbow Method")
plt.xlabel("Number of Clusters")
plt.ylabel("WCSS")
plt.show()
# Apply K-Means clustering with 3 clusters
kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42)
kmeans.fit(X_scaled)
# PCA for visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
centroids = kmeans.cluster_centers_
labels = kmeans.labels_
# Plot clusters
plt.figure(figsize=(8, 6))
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap="viridis", s=50, alpha=0.6)
plt.scatter(
 pca.transform(centroids)[:, 0],
 pca.transform(centroids)[:, 1],
 c='red', s=200, marker='X', edgecolor='black'
)
plt.title("K-Means Clustering (Iris Dataset)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.colorbar()
plt.show()
# Analyze cluster characteristics
cluster_df = iris_df.copy()
cluster_df['cluster'] = labels
for cluster in sorted(cluster_df['cluster'].unique()):
 print(f"\nCluster {cluster}:")
 print(cluster_df[cluster_df['cluster'] == cluster].describe())
