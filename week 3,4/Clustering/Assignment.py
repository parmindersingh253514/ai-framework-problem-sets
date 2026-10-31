import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# 1. Load Data
iris = load_iris()
X = iris.data

# 2. Pre-processing: Feature Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Apply K-Means (k=3 for 3 species)
kmeans_raw = KMeans(n_clusters=3, random_state=42, n_init=10).fit(X)
kmeans_scaled = KMeans(n_clusters=3, random_state=42, n_init=10).fit(X_scaled)

# 4. Plot Clusters (Petal Length vs. Petal Width)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Raw Data Clustering
axes[0].scatter(X[:, 2], X[:, 3], c=kmeans_raw.labels_, cmap='viridis', edgecolor='k')
axes[0].set_title('K-Means on Raw Features')
axes[0].set_xlabel('Petal Length (cm)')
axes[0].set_ylabel('Petal Width (cm)')

# Scaled Data Clustering
axes[1].scatter(X_scaled[:, 2], X_scaled[:, 3], c=kmeans_scaled.labels_, cmap='viridis', edgecolor='k')
axes[1].set_title('K-Means on Standardized Features')
axes[1].set_xlabel('Petal Length (scaled)')
axes[1].set_ylabel('Petal Width (scaled)')

plt.tight_layout()
plt.show()