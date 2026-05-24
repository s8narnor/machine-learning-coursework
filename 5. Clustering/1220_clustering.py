# Assignment 5: Implementing the k-Means Clustering Algorithm
# Dataset: Mall Custumers Dataset
# Name: Sarthak Narnor
# Roll No: 1220

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import sys

class KMeans:
    def __init__(self, k, max_iters=100, tolerance=1e-4):
        self.k = k
        self.max_iters = max_iters
        self.tolerance = tolerance
        self.centroids = None

    def _euclidean_distance(self, p1, p2):
        return np.linalg.norm(p1 - p2)

    def fit(self, X):
        n_samples, n_features = X.shape
        # Randomly select 'k' data points from X as initial centroids
        random_indices = np.random.choice(n_samples, self.k, replace=False)
        self.centroids = X[random_indices]
        
        for i in range(self.max_iters):
            old_centroids = np.copy(self.centroids)
            
            # Assign each sample to the nearest centroid
            labels = self._assign_clusters(X)

            # Recalculate centroids as the mean of assigned samples
            new_centroids = np.zeros((self.k, n_features))
            for cluster_idx in range(self.k):
                # Get all points assigned to this cluster
                points_in_cluster = X[labels == cluster_idx]
                
                if len(points_in_cluster) > 0:
                    # Calculate new centroid
                    new_centroids[cluster_idx] = np.mean(points_in_cluster, axis=0)
                else:
                    # Handle empty cluster: re-use old centroid
                    new_centroids[cluster_idx] = old_centroids[cluster_idx]
            
            self.centroids = new_centroids
            
            # Check if centroids have moved less than the tolerance
            centroid_shift = np.sum(
                [self._euclidean_distance(old_centroids[j], self.centroids[j]) for j in range(self.k)]
            )
            
            if centroid_shift < self.tolerance:
                print(f"Converged at iteration {i+1}")
                break

    def _assign_clusters(self, X):
        n_samples = X.shape[0]
        distances = np.zeros((n_samples, self.k))
        
        # Calculate distance from each point to each centroid
        for i, centroid in enumerate(self.centroids):
            distances[:, i] = np.linalg.norm(X - centroid, axis=1)
            
        # Assign label based on the index of the minimum distance
        labels = np.argmin(distances, axis=1)
        return labels

    def predict(self, X_test):
        if self.centroids is None:
            raise Exception("Model not fitted yet. Call fit(X) first.")
            
        # This is just the assignment step
        return self._assign_clusters(X_test)

    def calculate_wcss(self, X):
        if self.centroids is None:
            raise Exception("Model not fitted yet. Call fit(X) first.")
        
        wcss = 0
        labels = self.predict(X)
        
        for cluster_idx in range(self.k):
            # Get points in the current cluster
            cluster_points = X[labels == cluster_idx]
            
            if len(cluster_points) > 0:
                # Get the centroid for this cluster
                centroid = self.centroids[cluster_idx]
                
                # Sum the squared distances from each point to the centroid
                wcss += np.sum(np.linalg.norm(cluster_points - centroid, axis=1)**2)
                
        return wcss


def main():
    try:
        # Load the dataset
        data = pd.read_csv('Mall_Customers.csv')
    except FileNotFoundError:
        print("Error: 'Mall_Customers.csv' not found.")
        sys.exit(1)

    # Select the two features for clustering
    X = data[['Annual Income (k$)', 'Spending Score (1-100)']].values

    # Standardize features (mean=0, variance=1)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("Data loaded and scaled successfully.")

    print("\n--- Running Elbow Method ---")
    wcss = {}
    k_range = range(1, 11)

    for k in k_range:
        model = KMeans(k=k, max_iters=100, tolerance=1e-4)
        model.fit(X_scaled)
        inertia = model.calculate_wcss(X_scaled)
        wcss[k] = inertia
        print(f"k = {k}, WCSS = {inertia:.2f}")

    # Plot the Elbow Method
    plt.figure(figsize=(10, 6))
    plt.plot(list(wcss.keys()), list(wcss.values()), 'o-', markerfacecolor='blue', markersize=8)
    plt.title('Elbow Method for Optimal k', fontsize=16)
    plt.xlabel('Number of Clusters (k)', fontsize=12)
    plt.ylabel('WCSS (Inertia)', fontsize=12)
    plt.grid(True, linestyle='--')
    plt.xticks(k_range)
    plt.show()

    print("\n--- Running Silhouette Score Analysis ---")
    silhouette_scores = {}
    k_range_sil = range(2, 11) # Silhouette score is not defined for k=1

    for k in k_range_sil:
        model = KMeans(k=k, max_iters=100, tolerance=1e-4)
        model.fit(X_scaled)
        labels = model.predict(X_scaled)
        
        # Use scikit-learn's implementation for simplicity and correctness
        score = silhouette_score(X_scaled, labels)
        silhouette_scores[k] = score
        print(f"k = {k}, Average Silhouette Score = {score:.4f}")

    # Plot the Silhouette Scores
    plt.figure(figsize=(10, 6))
    plt.plot(list(silhouette_scores.keys()), list(silhouette_scores.values()), 'o-', markerfacecolor='green', markersize=8)
    plt.title('Average Silhouette Score vs. k', fontsize=16)
    plt.xlabel('Number of Clusters (k)', fontsize=12)
    plt.ylabel('Average Silhouette Score', fontsize=12)
    plt.grid(True, linestyle='--')
    plt.xticks(k_range_sil)
    plt.show()

    # Based on both plots, k=5 seems to be the best choice.
    best_k = 5
    print(f"\n--- Generating final plot for best k = {best_k} ---")

    # Train the final model
    final_model = KMeans(k=best_k, max_iters=100, tolerance=1e-4)
    final_model.fit(X_scaled)
    final_labels = final_model.predict(X_scaled)
    final_centroids = final_model.centroids

    # Plot the final clustering
    plt.figure(figsize=(12, 8))
    
    # Get unique labels and assign colors
    unique_labels = np.unique(final_labels)
    colors = plt.get_cmap('Set1', len(unique_labels))

    for i, label in enumerate(unique_labels):
        cluster_points = X_scaled[final_labels == label]
        plt.scatter(
            cluster_points[:, 0], 
            cluster_points[:, 1], 
            s=60, 
            color=colors(i), 
            label=f'Cluster {label+1}',
            alpha=0.7
        )

    # Plot the centroids
    plt.scatter(
        final_centroids[:, 0], 
        final_centroids[:, 1], 
        s=300, 
        c='black', 
        marker='X', 
        label='Centroids',
        edgecolor='white',
        linewidth=1
    )

    plt.title(f'k-Means Clustering of Mall Customers (k={best_k})', fontsize=18)
    plt.xlabel('Standardized Annual Income (k$)', fontsize=14)
    plt.ylabel('Standardized Spending Score (1-100)', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.axhline(0, color='grey', linewidth=0.5)
    plt.axvline(0, color='grey', linewidth=0.5)
    plt.show()

if __name__ == "__main__":
    main()
