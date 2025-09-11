"""Example usage of customer segmentation modules."""

# Example 1: Load data and explore
from data_loader import load_customer_data, get_top_rows, get_statistics
from clustering import train_kmeans_model, get_cluster_centroids
from model_persistence import save_model

# Load data
data = load_customer_data('Mall_Customers.csv')
print("Dataset loaded successfully!")
print(get_top_rows(data))

# Get statistics
print("\nStatistics:")
print(get_statistics(data))

# Prepare features
X = data[['Annual Income (k$)', 'Spending Score (1-100)']]

# Train model
kmeans, labels = train_kmeans_model(X, n_clusters=5)
print(f"\nTrained model with inertia: {kmeans.inertia_:.2f}")

# Get centroids
centroids = get_cluster_centroids(kmeans)
print(f"\nCluster centroids:\n{centroids}")

# Save model
save_model(kmeans, 'example_model.pkl')
print("\nModel saved!")
