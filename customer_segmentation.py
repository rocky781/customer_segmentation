"""
Customer Segmentation using K-Means Clustering
===============================================
This project demonstrates customer segmentation using K-Means clustering algorithm.
The goal is to group customers based on their annual income and spending score.

Author: Rakesh_A_RATHINAM_ARTS
Based on: Data Thinkers YouTube Tutorial
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import joblib
import os

# Load the dataset
def load_data(file_path):
    """
    Load customer data from CSV file.
    
    Args:
        file_path: Path to the CSV file
        
    Returns:
        DataFrame: Loaded pandas DataFrame
    """
    data = pd.read_csv(file_path)
    return data

# Display top 5 rows
def display_top_rows(data):
    """Display top 5 rows of the dataset."""
    print("\n=== Top 5 Rows ===")
    print(data.head())

# Display last 5 rows
def display_last_rows(data):
    """Display last 5 rows of the dataset."""
    print("\n=== Last 5 Rows ===")
    print(data.tail())

# Display dataset shape
def display_shape(data):
    """Display number of rows and columns."""
    print("\n=== Dataset Shape ===")
    print(f"Number of rows: {data.shape[0]}")
    print(f"Number of columns: {data.shape[1]}")

# Display dataset info
def display_info(data):
    """Display information about the dataset."""
    print("\n=== Dataset Information ===")
    print(data.info())

# Check for null values
def check_null_values(data):
    """Check for null values in the dataset."""
    print("\n=== Null Values Check ===")
    print(data.isnull().sum())

# Display statistics
def display_statistics(data):
    """Display statistical summary of the dataset."""
    print("\n=== Statistical Summary ===")
    print(data.describe())

# Prepare features for clustering
def prepare_features(data):
    """
    Extract features for clustering.
    Using Annual Income and Spending Score columns.
    
    Args:
        data: DataFrame with customer data
        
    Returns:
        DataFrame: Features for clustering
    """
    X = data[['Annual Income (k$)', 'Spending Score (1-100)']]
    return X

# Find optimal clusters using Elbow Method
def find_optimal_clusters(X):
    """
    Use Elbow Method to find optimal number of clusters.
    
    Args:
        X: Feature matrix
        
    Returns:
        list: WCSS (Within Cluster Sum of Squares) values
    """
    wcss = []
    
    # Test with 1 to 10 clusters
    for i in range(1, 11):
        kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
        kmeans.fit(X)
        wcss.append(kmeans.inertia_)
    
    return wcss

# Plot Elbow Method
def plot_elbow(wcss):
    """Plot the Elbow Method graph."""
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, 11), wcss, marker='o', linestyle='--', color='b')
    plt.title('Elbow Method for Optimal Clusters', fontsize=14)
    plt.xlabel('Number of Clusters', fontsize=12)
    plt.ylabel('WCSS (Within Cluster Sum of Squares)', fontsize=12)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig('elbow_method.png', dpi=150)
    plt.close()
    print("\nElbow method plot saved as 'elbow_method.png'")

# Train K-Means with optimal clusters
def train_kmeans(X, n_clusters=5):
    """
    Train K-Means clustering model.
    
    Args:
        X: Feature matrix
        n_clusters: Number of clusters (default: 5)
        
    Returns:
        KMeans: Trained model
        numpy array: Cluster labels
    """
    kmeans = KMeans(n_clusters=n_clusters, init='k-means++', random_state=42)
    y_kmeans = kmeans.fit_predict(X)
    
    return kmeans, y_kmeans

# Visualize clusters
def visualize_clusters(X, y_kmeans, kmeans):
    """
    Visualize customer clusters in 2D scatter plot.
    
    Args:
        X: Feature matrix
        y_kmeans: Cluster labels
        kmeans: Trained KMeans model
    """
    plt.figure(figsize=(12, 8))
    
    # Define colors for 5 clusters
    colors = ['red', 'blue', 'green', 'cyan', 'magenta']
    cluster_names = ['Cluster 1', 'Cluster 2', 'Cluster 3', 'Cluster 4', 'Cluster 5']
    
    # Plot each cluster
    for i in range(5):
        plt.scatter(
            X.iloc[y_kmeans == i, 0],  # Annual Income
            X.iloc[y_kmeans == i, 1],  # Spending Score
            s=100, c=colors[i], label=cluster_names[i], alpha=0.7
        )
    
    # Plot cluster centroids
    plt.scatter(
        kmeans.cluster_centers_[:, 0],
        kmeans.cluster_centers_[:, 1],
        s=300, c='yellow', marker='*', edgecolors='black',
        label='Centroids'
    )
    
    plt.title('Customer Segmentation using K-Means Clustering', fontsize=14)
    plt.xlabel('Annual Income (k$)', fontsize=12)
    plt.ylabel('Spending Score (1-100)', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('customer_clusters.png', dpi=150)
    plt.close()
    print("Customer clusters plot saved as 'customer_clusters.png'")

# Predict cluster for new customer
def predict_cluster(kmeans, annual_income, spending_score):
    """
    Predict which cluster a new customer belongs to.
    
    Args:
        kmeans: Trained KMeans model
        annual_income: Annual income of customer
        spending_score: Spending score of customer
        
    Returns:
        int: Cluster number
    """
    prediction = kmeans.predict([[annual_income, spending_score]])[0]
    return prediction

# Save the trained model
def save_model(kmeans, filename='customer_segmentation_model.pkl'):
    """Save the trained K-Means model to a file."""
    joblib.dump(kmeans, filename)
    print(f"\nModel saved as '{filename}'")

# Load the saved model
def load_model(filename='customer_segmentation_model.pkl'):
    """Load a saved K-Means model."""
    model = joblib.load(filename)
    print(f"\nModel loaded from '{filename}'")
    return model

# Main execution
def main():
    """Main function to run customer segmentation analysis."""
    
    # Load data
    print("Loading customer data...")
    data = load_data('Mall_Customers.csv')
    
    # Display basic info
    display_top_rows(data)
    display_last_rows(data)
    display_shape(data)
    display_info(data)
    check_null_values(data)
    display_statistics(data)
    
    # Prepare features
    print("\nPreparing features for clustering...")
    X = prepare_features(data)
    print(f"Features shape: {X.shape}")
    print("\nFeatures preview:")
    print(X.head())
    
    # Find optimal clusters using Elbow Method
    print("\nFinding optimal number of clusters using Elbow Method...")
    wcss = find_optimal_clusters(X)
    print("WCSS values:", wcss)
    
    # Plot elbow method
    plot_elbow(wcss)
    
    # Train K-Means with optimal clusters (5)
    print("\nTraining K-Means with 5 clusters...")
    kmeans, y_kmeans = train_kmeans(X, n_clusters=5)
    
    # Add cluster labels to original data
    data['Cluster'] = y_kmeans
    print("\nData with cluster labels:")
    print(data.head(10))
    
    # Visualize clusters
    visualize_clusters(X, y_kmeans, kmeans)
    
    # Test prediction
    print("\n=== Testing Prediction ===")
    test_income = 15
    test_spending = 39
    cluster = predict_cluster(kmeans, test_income, test_spending)
    print(f"Customer with Annual Income ${test_income}k and Spending Score {test_spending} belongs to Cluster {cluster + 1}")
    
    # Save model
    save_model(kmeans)
    
    # Load and test saved model
    print("\n=== Testing Saved Model ===")
    loaded_model = load_model()
    cluster_loaded = loaded_model.predict([[test_income, test_spending]])[0]
    print(f"Loaded model prediction: Cluster {cluster_loaded + 1}")
    
    # Cluster analysis
    print("\n=== Cluster Analysis ===")
    for i in range(5):
        cluster_data = data[data['Cluster'] == i]
        print(f"\nCluster {i + 1}:")
        print(f"  - Number of customers: {len(cluster_data)}")
        print(f"  - Avg Annual Income: ${cluster_data['Annual Income (k$)'].mean():.2f}k")
        print(f"  - Avg Spending Score: {cluster_data['Spending Score (1-100)'].mean():.2f}")
        
        # Describe cluster characteristics
        avg_income = cluster_data['Annual Income (k$)'].mean()
        avg_spending = cluster_data['Spending Score (1-100)'].mean()
        
        if avg_income > 70 and avg_spending > 60:
            print("  - Characteristics: High Income, High Spending")
        elif avg_income > 70 and avg_spending < 40:
            print("  - Characteristics: High Income, Low Spending")
        elif avg_income < 40 and avg_spending > 60:
            print("  - Characteristics: Low Income, High Spending")
        elif avg_income < 40 and avg_spending < 40:
            print("  - Characteristics: Low Income, Low Spending")
        else:
            print("  - Characteristics: Medium Income, Medium Spending")
    
    print("\n" + "="*50)
    print("Customer Segmentation Analysis Complete!")
    print("="*50)

if __name__ == "__main__":
    main()
