"""
Main entry point for Customer Segmentation project.
This script orchestrates the entire customer segmentation workflow.
"""

import pandas as pd
import numpy as np
from data_loader import (
    load_customer_data,
    get_top_rows,
    get_dataset_shape,
    get_dataset_info,
    check_missing_values,
    get_statistics,
    prepare_clustering_features
)
from clustering import (
    calculate_wcss,
    train_kmeans_model,
    get_cluster_centroids,
    analyze_clusters,
    get_cluster_characteristics
)
from visualization.plots import (
    plot_elbow_method,
    plot_customer_clusters,
    plot_cluster_characteristics
)
from model_persistence import save_model, load_model
import config


def main():
    """Main function to run customer segmentation analysis."""
    
    print("=" * 60)
    print("CUSTOMER SEGMENTATION USING K-MEANS CLUSTERING")
    print("=" * 60)
    
    # Step 1: Load and explore data
    print("\n[STEP 1] Loading and exploring data...")
    data = load_customer_data(config.DATASET_PATH)
    
    print(f"\nDataset shape: {get_dataset_shape(data)}")
    print(f"\nColumn names: {list(data.columns)}")
    
    print("\n--- First 5 rows ---")
    print(get_top_rows(data))
    
    print("\n--- Dataset Info ---")
    get_dataset_info(data)
    
    print("\n--- Missing Values ---")
    print(check_missing_values(data))
    
    print("\n--- Statistical Summary ---")
    print(get_statistics(data))
    
    # Step 2: Prepare features for clustering
    print("\n[STEP 2] Preparing features for clustering...")
    X = prepare_clustering_features(data)
    print(f"Features shape: {X.shape}")
    print("\nFeatures preview:")
    print(X.head())
    
    # Step 3: Find optimal clusters using Elbow Method
    print("\n[STEP 3] Finding optimal number of clusters...")
    wcss = calculate_wcss(X, max_clusters=config.MAX_CLUSTERS_FOR_ELBOW)
    print("WCSS values for clusters 1-10:", [round(w, 2) for w in wcss])
    
    # Plot elbow method
    plot_elbow_method(wcss, save_path=config.ELBOW_PLOT_PATH)
    
    # Step 4: Train K-Means model
    print("\n[STEP 4] Training K-Means model...")
    n_clusters = config.DEFAULT_N_CLUSTERS
    print(f"Number of clusters: {n_clusters}")
    
    kmeans, cluster_labels = train_kmeans_model(
        X, 
        n_clusters=n_clusters,
        random_state=config.RANDOM_STATE
    )
    
    # Add cluster labels to data
    data['Cluster'] = cluster_labels
    print("\nData with cluster labels:")
    print(data.head(10))
    
    # Step 5: Visualize clusters
    print("\n[STEP 5] Visualizing clusters...")
    centroids = get_cluster_centroids(kmeans)
    plot_customer_clusters(X, cluster_labels, centroids, save_path=config.CLUSTERS_PLOT_PATH)
    
    # Step 6: Analyze clusters
    print("\n[STEP 6] Analyzing clusters...")
    cluster_analysis = analyze_clusters(X, cluster_labels, data)
    
    for cluster_id, stats in cluster_analysis.items():
        characteristics = get_cluster_characteristics(
            stats['avg_income'], 
            stats['avg_spending']
        )
        print(f"\nCluster {cluster_id + 1}:")
        print(f"  Customers: {stats['count']}")
        print(f"  Avg Annual Income: ${stats['avg_income']:.2f}k")
        print(f"  Avg Spending Score: {stats['avg_spending']:.2f}")
        print(f"  Characteristics: {characteristics}")
    
    # Plot cluster characteristics
    plot_cluster_characteristics(cluster_analysis, save_path=config.CLUSTER_CHARACTERISTICS_PATH)
    
    # Step 7    print("\n: Save model
[STEP 7] Saving model...")
    save_model(kmeans, config.MODEL_FILENAME)
    
    # Step 8: Test prediction
    print("\n[STEP 8] Testing prediction...")
    test_income = 15
    test_spending = 39
    
    # Load model and predict
    loaded_model = load_model(config.MODEL_FILENAME)
    cluster = loaded_model.predict([[test_income, test_spending]])[0]
    
    print(f"\nTest Prediction:")
    print(f"  Annual Income: ${test_income}k")
    print(f"  Spending Score: {test_spending}")
    print(f"  Predicted Cluster: {cluster + 1}")
    
    characteristics = get_cluster_characteristics(
        centroids[cluster][0],
        centroids[cluster][1]
    )
    print(f"  Cluster Characteristics: {characteristics}")
    
    print("\n" + "=" * 60)
    print("CUSTOMER SEGMENTATION COMPLETE!")
    print("=" * 60)
    print("\nGenerated files:")
    print(f"  - {config.ELBOW_PLOT_PATH}")
    print(f"  - {config.CLUSTERS_PLOT_PATH}")
    print(f"  - {config.CLUSTER_CHARACTERISTICS_PATH}")
    print(f"  - models/{config.MODEL_FILENAME}")


if __name__ == "__main__":
    main()
