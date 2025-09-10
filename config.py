"""
Configuration settings for customer segmentation project.
"""

# Dataset settings
DATASET_PATH = 'Mall_Customers.csv'
DATASET_COLUMNS = ['CustomerID', 'Gender', 'Age', 'Annual Income (k$)', 'Spending Score (1-100)']

# Clustering settings
DEFAULT_N_CLUSTERS = 5
MAX_CLUSTERS_FOR_ELBOW = 10
RANDOM_STATE = 42
KMEANS_INIT = 'k-means++'
KMEANS_N_INIT = 10

# Visualization settings
PLOT_DPI = 150
PLOT_FIGURE_SIZE = (12, 8)
ELBOW_PLOT_PATH = 'elbow_method.png'
CLUSTERS_PLOT_PATH = 'customer_clusters.png'
CLUSTER_SIZES_PLOT_PATH = 'cluster_sizes.png'
CLUSTER_CHARACTERISTICS_PATH = 'cluster_characteristics.png'

# Model settings
MODEL_FILENAME = 'customer_segmentation_model.pkl'
MODEL_DIRECTORY = 'models'

# Feature columns for clustering
FEATURE_COLUMNS = ['Annual Income (k$)', 'Spending Score (1-100)']

# Cluster characteristics thresholds
HIGH_INCOME_THRESHOLD = 70
LOW_INCOME_THRESHOLD = 40
HIGH_SPENDING_THRESHOLD = 60
LOW_SPENDING_THRESHOLD = 40
