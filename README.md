# Customer Segmentation using K-Means Clustering

## Overview
This project demonstrates customer segmentation using the K-Means clustering algorithm. The goal is to group mall customers based on their annual income and spending score to help businesses understand their customer base better.

## Dataset
The dataset contains information about mall customers:
- CustomerID: Unique identifier
- Gender: Customer gender
- Age: Customer age
- Annual Income (k$): Annual income in thousands of dollars
- Spending Score (1-100): Score assigned based on customer behavior and purchasing data

## Requirements
- Python 3.x
- pandas
- numpy
- scikit-learn
- matplotlib
- joblib

Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage
Run the main script:
```bash
python customer_segmentation.py
```

## Features
1. **Data Loading & Exploration**: Load and explore the customer dataset
2. **Feature Preparation**: Extract Annual Income and Spending Score for clustering
3. **Elbow Method**: Find optimal number of clusters using the Elbow Method
4. **K-Means Clustering**: Segment customers into 5 clusters
5. **Visualization**: Visualize customer segments in 2D scatter plot
6. **Prediction**: Predict cluster for new customers
7. **Model Persistence**: Save and load trained model

## Cluster Analysis
The algorithm identifies 5 distinct customer segments:
- **Cluster 1**: Medium Income, Medium Spending
- **Cluster 2**: High Income, Low Spending  
- **Cluster 3**: Low Income, Low Spending
- **Cluster 4**: Low Income, High Spending
- **Cluster 5**: High Income, High Spending

## Author
Rakesh_A_RATHINAM_ARTS

Based on Data Thinkers YouTube Tutorial
