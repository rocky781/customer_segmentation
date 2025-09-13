"""
Prediction script for customer segmentation.
Allows predicting cluster for new customers using saved model.
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from model_persistence import load_model
from clustering.kmeans import get_cluster_characteristics


def predict_customer_cluster(annual_income, spending_score, model_filename='customer_segmentation_model.pkl'):
    """
    Predict which cluster a new customer belongs to.
    
    Args:
        annual_income (float): Annual income in thousands of dollars
        spending_score (float): Spending score (1-100)
        model_filename (str): Name of the saved model file
        
    Returns:
        dict: Prediction result with cluster info
    """
    # Load the model
    model = load_model(model_filename)
    
    # Make prediction
    cluster = model.predict([[annual_income, spending_score]])[0]
    
    # Get cluster centroid
    centroids = model.cluster_centers_
    cluster_centroid = centroids[cluster]
    
    # Get characteristics
    characteristics = get_cluster_characteristics(cluster_centroid[0], cluster_centroid[1])
    
    result = {
        'annual_income': annual_income,
        'spending_score': spending_score,
        'predicted_cluster': cluster + 1,  # 1-indexed for display
        'cluster_characteristics': characteristics,
        'centroid': cluster_centroid.tolist()
    }
    
    return result


def main():
    """Interactive prediction console."""
    print("=" * 50)
    print("Customer Segmentation Prediction Tool")
    print("=" * 50)
    
    # Check if model exists
    model_path = os.path.join('models', 'customer_segmentation_model.pkl')
    if not os.path.exists(model_path):
        print("\nError: Model not found!")
        print("Please run customer_segmentation.py first to train the model.")
        return
    
    while True:
        print("\n" + "-" * 50)
        print("Enter customer details (or 'q' to quit)")
        
        try:
            income_input = input("Annual Income (k$): ")
            if income_input.lower() == 'q':
                break
                
            spending_input = input("Spending Score (1-100): ")
            if spending_input.lower() == 'q':
                break
            
            annual_income = float(income_input)
            spending_score = float(spending_input)
            
            # Validate inputs
            if annual_income < 0 or spending_score < 0 or spending_score > 100:
                print("Invalid input! Income must be positive, spending score between 1-100")
                continue
            
            # Make prediction
            result = predict_customer_cluster(annual_income, spending_score)
            
            print("\n" + "=" * 50)
            print("PREDICTION RESULT")
            print("=" * 50)
            print(f"Annual Income: ${result['annual_income']}k")
            print(f"Spending Score: {result['spending_score']}")
            print(f"Predicted Cluster: {result['predicted_cluster']}")
            print(f"Cluster Characteristics: {result['cluster_characteristics']}")
            print("=" * 50)
            
        except ValueError:
            print("Invalid input! Please enter numeric values.")
        except KeyboardInterrupt:
            break
    
    print("\nThank you for using Customer Segmentation Prediction Tool!")


if __name__ == "__main__":
    main()
