"""
Model persistence module for saving and loading trained K-Means models.
"""

import joblib
import os


def save_model(model, filename='customer_segmentation_model.pkl'):
    """
    Save the trained K-Means model to a file.
    
    Args:
        model: Trained KMeans model
        filename (str): Name of the file to save the model
        
    Returns:
        str: Path to the saved model
    """
    model_path = os.path.join('models', filename)
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")
    return model_path


def load_model(filename='customer_segmentation_model.pkl'):
    """
    Load a saved K-Means model from file.
    
    Args:
        filename (str): Name of the model file
        
    Returns:
        loaded model
    """
    model_path = os.path.join('models', filename)
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model


def model_exists(filename='customer_segmentation_model.pkl'):
    """
    Check if a saved model exists.
    
    Args:
        filename (str): Name of the model file
        
    Returns:
        bool: True if model exists
    """
    model_path = os.path.join('models', filename)
    return os.path.exists(model_path)


def delete_model(filename='customer_segmentation_model.pkl'):
    """
    Delete a saved model file.
    
    Args:
        filename (str): Name of the model file
    """
    model_path = os.path.join('models', filename)
    if os.path.exists(model_path):
        os.remove(model_path)
        print(f"Model {filename} deleted")
    else:
        print(f"Model {filename} not found")
