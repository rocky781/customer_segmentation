"""
Analysis results and insights from customer segmentation.
"""

CLUSTER_INSIGHTS = {
    0: {
        "name": "Careful Customers",
        "description": "Customers with moderate income and moderate spending patterns",
        "marketing_strategy": "Offer loyalty programs and personalized recommendations"
    },
    1: {
        "name": "Target Customers", 
        "description": "High income customers with high spending - most valuable segment",
        "marketing_strategy": "Premium products, exclusive offers, VIP treatment"
    },
    2: {
        "name": "Careless Customers",
        "description": "Low income but high spending - potential credit risk",
        "marketing_strategy": "Budget-friendly payment plans, cautious credit extension"
    },
    3: {
        "name": "Sensible Customers",
        "description": "High income but low spending - need motivation",
        "marketing_strategy": "Quality-focused marketing, limited-time offers"
    },
    4: {
        "name": "Lost Customers",
        "description": "Low income and low spending - least engaged segment",
        "marketing_strategy": "Basic products, discount offers, re-engagement campaigns"
    }
}

def get_cluster_insight(cluster_id):
    """Get marketing insight for a specific cluster."""
    return CLUSTER_INSIGHTS.get(cluster_id, {})

def print_all_insights():
    """Print all cluster insights."""
    for cluster_id, insight in CLUSTER_INSIGHTS.items():
        print(f"\nCluster {cluster_id + 1}: {insight['name']}")
        print(f"  Description: {insight['description']}")
        print(f"  Strategy: {insight['marketing_strategy']}")
