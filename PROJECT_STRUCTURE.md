# Customer Segmentation Project

## Project Structure

```
customer_segmentation/
├── Mall_Customers.csv          # Customer dataset
├── customer_segmentation.py     # Main analysis script
├── main.py                     # Entry point
├── predict.py                  # Prediction script
├── config.py                   # Configuration
├── data_loader.py              # Data loading utilities
├── model_persistence.py        # Model save/load
├── requirements.txt            # Dependencies
├── setup.py                    # Package setup
├── README.md                   # Documentation
├── LICENSE                     # License
├── .gitignore                  # Git ignore
├── clustering/
│   ├── __init__.py
│   └── kmeans.py              # K-Means implementation
├── visualization/
│   ├── __init__.py
│   └── plots.py               # Plotting functions
└── models/
    └── customer_segmentation_model.pkl  # Saved model
```

## Running the Project

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run main analysis:
```bash
python customer_segmentation.py
```

3. Run prediction:
```bash
python predict.py
```

## Cluster Analysis Results

The model identifies 5 customer segments:

| Cluster | Customers | Avg Income | Avg Spending | Characteristics |
|---------|-----------|------------|--------------|-----------------|
| 1       | 81        | $55.30k    | 49.52        | Medium Income, Medium Spending |
| 2       | 39        | $86.54k    | 82.13        | High Income, High Spending |
| 3       | 22        | $25.73k    | 79.36        | Low Income, High Spending |
| 4       | 35        | $88.20k    | 17.11        | High Income, Low Spending |
| 5       | 23        | $26.30k    | 20.91        | Low Income, Low Spending |

## Generated Files

- `elbow_method.png` - Elbow method visualization
- `customer_clusters.png` - Cluster scatter plot
- `models/customer_segmentation_model.pkl` - Saved model
