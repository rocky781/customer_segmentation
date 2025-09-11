"""Data loading utilities for customer segmentation."""

from .data_loader import (
    load_customer_data,
    get_top_rows,
    get_last_rows,
    get_dataset_shape,
    get_dataset_info,
    check_missing_values,
    get_statistics,
    prepare_clustering_features,
    get_column_names
)

__all__ = [
    'load_customer_data',
    'get_top_rows',
    'get_last_rows',
    'get_dataset_shape',
    'get_dataset_info',
    'check_missing_values',
    'get_statistics',
    'prepare_clustering_features',
    'get_column_names'
]
