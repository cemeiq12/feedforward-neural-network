"""
Data Generator for Neural Network Training
Creates synthetic datasets for demonstration purposes
"""

import numpy as np
from typing import Tuple
from sklearn.datasets import make_classification, make_regression, make_blobs
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split

def generate_classification_data(n_samples: int = 1000, n_features: int = 10, 
                               n_classes: int = 3, n_informative: int = 5,
                               n_redundant: int = 2, n_clusters_per_class: int = 1,
                               random_state: int = 42) -> Tuple:
    """
    Generate synthetic classification dataset
    
    Args:
        n_samples: Number of samples
        n_features: Number of features
        n_classes: Number of classes
        n_informative: Number of informative features
        n_redundant: Number of redundant features
        n_clusters_per_class: Number of clusters per class
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of (X_train, y_train, X_test, y_test)
    """
    # Generate synthetic classification data
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=n_redundant,
        n_classes=n_classes,
        n_clusters_per_class=n_clusters_per_class,
        random_state=random_state
    )
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Convert to one-hot encoding
    encoder = OneHotEncoder(sparse_output=False)
    y_encoded = encoder.fit_transform(y.reshape(-1, 1))
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded, test_size=0.2, random_state=random_state
    )
    
    # Return in standard format: (n_samples, n_features) for X, (n_samples, n_classes) for y
    # No transposition needed - sklearn returns the correct format
    return X_train, y_train, X_test, y_test

def generate_regression_data(n_samples: int = 1000, n_features: int = 10,
                           n_informative: int = 5, random_state: int = 42) -> Tuple:
    """
    Generate synthetic regression dataset
    
    Args:
        n_samples: Number of samples
        n_features: Number of features
        n_informative: Number of informative features
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of (X_train, y_train, X_test, y_test)
    """
    # Generate synthetic regression data
    X, y = make_regression(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=n_informative,
        random_state=random_state
    )
    
    # Scale features
    scaler_X = StandardScaler()
    X_scaled = scaler_X.fit_transform(X)
    
    # Scale target
    scaler_y = StandardScaler()
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1))
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_scaled, test_size=0.2, random_state=random_state
    )
    
    # Return in standard format: (n_samples, n_features) for X, (n_samples, 1) for y
    return X_train, y_train, X_test, y_test

def generate_blob_data(n_samples: int = 1000, n_features: int = 2, 
                      n_centers: int = 3, cluster_std: float = 1.0,
                      random_state: int = 42) -> Tuple:
    """
    Generate blob dataset (good for visualization)
    
    Args:
        n_samples: Number of samples
        n_features: Number of features (2 for 2D visualization)
        n_centers: Number of cluster centers
        cluster_std: Standard deviation of clusters
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of (X_train, y_train, X_test, y_test)
    """
    # Generate blob data
    X, y = make_blobs(
        n_samples=n_samples,
        n_features=n_features,
        centers=n_centers,
        cluster_std=cluster_std,
        random_state=random_state
    )
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Convert to one-hot encoding
    encoder = OneHotEncoder(sparse_output=False)
    y_encoded = encoder.fit_transform(y.reshape(-1, 1))
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded, test_size=0.2, random_state=random_state
    )
    
    # Return in standard format: (n_samples, n_features) for X, (n_samples, n_classes) for y
    return X_train, y_train, X_test, y_test

def generate_xor_data(n_samples: int = 1000, noise: float = 0.1,
                     random_state: int = 42) -> Tuple:
    """
    Generate XOR dataset (non-linearly separable)
    
    Args:
        n_samples: Number of samples per class
        noise: Amount of noise in the data
        random_state: Random seed for reproducibility
        
    Returns:
        Tuple of (X_train, y_train, X_test, y_test)
    """
    np.random.seed(random_state)
    
    # Generate XOR pattern
    n_per_class = n_samples // 4
    
    # Class 0: (0,0) and (1,1)
    class0_1 = np.random.randn(n_per_class, 2) * noise
    class0_2 = np.random.randn(n_per_class, 2) * noise + np.array([1, 1])
    
    # Class 1: (0,1) and (1,0)
    class1_1 = np.random.randn(n_per_class, 2) * noise + np.array([0, 1])
    class1_2 = np.random.randn(n_per_class, 2) * noise + np.array([1, 0])
    
    # Combine data
    X = np.vstack([class0_1, class0_2, class1_1, class1_2])
    y = np.hstack([np.zeros(2*n_per_class), np.ones(2*n_per_class)])
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Convert to one-hot encoding
    encoder = OneHotEncoder(sparse_output=False)
    y_encoded = encoder.fit_transform(y.reshape(-1, 1))
    
    # Split into train and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y_encoded, test_size=0.2, random_state=random_state
    )
    
    # Return in standard format: (n_samples, n_features) for X, (n_samples, n_classes) for y
    return X_train, y_train, X_test, y_test

def generate_data(dataset_type: str = 'classification', **kwargs) -> Tuple:
    """
    Main function to generate different types of datasets
    
    Args:
        dataset_type: Type of dataset ('classification', 'regression', 'blob', 'xor')
        **kwargs: Additional arguments for specific dataset generators
        
    Returns:
        Tuple of (X_train, y_train, X_test, y_test)
    """
    if dataset_type == 'classification':
        return generate_classification_data(**kwargs)
    elif dataset_type == 'regression':
        return generate_regression_data(**kwargs)
    elif dataset_type == 'blob':
        return generate_blob_data(**kwargs)
    elif dataset_type == 'xor':
        return generate_xor_data(**kwargs)
    else:
        raise ValueError(f"Unknown dataset type: {dataset_type}")

def load_real_dataset(dataset_name: str = 'iris', test_size: float = 0.2) -> Tuple:
    """
    Load real datasets from scikit-learn
    
    Args:
        dataset_name: Name of dataset ('iris', 'digits', 'breast_cancer')
        test_size: Fraction of data to use for testing
        
    Returns:
        Tuple of (X_train, y_train, X_test, y_test)
    """
    try:
        if dataset_name == 'iris':
            from sklearn.datasets import load_iris
            data = load_iris()
        elif dataset_name == 'digits':
            from sklearn.datasets import load_digits
            data = load_digits()
        elif dataset_name == 'breast_cancer':
            from sklearn.datasets import load_breast_cancer
            data = load_breast_cancer()
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        
        X, y = data.data, data.target
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Convert to one-hot encoding
        encoder = OneHotEncoder(sparse_output=False)
        y_encoded = encoder.fit_transform(y.reshape(-1, 1))
        
        # Split into train and test sets
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_encoded, test_size=test_size, random_state=42
        )
        
        # Return in standard format: (n_samples, n_features) for X, (n_samples, n_classes) for y
        return X_train, y_train, X_test, y_test
        
    except ImportError:
        print("Scikit-learn not available. Using synthetic data instead.")
        return generate_classification_data() 