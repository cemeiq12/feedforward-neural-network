"""
Utility functions for neural network visualization and analysis
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.manifold import TSNE
import seaborn as sns

def plot_training_history(history: Dict[str, List[float]], save_path: str = None):
    """
    Plot training history (loss and accuracy curves)
    
    Args:
        history: Dictionary containing training history
        save_path: Optional path to save the plot
    """
    try:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot training and validation loss
        ax1.plot(history['train_loss'], label='Training Loss', linewidth=2)
        ax1.plot(history['val_loss'], label='Validation Loss', linewidth=2)
        ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch', fontsize=12)
        ax1.set_ylabel('Loss', fontsize=12)
        ax1.legend(fontsize=11)
        ax1.grid(True, alpha=0.3)
        ax1.set_facecolor('#f8f9fa')
        
        # Plot training and validation accuracy
        ax2.plot(history['train_accuracy'], label='Training Accuracy', linewidth=2)
        ax2.plot(history['val_accuracy'], label='Validation Accuracy', linewidth=2)
        ax2.set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch', fontsize=12)
        ax2.set_ylabel('Accuracy', fontsize=12)
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)
        ax2.set_facecolor('#f8f9fa')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training history plot saved to {save_path}")
        
        plt.show()
        
    except ImportError:
        print("Matplotlib not available. Cannot plot training history.")

def plot_predictions(X: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, 
                    accuracy: float, save_path: str = None):
    """
    Plot prediction results and confusion matrix
    
    Args:
        X: Input features
        y_true: True labels
        y_pred: Predicted labels
        accuracy: Model accuracy
        save_path: Optional path to save the plot
    """
    try:
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # Plot 1: Confusion Matrix
        cm = confusion_matrix(y_true, y_pred)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=range(len(np.unique(y_true))),
                   yticklabels=range(len(np.unique(y_true))),
                   ax=axes[0])
        axes[0].set_title('Confusion Matrix', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Predicted Label', fontsize=12)
        axes[0].set_ylabel('True Label', fontsize=12)
        
        # Plot 2: Feature distribution by class (first 2 features)
        if X.shape[1] >= 2:  # Check number of features (columns)
            for class_label in np.unique(y_true):
                mask = y_true == class_label
                axes[1].scatter(X[mask, 0], X[mask, 1], 
                               label=f'Class {class_label}', alpha=0.7)
            axes[1].set_title('Feature Distribution by Class\n(First 2 Features)', 
                             fontsize=14, fontweight='bold')
            axes[1].set_xlabel('Feature 1', fontsize=12)
            axes[1].set_ylabel('Feature 2', fontsize=12)
            axes[1].legend()
            axes[1].grid(True, alpha=0.3)
        else:
            axes[1].text(0.5, 0.5, 'Not enough features\nfor 2D visualization', 
                        ha='center', va='center', transform=axes[1].transAxes)
            axes[1].set_title('Feature Visualization', fontsize=14, fontweight='bold')
        
        # Plot 3: Prediction accuracy by class
        class_accuracies = []
        class_labels = []
        for class_label in np.unique(y_true):
            mask = y_true == class_label
            if np.sum(mask) > 0:
                class_acc = np.mean(y_pred[mask] == y_true[mask])
                class_accuracies.append(class_acc)
                class_labels.append(f'Class {class_label}')
        
        bars = axes[2].bar(class_labels, class_accuracies, 
                           color=['#ff7f0e', '#2ca02c', '#d62728', '#9467bd'][:len(class_labels)])
        axes[2].set_title('Accuracy by Class', fontsize=14, fontweight='bold')
        axes[2].set_ylabel('Accuracy', fontsize=12)
        axes[2].set_ylim(0, 1)
        
        # Add value labels on bars
        for bar, acc in zip(bars, class_accuracies):
            height = bar.get_height()
            axes[2].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{acc:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # Add overall accuracy as text
        fig.suptitle(f'Model Performance Analysis\nOverall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)', 
                    fontsize=16, fontweight='bold', y=1.02)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Predictions plot saved to {save_path}")
        
        plt.show()
        
    except ImportError:
        print("Matplotlib or seaborn not available. Cannot plot predictions.")

def plot_decision_boundary(model, X: np.ndarray, y: np.ndarray, 
                          resolution: int = 100, save_path: str = None):
    """
    Plot decision boundary for 2D data
    
    Args:
        model: Trained neural network model
        X: Input features (2D)
        y: Labels
        resolution: Resolution of the decision boundary
        save_path: Optional path to save the plot
    """
    try:
        if X.shape[0] != 2:
            print("Decision boundary plotting requires 2D features")
            return
        
        # Create mesh grid
        x_min, x_max = X[0, :].min() - 0.5, X[0, :].max() + 0.5
        y_min, y_max = X[1, :].min() - 0.5, X[1, :].max() + 0.5
        
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, resolution),
                            np.linspace(y_min, y_max, resolution))
        
        # Make predictions on mesh grid
        grid_points = np.vstack([xx.ravel(), yy.ravel()])
        predictions = model.predict(grid_points)
        
        # Reshape predictions
        predictions = predictions.reshape(xx.shape)
        
        # Plot decision boundary
        plt.figure(figsize=(10, 8))
        plt.contourf(xx, yy, predictions, alpha=0.8, cmap='RdYlBu')
        
        # Plot data points
        for class_label in np.unique(y):
            mask = y == class_label
            plt.scatter(X[0, mask], X[1, mask], 
                       label=f'Class {class_label}', alpha=0.8, s=50)
        
        plt.title('Decision Boundary', fontsize=16, fontweight='bold')
        plt.xlabel('Feature 1', fontsize=12)
        plt.ylabel('Feature 2', fontsize=12)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Decision boundary plot saved to {save_path}")
        
        plt.show()
        
    except ImportError:
        print("Matplotlib not available. Cannot plot decision boundary.")

def plot_feature_importance(model, feature_names: List[str] = None, 
                          save_path: str = None):
    """
    Plot feature importance based on weight magnitudes
    
    Args:
        model: Trained neural network model
        feature_names: Names of features
        save_path: Optional path to save the plot
    """
    try:
        # Get weights from first layer
        first_layer_weights = model.get_weights()[0]
        
        # Calculate feature importance as mean absolute weight
        feature_importance = np.mean(np.abs(first_layer_weights), axis=0)
        
        # Sort features by importance
        sorted_indices = np.argsort(feature_importance)[::-1]
        sorted_importance = feature_importance[sorted_indices]
        
        # Create feature names if not provided
        if feature_names is None:
            feature_names = [f'Feature {i+1}' for i in range(len(feature_importance))]
        
        sorted_names = [feature_names[i] for i in sorted_indices]
        
        # Plot feature importance
        plt.figure(figsize=(12, 6))
        bars = plt.bar(range(len(sorted_importance)), sorted_importance, 
                      color='skyblue', alpha=0.8)
        
        plt.title('Feature Importance (First Layer Weights)', fontsize=16, fontweight='bold')
        plt.xlabel('Features', fontsize=12)
        plt.ylabel('Mean Absolute Weight', fontsize=12)
        plt.xticks(range(len(sorted_names)), sorted_names, rotation=45, ha='right')
        
        # Add value labels on bars
        for i, (bar, importance) in enumerate(zip(bars, sorted_importance)):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                    f'{importance:.4f}', ha='center', va='bottom', fontsize=9)
        
        plt.grid(True, alpha=0.3, axis='y')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Feature importance plot saved to {save_path}")
        
        plt.show()
        
    except ImportError:
        print("Matplotlib not available. Cannot plot feature importance.")

def print_model_summary(model) -> None:
    """
    Print a summary of the neural network model
    
    Args:
        model: Neural network model
    """
    print("\n" + "="*60)
    print("NEURAL NETWORK MODEL SUMMARY")
    print("="*60)
    
    print(f"Architecture:")
    print(f"  Input Layer: {model.input_size} neurons")
    for i, hidden_size in enumerate(model.hidden_layers):
        print(f"  Hidden Layer {i+1}: {hidden_size} neurons")
    print(f"  Output Layer: {model.output_size} neurons")
    
    print(f"\nActivation Functions:")
    print(f"  Hidden Layers: {model.activation}")
    print(f"  Output Layer: {model.output_activation}")
    
    print(f"\nParameters:")
    print(f"  Total Parameters: {model.count_parameters():,}")
    
    # Calculate parameter distribution
    total_params = model.count_parameters()
    for i, (w, b) in enumerate(zip(model.get_weights(), model.get_biases())):
        layer_params = w.size + b.size
        percentage = (layer_params / total_params) * 100
        if i < len(model.hidden_layers):
            layer_name = f"Hidden Layer {i+1}"
        else:
            layer_name = "Output Layer"
        print(f"  {layer_name}: {layer_params:,} parameters ({percentage:.1f}%)")
    
    print("="*60)

def save_training_results(model, history: Dict, filename_prefix: str = "training_results"):
    """
    Save training results and model
    
    Args:
        model: Trained neural network model
        history: Training history
        filename_prefix: Prefix for saved files
    """
    # Save model
    model_filename = f"{filename_prefix}_model.npz"
    model.save_model(model_filename)
    
    # Save training history
    history_filename = f"{filename_prefix}_history.npz"
    np.savez(history_filename, **history)
    
    # Save summary
    summary_filename = f"{filename_prefix}_summary.txt"
    with open(summary_filename, 'w') as f:
        f.write("Neural Network Training Summary\n")
        f.write("="*40 + "\n\n")
        f.write(f"Model Architecture:\n")
        f.write(f"  Input Layer: {model.input_size} neurons\n")
        for i, hidden_size in enumerate(model.hidden_layers):
            f.write(f"  Hidden Layer {i+1}: {hidden_size} neurons\n")
        f.write(f"  Output Layer: {model.output_size} neurons\n\n")
        
        f.write(f"Training Parameters:\n")
        f.write(f"  Total Parameters: {model.count_parameters():,}\n")
        f.write(f"  Activation Function: {model.activation}\n")
        f.write(f"  Output Activation: {model.output_activation}\n\n")
        
        f.write(f"Training Results:\n")
        f.write(f"  Final Training Loss: {history['train_loss'][-1]:.6f}\n")
        f.write(f"  Final Training Accuracy: {history['train_accuracy'][-1]:.6f}\n")
        f.write(f"  Final Validation Loss: {history['val_loss'][-1]:.6f}\n")
        f.write(f"  Final Validation Accuracy: {history['val_accuracy'][-1]:.6f}\n")
    
    print(f"Training results saved:")
    print(f"  Model: {model_filename}")
    print(f"  History: {history_filename}")
    print(f"  Summary: {summary_filename}") 