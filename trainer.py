"""
Neural Network Trainer
Handles training loop, batch processing, and monitoring
"""

import numpy as np
from typing import Dict, List, Tuple
from neural_network import FeedforwardNeuralNetwork

class NeuralNetworkTrainer:
    """Handles training of neural networks with various optimizers and monitoring"""
    
    def __init__(self, learning_rate: float = 0.01, batch_size: int = 32, 
                 epochs: int = 100, validation_split: float = 0.2):
        """
        Initialize trainer
        
        Args:
            learning_rate: Learning rate for gradient descent
            batch_size: Size of mini-batches
            epochs: Number of training epochs
            validation_split: Fraction of training data to use for validation
        """
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.validation_split = validation_split
        
        # Training history
        self.history = {
            'train_loss': [],
            'train_accuracy': [],
            'val_loss': [],
            'val_accuracy': []
        }
    
    def _split_data(self, X: np.ndarray, y: np.ndarray) -> Tuple:
        """Split data into training and validation sets"""
        n_samples = X.shape[0]  # Samples are now rows
        n_val = int(n_samples * self.validation_split)
        
        # Random indices
        indices = np.random.permutation(n_samples)
        val_indices = indices[:n_val]
        train_indices = indices[n_val:]
        
        X_train = X[train_indices, :]
        y_train = y[train_indices, :]
        X_val = X[val_indices, :]
        y_val = y[val_indices, :]
        
        return X_train, y_train, X_val, y_val
    
    def _create_batches(self, X: np.ndarray, y: np.ndarray) -> List[Tuple]:
        """Create mini-batches from data"""
        n_samples = X.shape[0]  # Samples are now rows
        batches = []
        
        for i in range(0, n_samples, self.batch_size):
            end_idx = min(i + self.batch_size, n_samples)
            batch_X = X[i:end_idx, :]
            batch_y = y[i:end_idx, :]
            batches.append((batch_X, batch_y))
        
        return batches
    
    def _compute_loss(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """Compute cross-entropy loss"""
        # Add small epsilon to avoid log(0)
        epsilon = 1e-15
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        
        # Transpose y_true to match y_pred format (n_classes, n_samples)
        y_true = y_true.T
        
        # Cross-entropy loss
        loss = -np.mean(np.sum(y_true * np.log(y_pred), axis=0))
        return loss
    
    def _compute_accuracy(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
        """Compute accuracy"""
        pred_classes = np.argmax(y_pred, axis=0)
        true_classes = np.argmax(y_true.T, axis=0)  # Transpose to match format
        accuracy = np.mean(pred_classes == true_classes)
        return accuracy
    
    def _evaluate(self, nn: FeedforwardNeuralNetwork, X: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        """Evaluate model on given data"""
        y_pred = nn.forward(X)
        loss = self._compute_loss(y_pred, y)
        accuracy = self._compute_accuracy(y_pred, y)
        return loss, accuracy
    
    def train(self, nn: FeedforwardNeuralNetwork, X: np.ndarray, y: np.ndarray,
              X_test: np.ndarray = None, y_test: np.ndarray = None) -> Dict:
        """
        Train the neural network
        
        Args:
            nn: Neural network to train
            X: Training features
            y: Training labels
            X_test: Test features (optional)
            y_test: Test labels (optional)
            
        Returns:
            Training history dictionary
        """
        print(f"Starting training for {self.epochs} epochs...")
        print(f"Learning rate: {self.learning_rate}")
        print(f"Batch size: {self.batch_size}")
        print(f"Training samples: {X.shape[0]}")
        
        # Split training data
        X_train, y_train, X_val, y_val = self._split_data(X, y)
        
        # Training loop
        for epoch in range(self.epochs):
            # Shuffle training data
            indices = np.random.permutation(X_train.shape[0])
            X_train_shuffled = X_train[indices, :]
            y_train_shuffled = y_train[indices, :]
            
            # Create batches
            batches = self._create_batches(X_train_shuffled, y_train_shuffled)
            
            # Train on batches
            for batch_X, batch_y in batches:
                nn.train_step(batch_X, batch_y, self.learning_rate)
            
            # Evaluate on training and validation sets
            train_loss, train_acc = self._evaluate(nn, X_train, y_train)
            val_loss, val_acc = self._evaluate(nn, X_val, y_val)
            
            # Store history
            self.history['train_loss'].append(train_loss)
            self.history['train_accuracy'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_accuracy'].append(val_acc)
            
            # Print progress
            if (epoch + 1) % 10 == 0 or epoch == 0:
                print(f"Epoch {epoch+1:3d}/{self.epochs} | "
                      f"Train Loss: {train_loss:.4f} | "
                      f"Train Acc: {train_acc:.4f} | "
                      f"Val Loss: {val_loss:.4f} | "
                      f"Val Acc: {val_acc:.4f}")
            
            # Early stopping (simple version)
            if len(self.history['val_loss']) > 10:
                recent_val_losses = self.history['val_loss'][-10:]
                if all(recent_val_losses[i] >= recent_val_losses[i-1] for i in range(1, len(recent_val_losses))):
                    print(f"Early stopping at epoch {epoch+1}")
                    break
        
        # Final evaluation on test set if provided
        if X_test is not None and y_test is not None:
            test_loss, test_acc = self._evaluate(nn, X_test, y_test)
            print(f"\nFinal Test Results:")
            print(f"Test Loss: {test_loss:.4f}")
            print(f"Test Accuracy: {test_acc:.4f}")
        
        print(f"\nTraining completed!")
        return self.history
    
    def get_training_history(self) -> Dict:
        """Get training history"""
        return self.history
    
    def plot_training_curves(self):
        """Plot training curves (requires matplotlib)"""
        try:
            import matplotlib.pyplot as plt
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
            
            # Loss curves
            ax1.plot(self.history['train_loss'], label='Training Loss')
            ax1.plot(self.history['val_loss'], label='Validation Loss')
            ax1.set_title('Training and Validation Loss')
            ax1.set_xlabel('Epoch')
            ax1.set_ylabel('Loss')
            ax1.legend()
            ax1.grid(True)
            
            # Accuracy curves
            ax2.plot(self.history['train_accuracy'], label='Training Accuracy')
            ax2.plot(self.history['val_accuracy'], label='Validation Accuracy')
            ax2.set_title('Training and Validation Accuracy')
            ax2.set_xlabel('Epoch')
            ax2.set_ylabel('Accuracy')
            ax2.legend()
            ax2.grid(True)
            
            plt.tight_layout()
            plt.show()
            
        except ImportError:
            print("Matplotlib not available. Cannot plot training curves.")
    
    def save_training_history(self, filename: str):
        """Save training history to file"""
        np.savez(filename, **self.history)
        print(f"Training history saved to {filename}")
    
    def load_training_history(self, filename: str):
        """Load training history from file"""
        data = np.load(filename)
        for key in self.history.keys():
            if key in data:
                self.history[key] = list(data[key])
        print(f"Training history loaded from {filename}") 