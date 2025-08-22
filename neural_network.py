"""
Feedforward Neural Network Implementation
Core neural network class with forward and backward propagation
"""

import numpy as np
from typing import List, Tuple, Optional

class FeedforwardNeuralNetwork:
    """A feedforward neural network with configurable architecture"""
    
    def __init__(self, input_size: int, hidden_layers: List[int], 
                 output_size: int, activation: str = 'relu', 
                 output_activation: str = 'softmax'):
        """
        Initialize the neural network
        
        Args:
            input_size: Number of input features
            hidden_layers: List of hidden layer sizes
            output_size: Number of output classes
            activation: Activation function for hidden layers ('relu', 'tanh', 'sigmoid')
            output_activation: Activation function for output layer
        """
        self.input_size = input_size
        self.hidden_layers = hidden_layers
        self.output_size = output_size
        self.activation = activation
        self.output_activation = output_activation
        
        # Build layer sizes
        self.layer_sizes = [input_size] + hidden_layers + [output_size]
        self.num_layers = len(self.layer_sizes)
        
        # Initialize weights and biases
        self.weights = []
        self.biases = []
        self._initialize_parameters()
        
        # Cache for backpropagation
        self.activations = []
        self.z_values = []
    
    def _initialize_parameters(self):
        """Initialize weights and biases using He initialization"""
        for i in range(self.num_layers - 1):
            # He initialization for ReLU activation
            if self.activation == 'relu':
                scale = np.sqrt(2.0 / self.layer_sizes[i])
            else:
                scale = np.sqrt(1.0 / self.layer_sizes[i])
            
            # Initialize weights
            w = np.random.randn(self.layer_sizes[i + 1], self.layer_sizes[i]) * scale
            self.weights.append(w)
            
            # Initialize biases
            b = np.zeros((self.layer_sizes[i + 1], 1))
            self.biases.append(b)
    
    def _activation_function(self, z: np.ndarray, activation: str) -> np.ndarray:
        """Apply activation function"""
        if activation == 'relu':
            return np.maximum(0, z)
        elif activation == 'tanh':
            return np.tanh(z)
        elif activation == 'sigmoid':
            return 1 / (1 + np.exp(-z))
        elif activation == 'softmax':
            # Numerical stability
            exp_z = np.exp(z - np.max(z, axis=0, keepdims=True))
            return exp_z / np.sum(exp_z, axis=0, keepdims=True)
        else:
            raise ValueError(f"Unknown activation function: {activation}")
    
    def _activation_derivative(self, z: np.ndarray, activation: str) -> np.ndarray:
        """Compute derivative of activation function"""
        if activation == 'relu':
            return (z > 0).astype(float)
        elif activation == 'tanh':
            return 1 - np.tanh(z) ** 2
        elif activation == 'sigmoid':
            s = 1 / (1 + np.exp(-z))
            return s * (1 - s)
        else:
            raise ValueError(f"Derivative not implemented for: {activation}")
    
    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Forward propagation
        
        Args:
            X: Input data of shape (n_samples, n_features)
            
        Returns:
            Output predictions
        """
        # Ensure X is 2D
        if X.ndim == 1:
            X = X.reshape(1, -1)
        
        # Transpose to get features as rows for matrix operations
        X = X.T  # Now X is (n_features, n_samples)
        
        # Clear previous cache
        self.activations = [X]
        self.z_values = []
        
        # Forward pass through hidden layers
        for i in range(self.num_layers - 2):
            z = np.dot(self.weights[i], self.activations[-1]) + self.biases[i]
            self.z_values.append(z)
            
            a = self._activation_function(z, self.activation)
            self.activations.append(a)
        
        # Output layer
        z_output = np.dot(self.weights[-1], self.activations[-1]) + self.biases[-1]
        self.z_values.append(z_output)
        
        output = self._activation_function(z_output, self.output_activation)
        self.activations.append(output)
        
        return output
    
    def backward(self, X: np.ndarray, y: np.ndarray, learning_rate: float = 0.01):
        """
        Backward propagation to update weights and biases
        
        Args:
            X: Input data
            y: True labels
            learning_rate: Learning rate for gradient descent
        """
        m = X.shape[1]  # Number of samples
        
        # Ensure y is 2D
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        
        # Transpose if needed
        if y.shape[0] != self.output_size:
            y = y.T
        
        # Compute gradients
        delta = self.activations[-1] - y
        
        # Backpropagate through layers
        for i in range(self.num_layers - 2, -1, -1):
            # Gradient of weights
            dW = np.dot(delta, self.activations[i].T) / m
            # Gradient of biases
            db = np.sum(delta, axis=1, keepdims=True) / m
            
            # Update weights and biases
            self.weights[i] -= learning_rate * dW
            self.biases[i] -= learning_rate * db
            
            # Compute delta for next layer (if not at input layer)
            if i > 0:
                delta = np.dot(self.weights[i].T, delta) * \
                       self._activation_derivative(self.z_values[i-1], self.activation)
    
    def train_step(self, X: np.ndarray, y: np.ndarray, learning_rate: float = 0.01):
        """Single training step (forward + backward)"""
        self.forward(X)
        self.backward(X, y, learning_rate)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions and return class labels"""
        output = self.forward(X)
        if self.output_activation == 'softmax':
            return np.argmax(output, axis=0)
        else:
            return (output > 0.5).astype(int)
    
    def count_parameters(self) -> int:
        """Count total number of trainable parameters"""
        total = 0
        for w, b in zip(self.weights, self.biases):
            total += w.size + b.size
        return total
    
    def save_model(self, filename: str):
        """Save model parameters to file"""
        model_data = {}
        
        # Save weights and biases with proper names
        for i, w in enumerate(self.weights):
            model_data[f'weights_{i}'] = w
        for i, b in enumerate(self.biases):
            model_data[f'biases_{i}'] = b
        
        # Save other model information
        model_data['layer_sizes'] = np.array(self.layer_sizes)
        model_data['activation'] = self.activation
        model_data['output_activation'] = self.output_activation
        
        np.savez(filename, **model_data)
    
    def load_model(self, filename: str):
        """Load model parameters from file"""
        model_data = np.load(filename)
        self.weights = [model_data[f'weights_{i}'] for i in range(len(self.weights))]
        self.biases = [model_data[f'biases_{i}'] for i in range(len(self.biases))]
        self.layer_sizes = model_data['layer_sizes']
        self.activation = str(model_data['activation'])
        self.output_activation = str(model_data['output_activation'])
    
    def get_weights(self) -> List[np.ndarray]:
        """Get current weights"""
        return self.weights
    
    def get_biases(self) -> List[np.ndarray]:
        """Get current biases"""
        return self.biases 