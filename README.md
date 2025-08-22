# Feedforward Neural Network Example

A comprehensive implementation of feedforward neural networks from scratch in Python, demonstrating the core concepts of deep learning including forward propagation, backpropagation, and training.

## 🚀 Features

- **Pure Python Implementation**: Built from scratch using only NumPy for mathematical operations
- **Configurable Architecture**: Support for multiple hidden layers with customizable sizes
- **Multiple Activation Functions**: ReLU, Tanh, Sigmoid, and Softmax
- **Batch Training**: Mini-batch gradient descent with configurable batch sizes
- **Comprehensive Monitoring**: Training history, validation metrics, and early stopping
- **Visualization Tools**: Training curves, confusion matrices, and decision boundaries
- **Data Generation**: Synthetic datasets for classification, regression, and visualization
- **Model Persistence**: Save and load trained models

## 📁 Project Structure

```
feedforward_neural_network/
├── main.py                 # Main entry point and demonstration
├── neural_network.py       # Core neural network implementation
├── trainer.py              # Training loop and optimization
├── data_generator.py       # Synthetic dataset generation
├── utils.py                # Visualization and utility functions
├── requirements.txt        # Python dependencies
└── README.md              # This file
```

## 🛠️ Installation

1. **Clone or navigate to the directory:**
   ```bash
   cd feedforward_neural_network
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the example:**
   ```bash
   python main.py
   ```

## 🧠 How It Works

### Neural Network Architecture

The implementation follows the standard feedforward neural network structure:

```
Input Layer → Hidden Layer 1 → Hidden Layer 2 → ... → Output Layer
    ↓              ↓              ↓                    ↓
  Features    Activation      Activation          Activation
              (ReLU/Tanh)     (ReLU/Tanh)        (Softmax)
```

### Key Components

1. **Forward Propagation**: Computes predictions through the network
2. **Backpropagation**: Computes gradients for weight updates
3. **Activation Functions**: Non-linear transformations between layers
4. **Loss Function**: Cross-entropy loss for classification tasks
5. **Optimization**: Gradient descent with mini-batches

### Training Process

1. **Data Preparation**: Generate or load synthetic datasets
2. **Network Initialization**: Random weight initialization using He initialization
3. **Training Loop**: Forward pass, loss computation, backward pass, weight updates
4. **Validation**: Monitor performance on validation set
5. **Early Stopping**: Prevent overfitting by monitoring validation loss

## 📊 Example Usage

### Basic Usage

```python
from neural_network import FeedforwardNeuralNetwork
from trainer import NeuralNetworkTrainer
from data_generator import generate_data

# Generate sample data
X_train, y_train, X_test, y_test = generate_data(
    n_samples=1000,
    n_features=10,
    n_classes=3
)

# Create neural network
nn = FeedforwardNeuralNetwork(
    input_size=10,
    hidden_layers=[64, 32, 16],
    output_size=3,
    activation='relu',
    output_activation='softmax'
)

# Train the network
trainer = NeuralNetworkTrainer(
    learning_rate=0.01,
    batch_size=32,
    epochs=100
)

history = trainer.train(nn, X_train, y_train, X_test, y_test)
```

### Custom Architectures

```python
# Deep network with many layers
nn = FeedforwardNeuralNetwork(
    input_size=100,
    hidden_layers=[256, 128, 64, 32, 16],
    output_size=10,
    activation='relu'
)

# Network with different activation functions
nn = FeedforwardNeuralNetwork(
    input_size=20,
    hidden_layers=[50, 25],
    output_size=5,
    activation='tanh',
    output_activation='softmax'
)
```

### Different Dataset Types

```python
# Classification data
X_train, y_train, X_test, y_test = generate_data(
    dataset_type='classification',
    n_samples=2000,
    n_features=15,
    n_classes=4
)

# Blob data (good for visualization)
X_train, y_train, X_test, y_test = generate_data(
    dataset_type='blob',
    n_samples=1000,
    n_features=2,
    n_centers=3
)

# XOR data (non-linearly separable)
X_train, y_train, X_test, y_test = generate_data(
    dataset_type='xor',
    n_samples=1000
)
```

## 📈 Visualization Features

### Training History
- Loss curves for training and validation
- Accuracy progression over epochs
- Early stopping indicators

### Model Performance
- Confusion matrices
- Per-class accuracy breakdown
- Feature distribution visualization

### Advanced Plots
- Decision boundaries for 2D data
- Feature importance analysis
- Training result summaries

## 🔧 Customization

### Activation Functions

Add new activation functions by extending the `_activation_function` and `_activation_derivative` methods:

```python
def _activation_function(self, z: np.ndarray, activation: str) -> np.ndarray:
    if activation == 'leaky_relu':
        return np.where(z > 0, z, 0.01 * z)
    # ... existing code ...

def _activation_derivative(self, z: np.ndarray, activation: str) -> np.ndarray:
    if activation == 'leaky_relu':
        return np.where(z > 0, 1, 0.01)
    # ... existing code ...
```

### Loss Functions

Modify the loss computation in the trainer:

```python
def _compute_loss(self, y_pred: np.ndarray, y_true: np.ndarray) -> float:
    # Mean squared error for regression
    if self.task_type == 'regression':
        return np.mean((y_pred - y_true) ** 2)
    
    # Cross-entropy for classification
    epsilon = 1e-15
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
    return -np.mean(np.sum(y_true * np.log(y_pred), axis=0))
```

### Optimizers

Implement different optimization algorithms:

```python
def sgd_update(self, weights, gradients, learning_rate):
    return weights - learning_rate * gradients

def momentum_update(self, weights, gradients, velocity, momentum=0.9):
    velocity = momentum * velocity - learning_rate * gradients
    return weights + velocity, velocity
```

## 📚 Learning Resources

This implementation demonstrates key concepts in neural networks:

- **Forward Propagation**: How information flows through the network
- **Backpropagation**: How gradients are computed and propagated backward
- **Activation Functions**: Non-linear transformations that enable learning complex patterns
- **Loss Functions**: How the network measures prediction errors
- **Optimization**: How weights are updated to minimize loss
- **Regularization**: Techniques to prevent overfitting

## 🚨 Common Issues and Solutions

### Training Not Converging
- **Reduce learning rate**: Try 0.001 or 0.0001
- **Check data scaling**: Ensure features are normalized
- **Verify architecture**: Too many/few layers can cause issues

### Overfitting
- **Reduce model capacity**: Fewer hidden layers or neurons
- **Increase regularization**: Add dropout or weight decay
- **More training data**: Generate larger datasets

### Memory Issues
- **Reduce batch size**: Smaller batches use less memory
- **Limit hidden layers**: Fewer layers reduce parameter count

## 🤝 Contributing

Feel free to extend this implementation with:

- Additional activation functions
- Different optimization algorithms
- Regularization techniques (dropout, batch normalization)
- Support for different data types
- Performance optimizations

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- Inspired by the foundational work in neural networks
- Built for educational purposes to understand deep learning fundamentals
- Uses NumPy for efficient numerical computations
- Leverages scikit-learn for data generation and preprocessing

---

**Happy Learning! 🧠✨** 