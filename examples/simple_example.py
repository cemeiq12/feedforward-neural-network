#!/usr/bin/env python3
"""
Simple Example: Basic Neural Network Usage
A minimal example showing how to create and train a simple neural network
"""

import numpy as np
from neural_network import FeedforwardNeuralNetwork
from data_generator import generate_data
from trainer import NeuralNetworkTrainer

def simple_example():
    """Simple example with a basic neural network"""
    print("🧠 Simple Neural Network Example")
    print("=" * 40)
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Generate simple 2D data for visualization
    print("📊 Generating 2D blob data...")
    X_train, y_train, X_test, y_test = generate_data(
        dataset_type='blob',
        n_samples=500,
        n_features=2,
        n_centers=3,
        noise=0.8
    )
    
    print(f"Data shapes:")
    print(f"  X_train: {X_train.shape}")
    print(f"  y_train: {y_train.shape}")
    print(f"  X_test: {X_test.shape}")
    print(f"  y_test: {y_test.shape}")
    
    # Create a simple neural network
    print("\n🏗️  Creating simple neural network...")
    nn = FeedforwardNeuralNetwork(
        input_size=2,           # 2D features
        hidden_layers=[8, 4],   # Two hidden layers
        output_size=3,          # 3 classes
        activation='relu',
        output_activation='softmax'
    )
    
    print(f"Network created with {nn.count_parameters():,} parameters")
    
    # Train the network
    print("\n🚀 Training network...")
    trainer = NeuralNetworkTrainer(
        learning_rate=0.1,      # Higher learning rate for simple task
        batch_size=16,          # Small batch size
        epochs=50               # Fewer epochs for simple task
    )
    
    history = trainer.train(nn, X_train, y_train, X_test, y_test)
    
    # Test the network
    print("\n🔮 Testing network...")
    y_pred = nn.predict(X_test)
    y_true = np.argmax(y_test, axis=0)
    
    accuracy = np.mean(y_pred == y_true)
    print(f"Test accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Show some predictions
    print("\n📋 Sample predictions:")
    for i in range(min(10, X_test.shape[1])):
        true_class = y_true[i]
        pred_class = y_pred[i]
        features = X_test[:, i]
        print(f"  Sample {i+1}: Features [{features[0]:.3f}, {features[1]:.3f}] "
              f"→ True: {true_class}, Predicted: {pred_class} "
              f"({'✓' if true_class == pred_class else '✗'})")
    
    print("\n✅ Simple example completed!")

if __name__ == "__main__":
    simple_example() 