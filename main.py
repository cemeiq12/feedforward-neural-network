#!/usr/bin/env python3
"""
Feedforward Neural Network Example
A comprehensive demonstration of implementing and training feedforward neural networks
"""

import numpy as np
import matplotlib.pyplot as plt
from neural_network import FeedforwardNeuralNetwork
from data_generator import generate_data
from trainer import NeuralNetworkTrainer
from utils import plot_training_history, plot_predictions

def main():
    """Main function to demonstrate feedforward neural network"""
    print("🧠 Feedforward Neural Network Example")
    print("=" * 50)
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Generate sample data
    print("\n📊 Generating sample data...")
    X_train, y_train, X_test, y_test = generate_data(
        n_samples=1000,
        n_features=10,
        n_classes=3
    )
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Training labels shape: {y_train.shape}")
    print(f"Test data shape: {X_test.shape}")
    print(f"Test labels shape: {y_test.shape}")
    
    # Create neural network
    print("\n🏗️  Creating neural network...")
    input_size = X_train.shape[1]  # Number of features
    hidden_layers = [64, 32, 16]  # Three hidden layers
    output_size = y_train.shape[1]  # Number of classes
    
    nn = FeedforwardNeuralNetwork(
        input_size=input_size,
        hidden_layers=hidden_layers,
        output_size=output_size,
        activation='relu',
        output_activation='softmax'
    )
    
    print(f"Network architecture:")
    print(f"  Input layer: {input_size} neurons")
    for i, hidden_size in enumerate(hidden_layers):
        print(f"  Hidden layer {i+1}: {hidden_size} neurons")
    print(f"  Output layer: {output_size} neurons")
    print(f"  Total parameters: {nn.count_parameters():,}")
    
    # Train the network
    print("\n🚀 Training neural network...")
    trainer = NeuralNetworkTrainer(
        learning_rate=0.01,
        batch_size=32,
        epochs=100
    )
    
    history = trainer.train(
        nn, X_train, y_train, X_test, y_test
    )
    
    # Plot training history
    print("\n📈 Plotting training history...")
    plot_training_history(history)
    
    # Make predictions
    print("\n🔮 Making predictions...")
    y_pred = nn.forward(X_test)
    y_pred_classes = np.argmax(y_pred, axis=0)
    y_true_classes = np.argmax(y_test, axis=1)
    
    # Calculate accuracy
    accuracy = np.mean(y_pred_classes == y_true_classes)
    print(f"Test accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Plot predictions
    print("\n📊 Plotting predictions...")
    plot_predictions(X_test, y_true_classes, y_pred_classes, accuracy)
    
    # Save the trained model
    print("\n💾 Saving trained model...")
    nn.save_model('trained_model.npz')
    print("Model saved as 'trained_model.npz'")
    
    print("\n✅ Feedforward neural network example completed!")
    print("\nTo run this example again, use: python main.py")

if __name__ == "__main__":
    main() 