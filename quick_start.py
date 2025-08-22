#!/usr/bin/env python3
"""
Quick Start: Minimal Working Example
Get started with neural networks in just a few lines of code
"""

import numpy as np
from neural_network import FeedforwardNeuralNetwork
from data_generator import generate_data
from trainer import NeuralNetworkTrainer

def quick_start():
    """Minimal example to get started quickly"""
    print("🚀 Quick Start: Neural Network in 5 Minutes")
    print("=" * 50)
    
    # Step 1: Generate data
    print("1️⃣  Generating sample data...")
    X_train, y_train, X_test, y_test = generate_data(
        n_samples=500,      # Small dataset for quick training
        n_features=4,       # 4 features
        n_classes=3,        # 3 classes
        noise=0.2           # Some noise for realism
    )
    
    # Step 2: Create neural network
    print("2️⃣  Creating neural network...")
    nn = FeedforwardNeuralNetwork(
        input_size=4,           # Match your data
        hidden_layers=[8, 4],   # Two hidden layers
        output_size=3,          # Match your classes
        activation='relu',      # ReLU activation
        output_activation='softmax'  # Softmax for classification
    )
    
    print(f"   Network created with {nn.count_parameters():,} parameters")
    
    # Step 3: Train the network
    print("3️⃣  Training network...")
    trainer = NeuralNetworkTrainer(
        learning_rate=0.1,      # Learning rate
        batch_size=16,          # Batch size
        epochs=30               # Number of training rounds
    )
    
    history = trainer.train(nn, X_train, y_train, X_test, y_test)
    
    # Step 4: Test the network
    print("4️⃣  Testing network...")
    y_pred = nn.predict(X_test)
    y_true = np.argmax(y_test, axis=0)
    
    accuracy = np.mean(y_pred == y_true)
    print(f"   Test accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Step 5: Make predictions
    print("5️⃣  Making predictions...")
    
    # Create some new data
    new_data = np.random.randn(4, 3)  # 3 new samples
    predictions = nn.predict(new_data)
    
    print("   Sample predictions on new data:")
    for i in range(3):
        print(f"   Sample {i+1}: Predicted class {predictions[i]}")
    
    print("\n🎉 Congratulations! You've trained your first neural network!")
    print("\n💡 Next steps:")
    print("   - Try different architectures (more/fewer layers)")
    print("   - Experiment with different activation functions")
    print("   - Adjust learning rate and batch size")
    print("   - Run the full examples: python main.py")
    print("   - Check out the advanced examples in the examples/ folder")

if __name__ == "__main__":
    quick_start() 