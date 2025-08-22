#!/usr/bin/env python3
"""
Advanced Example: Complex Neural Network Analysis
Demonstrates advanced features like different architectures, activation functions, and analysis
"""

import numpy as np
import matplotlib.pyplot as plt
from neural_network import FeedforwardNeuralNetwork
from data_generator import generate_data, generate_xor_data
from trainer import NeuralNetworkTrainer
from utils import (plot_training_history, plot_predictions, 
                  plot_decision_boundary, plot_feature_importance,
                  print_model_summary, save_training_results)

def advanced_example():
    """Advanced example with multiple network configurations and analysis"""
    print("🧠 Advanced Neural Network Example")
    print("=" * 50)
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Generate XOR data (non-linearly separable)
    print("📊 Generating XOR dataset (non-linearly separable)...")
    X_train, y_train, X_test, y_test = generate_xor_data(
        n_samples=1000,
        noise=0.1
    )
    
    print(f"XOR data generated:")
    print(f"  Training samples: {X_train.shape[1]}")
    print(f"  Test samples: {X_test.shape[1]}")
    print(f"  Features: {X_train.shape[0]}")
    print(f"  Classes: {y_train.shape[0]}")
    
    # Test different network architectures
    architectures = [
        {
            'name': 'Shallow Network',
            'hidden_layers': [8],
            'activation': 'relu',
            'learning_rate': 0.1
        },
        {
            'name': 'Deep Network',
            'hidden_layers': [16, 8, 4],
            'activation': 'relu',
            'learning_rate': 0.05
        },
        {
            'name': 'Tanh Network',
            'hidden_layers': [12, 6],
            'activation': 'tanh',
            'learning_rate': 0.08
        }
    ]
    
    results = {}
    
    for i, arch in enumerate(architectures):
        print(f"\n🏗️  Testing Architecture {i+1}: {arch['name']}")
        print("-" * 40)
        
        # Create network
        nn = FeedforwardNeuralNetwork(
            input_size=2,
            hidden_layers=arch['hidden_layers'],
            output_size=2,
            activation=arch['activation'],
            output_activation='softmax'
        )
        
        # Print model summary
        print_model_summary(nn)
        
        # Train network
        trainer = NeuralNetworkTrainer(
            learning_rate=arch['learning_rate'],
            batch_size=32,
            epochs=100
        )
        
        history = trainer.train(nn, X_train, y_train, X_test, y_test)
        
        # Evaluate
        y_pred = nn.predict(X_test)
        y_true = np.argmax(y_test, axis=0)
        accuracy = np.mean(y_pred == y_true)
        
        print(f"\n📊 Results for {arch['name']}:")
        print(f"  Final Training Loss: {history['train_loss'][-1]:.6f}")
        print(f"  Final Training Accuracy: {history['train_accuracy'][-1]:.6f}")
        print(f"  Final Validation Loss: {history['val_loss'][-1]:.6f}")
        print(f"  Final Validation Accuracy: {history['val_accuracy'][-1]:.6f}")
        print(f"  Test Accuracy: {accuracy:.6f}")
        
        # Store results
        results[arch['name']] = {
            'network': nn,
            'history': history,
            'accuracy': accuracy,
            'predictions': y_pred
        }
    
    # Compare architectures
    print("\n📈 Architecture Comparison")
    print("=" * 50)
    print(f"{'Architecture':<20} {'Test Acc':<10} {'Final Train Loss':<15} {'Final Val Loss':<15}")
    print("-" * 70)
    
    for name, result in results.items():
        print(f"{name:<20} {result['accuracy']:<10.4f} "
              f"{result['history']['train_loss'][-1]:<15.6f} "
              f"{result['history']['val_loss'][-1]:<15.6f}")
    
    # Find best performing network
    best_name = max(results.keys(), key=lambda k: results[k]['accuracy'])
    best_result = results[best_name]
    
    print(f"\n🏆 Best performing architecture: {best_name}")
    print(f"   Test Accuracy: {best_result['accuracy']:.4f} ({best_result['accuracy']*100:.2f}%)")
    
    # Detailed analysis of best network
    print(f"\n🔍 Detailed Analysis of {best_name}")
    print("=" * 50)
    
    best_nn = best_result['network']
    best_history = best_result['history']
    
    # Plot training history
    print("\n📈 Plotting training history...")
    plot_training_history(best_history, 'best_network_training.png')
    
    # Plot predictions and confusion matrix
    print("\n📊 Plotting predictions analysis...")
    y_pred = best_result['predictions']
    y_true = np.argmax(y_test, axis=0)
    plot_predictions(X_test, y_true, y_pred, best_result['accuracy'], 
                    'best_network_predictions.png')
    
    # Plot decision boundary
    print("\n🎯 Plotting decision boundary...")
    plot_decision_boundary(best_nn, X_test, y_true, save_path='best_network_decision_boundary.png')
    
    # Plot feature importance
    print("\n⚖️  Plotting feature importance...")
    plot_feature_importance(best_nn, ['Feature 1', 'Feature 2'], 
                          'best_network_feature_importance.png')
    
    # Save training results
    print("\n💾 Saving training results...")
    save_training_results(best_nn, best_history, 'best_network')
    
    # Test on different datasets
    print("\n🧪 Testing on different datasets...")
    test_datasets = [
        ('Classification', generate_data(dataset_type='classification', n_samples=500, n_features=5, n_classes=3)),
        ('Blob', generate_data(dataset_type='blob', n_samples=500, n_features=2, n_centers=4)),
        ('Regression', generate_data(dataset_type='regression', n_samples=500, n_features=8))
    ]
    
    for dataset_name, (X_train_other, y_train_other, X_test_other, y_test_other) in test_datasets:
        print(f"\n  Testing on {dataset_name} dataset...")
        
        # Create appropriate network for this dataset
        if dataset_name == 'Regression':
            # For regression, use linear output activation
            test_nn = FeedforwardNeuralNetwork(
                input_size=X_train_other.shape[0],
                hidden_layers=[16, 8],
                output_size=1,
                activation='relu',
                output_activation='linear'  # No activation for regression
            )
        else:
            # For classification, use softmax
            test_nn = FeedforwardNeuralNetwork(
                input_size=X_train_other.shape[0],
                hidden_layers=[16, 8],
                output_size=y_train_other.shape[0],
                activation='relu',
                output_activation='softmax'
            )
        
        # Quick training
        trainer = NeuralNetworkTrainer(learning_rate=0.1, batch_size=32, epochs=50)
        history = trainer.train(test_nn, X_train_other, y_train_other, X_test_other, y_test_other)
        
        # Evaluate
        if dataset_name == 'Regression':
            y_pred = test_nn.forward(X_test_other)
            mse = np.mean((y_pred - y_test_other) ** 2)
            print(f"    Test MSE: {mse:.6f}")
        else:
            y_pred = test_nn.predict(X_test)
            y_true = np.argmax(y_test_other, axis=0)
            accuracy = np.mean(y_pred == y_true)
            print(f"    Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    print("\n✅ Advanced example completed!")
    print("\n📁 Generated files:")
    print("  - best_network_training.png")
    print("  - best_network_predictions.png")
    print("  - best_network_decision_boundary.png")
    print("  - best_network_feature_importance.png")
    print("  - best_network_model.npz")
    print("  - best_network_history.npz")
    print("  - best_network_summary.txt")

if __name__ == "__main__":
    advanced_example() 