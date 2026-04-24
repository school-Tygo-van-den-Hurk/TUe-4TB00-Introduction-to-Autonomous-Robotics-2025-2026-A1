import numpy as np
from src.forward_pass import forward_pass
from src.softmax import softmax

def test_trained_weights_mnist():
    # Load student's saved weights
    saved = np.load('assets/my_weights_a3.npz', allow_pickle=True)
    params = list(saved['params'])
    
    # Load MNIST from TensorFlow
    import tensorflow as tf
    (_, _), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
    
    # Normalize and flatten
    X_test = X_test.astype(np.float32) / 255.0
    X_test = X_test.reshape(-1, 784)
    
    # Forward pass
    logits, _ = forward_pass(X_test, params)
    y_pred = softmax(logits)
    
    # Predicted labels
    y_pred_labels = np.argmax(y_pred, axis=1)
    
    # Accuracy
    acc = np.mean(y_pred_labels == y_test)
    assert acc > 0.95, f"Validation accuracy {acc:.3f} is below 95%"