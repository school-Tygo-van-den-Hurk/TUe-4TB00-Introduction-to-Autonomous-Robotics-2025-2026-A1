import numpy as np
import tensorflow as tf
from src.forward_pass import forward_pass
 
 
def test_trained_weights():
    # Load student's saved weights
    saved = np.load('assets/my_weights_a2.npz', allow_pickle=True)
    params = list(saved['params'])
 
    # Reconstruct the training distribution with the same seed used in the demo
    np.random.seed(0)
    N = 4000
    X = np.random.uniform(-np.pi, np.pi, (N, 2)).astype(np.float32)
    y = (np.sin(X[:, 0:1]) * np.cos(X[:, 1:2])).astype(np.float32)
 
    # Run the student's forward pass
    y_pred, _ = forward_pass(X, params)
 
    # Cross-check the prediction using TensorFlow's MSE to avoid dependence
    # on the student's own mse_loss implementation
    mse = tf.keras.losses.MeanSquaredError()
    loss = mse(y, y_pred).numpy()
 
    assert loss < 0.001, (
        f"MSE loss training loss of {loss:.5f} is above the 0.001 threshold."
    )