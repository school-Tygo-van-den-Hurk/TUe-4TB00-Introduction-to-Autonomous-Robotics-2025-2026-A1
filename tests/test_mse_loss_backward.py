# tests/test_mse_loss_backward.py
import numpy as np
import tensorflow as tf
from src.mse_loss_backward import mse_loss_backward

def test_mse_loss_backward():
    # GradientTape computes exact gradients by automatic differentiation
    np.random.seed(1)
    y_pred_np = np.random.randn(6, 1).astype(np.float32)
    y_true_np = np.random.randn(6, 1).astype(np.float32)
    y_pred_tf = tf.Variable(y_pred_np)
    with tf.GradientTape() as tape:
        loss = tf.reduce_mean((y_pred_tf - y_true_np) ** 2)
    tf_grad = tape.gradient(loss, y_pred_tf).numpy()
    np.testing.assert_allclose(mse_loss_backward(y_pred_np, y_true_np), tf_grad, atol=1e-5)