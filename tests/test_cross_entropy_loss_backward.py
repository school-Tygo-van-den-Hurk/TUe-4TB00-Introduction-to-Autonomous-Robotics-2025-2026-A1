# tests/test_cross_entropy_loss_backward.py
import numpy as np
import tensorflow as tf
from src.cross_entropy_loss_backward import cross_entropy_loss_backward

def test_cross_entropy_loss_backward():
    np.random.seed(7)
    Y_true = np.eye(5)[np.random.randint(0, 5, 10)].astype(np.float32)
    Z = np.random.randn(10, 5).astype(np.float32)
    Y_pred = tf.nn.softmax(Z).numpy()
    dZ = cross_entropy_loss_backward(Y_pred, Y_true)
    tf_grad = (Y_pred - Y_true) / 10  # batch_size = 10
    np.testing.assert_allclose(dZ, tf_grad, atol=1e-5)