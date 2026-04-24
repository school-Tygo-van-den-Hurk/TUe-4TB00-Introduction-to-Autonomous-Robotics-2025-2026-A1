# tests/test_relu_backward.py
import numpy as np
import tensorflow as tf
from src.sigmoid_backward import sigmoid_backward

def test_sigmoid_backward():
    np.random.seed(2)
    Z_np  = np.random.randn(5, 4).astype(np.float32)
    dA_np = np.random.randn(5, 4).astype(np.float32)
    Z_tf  = tf.Variable(Z_np)
    with tf.GradientTape() as tape:
        pseudo_loss = tf.reduce_sum(tf.nn.sigmoid(Z_tf) * dA_np)
    tf_dZ = tape.gradient(pseudo_loss, Z_tf).numpy()
    np.testing.assert_allclose(sigmoid_backward(dA_np, Z_np), tf_dZ, atol=1e-5)