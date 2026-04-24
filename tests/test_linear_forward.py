# tests/test_linear_forward.py
import numpy as np
import tensorflow as tf
from src.linear_forward import linear_forward

def test_linear_forward():
    # TensorFlow's Dense layer computes the same operation: Z = XW + b
    np.random.seed(0)
    X = np.random.randn(4, 3).astype(np.float32)
    W = np.random.randn(3, 5).astype(np.float32)
    b = np.random.randn(5).astype(np.float32)
    tf_layer = tf.keras.layers.Dense(5)
    tf_layer.build((None, 3))
    tf_layer.set_weights([W, b])
    np.testing.assert_allclose(linear_forward(X, W, b), tf_layer(X).numpy(), atol=1e-5)