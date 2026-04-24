# tests/test_softmax.py
import numpy as np
import tensorflow as tf
from src.softmax import softmax

def test_softmax():
    np.random.seed(7)
    Z = np.random.randn(10, 5).astype(np.float32)
    A = softmax(Z)
    tf_out = tf.nn.softmax(Z).numpy()
    np.testing.assert_allclose(A, tf_out, atol=1e-5)