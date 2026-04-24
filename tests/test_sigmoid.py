# tests/test_sigmoid.py
import numpy as np
import tensorflow as tf
from src.sigmoid import sigmoid

def test_sigmoid():
    np.random.seed(0)
    Z = np.random.randn(5, 4).astype(np.float32)
    np.testing.assert_allclose(sigmoid(Z), tf.nn.sigmoid(Z).numpy(), atol=1e-6)