# tests/test_relu.py
import numpy as np
import tensorflow as tf
from src.relu import relu

def test_relu():
    np.random.seed(0)
    Z = np.random.randn(5, 4).astype(np.float32)
    np.testing.assert_allclose(relu(Z), tf.nn.relu(Z).numpy(), atol=1e-6)