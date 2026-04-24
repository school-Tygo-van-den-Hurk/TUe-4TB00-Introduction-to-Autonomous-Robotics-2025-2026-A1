# tests/test_linear_backward.py
import numpy as np
import tensorflow as tf
from src.linear_backward import linear_backward

def test_linear_backward():
    np.random.seed(3)
    A_in = np.random.randn(8, 4).astype(np.float32)
    W    = np.random.randn(4, 6).astype(np.float32)
    b    = np.zeros(6, dtype=np.float32)
    dZ   = np.random.randn(8, 6).astype(np.float32)
    A_in_tf = tf.Variable(A_in)
    W_tf    = tf.Variable(W)
    b_tf    = tf.Variable(b)
    with tf.GradientTape() as tape:
        pseudo_loss = tf.reduce_sum((A_in_tf @ W_tf + b_tf) * dZ)
    tf_dW, tf_db, tf_dA = tape.gradient(pseudo_loss, [W_tf, b_tf, A_in_tf])
    your_dW, your_db, your_dA = linear_backward(dZ, A_in, W)
    np.testing.assert_allclose(your_dW, tf_dW.numpy(), atol=1e-5)
    np.testing.assert_allclose(your_db, tf_db.numpy(), atol=1e-5)
    np.testing.assert_allclose(your_dA, tf_dA.numpy(), atol=1e-5)