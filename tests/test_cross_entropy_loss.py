# tests/test_cross_entropy_loss.py
import numpy as np
import tensorflow as tf
from src.cross_entropy_loss import cross_entropy_loss

def test_cross_entropy_loss():
    np.random.seed(7)
    Y_true = np.eye(5)[np.random.randint(0, 5, 10)].astype(np.float32)
    Z = np.random.randn(10, 5).astype(np.float32)
    Y_pred = tf.nn.softmax(Z).numpy()
    loss = cross_entropy_loss(Y_pred, Y_true)
    tf_loss = tf.reduce_mean(tf.keras.losses.categorical_crossentropy(Y_true, Y_pred)).numpy()
    np.testing.assert_allclose(loss, tf_loss, atol=1e-5)