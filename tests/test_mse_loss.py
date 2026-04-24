# tests/test_mse_loss.py
import numpy as np
import tensorflow as tf
from src.mse_loss import mse_loss

def test_mse_loss():
    np.random.seed(3)
    y_pred  = np.random.randn(8, 1).astype(np.float32)
    y_true  = np.random.randn(8, 1).astype(np.float32)
    tf_loss = tf.keras.losses.MeanSquaredError()(y_true, y_pred).numpy()
    np.testing.assert_allclose(mse_loss(y_pred, y_true), float(tf_loss), rtol=1e-5)