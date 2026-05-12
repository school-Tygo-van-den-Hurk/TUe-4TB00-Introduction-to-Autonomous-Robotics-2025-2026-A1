# mse_loss_backward.py
import numpy as np

def mse_loss_backward(y_pred: np.typing.NDArray, y_true: np.typing.NDArray) -> np.typing.NDArray:
    """
    Gradient of MSE loss w.r.t. y_pred.

    Args:
        y_pred: Predicted values, shape (N, n_out)
        y_true: True values, shape (N, n_out)

    Returns:
        dA: Gradient of loss w.r.t. y_pred, same shape as y_pred
    """
    N = y_pred.shape[0]
    loss = (2 / N) * (y_pred - y_true)
    return loss
