# mse_loss.py
import numpy as np

def mse_loss(y_pred: np.typing.NDArray, y_true: np.typing.NDArray) -> np.typing.NDArray:
    """
    Compute mean squared error loss.

    Args:
        y_pred: Predicted values, shape (batch_size, n_out)
        y_true: True values, shape (batch_size, n_out)

    Returns:
        loss: Scalar MSE loss
    """
    n = y_pred.size
    sum_of_squared_diff = np.array([
        (y_hat - y_true[index])**2 for index, y_hat in enumerate(y_pred)
    ]).sum()

    l = (1 / n) * sum_of_squared_diff
    return l
