import numpy as np

def cross_entropy_loss_backward(Y_pred: np.typing.NDArray, Y_true: np.typing.NDArray) -> np.typing.NDArray:
    """
    Gradient of cross-entropy loss w.r.t. softmax input Z.
    Assumes softmax + cross-entropy combination.

    Args:
        Y_pred: Softmax output, shape (batch_size, n_classes)
        Y_true: One-hot labels, shape (batch_size, n_classes)

    Returns:
        dZ: Gradient w.r.t. Z, shape (batch_size, n_classes)
    """
    N = Y_pred.shape[0]
    return (Y_pred - Y_true) / N
