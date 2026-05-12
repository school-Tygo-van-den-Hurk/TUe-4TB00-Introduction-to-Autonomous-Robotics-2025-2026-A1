# src/cross_entropy_loss.py
import numpy as np

def cross_entropy_loss(Y_pred: np.typing.NDArray, Y_true: np.typing.NDArray) -> np.typing.NDArray:
    """
    Compute average cross-entropy loss.

    Args:
        Y_pred: Predicted probabilities, shape (batch_size, n_classes)
        Y_true: One-hot labels, shape (batch_size, n_classes)

    Returns:
        loss: Scalar
    """
    Y_true_idx = np.argmax(Y_true, axis=1)

    N = Y_pred.shape[0]
    correct_probs = Y_pred[np.arange(N), Y_true_idx]

    return -np.sum(np.log(correct_probs)) / N
