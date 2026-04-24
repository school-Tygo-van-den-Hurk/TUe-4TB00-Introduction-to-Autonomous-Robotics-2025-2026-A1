import numpy as np

def cross_entropy_loss_backward(Y_pred, Y_true):
    """
    Gradient of cross-entropy loss w.r.t. softmax input Z.
    Assumes softmax + cross-entropy combination.

    Args:
        Y_pred: Softmax output, shape (batch_size, n_classes)
        Y_true: One-hot labels, shape (batch_size, n_classes)

    Returns:
        dZ: Gradient w.r.t. Z, shape (batch_size, n_classes)
    """
    # TODO: compute the gradient of the loss w.r.t. the input Z to softmax.

    return None