import numpy as np

def softmax(Z: np.typing.NDArray) -> np.typing.NDArray:
    """
    Softmax activation function.

    Args:
        Z: Input array of shape (batch_size, n_classes)

    Returns:
        A: Softmax probabilities, same shape as Z. Each row sums to 1.
    """
    Z_shifted = Z - Z.max(axis=1, keepdims=True)
    Z_exp = np.exp(Z_shifted)
    return Z_exp / Z_exp.sum(axis=1, keepdims=True)
