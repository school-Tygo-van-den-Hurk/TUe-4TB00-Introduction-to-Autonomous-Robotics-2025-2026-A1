# linear_forward.py
import numpy as np

def linear_forward(A: np.typing.NDArray, W: np.typing.NDArray, b: np.typing.NDArray) -> np.typing.NDArray:
    """
    Compute one linear (fully-connected) layer.

    Args:
        A: Input array of shape (batch_size, n_in)
        W: Weight matrix of shape (n_in, n_out)
        b: Bias vector of shape (n_out,)

    Returns:
        Z: Output array of shape (batch_size, n_out)
    """
    return A @ W + b
