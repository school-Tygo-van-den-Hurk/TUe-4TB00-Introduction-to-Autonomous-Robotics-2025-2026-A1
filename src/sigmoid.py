# sigmoid.py
import numpy as np

def sigmoid(Z: np.typing.NDArray) -> np.typing.NDArray:
    """
    Apply the sigmoid activation elementwise.

    Args:
        Z: Input array of any shape

    Returns:
        A: Output array, same shape as Z, values in (0, 1)
    """
    return 1 / (1 + np.exp(-Z))
