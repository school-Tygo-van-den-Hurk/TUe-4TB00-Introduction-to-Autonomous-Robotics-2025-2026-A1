# relu.py
import numpy as np

def relu(Z: np.typing.NDArray) -> np.typing.NDArray:
    """
    Apply the ReLU activation elementwise.

    Args:
        Z: Input array of any shape

    Returns:
        A: Output array, same shape as Z, with negative values set to 0
    """
    return np.maximum(0, Z)
