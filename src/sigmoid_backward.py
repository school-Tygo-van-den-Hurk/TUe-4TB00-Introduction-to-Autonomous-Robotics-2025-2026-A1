# sigmoid_backward.py
import numpy as np
from src.sigmoid import sigmoid

def sigmoid_backward(dA: np.typing.NDArray, Z: np.typing.NDArray) -> np.typing.NDArray:
    """
    Backpropagate through sigmoid.

    Args:
        dA: Gradient of loss w.r.t. output of sigmoid, shape (batch_size, n)
        Z:  Pre-activation values saved during forward pass, same shape as dA

    Returns:
        dZ: Gradient of loss w.r.t. Z, same shape as dA
    """
    sigmoid_of_Z = sigmoid(Z)
    dZ = dA * sigmoid_of_Z * (1 - sigmoid_of_Z)
    return dZ
