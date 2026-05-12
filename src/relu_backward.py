# relu_backward.py
import numpy as np
from src.forward_pass import forward_pass

def relu_backward(dA: np.typing.NDArray, Z: np.typing.NDArray) -> np.typing.NDArray:
    """
    Backpropagate through ReLU.

    Args:
        dA: Gradient of loss w.r.t. output of ReLU, shape (batch_size, n)
        Z:  Pre-activation values saved during forward pass, same shape as dA

    Returns:
        dZ: Gradient of loss w.r.t. Z, same shape as dA
    """
    dZ = dA * (Z > 0)
    return dZ
