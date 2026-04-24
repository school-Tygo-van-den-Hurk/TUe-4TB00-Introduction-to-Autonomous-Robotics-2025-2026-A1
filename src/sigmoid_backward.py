# sigmoid_backward.py
import numpy as np

def sigmoid_backward(dA, Z):
    """
    Backpropagate through sigmoid.

    Args:
        dA: Gradient of loss w.r.t. output of sigmoid, shape (batch_size, n)
        Z:  Pre-activation values saved during forward pass, same shape as dA

    Returns:
        dZ: Gradient of loss w.r.t. Z, same shape as dA
    """
    # TODO
    raise NotImplementedError