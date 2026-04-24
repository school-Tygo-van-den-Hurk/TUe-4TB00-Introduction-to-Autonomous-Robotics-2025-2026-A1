# forward_pass.py
import numpy as np
from src.linear_forward import linear_forward
from src.relu import relu
from src.sigmoid import sigmoid

def forward_pass(X, params):
    """
    Compute the full forward pass through a multi-layer neural network.

    Args:
        X:      Input array of shape (batch_size, n_features)
        params: List of layer dicts, each with keys 'W', 'b', 'activation'.
                Activation is one of: 'relu', 'sigmoid', 'linear'.

    Returns:
        A:     Output of the final layer, shape (batch_size, n_out)
        cache: List of (A_in, Z) tuples for each layer, needed for backprop.
               A_in is the input to the layer, Z is the pre-activation output.
    """
    A = X
    cache = []

    for layer in params:
        W          = layer['W']
        b          = layer['b']
        activation = layer['activation']
        A_in       = A

        # TODO: compute Z using linear_forward
        Z = None

        # TODO: apply the correct activation function
        A = None

        cache.append((A_in, Z))

    return A, cache