# forward_pass.py
from typing import List, Dict, Tuple
import numpy as np
from src.linear_forward import linear_forward
from src.relu import relu
from src.sigmoid import sigmoid

def forward_pass(
    X: np.typing.NDArray,
    params: List[Dict[str, object]]
)-> Tuple[np.typing.NDArray, List[Tuple[np.typing.NDArray, np.typing.NDArray]]]:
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

        Z = linear_forward(A_in, W, b)

        if activation == 'relu': 
            A = relu(Z)
        elif activation == 'sigmoid':
            A = sigmoid(Z)
        elif activation == 'linear':
            A = Z
        else: raise ValueError(
            "Expected 'activation' to be one of 'relu', 'sigmoid', or 'linear',"
            + f" but found: '{activation}'."
        )

        cache.append((A_in, Z))

    return A, cache
