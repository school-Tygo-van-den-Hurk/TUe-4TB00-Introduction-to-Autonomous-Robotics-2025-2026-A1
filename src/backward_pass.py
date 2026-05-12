# backward_pass.py
from typing import List, Dict, Tuple
import numpy as np
from src.relu_backward import relu_backward
from src.sigmoid_backward import sigmoid_backward
from src.linear_backward import linear_backward

def backward_pass(
    dA_out: np.typing.NDArray,
    params: List[Dict],
    cache: List[Tuple[np.typing.NDArray, np.typing.NDArray]]
) -> List[Dict]:
    """
    Compute gradients for all layers via backpropagation.

    Args:
        dA_out: Gradient of loss w.r.t. network output, shape (batch_size, n_out)
        params: List of layer dicts, same format as forward_pass
        cache:  List of (A_in, Z) tuples from forward_pass, same order as params

    Returns:
        grads: List of dicts, same length as params, each with keys 'dW' and 'db'.
               grads[i] corresponds to params[i].
    """
    grads = [None] * len(params)
    dA    = dA_out

    for index in reversed(range(len(params))):
        A_in, Z    = cache[index]
        W          = params[index]['W']
        activation = params[index]['activation']

        dZ = None
        if activation == 'relu': 
            dZ = relu_backward(dA, Z)
        elif activation == 'sigmoid':
            dZ = sigmoid_backward(dA, Z)
        elif activation == 'linear':
            dZ = dA
        else: raise ValueError(
            "Expected 'activation' to be one of 'relu', 'sigmoid', or 'linear',"
            + f" but found: '{activation}'."
        )

        # TODO: compute dW, db, dA_in using linear_backward
        dW, db, dA_in = linear_backward(dZ, A_in, W)

        grads[index] = {'dW': dW, 'db': db}
        dA = dA_in

    return grads
