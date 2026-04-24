# backward_pass.py
import numpy as np
from src.relu_backward import relu_backward
from src.sigmoid_backward import sigmoid_backward
from src.linear_backward import linear_backward

def backward_pass(dA_out, params, cache):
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

    for i in reversed(range(len(params))):
        A_in, Z    = cache[i]
        W          = params[i]['W']
        activation = params[i]['activation']

        # TODO: compute dZ from dA using the appropriate activation backward
        # Hint: for 'linear', dZ = dA
        dZ = None

        # TODO: compute dW, db, dA_in using linear_backward
        dW, db, dA_in = None, None, None

        grads[i] = {'dW': dW, 'db': db}
        dA = dA_in

    return grads