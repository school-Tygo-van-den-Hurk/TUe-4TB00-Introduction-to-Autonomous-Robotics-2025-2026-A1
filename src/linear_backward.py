# linear_backward.py
import numpy as np

def linear_backward(dZ, A_in, W):
    """
    Backpropagate through one linear layer.

    Args:
        dZ:   Gradient of loss w.r.t. pre-activation output Z, shape (batch_size, n_out)
        A_in: Input to this layer saved during forward pass, shape (batch_size, n_in)
        W:    Weight matrix of this layer, shape (n_in, n_out)

    Returns:
        dW:    Gradient w.r.t. W, shape (n_in, n_out)
        db:    Gradient w.r.t. b, shape (n_out,)
        dA_in: Gradient w.r.t. input, shape (batch_size, n_in)
    """
    # TODO
    dW    = None
    db    = None
    dA_in = None
    return dW, db, dA_in