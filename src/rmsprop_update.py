# rmsprop_update.py
import numpy as np

def rmsprop_update(params, grads, s, lr, beta=0.9, eps=1e-8):
    """
    Update network parameters using RMSprop.

    Args:
        params: List of layer dicts with 'W' and 'b'
        grads:  List of gradient dicts with 'dW' and 'db'
        s:      List of dicts with 'sW' and 'sb' — running average of squared
                gradients. Initialise to zeros before the first call, then pass
                the returned s back in on every subsequent call.
        lr:     Learning rate (alpha)
        beta:   Decay rate for the running average (default 0.9)
        eps:    Small constant for numerical stability (default 1e-8)

    Returns:
        params: Updated parameters
        s:      Updated running averages (pass back in on the next call)
    """
    for i in range(len(params)):
        # TODO: update sW and sb using the running average formula
        s[i]['sW'] = None
        s[i]['sb'] = None

        # TODO: update W and b using the normalised gradient
        params[i]['W'] = None
        params[i]['b'] = None

    return params, s