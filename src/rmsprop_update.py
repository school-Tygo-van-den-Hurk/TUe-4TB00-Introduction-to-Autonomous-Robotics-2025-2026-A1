# rmsprop_update.py
import numpy as np
from typing import List, Dict, Tuple

def rmsprop_update(
    params: List[Dict],
    grads: List[Dict],
    s: List[Dict],
    lr,
    beta=0.9,
    eps=1e-8
) -> Tuple[List[Dict], List[Dict]]:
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
    for index in range(len(params)):

        s[index]['sW'] = (
            beta * s[index]['sW']
            + (1 - beta) * (grads[index]['dW'] ** 2)
        )

        s[index]['sb'] = (
            beta * s[index]['sb']
            + (1 - beta) * (grads[index]['db'] ** 2)
        )

        params[index]['W'] -= (
            lr * grads[index]['dW']
            / (np.sqrt(s[index]['sW']) + eps)
        )

        params[index]['b'] -= (
            lr * grads[index]['db']
            / (np.sqrt(s[index]['sb']) + eps)
        )

    return params, s
