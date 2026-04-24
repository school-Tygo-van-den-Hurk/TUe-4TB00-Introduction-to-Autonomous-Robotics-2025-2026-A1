# src/init_params.py
import numpy as np

def init_params(layer_sizes, activations, seed=42):
    """
    Initialise network parameters using He initialisation.

    Args:
        layer_sizes: List of ints, e.g. [2, 64, 64, 1] means
                     2 inputs, two hidden layers of 64, 1 output.
        activations: List of activation names, length = len(layer_sizes) - 1.
                     E.g. ['relu', 'relu', 'linear']
        seed:        Random seed for reproducibility.

    Returns:
        params: List of layer dicts with keys 'W', 'b', 'activation'.
    """
    np.random.seed(seed)
    params = []
    for i in range(len(layer_sizes) - 1):
        n_in, n_out = layer_sizes[i], layer_sizes[i + 1]
        W = np.random.randn(n_in, n_out).astype(np.float32) * np.sqrt(2.0 / n_in)
        b = np.zeros(n_out, dtype=np.float32)
        params.append({'W': W, 'b': b, 'activation': activations[i]})
    return params