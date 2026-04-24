# tests/test_forward_pass.py
import numpy as np
import tensorflow as tf
from src.forward_pass import forward_pass

def test_forward_pass():
    # TensorFlow's Sequential model chains Dense layers the same way
    np.random.seed(7)
    params = [
        {'W': np.random.randn(2, 8).astype(np.float32), 'b': np.zeros(8, dtype=np.float32), 'activation': 'relu'},
        {'W': np.random.randn(8, 8).astype(np.float32), 'b': np.zeros(8, dtype=np.float32), 'activation': 'relu'},
        {'W': np.random.randn(8, 1).astype(np.float32), 'b': np.zeros(1, dtype=np.float32), 'activation': 'linear'},
    ]
    X = np.random.randn(10, 2).astype(np.float32)
    model = tf.keras.Sequential([tf.keras.layers.InputLayer(shape=(2,))])
    for layer in params:
        act = layer['activation'] if layer['activation'] != 'linear' else None
        model.add(tf.keras.layers.Dense(layer['W'].shape[1], activation=act))
    for i, layer in enumerate(params):
        model.layers[i].set_weights([layer['W'], layer['b']])
    your_out, _ = forward_pass(X, params)
    np.testing.assert_allclose(your_out, model(X).numpy(), atol=1e-5)