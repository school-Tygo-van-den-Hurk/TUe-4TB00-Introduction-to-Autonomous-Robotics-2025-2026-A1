# tests/test_backward_pass.py
import numpy as np
import tensorflow as tf
from src.forward_pass import forward_pass
from src.backward_pass import backward_pass
from src.mse_loss_backward import mse_loss_backward

def test_backward_pass():
    np.random.seed(9)
    params = [
        {'W': np.random.randn(3, 16).astype(np.float32), 'b': np.zeros(16, dtype=np.float32), 'activation': 'relu'},
        {'W': np.random.randn(16, 16).astype(np.float32), 'b': np.zeros(16, dtype=np.float32), 'activation': 'relu'},
        {'W': np.random.randn(16, 1).astype(np.float32), 'b': np.zeros(1, dtype=np.float32), 'activation': 'linear'},
    ]
    X = np.random.randn(12, 3).astype(np.float32)
    y = np.random.randn(12, 1).astype(np.float32)
    # TensorFlow reference — reduce_sum matches our un-normalised gradients
    model = tf.keras.Sequential([tf.keras.layers.InputLayer(shape=(3,))])
    for layer in params:
        act = layer['activation'] if layer['activation'] != 'linear' else None
        model.add(tf.keras.layers.Dense(layer['W'].shape[1], activation=act))
    for i, layer in enumerate(params):
        model.layers[i].set_weights([layer['W'], layer['b']])
    with tf.GradientTape() as tape:
        loss = tf.keras.losses.MeanSquaredError()(y, model(X))
    raw = tape.gradient(loss, model.trainable_variables)
    tf_grads = [{'dW': raw[2*i].numpy(), 'db': raw[2*i+1].numpy()} for i in range(len(params))]
    y_pred, cache = forward_pass(X, params)
    your_grads = backward_pass(mse_loss_backward(y_pred, y), params, cache)
    for i in range(len(params)):
        np.testing.assert_allclose(your_grads[i]['dW'], tf_grads[i]['dW'], atol=1e-4)
        np.testing.assert_allclose(your_grads[i]['db'], tf_grads[i]['db'], atol=1e-4)