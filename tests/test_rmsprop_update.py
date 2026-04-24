# tests/test_rmsprop_update.py
import numpy as np
from src.rmsprop_update import rmsprop_update

def test_rmsprop_update():
    # No TensorFlow reference here — we test against the formula directly.
    # After one step from zero-initialised s, the update simplifies to:
    # s = (1 - beta) * g^2,  param = param - lr / (sqrt(s) + eps) * g
    np.random.seed(5)
    params = [
        {'W': np.random.randn(2, 4).astype(np.float32), 'b': np.zeros(4, dtype=np.float32)},
        {'W': np.random.randn(4, 1).astype(np.float32), 'b': np.zeros(1, dtype=np.float32)},
    ]
    grads = [{'dW': np.ones_like(p['W']), 'db': np.ones_like(p['b'])} for p in params]
    s     = [{'sW': np.zeros_like(p['W']), 'sb': np.zeros_like(p['b'])} for p in params]
    lr, beta, eps = 0.1, 0.9, 1e-8
    import copy
    params_before = copy.deepcopy(params)
    updated_params, updated_s = rmsprop_update(params, grads, s, lr=lr, beta=beta, eps=eps)
    for i in range(len(params_before)):
        expected_sW = (1 - beta) * grads[i]['dW'] ** 2
        expected_sb = (1 - beta) * grads[i]['db'] ** 2
        expected_W  = params_before[i]['W'] - lr / (np.sqrt(expected_sW) + eps) * grads[i]['dW']
        expected_b  = params_before[i]['b'] - lr / (np.sqrt(expected_sb) + eps) * grads[i]['db']
        np.testing.assert_allclose(updated_params[i]['W'], expected_W, atol=1e-6)
        np.testing.assert_allclose(updated_params[i]['b'], expected_b, atol=1e-6)
        np.testing.assert_allclose(updated_s[i]['sW'], expected_sW, atol=1e-6)
        np.testing.assert_allclose(updated_s[i]['sb'], expected_sb, atol=1e-6)