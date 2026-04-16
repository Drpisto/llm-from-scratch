import numpy as np

def softmax( x):
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

def softmax_derivative(z):
    s = softmax(z)
    return np.array([
        np.diag(si) - np.outer(si, si)
        for si in s
    ])

def relu(x):
    return np.maximum(0, x)
def relu_derivative(z):
    return (z > 0).astype(float)