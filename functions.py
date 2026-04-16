import numpy as np

def softmax( x):
        exp_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
        return exp_x / np.sum(exp_x, axis=-1, keepdims=True)

def softmax_derivative(z):
    s = softmax(z).reshape(-1, 1) # تحويله لعمود
    return np.diagflat(s) - np.dot(s, s.T)
def relu(x):
    return np.maximum(0, x)
def relu_derivative(z):
    return (z > 0).astype(float)