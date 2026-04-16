import numpy as np


class add_norm:
    def __init__(self, d_model):
        self.d_model = d_model
        self.eps = 1e-6

    def forward(self, x, sublayer_output):
        # Add the input and the sublayer output
        self.x = x
        self.sublayer_output = sublayer_output
        self.added = x + sublayer_output
        
        # Layer normalization
        self.mean = np.mean(self.added, axis=-1, keepdims=True)
        centered = self.added - self.mean
        self.var = np.mean(centered ** 2, axis=-1, keepdims=True)
        self.std = np.sqrt(self.var + self.eps)
        self.normed = centered / self.std
        
        return self.normed

    def backprop(self, d_normed):
        # LayerNorm backward (no gamma/beta), normalize over last dimension
        mean_d = np.mean(d_normed, axis=-1, keepdims=True)
        mean_dy = np.mean(d_normed * self.normed, axis=-1, keepdims=True)
        d_added = (d_normed - mean_d - self.normed * mean_dy) / self.std
        
        # Backprop through the addition
        dx = d_added  # Gradient w.r.t. input x
        d_sublayer_output = d_added  # Gradient w.r.t. sublayer output
        
        return dx, d_sublayer_output
