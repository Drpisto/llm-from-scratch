import numpy as np
import functions

class Attention:
    def __init__(self, w_output_dim, w_dim):
        self.w_dim = w_dim
        self.w_output_dim = w_output_dim

        self.w_q = np.random.rand(w_dim, w_output_dim)
        self.w_k = np.random.rand(w_dim, w_output_dim)
        self.w_v = np.random.rand(w_dim, w_output_dim)


    def masking(self, scores):
        mask = np.triu(np.ones_like(scores), k=1)
        scores = scores - mask * 1e9
        return scores
    

    def forward(self, x):
        self.x = x

        self.query = x @ self.w_q
        self.key   = x @ self.w_k
        self.value = x @ self.w_v

        scores = self.query @ self.key.T / np.sqrt(self.w_output_dim)

        self.scores = self.masking(scores)

        self.weights = functions.softmax(self.scores)

        self.output = self.weights @ self.value

        return self.output
    

    def backward(self, d_output,n=0.01):

        # 1) O = A @ V
        dA = d_output @ self.value.T
        dV = self.weights.T @ d_output

        # 2) softmax backward (stable)
        dS = self.weights * (
            dA - np.sum(dA * self.weights, axis=1, keepdims=True)
        )

        # 3) scale
        dS = dS / np.sqrt(self.w_output_dim)

        # 4) S = QK^T
        dQ = dS @ self.key
        dK = dS.T @ self.query

        # 5) (optional but important) gradients for weights
        self.dWq = self.x.T @ dQ
        self.dWk = self.x.T @ dK
        self.dWv = self.x.T @ dV

        # 6) gradient to input
        dx = (
            dQ @ self.w_q.T +
            dK @ self.w_k.T +
            dV @ self.w_v.T
        )
        
        return dx
    def gruidnt_descent(self, learning_rate):
        self.w_q -= learning_rate * self.dWq
        self.w_k -= learning_rate * self.dWk
        self.w_v -= learning_rate * self.dWv

    def backprop(self, d_output, learning_rate=0.01):
        dx = self.backward(d_output)
        self.gruidnt_descent(learning_rate)
        return dx
