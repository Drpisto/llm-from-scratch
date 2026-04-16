import numpy as np
import functions

class Attention:
    def __init__(self, head_num, w_input_dim, w_matrixs):
        self.head_num = head_num
        self.w_input_dim = w_input_dim
        self.w_matrixs = w_matrixs
        self.d_k = w_matrixs // head_num  

        self.w_q = np.random.randn(w_input_dim, w_matrixs)
        self.w_k = np.random.randn(w_input_dim, w_matrixs)
        self.w_v = np.random.randn(w_input_dim, w_matrixs)
        self.w_o = np.random.randn(w_matrixs, w_input_dim)

    def masking(self, scores):
        mask = np.triu(np.ones_like(scores), k=1)
        scores = scores - mask * 1e9
        return scores

    def forward(self, x):
        self.x = x
        seq_len = x.shape[0]

        
        self.attn_weights = []
        self.Q = (x @ self.w_q).reshape(seq_len, self.head_num, self.d_k)
        self.K = (x @ self.w_k).reshape(seq_len, self.head_num, self.d_k)
        self.V = (x @ self.w_v).reshape(seq_len, self.head_num, self.d_k)

        head_outputs = []
        for i in range(self.head_num):
            scores = self.Q[:, i, :] @ self.K[:, i, :].T / np.sqrt(self.d_k)

            scores = self.masking(scores)

            attn_weights = functions.softmax(scores)
            self.attn_weights.append(attn_weights)

            head_out = attn_weights @ self.V[:, i, :]  # (seq_len, d_k)

            head_outputs.append(head_out)

        
        self.concatenated = np.concatenate(head_outputs, axis=-1)  # (seq_len, w_matrixs)

        
        
        output = self.concatenated @ self.w_o  # (seq_len, w_input_dim)
        return output
    def backprop(self, d_out, learning_rate=0.01):
        # Backprop through the output projection
        d_w_o = self.concatenated.T @ d_out
        d_concatenated = d_out @ self.w_o.T

        # Split gradients for each head
        d_heads = np.split(d_concatenated, self.head_num, axis=-1)

        d_q = []
        d_k = []
        d_v = []

        # Backprop through each head
        for i in range(self.head_num):
            head_dout = d_heads[i]
            head_q = self.Q[:, i, :]
            head_k = self.K[:, i, :]
            head_v = self.V[:, i, :]
            head_weights = self.attn_weights[i]

            d_attn_weights = head_dout @ head_v.T
            d_head_v = head_weights.T @ head_dout
            d_scores = head_weights * (d_attn_weights - np.sum(d_attn_weights * head_weights, axis=1, keepdims=True))
            d_scores = d_scores / np.sqrt(self.d_k)

            d_q.append(d_scores @ head_k)
            d_k.append(d_scores.T @ head_q)
            d_v.append(d_head_v)

        d_q = np.concatenate(d_q, axis=-1)
        d_k = np.concatenate(d_k, axis=-1)
        d_v = np.concatenate(d_v, axis=-1)

        d_input = (
            d_q @ self.w_q.T +
            d_k @ self.w_k.T +
            d_v @ self.w_v.T
        )

        # Update projection weights
        self.w_q -= learning_rate * (self.x.T @ d_q)
        self.w_k -= learning_rate * (self.x.T @ d_k)
        self.w_v -= learning_rate * (self.x.T @ d_v)
        self.w_o -= learning_rate * d_w_o
        return d_input
    def get_parameters(self):
        return {
            'w_q': self.w_q,
            'w_k': self.w_k,
            'w_v': self.w_v,
            'w_o': self.w_o
        }
    def set_parameters(self, params):
        self.w_q = params['w_q']
        self.w_k = params['w_k']
        self.w_v = params['w_v']
        self.w_o = params['w_o']
    
