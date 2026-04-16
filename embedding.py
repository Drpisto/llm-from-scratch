import numpy as np

class embedding:
    def __init__(self, d_model, word_size):
        self.d_model = d_model
        self.word_size = word_size
        self.w_emb = np.random.randn(word_size, d_model) * 0.01


    def forward(self, x):
        self.x = x
        return self.w_emb[x]


    def backward(self, dout):
        dw_emb = np.zeros_like(self.w_emb)

        for i in range(len(self.x)):
            dw_emb[self.x[i]] += dout[i]

        return dw_emb

    def backprop(self, dout, learning_rate=0.01):
        dw_emb = self.backward(dout)
        self.w_emb -= learning_rate * dw_emb
        return dout
    def get_parameters(self):
        return {
            'w_emb': self.w_emb
        }
    def get_parameters_number(self):
        return self.w_emb.size
    def set_parameters(self, params):
        self.w_emb = params['w_emb']
