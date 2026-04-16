import numpy as np

def positional_encoding(seq_len, d_model):
    PE = np.zeros((seq_len, d_model))

    for pos in range(seq_len):
        for i in range(0, d_model, 2):

            angle = pos / np.power(10000, (2 * i) / d_model)

            PE[pos, i] = np.sin(angle)

            if i + 1 < d_model:
                PE[pos, i + 1] = np.cos(angle)

    return PE

class positional_encoder:
    def __init__(self, d_model):
        self.d_model = d_model
        

    def forward(self, x,seq_len):
        self.PE = positional_encoding(seq_len, self.d_model)
        return x + self.PE[:x.shape[0], :]
    

