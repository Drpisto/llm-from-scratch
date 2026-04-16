import numpy as np
import functions

class mlp:
    def __init__(self, input_dim, hidden_dim, output_dim):

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        self.w1 = np.random.rand(input_dim, hidden_dim)
        self.b1 = np.zeros(hidden_dim)

        self.w2 = np.random.rand(hidden_dim, output_dim)
        self.b2 = np.zeros(output_dim)


    def forward(self, x):
        self.x = x

        self.z1 = np.dot(x, self.w1) + self.b1
        self.a1 = functions.relu(self.z1)

        self.z2 = np.dot(self.a1, self.w2) + self.b2

        return self.z2

    def backprop(self, d_out, learning_rate=0.01):
        # d_out is gradient wrt z2 (no activation on output)
        dW2 = np.dot(self.a1.T, d_out)
        db2 = np.sum(d_out, axis=0)

        d_a1 = np.dot(d_out, self.w2.T)
        d_z1 = d_a1 * functions.relu_derivative(self.z1)

        dW1 = np.dot(self.x.T, d_z1)
        db1 = np.sum(d_z1, axis=0)

        dx = np.dot(d_z1, self.w1.T)

        self.w2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2
        self.w1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1

        return dx
    def get_parameters(self):
        return {
            'w1': self.w1,
            'b1': self.b1,
            'w2': self.w2,
            'b2': self.b2
        }
    def set_parameters(self, params):
        self.w1 = params['w1']
        self.b1 = params['b1']
        self.w2 = params['w2']
        self.b2 = params['b2']

    
