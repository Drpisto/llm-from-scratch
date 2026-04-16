import numpy as np
import functions as fn

class last_layer:
    def __init__(self, d_model, vocab_size):
        # Using normal distribution to prevent exploding gradients
        self.w_out = np.random.randn(d_model, vocab_size) * 0.01
        self.b_out = np.zeros(vocab_size)

    def forward(self, x):
        # Save the input for the backward pass
        self.x = x 
        
        # Calculate logits and probabilities
        self.logits = x @ self.w_out + self.b_out
        self.probs = fn.softmax(self.logits)
        
        return self.probs

    def backprop(self, y, learning_rate=0.01):
        # Assuming 'y' is an array of one-hot encoded targets
        # The derivative of Cross-Entropy Loss + Softmax is simply (probs - true labels)
        d_logits = self.probs - y 
        
        # 1. Gradients for the weights and biases
        dW_out = self.x.T @ d_logits
        db_out = np.sum(d_logits, axis=0)
        
        # 2. Gradient to pass BACK to the MLP layer
        dx = d_logits @ self.w_out.T
        
        # 3. Update weights
        self.w_out -= learning_rate * dW_out
        self.b_out -= learning_rate * db_out
        
        return dx
    def get_parameters(self):
        return {
            'w_out': self.w_out,
            'b_out': self.b_out
        }
    def get_parameters_number(self):
        return self.w_out.size + self.b_out.size
    def set_parameters(self, params):
        self.w_out = params['w_out']
        self.b_out = params['b_out']