import attention as attn
import mlp as mlp


import numpy as np








class transformer_block:
    def __init__(self, vocab_size, d_model): 
        
        
        

        # 3. Attention: Input is d_model, Output is d_model 
        # (Assuming a single head that projects back to d_model)
        self.attn = attn.Attention(w_output_dim=d_model, w_dim=d_model)

        # 4. MLP: Usually expands the hidden dimension by 4x, then projects back
        self.mlp = mlp.mlp(input_dim=d_model, hidden_dim=d_model * 4, output_dim=d_model)

        # 5. Final output layer to project back to vocab size for prediction
        

    def forward(self, x):
        
        
        # Forward pass
        
        attn_output = self.attn.forward(x)
        mlp_output = self.mlp.forward(attn_output)
        

        return mlp_output
    def backward(self, dx, learning_rate=0.01):
        # Backprop through the output layer

        d_mlp_output = dx
        
        # Backprop through the MLP
        d_attn_output = self.mlp.backprop(d_mlp_output, learning_rate)
        
        # Backprop through the attention layer
        d_x = self.attn.backprop(d_attn_output, learning_rate)
        
        # Note: Positional encoding typically doesn't have learnable parameters, so we skip backprop there
        return d_x
        
        
