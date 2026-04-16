import attention as attn
import mlp as mlp
import add_norm as add_norm

import numpy as np








class transformer_block:
    def __init__(self, d_model,w_matrixs,head_num=8): 
        
        
        

        # 3. Attention: Input is d_model, Output is d_model 
        # (Assuming a single head that projects back to d_model)
        self.attn = attn.Attention(head_num=head_num, w_input_dim=d_model, w_matrixs=w_matrixs)

        # 4. MLP: Usually expands the hidden dimension by 8x, then projects back
        self.mlp = mlp.mlp(input_dim=d_model, hidden_dim=d_model * 8, output_dim=d_model)

        # 5. Add & Norm: Takes the output of the MLP and adds it to the input of the block, then normalizes
        self.add_norm = add_norm.add_norm(d_model)

    def forward(self, x):
        
        
        # Forward pass
        
        attn_output = self.attn.forward(x)
        mlp_output = self.mlp.forward(attn_output)
        add_norm_output = self.add_norm.forward(x, mlp_output)

        return add_norm_output
    def backward(self, dx, learning_rate=0.01):
        # Backprop through Add & Norm (after MLP)
        d_x_residual, d_mlp_output = self.add_norm.backprop(dx)

        # Backprop through the MLP
        d_attn_output = self.mlp.backprop(d_mlp_output, learning_rate)

        # Backprop through the attention layer
        d_x_attn = self.attn.backprop(d_attn_output, learning_rate)

        # Residual connection adds gradients
        return d_x_residual + d_x_attn
    def get_parameters(self):
        return {
            'attn': self.attn.get_parameters(),
            'mlp': self.mlp.get_parameters(),
            
        }
    def get_parameters_number(self):
        attn_params = self.attn.get_parameters()
        mlp_params = self.mlp.get_parameters()
        
        total_params = 0
        for i in mlp_params:
            total_params += mlp_params[i].size
        for i in attn_params:
            total_params += attn_params[i].size
        
        return total_params
    def set_parameters(self, params):
        self.attn.set_parameters(params['attn'])
        self.mlp.set_parameters(params['mlp'])
        
        
