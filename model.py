from transformer_block import transformer_block
import numpy as np
from last_layer import last_layer
import embedding as emb
import postion_encoder as pe
import tokenizer as tc

class model:

    def __init__(self, vocab_size, d_model,transformer_blocks=4):
        self.tc = tc.toknizer()
        self.transformers = []
        for _ in range(transformer_blocks):
            self.transformers.append(transformer_block(d_model=d_model, w_matrixs=512))
            
        self.emb = emb.embedding(d_model=d_model, word_size=vocab_size)
        self.pos_enc = pe.positional_encoder(d_model=d_model)
        self.output_layer = last_layer(d_model, vocab_size)

    def forward(self, input_text):
        token_ids = self.tc.tokenize(input_text)
        x = self.emb.forward(token_ids)
        x = self.pos_enc.forward(x, seq_len=len(token_ids))
        for transformer in self.transformers:
            x = transformer.forward(x)
        probs = self.output_layer.forward(x)
        the_last_token_probs = probs[-1]
        predicted_id = int(np.argmax(the_last_token_probs))  # Get the index of the predicted word
        predicted_word = self.tc.detokenize([predicted_id])
        return probs, predicted_word
        

    def backprop(self, y, learning_rate):
        d_x = self.output_layer.backprop(y, learning_rate)
        for transformer in reversed(self.transformers):
            d_x = transformer.backward(d_x, learning_rate)
        d_x = self.emb.backprop(d_x, learning_rate)
        return d_x
    def save_model(self, file_path):
        # Save the model parameters to a file
        np.savez(file_path, 
                 transformers=[transformer.get_parameters() for transformer in self.transformers],
                 embedding=self.emb.get_parameters(),
                 
                 output_layer=self.output_layer.get_parameters(),
                 num_parameters={
                     'transformers': [len(self.transformers),sum(transformer.get_parameters_number() for transformer in self.transformers)],
                     'embedding': self.emb.get_parameters_number(),
                     'output_layer': self.output_layer.get_parameters_number()
                 })