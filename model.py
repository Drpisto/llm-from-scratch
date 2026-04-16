from transformer_block import transformer_block
import numpy as np
from last_layer import last_layer
import embedding as emb
import postion_encoder as pe
import tokenizer as tc

class model:

    def __init__(self, vocab_size, d_model):
        self.tc = tc.toknizer()
        self.transformer1 = transformer_block(vocab_size, d_model)
        self.transformer2 = transformer_block(vocab_size, d_model)
        self.transformer3 = transformer_block(vocab_size, d_model)
        self.transformer4 = transformer_block(vocab_size, d_model)
        self.emb = emb.embedding(d_model=d_model, word_size=vocab_size)
        self.pos_enc = pe.positional_encoder(d_model=d_model)
        self.output_layer = last_layer(d_model, vocab_size)

    def forward(self, input_text):
        token_ids = self.tc.tokenize(input_text)
        x = self.emb.forward(token_ids)
        x = self.pos_enc.forward(x, seq_len=len(token_ids))
        x = self.transformer1.forward(x)
        x = self.transformer2.forward(x)
        x = self.transformer3.forward(x)
        x = self.transformer4.forward(x)
        probs = self.output_layer.forward(x)
        the_last_token_probs = probs[-1]
        predicted_id = int(np.argmax(the_last_token_probs))  # Get the index of the predicted word
        predicted_word = self.tc.detokenize([predicted_id])
        return probs, predicted_word
        

    def backprop(self, y, learning_rate):
        d_x = self.output_layer.backprop(y, learning_rate)
        
        d_x = self.transformer4.backward(d_x, learning_rate)
        d_x = self.transformer3.backward(d_x, learning_rate)
        d_x = self.transformer2.backward(d_x, learning_rate)
        d_x = self.transformer1.backward(d_x, learning_rate)
        # Backprop through the positional encoder (if needed) --- IGNORE ---
        # Note: Positional encoding typically doesn't have learnable parameters, so we skip backprop there
        # Backprop through the embedding layer (if needed) 
        d_x = self.emb.backprop(d_x, learning_rate)
        return d_x
