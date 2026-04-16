import numpy as np
from model import model
import tokenizer as tc
tok = tc.toknizer()
m = model(vocab_size=tok.tokenizer.get_vocab_size(), d_model=64, transformer_blocks=4)
m.load('model_parameters.npz')  # Load the model parameters from the file
tokens = "hello "
out_text = tokens
for _ in range(5):
    probs, predicted_word = m.forward(out_text, temperature=1.0, top_k=51)
    out_text += predicted_word
    
print(out_text)
