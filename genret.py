import numpy as np
from model import model
import tokenizer as tc
tok = tc.toknizer()
m = model(vocab_size=tok.tokenizer.get_vocab_size(), d_model=128, transformer_blocks=64,w_matrixs=128*8)
print(m.get_parameters_number())  # Load the model parameters from the file
