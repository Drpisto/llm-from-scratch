import numpy as np
from model import model
import tokenizer as tc
import sys
tok = tc.toknizer()
m = model(vocab_size=tok.tokenizer.get_vocab_size(), d_model=128, transformer_blocks=32,w_matrixs=128*4)
print(m.get_parameters_number())
